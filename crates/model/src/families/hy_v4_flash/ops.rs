//! CPU reference arithmetic for HY4-Flash's forward contracts. GPU kernels
//! must reproduce these rules row-for-row before the serving engine is enabled.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwigluKind {
    Dense,
    Shared,
    Routed,
    Dfly,
    HiddenCorrection,
}

pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

pub fn swiglu(gate: &[f32], up: &[f32], kind: SwigluKind) -> Vec<f32> {
    assert_eq!(gate.len(), up.len(), "SwiGLU gate/up lengths differ");
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| if kind == SwigluKind::Routed { silu(g.min(10.0)) * u.clamp(-10.0, 10.0) } else { silu(g) * u })
        .collect()
}

#[derive(Clone, Debug, PartialEq)]
pub struct IhcGates {
    pub pre: Vec<f32>,
    pub post: Vec<f32>,
}

pub fn ihc_gates(
    flattened: &[f32],
    weights: &[f32],
    bias: &[f32],
    streams: usize,
    scale: f32,
    rms_eps: f32,
    hc_eps: f32,
) -> Result<IhcGates, String> {
    if streams == 0
        || flattened.len() % streams != 0
        || weights.len() != 2 * streams * flattened.len()
        || bias.len() != 2 * streams
    {
        return Err(format!(
            "iHC shapes: flat {}, weights {}, bias {}, streams {streams}",
            flattened.len(),
            weights.len(),
            bias.len()
        ));
    }
    let mean_square = flattened.iter().map(|x| x * x).sum::<f32>() / flattened.len() as f32;
    let rstd = (mean_square + rms_eps).sqrt().recip();
    let m: Vec<f32> = weights
        .chunks_exact(flattened.len())
        .map(|row| row.iter().zip(flattened).map(|(w, x)| w * x).sum::<f32>() * rstd)
        .collect();
    let pre = (0..streams).map(|c| sigmoid(m[c] * scale + bias[c]) + hc_eps).collect();
    let post = (0..streams).map(|c| 2.0 * sigmoid(m[streams + c] * scale + bias[streams + c]) + hc_eps).collect();
    Ok(IhcGates { pre, post })
}

pub fn reduce_streams(streams: &[Vec<f32>], pre: &[f32]) -> Result<Vec<f32>, String> {
    if streams.is_empty() || streams.len() != pre.len() || streams.iter().any(|s| s.len() != streams[0].len()) {
        return Err("iHC reduce stream/pre shapes differ".into());
    }
    let mut out = vec![0.0f32; streams[0].len()];
    for (stream, &weight) in streams.iter().zip(pre) {
        for (dst, &x) in out.iter_mut().zip(stream) {
            *dst += weight * x;
        }
    }
    Ok(out)
}

pub fn accumulate_streams(streams: &[Vec<f32>], sublayer: &[f32], post: &[f32]) -> Result<Vec<Vec<f32>>, String> {
    if streams.is_empty() || streams.len() != post.len() || streams.iter().any(|s| s.len() != sublayer.len()) {
        return Err("iHC accumulate stream/post/sublayer shapes differ".into());
    }
    Ok(streams
        .iter()
        .zip(post)
        .map(|(stream, &weight)| stream.iter().zip(sublayer).map(|(&residual, &x)| residual + weight * x).collect())
        .collect())
}

/// Softmax with the learned sink appended; the sink probability is discarded.
pub fn sink_softmax(logits: &[f32], sink: f32) -> Vec<f32> {
    let max = logits.iter().copied().fold(sink, f32::max);
    let mut normalizer = (sink - max).exp();
    let mut out = Vec::with_capacity(logits.len());
    for &logit in logits {
        let p = (logit - max).exp();
        normalizer += p;
        out.push(p);
    }
    for p in &mut out {
        *p /= normalizer;
    }
    out
}

#[derive(Clone, Debug, PartialEq)]
pub struct Route {
    pub ids: Vec<usize>,
    pub weights: Vec<f32>,
}

pub fn latent_route(logits: &[f32], bias: &[f32], top_k: usize, scaling: f32) -> Result<Route, String> {
    if logits.len() != bias.len() || top_k == 0 || top_k > logits.len() {
        return Err("latent router logits/bias/top-k shapes differ".into());
    }
    let probabilities: Vec<f32> = logits.iter().map(|&x| sigmoid(x)).collect();
    let mut selected: Vec<usize> = (0..logits.len()).collect();
    selected.sort_by(|&a, &b| (probabilities[b] + bias[b]).total_cmp(&(probabilities[a] + bias[a])).then_with(|| a.cmp(&b)));
    selected.truncate(top_k);
    let denominator = selected.iter().map(|&e| probabilities[e]).sum::<f32>() + 1e-20;
    let weights = selected.iter().map(|&e| scaling * probabilities[e] / denominator).collect();
    Ok(Route { ids: selected, weights })
}

pub fn swa_visible(query_position: usize, key_position: usize, window: usize) -> bool {
    key_position <= query_position && query_position - key_position < window
}

pub fn apply_output_gate(attention: &[f32], gate: &[f32]) -> Vec<f32> {
    assert_eq!(attention.len(), gate.len(), "MLA attention/gate widths differ");
    attention.iter().zip(gate).map(|(&a, &g)| a * sigmoid(g)).collect()
}

/// Dense below 2,048 candidates; otherwise the best 511 closed groups plus
/// the query's own group, expanded back into token slots.
pub fn sparse_selected_tokens(
    group_scores: &[f32],
    candidate_tokens: usize,
    group_tokens: usize,
    current_token: usize,
) -> Result<Vec<usize>, String> {
    if group_tokens == 0 || current_token >= candidate_tokens {
        return Err("sparse selection has an invalid group size or current token".into());
    }
    if candidate_tokens < 2_048 {
        return Ok((0..candidate_tokens).collect());
    }
    let complete_groups = candidate_tokens / group_tokens;
    if group_scores.len() < complete_groups {
        return Err(format!("sparse selection has {} group scores for {complete_groups} complete groups", group_scores.len()));
    }
    let mut ranked: Vec<usize> = (0..complete_groups).collect();
    ranked.sort_by(|&a, &b| group_scores[b].total_cmp(&group_scores[a]).then_with(|| a.cmp(&b)));
    let mut groups: std::collections::BTreeSet<usize> = ranked.into_iter().take(511).collect();
    groups.insert(current_token / group_tokens);
    let mut tokens = Vec::with_capacity(groups.len() * group_tokens);
    for group in groups {
        let start = group * group_tokens;
        tokens.extend(start..(start + group_tokens).min(candidate_tokens));
    }
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swiglu_clamps_only_routed_experts() {
        let gate = [-100.0, -20.0, 20.0];
        let up = [-100.0, 5.0, 100.0];
        for kind in [SwigluKind::Dense, SwigluKind::Shared, SwigluKind::Dfly, SwigluKind::HiddenCorrection] {
            let got = swiglu(&gate, &up, kind);
            assert_eq!(got[0], silu(-100.0) * -100.0);
            assert_eq!(got[1], silu(-20.0) * 5.0);
            assert_eq!(got[2], silu(20.0) * 100.0);
        }
        let got = swiglu(&gate, &up, SwigluKind::Routed);
        assert_eq!(got[0], silu(-100.0) * -10.0); // negative gate is not clamped
        assert_eq!(got[1], silu(-20.0) * 5.0);
        assert_eq!(got[2], silu(10.0) * 10.0);
    }

    #[test]
    fn ihc_uses_fp32_normalised_mapping_and_four_streams() {
        let streams = vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0], vec![7.0, 8.0]];
        let flat: Vec<f32> = streams.iter().flatten().copied().collect();
        let weights = vec![0.0; 8 * 8];
        let bias = vec![0.0; 8];
        let gates = ihc_gates(&flat, &weights, &bias, 4, 1.0, 1e-5, 1e-6).unwrap();
        assert!((gates.pre[0] - (0.5 + 1e-6)).abs() < 1e-6);
        assert!((gates.post[3] - (1.0 + 1e-6)).abs() < 1e-6);
        let reduced = reduce_streams(&streams, &gates.pre).unwrap();
        let want = (1.0 + 3.0 + 5.0 + 7.0) * (0.5 + 1e-6);
        assert!((reduced[0] - want).abs() < 1e-5);
        let joined = accumulate_streams(&streams, &[2.0, 3.0], &gates.post).unwrap();
        assert!((joined[0][0] - (1.0 + 2.0 * (1.0 + 1e-6))).abs() < 1e-5);
    }

    #[test]
    fn sink_softmax_and_latent_router_match_reference_conventions() {
        let p = sink_softmax(&[0.0, 0.0], 0.0);
        assert_eq!(p, vec![1.0 / 3.0, 1.0 / 3.0]);
        let route = latent_route(&[0.0, 2.0, 1.0, -1.0], &[0.0, 0.0, 4.0, 0.0], 2, 3.998).unwrap();
        assert_eq!(route.ids, [2, 1]);
        let p1 = sigmoid(2.0);
        let p2 = sigmoid(1.0);
        assert!((route.weights[0] - 3.998 * p2 / (p2 + p1)).abs() < 1e-6);
        assert!(swa_visible(511, 0, 512));
        assert!(!swa_visible(512, 0, 512));
        assert!(!swa_visible(10, 11, 512));
    }

    #[test]
    fn sparse_mla_uses_dense_below_threshold_and_top511_plus_own_group_above() {
        let dense = sparse_selected_tokens(&[], 100, 4, 99).unwrap();
        assert_eq!(dense.len(), 100);
        let scores: Vec<f32> = (0..600).map(|g| g as f32).collect();
        let sparse = sparse_selected_tokens(&scores, 2_400, 4, 0).unwrap();
        assert_eq!(sparse.len(), 2_048);
        assert!(sparse.contains(&0));
        assert!(!sparse.contains(&4)); // group 1 is not selected
        assert!(sparse.contains(&(599 * 4)));
        assert_eq!(apply_output_gate(&[1.0, 2.0], &[f32::NEG_INFINITY, 0.0]), vec![0.0, 1.0]);
    }
}
