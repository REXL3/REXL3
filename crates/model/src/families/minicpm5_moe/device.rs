//! The MiniCPM5-MoE weights on the device, claimed slot by slot from the pack's closed-world [`WeightMap`].
//!
//! The text trunk is deliberately simpler than MiniCPM-V-4.7's: every layer is full attention, layer 0 is the dense
//! SwiGLU MLP, and layers 1-27 are the fp32-router MoE. Norms and the embedding remain bf16 exactly as stored (the T5
//! norm kernel reads bf16 gamma and applies no `+1` fold); `mlp.gate.weight` is loaded as fp32 (directly if stored F32,
//! or widened losslessly from source BF16 by [`LoadCtx::f32_plain`]) and `mlp.gate.e_score_correction_bias` remains fp32.
//! Every EXL3 group is uploaded once. Routed experts are owned by [`gb_cuda::minicpm5_moe::ExpertLayer`], whose decode
//! pointer tables and prefill bank both reference that one copy.

use super::config::MiniCpm5MoeConfig;
use super::weights::{Kind, WeightMap};
use crate::error::ModelError;
use crate::loadctx::{push_linear, LoadCtx};
use crate::pack::Pack;
use gb_cuda::exl3_linear::Exl3Weights;
use gb_cuda::loader::Report;
use gb_cuda::minicpm5_moe::{shared_expert_linears, ExpertLayer, RoutedExpert, DIMS};
use gb_cuda::moe::SharedExpert;
use gb_cuda::DevBuf;
use std::collections::BTreeMap;
use std::path::Path;

/// The four linears of one full-attention layer.
pub struct AttnWeights {
    /// K 2048 -> N 8192; per head, 128 query rows then 128 gate rows.
    pub q_proj: Exl3Weights,
    pub k_proj: Exl3Weights,
    pub v_proj: Exl3Weights,
    pub o_proj: Exl3Weights,
}

impl AttnWeights {
    pub fn weight_bytes(&self) -> usize {
        self.q_proj.weight_bytes() + self.k_proj.weight_bytes() + self.v_proj.weight_bytes() + self.o_proj.weight_bytes()
    }
}

/// Layer 0's dense SwiGLU MLP.
pub struct DenseMlpWeights {
    pub gate: Exl3Weights,
    pub up: Exl3Weights,
    pub down: Exl3Weights,
}

impl DenseMlpWeights {
    pub fn weight_bytes(&self) -> usize {
        self.gate.weight_bytes() + self.up.weight_bytes() + self.down.weight_bytes()
    }
}

/// One routed MoE layer: fp32 router tensors, the ungated shared expert and the 160 routed experts with their device tables.
pub struct MoeLayerWeights {
    /// fp32 `[160, 2048]`.
    pub router: DevBuf,
    /// fp32 `[160]`.
    pub router_bias: DevBuf,
    pub shared_expert: SharedExpert,
    pub experts: ExpertLayer,
}

pub enum FfnWeights {
    Dense(Box<DenseMlpWeights>),
    Moe(Box<MoeLayerWeights>),
}

/// A claimed MoE layer before the pipelined loader has filled its canonical buffers. `ExpertLayer::new` copies scale
/// vectors into its prefill bank, so it may run only after `LoadCtx::finish`.
struct MoeLayerStage {
    router: DevBuf,
    router_bias: DevBuf,
    shared_expert: SharedExpert,
    experts: Vec<RoutedExpert>,
}

enum FfnStage {
    Dense(Box<DenseMlpWeights>),
    Moe(Box<MoeLayerStage>),
}

struct LayerStage {
    input_norm: DevBuf,
    post_norm: DevBuf,
    attn: AttnWeights,
    ffn: FfnStage,
}

pub struct MiniCpm5Layer {
    /// bf16 `[2048]`, T5-style gamma exactly as stored.
    pub input_norm: DevBuf,
    /// bf16 `[2048]`, T5-style gamma exactly as stored.
    pub post_norm: DevBuf,
    pub attn: AttnWeights,
    pub ffn: FfnWeights,
}

pub struct MiniCpm5Weights {
    /// bf16 `[130560, 2048]`.
    pub embed: DevBuf,
    pub layers: Vec<MiniCpm5Layer>,
    /// bf16 `[2048]`.
    pub final_norm: DevBuf,
    /// K 2048 -> N 130560. MiniCPM5's vocabulary is already a multiple of 128, so there is no padded head width.
    pub lm_head: Exl3Weights,
    pub vocab: usize,
    /// Device bytes of the canonical weight buffers plus the expert tables/scale stacks the runtime adds.
    pub bytes: usize,
    /// Device bytes of only the canonical weight payloads (no runtime tables or duplicated prefill scale stacks).
    pub payload_bytes: usize,
    /// Device bytes the expert runtime adds around the canonical payloads.
    pub auxiliary_bytes: usize,
}

/// What loading the weights moved and held.
#[derive(Clone, Debug)]
pub struct LoadStats {
    /// The pipelined loader's report (`None` for the serial reference loader).
    pub report: Option<Report>,
    /// Bytes the loader's arena carved, alignment padding included.
    pub arena_used: u64,
    /// Bytes `cudaMalloc`ed for the arena's blocks.
    pub arena_reserved: u64,
    pub arena_blocks: usize,
}

struct Staged {
    plain: BTreeMap<String, DevBuf>,
    groups: BTreeMap<String, Exl3Weights>,
}

impl Staged {
    fn take(&mut self, name: &str) -> Result<DevBuf, ModelError> {
        self.plain.remove(name).ok_or_else(|| ModelError::Config(format!("{name}: the pack has no such weight")))
    }

    fn take_group(&mut self, prefix: &str) -> Result<Exl3Weights, ModelError> {
        self.groups.remove(prefix).ok_or_else(|| ModelError::Config(format!("{prefix}: the pack has no such EXL3 linear")))
    }

    fn leftovers(&self) -> Vec<String> {
        self.plain.keys().chain(self.groups.keys()).cloned().collect()
    }
}

fn stage<'p>(ctx: &mut LoadCtx<'p>, pack: &'p Pack, map: &WeightMap) -> Result<Staged, ModelError> {
    let mut out = Staged { plain: BTreeMap::new(), groups: BTreeMap::new() };
    for slot in map.load_plan().items {
        match slot.kind {
            Kind::Plain => {
                let buf = match slot.dtype.as_str() {
                    "BF16" => ctx.raw16(pack, &slot.name, "BF16", &slot.shape)?,
                    "F32" => ctx.f32_plain(pack, &slot.name, &slot.shape, false)?,
                    other => return Err(ModelError::Config(format!("{}: dtype {other} is not a weight", slot.name))),
                };
                out.plain.insert(slot.name.clone(), buf);
            }
            Kind::Exl3Part => {
                let Some((prefix, _)) = slot.name.rsplit_once('.') else {
                    return Err(ModelError::Config(format!("{}: not an EXL3 part name", slot.name)));
                };
                if !out.groups.contains_key(prefix) {
                    if !map.groups.contains_key(prefix) {
                        return Err(ModelError::Config(format!("{prefix}: the bound map has no EXL3 group")));
                    }
                    let w = ctx.group(pack, prefix)?;
                    out.groups.insert(prefix.to_string(), w);
                }
            }
            Kind::Marker => return Err(ModelError::Config(format!("{}: a marker in the upload plan", slot.name))),
        }
    }
    Ok(out)
}

fn need_linear(name: &str, w: &Exl3Weights, k: usize, n: usize) -> Result<(), ModelError> {
    if w.k == k && w.n == n {
        Ok(())
    } else {
        Err(ModelError::Config(format!("{name}: {} -> {} (the recipe needs {k} -> {n})", w.k, w.n)))
    }
}

fn claim_attn(s: &mut Staged, cfg: &MiniCpm5MoeConfig, p: &str, bytes: &mut usize) -> Result<AttnWeights, ModelError> {
    let ap = format!("{p}.self_attn");
    let q_proj = s.take_group(&format!("{ap}.q_proj"))?;
    let k_proj = s.take_group(&format!("{ap}.k_proj"))?;
    let v_proj = s.take_group(&format!("{ap}.v_proj"))?;
    let o_proj = s.take_group(&format!("{ap}.o_proj"))?;
    need_linear(&format!("{ap}.q_proj"), &q_proj, cfg.hidden, cfg.q_gate_rows())?;
    let kv = cfg.kv_heads * cfg.head_dim;
    need_linear(&format!("{ap}.k_proj"), &k_proj, cfg.hidden, kv)?;
    need_linear(&format!("{ap}.v_proj"), &v_proj, cfg.hidden, kv)?;
    need_linear(&format!("{ap}.o_proj"), &o_proj, cfg.heads * cfg.head_dim, cfg.hidden)?;
    let out = AttnWeights { q_proj, k_proj, v_proj, o_proj };
    *bytes += out.weight_bytes();
    Ok(out)
}

fn claim_dense(s: &mut Staged, cfg: &MiniCpm5MoeConfig, p: &str, bytes: &mut usize) -> Result<DenseMlpWeights, ModelError> {
    let mp = format!("{p}.mlp");
    let gate = s.take_group(&format!("{mp}.gate_proj"))?;
    let up = s.take_group(&format!("{mp}.up_proj"))?;
    let down = s.take_group(&format!("{mp}.down_proj"))?;
    need_linear(&format!("{mp}.gate_proj"), &gate, cfg.hidden, cfg.dense_intermediate)?;
    need_linear(&format!("{mp}.up_proj"), &up, cfg.hidden, cfg.dense_intermediate)?;
    need_linear(&format!("{mp}.down_proj"), &down, cfg.dense_intermediate, cfg.hidden)?;
    let out = DenseMlpWeights { gate, up, down };
    *bytes += out.weight_bytes();
    Ok(out)
}

fn claim_moe(s: &mut Staged, cfg: &MiniCpm5MoeConfig, p: &str, bytes: &mut usize) -> Result<MoeLayerStage, ModelError> {
    let mp = format!("{p}.mlp");
    let router = s.take(&format!("{mp}.gate.weight"))?;
    let router_bias = s.take(&format!("{mp}.gate.e_score_correction_bias"))?;
    let want_router = cfg.experts * cfg.hidden * 4;
    if router.bytes() != want_router || router_bias.bytes() != cfg.experts * 4 {
        return Err(ModelError::Config(format!(
            "{mp}.gate: fp32 router bytes {} + {} (the recipe needs {want_router} + {})",
            router.bytes(),
            router_bias.bytes(),
            cfg.experts * 4
        )));
    }
    *bytes += router.bytes() + router_bias.bytes();

    let sp = format!("{mp}.shared_experts");
    let sg = s.take_group(&format!("{sp}.gate_proj"))?;
    let su = s.take_group(&format!("{sp}.up_proj"))?;
    let sd = s.take_group(&format!("{sp}.down_proj"))?;
    let shared_inter = cfg.shared_intermediate();
    need_linear(&format!("{sp}.gate_proj"), &sg, cfg.hidden, shared_inter)?;
    need_linear(&format!("{sp}.up_proj"), &su, cfg.hidden, shared_inter)?;
    need_linear(&format!("{sp}.down_proj"), &sd, shared_inter, cfg.hidden)?;
    let shared_expert = SharedExpert::new(sg, su, sd, 0.0)?;
    *bytes += shared_expert.weight_bytes();

    let mut experts = Vec::with_capacity(cfg.experts);
    for e in 0..cfg.experts {
        let ep = format!("{mp}.experts.{e}");
        let gate = s.take_group(&format!("{ep}.gate_proj"))?;
        let up = s.take_group(&format!("{ep}.up_proj"))?;
        let down = s.take_group(&format!("{ep}.down_proj"))?;
        need_linear(&format!("{ep}.gate_proj"), &gate, cfg.hidden, cfg.moe_intermediate)?;
        need_linear(&format!("{ep}.up_proj"), &up, cfg.hidden, cfg.moe_intermediate)?;
        need_linear(&format!("{ep}.down_proj"), &down, cfg.moe_intermediate, cfg.hidden)?;
        *bytes += gate.weight_bytes() + up.weight_bytes() + down.weight_bytes();
        experts.push(RoutedExpert { gate, up, down });
    }
    Ok(MoeLayerStage { router, router_bias, shared_expert, experts })
}

fn claim_layer(s: &mut Staged, cfg: &MiniCpm5MoeConfig, i: usize, bytes: &mut usize) -> Result<LayerStage, ModelError> {
    let p = format!("model.layers.{i}");
    let input_norm = s.take(&format!("{p}.input_layernorm.weight"))?;
    let post_norm = s.take(&format!("{p}.post_attention_layernorm.weight"))?;
    if input_norm.bytes() != cfg.hidden * 2 || post_norm.bytes() != cfg.hidden * 2 {
        return Err(ModelError::Config(format!("{p}: a norm is not bf16 `[{}]`", cfg.hidden)));
    }
    *bytes += input_norm.bytes() + post_norm.bytes();
    let attn = claim_attn(s, cfg, &p, bytes)?;
    let ffn = if i < cfg.first_k_dense {
        FfnStage::Dense(Box::new(claim_dense(s, cfg, &p, bytes)?))
    } else {
        FfnStage::Moe(Box::new(claim_moe(s, cfg, &p, bytes)?))
    };
    Ok(LayerStage { input_norm, post_norm, attn, ffn })
}

impl MiniCpm5Weights {
    /// Scan, bind, upload and claim the pack in `dir`. The convenience path of device tests; the boot scans once and calls
    /// [`Self::load_from`].
    pub fn load(
        dir: &Path,
        cfg: &MiniCpm5MoeConfig,
        progress: impl FnMut(usize, usize),
    ) -> Result<(Self, LoadStats), ModelError> {
        let pack = Pack::open(dir)?;
        let map = WeightMap::from_checkpoint(&pack.ck, cfg).map_err(|errs| {
            let head: Vec<&str> = errs.iter().take(8).map(String::as_str).collect();
            ModelError::Config(format!("MiniCPM5-MoE pack: {} problems: {}", errs.len(), head.join("; ")))
        })?;
        Self::load_from(&pack, &map, cfg, progress)
    }

    /// Upload and claim a pack already scanned and bound.
    pub fn load_from(
        pack: &Pack,
        map: &WeightMap,
        cfg: &MiniCpm5MoeConfig,
        mut progress: impl FnMut(usize, usize),
    ) -> Result<(Self, LoadStats), ModelError> {
        let mut ctx = LoadCtx::from_env();
        let mut staged = stage(&mut ctx, pack, map)?;
        let mut payload = 0usize;

        let embed = staged.take("model.embed_tokens.weight")?;
        if embed.bytes() != cfg.vocab * cfg.hidden * 2 {
            return Err(ModelError::Config("model.embed_tokens.weight: not bf16 `[vocab, hidden]`".into()));
        }
        payload += embed.bytes();
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            layers.push(claim_layer(&mut staged, cfg, i, &mut payload)?);
            progress(i + 1, cfg.layers);
        }
        let final_norm = staged.take("model.norm.weight")?;
        if final_norm.bytes() != cfg.hidden * 2 {
            return Err(ModelError::Config("model.norm.weight: not bf16 `[hidden]`".into()));
        }
        payload += final_norm.bytes();
        let lm_head = staged.take_group("lm_head")?;
        need_linear("lm_head", &lm_head, cfg.hidden, cfg.vocab)?;
        payload += lm_head.weight_bytes();

        let left = staged.leftovers();
        if !left.is_empty() {
            let head: Vec<&str> = left.iter().take(8).map(String::as_str).collect();
            return Err(ModelError::Config(format!(
                "{} bound weights no MiniCPM5-MoE slot claims: {}",
                left.len(),
                head.join("; ")
            )));
        }

        let (arena_used, arena_reserved, arena_blocks) = ctx.arena_stats();
        // The loader's copies run here; buffers claimed above hold their weights only afterwards. ExpertLayer::new is
        // deliberately after this point: it copies the resident scale vectors into the prefill bank and must not read the
        // pipeline's still-empty arena buffers.
        let report = ctx.finish()?;
        let mut final_layers = Vec::with_capacity(layers.len());
        for layer in layers {
            let ffn = match layer.ffn {
                FfnStage::Dense(d) => FfnWeights::Dense(d),
                FfnStage::Moe(m) => {
                    let experts = ExpertLayer::new(m.experts, DIMS).map_err(|e| {
                        ModelError::Config(format!("routed experts: the device table or prefill bank cannot be built: {e}"))
                    })?;
                    FfnWeights::Moe(Box::new(MoeLayerWeights {
                        router: m.router,
                        router_bias: m.router_bias,
                        shared_expert: m.shared_expert,
                        experts,
                    }))
                }
            };
            final_layers.push(MiniCpm5Layer { input_norm: layer.input_norm, post_norm: layer.post_norm, attn: layer.attn, ffn });
        }
        let layers = final_layers;

        let mut auxiliary = 0usize;
        for layer in &layers {
            if let FfnWeights::Moe(m) = &layer.ffn {
                auxiliary += m.experts.auxiliary_bytes();
            }
        }
        let bytes = payload + auxiliary;
        Ok((
            Self {
                embed,
                layers,
                final_norm,
                lm_head,
                vocab: cfg.vocab,
                bytes,
                payload_bytes: payload,
                auxiliary_bytes: auxiliary,
            },
            LoadStats { report, arena_used, arena_reserved, arena_blocks },
        ))
    }

    /// Every EXL3 linear the forward runs, as `(name, K, N, bits)`: the shapes the boot's kernel gates check.
    pub fn linears(&self) -> Vec<(String, usize, usize, usize)> {
        let mut v = Vec::new();
        let mut add = |name: String, w: &Exl3Weights| v.push((name, w.k, w.n, w.bits));
        for (i, l) in self.layers.iter().enumerate() {
            let p = format!("model.layers.{i}");
            add(format!("{p}.self_attn.q_proj"), &l.attn.q_proj);
            add(format!("{p}.self_attn.k_proj"), &l.attn.k_proj);
            add(format!("{p}.self_attn.v_proj"), &l.attn.v_proj);
            add(format!("{p}.self_attn.o_proj"), &l.attn.o_proj);
            match &l.ffn {
                FfnWeights::Dense(d) => {
                    add(format!("{p}.mlp.gate_proj"), &d.gate);
                    add(format!("{p}.mlp.up_proj"), &d.up);
                    add(format!("{p}.mlp.down_proj"), &d.down);
                }
                FfnWeights::Moe(m) => {
                    let (sg, su, sd) = shared_expert_linears(&m.shared_expert);
                    add(format!("{p}.mlp.shared_experts.gate_proj"), sg);
                    add(format!("{p}.mlp.shared_experts.up_proj"), su);
                    add(format!("{p}.mlp.shared_experts.down_proj"), sd);
                    for (e, x) in m.experts.experts.iter().enumerate() {
                        add(format!("{p}.mlp.experts.{e}.gate_proj"), &x.gate);
                        add(format!("{p}.mlp.experts.{e}.up_proj"), &x.up);
                        add(format!("{p}.mlp.experts.{e}.down_proj"), &x.down);
                    }
                }
            }
        }
        add("lm_head".into(), &self.lm_head);
        v
    }

    /// Every canonical uploaded buffer under its checkpoint name. Runtime tables and duplicated prefill scale stacks are
    /// deliberately absent: they are derived device state, not pack payload.
    pub fn named_buffers(&self) -> Vec<(String, &DevBuf)> {
        let mut v = Vec::new();
        v.push(("model.embed_tokens.weight".to_string(), &self.embed));
        v.push(("model.norm.weight".to_string(), &self.final_norm));
        push_linear(&mut v, "lm_head".to_string(), &self.lm_head);
        for (i, l) in self.layers.iter().enumerate() {
            let p = format!("model.layers.{i}");
            v.push((format!("{p}.input_layernorm.weight"), &l.input_norm));
            v.push((format!("{p}.post_attention_layernorm.weight"), &l.post_norm));
            push_linear(&mut v, format!("{p}.self_attn.q_proj"), &l.attn.q_proj);
            push_linear(&mut v, format!("{p}.self_attn.k_proj"), &l.attn.k_proj);
            push_linear(&mut v, format!("{p}.self_attn.v_proj"), &l.attn.v_proj);
            push_linear(&mut v, format!("{p}.self_attn.o_proj"), &l.attn.o_proj);
            match &l.ffn {
                FfnWeights::Dense(d) => {
                    push_linear(&mut v, format!("{p}.mlp.gate_proj"), &d.gate);
                    push_linear(&mut v, format!("{p}.mlp.up_proj"), &d.up);
                    push_linear(&mut v, format!("{p}.mlp.down_proj"), &d.down);
                }
                FfnWeights::Moe(m) => {
                    v.push((format!("{p}.mlp.gate.weight"), &m.router));
                    v.push((format!("{p}.mlp.gate.e_score_correction_bias"), &m.router_bias));
                    let (sg, su, sd) = shared_expert_linears(&m.shared_expert);
                    push_linear(&mut v, format!("{p}.mlp.shared_experts.gate_proj"), sg);
                    push_linear(&mut v, format!("{p}.mlp.shared_experts.up_proj"), su);
                    push_linear(&mut v, format!("{p}.mlp.shared_experts.down_proj"), sd);
                    for (e, x) in m.experts.experts.iter().enumerate() {
                        push_linear(&mut v, format!("{p}.mlp.experts.{e}.gate_proj"), &x.gate);
                        push_linear(&mut v, format!("{p}.mlp.experts.{e}.up_proj"), &x.up);
                        push_linear(&mut v, format!("{p}.mlp.experts.{e}.down_proj"), &x.down);
                    }
                }
            }
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use crate::pack::Pack;
    use serde_json::{json, Map, Value};
    use std::io::Write;

    #[test]
    fn bf16_router_weight_widens_bit_exact_to_f32_on_load() {
        let dir = std::env::temp_dir().join(format!("rexl3-minicpm5-bf16-router-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Covers +0.0, positive/negative subnormals, small router weights, +-1.0, pi approx, and +-max finite BF16.
        let bf16_bits: [u16; 16] = [
            0x0000, 0x0001, 0x8001, 0x007f, 0x0080, 0x3c80, 0xbc80, 0x3e20, 0xbe20, 0x3f80, 0xbf80, 0x4049, 0xc2f6, 0x477f,
            0x7f7f, 0xff7f,
        ];
        let mut payload = Vec::with_capacity(bf16_bits.len() * 2);
        for bits in bf16_bits {
            payload.extend_from_slice(&bits.to_le_bytes());
        }
        let mut header = Map::new();
        header.insert(
            "model.layers.1.mlp.gate.weight".into(),
            json!({"dtype": "BF16", "shape": [2, 8], "data_offsets": [0, payload.len()]}),
        );
        let text = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut f = std::fs::File::create(dir.join("model.safetensors")).unwrap();
        f.write_all(&(text.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&text).unwrap();
        f.write_all(&payload).unwrap();
        drop(f);

        let pack = Pack::open(&dir).unwrap();
        // `stage` routes F32 slots (including BF16-stored mlp.gate.weight) through `LoadCtx::f32_plain(..., false)`,
        // which widens BF16 via `Pack::f32_from_bf16(..., false)`.
        let widened = pack.f32_from_bf16("model.layers.1.mlp.gate.weight", &[2, 8], false).unwrap();
        assert_eq!(widened.len(), bf16_bits.len());
        for (i, (&bits, &got)) in bf16_bits.iter().zip(widened.iter()).enumerate() {
            let want_bits = (bits as u32) << 16;
            assert_eq!(
                got.to_bits(),
                want_bits,
                "element {i} (bf16 0x{bits:04x}): got 0x{:08x}, want 0x{want_bits:08x}",
                got.to_bits()
            );
        }

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
