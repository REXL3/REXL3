//! One routed expert of a MoE layer, read from the layer's two stacked tensors.
//!
//! `mlp.experts.gate_up_proj` is `[experts, 2 * inter, latent]`: expert e's output rows `0..inter` are its gate
//! projection and rows `inter..2 * inter` its up projection (the model splits the product in two along the output).
//! `mlp.experts.down_proj` is `[experts, latent, inter]`. Each read is one contiguous run of the shard.

use super::roles::Geometry;
use crate::source::Source;
use std::io;

/// A weight in the quantizer's orientation: `w[i * n + o]` with `k` inputs and `n` outputs (the transpose of the
/// stored `[out, in]`).
#[derive(Clone, Debug, PartialEq)]
pub struct Linear {
    pub k: usize,
    pub n: usize,
    pub w: Vec<f32>,
}

impl Linear {
    /// From `[out, in]` row-major values.
    ///
    /// # Panics
    /// If `v` does not hold `out * inp` values. [`read_expert`] checks the lengths it passes against the config first.
    pub fn from_out_in(v: &[f32], out: usize, inp: usize) -> Linear {
        assert_eq!(v.len(), out * inp, "a [out, in] weight of the wrong size");
        let mut w = vec![0f32; v.len()];
        for o in 0..out {
            let row = &v[o * inp..(o + 1) * inp];
            for (i, x) in row.iter().enumerate() {
                w[i * out + o] = *x;
            }
        }
        Linear { k: inp, n: out, w }
    }
}

pub struct Expert {
    pub gate: Linear,
    pub up: Linear,
    pub down: Linear,
}

pub fn gate_up_name(layer: usize) -> String {
    format!("model.layers.{layer}.mlp.experts.gate_up_proj")
}

pub fn down_name(layer: usize) -> String {
    format!("model.layers.{layer}.mlp.experts.down_proj")
}

fn bad(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// Checks the two stacked tensors of `layer` against the geometry before any expert is read.
pub fn check_layer(src: &Source, layer: usize, g: &Geometry) -> io::Result<()> {
    if layer >= g.layers() || !g.moe[layer] {
        return Err(bad(format!("layer {layer} has no routed experts")));
    }
    let want = [
        (gate_up_name(layer), vec![g.experts, 2 * g.expert_inter, g.latent]),
        (down_name(layer), vec![g.experts, g.latent, g.expert_inter]),
    ];
    for (name, shape) in want {
        match src.shape(&name) {
            Some(s) if s == shape.as_slice() => {}
            Some(s) => return Err(bad(format!("{name}: is {s:?}, the config implies {shape:?}"))),
            None => return Err(bad(format!("{name}: not in {}", src.dir.display()))),
        }
    }
    Ok(())
}

/// Reads expert `e` of `layer`. Call [`check_layer`] once first.
pub fn read_expert(src: &Source, layer: usize, e: usize, g: &Geometry) -> io::Result<Expert> {
    if e >= g.experts {
        return Err(bad(format!("expert {e} of {}", g.experts)));
    }
    let (inter, latent) = (g.expert_inter, g.latent);
    let gu = src.raw_rows(&gate_up_name(layer), e, 1)?.to_f32()?;
    let dn = src.raw_rows(&down_name(layer), e, 1)?.to_f32()?;
    if gu.len() != 2 * inter * latent || dn.len() != latent * inter {
        return Err(bad(format!("layer {layer} expert {e}: the stacked tensors do not hold the config's shapes")));
    }
    Ok(Expert {
        gate: Linear::from_out_in(&gu[..inter * latent], inter, latent),
        up: Linear::from_out_in(&gu[inter * latent..], inter, latent),
        down: Linear::from_out_in(&dn, latent, inter),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stored_weight_is_transposed_into_the_quantizer_orientation() {
        // [out = 2, in = 3]
        let l = Linear::from_out_in(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3);
        assert_eq!((l.k, l.n), (3, 2));
        assert_eq!(l.w, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }
}
