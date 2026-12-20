//! The dense ModelOpt FP8 / NVFP4 tensor layout of NVIDIA Nemotron 3.5 Decision 8B, for the quantizer's tools.
//!
//! The checkpoint's projection tensors are not REXL3 EXL3 blocks and are not the 32x32-E8M0 FP8 layout of
//! `gb_cuda::fp8_linear`. Their safetensors forms, as the published file holds them
//! (`testdata/nemotron_decision/model.safetensors.header.json`), are:
//!
//! - FP8: `<base>.weight` `F8_E4M3 [out, in]`, `<base>.weight_scale` scalar `F32`, and `<base>.input_scale` scalar `F32`;
//! - NVFP4: `<base>.weight` `U8 [out, in/2]` (two E2M1 codes a byte, even input in the low nibble),
//!   `<base>.weight_scale` `F8_E4M3 [out, in/16]`, `<base>.weight_scale_2` scalar `F32`, and `<base>.input_scale` scalar `F32`.
//!
//! This module names that layout per projection and decodes a projection to fp32 on the host: what a tool that reads
//! the checkpoint as a source needs (`crate::source`, `crate::lowp`). The serving loader is not here: it is
//! `gb_model::families::nemotron_decision::weights`, which checks the whole checkpoint as a closed world and keeps the
//! quantized values exactly, with the tensor scale and the activation quantizer's `input_scale` applied on the GEMM's
//! output. The two agree by construction: `decode_nvfp4_host` is `(e2m1 * block scale) * weight_scale_2`, the serving
//! loader keeps `e2m1 * block scale` and multiplies by `weight_scale_2` after the product.

use crate::lowp;
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    pub dtype: String,
    pub shape: Vec<usize>,
}

impl TensorSpec {
    pub fn new(dtype: &str, shape: &[usize]) -> Self {
        Self { dtype: dtype.into(), shape: shape.to_vec() }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ProjectionEncoding {
    /// Per-tensor-scaled E4M3 weight; activations are separately scaled by `input_scale` in the checkpoint format.
    Fp8 { weight_scale: f32, input_scale: f32 },
    /// E2M1 codes, one E4M3 scale per 16 inputs, one f32 tensor scale.
    Nvfp4 { weight_scale_2: f32, input_scale: f32 },
}

/// A validated dense projection entry. `weight_elems` is the logical element count of the `[out, in]` matrix, before
/// NVFP4's two-per-byte packing.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseProjection {
    pub base: String,
    pub output: usize,
    pub input: usize,
    pub encoding: ProjectionEncoding,
}

fn scalar(spec: Option<&TensorSpec>, name: &str) -> Result<(), String> {
    let spec = spec.ok_or_else(|| format!("{name}: missing scalar tensor"))?;
    if spec.dtype != "F32" || !spec.shape.is_empty() {
        return Err(format!("{name}: scalar must be F32 [], not {} {:?}", spec.dtype, spec.shape));
    }
    Ok(())
}

/// Validate the tensor schema of projection `base` (`model.layers.N.self_attn.q_proj`, ...). The scale values are
/// supplied by the caller because a safetensors index carries shapes, not values.
pub fn validate_projection(
    tensors: &BTreeMap<String, TensorSpec>,
    base: &str,
    weight_scale_scalar: f32,
    input_scale_scalar: f32,
) -> Result<DenseProjection, String> {
    if !weight_scale_scalar.is_finite()
        || weight_scale_scalar <= 0.0
        || !input_scale_scalar.is_finite()
        || input_scale_scalar <= 0.0
    {
        return Err(format!("{base}: weight/input scales must be finite and positive"));
    }
    let get = |suffix: &str| tensors.get(&format!("{base}.{suffix}"));
    let weight = get("weight").ok_or_else(|| format!("{base}.weight: missing"))?;
    scalar(get("input_scale"), &format!("{base}.input_scale"))?;
    match weight.dtype.as_str() {
        "F8_E4M3" => {
            scalar(get("weight_scale"), &format!("{base}.weight_scale"))?;
            let [out, input] = weight.shape.as_slice() else {
                return Err(format!("{base}.weight: FP8 shape {:?} is not [out, in]", weight.shape));
            };
            Ok(DenseProjection {
                base: base.into(),
                output: *out,
                input: *input,
                encoding: ProjectionEncoding::Fp8 { weight_scale: weight_scale_scalar, input_scale: input_scale_scalar },
            })
        }
        "U8" => {
            let ws = get("weight_scale").ok_or_else(|| format!("{base}.weight_scale: missing"))?;
            scalar(get("weight_scale_2"), &format!("{base}.weight_scale_2"))?;
            let [out, packed] = weight.shape.as_slice() else {
                return Err(format!("{base}.weight: NVFP4 shape {:?} is not [out, in/2]", weight.shape));
            };
            if ws.dtype != "F8_E4M3" || ws.shape.len() != 2 || ws.shape[0] != *out {
                return Err(format!(
                    "{base}.weight_scale: NVFP4 scales must be F8_E4M3 [out, in/16], not {} {:?}",
                    ws.dtype, ws.shape
                ));
            }
            let input = packed * 2;
            if input % 16 != 0 || ws.shape[1] != input / 16 {
                return Err(format!(
                    "{base}: NVFP4 input {input} is not a positive multiple of 16 matching scale shape {:?}",
                    ws.shape
                ));
            }
            Ok(DenseProjection {
                base: base.into(),
                output: *out,
                input,
                encoding: ProjectionEncoding::Nvfp4 { weight_scale_2: weight_scale_scalar, input_scale: input_scale_scalar },
            })
        }
        other => Err(format!("{base}.weight: dtype {other:?} is neither FP8 F8_E4M3 nor packed NVFP4 U8")),
    }
}

/// Host FP8 decode oracle: `out[i,j] = e4m3(weight[i,j]) * weight_scale`.
pub fn decode_fp8_host(weight: &[u8], weight_scale: f32, output: usize, input: usize) -> Result<Vec<f32>, String> {
    if weight.len() != output * input || !weight_scale.is_finite() || weight_scale <= 0.0 {
        return Err(format!("FP8 [{output}, {input}]: {} weight bytes or invalid scale", weight.len()));
    }
    Ok(weight.iter().map(|&b| lowp::e4m3fn(b) * weight_scale).collect())
}

/// Host NVFP4 decode oracle for one `[out, in]` matrix. `codes` is `[out, in/2]` bytes; `scales` is `[out, in/16]`
/// E4M3 bytes. The value is `(e2m1 * per-16 scale) * weight_scale_2`, exactly the order of [`lowp::nvfp4`].
pub fn decode_nvfp4_host(
    codes: &[u8],
    scales: &[u8],
    weight_scale_2: f32,
    output: usize,
    input: usize,
) -> Result<Vec<f32>, String> {
    lowp::nvfp4(codes, scales, weight_scale_2, output, input).map_err(|e| format!("{e:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fp8_entries(base: &str) -> BTreeMap<String, TensorSpec> {
        BTreeMap::from([
            (format!("{base}.weight"), TensorSpec::new("F8_E4M3", &[8, 16])),
            (format!("{base}.weight_scale"), TensorSpec::new("F32", &[])),
            (format!("{base}.input_scale"), TensorSpec::new("F32", &[])),
        ])
    }

    fn nvfp4_entries(base: &str) -> BTreeMap<String, TensorSpec> {
        BTreeMap::from([
            (format!("{base}.weight"), TensorSpec::new("U8", &[8, 8])),
            (format!("{base}.weight_scale"), TensorSpec::new("F8_E4M3", &[8, 1])),
            (format!("{base}.weight_scale_2"), TensorSpec::new("F32", &[])),
            (format!("{base}.input_scale"), TensorSpec::new("F32", &[])),
        ])
    }

    #[test]
    fn fp8_and_nvfp4_checkpoint_schemas_are_recognised_exactly() {
        let base = "model.layers.0.self_attn.q_proj";
        let p = validate_projection(&fp8_entries(base), base, 0.5, 0.25).unwrap();
        assert_eq!((p.output, p.input), (8, 16));
        assert_eq!(p.encoding, ProjectionEncoding::Fp8 { weight_scale: 0.5, input_scale: 0.25 });
        let p = validate_projection(&nvfp4_entries(base), base, 0.75, 0.25).unwrap();
        assert_eq!((p.output, p.input), (8, 16));
        assert_eq!(p.encoding, ProjectionEncoding::Nvfp4 { weight_scale_2: 0.75, input_scale: 0.25 });
    }

    #[test]
    fn malformed_quantized_projection_schemas_are_refused_by_name() {
        let base = "model.layers.0.mlp.gate_proj";
        let mut t = nvfp4_entries(base);
        t.get_mut(&format!("{base}.weight_scale")).unwrap().dtype = "U8".into();
        assert!(validate_projection(&t, base, 1.0, 1.0).unwrap_err().contains("F8_E4M3"));
        let mut t = fp8_entries(base);
        t.remove(&format!("{base}.input_scale"));
        assert!(validate_projection(&t, base, 1.0, 1.0).unwrap_err().contains("input_scale"));
    }

    /// Every projection of the published checkpoint validates: 99 FP8 and 139 NVFP4, 34 layers of 7.
    #[test]
    fn the_published_checkpoints_header_is_this_layout_for_every_projection() {
        let header: BTreeMap<String, serde_json::Value> =
            serde_json::from_str(include_str!("../../../testdata/nemotron_decision/model.safetensors.header.json")).unwrap();
        let tensors: BTreeMap<String, TensorSpec> = header
            .iter()
            .filter(|(name, _)| *name != "__metadata__")
            .map(|(name, v)| {
                let shape: Vec<usize> = v["shape"].as_array().unwrap().iter().map(|d| d.as_u64().unwrap() as usize).collect();
                (name.clone(), TensorSpec::new(v["dtype"].as_str().unwrap(), &shape))
            })
            .collect();
        let (mut fp8, mut nvfp4) = (0, 0);
        for layer in 0..34 {
            for (projection, output, input) in [
                ("self_attn.q_proj", 4096, 4096),
                ("self_attn.k_proj", 1024, 4096),
                ("self_attn.v_proj", 1024, 4096),
                ("self_attn.o_proj", 4096, 4096),
                ("mlp.gate_proj", 14336, 4096),
                ("mlp.up_proj", 14336, 4096),
                ("mlp.down_proj", 4096, 14336),
            ] {
                let base = format!("model.layers.{layer}.{projection}");
                let p = validate_projection(&tensors, &base, 1.0, 1.0).unwrap_or_else(|e| panic!("{e}"));
                assert_eq!((p.output, p.input), (output, input), "{base}");
                match p.encoding {
                    ProjectionEncoding::Fp8 { .. } => fp8 += 1,
                    ProjectionEncoding::Nvfp4 { .. } => nvfp4 += 1,
                }
            }
        }
        assert_eq!((fp8, nvfp4), (99, 139));
        // the embedding and the head are BF16: not a quantized projection, and refused as one by name
        assert!(validate_projection(&tensors, "lm_head", 1.0, 1.0).unwrap_err().contains("input_scale"));
    }

    #[test]
    fn host_decoders_expose_the_kernel_oracle_layout() {
        // e4m3 0x38 is 1.0 and 0xb8 is -1.0.
        assert_eq!(decode_fp8_host(&[0x38, 0xb8], 0.5, 1, 2).unwrap(), vec![0.5, -0.5]);
        // one NVFP4 block of 16, all code 1 (0.5), per-block e4m3 scale 1.0 and tensor scale 2.0.
        let v = decode_nvfp4_host(&[0x11; 8], &[0x38], 2.0, 1, 16).unwrap();
        assert_eq!(v, vec![1.0; 16]);
    }
}
