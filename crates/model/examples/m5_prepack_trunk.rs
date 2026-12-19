//! Pre-pack Mistral 5 Flash text-only BF16 trunk shards (`trunk-*.safetensors`) into a single
//! compact `trunk-text-mxfp8.safetensors` (~20.4 GB vs 42.6 GB full multimodal+MTP BF16),
//! using REXL3's exact `gb_cuda::fp8_linear::pack_bf16` so GPU load is bit-identical.
//!
//! Usage: m5_prepack_trunk <src_dir_with_trunk_shards> <out_safetensors_path>

use gb_cuda::fp8_linear::pack_bf16;
use gb_exl3::checkpoint::read_header;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::Instant;

fn is_unused_for_text(k: &str) -> bool {
    k.starts_with("mtp_")
        || k.starts_with("vision_")
        || k.starts_with("patch_merger.")
        || k.starts_with("pre_mm_projector_norm.")
        || k.contains(".experts.")
}

fn should_fp8_pack(k: &str, shape: &[usize]) -> bool {
    if shape.len() != 2 || shape[0] % 32 != 0 || shape[1] % 32 != 0 {
        return false;
    }
    if k == "tok_embeddings.weight" || k == "output.weight" {
        return false;
    }
    if k.ends_with(".gate.weight")
        || k.ends_with(".w_beta.weight")
        || k.ends_with(".w_decay.weight")
        || k.ends_with(".weights_proj.weight")
    {
        return false;
    }
    true
}

struct OutTensor {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("Usage: {} <src_trunk_dir> <out_file.safetensors>", args[0]);
        std::process::exit(2);
    }
    let src = Path::new(&args[1]);
    let dst = Path::new(&args[2]);
    let t0 = Instant::now();

    let mut shards = Vec::new();
    for entry in fs::read_dir(src)? {
        let p = entry?.path();
        if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
            if name.starts_with("trunk-") && name.ends_with(".safetensors") {
                shards.push(p);
            }
        }
    }
    shards.sort();
    eprintln!("Found {} trunk shards in {}", shards.len(), src.display());

    let mut outs: Vec<OutTensor> = Vec::new();
    let (mut n_fp8, mut n_raw, mut total_bytes) = (0usize, 0usize, 0u64);

    for shard in &shards {
        let (hdr_len, hdr) = read_header(shard)?;
        let data_base = 8 + hdr_len;
        let mut f = File::open(shard)?;
        for (name, val) in hdr {
            if name == "__metadata__" || is_unused_for_text(&name) {
                continue;
            }
            let dtype = val["dtype"].as_str().ok_or("missing dtype")?.to_string();
            let shape: Vec<usize> =
                val["shape"].as_array().ok_or("missing shape")?.iter().map(|x| x.as_u64().unwrap() as usize).collect();
            let offs = val["data_offsets"].as_array().ok_or("missing data_offsets")?;
            let lo = offs[0].as_u64().unwrap();
            let hi = offs[1].as_u64().unwrap();
            let mut raw = vec![0u8; (hi - lo) as usize];
            f.seek(SeekFrom::Start(data_base + lo))?;
            f.read_exact(&mut raw)?;

            if should_fp8_pack(&name, &shape) {
                let (n, k) = (shape[0], shape[1]);
                let (w, s) = pack_bf16(n, k, &raw).map_err(|fe| format!("pack_bf16 {name} [{n},{k}]: {fe}"))?;
                total_bytes += (w.len() + s.len()) as u64;
                outs.push(OutTensor { name: format!("{name}.fp8"), dtype: "U8".to_string(), shape: vec![n, k], bytes: w });
                outs.push(OutTensor {
                    name: format!("{name}.fp8_scale"),
                    dtype: "U8".to_string(),
                    shape: vec![n / 32, k / 32],
                    bytes: s,
                });
                n_fp8 += 1;
            } else {
                total_bytes += raw.len() as u64;
                outs.push(OutTensor { name, dtype, shape, bytes: raw });
                n_raw += 1;
            }
        }
        eprintln!(
            "done {} -> fp8={} raw={} size={:.2} GB elapsed={:.1}s",
            shard.file_name().unwrap().to_string_lossy(),
            n_fp8,
            n_raw,
            total_bytes as f64 / 1e9,
            t0.elapsed().as_secs_f64()
        );
    }

    let mut hdr: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    let mut offset = 0usize;
    for t in &outs {
        let end = offset + t.bytes.len();
        hdr.insert(
            t.name.clone(),
            serde_json::json!({
                "dtype": t.dtype,
                "shape": t.shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }
    let mut hdr_bytes = serde_json::to_vec(&hdr)?;
    while hdr_bytes.len() % 8 != 0 {
        hdr_bytes.push(b' ');
    }

    let tmp = dst.with_extension("safetensors.tmp");
    {
        let mut f = BufWriter::with_capacity(16 << 20, File::create(&tmp)?);
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
        f.write_all(&hdr_bytes)?;
        for t in &outs {
            f.write_all(&t.bytes)?;
        }
        f.flush()?;
    }
    fs::rename(&tmp, dst)?;
    eprintln!(
        "WROTE {} ({:.2} GB, {} tensors) in {:.1}s",
        dst.display(),
        (8 + hdr_bytes.len() + offset) as f64 / 1e9,
        outs.len(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
