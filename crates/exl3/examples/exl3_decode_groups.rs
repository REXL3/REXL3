//! Decodes EXL3 groups of a pack to fp32 with the host decoder (`gb_exl3::decode_weight`), for reference forwards that
//! substitute a pack's decoded weights (tools/quant_attribution). CPU only; reads the pack, writes only OUT_DIR.
//!
//! ```text
//! cargo run --release -p gb-exl3 --example exl3_decode_groups -- PACK_DIR OUT_DIR [--prefix P]... [--exclude S]...
//!     [--index-range LO HI] [--threads N]
//! ```
//! A group is decoded when its name starts with one of the `--prefix`es (all groups when none is given), contains none of
//! the `--exclude` substrings, and, with `--index-range`, when the number right after its matching prefix (an expert index:
//! `model.layers.3.mlp.experts.17.gate_proj` with prefix `model.layers.3.mlp.experts.`) lies in [LO, HI).
//! OUT_DIR/<group>.f32: raw little-endian fp32 `[in, out]` (K x N, row-major); OUT_DIR/<group>.bias.f32 for a group with a
//! bias; OUT_DIR/groups.json: {group: [K, N, has_bias]}.
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let usage = "usage: exl3_decode_groups PACK_DIR OUT_DIR [--prefix P]... [--exclude S]... [--index-range LO HI] [--threads N]";
    if a.len() < 3 {
        return Err(usage.into());
    }
    let (pack, out) = (Path::new(&a[1]), Path::new(&a[2]));
    let (mut prefixes, mut excludes, mut range, mut threads) = (Vec::new(), Vec::new(), None, 8usize);
    let mut i = 3;
    while i < a.len() {
        match a[i].as_str() {
            "--prefix" => {
                prefixes.push(a.get(i + 1).ok_or(usage)?.clone());
                i += 2;
            }
            "--exclude" => {
                excludes.push(a.get(i + 1).ok_or(usage)?.clone());
                i += 2;
            }
            "--index-range" => {
                range = Some((a.get(i + 1).ok_or(usage)?.parse::<usize>()?, a.get(i + 2).ok_or(usage)?.parse::<usize>()?));
                i += 3;
            }
            "--threads" => {
                threads = a.get(i + 1).ok_or(usage)?.parse()?;
                i += 2;
            }
            other => return Err(format!("unknown argument {other}; {usage}").into()),
        }
    }
    let ck = gb_exl3::checkpoint::scan(pack, true)?;
    let keys: Vec<String> = ck.groups.keys().filter(|k| selected(k, &prefixes, &excludes, range)).cloned().collect();
    std::fs::create_dir_all(out)?;
    eprintln!("{} of {} groups in {}", keys.len(), ck.groups.len(), pack.display());
    let meta = std::sync::Mutex::new(serde_json::Map::new());
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(key) = keys.get(i) else { break };
                let lg = ck.load_group(key).unwrap_or_else(|err| panic!("{key}: {err}"));
                let table = gb_exl3::codebook(lg.group.codebook);
                let w = gb_exl3::decode_weight(&lg.trellis, lg.kt, lg.nt, lg.group.bits, &table, &lg.suh, &lg.svh);
                let bytes: Vec<u8> = w.iter().flat_map(|v| (*v as f32).to_le_bytes()).collect();
                std::fs::write(out.join(format!("{key}.f32")), bytes).unwrap_or_else(|err| panic!("{key}: {err}"));
                if let Some(b) = &lg.bias {
                    let bb: Vec<u8> = b.iter().flat_map(|v| (*v as f32).to_le_bytes()).collect();
                    std::fs::write(out.join(format!("{key}.bias.f32")), bb).unwrap_or_else(|err| panic!("{key}: {err}"));
                }
                meta.lock().unwrap().insert(key.clone(), serde_json::json!([lg.kt * 16, lg.nt * 16, lg.bias.is_some()]));
            });
        }
    });
    let meta = serde_json::Value::Object(meta.into_inner().unwrap());
    std::fs::write(out.join("groups.json"), serde_json::to_string_pretty(&meta)?)?;
    Ok(())
}

/// Whether a group is decoded (see the module comment).
fn selected(key: &str, prefixes: &[String], excludes: &[String], range: Option<(usize, usize)>) -> bool {
    if excludes.iter().any(|x| key.contains(x.as_str())) {
        return false;
    }
    if prefixes.is_empty() {
        return range.is_none();
    }
    prefixes.iter().any(|p| match key.strip_prefix(p.as_str()) {
        None => false,
        Some(rest) => match range {
            None => true,
            Some((lo, hi)) => rest.split(".").next().and_then(|n| n.parse::<usize>().ok()).is_some_and(|n| n >= lo && n < hi),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::selected;

    #[test]
    fn selection_by_prefix_exclude_and_index_range() {
        let p = vec!["model.layers.3.mlp.experts.".to_string()];
        assert!(selected("model.layers.3.mlp.experts.17.gate_proj", &p, &[], Some((0, 64))));
        assert!(!selected("model.layers.3.mlp.experts.64.gate_proj", &p, &[], Some((0, 64))));
        assert!(!selected("model.layers.30.mlp.experts.1.gate_proj", &p, &[], None));
        let l = vec!["model.layers.3.".to_string()];
        let x = vec![".mlp.experts.".to_string()];
        assert!(selected("model.layers.3.self_attn.o_proj", &l, &x, None));
        assert!(!selected("model.layers.3.mlp.experts.0.down_proj", &l, &x, None));
        assert!(selected("lm_head", &[], &[], None));
        assert!(!selected("lm_head", &[], &[], Some((0, 1))));
    }
}
