//! Mistral 5 Flash (`NemoChonk-Flash-422B-A24B`) configuration and memory model.

use crate::family::{Ffn, IndexerMode, LayerSpec, MemorySource, Mixer, Residual};
use crate::memory::MemoryOptions;
use gb_sched::{KvLayerClass, KvLayout, KvPlane, MemoryError, MemoryModel, MemoryProfile, StepShape, VisionMemory};
use serde_json::Value;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockKind {
    /// Pure Gated Delta Product (`M`).
    Gdp,
    /// Pure Dense FFN (`-`).
    DenseFfn,
    /// Sparse-MQA (`*`) + Shortcut Latent MoE + Shared Expert (`*E`).
    MqaShortcutMoe,
    /// GDP (`M`) + Shortcut Latent MoE + Shared Expert (`ME`).
    GdpShortcutMoe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockDesc {
    /// Index into `layers.{layer_idx}.*` in safetensors.
    pub layer_idx: usize,
    pub kind: BlockKind,
    /// Index into the GDP state array (0..n_gdp) if this block has GDP.
    pub gdp_idx: Option<usize>,
    /// Index into the MQA KV cache array (0..n_mqa) if this block has Sparse-MQA.
    pub mqa_idx: Option<usize>,
    /// Index into the MoE layer array (0..n_moe) if this block has Shortcut MoE.
    pub moe_idx: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct Mistral5Config {
    pub dim: usize,
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub norm_eps: f32,
    pub max_position_embeddings: usize,
    pub clamped_relu2_scale: f32,
    // Wide residual
    pub num_residuals: usize,
    pub max_forget: f32,
    // GDP
    pub gdp_n_heads: usize,
    pub gdp_qk_dim: usize,
    pub gdp_v_dim: usize,
    pub gdp_conv_k: usize,
    pub gdp_householder: usize,
    // DSA Indexer
    pub dsa_topk: usize,
    pub dsa_n_heads: usize,
    pub dsa_head_dim: usize,
    pub dsa_norm_eps: f32,
    // Shortcut Latent MoE
    pub num_experts: usize,
    pub top_k: usize,
    pub routed_scale: f32,
    pub expert_hidden_dim: usize,
    pub expert_latent_dim: usize,
    pub shared_hidden_dim: usize,
    // Parsed hybrid blocks
    pub pattern: String,
    pub blocks: Vec<BlockDesc>,
    pub n_gdp: usize,
    pub n_mqa: usize,
    pub n_moe: usize,
    pub layers: Vec<LayerSpec>,
}

impl Mistral5Config {
    /// Parse from `params.json` (preferred, Mistral native) or `config.json` in `dir`.
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let params_path = dir.join("params.json");
        let cfg_path = dir.join("config.json");
        let v: Value = if params_path.is_file() {
            let text = std::fs::read_to_string(&params_path).map_err(|e| format!("reading {}: {e}", params_path.display()))?;
            serde_json::from_str(&text).map_err(|e| format!("parsing {}: {e}", params_path.display()))?
        } else if cfg_path.is_file() {
            let text = std::fs::read_to_string(&cfg_path).map_err(|e| format!("reading {}: {e}", cfg_path.display()))?;
            serde_json::from_str(&text).map_err(|e| format!("parsing {}: {e}", cfg_path.display()))?
        } else {
            return Err(format!("neither params.json nor config.json found in {}", dir.display()));
        };
        Self::from_json(&v)
    }

    pub fn from_json(v: &Value) -> Result<Self, String> {
        let root = v.get("text_config").unwrap_or(v);
        let u = |k: &str, alt: Option<&str>, def: Option<usize>| -> Result<usize, String> {
            if let Some(x) = root.get(k).and_then(Value::as_u64) {
                return Ok(x as usize);
            }
            if let Some(a) = alt {
                if let Some(x) = root.get(a).and_then(Value::as_u64) {
                    return Ok(x as usize);
                }
            }
            def.ok_or_else(|| format!("mistral5 config missing `{k}`"))
        };

        let dim = u("dim", Some("hidden_size"), None)?;
        let hidden_dim = u("hidden_dim", Some("intermediate_size"), None)?;
        let vocab_size = u("vocab_size", None, None)?;
        let n_heads = u("n_heads", Some("num_attention_heads"), Some(32))?;
        let n_kv_heads = u("n_kv_heads", Some("num_key_value_heads"), Some(1))?;
        let head_dim = u("head_dim", None, Some(256))?;
        let norm_eps = root.get("norm_eps").or_else(|| root.get("rms_norm_eps")).and_then(Value::as_f64).unwrap_or(1e-5) as f32;
        let max_position_embeddings = u("max_position_embeddings", None, Some(1_048_576))?;
        let clamped_relu2_scale = root.get("squared_relu_tanh_clamp_scale").and_then(Value::as_f64).unwrap_or(16.0) as f32;

        let wr = root.get("residual").and_then(|r| r.get("wide_residual"));
        let num_residuals = wr.and_then(|w| w.get("num_residuals")).and_then(Value::as_u64).unwrap_or(3) as usize;
        let max_forget =
            wr.and_then(|w| w.get("retention")).and_then(|r| r.get("max_forget")).and_then(Value::as_f64).unwrap_or(0.1) as f32;

        let gdp = root.get("gdp");
        let gdp_n_heads = gdp.and_then(|g| g.get("n_qk_heads")).and_then(Value::as_u64).unwrap_or(40) as usize;
        let gdp_qk_dim = gdp.and_then(|g| g.get("qk_head_dim")).and_then(Value::as_u64).unwrap_or(128) as usize;
        let gdp_v_dim = gdp.and_then(|g| g.get("v_head_dim")).and_then(Value::as_u64).unwrap_or(64) as usize;
        let gdp_conv_k = gdp.and_then(|g| g.get("conv_kernel_size")).and_then(Value::as_u64).unwrap_or(4) as usize;
        let gdp_householder = gdp.and_then(|g| g.get("num_householder")).and_then(Value::as_u64).unwrap_or(3) as usize;

        let dsa = root.get("dsa");
        let dsa_topk = dsa.and_then(|d| d.get("topk")).and_then(Value::as_u64).unwrap_or(2048) as usize;
        let dsa_n_heads = dsa.and_then(|d| d.get("n_heads")).and_then(Value::as_u64).unwrap_or(8) as usize;
        let dsa_head_dim = dsa.and_then(|d| d.get("head_dim")).and_then(Value::as_u64).unwrap_or(128) as usize;
        let dsa_norm_eps = dsa.and_then(|d| d.get("norm_eps")).and_then(Value::as_f64).unwrap_or(1e-6) as f32;

        let moe = root.get("moe");
        let num_experts = moe.and_then(|m| m.get("num_experts")).and_then(Value::as_u64).unwrap_or(512) as usize;
        let top_k = moe.and_then(|m| m.get("num_experts_per_tok")).and_then(Value::as_u64).unwrap_or(10) as usize;
        let routed_scale = moe.and_then(|m| m.get("routed_scale")).and_then(Value::as_f64).unwrap_or(3.16) as f32;
        let expert_hidden_dim = moe.and_then(|m| m.get("expert_hidden_dim")).and_then(Value::as_u64).unwrap_or(7168) as usize;
        let expert_latent_dim = moe.and_then(|m| m.get("expert_latent_dim")).and_then(Value::as_u64).unwrap_or(1536) as usize;
        let shared_hidden_dim = expert_hidden_dim;

        let pattern = root
            .get("hybrid_layer_pattern")
            .and_then(Value::as_str)
            .ok_or_else(|| "mistral5 config missing `hybrid_layer_pattern`".to_string())?
            .to_string();

        // Parse shortcut_moe_pos1 blocks from hybrid_layer_pattern:
        // '*E' -> MqaShortcutMoe, 'ME' -> GdpShortcutMoe, 'M' -> Gdp, '-' -> DenseFfn
        let bytes = pattern.as_bytes();
        let mut blocks = Vec::new();
        let mut layers = Vec::new();
        let (mut i, mut n_gdp, mut n_mqa, mut n_moe) = (0usize, 0usize, 0usize, 0usize);
        while i < bytes.len() {
            let c = bytes[i] as char;
            let next = bytes.get(i + 1).copied().map(|b| b as char);
            match (c, next) {
                ('*', Some('E')) => {
                    blocks.push(BlockDesc {
                        layer_idx: i,
                        kind: BlockKind::MqaShortcutMoe,
                        gdp_idx: None,
                        mqa_idx: Some(n_mqa),
                        moe_idx: Some(n_moe),
                    });
                    layers.push(LayerSpec {
                        mixer: Mixer::MlaDsa { indexer: IndexerMode::Full },
                        ffn: Ffn::LatentMoeRelu2,
                        residual: Residual::Mhc { streams: num_residuals },
                    });
                    n_mqa += 1;
                    n_moe += 1;
                    i += 2;
                }
                ('M', Some('E')) => {
                    blocks.push(BlockDesc {
                        layer_idx: i,
                        kind: BlockKind::GdpShortcutMoe,
                        gdp_idx: Some(n_gdp),
                        mqa_idx: None,
                        moe_idx: Some(n_moe),
                    });
                    layers.push(LayerSpec {
                        mixer: Mixer::Gdn,
                        ffn: Ffn::LatentMoeRelu2,
                        residual: Residual::Mhc { streams: num_residuals },
                    });
                    n_gdp += 1;
                    n_moe += 1;
                    i += 2;
                }
                ('M', _) => {
                    blocks.push(BlockDesc {
                        layer_idx: i,
                        kind: BlockKind::Gdp,
                        gdp_idx: Some(n_gdp),
                        mqa_idx: None,
                        moe_idx: None,
                    });
                    layers.push(LayerSpec {
                        mixer: Mixer::Gdn,
                        ffn: Ffn::None,
                        residual: Residual::Mhc { streams: num_residuals },
                    });
                    n_gdp += 1;
                    i += 1;
                }
                ('-', _) => {
                    blocks.push(BlockDesc {
                        layer_idx: i,
                        kind: BlockKind::DenseFfn,
                        gdp_idx: None,
                        mqa_idx: None,
                        moe_idx: None,
                    });
                    layers.push(LayerSpec {
                        mixer: Mixer::None,
                        ffn: Ffn::Dense,
                        residual: Residual::Mhc { streams: num_residuals },
                    });
                    i += 1;
                }
                _ => return Err(format!("mistral5: unexpected hybrid_layer_pattern char `{c}` at index {i}")),
            }
        }

        if dim != 5632 || num_experts != 512 || top_k != 10 || expert_latent_dim != 1536 || expert_hidden_dim != 7168 {
            return Err(format!(
                "mistral5: unsupported shape dim={dim} experts={num_experts} top_k={top_k} latent={expert_latent_dim} inter={expert_hidden_dim}"
            ));
        }
        if n_kv_heads != 1 || n_heads != 32 || head_dim != 256 {
            return Err(format!("mistral5: unsupported MQA shape n_heads={n_heads} n_kv_heads={n_kv_heads} head_dim={head_dim}"));
        }
        if gdp_n_heads != 40 || gdp_qk_dim != 128 || gdp_v_dim != 64 || gdp_conv_k != 4 || gdp_householder != 3 {
            return Err(format!("mistral5: unsupported GDP shape heads={gdp_n_heads} qk={gdp_qk_dim} v={gdp_v_dim} k={gdp_conv_k} h={gdp_householder}"));
        }

        Ok(Self {
            dim,
            hidden_dim,
            vocab_size,
            n_heads,
            n_kv_heads,
            head_dim,
            norm_eps,
            max_position_embeddings,
            clamped_relu2_scale,
            num_residuals,
            max_forget,
            gdp_n_heads,
            gdp_qk_dim,
            gdp_v_dim,
            gdp_conv_k,
            gdp_householder,
            dsa_topk,
            dsa_n_heads,
            dsa_head_dim,
            dsa_norm_eps,
            num_experts,
            top_k,
            routed_scale,
            expert_hidden_dim,
            expert_latent_dim,
            shared_hidden_dim,
            pattern,
            blocks,
            n_gdp,
            n_mqa,
            n_moe,
            layers,
        })
    }

    /// Bytes of GDP recurrent + conv state per slot across all `n_gdp` layers.
    pub fn gdp_state_bytes_per_slot(&self) -> u64 {
        let rec = (self.gdp_n_heads * self.gdp_v_dim * self.gdp_qk_dim * 4) as u64; // 40*64*128*4 = 1.31 MB
        let q_ch = self.gdp_n_heads * self.gdp_qk_dim;
        let k_ch = self.gdp_n_heads * self.gdp_householder * self.gdp_qk_dim;
        let v_ch = self.gdp_n_heads * self.gdp_householder * self.gdp_v_dim;
        let conv = ((q_ch + k_ch + v_ch) * (self.gdp_conv_k - 1) * 2) as u64;
        (self.n_gdp as u64) * (rec + conv)
    }

    /// Bytes of Sparse-MQA KV + DSA indexer K cache per token across all `n_mqa` layers.
    pub fn kv_bytes_per_token(&self) -> u64 {
        let per_layer = (2 * self.head_dim + self.dsa_head_dim) as u64 * 2; // K[256] + V[256] + idx_K[128] in BF16 = 1280 B
        (self.n_mqa as u64) * per_layer
    }
}

pub struct Mistral5MemorySource(pub Mistral5Config);

impl MemoryModel for Mistral5Config {
    fn family(&self) -> &str {
        "mistral5_flash"
    }

    fn kv_layout(&self) -> KvLayout {
        KvLayout::new().with(KvLayerClass {
            name: "sparse_mqa_dsa",
            layers: self.n_mqa as u64,
            planes: vec![
                KvPlane::per_token("k", self.head_dim as u64, 2),
                KvPlane::per_token("v", self.head_dim as u64, 2),
                KvPlane::per_token("idx_k", self.dsa_head_dim as u64, 2),
            ],
        })
    }

    fn recurrent_layers(&self) -> u64 {
        self.n_gdp as u64
    }

    fn state_bytes_per_seq(&self) -> u64 {
        self.gdp_state_bytes_per_slot()
    }

    fn window_record_bytes_per_row(&self) -> u64 {
        // No speculative rollback history yet; 1 byte floor keeps MemoryProfile validation happy.
        4096
    }

    fn scratch_bytes(&self, rows: u64) -> u64 {
        // Wide streams + GDP projections + MQA + MoE scratch + FP32 logits
        let per_row = (self.dim * self.num_residuals * 2
            + self.hidden_dim * 2
            + self.vocab_size * 4
            + self.top_k * self.expert_hidden_dim * 4 * 9) as u64;
        rows.saturating_mul(per_row).max(256 << 20)
    }

    fn activation_reserve(&self) -> u64 {
        1 << 30
    }

    fn drafter_state_bytes_per_slot(&self) -> u64 {
        0
    }

    fn vision(&self) -> Option<VisionMemory> {
        None
    }
}

impl MemorySource for Mistral5MemorySource {
    fn profile(&self, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
        let shape = StepShape {
            page_tokens: 16,
            window_rows: opts.window_rows as u64,
            scratch_rows: opts.prefill_rows.max(opts.window_rows) as u64,
        };
        MemoryProfile::new(&self.0, shape)
    }
}
