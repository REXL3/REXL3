//! Tokenizer access (`actual-computer/toks` v0.3.2 C + NEON/AVX2 assembly fast path with `tokenizers` fallback)
//! and incremental detokenization.
#![allow(unsafe_code)]

use crate::api::ApiError;
use crate::budget::{TokenizerCharge, TokenizerGate};
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use tokenizers::Tokenizer;

#[allow(non_camel_case_types, dead_code)]
mod ffi {
    use super::{c_char, c_void};

    pub const TOKS_TIER_AUTO: u32 = 0;
    pub const TOKS_ADDED_ALL: u32 = 0;
    pub const TOKS_ADDED_NONE: u32 = 2;
    pub const TOKS_NO_POSTPROCESS: u32 = 4;
    pub const TOKS_NO_TRUNCATE: u32 = 16;
    pub const TOKS_NO_PAD: u32 = 32;
    pub const TOKS_SKIP_SPECIAL: u32 = 1;
    pub const TOKS_SCRATCH_MEMO_SET: u32 = 1 << 20;

    pub const fn toks_scratch_memo_mib(m: u32) -> u32 {
        TOKS_SCRATCH_MEMO_SET | (m & 0xFFF)
    }

    pub const fn toks_scratch_cache_mib(n: u32) -> u32 {
        (n & 0xFF) << 12
    }

    #[repr(C)]
    pub struct toks_ctx {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct toks_par {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct toks_diag {
        pub code: i64,
        pub what: [c_char; 248],
    }

    #[repr(C)]
    pub struct toks_load_opts {
        pub size: u32,
        pub tier: u32,
        pub flags: u32,
        pub rsv: u32,
        pub diag: *mut toks_diag,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct toks_stream {
        pub opaque: [u64; 8],
    }

    #[repr(C)]
    pub struct toks_info {
        pub size: u32,
        pub abi_major: u32,
        pub abi_minor: u32,
        pub algorithm: u32,
        pub tier: u32,
        pub n_ids: u32,
        pub n_added: u32,
        pub paths: u32,
        pub cpu_features: u64,
        pub max_text: u64,
        pub control_isolation: u32,
        pub rsv: u32,
        pub source_sha256: [u8; 32],
        pub image_sha256: [u8; 32],
        pub name: [c_char; 64],
        pub trunc_on: u32,
        pub trunc_max: u32,
        pub trunc_stride: u32,
        pub pad_on: u32,
        pub pad_fixed: u32,
        pub pad_id: u32,
        pub pad_type_id: u32,
        pub pad_len: u32,
        pub pad_multiple: u32,
        pub pad_left: u32,
        pub n_template_prefix: u32,
        pub n_template_suffix: u32,
        pub seq_type_id: u32,
        pub rsv2: u32,
    }

    extern "C" {
        pub fn toks_load(out: *mut *mut toks_ctx, path: *const c_char, opts: *const toks_load_opts) -> i64;
        pub fn toks_unload(ctx: *mut toks_ctx);
        pub fn toks_scratch_bytes(ctx: *const toks_ctx, max_len: u64, flags: u32) -> u64;
        pub fn toks_scratch_init(ctx: *const toks_ctx, scr: *mut c_void, bytes: u64, flags: u32) -> i64;
        pub fn toks_encode_bound(ctx: *const toks_ctx, len: u64) -> u64;
        pub fn toks_encode(
            ctx: *const toks_ctx,
            text: *const c_void,
            len: u64,
            flags: u32,
            out: *mut u32,
            cap: u64,
            scr: *mut c_void,
        ) -> i64;
        pub fn toks_decode(ctx: *const toks_ctx, ids: *const u32, n: u64, flags: u32, out: *mut u8, cap: u64) -> i64;
        pub fn toks_stream_init(ctx: *const toks_ctx, st: *mut toks_stream, flags: u32);
        pub fn toks_stream_bound(ctx: *const toks_ctx, n_ids: u64) -> u64;
        pub fn toks_stream_push(
            ctx: *const toks_ctx,
            st: *mut toks_stream,
            ids: *const u32,
            n: u64,
            out: *mut u8,
            cap: u64,
        ) -> i64;
        pub fn toks_stream_flush(ctx: *const toks_ctx, st: *mut toks_stream, out: *mut u8, cap: u64) -> i64;
        pub fn toks_get_info(ctx: *const toks_ctx, out: *mut toks_info) -> i64;
        pub fn toks_version() -> *const c_char;
        pub fn toks_par_create(out: *mut *mut toks_par, ctx: *const toks_ctx, n_threads: u32, scratch_flags: u32) -> i64;
        pub fn toks_par_destroy(par: *mut toks_par);
        pub fn toks_par_encode(par: *mut toks_par, text: *const c_void, len: u64, flags: u32, out: *mut u32, cap: u64) -> i64;
    }
}

struct ScratchBuf {
    buf: Vec<u8>,
    max_len: usize,
    flags: u32,
}

impl ScratchBuf {
    fn new(ctx: *const ffi::toks_ctx, max_len: usize, flags: u32) -> Result<Self, String> {
        let cap = max_len.max(64 * 1024);
        let bytes = unsafe { ffi::toks_scratch_bytes(ctx, cap as u64, flags) } as usize;
        let mut buf = vec![0u8; bytes.max(256)];
        let rc = unsafe { ffi::toks_scratch_init(ctx, buf.as_mut_ptr() as *mut c_void, buf.len() as u64, flags) };
        if rc != 0 {
            return Err(format!("toks_scratch_init failed: {rc}"));
        }
        Ok(Self { buf, max_len: cap, flags })
    }

    fn ensure(&mut self, ctx: *const ffi::toks_ctx, len: usize) -> Result<(), String> {
        if len <= self.max_len {
            return Ok(());
        }
        let next_cap = len.next_power_of_two().max(64 * 1024);
        *self = Self::new(ctx, next_cap, self.flags)?;
        Ok(())
    }
}

pub struct ToksEngine {
    ctx: *mut ffi::toks_ctx,
    par: Mutex<*mut ffi::toks_par>,
    scratches: Mutex<Vec<ScratchBuf>>,
    scratch_flags: u32,
}

unsafe impl Send for ToksEngine {}
unsafe impl Sync for ToksEngine {}

impl Drop for ToksEngine {
    fn drop(&mut self) {
        if let Ok(mut p) = self.par.lock() {
            if !p.is_null() {
                unsafe { ffi::toks_par_destroy(*p) };
                *p = core::ptr::null_mut();
            }
        }
        if !self.ctx.is_null() {
            unsafe { ffi::toks_unload(self.ctx) };
            self.ctx = core::ptr::null_mut();
        }
    }
}

impl ToksEngine {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        if std::env::var_os("REXL3_DISABLE_TOKS").is_some_and(|v| v == "1") {
            return Err("disabled via REXL3_DISABLE_TOKS=1".into());
        }
        let c_path = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        let mut diag = ffi::toks_diag { code: 0, what: [0; 248] };
        let opts = ffi::toks_load_opts {
            size: std::mem::size_of::<ffi::toks_load_opts>() as u32,
            tier: ffi::TOKS_TIER_AUTO,
            flags: 0,
            rsv: 0,
            diag: &mut diag,
        };
        let mut ctx: *mut ffi::toks_ctx = core::ptr::null_mut();
        let rc = unsafe { ffi::toks_load(&mut ctx, c_path.as_ptr(), &opts) };
        if rc != 0 || ctx.is_null() {
            let reason = unsafe { CStr::from_ptr(diag.what.as_ptr()).to_string_lossy() };
            return Err(format!("toks_load({}): code {rc} ({reason})", path.display()));
        }
        let scratch_flags = ffi::toks_scratch_memo_mib(4) | ffi::toks_scratch_cache_mib(4);
        let par_threads = std::thread::available_parallelism().map_or(4, |n| n.get().clamp(2, 8)) as u32;
        let mut par: *mut ffi::toks_par = core::ptr::null_mut();
        let prc = unsafe { ffi::toks_par_create(&mut par, ctx, par_threads, ffi::toks_scratch_memo_mib(0)) };
        if prc != 0 {
            par = core::ptr::null_mut();
        }
        let mut info: ffi::toks_info = unsafe { std::mem::zeroed() };
        info.size = std::mem::size_of::<ffi::toks_info>() as u32;
        unsafe { ffi::toks_get_info(ctx, &mut info) };
        let ver = unsafe { CStr::from_ptr(ffi::toks_version()).to_string_lossy() };
        let tier_name = match info.tier {
            1 => "scalar",
            2 => "neon",
            3 => "avx2",
            4 => "avx512",
            _ => "auto",
        };
        eprintln!(
            "rexl3 event=toks_ready version={ver} tier={tier_name} algo={} n_ids={} n_added={} paths=0x{:x} par_threads={par_threads}",
            info.algorithm, info.n_ids, info.n_added, info.paths
        );
        let init_scr = ScratchBuf::new(ctx, 256 * 1024, scratch_flags)?;
        Ok(Self { ctx, par: Mutex::new(par), scratches: Mutex::new(vec![init_scr]), scratch_flags })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        self.encode_with(text, ffi::TOKS_ADDED_ALL)
    }

    /// Token ids of `text` as data: no added token is recognized, so a control token's spelling typed in the text is ordinary text.
    pub fn encode_data(&self, text: &str) -> Result<Vec<u32>, String> {
        self.encode_with(text, ffi::TOKS_ADDED_NONE)
    }

    fn encode_with(&self, text: &str, added: u32) -> Result<Vec<u32>, String> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let len = text.len();
        let bound = unsafe { ffi::toks_encode_bound(self.ctx, len as u64) } as usize;
        let mut out = vec![0u32; bound.max(1)];
        let flags = added | ffi::TOKS_NO_POSTPROCESS | ffi::TOKS_NO_TRUNCATE | ffi::TOKS_NO_PAD;

        if len >= 32 * 1024 {
            if let Ok(par_guard) = self.par.try_lock() {
                if !par_guard.is_null() {
                    let n = unsafe {
                        ffi::toks_par_encode(
                            *par_guard,
                            text.as_ptr() as *const c_void,
                            len as u64,
                            flags,
                            out.as_mut_ptr(),
                            bound as u64,
                        )
                    };
                    if n >= 0 && (n as usize) <= bound {
                        out.truncate(n as usize);
                        return Ok(out);
                    }
                }
            }
        }

        let mut scr = self
            .scratches
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .map_or_else(|| ScratchBuf::new(self.ctx, len, self.scratch_flags), Ok)?;
        scr.ensure(self.ctx, len)?;
        let n = unsafe {
            ffi::toks_encode(
                self.ctx,
                text.as_ptr() as *const c_void,
                len as u64,
                flags,
                out.as_mut_ptr(),
                bound as u64,
                scr.buf.as_mut_ptr() as *mut c_void,
            )
        };
        let mut pool = self.scratches.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < 8 {
            pool.push(scr);
        }
        drop(pool);
        if n < 0 || (n as usize) > bound {
            return Err(format!("toks_encode failed: {n}"));
        }
        out.truncate(n as usize);
        Ok(out)
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Option<String> {
        if ids.is_empty() {
            return Some(String::new());
        }
        let flags = if skip_special { ffi::TOKS_SKIP_SPECIAL } else { 0 };
        let needed = unsafe { ffi::toks_decode(self.ctx, ids.as_ptr(), ids.len() as u64, flags, core::ptr::null_mut(), 0) };
        if needed < 0 {
            return None;
        }
        if needed == 0 {
            return Some(String::new());
        }
        let cap = needed as usize;
        let mut buf = vec![0u8; cap];
        let got = unsafe { ffi::toks_decode(self.ctx, ids.as_ptr(), ids.len() as u64, flags, buf.as_mut_ptr(), cap as u64) };
        if got < 0 {
            return None;
        }
        buf.truncate((got as usize).min(cap));
        Some(String::from_utf8_lossy(&buf).into_owned())
    }

    pub fn stream_init(&self, skip_special: bool) -> ffi::toks_stream {
        let mut st = ffi::toks_stream { opaque: [0; 8] };
        let flags = if skip_special { ffi::TOKS_SKIP_SPECIAL } else { 0 };
        unsafe { ffi::toks_stream_init(self.ctx, &mut st, flags) };
        st
    }

    pub fn stream_push(&self, st: &mut ffi::toks_stream, new: &[u32]) -> Option<String> {
        if new.is_empty() {
            return Some(String::new());
        }
        let cap = (unsafe { ffi::toks_stream_bound(self.ctx, new.len() as u64) } as usize).max(64);
        let mut buf = vec![0u8; cap];
        let n = unsafe { ffi::toks_stream_push(self.ctx, st, new.as_ptr(), new.len() as u64, buf.as_mut_ptr(), cap as u64) };
        if n < 0 {
            return None;
        }
        buf.truncate(n as usize);
        Some(String::from_utf8_lossy(&buf).into_owned())
    }

    pub fn stream_flush(&self, st: &mut ffi::toks_stream) -> Option<String> {
        let cap = (unsafe { ffi::toks_stream_bound(self.ctx, 1) } as usize).max(128);
        let mut buf = vec![0u8; cap];
        let n = unsafe { ffi::toks_stream_flush(self.ctx, st, buf.as_mut_ptr(), cap as u64) };
        if n < 0 {
            return None;
        }
        buf.truncate(n as usize);
        Some(String::from_utf8_lossy(&buf).into_owned())
    }
}

pub struct Tok {
    inner: Model,
    toks: Option<ToksEngine>,
    /// `tokenizer.json`, kept for [`Tok::encode_data_bounded`]'s fallback.
    tok_file: std::path::PathBuf,
    /// The `tokenizers` build of the same file with no added token, built on the first data encode the native tokenizer does not serve.
    plain: OnceLock<Result<Tokenizer, String>>,
    /// Ids that end a reply (`generation_config.json` eos list).
    pub eos: Vec<u32>,
    pub think_close: Option<u32>,
    pub vocab: usize,
    /// The processing reserve every encode is charged against (`budget::TokenizerGate`); set once by `http::router`. Without it (a `Tok`
    /// used outside a server) an encode is not charged.
    gate: OnceLock<Arc<TokenizerGate>>,
    /// The grammar engine's view of this tokenizer (`structured::GrammarEnv`), built on the first structured request.
    grammar: OnceLock<Result<Arc<crate::structured::GrammarEnv>, String>>,
    /// The added tokens' spellings, for keeping message data out of control tokens (`chat_data`), built on first use.
    spellings: OnceLock<crate::chat_data::Spellings>,
}

/// The log line of a native tokenizer that did not load: one line, the reason quoted with anything that could break the line or
/// the quoting replaced.
pub fn toks_unavailable_line(why: &str) -> String {
    let why: String = why.chars().map(|c| if c.is_control() || c == '"' { ' ' } else { c }).take(400).collect();
    format!("rexl3 level=warn event=toks_unavailable serving=tokenizers reason=\"{}\"", why.trim())
}

/// The tokenizer file a pack carries: Hugging Face's `tokenizer.json`, or Mistral's `tekken.json` ([`crate::tekken`]).
enum Model {
    Hf(Box<Tokenizer>),
    Tekken(Box<crate::tekken::Tekken>),
}

impl Tok {
    /// The tekken tokenizer of the pack in `dir`, from its `tekken.json`: for a chat format that lays out its prompt for that file
    /// ([`crate::chat_format::ChatFormat::uses_tekken`]; the reference tokenizes with it even when a `tokenizer.json` lies beside it).
    /// Every other format gets [`Tok::from_dir`], whatever else the folder holds. The eos ids come from `generation_config.json`, then
    /// `config.json`, as for any pack; a pack that names none stops on the file's `</s>`. Reasoning closes with `[/THINK]`.
    pub fn from_dir_tekken(dir: &Path) -> Result<Self, String> {
        Self::from_tekken(dir, &dir.join("tekken.json"))
    }

    fn from_tekken(dir: &Path, file: &Path) -> Result<Self, String> {
        let tekken = crate::tekken::Tekken::from_file(file)?;
        let mut eos = Vec::new();
        let ids = |v: Option<&serde_json::Value>, eos: &mut Vec<u32>| match v {
            Some(serde_json::Value::Number(n)) => eos.extend(n.as_u64().map(|x| x as u32)),
            Some(serde_json::Value::Array(a)) => eos.extend(a.iter().filter_map(|x| x.as_u64().map(|x| x as u32))),
            _ => {}
        };
        for file in ["generation_config.json", "config.json"] {
            if !eos.is_empty() {
                break;
            }
            if let Ok(text) = std::fs::read_to_string(dir.join(file)) {
                let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("{file}: {e}"))?;
                ids(v.get("eos_token_id"), &mut eos);
            }
        }
        if eos.is_empty() {
            eos.push(tekken.special_id("</s>").ok_or("tekken.json: no </s> token")?);
        }
        if let Some(bad) = eos.iter().find(|&&id| id as usize >= tekken.vocab_size()) {
            return Err(format!("eos_token_id {bad} is outside the tekken vocabulary"));
        }
        let think_close = tekken.special_id("[/THINK]");
        let vocab = tekken.vocab_size();
        Ok(Self {
            inner: Model::Tekken(Box::new(tekken)),
            toks: None,
            tok_file: file.to_path_buf(),
            plain: OnceLock::new(),
            eos,
            think_close,
            vocab,
            gate: OnceLock::new(),
            grammar: OnceLock::new(),
            spellings: OnceLock::new(),
        })
    }

    /// The tekken tokenizer of a pack that carries one (its image and model-settings declarations are read by the chat format).
    pub fn tekken(&self) -> Option<&crate::tekken::Tekken> {
        match &self.inner {
            Model::Tekken(t) => Some(t),
            Model::Hf(_) => None,
        }
    }

    /// Load `tokenizer.json` and the eos ids from `generation_config.json` in `dir`. A pack that ships no
    /// `generation_config.json` takes them from `config.json` (top level, then `text_config`) — what Hugging Face's
    /// `GenerationConfig.from_model_config` does for such a pack. A `generation_config.json` that exists but names no
    /// eos id is not completed from anywhere: the caller refuses it.
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let tok_file = dir.join("tokenizer.json");
        let inner = Tokenizer::from_file(&tok_file).map_err(|e| format!("tokenizer.json: {e}"))?;
        // the native tokenizer serves when it loads; when it does not, the `tokenizers` crate serves instead, and the log says so
        // and why (it used to be silent: a slower path, and one that runs the pack's own split pattern on request text)
        let toks = match ToksEngine::from_file(&tok_file) {
            Ok(t) => Some(t),
            Err(why) => {
                eprintln!("{}", toks_unavailable_line(&why));
                None
            }
        };
        let mut eos = Vec::new();
        let ids = |v: Option<&serde_json::Value>, eos: &mut Vec<u32>| match v {
            Some(serde_json::Value::Number(n)) => eos.extend(n.as_u64().map(|x| x as u32)),
            Some(serde_json::Value::Array(a)) => eos.extend(a.iter().filter_map(|x| x.as_u64().map(|x| x as u32))),
            _ => {}
        };
        if let Ok(text) = std::fs::read_to_string(dir.join("generation_config.json")) {
            let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("generation_config.json: {e}"))?;
            ids(v.get("eos_token_id"), &mut eos);
        } else {
            if let Ok(text) = std::fs::read_to_string(dir.join("config.json")) {
                let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("config.json: {e}"))?;
                ids(v.get("eos_token_id"), &mut eos);
                if eos.is_empty() {
                    ids(v.get("text_config").and_then(|t| t.get("eos_token_id")), &mut eos);
                }
            }
            if eos.is_empty() {
                eos.push(1);
            }
        }
        let think_close = inner.token_to_id("</think>");
        let vocab = inner.get_vocab_size(true);
        Ok(Self {
            inner: Model::Hf(Box::new(inner)),
            toks,
            tok_file,
            plain: OnceLock::new(),
            eos,
            think_close,
            vocab,
            gate: OnceLock::new(),
            grammar: OnceLock::new(),
            spellings: OnceLock::new(),
        })
    }

    /// The grammar engine's view of this tokenizer, built once from `tokenizer.json` on the first structured request rather than at boot
    /// (measured 0.4 to 0.8 s for the 155K to 248K-token vocabularies of the shipped packs, release build on a GB10's CPU; the caller runs
    /// it on a blocking thread). The reply's end-of-turn id is the first eos.
    pub fn grammar_env(&self) -> Result<Arc<crate::structured::GrammarEnv>, String> {
        self.grammar
            .get_or_init(|| {
                let eos = self.eos.first().copied().ok_or_else(|| "the tokenizer has no end-of-turn id".to_string())?;
                let inner = match &self.inner {
                    Model::Hf(t) => t,
                    Model::Tekken(t) => return crate::structured::GrammarEnv::from_words(t.grammar_words(), eos).map(Arc::new),
                };
                let json = inner.to_string(false).map_err(|e| format!("tokenizer.json: {e}"))?;
                crate::structured::GrammarEnv::from_tokenizer_json(&json, eos).map(Arc::new)
            })
            .clone()
    }

    /// Charge every encode of this tokenizer against `gate` from now on. The first gate set stays: a tokenizer serves one server.
    pub fn charge_to(&self, gate: Arc<TokenizerGate>) {
        let _ = self.gate.set(gate);
    }

    /// The priced bytes of tokenizing `text_bytes` bytes, held until the returned charge is dropped (so across the encode and the copy of its
    /// ids). One charge at a time per thread: an encode never calls another.
    fn charged(&self, text_bytes: usize) -> Result<Option<TokenizerCharge>, ApiError> {
        self.gate.get().map(|g| g.charge(text_bytes)).transpose()
    }

    /// Token ids of `text`. With a `tokenizer.json`, special tokens written in the text (`<|im_start|>`) become their ids. A tekken
    /// tokenizer recognizes no control token in text: every spelling encodes as the characters it is, and a format that uses it puts
    /// control tokens in by id ([`Tok::token_to_id`]).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, ApiError> {
        let _charge = self.charged(text.len())?;
        if let Some(t) = &self.toks {
            if let Ok(ids) = t.encode(text) {
                return Ok(ids);
            }
        }
        match &self.inner {
            Model::Hf(t) => t.encode(text, false).map(|e| e.get_ids().to_vec()).map_err(|e| ApiError::bad(e.to_string())),
            // tekken recognizes no control token in text: protocol text and data encode alike
            Model::Tekken(t) => Ok(t.encode(text)),
        }
    }

    /// Input and output token buffers are bounded independently. No chunking/truncation: BPE boundaries remain exact.
    pub fn encode_bounded(&self, text: &str, max_bytes: usize) -> Result<Vec<u32>, ApiError> {
        if text.len() > max_bytes {
            return Err(ApiError::bad("tokenizer input exceeds rendered prompt byte limit"));
        }
        let _charge = self.charged(text.len())?;
        let max_ids = max_bytes.checked_add(1024).ok_or_else(|| ApiError::bad("tokenizer token arithmetic overflow"))?;
        if let Some(t) = &self.toks {
            if let Ok(ids) = t.encode(text) {
                if ids.len() > max_ids {
                    return Err(ApiError::bad("tokenizer token budget exceeded"));
                }
                return Ok(ids);
            }
        }
        let ids = match &self.inner {
            Model::Hf(t) => t.encode(text, false).map_err(|e| ApiError::bad(e.to_string()))?.get_ids().to_vec(),
            Model::Tekken(t) => t.encode(text),
        };
        if ids.len() > max_ids {
            return Err(ApiError::bad("tokenizer token budget exceeded"));
        }
        Ok(ids)
    }

    /// Token ids of `text` as data: the spelling of a special token written in the text (`<|im_start|>`, `<think>`) stays ordinary
    /// text. For a chat format whose reference tokenizes message content with control tokens not recognized
    /// (`ChatFormat::encode_chat`). Bounded as [`Tok::encode_bounded`] is.
    pub fn encode_data_bounded(&self, text: &str, max_bytes: usize) -> Result<Vec<u32>, ApiError> {
        if text.len() > max_bytes {
            return Err(ApiError::bad("tokenizer input exceeds rendered prompt byte limit"));
        }
        let _charge = self.charged(text.len())?;
        let max_ids = max_bytes.checked_add(1024).ok_or_else(|| ApiError::bad("tokenizer token arithmetic overflow"))?;
        let ids = match self.toks.as_ref().and_then(|t| t.encode_data(text).ok()) {
            Some(ids) => ids,
            None => self.plain_encode(text).map_err(ApiError::bad)?,
        };
        if ids.len() > max_ids {
            return Err(ApiError::bad("tokenizer token budget exceeded"));
        }
        Ok(ids)
    }

    /// The fallback of a data encode: the same `tokenizer.json` loaded with its added tokens removed.
    fn plain_encode(&self, text: &str) -> Result<Vec<u32>, String> {
        if let Model::Tekken(t) = &self.inner {
            return Ok(t.encode(text));
        }
        let plain = self.plain.get_or_init(|| {
            let src = std::fs::read_to_string(&self.tok_file).map_err(|e| format!("tokenizer.json: {e}"))?;
            let mut v: serde_json::Value = serde_json::from_str(&src).map_err(|e| format!("tokenizer.json: {e}"))?;
            v["added_tokens"] = serde_json::Value::Array(Vec::new());
            v.to_string().parse::<Tokenizer>().map_err(|e| format!("tokenizer.json without added tokens: {e}"))
        });
        let plain = plain.as_ref().map_err(|e| e.clone())?;
        plain.encode(text, false).map(|e| e.get_ids().to_vec()).map_err(|e| e.to_string())
    }

    /// [`Tok::encode_data_bounded`] through the `tokenizers` fallback alone (the two implementations are tested against each other).
    pub fn encode_data_fallback(&self, text: &str) -> Result<Vec<u32>, String> {
        self.plain_encode(text)
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        if let Some(t) = &self.toks {
            if let Some(s) = t.decode(ids, skip_special) {
                return s;
            }
        }
        match &self.inner {
            Model::Hf(t) => t.decode(ids, skip_special).unwrap_or_default(),
            Model::Tekken(t) => t.decode(ids, skip_special),
        }
    }

    /// The id of a token by its spelling. For a tekken pack: a control token's spelling (`[INST]`), else the byte piece that is
    /// exactly this text.
    pub fn token_to_id(&self, t: &str) -> Option<u32> {
        match &self.inner {
            Model::Hf(tok) => tok.token_to_id(t),
            Model::Tekken(tok) => tok.special_id(t).or_else(|| tok.piece_id(t.as_bytes())),
        }
    }

    /// The id of a control token by its spelling: a token that `skip_special_tokens` removes from the text. `None` for a token that is
    /// text.
    pub fn control_id(&self, t: &str) -> Option<u32> {
        self.token_to_id(t).filter(|&id| self.decode(&[id], true).is_empty())
    }

    /// The spellings of the added tokens: what a one-pass encode recognizes as a token wherever it appears.
    pub fn control_spellings(&self) -> &crate::chat_data::Spellings {
        self.spellings.get_or_init(|| match &self.inner {
            Model::Hf(t) => {
                crate::chat_data::Spellings::with_ids(t.get_added_tokens_decoder().into_iter().map(|(id, a)| (a.content, id)))
            }
            Model::Tekken(t) => crate::chat_data::Spellings::with_ids(t.specials().map(|(s, id)| (s.to_string(), id))),
        })
    }

    pub fn has_toks(&self) -> bool {
        self.toks.is_some()
    }
}

/// A counting gate: at most `n` holders at a time, the rest wait on a condition variable (std only: it is entered from a thread that may block).
pub struct Gate {
    free: std::sync::Mutex<usize>,
    freed: std::sync::Condvar,
}

/// Holds one place of a [`Gate`] until dropped.
pub struct Place<'a>(&'a Gate);

impl Gate {
    pub fn new(n: usize) -> Self {
        Self { free: std::sync::Mutex::new(n.max(1)), freed: std::sync::Condvar::new() }
    }
    /// Wait for a place.
    pub fn enter(&self) -> Place<'_> {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        while *free == 0 {
            free = self.freed.wait(free).unwrap_or_else(|e| e.into_inner());
        }
        *free -= 1;
        Place(self)
    }
}

impl Drop for Place<'_> {
    fn drop(&mut self) {
        *self.0.free.lock().unwrap_or_else(|e| e.into_inner()) += 1;
        self.0.freed.notify_one();
    }
}

/// Request work that runs at the same time: one place per core, which is what the async workers themselves used to bound it before it left them.
fn render_gate() -> &'static Gate {
    static G: std::sync::OnceLock<Gate> = std::sync::OnceLock::new();
    G.get_or_init(|| Gate::new(std::thread::available_parallelism().map_or(4, |n| n.get())))
}

/// Run CPU-heavy request work (rendering the chat template, tokenizing) from an async handler without holding one of the runtime's workers.
pub fn off_workers<R>(f: impl FnOnce() -> R) -> R {
    off_workers_in(render_gate(), f)
}

fn off_workers_in<R>(gate: &Gate, f: impl FnOnce() -> R) -> R {
    match tokio::runtime::Handle::try_current().map(|h| h.runtime_flavor()) {
        Ok(tokio::runtime::RuntimeFlavor::MultiThread) => tokio::task::block_in_place(|| {
            let _place = gate.enter();
            f()
        }),
        _ => {
            let _place = gate.enter();
            f()
        }
    }
}

/// Turns a growing token list into text pieces without splitting a multi-byte character. Uses `toks_stream` when
/// `toks` is active, holds only unprinted ids for Tekken, and re-decodes a prefix window for other tokenizers.
pub struct StreamDecoder {
    ids: Vec<u32>,
    prefix: usize,
    read: usize,
    skip_special: bool,
    toks_st: Option<ffi::toks_stream>,
    toks_failed: bool,
}

impl StreamDecoder {
    pub fn new(skip_special: bool) -> Self {
        Self { ids: Vec::new(), prefix: 0, read: 0, skip_special, toks_st: None, toks_failed: false }
    }

    /// Add tokens; returns the new text that is safe to show (possibly empty).
    pub fn push(&mut self, tok: &Tok, new: &[u32]) -> String {
        if !self.toks_failed {
            if let Some(t) = &tok.toks {
                let st = self.toks_st.get_or_insert_with(|| t.stream_init(self.skip_special));
                if let Some(piece) = t.stream_push(st, new) {
                    return piece;
                }
                self.toks_failed = true;
            }
        }
        if let Some(tekken) = tok.tekken() {
            // Tekken joins nonempty byte pieces; even a skipped control ends a run. A new character can therefore
            // need at most three earlier ids. Check just this tail before decoding a possibly long held run:
            // as before, even a literal U+FFFD holds the entire piece until more text arrives or we finish.
            if new.is_empty() {
                return String::new();
            }
            let start = self.ids.len().saturating_sub(3);
            let tail = if self.ids.is_empty() {
                tekken.decode(new, self.skip_special)
            } else {
                self.ids.extend_from_slice(new);
                tekken.decode(&self.ids[start..], self.skip_special)
            };
            if tail.ends_with('\u{FFFD}') {
                if self.ids.is_empty() {
                    self.ids.extend_from_slice(new);
                }
                return String::new();
            }
            if tail.is_empty() {
                return tail;
            }
            let piece = if start == 0 { tail } else { tekken.decode(&self.ids, self.skip_special) };
            self.ids.clear();
            return piece;
        }
        self.ids.extend_from_slice(new);
        let before = tok.decode(&self.ids[self.prefix..self.read], self.skip_special);
        let after = tok.decode(&self.ids[self.prefix..], self.skip_special);
        if after.len() > before.len() && !after.ends_with('\u{FFFD}') {
            let piece = after[before.len()..].to_string();
            self.prefix = self.read.saturating_sub(5);
            self.read = self.ids.len();
            piece
        } else {
            String::new()
        }
    }

    /// Whatever is still held back (an incomplete character at the very end becomes U+FFFD, as in a full decode).
    pub fn finish(&mut self, tok: &Tok) -> String {
        if !self.toks_failed {
            if let (Some(t), Some(st)) = (&tok.toks, self.toks_st.as_mut()) {
                if let Some(piece) = t.stream_flush(st) {
                    return piece;
                }
            }
        }
        if let Some(tekken) = tok.tekken() {
            let rest = tekken.decode(&self.ids, self.skip_special);
            self.ids.clear();
            return rest;
        }
        let before = tok.decode(&self.ids[self.prefix..self.read], self.skip_special);
        let after = tok.decode(&self.ids[self.prefix..], self.skip_special);
        self.prefix = self.ids.len();
        self.read = self.ids.len();
        if after.len() > before.len() {
            after[before.len()..].to_string()
        } else {
            String::new()
        }
    }
}

#[cfg(test)]
mod gate_tests {
    use super::*;

    #[test]
    fn the_unavailable_line_is_one_line_with_a_quoted_reason() {
        let line = toks_unavailable_line("toks_load(/m/tokenizer.json): code -7 (bad \"split\"\npattern)");
        assert_eq!(
            line,
            "rexl3 level=warn event=toks_unavailable serving=tokenizers reason=\"toks_load(/m/tokenizer.json): code -7 (bad  split  pattern)\""
        );
        assert!(!toks_unavailable_line(&"x\n".repeat(1000)).contains('\n'));
        assert!(toks_unavailable_line(&"y".repeat(5000)).len() < 500);
    }
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    use std::sync::Arc;
    use std::time::Duration;

    #[test]
    fn heavy_work_leaves_the_workers_and_runs_at_most_as_many_at_a_time_as_the_gate_has_places() {
        let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
        let gate = Arc::new(Gate::new(3));
        let (now, most) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        rt.block_on(async {
            let tasks: Vec<_> = (0..24)
                .map(|_| {
                    let (gate, now, most) = (gate.clone(), now.clone(), most.clone());
                    tokio::spawn(async move {
                        off_workers_in(&gate, || {
                            let n = now.fetch_add(1, SeqCst) + 1;
                            most.fetch_max(n, SeqCst);
                            std::thread::sleep(Duration::from_millis(30));
                            now.fetch_sub(1, SeqCst);
                        })
                    })
                })
                .collect();
            for t in tasks {
                t.await.unwrap();
            }
        });
        assert_eq!(most.load(SeqCst), 3, "24 jobs through a gate of 3 places on a 2-worker runtime");
        assert_eq!(now.load(SeqCst), 0);
    }

    #[test]
    fn a_gate_of_zero_places_is_one_and_a_place_is_given_back_on_drop() {
        let g = Gate::new(0);
        drop(g.enter());
        drop(g.enter());
        let _a = g.enter();
    }

    /// A `tekken.json` in a pack changes nothing for a format that does not use it: `from_dir` reads `tokenizer.json`, as it did before
    /// there was a tekken tokenizer, and spelled special tokens still become their ids.
    #[test]
    fn a_tekken_json_beside_tokenizer_json_is_not_read_unless_asked_for() {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mock_model");
        let dir = std::env::temp_dir().join(format!("rexl3-tok-both-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for f in ["tokenizer.json", "generation_config.json"] {
            std::fs::copy(fixture.join(f), dir.join(f)).unwrap();
        }
        let alone = Tok::from_dir(&dir).unwrap();
        std::fs::write(dir.join("tekken.json"), crate::tekken::toy_file()).unwrap();
        let both = Tok::from_dir(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(both.tekken().is_none());
        assert_eq!((both.vocab, &both.eos, both.think_close), (alone.vocab, &alone.eos, alone.think_close));
        let text = "abc <s> hello";
        assert_eq!(both.encode(text).unwrap(), alone.encode(text).unwrap());
        // a folder with neither file: each loader names the file it wanted
        let empty = std::env::temp_dir().join(format!("rexl3-tok-none-{}", std::process::id()));
        std::fs::create_dir_all(&empty).unwrap();
        let (hf, tekken) = (Tok::from_dir(&empty).err().unwrap(), Tok::from_dir_tekken(&empty).err().unwrap());
        std::fs::remove_dir_all(&empty).unwrap();
        assert!(hf.contains("tokenizer.json") && tekken.contains("tekken.json"), "{hf} / {tekken}");
    }

    #[test]
    fn tekken_holds_the_whole_piece_until_its_last_character_is_ready() {
        let dir = std::env::temp_dir().join(format!("rexl3-tok-stream-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tekken.json"), crate::tekken::toy_file()).unwrap();
        std::fs::write(dir.join("generation_config.json"), "{\"eos_token_id\": 2}").unwrap();
        let tok = Tok::from_dir_tekken(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();

        let mut d = StreamDecoder::new(true);
        let bytes = |s: &str| s.bytes().map(|b| 4 + u32::from(b)).collect::<Vec<_>>();
        assert_eq!(d.push(&tok, &bytes("abc\u{FFFD}")), "");
        assert_eq!(d.push(&tok, &[4 + 0x80]), "");
        for id in bytes("𐍈").into_iter().take(3) {
            assert_eq!(d.push(&tok, &[id]), "");
        }
        assert_eq!(d.push(&tok, &[4 + 0x88, 1]), "abc\u{FFFD}\u{FFFD}𐍈");
        // A skipped control or an unknown id still separates two byte runs.
        for boundary in [1, u32::MAX] {
            assert_eq!(d.push(&tok, &[4 + 0xC3, boundary, 4 + 0xA9]), "");
            assert_eq!(d.push(&tok, &[1; 8]), "");
            assert_eq!(d.push(&tok, &[4 + 256]), "\u{FFFD}\u{FFFD}ab");
        }
        assert_eq!(d.push(&tok, &[4 + 0xC3]), "");
        assert_eq!(d.finish(&tok), "\u{FFFD}");
        assert_eq!(d.finish(&tok), "");
        assert_eq!(d.push(&tok, &[4 + 0xA9, 4 + 257]), "\u{FFFD}abc");

        let mut raw = StreamDecoder::new(false);
        assert_eq!(raw.push(&tok, &bytes("\u{FFFD}\u{FFFD}")), "");
        assert_eq!(raw.push(&tok, &[1]), "\u{FFFD}\u{FFFD}<s>");
        assert_eq!(raw.finish(&tok), "");
    }

    /// A pack's `tekken.json` is served by the tekken tokenizer through the same `Tok` every other pack gets.
    #[test]
    fn a_pack_with_tekken_json_loads_as_a_tok() {
        let dir = std::env::temp_dir().join(format!("rexl3-tok-tekken-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tekken.json"), crate::tekken::toy_file()).unwrap();
        // no end token anywhere: the file has no `</s>` to fall back to
        assert!(Tok::from_dir_tekken(&dir).err().unwrap().contains("</s>"));
        std::fs::write(dir.join("generation_config.json"), "{\"eos_token_id\": 99999}").unwrap();
        assert!(Tok::from_dir_tekken(&dir).err().unwrap().contains("99999"));
        std::fs::write(dir.join("generation_config.json"), "{\"eos_token_id\": [2, 3]}").unwrap();
        let tok = Tok::from_dir_tekken(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(tok.tekken().is_some());
        assert_eq!((tok.vocab, tok.eos.clone(), tok.think_close), (262, vec![2, 3], None));
        // ids are the file's rank plus its four control tokens; text never becomes a control token
        let ids = tok.encode("abc ab<s>").unwrap();
        assert_eq!(ids, [4 + 257, 4 + b' ' as u32, 4 + 256, 4 + b'<' as u32, 4 + b's' as u32, 4 + b'>' as u32]);
        assert_eq!(tok.plain_encode("abc").unwrap(), [4 + 257]);
        assert_eq!(tok.decode(&[1, 4 + 257, 3, 4 + 256], false), "<s>abc<SPECIAL_3>ab");
        assert_eq!(tok.decode(&[1, 4 + 257, 3, 4 + 256], true), "abcab");
        assert_eq!((tok.token_to_id("<s>"), tok.token_to_id("ab"), tok.token_to_id("zz")), (Some(1), Some(4 + 256), None));
        // a character split over three tokens is printed once it is whole
        let mut d = StreamDecoder::new(true);
        let parts: Vec<String> = "日".bytes().map(|b| d.push(&tok, &[4 + b as u32])).collect();
        assert_eq!((parts.concat() + &d.finish(&tok)).as_str(), "日");
        // the grammar engine sees the same bytes
        let env = tok.grammar_env().unwrap();
        assert_eq!(env.token_bytes(4 + 257), b"abc");
        assert_eq!(env.token_bytes(1).first(), Some(&0xFF));
    }
}
