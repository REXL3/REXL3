//! Request parsing and response shaping for the OpenAI-compatible endpoints.
//!
//! Requests are read as JSON and checked field by field. Unknown/output-changing unsupported fields are refused explicitly rather than
//! silently changing the request; the documented bookkeeping fields remain accepted-and-ignored.

use gb_sampling::penalty::{self, Penalties};
use gb_sampling::Sampling;
use serde_json::{json, Map, Value};

/// Sampling defaults when a request leaves a field out, in layers: the profile's per-mode defaults (`--sampling-defaults`,
/// [`ModeDefaults`]) for a chat reply, then the model's `generation_config.json` (temperature, top_p, top_k, min_p), then the built-in
/// values. Penalties are never read from `generation_config.json`: a pack's `repetition_penalty` there would silently change shipped
/// replies.
#[derive(Debug, Clone)]
pub struct GenDefaults {
    pub temperature: f64,
    pub top_p: f64,
    /// In the served form, like a request's: at most [`TOP_K_CAP`].
    pub top_k: usize,
    pub min_p: f64,
    /// The profile's per-mode defaults (`--sampling-defaults FILE`); `None` without the flag.
    pub mode: Option<ModeDefaults>,
}

impl Default for GenDefaults {
    fn default() -> Self {
        Self { temperature: 1.0, top_p: 0.95, top_k: 20, min_p: 0.0, mode: None }
    }
}

/// The penalty values a reply gets for the penalty fields its request leaves out. Neutral by default (0, 0, 1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PenaltyDefault {
    pub presence: f64,
    pub frequency: f64,
    pub repetition: f64,
}

impl Default for PenaltyDefault {
    fn default() -> Self {
        Self { presence: 0.0, frequency: 0.0, repetition: 1.0 }
    }
}

/// One reply mode's defaults from a profile's sampling defaults file: every field optional (`None`: the next layer decides).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ModeDefault {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    /// As the card states it; served like a request's `top_k` (at most [`TOP_K_CAP`]).
    pub top_k: Option<u64>,
    pub min_p: Option<f64>,
    pub presence: Option<f64>,
    pub frequency: Option<f64>,
    pub repetition: Option<f64>,
}

impl ModeDefault {
    /// Whether this mode sets a penalty that changes logits (it needs a runtime that applies penalties).
    pub fn has_penalty(&self) -> bool {
        self.presence.is_some_and(|v| v != 0.0)
            || self.frequency.is_some_and(|v| v != 0.0)
            || self.repetition.is_some_and(|v| v != 1.0)
    }
}

/// A profile's per-mode sampling defaults (`runtimes/<family>/<model>/config/sampling_defaults.json`, served with
/// `--sampling-defaults`): what a model card recommends with thinking on and off. A chat reply that starts inside a reasoning block takes
/// `thinking`, any other `non_thinking`; plain completions take neither. Schema `rexl3.sampling-defaults.v1`
/// (runtimes/SCHEMA.md "Sampling defaults").
#[derive(Debug, Clone, PartialEq)]
pub struct ModeDefaults {
    pub thinking: ModeDefault,
    pub non_thinking: ModeDefault,
    /// Where the values come from: `{repo, revision, quote}` of the model card.
    pub source: Value,
}

/// The schema id of a sampling defaults file.
pub const SAMPLING_DEFAULTS_SCHEMA: &str = "rexl3.sampling-defaults.v1";
const MODE_KEYS: [&str; 7] =
    ["temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty"];

impl ModeDefaults {
    /// Parse a sampling defaults file. Strict: an unknown key anywhere, a missing `schema`/`source`/mode object, a value of the wrong
    /// type or out of the range a request may send is an error naming it.
    pub fn parse(text: &str) -> Result<Self, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| format!("not JSON: {e}"))?;
        let o = v.as_object().ok_or("must be a JSON object")?;
        for k in o.keys() {
            if !["schema", "source", "thinking", "non_thinking"].contains(&k.as_str()) {
                return Err(format!("unknown key `{k}`"));
            }
        }
        if o.get("schema").and_then(Value::as_str) != Some(SAMPLING_DEFAULTS_SCHEMA) {
            return Err(format!("`schema` must be \"{SAMPLING_DEFAULTS_SCHEMA}\""));
        }
        let source = o.get("source").ok_or("`source` is required")?;
        let so = source.as_object().ok_or("`source` must be an object")?;
        for k in so.keys() {
            if !["repo", "revision", "quote"].contains(&k.as_str()) {
                return Err(format!("unknown key `source.{k}`"));
            }
        }
        for k in ["repo", "revision", "quote"] {
            if !so.get(k).and_then(Value::as_str).is_some_and(|s| !s.trim().is_empty()) {
                return Err(format!("`source.{k}` must be a non-empty string"));
            }
        }
        let rev = so["revision"].as_str().unwrap_or("");
        if rev.len() != 40 || !rev.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
            return Err("`source.revision` must be a full 40-character lowercase commit id".into());
        }
        let mode = |name: &str| -> Result<ModeDefault, String> {
            let m =
                o.get(name).ok_or_else(|| format!("`{name}` is required (an empty object leaves every field to the pack)"))?;
            let m = m.as_object().ok_or_else(|| format!("`{name}` must be an object"))?;
            let mut d = ModeDefault::default();
            for (k, val) in m {
                if !MODE_KEYS.contains(&k.as_str()) {
                    return Err(format!("unknown key `{name}.{k}`"));
                }
                let x = val.as_f64().ok_or_else(|| format!("`{name}.{k}` must be a number"))?;
                let at = |e: String| format!("`{name}.{k}`: {e}");
                match k.as_str() {
                    "temperature" if !(x.is_finite() && x >= 0.0) => return Err(at("must be finite and >= 0".into())),
                    "top_p" | "min_p" if !(x.is_finite() && (0.0..=1.0).contains(&x)) => {
                        return Err(at("must be in [0, 1]".into()))
                    }
                    "top_k" if !(x.fract() == 0.0 && x >= 1.0 && x <= u32::MAX as f64) => {
                        return Err(at("must be a positive integer".into()))
                    }
                    "presence_penalty" | "frequency_penalty" => {
                        penalty::check_additive(if k == "presence_penalty" { "presence_penalty" } else { "frequency_penalty" }, x)
                            .map_err(|e| at(e.message))?
                    }
                    "repetition_penalty" => penalty::check_repetition(x).map_err(|e| at(e.message))?,
                    _ => {}
                }
                match k.as_str() {
                    "temperature" => d.temperature = Some(x),
                    "top_p" => d.top_p = Some(x),
                    "top_k" => d.top_k = Some(x as u64),
                    "min_p" => d.min_p = Some(x),
                    "presence_penalty" => d.presence = Some(x),
                    "frequency_penalty" => d.frequency = Some(x),
                    _ => d.repetition = Some(x),
                }
            }
            Ok(d)
        };
        Ok(Self { thinking: mode("thinking")?, non_thinking: mode("non_thinking")?, source: source.clone() })
    }

    /// Read and parse `path` ([`ModeDefaults::parse`]); the error names the file.
    pub fn from_file(path: &std::path::Path) -> Result<Self, String> {
        let t = std::fs::read_to_string(path).map_err(|e| format!("--sampling-defaults {}: {e}", path.display()))?;
        Self::parse(&t).map_err(|e| format!("--sampling-defaults {}: {e}", path.display()))
    }

    /// The defaults of a reply that starts in reasoning (`thinking`) or not.
    pub fn for_reply(&self, thinking: bool) -> &ModeDefault {
        if thinking {
            &self.thinking
        } else {
            &self.non_thinking
        }
    }

    /// Whether either mode sets a penalty that changes logits.
    pub fn has_penalty(&self) -> bool {
        self.thinking.has_penalty() || self.non_thinking.has_penalty()
    }
}

/// The temperature, top_p, top_k and min_p a request sent (`None`: left out, so a default fills it). `top_k` is already in the served
/// form (0 or -1 mean [`TOP_K_CAP`], larger values are capped at it).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SamplingFields {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<usize>,
    pub min_p: Option<f64>,
}

/// `top_k` as served: 0 (or below) means no cutoff, which is [`TOP_K_CAP`] candidates; larger values are capped at it.
fn served_top_k(k: i64) -> usize {
    if k <= 0 {
        TOP_K_CAP
    } else {
        (k as usize).min(TOP_K_CAP)
    }
}

impl GenDefaults {
    /// These defaults with a profile's per-mode defaults.
    pub fn with_mode(mut self, mode: Option<ModeDefaults>) -> Self {
        self.mode = mode;
        self
    }

    fn mode_for(&self, reply: Option<bool>) -> Option<&ModeDefault> {
        Some(self.mode.as_ref()?.for_reply(reply?))
    }

    /// The sampling a reply runs with: the request's fields, then (for a chat reply, `reply = Some(starts_in_reasoning)`) the profile's
    /// defaults for that mode, then `generation_config.json`, then the built-in values. Plain completions pass `None`.
    pub fn sampling(&self, f: &SamplingFields, seed: u64, reply: Option<bool>) -> Result<Sampling, ApiError> {
        let m = self.mode_for(reply).copied().unwrap_or_default();
        let s = Sampling {
            seed,
            temperature: f.temperature.or(m.temperature).unwrap_or(self.temperature),
            top_p: f.top_p.or(m.top_p).unwrap_or(self.top_p),
            top_k: f.top_k.or(m.top_k.map(|k| served_top_k(k.min(i64::MAX as u64) as i64))).unwrap_or(self.top_k),
            min_p: f.min_p.or(m.min_p).unwrap_or(self.min_p),
        };
        s.validate().map_err(|e| ApiError::bad(e.to_string()))?;
        Ok(s)
    }

    /// The penalty values for the penalty fields a reply's request leaves out: the profile's for a chat reply's mode, else neutral.
    pub fn penalty_default(&self, reply: Option<bool>) -> PenaltyDefault {
        let n = PenaltyDefault::default();
        match self.mode_for(reply) {
            Some(m) => PenaltyDefault {
                presence: m.presence.unwrap_or(n.presence),
                frequency: m.frequency.unwrap_or(n.frequency),
                repetition: m.repetition.unwrap_or(n.repetition),
            },
            None => n,
        }
    }

    /// What a request that sends no sampling field gets, per reply kind (`/v1/models` `sampling_defaults`): `thinking` and
    /// `non_thinking` chat replies, and plain `completions`; with the profile file's `source` (null without one).
    pub fn effective(&self) -> Value {
        let one = |reply: Option<bool>| {
            let s = self.sampling(&SamplingFields::default(), 0, reply).ok();
            let p = self.penalty_default(reply);
            json!({
                "temperature": s.as_ref().map(|s| s.temperature), "top_p": s.as_ref().map(|s| s.top_p),
                "top_k": s.as_ref().map(|s| s.top_k), "min_p": s.as_ref().map(|s| s.min_p),
                "presence_penalty": p.presence, "frequency_penalty": p.frequency, "repetition_penalty": p.repetition,
            })
        };
        json!({
            "thinking": one(Some(true)),
            "non_thinking": one(Some(false)),
            "completions": one(None),
            "source": self.mode.as_ref().map_or(Value::Null, |m| m.source.clone()),
        })
    }
}

/// The penalty fields of a request as sent (`None`: left out, so a default fills it), already range-checked (sampling penalties,
/// `gb_sampling::penalty`; docs/REQUEST_CONTRACT.md "Sampling penalties").
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PenaltyFields {
    pub presence: Option<f64>,
    pub frequency: Option<f64>,
    pub repetition: Option<f64>,
    /// `(token id, bias)`, every bias in [-100, 100].
    pub logit_bias: Vec<(u32, f32)>,
}

impl PenaltyFields {
    /// The penalties a reply runs with: the request's fields, `d` for those it left out. `None` when they are neutral (0, 0, 1, no
    /// bias): the reply then takes exactly the path of a request without them.
    pub fn resolve(&self, d: PenaltyDefault) -> Result<Option<Penalties>, ApiError> {
        let presence = self.presence.unwrap_or(d.presence);
        let frequency = self.frequency.unwrap_or(d.frequency);
        let repetition = self.repetition.unwrap_or(d.repetition);
        // a profile default is checked like a request value (a bad one refuses the request rather than being applied)
        penalty::check_additive("presence_penalty", presence).map_err(penalty_error)?;
        penalty::check_additive("frequency_penalty", frequency).map_err(penalty_error)?;
        penalty::check_repetition(repetition).map_err(penalty_error)?;
        let p = Penalties::new(presence as f32, frequency as f32, repetition as f32, self.logit_bias.clone())
            .map_err(penalty_error)?;
        Ok((!p.is_neutral()).then_some(p))
    }
}

fn penalty_error(e: penalty::PenaltyError) -> ApiError {
    crate::field_policy::bad(e.field, e.message)
}

/// Parse the penalty fields: numbers in range (presence and frequency -2 to 2, repetition above 0 up to 2; refused by name otherwise),
/// and `logit_bias` as an object of token id strings to numbers in [-100, 100].
fn parse_penalties(body: &Value) -> Result<PenaltyFields, ApiError> {
    let field =
        |k: &'static str| -> Result<Option<f64>, ApiError> { num(body, k).map_err(|e| crate::field_policy::bad(k, e.message)) };
    let presence = field("presence_penalty")?;
    let frequency = field("frequency_penalty")?;
    let repetition = field("repetition_penalty")?;
    if let Some(v) = presence {
        penalty::check_additive("presence_penalty", v).map_err(penalty_error)?;
    }
    if let Some(v) = frequency {
        penalty::check_additive("frequency_penalty", v).map_err(penalty_error)?;
    }
    if let Some(v) = repetition {
        penalty::check_repetition(v).map_err(penalty_error)?;
    }
    let mut logit_bias = Vec::new();
    match body.get("logit_bias") {
        None | Some(Value::Null) => {}
        Some(Value::Object(m)) => {
            if m.len() > penalty::MAX_LOGIT_BIAS {
                return Err(crate::field_policy::bad(
                    "logit_bias",
                    format!("logit_bias takes at most {} tokens, got {}", penalty::MAX_LOGIT_BIAS, m.len()),
                ));
            }
            for (k, v) in m {
                let id: u32 =
                    k.parse().ok().filter(|_| k.bytes().all(|b| b.is_ascii_digit())).ok_or_else(|| {
                        crate::field_policy::bad("logit_bias", format!("logit_bias key `{k}` is not a token id"))
                    })?;
                let b = v.as_f64().ok_or_else(|| {
                    crate::field_policy::bad("logit_bias", format!("logit_bias for token {id} must be a number"))
                })?;
                penalty::check_bias(id, b).map_err(penalty_error)?;
                logit_bias.push((id, b as f32));
            }
        }
        Some(_) => return Err(crate::field_policy::bad("logit_bias", "logit_bias must be an object of token ids to numbers")),
    }
    Ok(PenaltyFields { presence, frequency, repetition, logit_bias })
}

impl GenDefaults {
    /// The defaults of the pack in `dir`: its `generation_config.json` where it names a value, the built-in value elsewhere.
    pub fn from_dir(dir: &std::path::Path) -> Self {
        match std::fs::read_to_string(dir.join("generation_config.json"))
            .ok()
            .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        {
            Some(v) => Self::from_generation_config(&v),
            None => Self::default(),
        }
    }

    /// The defaults a `generation_config.json` gives. `top_k` is served like a request's: 0 (the file's way to say "no cutoff", as a
    /// model card that names no top_k means) and -1 are [`TOP_K_CAP`], larger values are capped at it. `min_p` is taken when it is a
    /// probability; a value a request could not send is left at the built-in one rather than refusing every request.
    pub fn from_generation_config(v: &Value) -> Self {
        let mut d = Self::default();
        d.temperature = v.get("temperature").and_then(|x| x.as_f64()).unwrap_or(d.temperature);
        d.top_p = v.get("top_p").and_then(|x| x.as_f64()).unwrap_or(d.top_p);
        d.top_k = v.get("top_k").and_then(|x| x.as_i64()).map(served_top_k).unwrap_or(d.top_k);
        d.min_p = v.get("min_p").and_then(|x| x.as_f64()).filter(|p| (0.0..=1.0).contains(p)).unwrap_or(d.min_p);
        d
    }
}

/// Stop strings a request may carry, and the longest of them in bytes. The reply task searches the held-back text for every stop string after every token, on
/// an async worker: 700,000 strings of 90 bytes (a 62 MiB body) kept one worker busy for 6.8 s of a 64-token reply, and 32 such requests stalled `/health`
/// for a second. OpenAI allows 4; real clients send a handful.
pub const MAX_STOP_STRINGS: usize = 16;
pub const MAX_STOP_BYTES: usize = 1024;

/// The most candidates a row samples from. `top_k` of 0 or -1 means "no cutoff" in the OpenAI-style APIs and any larger value
/// is served as this cap: the engine's candidate window is bounded, so an exact larger `top_k` would need the full row on every
/// step (top_p and min_p still apply inside it). Other negative values are refused. Documented in docs/REQUEST_CONTRACT.md.
pub const TOP_K_CAP: usize = 56;

#[derive(Debug, Clone)]
pub struct Params {
    /// The sampling the reply runs with. [`parse_params`] fills what the request left out from `generation_config.json` and the
    /// built-in values; a chat reply re-resolves it once its mode is known ([`Params::for_reply`]).
    pub sampling: Sampling,
    /// temperature, top_p, top_k and min_p as sent ([`GenDefaults::sampling`] adds the defaults).
    pub fields: SamplingFields,
    pub max_tokens: Option<usize>,
    pub stop: Vec<String>,
    pub stream: bool,
    pub include_usage: bool,
    pub skip_special: bool,
    pub seed: Option<u64>,
    pub return_token_ids: bool,
    /// `"draft": false` asks for the serial reference path (no speculation).
    pub draft: bool,
    /// `"prefix_cache": false` opts this request out of the prefix cache (nothing is looked up, nothing is stored): the uncached reference path.
    pub prefix_cache: bool,
    /// `prompt_logprobs: k` (0 = off, at most [`MAX_PROMPT_LOGPROBS`]): a teacher-forced pass over the prompt that answers, for
    /// each prompt token after the first, its exact full-vocabulary log-softmax given the tokens before it and that position's
    /// top-`k` token ids and values (vLLM's convention: entry 0 is null, entry `i` scores token `i` from the logits after
    /// tokens `0..i`), and samples nothing. The correctness oracle's readout: it is the model's own head, not the sampler's
    /// candidates.
    pub prompt_logprobs: usize,
    /// `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `logit_bias` as sent ([`PenaltyFields::resolve`] adds the
    /// defaults).
    pub penalties: PenaltyFields,
    /// `"uncapped_top_k": true`: sample with no `top_k` cutoff, exactly (`gb_sampling::uncapped`); `sampling.top_k` is then
    /// [`TOP_K_CAP`], the capped form the device and the drafters use.
    pub uncapped_top_k: bool,
}

/// OpenAI's ceiling for `logprobs`/`prompt_logprobs`/`top_logprobs`, and this server's.
pub const MAX_PROMPT_LOGPROBS: usize = 20;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiError {
    pub status: u16,
    pub kind: &'static str,
    pub message: String,
    /// Seconds for a `Retry-After` header (429 and the 503s a client should retry).
    pub retry_after: Option<u32>,
    /// OpenAI's machine-readable `error.code` where one is defined (`context_length_exceeded`); `body()` falls back to the HTTP status
    /// number for the others, as it always has.
    pub code: Option<&'static str>,
    /// The request field the error is about (`messages` for a chat prompt, `prompt` for a completion one), reported when set.
    pub param: Option<String>,
}

/// The `code` OpenAI clients compact their history on (and the one TensorFold sends for every prompt past the window).
pub const CONTEXT_LENGTH_EXCEEDED: &str = "context_length_exceeded";

/// Media content parts. Image parts need the vision path (the chat template renders each as one `<|image_pad|>` token that the
/// request handler expands and fills with encoder output); video and audio are never supported. A part that is refused must
/// never reach the template, which would silently drop the media.
const IMAGE_PART_TYPES: [&str; 3] = ["image_url", "image", "input_image"];
const UNSUPPORTED_PART_TYPES: [&str; 4] = ["video", "video_url", "input_video", "input_audio"];

/// Refuse a chat request whose message contents carry video or audio parts (and image parts too unless `allow_images`), naming the
/// first one found.
pub fn refuse_media(messages: &Value, allow_images: bool) -> Result<(), ApiError> {
    let Some(list) = messages.as_array() else { return Ok(()) };
    for (i, m) in list.iter().enumerate() {
        let Some(parts) = m.get("content").and_then(|c| c.as_array()) else { continue };
        for (j, part) in parts.iter().enumerate() {
            let ty = part.get("type").and_then(|t| t.as_str()).unwrap_or("");
            let image = IMAGE_PART_TYPES.contains(&ty) || part.get("image_url").is_some() || part.get("image").is_some();
            let other = UNSUPPORTED_PART_TYPES.contains(&ty)
                || ["video", "video_url", "input_audio"].iter().any(|k| part.get(*k).is_some());
            if other || (image && !allow_images) {
                return Err(ApiError::bad(format!(
                    "messages[{i}].content[{j}]: `{}` input is not supported by this server{}; send text{}",
                    if ty.is_empty() { "media" } else { ty },
                    if image { " (it was started without image support)" } else { "" },
                    if image { " only" } else { " and images only" }
                )));
            }
        }
    }
    Ok(())
}

impl ApiError {
    pub fn bad(message: impl Into<String>) -> Self {
        Self { status: 400, kind: "invalid_request_error", message: message.into(), retry_after: None, code: None, param: None }
    }
    /// A 5xx (or 429) with a machine-readable `type`.
    pub fn status(status: u16, kind: &'static str, message: impl Into<String>) -> Self {
        Self { status, kind, message: message.into(), retry_after: None, code: None, param: None }
    }
    /// A prompt that cannot fit the context window: 400 with OpenAI's `context_length_exceeded` code, naming `messages` as the field
    /// that is too long (the chat endpoint's; see [`ApiError::for_field`]). `message` begins "This model's maximum context length is
    /// N tokens".
    pub fn context_length(message: impl Into<String>) -> Self {
        Self { code: Some(CONTEXT_LENGTH_EXCEEDED), param: Some("messages".into()), ..Self::bad(message) }
    }
    /// The same error for an endpoint whose prompt arrives in another field (`/v1/completions` reads `prompt`): an error that names no
    /// field is left alone.
    pub fn for_field(mut self, field: &'static str) -> Self {
        if self.param.is_some() {
            self.param = Some(field.into());
        }
        self
    }
    /// A machine-readable `code` (the body's `code` is the status otherwise).
    pub fn with_code(mut self, code: &'static str) -> Self {
        self.code = Some(code);
        self
    }
    pub fn retry_after(mut self, secs: u32) -> Self {
        self.retry_after = Some(secs);
        self
    }
    pub fn body(&self) -> Value {
        let code = match self.code {
            Some(c) => json!(c),
            None => json!(self.status),
        };
        let mut error = json!({"message": self.message, "type": self.kind, "code": code});
        if let Some(p) = &self.param {
            error["param"] = json!(p);
        }
        json!({ "error": error })
    }
}

fn num(body: &Value, key: &str) -> Result<Option<f64>, ApiError> {
    match body.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_f64().map(Some).ok_or_else(|| ApiError::bad(format!("{key} must be a number"))),
    }
}

/// Read the sampling and delivery options common to chat and plain completions.
pub fn parse_params(body: &Value, d: &GenDefaults) -> Result<Params, ApiError> {
    let names: Vec<String> = crate::reasoning_controls::TOP_LEVEL_FIELDS.iter().map(|s| s.to_string()).collect();
    parse_params_with(body, d, &names)
}

/// [`parse_params`] for a model whose reasoning capabilities know the top-level fields `reasoning`
/// (`reasoning_controls::known_top_level`).
pub fn parse_params_with(body: &Value, d: &GenDefaults, reasoning: &[String]) -> Result<Params, ApiError> {
    crate::field_policy::validate_fields_with(body, reasoning)?;
    // `n` is 1 or absent. Anything else is refused: `2.5`, `"3"`, `-1`, `true` and `0` used to be read as "not a number above 1" and answered with one
    // choice, as if the client had asked for 1
    match body.get("n") {
        None | Some(Value::Null) => {}
        Some(v) if v.as_f64() == Some(1.0) => {}
        Some(v) if v.as_u64().is_some_and(|n| n > 1) => return Err(ApiError::bad("n > 1 is not supported by this server")),
        Some(_) => return Err(ApiError::bad("n must be 1 (this server answers one choice per request)")),
    }
    let penalties = parse_penalties(body)?;
    let top_k = match num(body, "top_k")? {
        None => None,
        Some(k) if k.fract() != 0.0 => return Err(crate::field_policy::bad("top_k", "top_k must be an integer")),
        // 0 and -1 are the two "no cutoff" spellings (OpenAI-style and vLLM); any other negative is a client error (D200)
        Some(k) if k == 0.0 || k == -1.0 => Some(TOP_K_CAP),
        Some(k) if k < 0.0 => {
            return Err(crate::field_policy::bad(
                "top_k",
                format!("top_k must be -1, 0 or a positive integer (served up to {TOP_K_CAP})"),
            ))
        }
        Some(k) => Some((k as usize).min(TOP_K_CAP)),
    };
    // `uncapped_top_k: true` asks for no top_k cutoff, exactly (docs/REQUEST_CONTRACT.md "No top_k cutoff"): a row is sampled as the
    // whole vocabulary samples it. It goes with `top_k` left out, 0 or -1; the capped form those take (TOP_K_CAP) is what the device and
    // the drafters use, and what a row keeps where the exact answer is not served (top_p on without min_p, a response_format)
    let uncapped_top_k = crate::field_policy::boolean(body, "uncapped_top_k", false)?;
    let top_k = if uncapped_top_k {
        if num(body, "top_k")?.is_some_and(|k| k > 0.0) {
            return Err(crate::field_policy::bad(
                "uncapped_top_k",
                "uncapped_top_k asks for no top_k cutoff: leave top_k out or send 0 or -1",
            ));
        }
        Some(TOP_K_CAP)
    } else {
        top_k
    };
    let fields =
        SamplingFields { temperature: num(body, "temperature")?, top_p: num(body, "top_p")?, top_k, min_p: num(body, "min_p")? };
    let seed = match body.get("seed") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_u64().ok_or_else(|| ApiError::bad("seed must be a non-negative integer"))? & ((1u64 << 63) - 1)),
    };
    // the request's own values are checked here, whatever defaults later fill the rest
    Sampling {
        seed: 0,
        temperature: fields.temperature.unwrap_or(0.0),
        top_k: 1,
        top_p: fields.top_p.unwrap_or(1.0),
        min_p: fields.min_p.unwrap_or(0.0),
    }
    .validate()
    .map_err(|e| ApiError::bad(e.to_string()))?;
    let sampling = d.sampling(&fields, seed.unwrap_or(0), None)?;
    // Validate both aliases even if one wins. Huge integral counts are clipped later to the actual context room.
    let count = |k: &'static str| -> Result<Option<usize>, ApiError> {
        match num(body, k)? {
            Some(v) if v < 1.0 || v.fract() != 0.0 => Err(crate::field_policy::bad(k, format!("{k} must be a positive integer"))),
            Some(v) => Ok(Some(v as usize)),
            None => Ok(None),
        }
    };
    let completion_count = count("max_completion_tokens")?;
    let legacy_count = count("max_tokens")?;
    let max_tokens = completion_count.or(legacy_count);
    let stop = match body.get("stop") {
        None | Some(Value::Null) => vec![],
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .map(|x| x.as_str().map(str::to_string).ok_or_else(|| ApiError::bad("stop must be strings")))
            .collect::<Result<_, _>>()?,
        Some(_) => return Err(ApiError::bad("stop must be a string or a list of strings")),
    };
    let stop: Vec<String> = stop.into_iter().filter(|s| !s.is_empty()).collect();
    if stop.len() > MAX_STOP_STRINGS {
        return Err(ApiError::bad(format!("stop takes at most {MAX_STOP_STRINGS} strings, got {}", stop.len())));
    }
    if let Some(s) = stop.iter().find(|s| s.len() > MAX_STOP_BYTES) {
        return Err(ApiError::bad(format!("a stop string is at most {MAX_STOP_BYTES} bytes, got one of {}", s.len())));
    }
    let stream = crate::field_policy::boolean(body, "stream", false)?;
    let include_usage = crate::field_policy::boolean(body.get("stream_options").unwrap_or(&Value::Null), "include_usage", false)?;
    let skip_special = crate::field_policy::boolean(body, "skip_special_tokens", true)?;
    let return_token_ids = crate::field_policy::boolean(body, "return_token_ids", false)?;
    let draft = crate::field_policy::boolean(body, "draft", true)?;
    let prefix_cache = crate::field_policy::boolean(body, "prefix_cache", true)?;
    // `prompt_logprobs` is the oracle readout (a teacher-forced pass over the prompt). `logprobs` and `top_logprobs` are the OpenAI
    // names for the log-probabilities of GENERATED tokens, which are not served: alone, a non-neutral value is refused by name (it
    // must not turn a completion into a readout that generates nothing); beside an explicit `prompt_logprobs` they are tolerated.
    let k_of = |v: &Value| -> Option<usize> {
        match v {
            Value::Bool(true) => Some(1),
            Value::Bool(false) | Value::Null => Some(0),
            Value::Number(n) => n.as_u64().filter(|&k| (k as usize) <= MAX_PROMPT_LOGPROBS).map(|k| k as usize),
            _ => None,
        }
    };
    let mut generated = None;
    for field in ["logprobs", "top_logprobs"] {
        if let Some(v) = crate::field_policy::non_null(body, field) {
            match k_of(v) {
                Some(0) => {}
                Some(_) => generated = generated.or(Some(field)),
                None => {
                    return Err(crate::field_policy::bad(
                        field,
                        format!("{field} must be a boolean or an integer from 0 to {MAX_PROMPT_LOGPROBS}"),
                    ))
                }
            }
        }
    }
    let prompt_logprobs = match crate::field_policy::non_null(body, "prompt_logprobs") {
        // `false` is neutral for `logprobs` / `top_logprobs` above, but `prompt_logprobs` takes a count (`true` = 1) and keeps
        // refusing `false`, as it did before and as docs/user/api/chat-completions.md says
        Some(v) => match k_of(v).filter(|_| !matches!(v, Value::Bool(false))) {
            Some(k) => k,
            None => {
                return Err(crate::field_policy::bad(
                    "prompt_logprobs",
                    format!("prompt_logprobs must be an integer from 0 to {MAX_PROMPT_LOGPROBS}"),
                ))
            }
        },
        None => {
            if let Some(field) = generated {
                return Err(crate::field_policy::bad(
                    field,
                    format!(
                        "{field}: log-probabilities of generated tokens are not supported by this server; /v1/completions serves \
                         a teacher-forced readout of the prompt as prompt_logprobs (an integer from 0 to {MAX_PROMPT_LOGPROBS})"
                    ),
                ));
            }
            0
        }
    };
    Ok(Params {
        sampling,
        fields,
        max_tokens,
        stop,
        stream,
        include_usage,
        skip_special,
        seed,
        return_token_ids,
        draft,
        prefix_cache,
        prompt_logprobs,
        penalties,
        uncapped_top_k,
    })
}

impl Params {
    /// Re-resolve the sampling for a chat reply whose mode is now known (`thinking`: it starts inside a reasoning block): the profile's
    /// defaults for that mode fill what the request left out ([`GenDefaults::sampling`]). The seed is kept.
    pub fn for_reply(&mut self, d: &GenDefaults, thinking: bool) -> Result<(), ApiError> {
        self.sampling = d.sampling(&self.fields, self.sampling.seed, Some(thinking))?;
        Ok(())
    }
}

/// The kwargs of a chat request under the server's original policy (`reasoning_caps::ReasoningCapabilities::legacy` with the default
/// `--default-thinking off`): [`chat_template_kwargs_base`] plus `enable_thinking: false` when neither it nor `reasoning_effort` is given.
pub fn chat_template_kwargs(body: &Value) -> Result<Map<String, Value>, ApiError> {
    let mut kw = chat_template_kwargs_base(body)?;
    // Real-work default: an omitted effort does not open a think block. Explicit reasoning_effort or enable_thinking still wins.
    if !kw.contains_key("enable_thinking") && !kw.contains_key("reasoning_effort") {
        kw.insert("enable_thinking".into(), Value::Bool(false));
    }
    Ok(kw)
}

/// The request's own `chat_template_kwargs` with its `tools` added (unless `tool_choice` is `"none"`), `tool_choice` checked; no
/// thinking default (that is `reasoning_controls::resolve`'s).
pub fn chat_template_kwargs_base(body: &Value) -> Result<Map<String, Value>, ApiError> {
    crate::field_policy::validate_tools(body.get("tools"))?;
    let mut kw = match body.get("chat_template_kwargs") {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(m)) => m.clone(),
        Some(_) => return Err(ApiError::bad("chat_template_kwargs must be an object")),
    };
    // auto, none, required or a function in `tools` (`tool_choice::ToolChoice`); every other form is a 400 naming the field. The template
    // sees every tool whatever is forced: the forcing is the reply's grammar (`tool_choice`), not a different prompt.
    crate::tool_choice::ToolChoice::parse(body)?;
    let tools_off = body.get("tool_choice").and_then(|c| c.as_str()) == Some("none");
    if let Some(t) = body.get("tools") {
        if !t.is_null() && !tools_off {
            let mut tools = t.clone();
            // `strict` says how the reply is held (`strict_tools`): the model reads the same prompt with and without it
            for f in tools.as_array_mut().into_iter().flatten().filter_map(|t| t.get_mut("function")?.as_object_mut()) {
                f.remove("strict");
            }
            kw.insert("tools".into(), tools);
        }
    }
    Ok(kw)
}

/// The token ids of a `/v1/completions` prompt given as an array: a flat list of integers, or a list that holds exactly one such list (OpenAI's batch form
/// with a single prompt). `None` when it is empty or any element is not an integer in `0..=u32::MAX`: such an element used to be cut to 32 bits (an id of
/// 2^32 + 5 became token 5) or silently dropped (`[[1, "a", 2.5]]` became `[1]`), so the model answered a prompt the client did not send.
pub fn token_prompt(a: &[Value]) -> Option<Vec<u32>> {
    let flat = |a: &[Value]| -> Option<Vec<u32>> { a.iter().map(|x| x.as_u64().and_then(|v| u32::try_from(v).ok())).collect() };
    let ids = match a {
        [Value::Array(inner)] => flat(inner)?,
        _ => flat(a)?,
    };
    (!ids.is_empty()).then_some(ids)
}

pub fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

pub fn finish_str(f: Option<gb_engine::FinishReason>, stop_string: bool) -> &'static str {
    match (f, stop_string) {
        (_, true) => "stop",
        (Some(gb_engine::FinishReason::Length), _) => "length",
        _ => "stop",
    }
}

/// A reply that ended after calling tools finishes as `"tool_calls"`; one cut short by the length limit stays `"length"`.
pub fn finish_with_calls(finish: &'static str, calls: usize) -> &'static str {
    if finish == "stop" && calls > 0 {
        "tool_calls"
    } else {
        finish
    }
}

/// The `usage` block of a reply. `cached`: prompt tokens a prefix-cache hit supplied (they were not prefilled for this request); `reasoning`: the
/// completion tokens spent thinking, through the closing marker (see `reasoning::ReasoningCount`).
pub fn usage_json(
    prompt: usize,
    completion: usize,
    drafted: u64,
    accepted: u64,
    rounds: u64,
    cached: usize,
    reasoning: usize,
) -> Value {
    json!({
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        // OpenAI's detail objects: clients and dashboards read them. `cached_tokens` is the prompt tokens a prefix-cache hit supplied (they were
        // not prefilled for this request); `reasoning_tokens` is the completion tokens spent thinking
        "prompt_tokens_details": {"cached_tokens": cached},
        "completion_tokens_details": {"reasoning_tokens": reasoning},
        // speculation counters, so a client can prove which decoding path ran (tools/gates.py reads these)
        "spec": {"drafted": drafted, "accepted": accepted, "rounds": rounds},
    })
}

#[cfg(test)]
mod media_tests {
    use super::*;

    #[test]
    fn text_parts_pass_and_media_parts_are_refused_by_name() {
        let ok = json!([{"role": "user", "content": "hi"}, {"role": "user", "content": [{"type": "text", "text": "hi"}]}]);
        assert!(refuse_media(&ok, false).is_ok());
        let img = json!([{"role": "user", "content": [{"type": "text", "text": "what is this"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]);
        assert!(refuse_media(&img, true).is_ok(), "images pass when the server can encode them");
        let e = refuse_media(&img, false).unwrap_err();
        assert_eq!(e.status, 400);
        assert!(e.message.contains("messages[0].content[1]") && e.message.contains("image_url"), "{}", e.message);
        // a part identified only by its key (the template accepts `image` / `image_url` keys without a type)
        let keyed = json!([{"role": "user", "content": [{"image": "x"}]}]);
        assert!(refuse_media(&keyed, false).is_err());
        assert!(
            refuse_media(&json!([{"role": "user", "content": [{"type": "video", "video": "x"}]}]), true).is_err(),
            "video is refused either way"
        );
        assert!(refuse_media(&json!("not a list"), false).is_ok(), "shape errors belong to the caller");
    }
}

#[cfg(test)]
mod error_body_tests {
    use super::*;

    #[test]
    fn the_context_error_has_openais_code_type_and_param_and_the_rest_keep_the_status_as_code() {
        let b = ApiError::context_length("This model's maximum context length is 8 tokens.").body();
        assert_eq!(
            b,
            json!({"error": {"message": "This model's maximum context length is 8 tokens.", "type": "invalid_request_error",
                             "code": "context_length_exceeded", "param": "messages"}})
        );
        let b = ApiError::bad("n > 1 is not supported by this server").body();
        assert_eq!(b["error"]["code"], 400);
        assert!(b["error"].get("param").is_none());
        let b = ApiError::status(429, "server_overloaded", "full").body();
        assert_eq!((b["error"]["code"].clone(), b["error"]["type"].clone()), (json!(429), json!("server_overloaded")));
    }
}

#[cfg(test)]
mod usage_tests {
    use super::*;

    #[test]
    fn usage_has_openais_detail_objects_beside_the_totals_and_the_spec_block() {
        let u = usage_json(10, 5, 8, 3, 2, 4, 5);
        assert_eq!(
            u,
            json!({
                "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
                "prompt_tokens_details": {"cached_tokens": 4},
                "completion_tokens_details": {"reasoning_tokens": 5},
                "spec": {"drafted": 8, "accepted": 3, "rounds": 2},
            })
        );
    }
}

#[cfg(test)]
mod finish_tests {
    use super::*;

    #[test]
    fn a_reply_that_called_tools_finishes_as_tool_calls_unless_it_was_cut_off() {
        assert_eq!(finish_with_calls("stop", 1), "tool_calls");
        assert_eq!(finish_with_calls("stop", 3), "tool_calls");
        assert_eq!(finish_with_calls("stop", 0), "stop");
        assert_eq!(finish_with_calls("length", 2), "length", "a call cut off by the length limit is still a length finish");
        assert_eq!(finish_with_calls("length", 0), "length");
        // composed with the engine's own reason, as the server does
        assert_eq!(finish_with_calls(finish_str(None, false), 1), "tool_calls");
        assert_eq!(finish_with_calls(finish_str(Some(gb_engine::FinishReason::Length), false), 1), "length");
        assert_eq!(
            finish_with_calls(finish_str(Some(gb_engine::FinishReason::Length), true), 1),
            "tool_calls",
            "a stop string wins over the limit"
        );
    }
}

#[cfg(test)]
mod tool_choice_tests {
    use super::*;

    #[test]
    fn tool_choice_auto_none_and_forcing_keep_the_tools_and_other_forms_are_refused() {
        let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]);
        let auto = chat_template_kwargs(&json!({"tools": tools, "tool_choice": "auto"})).unwrap();
        assert!(auto.contains_key("tools"));
        let none = chat_template_kwargs(&json!({"tools": tools, "tool_choice": "none"})).unwrap();
        assert!(!none.contains_key("tools"), "tool_choice none hides the tools from the model");
        for forced in [json!("required"), json!({"type": "function", "function": {"name": "f"}})] {
            let kw = chat_template_kwargs(&json!({"tools": tools, "tool_choice": forced})).unwrap();
            assert_eq!(kw["tools"], tools, "a forced reply's template sees every tool");
        }
        for bad in [json!("any"), json!({"type": "function", "function": {"name": "g"}}), json!(1)] {
            let e = chat_template_kwargs(&json!({"tools": tools, "tool_choice": bad})).unwrap_err();
            assert_eq!(e.param.as_deref(), Some("tool_choice"), "{}", e.message);
        }
    }
}

/// Draft trees (docs/TREE_DRAFTING.md, "Sampler state that depends on the path"): every row of a verify window is sampled with the keyed
/// sampler at its own absolute position, from its own logits, so siblings share the draw of their depth. Sampling penalties read the
/// tokens generated so far, so a node's penalised sample depends on its OWN root path: the engine gives each node exactly that path's
/// history (`constraint::walk_with`; proven by `gb_engine`'s `penalised_tree_rounds_equal_serial_decoding` in `tests/tree_rounds.rs` and by
/// `penalised_drafted_replies_equal_serial_replies` in `tests/penalties.rs`). Penalties that can raise a token are accepted: such a row
/// is always recomputed from the backend's full logits row, so a node is sampled exactly whatever lies outside the candidate cut. What
/// stays refused is anything out of range.
#[cfg(test)]
mod tree_safety_tests {
    use super::*;

    #[test]
    fn penalties_out_of_range_are_refused_by_name() {
        let d = GenDefaults::default();
        for (field, value) in [
            ("logit_bias", json!({"1234": 100.5})),
            ("logit_bias", json!({"1234": -100.5})),
            ("logit_bias", json!({"x": -1})),
            ("logit_bias", json!({"-3": -1})),
            ("logit_bias", json!({"7": "low"})),
            ("logit_bias", json!([1, 2])),
            ("presence_penalty", json!(-2.5)),
            ("presence_penalty", json!(2.5)),
            ("frequency_penalty", json!(-2.01)),
            ("frequency_penalty", json!("high")),
            ("repetition_penalty", json!(0)),
            ("repetition_penalty", json!(-1)),
            ("repetition_penalty", json!(1e-60)),
            ("repetition_penalty", json!(2.01)),
        ] {
            let e = parse_params(&json!({ field: value }), &d).unwrap_err();
            assert_eq!(e.param.as_deref(), Some(field), "{field} {value}: {}", e.message);
            assert!(e.message.contains(field), "{field}: {}", e.message);
        }
        let many: Map<String, Value> = (0..=penalty::MAX_LOGIT_BIAS).map(|i| (i.to_string(), json!(-1))).collect();
        assert!(parse_params(&json!({ "logit_bias": many }), &d).is_err());
        // values that raise a token are accepted (the engine reads the full row for them)
        let raising = parse_params(
            &json!({"presence_penalty": -1.5, "frequency_penalty": -2, "repetition_penalty": 0.5, "logit_bias": {"7": 100}}),
            &d,
        )
        .unwrap();
        let got = raising.penalties.resolve(PenaltyDefault::default()).unwrap().unwrap();
        assert!(!got.lowers_only(), "{got:?}");
    }

    /// `uncapped_top_k`: off unless sent; with it, `top_k` is the capped form (56) and a positive `top_k` is refused by name; `top_k`
    /// 0 or -1 alone keeps meaning 56 candidates.
    #[test]
    fn uncapped_top_k_is_opt_in_and_refuses_a_positive_top_k() {
        let d = GenDefaults::default();
        for body in
            [json!({}), json!({"top_k": -1}), json!({"top_k": 0}), json!({"top_k": 100}), json!({"uncapped_top_k": false})]
        {
            assert!(!parse_params(&body, &d).unwrap().uncapped_top_k, "{body}");
        }
        assert_eq!(parse_params(&json!({"top_k": -1}), &d).unwrap().sampling.top_k, TOP_K_CAP);
        for body in [
            json!({"uncapped_top_k": true}),
            json!({"uncapped_top_k": true, "top_k": 0}),
            json!({"uncapped_top_k": true, "top_k": -1}),
        ] {
            let p = parse_params(&body, &d).unwrap();
            assert!(p.uncapped_top_k, "{body}");
            assert_eq!(p.sampling.top_k, TOP_K_CAP, "{body}: the capped form, never the default 20");
        }
        let e = parse_params(&json!({"uncapped_top_k": true, "top_k": 20}), &d).unwrap_err();
        assert_eq!((e.status, e.param.as_deref()), (400, Some("uncapped_top_k")));
        let e = parse_params(&json!({"uncapped_top_k": 1}), &d).unwrap_err();
        assert_eq!((e.status, e.param.as_deref()), (400, Some("uncapped_top_k")));
    }

    #[test]
    fn neutral_values_resolve_to_no_penalties_and_the_rest_to_vllm_values() {
        let d = GenDefaults::default();
        let neutral = parse_params(
            &json!({"presence_penalty": 0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "logit_bias": {"5": 0}}),
            &d,
        )
        .unwrap();
        assert_eq!(neutral.penalties.resolve(PenaltyDefault::default()).unwrap(), None);
        assert_eq!(parse_params(&json!({}), &d).unwrap().penalties.resolve(PenaltyDefault::default()).unwrap(), None);
        let p = parse_params(
            &json!({"presence_penalty": 1.5, "frequency_penalty": 0.25, "repetition_penalty": 1.05, "logit_bias": {"9": -100, "3": -1.5}}),
            &d,
        )
        .unwrap();
        let got = p.penalties.resolve(PenaltyDefault::default()).unwrap().unwrap();
        assert_eq!(got, Penalties { presence: 1.5, frequency: 0.25, repetition: 1.05, logit_bias: vec![(3, -1.5), (9, -100.0)] });
    }

    fn file(thinking: Value, non_thinking: Value) -> String {
        json!({
            "schema": SAMPLING_DEFAULTS_SCHEMA,
            "source": {"repo": "Qwen/Qwen4-35B-A3B", "revision": "c06f0c19d9411aba77f8d5948f69ae825c7161cb", "quote": "card line"},
            "thinking": thinking, "non_thinking": non_thinking,
        })
        .to_string()
    }

    fn card() -> GenDefaults {
        let m = ModeDefaults::parse(&file(
            json!({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.05}),
            json!({"temperature": 0.7, "top_p": 0.8, "top_k": 100, "min_p": 0.0, "presence_penalty": 1.5}),
        ))
        .unwrap();
        // the pack: temperature 0.9, top_p 0.9, top_k 30
        GenDefaults { temperature: 0.9, top_p: 0.9, top_k: 30, min_p: 0.0, mode: Some(m) }
    }

    /// A pack's `generation_config.json` gives the defaults a request leaves out, `min_p` included, and its `top_k` is served like a
    /// request's.
    #[test]
    fn a_packs_generation_config_gives_min_p_and_a_served_top_k() {
        // mutation: leave `min_p` at 0.0 in `GenDefaults::sampling`, or pass the file's `top_k` through unserved
        let d = GenDefaults::from_generation_config(
            &json!({"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.005, "eos_token_id": 2}),
        );
        assert_eq!((d.temperature, d.top_p, d.top_k, d.min_p), (1.0, 1.0, TOP_K_CAP, 0.005));
        for reply in [None, Some(false), Some(true)] {
            let s = d.sampling(&SamplingFields::default(), 7, reply).unwrap();
            assert_eq!((s.temperature, s.top_p, s.top_k, s.min_p, s.seed), (1.0, 1.0, TOP_K_CAP, 0.005, 7));
        }
        let mut p = parse_params(&json!({}), &d).unwrap();
        assert_eq!(p.sampling.min_p, 0.005);
        p.for_reply(&d, true).unwrap();
        assert_eq!(p.sampling.min_p, 0.005);
        // a request's value wins, an explicit 0 included
        assert_eq!(parse_params(&json!({"min_p": 0}), &d).unwrap().sampling.min_p, 0.0);
        assert_eq!(parse_params(&json!({"min_p": 0.2, "top_k": 3}), &d).unwrap().sampling.top_k, 3);
        // `/v1/models` reports it
        assert_eq!(d.effective()["completions"]["min_p"], json!(0.005));
        assert_eq!(d.effective()["thinking"]["top_k"], json!(TOP_K_CAP));
        // a profile's mode value is the layer above the pack's
        let m = ModeDefaults::parse(&file(json!({"min_p": 0.1}), json!({}))).unwrap();
        let with_mode = d.clone().with_mode(Some(m));
        assert_eq!(with_mode.sampling(&SamplingFields::default(), 0, Some(true)).unwrap().min_p, 0.1);
        assert_eq!(with_mode.sampling(&SamplingFields::default(), 0, Some(false)).unwrap().min_p, 0.005);
        // top_k: -1 and values above the cap are served as the cap, a value inside it as it is; a file without the keys keeps the built-in
        assert_eq!(GenDefaults::from_generation_config(&json!({"top_k": -1})).top_k, TOP_K_CAP);
        assert_eq!(GenDefaults::from_generation_config(&json!({"top_k": 100})).top_k, TOP_K_CAP);
        assert_eq!(GenDefaults::from_generation_config(&json!({"top_k": 40})).top_k, 40);
        let none = GenDefaults::from_generation_config(&json!({"eos_token_id": [2]}));
        assert_eq!((none.temperature, none.top_p, none.top_k, none.min_p), (1.0, 0.95, 20, 0.0));
        // a min_p no request could send is not taken
        for bad in [json!(1.5), json!(-0.1), json!("0.1"), Value::Null] {
            assert_eq!(GenDefaults::from_generation_config(&json!({"min_p": bad})).min_p, 0.0);
        }
    }

    /// Each layer decides exactly where the layer above it is silent: request, then the profile's mode, then the pack, then built-in.
    #[test]
    fn a_profile_default_fills_only_the_fields_a_request_leaves_out() {
        // mutation: give the profile precedence over the request, or skip the profile layer, in `GenDefaults::sampling`
        let d = card();
        let mut p = parse_params(&json!({}), &d).unwrap();
        // before the mode is known (and for plain completions): the pack and built-in values
        assert_eq!((p.sampling.temperature, p.sampling.top_p, p.sampling.top_k, p.sampling.min_p), (0.9, 0.9, 30, 0.0));
        p.for_reply(&d, false).unwrap();
        // the card's top_k 100 is served like a request's 100: capped at TOP_K_CAP
        assert_eq!((p.sampling.temperature, p.sampling.top_p, p.sampling.top_k), (0.7, 0.8, TOP_K_CAP));
        p.for_reply(&d, true).unwrap();
        assert_eq!((p.sampling.temperature, p.sampling.top_p, p.sampling.top_k), (1.0, 0.95, 20));
        // the request's own values win, an explicit 0 included
        let mut p = parse_params(&json!({"temperature": 0, "top_p": 1.0, "top_k": 5, "min_p": 0.1, "seed": 3}), &d).unwrap();
        p.for_reply(&d, false).unwrap();
        assert_eq!(
            (p.sampling.temperature, p.sampling.top_p, p.sampling.top_k, p.sampling.min_p, p.sampling.seed),
            (0.0, 1.0, 5, 0.1, 3)
        );
        // penalties: the mode's default where the request is silent, an explicit neutral value beats it, completions take none
        let silent = parse_params(&json!({}), &d).unwrap().penalties;
        assert_eq!(silent.resolve(d.penalty_default(Some(false))).unwrap().map(|p| p.presence), Some(1.5));
        assert_eq!(silent.resolve(d.penalty_default(Some(true))).unwrap().map(|p| p.repetition), Some(1.05));
        assert_eq!(silent.resolve(d.penalty_default(None)).unwrap(), None, "plain completions take no profile default");
        let explicit = parse_params(&json!({"presence_penalty": 0}), &d).unwrap().penalties;
        assert_eq!(explicit.resolve(d.penalty_default(Some(false))).unwrap(), None, "an explicit 0 beats the default");
        // without a profile file: the pack, then built-in, whatever the mode
        let pack = GenDefaults { mode: None, ..card() };
        let mut p = parse_params(&json!({}), &pack).unwrap();
        p.for_reply(&pack, false).unwrap();
        assert_eq!((p.sampling.temperature, p.sampling.top_p, p.sampling.top_k), (0.9, 0.9, 30));
        assert_eq!(pack.penalty_default(Some(false)), PenaltyDefault::default());
        // a request value out of range is refused whatever the defaults
        assert!(parse_params(&json!({"top_p": 1.5}), &d).is_err());
        // a default out of range is refused like a request value, never applied
        assert!(silent.resolve(PenaltyDefault { presence: -2.5, ..Default::default() }).is_err());
    }

    /// Every sampling defaults file a runtime entry ships parses under the rules `--sampling-defaults` applies.
    #[test]
    fn every_shipped_sampling_defaults_file_parses() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runtimes");
        let mut n = 0;
        for family in std::fs::read_dir(&root).unwrap().flatten() {
            let Ok(models) = std::fs::read_dir(family.path()) else { continue };
            for model in models.flatten() {
                // A runtime entry is either flat (`<model>/config/...`) or versioned (`<model>/LATEST` naming one of
                // `<model>/v<N>/`); every version a versioned entry ships is checked, not only the one LATEST names.
                let mut dirs = vec![model.path()];
                if model.path().join("LATEST").is_file() {
                    let Ok(versions) = std::fs::read_dir(model.path()) else { continue };
                    dirs = versions.flatten().map(|v| v.path()).filter(|v| v.is_dir()).collect();
                }
                for dir in dirs {
                    let f = dir.join("config/sampling_defaults.json");
                    if f.is_file() {
                        n += 1;
                        let m = ModeDefaults::from_file(&f).unwrap_or_else(|e| panic!("{}: {e}", f.display()));
                        assert!(m.source["repo"].as_str().is_some_and(|r| r.contains('/')), "{}", f.display());
                    }
                }
            }
        }
        assert!(n >= 1, "no sampling defaults file found under {}", root.display());
    }

    /// The file is strict: unknown keys, missing parts, wrong types and out-of-range values are refused by name.
    #[test]
    fn a_sampling_defaults_file_is_parsed_strictly() {
        // mutation: drop the unknown-key check, the revision check or a range check in `ModeDefaults::parse`
        assert!(ModeDefaults::parse(&file(json!({}), json!({}))).is_ok());
        let m = ModeDefaults::parse(&file(json!({}), json!({"presence_penalty": 1.5}))).unwrap();
        assert!(m.has_penalty() && m.non_thinking.has_penalty() && !m.thinking.has_penalty());
        assert!(!ModeDefaults::parse(&file(json!({"presence_penalty": 0, "repetition_penalty": 1}), json!({})))
            .unwrap()
            .has_penalty());
        let refused = |thinking: Value, non: Value, needle: &str| {
            let e = ModeDefaults::parse(&file(thinking, non)).unwrap_err();
            assert!(e.contains(needle), "{needle}: {e}");
        };
        refused(json!({"temprature": 1.0}), json!({}), "unknown key `thinking.temprature`");
        refused(json!({}), json!({"top_p": 1.2}), "non_thinking.top_p");
        refused(json!({}), json!({"min_p": -0.1}), "non_thinking.min_p");
        refused(json!({}), json!({"temperature": -1}), "non_thinking.temperature");
        refused(json!({}), json!({"top_k": 2.5}), "non_thinking.top_k");
        refused(json!({}), json!({"top_k": 0}), "non_thinking.top_k");
        refused(json!({}), json!({"presence_penalty": 2.5}), "non_thinking.presence_penalty");
        refused(json!({"repetition_penalty": 0}), json!({}), "thinking.repetition_penalty");
        refused(json!({}), json!({"temperature": "0.7"}), "must be a number");
        let mut v: Value = serde_json::from_str(&file(json!({}), json!({}))).unwrap();
        v["extra"] = json!(1);
        assert!(ModeDefaults::parse(&v.to_string()).unwrap_err().contains("unknown key `extra`"));
        for (k, bad) in [("schema", json!("v2")), ("source", json!("Qwen")), ("thinking", json!(null))] {
            let mut v: Value = serde_json::from_str(&file(json!({}), json!({}))).unwrap();
            v[k] = bad;
            assert!(ModeDefaults::parse(&v.to_string()).is_err(), "{k}");
        }
        let mut v: Value = serde_json::from_str(&file(json!({}), json!({}))).unwrap();
        v["source"]["revision"] = json!("main");
        assert!(ModeDefaults::parse(&v.to_string()).unwrap_err().contains("source.revision"));
        let mut v: Value = serde_json::from_str(&file(json!({}), json!({}))).unwrap();
        v.as_object_mut().unwrap().remove("non_thinking");
        assert!(ModeDefaults::parse(&v.to_string()).unwrap_err().contains("`non_thinking` is required"));
    }
}

#[cfg(test)]
mod top_k_tests {
    use super::*;

    /// D200: `top_k` keeps an explicit cap of [`TOP_K_CAP`]; `0` and `-1` mean no cutoff (served as the cap), larger values are
    /// served as the cap, and any other negative value is refused by name.
    #[test]
    fn top_k_is_capped_and_only_minus_one_and_zero_mean_no_cutoff() {
        let d = GenDefaults::default();
        let k = |v: Value| parse_params(&json!({ "top_k": v }), &d).map(|p| p.sampling.top_k);
        assert_eq!(k(json!(0)).unwrap(), TOP_K_CAP);
        assert_eq!(k(json!(-1)).unwrap(), TOP_K_CAP);
        assert_eq!(k(json!(-1.0)).unwrap(), TOP_K_CAP);
        assert_eq!(k(json!(1)).unwrap(), 1);
        assert_eq!(k(json!(TOP_K_CAP)).unwrap(), TOP_K_CAP);
        assert_eq!(k(json!(100)).unwrap(), TOP_K_CAP);
        for bad in [json!(-2), json!(-100), json!(-1.5), json!(2.5)] {
            let e = k(bad.clone()).unwrap_err();
            assert_eq!(e.param.as_deref(), Some("top_k"), "{bad}: {}", e.message);
        }
        assert_eq!(k(Value::Null).unwrap(), d.top_k, "null is the default");
    }
}
