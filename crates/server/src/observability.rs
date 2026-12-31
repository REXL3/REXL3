//! AGPL-3.0-only. Fixed-label HTTP and engine telemetry. No content or request identifiers in metrics.
use crate::http::AppState;
use crate::latency::Hist;
use axum::{
    extract::{Request, State},
    http::HeaderValue,
    middleware::Next,
    response::Response,
};
use gb_sched::pages::KV_PAGE_TOKENS;
use std::{
    fmt::Write,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

pub const CODES: [&str; 14] = ["200", "201", "204", "400", "401", "403", "404", "405", "413", "415", "429", "500", "503", "504"];
pub const ROUTES: &[&str] = &[
    "/health",
    "/health/live",
    "/health/ready",
    "/v1/health",
    "/metrics",
    "/v1/models",
    "/v1/completions",
    "/v1/chat/completions",
    "/v1/chat/completions/render",
    "/v1/decisions",
    "other",
];
/// When a request came in, and its id (`x-request-id`, as its response and the log carry it).
#[derive(Clone)]
pub struct Arrival(pub Instant, pub Arc<str>);
#[derive(Default)]
pub struct Observability {
    /// `--log-requests`: every generation writes one line when it ends ([`RequestLine`]).
    pub log_requests: AtomicBool,
    /// What `response_format` grammars have cost (`structured::Counters`); shared with each request's rule.
    pub structured: std::sync::Arc<crate::structured::Counters>,
    pub http_entered: AtomicU64,
    pub http_codes: [AtomicU64; 15],
    pub http_route_codes: [[AtomicU64; CODES.len() + 1]; ROUTES.len()],
    pub token_batches: AtomicU64,
    pub completed: AtomicU64,
    pub prefill: Mutex<Option<gb_engine::PrefillStats>>,
    pub capacity: Mutex<Option<(u64, u64)>>,
    pub admission_bytes: Mutex<Option<(u64, u64)>>,
    /// Admission passes that deferred the queue head for want of KV memory (`rexl3_admission_kv_wait_total`).
    pub kv_waits: AtomicU64,
    pub slots: AtomicU64,
    pub snapshot_at: Mutex<Option<Instant>>,
    pub sse: [AtomicU64; 3],
    pub ttft: Hist,
    pub submit_ttft: Hist,
    pub batch_gap: Hist,
    pub e2e: Hist,
    pub preprocessing: Hist,
    pub queue: Hist,
    pub prefill_slice: Hist,
    pub http_headers: Hist,
}
impl Observability {
    pub fn set_recording(&self, enabled: bool) {
        for h in [
            &self.ttft,
            &self.submit_ttft,
            &self.batch_gap,
            &self.e2e,
            &self.preprocessing,
            &self.queue,
            &self.prefill_slice,
            &self.http_headers,
        ] {
            h.set_recording(enabled);
        }
    }
    pub fn render(&self, out: &mut String) {
        let g = |a: &AtomicU64| a.load(Relaxed);
        self.structured.render(out);
        fn one(out: &mut String, name: &str, kind: &str, help: &str, v: impl std::fmt::Display) {
            let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {v}");
        }
        one(
            out,
            "rexl3_http_requests_total",
            "counter",
            "Requests entered HTTP middleware, including malformed bodies and unknown routes; not engine admissions.",
            g(&self.http_entered),
        );
        one(
            out,
            "rexl3_token_batches_total",
            "counter",
            "Nonempty engine token batches produced, including the first batch; not SSE events or client flushes.",
            g(&self.token_batches),
        );
        one(
            out,
            "rexl3_requests_completed_total",
            "counter",
            "Admitted requests successfully completed by the engine; excludes failures and cancellations.",
            g(&self.completed),
        );
        let _ = writeln!(out, "# HELP rexl3_http_responses_total HTTP response headers returned once by fixed status code, all routes; HTTP 200 is not stream success.\n# TYPE rexl3_http_responses_total counter");
        for (i, c) in CODES.iter().chain(std::iter::once(&"other")).enumerate() {
            let _ = writeln!(out, "rexl3_http_responses_total{{code=\"{c}\"}} {}", g(&self.http_codes[i]));
        }
        let _ = writeln!(out, "# HELP rexl3_http_route_responses_total Actual HTTP headers by bounded canonical route/status, includes refusals; not stream success.\n# TYPE rexl3_http_route_responses_total counter");
        for (ri, route) in ROUTES.iter().enumerate() {
            for (ci, code) in CODES.iter().chain(std::iter::once(&"other")).enumerate() {
                let _ = writeln!(
                    out,
                    "rexl3_http_route_responses_total{{route=\"{route}\",code=\"{code}\"}} {}",
                    g(&self.http_route_codes[ri][ci])
                );
            }
        }
        let _ = writeln!(out, "# HELP rexl3_sse_terminal_total Stream outcomes observed when terminal event is polled by HTTP body, or body dropped before terminal; not TCP acknowledgement.\n# TYPE rexl3_sse_terminal_total counter");
        for (i, o) in ["success", "error", "cancelled"].iter().enumerate() {
            let _ = writeln!(out, "rexl3_sse_terminal_total{{outcome=\"{o}\"}} {}", g(&self.sse[i]));
        }
        if let Some((used, pool)) = *self.capacity.lock().unwrap_or_else(|e| e.into_inner()) {
            one(
                out,
                "rexl3_kv_pool_tokens_used",
                "gauge",
                "Tokens reserved by admitted sequences; not allocator usage; refreshed after engine steps.",
                used,
            );
            one(out, "rexl3_kv_pool_tokens", "gauge", "Declared planned KV token capacity; not GPU free memory.", pool);
            // the same snapshot in pages (see `kv_pages`): what the admitted sequences reserve, rounded up to whole pages
            if let Some((total, free, ratio)) = kv_pages(used, pool) {
                one(
                    out,
                    "rexl3_kv_cache_pages_total",
                    "gauge",
                    "KV pages of 256 tokens in the declared pool; admission view, not allocator memory.",
                    total,
                );
                one(
                    out,
                    "rexl3_kv_cache_pages_free",
                    "gauge",
                    "KV pages of 256 tokens the admitted sequences do not reserve; admission view, not allocator memory.",
                    free,
                );
                one(
                    out,
                    "rexl3_kv_cache_usage_ratio",
                    "gauge",
                    "Share of the declared KV pool's pages that admitted sequences reserve, 0 to 1; admission view, not allocator memory.",
                    format!("{ratio:.6}"),
                );
            }
        }
        one(
            out,
            "rexl3_admission_kv_wait_total",
            "counter",
            "Admission passes that deferred the queued head request for lack of KV memory; a request waiting through N passes adds N.",
            g(&self.kv_waits),
        );
        if let Some((used, total)) = *self.admission_bytes.lock().unwrap_or_else(|e| e.into_inner()) {
            one(
                out,
                "rexl3_admission_bytes_used",
                "gauge",
                "Admission bytes reserved including pinned cache; not allocator-measured GPU memory.",
                used,
            );
            one(out, "rexl3_admission_bytes_capacity", "gauge", "Engine admission byte capacity.", total);
        }
        // Auto-shrinking families publish their resolved count as a boot fact; others retain the explicit configured count.
        let slots = gb_engine::boot::facts()
            .iter()
            .find(|(k, _)| *k == "slots")
            .and_then(|(_, v)| v.parse::<u64>().ok())
            .unwrap_or_else(|| g(&self.slots));
        if slots > 0 && self.snapshot_at.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
            one(
                out,
                "rexl3_slots_total",
                "gauge",
                "Resolved configured concurrent sequence slots; slots used equals active plus prefilling.",
                slots,
            );
        }
        if let Some(at) = *self.snapshot_at.lock().unwrap_or_else(|e| e.into_inner()) {
            one(
                out,
                "rexl3_engine_snapshot_age_seconds",
                "gauge",
                "Age of last post-step engine snapshot; unchanged while idle or inside a long prefill slice.",
                format!("{:.3}", at.elapsed().as_secs_f64()),
            );
        }
        if let Some(p) = *self.prefill.lock().unwrap_or_else(|e| e.into_inner()) {
            one(out, "rexl3_prefill_tokens_processed_total", "counter", "Prompt tokens reported advanced by successful backend prefill slices, excludes cache restores; includes later failed or cancelled requests.", p.processed);
            one(
                out,
                "rexl3_prefill_tokens_cached_total",
                "counter",
                "Prompt tokens restored from prefix cache, at restore time, not actual backend prefill.",
                p.cached,
            );
        }
        for (h, name, help) in [
            (&self.ttft, "rexl3_request_ttft_seconds", "HTTP middleware entry to first engine token batch observed by decoder; includes body/preprocessing/inbox/queue/prefill, not SSE flush."),
            (&self.submit_ttft, "rexl3_engine_submit_ttft_seconds", "Immediately before engine submit to first engine token batch observed by decoder; includes inbox/queue/prefill, not SSE flush."),
            (&self.batch_gap, "rexl3_token_batch_itl_seconds", "Gaps between consecutive engine token batches observed by decoder; batches not tokens and not SSE chunks."),
            (&self.e2e, "rexl3_request_e2e_seconds", "HTTP middleware entry to generation task terminal result, success or error; excludes client cancellation; not network flush."),
            (&self.preprocessing, "rexl3_request_preprocessing_seconds", "HTTP entry through body parse, template, tokenization and image preparation to engine submit, for submitted requests."),
            (&self.queue, "rexl3_request_queue_seconds", "Engine FIFO enqueue to successful slot admission; excludes inbox/preprocessing and rejected queue timeouts."),
            (&self.prefill_slice, "rexl3_engine_prefill_slice_seconds", "Wall time of engine steps begun with prefilling sequences; can include concurrent decode work, not whole request prefill."),
            (&self.http_headers, "rexl3_http_headers_seconds", "HTTP entry to response header creation, all routes; for streaming excludes terminal body duration."),
        ] { h.render(out, name, help); }
    }
}

/// The KV pool in pages of [`KV_PAGE_TOKENS`] tokens, and how much of it the reserved tokens cover: `(total, free, used ratio)`.
/// The pool rounds up to a whole page, and so do the reservations in total, so the used pages never exceed the pool's. `None`
/// for an empty pool. This is the admission's view (what admitted sequences reserve), not the allocator's.
pub fn kv_pages(reserved: u64, pool: u64) -> Option<(u64, u64, f64)> {
    let page = KV_PAGE_TOKENS as u64;
    let total = pool.div_ceil(page);
    if total == 0 {
        return None;
    }
    let used = reserved.div_ceil(page).min(total);
    Some((total, total - used, used as f64 / total as f64))
}

/// The vision feature cache's families: images answered from the cache, images it did not hold, entries given up, and the bytes the
/// entries are charged (an upper bound of their feature bytes, see `vision_cache`). All four are written whenever vision is on; they
/// stay at zero while the cache is off.
pub fn render_vision_cache(cache: &crate::vision_cache::VisionFeatureCache) -> String {
    fn one(out: &mut String, name: &str, kind: &str, help: &str, v: impl std::fmt::Display) {
        let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {v}");
    }
    let s = cache.stats();
    let mut out = String::new();
    one(
        &mut out,
        "rexl3_vision_cache_hits_total",
        "counter",
        "Images answered from the vision feature cache: no decode, preprocessing or encoder pass.",
        s.hits,
    );
    one(
        &mut out,
        "rexl3_vision_cache_misses_total",
        "counter",
        "Images the vision feature cache did not hold, so they were decoded, preprocessed and encoded.",
        s.misses,
    );
    one(
        &mut out,
        "rexl3_vision_cache_evictions_total",
        "counter",
        "Cache entries given up for the byte budget, or for a live encode that found the feature budget exhausted.",
        s.evictions,
    );
    one(
        &mut out,
        "rexl3_vision_cache_bytes",
        "gauge",
        "Bytes the cached image encodings are charged; an upper bound of their feature bytes.",
        s.bytes,
    );
    out
}

pub fn safe_id(value: Option<&str>) -> String {
    if let Some(v) =
        value.filter(|v| !v.is_empty() && v.len() <= 64 && v.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c)))
    {
        return v.to_owned();
    }
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let n = NEXT.fetch_add(1, Relaxed);
    format!("req-{n:016x}")
}

/// What the log says about one admitted generation when it ends, whichever way it ends (`--log-requests`): the request's id, fixed
/// words and numbers, never text. Dropping it writes the line, so a reply whose client went away is logged as well.
pub struct RequestLine {
    on: bool,
    arrival: Arrival,
    prompt: usize,
    images: usize,
    /// From the request's arrival to its first tokens.
    pub first: Option<Duration>,
    /// The reply's tokens so far, and those of them spent reasoning.
    pub reply: usize,
    pub reasoning: usize,
    /// Prompt tokens the prefix cache supplied.
    pub cached: usize,
    pub drafted: u64,
    pub accepted: u64,
    /// The reply's `finish_reason`, or the kind of its failure. Until either is known, it is the client that left.
    pub end: &'static str,
}
impl RequestLine {
    pub fn new(on: bool, arrival: Arrival, prompt: usize, images: usize) -> Self {
        Self {
            on,
            arrival,
            prompt,
            images,
            first: None,
            reply: 0,
            reasoning: 0,
            cached: 0,
            drafted: 0,
            accepted: 0,
            end: "client_left",
        }
    }
    fn text(&self, total: Duration) -> String {
        let ms = |d: Duration| format!("{:.1}", d.as_secs_f64() * 1000.0);
        format!(
            "rexl3 event=request ts={} id={} end={} prompt_tokens={} cached_tokens={} images={} completion_tokens={} reasoning_tokens={} \
             drafted={} accepted={} ttft_ms={} total_ms={}",
            crate::api::now(),
            self.arrival.1,
            self.end,
            self.prompt,
            self.cached,
            self.images,
            self.reply,
            self.reasoning,
            self.drafted,
            self.accepted,
            self.first.map_or_else(|| "none".into(), ms),
            ms(total),
        )
    }
}
impl Drop for RequestLine {
    fn drop(&mut self) {
        if self.on {
            eprintln!("{}", self.text(self.arrival.0.elapsed()));
        }
    }
}
fn route(path: &str) -> &'static str {
    match path {
        "/health" => "/health",
        "/health/live" => "/health/live",
        "/health/ready" => "/health/ready",
        "/v1/health" => "/v1/health",
        "/metrics" => "/metrics",
        "/v1/models" => "/v1/models",
        "/v1/completions" => "/v1/completions",
        "/v1/chat/completions" => "/v1/chat/completions",
        "/v1/chat/completions/render" => "/v1/chat/completions/render",
        "/v1/decisions" => "/v1/decisions",
        _ => "other",
    }
}
pub async fn middleware(State(s): State<Arc<AppState>>, mut req: Request, next: Next) -> Response {
    let at = Instant::now();
    let id: Arc<str> = safe_id(req.headers().get("x-request-id").and_then(|v| v.to_str().ok())).into();
    let path = route(req.uri().path()); // never log unknown user-controlled path or query
    let method = match req.method().as_str() {
        "GET" => "GET",
        "POST" => "POST",
        "HEAD" => "HEAD",
        "OPTIONS" => "OPTIONS",
        _ => "other",
    };
    let m = &s.handle.metrics.observability;
    m.http_entered.fetch_add(1, Relaxed);
    req.extensions_mut().insert(Arrival(at, id.clone()));
    let mut response = next.run(req).await;
    let status = response.status().as_u16().to_string();
    let i = CODES.iter().position(|c| *c == status).unwrap_or(CODES.len());
    m.http_codes[i].fetch_add(1, Relaxed);
    let ri = ROUTES.iter().position(|r| *r == path).expect("canonical bounded route");
    m.http_route_codes[ri][i].fetch_add(1, Relaxed);
    m.http_headers.record(at.elapsed());
    response.headers_mut().insert("x-request-id", HeaderValue::from_str(&id).expect("sanitized header"));
    eprintln!(
        "rexl3 event=http ts={} method={method} route={path} status={status} headers_ms={:.3} id={id}",
        crate::api::now(),
        at.elapsed().as_secs_f64() * 1000.0
    );
    response
}

/// Own this guard in the SSE body, not the engine producer. Success/error only when the terminal event is actually polled: `[DONE]` for a
/// reply that finished, the error event itself for one that did not (an errored stream closes after it, with no `[DONE]`).
pub struct SseOutcome {
    metrics: Arc<crate::runtime::Metrics>,
    finished: bool,
}
impl SseOutcome {
    pub fn new(metrics: Arc<crate::runtime::Metrics>) -> Self {
        Self { metrics, finished: false }
    }
    pub fn finished(&self) -> bool {
        self.finished
    }
    pub fn terminal(&mut self, error: bool) {
        if !self.finished {
            self.metrics.observability.sse[usize::from(error)].fetch_add(1, Relaxed);
            self.finished = true;
        }
    }
}
impl Drop for SseOutcome {
    fn drop(&mut self) {
        if !self.finished {
            self.metrics.observability.sse[2].fetch_add(1, Relaxed);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn loading_does_not_claim_resolved_capacity() {
        let o = Observability::default();
        o.slots.store(8, Relaxed);
        let mut text = String::new();
        o.render(&mut text);
        assert!(!text.contains("rexl3_slots_total"));
        assert!(!text.contains("rexl3_kv_pool_tokens"));
        assert!(!text.contains("rexl3_prefill_tokens_processed_total"));
    }

    #[test]
    fn ids_and_routes_are_bounded_and_content_free() {
        assert_eq!(safe_id(Some("a-Z.1_2")), "a-Z.1_2");
        for v in ["", "a b", "a\nb", "é", &"x".repeat(65)] {
            let id = safe_id(Some(v));
            assert_eq!(id.len(), 20);
            assert!(id.starts_with("req-"));
        }
        assert_eq!(route("/secret-user-text"), "other");
    }

    #[test]
    fn a_request_line_holds_the_id_fixed_words_and_numbers() {
        let mut l = RequestLine::new(false, Arrival(Instant::now(), "job-7".into()), 1200, 2);
        let after = |l: &RequestLine| l.text(Duration::from_micros(2_500_400)).split_once(" id=").unwrap().1.to_string();
        assert_eq!(
            after(&l),
            "job-7 end=client_left prompt_tokens=1200 cached_tokens=0 images=2 completion_tokens=0 reasoning_tokens=0 drafted=0 \
             accepted=0 ttft_ms=none total_ms=2500.4",
            "a request that has no token yet"
        );
        (l.first, l.reply, l.reasoning, l.cached) = (Some(Duration::from_millis(310)), 96, 40, 1024);
        (l.drafted, l.accepted, l.end) = (60, 51, "tool_calls");
        assert_eq!(
            after(&l),
            "job-7 end=tool_calls prompt_tokens=1200 cached_tokens=1024 images=2 completion_tokens=96 reasoning_tokens=40 drafted=60 \
             accepted=51 ttft_ms=310.0 total_ms=2500.4"
        );
        assert!(l.text(Duration::ZERO).starts_with("rexl3 event=request ts="));
    }

    #[test]
    fn kv_pages_are_the_reserved_share_of_the_declared_pool() {
        assert_eq!(kv_pages(0, 4096), Some((16, 16, 0.0)));
        assert_eq!(kv_pages(14, 4096), Some((16, 15, 1.0 / 16.0)), "a reservation of any size takes whole pages");
        assert_eq!(kv_pages(4096, 4096), Some((16, 0, 1.0)));
        assert_eq!(kv_pages(5000, 4096), Some((16, 0, 1.0)), "reserved tokens cannot exceed the pool: the ratio clamps");
        assert_eq!(kv_pages(1, 4000), Some((16, 15, 1.0 / 16.0)), "a partial last page is still a page");
        assert_eq!(kv_pages(0, 0), None);
    }

    #[test]
    fn kv_gauges_come_from_the_capacity_snapshot_and_the_wait_counter_is_always_exported() {
        let o = Observability::default();
        *o.capacity.lock().unwrap() = Some((0, 4096));
        let mut text = String::new();
        o.render(&mut text);
        assert!(text.contains("\nrexl3_kv_cache_pages_total 16\n"), "{text}");
        assert!(text.contains("\nrexl3_kv_cache_pages_free 16\n"), "{text}");
        assert!(text.contains("\nrexl3_kv_cache_usage_ratio 0.000000\n"), "{text}");
        assert!(text.contains("\nrexl3_admission_kv_wait_total 0\n"), "{text}");
        o.kv_waits.fetch_add(3, Relaxed);
        *o.capacity.lock().unwrap() = Some((1010, 4096));
        let mut text = String::new();
        o.render(&mut text);
        assert!(text.contains("\nrexl3_kv_cache_pages_free 12\n"), "{text}");
        assert!(text.contains("\nrexl3_kv_cache_usage_ratio 0.250000\n"), "{text}");
        assert!(text.contains("\nrexl3_admission_kv_wait_total 3\n"), "{text}");
        *o.capacity.lock().unwrap() = None;
        let mut text = String::new();
        o.render(&mut text);
        assert!(!text.contains("rexl3_kv_cache_"), "an undeclared pool has no page gauges:\n{text}");
        assert!(text.contains("\nrexl3_admission_kv_wait_total 3\n"));
    }
}
