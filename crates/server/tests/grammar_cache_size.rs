//! The compiled size of large schemas: the bytes a compiled grammar's start state keeps, against the schema as serialized.
//!
//! The count is process-wide (a counting global allocator), so this file holds the only test in its binary: the tests in
//! `grammar_cache.rs` allocate on other threads at the same time. A thread-local count is not enough either, because
//! `GrammarEnv::compile` may run llguidance on a thread of its own, and a thread-local count would miss what that thread keeps.
//!
//! The schema is a flat object whose properties are all required. llguidance caps a parser row at 2000 items
//! (`max_items_in_row`), and an optional property costs about four items in every row, so a flat object of about 1,000 optional
//! enum properties (64 KiB) is over that cap once its start state is walked. With every property required, a row holds one
//! property's items.

use gb_server::structured::{GrammarEnv, ResponseFormat};
use serde_json::{json, Map, Value};
use std::sync::atomic::{AtomicIsize, Ordering::Relaxed};
use std::sync::Arc;

/// The reply's end-of-turn id.
const END: u32 = 263;

/// The most bytes a compiled start state may keep per serialized schema byte, on the flat shape `large_schema` builds. The measured
/// ratio is 30.5x to 31.1x on this head (64, 128 and 256 KiB); `structured::GRAMMAR_CACHE_SCHEMA_BYTES` is documented against it.
const MAX_COMPILED_RATIO: f64 = 64.0;

/// Net bytes this process holds from the global allocator (allocations less frees).
static HELD: AtomicIsize = AtomicIsize::new(0);

struct Counting;

unsafe impl std::alloc::GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        let p = unsafe { std::alloc::System.alloc(layout) };
        if !p.is_null() {
            HELD.fetch_add(layout.size() as isize, Relaxed);
        }
        p
    }

    unsafe fn dealloc(&self, p: *mut u8, layout: std::alloc::Layout) {
        unsafe { std::alloc::System.dealloc(p, layout) };
        HELD.fetch_sub(layout.size() as isize, Relaxed);
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// The byte-level vocabulary of `grammar_cache.rs`: ids 0..=255 are the bytes, then six multi-byte tokens, then the two special tokens.
fn env() -> Arc<GrammarEnv> {
    let mut words: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    for w in ["{\"", "\":", "true", "false", "name", "\"}"] {
        words.push(w.as_bytes().to_vec());
    }
    words.push(b"\xFF<think_end>".to_vec());
    words.push(b"\xFF<eot>".to_vec());
    Arc::new(GrammarEnv::from_words(words, END).unwrap())
}

/// An object schema of at least `bytes` serialized bytes: one required property per field, each a three-value string enum.
fn large_schema(bytes: usize) -> Value {
    let mut props = Map::new();
    let mut size = 0;
    while size < bytes {
        let name = format!("field_{:05}", props.len());
        let prop = json!({"type": "string", "enum": ["alpha", "beta", "gamma"]});
        size += name.len() + prop.to_string().len() + 6;
        props.insert(name, prop);
    }
    let required: Vec<String> = props.keys().cloned().collect();
    json!({"type": "object", "properties": props, "required": required, "additionalProperties": false})
}

/// Prints the compiled size of 64, 128 and 256 KiB schemas (`--nocapture` shows it): the bytes the compiled start state keeps against
/// the schema as serialized. The cache's byte budget counts the serialized schema, so this is the ratio that budget does not see, and
/// the test fails when the ratio passes `MAX_COMPILED_RATIO`.
///
/// The measurement runs on a 16 MiB thread: llguidance compiles an object's properties by recursion, one frame per property, and a
/// test thread's default stack is 2 MiB.
#[test]
fn compiled_size_of_large_schemas_is_measured() {
    std::thread::Builder::new()
        .name("large-schema-measure".into())
        .stack_size(16 * 1024 * 1024)
        .spawn(measure_large_schemas)
        .expect("the measurement thread starts")
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
}

fn measure_large_schemas() {
    let e = env();
    for kib in [64usize, 128, 256] {
        let schema = large_schema(kib << 10);
        let schema_bytes = serde_json::to_vec(&schema).unwrap().len();
        let format = ResponseFormat::JsonSchema(schema);
        let grammar = format.grammar().unwrap();
        let before = HELD.load(Relaxed);
        let started = std::time::Instant::now();
        let matcher = e.compile(grammar, "response_format").unwrap();
        let compile_ms = started.elapsed().as_secs_f64() * 1e3;
        let held = HELD.load(Relaxed) - before;
        eprintln!(
            "compiled {kib} KiB schema: {schema_bytes} bytes serialized, {held} bytes kept by its start state ({:.1}x), \
             compile {compile_ms:.1} ms",
            held as f64 / schema_bytes as f64
        );
        assert!(held > 0, "a compiled grammar keeps some memory");
        let ratio = held as f64 / schema_bytes as f64;
        assert!(
            ratio <= MAX_COMPILED_RATIO,
            "{kib} KiB schema keeps {ratio:.1}x its serialized bytes, over the {MAX_COMPILED_RATIO}x bound"
        );
        drop(matcher);
    }
}
