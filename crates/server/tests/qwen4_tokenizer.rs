//! Qwen4 token ids against the model's reference tokenizer (`Qwen4Tokenizer`: tiktoken over `tiktoken.model`, and its chat encoder).
//! The engine reads a `tokenizer.json`; the reference does not ship one that is its equal (the compat file leaves out the reserved
//! control slots), so equality is a measured fact of the pack's file, checked here on a corpus and on whole conversations:
//!
//! * a text as data (no control token recognized) and as protocol text (recognized), on the native tokenizer and on the
//!   `tokenizers` fallback;
//! * each conversation's segments and ids, and the same refusals, through `formats::qwen4`.
//!
//! Needs `REXL3_QWEN4_TOKENIZER_DIR` (a folder with the pack's `tokenizer.json`) and `REXL3_QWEN4_REF_DIR` with `corpus.jsonl`
//! (`{"id", "text"}` rows), `ref_ids.jsonl` (`{"id", "data", "scaffold"}`) and, for the conversations, `ref_chats.json` (the cases
//! with the reference's `segments`, `ids` or `error`). Prints `not run:` otherwise. CPU only.

use gb_server::chat_format::ChatFormat;
use gb_server::formats::qwen4::{segments, Qwen4Format};
use gb_server::tokenizer::Tok;
use serde_json::{Map, Value};
use std::path::PathBuf;

const LIMIT: usize = 64 << 20;

fn dirs() -> Option<(PathBuf, PathBuf)> {
    let (Ok(tok), Ok(reference)) = (std::env::var("REXL3_QWEN4_TOKENIZER_DIR"), std::env::var("REXL3_QWEN4_REF_DIR")) else {
        eprintln!("not run: REXL3_QWEN4_TOKENIZER_DIR and REXL3_QWEN4_REF_DIR are not set");
        return None;
    };
    Some((PathBuf::from(tok), PathBuf::from(reference)))
}

fn jsonl(path: &std::path::Path) -> Option<Vec<Value>> {
    let Ok(text) = std::fs::read_to_string(path) else {
        eprintln!("not run: {} is missing", path.display());
        return None;
    };
    Some(text.lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).expect("a JSON row")).collect())
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().expect("an id list").iter().map(|x| x.as_u64().expect("an id") as u32).collect()
}

#[test]
fn the_corpus_tokenizes_to_the_reference_ids_as_data_and_as_protocol_text() {
    let Some((tok_dir, ref_dir)) = dirs() else { return };
    let (Some(corpus), Some(reference)) = (jsonl(&ref_dir.join("corpus.jsonl")), jsonl(&ref_dir.join("ref_ids.jsonl"))) else {
        return;
    };
    let tok = Tok::from_dir(&tok_dir).expect("the pack's tokenizer.json");
    assert_eq!(tok.vocab, 248_320, "every id of the model has a spelling");
    assert_eq!(corpus.len(), reference.len());
    let mut tokens = 0;
    for (row, want) in corpus.iter().zip(&reference) {
        let (id, text) = (&row["id"], row["text"].as_str().unwrap());
        assert_eq!(&want["id"], id);
        let (data, scaffold) = (ids(&want["data"]), ids(&want["scaffold"]));
        assert_eq!(tok.encode_data_bounded(text, LIMIT).unwrap(), data, "{id}: data");
        assert_eq!(tok.encode_data_fallback(text).unwrap(), data, "{id}: data, tokenizers fallback");
        assert_eq!(tok.encode_bounded(text, LIMIT).unwrap(), scaffold, "{id}: protocol text");
        // the ids decode back to the text (a control token's id to its spelling)
        assert_eq!(tok.decode(&data, false), text, "{id}: decode");
        assert_eq!(tok.decode(&scaffold, false), text, "{id}: decode of protocol ids");
        tokens += data.len() + scaffold.len();
    }
    // The reply side: the markers the server splits a reply on are single ids that keep their spelling when a client skips special
    // tokens (the default), and the turn's end does not leak into the text.
    for (marker, id) in [("<tool_call>", 248_058), ("</tool_call>", 248_059), ("<think>", 248_068), ("</think>", 248_069)] {
        assert_eq!(tok.encode_bounded(marker, LIMIT).unwrap(), [id], "{marker}");
        assert_eq!(tok.decode(&[id], true), marker, "{marker} is kept under skip_special_tokens");
        assert_ne!(tok.encode_data_bounded(marker, LIMIT).unwrap(), [id], "{marker} typed as data is ordinary text");
    }
    let reply = tok.encode_bounded("a</think>b<tool_call>\n<function=f>\n</function>\n</tool_call><|im_end|>", LIMIT).unwrap();
    assert_eq!(tok.decode(&reply, true), "a</think>b<tool_call>\n<function=f>\n</function>\n</tool_call>");
    let mut stream = gb_server::tokenizer::StreamDecoder::new(true);
    let streamed: String = reply.iter().map(|&id| stream.push(&tok, &[id])).collect();
    assert_eq!(streamed, tok.decode(&reply, true), "the streaming decoder agrees");
    // the pack's generation_config.json carries the stop ids and the card's sampling defaults for a thinking reply
    if tok_dir.join("generation_config.json").exists() {
        assert_eq!(tok.eos, [248_046, 248_044], "generation_config.json's stop ids");
        let d = gb_server::api::GenDefaults::from_dir(&tok_dir);
        assert_eq!((d.temperature, d.top_p, d.top_k), (1.0, 0.95, 20));
    }
    eprintln!("ran: {} corpus rows, {tokens} reference ids, native tokenizer {}", corpus.len(), tok.has_toks());
    assert!(tok.has_toks(), "the native tokenizer loads the pack's tokenizer.json");
}

#[test]
fn the_conversations_encode_to_the_reference_segments_and_ids() {
    let Some((tok_dir, ref_dir)) = dirs() else { return };
    let path = ref_dir.join("ref_chats.json");
    let Ok(text) = std::fs::read_to_string(&path) else {
        eprintln!("not run: {} is missing (the reference encoder's output for the chat cases)", path.display());
        return;
    };
    let doc: Value = serde_json::from_str(&text).expect("ref_chats.json");
    let tok = Tok::from_dir(&tok_dir).expect("the pack's tokenizer.json");
    let (mut ran, mut refused, mut tokens) = (0, 0, 0);
    for case in doc["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().unwrap();
        let mut kwargs: Map<String, Value> = case["kwargs"].as_object().cloned().unwrap_or_default();
        if !case["tools"].is_null() {
            kwargs.insert("tools".into(), case["tools"].clone());
        }
        let got = segments(&case["messages"], &kwargs);
        if let Some(err) = case.get("error") {
            assert!(got.is_err(), "{name}: the reference raises ({err}), the engine rendered");
            assert!(Qwen4Format.encode_chat(&tok, &case["messages"], &kwargs, LIMIT).unwrap().is_err(), "{name}");
            refused += 1;
            continue;
        }
        let (segs, _) = got.unwrap_or_else(|e| panic!("{name}: {e}"));
        let got: Vec<(String, bool)> = segs.into_iter().map(|s| (s.text, s.special)).collect();
        let want: Vec<(String, bool)> = case["segments"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| (s[0].as_str().unwrap().to_string(), s[1].as_bool().unwrap()))
            .collect();
        assert_eq!(got, want, "{name}: segments");
        let (got_ids, in_reasoning) = Qwen4Format.encode_chat(&tok, &case["messages"], &kwargs, LIMIT).unwrap().unwrap();
        assert_eq!(got_ids, ids(&case["ids"]), "{name}: ids");
        assert_eq!(in_reasoning, !case["text"].as_str().unwrap().ends_with("</think>"), "{name}");
        ran += 1;
        tokens += got_ids.len();
    }
    eprintln!("ran: {ran} conversations ({tokens} ids) equal the reference, {refused} refused as the reference refuses them");
    assert!(ran > 0);
}
