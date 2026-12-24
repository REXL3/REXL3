//! `POST /v1/decisions` refuses a Nemotron Decision read over the family's row cap with the same 400 as any other
//! oversized read, even when the configured window is wider than that cap.
mod common;
use common::{http, start, Opts};
use gb_model::families::nemotron_decision::backend::DECISION_READ_ROW_CAP;
use gb_model::families::nemotron_decision::config::DecisionMetadata;
use gb_server::nemotron_decisions::NemotronDecisionProtocol;
use gb_server::tokenizer::Tok;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

const READOUT: u32 = 272;
const STATE_END: u32 = 273;

fn decision_dir() -> PathBuf {
    static D: OnceLock<PathBuf> = OnceLock::new();
    D.get_or_init(|| {
        let src = common::fixture_dir();
        let dir = std::env::temp_dir().join(format!("rexl3-nemotron-decision-read-cap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for f in ["config.json", "generation_config.json", "chat_template.jinja"] {
            std::fs::copy(src.join(f), dir.join(f)).unwrap();
        }
        let mut t: Value = serde_json::from_slice(&std::fs::read(src.join("tokenizer.json")).unwrap()).unwrap();
        let added = t["added_tokens"].as_array_mut().unwrap();
        assert_eq!(added.last().unwrap()["id"], json!(271), "the two protocol tokens take the next two ids");
        for (id, content) in [(READOUT, "<SPECIAL_100>"), (STATE_END, "<SPECIAL_101>")] {
            added.push(json!({"id": id, "content": content, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}));
        }
        std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&t).unwrap()).unwrap();
        dir
    })
    .clone()
}

fn protocol() -> Arc<NemotronDecisionProtocol> {
    let tok = Tok::from_dir(&decision_dir()).unwrap();
    let meta = DecisionMetadata::from_json(&json!({
        "labels": {"choice": ["A", "B", "C", "D"], "score": ["A", "B", "C", "D"], "noul": ["A", "B"]},
        "temperature": {"choice": 1.0, "score": 1.0, "noul": 1.0},
        "noul_options": ["false", "true"],
        "max_candidates_per_read": 1024,
        "max_questions": 512,
        "max_input_tokens": 131072,
        "state_end_token_id": STATE_END,
        "readout_token_id": READOUT,
        "decision_attention_layout": "state_sees_own_question"
    }))
    .unwrap();
    Arc::new(NemotronDecisionProtocol::new(meta, &tok).unwrap())
}

fn server() -> common::Server {
    start(Opts {
        dir: Some(decision_dir()),
        format: Some(Arc::new(gb_server::formats::nemotron_decision::NemotronDecisionFormat::with_protocol(protocol()))),
        max_model_len: 65_536,
        kv_tokens: 65_536,
        pool: true,
        ..Default::default()
    })
}

fn post(s: &common::Server, v: &Value) -> (u16, Value) {
    let (code, b) = http(s.port, "POST", "/v1/decisions", Some(v));
    (code, serde_json::from_str(&b).unwrap_or_else(|e| panic!("not JSON ({e}): {b}")))
}

#[test]
fn a_read_over_the_family_cap_is_refused_even_when_the_window_is_wider() {
    let s = server();
    let long = "word ".repeat(DECISION_READ_ROW_CAP);
    let (code, out) = post(&s, &json!({"state": long, "questions": {"q": {"type": "noul", "instructions": "ok?"}}}));
    assert_eq!(code, 400, "{out}");
    assert_eq!(out["error"]["code"], json!("context_length_exceeded"));
    assert!(out["error"]["message"].as_str().unwrap().contains("input is not truncated"), "{out}");
}

#[test]
fn a_short_read_under_the_cap_is_still_served() {
    let s = server();
    let (code, out) =
        post(&s, &json!({"state": {"ticket": "down"}, "questions": {"q": {"type": "noul", "instructions": "Is it down?"}}}));
    assert_eq!(code, 200, "{out}");
}
