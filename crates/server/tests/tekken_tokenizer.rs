//! The tekken tokenizer against the reference (`mistral_common`, unmodified, on a model's own `tekken.json`): token ids must be
//! equal, id for id.
//!
//! Needs `REXL3_TEKKEN_REF_DIR`: a folder with `tekken.json` and the reference's vectors in `text-*.jsonl`, one JSON object per line:
//! `{"text", "ids"}`, the text encoded with no control token recognized and none added. The tests are `#[ignore]` (run them with `--ignored`) and print `not run:` without it. CPU only. The
//! vectors are made by a script kept with the reference environment: the model's tokenizer file is not part of this repository.

use gb_server::tekken::Tekken;
use gb_server::tokenizer::Tok;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn dir() -> Option<PathBuf> {
    let Ok(dir) = std::env::var("REXL3_TEKKEN_REF_DIR") else {
        eprintln!("not run: REXL3_TEKKEN_REF_DIR is not set");
        return None;
    };
    Some(PathBuf::from(dir))
}

fn files(dir: &Path, prefix: &str) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("the reference folder")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(prefix) && n.ends_with(".jsonl")))
        .collect();
    out.sort();
    out
}

fn rows(path: &Path) -> Vec<Value> {
    let text = std::fs::read_to_string(path).expect("a vector file");
    text.lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).expect("a JSON row")).collect()
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().expect("an id list").iter().map(|x| x.as_u64().expect("an id") as u32).collect()
}

fn name(p: &Path) -> String {
    p.file_name().unwrap().to_string_lossy().into_owned()
}

#[test]
#[ignore = "needs REXL3_TEKKEN_REF_DIR: a folder with tekken.json and the reference's text-*.jsonl vectors"]
fn text_ids_equal_the_reference() {
    let Some(dir) = dir() else { return };
    let tekken = Tekken::from_file(&dir.join("tekken.json")).expect("tekken.json");
    let files = files(&dir, "text-");
    assert!(!files.is_empty(), "no text-*.jsonl in the reference folder");
    let mut bad = Vec::new();
    for f in &files {
        let (mut n, mut tokens) = (0, 0);
        for (i, r) in rows(f).iter().enumerate() {
            let text = r["text"].as_str().expect("text");
            let want = ids(&r["ids"]);
            let got = tekken.encode(text);
            n += 1;
            tokens += want.len();
            if got != want {
                let at = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
                bad.push(format!(
                    "{} row {i}: first difference at token {at} of {} (got {} tokens)",
                    name(f),
                    want.len(),
                    got.len()
                ));
            } else if tekken.decode(&got, false) != text {
                bad.push(format!("{} row {i}: the ids do not decode to the text", name(f)));
            }
        }
        eprintln!("{}: {n} texts, {tokens} tokens", name(f));
    }
    assert!(bad.is_empty(), "{} texts differ:\n{}", bad.len(), bad[..bad.len().min(20)].join("\n"));
}

/// The folder as a pack: the tokenizer every part of the server uses.
#[test]
#[ignore = "needs REXL3_TEKKEN_REF_DIR: a folder with tekken.json and the reference's text-*.jsonl vectors"]
fn the_folder_loads_as_a_pack_tokenizer() {
    let Some(dir) = dir() else { return };
    let tok = Tok::from_dir_tekken(&dir).expect("the tokenizer of a folder with tekken.json");
    let tekken = tok.tekken().expect("tekken");
    assert_eq!(tok.vocab, tekken.vocab_size());
    assert_eq!(tok.eos, [tekken.special_id("</s>").unwrap()], "a pack that names no end token stops on </s>");
    assert_eq!(tok.think_close, tekken.special_id("[/THINK]"));
    // text never becomes a control token, on any path
    let spelled = "<s>[INST]x[/INST]</s>";
    let ids = tok.encode(spelled).unwrap();
    assert!(ids.iter().all(|&id| id as usize >= tekken.num_special()), "{ids:?}");
    assert_eq!(tok.decode(&ids, true), spelled);
    assert_eq!(tok.token_to_id("[INST]"), tekken.special_id("[INST]"));
}

/// What the server does with the tokenizer besides encoding prompts: the grammar engine's view of the vocabulary (structured replies)
/// and the streaming decoder (the text of a reply as its tokens arrive).
#[test]
#[ignore = "needs REXL3_TEKKEN_REF_DIR: a folder with tekken.json and the reference's text-*.jsonl vectors"]
fn the_grammar_view_and_the_stream_decoder_agree_with_the_tokenizer() {
    use gb_server::structured::ResponseFormat;
    use gb_server::tokenizer::StreamDecoder;
    let Some(dir) = dir() else { return };
    let tok = Tok::from_dir_tekken(&dir).expect("the tokenizer");
    let tekken = tok.tekken().expect("tekken");
    let env = tok.grammar_env().expect("the grammar view");
    // every ordinary token's bytes are the piece the tokenizer decodes; control tokens are marked as such
    let mut ordinary = 0;
    for id in 0..tok.vocab as u32 {
        let bytes = env.token_bytes(id);
        if (id as usize) < tekken.num_special() {
            assert!(bytes.first() == Some(&0xFF) || bytes.is_empty(), "control token {id} has text bytes");
        } else {
            assert_eq!(bytes, tekken.piece(id).expect("a piece"), "token {id}");
            ordinary += 1;
        }
    }
    assert_eq!(ordinary, tok.vocab - tekken.num_special());
    // a JSON reply walks the grammar of `response_format: json_object` token by token and is accepted at its end
    let walk = |format: ResponseFormat, reply: &str| -> Result<bool, String> {
        let mut m = env.compile(format.grammar().expect("a grammar"), "response_format").map_err(|e| e.message)?;
        for t in tekken.encode(reply) {
            m.consume_token(t).map_err(|e| format!("token {t}: {e}"))?;
        }
        m.is_accepting().map_err(|e| e.to_string())
    };
    assert_eq!(walk(ResponseFormat::JsonObject, "{\"name\": \"Zürich 日本\", \"n\": [1, 2.5, null]}"), Ok(true));
    assert_eq!(walk(ResponseFormat::JsonObject, "{\"name\": "), Ok(false));
    assert!(walk(ResponseFormat::JsonObject, "[1, 2]").is_err(), "an array is not a JSON object");
    let schema =
        json!({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": false});
    assert_eq!(walk(ResponseFormat::JsonSchema(schema.clone()), "{\"a\": 12}"), Ok(true));
    assert!(walk(ResponseFormat::JsonSchema(schema), "{\"a\": \"x\"}").is_err());
    // the text of a reply, one token at a time, is the text its ids decode to
    let (mut texts, mut tokens) = (0, 0);
    for f in files(&dir, "text-") {
        for r in rows(&f).iter().step_by(7) {
            let (text, want) = (r["text"].as_str().unwrap(), ids(&r["ids"]));
            if want.len() > 4096 {
                continue;
            }
            for skip_special in [true, false] {
                let mut d = StreamDecoder::new(skip_special);
                let mut got = String::new();
                for t in &want {
                    got.push_str(&d.push(&tok, &[*t]));
                }
                got.push_str(&d.finish(&tok));
                assert_eq!(got, text, "{}: a text of {} tokens, streamed", name(&f), want.len());
            }
            texts += 1;
            tokens += want.len();
        }
    }
    eprintln!("streamed one token at a time: {texts} texts, {tokens} tokens");
    assert!(texts > 500);
}
