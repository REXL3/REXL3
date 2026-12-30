//! The rule with the tokenizers of real packs: `REXL3_PACKS` names a folder of pack folders (their configuration, template and tokenizer
//! files are enough). Run with `--ignored --nocapture`, in a release build when the times matter.
use super::tests::{call_text, walks, Rng, TEXTS};
use super::*;
use crate::chat_format::FormatRegistry;
use crate::structured::GrammarEnv;
use crate::tokenizer::Tok;
use gb_engine::TokenConstraint;
use serde_json::json;
use std::time::{Duration, Instant};

struct Pack {
    name: String,
    tok: Tok,
    layout: Layout,
    env: Arc<GrammarEnv>,
}

/// The chat format that these packs' families name, which this crate does not know of.
fn family_format(pack: &str) -> Option<&'static str> {
    [("CYBER-FROST", "qwen"), ("Flash-Next", "qwen"), ("NemoChonk", "mistral_v15")]
        .into_iter()
        .find(|(p, _)| pack.contains(p))
        .map(|f| f.1)
}

fn packs() -> Vec<Pack> {
    let dir = std::env::var("REXL3_PACKS").expect("REXL3_PACKS");
    let mut dirs: Vec<_> = std::fs::read_dir(dir).unwrap().map(|d| d.unwrap().path()).collect();
    dirs.sort();
    let open = |dir: &std::path::PathBuf| {
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        let tok = if dir.join("tokenizer.json").exists() { Tok::from_dir(dir) } else { Tok::from_dir_tekken(dir) }
            .map_err(|e| eprintln!("{name}: {e}"))
            .ok()?;
        let format = FormatRegistry::builtin().open(dir, family_format(&name)).map_err(|e| eprintln!("{name}: {e}")).ok()?;
        let Some(layout) = Layout::of(&format.tool_syntax(), &|m| tok.control_id(m)) else {
            eprintln!("{name}: no layout");
            return None;
        };
        let env = tok.grammar_env().unwrap();
        Some(Pack { name, tok, layout, env })
    };
    dirs.iter().filter_map(open).collect()
}

impl Pack {
    /// `text` as the model's own tokenizer cuts it, with the control tokens of the call syntax as those.
    fn ids(&self, text: &str) -> Vec<u32> {
        let markers: &[&str] = match self.layout {
            Layout::Mistral { .. } => &["[TOOL_CALLS]", "[ARGS]"],
            _ => &[],
        };
        let cut = markers.iter().filter_map(|m| text.find(m).map(|at| (at, *m))).min();
        match cut {
            None if text.is_empty() => vec![],
            None => self.tok.encode(text).unwrap(),
            Some((at, m)) => {
                [self.ids(&text[..at]), vec![self.tok.control_id(m).unwrap()], self.ids(&text[at + m.len()..])].concat()
            }
        }
    }

    fn rule(&self, tools: &[Tool]) -> (CallRule, Duration, usize) {
        let t = Instant::now();
        let lark = grammar(self.layout, tools, false);
        let size = lark.len();
        let m = self.env.matcher_for_calls(lark, crate::tool_choice::head_bytes(tools), None, "tools", &Default::default());
        let m = m.unwrap_or_else(|e| panic!("{}: {}", self.name, e.message));
        let took = t.elapsed();
        let start =
            Start { in_reasoning: false, close: ("</think>".into(), None), skip_special: true, stops: self.tok.eos.clone() };
        (
            CallRule::new(m, &self.env, &Calls { layout: self.layout, tools: tools.to_vec() }, start, Default::default()),
            took,
            size,
        )
    }

    fn call(&self, args: &[(&str, Value)], rng: &mut Rng) -> String {
        let call = call_text(self.layout, args, true, rng);
        // the marker of the tests by chance for a tag in ordinary tokens
        let call = call.replace('\u{7f}', "");
        match self.layout {
            Layout::Dsml => format!("<｜DSML｜ calls>\n{call}</｜DSML｜ calls>"),
            _ => call,
        }
    }
}

fn strict(name: &str, params: Value, layout: Layout) -> Tool {
    let strict = Some(plan(name, &params, layout).unwrap_or_else(|e| panic!("{}", e.message)));
    Tool { name: name.into(), params, strict }
}

#[test]
#[ignore = "needs REXL3_PACKS"]
fn calls_in_the_tokens_of_real_tokenizers_are_allowed() {
    for p in packs() {
        let params = json!({"type": "object", "properties": {"s": {"type": "string"}, "list": {"type": "array", "items": {"type": "string"}},
            "n": {"type": "integer"}, "ok": {"type": "boolean"}}, "required": ["s"]});
        let tools = [strict("f", params, p.layout)];
        // inside JSON a tag that is a control token has to be spelled, which the tokenizer's encoder does not do
        let json_safe = |t: &&str| !matches!(p.layout, Layout::MiniCpm5 { .. }) || !t.contains(['<', '>']);
        let safe: Vec<&str> = TEXTS.into_iter().filter(json_safe).collect();
        let (mut calls, mut tokens) = (0, 0);
        for walk in walks().start..walks().start + 60 {
            let mut rng = Rng(walk as u64);
            let rng = &mut rng;
            // MiniCPM5's reply leaves these control tokens out of its text, so a call has to spell them too
            let dropped = |t: &str| matches!(p.layout, Layout::MiniCpm5 { .. }) && t.contains("tool_call>");
            for s in TEXTS.into_iter().filter(|t| !dropped(t)) {
                let clean = |s: &str| s.replace('\u{7f}', "");
                let list: Vec<String> = (0..rng.below(4)).map(|_| clean(safe[rng.below(safe.len())])).collect();
                let mut args = vec![("list", json!(list)), ("n", json!(rng.below(9_999_999))), ("ok", json!(true))];
                args.truncate(rng.below(4));
                args.insert(rng.below(args.len() + 1), ("s", clean(s).into()));
                let ids = p.ids(&format!("Let me check.\n\n{}", p.call(&args, rng)));
                let taken = p.rule(&tools).0.valid_prefix(&ids);
                let seen = |ids: &[u32]| p.tok.decode(ids, false);
                assert_eq!(
                    taken,
                    ids.len(),
                    "{}: {:?} refused after {:?}",
                    p.name,
                    seen(&ids[taken..=taken]),
                    seen(&ids[..taken])
                );
                (calls, tokens) = (calls + 1, tokens + ids.len());
            }
        }
        println!("{:55} {calls} calls, {tokens} tokens: all allowed", p.name);
    }
}

#[test]
#[ignore = "needs REXL3_PACKS"]
fn times_of_large_requests() {
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    for p in packs() {
        for n in [1, 40, 100] {
            let kinds = [
                json!({"type": "string"}),
                json!({"type": "integer"}),
                json!({"type": ["string", "null"]}),
                json!({"type": "array", "items": {"type": "string"}}),
                json!({"enum": ["a", "b", "c"]}),
                json!({"type": "object", "properties": {"x": {"type": "integer"}, "y": {"type": "string"}}, "required": ["x"]}),
            ];
            let props: Map<String, Value> = (0..10).map(|i| (format!("param_{i}"), kinds[i % kinds.len()].clone())).collect();
            let params = json!({"type": "object", "properties": props, "required": ["param_0", "param_1"]});
            let tools: Vec<Tool> = (0..n)
                .map(|i| strict(&if i == 0 { "f".into() } else { format!("tool_number_{i}") }, params.clone(), p.layout))
                .collect();
            let (mut rule, compile, size) = p.rule(&tools);
            let again = p.rule(&tools).1;
            // a source file as the argument
            let line = "    if x < limit && !seen.contains(&key) { out.push(format!(\"{key}: {x}\")); } // naïve [1] ]]\n";
            let source = line.repeat(100_000 / line.len());
            let mut rng = Rng(3);
            let call = p.call(&[("param_0", source.into()), ("param_1", json!(7))], &mut rng);
            let ids = p.ids(&call);
            let probe: Vec<u32> = (0..64).map(|i| 1000 + i * 37).collect();
            let (mut worst, mut times, mut first) = (Duration::ZERO, vec![Duration::ZERO; 4], None);
            for (i, &t) in ids.iter().enumerate() {
                let t0 = Instant::now();
                rule.verdict(&[], &probe).unwrap_or_else(|e| panic!("{} token {i}: {e}", p.name));
                rule.commit(t).unwrap_or_else(|e| panic!("{} token {i}: {e}", p.name));
                let took = t0.elapsed();
                if rule.in_call() {
                    first.get_or_insert(took);
                }
                worst = worst.max(took);
                times[i * 4 / ids.len()] += took;
            }
            let per: Vec<String> = times.iter().map(|t| format!("{:.0}", ms(*t) * 4e3 / ids.len() as f64)).collect();
            println!("{:50} {n:3} tools, grammar {:4} KB, compiled in {:6.1} ms, again {:5.2}; {} tokens, us a token by quarter {}, first {:.2} ms, worst {:.2} ms",
                p.name, size / 1024, ms(compile), ms(again), ids.len(), per.join(" "), ms(first.unwrap_or_default()), ms(worst));
        }
    }
}
