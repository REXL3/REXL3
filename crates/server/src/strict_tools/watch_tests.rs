//! The rule finds a call however it is cut into tokens, leaves the rest of the text free, and looking ahead changes nothing.
use super::super::tests::{env, ids, rule, text, walks, Rng, LAYOUTS, MINICPM5, MISTRAL};
use super::*;
use crate::tool_choice::{Layout, Tool};
use serde_json::json;

const VOCAB: usize = 321;
const EOT: u32 = 256;

/// `f`, which is strict and takes one required integer `n`.
fn tools(layout: Layout) -> Vec<Tool> {
    let params = json!({"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]});
    let strict = Some(super::super::plan("f", &params, layout).unwrap());
    vec![Tool { name: "f".into(), params, strict }]
}

/// A call to `f`, and one that is none: its argument is no integer.
fn call(layout: Layout, n: &str) -> String {
    match layout {
        Layout::FunctionBlock => format!("<tool_call>\n<function=f>\n<parameter=n>\n{n}\n</parameter>\n</function>\n</tool_call>"),
        Layout::Glm => format!("<tool_call>f<arg_key>n</arg_key><arg_value>{n}</arg_value></tool_call>"),
        Layout::Dsml => format!("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"n\" string=\"false\">{n}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"),
        Layout::Mistral { .. } => format!("[TOOL_CALLS]f[ARGS]{{\"n\": {n}}}"),
        Layout::MiniCpm5 { .. } => format!("<function name=\"f\"><param name=\"n\">{n}</param></function>"),
    }
}

/// The tokens that may come next, as a list.
fn next(rule: &mut CallRule) -> Vec<u32> {
    let mut all = Vec::new();
    rule.each_allowed(&[], VOCAB, &mut |t| all.push(t)).unwrap();
    all
}

fn calls(layout: Layout) -> Calls {
    Calls { layout, tools: tools(layout) }
}

fn with(env: &GrammarEnv, layout: Layout, start: Start) -> CallRule {
    let lark = super::super::grammar(layout, &tools(layout), false);
    let m = env.matcher_for_calls(lark, 200, None, "tools", &Default::default()).ok().unwrap();
    CallRule::new(m, env, &calls(layout), start, Default::default())
}

fn start(in_reasoning: bool) -> Start {
    Start { in_reasoning, close: ("</think>".into(), None), skip_special: true, stops: vec![EOT] }
}

#[test]
fn a_call_is_found_and_held_however_its_text_is_cut_into_tokens() {
    let env = env();
    for layout in LAYOUTS {
        for seed in 0..40 {
            let mut rng = Rng(seed);
            let mut rule = with(&env, layout, start(false));
            let before = ids(layout, "Let me look < here <tool and </think> there: `<tool_call>` opens one, then <function=NAME> or <function name=\"NAME\">.\n\n", &mut rng);
            for &t in before.iter().chain(&ids(layout, &call(layout, "42"), &mut rng)) {
                assert_eq!(rule.valid_prefix(&[t]), 1);
                rule.commit(t).unwrap();
            }
            // Mistral's arguments run to the end of the reply; after any other call the text is free again
            assert_eq!(rule.in_call(), layout == MISTRAL, "{layout:?}");
            assert_eq!(next(&mut rule).contains(&(b'!' as u32)), layout != MISTRAL);
            assert_eq!(rule.valid_prefix(&[EOT]), 1, "the reply may end");
            // a second call is held as the first was
            let mut again = ids(layout, &call(layout, "7"), &mut rng);
            assert_eq!(rule.valid_prefix(&again), again.len(), "{layout:?}");
            again = ids(layout, &call(layout, "seven"), &mut rng);
            let refused = rule.valid_prefix(&again);
            assert!(
                refused < again.len() && text(&again[..refused]).ends_with(['>', '\n', ' ', ':']),
                "{:?}",
                text(&again[..refused])
            );
        }
    }
}

#[test]
fn looking_ahead_changes_nothing_and_agrees_with_taking_one_token_after_another() {
    let env = env();
    for layout in LAYOUTS {
        for seed in walks() {
            let mut rng = Rng(1000 + seed as u64);
            let reply = format!("Hm.{0}\n{0}\nDone, {1}", call(layout, "15"), call(layout, "x"));
            let reply = ids(layout, &reply, &mut rng);
            let some: Vec<u32> = (0..64).map(|i| (seed as u32 * 7 + i * 5) % VOCAB as u32).collect();
            // the tokens that the rule takes one by one, and what may follow each
            let mut one = with(&env, layout, start(false));
            let mut follow = vec![(next(&mut one), one.verdict(&[], &some).unwrap())];
            for &t in &reply {
                if one.commit(t).is_err() {
                    break;
                }
                follow.push((next(&mut one), one.verdict(&[], &some).unwrap()));
            }
            let taken = follow.len() - 1;
            assert!(taken < reply.len(), "the last call is none");
            let mut rule = with(&env, layout, start(false));
            for at in 0..taken {
                let window = &reply[at..(at + 1 + rng.below(12)).min(reply.len())];
                let before = (rule.place.clone(), rule.call.taken, rule.ahead.taken, next(&mut rule));
                assert_eq!(rule.valid_prefix(window), window.len().min(taken - at), "{layout:?} {:?}", text(window));
                // every place inside the window gives the verdict that is given there once it is committed
                let good = &window[..rng.below(window.len().min(taken - at) + 1)];
                let ahead = rule.verdict(good, &some).unwrap();
                let mut all = Vec::new();
                rule.each_allowed(good, VOCAB, &mut |t| all.push(t)).unwrap();
                assert_eq!((rule.place.clone(), rule.call.taken, rule.ahead.taken, next(&mut rule)), before);
                assert_eq!((all, ahead), follow[at + good.len()], "{layout:?} {:?}", text(good));
                rule.commit(reply[at]).unwrap();
            }
            assert_eq!(rule.valid_prefix(&reply[taken..]), 0);
            assert!(rule.commit(reply[taken]).is_err());
            assert!(rule.verdict(&reply[taken..=taken], &[1]).is_err(), "a path the rule refuses is an error");
        }
    }
}

#[test]
fn the_text_is_free_but_for_a_token_that_opens_a_call_and_goes_wrong_in_it() {
    // a token may hold a marker, a part of a call's head, or more than the rest of it
    let mut words: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    words.push(b"\xFF<eot>".to_vec());
    words.extend(["<tool_call>", "<tool_call>\n<", "n=f>!", "n=f>", "n=g>", "<functio"].map(|w| w.as_bytes().to_vec()));
    let env = GrammarEnv::from_words(words, EOT).unwrap();
    let layout = Layout::FunctionBlock;
    let lark = super::super::grammar(layout, &tools(layout), false);
    let m = env.matcher_for_calls(lark, 200, None, "tools", &Default::default()).ok().unwrap();
    let counters: Arc<Counters> = Default::default();
    let mut rule = CallRule::new(m, &env, &calls(layout), start(false), counters.clone());
    assert_eq!(rule.verdict(&[], &[1, 2, EOT, 257, 258]).unwrap(), Verdict::Free);
    // a marker alone opens nothing: the text may be about it
    assert_eq!(rule.valid_prefix(&[257, b'!' as u32, 262, 261, b'!' as u32]), 5);
    rule.commit(262).unwrap();
    // "<functio" then "n=f>", which opens a call, "n=f>!", which no call goes on with, or "n=g>": that function is not offered
    assert_eq!(
        rule.verdict(&[], &[260, 259, 261, 1]).unwrap(),
        Verdict::Allowed { keep: vec![true, false, true, true], more: true }
    );
    assert_eq!(next(&mut rule), (0..VOCAB as u32).filter(|&t| t != 259).collect::<Vec<u32>>());
    assert_eq!(rule.valid_prefix(&[259]), 0);
    assert_eq!((counters.filtered.load(Relaxed), counters.forced.load(Relaxed)), (0, 0), "nothing of it is a call yet");
    rule.commit(260).unwrap();
    assert!(rule.in_call());
    // "\n"? "<parameter=n>": one of two bytes
    assert_eq!(rule.verdict(&[], &[b'<' as u32, 1]).unwrap(), Verdict::Allowed { keep: vec![true, false], more: true });
    rule.commit(b'<' as u32).unwrap();
    assert_eq!(rule.verdict(&[], &[1, 2]).unwrap(), Verdict::Forced(b'p' as u32));
    assert_eq!((counters.filtered.load(Relaxed), counters.forced.load(Relaxed)), (1, 1));
    assert_eq!(counters.requests.load(Relaxed), 1);
}

#[test]
fn nothing_is_a_call_inside_the_reasoning() {
    let env = env();
    for layout in LAYOUTS {
        let mut rng = Rng(5);
        let wrong = ids(layout, &call(layout, "none"), &mut rng);
        let mut rule = with(&env, layout, start(true));
        if layout == MISTRAL {
            // its calls are opened by a control token, which its reader takes inside the reasoning too
            assert!(rule.valid_prefix(&wrong) < wrong.len());
            continue;
        }
        assert_eq!(rule.valid_prefix(&wrong), wrong.len(), "{layout:?}");
        for t in ids(layout, "I could </thin", &mut rng).into_iter().chain(wrong) {
            rule.commit(t).unwrap();
        }
        // the block may end inside a token that goes on with the call
        for t in ids(layout, "k> no.\n</think", &mut rng) {
            rule.commit(t).unwrap();
        }
        let good = ids(layout, &format!(">{}", call(layout, "3")), &mut rng);
        assert_eq!(rule.valid_prefix(&good), good.len());
        let wrong = ids(layout, &format!(">{}", call(layout, "none")), &mut rng);
        assert!(rule.valid_prefix(&wrong) < wrong.len(), "{layout:?}: held once the block has ended");
    }
}

#[test]
fn control_tokens_are_read_as_the_reply_shows_them() {
    // the reasoning's end as a token that the text leaves out
    let mut words: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    words.extend([&b"\xFF<eot>"[..], b"\xFF</think>", b"\xFF<tool_call>"].map(|w| w.to_vec()));
    let env = GrammarEnv::from_words(words, EOT).unwrap();
    let layout = Layout::FunctionBlock;
    let lark = super::super::grammar(layout, &tools(layout), false);
    let m = env.matcher_for_calls(lark, 200, None, "tools", &Default::default()).ok().unwrap();
    let wrong: Vec<u32> = b"<function=f>!".iter().map(|&b| b as u32).collect();
    let after = |lead: &[u32]| [lead, &wrong].concat();
    for skip_special in [true, false] {
        let start = Start { close: ("</think>".into(), Some(257)), skip_special, ..start(true) };
        let mut rule = CallRule::new(m.deep_clone(), &env, &calls(layout), start, Default::default());
        assert_eq!(rule.valid_prefix(&wrong), wrong.len(), "still thinking");
        assert_eq!(rule.valid_prefix(&after(&[257])), 13, "the call is held from its function's name on");
        // a control token whose name is the outer marker belongs to the call only for a client that is shown the name
        let inner = b"<function=f><parameter=n>1</parameter></function>".iter().map(|&b| b as u32);
        [257, 258].into_iter().chain(inner).for_each(|t| rule.commit(t).unwrap());
        assert_eq!(rule.in_call(), !skip_special);
    }
    // Mistral's and MiniCPM5's openings are their tokens; the same characters in ordinary tokens are text in the first
    let mut rule = rule(&super::super::tests::env(), MISTRAL, &tools(MISTRAL), false);
    let spelled: Vec<u32> = b"[TOOL_CALLS]none".iter().map(|&b| b as u32).collect();
    assert_eq!(rule.valid_prefix(&spelled), spelled.len());
    assert_eq!(rule.valid_prefix(&[257, b'n' as u32]), 1);
}

#[test]
fn a_reader_that_goes_by_the_text_finds_a_marker_in_ordinary_tokens_too() {
    // MiniCPM5's reader finds "<function name=" in the text, whichever tokens spell it: such a call is held as well
    let mut rule = with(&env(), MINICPM5, start(false));
    let spelled = |n: &str| -> Vec<u32> {
        let head = b"<function name=\"f\">".iter().map(|&b| b as u32);
        head.chain(ids(MINICPM5, &format!("<param name=\"n\">{n}</param></function>"), &mut Rng(1))).collect()
    };
    let (good, wrong) = (spelled("5"), spelled("five"));
    assert_eq!(rule.valid_prefix(&good), good.len());
    assert!(rule.valid_prefix(&wrong) < wrong.len());
    good.iter().for_each(|&t| rule.commit(t).unwrap());
    assert!(!rule.in_call());
}
