//! The thinking default of Qwen3.8-Flash-Next and Nemotron-3.5-Super-VL, as their shipped profiles set it (`--default-reasoning-effort
//! xhigh`), against each family's own chat template and reasoning capabilities. Both templates think unless told otherwise; the server's
//! own default (`DefaultThinking::Off`) inserts `enable_thinking: false`. With the profile's default a request that names nothing renders
//! exactly the prompt the template itself renders for it, and a request that names its own choice keeps it.

use gb_server::chat_format::ChatFormat;
use gb_server::formats::{nemotron_omni::OmniFormat, qwen::QwenFormat};
use gb_server::reasoning_caps::ReasoningCapabilities;
use gb_server::reasoning_controls::{check_default_renders, default_effort, default_thinks, resolve, DefaultThinking};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

fn at(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

struct Family {
    format: Box<dyn ChatFormat>,
    /// The runtime entry, and the gate recipe of each of its choices.
    entry: &'static str,
    recipes: &'static [&'static str],
}

impl Family {
    /// What the server works with: the family's declared capabilities, else its original policy (boot line `source=legacy`).
    fn caps(&self) -> ReasoningCapabilities {
        self.format.reasoning_capabilities().unwrap_or_else(ReasoningCapabilities::legacy)
    }

    /// The prompt of a chat request with these extra fields under `default`.
    fn prompt(&self, default: DefaultThinking, extra: Value) -> String {
        let mut body = json!({"messages": [{"role": "user", "content": "Compute 17 * 23."}]});
        for (k, v) in extra.as_object().unwrap() {
            body[k] = v.clone();
        }
        let kwargs = resolve(&body, &self.caps(), default).unwrap_or_else(|e| panic!("{extra}: {e:?}")).kwargs;
        self.render(&body["messages"], kwargs)
    }

    /// What the template makes of the messages when it is told nothing about thinking.
    fn template_default(&self) -> String {
        self.render(&json!([{"role": "user", "content": "Compute 17 * 23."}]), Map::new())
    }

    fn render(&self, messages: &Value, mut kwargs: Map<String, Value>) -> String {
        kwargs.insert("add_generation_prompt".into(), Value::Bool(true));
        self.format.render(messages, &kwargs).unwrap().text
    }

    /// The level every choice of the shipped entry names; the entry is flat, or the version its `LATEST` names (a release tree).
    fn shipped(&self) -> DefaultThinking {
        let dir = at(self.entry);
        let dir = std::fs::read_to_string(dir.join("LATEST")).map(|v| dir.join(v.trim())).unwrap_or(dir);
        let profile: Value = serde_json::from_str(&read(&dir.join("profile.json"))).unwrap();
        let mut levels: Vec<String> = Vec::new();
        for (name, choice) in profile["profiles"].as_object().unwrap() {
            let argv: Vec<&str> = choice["argv"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
            assert!(!argv.contains(&"--default-thinking"), "{name}: one switch sets the default, not two");
            let i =
                argv.iter().position(|a| *a == "--default-reasoning-effort").unwrap_or_else(|| panic!("{name} names no default"));
            levels.push(argv[i + 1].into());
        }
        assert_eq!(levels, vec!["xhigh"; self.recipes.len()], "{}", self.entry);
        default_effort(&self.caps(), &levels[0]).expect("the model takes the level its profile names")
    }
}

fn families() -> [Family; 2] {
    // the Flash-Next pack's template is the Qwen3.8 fixture with another default level
    let fixture = read(&at("tests/fixtures/qwen38_chat_template.jinja"));
    let pack = fixture.replace("reasoning_effort|default('low')", "reasoning_effort|default('xhigh')");
    assert_ne!(pack, fixture);
    [
        Family {
            format: Box::new(QwenFormat::new(&pack).unwrap()),
            entry: "../../runtimes/qwen3.8/qwen3.8-flash-next",
            recipes: &["qwen38-flash-next-sage-rexl3-3.67", "qwen38-flash-next-mtp-sage-rexl3-3.67"],
        },
        Family {
            format: Box::new(OmniFormat::new(&read(&at("../../testdata/nemotron_omni/chat_template.jinja"))).unwrap()),
            entry: "../../runtimes/nemotron-3.5/nemotron-3.5-super-vl",
            recipes: &["nemotron35-super-vl-sage-3.85"],
        },
    ]
}

#[test]
fn a_request_that_names_nothing_gets_the_templates_own_prompt() {
    for f in families() {
        let shipped = f.shipped();
        let own = f.template_default();
        assert!(own.trim_end().ends_with("<think>"), "{}: the template opens a think block: {own}", f.entry);
        assert_eq!(f.prompt(shipped, json!({})), own, "{}", f.entry);
        assert_eq!(f.prompt(shipped, json!({"chat_template_kwargs": {"enable_thinking": true}})), own, "{}", f.entry);
        assert_eq!(f.prompt(shipped, json!({"chat_template_kwargs": {"reasoning_effort": "xhigh"}})), own, "{}", f.entry);
        assert!(default_thinks(&f.caps(), shipped) && check_default_renders(&*f.format, &f.caps(), shipped).is_ok());
    }
}

#[test]
fn a_request_that_names_its_own_choice_keeps_it() {
    for f in families() {
        let shipped = f.shipped();
        for own in [json!({"enable_thinking": false}), json!({"reasoning_effort": "low"}), json!({"reasoning_effort": "medium"})]
        {
            let body = json!({ "chat_template_kwargs": own });
            let p = f.prompt(shipped, body.clone());
            // the same prompt as on a server without the flag
            assert_eq!(p, f.prompt(DefaultThinking::Off, body.clone()), "{} {body}", f.entry);
            if body["chat_template_kwargs"].get("enable_thinking").is_some() {
                assert!(!p.trim_end().ends_with("<think>"), "{}: thinking is off: {p}", f.entry);
            }
        }
    }
}

#[test]
fn without_the_flag_such_a_request_did_not_think() {
    for f in families() {
        assert!(!default_thinks(&f.caps(), DefaultThinking::Off), "{}", f.entry);
        assert_ne!(f.prompt(DefaultThinking::Off, json!({})), f.template_default(), "{}", f.entry);
    }
}

#[test]
fn every_recipe_justifies_the_flag_and_checks_the_boot_line() {
    for f in families() {
        for name in f.recipes {
            let path = at("../../scripts/gates/recipes").join(format!("{name}.json"));
            // the gate recipes live in the development tree; a release tree does not ship them
            if at(f.entry).join("LATEST").exists() && !path.is_file() {
                continue;
            }
            let recipe: Value = serde_json::from_str(&read(&path)).unwrap();
            assert_eq!(recipe["switch_justifications"]["--default-reasoning-effort"]["value"], "xhigh", "{name}");
            let line = gb_server::reasoning_controls::defaults_log_line(&f.caps(), f.shipped());
            let stated = recipe["expect_log"].as_array().unwrap().iter().filter_map(Value::as_str);
            let stated: Vec<&str> = stated.filter(|m| m.contains("event=reasoning_defaults")).collect();
            assert!(
                stated.len() == 1 && line.starts_with(stated[0]),
                "{name}: the server prints {line:?}, the recipe wants {stated:?}"
            );
        }
    }
}
