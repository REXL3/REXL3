//! A family whose boot may serve fewer sequences than `--slots`' default records the count it granted (`boot::fact("slots")`): `/metrics`
//! shows it as `rexl3_slots_total`, and `rexl3-quant validate` writes it into the start settings of a pack. Without the record both show the
//! default, and a start with that count is refused.

use std::path::Path;

fn sources(dir: &Path, out: &mut String) {
    for e in std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()) {
        if e.is_dir() {
            sources(&e, out);
        } else if e.extension().is_some_and(|x| x == "rs") && !e.file_stem().unwrap().to_string_lossy().ends_with("_tests") {
            let text = std::fs::read_to_string(&e).unwrap();
            // the code before the file's test module, without comments
            let code = text.split("#[cfg(test)]\nmod tests").next().unwrap();
            for l in code.lines().filter(|l| !l.trim_start().starts_with("//")) {
                out.push_str(l);
                out.push('\n');
            }
        }
    }
}

/// DeepSeek serves one sequence unless told otherwise, and the server starts with that count (`crates/server/src/main.rs`): nothing is lowered.
const ONE_BY_DEFAULT: &str = "deepseek_v41";

#[test]
fn every_family_that_may_lower_the_slot_count_records_what_it_granted() {
    let families = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/families");
    let mut lowering = Vec::new();
    for dir in std::fs::read_dir(&families).unwrap().map(|e| e.unwrap().path()).filter(|p| p.is_dir()) {
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        let mut code = String::new();
        sources(&dir, &mut code);
        // the planner's automatic counts take the option by this name
        let lowers = ["choose_slots(", "slots_for(", "choose_boot_slots("].iter().any(|f| code.contains(f))
            && code.contains("o.slots_auto");
        if lowers && name != ONE_BY_DEFAULT {
            assert!(
                code.contains("fact(\"slots\", "),
                "{name}: its boot may grant fewer slots than asked and does not record the count"
            );
            lowering.push(name);
        }
    }
    lowering.sort();
    assert_eq!(
        lowering,
        ["glm", "lfm3", "minicpm5_moe", "minicpmv4_7", "nemochonk", "nemotron_h_omni", "qwen_flash_next"],
        "a new family that lowers the count belongs in this list"
    );
}
