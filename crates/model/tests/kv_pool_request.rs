//! The `--kv-tokens` pool contract of `plan::requested_kv_tokens` and `plan::refuse_kv_tokens_fixed`: the flag is honored up to
//! `slots x max_context`, refused by name past it, and refused by name by a family whose pool is fixed.
//! `plan::requested_kv_tokens_for_window` is the same for a family that clamps `--max-model-len`: its refusal names the flag as it
//! was given next to the clamp.

use gb_model::plan::{refuse_kv_tokens_fixed, requested_kv_tokens, requested_kv_tokens_for_window};

#[test]
fn a_family_that_clamps_the_window_refuses_naming_the_flag_as_it_was_given() {
    // `--max-model-len 4M` clamped to the pack's 1M context: the refusal shows 4M and the clamp, never 1M as though it were the flag
    let e = requested_kv_tokens_for_window(Some(8 << 20), 2, 1 << 20, 4 << 20).unwrap_err();
    assert!(e.contains("--kv-tokens 8388608"), "{e}");
    assert!(e.contains("--max-model-len 4194304, clamped to this pack's 1048576-token context"), "{e}");
    assert!(e.contains("= 2097152"), "{e}");
    // the pool the two slots do ask for is still planned as asked, and an unclamped window names the flag alone
    assert_eq!(requested_kv_tokens_for_window(Some(2 << 20), 2, 1 << 20, 4 << 20), Ok(2 << 20));
    let e = requested_kv_tokens_for_window(Some(65_537), 8, 8192, 8192).unwrap_err();
    assert!(e.contains("--slots 8 x --max-model-len 8192 = 65536"), "{e}");
}

#[test]
fn the_pool_is_the_request_up_to_slots_times_the_window_and_refused_past_it() {
    // the default is one full-length context, whatever the slot count
    assert_eq!(requested_kv_tokens(None, 8, 8192), Ok(8192));
    // eight 8K sequences get the 65,536-token pool that was asked for, not one 8K context
    assert_eq!(requested_kv_tokens(Some(65_536), 8, 8192), Ok(65_536));
    assert_eq!(requested_kv_tokens(Some(8 * 8192), 8, 8192), Ok(65_536));
    // a pool below one context is what it always was
    assert_eq!(requested_kv_tokens(Some(4096), 8, 8192), Ok(4096));
    // past slots x window it is refused by name, at eight slots and at one
    let over = requested_kv_tokens(Some(65_537), 8, 8192).unwrap_err();
    assert!(over.contains("--kv-tokens 65537") && over.contains("= 65536"), "{over}");
    assert!(requested_kv_tokens(Some(65_536), 1, 8192).is_err());
}

#[test]
fn a_family_that_fixes_its_pool_refuses_kv_tokens_by_name_and_accepts_none() {
    assert_eq!(refuse_kv_tokens_fixed(None, "X", "fixed"), Ok(()));
    let refused = refuse_kv_tokens_fixed(Some(65_536), "Inkling-2", "one window per slot").unwrap_err();
    assert!(refused.contains("--kv-tokens 65536") && refused.contains("Inkling-2"), "{refused}");
    assert!(refused.contains("drop --kv-tokens"), "{refused}");
}
