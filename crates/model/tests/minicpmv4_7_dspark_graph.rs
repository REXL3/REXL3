//! The DSpark draft block's CUDA-graph key and switch, as host logic: the attention window is rounded up to whole 512-token
//! decode-kernel chunks and capped at the context, so every context in one chunk shares one captured graph; and
//! `REXL3_DSPARK_GRAPH=0` runs the block eagerly. The capture itself needs CUDA and is exercised by the CUDA suite.

use gb_model::families::minicpmv4_7::dspark::{
    block_graphs_enabled, graph_attn_window, BLOCK, CHUNK_ROWS, MAX_TOP_K, VERIFY_ROWS,
};

#[test]
fn the_attention_window_rounds_up_to_whole_chunks_and_is_capped_at_the_context() {
    assert_eq!(graph_attn_window(1, 262_144), 512);
    assert_eq!(graph_attn_window(512, 262_144), 512);
    assert_eq!(graph_attn_window(513, 262_144), 1024);
    assert_eq!(graph_attn_window(262_144, 262_144), 262_144);
    // the cap wins over the rounding when the context is shorter than the next whole chunk
    assert_eq!(graph_attn_window(1025, 1100), 1100);
}

#[test]
fn every_context_in_one_chunk_shares_one_graph_window() {
    for ctx in 1..=512 {
        assert_eq!(graph_attn_window(ctx, 262_144), 512, "context {ctx}");
    }
}

#[test]
fn the_graph_switch_is_on_unless_the_variable_is_zero() {
    let unset = |_: &str| None::<String>;
    assert!(block_graphs_enabled(&unset));
    let value = |v: &'static str| move |k: &str| (k == "REXL3_DSPARK_GRAPH").then(|| v.to_string());
    assert!(!block_graphs_enabled(&value("0")));
    assert!(block_graphs_enabled(&value("1")));
    assert!(block_graphs_enabled(&value("")));
    // another variable set to zero does not switch the graphs off
    assert!(block_graphs_enabled(&|k: &str| (k == "UNRELATED").then(|| "0".to_string())));
}

#[test]
fn the_block_is_one_verify_window_and_fits_one_draft_chunk() {
    assert_eq!(VERIFY_ROWS, BLOCK + 1);
    assert!(VERIFY_ROWS <= CHUNK_ROWS, "a block must fit one draft linear chunk");
    assert!(MAX_TOP_K >= 1);
}
