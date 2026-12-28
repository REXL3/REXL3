//! The DSpark draft block's CUDA-graph key and switch, as host logic: the attention window is rounded up to whole 512-token
//! decode-kernel chunks and capped at the context, so every context in one chunk shares one captured graph; and
//! `REXL3_DSPARK_GRAPH=0` runs the block eagerly. The capture itself needs CUDA and is exercised by the CUDA suite. The pages a block
//! attends over (`attn_view`) are host logic too.

use gb_model::families::minicpmv4_7::dspark::{
    attn_view, block_graphs_enabled, graph_attn_window, ATTN_WINDOW, BLOCK, CHUNK_ROWS, MAX_TOP_K, MAX_VIEW, VERIFY_ROWS,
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

/// Tokens of a KV page.
const PAGE: usize = 256;

#[test]
fn a_block_sees_the_last_2048_rows_in_whole_pages_and_itself() {
    // page ids unlike their places, so a view that starts or ends at a wrong page cannot look right
    let blocks: Vec<u32> = (0..1025).map(|i| 5000 - 3 * i).collect();
    for p in (0..6000).chain([65_535, 65_536, 141_534, 262_143, 262_144]) {
        let (view, start) = attn_view(&blocks, p);
        // every key from the start of the view to the block's last row is in the page the slot's own list names for it
        for q in (start..p + BLOCK).step_by(PAGE).chain([p + BLOCK - 1]) {
            assert_eq!(view[(q - start) / PAGE], blocks[q / PAGE], "position {q} of a block at {p}");
        }
        assert_eq!(view.len(), (p + BLOCK - start).div_ceil(PAGE), "no page past the block at {p}");
        let context = p - start;
        assert!(context >= p.min(ATTN_WINDOW), "a block at {p} misses rows of its window: it sees {context}");
        assert!(context < ATTN_WINDOW + PAGE && context + BLOCK <= MAX_VIEW, "a block at {p} sees {context} rows");
    }
}

#[test]
fn a_context_that_fits_the_window_is_seen_whole() {
    let blocks: Vec<u32> = (0..32).collect();
    for p in 0..ATTN_WINDOW + PAGE {
        assert_eq!(attn_view(&blocks, p).1, 0, "position {p}");
    }
    assert_eq!(attn_view(&blocks, ATTN_WINDOW + PAGE).1, PAGE);
}

#[test]
fn a_block_at_any_depth_replays_one_of_five_graphs() {
    let blocks: Vec<u32> = (0..1025).collect();
    let mut windows: Vec<usize> =
        (0..=262_144).map(|p| graph_attn_window(p + BLOCK - attn_view(&blocks, p).1, MAX_VIEW)).collect();
    windows.sort_unstable();
    windows.dedup();
    assert_eq!(windows, [512, 1024, 1536, 2048, MAX_VIEW]);
}
