//! Inkling-2-Mini image ingress, end to end on the CPU: a synthetic RGB image (or a PNG built here with stdlib code) goes through
//! `vision::prepare` and `vision::expand_placeholders`, and the tests pin the tensor the tower reads (shape, normalisation, grid) and
//! the number of image-pad tokens the prompt gets. The expected numbers are not this code's own output: the resize hash and the
//! sample values were computed with Pillow 11.3 (`Image.resize(BICUBIC)`) and the `vision.py` cell grid, and the layout is the one
//! `sglang_inkling2_vision.py` reads (`_embed_images` / `_pool`).

use gb_server::vision::{
    expand_placeholders, family_image_preprocessor, inkling2_choose_grid, prepare, ImageRef, Inkling2Preprocessing, Limits,
    INKLING2_CELL_SIDE, INKLING2_PATCH_DIM,
};
use gb_vision::preprocessor::ImagePreprocessor;
use gb_vision::Rgb;

/// `<|unused_200054|>`: the Inkling-2 image placeholder the template renders once per image (`formats::inkling2::IMAGE_PLACEHOLDER`).
const IMAGE_PAD: u32 = 200_054;

/// The synthetic test image: 37 x 23 pixels, `(x * 7 + y * 13 + c * 50) % 256` per channel.
fn synthetic(width: usize, height: usize) -> Rgb {
    let mut data = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            for c in 0..3 {
                data.push(((x * 7 + y * 13 + c * 50) % 256) as u8);
            }
        }
    }
    Rgb { width, height, data }
}

fn pp(max_cells: usize) -> Inkling2Preprocessing {
    Inkling2Preprocessing::new([0.5; 3], [0.5; 3], max_cells).unwrap()
}

/// IEEE binary16 bits to f32 (for reading the preprocessed tensor back).
fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as f32;
    if exp == 0 {
        sign * frac * 2f32.powi(-24)
    } else if exp == 31 {
        if frac == 0.0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        sign * (1.0 + frac / 1024.0) * 2f32.powi(exp - 15)
    }
}

/// `crc32` (IEEE) and `adler32`, for a PNG written with stored (uncompressed) deflate blocks.
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xedb8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

fn adler32(bytes: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in bytes {
        a = (a + x as u32) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

/// An 8-bit RGB PNG of `img`, built with stdlib code only: signature, IHDR, one IDAT of stored deflate blocks, IEND.
fn png_of(img: &Rgb) -> Vec<u8> {
    let mut raw = Vec::with_capacity(img.height * (1 + img.width * 3));
    for row in img.data.chunks(img.width * 3) {
        raw.push(0); // filter: none
        raw.extend_from_slice(row);
    }
    let mut z = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65_535).collect();
    for (i, block) in blocks.iter().enumerate() {
        z.push(if i + 1 == blocks.len() { 1 } else { 0 });
        let len = block.len() as u16;
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(block);
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    let mut chunk = |kind: &[u8], data: &[u8]| {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut body = kind.to_vec();
        body.extend_from_slice(data);
        out.extend_from_slice(&body);
        out.extend_from_slice(&crc32(&body).to_be_bytes());
    };
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(img.width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(img.height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit, RGB, deflate, no filter selection, no interlace
    chunk(b"IHDR", &ihdr);
    chunk(b"IDAT", &z);
    chunk(b"IEND", &[]);
    out
}

fn base64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::new();
    for c in bytes.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        s.push(T[(n >> 18) as usize & 63] as char);
        s.push(T[(n >> 12) as usize & 63] as char);
        s.push(if c.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
        s.push(if c.len() > 2 { T[n as usize & 63] as char } else { '=' });
    }
    s
}

/// The pixel hash the Pillow reference gives the 37 x 23 synthetic image resized to its 640 x 400 canvas (`vision.py` cell grid 10 x 16).
const PIL_PIXEL_HASH_37X23: u64 = 0xb0ca_d6f7_5ac6_b439;

#[test]
fn the_cell_grid_is_vision_pys_choose_grid() {
    // a 37 x 23 image at a 256-cell budget: 10 x 16 cells (aspect 1.6 exactly; the Python reference agrees)
    assert_eq!(inkling2_choose_grid(23, 37, 256), (10, 16));
    // a square takes the square with the most cells under the budget
    assert_eq!(inkling2_choose_grid(100, 100, 256), (16, 16));
    // 2:1 at 256 cells: 11 x 22 (242 cells), not 10 x 20
    assert_eq!(inkling2_choose_grid(100, 200, 256), (11, 22));
    // a budget of one cell is one cell, whatever the shape
    assert_eq!(inkling2_choose_grid(480, 640, 1), (1, 1));
}

#[test]
fn the_plan_gives_the_canvas_grid_and_placeholder_count_from_the_size_alone() {
    let p = pp(256).plan(37, 23).unwrap();
    assert_eq!(p.canvas, (16 * INKLING2_CELL_SIDE, 10 * INKLING2_CELL_SIDE), "640 x 400 px: whole 40-px cells");
    assert_eq!(p.grid, (1, 20, 32), "the native 20-px patch grid: 2 patches a cell side");
    assert_eq!(p.tokens, 160, "one LM token per merged cell");
    // the plan shrinks to the budget and never refuses an image for its size
    let small = pp(8).plan(37, 23).unwrap();
    assert!(small.tokens <= 8, "{small:?}");
    assert!(pp(8).plan(0, 23).is_err(), "an empty image is refused");
}

#[test]
fn the_patch_tensor_has_the_towers_shape_and_the_pillow_resized_pixels() {
    let img = synthetic(37, 23);
    let pre = pp(256).preprocess(&img).unwrap();
    assert_eq!((pre.size, pre.grid, pre.patch_dim), ((640, 400), (1, 20, 32), INKLING2_PATCH_DIM));
    assert_eq!(pre.n_patches(), 640, "2 x 2 native patches for each of the 160 cells");
    assert_eq!(pre.patches.len(), 640 * INKLING2_PATCH_DIM, "3 x 20 x 20 values a native patch");
    assert_eq!(pre.pixel_hash, PIL_PIXEL_HASH_37X23, "the bicubic resize is Pillow's, byte for byte");
    assert_eq!(pre.n_patches() / 4, 160, "the merge turns 4 patches into one token");
}

#[test]
fn the_normalised_values_are_two_p_minus_one_at_the_pinned_positions() {
    let pre = pp(256).preprocess(&synthetic(37, 23)).unwrap();
    // (patch row, patch col, row in patch, col in patch, channel) -> value, from the Pillow resize: p = pixel / 255, (p - 0.5) / 0.5
    let cases: [((usize, usize, usize, usize, usize), f32); 4] = [
        ((0, 0, 0, 0, 0), -1.0),
        ((1, 2, 3, 4, 1), -0.403_922),
        ((19, 31, 19, 19, 2), 0.011_765),
        ((0, 1, 10, 5, 0), -0.937_255),
    ];
    for ((pr, pc, dy, dx, c), want) in cases {
        // the tower's patch order: patch index = row * 32 + col, each patch flattened as (row, col, channel)
        let patch = pr * 32 + pc;
        let at = patch * INKLING2_PATCH_DIM + (dy * 20 + dx) * 3 + c;
        let got = f16_to_f32(pre.patches[at]);
        assert!((got - want).abs() < 2e-3, "patch ({pr},{pc}) at ({dy},{dx},{c}): {got} vs {want}");
    }
    // every value is in [-1, 1] (the tower's input range after `_renormalize`)
    assert!(pre.patches.iter().all(|&h| f16_to_f32(h).abs() <= 1.0 + 1e-3));
}

#[test]
fn the_processor_config_is_read_and_its_cell_size_is_checked() {
    let json = serde_json::json!({
        "image_processor": {
            "do_normalize": true, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
            "image_processor_type": "Inkling2ImageProcessor", "size": {"height": 40, "width": 40}
        },
        "image_token": "<|unused_200054|>"
    });
    let p = Inkling2Preprocessing::from_processor_config(&json, 256).unwrap();
    assert_eq!((p.mean, p.std, p.max_cells, p.native_patch, p.merge), ([0.5; 3], [0.5; 3], 256, 20, 2));
    let mut bad = json.clone();
    bad["image_processor"]["size"] = serde_json::json!({"height": 32, "width": 32});
    assert!(Inkling2Preprocessing::from_processor_config(&bad, 256).unwrap_err().contains("size"));
    let mut no_std = json;
    no_std["image_processor"]["image_std"] = serde_json::json!([0.5, 0.5]);
    assert!(Inkling2Preprocessing::from_processor_config(&no_std, 256).is_err());
    assert!(Inkling2Preprocessing::new([0.5; 3], [0.5; 3], 0).is_err());
}

#[test]
fn an_image_pad_run_is_expanded_to_one_token_per_cell() {
    let pre_pp = pp(256);
    let plan = pre_pp.plan(37, 23).unwrap();
    // the rendered prompt has one <|unused_200054|> per image between the chat text
    let ids = vec![1u32, 2, IMAGE_PAD, 3, 4];
    let (out, spans) = expand_placeholders(&ids, IMAGE_PAD, "<|unused_200054|>", &[plan.tokens]).unwrap();
    assert_eq!(out.iter().filter(|&&t| t == IMAGE_PAD).count(), 160, "the image occupies 160 prompt positions");
    assert_eq!(out.len(), ids.len() - 1 + 160);
    assert_eq!(spans, vec![gb_server::vision::Span { start: 2, tokens: 160 }]);
    // two images, two runs, in order
    let (_, spans2) = expand_placeholders(&[IMAGE_PAD, 9, IMAGE_PAD], IMAGE_PAD, "<|unused_200054|>", &[4, 6]).unwrap();
    assert_eq!(spans2.iter().map(|s| s.tokens).collect::<Vec<_>>(), vec![4, 6]);
    // a count that does not match the placeholders is refused
    assert!(expand_placeholders(&ids, IMAGE_PAD, "<|unused_200054|>", &[1, 1]).is_err());
}

#[test]
fn a_png_data_uri_goes_through_decode_limits_and_preprocessing_to_the_same_tensor() {
    let img = synthetic(37, 23);
    let uri = format!("data:image/png;base64,{}", base64(&png_of(&img)));
    let r = ImageRef { message: 0, part: 0, url: uri };
    let pre = prepare(&r, &Limits::default(), &pp(256)).unwrap();
    assert_eq!((pre.size, pre.grid), ((640, 400), (1, 20, 32)));
    assert_eq!(pre.n_patches() / 4, 160, "the request's expanded placeholder count");
    assert_eq!(pre.pixel_hash, PIL_PIXEL_HASH_37X23, "decoded PNG pixels are the synthetic pixels");
}

#[test]
fn the_token_limit_refuses_a_plan_over_it_and_names_the_numbers() {
    let img = synthetic(37, 23);
    let r = ImageRef { message: 0, part: 0, url: format!("data:image/png;base64,{}", base64(&png_of(&img))) };
    let tight = Limits { max_tokens_per_image: 159, ..Limits::default() };
    let e = prepare(&r, &tight, &pp(256)).unwrap_err();
    assert!(e.message.contains("160 tokens") && e.message.contains("limit is 159"), "{}", e.message);
}

#[test]
fn garbage_bytes_and_other_formats_are_refused_not_decoded() {
    let p = pp(256);
    assert!(p.decode(b"not an image").is_err());
    assert!(p.decode(b"GIF89a\x01\x00\x01\x00").is_err());
    let img = p.decode(&png_of(&synthetic(3, 2))).unwrap();
    assert_eq!((img.width, img.height, img.data.len()), (3, 2, 18));
}

#[test]
fn the_id_names_every_numeric_parameter() {
    let a = pp(256).id();
    assert_ne!(a, pp(128).id(), "the cell budget changes the model input");
    assert_ne!(a, Inkling2Preprocessing::new([0.48; 3], [0.5; 3], 256).unwrap().id());
    assert_eq!(a, pp(256).id());
}

/// The pack's `processor_config.json` as the Inkling-2-Mini checkpoint writes it (mean and std 0.5, the 40 px merged cell).
fn processor_config_json() -> serde_json::Value {
    serde_json::json!({
        "image_processor": {
            "do_normalize": true, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
            "image_processor_type": "Inkling2ImageProcessor", "size": {"height": 40, "width": 40}
        },
        "image_token": "<|unused_200054|>"
    })
}

/// A pack directory holding only the processor config (the preprocessing reads nothing else).
fn pack_with_processor_config(tag: &str, config: Option<&serde_json::Value>) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("rexl3-inkling2-pp-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    if let Some(c) = config {
        std::fs::write(dir.join("processor_config.json"), c.to_string()).unwrap();
    }
    dir
}

#[test]
fn the_registry_family_of_an_inkling2_pack_selects_the_inkling2_preprocessor_and_no_none() {
    // the family the registry names from the pack's architecture, as the server's boot names it (no shards are read here)
    let family = gb_model::family::Registry::global()
        .detect(&serde_json::json!({"architectures": ["Inkling2LoopForConditionalGeneration"]}))
        .expect("the registry serves the Inkling-2-Mini architecture");
    assert_eq!(family.id(), "inkling2_loop");
    let dir = pack_with_processor_config("select", Some(&processor_config_json()));
    // the server's dispatch (`main.rs`): the family gets the Inkling-2 preprocessor here, not `None`
    let pp = family_image_preprocessor(family.id(), &dir, 256)
        .unwrap()
        .expect("vision_disabled reason=no_image_preprocessor must not fire for inkling2_loop");
    assert_eq!(pp.family(), "inkling2-mini");
    assert!(pp.id().starts_with("inkling2-mini-v1:p20m2:cells256:"), "{}", pp.id());
    // a 37 x 23 image at a 256-cell budget is the 10 x 16 grid: 160 placeholder tokens
    assert_eq!(pp.plan(37, 23).unwrap().tokens, 160);
    // the other families keep their own preprocessing: this dispatch hands them nothing
    assert!(family_image_preprocessor("qwen3_5", &dir, 256).unwrap().is_none());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn an_inkling2_pack_without_its_processor_config_is_refused_by_name() {
    let dir = pack_with_processor_config("missing", None);
    let e =
        family_image_preprocessor("inkling2_loop", &dir, 256).err().expect("no processor config must not boot vision silently");
    assert!(e.contains("processor_config.json"), "{e}");
    std::fs::remove_dir_all(dir).unwrap();
}
