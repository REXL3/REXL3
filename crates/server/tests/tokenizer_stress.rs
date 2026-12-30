//! The native tokenizer against the `tokenizers` crate on seeded texts, through the server's own wrapper:
//!
//! * the ids of a text as protocol text and as data are the crate's, from one thread and (from 32 KiB on) from several;
//! * a reply decodes to the crate's text, at once and a few ids at a time.
//!
//! The nine small tokenizers of `fixtures/small_tokenizers.json` have the text pipelines of the models we serve.
//! `tools/check_tokenizer_memory.py` writes that file, and checks what this test cannot: that the library never reads or writes outside its
//! buffers. `REXL3_STRESS_TOKENIZERS` adds real ones: folders that hold a `tokenizer.json`, separated by `:`. CPU only.

use gb_server::tokenizer::{StreamDecoder, Tok};
use serde_json::Value;
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

const LIMIT: usize = 1 << 20;
/// The server encodes a text of this many bytes on several threads.
const LONG: usize = 32 * 1024;

/// xorshift64: the same texts on every machine.
struct Draw(u64);

impl Draw {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }

    fn of<'a, T: ?Sized>(&mut self, all: &[&'a T]) -> &'a T {
        all[self.below(all.len())]
    }
}

/// Code points of the scripts our models meet, and of the corners of Unicode that tokenizers get wrong.
const RANGES: [(u32, u32); 24] = [
    (0x20, 0x7E),
    (0x20, 0x7E),
    (0x20, 0x7E),
    (0x00, 0x1F),
    (0xA1, 0x24F),
    (0x300, 0x36F),
    (0x370, 0x52F),
    (0x590, 0x6FF),
    (0x900, 0x97F),
    (0xE00, 0xE7F),
    (0x1100, 0x11FF),
    (0x1E00, 0x1FFF),
    (0x2000, 0x214F),
    (0x2460, 0x27BF),
    (0x3000, 0x30FF),
    (0x4E00, 0x9FFF),
    (0xAC00, 0xD7A3),
    (0xF900, 0xFDFF),
    (0xFE00, 0xFFEF),
    (0x1D100, 0x1D7FF),
    (0x1F1E6, 0x1F1FF),
    (0x1F300, 0x1FAFF),
    (0x20000, 0x323AF),
    (0x10FF00, 0x10FFFF),
];

/// Words, code, spaces and digits of every kind, contractions, characters whose composition changes their length.
const PARTS: [&str; 44] = [
    "the",
    " of",
    " and",
    " water",
    " when",
    "We'll",
    "it's",
    "DON'T",
    "\u{2019}s",
    " stra\u{df}e",
    " no\u{eb}l",
    " \u{43f}\u{440}\u{438}\u{432}\u{435}\u{442}",
    "\u{4f60}\u{597d}\u{4e16}\u{754c}",
    "\u{3053}\u{3093}\u{306b}\u{3061}\u{306f}",
    "\u{d55c}\u{ad6d}\u{c5b4}",
    " \u{645}\u{631}\u{62d}\u{628}\u{627}",
    "\u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947}",
    "e\u{301}\u{327}",
    "\u{1ebf}\u{323}",
    "\u{212a}",
    "\u{fdfa}",
    "\u{ac00}\u{11a8}",
    " ",
    "  ",
    "    ",
    "\n",
    "\n\n",
    " \n",
    "\r\n",
    "\t",
    "\u{a0}",
    "\u{3000}",
    "\u{2028}",
    "\u{85}",
    "1234567890",
    "3.14159",
    "\u{967}\u{968}",
    "\u{ff11}\u{ff12}",
    "def f(x):\n    return x**2 + 3\n",
    "{\"a\": [1, 2.5e-10, null]}\n",
    "https://example.com/a?b=c&d=%20#e",
    "/*----------*/",
    "\u{1f468}\u{200d}\u{1f469}\u{200d}\u{1f467}",
    "\u{1f44d}\u{1f3fd}",
];

/// One text of a few dozen bytes to a few kilobytes; at least `least` bytes long.
fn text(draw: &mut Draw, added: &[String], least: usize) -> String {
    let mut out = String::new();
    let pieces = 1 + draw.below(24);
    let mut n = 0;
    while n < pieces || out.len() < least {
        n += 1;
        match draw.below(6) {
            0 => {
                for _ in 0..1 + draw.below(24) {
                    let (first, last) = RANGES[draw.below(RANGES.len())];
                    out.extend(char::from_u32(first + draw.below((last - first + 1) as usize) as u32));
                }
            }
            1 | 2 => {
                for _ in 0..1 + draw.below(12) {
                    out.push_str(draw.of(&PARTS));
                }
            }
            // a control token's spelling: whole, or without its first or last character
            3 if !added.is_empty() => {
                let token = added[draw.below(added.len())].as_str();
                let mut cut = token.chars();
                match draw.below(4) {
                    0 => drop(cut.next()),
                    1 => drop(cut.next_back()),
                    _ => {}
                }
                out.push_str(cut.as_str());
            }
            4 => out.push_str(&draw.of(&PARTS).repeat(1 + draw.below(70))),
            _ => (0..1 + draw.below(70)).for_each(|_| out.push(char::from(b'0' + draw.below(10) as u8))),
        }
    }
    out
}

/// The start of a text, for a message.
fn start(text: &str) -> String {
    text.chars().take(120).collect()
}

fn check(name: &str, dir: &Path, texts: usize) {
    let tok = Tok::from_dir(dir).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert!(tok.has_toks(), "{name}: the native tokenizer does not load it");
    let reference = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap_or_else(|e| panic!("{name}: {e}"));
    let mut added: Vec<String> = reference.get_added_tokens_decoder().into_values().map(|t| t.content).collect();
    added.sort();
    let mut draw = Draw(88_172_645_463_325_252);
    let mut long = 0;
    for n in 0..texts {
        let least = if n % 25 == 24 { LONG + draw.below(LONG) } else { 0 };
        let text = text(&mut draw, &added, least);
        long += usize::from(text.len() >= LONG);
        let ids = tok.encode_bounded(&text, LIMIT).unwrap_or_else(|e| panic!("{name}, text {n}: {e:?}"));
        let want = reference.encode(text.as_str(), false).unwrap_or_else(|e| panic!("{name}, text {n}: {e}"));
        assert_eq!(ids, want.get_ids(), "{name}, text {n}, protocol text: {:?}", start(&text));
        let data = tok.encode_data_bounded(&text, LIMIT).unwrap_or_else(|e| panic!("{name}, text {n}: {e:?}"));
        assert_eq!(data, tok.encode_data_fallback(&text).unwrap(), "{name}, text {n}, data: {:?}", start(&text));
        for skip_special in [false, true] {
            let whole = tok.decode(&ids, skip_special);
            assert_eq!(whole, reference.decode(&ids, skip_special).unwrap(), "{name}, text {n}, decoded: {:?}", start(&text));
            let (mut stream, mut said, mut at) = (StreamDecoder::new(skip_special), String::new(), 0);
            while at < ids.len() {
                let to = (at + 1 + draw.below(5)).min(ids.len());
                said += &stream.push(&tok, &ids[at..to]);
                at = to;
            }
            said += &stream.finish(&tok);
            assert_eq!(said, whole, "{name}, text {n}, decoded piece by piece: {:?}", start(&text));
        }
    }
    assert_eq!(long, texts / 25);
}

#[test]
fn the_small_tokenizers_give_the_ids_and_the_text_of_the_tokenizers_crate() {
    let all: Value = serde_json::from_str(include_str!("fixtures/small_tokenizers.json")).unwrap();
    let pipelines = all["pipelines"].as_object().unwrap();
    assert_eq!(pipelines.len(), 9);
    let root = std::env::temp_dir().join(format!("rexl3-tokenizer-stress-{}", std::process::id()));
    std::thread::scope(|s| {
        for (name, own) in pipelines {
            let (dir, mut doc) = (root.join(name), all["tokenizer"].clone());
            doc["normalizer"] = own["normalizer"].clone();
            doc["pre_tokenizer"] = own["pre_tokenizer"].clone();
            doc["model"]["ignore_merges"] = own["ignore_merges"].clone();
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("tokenizer.json"), doc.to_string()).unwrap();
            s.spawn(move || check(name, &dir, 100));
        }
    });
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn real_tokenizers_give_the_ids_and_the_text_of_the_tokenizers_crate() {
    let Some(folders) = std::env::var_os("REXL3_STRESS_TOKENIZERS") else {
        eprintln!("not run: REXL3_STRESS_TOKENIZERS is not set");
        return;
    };
    let folders: Vec<PathBuf> = std::env::split_paths(&folders).collect();
    std::thread::scope(|s| {
        for dir in &folders {
            s.spawn(move || check(&dir.display().to_string(), dir, 400));
        }
    });
    eprintln!("ran: {} tokenizers, 400 texts each", folders.len());
}
