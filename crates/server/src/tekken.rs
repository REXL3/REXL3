//! The tekken tokenizer (`tekken.json`): the byte-level BPE of Mistral's models, written from the file format and from the behaviour of
//! the reference tokenizer (`mistral_common`, which runs tiktoken over the same file). Nothing here is ported; the reference is named in
//! `THIRD_PARTY_NOTICES.md` and `docs/UPSTREAMS.md`, and equality with it is a measured fact (`tests/tekken_tokenizer.rs`).
//!
//! # The file
//!
//! * `config`: the split `pattern`, `default_vocab_size` (the model's vocabulary: special tokens + byte pieces),
//!   `default_num_special_tokens` and the tokenizer `version`.
//! * `vocab`: one entry per byte piece, in rank order, `token_bytes` in base64. Ranks 0 to 255 are the single bytes. Only the first
//!   `default_vocab_size - default_num_special_tokens` entries belong to the model.
//! * `special_tokens`: the control tokens by rank; unnamed ranks up to `default_num_special_tokens` are `<SPECIAL_n>`.
//! * `image` and `model_settings_builder`: what the pack's chat format needs to know ([`Settings`]).
//!
//! # Ids
//!
//! A control token's id is its rank; a byte piece's id is its rank plus the number of special tokens.
//!
//! # Encoding
//!
//! Text is cut into pieces by the split pattern, and each piece is encoded on its own: the piece's id when the whole piece is in the
//! vocabulary, else its bytes merged pair by pair, lowest rank first and leftmost among equals. A control token is never recognized in
//! text: `[INST]` typed by a user is ordinary pieces. There is no Unicode normalization.
//!
//! The pattern needs lookahead, which the `regex` crate does not have, so [`Splitter`] is a hand-written matcher of exactly the one
//! pattern every tekken file to date carries ([`SPLIT_PATTERN`]); a file with another pattern is refused at load. Its character classes
//! are built from the same Unicode tables the reference's regex engine uses (`regex-syntax`).

use std::cell::Cell;
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;

/// The split pattern this module implements. Alternatives are tried in order at each position, each with the backtracking of a
/// leftmost-first regex engine.
pub const SPLIT_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// A piece longer than this is merged with the heap form of the merge loop (the same result in `O(n log n)`): one piece can be a whole
/// request (a run of spaces is a single piece).
const HEAP_MERGE_FROM: usize = 96;

const PREFIX: u8 = 1; // [^\r\n\p{L}\p{N}]
const UPPER: u8 = 2; // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
const LOWER: u8 = 4; // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
const NUMBER: u8 = 8; // \p{N}
const PUNCT: u8 = 16; // [^\s\p{L}\p{N}]
const SPACE: u8 = 32; // \s

/// The pattern's character classes: a bit set per code point, as sorted ranges with an ASCII table in front.
struct Classes {
    ascii: [u8; 128],
    /// `(first, last, bits)`, sorted, covering every code point above ASCII whose bits are not zero.
    ranges: Vec<(u32, u32, u8)>,
}

impl Classes {
    fn new() -> Result<Self, String> {
        let sets = [
            (PREFIX, r"[^\r\n\p{L}\p{N}]"),
            (UPPER, r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]"),
            (LOWER, r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]"),
            (NUMBER, r"\p{N}"),
            (PUNCT, r"[^\s\p{L}\p{N}]"),
            (SPACE, r"\s"),
        ];
        // boundaries of every class, then one bit set per elementary interval
        let mut parsed: Vec<(u8, Vec<(u32, u32)>)> = Vec::new();
        let mut cuts: Vec<u32> = vec![0, 0x11_0000];
        for (bit, class) in sets {
            let hir = regex_syntax::ParserBuilder::new()
                .unicode(true)
                .utf8(false)
                .build()
                .parse(class)
                .map_err(|e| format!("tekken: character class {class}: {e}"))?;
            let regex_syntax::hir::HirKind::Class(regex_syntax::hir::Class::Unicode(c)) = hir.kind() else {
                return Err(format!("tekken: {class} is not a Unicode class"));
            };
            let r: Vec<(u32, u32)> = c.iter().map(|r| (r.start() as u32, r.end() as u32)).collect();
            for &(a, b) in &r {
                cuts.push(a);
                cuts.push(b + 1);
            }
            parsed.push((bit, r));
        }
        cuts.sort_unstable();
        cuts.dedup();
        let bits_at = |c: u32| -> u8 {
            let mut bits = 0;
            for (bit, r) in &parsed {
                let i = r.partition_point(|&(_, b)| b < c);
                if i < r.len() && r[i].0 <= c {
                    bits |= bit;
                }
            }
            bits
        };
        let mut ascii = [0u8; 128];
        for (c, slot) in ascii.iter_mut().enumerate() {
            *slot = bits_at(c as u32);
        }
        let mut ranges: Vec<(u32, u32, u8)> = Vec::new();
        for w in cuts.windows(2) {
            let (a, b) = (w[0].max(128), w[1] - 1);
            if a > b {
                continue;
            }
            let bits = bits_at(a);
            if bits == 0 {
                continue;
            }
            match ranges.last_mut() {
                Some(last) if last.2 == bits && last.1 + 1 == a => last.1 = b,
                _ => ranges.push((a, b, bits)),
            }
        }
        Ok(Self { ascii, ranges })
    }

    #[inline]
    fn of(&self, c: char) -> u8 {
        let c = c as u32;
        if c < 128 {
            return self.ascii[c as usize];
        }
        let i = self.ranges.partition_point(|&(_, b, _)| b < c);
        match self.ranges.get(i) {
            Some(&(a, _, bits)) if a <= c => bits,
            _ => 0,
        }
    }
}

/// Cuts text into the pieces of [`SPLIT_PATTERN`].
pub struct Splitter {
    classes: Classes,
}

/// A text as characters with their class bits and byte offsets: the matcher looks ahead and backs up by characters.
struct Chars {
    bits: Vec<u8>,
    /// Byte offset of each character, and the text's length last.
    at: Vec<usize>,
    crlf: Vec<bool>,
    slash: Vec<bool>,
    space20: Vec<bool>,
    /// The digit run found last, as character indexes `(from, end)`: every piece of a run reads the run's end from here, so a run is
    /// scanned once however many pieces it makes.
    digits: Cell<(usize, usize)>,
    /// Characters looked at so far by the run scans: the measure of the matcher's work.
    scanned: Cell<u64>,
}

impl Splitter {
    pub fn new() -> Result<Self, String> {
        Ok(Self { classes: Classes::new()? })
    }

    /// The pieces of `text`, in order, as byte ranges. Every character belongs to exactly one piece.
    pub fn split<'a>(&self, text: &'a str) -> Vec<&'a str> {
        self.split_counted(text).0
    }

    /// [`Splitter::split`] with its work: the characters classified plus the characters the run scans looked at, over every window.
    /// Linear in the text (a test holds it to that): no piece rescans what an earlier piece of the same run scanned.
    fn split_counted<'a>(&self, text: &'a str) -> (Vec<&'a str>, u64) {
        // long inputs are scanned in windows so the per-character tables stay small
        let mut out = Vec::new();
        let mut work = 0u64;
        let mut start = 0;
        const WINDOW: usize = 1 << 16;
        while start < text.len() {
            // Take up to WINDOW characters. When the text continues beyond the window, a piece is kept only when the text beyond
            // cannot change it, and the next window starts at the first piece that is not kept. What a piece depends on:
            // * a word or punctuation piece: the characters up to the one after its end (kept when it ends 4 or more before the
            //   window's end);
            // * a digit piece: the length of the rest of its digit run; a whitespace piece: where its whitespace run ends and
            //   where the run's last line end is. So no piece that reaches into the digit or whitespace run at the window's end is
            //   kept.
            // When nothing is kept (one run fills the window) the window grows.
            let mut span = WINDOW;
            loop {
                let (chars, whole) = self.chars(&text[start..], span);
                let n = chars.bits.len();
                let mut tail = n;
                if !whole && n > 0 {
                    let kind = chars.bits[n - 1] & (NUMBER | SPACE);
                    while kind != 0 && tail > 0 && chars.bits[tail - 1] & kind != 0 {
                        tail -= 1;
                    }
                }
                work += (n + (n - tail)) as u64;
                let mut i = 0;
                let mut cut = None;
                let mut pieces: Vec<(usize, usize)> = Vec::new();
                while i < n {
                    let end = self.piece(&chars, i).unwrap_or(i + 1).max(i + 1);
                    if !whole && (end > tail || end + 4 >= n) {
                        cut = Some(i);
                        break;
                    }
                    pieces.push((chars.at[i], chars.at[end]));
                    i = end;
                }
                work += chars.scanned.get();
                if let Some(c) = cut {
                    if c == 0 {
                        // one run fills the window: look further
                        span *= 4;
                        continue;
                    }
                    out.extend(pieces.iter().map(|&(a, b)| &text[start + a..start + b]));
                    start += chars.at[c];
                } else {
                    out.extend(pieces.iter().map(|&(a, b)| &text[start + a..start + b]));
                    start = text.len();
                }
                break;
            }
        }
        (out, work)
    }

    /// The first `limit` characters of `text` (all of them: `true`).
    fn chars(&self, text: &str, limit: usize) -> (Chars, bool) {
        let mut c = Chars {
            bits: Vec::new(),
            at: Vec::new(),
            crlf: Vec::new(),
            slash: Vec::new(),
            space20: Vec::new(),
            digits: Cell::new((0, 0)),
            scanned: Cell::new(0),
        };
        let mut whole = true;
        let mut end = text.len();
        for (n, (at, ch)) in text.char_indices().enumerate() {
            if n == limit {
                whole = false;
                end = at;
                break;
            }
            c.bits.push(self.classes.of(ch));
            c.at.push(at);
            c.crlf.push(ch == '\r' || ch == '\n');
            c.slash.push(ch == '/');
            c.space20.push(ch == ' ');
        }
        c.at.push(end);
        (c, whole)
    }

    /// The end (a character index) of the piece that starts at character `i`: the first alternative that matches there.
    fn piece(&self, c: &Chars, i: usize) -> Option<usize> {
        let n = c.bits.len();
        let run = |from: usize, bit: u8| -> usize {
            let mut j = from;
            while j < n && c.bits[j] & bit != 0 {
                j += 1;
            }
            c.scanned.set(c.scanned.get() + (j - from) as u64 + 1);
            j
        };
        // the optional prefix character of the first two alternatives: taken first, given back when the rest does not match
        let starts: [Option<usize>; 2] = [if c.bits[i] & PREFIX != 0 { Some(i + 1) } else { None }, Some(i)];
        // 1. prefix? upper* lower+
        for j in starts.into_iter().flatten() {
            let u = run(j, UPPER);
            let mut k = u;
            loop {
                if k < n && c.bits[k] & LOWER != 0 {
                    return Some(run(k, LOWER));
                }
                if k == j {
                    break;
                }
                k -= 1;
            }
        }
        // 2. prefix? upper+ lower*
        for j in starts.into_iter().flatten() {
            let u = run(j, UPPER);
            if u > j {
                return Some(run(u, LOWER));
            }
        }
        // 3. one to three digits, followed by whole groups of three up to the end of the digit run. The run's end is found once, by
        // the run's first piece; the pieces after it read it from `c.digits` (scanning to the end again for each piece would cost the
        // square of the run's length).
        let (from, end) = c.digits.get();
        let digits = if from <= i && i < end {
            end - i
        } else {
            let end = run(i, NUMBER);
            if end > i {
                c.digits.set((i, end));
            }
            end - i
        };
        if digits > 0 {
            for take in (1..=digits.min(3)).rev() {
                if (digits - take) % 3 == 0 {
                    return Some(i + take);
                }
            }
            // 4. one or two digits
            return Some(i + digits.min(2));
        }
        // 5. a space?, punctuation+, then line ends and slashes
        let p = if c.space20[i] { i + 1 } else { i };
        let q = run(p, PUNCT);
        if q > p {
            let mut e = q;
            while e < n && (c.crlf[e] || c.slash[e]) {
                e += 1;
            }
            return Some(e);
        }
        let w = run(i, SPACE);
        if w > i {
            // 6. whitespace up to its last line end
            if let Some(k) = (i..w).rev().find(|&k| c.crlf[k]) {
                return Some(k + 1);
            }
            // 7. whitespace not followed by a non-space: the whole run at the end of the text, else all but its last character
            if w == n {
                return Some(w);
            }
            if w - i >= 2 {
                return Some(w - 1);
            }
            // 8. whitespace
            return Some(w);
        }
        None
    }
}

/// What the file says about images (`image`): the vision patch size, the longest side and the spatial merge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageConfig {
    pub patch_size: usize,
    pub max_image_size: usize,
    pub spatial_merge_size: usize,
}

/// The reasoning efforts the file declares (`model_settings_builder.reasoning_effort`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EffortConfig {
    pub values: Vec<String>,
    pub default: String,
}

/// A loaded `tekken.json`.
pub struct Tekken {
    /// Byte piece of each rank.
    pieces: Vec<Box<[u8]>>,
    ranks: HashMap<Box<[u8]>, u32>,
    /// Spelling of each control token, by id.
    specials: Vec<String>,
    special_ids: HashMap<String, u32>,
    splitter: Splitter,
    pub settings: Settings,
}

/// What a `tekken.json` declares beside its vocabulary: what a chat format reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Settings {
    /// The tokenizer version (`config.version`): `v15`.
    pub version: String,
    pub image: Option<ImageConfig>,
    pub efforts: Option<EffortConfig>,
    /// Whether the file declares a `json_schema` model setting (a response format's schema is then written into the prompt).
    pub json_schema: bool,
}

/// The file without its vocabulary.
#[derive(serde::Deserialize)]
struct Header {
    config: HeaderConfig,
    #[serde(default)]
    image: Option<serde_json::Value>,
    #[serde(default)]
    model_settings_builder: Option<serde_json::Value>,
}

#[derive(serde::Deserialize)]
struct HeaderConfig {
    version: String,
}

impl Settings {
    /// Read the declarations of the file at `path`; the vocabulary is skipped.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("tekken.json: {e}"))?;
        let h: Header = serde_json::from_str(&text).map_err(|e| format!("tekken.json: {e}"))?;
        Self::new(h.config.version, h.image.as_ref(), h.model_settings_builder.as_ref())
    }

    fn new(version: String, image: Option<&serde_json::Value>, builder: Option<&serde_json::Value>) -> Result<Self, String> {
        let usize_of = |v: &serde_json::Value, k: &str| v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize);
        let image = match image {
            Some(v) if !v.is_null() => Some(ImageConfig {
                patch_size: usize_of(v, "image_patch_size").filter(|&p| p > 0).ok_or("tekken.json: image.image_patch_size")?,
                max_image_size: usize_of(v, "max_image_size").filter(|&p| p > 0).ok_or("tekken.json: image.max_image_size")?,
                spatial_merge_size: usize_of(v, "spatial_merge_size").unwrap_or(1).max(1),
            }),
            _ => None,
        };
        let builder = builder.filter(|v| !v.is_null());
        let efforts = match builder.and_then(|b| b.get("reasoning_effort")).filter(|v| !v.is_null()) {
            Some(e) => {
                let values: Vec<String> = e
                    .get("values")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
                    .unwrap_or_default();
                let default = e
                    .get("default")
                    .and_then(|d| d.as_str())
                    .ok_or("tekken.json: model_settings_builder.reasoning_effort has no default")?
                    .to_string();
                if !values.contains(&default) {
                    return Err("tekken.json: the default reasoning effort is not one of its values".into());
                }
                Some(EffortConfig { values, default })
            }
            None => None,
        };
        let json_schema = builder.and_then(|b| b.get("json_schema")).is_some_and(|v| !v.is_null());
        Ok(Self { version, image, efforts, json_schema })
    }
}

#[derive(serde::Deserialize)]
struct FileConfig {
    pattern: String,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
    version: String,
}

#[derive(serde::Deserialize)]
struct FileVocab {
    rank: usize,
    token_bytes: String,
}

#[derive(serde::Deserialize)]
struct FileSpecial {
    rank: usize,
    token_str: String,
}

#[derive(serde::Deserialize)]
struct File {
    config: FileConfig,
    vocab: Vec<FileVocab>,
    #[serde(default)]
    special_tokens: Option<Vec<FileSpecial>>,
    #[serde(default)]
    image: Option<serde_json::Value>,
    #[serde(default)]
    model_settings_builder: Option<serde_json::Value>,
}

fn base64(s: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for b in s.bytes() {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            _ => return Err(format!("not base64: {s:?}")),
        };
        acc = (acc << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

/// The most control tokens a file may declare (the model's file declares 1,000).
const MAX_SPECIAL_TOKENS: usize = 1 << 16;
/// The largest vocabulary a file may declare, control tokens included (the model's file declares 131,072).
const MAX_VOCAB_SIZE: usize = 1 << 24;

/// A rank or an id as the `u32` the engine uses; a value that does not fit is refused, not cut.
fn id_of(i: usize) -> Result<u32, String> {
    u32::try_from(i).map_err(|_| format!("tekken.json: {i} is not a token id"))
}

impl Tekken {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("tekken.json: {e}"))?;
        Self::from_json(&text)
    }

    pub fn from_json(text: &str) -> Result<Self, String> {
        let file: File = serde_json::from_str(text).map_err(|e| format!("tekken.json: {e}"))?;
        if file.config.pattern != SPLIT_PATTERN {
            return Err("tekken.json: its split pattern is not the one this tokenizer implements".into());
        }
        let n_special = file.config.default_num_special_tokens;
        // the file is a pack's own, read before anything is allocated from its counts: sizes far beyond any model's are refused
        if n_special > MAX_SPECIAL_TOKENS {
            return Err(format!("tekken.json: default_num_special_tokens {n_special} is above {MAX_SPECIAL_TOKENS}"));
        }
        if file.config.default_vocab_size > MAX_VOCAB_SIZE {
            return Err(format!("tekken.json: default_vocab_size {} is above {MAX_VOCAB_SIZE}", file.config.default_vocab_size));
        }
        let n_pieces = file
            .config
            .default_vocab_size
            .checked_sub(n_special)
            .ok_or("tekken.json: default_vocab_size is below default_num_special_tokens")?;
        if file.vocab.len() < n_pieces {
            return Err(format!("tekken.json: {} vocabulary entries, the model needs {n_pieces}", file.vocab.len()));
        }
        let mut pieces: Vec<Box<[u8]>> = Vec::with_capacity(n_pieces);
        let mut ranks: HashMap<Box<[u8]>, u32> = HashMap::with_capacity(n_pieces);
        for (i, v) in file.vocab.iter().take(n_pieces).enumerate() {
            if v.rank != i {
                return Err(format!("tekken.json: vocabulary entry {i} has rank {}", v.rank));
            }
            let bytes: Box<[u8]> = base64(&v.token_bytes)?.into_boxed_slice();
            if bytes.is_empty() || (i < 256 && bytes[..] != [i as u8]) {
                return Err(format!("tekken.json: vocabulary entry {i} is not the piece its rank requires"));
            }
            if ranks.insert(bytes.clone(), id_of(i)?).is_some() {
                return Err(format!("tekken.json: vocabulary entry {i} repeats an earlier piece"));
            }
            pieces.push(bytes);
        }
        if n_pieces < 256 {
            return Err("tekken.json: the vocabulary does not hold the 256 single bytes".into());
        }
        let mut specials: Vec<String> = (0..n_special).map(|i| format!("<SPECIAL_{i}>")).collect();
        for s in file.special_tokens.ok_or("tekken.json: no special_tokens list")? {
            // tokens beyond the model's special range are not part of this vocabulary
            if s.rank < n_special {
                specials[s.rank] = s.token_str;
            }
        }
        let mut special_ids = HashMap::with_capacity(n_special);
        for (i, s) in specials.iter().enumerate() {
            if special_ids.insert(s.clone(), id_of(i)?).is_some() {
                return Err(format!("tekken.json: special token {s} is listed twice"));
            }
        }
        let settings = Settings::new(file.config.version, file.image.as_ref(), file.model_settings_builder.as_ref())?;
        Ok(Self { pieces, ranks, specials, special_ids, splitter: Splitter::new()?, settings })
    }

    /// Ids in the model's vocabulary: control tokens, then byte pieces.
    pub fn vocab_size(&self) -> usize {
        self.specials.len() + self.pieces.len()
    }

    pub fn num_special(&self) -> usize {
        self.specials.len()
    }

    /// The id of a control token by its spelling (`[INST]`).
    pub fn special_id(&self, spelling: &str) -> Option<u32> {
        self.special_ids.get(spelling).copied()
    }

    /// The control tokens' spellings with their ids.
    pub fn specials(&self) -> impl Iterator<Item = (&str, u32)> {
        self.specials.iter().enumerate().map(|(i, s)| (s.as_str(), i as u32))
    }

    pub fn is_special(&self, id: u32) -> bool {
        (id as usize) < self.specials.len()
    }

    /// The bytes of a byte-piece id (`None` for a control token or an id outside the vocabulary).
    pub fn piece(&self, id: u32) -> Option<&[u8]> {
        (id as usize).checked_sub(self.specials.len()).and_then(|r| self.pieces.get(r)).map(|b| &b[..])
    }

    /// The id of the byte piece that is exactly `bytes`.
    pub fn piece_id(&self, bytes: &[u8]) -> Option<u32> {
        self.ranks.get(bytes).map(|r| r + self.specials.len() as u32)
    }

    /// The pieces of `text` under the split pattern.
    pub fn split<'a>(&self, text: &'a str) -> Vec<&'a str> {
        self.splitter.split(text)
    }

    /// Token ids of `text`. No control token is recognized and none is added.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let offset = self.specials.len() as u32;
        let mut out = Vec::with_capacity(text.len() / 3 + 1);
        for piece in self.splitter.split(text) {
            let piece = piece.as_bytes();
            if let Some(&r) = self.ranks.get(piece) {
                out.push(r + offset);
            } else if piece.len() < HEAP_MERGE_FROM {
                merge_small(piece, &self.ranks, offset, &mut out);
            } else {
                merge_large(piece, &self.ranks, offset, &mut out);
            }
        }
        out
    }

    /// The text of `ids`. A control token is written as its spelling, or left out with `skip_special`; each run of byte pieces
    /// between two control tokens is decoded on its own, an incomplete character becoming U+FFFD. Ids outside the vocabulary decode
    /// to nothing.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut out = String::new();
        let mut run: Vec<u8> = Vec::new();
        for &id in ids {
            match self.piece(id) {
                Some(bytes) => run.extend_from_slice(bytes),
                None => {
                    if !run.is_empty() {
                        out.push_str(&String::from_utf8_lossy(&run));
                        run.clear();
                    }
                    if !skip_special {
                        if let Some(s) = self.specials.get(id as usize) {
                            out.push_str(s);
                        }
                    }
                }
            }
        }
        if !run.is_empty() {
            out.push_str(&String::from_utf8_lossy(&run));
        }
        out
    }

    /// Every id's bytes as a grammar engine wants them: a byte piece's bytes, and for a control token the marker byte 0xFF followed
    /// by its spelling (the convention of `structured::GrammarEnv::from_words`).
    pub fn grammar_words(&self) -> Vec<Vec<u8>> {
        let mut words: Vec<Vec<u8>> = Vec::with_capacity(self.vocab_size());
        for s in &self.specials {
            let mut w = vec![0xFF];
            w.extend_from_slice(s.as_bytes());
            words.push(w);
        }
        words.extend(self.pieces.iter().map(|p| p.to_vec()));
        words
    }
}

const NO_RANK: u32 = u32::MAX;

/// The merge loop on a short piece: the adjacent pair with the lowest rank is merged, leftmost among equals, until no pair is in the
/// vocabulary.
fn merge_small(piece: &[u8], ranks: &HashMap<Box<[u8]>, u32>, offset: u32, out: &mut Vec<u32>) {
    // parts[i] = (start of part i, rank of the pair part i + part i+1); a sentinel part ends the list
    let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
    let rank_of = |a: usize, b: usize| ranks.get(&piece[a..b]).copied().unwrap_or(NO_RANK);
    for i in 0..piece.len() {
        let r = if i + 2 <= piece.len() { rank_of(i, i + 2) } else { NO_RANK };
        parts.push((i, r));
    }
    parts.push((piece.len(), NO_RANK));
    loop {
        let mut best = (NO_RANK, usize::MAX);
        for (i, &(_, r)) in parts[..parts.len() - 1].iter().enumerate() {
            if r < best.0 {
                best = (r, i);
            }
        }
        if best.0 == NO_RANK {
            break;
        }
        let i = best.1;
        parts.remove(i + 1);
        // the merged part's pair with its right neighbour, and the left neighbour's pair with the merged part
        parts[i].1 = if i + 2 < parts.len() { rank_of(parts[i].0, parts[i + 2].0) } else { NO_RANK };
        if i > 0 {
            parts[i - 1].1 = rank_of(parts[i - 1].0, parts[i + 1].0);
        }
    }
    for w in parts.windows(2) {
        out.push(ranks[&piece[w[0].0..w[1].0]] + offset);
    }
}

/// The same merge order on a long piece, with a heap of candidate pairs over a linked list of parts. A heap entry is a pair as it
/// was when pushed (`rank, start, middle, end`); it is skipped when either part has changed since.
fn merge_large(piece: &[u8], ranks: &HashMap<Box<[u8]>, u32>, offset: u32, out: &mut Vec<u32>) {
    use std::cmp::Reverse;
    let n = piece.len();
    // next[i]: the start of the part after the part that starts at i (n: none); prev likewise; alive[i]: a part starts at i
    let mut next: Vec<usize> = (1..=n).collect();
    let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
    let mut alive = vec![true; n];
    let rank_of = |a: usize, b: usize| ranks.get(&piece[a..b]).copied().unwrap_or(NO_RANK);
    let mut heap: BinaryHeap<Reverse<(u32, usize, usize, usize)>> = BinaryHeap::with_capacity(n);
    for i in 0..n.saturating_sub(1) {
        let r = rank_of(i, i + 2);
        if r != NO_RANK {
            heap.push(Reverse((r, i, i + 1, i + 2)));
        }
    }
    while let Some(Reverse((_, a, m, e))) = heap.pop() {
        if !alive[a] || next[a] != m || m >= n || !alive[m] || next[m] != e {
            continue;
        }
        // merge the part at m into the part at a
        alive[m] = false;
        next[a] = e;
        if e < n {
            prev[e] = a;
            let r = rank_of(a, next[e]);
            if r != NO_RANK {
                heap.push(Reverse((r, a, e, next[e])));
            }
        }
        if a > 0 {
            let p = prev[a];
            let r = rank_of(p, e);
            if r != NO_RANK {
                heap.push(Reverse((r, p, a, e)));
            }
        }
    }
    let mut i = 0;
    while i < n {
        out.push(ranks[&piece[i..next[i]]] + offset);
        i = next[i];
    }
}

/// A small tokenizer file for tests: the 256 bytes, `ab`, `abc`, and four control tokens of which two are named.
#[cfg(test)]
pub(crate) fn toy_file() -> String {
    use std::fmt::Write;
    let b64 = |b: &[u8]| {
        const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut s = String::new();
        for c in b.chunks(3) {
            let v = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
            s.push(T[(v >> 18) as usize & 63] as char);
            s.push(T[(v >> 12) as usize & 63] as char);
            s.push(if c.len() > 1 { T[(v >> 6) as usize & 63] as char } else { '=' });
            s.push(if c.len() > 2 { T[v as usize & 63] as char } else { '=' });
        }
        s
    };
    let mut vocab = String::new();
    let mut entries: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    entries.push(b"ab".to_vec());
    entries.push(b"abc".to_vec());
    entries.push(b"never".to_vec()); // beyond default_vocab_size: not part of the model
    for (i, e) in entries.iter().enumerate() {
        write!(vocab, "{}{{\"rank\":{i},\"token_bytes\":\"{}\",\"token_str\":null}}", if i > 0 { "," } else { "" }, b64(e))
            .unwrap();
    }
    format!(
        "{{\"config\":{{\"pattern\":{},\"num_vocab_tokens\":999,\"default_vocab_size\":262,\"default_num_special_tokens\":4,\"version\":\"v15\"}},\
         \"vocab\":[{vocab}],\"special_tokens\":[{{\"rank\":0,\"token_str\":\"<unk>\",\"is_control\":true}},{{\"rank\":1,\"token_str\":\"<s>\",\"is_control\":true}}],\
         \"image\":{{\"image_patch_size\":14,\"max_image_size\":1540,\"spatial_merge_size\":2}},\
         \"model_settings_builder\":{{\"reasoning_effort\":{{\"type\":\"enum\",\"accepts_none\":true,\"default\":\"high\",\"values\":[\"low\",\"high\",\"max\"]}},\
         \"json_schema\":{{\"type\":\"json_schema\",\"accepts_none\":false,\"default\":null}}}}}}",
        serde_json::to_string(SPLIT_PATTERN).unwrap()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(text: &str) -> Vec<&str> {
        Splitter::new().unwrap().split(text)
    }

    #[test]
    fn words_take_one_leading_non_letter_and_digits_group_in_threes_from_the_right() {
        assert_eq!(split("Hello world"), ["Hello", " world"]);
        assert_eq!(split("a/b//c/\n"), ["a", "/b", "//", "c", "/\n"]);
        assert_eq!(split("1234567"), ["1", "234", "567"]);
        assert_eq!(split("12345678"), ["12", "345", "678"]);
        assert_eq!(split("123"), ["123"]);
        assert_eq!(split("a1b22c333d4444"), ["a", "1", "b", "22", "c", "333", "d", "4", "444"]);
        assert_eq!(split("HELLOworld helloWORLD"), ["HELLOworld", " hello", "WORLD"]);
        assert_eq!(split("HELLO WORLD"), ["HELLO", " WORLD"]);
        assert_eq!(split(" 42"), [" ", "42"]);
        assert_eq!(split("x²³"), ["x", "²³"]);
    }

    #[test]
    fn whitespace_ends_at_its_last_line_end_and_leaves_one_space_for_the_next_word() {
        assert_eq!(split("x \n y"), ["x", " \n", " y"]);
        assert_eq!(split("a   b"), ["a", "  ", " b"]);
        assert_eq!(split("a\r\n\r\nb"), ["a", "\r\n\r\n", "b"]);
        assert_eq!(split("trailing   "), ["trailing", "   "]);
        assert_eq!(split("   leading"), ["  ", " leading"]);
        assert_eq!(split("a \n  \n   b"), ["a", " \n  \n", "  ", " b"]);
        assert_eq!(split(" "), [" "]);
        assert_eq!(split("a !"), ["a", " !"]);
        assert_eq!(split("a  !"), ["a", " ", " !"]);
        assert_eq!(split("!\n/x"), ["!\n/", "x"]);
    }

    #[test]
    fn an_upper_run_gives_back_to_the_lower_run() {
        // Lo is in both classes: the upper run takes "日本語", then gives the last one back so that lower+ has something
        assert_eq!(split("日本語"), ["日本語"]);
        // Lu Lu then a digit: alternative 1 fails with and without the prefix, alternative 2 takes the run
        assert_eq!(split("AB1"), ["AB", "1"]);
        // a combining mark is a prefix character and a member of both runs
        assert_eq!(split("e\u{301}"), ["e\u{301}"]);
        assert_eq!(split("\u{301}a"), ["\u{301}a"]);
        assert_eq!(split("1\u{301}"), ["1", "\u{301}"]);
        // Lo then Lu: lower+ can only start at the Lo
        assert_eq!(split("日A1"), ["日", "A", "1"]);
    }

    #[test]
    fn every_character_is_in_exactly_one_piece_and_windows_do_not_move_cuts() {
        let unit = "Abc dEF 1234567 \n\t.,!?é日😀-_/ x  y\r\n";
        let long: String = unit.repeat(9000);
        let whole = split(&long);
        assert_eq!(whole.concat(), long);
        let one = split(unit);
        // the unit ends in a line end, so the pieces of the repetition are the unit's pieces repeated
        assert_eq!(whole.len(), one.len() * 9000);
        assert!(whole.chunks(one.len()).all(|c| c == one.as_slice()));
        // one run longer than a window
        let spaces = " ".repeat(300_000) + "x";
        assert_eq!(split(&spaces).iter().map(|p| p.len()).collect::<Vec<_>>(), [299_999, 2]);
        let digits = "7".repeat(200_000);
        assert_eq!(split(&digits).len(), 66_667);
    }

    /// The matcher's work is linear in the text. One run of digits is the case that was not: every piece of the run scanned to the
    /// run's end, which for 200,000 digits is 6.7e9 characters looked at, and for 4 MiB of them 2.9e12.
    #[test]
    fn the_work_of_a_long_run_is_linear_in_its_length() {
        let s = Splitter::new().unwrap();
        // characters classified plus characters scanned, per character of text, over all the windows a run makes
        const PER_CHAR: u64 = 8;
        for n in [200_000usize, 4 << 20, (4 << 20) + 1, (4 << 20) + 2] {
            let digits = "7".repeat(n);
            let (pieces, work) = s.split_counted(&digits);
            assert!(work <= PER_CHAR * n as u64, "{n} digits: {work} steps");
            // groups of three from the right: the first piece takes what is left over
            assert_eq!(pieces.len(), n.div_ceil(3));
            assert_eq!(pieces[0].len(), if n % 3 == 0 { 3 } else { n % 3 });
            assert!(pieces[1..].iter().all(|p| p.len() == 3));
        }
        // runs of every other kind, and a run that starts in one window and ends windows later
        let mixed = ["x".repeat(1 << 20), "X".repeat(1 << 20), " ".repeat(1 << 20), "\n".repeat(1 << 20), "!".repeat(1 << 20)]
            .concat()
            + &"ab 12 ".repeat(20_000)
            + &"9".repeat(1 << 20)
            + " end";
        let (pieces, work) = s.split_counted(&mixed);
        assert_eq!(pieces.concat(), mixed);
        assert!(work <= PER_CHAR * mixed.len() as u64, "{} characters: {work} steps", mixed.len());
        // digits in short runs between other text: the cached run end never serves another run
        let (pieces, _) = s.split_counted("12345 1234 x123456y 7");
        assert_eq!(pieces, ["12", "345", " ", "1", "234", " x", "123", "456", "y", " ", "7"]);
    }

    /// A small vocabulary: the 256 bytes, then merges given as byte strings in rank order.
    fn toy(merges: &[&[u8]]) -> HashMap<Box<[u8]>, u32> {
        let mut ranks: HashMap<Box<[u8]>, u32> = (0..=255u8).map(|b| (vec![b].into_boxed_slice(), b as u32)).collect();
        for (i, m) in merges.iter().enumerate() {
            ranks.insert(m.to_vec().into_boxed_slice(), 256 + i as u32);
        }
        ranks
    }

    #[test]
    fn the_lowest_rank_pair_merges_first_and_the_leftmost_among_equals() {
        let ranks = toy(&[b"ab", b"bc", b"abc", b"aa", b"aaa"]);
        let run = |p: &[u8]| {
            let (mut s, mut l) = (Vec::new(), Vec::new());
            merge_small(p, &ranks, 0, &mut s);
            merge_large(p, &ranks, 0, &mut l);
            assert_eq!(s, l, "{p:?}");
            s
        };
        // "ab" (256) merges before "bc" (257); then "ab"+"c" is "abc" (258)
        assert_eq!(run(b"abc"), [258]);
        assert_eq!(run(b"bcab"), [257, 256]);
        // "aa" pairs merge left to right: aaaa -> aa a a -> aa aa (the pair "aaa" has a higher rank than "aa")
        assert_eq!(run(b"aaaa"), [259, 259]);
        assert_eq!(run(b"aaa"), [260]);
        assert_eq!(run(b"aaaaa"), [259, 260]);
        assert_eq!(run(b"zz"), [b'z' as u32, b'z' as u32]);
    }

    #[test]
    fn the_heap_merge_equals_the_scan_merge_on_random_pieces() {
        // merges over a 3-letter alphabet, in a fixed pseudo-random rank order
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let mut merges: Vec<Vec<u8>> = Vec::new();
        let mut known: Vec<Vec<u8>> = vec![b"a".to_vec(), b"b".to_vec(), b"c".to_vec()];
        for _ in 0..60 {
            let (x, y) = (known[rnd(known.len() as u64) as usize].clone(), known[rnd(known.len() as u64) as usize].clone());
            let m = [x, y].concat();
            if m.len() <= 9 && !known.contains(&m) {
                known.push(m.clone());
                merges.push(m);
            }
        }
        let refs: Vec<&[u8]> = merges.iter().map(|m| &m[..]).collect();
        let ranks = toy(&refs);
        for _ in 0..400 {
            let len = 1 + rnd(300) as usize;
            let p: Vec<u8> = (0..len).map(|_| b"abc"[rnd(3) as usize]).collect();
            let (mut s, mut l) = (Vec::new(), Vec::new());
            merge_small(&p, &ranks, 0, &mut s);
            merge_large(&p, &ranks, 0, &mut l);
            assert_eq!(s, l);
        }
    }

    #[test]
    fn base64_reads_padded_and_unpadded_groups() {
        assert_eq!(base64("0LU=").unwrap(), [0xD0, 0xB5]);
        assert_eq!(base64("YQ==").unwrap(), b"a");
        assert_eq!(base64("YWJj").unwrap(), b"abc");
        assert!(base64("a b").is_err());
    }

    #[test]
    fn a_file_loads_with_ids_offset_by_the_special_tokens() {
        let t = Tekken::from_json(&toy_file()).unwrap();
        assert_eq!((t.vocab_size(), t.num_special()), (262, 4));
        assert_eq!(t.special_id("<s>"), Some(1));
        assert_eq!(t.special_id("<SPECIAL_3>"), Some(3));
        assert_eq!(t.encode("abc ab<s>"), [4 + 257, 4 + b' ' as u32, 4 + 256, 4 + b'<' as u32, 4 + b's' as u32, 4 + b'>' as u32]);
        assert_eq!(t.decode(&[1, 4 + 257, 3, 4 + 256], false), "<s>abc<SPECIAL_3>ab");
        assert_eq!(t.decode(&[1, 4 + 257, 3, 4 + 256], true), "abcab");
        // an incomplete character on each side of a control token is replaced on each side
        assert_eq!(t.decode(&[4 + 0xE6, 1, 4 + 0x97], true), "\u{FFFD}\u{FFFD}");
        assert_eq!(t.settings.image, Some(ImageConfig { patch_size: 14, max_image_size: 1540, spatial_merge_size: 2 }));
        assert_eq!(t.settings.efforts.as_ref().unwrap().default, "high");
        assert!(t.settings.json_schema);
        assert_eq!(t.grammar_words()[1], b"\xFF<s>");
    }

    /// Counts a pack's file declares are bounded before anything is sized from them.
    #[test]
    fn counts_beyond_any_model_are_refused_at_load() {
        let file = toy_file();
        assert!(
            file.contains("\"default_num_special_tokens\":4,") && file.contains("\"default_vocab_size\":262,"),
            "the toy file changed"
        );
        let many = file.replace("\"default_num_special_tokens\":4,", "\"default_num_special_tokens\":18446744073709551615,");
        assert!(Tekken::from_json(&many).err().unwrap().contains("default_num_special_tokens"));
        let many = file.replace("\"default_num_special_tokens\":4,", "\"default_num_special_tokens\":65537,");
        assert!(Tekken::from_json(&many).err().unwrap().contains("is above 65536"));
        let big = file.replace("\"default_vocab_size\":262,", "\"default_vocab_size\":16777217,");
        assert!(Tekken::from_json(&big).err().unwrap().contains("default_vocab_size 16777217 is above"));
        assert!(id_of(u32::MAX as usize).is_ok() && id_of(u32::MAX as usize + 1).is_err());
    }

    #[test]
    fn another_split_pattern_is_refused() {
        let other = toy_file().replace("\\\\s+(?!\\\\S)", "\\\\s+(?!x)");
        assert!(Tekken::from_json(&other).err().unwrap().contains("split pattern"));
    }
}
