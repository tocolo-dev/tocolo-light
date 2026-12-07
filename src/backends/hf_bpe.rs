//! Native high-throughput ByteLevel-BPE counter for Hugging Face `tokenizer.json`.
//!
//! Compiles qualifying `Sequence([Split(Regex), ByteLevel])` BPE tokenizers directly into
//! a flat pair-ID merge table with verified zero-backtracking ASCII scanning, matching
//! `tokenizers::Tokenizer::encode_fast(text, false)` bit-for-bit at 20x-40x higher speed.
use crate::Error;
use crate::backends::bpe::{
    AsciiFastPath, CoreBPE, DigitMode, leading_contraction_ascii_next_safe, o200k_ascii_next_safe,
    split_case_ascii_next_safe,
};
use aho_corasick::{AhoCorasick, MatchKind};
use fancy_regex::Regex;
use rustc_hash::FxHashMap;
use serde::Deserialize;
use std::{borrow::Cow, cmp::Reverse, collections::BinaryHeap};
use unicode_normalization::UnicodeNormalization;

const EMPTY_KEY: u64 = u64::MAX;
const EMPTY_OFFSET: u32 = u32::MAX;
const SMALL_PIECE_MAX_BYTES: usize = 64;

/// Open-addressed pair-ID merge table mapping `(left_id, right_id)` -> `(rank, merged_id)`.
struct MergeTable {
    slots: Vec<MergeSlot>,
    mask: usize,
}

#[derive(Clone, Copy)]
struct MergeSlot {
    key: u64,
    rank: u32,
    merged_id: u32,
}

impl MergeTable {
    fn build(entries: Vec<(u32, u32, u32, u32)>) -> Self {
        let cap = (entries.len().saturating_mul(2).max(16)).next_power_of_two();
        let mask = cap - 1;
        let mut slots = vec![
            MergeSlot {
                key: EMPTY_KEY,
                rank: u32::MAX,
                merged_id: 0,
            };
            cap
        ];
        for (left, right, rank, merged_id) in entries {
            let key = pair_key(left, right);
            let mut idx = hash_pair(key) & mask;
            loop {
                let slot = slots[idx];
                if slot.key == EMPTY_KEY {
                    slots[idx] = MergeSlot {
                        key,
                        rank,
                        merged_id,
                    };
                    break;
                }
                if slot.key == key {
                    // First occurrence in `merges` has the lowest rank; keep it.
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
        Self { slots, mask }
    }

    #[inline(always)]
    fn get(&self, left: u32, right: u32) -> Option<(u32, u32)> {
        let key = pair_key(left, right);
        let mut idx = hash_pair(key) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.key == EMPTY_KEY {
                return None;
            }
            if slot.key == key {
                return Some((slot.rank, slot.merged_id));
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

#[inline(always)]
fn pair_key(left: u32, right: u32) -> u64 {
    ((left as u64) << 32) | (right as u64)
}

#[inline(always)]
fn hash_pair(key: u64) -> usize {
    let h = key.wrapping_mul(0x517c_c1b7_2722_0a95);
    (h ^ (h >> 33)) as usize
}

/// Compact byte-arena membership set for `ignore_merges = true` fast whole-piece checks.
struct PieceSet {
    arena: Vec<u8>,
    slots: Vec<PieceSlot>,
    mask: usize,
    max_len: usize,
}

#[derive(Clone, Copy)]
struct PieceSlot {
    offset: u32,
    len: u32,
}

impl PieceSet {
    fn build(pieces: Vec<Vec<u8>>) -> Result<Self, Error> {
        let cap = (pieces.len().saturating_mul(2).max(16)).next_power_of_two();
        let mask = cap - 1;
        let mut slots = vec![
            PieceSlot {
                offset: EMPTY_OFFSET,
                len: 0,
            };
            cap
        ];
        let total_bytes: usize = pieces.iter().map(Vec::len).sum();
        let mut arena = Vec::with_capacity(total_bytes);
        let mut max_len = 0usize;
        for piece in pieces {
            max_len = max_len.max(piece.len());
            let mut idx = hash_bytes(&piece) & mask;
            let mut exists = false;
            while slots[idx].offset != EMPTY_OFFSET {
                let slot = slots[idx];
                if slot.len as usize == piece.len() {
                    let start = slot.offset as usize;
                    if &arena[start..start + piece.len()] == piece.as_slice() {
                        exists = true;
                        break;
                    }
                }
                idx = (idx + 1) & mask;
            }
            if exists {
                continue;
            }
            let offset = u32::try_from(arena.len())
                .map_err(|_| Error::Artifact("tokenizer vocab exceeds 4 GiB".into()))?;
            let len = u32::try_from(piece.len())
                .map_err(|_| Error::Artifact("tokenizer piece exceeds 4 GiB".into()))?;
            arena.extend_from_slice(&piece);
            slots[idx] = PieceSlot { offset, len };
        }
        Ok(Self {
            arena,
            slots,
            mask,
            max_len,
        })
    }

    #[inline(always)]
    fn contains(&self, bytes: &[u8]) -> bool {
        if bytes.len() > self.max_len {
            return false;
        }
        let mut idx = hash_bytes(bytes) & self.mask;
        let target_len = bytes.len() as u32;
        loop {
            let slot = self.slots[idx];
            if slot.offset == EMPTY_OFFSET {
                return false;
            }
            if slot.len == target_len {
                let start = slot.offset as usize;
                if &self.arena[start..start + bytes.len()] == bytes {
                    return true;
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

#[inline(always)]
fn hash_bytes(bytes: &[u8]) -> usize {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h = (bytes.len() as u64).wrapping_mul(K);
    let (chunks, rem) = bytes.as_chunks::<8>();
    for &c in chunks {
        h = (h.rotate_left(5) ^ u64::from_ne_bytes(c)).wrapping_mul(K);
    }
    if !rem.is_empty() {
        let mut tail = 0u64;
        for &b in rem {
            tail = (tail << 8) | u64::from(b);
        }
        h = (h.rotate_left(5) ^ tail).wrapping_mul(K);
    }
    (h ^ (h >> 33)) as usize
}

/// Native ByteLevel-BPE tokenizer compiled from a qualifying Hugging Face `tokenizer.json`.
pub(crate) struct ByteLevelBpe {
    byte_ids: [u32; 256],
    merges: MergeTable,
    whole_vocab: Option<PieceSet>,
    added_tokens: Option<AhoCorasick>,
    regex: Regex,
    fast_ascii: AsciiFastPath,
    isolated_gaps: bool,
    nfc: bool,
}

impl ByteLevelBpe {
    /// Attempt to compile `bytes` (`tokenizer.json`) into the native ByteLevel-BPE fast path.
    /// Returns `Ok(None)` when the tokenizer uses features outside this fast path (WordPiece,
    /// Unigram, multi-stage pre-tokenizers, exotic normalizers, or `lstrip`/`rstrip`/`single_word`/
    /// `normalized` added tokens), letting the caller fall back cleanly.
    pub(crate) fn try_load(
        bytes: &[u8],
        extra_special: Option<&str>,
    ) -> Result<Option<Self>, Error> {
        let parsed: RawTokenizer = match serde_json::from_slice(bytes) {
            Ok(p) => p,
            Err(_) => {
                // Distinguish genuinely malformed JSON from valid non-BPE models (e.g. WordPiece/Unigram).
                serde_json::from_slice::<serde::de::IgnoredAny>(bytes)
                    .map_err(|e| Error::Artifact(e.to_string()))?;
                return Ok(None);
            }
        };

        // 1. Model must be plain ByteLevel BPE without unk/byte_fallback/affix/dropout rules.
        if parsed.model.kind.as_deref().is_some_and(|k| k != "BPE") {
            return Ok(None);
        }
        if parsed.model.byte_fallback.unwrap_or(false)
            || parsed.model.fuse_unk.unwrap_or(false)
            || parsed.model.unk_token.is_some()
            || parsed
                .model
                .continuing_subword_prefix
                .as_deref()
                .is_some_and(|s| !s.is_empty())
            || parsed
                .model
                .end_of_word_suffix
                .as_deref()
                .is_some_and(|s| !s.is_empty())
            || parsed.model.dropout.is_some()
        {
            return Ok(None);
        }

        // 2. Normalizer must be absent or pure NFC.
        let nfc = match parsed.normalizer {
            None => false,
            Some(ref n) if n.kind == "NFC" => true,
            Some(_) => return Ok(None),
        };

        // 3. Pre-tokenizer must be Sequence([Split(Regex), ByteLevel(add_prefix_space=false, use_regex=false)]).
        let Some(pt) = parsed.pre_tokenizer else {
            return Ok(None);
        };
        if pt.kind != "Sequence" || pt.pretokenizers.len() != 2 {
            return Ok(None);
        }
        let split = &pt.pretokenizers[0];
        let bl = &pt.pretokenizers[1];
        if split.kind != "Split" || bl.kind != "ByteLevel" {
            return Ok(None);
        }
        if bl.add_prefix_space.unwrap_or(false) || bl.use_regex.unwrap_or(false) {
            return Ok(None);
        }
        let isolated_gaps = match (split.behavior.as_deref(), split.invert.unwrap_or(false)) {
            (Some("Isolated"), false) => true,
            (Some("Removed"), true) => false,
            _ => return Ok(None),
        };
        let Some(pattern) = split.pattern.as_ref().and_then(|p| p.regex.as_deref()) else {
            return Ok(None);
        };
        if pattern.is_empty() {
            return Ok(None);
        }
        let Ok(regex) = Regex::new(pattern) else {
            return Ok(None);
        };

        // 4. Added tokens must all be plain literal matches (no lstrip/rstrip/single_word/normalized).
        let mut literals: Vec<&str> = Vec::with_capacity(parsed.added_tokens.len() + 1);
        for at in &parsed.added_tokens {
            if at.single_word || at.lstrip || at.rstrip || at.normalized || at.content.is_empty() {
                return Ok(None);
            }
            literals.push(at.content.as_str());
        }
        if let Some(extra) = extra_special {
            literals.push(extra);
        }
        let added_tokens = if literals.is_empty() {
            None
        } else {
            Some(
                AhoCorasick::builder()
                    .match_kind(MatchKind::LeftmostLongest)
                    .build(literals)
                    .map_err(|e| Error::Artifact(e.to_string()))?,
            )
        };

        // 5. Resolve GPT-2 ByteLevel single-byte IDs and merge rules.
        let (b2u, u2b) = gpt2_byte_maps();
        let mut byte_ids = [0u32; 256];
        let mut char_buf = [0u8; 4];
        for b in 0..256usize {
            let s = b2u[b].encode_utf8(&mut char_buf);
            let Some(&id) = parsed.model.vocab.get(s) else {
                return Ok(None);
            };
            byte_ids[b] = id;
        }

        let mut merge_entries = Vec::with_capacity(parsed.model.merges.len());
        let mut concat = String::new();
        for (rank_idx, entry) in parsed.model.merges.iter().enumerate() {
            let (left, right) = match entry.as_pair() {
                Some(pair) => pair,
                None => return Ok(None),
            };
            let Some(&left_id) = parsed.model.vocab.get(left) else {
                continue;
            };
            let Some(&right_id) = parsed.model.vocab.get(right) else {
                continue;
            };
            concat.clear();
            concat.push_str(left);
            concat.push_str(right);
            let Some(&merged_id) = parsed.model.vocab.get(concat.as_str()) else {
                continue;
            };
            let rank = u32::try_from(rank_idx)
                .map_err(|_| Error::Artifact("BPE merges exceed u32".into()))?;
            merge_entries.push((left_id, right_id, rank, merged_id));
        }

        let whole_vocab = if parsed.model.ignore_merges.unwrap_or(false) {
            let mut decoded_pieces = Vec::with_capacity(parsed.model.vocab.len());
            for key in parsed.model.vocab.keys() {
                if let Some(raw) = decode_gpt2_bytes(key, &u2b) {
                    decoded_pieces.push(raw);
                }
            }
            Some(PieceSet::build(decoded_pieces)?)
        } else {
            None
        };

        let fast_ascii = CoreBPE::detect_fast_path(pattern);
        Ok(Some(Self {
            byte_ids,
            merges: MergeTable::build(merge_entries),
            whole_vocab,
            added_tokens,
            regex,
            fast_ascii,
            isolated_gaps,
            nfc,
        }))
    }

    /// Count tokens matching `tokenizers::Tokenizer::encode_fast(text, false).len()`.
    pub(crate) fn count(&self, text: &str) -> u64 {
        if text.is_empty() {
            return 0;
        }
        let Some(matcher) = &self.added_tokens else {
            return self.count_segment(text);
        };
        let mut total = 0u64;
        let mut cursor = 0usize;
        for m in matcher.find_iter(text.as_bytes()) {
            if m.start() > cursor {
                total += self.count_segment(&text[cursor..m.start()]);
            }
            total += 1;
            cursor = m.end();
        }
        if cursor < text.len() {
            total += self.count_segment(&text[cursor..]);
        }
        total
    }

    fn count_segment(&self, segment: &str) -> u64 {
        if segment.is_empty() {
            return 0;
        }
        let normalized: Cow<'_, str> = if self.nfc && !segment.is_ascii() {
            Cow::Owned(segment.nfc().collect())
        } else {
            Cow::Borrowed(segment)
        };
        if normalized.is_empty() {
            return 0;
        }
        match self.fast_ascii {
            AsciiFastPath::SplitCase {
                contractions: true,
                digits: DigitMode::UpTo3,
                slash_after_punct: true,
            } => self.count_scanned(&normalized, o200k_ascii_next_safe),
            AsciiFastPath::SplitCase {
                contractions,
                digits,
                slash_after_punct,
            } => self.count_scanned(&normalized, |s, p| {
                split_case_ascii_next_safe(s, p, contractions, digits, slash_after_punct)
            }),
            AsciiFastPath::LeadingContraction {
                digits: DigitMode::UpTo3,
                eof_ws_first: false,
            } => self.count_scanned(&normalized, |s, p| {
                leading_contraction_ascii_next_safe(s, p, DigitMode::UpTo3, false)
            }),
            AsciiFastPath::LeadingContraction {
                digits: DigitMode::Single,
                eof_ws_first: false,
            } => self.count_scanned(&normalized, |s, p| {
                leading_contraction_ascii_next_safe(s, p, DigitMode::Single, false)
            }),
            AsciiFastPath::LeadingContraction {
                digits,
                eof_ws_first,
            } => self.count_scanned(&normalized, |s, p| {
                leading_contraction_ascii_next_safe(s, p, digits, eof_ws_first)
            }),
            AsciiFastPath::None => self.count_regex_fallback(&normalized),
        }
    }

    #[inline(always)]
    fn count_scanned(&self, text: &str, scan: impl Fn(&[u8], usize) -> Option<usize>) -> u64 {
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        let mut total = 0u64;
        while pos < bytes.len() {
            if let Some(end) = scan(bytes, pos) {
                total += self.count_piece(&bytes[pos..end]) as u64;
                pos = end;
            } else {
                match self.regex.find_from_pos(text, pos) {
                    Ok(Some(m)) => {
                        if m.start() > pos && self.isolated_gaps {
                            total += self.count_piece(&bytes[pos..m.start()]) as u64;
                        }
                        if m.end() > m.start() {
                            total += self.count_piece(&bytes[m.start()..m.end()]) as u64;
                            pos = m.end();
                        } else {
                            let next = text.ceil_char_boundary(pos + 1);
                            if self.isolated_gaps {
                                total += self.count_piece(&bytes[pos..next]) as u64;
                            }
                            pos = next;
                        }
                    }
                    _ => {
                        if self.isolated_gaps {
                            total += self.count_piece(&bytes[pos..]) as u64;
                        }
                        break;
                    }
                }
            }
        }
        total
    }

    fn count_regex_fallback(&self, text: &str) -> u64 {
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        let mut total = 0u64;
        for mat in self.regex.find_iter(text) {
            let Ok(m) = mat else {
                break;
            };
            if m.start() > pos && self.isolated_gaps {
                total += self.count_piece(&bytes[pos..m.start()]) as u64;
            }
            if m.end() > m.start() {
                total += self.count_piece(&bytes[m.start()..m.end()]) as u64;
            }
            pos = m.end();
        }
        if pos < bytes.len() && self.isolated_gaps {
            total += self.count_piece(&bytes[pos..]) as u64;
        }
        total
    }

    #[inline(always)]
    fn count_piece(&self, bytes: &[u8]) -> usize {
        let n = bytes.len();
        if n <= 1 {
            return n;
        }
        if let Some(whole) = &self.whole_vocab
            && whole.contains(bytes)
        {
            return 1;
        }
        if n == 2 {
            let a = self.byte_ids[bytes[0] as usize];
            let b = self.byte_ids[bytes[1] as usize];
            return if self.merges.get(a, b).is_some() {
                1
            } else {
                2
            };
        }
        if n <= SMALL_PIECE_MAX_BYTES {
            self.merge_small(bytes)
        } else {
            self.merge_large(bytes)
        }
    }

    /// Exact Hugging Face `Word::merge_all` semantics on stack storage (zero heap allocations).
    #[inline]
    fn merge_small(&self, bytes: &[u8]) -> usize {
        let mut ids = [0u32; SMALL_PIECE_MAX_BYTES];
        let mut len = bytes.len();
        for i in 0..len {
            ids[i] = self.byte_ids[bytes[i] as usize];
        }
        let mut ranks = [u32::MAX; SMALL_PIECE_MAX_BYTES];
        let mut merged_ids = [0u32; SMALL_PIECE_MAX_BYTES];
        for i in 0..len - 1 {
            if let Some((rank, mid)) = self.merges.get(ids[i], ids[i + 1]) {
                ranks[i] = rank;
                merged_ids[i] = mid;
            }
        }
        while len > 1 {
            let mut best_rank = u32::MAX;
            let mut best_idx = 0usize;
            for (i, &r) in ranks[..len - 1].iter().enumerate() {
                if r < best_rank {
                    best_rank = r;
                    best_idx = i;
                }
            }
            if best_rank == u32::MAX {
                break;
            }
            ids[best_idx] = merged_ids[best_idx];
            if best_idx + 2 < len {
                ids.copy_within(best_idx + 2..len, best_idx + 1);
            }
            if best_idx + 2 < len - 1 {
                ranks.copy_within(best_idx + 2..len - 1, best_idx + 1);
                merged_ids.copy_within(best_idx + 2..len - 1, best_idx + 1);
            }
            len -= 1;
            if best_idx > 0 {
                if let Some((rank, mid)) = self.merges.get(ids[best_idx - 1], ids[best_idx]) {
                    ranks[best_idx - 1] = rank;
                    merged_ids[best_idx - 1] = mid;
                } else {
                    ranks[best_idx - 1] = u32::MAX;
                }
            }
            if best_idx + 1 < len {
                if let Some((rank, mid)) = self.merges.get(ids[best_idx], ids[best_idx + 1]) {
                    ranks[best_idx] = rank;
                    merged_ids[best_idx] = mid;
                } else {
                    ranks[best_idx] = u32::MAX;
                }
            }
        }
        len
    }

    /// Heap-based fallback for pieces > 64 bytes, matching `tokenizers::models::bpe::Word::merge_all`.
    fn merge_large(&self, bytes: &[u8]) -> usize {
        const NONE: u32 = u32::MAX;
        struct Sym {
            id: u32,
            prev: u32,
            next: u32,
            alive: bool,
        }
        let n = bytes.len();
        let mut syms = Vec::with_capacity(n);
        for (i, &b) in bytes.iter().enumerate() {
            let idx = i as u32;
            syms.push(Sym {
                id: self.byte_ids[b as usize],
                prev: idx.wrapping_sub(1),
                next: if i + 1 < n { idx + 1 } else { NONE },
                alive: true,
            });
        }
        // Min-heap ordered by (rank, pos).
        let mut heap: BinaryHeap<Reverse<(u32, u32, u32)>> = BinaryHeap::with_capacity(n);
        for i in 0..n - 1 {
            if let Some((rank, mid)) = self.merges.get(syms[i].id, syms[i + 1].id) {
                heap.push(Reverse((rank, i as u32, mid)));
            }
        }
        let mut count = n;
        while let Some(Reverse((_, pos, new_id))) = heap.pop() {
            let p = pos as usize;
            if !syms[p].alive {
                continue;
            }
            let next_pos = syms[p].next;
            if next_pos == NONE {
                continue;
            }
            let np = next_pos as usize;
            if !syms[np].alive {
                continue;
            }
            if self
                .merges
                .get(syms[p].id, syms[np].id)
                .is_none_or(|(_, mid)| mid != new_id)
            {
                continue;
            }
            syms[p].id = new_id;
            syms[np].alive = false;
            let after = syms[np].next;
            syms[p].next = after;
            if after != NONE {
                syms[after as usize].prev = pos;
            }
            count -= 1;
            let prev = syms[p].prev;
            if prev != NONE
                && let Some((rank, mid)) = self.merges.get(syms[prev as usize].id, new_id)
            {
                heap.push(Reverse((rank, prev, mid)));
            }
            if after != NONE
                && let Some((rank, mid)) = self.merges.get(new_id, syms[after as usize].id)
            {
                heap.push(Reverse((rank, pos, mid)));
            }
        }
        count
    }
}

fn gpt2_byte_maps() -> ([char; 256], FxHashMap<char, u8>) {
    let mut b2u = ['\0'; 256];
    let mut u2b = FxHashMap::default();
    let mut extra = 0u32;
    for b in 0u32..256 {
        let ch = if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b)
        {
            char::from_u32(b).unwrap()
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        b2u[b as usize] = ch;
        u2b.insert(ch, b as u8);
    }
    (b2u, u2b)
}

fn decode_gpt2_bytes(s: &str, u2b: &FxHashMap<char, u8>) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len());
    for ch in s.chars() {
        out.push(*u2b.get(&ch)?);
    }
    Some(out)
}

#[derive(Deserialize)]
struct RawTokenizer {
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
    normalizer: Option<RawNormalizer>,
    pre_tokenizer: Option<RawPreTokenizer>,
    model: RawModel,
}

#[derive(Deserialize)]
struct RawAddedToken {
    content: String,
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default)]
    normalized: bool,
}

#[derive(Deserialize)]
struct RawNormalizer {
    #[serde(rename = "type")]
    kind: String,
}

#[derive(Deserialize)]
struct RawPreTokenizer {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    pretokenizers: Vec<RawPreTokenizer>,
    pattern: Option<RawPattern>,
    behavior: Option<String>,
    invert: Option<bool>,
    add_prefix_space: Option<bool>,
    use_regex: Option<bool>,
}

#[derive(Deserialize)]
struct RawPattern {
    #[serde(rename = "Regex")]
    regex: Option<String>,
}

#[derive(Deserialize)]
struct RawModel {
    #[serde(rename = "type")]
    kind: Option<String>,
    dropout: Option<f32>,
    unk_token: Option<String>,
    continuing_subword_prefix: Option<String>,
    end_of_word_suffix: Option<String>,
    fuse_unk: Option<bool>,
    byte_fallback: Option<bool>,
    ignore_merges: Option<bool>,
    vocab: FxHashMap<String, u32>,
    merges: Vec<RawMerge>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawMerge {
    Str(String),
    Pair(String, String),
}

impl RawMerge {
    fn as_pair(&self) -> Option<(&str, &str)> {
        match self {
            Self::Pair(a, b) => Some((a.as_str(), b.as_str())),
            Self::Str(s) => s.split_once(' '),
        }
    }
}

#[cfg(all(test, feature = "hf-tokenizers"))]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires cached HuggingFace tokenizer.json files"]
    fn native_hf_bpe_matches_tokenizers_crate_on_all_qualifying_repos() {
        let cache = std::env::var("LEXCOUNT_TEST_CACHE").unwrap();
        let corpus = [
            "",
            " ",
            "hello world",
            "The quick brown fox jumps over the lazy dog. Café 南山 🧪 fn main() { println!(\"ok\"); }",
            "I'll don't we've they're 1234567890 !@#$%^&*()\r\n\n\n   trailing   ",
            "e\u{301} vs é — NFC normalization check! 👨‍👩‍👧‍👦 🇺🇸 日本語 한국어 العربية",
            "<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n",
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>",
            &"a".repeat(200),
            &"abab".repeat(40),
            &" ".repeat(120),
        ];

        let mut checked = 0usize;
        for (repo, pin) in crate::artifacts() {
            if pin.format.is_some() && pin.format.as_deref() != Some("canary_salm") {
                continue;
            }
            let path = std::path::Path::new(&cache).join(&pin.sha256);
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let extra =
                (pin.format.as_deref() == Some("canary_salm")).then_some("<|audioplaceholder|>");
            let Some(native) = ByteLevelBpe::try_load(&bytes, extra).unwrap() else {
                continue;
            };
            let mut hf = tokenizers::Tokenizer::from_bytes(&bytes).unwrap();
            if let Some(tok) = extra {
                hf.add_special_tokens(&[tokenizers::AddedToken::from(tok, true)]);
            }
            hf.with_padding(None);
            hf.with_truncation(None).unwrap();

            for text in &corpus {
                let expected = hf.encode_fast(*text, false).unwrap().len() as u64;
                let actual = native.count(text);
                assert_eq!(actual, expected, "{repo} mismatch on {text:?}");
            }
            checked += 1;
        }
        assert!(
            checked >= 75,
            "expected at least 75 qualifying HF BPE repos, checked {checked}"
        );
    }
}
