//! High-throughput, compact pure-Rust Byte Pair Encoding (BPE) engine.
//!
//! Replaces `tiktoken-rs` with a single-allocation byte arena, open-addressed rank table,
//! stack-allocated byte-pair merging, and Zstd-compressed bundled OpenAI tables
//! (`o200k_base` and `cl100k_base`, MIT-licensed from OpenAI's tiktoken).
use crate::Error;
use fancy_regex::Regex;
use rustc_hash::FxHashMap;
#[cfg(feature = "bundled-openai")]
use std::sync::LazyLock;

pub(crate) type Rank = u32;

pub(crate) const O200K_BASE_PAT_STR: &str = concat!(
    r#"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"#,
    "|",
    r#"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"#,
    "|",
    r#"\p{N}{1,3}"#,
    "|",
    r#" ?[^\s\p{L}\p{N}]+[\r\n/]*"#,
    "|",
    r#"\s*[\r\n]+"#,
    "|",
    r#"\s+(?!\S)"#,
    "|",
    r#"\s+"#
);

const CL100K_BASE_PAT_STR: &str = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s";
const TEKKEN_V7_PAT_STR: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const TEKKEN_LARGE4_PAT_STR: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const KIMI_PAT_STR: &str = r"[\p{Han}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN_7B_PAT_STR: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN_4_PAT_STR: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const LLAMA3_PAT_STR: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
pub(crate) const DEEPSEEK_STAGE2_PAT_STR: &str = r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##;
/// DeepSeek R1/V3/V4, Tencent Hy4, and ERNIE-5.5 embed literal CR/LF bytes inside their JSON regex.
pub(crate) const DEEPSEEK_STAGE2_LITERAL_PAT_STR: &str = concat!(
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^"##,
    "\r\n",
    r##"\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+["##,
    "\r\n",
    r##"]*|\s*["##,
    "\r\n",
    r##"]+|\s+(?!\S)|\s+"##
);
pub(crate) const GPT2_BYTELEVEL_PAT_STR: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// Fast non-cryptographic 64-bit hash for short BPE byte slices.
#[inline]
fn hash_bytes(bytes: &[u8]) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h = (bytes.len() as u64).wrapping_mul(K);
    let (chunks, rem) = bytes.as_chunks::<8>();
    for &c in chunks {
        let word = u64::from_ne_bytes(c);
        h = (h.rotate_left(5) ^ word).wrapping_mul(K);
    }
    if !rem.is_empty() {
        let mut tail = 0u64;
        for &b in rem {
            tail = (tail << 8) | u64::from(b);
        }
        h = (h.rotate_left(5) ^ tail).wrapping_mul(K);
    }
    h ^ (h >> 33)
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Slot {
    offset: u32,
    rank: u32,
    len: u16,
    tag: u16,
}

impl Slot {
    const EMPTY: Self = Self {
        offset: 0,
        rank: u32::MAX,
        len: 0,
        tag: 0,
    };
}

/// Compact open-addressed table mapping byte slices in a single flat arena to BPE ranks.
struct RankTable {
    arena: Vec<u8>,
    slots: Vec<Slot>,
    mask: usize,
    /// Optional O(1) rank -> token byte length table for contiguous dense vocabularies.
    dense_lengths: Vec<u16>,
    /// Fallback rank -> byte length for sparse custom vocabularies.
    sparse_lengths: FxHashMap<Rank, u16>,
}

impl RankTable {
    fn from_entries<'a>(count: usize, entries: impl Iterator<Item = (&'a [u8], Rank)>) -> Self {
        let cap = (count * 2).max(16).next_power_of_two();
        let mask = cap - 1;
        let mut slots = vec![Slot::EMPTY; cap];
        let mut arena = Vec::with_capacity(count * 7);
        let mut dense_lengths = vec![0u16; count];
        let mut sparse_lengths = FxHashMap::default();
        let mut dense_ok = count > 0;

        for (bytes, rank) in entries {
            let offset = arena.len() as u32;
            let len = bytes.len() as u16;
            arena.extend_from_slice(bytes);
            if dense_ok && (rank as usize) < count {
                dense_lengths[rank as usize] = len;
            } else {
                if dense_ok {
                    dense_ok = false;
                    sparse_lengths.reserve(count);
                    for (r, &l) in dense_lengths.iter().enumerate() {
                        if l != 0 {
                            sparse_lengths.insert(r as Rank, l);
                        }
                    }
                    dense_lengths.clear();
                    dense_lengths.shrink_to_fit();
                }
                sparse_lengths.insert(rank, len);
            }

            let h = hash_bytes(bytes);
            let tag = (h >> 48) as u16;
            let mut idx = (h as usize) & mask;
            loop {
                if slots[idx].rank == u32::MAX {
                    slots[idx] = Slot {
                        offset,
                        rank,
                        len,
                        tag,
                    };
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }

        Self {
            arena,
            slots,
            mask,
            dense_lengths,
            sparse_lengths,
        }
    }

    #[inline]
    fn get(&self, bytes: &[u8]) -> Option<Rank> {
        let h = hash_bytes(bytes);
        let tag = (h >> 48) as u16;
        let len = bytes.len();
        if len > u16::MAX as usize {
            return None;
        }
        let len16 = len as u16;
        let mut idx = (h as usize) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.rank == u32::MAX {
                return None;
            }
            if slot.tag == tag && slot.len == len16 {
                let start = slot.offset as usize;
                if &self.arena[start..start + len] == bytes {
                    return Some(slot.rank);
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn token_len(&self, rank: Rank) -> usize {
        if !self.dense_lengths.is_empty() {
            self.dense_lengths.get(rank as usize).copied().unwrap_or(0) as usize
        } else {
            self.sparse_lengths.get(&rank).copied().unwrap_or(0) as usize
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum DigitMode {
    Single,
    UpTo3,
    RightGroup3,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum AsciiFastPath {
    None,
    /// o200k-style split-case word rules (OpenAI o200k, Inkling H200K, Mistral Tekken, Kimi).
    SplitCase {
        contractions: bool,
        digits: DigitMode,
        slash_after_punct: bool,
    },
    /// cl100k-style leading-contraction word rules (OpenAI cl100k, Qwen, Llama 3/4).
    LeadingContraction {
        digits: DigitMode,
        eof_ws_first: bool,
    },
    /// DeepSeek R1/V3/V4, Tencent Hy4, and ERNIE-5.5 stage-2 pattern.
    DeepSeekStage2,
    /// Standard GPT-2 ByteLevel `use_regex=true` pattern (Cohere Aya/Command-A, Whisper).
    Gpt2ByteLevel,
}

/// Core BPE tokenizer with exact OpenAI `tiktoken` merge semantics.
pub(crate) struct CoreBPE {
    table: RankTable,
    regex: Regex,
    special_regex: Option<regex::Regex>,
    fast_ascii: AsciiFastPath,
}

impl CoreBPE {
    pub(crate) fn detect_fast_path(pattern: &str) -> AsciiFastPath {
        match pattern {
            O200K_BASE_PAT_STR => AsciiFastPath::SplitCase {
                contractions: true,
                digits: DigitMode::UpTo3,
                slash_after_punct: true,
            },
            KIMI_PAT_STR => AsciiFastPath::SplitCase {
                contractions: true,
                digits: DigitMode::UpTo3,
                slash_after_punct: false,
            },
            TEKKEN_V7_PAT_STR => AsciiFastPath::SplitCase {
                contractions: false,
                digits: DigitMode::Single,
                slash_after_punct: true,
            },
            TEKKEN_LARGE4_PAT_STR => AsciiFastPath::SplitCase {
                contractions: false,
                digits: DigitMode::RightGroup3,
                slash_after_punct: true,
            },
            CL100K_BASE_PAT_STR => AsciiFastPath::LeadingContraction {
                digits: DigitMode::UpTo3,
                eof_ws_first: true,
            },
            LLAMA3_PAT_STR => AsciiFastPath::LeadingContraction {
                digits: DigitMode::UpTo3,
                eof_ws_first: false,
            },
            QWEN_7B_PAT_STR | QWEN_4_PAT_STR => AsciiFastPath::LeadingContraction {
                digits: DigitMode::Single,
                eof_ws_first: false,
            },
            DEEPSEEK_STAGE2_PAT_STR | DEEPSEEK_STAGE2_LITERAL_PAT_STR => {
                AsciiFastPath::DeepSeekStage2
            }
            GPT2_BYTELEVEL_PAT_STR => AsciiFastPath::Gpt2ByteLevel,
            _ => AsciiFastPath::None,
        }
    }

    pub(crate) fn new(
        ranks: FxHashMap<Vec<u8>, Rank>,
        specials: FxHashMap<String, Rank>,
        pattern: &str,
    ) -> Result<Self, Error> {
        let regex = Regex::new(pattern).map_err(|e| Error::Artifact(e.to_string()))?;
        let special_regex = build_special_regex(&specials)?;
        let table =
            RankTable::from_entries(ranks.len(), ranks.iter().map(|(k, &v)| (k.as_slice(), v)));
        Ok(Self {
            table,
            regex,
            special_regex,
            fast_ascii: Self::detect_fast_path(pattern),
        })
    }

    #[cfg(feature = "bundled-openai")]
    fn from_zstd_bin(
        compressed: &[u8],
        specials: &[(&str, Rank)],
        pattern: &str,
    ) -> Result<Self, Error> {
        use std::io::Read;
        let mut raw = Vec::new();
        ruzstd::decoding::StreamingDecoder::new(compressed)
            .map_err(|e| Error::Artifact(e.to_string()))?
            .read_to_end(&mut raw)?;
        if raw.len() < 4 {
            return Err(Error::Artifact("truncated bundled BPE table".into()));
        }
        let count = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
        let mut entries: Vec<(&[u8], Rank)> = Vec::with_capacity(count);
        let mut pos = 4usize;
        for rank in 0..count {
            if pos + 2 > raw.len() {
                return Err(Error::Artifact("truncated bundled BPE entry".into()));
            }
            let len = u16::from_le_bytes(raw[pos..pos + 2].try_into().unwrap()) as usize;
            pos += 2;
            if pos + len > raw.len() {
                return Err(Error::Artifact("truncated bundled BPE bytes".into()));
            }
            entries.push((&raw[pos..pos + len], rank as Rank));
            pos += len;
        }
        let regex = Regex::new(pattern).map_err(|e| Error::Artifact(e.to_string()))?;
        let specials_map: FxHashMap<String, Rank> =
            specials.iter().map(|&(k, v)| (k.to_owned(), v)).collect();
        let special_regex = build_special_regex(&specials_map)?;
        let table = RankTable::from_entries(count, entries.into_iter());
        Ok(Self {
            table,
            regex,
            special_regex,
            fast_ascii: Self::detect_fast_path(pattern),
        })
    }

    /// Count ordinary text tokens (ignoring special tokens) with zero heap allocations on hot paths.
    pub(crate) fn count_ordinary(&self, text: &str) -> usize {
        if text.is_empty() {
            return 0;
        }
        // Dispatch once per call; the hottest OpenAI configurations get monomorphized
        // scanners with their pattern flags folded in as compile-time constants.
        match self.fast_ascii {
            AsciiFastPath::SplitCase {
                contractions: true,
                digits: DigitMode::UpTo3,
                slash_after_punct: true,
            } => return self.count_scanned(text, o200k_ascii_next_safe),
            AsciiFastPath::SplitCase {
                contractions,
                digits,
                slash_after_punct,
            } => {
                return self.count_scanned(text, |s, p| {
                    split_case_ascii_next_safe(s, p, contractions, digits, slash_after_punct)
                });
            }
            AsciiFastPath::LeadingContraction {
                digits: DigitMode::UpTo3,
                eof_ws_first: true,
            } => {
                return self.count_scanned(text, |s, p| {
                    leading_contraction_ascii_next_safe(s, p, DigitMode::UpTo3, true)
                });
            }
            AsciiFastPath::LeadingContraction {
                digits,
                eof_ws_first,
            } => {
                return self.count_scanned(text, |s, p| {
                    leading_contraction_ascii_next_safe(s, p, digits, eof_ws_first)
                });
            }
            AsciiFastPath::DeepSeekStage2 => {
                return self.count_scanned(text, deepseek_stage2_ascii_next_safe);
            }
            AsciiFastPath::Gpt2ByteLevel => {
                return self.count_scanned(text, gpt2_bytelevel_ascii_next_safe);
            }
            AsciiFastPath::None => {}
        }
        let mut total = 0usize;
        for mat in self.regex.find_iter(text) {
            let Ok(m) = mat else {
                break;
            };
            let piece = m.as_str().as_bytes();
            if self.table.get(piece).is_some() {
                total += 1;
            } else {
                total += self.merge_count(piece);
            }
        }
        total
    }

    /// Fast-path loop: scan verified ASCII pieces inline and fall back to the regex only
    /// where a piece touches non-ASCII bytes.
    #[inline(always)]
    fn count_scanned(&self, text: &str, scan: impl Fn(&[u8], usize) -> Option<usize>) -> usize {
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        let mut total = 0usize;
        while pos < bytes.len() {
            let end =
                scan(bytes, pos).unwrap_or_else(|| match self.regex.find_from_pos(text, pos) {
                    Ok(Some(m)) if m.start() == pos => m.end(),
                    _ => text.ceil_char_boundary(pos + 1),
                });
            let piece = &bytes[pos..end];
            if self.table.get(piece).is_some() {
                total += 1;
            } else {
                total += self.merge_count(piece);
            }
            pos = end;
        }
        total
    }

    /// Count text tokens while recognizing registered special tokens as single tokens.
    pub(crate) fn count_with_special_tokens(&self, text: &str) -> usize {
        let Some(re) = &self.special_regex else {
            return self.count_ordinary(text);
        };
        let mut total = 0usize;
        let mut last = 0usize;
        for m in re.find_iter(text) {
            if m.start() > last {
                total += self.count_ordinary(&text[last..m.start()]);
            }
            total += 1;
            last = m.end();
        }
        if last < text.len() {
            total += self.count_ordinary(&text[last..]);
        }
        total
    }

    /// Encode ordinary text into BPE token ranks (used by Grok glyph boundary adjustment).
    pub(crate) fn encode_ordinary(&self, text: &str) -> Vec<Rank> {
        if text.is_empty() {
            return Vec::new();
        }
        match self.fast_ascii {
            AsciiFastPath::SplitCase {
                contractions: true,
                digits: DigitMode::UpTo3,
                slash_after_punct: true,
            } => return self.encode_scanned(text, o200k_ascii_next_safe),
            AsciiFastPath::SplitCase {
                contractions,
                digits,
                slash_after_punct,
            } => {
                return self.encode_scanned(text, |s, p| {
                    split_case_ascii_next_safe(s, p, contractions, digits, slash_after_punct)
                });
            }
            AsciiFastPath::LeadingContraction {
                digits: DigitMode::UpTo3,
                eof_ws_first: true,
            } => {
                return self.encode_scanned(text, |s, p| {
                    leading_contraction_ascii_next_safe(s, p, DigitMode::UpTo3, true)
                });
            }
            AsciiFastPath::LeadingContraction {
                digits,
                eof_ws_first,
            } => {
                return self.encode_scanned(text, |s, p| {
                    leading_contraction_ascii_next_safe(s, p, digits, eof_ws_first)
                });
            }
            AsciiFastPath::DeepSeekStage2 => {
                return self.encode_scanned(text, deepseek_stage2_ascii_next_safe);
            }
            AsciiFastPath::Gpt2ByteLevel => {
                return self.encode_scanned(text, gpt2_bytelevel_ascii_next_safe);
            }
            AsciiFastPath::None => {}
        }
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        for mat in self.regex.find_iter(text) {
            let Ok(m) = mat else {
                break;
            };
            let piece = m.as_str().as_bytes();
            if let Some(rank) = self.table.get(piece) {
                out.push(rank);
            } else {
                self.merge_encode(piece, &mut out);
            }
        }
        out
    }

    #[inline(always)]
    fn encode_scanned(
        &self,
        text: &str,
        scan: impl Fn(&[u8], usize) -> Option<usize>,
    ) -> Vec<Rank> {
        let bytes = text.as_bytes();
        let mut out = Vec::with_capacity(bytes.len() / 3 + 4);
        let mut pos = 0usize;
        while pos < bytes.len() {
            let end =
                scan(bytes, pos).unwrap_or_else(|| match self.regex.find_from_pos(text, pos) {
                    Ok(Some(m)) if m.start() == pos => m.end(),
                    _ => text.ceil_char_boundary(pos + 1),
                });
            let piece = &bytes[pos..end];
            if let Some(rank) = self.table.get(piece) {
                out.push(rank);
            } else {
                self.merge_encode(piece, &mut out);
            }
            pos = end;
        }
        out
    }

    /// Byte length of a token by rank (O(1) lookup, zero allocations).
    #[inline]
    pub(crate) fn token_len(&self, rank: Rank) -> usize {
        self.table.token_len(rank)
    }

    /// Return contiguous UTF-8 byte ranges for every ordinary token in `text`.
    /// Note: multi-byte UTF-8 characters split across byte-fallback tokens produce
    /// byte ranges whose endpoints may lie inside a UTF-8 sequence, preserving
    /// `spans.len() == count_ordinary(text)`.
    pub(crate) fn token_spans(&self, text: &str) -> Vec<std::ops::Range<usize>> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        self.for_each_piece(text, |start, end| {
            let piece = &text.as_bytes()[start..end];
            if self.table.get(piece).is_some() {
                out.push(start..end);
            } else {
                self.merge_spans(start, piece, &mut out);
            }
            true
        });
        out
    }

    /// Single-pass prefix hint for `budget` tokens: stops scanning as soon as cumulative
    /// tokens exceed `budget`, returning a valid UTF-8 byte boundary near the exact cut.
    pub(crate) fn budget_prefix_hint(&self, text: &str, budget: u64) -> (usize, Option<u64>) {
        if text.is_empty() || budget == 0 {
            return (0, Some(0));
        }
        let mut tokens = 0u64;
        let mut cut = text.len();
        let mut hit_budget = false;
        self.for_each_piece(text, |start, end| {
            let piece = &text.as_bytes()[start..end];
            let piece_tokens = if self.table.get(piece).is_some() {
                1
            } else {
                self.merge_count(piece)
            } as u64;
            if tokens + piece_tokens <= budget {
                tokens += piece_tokens;
                true
            } else {
                hit_budget = true;
                let need = (budget - tokens) as usize;
                if need == 0 {
                    cut = start;
                } else {
                    let parts = self.merge_parts_vec(piece);
                    let byte_off = parts.get(need).map_or(0, |&(off, _)| off);
                    cut = text.floor_char_boundary(start + byte_off);
                }
                false
            }
        });
        if hit_budget {
            (cut, None)
        } else {
            (text.len(), Some(tokens))
        }
    }

    fn for_each_piece(&self, text: &str, mut f: impl FnMut(usize, usize) -> bool) {
        match self.fast_ascii {
            AsciiFastPath::SplitCase {
                contractions: true,
                digits: DigitMode::UpTo3,
                slash_after_punct: true,
            } => self.for_each_scanned(text, o200k_ascii_next_safe, f),
            AsciiFastPath::SplitCase {
                contractions,
                digits,
                slash_after_punct,
            } => self.for_each_scanned(
                text,
                |s, p| split_case_ascii_next_safe(s, p, contractions, digits, slash_after_punct),
                f,
            ),
            AsciiFastPath::LeadingContraction {
                digits: DigitMode::UpTo3,
                eof_ws_first: true,
            } => self.for_each_scanned(
                text,
                |s, p| leading_contraction_ascii_next_safe(s, p, DigitMode::UpTo3, true),
                f,
            ),
            AsciiFastPath::LeadingContraction {
                digits,
                eof_ws_first,
            } => self.for_each_scanned(
                text,
                |s, p| leading_contraction_ascii_next_safe(s, p, digits, eof_ws_first),
                f,
            ),
            AsciiFastPath::DeepSeekStage2 => {
                self.for_each_scanned(text, deepseek_stage2_ascii_next_safe, f)
            }
            AsciiFastPath::Gpt2ByteLevel => {
                self.for_each_scanned(text, gpt2_bytelevel_ascii_next_safe, f)
            }
            AsciiFastPath::None => {
                for mat in self.regex.find_iter(text) {
                    let Ok(m) = mat else {
                        break;
                    };
                    if !f(m.start(), m.end()) {
                        break;
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn for_each_scanned(
        &self,
        text: &str,
        scan: impl Fn(&[u8], usize) -> Option<usize>,
        mut f: impl FnMut(usize, usize) -> bool,
    ) {
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        while pos < bytes.len() {
            let end =
                scan(bytes, pos).unwrap_or_else(|| match self.regex.find_from_pos(text, pos) {
                    Ok(Some(m)) if m.start() == pos => m.end(),
                    _ => text.ceil_char_boundary(pos + 1),
                });
            if !f(pos, end) {
                break;
            }
            pos = end;
        }
    }

    fn merge_spans(&self, base: usize, piece: &[u8], out: &mut Vec<std::ops::Range<usize>>) {
        if piece.is_empty() {
            return;
        }
        if piece.len() == 1 {
            out.push(base..base + 1);
            return;
        }
        let parts = self.merge_parts_vec(piece);
        for w in parts.windows(2) {
            out.push(base + w[0].0..base + w[1].0);
        }
    }

    #[inline]
    fn merge_count(&self, piece: &[u8]) -> usize {
        if piece.len() <= 1 {
            return piece.len();
        }
        // Stack-allocated fast path handles >99.9% of BPE pieces without heap allocation.
        if piece.len() < 63 {
            let mut parts = [(0usize, Rank::MAX); 64];
            let mut len = piece.len() + 1;
            let mut min_rank = (Rank::MAX, usize::MAX);
            for i in 0..piece.len() - 1 {
                let rank = self.table.get(&piece[i..i + 2]).unwrap_or(Rank::MAX);
                if rank < min_rank.0 {
                    min_rank = (rank, i);
                }
                parts[i] = (i, rank);
            }
            parts[piece.len() - 1] = (piece.len() - 1, Rank::MAX);
            parts[piece.len()] = (piece.len(), Rank::MAX);

            while min_rank.0 != Rank::MAX {
                let i = min_rank.1;
                if i > 0 {
                    parts[i - 1].1 = if i + 2 < len {
                        self.table
                            .get(&piece[parts[i - 1].0..parts[i + 2].0])
                            .unwrap_or(Rank::MAX)
                    } else {
                        Rank::MAX
                    };
                }
                parts[i].1 = if i + 3 < len {
                    self.table
                        .get(&piece[parts[i].0..parts[i + 3].0])
                        .unwrap_or(Rank::MAX)
                } else {
                    Rank::MAX
                };
                // Remove parts[i + 1] in-place.
                parts.copy_within(i + 2..len, i + 1);
                len -= 1;

                min_rank = (Rank::MAX, usize::MAX);
                for (j, &(_, r)) in parts[..len - 1].iter().enumerate() {
                    if r < min_rank.0 {
                        min_rank = (r, j);
                    }
                }
            }
            return len - 1;
        }
        self.merge_parts_vec(piece).len() - 1
    }

    fn merge_encode(&self, piece: &[u8], out: &mut Vec<Rank>) {
        if piece.is_empty() {
            return;
        }
        if piece.len() == 1 {
            if let Some(r) = self.table.get(piece) {
                out.push(r);
            }
            return;
        }
        let parts = self.merge_parts_vec(piece);
        for w in parts.windows(2) {
            if let Some(r) = self.table.get(&piece[w[0].0..w[1].0]) {
                out.push(r);
            }
        }
    }

    fn merge_parts_vec(&self, piece: &[u8]) -> Vec<(usize, Rank)> {
        let mut parts: Vec<(usize, Rank)> = Vec::with_capacity(piece.len() + 1);
        let mut min_rank = (Rank::MAX, usize::MAX);
        for i in 0..piece.len() - 1 {
            let rank = self.table.get(&piece[i..i + 2]).unwrap_or(Rank::MAX);
            if rank < min_rank.0 {
                min_rank = (rank, i);
            }
            parts.push((i, rank));
        }
        parts.push((piece.len() - 1, Rank::MAX));
        parts.push((piece.len(), Rank::MAX));

        while min_rank.0 != Rank::MAX {
            let i = min_rank.1;
            if i > 0 {
                parts[i - 1].1 = if i + 2 < parts.len() {
                    self.table
                        .get(&piece[parts[i - 1].0..parts[i + 2].0])
                        .unwrap_or(Rank::MAX)
                } else {
                    Rank::MAX
                };
            }
            parts[i].1 = if i + 3 < parts.len() {
                self.table
                    .get(&piece[parts[i].0..parts[i + 3].0])
                    .unwrap_or(Rank::MAX)
            } else {
                Rank::MAX
            };
            parts.remove(i + 1);

            min_rank = (Rank::MAX, usize::MAX);
            for (j, &(_, r)) in parts[..parts.len() - 1].iter().enumerate() {
                if r < min_rank.0 {
                    min_rank = (r, j);
                }
            }
        }
        parts
    }
}

fn build_special_regex(specials: &FxHashMap<String, Rank>) -> Result<Option<regex::Regex>, Error> {
    if specials.is_empty() {
        return Ok(None);
    }
    let mut keys: Vec<&str> = specials.keys().map(String::as_str).collect();
    // Longer markers first so overlapping prefixes match greedily.
    keys.sort_unstable_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    let pat = keys
        .into_iter()
        .map(regex::escape)
        .collect::<Vec<_>>()
        .join("|");
    regex::Regex::new(&pat)
        .map(Some)
        .map_err(|e| Error::Artifact(e.to_string()))
}

#[cfg(feature = "bundled-openai")]
pub(crate) fn o200k_base_singleton() -> Result<&'static CoreBPE, Error> {
    static O200K: LazyLock<CoreBPE> = LazyLock::new(|| {
        CoreBPE::from_zstd_bin(
            include_bytes!("bpe_data/o200k_base.bin.zst"),
            &[("<|endoftext|>", 199_999), ("<|endofprompt|>", 200_018)],
            O200K_BASE_PAT_STR,
        )
        .expect("valid bundled o200k_base")
    });
    Ok(&O200K)
}

#[cfg(not(feature = "bundled-openai"))]
pub(crate) fn o200k_base_singleton() -> Result<&'static CoreBPE, Error> {
    Err(Error::Unsupported(
        "bundled o200k_base is disabled; enable the `bundled-openai` feature or load via Counter::from_tokenizer_bytes".into(),
    ))
}

#[cfg(feature = "bundled-openai")]
pub(crate) fn cl100k_base_singleton() -> Result<&'static CoreBPE, Error> {
    static CL100K: LazyLock<CoreBPE> = LazyLock::new(|| {
        CoreBPE::from_zstd_bin(
            include_bytes!("bpe_data/cl100k_base.bin.zst"),
            &[
                ("<|endoftext|>", 100_257),
                ("<|fim_prefix|>", 100_258),
                ("<|fim_middle|>", 100_259),
                ("<|fim_suffix|>", 100_260),
                ("<|endofprompt|>", 100_276),
            ],
            CL100K_BASE_PAT_STR,
        )
        .expect("valid bundled cl100k_base")
    });
    Ok(&CL100K)
}

#[cfg(not(feature = "bundled-openai"))]
pub(crate) fn cl100k_base_singleton() -> Result<&'static CoreBPE, Error> {
    Err(Error::Unsupported(
        "bundled cl100k_base is disabled; enable the `bundled-openai` feature or load via Counter::from_tokenizer_bytes".into(),
    ))
}

#[inline]
fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

#[inline]
fn match_contraction(s: &[u8], i: usize) -> usize {
    if i + 1 >= s.len() || s[i] != b'\'' {
        return i;
    }
    let c1 = s[i + 1].to_ascii_lowercase();
    if matches!(c1, b's' | b't' | b'm' | b'd') {
        return i + 2;
    }
    if i + 2 < s.len() {
        let c2 = s[i + 2].to_ascii_lowercase();
        if matches!((c1, c2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return i + 3;
        }
    }
    i
}

/// Scan a digit run according to `DigitMode`, returning `None` if a non-ASCII byte touches the boundary.
#[inline]
fn scan_digits_safe(s: &[u8], pos: usize, mode: DigitMode) -> Option<usize> {
    let n = s.len();
    match mode {
        DigitMode::Single => {
            let end = pos + 1;
            (end == n || s[end] < 0x80).then_some(end)
        }
        DigitMode::UpTo3 => {
            let mut i = pos + 1;
            let limit = (pos + 3).min(n);
            while i < limit && s[i].is_ascii_digit() {
                i += 1;
            }
            (i == n || s[i] < 0x80).then_some(i)
        }
        DigitMode::RightGroup3 => {
            let mut run_end = pos + 1;
            while run_end < n && s[run_end].is_ascii_digit() {
                run_end += 1;
            }
            if run_end < n && s[run_end] >= 0x80 {
                return None;
            }
            let rem = (run_end - pos) % 3;
            Some(pos + if rem == 0 { 3 } else { rem })
        }
    }
}

/// Dispatch our verified zero-backtracking ASCII scanner across OpenAI, Mistral, Kimi, Qwen, and
/// Inkling patterns (test-only; `count_ordinary` dispatches once per call instead).
#[cfg(test)]
#[inline]
fn scan_ascii_piece(mode: AsciiFastPath, s: &[u8], pos: usize) -> Option<usize> {
    match mode {
        AsciiFastPath::SplitCase {
            contractions,
            digits,
            slash_after_punct,
        } => split_case_ascii_next_safe(s, pos, contractions, digits, slash_after_punct),
        AsciiFastPath::LeadingContraction {
            digits,
            eof_ws_first,
        } => leading_contraction_ascii_next_safe(s, pos, digits, eof_ws_first),
        AsciiFastPath::DeepSeekStage2 => deepseek_stage2_ascii_next_safe(s, pos),
        AsciiFastPath::Gpt2ByteLevel => gpt2_bytelevel_ascii_next_safe(s, pos),
        AsciiFastPath::None => None,
    }
}

/// Public crate helper so `inkling::Encoder` shares the exact same verified o200k ASCII scanner.
#[inline]
pub(crate) fn o200k_ascii_next_safe(s: &[u8], pos: usize) -> Option<usize> {
    split_case_ascii_next_safe(s, pos, true, DigitMode::UpTo3, true)
}

#[inline(always)]
pub(crate) fn split_case_ascii_next_safe(
    s: &[u8],
    pos: usize,
    contractions: bool,
    digits: DigitMode,
    slash_after_punct: bool,
) -> Option<usize> {
    let n = s.len();
    let b0 = s[pos];
    if b0 >= 0x80 {
        return None;
    }

    let has_prefix = b0 != b'\r' && b0 != b'\n' && !b0.is_ascii_alphanumeric();
    let alpha_start = pos + usize::from(has_prefix);
    if alpha_start < n {
        if s[alpha_start] >= 0x80 {
            return None;
        }
        let mut i = alpha_start;
        while i < n && s[i].is_ascii_uppercase() {
            i += 1;
        }
        let lower_start = i;
        while i < n && s[i].is_ascii_lowercase() {
            i += 1;
        }
        if i > lower_start {
            if i < n && s[i] >= 0x80 {
                return None;
            }
            let end = if contractions {
                match_contraction(s, i)
            } else {
                i
            };
            return (end == n || s[end] < 0x80).then_some(end);
        }
        if lower_start > alpha_start {
            if lower_start < n && s[lower_start] >= 0x80 {
                return None;
            }
            let end = if contractions {
                match_contraction(s, lower_start)
            } else {
                lower_start
            };
            return (end == n || s[end] < 0x80).then_some(end);
        }
    }

    if b0.is_ascii_digit() {
        return scan_digits_safe(s, pos, digits);
    }

    let punct_start = pos + usize::from(b0 == b' ');
    if punct_start < n {
        let bp = s[punct_start];
        if bp >= 0x80 {
            return None;
        }
        if !is_ascii_ws(bp) && !bp.is_ascii_alphanumeric() {
            let mut i = punct_start + 1;
            while i < n && s[i] < 0x80 && !is_ascii_ws(s[i]) && !s[i].is_ascii_alphanumeric() {
                i += 1;
            }
            if i < n && s[i] >= 0x80 {
                return None;
            }
            while i < n && (matches!(s[i], b'\r' | b'\n') || (slash_after_punct && s[i] == b'/')) {
                i += 1;
            }
            return (i == n || s[i] < 0x80).then_some(i);
        }
    }

    scan_ws_safe(s, pos, false)
}

#[inline(always)]
pub(crate) fn leading_contraction_ascii_next_safe(
    s: &[u8],
    pos: usize,
    digits: DigitMode,
    eof_ws_first: bool,
) -> Option<usize> {
    let n = s.len();
    let b0 = s[pos];
    if b0 >= 0x80 {
        return None;
    }

    let c_end = match_contraction(s, pos);
    if c_end > pos {
        return (c_end == n || s[c_end] < 0x80).then_some(c_end);
    }

    let has_prefix = b0 != b'\r' && b0 != b'\n' && !b0.is_ascii_alphanumeric();
    let alpha_start = pos + usize::from(has_prefix);
    if alpha_start < n {
        if s[alpha_start] >= 0x80 {
            return None;
        }
        if s[alpha_start].is_ascii_alphabetic() {
            let mut i = alpha_start + 1;
            while i < n && s[i].is_ascii_alphabetic() {
                i += 1;
            }
            return (i == n || s[i] < 0x80).then_some(i);
        }
    }

    if b0.is_ascii_digit() {
        return scan_digits_safe(s, pos, digits);
    }

    let punct_start = pos + usize::from(b0 == b' ');
    if punct_start < n {
        let bp = s[punct_start];
        if bp >= 0x80 {
            return None;
        }
        if !is_ascii_ws(bp) && !bp.is_ascii_alphanumeric() {
            let mut i = punct_start + 1;
            while i < n && s[i] < 0x80 && !is_ascii_ws(s[i]) && !s[i].is_ascii_alphanumeric() {
                i += 1;
            }
            if i < n && s[i] >= 0x80 {
                return None;
            }
            while i < n && matches!(s[i], b'\r' | b'\n') {
                i += 1;
            }
            return (i == n || s[i] < 0x80).then_some(i);
        }
    }

    scan_ws_safe(s, pos, eof_ws_first)
}

#[inline(always)]
pub(crate) fn deepseek_stage2_ascii_next_safe(s: &[u8], pos: usize) -> Option<usize> {
    let n = s.len();
    let b0 = s[pos];
    if b0 >= 0x80 {
        return None;
    }

    // Branch 1: `[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+`
    if b0.is_ascii_punctuation() && pos + 1 < n && s[pos + 1].is_ascii_alphabetic() {
        let mut i = pos + 2;
        while i < n && s[i].is_ascii_alphabetic() {
            i += 1;
        }
        return (i == n || s[i] < 0x80).then_some(i);
    }

    // Branch 2: `[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+`
    let has_prefix =
        b0 != b'\r' && b0 != b'\n' && !b0.is_ascii_alphabetic() && !b0.is_ascii_punctuation();
    let alpha_start = pos + usize::from(has_prefix);
    if alpha_start < n {
        if s[alpha_start] >= 0x80 {
            return None;
        }
        if s[alpha_start].is_ascii_alphabetic() {
            let mut i = alpha_start + 1;
            while i < n && s[i].is_ascii_alphabetic() {
                i += 1;
            }
            return (i == n || s[i] < 0x80).then_some(i);
        }
    }

    // Branch 3: ` ?[\p{P}\p{S}]+[\r\n]*`
    let punct_start = pos + usize::from(b0 == b' ');
    if punct_start < n {
        let bp = s[punct_start];
        if bp >= 0x80 {
            return None;
        }
        if bp.is_ascii_punctuation() {
            let mut i = punct_start + 1;
            while i < n && s[i].is_ascii_punctuation() {
                i += 1;
            }
            if i < n && s[i] >= 0x80 {
                return None;
            }
            while i < n && matches!(s[i], b'\r' | b'\n') {
                i += 1;
            }
            return (i == n || s[i] < 0x80).then_some(i);
        }
    }

    // Branch 4: `\s*[\r\n]+|\s+(?!\S)|\s+`
    if is_ascii_ws(b0) {
        return scan_ws_safe(s, pos, false);
    }

    // Unmatched ASCII byte (e.g. lone digit or C0 control): fall back to regex for exact gap behavior.
    None
}

#[inline(always)]
pub(crate) fn gpt2_bytelevel_ascii_next_safe(s: &[u8], pos: usize) -> Option<usize> {
    let n = s.len();
    let b0 = s[pos];
    if b0 >= 0x80 {
        return None;
    }

    // Branch 1: case-sensitive `'s|'t|'re|'ve|'m|'ll|'d`
    if b0 == b'\'' && pos + 1 < n {
        let b1 = s[pos + 1];
        if matches!(b1, b's' | b't' | b'm' | b'd') {
            return (pos + 2 == n || s[pos + 2] < 0x80).then_some(pos + 2);
        }
        if pos + 2 < n && matches!((b1, s[pos + 2]), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return (pos + 3 == n || s[pos + 3] < 0x80).then_some(pos + 3);
        }
    }

    // Branches 2-4: ` ?\p{L}+ | ?\p{N}+ | ?[^\s\p{L}\p{N}]+`
    let body_start = pos + usize::from(b0 == b' ');
    if body_start < n {
        let bb = s[body_start];
        if bb >= 0x80 {
            return None;
        }
        if bb.is_ascii_alphabetic() {
            let mut i = body_start + 1;
            while i < n && s[i].is_ascii_alphabetic() {
                i += 1;
            }
            return (i == n || s[i] < 0x80).then_some(i);
        }
        if bb.is_ascii_digit() {
            let mut i = body_start + 1;
            while i < n && s[i].is_ascii_digit() {
                i += 1;
            }
            return (i == n || s[i] < 0x80).then_some(i);
        }
        if !is_ascii_ws(bb) {
            let mut i = body_start + 1;
            while i < n && s[i] < 0x80 && !is_ascii_ws(s[i]) && !s[i].is_ascii_alphanumeric() {
                i += 1;
            }
            return (i == n || s[i] < 0x80).then_some(i);
        }
    }

    // Branch 5-6: `\s+(?!\S)|\s+`
    let mut ws_end = pos;
    while ws_end < n && is_ascii_ws(s[ws_end]) {
        ws_end += 1;
    }
    if ws_end < n && s[ws_end] >= 0x80 {
        return None;
    }
    if ws_end == n {
        return Some(ws_end);
    }
    if ws_end - pos >= 2 {
        return Some(ws_end - 1);
    }
    Some(ws_end.max(pos + 1))
}

#[inline]
fn scan_ws_safe(s: &[u8], pos: usize, eof_ws_first: bool) -> Option<usize> {
    let n = s.len();
    let mut ws_end = pos;
    let mut last_nl = None;
    while ws_end < n && is_ascii_ws(s[ws_end]) {
        if matches!(s[ws_end], b'\r' | b'\n') {
            last_nl = Some(ws_end + 1);
        }
        ws_end += 1;
    }
    if ws_end < n && s[ws_end] >= 0x80 {
        return None;
    }
    if eof_ws_first && ws_end == n {
        return Some(ws_end);
    }
    if let Some(end) = last_nl {
        return Some(end);
    }
    if ws_end == n {
        return Some(ws_end);
    }
    if ws_end - pos >= 2 {
        return Some(ws_end - 1);
    }
    Some(ws_end.max(pos + 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_ascii_scanners_match_fancy_regex_exhaustively() {
        let patterns: &[(&str, &str)] = &[
            ("o200k", O200K_BASE_PAT_STR),
            ("cl100k", CL100K_BASE_PAT_STR),
            ("llama3", LLAMA3_PAT_STR),
            ("tekken_v7", TEKKEN_V7_PAT_STR),
            ("tekken_large4", TEKKEN_LARGE4_PAT_STR),
            ("kimi", KIMI_PAT_STR),
            ("qwen_7b", QWEN_7B_PAT_STR),
            ("qwen_4", QWEN_4_PAT_STR),
            ("deepseek_stage2", DEEPSEEK_STAGE2_PAT_STR),
            ("deepseek_stage2_literal", DEEPSEEK_STAGE2_LITERAL_PAT_STR),
            ("gpt2_bytelevel", GPT2_BYTELEVEL_PAT_STR),
        ];
        let compiled: Vec<(&str, Regex, AsciiFastPath)> = patterns
            .iter()
            .map(|&(name, pat)| {
                let fp = CoreBPE::detect_fast_path(pat);
                assert!(fp != AsciiFastPath::None, "missing fast path for {name}");
                (name, Regex::new(pat).unwrap(), fp)
            })
            .collect();

        let check = |s: &str| {
            for (name, re, fp) in &compiled {
                let expected: Vec<&str> = re.find_iter(s).map(|m| m.unwrap().as_str()).collect();
                let mut actual = Vec::new();
                let mut pos = 0;
                while pos < s.len() {
                    if let Some(end) = scan_ascii_piece(*fp, s.as_bytes(), pos) {
                        actual.push(&s[pos..end]);
                        pos = end;
                    } else if let Some(m) = re.find_from_pos(s, pos).unwrap() {
                        actual.push(&s[m.start()..m.end()]);
                        pos = m.end();
                    } else {
                        break;
                    }
                }
                assert_eq!(actual, expected, "{name} mismatch on {s:?}");
            }
        };

        // Targeted tricky cases: contractions, casing, whitespace, newlines, slashes, punctuation, C0 controls.
        for case in [
            "",
            "hello world",
            " aBc",
            " ABc",
            " ABC",
            " A's",
            " a's",
            "'s",
            "''s",
            "I'LL don't we'RE they'VE",
            "   hello   world   ",
            " \n \r\n x",
            "  !\n///",
            "\t! 12345 67",
            "\x0b\x0c\t\r\n   test",
            "fn main() { println!(\"ok\"); }\n",
        ] {
            check(case);
        }

        // All 128 ASCII single bytes and 2-byte pairs of tricky classes.
        let sample_bytes: &[u8] = b" \t\n\r\x0b\x0c'!./09AaZz\x00\x7f";
        for &a in sample_bytes {
            for &b in sample_bytes {
                for &c in sample_bytes {
                    let triple = [a, b, c];
                    check(std::str::from_utf8(&triple).unwrap());
                }
            }
        }

        // 2,000 randomized ASCII strings.
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        for _ in 0..2_000 {
            let len = (next() as usize) % 64;
            let bytes: Vec<u8> = (0..len).map(|_| (next() & 0x7f) as u8).collect();
            check(std::str::from_utf8(&bytes).unwrap());
        }

        // 2,000 randomized mixed-Unicode strings (combining marks, NBSP, CJK, Arabic digits, emoji, contractions, whitespace).
        let mixed_pieces = [
            "hello",
            " ",
            "  ",
            "\t",
            "\n",
            "\r\n",
            "'s",
            "'RE",
            "!",
            "/",
            "123",
            "a",
            "A",
            "Café",
            "e\u{0301}",
            "\u{00a0}",
            "\u{3000}",
            "東京",
            "فارسی",
            "١٢",
            "🧪",
            "👨‍👩‍👧‍👦",
            "—",
        ];
        for _ in 0..2_000 {
            let count = 1 + ((next() as usize) % 16);
            let mut s = String::new();
            for _ in 0..count {
                s.push_str(mixed_pieces[(next() as usize) % mixed_pieces.len()]);
            }
            check(&s);
        }
    }
}
