//! Pure-Rust WordPiece counter for Hugging Face `tokenizer.json` (BERT / BGE / E5 / MiniLM / MPNet).
use crate::Error;
use crate::backends::bpe::MergeCache;
use crate::backends::hf_bpe::{
    AddedFlags, AddedMatcher, PieceSet, PieceSetBuilder, RawAddedToken, deserialize_hf_json,
    deserialize_vocab_map, normalize_nfc,
};
use aho_corasick::AhoCorasick;
use rustc_hash::FxHashMap;
use serde::Deserialize;
use std::borrow::Cow;
use unicode_categories::UnicodeCategories;
use unicode_general_category::{GeneralCategory, get_general_category};
use unicode_normalization_alignments::UnicodeNormalization;

const MAX_WORDPIECE_TOKEN_BYTES: usize = 1024;
const MAX_WORDPIECE_WORD_CHARS: usize = 1024;

/// Single-lookup ASCII classification tables for `count_ascii_streaming`, indexed by
/// `((clean_text as usize) << 1) | (lowercase as usize)`:
/// `0 = lower/digit word byte`, `1 = uppercase word byte (needs fold when lowercase)`,
/// `2 = whitespace`, `3 = punctuation`, `4 = ignored control byte`.
const ASCII_CLASS_TABLES: [[u8; 128]; 4] = [
    build_ascii_class_table(false, false),
    build_ascii_class_table(false, true),
    build_ascii_class_table(true, false),
    build_ascii_class_table(true, true),
];

const fn build_ascii_class_table(clean_text: bool, lowercase: bool) -> [u8; 128] {
    let mut tbl = [0u8; 128];
    let mut b = 0u8;
    while b < 128 {
        tbl[b as usize] =
            if clean_text && b.is_ascii_control() && !matches!(b, b'\t' | b'\n' | b'\r') {
                4
            } else if b.is_ascii_punctuation() {
                3
            } else if b.is_ascii_whitespace() || b == 0x0b {
                2
            } else if lowercase && b.is_ascii_uppercase() {
                1
            } else {
                0
            };
        b += 1;
    }
    tbl
}

/// A two-byte prefix gives exact one- and two-byte hits and bounds on
/// longer matches. Verify every longer candidate against the byte arena.
struct PieceIndex {
    first: Box<[PrefixRow]>,
    longer: Option<PieceSet>,
}

#[derive(Default)]
struct PrefixRow {
    single: bool,
    // Only allocate second-byte tables for occupied first bytes (256 max).
    // Bit 0 marks a complete pair, remaining bits hold the longest piece.
    pairs: Option<Box<[u16; 256]>>,
}

impl PieceIndex {
    fn new(entries: Vec<&[u8]>) -> Result<Self, Error> {
        let mut first: Box<[PrefixRow]> = (0..256).map(|_| PrefixRow::default()).collect();
        let mut longer = 0;
        let mut capacity = 0;
        for &bytes in &entries {
            match *bytes {
                [] => (),
                [a] => first[a as usize].single = true,
                [a, b, ..] => {
                    let row = first[a as usize]
                        .pairs
                        .get_or_insert_with(|| Box::new([0; 256]));
                    let entry = &mut row[b as usize];
                    if bytes.len() == 2 {
                        *entry |= 1;
                    } else {
                        *entry = (*entry).max(((bytes.len() as u16) << 1) | (*entry & 1));
                        longer += 1;
                        capacity += bytes.len();
                    }
                }
            }
        }
        let longer = if longer == 0 {
            None
        } else {
            let mut pieces = PieceSetBuilder::with_capacity(longer, capacity)?;
            for bytes in entries.into_iter().filter(|bytes| bytes.len() > 2) {
                pieces.insert(bytes)?;
            }
            Some(pieces.finish())
        };
        Ok(Self { first, longer })
    }

    #[inline(always)]
    fn longest(&self, bytes: &[u8]) -> usize {
        let row = &self.first[bytes[0] as usize];
        let pair = match (&row.pairs, bytes.get(1)) {
            (Some(pairs), Some(&b)) => pairs[b as usize],
            _ => 0,
        };
        if let Some(longer) = &self.longer {
            let upper = (pair >> 1) as usize;
            debug_assert!(upper <= longer.max_len());
            for len in (3..=upper.min(bytes.len())).rev() {
                if longer.contains(&bytes[..len]) {
                    return len;
                }
            }
        }
        if pair & 1 != 0 {
            2
        } else {
            row.single as usize
        }
    }
}

pub(crate) struct WordPiece {
    initial: PieceIndex,
    continuation: Option<PieceIndex>,
    max_input_chars_per_word: usize,
    nfc: bool,
    clean_text: bool,
    handle_chinese_chars: bool,
    strip_accents: bool,
    lowercase: bool,
    added_raw: Option<AddedMatcher>,
    added_normalized: Option<AddedMatcher>,
    /// Fast conservative anchor matcher for `added_normalized`: each normalized added token
    /// contributes its longest non-whitespace ASCII run (case-insensitive when `lowercase`),
    /// proving zero normalized added-token matches without allocating `self.normalize(text)`.
    added_norm_fast_guard: Option<AhoCorasick>,
    added_no_ws: bool,
    added_blocking_raw: Option<AddedMatcher>,
    added_blocking_norm_any: bool,
    blocking_max_len: usize,
    added_after_start: u128,
    added_before_end: u128,
    added_ascii_only: bool,
}

impl WordPiece {
    pub(crate) fn try_load(bytes: &[u8]) -> Result<Option<Self>, Error> {
        let (parsed, vocab_entries): (RawTokenizerMeta, Vec<(Cow<'_, str>, u32)>) = if let Some(sec) =
            crate::backends::hf_json::extract_hf_model_sections(bytes)
            && let Ok(meta) = serde_json::from_slice::<RawTokenizerMeta>(&sec.meta_json)
            && let Some(vocab) = crate::backends::hf_json::parse_fast_vocab(sec.vocab_raw)
        {
            (meta, vocab.into_vec())
        } else {
            let raw: RawTokenizer = match deserialize_hf_json(bytes) {
                Ok(p) => p,
                Err(_) => {
                    serde_json::from_slice::<serde::de::IgnoredAny>(bytes)
                        .map_err(|e| Error::Artifact(e.to_string()))?;
                    return Ok(None);
                }
            };
            (
                RawTokenizerMeta {
                    added_tokens: raw.added_tokens,
                    normalizer: raw.normalizer,
                    pre_tokenizer: raw.pre_tokenizer,
                    model: RawModelMeta {
                        kind: raw.model.kind,
                        continuing_subword_prefix: raw.model.continuing_subword_prefix,
                        max_input_chars_per_word: raw.model.max_input_chars_per_word,
                    },
                },
                raw.model.vocab.into_iter().collect(),
            )
        };
        if parsed.model.kind.as_deref() != Some("WordPiece") {
            return Ok(None);
        }
        let max_input_chars_per_word = parsed.model.max_input_chars_per_word.unwrap_or(100);
        if max_input_chars_per_word > MAX_WORDPIECE_WORD_CHARS {
            return Err(Error::Artifact(format!(
                "WordPiece max_input_chars_per_word ({max_input_chars_per_word}) exceeds limit ({MAX_WORDPIECE_WORD_CHARS})"
            )));
        }
        if vocab_entries
            .iter()
            .any(|(k, _)| k.len() > MAX_WORDPIECE_TOKEN_BYTES)
        {
            return Err(Error::Artifact(format!(
                "WordPiece vocab piece exceeds {MAX_WORDPIECE_TOKEN_BYTES}-byte safety limit"
            )));
        }
        let Some(ref norm) = parsed.normalizer else {
            return Ok(None);
        };
        // Some Korean encoders use BERT punctuation splitting after NFC
        // alone. Never clean controls, space CJK, or fold case for these.
        let nfc = norm.kind == "NFC";
        if !nfc && norm.kind != "BertNormalizer" {
            return Ok(None);
        }
        let Some(ref pt) = parsed.pre_tokenizer else {
            return Ok(None);
        };
        if pt.kind != "BertPreTokenizer"
            && !(pt.kind == "Sequence"
                && matches!(pt.pretokenizers.as_slice(), [only] if only.kind == "BertPreTokenizer"))
        {
            return Ok(None);
        }

        let clean_text = !nfc && norm.clean_text.unwrap_or(true);
        let handle_chinese_chars = !nfc && norm.handle_chinese_chars.unwrap_or(true);
        let lowercase = !nfc && norm.lowercase.unwrap_or(true);
        let strip_accents = !nfc && norm.strip_accents.unwrap_or(lowercase);

        let mut raw_entries = Vec::new();
        let mut norm_owned: Vec<(String, AddedFlags)> = Vec::new();
        for at in &parsed.added_tokens {
            if at.content.is_empty() {
                return Ok(None);
            }
            let fl = AddedFlags {
                single_word: at.single_word,
                lstrip: at.lstrip,
                rstrip: at.rstrip,
            };
            if at.is_normalized() {
                let normed = if nfc {
                    normalize_nfc(&at.content).into_owned()
                } else {
                    bert_normalize_text(
                        &at.content,
                        clean_text,
                        handle_chinese_chars,
                        strip_accents,
                        lowercase,
                    )
                };
                if normed.is_empty() {
                    return Ok(None);
                }
                norm_owned.push((normed, fl));
            } else {
                raw_entries.push((at.content.as_str(), fl));
            }
        }
        let norm_entries: Vec<(&str, AddedFlags)> =
            norm_owned.iter().map(|(s, fl)| (s.as_str(), *fl)).collect();
        let added_raw = AddedMatcher::build(&raw_entries)?;
        let added_normalized = AddedMatcher::build(&norm_entries)?;
        let mut vocab_items: Vec<(u32, Cow<'_, str>)> =
            vocab_entries.into_iter().map(|(k, id)| (id, k)).collect();
        // Insert descending by vocab ID so lowest-ID (most frequent) tokens win L1 `hot_short`.
        vocab_items.sort_unstable_by_key(|&(id, _)| std::cmp::Reverse(id));
        let prefix = parsed
            .model
            .continuing_subword_prefix
            .as_deref()
            .unwrap_or("##");
        let mut initial = Vec::with_capacity(vocab_items.len());
        let mut continuation = Vec::new();
        for (_, token) in &vocab_items {
            // Punctuation is isolated before word segmentation. In particular
            // a "##" continuation cannot also occur at the start of a word.
            if !token.starts_with(|c: char| c.is_ascii_punctuation()) {
                initial.push(token.as_bytes());
            }
            if !prefix.is_empty()
                && let Some(suffix) = token.strip_prefix(prefix)
            {
                continuation.push(suffix.as_bytes());
            }
        }
        let initial = PieceIndex::new(initial)?;
        let continuation = if prefix.is_empty() {
            None
        } else {
            Some(PieceIndex::new(continuation)?)
        };
        let is_ws_blocking = |s: &str, fl: AddedFlags| -> bool {
            fl.lstrip
                || fl.rstrip
                || fl.single_word
                || s.bytes().any(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
        };
        let added_no_ws = raw_entries
            .iter()
            .chain(norm_entries.iter())
            .all(|&(s, fl)| !is_ws_blocking(s, fl));
        let added_blocking_raw = if !added_no_ws {
            let blocking: Vec<(&str, AddedFlags)> = raw_entries
                .iter()
                .copied()
                .filter(|&(s, fl)| is_ws_blocking(s, fl))
                .collect();
            AddedMatcher::build(&blocking)?
        } else {
            None
        };
        let added_blocking_norm_any =
            !added_no_ws && norm_entries.iter().any(|&(s, fl)| is_ws_blocking(s, fl));
        let blocking_max_len = raw_entries
            .iter()
            .chain(norm_entries.iter())
            .filter(|&&(s, fl)| is_ws_blocking(s, fl))
            .map(|&(s, _)| s.len())
            .max()
            .unwrap_or(0);
        let added_norm_fast_guard = if !nfc && !norm_entries.is_empty() {
            let mut anchors: Vec<&str> = Vec::with_capacity(norm_entries.len());
            let mut all_anchored = true;
            for &(s, _) in &norm_entries {
                let best = s
                    .split(|c: char| c.is_ascii_whitespace())
                    .filter(|part| {
                        !part.is_empty() && part.bytes().all(|b| (0x21..=0x7e).contains(&b))
                    })
                    .max_by_key(|part| part.len());
                if let Some(anchor) = best {
                    anchors.push(anchor);
                } else {
                    all_anchored = false;
                    break;
                }
            }
            if all_anchored {
                Some(
                    AhoCorasick::builder()
                        .ascii_case_insensitive(lowercase)
                        .build(&anchors)
                        .map_err(|e| Error::Artifact(e.to_string()))?,
                )
            } else {
                None
            }
        } else {
            None
        };

        // A delimiter may be safe on just one side, e.g. before '[' or
        // after ']' in a model registering [MASK] and [CLS].
        let mut added_after_start = 0u128;
        let mut added_before_end = 0u128;
        let mut added_ascii_only = true;
        for (s, _) in raw_entries.iter().chain(norm_entries.iter()) {
            added_ascii_only &= s.is_ascii();
            for (i, b) in s.bytes().enumerate() {
                if b.is_ascii_punctuation() {
                    if i > 0 {
                        added_after_start |= 1 << b;
                    }
                    if i + 1 < s.len() {
                        added_before_end |= 1 << b;
                    }
                }
            }
        }
        Ok(Some(Self {
            initial,
            continuation,
            max_input_chars_per_word,
            nfc,
            clean_text,
            handle_chinese_chars,
            strip_accents,
            lowercase,
            added_raw,
            added_normalized,
            added_norm_fast_guard,
            added_no_ws,
            added_blocking_raw,
            added_blocking_norm_any,
            blocking_max_len,
            added_after_start,
            added_before_end,
            added_ascii_only,
        }))
    }

    #[inline]
    pub(crate) fn can_ws_split(&self) -> bool {
        self.added_no_ws
    }

    /// True when ASCII whitespace splits are safe inside `text` (either statically, or
    /// dynamically because no blocking added token matches anywhere in `text`).
    #[inline]
    pub(crate) fn can_ws_split_in(&self, text: &str) -> bool {
        self.added_no_ws
            || (self
                .added_blocking_raw
                .as_ref()
                .is_none_or(|m| !m.has_any_match(text))
                && (!self.added_blocking_norm_any || self.norm_added_absent(text)))
    }

    /// True when no normalized blocking tokens exist and `window` around a whitespace boundary
    /// contains no raw blocking token literal (letting streams flush past earlier `<mask>` markers).
    #[inline]
    pub(crate) fn can_ws_split_local_raw(&self, window: &str) -> bool {
        !self.added_blocking_norm_any
            && self
                .added_blocking_raw
                .as_ref()
                .is_none_or(|m| !m.has_any_match(window))
    }

    #[inline]
    pub(crate) fn blocking_max_len(&self) -> usize {
        self.blocking_max_len
    }

    /// Look past the word length limit. One Hangul syllable can occupy nine
    /// bytes before NFC. Normalization and added tokens can still shift cuts.
    pub(crate) fn sample_halo(&self) -> usize {
        let bytes_per_char = if self.nfc { 9 } else { 4 };
        bytes_per_char * (self.max_input_chars_per_word + 1)
    }

    #[inline]
    pub(crate) fn sample_boundary(&self, c: char) -> bool {
        (c.is_whitespace() && !(self.clean_text && is_bert_control(c)))
            || (self.handle_chinese_chars && is_chinese_char(c))
            || is_bert_punc(c)
    }

    /// A clipped WordPiece word can cost dozens of tokens when the whole
    /// word costs only one [UNK]. Count the two edge runs with context and
    /// credit only their overlap. Approximate BERT boundaries on raw text.
    pub(crate) fn sample_window(
        &self,
        text: &str,
        start: usize,
        end: usize,
        context: usize,
    ) -> Option<f64> {
        let halo = self.sample_halo();
        let boundary = |c: char| self.sample_boundary(c);
        let lo = text.floor_char_boundary(start.saturating_sub(halo));
        let hi = text.ceil_char_boundary(end.saturating_add(halo).min(text.len()));
        let after_last = |s: &str| {
            s.char_indices()
                .rev()
                .find(|&(_, c)| boundary(c))
                .map(|(i, c)| i + c.len_utf8())
        };
        let left = lo + after_last(&text[lo..start]).unwrap_or(0);
        let right = text[end..hi].find(boundary).map_or(hi, |i| end + i);
        let edge = |a: usize, b: usize| {
            if a == b {
                return 0.0;
            }
            let tokens = self.count_serial(&text[a..b]);
            // A word longer than the lookaround can outlive many windows.
            // Assign a lone token only within one halo of its start.
            let width = if tokens == 1 {
                (b - a).min(halo)
            } else {
                b - a
            };
            let overlap = end.min(a + width).saturating_sub(start.max(a));
            tokens as f64 * overlap as f64 / width as f64
        };
        let window = &text[start..end];
        let Some(first) = window.find(boundary) else {
            return Some(edge(left, right));
        };
        let first = start + first;
        let last = start + after_last(window)?;
        // Preserve ordinary prefix subtraction on short runs, including
        // tokenizers with added tokens spanning whitespace.
        let short = context.min(self.max_input_chars_per_word);
        if first - left <= short && right - last <= short {
            return None;
        }
        Some(edge(left, first) + self.count_serial(&text[first..last]) as f64 + edge(last, right))
    }

    // A partial word can be expensive even when the complete word is one
    // [UNK]. Extend a long run to a real BERT boundary. Isolated punctuation
    // and spaced Chinese characters keep this bounded on JSON and CJK text.
    fn long_run_end(&self, text: &str, remaining: u64) -> usize {
        let target = usize::try_from(remaining.saturating_mul(3))
            .unwrap_or(usize::MAX)
            .max(1);
        for (i, c) in text.char_indices() {
            if matches!(c, ' ' | '\t' | '\n' | '\r') {
                return i;
            }
            // NFC can join punctuation with a following mark, e.g. '<'
            // and U+0338. Only ASCII whitespace is a proven cut here.
            if self.nfc || i < target {
                continue;
            }
            if c.is_ascii_punctuation() {
                let bit = 1u128 << c as u32;
                if self.added_after_start & bit == 0 {
                    return i;
                }
                if self.added_before_end & bit == 0 {
                    return i + 1;
                }
            } else if !c.is_ascii()
                && self.added_ascii_only
                && !(self.clean_text && is_bert_control(c))
            {
                // Chinese isolation and whitespace stop normalized matches.
                // Only use punctuation that stays non-ASCII after NFD.
                if (self.handle_chinese_chars && is_chinese_char(c))
                    || c.is_whitespace()
                    || (is_bert_punc(c)
                        && (!self.strip_accents
                            || std::iter::once(c)
                                .nfd()
                                .next()
                                .is_some_and(|(ch, _)| !ch.is_ascii())))
                {
                    return i;
                }
            }
        }
        text.len()
    }

    /// Word-boundary prefix hint for `budget` tokens when no added token crosses ASCII whitespace.
    /// Counts complete whitespace-delimited words so non-monotonic subword splits (e.g. `"hel"` ->
    /// `["he", "##l"]` vs `"hello"` -> `["hello"]`, or >100-char `[UNK]` words) never trigger
    /// premature truncation.
    pub(crate) fn budget_prefix_hint(&self, text: &str, budget: u64) -> Option<crate::PrefixHint> {
        if !self.added_no_ws {
            return None;
        }
        if text.is_empty() {
            return Some(crate::PrefixHint::Fits(0));
        }
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut i = 0usize;
        let mut tokens = 0u64;
        let mut last_good = 0usize;
        while i < n {
            while i < n && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') {
                i += 1;
            }
            if i == n {
                return Some(crate::PrefixHint::Fits(tokens));
            }
            let w_start = i;
            let rem = budget.saturating_sub(tokens);
            let max_eager = usize::try_from(rem.saturating_mul(16))
                .unwrap_or(usize::MAX)
                .max(4096);
            let scan_lim = n.min(w_start.saturating_add(max_eager).saturating_add(1));
            while i < scan_lim && !matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') {
                i += 1;
            }
            if i - w_start > max_eager {
                i = w_start + self.long_run_end(&text[w_start..], rem);
            }
            let wt = self.count_serial(&text[w_start..i]);
            if tokens.saturating_add(wt) <= budget {
                tokens += wt;
                last_good = i;
            } else {
                return Some(crate::PrefixHint::Exceeded {
                    cut: last_good,
                    tokens_at_cut: Some(tokens),
                });
            }
        }
        Some(crate::PrefixHint::Fits(tokens))
    }

    /// Conservative check returning `true` only when ZERO normalized added tokens can match
    /// anywhere in `self.normalize(text)` (enabling zero-alloc ASCII streaming and parallelism
    /// on models like MPNet `<unk>` and KURE `[Q] `/`[D] `).
    #[inline]
    fn norm_added_absent(&self, text: &str) -> bool {
        if self.added_normalized.is_none() {
            return true;
        }
        let Some(guard) = &self.added_norm_fast_guard else {
            return false;
        };
        let bytes = text.as_bytes();
        if bytes.is_ascii() {
            (!self.clean_text || !has_ascii_bert_deletable(bytes)) && !guard.is_match(bytes)
        } else if !self.lowercase && !self.strip_accents {
            (!self.clean_text || !has_any_bert_deletable(text)) && !guard.is_match(bytes)
        } else {
            false
        }
    }

    pub(crate) fn count(&self, text: &str) -> u64 {
        if text.is_empty() {
            return 0;
        }
        #[cfg(feature = "parallel")]
        if let Some(_permit) = crate::backends::split_permit(text.len())
            && self.can_ws_split_in(text)
        {
            let splits = find_safe_ws_splits(text, crate::backends::PARALLEL_MIN_CHUNK_BYTES);
            if splits.len() >= 3 {
                use rayon::prelude::*;
                return (0..splits.len() - 1)
                    .into_par_iter()
                    .map(|i| self.count_serial(&text[splits[i]..splits[i + 1]]))
                    .sum();
            }
        }
        self.count_serial(text)
    }

    fn count_serial(&self, text: &str) -> u64 {
        AddedMatcher::count_with(self.added_raw.as_ref(), text, |seg, _| {
            self.count_after_raw(seg)
        })
    }

    /// Count tokens treating all added/special tokens as ordinary literal text.
    pub(crate) fn count_ordinary(&self, text: &str) -> u64 {
        if text.is_empty() {
            return 0;
        }
        if text.is_ascii() {
            return self.count_ascii_streaming(text.as_bytes());
        }
        if !self.nfc {
            return self.count_mixed_bert(text, false);
        }
        // NFC and WordPiece both restart at spaces and newlines. Group
        // contiguous ASCII ranges so a single accent in a document doesn't
        // force Unicode processing on every word.
        const MIN_RUN: usize = 64;
        let mut total = 0;
        let mut start = 0;
        let mut ascii = false;
        let mut pos = 0;
        while pos < text.len() {
            let end = text
                .as_bytes()
                .get(pos + MIN_RUN..)
                .and_then(|bytes| memchr::memchr2(b' ', b'\n', bytes))
                .map_or(text.len(), |i| pos + MIN_RUN + i + 1);
            let is_ascii = text.as_bytes()[pos..end].is_ascii();
            if ascii != is_ascii {
                if start < pos {
                    total += self.count_bert_run(&text[start..pos], ascii);
                }
                start = pos;
                ascii = is_ascii;
            }
            pos = end;
        }
        total + self.count_bert_run(&text[start..], ascii)
    }

    /// Zero-copy mixed ASCII/Unicode BERT counter: `' ' | '\t' | '\n' | '\r'` are hard boundaries
    /// for all `BertNormalizer` flags, so ASCII chunks stay on the zero-alloc ASCII scanner and
    /// repeated non-ASCII chunks (accented words, CJK, emoji) hit `MergeCache` without normalizing.
    fn count_mixed_bert(&self, text: &str, check_norm_added: bool) -> u64 {
        let bytes = text.as_bytes();
        let n = bytes.len();
        let max_w = self.max_input_chars_per_word;
        let class =
            &ASCII_CLASS_TABLES[((self.clean_text as usize) << 1) | (self.lowercase as usize)];
        let mut scratch = String::new();
        MergeCache::with_for_len(n, |mut cache| {
            let mut total = 0u64;
            let mut i = 0usize;
            while i < n {
                while i < n && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') {
                    i += 1;
                }
                if i == n {
                    break;
                }
                let start = i;
                let mut ascii = true;
                while i < n && !matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') {
                    if bytes[i] >= 0x80 {
                        ascii = false;
                    }
                    i += 1;
                }
                if ascii {
                    let chunk = &text[start..i];
                    if check_norm_added && !self.norm_added_absent(chunk) {
                        total += self.count_after_raw_normalized(chunk);
                    } else {
                        total += self.count_ascii_slice(
                            &bytes[start..i],
                            max_w,
                            class,
                            cache.as_deref_mut(),
                        );
                    }
                } else {
                    let chunk = &text[start..i];
                    total += if let Some(c) = cache.as_deref_mut() {
                        c.count(chunk.as_bytes(), || {
                            self.count_non_ascii_bert_chunk(chunk, check_norm_added, &mut scratch)
                        })
                    } else {
                        self.count_non_ascii_bert_chunk(chunk, check_norm_added, &mut scratch)
                    };
                }
            }
            total
        })
    }

    #[inline]
    fn count_non_ascii_bert_chunk(
        &self,
        chunk: &str,
        check_norm_added: bool,
        scratch: &mut String,
    ) -> u64 {
        scratch.clear();
        bert_normalize_into(
            chunk,
            self.clean_text,
            self.handle_chinese_chars,
            self.strip_accents,
            self.lowercase,
            scratch,
        );
        if scratch.is_empty() {
            return 0;
        }
        if check_norm_added && self.added_normalized.is_some() {
            return AddedMatcher::count_with(self.added_normalized.as_ref(), scratch, |seg, _| {
                if seg.len() >= 4096 {
                    self.count_pretokenized(seg)
                } else {
                    self.count_pretokenized_uncached(seg)
                }
            });
        }
        if scratch.len() >= 4096 {
            self.count_pretokenized(scratch)
        } else {
            self.count_pretokenized_uncached(scratch)
        }
    }

    #[inline]
    fn count_bert_run(&self, text: &str, ascii: bool) -> u64 {
        if ascii {
            self.count_ascii_streaming(text.as_bytes())
        } else {
            self.count_pretokenized(&self.normalize(text))
        }
    }

    fn count_after_raw(&self, segment: &str) -> u64 {
        if segment.is_empty() {
            return 0;
        }
        // Normalized added tokens may match across whitespace or strip
        // surrounding text. Skip whole-segment normalization when the fast
        // anchor guard proves none can occur after normalization.
        if self.norm_added_absent(segment) {
            return self.count_ordinary(segment);
        }
        // When no normalized added token crosses ASCII whitespace or carries strip/word flags
        // (e.g. MPNet `<unk>`), stream whitespace-delimited chunks with shared `MergeCache` so
        // ASCII words skip normalization and repeated non-ASCII chunks normalize only once.
        if !self.added_blocking_norm_any && !self.nfc && !segment.is_ascii() {
            return self.count_mixed_bert(segment, true);
        }
        self.count_after_raw_normalized(segment)
    }

    fn count_after_raw_normalized(&self, segment: &str) -> u64 {
        let normalized = self.normalize(segment);
        if normalized.is_empty() {
            return 0;
        }
        AddedMatcher::count_with(self.added_normalized.as_ref(), &normalized, |seg, _| {
            self.count_pretokenized(seg)
        })
    }

    /// ASCII words fit in one byte per character. Uses a single L1 class table, zero-copy slicing
    /// for already-lowercase words, and a per-scan `MergeCache` (`>= 4 KiB`) for repeated words.
    fn count_ascii_streaming(&self, bytes: &[u8]) -> u64 {
        let max_w = self.max_input_chars_per_word;
        let class =
            &ASCII_CLASS_TABLES[((self.clean_text as usize) << 1) | (self.lowercase as usize)];
        MergeCache::with_for_len(bytes.len(), |cache| {
            self.count_ascii_slice(bytes, max_w, class, cache)
        })
    }

    #[inline(always)]
    fn count_ascii_slice<'a>(
        &self,
        bytes: &'a [u8],
        max_w: usize,
        class: &[u8; 128],
        mut cache: Option<&mut MergeCache<'a, u64>>,
    ) -> u64 {
        if crate::backends::simd_scan::SimdLevel::is_compiled()
            && bytes.len() >= 128
            && let Some(total) =
                self.count_ascii_slice_simd(bytes, max_w, class, cache.as_deref_mut())
        {
            return total;
        }
        let mut total = 0u64;
        let n = bytes.len();
        let mut i = 0usize;
        while i < n {
            total +=
                self.count_ascii_scalar_step(bytes, &mut i, max_w, class, cache.as_deref_mut());
        }
        total
    }

    #[inline(never)]
    fn count_ascii_slice_simd<'a>(
        &self,
        bytes: &'a [u8],
        max_w: usize,
        class: &[u8; 128],
        mut cache: Option<&mut MergeCache<'a, u64>>,
    ) -> Option<u64> {
        let level = crate::backends::simd_scan::SimdLevel::detect();
        if !level.is_active() {
            return None;
        }
        let mut total = 0u64;
        let n = bytes.len();
        let mut i = 0usize;
        let clean_text = self.clean_text;
        let lowercase = self.lowercase;
        while i + 64 <= n {
            let Some(chunk) = bytes
                .get(i..i + 64)
                .and_then(|s| <&[u8; 64]>::try_from(s).ok())
            else {
                break;
            };
            let Some(m) = crate::backends::simd_scan::classify_bert_ascii_64(
                level, chunk, clean_text, lowercase,
            ) else {
                // Rare ignored BERT control byte (`\x0b`, `\x0c`, C0/DEL) inside this
                // 64-byte block: process through the block in scalar, then resume SIMD.
                let block_end = i + 64;
                while i < block_end {
                    total += self.count_ascii_scalar_step(
                        bytes,
                        &mut i,
                        max_w,
                        class,
                        cache.as_deref_mut(),
                    );
                }
                continue;
            };
            let mut bpos = 0usize;
            while bpos < 64 {
                let start = bpos + ((!m.delim) >> bpos).trailing_zeros() as usize;
                if start >= 64 {
                    bpos = 64;
                    break;
                }
                let wlen = (m.delim >> start).trailing_zeros() as usize;
                let end = start + wlen;
                if end >= 64 {
                    bpos = start;
                    break;
                }
                if wlen <= 1 || wlen > max_w {
                    total += u64::from(wlen > 0);
                } else {
                    let word = &bytes[i + start..i + end];
                    let needs_fold = lowercase && (m.upper & (((1u64 << wlen) - 1) << start)) != 0;
                    total += if let Some(c) = cache.as_deref_mut() {
                        c.count(word, || self.count_ascii_word(word, needs_fold))
                    } else {
                        self.count_ascii_word(word, needs_fold)
                    };
                }
                bpos = end + 1;
            }
            if bpos > 0 {
                let consumed_mask = if bpos == 64 {
                    u64::MAX
                } else {
                    (1u64 << bpos) - 1
                };
                total += u64::from((m.punct & consumed_mask).count_ones());
                i += bpos;
            } else {
                total +=
                    self.count_ascii_scalar_step(bytes, &mut i, max_w, class, cache.as_deref_mut());
            }
        }
        while i < n {
            total +=
                self.count_ascii_scalar_step(bytes, &mut i, max_w, class, cache.as_deref_mut());
        }
        Some(total)
    }

    #[inline(always)]
    fn count_ascii_scalar_step<'a>(
        &self,
        bytes: &'a [u8],
        pos: &mut usize,
        max_w: usize,
        class: &[u8; 128],
        cache: Option<&mut MergeCache<'a, u64>>,
    ) -> u64 {
        let n = bytes.len();
        let mut i = *pos;
        let c0 = class[bytes[i] as usize];
        if c0 >= 2 {
            *pos = i + 1;
            return u64::from(c0 == 3);
        }
        let start = i;
        let mut needs_fold = c0 == 1;
        i += 1;
        while i < n {
            let c = class[bytes[i] as usize];
            if c == 0 {
                i += 1;
            } else if c == 1 {
                needs_fold = true;
                i += 1;
            } else {
                break;
            }
        }
        let end = i;
        if i < n && class[bytes[i] as usize] == 4 {
            // Rare ignored ASCII control byte inside a word: collect filtered bytes.
            let mut buf = [0u8; MAX_WORDPIECE_WORD_CHARS];
            let mut wlen = 0usize;
            let mut j = start;
            while j < n {
                let cj = class[bytes[j] as usize];
                if cj == 2 || cj == 3 {
                    break;
                }
                if cj != 4 {
                    if wlen < max_w {
                        buf[wlen] = if cj == 1 { bytes[j] + 32 } else { bytes[j] };
                    }
                    wlen += 1;
                }
                j += 1;
            }
            *pos = j;
            return match wlen {
                0 => 0,
                1 => 1,
                _ if wlen > max_w => 1,
                _ => {
                    let slice = &buf[..wlen];
                    if let Some(hit) = cache.as_deref().and_then(|c| c.get(slice)) {
                        hit
                    } else {
                        self.count_pieces(slice)
                    }
                }
            };
        }
        // Include trailing delimiter count immediately when present.
        let mut tokens = 0u64;
        if i < n {
            tokens += u64::from(class[bytes[i] as usize] == 3);
            i += 1;
        }
        *pos = i;
        let wlen = end - start;
        if wlen <= 1 || wlen > max_w {
            tokens + u64::from(wlen > 0)
        } else {
            let word = &bytes[start..end];
            tokens
                + if let Some(c) = cache {
                    c.count(word, || self.count_ascii_word(word, needs_fold))
                } else {
                    self.count_ascii_word(word, needs_fold)
                }
        }
    }

    #[inline(always)]
    fn count_ascii_word(&self, word: &[u8], needs_fold: bool) -> u64 {
        if !needs_fold {
            return self.count_pieces(word);
        }
        let wlen = word.len();
        if wlen <= 128 {
            let mut buf = [0u8; 128];
            for (dst, &b) in buf[..wlen].iter_mut().zip(word) {
                *dst = b.to_ascii_lowercase();
            }
            self.count_pieces(&buf[..wlen])
        } else {
            let mut buf = [0u8; MAX_WORDPIECE_WORD_CHARS];
            for (dst, &b) in buf[..wlen].iter_mut().zip(word) {
                *dst = b.to_ascii_lowercase();
            }
            self.count_pieces(&buf[..wlen])
        }
    }

    #[inline(always)]
    fn count_pieces(&self, mut word: &[u8]) -> u64 {
        let mut index = &self.initial;
        let mut count = 0;
        while !word.is_empty() {
            // All pieces are complete UTF-8, so every hit ends on a
            // character boundary, including after a custom prefix.
            let len = index.longest(word);
            if len == 0 {
                return 1; // The entire word becomes a single [UNK].
            }
            count += 1;
            word = &word[len..];
            index = self.continuation.as_ref().unwrap_or(&self.initial);
        }
        count
    }

    fn normalize<'a>(&self, text: &'a str) -> Cow<'a, str> {
        if self.nfc {
            return normalize_nfc(text);
        }
        Cow::Owned(bert_normalize_text(
            text,
            self.clean_text,
            self.handle_chinese_chars,
            self.strip_accents,
            self.lowercase,
        ))
    }

    fn count_pretokenized(&self, text: &str) -> u64 {
        MergeCache::with_for_len(text.len(), |mut cache| {
            let mut total = 0u64;
            // BERT discards whitespace and isolates punctuation. Both boundaries
            // end a word, so one pass over normalized scalars is sufficient.
            let mut start = 0;
            for (i, ch) in text.char_indices() {
                let whitespace = ch.is_whitespace();
                if !whitespace && !is_bert_punc(ch) {
                    continue;
                }
                if i > start {
                    let w = &text[start..i];
                    total += if let Some(c) = cache.as_deref_mut() {
                        c.count(w.as_bytes(), || self.count_word(w))
                    } else {
                        self.count_word(w)
                    };
                }
                total += u64::from(!whitespace);
                start = i + ch.len_utf8();
            }
            if start < text.len() {
                let w = &text[start..];
                total += if let Some(c) = cache {
                    c.count(w.as_bytes(), || self.count_word(w))
                } else {
                    self.count_word(w)
                };
            }
            total
        })
    }

    fn count_pretokenized_uncached(&self, text: &str) -> u64 {
        let mut total = 0u64;
        let mut start = 0;
        for (i, ch) in text.char_indices() {
            let whitespace = ch.is_whitespace();
            if !whitespace && !is_bert_punc(ch) {
                continue;
            }
            if i > start {
                total += self.count_word(&text[start..i]);
            }
            total += u64::from(!whitespace);
            start = i + ch.len_utf8();
        }
        if start < text.len() {
            total += self.count_word(&text[start..]);
        }
        total
    }

    fn count_word(&self, word: &str) -> u64 {
        if word.is_empty() {
            return 0;
        }
        // Any 1-character word in WordPiece always produces exactly 1 token (vocab hit or [UNK]).
        if word.len() == 1 || (word.len() <= 4 && word.chars().nth(1).is_none()) {
            return 1;
        }
        if word.len() > self.max_input_chars_per_word
            && word.chars().count() > self.max_input_chars_per_word
        {
            return 1;
        }
        self.count_pieces(word.as_bytes())
    }
}

fn bert_normalize_text(
    text: &str,
    clean_text: bool,
    handle_chinese_chars: bool,
    strip_accents: bool,
    lowercase: bool,
) -> String {
    let mut out = String::with_capacity(text.len());
    bert_normalize_into(
        text,
        clean_text,
        handle_chinese_chars,
        strip_accents,
        lowercase,
        &mut out,
    );
    out
}

fn bert_normalize_into(
    text: &str,
    clean_text: bool,
    handle_chinese_chars: bool,
    strip_accents: bool,
    lowercase: bool,
    out: &mut String,
) {
    // Single-allocation fused pipeline: clean_text -> handle_chinese_chars -> strip_accents -> lowercase.
    #[derive(Clone)]
    struct CleanAndChinese<'a> {
        chars: std::str::Chars<'a>,
        clean_text: bool,
        handle_chinese_chars: bool,
        pending: [Option<char>; 2],
        pending_len: usize,
    }
    impl Iterator for CleanAndChinese<'_> {
        type Item = char;
        #[inline]
        fn next(&mut self) -> Option<char> {
            if self.pending_len > 0 {
                self.pending_len -= 1;
                return self.pending[self.pending_len].take();
            }
            for c in self.chars.by_ref() {
                let c = if self.clean_text {
                    if c == '\0' || c == '\u{FFFD}' || is_bert_control(c) {
                        continue;
                    }
                    if is_bert_whitespace(c) { ' ' } else { c }
                } else {
                    c
                };
                if self.handle_chinese_chars && !c.is_ascii() && is_chinese_char(c) {
                    // Emit `' '`, `c`, `' '` (pending stack is LIFO).
                    self.pending[0] = Some(' ');
                    self.pending[1] = Some(c);
                    self.pending_len = 2;
                    return Some(' ');
                }
                return Some(c);
            }
            None
        }
    }

    let base_len = out.len();
    let stream = CleanAndChinese {
        chars: text.chars(),
        clean_text,
        handle_chinese_chars,
        pending: [None, None],
        pending_len: 0,
    };
    let push_final = |out: &mut String, c: char| {
        if lowercase {
            if c.is_ascii() {
                out.push(c.to_ascii_lowercase());
            } else {
                for lc in c.to_lowercase() {
                    out.push(lc);
                }
            }
        } else {
            out.push(c);
        }
    };
    if strip_accents && !text.is_ascii() {
        // NFD decomposes, then reorders non-starters. BERT normally removes
        // all non-starters, so avoid the reordering buffer unless one survives.
        // Restart through the full NFD iterator in that rare case.
        use unicode_normalization_alignments::char::{
            canonical_combining_class, decompose_canonical,
        };

        let mut needs_order = false;
        for c in stream.clone() {
            if c.is_ascii() {
                push_final(out, c);
                continue;
            }
            decompose_canonical(c, |ch| {
                if ch.is_ascii() || !is_bert_nonspacing_mark(ch) {
                    needs_order |= !ch.is_ascii() && canonical_combining_class(ch) != 0;
                    push_final(out, ch);
                }
            });
            if needs_order {
                out.truncate(base_len);
                for (ch, _) in stream.nfd() {
                    if ch.is_ascii() || !is_bert_nonspacing_mark(ch) {
                        push_final(out, ch);
                    }
                }
                break;
            }
        }
    } else {
        for c in stream {
            push_final(out, c);
        }
    }
}

#[inline]
fn is_bert_whitespace(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\r') || c.is_whitespace()
}

#[inline]
fn has_ascii_bert_deletable(bytes: &[u8]) -> bool {
    let (chunks, tail) = bytes.as_chunks::<8>();
    for &c in chunks {
        let w = u64::from_ne_bytes(c);
        let low_or_del = (w.wrapping_sub(0x2020_2020_2020_2020)
            | w.wrapping_add(0x0101_0101_0101_0101))
            & 0x8080_8080_8080_8080;
        if low_or_del != 0
            && c.iter()
                .any(|&b| (b < 0x20 && !matches!(b, b'\t' | b'\n' | b'\r')) || b == 0x7f)
        {
            return true;
        }
    }
    tail.iter()
        .any(|&b| (b < 0x20 && !matches!(b, b'\t' | b'\n' | b'\r')) || b == 0x7f)
}

fn has_any_bert_deletable(text: &str) -> bool {
    // Fast 128-byte ASCII block skip; only decode non-ASCII scalars when present.
    let bytes = text.as_bytes();
    let (blocks, tail) = bytes.as_chunks::<128>();
    let mut non_ascii_start: Option<usize> = None;
    for (idx, block) in blocks.iter().enumerate() {
        let off = idx * 128;
        if block.is_ascii() {
            if let Some(s) = non_ascii_start.take()
                && text[s..off]
                    .chars()
                    .any(|c| c == '\0' || c == '\u{FFFD}' || is_bert_control(c))
            {
                return true;
            }
            if has_ascii_bert_deletable(block) {
                return true;
            }
        } else if non_ascii_start.is_none() {
            non_ascii_start = Some(off);
        }
    }
    let tail_off = blocks.len() * 128;
    if let Some(s) = non_ascii_start {
        text[s..]
            .chars()
            .any(|c| c == '\0' || c == '\u{FFFD}' || is_bert_control(c))
    } else if tail.is_ascii() {
        has_ascii_bert_deletable(tail)
    } else {
        text[tail_off..]
            .chars()
            .any(|c| c == '\0' || c == '\u{FFFD}' || is_bert_control(c))
    }
}

#[inline]
fn is_bert_control(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_control() && !matches!(c, '\t' | '\n' | '\r');
    }
    // Match HF BertNormalizer exactly. In particular, unassigned scalars
    // survive cleaning and may contribute an unknown token.
    match get_general_category(c) {
        GeneralCategory::Control | GeneralCategory::PrivateUse => true,
        GeneralCategory::Format => is_bert_format(c),
        _ => false,
    }
}

// Keep the older category table searches off the common letter paths.
#[cold]
fn is_bert_format(c: char) -> bool {
    c.is_other()
}

#[cold]
fn bert_mark_lookup(c: char) -> bool {
    c.is_mark_nonspacing()
}

#[cold]
fn bert_punc_lookup(c: char) -> bool {
    c.is_punctuation()
}

#[inline]
fn is_bert_nonspacing_mark(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::NonspacingMark | GeneralCategory::SpacingMark
    ) && (c < '\u{07fd}' || bert_mark_lookup(c))
}

#[inline]
fn is_bert_punc(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_punctuation();
    }
    // Two former punctuation marks are now symbols or nonspacing marks.
    matches!(c, '\u{166d}' | '\u{111c9}')
        || (matches!(
            get_general_category(c),
            GeneralCategory::ConnectorPunctuation
                | GeneralCategory::DashPunctuation
                | GeneralCategory::OpenPunctuation
                | GeneralCategory::ClosePunctuation
                | GeneralCategory::InitialPunctuation
                | GeneralCategory::FinalPunctuation
                | GeneralCategory::OtherPunctuation
        ) && bert_punc_lookup(c))
}

#[inline]
fn is_chinese_char(c: char) -> bool {
    matches!(
        c as u32,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B920..=0x2CEAF
            | 0xF900..=0xFAFF
            | 0x2F800..=0x2FA1F
    )
}

#[derive(Deserialize)]
struct RawTokenizerMeta {
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
    normalizer: Option<RawNormalizer>,
    pre_tokenizer: Option<RawPreTokenizer>,
    model: RawModelMeta,
}

#[derive(Deserialize)]
struct RawModelMeta {
    #[serde(rename = "type")]
    kind: Option<String>,
    continuing_subword_prefix: Option<String>,
    max_input_chars_per_word: Option<usize>,
}

#[derive(Deserialize)]
struct RawTokenizer<'a> {
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
    normalizer: Option<RawNormalizer>,
    pre_tokenizer: Option<RawPreTokenizer>,
    #[serde(borrow)]
    model: RawModel<'a>,
}

#[derive(Deserialize)]
struct RawNormalizer {
    #[serde(rename = "type")]
    kind: String,
    clean_text: Option<bool>,
    handle_chinese_chars: Option<bool>,
    strip_accents: Option<bool>,
    lowercase: Option<bool>,
}

#[derive(Deserialize)]
struct RawPreTokenizer {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    pretokenizers: Vec<RawPreTokenizer>,
}

#[derive(Deserialize)]
struct RawModel<'a> {
    #[serde(rename = "type")]
    kind: Option<String>,
    continuing_subword_prefix: Option<String>,
    max_input_chars_per_word: Option<usize>,
    #[serde(borrow, deserialize_with = "deserialize_vocab_map")]
    vocab: FxHashMap<Cow<'a, str>, u32>,
}

#[cfg(feature = "parallel")]
fn find_safe_ws_splits(text: &str, min_chunk_bytes: usize) -> Vec<usize> {
    crate::backends::find_parallel_splits(text, min_chunk_bytes, |bytes, start, limit| {
        let mut pos = start;
        while pos < limit {
            if matches!(bytes[pos - 1], b' ' | b'\t' | b'\n' | b'\r')
                && !matches!(bytes[pos], b' ' | b'\t' | b'\n' | b'\r')
                && text.is_char_boundary(pos)
            {
                return Some(pos);
            }
            pos += 1;
        }
        None
    })
}

#[test]
fn bert_cjk_policy_covers_every_unicode_scalar() {
    // Independent sorted, half-open representation of the BERT normalizer policy
    // in Hugging Face tokenizers v0.22.2, tokenizers/src/normalizers/bert.rs.
    let boundaries = [
        0x3400, 0x4dc0, 0x4e00, 0xa000, 0xf900, 0xfb00, 0x20000, 0x2a6e0, 0x2a700, 0x2b740,
        0x2b740, 0x2b820, 0x2b920, 0x2ceb0, 0x2f800, 0x2fa20,
    ];
    let mut tested = 0;
    for c in (0..=0x10ffff).filter_map(char::from_u32) {
        let expected = boundaries.partition_point(|&b| b <= c as u32) % 2 == 1;
        assert_eq!(is_chinese_char(c), expected, "U+{:04X}", c as u32);
        tested += 1;
    }
    assert_eq!(tested, 1_112_064);
}

#[cfg(all(test, feature = "hf-tokenizers"))]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires cached HuggingFace WordPiece tokenizer.json files"]
    fn native_wordpiece_matches_tokenizers_crate_on_all_pins() {
        let corpus = [
            "",
            " ",
            "hello world",
            "The quick brown fox jumps over the lazy dog. Café 南山 🧪 fn main() { println!(\"ok\"); }",
            "Hey friend!     How are you?!? I'll don't 1234567890 !@#$%^&*()\r\n\n\t",
            "野口里佳 Noguchi Rika — naïve résumé Über \u{0000}\u{FFFD}\u{200b}",
            "[CLS] hello [SEP] [MASK] [UNK] [PAD]",
            &format!(
                "{}🔎 Café [MASK]\r\n 漢字 {}",
                "Testing ".repeat(22),
                "edits ".repeat(23)
            ),
            "supercalifragilisticexpialidocious internationalization",
            &"a".repeat(150),
            &"á".repeat(2400),
            &("hello ".to_owned() + &"á".repeat(2400)),
            &("中。".repeat(8) + &"á".repeat(2400)),
            &("[MASK]".repeat(9) + &"á".repeat(2400)),
            "👨‍👩‍👧‍👦 🇺🇸 日本語 한국어 العربية",
            "م\u{061d}م বাংলা\u{09fd}দেশ a\u{111c9}b a\u{166d}b",
            "a\u{1734}b a\u{0890}b a\u{08ca}b \u{0378} \u{ffff}",
            "a\u{08e0}\u{302e}b \u{11938} a\u{08ca}\u{08cf}b",
        ];

        let mut checked = 0usize;
        for (repo, bytes) in crate::backends::hf_pins_of_kind("WordPiece") {
            let native = WordPiece::try_load(&bytes)
                .unwrap_or_else(|e| panic!("{repo}: {e}"))
                .unwrap_or_else(|| panic!("native loader rejected {repo}"));
            let mut hf = tokenizers::Tokenizer::from_bytes(&bytes).unwrap();
            hf.with_padding(None);
            hf.with_truncation(None).unwrap();

            for text in &corpus {
                let expected = hf.encode_fast(*text, false).unwrap().len() as u64;
                let actual = native.count(text);
                assert_eq!(actual, expected, "{repo} mismatch on {text:?}");
                if native.can_ws_split() {
                    assert!(
                        matches!(
                            native.budget_prefix_hint(text, expected),
                            Some(crate::PrefixHint::Fits(n)) if n == expected
                        ),
                        "{repo} failed at its exact budget of {expected}"
                    );
                    if expected > 0 {
                        assert!(
                            matches!(
                                native.budget_prefix_hint(text, expected - 1),
                                Some(crate::PrefixHint::Exceeded { .. })
                            ),
                            "{repo} accepted a budget below {expected}"
                        );
                    }
                }
            }
            checked += 1;
        }
        assert!(checked > 0, "no WordPiece pins tested");
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn nfc_wordpiece_composes_hangul_before_normalized_markers_and_punctuation() {
        let mut raw = serde_json::json!({
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type":"BertPreTokenizer"}]},
            "model": {"type":"WordPiece","vocab":{"[UNK]":0,"한":1,"##글":2,"A":3,"##A":4}},
            "added_tokens":[{"content":"<s>", "normalized":false}]
        });
        let load = |spec: &serde_json::Value| {
            WordPiece::try_load(&serde_json::to_vec(spec).unwrap()).unwrap()
        };
        let wp = load(&raw).unwrap();
        for (s, expected) in [
            ("한글", 2),
            ("한글", 2),
            ("ㅎㅏㄴㄱㅡㄹ", 1),
            ("漢字", 1),
            ("AA", 2),
            ("aa", 1),
            ("A\0A", 1),
            ("<s>한글,한글!", 7),
        ] {
            assert_eq!(wp.count(s), expected, "{s:?}");
        }
        // NFC turns '<' followed by U+0338 into a symbol, keeping the
        // unbroken word above the WordPiece character limit.
        let doc = "가가가<\u{338}".to_owned() + &"한".repeat(1024);
        assert_eq!(wp.count(&doc), 1);
        assert!(matches!(
            wp.budget_prefix_hint(&doc, 1),
            Some(crate::PrefixHint::Fits(1))
        ));
        raw["added_tokens"] = serde_json::json!([
            {"content":"[Q] ", "normalized":true},
            {"content":"가+", "normalized":true}
        ]);
        let wp = load(&raw).unwrap();
        assert_eq!(wp.count("[Q] 한글"), 3);
        assert_eq!(wp.count_ordinary("[Q] 한글"), 5);
        assert_eq!(wp.count("가+가+"), 2);
        assert!(!wp.can_ws_split());
        // Additional pre-tokenizer steps cannot be silently ignored.
        raw["pre_tokenizer"]["pretokenizers"] =
            serde_json::json!([{"type":"BertPreTokenizer"}, {"type":"Digits"}]);
        assert!(load(&raw).is_none());
    }

    #[test]
    fn bert_category_fast_paths_cover_every_unicode_scalar() {
        for c in char::MIN..=char::MAX {
            let control = !matches!(c, '\t' | '\r' | '\n') && c.is_other();
            let punctuation = c.is_ascii_punctuation() || c.is_punctuation();
            assert_eq!(is_bert_control(c), control, "{c:?}");
            assert_eq!(is_bert_punc(c), punctuation, "{c:?}");
            assert_eq!(is_bert_nonspacing_mark(c), c.is_mark_nonspacing(), "{c:?}");
        }
    }

    #[test]
    fn tiny_vocab_does_not_require_a_hash_table() {
        let pieces = PieceIndex::new(vec![b"x", b"xy"]).unwrap();
        assert!(pieces.longer.is_none());
        assert_eq!(
            pieces
                .first
                .iter()
                .filter(|row| row.pairs.is_some())
                .count(),
            1
        );
        assert_eq!(pieces.longest(b"xyz"), 2);
        assert_eq!(pieces.longest(b"xz"), 1);
        assert_eq!(pieces.longest(b"z"), 0);
    }

    #[test]
    fn greedy_prefixes_and_unknown_words_match_wordpiece() {
        for prefix in ["##", "", "p", "🧩"] {
            let mut vocab = serde_json::json!({"[UNK]": 0, "ab": 1, "abzzz": 2});
            for (i, suffix) in ["x", "cx", "cxxy", "é", "한", "🙂"].iter().enumerate() {
                vocab[format!("{prefix}{suffix}")] = (i + 3).into();
            }
            let raw = serde_json::json!({
                "normalizer": {"type": "BertNormalizer", "lowercase": false},
                "pre_tokenizer": {"type": "BertPreTokenizer"},
                "model": {
                    "type": "WordPiece", "vocab": vocab,
                    "continuing_subword_prefix": prefix, "max_input_chars_per_word": 1024
                }
            });
            let wp = WordPiece::try_load(&serde_json::to_vec(&raw).unwrap())
                .unwrap()
                .unwrap();
            // Try the longest whole piece, fall back to a shorter pair,
            // or replace the entire word with [UNK] on any unseen suffix.
            for (word, tokens) in [
                ("abcxxy", 2),
                ("abcxxx", 4),
                ("abé한🙂", 4),
                ("abzz", 1),
                ("abxxxr abxxxr", 2),
                ("abxx!ab", 5),
            ] {
                assert_eq!(wp.count(word), tokens, "{prefix:?}, {word:?}");
            }
            assert_eq!(wp.count(&format!("ab{}", "x".repeat(1022))), 1023);
            assert_eq!(wp.count(&format!("ab{}", "x".repeat(1023))), 1);
            if prefix == "p" {
                // A non-punctuation prefix can also begin an ordinary word.
                assert_eq!(wp.count("pcxx"), 2);
            }
        }
    }

    #[test]
    fn bert_uses_hugging_face_unicode_categories() {
        // HF tokenizers 0.22.2 and 0.23.2, BertNormalizer and BertPreTokenizer.
        // Some characters changed categories after the BERT tables were built.
        let raw = serde_json::json!({
            "normalizer": {"type": "BertNormalizer"},
            "pre_tokenizer": {"type": "BertPreTokenizer"},
            "model": {"type": "WordPiece", "vocab": {"a": 0, "b": 1, "##b": 2, "[UNK]": 3}}
        });
        let wp = WordPiece::try_load(&serde_json::to_vec(&raw).unwrap())
            .unwrap()
            .unwrap();
        for (text, expected) in [
            ("a\u{061d}b", 1),  // Arabic end of text mark is part of the unknown word.
            ("a\u{111c9}b", 3), // Sharada sandhi mark is punctuation here.
            ("a\u{166d}b", 3),
            ("a\u{1734}b", 2), // Tagalog pamudpod is stripped as an accent.
            ("a\u{0890}b", 1),
            ("a\u{08ca}b", 1),
            ("\u{0378}", 1), // Unassigned code points survive BERT cleaning.
            ("\u{ffff}", 1),
            ("\u{e000}", 0), // Private-use characters are still removed.
        ] {
            assert_eq!(wp.count(text), expected, "{text:?}");
        }
    }

    #[test]
    fn long_runs_do_not_split_raw_or_normalized_markers() {
        // The separator lands exactly where a two-token hint starts looking
        // for cuts. Greek question mark decomposes to an ASCII semicolon.
        for (marker, source, normalized) in [
            ("aaaaaa/aaaaaa", "aaaaaa/aaaaaa", false),
            ("aaaaaa中aaaaaa", "aaaaaa中aaaaaa", false),
            ("aaaaaa;aaaaaa", "aaaaaa\u{037e}aaaaaa", true),
        ] {
            let raw = serde_json::json!({
                "normalizer": {"type": "BertNormalizer"},
                "pre_tokenizer": {"type": "BertPreTokenizer"},
                "added_tokens": [{"content": marker, "normalized": normalized}],
                "model": {"type": "WordPiece", "vocab": {"a": 0, "##a": 1}}
            });
            let wp = WordPiece::try_load(&serde_json::to_vec(&raw).unwrap())
                .unwrap()
                .unwrap();
            let doc = source.to_owned() + &"á".repeat(2400);
            assert_eq!(wp.count(&doc), 2);
            assert!(matches!(
                wp.budget_prefix_hint(&doc, 2),
                Some(crate::PrefixHint::Fits(2))
            ));
        }
    }

    fn reference_bert_normalize(
        text: &str,
        clean_text: bool,
        handle_chinese_chars: bool,
        strip_accents: bool,
        lowercase: bool,
    ) -> String {
        let mut s = String::with_capacity(text.len());
        if clean_text {
            for c in text.chars() {
                if c == '\0' || c == '\u{FFFD}' || is_bert_control(c) {
                    continue;
                }
                if is_bert_whitespace(c) {
                    s.push(' ');
                } else {
                    s.push(c);
                }
            }
        } else {
            s.push_str(text);
        }
        if handle_chinese_chars && s.chars().any(is_chinese_char) {
            let mut spaced = String::with_capacity(s.len() + 16);
            for c in s.chars() {
                if is_chinese_char(c) {
                    spaced.push(' ');
                    spaced.push(c);
                    spaced.push(' ');
                } else {
                    spaced.push(c);
                }
            }
            s = spaced;
        }
        if strip_accents && !s.is_ascii() {
            s = s
                .nfd()
                .map(|(ch, _)| ch)
                .filter(|c| !c.is_mark_nonspacing())
                .collect();
        }
        if lowercase {
            s = s.chars().flat_map(char::to_lowercase).collect();
        }
        s
    }

    #[test]
    fn mixed_runs_preserve_bert_word_and_normalization_boundaries() {
        let raw = serde_json::json!({
            "normalizer": {"type": "BertNormalizer"},
            "pre_tokenizer": {"type": "BertPreTokenizer"},
            "model": {"type": "WordPiece", "vocab": {"a": 0, "##a": 1, "##b": 2, "##e": 3}}
        });
        let mut wp = WordPiece::try_load(&serde_json::to_vec(&raw).unwrap())
            .unwrap()
            .unwrap();
        for flags in 0..16 {
            wp.clean_text = flags & 1 != 0;
            wp.handle_chinese_chars = flags & 2 != 0;
            wp.strip_accents = flags & 4 != 0;
            wp.lowercase = flags & 8 != 0;
            for offset in 58..72 {
                for sentinel in ["é", "👩‍🔬", "e\u{301}", "漢", "Ａ"] {
                    let text = format!(
                        "{}{} a\x0bb\u{301} {}{}\r\n{} aA\0b",
                        "a".repeat(offset),
                        sentinel,
                        "ab ".repeat(50),
                        sentinel,
                        "A ".repeat(50)
                    );
                    assert_eq!(wp.count(&text), wp.count_pretokenized(&wp.normalize(&text)));
                }
            }
        }
    }

    #[test]
    fn fused_bert_normalize_matches_reference_across_all_flag_combos() {
        let inputs = [
            "",
            "Hello World 123!",
            "Café naïve résumé Über İstanbul ẞ",
            "a\u{08e0}\u{302e}b \u{11938} a\u{08ca}\u{08cf}b",
            "e\u{0301}\u{0327} vs é vs \u{F900}中文漢字ABC\t\r\n\u{0000}\u{FFFD}\u{200B}test",
            "👨‍👩‍👧‍👦 日本語 한국어 العربية 123",
        ];
        for clean in [false, true] {
            for cjk in [false, true] {
                for accents in [false, true] {
                    for lower in [false, true] {
                        for &inp in &inputs {
                            assert_eq!(
                                bert_normalize_text(inp, clean, cjk, accents, lower),
                                reference_bert_normalize(inp, clean, cjk, accents, lower),
                                "mismatch for ({clean}, {cjk}, {accents}, {lower}) on {inp:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn norm_added_absent_and_blocking_parallel_match_serial() {
        // 1. MPNet-style: raw lstrip `<mask>` + normalized `<unk>`, lowercase=true, clean_text=true.
        let mpnet_spec = serde_json::json!({
            "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "lowercase": true},
            "pre_tokenizer": {"type": "BertPreTokenizer"},
            "added_tokens": [
                {"id": 10, "content": "<mask>", "lstrip": true, "rstrip": false, "single_word": false, "normalized": false, "special": true},
                {"id": 11, "content": "<unk>", "lstrip": false, "rstrip": false, "single_word": false, "normalized": true, "special": true}
            ],
            "model": {"type": "WordPiece", "vocab": {"[UNK]": 0, "hello": 1, "world": 2, "foo": 3, "##bar": 4}}
        });
        let mpnet = WordPiece::try_load(&serde_json::to_vec(&mpnet_spec).unwrap())
            .unwrap()
            .unwrap();
        assert!(!mpnet.added_no_ws);
        assert!(mpnet.norm_added_absent("Hello World foobar 123!"));
        assert!(!mpnet.norm_added_absent("contains <UNK> uppercase"));
        assert!(!mpnet.norm_added_absent("contains <\0unk> with nul"));
        assert!(!mpnet.norm_added_absent("non-ascii \u{226E}unk> decomposes to <"));

        let big_clean = "Hello World foobar 12345!\n".repeat(6_000);
        assert_eq!(mpnet.count(&big_clean), mpnet.count_serial(&big_clean));
        let big_with_mask = format!("{big_clean}   <mask>  Hello <UNK> world!");
        assert_eq!(
            mpnet.count(&big_with_mask),
            mpnet.count_serial(&big_with_mask)
        );
        // Mixed-Unicode chunked `count_after_raw` must match full normalization exactly even
        // when accented scalars, `<UNK>`, and NFD-decomposing `≮unk>` appear alongside ASCII.
        let mixed_uni = format!(
            "{} Café naïve <UNK> {} \u{226E}unk> 東京 {}",
            "Hello world foobar 12345 ".repeat(20),
            "hello world foobar ".repeat(20),
            "Hello world ".repeat(20)
        );
        assert_eq!(
            mpnet.count_after_raw(&mixed_uni),
            mpnet.count_after_raw_normalized(&mixed_uni)
        );

        // 2. KURE-style: normalized `[Q] ` / `[D] `, lowercase=false, strip_accents=false, clean_text=true.
        let kure_spec = serde_json::json!({
            "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "lowercase": false},
            "pre_tokenizer": {"type": "BertPreTokenizer"},
            "added_tokens": [
                {"id": 10, "content": "[Q] ", "lstrip": false, "rstrip": false, "single_word": false, "normalized": true, "special": false},
                {"id": 11, "content": "[D] ", "lstrip": false, "rstrip": false, "single_word": false, "normalized": true, "special": false}
            ],
            "model": {"type": "WordPiece", "vocab": {"[UNK]": 0, "Hello": 1, "world": 2, "한": 3, "##글": 4}}
        });
        let kure = WordPiece::try_load(&serde_json::to_vec(&kure_spec).unwrap())
            .unwrap()
            .unwrap();
        assert!(!kure.added_no_ws);
        assert!(kure.norm_added_absent("Hello world Café 한국어 東京"));
        assert!(!kure.norm_added_absent("[Q]\u{00A0}Hello"));
        assert!(!kure.norm_added_absent("[Q]漢"));
        assert!(!kure.norm_added_absent("[\u{200b}Q] Hello"));

        let big_uni = "Hello world Café 한국어 東京 2026!\n".repeat(5_000);
        assert_eq!(kure.count(&big_uni), kure.count_serial(&big_uni));
        let big_with_q = format!("[Q]\u{00A0}{big_uni}[D] Hello");
        assert_eq!(kure.count(&big_with_q), kure.count_serial(&big_with_q));
    }

    #[test]
    fn swar_ascii_deletable_and_mixed_cache_match_reference() {
        for b in 0u8..128 {
            let expected = (b < 0x20 && !matches!(b, b'\t' | b'\n' | b'\r')) || b == 0x7f;
            for pos in 0..16 {
                let mut buf = [b'a'; 19];
                buf[pos] = b;
                assert_eq!(
                    has_ascii_bert_deletable(&buf),
                    expected,
                    "byte 0x{b:02x} at pos {pos}"
                );
            }
        }
    }

    #[test]
    fn wordpiece_simd_resumes_cleanly_after_bert_control_bytes() {
        let spec = serde_json::json!({
            "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "lowercase": true},
            "pre_tokenizer": {"type": "BertPreTokenizer"},
            "added_tokens": [],
            "model": {
                "type": "WordPiece",
                "vocab": {"[UNK]": 0, "hello": 1, "world": 2, "!": 3, ",": 4, "foo": 5, "##bar": 6}
            }
        });
        let wp = WordPiece::try_load(&serde_json::to_vec(&spec).unwrap())
            .unwrap()
            .unwrap();
        let text = format!(
            "{}\x0c{}\x0b{}\x07{}",
            "Hello, world! ".repeat(8),
            "foobar, world! ".repeat(10),
            "Hello, foobar! ".repeat(10),
            "world! ".repeat(12),
        );
        let got = wp.count_ascii_streaming(text.as_bytes());
        // Reference: strip \x0c/\x0b/\x07 (BERT clean_text deletes C0 controls except \t/\n/\r).
        let cleaned: String = text
            .chars()
            .filter(|&c| !matches!(c, '\x0c' | '\x0b' | '\x07'))
            .collect();
        let expected = wp.count_ascii_streaming(cleaned.as_bytes());
        assert_eq!(got, expected);
    }
}
