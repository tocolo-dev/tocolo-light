//! Pure-Rust WordPiece counter for Hugging Face `tokenizer.json` (BERT / BGE / E5 / MiniLM / MPNet).
use crate::Error;
use crate::backends::hf_bpe::{AddedFlags, AddedMatcher, PieceSet, PieceSetBuilder, RawAddedToken};
use serde::Deserialize;
use unicode_general_category::{GeneralCategory, get_general_category};
use unicode_normalization::UnicodeNormalization;

pub(crate) struct WordPiece {
    vocab: PieceSet,
    prefix: String,
    max_input_chars_per_word: usize,
    clean_text: bool,
    handle_chinese_chars: bool,
    strip_accents: bool,
    lowercase: bool,
    added_raw: Option<AddedMatcher>,
    added_normalized: Option<AddedMatcher>,
    added_no_ws: bool,
}

impl WordPiece {
    pub(crate) fn try_load(bytes: &[u8]) -> Result<Option<Self>, Error> {
        let parsed: RawTokenizer = match serde_json::from_slice(bytes) {
            Ok(p) => p,
            Err(_) => {
                serde_json::from_slice::<serde::de::IgnoredAny>(bytes)
                    .map_err(|e| Error::Artifact(e.to_string()))?;
                return Ok(None);
            }
        };
        if parsed.model.kind.as_deref() != Some("WordPiece") {
            return Ok(None);
        }
        const MAX_WORDPIECE_WORD_CHARS: usize = 1024;
        const MAX_WORDPIECE_TOKEN_BYTES: usize = 1024;
        let max_input_chars_per_word = parsed.model.max_input_chars_per_word.unwrap_or(100);
        if max_input_chars_per_word > MAX_WORDPIECE_WORD_CHARS {
            return Err(Error::Artifact(format!(
                "WordPiece max_input_chars_per_word ({max_input_chars_per_word}) exceeds limit ({MAX_WORDPIECE_WORD_CHARS})"
            )));
        }
        if parsed
            .model
            .vocab
            .keys()
            .any(|k| k.len() > MAX_WORDPIECE_TOKEN_BYTES)
        {
            return Err(Error::Artifact(format!(
                "WordPiece vocab piece exceeds {MAX_WORDPIECE_TOKEN_BYTES}-byte safety limit"
            )));
        }
        let Some(ref norm) = parsed.normalizer else {
            return Ok(None);
        };
        if norm.kind != "BertNormalizer" {
            return Ok(None);
        }
        let Some(ref pt) = parsed.pre_tokenizer else {
            return Ok(None);
        };
        if pt.kind != "BertPreTokenizer" {
            return Ok(None);
        }

        let clean_text = norm.clean_text.unwrap_or(true);
        let handle_chinese_chars = norm.handle_chinese_chars.unwrap_or(true);
        let lowercase = norm.lowercase.unwrap_or(true);
        let strip_accents = norm.strip_accents.unwrap_or(lowercase);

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
                let normed = bert_normalize_text(
                    &at.content,
                    clean_text,
                    handle_chinese_chars,
                    strip_accents,
                    lowercase,
                );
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
        let mut vocab_items: Vec<(u32, String)> = parsed
            .model
            .vocab
            .into_iter()
            .map(|(k, id)| (id, k))
            .collect();
        // Insert descending by vocab ID so lowest-ID (most frequent) tokens win L1 `hot_short`.
        vocab_items.sort_unstable_by_key(|&(id, _)| std::cmp::Reverse(id));
        let mut vocab_builder =
            PieceSetBuilder::with_capacity(vocab_items.len(), vocab_items.len().saturating_mul(8))?;
        for (_, k) in vocab_items {
            vocab_builder.insert(k.as_bytes())?;
        }
        let vocab = vocab_builder.finish();
        let prefix = parsed
            .model
            .continuing_subword_prefix
            .unwrap_or_else(|| "##".into());

        let added_no_ws = raw_entries
            .iter()
            .chain(norm_entries.iter())
            .all(|(s, fl)| {
                !fl.lstrip
                    && !fl.rstrip
                    && !fl.single_word
                    && !s.bytes().any(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
            });

        Ok(Some(Self {
            vocab,
            prefix,
            max_input_chars_per_word,
            clean_text,
            handle_chinese_chars,
            strip_accents,
            lowercase,
            added_raw,
            added_normalized,
            added_no_ws,
        }))
    }

    #[inline]
    pub(crate) fn can_ws_split(&self) -> bool {
        self.added_no_ws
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
            let w_end = i;
            if w_end - w_start > max_eager {
                // Space-free run (e.g. CJK or minified JSON): avoid full-tail tokenization.
                return Some(crate::PrefixHint::Aborted {
                    cut: last_good,
                    tokens_at_cut: Some(tokens),
                });
            }
            let wt = self.count_serial(&text[w_start..w_end]);
            if tokens.saturating_add(wt) <= budget {
                tokens += wt;
                last_good = w_end;
            } else {
                return Some(crate::PrefixHint::Exceeded {
                    cut: last_good,
                    tokens_at_cut: Some(tokens),
                });
            }
        }
        Some(crate::PrefixHint::Fits(tokens))
    }

    pub(crate) fn count(&self, text: &str) -> u64 {
        if text.is_empty() {
            return 0;
        }
        #[cfg(feature = "parallel")]
        if self.added_no_ws && text.len() >= 65_536 {
            let splits = find_safe_ws_splits(text, 16_384);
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
        // NFD and WordPiece both restart at spaces and newlines. Group
        // contiguous ASCII ranges so a single accent in a document doesn't
        // force Unicode processing on every word.
        // Scan bytes for the next delimiter, even if the probe offset lies
        // inside a UTF-8 scalar. Only split the string after the delimiter.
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

    #[inline]
    fn count_bert_run(&self, text: &str, ascii: bool) -> u64 {
        if ascii {
            self.count_ascii_streaming(text.as_bytes())
        } else {
            self.count_pretokenized(&self.bert_normalize(text))
        }
    }

    fn count_after_raw(&self, segment: &str) -> u64 {
        if segment.is_empty() {
            return 0;
        }
        // Normalized added tokens may match across whitespace or strip
        // surrounding text. Preserve their original whole-segment matcher.
        if self.added_normalized.is_none() {
            return self.count_ordinary(segment);
        }
        let normalized = self.bert_normalize(segment);
        if normalized.is_empty() {
            return 0;
        }
        AddedMatcher::count_with(self.added_normalized.as_ref(), &normalized, |seg, _| {
            self.count_pretokenized(seg)
        })
    }

    /// Zero-allocation streaming ASCII WordPiece counter: handles `clean_text`, `lowercase`,
    /// BERT whitespace/punctuation splitting, and stack-buffered subword probing in one pass.
    fn count_ascii_streaming(&self, bytes: &[u8]) -> u64 {
        let mut total = 0u64;
        let mut word = [0u8; 128];
        let mut wlen = 0usize;
        let mut overflow: Option<Vec<u8>> = None;
        let mut oversized = false;
        let mut sub_buf = String::new();

        let flush = |wlen: &mut usize,
                     overflow: &mut Option<Vec<u8>>,
                     oversized: &mut bool,
                     word: &[u8; 128],
                     sub_buf: &mut String,
                     total: &mut u64| {
            if *oversized {
                *oversized = false;
                *wlen = 0;
                *overflow = None;
                *total += 1;
            } else if let Some(vec) = overflow.take() {
                *wlen = 0;
                if vec.len() > self.max_input_chars_per_word {
                    *total += 1;
                } else {
                    *total += self.count_ascii_word(&vec, sub_buf);
                }
            } else if *wlen > 0 {
                let len = *wlen;
                *wlen = 0;
                if len == 1 || len > self.max_input_chars_per_word {
                    *total += 1;
                } else {
                    *total += self.count_ascii_word(&word[..len], sub_buf);
                }
            }
        };

        for &b in bytes {
            if self.clean_text
                && (b == 0 || b == 0x7F || (b < 0x20 && !matches!(b, b'\t' | b'\n' | b'\r')))
            {
                continue;
            }
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C) {
                flush(
                    &mut wlen,
                    &mut overflow,
                    &mut oversized,
                    &word,
                    &mut sub_buf,
                    &mut total,
                );
                continue;
            }
            if b.is_ascii_punctuation() {
                flush(
                    &mut wlen,
                    &mut overflow,
                    &mut oversized,
                    &word,
                    &mut sub_buf,
                    &mut total,
                );
                // Any single-character punctuation token always produces exactly 1 token (vocab or [UNK]).
                total += 1;
                continue;
            }
            if oversized {
                continue;
            }
            let out_b = if self.lowercase {
                b.to_ascii_lowercase()
            } else {
                b
            };
            if let Some(vec) = overflow.as_mut() {
                if vec.len() >= self.max_input_chars_per_word {
                    oversized = true;
                    overflow = None;
                } else {
                    vec.push(out_b);
                }
            } else if wlen >= self.max_input_chars_per_word {
                oversized = true;
            } else if wlen < word.len() {
                word[wlen] = out_b;
                wlen += 1;
            } else {
                let mut vec = Vec::with_capacity(self.max_input_chars_per_word.min(256));
                vec.extend_from_slice(&word);
                vec.push(out_b);
                overflow = Some(vec);
            }
        }
        flush(
            &mut wlen,
            &mut overflow,
            &mut oversized,
            &word,
            &mut sub_buf,
            &mut total,
        );
        total
    }

    #[inline(always)]
    fn count_ascii_word(&self, word: &[u8], buf: &mut String) -> u64 {
        if self.vocab.contains(word) {
            return 1;
        }
        let prefix = self.prefix.as_bytes();
        let max_len = self.vocab.max_len();
        let mut stack_sub = [0u8; 128];
        let mut start = 0usize;
        let mut sub_tokens = 0u64;
        while start < word.len() {
            let max_sub = if start == 0 {
                max_len
            } else {
                max_len.saturating_sub(prefix.len())
            };
            let max_end = word.len().min(start.saturating_add(max_sub));
            let mut end = max_end;
            let mut found = false;
            if start == 0 {
                while end > start {
                    if self.vocab.contains(&word[start..end]) {
                        found = true;
                        break;
                    }
                    end -= 1;
                }
            } else {
                let plen = prefix.len();
                let full_len = plen + (max_end - start);
                let probe_buf: &[u8] = if full_len <= stack_sub.len() {
                    stack_sub[..plen].copy_from_slice(prefix);
                    stack_sub[plen..full_len].copy_from_slice(&word[start..max_end]);
                    &stack_sub[..full_len]
                } else {
                    buf.clear();
                    buf.push_str(&self.prefix);
                    buf.push_str(std::str::from_utf8(&word[start..max_end]).expect("ASCII"));
                    buf.as_bytes()
                };
                while end > start {
                    if self.vocab.contains(&probe_buf[..plen + (end - start)]) {
                        found = true;
                        break;
                    }
                    end -= 1;
                }
            }
            if !found {
                return 1;
            }
            sub_tokens += 1;
            start = end;
        }
        sub_tokens
    }

    fn bert_normalize(&self, text: &str) -> String {
        bert_normalize_text(
            text,
            self.clean_text,
            self.handle_chinese_chars,
            self.strip_accents,
            self.lowercase,
        )
    }

    fn count_pretokenized(&self, text: &str) -> u64 {
        let mut total = 0u64;
        let mut buf = String::new();
        for ws_part in text.split(char::is_whitespace) {
            if ws_part.is_empty() {
                continue;
            }
            // Isolate every BERT punctuation character.
            let mut start = 0usize;
            for (i, ch) in ws_part.char_indices() {
                if is_bert_punc(ch) {
                    if i > start {
                        total += self.count_word(&ws_part[start..i], &mut buf);
                    }
                    let end = i + ch.len_utf8();
                    // Every isolated 1-char punctuation word produces exactly 1 WordPiece token.
                    total += 1;
                    start = end;
                }
            }
            if start < ws_part.len() {
                total += self.count_word(&ws_part[start..], &mut buf);
            }
        }
        total
    }

    fn count_word(&self, word: &str, buf: &mut String) -> u64 {
        if word.is_empty() {
            return 0;
        }
        // Any 1-character word in WordPiece always produces exactly 1 token (vocab hit or [UNK]).
        if word.len() == 1 || word.chars().nth(1).is_none() {
            return 1;
        }
        if word.chars().count() > self.max_input_chars_per_word {
            return 1;
        }
        // Fast path: whole word directly in vocab (most common English words).
        if self.vocab.contains(word.as_bytes()) {
            return 1;
        }
        let max_len = self.vocab.max_len();
        let mut start = 0usize;
        let mut sub_tokens = 0u64;
        let plen = self.prefix.len();
        while start < word.len() {
            let max_sub = if start == 0 {
                max_len
            } else {
                max_len.saturating_sub(plen)
            };
            let max_end = word.floor_char_boundary(word.len().min(start.saturating_add(max_sub)));
            let mut end = max_end;
            let mut found = false;
            if start == 0 {
                while end > start {
                    if self.vocab.contains(&word.as_bytes()[start..end]) {
                        found = true;
                        break;
                    }
                    end = word.floor_char_boundary(end - 1);
                }
            } else {
                buf.clear();
                buf.push_str(&self.prefix);
                buf.push_str(&word[start..max_end]);
                let probe_bytes = buf.as_bytes();
                while end > start {
                    if self.vocab.contains(&probe_bytes[..plen + (end - start)]) {
                        found = true;
                        break;
                    }
                    end = word.floor_char_boundary(end - 1);
                }
            }
            if !found {
                return 1; // Whole word collapses to a single [UNK] token.
            }
            sub_tokens += 1;
            start = end;
        }
        sub_tokens
    }
}

fn bert_normalize_text(
    text: &str,
    clean_text: bool,
    handle_chinese_chars: bool,
    strip_accents: bool,
    lowercase: bool,
) -> String {
    // Single-allocation fused pipeline: clean_text -> handle_chinese_chars -> strip_accents -> lowercase.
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

    let mut out = String::with_capacity(text.len());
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
        for c in stream.nfd() {
            if c.is_ascii() || get_general_category(c) != GeneralCategory::NonspacingMark {
                push_final(&mut out, c);
            }
        }
    } else {
        for c in stream {
            push_final(&mut out, c);
        }
    }
    out
}

#[inline]
fn is_bert_whitespace(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\r') || c.is_whitespace()
}

#[inline]
fn is_bert_control(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_control() && !matches!(c, '\t' | '\n' | '\r');
    }
    matches!(
        get_general_category(c),
        GeneralCategory::Control
            | GeneralCategory::Format
            | GeneralCategory::PrivateUse
            | GeneralCategory::Surrogate
            | GeneralCategory::Unassigned
    )
}

#[inline]
fn is_bert_punc(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_punctuation();
    }
    matches!(
        get_general_category(c),
        GeneralCategory::ConnectorPunctuation
            | GeneralCategory::DashPunctuation
            | GeneralCategory::OpenPunctuation
            | GeneralCategory::ClosePunctuation
            | GeneralCategory::InitialPunctuation
            | GeneralCategory::FinalPunctuation
            | GeneralCategory::OtherPunctuation
    )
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
struct RawTokenizer {
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
    normalizer: Option<RawNormalizer>,
    pre_tokenizer: Option<RawPreTokenizer>,
    model: RawModel,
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
}

#[derive(Deserialize)]
struct RawModel {
    #[serde(rename = "type")]
    kind: Option<String>,
    continuing_subword_prefix: Option<String>,
    max_input_chars_per_word: Option<usize>,
    vocab: std::collections::HashMap<String, u32>,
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
            "👨‍👩‍👧‍👦 🇺🇸 日本語 한국어 العربية",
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
            }
            checked += 1;
        }
        assert!(checked > 0, "no WordPiece pins tested");
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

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
                .filter(|&c| get_general_category(c) != GeneralCategory::NonspacingMark)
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
                    assert_eq!(
                        wp.count(&text),
                        wp.count_pretokenized(&wp.bert_normalize(&text))
                    );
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
}
