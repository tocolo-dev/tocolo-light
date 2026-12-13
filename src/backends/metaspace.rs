//! Space markers shared by SentencePiece, Metaspace BPE and Unigram.
use super::{SP_BYTES, bpe::MergeCache};
use std::borrow::Cow;

/// Replace all UTF-8 `▁` (`SP_BYTES`) occurrences in `slice` with ASCII `' '` into `out`.
/// Returns `true` if at least one `▁` was replaced.
pub(super) fn replace_sp_bytes_into(slice: &[u8], out: &mut Vec<u8>) -> bool {
    out.clear();
    let mut i = 0usize;
    let mut changed = false;
    while i < slice.len() {
        if i + 3 <= slice.len() && &slice[i..i + 3] == SP_BYTES {
            out.push(b' ');
            i += 3;
            changed = true;
        } else {
            out.push(slice[i]);
            i += 1;
        }
    }
    changed
}

pub(super) fn escape_spaces(text: &str, replacement: char) -> Cow<'_, str> {
    let bytes = text.as_bytes();
    let Some(first) = memchr::memchr(b' ', bytes) else {
        return Cow::Borrowed(text);
    };
    let spaces = 1 + memchr::memchr_iter(b' ', &bytes[first + 1..]).count();
    let mut out = String::with_capacity(text.len() + spaces * (replacement.len_utf8() - 1));
    out.push_str(&text[..first]);
    out.push(replacement);
    let base = first + 1;
    let mut start = base;
    for rel in memchr::memchr_iter(b' ', &bytes[base..]) {
        let i = base + rel;
        out.push_str(&text[start..i]);
        out.push(replacement);
        start = i + 1;
    }
    out.push_str(&text[start..]);
    Cow::Owned(out)
}

#[derive(Clone, Copy)]
pub(super) enum PrependScheme {
    Always,
    First,
    Never,
}

impl PrependScheme {
    pub(super) fn parse(scheme: Option<&str>, add_prefix_space: Option<bool>) -> Option<Self> {
        match scheme {
            Some("always") => Some(Self::Always),
            Some("first") => Some(Self::First),
            Some("never") => Some(Self::Never),
            None if add_prefix_space == Some(false) => Some(Self::Never),
            None => Some(Self::Always),
            _ => None,
        }
    }

    pub(super) fn enabled(self, orig_start: usize) -> bool {
        match self {
            Self::Always => true,
            Self::First => orig_start == 0,
            Self::Never => false,
        }
    }

    /// Stream words without materializing the normalized document. Each space
    /// or literal marker starts a word, including consecutive and trailing ones.
    /// The callback must return a pure count. Identical words can reuse a result.
    pub(super) fn count_raw<'a>(
        self,
        text: &'a str,
        orig_start: usize,
        mut count: impl FnMut(&str, bool) -> u64,
    ) -> u64 {
        let bytes = text.as_bytes();
        if bytes.is_empty() {
            return 0;
        }
        let prepend = self.enabled(orig_start) && bytes[0] != b' ' && !bytes.starts_with(SP_BYTES);
        MergeCache::with_for_len(text.len(), |mut cache| {
            let mut count = |word: &'a str, prefix: bool| {
                if !prefix && let Some(cache) = cache.as_deref_mut() {
                    return cache.count(word.as_bytes(), || count(word, false));
                }
                count(word, prefix)
            };
            let mut total = 0;
            let mut start = 0;
            for i in memchr::memchr2_iter(b' ', SP_BYTES[0], &bytes[1..]) {
                let i = i + 1;
                if bytes[i] == b' ' || bytes[i..].starts_with(SP_BYTES) {
                    total += count(&text[start..i], start == 0 && prepend);
                    start = i;
                }
            }
            total + count(&text[start..], start == 0 && prepend)
        })
    }

    /// Fallback for custom replacement characters, unsplit input and BPEs
    /// without a standalone marker in the vocabulary.
    pub(super) fn count_normalized(
        self,
        text: &str,
        orig_start: usize,
        replacement: char,
        split: bool,
        mut count: impl FnMut(&str) -> u64,
    ) -> u64 {
        if text.is_empty() {
            return 0;
        }
        let mut s = escape_spaces(text, replacement);
        if self.enabled(orig_start) && !s.starts_with(replacement) {
            s.to_mut().insert(0, replacement);
        }
        if !split {
            return count(&s);
        }
        let mut total = 0;
        let mut start = 0;
        for (i, _) in s.match_indices(replacement) {
            if i > start {
                total += count(&s[start..i]);
                start = i;
            }
        }
        total + count(&s[start..])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn space_escape_uses_fixed_offsets_for_repeated_matches() {
        for text in ["", "a▁b", " ", "   ", " a b c ", "é 東京 x y 🧪"] {
            for marker in ['_', 'ß', '▁', '🎧'] {
                let escaped = escape_spaces(text, marker);
                assert_eq!(escaped, text.replace(' ', &marker.to_string()));
                assert_eq!(matches!(escaped, Cow::Borrowed(_)), !text.contains(' '));
            }
        }
        let mut bytes = Vec::new();
        assert!(replace_sp_bytes_into("▁▁é▁".as_bytes(), &mut bytes));
        assert_eq!(bytes, "  é ".as_bytes());
        assert!(!replace_sp_bytes_into(&[0xff, 0xe2, 0x96], &mut bytes));
        assert_eq!(bytes, [0xff, 0xe2, 0x96]);
    }

    #[test]
    fn reuse_preserves_prefix_rules_and_literal_markers() {
        let text = "abcde  abcde abXde ▁abcde 中 🪐▁abXde  ".repeat(200);
        for scheme in [
            PrependScheme::Always,
            PrependScheme::Never,
            PrependScheme::First,
        ] {
            for offset in [0, 1] {
                let weight = |word: &str| word.bytes().map(u64::from).sum::<u64>();
                let raw = scheme.count_raw(&text, offset, |word, prepend| {
                    let prefix = if prepend { "▁" } else { "" };
                    weight(&format!("{prefix}{}", word.replace(' ', "▁")))
                });
                let full = scheme.count_normalized(&text, offset, '▁', true, weight);
                assert_eq!(raw, full);
            }
        }
    }

    #[test]
    fn streamed_and_materialized_words_agree() {
        for scheme in [
            PrependScheme::Always,
            PrependScheme::First,
            PrependScheme::Never,
        ] {
            for offset in [0, 42] {
                for text in [
                    "",
                    "  ",
                    "▁",
                    "▁  ▁a",
                    " a  b▁",
                    "é▁東京 …🧪x ",
                    "no spaces",
                ] {
                    let mut words = Vec::new();
                    let mut reference = Vec::new();
                    let raw = scheme.count_raw(text, offset, |word, prefix| {
                        let mut normalized = word.replace(' ', "▁");
                        if prefix {
                            normalized.insert(0, '▁');
                        }
                        words.push(normalized);
                        1
                    });
                    let full = scheme.count_normalized(text, offset, '▁', true, |word| {
                        reference.push(word.to_string());
                        1
                    });
                    assert_eq!(words, reference);
                    assert_eq!(raw, full);
                }
            }
        }
    }
}
