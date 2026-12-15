//! Space markers shared by SentencePiece, Metaspace BPE and Unigram.
use super::hf_bpe::AddedFlags;
use super::{
    SP_BYTES,
    bpe::{MERGE_CACHE_THRESHOLD, WordCache},
};
use std::borrow::Cow;

/// An unknown or fallback symbol cannot anchor a split, even if its
/// spelling never occurs in a vocabulary merge. An isolated newline with
/// byte fallback can still be separated from any directly known symbol.
pub(super) fn guard_ascii_pairs(
    ascii_cross: &mut [u64; 256],
    direct: &[bool; 128],
    isolated_newline: bool,
) {
    for (c, &known) in direct.iter().enumerate() {
        if !known {
            ascii_cross[c << 1] = u64::MAX;
            ascii_cross[(c << 1) | 1] = u64::MAX;
            let hi = c >> 6;
            let bit = 1u64 << (c & 63);
            for prev in 0..128usize {
                ascii_cross[(prev << 1) | hi] |= bit;
            }
        }
    }
    if isolated_newline && !direct[b'\n' as usize] {
        let nl = b'\n' as usize;
        let nl_hi = nl >> 6;
        let nl_bit = 1u64 << (nl & 63);
        for (c, &known) in direct.iter().enumerate() {
            if c != nl && known {
                ascii_cross[(c << 1) | nl_hi] &= !nl_bit;
                ascii_cross[(nl << 1) | (c >> 6)] &= !(1u64 << (c & 63));
            }
        }
    }
}

/// A left-stripping token may consume the space immediately before it.
pub(super) fn lstrip_starts(
    raw: &[(&str, AddedFlags)],
    normalized: &[(&str, AddedFlags)],
) -> ([bool; 128], bool) {
    let mut ascii = [false; 128];
    let mut non_ascii = false;
    for (literal, flags) in raw.iter().chain(normalized) {
        if flags.lstrip
            && let Some(&b) = literal.as_bytes().first()
        {
            if b.is_ascii() {
                ascii[b as usize] = true;
            } else {
                non_ascii = true;
            }
        }
    }
    (ascii, non_ascii)
}

#[inline]
pub(super) fn is_word_boundary(bytes: &[u8], pos: usize, lstrip: &[bool; 128]) -> bool {
    pos > 0
        && pos + 1 < bytes.len()
        && bytes[pos] == b' '
        && bytes[pos - 1].is_ascii_graphic()
        && bytes[pos + 1].is_ascii_graphic()
        && !lstrip[bytes[pos + 1] as usize]
}

#[cfg(feature = "parallel")]
pub(super) fn word_splits(text: &str, lstrip: &[bool; 128]) -> Vec<usize> {
    super::find_parallel_splits(
        text,
        super::PARALLEL_MIN_CHUNK_BYTES,
        |bytes, start, limit| {
            memchr::memchr_iter(b' ', &bytes[start..limit])
                .map(|i| start + i)
                .find(|&pos| is_word_boundary(bytes, pos, lstrip))
        },
    )
}

/// Keep adjacent literal and escaped markers together. The table includes
/// both vocabulary merges and added tokens that restart normalization.
#[inline]
pub(super) fn can_start_marker(bytes: &[u8], pos: usize, crosses: &[bool; 256]) -> bool {
    let prev = bytes[pos - 1];
    prev != b' ' && !crosses[prev as usize] && !bytes[..pos].ends_with(SP_BYTES)
}

#[inline]
fn can_start_line(bytes: &[u8], pos: usize) -> bool {
    !matches!(bytes[pos], b'\n' | b'\r') && !bytes[pos..].starts_with(SP_BYTES)
}

/// Kept in sync with the parallel search below. The caller bounds the
/// search inside the string so both adjacent bytes exist.
pub(crate) fn last_boundary(
    bytes: &[u8],
    lo: usize,
    hi: usize,
    crosses: Option<&[bool; 256]>,
) -> Option<usize> {
    (lo..=hi).rev().find(|&pos| {
        (bytes[pos] == b' ' && crosses.is_some_and(|t| can_start_marker(bytes, pos, t)))
            || (bytes[pos - 1] == b'\n' && can_start_line(bytes, pos))
    })
}

/// Prefer a newline. When the model supports it, also try the beginning of
/// a space run. Each candidate starts at an ASCII byte or follows one.
#[cfg(feature = "parallel")]
pub(crate) fn parallel_splits(
    text: &str,
    min_chunk_bytes: usize,
    crosses: Option<&[bool; 256]>,
) -> Vec<usize> {
    super::find_parallel_splits(text, min_chunk_bytes, |bytes, start, limit| {
        let newline = memchr::memchr_iter(b'\n', &bytes[start - 1..limit - 1])
            .map(|i| start + i)
            .find(|&pos| can_start_line(bytes, pos));
        newline.or_else(|| {
            let table = crosses?;
            memchr::memchr_iter(b' ', &bytes[start..limit])
                .map(|i| start + i)
                .find(|&pos| can_start_marker(bytes, pos, table))
        })
    })
}

/// Replace all UTF-8 `▁` (`SP_BYTES`) occurrences in `slice` with ASCII `' '` into a stack buffer.
/// Returns `Some(Some(len))` if at least one `▁` was replaced and fit in `out`, `Some(None)` if no
/// `▁` appeared, or `None` if the replaced output would exceed `out.len()`.
#[inline]
pub(super) fn replace_sp_bytes_stack(slice: &[u8], out: &mut [u8]) -> Option<Option<usize>> {
    let mut i = 0usize;
    let mut w = 0usize;
    let mut changed = false;
    while i < slice.len() {
        if i + 3 <= slice.len() && &slice[i..i + 3] == SP_BYTES {
            if w >= out.len() {
                return None;
            }
            out[w] = b' ';
            w += 1;
            i += 3;
            changed = true;
        } else {
            if w >= out.len() {
                return None;
            }
            out[w] = slice[i];
            w += 1;
            i += 1;
        }
    }
    Some(changed.then_some(w))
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
    pub(super) fn count_raw(
        self,
        text: &str,
        orig_start: usize,
        count: impl FnMut(&str, bool) -> u64,
    ) -> u64 {
        WordCache::with_for_len(text.len(), |cache| {
            self.count_raw_cached(text, orig_start, cache, count)
        })
    }

    pub(super) fn count_raw_cached<'a>(
        self,
        text: &'a str,
        orig_start: usize,
        mut cache: Option<&mut WordCache<'a>>,
        mut count: impl FnMut(&str, bool) -> u64,
    ) -> u64 {
        self.sum_raw(text, orig_start, |word, prefix| {
            WordCache::count_word(cache.as_deref_mut(), word.as_bytes(), prefix, |_| {
                count(word, prefix)
            })
        })
    }

    pub(super) fn count_raw_with_ro_cache(
        self,
        text: &str,
        orig_start: usize,
        ro_cache: Option<&WordCache<'_>>,
        mut count: impl FnMut(&str, bool) -> u64,
    ) -> u64 {
        let Some(cache) = ro_cache.filter(|_| text.len() < MERGE_CACHE_THRESHOLD) else {
            return self.count_raw(text, orig_start, count);
        };
        self.sum_raw(text, orig_start, |word, prefix| {
            cache
                .get_word(word.as_bytes(), prefix)
                .unwrap_or_else(|| count(word, prefix))
        })
    }

    /// Keep real spaces and literal markers in the slice. Only the first
    /// word can require an additional, synthetic marker.
    #[inline]
    pub(super) fn sum_raw<'a>(
        self,
        text: &'a str,
        orig_start: usize,
        mut count: impl FnMut(&'a str, bool) -> u64,
    ) -> u64 {
        let bytes = text.as_bytes();
        if bytes.is_empty() {
            return 0;
        }
        let prepend = self.enabled(orig_start) && bytes[0] != b' ' && !bytes.starts_with(SP_BYTES);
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
        let mut buf = [0u8; 32];
        let n = replace_sp_bytes_stack("▁▁é▁".as_bytes(), &mut buf)
            .unwrap()
            .unwrap();
        assert_eq!(&buf[..n], "  é ".as_bytes());
        assert_eq!(
            replace_sp_bytes_stack(&[0xff, 0xe2, 0x96], &mut buf),
            Some(None)
        );
        let mut tiny = [0u8; 2];
        assert_eq!(replace_sp_bytes_stack("▁▁é▁".as_bytes(), &mut tiny), None);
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
