use crate::backends::bpe::{self, CoreBPE};
use unicode_segmentation::UnicodeSegmentation;

fn atomic_symbol(ch: char) -> bool {
    matches!(ch, '\u{2500}'..='\u{257f}')
        || (matches!(ch, '\u{1d400}'..='\u{1d7ff}') && ch.is_alphanumeric())
}

fn ordinary_count_serial(bpe: &CoreBPE, text: &str) -> usize {
    // Stream pieces with O(1) working memory: only pieces containing a UTF-8 lead byte
    // for box-drawing (0xE2) or math-alphanumerics (0xF0) inspect token byte spans.
    let mut spans = Vec::new();
    bpe::MergeCache::with_for_len(text.len(), |mut cache| {
        let mut count = 0usize;
        bpe.for_each_piece(text, |p_start, p_end| {
            let slice = &text[p_start..p_end];
            let bytes = slice.as_bytes();
            let may_have_atomic = bytes.iter().any(|&b| b == 0xE2 || b == 0xF0);
            if !may_have_atomic || !slice.chars().any(atomic_symbol) {
                count += bpe.count_piece_cached(bytes, cache.as_deref_mut());
                return true;
            }
            spans.clear();
            bpe.push_piece_spans(p_start, bytes, &mut spans);
            count += spans.len();
            for r in &spans {
                if !text.is_char_boundary(r.end) {
                    let start = text.floor_char_boundary(r.end);
                    if text[start..].chars().next().is_some_and(atomic_symbol) {
                        count -= 1;
                    }
                }
            }
            true
        });
        count
    })
}

fn ordinary_count(text: &str) -> Result<usize, crate::Error> {
    let bpe = bpe::o200k_base_singleton()?;
    if memchr::memchr2(0xe2, 0xf0, text.as_bytes()).is_none() || !text.chars().any(atomic_symbol) {
        return Ok(bpe.count_ordinary(text));
    }
    #[cfg(feature = "parallel")]
    if let Some(_permit) = crate::backends::split_permit(text.len()) {
        use rayon::prelude::*;
        let splits =
            bpe::find_safe_bpe_splits(text, crate::backends::PARALLEL_MIN_CHUNK_BYTES, true);
        if splits.len() >= 3 {
            return Ok((0..splits.len() - 1)
                .into_par_iter()
                .map(|i| ordinary_count_serial(bpe, &text[splits[i]..splits[i + 1]]))
                .sum());
        }
    }
    Ok(ordinary_count_serial(bpe, text))
}

// Every canonical emoji either contains a variation selector (EF B8 8F)
// or starts in U+2300..U+2FFF or an astral range (F0). The same ranges
// cover atomic symbols. A curly apostrophe or full-width comma alone
// should not trigger grapheme segmentation of the whole document.
fn may_have_emoji(text: &str) -> bool {
    let bytes = text.as_bytes();
    memchr::memchr3_iter(0xe2, 0xef, 0xf0, bytes).any(|i| match bytes[i] {
        0xe2 => bytes[i + 1] >= 0x8c,
        0xef => bytes[i + 1] == 0xb8,
        _ => true,
    })
}

/// Count supported emoji clusters and preserve the surrounding text's BPE
/// boundaries except inside mathematical alphanumerics and box-drawing glyphs.
pub(crate) fn count(text: &str) -> Result<u64, crate::Error> {
    if !may_have_emoji(text) {
        return Ok(bpe::o200k_base_singleton()?.count_ordinary(text) as u64);
    }
    let mut end_of_last_emoji = 0;
    let mut tokens = 0;
    for (start, cluster) in text.grapheme_indices(true) {
        if !cluster.is_ascii() && emojis::get(cluster).is_some_and(|e| e.as_str() == cluster) {
            if start > end_of_last_emoji {
                tokens += ordinary_count(&text[end_of_last_emoji..start])?;
            }
            tokens += 1;
            end_of_last_emoji = start + cluster.len();
        }
    }
    Ok((tokens + ordinary_count(&text[end_of_last_emoji..])?) as u64)
}

/// Count with `o200k_base` special tokens recognized as single tokens around Grok segments.
pub(crate) fn count_with_special_tokens(text: &str) -> Result<u64, crate::Error> {
    bpe::o200k_base_singleton()?.count_with_special_tokens_using(text, count)
}

fn push_ordinary_spans(
    bpe: &CoreBPE,
    text: &str,
    base: usize,
    out: &mut Vec<std::ops::Range<usize>>,
) {
    if memchr::memchr2(0xe2, 0xf0, text.as_bytes()).is_none() || !text.chars().any(atomic_symbol) {
        bpe.for_each_piece(text, |p_start, p_end| {
            bpe.push_piece_spans(base + p_start, &text.as_bytes()[p_start..p_end], out);
            true
        });
        return;
    }
    let mut piece_spans = Vec::new();
    bpe.for_each_piece(text, |p_start, p_end| {
        let slice = &text[p_start..p_end];
        let bytes = slice.as_bytes();
        let may_have_atomic = bytes.iter().any(|&b| b == 0xE2 || b == 0xF0);
        if !may_have_atomic || !slice.chars().any(atomic_symbol) {
            bpe.push_piece_spans(base + p_start, bytes, out);
            return true;
        }
        piece_spans.clear();
        bpe.push_piece_spans(p_start, bytes, &mut piece_spans);
        let mut merge_next = false;
        for r in &piece_spans {
            let abs = base + r.start..base + r.end;
            if merge_next {
                if let Some(last) = out.last_mut() {
                    last.end = abs.end;
                } else {
                    out.push(abs);
                }
            } else {
                out.push(abs);
            }
            merge_next = !text.is_char_boundary(r.end) && {
                let start = text.floor_char_boundary(r.end);
                text[start..].chars().next().is_some_and(atomic_symbol)
            };
        }
        true
    });
}

/// Exact UTF-8 byte spans for Grok Unicode (matching [`count`] 1:1 on emoji and atomic symbols).
pub(crate) fn token_spans_into(
    text: &str,
    out: &mut Vec<std::ops::Range<usize>>,
) -> Result<(), crate::Error> {
    out.clear();
    if text.is_empty() {
        return Ok(());
    }
    let bpe = bpe::o200k_base_singleton()?;
    if !may_have_emoji(text) {
        bpe.token_spans_into(text, out);
        return Ok(());
    }
    let mut end_of_last_emoji = 0;
    for (start, cluster) in text.grapheme_indices(true) {
        if !cluster.is_ascii() && emojis::get(cluster).is_some_and(|e| e.as_str() == cluster) {
            if start > end_of_last_emoji {
                push_ordinary_spans(bpe, &text[end_of_last_emoji..start], end_of_last_emoji, out);
            }
            out.push(start..start + cluster.len());
            end_of_last_emoji = start + cluster.len();
        }
    }
    if end_of_last_emoji < text.len() {
        push_ordinary_spans(bpe, &text[end_of_last_emoji..], end_of_last_emoji, out);
    }
    Ok(())
}

#[derive(serde::Deserialize)]
struct GrokFile {
    regular_tokens: Vec<GrokEntry>,
}

#[derive(serde::Deserialize)]
struct GrokEntry {
    bytes: Vec<u8>,
    token: u32,
}

pub(crate) fn word_ranks(bytes: &[u8]) -> Result<CoreBPE, crate::Error> {
    if let Some((arena, spans)) = crate::backends::hf_json::parse_grok_word_ranks(bytes)
        && let Ok(bpe) =
            CoreBPE::from_unique_arena_spans(&arena, &spans, Default::default(), "(?s).+")
    {
        return Ok(bpe);
    }
    let file: GrokFile =
        serde_json::from_slice(bytes).map_err(|e| crate::Error::Artifact(e.to_string()))?;
    // Only these byte sequences can participate in a merge inside an ASCII word.
    let ranks = file
        .regular_tokens
        .into_iter()
        .filter(|e| {
            e.bytes
                .iter()
                .all(|b| b.is_ascii_alphabetic() || *b == b' ')
        })
        .map(|e| (e.bytes, e.token))
        .collect();
    CoreBPE::new(ranks, Default::default(), "(?s).+")
}

fn count_with_word_ranks_serial(words: &CoreBPE, generic: &CoreBPE, text: &str) -> u64 {
    // Keys routed to `words` (`[optional ' '] + [A-Za-z]+`) and `generic` (everything else)
    // are strictly disjoint, so one hoisted `MergeCache` serves both without collisions.
    bpe::MergeCache::with_for_len(text.len(), |mut cache| {
        let mut tokens = 0u64;
        generic.for_each_piece(text, |start, end| {
            let piece = &text[start..end];
            let word = piece.strip_prefix(' ').unwrap_or(piece);
            let encoder = if !word.is_empty() && word.bytes().all(|b| b.is_ascii_alphabetic()) {
                words
            } else {
                generic
            };
            tokens += encoder.count_piece_cached(piece.as_bytes(), cache.as_deref_mut()) as u64;
            true
        });
        tokens
    })
}

/// Public Grok 4.20 and 4.3 streams support Grok 2 ranks within ASCII words.
/// Uses `o200k_base`'s verified linear scanner (zero `fancy_regex` backtracking) to partition
/// pieces and scores ASCII words with Grok 2 ranks directly via `count_piece`.
pub(crate) fn count_with_word_ranks(words: &CoreBPE, text: &str) -> Result<u64, crate::Error> {
    let generic = bpe::o200k_base_singleton()?;
    #[cfg(feature = "parallel")]
    if let Some(_permit) = crate::backends::split_permit(text.len()) {
        use rayon::prelude::*;
        let splits =
            bpe::find_safe_bpe_splits(text, crate::backends::PARALLEL_MIN_CHUNK_BYTES, true);
        if splits.len() >= 3 {
            return Ok((0..splits.len() - 1)
                .into_par_iter()
                .map(|i| {
                    count_with_word_ranks_serial(words, generic, &text[splits[i]..splits[i + 1]])
                })
                .sum());
        }
    }
    Ok(count_with_word_ranks_serial(words, generic, text))
}

/// Exact UTF-8 byte spans for Grok 4.20 / 4.3 (`GrokWords`), reusing `out`.
pub(crate) fn token_spans_with_word_ranks_into(
    words: &CoreBPE,
    text: &str,
    out: &mut Vec<std::ops::Range<usize>>,
) -> Result<(), crate::Error> {
    out.clear();
    if text.is_empty() {
        return Ok(());
    }
    let generic = bpe::o200k_base_singleton()?;
    generic.for_each_piece(text, |start, end| {
        let piece = &text[start..end];
        let word = piece.strip_prefix(' ').unwrap_or(piece);
        let encoder = if !word.is_empty() && word.bytes().all(|b| b.is_ascii_alphabetic()) {
            words
        } else {
            generic
        };
        encoder.push_piece_spans(start, piece.as_bytes(), out);
        true
    });
    Ok(())
}

#[test]
fn emoji_gate_covers_the_entire_canonical_table_and_atomic_symbols() {
    for emoji in emojis::iter() {
        assert!(may_have_emoji(emoji.as_str()), "{emoji:?}");
    }
    for ch in char::MIN..=char::MAX {
        if atomic_symbol(ch) {
            assert!(may_have_emoji(ch.encode_utf8(&mut [0; 4])));
        }
    }
    assert!(!may_have_emoji("Latin 123 日本語 العربية русский"));
    assert!(!may_have_emoji("“It’s €20”—中文，한국어！"));
    // Selectors make these canonical even though their first bytes
    // are intentionally ignored by the gate.
    assert!(may_have_emoji("‼️"));
    assert!(may_have_emoji("1️⃣"));
}

#[cfg(all(test, feature = "bundled-openai"))]
#[test]
fn grok_unicode_token_spans_match_count_with_emojis_and_atomic_symbols() {
    for text in [
        "",
        "hello world",
        "1️⃣ 👨‍👩‍👧‍👦 🇺🇸 𝐀𝐁𝐂 ┌─┐│└─┘ café 日本語",
        "    let x = \"𝐀𝐁 ┌─┐ 1️⃣\";\n    let y = 42;\n",
    ] {
        let mut spans = Vec::new();
        token_spans_into(text, &mut spans).unwrap();
        assert_eq!(spans.len() as u64, count(text).unwrap(), "{text:?}");
        if text.is_empty() {
            assert!(spans.is_empty());
        } else {
            assert_eq!(spans.first().map(|r| r.start), Some(0));
            assert_eq!(spans.last().map(|r| r.end), Some(text.len()));
            assert!(spans.windows(2).all(|w| w[0].end == w[1].start));
        }
    }
}
