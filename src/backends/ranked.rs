//! Local raw-text BPEs with provider-published ranks and pre-tokenization rules.
use crate::backends::bpe::CoreBPE;
use crate::{Artifact, Error};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde::Deserialize;

#[derive(Deserialize)]
struct Tekken {
    config: TekkenConfig,
    vocab: Vec<TekkenEntry>,
    #[serde(default)]
    special_tokens: Vec<TekkenSpecial>,
}

#[derive(Deserialize)]
struct TekkenSpecial {
    rank: u32,
    token_str: Option<String>,
}

#[derive(Deserialize)]
struct TekkenConfig {
    default_vocab_size: usize,
    default_num_special_tokens: usize,
    pattern: String,
}

#[derive(Deserialize)]
struct TekkenEntry {
    rank: u32,
    token_bytes: String,
}

type Ranks = std::collections::HashMap<Vec<u8>, u32>;

fn insert(ranks: &mut Ranks, token: &str, rank: u32) -> Result<(), Error> {
    let bytes = STANDARD
        .decode(token)
        .map_err(|e| Error::Artifact(e.to_string()))?;
    if bytes.is_empty() || ranks.insert(bytes, rank).is_some() {
        return Err(Error::Artifact("empty or duplicate ranked token".into()));
    }
    Ok(())
}

pub(crate) fn load(bytes: &[u8], pin: &Artifact) -> Result<CoreBPE, Error> {
    let mut ranks = Ranks::default();
    let mut specials = std::collections::HashMap::default();
    let pattern = if pin.format.as_deref() == Some("tekken") {
        let file: Tekken =
            serde_json::from_slice(bytes).map_err(|e| Error::Artifact(e.to_string()))?;
        let count = file
            .config
            .default_vocab_size
            .checked_sub(file.config.default_num_special_tokens)
            .ok_or_else(|| Error::Artifact("invalid Tekken vocabulary size".into()))?;
        let active = file
            .vocab
            .get(..count)
            .ok_or_else(|| Error::Artifact("truncated Tekken vocabulary".into()))?;
        for (index, token) in active.iter().enumerate() {
            if index != token.rank as usize {
                return Err(Error::Artifact("out-of-order Tekken ranks".into()));
            }
            insert(&mut ranks, &token.token_bytes, token.rank)?;
        }
        for sp in file.special_tokens {
            if let Some(tok) = sp.token_str
                && !tok.is_empty()
            {
                specials.insert(tok, sp.rank);
            }
        }
        file.config.pattern
    } else {
        let text = std::str::from_utf8(bytes).map_err(|e| Error::Artifact(e.to_string()))?;
        for line in text.lines() {
            if line.is_empty() {
                continue;
            }
            let (token, rank) = line
                .split_once(' ')
                .ok_or_else(|| Error::Artifact("invalid BPE rank line".into()))?;
            let rank = rank
                .parse()
                .map_err(|_| Error::Artifact("invalid BPE rank".into()))?;
            insert(&mut ranks, token, rank)?;
        }
        pin.pattern
            .clone()
            .ok_or_else(|| Error::Artifact("missing BPE pattern".into()))?
    };
    if pin.chunking.as_deref() == Some("dashscope") {
        let markers = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"];
        for (i, marker) in markers
            .into_iter()
            .map(str::to_owned)
            .chain((0..205).map(|i| format!("<|extra_{i}|>")))
            .enumerate()
        {
            specials.insert(marker, 151_643 + i as u32);
        }
    }
    CoreBPE::new(ranks, specials, &pattern)
}

const KIMI_RUN: usize = 25_000;
const KIMI_WINDOW: usize = 400_000;

fn kimi_whitespace(ch: char) -> bool {
    // Python str.isspace additionally includes these four C0 controls.
    ch.is_whitespace() || ('\u{001c}'..='\u{001f}').contains(&ch)
}

/// A run of 25k scalars spans at least 25k bytes and therefore contains an
/// entire aligned 12.5k-byte block. Finding both classes within every full
/// block rules this out. Only probe a short prefix of each block. A missed
/// transition falls back to the full scanner, never an estimated boundary.
fn kimi_single_chunk(text: &str) -> bool {
    const BLOCK: usize = KIMI_RUN / 2;
    text.len() < KIMI_RUN
        || (text.len() <= KIMI_WINDOW
            && (0..text.len() / BLOCK).all(|i| {
                let start = i * BLOCK;
                let probe =
                    &text[text.ceil_char_boundary(start)..text.floor_char_boundary(start + 64)];
                probe.chars().any(kimi_whitespace) && probe.chars().any(|ch| !kimi_whitespace(ch))
            }))
}

/// Single-pass prefix hint for Kimi K2/K2.5/K3.
pub(crate) fn kimi_budget_prefix_hint(bpe: &CoreBPE, text: &str, budget: u64) -> crate::PrefixHint {
    if text.is_empty() {
        return crate::PrefixHint::Fits(0);
    }
    if budget == 0 {
        return crate::PrefixHint::Exceeded {
            cut: 0,
            tokens_at_cut: Some(0),
        };
    }
    if text.len() < KIMI_RUN {
        return bpe.budget_prefix_hint(text, budget);
    }
    let mut tokens = 0u64;
    let mut start = 0usize;
    let mut window = 0usize;
    let mut run = 0usize;
    let mut last_space = false;
    let step_chunk = |s: usize, e: usize, tokens: &mut u64| -> Option<crate::PrefixHint> {
        let rem = budget - *tokens;
        match bpe.budget_prefix_hint(&text[s..e], rem) {
            crate::PrefixHint::Fits(ct) => {
                *tokens += ct;
                None
            }
            crate::PrefixHint::Exceeded { cut, .. } => Some(crate::PrefixHint::Exceeded {
                cut: s + cut,
                tokens_at_cut: None,
            }),
            crate::PrefixHint::Aborted { cut, .. } => Some(crate::PrefixHint::Aborted {
                cut: s + cut,
                tokens_at_cut: None,
            }),
        }
    };
    if kimi_single_chunk(text) {
        return step_chunk(0, text.len(), &mut tokens).unwrap_or(crate::PrefixHint::Fits(tokens));
    }
    if text.is_ascii() {
        for (pos, &b) in text.as_bytes().iter().enumerate() {
            let space = matches!(b, b' ' | 0x09..=0x0d | 0x1c..=0x1f);
            if window == KIMI_WINDOW || (run == KIMI_RUN && space == last_space) {
                if let Some(hint) = step_chunk(start, pos, &mut tokens) {
                    return hint;
                }
                start = pos;
                run = 0;
                if window == KIMI_WINDOW {
                    window = 0;
                }
            }
            if space != last_space {
                run = 0;
            }
            last_space = space;
            run += 1;
            window += 1;
        }
    } else {
        for (pos, ch) in text.char_indices() {
            let space = kimi_whitespace(ch);
            if window == KIMI_WINDOW || (run == KIMI_RUN && space == last_space) {
                if let Some(hint) = step_chunk(start, pos, &mut tokens) {
                    return hint;
                }
                start = pos;
                run = 0;
                if window == KIMI_WINDOW {
                    window = 0;
                }
            }
            if space != last_space {
                run = 0;
            }
            last_space = space;
            run += 1;
            window += 1;
        }
    }
    if start < text.len()
        && let Some(hint) = step_chunk(start, text.len(), &mut tokens)
    {
        return hint;
    }
    crate::PrefixHint::Fits(tokens)
}

const DASHSCOPE_WINDOW: usize = 100_000;

// A newline belongs to the next piece. In ASCII, byte and scalar offsets
// coincide, so the last newline at or before the limit is exactly where the
// greedy packer breaks. A line longer than the limit splits at the limit.
fn ascii_windows(bytes: &[u8], limit: usize) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
    let mut start = 0;
    std::iter::from_fn(move || {
        if start == bytes.len() {
            return None;
        }
        let end = if bytes.len() - start <= limit {
            bytes.len()
        } else {
            memchr::memrchr(b'\n', &bytes[start + 1..=start + limit])
                .map_or(start + limit, |offset| start + 1 + offset)
        };
        let range = start..end;
        start = end;
        Some(range)
    })
}

/// A prefix longer than every possible sequence of `budget` ordinary tokens.
/// ASCII whitespace starts a new normalization segment. Nothing after it can
/// rewrite earlier bytes or complete a registered marker across that boundary.
fn dashscope_overflow_prefix<'a>(bpe: &CoreBPE, text: &'a str, budget: u64) -> Option<&'a str> {
    use unicode_normalization::IsNormalized;

    let reach = usize::try_from(budget.checked_mul(bpe.max_ordinary_token_bytes())?).ok()?;
    let end = reach.checked_add(1)?;
    let trailing = text.as_bytes().get(end..)?;
    let skip = trailing
        .iter()
        .take(128)
        .position(u8::is_ascii_whitespace)?;
    let prefix = &text[..end + skip];
    if prefix.contains("<|")
        || (!prefix.is_ascii() && super::quick_nfc(prefix) != IsNormalized::Yes)
    {
        return None;
    }
    Some(prefix)
}

/// Single-pass DashScope hint, including short budgets on mixed UTF-8 documents.
pub(crate) fn dashscope_budget_prefix_hint(
    bpe: &CoreBPE,
    text: &str,
    budget: u64,
) -> Option<crate::PrefixHint> {
    if text.is_empty() {
        return Some(crate::PrefixHint::Fits(0));
    }
    if budget == 0 {
        return Some(crate::PrefixHint::Exceeded {
            cut: 0,
            tokens_at_cut: Some(0),
        });
    }
    if let Some(prefix) = dashscope_overflow_prefix(bpe, text, budget) {
        // The byte bound proves overflow even when splitting into encoder
        // windows changes a piece. Use the scan only to suggest a cut. The
        // caller independently counts it with the full DashScope rules.
        match bpe.budget_prefix_hint(prefix, budget) {
            crate::PrefixHint::Exceeded { cut, .. } | crate::PrefixHint::Aborted { cut, .. } => {
                return Some(crate::PrefixHint::Exceeded {
                    cut,
                    tokens_at_cut: None,
                });
            }
            crate::PrefixHint::Fits(_) => {}
        }
    }
    if !text.is_ascii() {
        return None;
    }
    let mut tokens = 0u64;
    let ordinary = |s: usize, e: usize, tokens: &mut u64| -> Option<crate::PrefixHint> {
        let rem = budget - *tokens;
        match bpe.budget_prefix_hint(&text[s..e], rem) {
            crate::PrefixHint::Fits(ct) => {
                *tokens += ct;
                None
            }
            crate::PrefixHint::Exceeded { cut, .. } => Some(crate::PrefixHint::Exceeded {
                cut: s + cut,
                tokens_at_cut: None,
            }),
            crate::PrefixHint::Aborted { cut, .. } => Some(crate::PrefixHint::Aborted {
                cut: s + cut,
                tokens_at_cut: None,
            }),
        }
    };
    // Match specials within each encoder window, exactly as dashscope_count_inner
    // does. Keep ordinary BPE's early exit, including between adjacent markers.
    let step = |start: usize, end: usize, tokens: &mut u64| {
        let window = &text[start..end];
        let mut pos = start;
        // Before the first marker, every byte belongs to an ordinary token.
        // If its start is past this bound, the ordinary prefix alone is over
        // budget. Include both introducer bytes for a marker at the bound.
        let reach = (budget - *tokens)
            .saturating_mul(bpe.max_ordinary_token_bytes())
            .saturating_add(2)
            .min(window.len() as u64) as usize;
        if memchr::memmem::find(&window.as_bytes()[..reach], b"<|").is_some()
            && let Some(matcher) = bpe.special_matcher()
        {
            for m in matcher.find_iter(window) {
                let marker = start + m.start();
                if pos < marker
                    && let Some(hint) = ordinary(pos, marker, tokens)
                {
                    return Some(hint);
                }
                if *tokens == budget {
                    return Some(crate::PrefixHint::Exceeded {
                        cut: marker,
                        tokens_at_cut: None,
                    });
                }
                *tokens += 1;
                pos = start + m.end();
            }
        }
        ordinary(pos, end, tokens)
    };
    for range in ascii_windows(text.as_bytes(), DASHSCOPE_WINDOW) {
        if let Some(hint) = step(range.start, range.end, &mut tokens) {
            return Some(hint);
        }
    }
    Some(crate::PrefixHint::Fits(tokens))
}

/// Moonshot's text encoder resets every 400k Unicode scalars and after each
/// 25k consecutive whitespace or non-whitespace scalars within that window.
pub(crate) fn kimi_count(bpe: &CoreBPE, text: &str) -> usize {
    if kimi_single_chunk(text) {
        return bpe.count_ordinary(text);
    }
    let ranges = kimi_chunk_ranges(text);
    #[cfg(feature = "parallel")]
    if ranges.len() >= 2 && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        return ranges
            .into_par_iter()
            .map(|(s, e)| bpe.count_ordinary_serial(&text[s..e]))
            .sum();
    }
    ranges
        .into_iter()
        .map(|(s, e)| bpe.count_ordinary(&text[s..e]))
        .sum()
}

fn kimi_chunk_ranges(text: &str) -> Vec<(usize, usize)> {
    if text.is_ascii() {
        let bytes = text.as_bytes();
        let mut ranges = Vec::with_capacity(bytes.len() / KIMI_WINDOW + 1);
        let mut start = 0usize;
        let mut window = 0usize;
        let mut run = 0usize;
        let mut last_space = false;
        for (pos, &b) in bytes.iter().enumerate() {
            // Python str.isspace on ASCII: \t \n \x0b \x0c \r \x1c..\x1f ' '
            let space = matches!(b, b' ' | 0x09..=0x0d | 0x1c..=0x1f);
            if window == KIMI_WINDOW || (run == KIMI_RUN && space == last_space) {
                ranges.push((start, pos));
                start = pos;
                run = 0;
                if window == KIMI_WINDOW {
                    window = 0;
                }
            }
            if space != last_space {
                run = 0;
            }
            last_space = space;
            run += 1;
            window += 1;
        }
        ranges.push((start, bytes.len()));
        return ranges;
    }
    let mut ranges = Vec::with_capacity(text.len() / KIMI_WINDOW + 1);
    let mut start = 0;
    let mut window = 0;
    let mut run = 0;
    let mut last_space = false;
    for (pos, ch) in text.char_indices() {
        let space = kimi_whitespace(ch);
        if window == KIMI_WINDOW || (run == KIMI_RUN && space == last_space) {
            ranges.push((start, pos));
            start = pos;
            run = 0;
            if window == KIMI_WINDOW {
                window = 0;
            }
        }
        if space != last_space {
            run = 0;
        }
        last_space = space;
        run += 1;
        window += 1;
    }
    ranges.push((start, text.len()));
    ranges
}

fn kimi_chunks(text: &str, count_piece: impl Fn(&str) -> usize) -> usize {
    if kimi_single_chunk(text) {
        return count_piece(text);
    }
    kimi_chunk_ranges(text)
        .into_iter()
        .map(|(s, e)| count_piece(&text[s..e]))
        .sum()
}

// Transformers first isolates the configured added tokens. The K2 tokenizer then
// recognizes any remaining reserved spellings *inside* each bounded tiktoken chunk.
pub(crate) fn kimi_k2_message_content(bpe: &CoreBPE, text: &str) -> usize {
    use std::{collections::BTreeMap, sync::LazyLock};
    static CONTROLS: LazyLock<BTreeMap<u32, String>> = LazyLock::new(|| {
        serde_json::from_str(include_str!("../../data/kimi_k2_controls.json"))
            .expect("Kimi K2 controls")
    });
    static NAMED: LazyLock<regex::Regex> = LazyLock::new(|| {
        let pattern = CONTROLS
            .values()
            .map(|s| regex::escape(s))
            .collect::<Vec<_>>()
            .join("|");
        regex::Regex::new(&pattern).expect("Kimi named controls")
    });
    static RESERVED: LazyLock<regex::Regex> = LazyLock::new(|| {
        let pattern = (163584..163840)
            .filter(|id| !CONTROLS.contains_key(id))
            .map(|id| format!("<\\|reserved_token_{id}\\|>"))
            .collect::<Vec<_>>()
            .join("|");
        regex::Regex::new(&pattern).expect("Kimi unnamed controls")
    });
    fn with_controls(
        text: &str,
        controls: &regex::Regex,
        ordinary: impl Fn(&str) -> usize,
    ) -> usize {
        let mut total = 0;
        let mut last = 0;
        for token in controls.find_iter(text) {
            total += ordinary(&text[last..token.start()]) + 1;
            last = token.end();
        }
        total + ordinary(&text[last..])
    }
    with_controls(text, &NAMED, |segment| {
        kimi_chunks(segment, |chunk| {
            if chunk.contains("<|reserved_token_") {
                with_controls(chunk, &RESERVED, |ordinary| bpe.count_ordinary(ordinary))
            } else {
                bpe.count_ordinary(chunk)
            }
        })
    })
}

/// Replicate the local DashScope encoder: NFC first, then pack newline-led
/// pieces into windows of at most 100,000 Unicode scalars. A single long
/// line is itself split into pieces at that limit.
pub(crate) fn dashscope_count(bpe: &CoreBPE, text: &str) -> usize {
    dashscope_count_inner(bpe, text, true)
}

/// DashScope counting treating registered special tokens as ordinary literal text.
pub(crate) fn dashscope_count_ordinary(bpe: &CoreBPE, text: &str) -> usize {
    dashscope_count_inner(bpe, text, false)
}

/// The encoder normalizes *before* packing windows. An edit can move any later
/// boundary, including one inside a special token. Recount needs the same layout.
/// An empty window list means the whole document is one window.
pub(crate) fn dashscope_layout(
    text: &str,
) -> (std::borrow::Cow<'_, str>, Vec<std::ops::Range<usize>>) {
    use std::borrow::Cow;
    use unicode_normalization::{IsNormalized, UnicodeNormalization};

    let ascii = text.is_ascii();
    let text = if !ascii && super::quick_nfc(text) != IsNormalized::Yes {
        Cow::Owned(super::collect_nfc(text, |s| s.nfc()))
    } else {
        Cow::Borrowed(text)
    };
    let windows = if text.len() <= DASHSCOPE_WINDOW {
        Vec::new()
    } else if ascii {
        ascii_windows(text.as_bytes(), DASHSCOPE_WINDOW).collect()
    } else {
        scalar_windows(&text, DASHSCOPE_WINDOW)
    };
    (text, windows)
}

fn dashscope_count_inner(bpe: &CoreBPE, text: &str, allow_special: bool) -> usize {
    let (text, windows) = dashscope_layout(text);
    let count = |s: &str| {
        if allow_special && s.contains("<|") {
            bpe.count_with_special_tokens(s)
        } else {
            bpe.count_ordinary(s)
        }
    };
    if windows.len() < 2 {
        return count(&text);
    }
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        windows.par_iter().map(|r| count(&text[r.clone()])).sum()
    }
    #[cfg(not(feature = "parallel"))]
    windows.iter().map(|r| count(&text[r.clone()])).sum()
}

fn scalar_windows(text: &str, limit: usize) -> Vec<std::ops::Range<usize>> {
    let mut windows: Vec<std::ops::Range<usize>> = Vec::new();
    let mut window_start = 0;
    let mut window_len = 0;
    let mut add_piece = |start, len| {
        if window_len + len > limit {
            windows.push(window_start..start);
            window_start = start;
            window_len = 0;
        }
        window_len += len;
    };
    let mut piece_start = 0;
    let mut piece_len = 0;
    for (i, ch) in text.char_indices() {
        if ch == '\n' || piece_len == limit {
            add_piece(piece_start, piece_len);
            piece_start = i;
            piece_len = 0;
        }
        piece_len += 1;
    }
    add_piece(piece_start, piece_len);
    windows.push(window_start..text.len());
    windows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kimi_single_chunk_only_skips_provably_unbroken_ranges() {
        for text in [
            "a ".repeat(KIMI_WINDOW / 2),
            "한글 🙂\u{1f}a".repeat(23_000),
            "בּ\u{a0}x".repeat(7_000),
        ] {
            assert!(kimi_single_chunk(&text));
            assert_eq!(kimi_chunk_ranges(&text), [(0, text.len())]);
        }
        assert!(!kimi_single_chunk(&"a ".repeat(KIMI_WINDOW / 2 + 1)));
        let prefix = "a ".repeat(KIMI_RUN / 2);
        for start in [0, 1, KIMI_RUN / 2 - 1, KIMI_RUN / 2, KIMI_RUN - 1] {
            for run in ["x", " ", "\u{1c}", "\u{a0}", " \u{1c}", "⚡"] {
                let text = format!("{}{}x ", &prefix[..start], run.repeat(KIMI_RUN + 1));
                assert!(!kimi_single_chunk(&text));
                assert!(kimi_chunk_ranges(&text).len() >= 2);
            }
        }
    }

    #[test]
    fn overflow_proof_needs_a_stable_ordinary_prefix() {
        let bpe = CoreBPE::new(
            [(b"ab".to_vec(), 0)].into(),
            [("<|marker|>".into(), 1)].into(),
            crate::backends::bpe::GPT2_BYTELEVEL_PAT_STR,
        )
        .unwrap();
        // The byte bound can land in the middle of a scalar.
        assert_eq!(dashscope_overflow_prefix(&bpe, "abé tail", 1), Some("abé"));
        assert_eq!(dashscope_overflow_prefix(&bpe, "abc tailé", 1), Some("abc"));
        for text in ["ab ", "abe\u{301} end", "<|marker|> end", "abc"] {
            assert_eq!(dashscope_overflow_prefix(&bpe, text, 1), None);
        }
        assert_eq!(dashscope_overflow_prefix(&bpe, "abc tail", u64::MAX), None);
    }

    #[test]
    fn ascii_windows_match_scalar_packing() {
        // Every placement of leading, trailing, adjacent and internal newlines.
        for mask in 0..4096 {
            let text: String = (0..12)
                .map(|i| if mask & (1 << i) == 0 { 'x' } else { '\n' })
                .collect();
            for limit in 1..=12 {
                assert_eq!(
                    ascii_windows(text.as_bytes(), limit).collect::<Vec<_>>(),
                    scalar_windows(&text, limit),
                    "{text:?} at {limit}"
                );
            }
        }
    }
}
