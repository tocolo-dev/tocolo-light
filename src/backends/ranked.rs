//! Local raw-text BPEs with provider-published ranks and pre-tokenization rules.
use crate::backends::bpe::CoreBPE;
use crate::{Artifact, Error};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde::Deserialize;

#[derive(Deserialize)]
struct TekkenMeta {
    config: TekkenConfig,
    #[serde(default)]
    special_tokens: Vec<TekkenSpecial>,
}

#[derive(Deserialize)]
struct Tekken<'a> {
    config: TekkenConfig,
    #[serde(borrow)]
    vocab: Vec<TekkenEntry<'a>>,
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
struct TekkenEntry<'a> {
    rank: u32,
    #[serde(borrow)]
    token_bytes: crate::backends::hf_bpe::BorrowedStr<'a>,
}

fn push_decoded(
    arena: &mut Vec<u8>,
    spans: &mut Vec<(u32, u32, u32)>,
    token: &str,
    rank: u32,
) -> Result<(), Error> {
    let start = arena.len();
    STANDARD
        .decode_vec(token.as_bytes(), arena)
        .map_err(|e| Error::Artifact(e.to_string()))?;
    let end = arena.len();
    if end == start {
        return Err(Error::Artifact("empty or duplicate ranked token".into()));
    }
    let start_u32 = u32::try_from(start)
        .map_err(|_| Error::Artifact("BPE vocabulary arena exceeds 4 GiB".into()))?;
    let end_u32 = u32::try_from(end)
        .map_err(|_| Error::Artifact("BPE vocabulary arena exceeds 4 GiB".into()))?;
    spans.push((start_u32, end_u32, rank));
    Ok(())
}

pub(crate) fn load(bytes: &[u8], pin: &Artifact) -> Result<CoreBPE, Error> {
    let mut arena = Vec::new();
    let mut spans: Vec<(u32, u32, u32)> = Vec::new();
    let mut specials = std::collections::HashMap::default();
    let pattern = if pin.format.as_deref() == Some("tekken") {
        let fast = if let Some((meta_json, vocab_raw)) =
            crate::backends::hf_json::extract_tekken_sections(bytes)
            && let Ok(meta) = serde_json::from_slice::<TekkenMeta>(&meta_json)
            && let Some(count) = meta
                .config
                .default_vocab_size
                .checked_sub(meta.config.default_num_special_tokens)
            && let Some((fast_arena, fast_spans)) =
                crate::backends::hf_json::parse_tekken_vocab(vocab_raw, count)
        {
            Some((meta, fast_arena, fast_spans))
        } else {
            None
        };
        if let Some((meta, fast_arena, fast_spans)) = fast {
            arena = fast_arena;
            spans = fast_spans;
            for sp in meta.special_tokens {
                if let Some(tok) = sp.token_str
                    && !tok.is_empty()
                {
                    specials.insert(tok, sp.rank);
                }
            }
            meta.config.pattern
        } else {
            arena.reserve((bytes.len() / 3).min(64 * 1024 * 1024));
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
            spans.reserve(active.len());
            for (index, token) in active.iter().enumerate() {
                if index != token.rank as usize {
                    return Err(Error::Artifact("out-of-order Tekken ranks".into()));
                }
                push_decoded(
                    &mut arena,
                    &mut spans,
                    token.token_bytes.0.as_ref(),
                    token.rank,
                )?;
            }
            for sp in file.special_tokens {
                if let Some(tok) = sp.token_str
                    && !tok.is_empty()
                {
                    specials.insert(tok, sp.rank);
                }
            }
            file.config.pattern
        }
    } else {
        let text = std::str::from_utf8(bytes).map_err(|e| Error::Artifact(e.to_string()))?;
        #[cfg(feature = "parallel")]
        let used_par = if bytes.len() >= 262_144 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            let threads = rayon::current_num_threads().min(16);
            let target = (bytes.len() / threads).max(65_536);
            let mut cuts = Vec::with_capacity(threads + 1);
            cuts.push(0usize);
            let mut cursor = target;
            while cursor < bytes.len() {
                if let Some(rel) = memchr::memchr(b'\n', &bytes[cursor..]) {
                    let cut = cursor + rel + 1;
                    cuts.push(cut);
                    cursor = cut + target;
                } else {
                    break;
                }
            }
            if *cuts.last().unwrap() < bytes.len() {
                cuts.push(bytes.len());
            }
            if cuts.len() >= 3 {
                type ChunkRes = Result<(Vec<u8>, Vec<(u32, u32, u32)>), Error>;
                let chunks: Vec<ChunkRes> = (0..cuts.len() - 1)
                    .into_par_iter()
                    .map(|c| {
                        let sub = &text[cuts[c]..cuts[c + 1]];
                        let mut la = Vec::with_capacity(sub.len() / 2);
                        let mut ls = Vec::with_capacity((sub.len() / 16).max(16));
                        for line in sub.lines() {
                            if line.is_empty() {
                                continue;
                            }
                            let (token, rank) = line
                                .split_once(' ')
                                .ok_or_else(|| Error::Artifact("invalid BPE rank line".into()))?;
                            let rank = rank
                                .parse()
                                .map_err(|_| Error::Artifact("invalid BPE rank".into()))?;
                            push_decoded(&mut la, &mut ls, token, rank)?;
                        }
                        Ok((la, ls))
                    })
                    .collect();
                let mut total_a = 0usize;
                let mut total_s = 0usize;
                let mut ok_chunks = Vec::with_capacity(chunks.len());
                for ch in chunks {
                    let (la, ls) = ch?;
                    total_a += la.len();
                    total_s += ls.len();
                    ok_chunks.push((la, ls));
                }
                arena.reserve(total_a);
                spans.reserve(total_s);
                for (la, ls) in ok_chunks {
                    let off = u32::try_from(arena.len()).map_err(|_| {
                        Error::Artifact("BPE vocabulary arena exceeds 4 GiB".into())
                    })?;
                    arena.extend_from_slice(&la);
                    for (s, e, r) in ls {
                        spans.push((
                            s.checked_add(off).ok_or_else(|| {
                                Error::Artifact("BPE vocabulary arena exceeds 4 GiB".into())
                            })?,
                            e.checked_add(off).ok_or_else(|| {
                                Error::Artifact("BPE vocabulary arena exceeds 4 GiB".into())
                            })?,
                            r,
                        ));
                    }
                }
                true
            } else {
                false
            }
        } else {
            false
        };
        #[cfg(not(feature = "parallel"))]
        let used_par = false;
        if !used_par {
            arena.reserve((bytes.len() / 3).min(64 * 1024 * 1024));
            spans.reserve((bytes.len() / 16).min(262_144));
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
                push_decoded(&mut arena, &mut spans, token, rank)?;
            }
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
    CoreBPE::from_unique_arena_spans(&arena, &spans, specials, &pattern)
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
pub(crate) fn kimi_single_chunk(text: &str) -> bool {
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

/// Exact incremental window/run tracker for [`Engine::Kimi`] streaming.
#[derive(Clone, Copy, Default)]
pub(crate) struct KimiStreamState {
    window: usize,
    run: usize,
    last_space: bool,
}

impl KimiStreamState {
    /// True when `buf_len` bytes cannot possibly trigger a Kimi 400k window or 25k run reset
    /// (with an optional safety margin before the hard boundary).
    #[inline]
    pub(crate) fn safe_for_seam(self, buf_len: usize, margin: usize) -> bool {
        self.window.saturating_add(buf_len).saturating_add(margin) < KIMI_WINDOW
            && self.run.saturating_add(buf_len).saturating_add(margin) < KIMI_RUN
    }

    /// True when `buf_len` bytes could reach or cross a Kimi 400k window or 25k run reset.
    #[inline]
    pub(crate) fn may_hard_split(self, buf_len: usize) -> bool {
        self.window.saturating_add(buf_len) >= KIMI_WINDOW
            || self.run.saturating_add(buf_len) >= KIMI_RUN
    }

    /// Advance across `text`, returning `Some((cut_byte, post_cut_state))` at the first hard Kimi
    /// chunk boundary inside `text` (`cut_byte > 0`), or `None` alongside the updated state if
    /// `text` stays within one Kimi chunk.
    pub(crate) fn step_chunk(mut self, text: &str) -> (Option<usize>, Self) {
        const BLOCK: usize = 128;
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut pos = 0usize;
        while pos < n {
            let safe_skip = (KIMI_WINDOW.saturating_sub(self.window))
                .saturating_sub(1)
                .min((KIMI_RUN.saturating_sub(self.run)).saturating_sub(1))
                .min(4096)
                .min(n - pos);
            if safe_skip >= BLOCK && bytes[pos..pos + BLOCK].is_ascii() {
                let mut skip = BLOCK;
                while skip + BLOCK <= safe_skip && bytes[pos + skip..pos + skip + BLOCK].is_ascii()
                {
                    skip += BLOCK;
                }
                let block = &bytes[pos..pos + skip];
                let end_ws = is_ascii_kimi_ws(block[skip - 1]);
                let mut tail = 1usize;
                while tail < skip && is_ascii_kimi_ws(block[skip - 1 - tail]) == end_ws {
                    tail += 1;
                }
                if tail == skip {
                    self.run = if end_ws == self.last_space {
                        self.run + skip
                    } else {
                        skip
                    };
                } else {
                    self.run = tail;
                }
                self.last_space = end_ws;
                self.window += skip;
                pos += skip;
                continue;
            }
            let step_until = (pos + BLOCK).min(n);
            while pos < step_until {
                let b = bytes[pos];
                let (space, step) = if b < 128 {
                    (is_ascii_kimi_ws(b), 1)
                } else {
                    let ch = text[pos..].chars().next().unwrap();
                    (kimi_whitespace(ch), ch.len_utf8())
                };
                if self.window == KIMI_WINDOW || (self.run == KIMI_RUN && space == self.last_space)
                {
                    if self.window == KIMI_WINDOW {
                        self.window = 0;
                    }
                    self.run = 0;
                    if pos > 0 {
                        return (Some(pos), self);
                    }
                }
                if space != self.last_space {
                    self.run = 0;
                }
                self.last_space = space;
                self.run += 1;
                self.window += 1;
                pos += step;
            }
        }
        (None, self)
    }
}

/// Count a Kimi streaming tail starting from exact prior `(window, run, last_space)` state.
pub(crate) fn kimi_count_from(bpe: &CoreBPE, mut text: &str, mut state: KimiStreamState) -> u64 {
    if text.is_empty() {
        return 0;
    }
    if !state.may_hard_split(text.len()) {
        return bpe.count_ordinary(text) as u64;
    }
    let mut total = 0u64;
    loop {
        match state.step_chunk(text) {
            (Some(cut), next_state) => {
                total += bpe.count_ordinary(&text[..cut]) as u64;
                text = &text[cut..];
                state = next_state;
            }
            (None, _) => {
                total += bpe.count_ordinary(text) as u64;
                return total;
            }
        }
    }
}

/// Exact UTF-8 token byte spans for [`Engine::Kimi`], honoring 400k window and 25k run resets.
pub(crate) fn kimi_token_spans_into(
    bpe: &CoreBPE,
    text: &str,
    out: &mut Vec<std::ops::Range<usize>>,
) {
    out.clear();
    if text.is_empty() {
        return;
    }
    if kimi_single_chunk(text) {
        bpe.token_spans_into(text, out);
        return;
    }
    let ranges = kimi_chunk_ranges(text);
    #[cfg(feature = "parallel")]
    if ranges.len() >= 2 && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        let parts: Vec<Vec<std::ops::Range<usize>>> = ranges
            .into_par_iter()
            .map(|(s, e)| {
                let mut local = Vec::with_capacity((e - s) / 3 + 4);
                bpe.token_spans_into(&text[s..e], &mut local);
                if s > 0 {
                    for r in &mut local {
                        r.start += s;
                        r.end += s;
                    }
                }
                local
            })
            .collect();
        let total: usize = parts.iter().map(Vec::len).sum();
        out.reserve(total);
        for part in parts {
            out.extend(part);
        }
        return;
    }
    let mut scratch = Vec::new();
    for (s, e) in ranges {
        bpe.token_spans_into(&text[s..e], &mut scratch);
        out.extend(scratch.drain(..).map(|r| r.start + s..r.end + s));
    }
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
            crate::PrefixHint::Exceeded { cut, .. }
            | crate::PrefixHint::ExceededSeam { cut, .. } => Some(crate::PrefixHint::Exceeded {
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
            crate::PrefixHint::Exceeded { cut, .. }
            | crate::PrefixHint::ExceededSeam { cut, .. }
            | crate::PrefixHint::Aborted { cut, .. } => {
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
            crate::PrefixHint::Exceeded { cut, .. }
            | crate::PrefixHint::ExceededSeam { cut, .. } => Some(crate::PrefixHint::Exceeded {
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

#[inline(always)]
fn is_ascii_kimi_ws(b: u8) -> bool {
    // Python str.isspace on ASCII: \t \n \x0b \x0c \r \x1c..\x1f ' '
    matches!(b, b' ' | 0x09..=0x0d | 0x1c..=0x1f)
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
        let threads = rayon::current_num_threads();
        if ranges.len() < threads {
            // Few large 400k-scalar Kimi windows (e.g. 1 MB = 3 chunks on an 18-core CPU):
            // let each window fan out across idle Rayon workers via `count_ordinary`.
            return ranges
                .into_par_iter()
                .map(|(s, e)| bpe.count_ordinary(&text[s..e]))
                .sum();
        }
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
    const BLOCK: usize = 128;
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut ranges = Vec::with_capacity(n / KIMI_WINDOW + 1);
    let mut start = 0usize;
    let mut window = 0usize;
    let mut run = 0usize;
    let mut last_space = false;
    let mut pos = 0usize;
    while pos < n {
        // Strictly O(N): test 128-byte ASCII blocks and coalesce consecutive ASCII blocks up to
        // `safe_skip` (<= 4096). When a block contains non-ASCII, step char-by-char across that
        // single 128-byte block without re-scanning it.
        let safe_skip = (KIMI_WINDOW - window)
            .saturating_sub(1)
            .min((KIMI_RUN - run).saturating_sub(1))
            .min(4096)
            .min(n - pos);
        if safe_skip >= BLOCK && bytes[pos..pos + BLOCK].is_ascii() {
            let mut skip = BLOCK;
            while skip + BLOCK <= safe_skip && bytes[pos + skip..pos + skip + BLOCK].is_ascii() {
                skip += BLOCK;
            }
            let block = &bytes[pos..pos + skip];
            let end_ws = is_ascii_kimi_ws(block[skip - 1]);
            let mut tail = 1usize;
            while tail < skip && is_ascii_kimi_ws(block[skip - 1 - tail]) == end_ws {
                tail += 1;
            }
            if tail == skip {
                run = if end_ws == last_space {
                    run + skip
                } else {
                    skip
                };
            } else {
                run = tail;
            }
            last_space = end_ws;
            window += skip;
            pos += skip;
            continue;
        }
        let step_until = (pos + BLOCK).min(n);
        while pos < step_until {
            let b = bytes[pos];
            let (space, step) = if b < 128 {
                (is_ascii_kimi_ws(b), 1)
            } else {
                let ch = text[pos..].chars().next().unwrap();
                (kimi_whitespace(ch), ch.len_utf8())
            };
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
            pos += step;
        }
    }
    ranges.push((start, n));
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
    use unicode_normalization::IsNormalized;

    let ascii = text.is_ascii();
    let text = if !ascii && super::quick_nfc(text) != IsNormalized::Yes {
        Cow::Owned(super::collect_nfc(text, super::unicode16::nfc))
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
    let count = |s: &str, serial: bool| {
        if allow_special && s.contains("<|") {
            bpe.count_with_special_tokens(s)
        } else if serial {
            bpe.count_ordinary_serial(s)
        } else {
            bpe.count_ordinary(s)
        }
    };
    // On large mixed-UTF-8 inputs, fuse NFC checking, sparse non-NFC normalization, and
    // O(1)-per-window `memrchr(b'\n')` ASCII jumps into a single pass without allocating
    // a full-document copy.
    if !text.is_ascii() && text.len() > DASHSCOPE_WINDOW {
        let windows = dashscope_nfc_segment_windows(text, DASHSCOPE_WINDOW);
        if windows.len() < 2 {
            return windows.first().map_or(0, |w| count(w, false));
        }
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            let serial_inner = windows.len() >= rayon::current_num_threads();
            return windows
                .par_iter()
                .map(|w| count(w.as_ref(), serial_inner))
                .sum();
        }
        #[cfg(not(feature = "parallel"))]
        return windows.iter().map(|w| count(w.as_ref(), true)).sum();
    }
    let (text, windows) = dashscope_layout(text);
    if windows.len() < 2 {
        return count(&text, false);
    }
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        let serial_inner = windows.len() >= rayon::current_num_threads();
        windows
            .par_iter()
            .map(|r| count(&text[r.clone()], serial_inner))
            .sum()
    }
    #[cfg(not(feature = "parallel"))]
    windows.iter().map(|r| count(&text[r.clone()], true)).sum()
}

/// Normalize only the sparse non-NFC segments of `text` and pack exact DashScope `limit`-scalar
/// windows. Unmodified windows stay zero-copy `Cow::Borrowed` slices into `text`, and pure-ASCII
/// segments jump `limit` bytes per window via `memrchr(b'\n')` just like `ascii_windows`.
fn dashscope_nfc_segment_windows<'a>(
    text: &'a str,
    limit: usize,
) -> Vec<std::borrow::Cow<'a, str>> {
    use std::borrow::Cow;
    use unicode_normalization::IsNormalized;

    let base_ptr = text.as_ptr() as usize;
    let mut segments: Vec<(Cow<'a, str>, bool)> = Vec::new();
    let mut pending: Option<(usize, usize, bool)> = None;
    let push_borrowed = |pending: &mut Option<(usize, usize, bool)>,
                         segments: &mut Vec<(Cow<'a, str>, bool)>,
                         span: &'a str,
                         ascii: bool| {
        let s = span.as_ptr() as usize - base_ptr;
        let e = s + span.len();
        if let Some((ps, pe, pa)) = *pending {
            if pe == s && pa == ascii {
                *pending = Some((ps, e, pa));
                return;
            }
            segments.push((Cow::Borrowed(&text[ps..pe]), pa));
        }
        *pending = Some((s, e, ascii));
    };
    super::visit_nfc_segments(text, |is_ascii, span| {
        if is_ascii {
            push_borrowed(&mut pending, &mut segments, span, true);
        } else if super::unicode16::quick(span.trim_start_matches(super::nfc_starter).chars())
            == IsNormalized::Yes
        {
            push_borrowed(&mut pending, &mut segments, span, false);
        } else {
            let normed: String = super::unicode16::nfc(span).collect();
            if normed == span {
                push_borrowed(&mut pending, &mut segments, span, false);
            } else {
                if let Some((ps, pe, pa)) = pending.take() {
                    segments.push((Cow::Borrowed(&text[ps..pe]), pa));
                }
                let ascii = normed.is_ascii();
                segments.push((Cow::Owned(normed), ascii));
            }
        }
        true
    });
    if let Some((ps, pe, pa)) = pending.take() {
        segments.push((Cow::Borrowed(&text[ps..pe]), pa));
    }
    if segments.is_empty() {
        return Vec::new();
    }
    pack_segment_windows(&segments, limit)
}

fn pack_segment_windows<'a>(
    segments: &[(std::borrow::Cow<'a, str>, bool)],
    limit: usize,
) -> Vec<std::borrow::Cow<'a, str>> {
    use std::borrow::Cow;
    const BLOCK: usize = 128;

    struct Packer<'a, 's> {
        segments: &'s [(Cow<'a, str>, bool)],
        limit: usize,
        windows: Vec<Cow<'a, str>>,
        win_seg: usize,
        win_off: usize,
        win_len: usize,
    }

    impl<'a, 's> Packer<'a, 's> {
        fn slice_window(
            &self,
            ws_seg: usize,
            ws_off: usize,
            we_seg: usize,
            we_off: usize,
        ) -> Cow<'a, str> {
            if ws_seg == we_seg {
                return match &self.segments[ws_seg].0 {
                    Cow::Borrowed(s) => Cow::Borrowed(&s[ws_off..we_off]),
                    Cow::Owned(s) => Cow::Owned(s[ws_off..we_off].to_owned()),
                };
            }
            let mut cap = self.segments[ws_seg].0.len() - ws_off + we_off;
            for (seg, _) in &self.segments[ws_seg + 1..we_seg] {
                cap += seg.len();
            }
            let mut out = String::with_capacity(cap);
            out.push_str(&self.segments[ws_seg].0[ws_off..]);
            for (seg, _) in &self.segments[ws_seg + 1..we_seg] {
                out.push_str(seg);
            }
            out.push_str(&self.segments[we_seg].0[..we_off]);
            Cow::Owned(out)
        }

        #[inline]
        fn add_piece(&mut self, p_seg: usize, p_off: usize, p_len: usize) {
            if self.win_len + p_len > self.limit {
                let w = self.slice_window(self.win_seg, self.win_off, p_seg, p_off);
                self.windows.push(w);
                self.win_seg = p_seg;
                self.win_off = p_off;
                self.win_len = 0;
            }
            self.win_len += p_len;
        }
    }

    let mut packer = Packer {
        segments,
        limit,
        windows: Vec::new(),
        win_seg: 0,
        win_off: 0,
        win_len: 0,
    };

    let mut piece_seg = 0usize;
    let mut piece_off = 0usize;
    let mut piece_len = 0usize;
    for (seg_idx, (seg, known_ascii)) in segments.iter().enumerate() {
        let s: &str = seg.as_ref();
        let bytes = s.as_bytes();
        let n = bytes.len();
        let mut pos = 0usize;
        if *known_ascii {
            while pos < n {
                if packer.win_seg == seg_idx && n - packer.win_off > limit {
                    let start = packer.win_off;
                    let end = memchr::memrchr(b'\n', &bytes[start + 1..=start + limit])
                        .map_or(start + limit, |offset| start + 1 + offset);
                    let w = packer.slice_window(seg_idx, start, seg_idx, end);
                    packer.windows.push(w);
                    packer.win_seg = seg_idx;
                    packer.win_off = end;
                    packer.win_len = 0;
                    piece_seg = seg_idx;
                    piece_off = end;
                    piece_len = 0;
                    pos = end;
                    continue;
                }
                let nl = memchr::memchr(b'\n', &bytes[pos..]).map(|r| pos + r);
                let run_end = nl.unwrap_or(n);
                let mut cur = pos;
                while cur < run_end {
                    let avail = limit - piece_len;
                    let step = (run_end - cur).min(avail);
                    if step == 0 {
                        packer.add_piece(piece_seg, piece_off, piece_len);
                        piece_seg = seg_idx;
                        piece_off = cur;
                        piece_len = 0;
                    } else {
                        piece_len += step;
                        cur += step;
                    }
                }
                if let Some(nl_pos) = nl {
                    packer.add_piece(piece_seg, piece_off, piece_len);
                    piece_seg = seg_idx;
                    piece_off = nl_pos;
                    piece_len = 1;
                    pos = nl_pos + 1;
                } else {
                    pos = n;
                }
            }
            continue;
        }
        while pos < n {
            if pos + BLOCK <= n && bytes[pos..pos + BLOCK].is_ascii() {
                let mut block_end = pos + BLOCK;
                let max_end = (pos + 4096).min(n);
                while block_end + BLOCK <= max_end && bytes[block_end..block_end + BLOCK].is_ascii()
                {
                    block_end += BLOCK;
                }
                let mut off = pos;
                while off < block_end {
                    let nl = memchr::memchr(b'\n', &bytes[off..block_end]).map(|r| off + r);
                    let run_end = nl.unwrap_or(block_end);
                    let mut cur = off;
                    while cur < run_end {
                        let avail = limit - piece_len;
                        let step = (run_end - cur).min(avail);
                        if step == 0 {
                            packer.add_piece(piece_seg, piece_off, piece_len);
                            piece_seg = seg_idx;
                            piece_off = cur;
                            piece_len = 0;
                        } else {
                            piece_len += step;
                            cur += step;
                        }
                    }
                    if let Some(nl_pos) = nl {
                        packer.add_piece(piece_seg, piece_off, piece_len);
                        piece_seg = seg_idx;
                        piece_off = nl_pos;
                        piece_len = 1;
                        off = nl_pos + 1;
                    } else {
                        off = block_end;
                    }
                }
                pos = block_end;
                continue;
            }
            let step_until = (pos + BLOCK).min(n);
            while pos < step_until {
                let b = bytes[pos];
                if b == b'\n' || piece_len == limit {
                    packer.add_piece(piece_seg, piece_off, piece_len);
                    piece_seg = seg_idx;
                    piece_off = pos;
                    piece_len = 0;
                }
                piece_len += 1;
                pos += match b {
                    0..=0x7f => 1,
                    0xc0..=0xdf => 2,
                    0xe0..=0xef => 3,
                    _ => 4,
                };
            }
        }
    }
    packer.add_piece(piece_seg, piece_off, piece_len);
    let last_seg = segments.len() - 1;
    let tail = packer.slice_window(
        packer.win_seg,
        packer.win_off,
        last_seg,
        segments[last_seg].0.len(),
    );
    packer.windows.push(tail);
    packer.windows
}

fn scalar_windows(text: &str, limit: usize) -> Vec<std::ops::Range<usize>> {
    const BLOCK: usize = 128;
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
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut piece_start = 0;
    let mut piece_len = 0;
    let mut pos = 0;
    while pos < n {
        if pos + BLOCK <= n && bytes[pos..pos + BLOCK].is_ascii() {
            let mut block_end = pos + BLOCK;
            let max_end = (pos + 4096).min(n);
            while block_end + BLOCK <= max_end && bytes[block_end..block_end + BLOCK].is_ascii() {
                block_end += BLOCK;
            }
            let mut off = pos;
            while off < block_end {
                let nl = memchr::memchr(b'\n', &bytes[off..block_end]).map(|r| off + r);
                let run_end = nl.unwrap_or(block_end);
                let mut cur = off;
                while cur < run_end {
                    let avail = limit - piece_len;
                    let step = (run_end - cur).min(avail);
                    if step == 0 {
                        add_piece(piece_start, piece_len);
                        piece_start = cur;
                        piece_len = 0;
                    } else {
                        piece_len += step;
                        cur += step;
                    }
                }
                if let Some(nl_pos) = nl {
                    add_piece(piece_start, piece_len);
                    piece_start = nl_pos;
                    piece_len = 1;
                    off = nl_pos + 1;
                } else {
                    off = block_end;
                }
            }
            pos = block_end;
            continue;
        }
        let step_until = (pos + BLOCK).min(n);
        while pos < step_until {
            let ch = text[pos..].chars().next().unwrap();
            if ch == '\n' || piece_len == limit {
                add_piece(piece_start, piece_len);
                piece_start = pos;
                piece_len = 0;
            }
            piece_len += 1;
            pos += ch.len_utf8();
        }
    }
    add_piece(piece_start, piece_len);
    windows.push(window_start..n);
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
    fn ranked_loader_rejects_empty_and_duplicate_tokens() {
        let pin = Artifact {
            format: Some("tiktoken".into()),
            pattern: Some(crate::backends::bpe::GPT2_BYTELEVEL_PAT_STR.into()),
            chunking: None,
            ordinary_vocab_size: None,
            url: None,
            revision: String::new(),
            sha256: String::new(),
            bytes: 0,
            license: String::new(),
            user_template: None,
            embedding_special_tokens: None,
            speech_voices: None,
        };
        assert!(load(b" 0\n", &pin).is_err());
        for dup in [
            "YQ== 0\nYQ== 1\n",
            "YWI= 0\nYWI= 1\n",
            "YWJjZA== 0\nYWJjZA== 1\n",
            "MDEyMzQ1Njc4OQ== 0\nMDEyMzQ1Njc4OQ== 1\n",
        ] {
            assert!(load(dup.as_bytes(), &pin).is_err(), "accepted dup: {dup:?}");
        }
        let mut dense_arena = Vec::with_capacity(65_540 * 4);
        let mut dense_spans = Vec::with_capacity(65_538);
        for i in 0u32..65_536 {
            let s = dense_arena.len() as u32;
            dense_arena.extend_from_slice(&i.to_le_bytes());
            dense_spans.push((s, s + 4, i));
        }
        let s1 = dense_arena.len() as u32;
        dense_arena.extend_from_slice(b"ab");
        dense_spans.push((s1, s1 + 2, 65_536));
        dense_spans.push((s1, s1 + 2, 65_537));
        assert!(
            CoreBPE::from_unique_arena_spans(
                &dense_arena,
                &dense_spans,
                Default::default(),
                crate::backends::bpe::GPT2_BYTELEVEL_PAT_STR,
            )
            .is_err()
        );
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

    #[test]
    fn fast_kimi_and_scalar_windows_match_char_reference() {
        fn ref_kimi_ranges(text: &str) -> Vec<(usize, usize)> {
            let mut ranges = Vec::new();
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
        fn ref_scalar_windows(text: &str, limit: usize) -> Vec<std::ops::Range<usize>> {
            let mut windows = Vec::new();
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

        // Mixed ASCII + non-ASCII spanning > 1 Kimi window and > 1 Kimi run boundary.
        let mut s = String::new();
        s.push_str(&"hello world\n".repeat(34_000)); // > 400k scalars
        s.push_str("한글é\u{a0}⚡");
        s.push_str(&"x".repeat(KIMI_RUN + 500));
        s.push_str(&" ".repeat(KIMI_RUN + 123));
        s.push_str("é\n");
        s.push_str(&"ab cd ".repeat(20_000));
        assert_eq!(kimi_chunk_ranges(&s), ref_kimi_ranges(&s));

        // Long lines + short lines + mixed UTF-8 for scalar_windows.
        let mut d = String::new();
        d.push('\n');
        d.push_str(&"a".repeat(250));
        d.push('é');
        d.push_str(&"b".repeat(500));
        d.push('\n');
        d.push_str(&"line of text\n".repeat(400));
        d.push_str("中\n");
        d.push_str(&"z".repeat(4500));
        for limit in [64, 127, 128, 250, 1000, 4096] {
            assert_eq!(
                scalar_windows(&d, limit),
                ref_scalar_windows(&d, limit),
                "limit={limit}"
            );
        }

        // Verify zero-copy NFC segment window packing matches full dashscope_layout identically.
        let mixed = format!(
            "{}e\u{0301} 가\n{}a\u{0308}\n{}e\u{0301}",
            "hello world\n".repeat(40),
            "rust code();\n".repeat(40),
            "tail line\n".repeat(40)
        );
        let (norm, full_ranges) = dashscope_layout(&mixed);
        let expected_single = if full_ranges.is_empty() {
            vec![norm.as_ref().to_owned()]
        } else {
            full_ranges
                .into_iter()
                .map(|r| norm[r].to_owned())
                .collect()
        };
        assert_eq!(
            dashscope_nfc_segment_windows(&mixed, DASHSCOPE_WINDOW)
                .into_iter()
                .map(|c| c.into_owned())
                .collect::<Vec<_>>(),
            expected_single
        );
        for limit in [64, 127, 256, 500] {
            let expected: Vec<String> = ref_scalar_windows(&norm, limit)
                .into_iter()
                .map(|r| norm[r].to_owned())
                .collect();
            let got: Vec<String> = dashscope_nfc_segment_windows(&mixed, limit)
                .into_iter()
                .map(|c| c.into_owned())
                .collect();
            assert_eq!(got, expected, "segment windows limit={limit}");
        }

        // Exercise O(1)-per-window ASCII fast jumps after a non-ASCII prefix, including
        // both newline-delimited lines and newline-free runs longer than `limit`.
        let mixed_long = format!(
            "Café e\u{0301} {}\n{}x{}e\u{0301}\n{}",
            "hello world!\n".repeat(150),
            "a".repeat(900),
            "line_end\n".repeat(80),
            "tail_line\n".repeat(120),
        );
        let norm_long: String =
            unicode_normalization::UnicodeNormalization::nfc(mixed_long.as_str()).collect();
        for limit in [64, 127, 128, 256, 300, 512] {
            let expected: Vec<String> = ref_scalar_windows(&norm_long, limit)
                .into_iter()
                .map(|r| norm_long[r].to_owned())
                .collect();
            let got: Vec<String> = dashscope_nfc_segment_windows(&mixed_long, limit)
                .into_iter()
                .map(|c| c.into_owned())
                .collect();
            assert_eq!(got, expected, "mixed_long segment windows limit={limit}");
        }

        // Verify KimiStreamState::step_chunk reproduces exact kimi_chunk_ranges boundaries
        // across arbitrary incremental chunkings (crossing 400k window + 25k non-ws & ws runs).
        let expected_ranges = kimi_chunk_ranges(&s);
        assert!(expected_ranges.len() >= 4);
        for step in [73usize, 4096, 65_536] {
            let mut state = KimiStreamState::default();
            let mut tail = String::new();
            let mut flushed_end = 0usize;
            let mut got_ranges = Vec::new();
            let mut pos = 0usize;
            while pos < s.len() {
                let end = s.floor_char_boundary((pos + step).min(s.len()));
                let end = if end == pos {
                    s.ceil_char_boundary(pos + 1)
                } else {
                    end
                };
                tail.push_str(&s[pos..end]);
                pos = end;
                while state.may_hard_split(tail.len())
                    && let (Some(cut), next_state) = state.step_chunk(&tail)
                {
                    got_ranges.push((flushed_end, flushed_end + cut));
                    flushed_end += cut;
                    tail.drain(..cut);
                    state = next_state;
                }
            }
            if !tail.is_empty() {
                got_ranges.push((flushed_end, flushed_end + tail.len()));
            }
            assert_eq!(got_ranges, expected_ranges, "kimi step={step}");
        }
    }
}
