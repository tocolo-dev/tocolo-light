use crate::Error;
use crate::Spm;
use unicode_general_category::{GeneralCategory, get_general_category};

/// Count raw text using the reconstructed vocabulary, keeping edge whitespace.
pub(crate) fn count(sp: &Spm, text: &str) -> Result<u64, Error> {
    count_inner(sp, text, false)
}

/// Count raw text treating user-defined / control pieces as ordinary literal text.
pub(crate) fn count_ordinary(sp: &Spm, text: &str) -> Result<u64, Error> {
    count_inner(sp, text, true)
}

fn count_inner(sp: &Spm, text: &str, ordinary_only: bool) -> Result<u64, Error> {
    #[cfg(feature = "parallel")]
    if let Some(_permit) = crate::backends::split_permit(text.len())
        && let Some(crosses) = sp.stream_space_cross_prev()
    {
        use rayon::prelude::*;
        let splits = crate::backends::hf_metaspace_bpe::find_safe_metaspace_splits(
            text,
            crosses,
            crate::backends::PARALLEL_MIN_CHUNK_BYTES,
            true,
        );
        if splits.len() >= 3 {
            return (0..splits.len() - 1)
                .into_par_iter()
                .try_fold(
                    || 0u64,
                    |acc, i| {
                        Ok(acc
                            + count_serial(
                                sp,
                                &text[splits[i]..splits[i + 1]],
                                ordinary_only,
                                false,
                            )?)
                    },
                )
                .try_reduce(|| 0u64, |a, b| Ok(a + b));
        }
    }
    count_serial(sp, text, ordinary_only, true)
}

fn count_serial(
    sp: &Spm,
    text: &str,
    ordinary_only: bool,
    allow_parallel: bool,
) -> Result<u64, Error> {
    let encode = |s: &str| -> Result<u64, Error> {
        if s.is_empty() {
            return Ok(0);
        }
        if ordinary_only {
            sp.count_ordinary(s)
        } else if allow_parallel {
            sp.count(s)
        } else {
            sp.count_serial(s)
        }
    };
    let mut count = 0;
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    let mut previous_lower = false;
    while let Some((offset, ch)) = chars.next() {
        if ch == '\r' && chars.next_if(|&(_, c)| c == '\n').is_some() {
            let mut end = offset + 2;
            while text.as_bytes()[end..].starts_with(b"\r\n") {
                end += 2;
                chars.next();
                chars.next();
            }
            count += encode(&text[start..offset])? + ((end - offset) / 2).div_ceil(31) as u64;
            start = end;
            previous_lower = false;
        } else if ch == '▁' {
            count += encode(&text[start..offset])? + 3;
            start = offset + ch.len_utf8();
            previous_lower = false;
        } else if ch.is_ascii() {
            let is_upper = ch.is_ascii_uppercase();
            if previous_lower && is_upper {
                count += encode(&text[start..offset])?;
                start = offset;
            }
            previous_lower = ch.is_ascii_lowercase();
        } else {
            let category = get_general_category(ch);
            if previous_lower && category == GeneralCategory::UppercaseLetter {
                count += encode(&text[start..offset])?;
                start = offset;
            }
            previous_lower = category == GeneralCategory::LowercaseLetter;
        }
    }
    Ok(count + encode(&text[start..])?)
}

/// Return exact contiguous UTF-8 source byte spans matching `gemini4::count`.
pub(crate) fn token_spans(
    sp: &Spm,
    text: &str,
) -> Result<Option<Vec<std::ops::Range<usize>>>, Error> {
    let mut out = Vec::with_capacity(text.len() / 3 + 4);
    Ok(token_spans_into(sp, text, &mut out)?.then_some(out))
}

pub(crate) fn token_spans_into(
    sp: &Spm,
    text: &str,
    out: &mut Vec<std::ops::Range<usize>>,
) -> Result<bool, Error> {
    out.clear();
    if text.is_empty() {
        return Ok(true);
    }
    let mut scratch = Vec::new();
    let mut push_sp =
        |base: usize, s: &str, out: &mut Vec<std::ops::Range<usize>>| -> Result<bool, Error> {
            if s.is_empty() {
                return Ok(true);
            }
            if !sp.token_spans_into(s, &mut scratch)? {
                return Ok(false);
            }
            out.extend(scratch.drain(..).map(|r| base + r.start..base + r.end));
            Ok(true)
        };
    let mut start = 0usize;
    let mut chars = text.char_indices().peekable();
    let mut previous_lower = false;
    while let Some((offset, ch)) = chars.next() {
        if ch == '\r' && chars.next_if(|&(_, c)| c == '\n').is_some() {
            let mut end = offset + 2;
            while text.as_bytes()[end..].starts_with(b"\r\n") {
                end += 2;
                chars.next();
                chars.next();
            }
            if !push_sp(start, &text[start..offset], out)? {
                return Ok(false);
            }
            let mut cur = offset;
            while cur < end {
                let next = (cur + 62).min(end);
                out.push(cur..next);
                cur = next;
            }
            start = end;
            previous_lower = false;
        } else if ch == '▁' {
            if !push_sp(start, &text[start..offset], out)? {
                return Ok(false);
            }
            for b in offset..offset + 3 {
                out.push(b..b + 1);
            }
            start = offset + ch.len_utf8();
            previous_lower = false;
        } else if ch.is_ascii() {
            let is_upper = ch.is_ascii_uppercase();
            if previous_lower && is_upper {
                if !push_sp(start, &text[start..offset], out)? {
                    return Ok(false);
                }
                start = offset;
            }
            previous_lower = ch.is_ascii_lowercase();
        } else {
            let category = get_general_category(ch);
            if previous_lower && category == GeneralCategory::UppercaseLetter {
                if !push_sp(start, &text[start..offset], out)? {
                    return Ok(false);
                }
                start = offset;
            }
            previous_lower = category == GeneralCategory::LowercaseLetter;
        }
    }
    push_sp(start, &text[start..], out)
}

/// Single-pass prefix hint for `budget` tokens on Gemini 4 (delegates independent segments to `Spm`).
pub(crate) fn budget_prefix_hint(sp: &Spm, text: &str, budget: u64) -> Option<crate::PrefixHint> {
    if text.is_empty() {
        return Some(crate::PrefixHint::Fits(0));
    }
    if budget == 0 {
        return Some(crate::PrefixHint::Exceeded {
            cut: 0,
            tokens_at_cut: Some(0),
        });
    }
    let mut tokens = 0u64;
    let mut start = 0usize;
    let mut chars = text.char_indices().peekable();
    let mut previous_lower = false;
    let step_seg = |seg_start: usize,
                    seg_end: usize,
                    tokens: &mut u64|
     -> Option<Result<(), crate::PrefixHint>> {
        if seg_start >= seg_end {
            return Some(Ok(()));
        }
        let rem = budget - *tokens;
        match sp.budget_prefix_hint(&text[seg_start..seg_end], rem)? {
            crate::PrefixHint::Fits(st) => {
                *tokens += st;
                Some(Ok(()))
            }
            crate::PrefixHint::Exceeded { cut, .. } => Some(Err(crate::PrefixHint::Exceeded {
                cut: seg_start + cut,
                tokens_at_cut: None,
            })),
            crate::PrefixHint::Aborted { cut, .. } => Some(Err(crate::PrefixHint::Aborted {
                cut: seg_start + cut,
                tokens_at_cut: None,
            })),
        }
    };
    while let Some((offset, ch)) = chars.next() {
        if ch == '\r' && chars.next_if(|&(_, c)| c == '\n').is_some() {
            let mut end = offset + 2;
            while text.as_bytes()[end..].starts_with(b"\r\n") {
                end += 2;
                chars.next();
                chars.next();
            }
            if let Err(hint) = step_seg(start, offset, &mut tokens)? {
                return Some(hint);
            }
            let crlf_tokens = ((end - offset) / 2).div_ceil(31) as u64;
            if tokens + crlf_tokens <= budget {
                tokens += crlf_tokens;
                start = end;
                previous_lower = false;
            } else {
                let rem = budget - tokens;
                let fit_pairs = usize::try_from(rem.saturating_mul(31)).unwrap_or(usize::MAX);
                let cut = offset.saturating_add(fit_pairs.saturating_mul(2)).min(end);
                return Some(crate::PrefixHint::Exceeded {
                    cut,
                    tokens_at_cut: None,
                });
            }
        } else if ch == '▁' {
            if let Err(hint) = step_seg(start, offset, &mut tokens)? {
                return Some(hint);
            }
            if tokens + 3 <= budget {
                tokens += 3;
                start = offset + ch.len_utf8();
                previous_lower = false;
            } else {
                return Some(crate::PrefixHint::Exceeded {
                    cut: offset,
                    tokens_at_cut: None,
                });
            }
        } else if ch.is_ascii() {
            let is_upper = ch.is_ascii_uppercase();
            if previous_lower && is_upper {
                if let Err(hint) = step_seg(start, offset, &mut tokens)? {
                    return Some(hint);
                }
                start = offset;
            }
            previous_lower = ch.is_ascii_lowercase();
        } else {
            let category = get_general_category(ch);
            if previous_lower && category == GeneralCategory::UppercaseLetter {
                if let Err(hint) = step_seg(start, offset, &mut tokens)? {
                    return Some(hint);
                }
                start = offset;
            }
            previous_lower = category == GeneralCategory::LowercaseLetter;
        }
    }
    if let Err(hint) = step_seg(start, text.len(), &mut tokens)? {
        return Some(hint);
    }
    Some(crate::PrefixHint::Fits(tokens))
}

/// Observed normalization of a single user message on the Google Vertex route.
pub(crate) fn message_content(text: &str) -> &str {
    let text =
        text.trim_end_matches(|c: char| (c.is_whitespace() && c != '\u{85}') || c == '\u{feff}');
    let leading = text.bytes().take(30).take_while(|&b| b == b'\n').count();
    &text[leading..]
}
