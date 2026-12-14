use crate::Error;
use crate::Spm;
use crate::backends::bpe::{MergeCache, SpanCache};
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
    if sp.can_stream_fast() {
        return count_serial_cached(sp, text, ordinary_only);
    }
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
    let mut count = 0u64;
    let mut start = 0usize;
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut previous_lower = false;
    while i < n {
        let b = bytes[i];
        if b < 0x80 {
            if b == b'\r' && i + 1 < n && bytes[i + 1] == b'\n' {
                let mut end = i + 2;
                while end + 1 < n && bytes[end] == b'\r' && bytes[end + 1] == b'\n' {
                    end += 2;
                }
                count += encode(&text[start..i])? + ((end - i) / 2).div_ceil(31) as u64;
                i = end;
                start = end;
                previous_lower = false;
                continue;
            }
            if previous_lower && b.is_ascii_uppercase() {
                count += encode(&text[start..i])?;
                start = i;
            }
            previous_lower = b.is_ascii_lowercase();
            i += 1;
        } else {
            let ch = text[i..].chars().next().unwrap();
            let clen = ch.len_utf8();
            if ch == '▁' {
                count += encode(&text[start..i])? + 3;
                i += clen;
                start = i;
                previous_lower = false;
            } else {
                let category = get_general_category(ch);
                if previous_lower && category == GeneralCategory::UppercaseLetter {
                    count += encode(&text[start..i])?;
                    start = i;
                }
                previous_lower = category == GeneralCategory::LowercaseLetter;
                i += clen;
            }
        }
    }
    Ok(count + encode(&text[start..])?)
}

pub(crate) fn count_with_cache<'a>(
    sp: &Spm,
    text: &'a str,
    cache: &mut MergeCache<'a, (u64, bool)>,
) -> Result<u64, Error> {
    if text.is_empty() {
        return Ok(0);
    }
    if sp.can_stream_fast() {
        return count_serial_with_opt_cache(sp, text, false, Some(cache));
    }
    count_serial(sp, text, false, false)
}

fn count_serial_cached(sp: &Spm, text: &str, ordinary_only: bool) -> Result<u64, Error> {
    MergeCache::with_for_len(text.len(), |cache| {
        count_serial_with_opt_cache(sp, text, ordinary_only, cache)
    })
}

fn count_serial_with_opt_cache<'a>(
    sp: &Spm,
    text: &'a str,
    ordinary_only: bool,
    mut cache: Option<&mut MergeCache<'a, (u64, bool)>>,
) -> Result<u64, Error> {
    let skip_user = ordinary_only || !sp.has_user_non_space_in(text);
    if let Some(res) =
        sp.count_gemini4_fused_cached(text, ordinary_only, skip_user, cache.as_deref_mut())
    {
        return res;
    }
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut count = 0u64;
    let mut start = 0usize;
    let mut i = 0usize;
    let mut previous_lower = false;
    while i < n {
        let b = bytes[i];
        if b < 0x80 {
            if b == b'\r' && i + 1 < n && bytes[i + 1] == b'\n' {
                let mut end = i + 2;
                while end + 1 < n && bytes[end] == b'\r' && bytes[end + 1] == b'\n' {
                    end += 2;
                }
                if start < i {
                    count += sp.count_streaming_segment_cached(
                        &text[start..i],
                        ordinary_only,
                        skip_user,
                        cache.as_deref_mut(),
                    )?;
                }
                count += ((end - i) / 2).div_ceil(31) as u64;
                i = end;
                start = end;
                previous_lower = false;
                continue;
            }
            if previous_lower && b.is_ascii_uppercase() {
                if start < i {
                    count += sp.count_streaming_segment_cached(
                        &text[start..i],
                        ordinary_only,
                        skip_user,
                        cache.as_deref_mut(),
                    )?;
                }
                start = i;
            }
            previous_lower = b.is_ascii_lowercase();
            i += 1;
        } else {
            let ch = text[i..].chars().next().unwrap();
            let clen = ch.len_utf8();
            if ch == '▁' {
                if start < i {
                    count += sp.count_streaming_segment_cached(
                        &text[start..i],
                        ordinary_only,
                        skip_user,
                        cache.as_deref_mut(),
                    )?;
                }
                count += 3;
                i += clen;
                start = i;
                previous_lower = false;
            } else {
                let category = get_general_category(ch);
                if previous_lower && category == GeneralCategory::UppercaseLetter {
                    if start < i {
                        count += sp.count_streaming_segment_cached(
                            &text[start..i],
                            ordinary_only,
                            skip_user,
                            cache.as_deref_mut(),
                        )?;
                    }
                    start = i;
                }
                previous_lower = category == GeneralCategory::LowercaseLetter;
                i += clen;
            }
        }
    }
    if start < n {
        count +=
            sp.count_streaming_segment_cached(&text[start..], ordinary_only, skip_user, cache)?;
    }
    Ok(count)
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
    token_spans_with_base(sp, text, 0, out)
}

pub(crate) fn token_spans_with_base(
    sp: &Spm,
    text: &str,
    base: usize,
    out: &mut Vec<std::ops::Range<usize>>,
) -> Result<bool, Error> {
    out.clear();
    if !sp.supports_token_spans() {
        return Ok(false);
    }
    if text.is_empty() {
        return Ok(true);
    }
    SpanCache::with_for_len(text.len(), |mut cache| {
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut start = 0usize;
        let mut i = 0usize;
        let mut previous_lower = false;
        while i < n {
            let b = bytes[i];
            if b < 0x80 {
                if b == b'\r' && i + 1 < n && bytes[i + 1] == b'\n' {
                    let mut end = i + 2;
                    while end + 1 < n && bytes[end] == b'\r' && bytes[end + 1] == b'\n' {
                        end += 2;
                    }
                    if start < i
                        && !sp.append_token_spans_cached(
                            &text[start..i],
                            base + start,
                            cache.as_deref_mut(),
                            out,
                        )?
                    {
                        return Ok(false);
                    }
                    let mut cur = i;
                    while cur < end {
                        let next = (cur + 62).min(end);
                        out.push(base + cur..base + next);
                        cur = next;
                    }
                    i = end;
                    start = end;
                    previous_lower = false;
                    continue;
                }
                if previous_lower && b.is_ascii_uppercase() {
                    if start < i
                        && !sp.append_token_spans_cached(
                            &text[start..i],
                            base + start,
                            cache.as_deref_mut(),
                            out,
                        )?
                    {
                        return Ok(false);
                    }
                    start = i;
                }
                previous_lower = b.is_ascii_lowercase();
                i += 1;
            } else {
                let ch = text[i..].chars().next().unwrap();
                let clen = ch.len_utf8();
                if ch == '▁' {
                    if start < i
                        && !sp.append_token_spans_cached(
                            &text[start..i],
                            base + start,
                            cache.as_deref_mut(),
                            out,
                        )?
                    {
                        return Ok(false);
                    }
                    for b_off in i..i + 3 {
                        out.push(base + b_off..base + b_off + 1);
                    }
                    i += clen;
                    start = i;
                    previous_lower = false;
                } else {
                    let category = get_general_category(ch);
                    if previous_lower && category == GeneralCategory::UppercaseLetter {
                        if start < i
                            && !sp.append_token_spans_cached(
                                &text[start..i],
                                base + start,
                                cache.as_deref_mut(),
                                out,
                            )?
                        {
                            return Ok(false);
                        }
                        start = i;
                    }
                    previous_lower = category == GeneralCategory::LowercaseLetter;
                    i += clen;
                }
            }
        }
        if start < n {
            sp.append_token_spans_cached(&text[start..], base + start, cache, out)
        } else {
            Ok(true)
        }
    })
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
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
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
            crate::PrefixHint::Exceeded { cut, .. }
            | crate::PrefixHint::ExceededSeam { cut, .. } => {
                Some(Err(crate::PrefixHint::Exceeded {
                    cut: seg_start + cut,
                    tokens_at_cut: None,
                }))
            }
            crate::PrefixHint::Aborted { cut, .. } => Some(Err(crate::PrefixHint::Aborted {
                cut: seg_start + cut,
                tokens_at_cut: None,
            })),
        }
    };
    while i < n {
        let b = bytes[i];
        if b < 0x80 {
            if b == b'\r' && i + 1 < n && bytes[i + 1] == b'\n' {
                let mut end = i + 2;
                while end + 1 < n && bytes[end] == b'\r' && bytes[end + 1] == b'\n' {
                    end += 2;
                }
                if let Err(hint) = step_seg(start, i, &mut tokens)? {
                    return Some(hint);
                }
                let crlf_tokens = ((end - i) / 2).div_ceil(31) as u64;
                if tokens + crlf_tokens <= budget {
                    tokens += crlf_tokens;
                    i = end;
                    start = end;
                    previous_lower = false;
                    continue;
                }
                let rem = budget - tokens;
                let fit_pairs = usize::try_from(rem.saturating_mul(31)).unwrap_or(usize::MAX);
                let cut = i.saturating_add(fit_pairs.saturating_mul(2)).min(end);
                return Some(crate::PrefixHint::Exceeded {
                    cut,
                    tokens_at_cut: None,
                });
            }
            if previous_lower && b.is_ascii_uppercase() {
                if let Err(hint) = step_seg(start, i, &mut tokens)? {
                    return Some(hint);
                }
                start = i;
            }
            previous_lower = b.is_ascii_lowercase();
            i += 1;
        } else {
            let ch = text[i..].chars().next().unwrap();
            let clen = ch.len_utf8();
            if ch == '▁' {
                if let Err(hint) = step_seg(start, i, &mut tokens)? {
                    return Some(hint);
                }
                if tokens + 3 <= budget {
                    tokens += 3;
                    i += clen;
                    start = i;
                    previous_lower = false;
                } else {
                    return Some(crate::PrefixHint::Exceeded {
                        cut: i,
                        tokens_at_cut: None,
                    });
                }
            } else {
                let category = get_general_category(ch);
                if previous_lower && category == GeneralCategory::UppercaseLetter {
                    if let Err(hint) = step_seg(start, i, &mut tokens)? {
                        return Some(hint);
                    }
                    start = i;
                }
                previous_lower = category == GeneralCategory::LowercaseLetter;
                i += clen;
            }
        }
    }
    if let Err(hint) = step_seg(start, n, &mut tokens)? {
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
