//! Adaptive stratified estimates and context admission.
//!
//! [`Counter::estimate_sampled`] samples deterministic windows across the input and
//! refines the sample until the interval half-width reaches the target or
//! the sampling budget runs out. Each window includes context to reduce boundary
//! effects. A sample can miss a dense region or align with a repeating pattern.
//! The reported interval describes variation between sampled windows. It does
//! not guarantee a particular error on an individual document.
//!
//! [`Counter::check_context_sampled`] requires a proven bound or a full count for
//! admission. [`Counter::check_context_sampled_provisional`] allows decisions based
//! on statistical guard bands. Neither operation makes an estimated model exact.
use crate::{ContextCheck, Count, Counter, Error, ModelLimits, Quality};
use serde::{Deserialize, Serialize};
#[cfg(feature = "fs")]
use std::{fs::File, path::Path};

const HALO_BYTES: usize = 32;
// Long runs of a repeated byte can form a single 128-byte token in o200k/cl100k.
const RUN_LOOKAHEAD: usize = 128;
const MAX_ALLOWED_STRATA: usize = 1 << 20;

/// Configuration for [`Counter::estimate_sampled`], [`Counter::estimate_file_sampled`], and
/// [`Counter::check_context_sampled`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SampleOptions {
    /// Target relative half-width of the nominal 95% interval (default `0.01` = 1%).
    pub max_relative_error: f64,
    /// Target UTF-8 byte length of each sampled window (default `1024`).
    pub window_bytes: usize,
    /// Minimum number of strata sampled before checking early stopping (default `32`, rounded to even `>= 4`).
    pub min_strata: usize,
    /// Maximum number of strata sampled before returning the current estimate (default `1024`).
    pub max_strata: usize,
    /// Maximum fraction of effective input bytes in sampled windows (default `0.25`).
    /// This excludes surrounding context, frame scans and full-count fallbacks.
    pub max_sample_fraction: f64,
}

impl Default for SampleOptions {
    fn default() -> Self {
        Self {
            max_relative_error: 0.01,
            window_bytes: 1024,
            min_strata: 32,
            max_strata: 1024,
            max_sample_fraction: 0.25,
        }
    }
}

/// Result returned by [`Counter::estimate_sampled`] and [`Counter::estimate_file_sampled`],
/// including a nominal 95% sampling interval. Actual error may exceed the target.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SampledCount {
    /// Estimated token count, or the local full count on fallback.
    pub tokens: u64,
    /// Lower end of the interval (`tokens` when `exact_fallback` is true).
    pub lower_bound_95: u64,
    /// Upper end of the interval (`tokens` when `exact_fallback` is true).
    pub upper_bound_95: u64,
    /// Fidelity tier (`Quality::Estimate` when sampled, or the counter's usual quality on fallback).
    pub quality: Quality,
    /// Method label (`"sampled:<method>"` or `<method>` on full-count fallback).
    pub method: String,
    /// Empirical relative half-width (e.g., `0.008` = `±0.8%`), with a one-token
    /// floor on positive estimates. Windows counted without byte spans,
    /// including those affected by normalization, contribute a one-token
    /// allowance for recurring boundary error. Zero on full-count fallback.
    pub relative_error_95: f64,
    /// Unique UTF-8 bytes in sampled windows, excluding their surrounding context.
    pub sampled_bytes: u64,
    /// Total UTF-8 byte length of the input document.
    pub total_bytes: u64,
    /// Number of strata evaluated (`0` on full-count fallback).
    pub strata: usize,
    /// True when the entire input was counted. Check `quality` for model fidelity.
    pub exact_fallback: bool,
}

impl SampledCount {
    /// Collapse this sampled result into a standard [`Count`].
    #[must_use]
    pub fn to_count(&self) -> Count {
        Count {
            tokens: self.tokens,
            quality: self.quality,
            unit: crate::CountUnit::Tokens,
            method: self.method.clone(),
        }
    }
}

/// Result returned by [`Counter::check_context_sampled`] and
/// [`Counter::check_context_sampled_provisional`], combining the sampled/exact count
/// with the [`ContextCheck`] and whether the verdict is provisional.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SampledContextCheck {
    /// Sampled count (or full count when escalated to establish a hard budget verdict).
    pub estimate: SampledCount,
    /// Context-window check evaluated against model or caller limits. The `fits`
    /// verdict can be proven even when remaining space and overflow are estimates.
    pub context: ContextCheck,
    /// True when the verdict depends on an unproven statistical sample or a non-exact
    /// (`Quality::Estimate`) tokenizer backend; false only when proven by exact counting
    /// or an exact mathematical upper/lower bound.
    #[serde(default)]
    pub provisional: bool,
}

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[derive(Clone, Copy, Default)]
struct StratumSample {
    start: u64,
    tokens: f64,
    // A window is capped at 1 MiB plus up to three UTF-8 alignment bytes.
    bytes: u32,
    used_spans: bool,
}

impl StratumSample {
    fn density(&self) -> f64 {
        self.tokens / f64::from(self.bytes)
    }
}

fn validate_sample_options(options: SampleOptions) -> Result<(usize, usize, usize), Error> {
    if !options.max_relative_error.is_finite()
        || options.max_relative_error <= 0.0
        || options.max_relative_error >= 1.0
    {
        return Err(Error::Invalid(
            "max_relative_error must be in (0.0, 1.0)".into(),
        ));
    }
    const MAX_WINDOW_BYTES: usize = 1 << 20;
    if options.window_bytes < 64 || options.window_bytes > MAX_WINDOW_BYTES {
        return Err(Error::Invalid(format!(
            "window_bytes must be in [64, {MAX_WINDOW_BYTES}]"
        )));
    }
    if !options.max_sample_fraction.is_finite()
        || options.max_sample_fraction <= 0.0
        || options.max_sample_fraction > 1.0
    {
        return Err(Error::Invalid(
            "max_sample_fraction must be in (0.0, 1.0]".into(),
        ));
    }
    if options.max_strata < 4 {
        return Err(Error::Invalid("max_strata must be >= 4".into()));
    }
    if options.max_strata < options.min_strata {
        return Err(Error::Invalid("max_strata must be >= min_strata".into()));
    }
    if options.min_strata > MAX_ALLOWED_STRATA || options.max_strata > MAX_ALLOWED_STRATA {
        return Err(Error::Invalid(format!(
            "min_strata and max_strata must be <= {MAX_ALLOWED_STRATA}"
        )));
    }
    let max_strata = options.max_strata & !1;
    let min_strata = options
        .min_strata
        .max(4)
        .checked_next_multiple_of(2)
        .ok_or_else(|| Error::Invalid("min_strata overflow".into()))?
        .min(max_strata);
    Ok((min_strata, max_strata, options.window_bytes))
}

fn exact_sampled_count(counter: &Counter, tokens: u64, total_bytes: u64) -> SampledCount {
    SampledCount {
        tokens,
        lower_bound_95: tokens,
        upper_bound_95: tokens,
        quality: counter.text_quality(),
        method: counter.text_method().to_owned(),
        relative_error_95: 0.0,
        sampled_bytes: total_bytes,
        total_bytes,
        strata: 0,
        exact_fallback: true,
    }
}

fn make_sampled_count(
    counter: &Counter,
    tokens: u64,
    ci95: f64,
    sampled_bytes: u64,
    total_bytes: u64,
    samples: &[StratumSample],
) -> Option<SampledCount> {
    let margin = if tokens == 0 && ci95 > 0.0 {
        total_bytes.saturating_sub(sampled_bytes)
    } else {
        // Even a uniform fractional density can round down where the document
        // ends in one short token. Keep that integer uncertainty in the output.
        (((tokens as f64) * ci95).ceil() as u64).max(1)
    };
    let lower_bound_95 = tokens.saturating_sub(margin);
    let relative_error_95 = ci95.max(1.0 / tokens.max(1) as f64);
    let strata = samples.len();
    // A single island of text can get extrapolated across a mostly blank
    // document. Use the observed token mass to distinguish these sparse
    // windows from a high-variance sample of ordinary dense text.
    if total_bytes <= 1024 * 1024
        && lower_bound_95 == 0
        && relative_error_95 >= 1.0
        && (tokens == 0 || samples.iter().map(|s| s.tokens).sum::<f64>() <= strata as f64)
    {
        return None;
    }
    Some(SampledCount {
        tokens,
        lower_bound_95,
        upper_bound_95: tokens.saturating_add(margin),
        quality: Quality::Estimate,
        method: format!("sampled:{}", counter.text_method()),
        relative_error_95,
        sampled_bytes,
        total_bytes,
        strata,
        exact_fallback: false,
    })
}

/// Count whole tokens before `offset` plus the covered fraction of any crossing
/// token. Using only token starts can assign zero to every window on periodic
/// inputs when the token is wider than the window.
fn tokens_before(spans: &[std::ops::Range<usize>], offset: usize) -> f64 {
    let whole = spans.partition_point(|span| span.end <= offset);
    let partial = match spans.get(whole) {
        Some(span) if span.start < offset => (offset - span.start) as f64 / span.len() as f64,
        _ => 0.0,
    };
    whole as f64 + partial
}

/// Rounding the start down can expand a window by up to three bytes.
/// Keep that context when it fits the remaining sample budget.
fn align_window(text: &str, raw_start: usize, raw_end: usize, limit: usize) -> (usize, usize) {
    let start = text.floor_char_boundary(raw_start);
    let end = raw_end.min(start.saturating_add(limit));
    (start, text.floor_char_boundary(end))
}

// A 1 MiB window would otherwise reserve about 8 MiB of span storage
// per worker on 64-bit targets even for engines without source spans.
fn span_buffer(use_halo: bool, win: usize, edge_only: bool) -> Vec<std::ops::Range<usize>> {
    if !use_halo {
        return Vec::new();
    }
    let full = win / 2 + 32;
    Vec::with_capacity(if edge_only { full.min(96) } else { full })
}

fn eval_window_in_slice<'a>(
    counter: &Counter,
    slice: &'a str,
    start: usize,
    end: usize,
    use_halo: bool,
    spans_buf: &mut Vec<std::ops::Range<usize>>,
    cache: &mut crate::SampleCache<'a, '_>,
) -> Result<StratumSample, Error> {
    let end = end.min(slice.len());
    if end <= start {
        return Ok(StratumSample::default());
    }
    let bytes = u32::try_from(end - start)
        .map_err(|_| Error::Invalid("sample window exceeds u32".into()))?;
    let sample = |tokens, used_spans| StratumSample {
        start: start as u64,
        tokens,
        bytes,
        used_spans,
    };

    if let crate::Engine::WordPiece(wp) = counter.engine.as_ref()
        && let Some(tokens) = wp.sample_window(slice, start, end, HALO_BYTES)
    {
        return Ok(sample(tokens, false));
    }

    if use_halo {
        let h_start = slice.floor_char_boundary(start.saturating_sub(HALO_BYTES));
        // If an entire right halo continues the same run, its last token can
        // be clipped. Read farther only on this path to stabilize its length.
        let right = &slice.as_bytes()[end..];
        let lookahead = if right.len() > HALO_BYTES
            && right[..HALO_BYTES]
                .iter()
                .all(|&b| b == slice.as_bytes()[end - 1])
        {
            RUN_LOOKAHEAD
        } else {
            HALO_BYTES
        };
        let h_end = slice.ceil_char_boundary(end.saturating_add(lookahead).min(slice.len()));
        let window = &slice[h_start..h_end];
        let rel_start = start - h_start;
        let rel_end = end - h_start;
        // Split along two proven zero-crossing seams near `rel_start` and `rel_end` when a hoisted
        // `SampleCache` is active (or on >= 512 B windows) so `token_spans_into` only runs on
        // the tiny halo edges (~32-80 B) while the ~85% interior uses fast counting.
        if (!matches!(cache, crate::SampleCache::None) || rel_end - rel_start >= 512)
            && rel_end - rel_start >= 256
            && counter.supports_edge_seam_split(window)
        {
            let lo_near = (rel_start + 48).min(rel_end.saturating_sub(1));
            let lo_far = (rel_start + 192).min(rel_end.saturating_sub(1));
            let seam_lo = counter
                .find_stream_flush_cut(window, rel_start, lo_near)
                .or_else(|| {
                    (lo_far > lo_near)
                        .then(|| counter.find_stream_flush_cut(window, lo_near + 1, lo_far))
                        .flatten()
                });
            if let Some(seam_lo) = seam_lo
                && seam_lo + 128 <= rel_end
                && let Some(seam_hi) = counter.find_stream_flush_cut(
                    window,
                    rel_end.saturating_sub(192).max(seam_lo + 128),
                    rel_end,
                )
            {
                let left = if seam_lo == rel_start {
                    0.0
                } else {
                    counter.token_spans_into(&window[..seam_lo], spans_buf)?;
                    spans_buf.len() as f64 - tokens_before(spans_buf, rel_start)
                };
                let interior =
                    counter.count_interior_with_cache(&window[seam_lo..seam_hi], cache)?;
                let right = if seam_hi == rel_end {
                    0.0
                } else {
                    counter.token_spans_into(&window[seam_hi..], spans_buf)?;
                    tokens_before(spans_buf, rel_end - seam_hi)
                };
                return Ok(sample(left + interior as f64 + right, true));
            }
        }
        match counter.token_spans_into(window, spans_buf) {
            Ok(()) => {
                let tokens =
                    tokens_before(spans_buf, rel_end) - tokens_before(spans_buf, rel_start);
                return Ok(sample(tokens, true));
            }
            Err(Error::Unsupported(_)) => {}
            Err(e) => return Err(e),
        }
    }

    // For engines without source spans, subtract the left context's interior count.
    let h_start = slice.floor_char_boundary(start.saturating_sub(HALO_BYTES));
    let full = counter.count_interior_with_cache(&slice[h_start..end], cache)?;
    let prefix = if start > h_start {
        counter.count_interior_with_cache(&slice[h_start..start], cache)?
    } else {
        0
    };
    Ok(sample(full.saturating_sub(prefix) as f64, false))
}

/// Mean density, distinct coverage and Wolter successive differences in
/// one pass over sorted, nonempty windows. Each stratum has equal weight
/// even when refinement rounds use different window lengths.
fn sample_statistics(samples: &[StratumSample], n: u64) -> (u64, f64, f64) {
    let mut covered = 0;
    let mut end = 0;
    let mut sum = 0.0;
    let mut differences = 0.0;
    let mut previous = None;
    for sample in samples {
        let sample_end = sample.start + u64::from(sample.bytes);
        covered += sample_end.saturating_sub(sample.start.max(end));
        end = end.max(sample_end);
        let density = sample.density();
        sum += density;
        if let Some(prev) = previous {
            let delta = density - prev;
            differences += delta * delta;
        }
        previous = Some(density);
    }
    let m = samples.len() as f64;
    let mean = sum / m;
    if m < 3.0 || mean <= 0.0 {
        return (covered, mean, 1.0);
    }
    let f = (covered as f64 / n as f64).min(1.0);
    let variance: f64 = (1.0 - f) * differences / (2.0 * m * (m - 1.0));
    let ci = 1.96 * variance.sqrt() / mean;
    (covered, mean, if ci.is_finite() { ci } else { 1.0 })
}

/// Shared adaptive jittered stratified sampling loop used by both in-memory `&str` and
/// random-access `pread` file estimation. `None` requests a full count.
fn run_sampled_estimator(
    counter: &Counter,
    n: u64,
    options: SampleOptions,
    min_strata: usize,
    max_strata: usize,
    mut eval_batch: impl FnMut(&[(u64, u64)], usize) -> Result<Vec<StratumSample>, Error>,
) -> Result<Option<SampledCount>, Error> {
    let win = options.window_bytes as u64;
    let max_budget_bytes = ((n as f64) * options.max_sample_fraction).floor() as u64;
    let seed = n.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let effective_max_strata = usize::try_from(max_budget_bytes / win)
        .unwrap_or(max_strata)
        .max(min_strata)
        .min(max_strata);
    let cap = effective_max_strata.min(4096);
    let mut samples: Vec<StratumSample> = Vec::with_capacity(cap);
    let mut num_sub = min_strata;
    let mut occupied = Vec::with_capacity(cap);
    let mut targets = Vec::with_capacity(min_strata.min(cap));
    let mut remaining = max_budget_bytes;

    loop {
        occupied.clear();
        occupied.resize(num_sub, false);
        targets.clear();
        let num_sub_u128 = u128::from(num_sub as u64);
        let n_u128 = u128::from(n);
        for s in &samples {
            let mid = s.start + u64::from(s.bytes / 2);
            let slot = usize::try_from((u128::from(mid) * num_sub_u128) / n_u128)
                .unwrap_or(num_sub - 1)
                .min(num_sub - 1);
            occupied[slot] = true;
        }

        for (s, &taken) in occupied.iter().enumerate() {
            if taken {
                continue;
            }
            let lo = ((u128::from(s as u64) * n_u128) / num_sub_u128) as u64;
            let hi = (((u128::from((s + 1) as u64) * n_u128) / num_sub_u128) as u64).min(n);
            let len = hi.saturating_sub(lo);
            if len == 0 {
                continue;
            }
            // Split this stratum into nearly equal blocks of at most win bytes.
            // Reuse previous samples by midpoint when refining the partition.
            let blocks = len.div_ceil(win).max(1);
            let h = splitmix64(
                seed ^ ((num_sub as u64)
                    .wrapping_mul(1_000_003)
                    .wrapping_add((s as u64).wrapping_mul(2_654_435_761))),
            );
            let j = h % blocks;
            let start = lo + ((u128::from(j) * u128::from(len)) / u128::from(blocks)) as u64;
            let end = lo + ((u128::from(j + 1) * u128::from(len)) / u128::from(blocks)) as u64;
            if end > start {
                targets.push((start, end));
            }
        }

        // Divide the remaining bytes across new windows before UTF-8 alignment.
        // Earlier rounds can consume slightly more or less than their target.
        let limit = usize::try_from(remaining / targets.len().max(1) as u64).unwrap_or(usize::MAX);
        samples.extend(
            eval_batch(&targets, limit)?
                .into_iter()
                .filter(|s| s.bytes != 0),
        );
        samples.sort_unstable_by_key(|s| (s.start, s.bytes));
        if samples.is_empty() {
            return Ok(make_sampled_count(counter, 0, 1.0, 0, n, &samples));
        }
        let (unique_bytes, r_hat, ci95) = sample_statistics(&samples, n);

        let can_double = num_sub.saturating_mul(2) <= effective_max_strata;
        // Uniform regions can hide localized attachments. Treat variation smaller
        // than one token as uniform, including roundoff from fractional overlaps.
        let uniform = ci95 * r_hat * n as f64 <= 1.0;
        let bimodal_double = uniform && num_sub == min_strata && can_double;
        // Stop early on all-zero documents after one doubling rather than burning max_strata.
        let zero_doc_done = r_hat == 0.0 && num_sub >= min_strata.saturating_mul(2);
        if (!bimodal_double && ci95 <= options.max_relative_error) || !can_double || zero_doc_done {
            let est = (r_hat * (n as f64)).round() as u64;
            // Integer prefix subtraction can lose the same partial token
            // in every window on periodic text. More equal-size draws do
            // not remove that bias. Include it after adaptive refinement.
            // Even a span-capable engine can lose source offsets in windows
            // whose text changes under normalization. Charge only those windows
            // that actually used integer subtraction.
            let integer_windows = samples.iter().filter(|s| !s.used_spans).count();
            let ci95 = if est > 0 && integer_windows > 0 {
                let avg_tokens =
                    samples.iter().map(|s| s.tokens).sum::<f64>() / samples.len() as f64;
                let fraction = integer_windows as f64 / samples.len() as f64;
                ci95.max(fraction / avg_tokens.max(1.0))
            } else {
                ci95
            };
            return Ok(make_sampled_count(
                counter,
                est,
                ci95,
                unique_bytes,
                n,
                &samples,
            ));
        }
        remaining = max_budget_bytes.saturating_sub(unique_bytes);
        num_sub = num_sub.saturating_mul(2);
    }
}

#[cfg(all(feature = "fs", any(unix, windows)))]
fn read_exact_at_offset(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0usize;
        while done < buf.len() {
            let pos = offset.checked_add(done as u64).ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "file offset overflow")
            })?;
            let n = file.seek_read(&mut buf[done..], pos)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF during sampled file read",
                ));
            }
            done += n;
        }
        Ok(())
    }
}

#[cfg(all(feature = "fs", not(any(unix, windows))))]
fn read_exact_at_offset_serial(
    file: &mut File,
    buf: &mut [u8],
    offset: u64,
) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(buf)
}

/// Trim up to 3 leading UTF-8 continuation bytes (when not at BOF) and up to 3 trailing
/// incomplete UTF-8 lead bytes (when not at EOF) from a random-offset file slice, returning
/// `(valid_str, trim_left)` or an error if bytes are genuinely invalid UTF-8.
#[cfg(feature = "fs")]
fn trim_utf8_window(raw: &[u8], at_bof: bool, at_eof: bool) -> Result<(&str, usize), Error> {
    let mut lo = 0usize;
    if !at_bof {
        let max_lead = raw.len().min(3);
        while lo < max_lead && (raw[lo] & 0xC0) == 0x80 {
            lo += 1;
        }
    }
    match std::str::from_utf8(&raw[lo..]) {
        Ok(s) => Ok((s, lo)),
        Err(e) if !at_eof && e.error_len().is_none() => {
            let valid = std::str::from_utf8(&raw[lo..lo + e.valid_up_to()])
                .map_err(|err| Error::Invalid(format!("file is not valid UTF-8: {err}")))?;
            Ok((valid, lo))
        }
        Err(e) => Err(Error::Invalid(format!("file is not valid UTF-8: {e}"))),
    }
}

#[cfg(feature = "fs")]
struct FileWindowScratch {
    spans: Vec<std::ops::Range<usize>>,
    read: Vec<u8>,
}

#[cfg(feature = "fs")]
fn eval_file_window(
    counter: &Counter,
    #[cfg(any(unix, windows))] file: &File,
    #[cfg(not(any(unix, windows)))] file: &mut File,
    file_len: u64,
    range: (u64, u64),
    limit: usize,
    use_halo: bool,
    scratch: &mut FileWindowScratch,
) -> Result<StratumSample, Error> {
    let (start, end) = range;
    // First try the normal window. WordPiece only needs a wider read when
    // a word can run past either side of the supplied context.
    let mut halo = HALO_BYTES;
    let (raw, read_start, at_eof) = loop {
        // Both alignment steps can back up to three bytes per UTF-8 scalar.
        let margin = (halo + 8) as u64;
        let read_start = start.saturating_sub(margin);
        let lookahead = if use_halo { RUN_LOOKAHEAD } else { halo };
        let read_end = end.saturating_add((lookahead + 8) as u64).min(file_len);
        let read_len = usize::try_from(read_end.saturating_sub(read_start))
            .map_err(|_| Error::Invalid("sampled window exceeds addressable size".into()))?;
        if read_len == 0 {
            return Ok(StratumSample::default());
        }
        if scratch.read.len() < read_len {
            scratch.read.resize(read_len, 0);
        }
        let raw = &mut scratch.read[..read_len];
        #[cfg(any(unix, windows))]
        read_exact_at_offset(file, raw, read_start)?;
        #[cfg(not(any(unix, windows)))]
        read_exact_at_offset_serial(file, raw, read_start)?;
        let at_eof = read_end == file_len;
        if let crate::Engine::WordPiece(wp) = counter.engine.as_ref()
            && halo < wp.sample_halo()
        {
            // Any ASCII word boundary in the outer 32 bytes suffices. A
            // non-ASCII delimiter may cause one unnecessary wider read.
            let bounded = |bytes: &[u8]| {
                bytes
                    .iter()
                    .any(|&b| b.is_ascii() && wp.sample_boundary(char::from(b)))
            };
            if (read_start > 0 && !bounded(&raw[..HALO_BYTES]))
                || (!at_eof && !bounded(&raw[read_len - HALO_BYTES..]))
            {
                halo = wp.sample_halo();
                continue;
            }
        }
        break (raw, read_start, at_eof);
    };
    let (valid, trim_left) = match trim_utf8_window(raw, read_start == 0, at_eof) {
        Ok(res) => res,
        Err(e) if at_eof && file.metadata().ok().is_some_and(|m| m.len() > file_len) => {
            // File grew concurrently past `file_len` mid-scalar; treat trailing incomplete scalar
            // as an interior cut rather than an invalid EOF sequence.
            trim_utf8_window(raw, read_start == 0, false).map_err(|_| e)?
        }
        Err(e) => return Err(e),
    };
    if valid.is_empty() {
        return Ok(StratumSample::default());
    }
    let origin = read_start + trim_left as u64;
    let rel_start_raw = usize::try_from(start.saturating_sub(origin)).unwrap_or(valid.len());
    let rel_end_raw = usize::try_from(end.saturating_sub(origin)).unwrap_or(valid.len());
    let (rel_start, rel_end) = align_window(valid, rel_start_raw, rel_end_raw, limit);
    let mut no_cache = crate::SampleCache::None;
    let mut sample = eval_window_in_slice(
        counter,
        valid,
        rel_start,
        rel_end,
        use_halo,
        &mut scratch.spans,
        &mut no_cache,
    )?;
    sample.start += origin;
    Ok(sample)
}

// Namespace normalization runs before frame stripping and can inspect the
// first whitespace byte (e.g. following "<antml:"). Keep that byte so that
// a full-count fallback on the shortened prefix has identical semantics.
fn retain_frame_lookahead(body: u64, total_bytes: u64) -> u64 {
    body + u64::from(body < total_bytes)
}

/// Skip only the trailing padding absorbed by the model frame. No UTF-8
/// decoding is needed because every absorbed byte is ASCII.
#[cfg(feature = "fs")]
fn unpadded_file_len(file: &mut File, mut end: u64) -> std::io::Result<u64> {
    use std::io::{Read, Seek, SeekFrom};
    let mut block = [0u8; 8192];
    while end > 0 {
        let size = end.min(block.len() as u64) as usize;
        end -= size as u64;
        file.seek(SeekFrom::Start(end))?;
        file.read_exact(&mut block[..size])?;
        let keep = crate::claude::trailing_whitespace_start(&block[..size]);
        if keep != 0 {
            return Ok(end + keep as u64);
        }
    }
    Ok(0)
}

// File metadata and a caller-defined sampling budget can select a full
// count even when a contiguous buffer of that size cannot be allocated.
#[cfg(feature = "fs")]
fn read_for_full_count(reader: impl std::io::Read, n: u64) -> Result<String, Error> {
    use std::io::Read;
    let capacity =
        usize::try_from(n).map_err(|_| Error::Invalid("file exceeds addressable size".into()))?;
    let mut text = String::new();
    text.try_reserve_exact(capacity)
        .map_err(|_| Error::Invalid("cannot allocate full-count file buffer".into()))?;
    reader.take(n).read_to_string(&mut text)?;
    Ok(text)
}

#[cfg(all(test, feature = "fs"))]
#[test]
fn full_count_checks_size_and_limits_reads_to_the_snapshot() {
    assert!(matches!(
        read_for_full_count(std::io::empty(), u64::MAX),
        Err(Error::Invalid(_))
    ));
    assert_eq!(read_for_full_count(&b"abcdef"[..], 3).unwrap(), "abc");
    assert_eq!(read_for_full_count(&b"abc"[..], 6).unwrap(), "abc");
}

fn requires_full_count(n: u64, options: SampleOptions, min_strata: usize) -> bool {
    let budget = ((n as f64) * options.max_sample_fraction).floor() as u64;
    (min_strata as u64).saturating_mul(options.window_bytes as u64) >= budget
}

impl Counter {
    fn absorbs_trailing_whitespace(&self) -> bool {
        matches!(self.engine.as_ref(), crate::Engine::ClaudeModern(t) if t.absorbs_trailing_whitespace())
    }

    /// Sample deterministic windows with bounded context. Span-capable engines
    /// credit partial tokens by byte overlap and extend lookahead to 128 bytes
    /// on long repeated-byte runs. WordPiece credits partial
    /// runs with a tokenizer-specific lookaround that includes decomposed Hangul
    /// for NFC tokenizers. Other engines subtract the 32-byte left context's
    /// interior count. Profiles that absorb trailing ASCII whitespace retain
    /// only one byte of that suffix for normalization. Small inputs use full
    /// local counting. For up to 1 MiB of effective input, so do zero estimates
    /// and samples averaging at most one observed token per window with at
    /// least 100% relative uncertainty and a zero lower bound.
    pub fn estimate_sampled<'a>(
        &self,
        text: &'a str,
        options: SampleOptions,
    ) -> Result<SampledCount, Error> {
        let (min_strata, max_strata, win) = validate_sample_options(options)?;
        let total_bytes = text.len() as u64;
        let n = if self.absorbs_trailing_whitespace() {
            retain_frame_lookahead(
                crate::claude::trailing_whitespace_start(text.as_bytes()) as u64,
                total_bytes,
            )
        } else {
            total_bytes
        };
        let text = &text[..n as usize];
        if requires_full_count(n, options, min_strata) {
            return Ok(exact_sampled_count(
                self,
                self.text_tokens(text)?,
                total_bytes,
            ));
        }

        let use_halo = self.can_index_token_spans();
        #[cfg(feature = "parallel")]
        let num_threads = rayon::current_num_threads();
        #[cfg(not(feature = "parallel"))]
        let num_threads = 1usize;
        let multi_thread = num_threads > 1;
        let run_with_cache = |serial_cache: &mut crate::SampleCache<'a, '_>| {
            let mut serial_buf = if multi_thread {
                Vec::new()
            } else {
                span_buffer(use_halo, win, true)
            };
            run_sampled_estimator(
                self,
                n,
                options,
                min_strata,
                max_strata,
                |targets, limit| {
                    #[cfg(feature = "parallel")]
                    if multi_thread && targets.len() >= 16 {
                        use rayon::prelude::*;
                        let min_strata_for_cache = 4_096usize.div_ceil(win.max(1)).clamp(4, 16);
                        if targets.len() >= min_strata_for_cache * 2 {
                            let chunk_len =
                                (targets.len() / num_threads.max(1)).max(min_strata_for_cache);
                            let parts: Result<Vec<Vec<StratumSample>>, Error> = targets
                                .par_chunks(chunk_len)
                                .map(|chunk| {
                                    self.with_sample_cache(|cache| {
                                        let mut buf = span_buffer(use_halo, win, true);
                                        let mut out = Vec::with_capacity(chunk.len());
                                        for &(raw_s, raw_e) in chunk {
                                            let (s, e) = align_window(
                                                text,
                                                raw_s as usize,
                                                raw_e as usize,
                                                limit,
                                            );
                                            out.push(eval_window_in_slice(
                                                self, text, s, e, use_halo, &mut buf, cache,
                                            )?);
                                        }
                                        Ok(out)
                                    })
                                })
                                .collect();
                            let parts = parts?;
                            let mut flat = Vec::with_capacity(targets.len());
                            for p in parts {
                                flat.extend(p);
                            }
                            return Ok(flat);
                        }
                        return targets
                            .par_iter()
                            .with_min_len(4)
                            .map_init(
                                || span_buffer(use_halo, win, win >= 512),
                                |buf, &(raw_s, raw_e)| {
                                    let (s, e) =
                                        align_window(text, raw_s as usize, raw_e as usize, limit);
                                    let mut no_cache = crate::SampleCache::None;
                                    eval_window_in_slice(
                                        self,
                                        text,
                                        s,
                                        e,
                                        use_halo,
                                        buf,
                                        &mut no_cache,
                                    )
                                },
                            )
                            .collect();
                    }
                    if serial_buf.capacity() == 0 && use_halo {
                        serial_buf = span_buffer(true, win, true);
                    }
                    targets
                        .iter()
                        .map(|&(raw_s, raw_e)| {
                            let (s, e) = align_window(text, raw_s as usize, raw_e as usize, limit);
                            eval_window_in_slice(
                                self,
                                text,
                                s,
                                e,
                                use_halo,
                                &mut serial_buf,
                                serial_cache,
                            )
                        })
                        .collect()
                },
            )
        };
        let Some(mut estimate) = (if multi_thread {
            let mut no_cache = crate::SampleCache::None;
            run_with_cache(&mut no_cache)?
        } else {
            self.with_sample_cache(run_with_cache)?
        }) else {
            return Ok(exact_sampled_count(
                self,
                self.text_tokens(text)?,
                total_bytes,
            ));
        };
        estimate.total_bytes = total_bytes;
        Ok(estimate)
    }

    /// Random-access stratified sampling directly on a UTF-8 text file on disk without reading
    /// the entire file into memory.
    ///
    /// Small files and sparse samples use the same full-count fallbacks as
    /// [`Counter::estimate_sampled`]. Non-regular files such as pipes are rejected. For an
    /// in-memory string use [`Counter::estimate_sampled`]. Large regular files
    /// use positioned reads for each sample and its context. Profiles that
    /// absorb trailing ASCII whitespace scan backward over that suffix in
    /// fixed-size blocks. Bytes outside the reads are not validated as UTF-8.
    #[cfg(feature = "fs")]
    pub fn estimate_file_sampled(
        &self,
        path: impl AsRef<Path>,
        options: SampleOptions,
    ) -> Result<SampledCount, Error> {
        let file = crate::file_input::input(path.as_ref())?;
        self.estimate_open_file_sampled(file, options)
    }

    /// Random-access stratified sampling on an already-open [`File`] handle (avoids double open/stat
    /// in callers like `count-dir` that already probed the file header).
    #[cfg(feature = "fs")]
    #[doc(hidden)]
    pub fn estimate_open_file_sampled(
        &self,
        mut file: File,
        options: SampleOptions,
    ) -> Result<SampledCount, Error> {
        let (min_strata, max_strata, win) = validate_sample_options(options)?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(Error::Invalid("sampling requires a regular file".into()));
        }
        let total_bytes = meta.len();
        let n = if self.absorbs_trailing_whitespace()
            && !requires_full_count(total_bytes, options, min_strata)
        {
            retain_frame_lookahead(unpadded_file_len(&mut file, total_bytes)?, total_bytes)
        } else {
            total_bytes
        };

        let full_count = |mut file: File| -> Result<SampledCount, Error> {
            use std::io::{Seek, SeekFrom};
            file.seek(SeekFrom::Start(0))?;
            let text = read_for_full_count(file, n)?;
            if (text.len() as u64) < n {
                return self.estimate_sampled(&text, options);
            }
            Ok(exact_sampled_count(
                self,
                self.text_tokens(&text)?,
                total_bytes,
            ))
        };
        if requires_full_count(n, options, min_strata) {
            return full_count(file);
        }

        let use_halo = self.can_index_token_spans();
        let new_scratch = || FileWindowScratch {
            spans: span_buffer(use_halo, win, win >= 2048),
            read: Vec::with_capacity(win.saturating_add(HALO_BYTES + RUN_LOOKAHEAD + 16)),
        };
        #[cfg(not(any(unix, windows)))]
        let file_cell = std::cell::RefCell::new(&mut file);
        let evaluate = |targets: &[(u64, u64)], limit| {
            #[cfg(any(unix, windows))]
            {
                let eval_one = |scratch: &mut FileWindowScratch, &range: &(u64, u64)| {
                    eval_file_window(self, &file, n, range, limit, use_halo, scratch)
                };
                #[cfg(feature = "parallel")]
                if targets.len() >= 16 {
                    use rayon::prelude::*;
                    return targets
                        .par_iter()
                        .with_min_len(4)
                        .map_init(new_scratch, eval_one)
                        .collect();
                }
                let mut scratch = new_scratch();
                targets.iter().map(|t| eval_one(&mut scratch, t)).collect()
            }
            #[cfg(not(any(unix, windows)))]
            {
                let mut f = file_cell.borrow_mut();
                let mut scratch = new_scratch();
                targets
                    .iter()
                    .map(|&range| {
                        eval_file_window(self, &mut f, n, range, limit, use_halo, &mut scratch)
                    })
                    .collect()
            }
        };
        let result = run_sampled_estimator(self, n, options, min_strata, max_strata, evaluate);
        #[cfg(not(any(unix, windows)))]
        drop(file_cell);
        match result {
            Ok(None) => full_count(file),
            Ok(Some(mut estimate)) => {
                estimate.total_bytes = total_bytes;
                Ok(estimate)
            }
            // If the file shrank concurrently between metadata() and pread(), re-stat and
            // bound any in-memory fallback so a concurrent shrink on a multi-GB file never OOMs.
            Err(Error::Io(ref io_err)) if io_err.kind() == std::io::ErrorKind::UnexpectedEof => {
                use std::io::{Read, Seek, SeekFrom};
                const MAX_SHRINK_INMEM_BYTES: u64 = 16 * 1024 * 1024;
                let shrunk_len = file.metadata()?.len();
                if shrunk_len <= MAX_SHRINK_INMEM_BYTES {
                    file.seek(SeekFrom::Start(0))?;
                    let mut text = String::new();
                    file.take(MAX_SHRINK_INMEM_BYTES.saturating_add(1))
                        .read_to_string(&mut text)?;
                    self.estimate_sampled(&text, options)
                } else {
                    Err(Error::Io(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "file shrank concurrently during sampled read",
                    )))
                }
            }
            Err(e) => Err(e),
        }
    }

    /// Hard context-window gate with O(1) and O(limit) proven short-circuits and automatic
    /// full-count escalation.
    ///
    /// Returns a definitive `fits` verdict without full-document counting **only** when the
    /// result is mathematically proven: no input/context limit configured, `reserved_output`
    /// alone already exceeds a limit, `bytes_upper_bound_tokens()` proves `text.len() <= limit`,
    /// or the maximum token width or a bounded prefix scan proves overflow on a large input
    /// whose 95% sampled lower bound already exceeds the cap. Whenever unread bytes could still
    /// flip the budget decision (such as an embedded Base64 blob inside a near-limit document),
    /// escalates automatically to full counting (`estimate.exact_fallback == true`) so callers
    /// never suffer silent overflows.
    ///
    /// `provisional` is `false` when the admission verdict (`context.fits`) is proven on an
    /// exact tokenizer (either via proven byte/output bounds or full counting) and `true` when
    /// the underlying tokenizer itself is `Quality::Estimate`. Callers who explicitly accept
    /// statistical risk in exchange for avoiding full-document scans can call
    /// [`Counter::check_context_sampled_provisional`].
    pub fn check_context_sampled(
        &self,
        text: &str,
        reserved_output: u64,
        limits: Option<ModelLimits>,
        options: SampleOptions,
    ) -> Result<SampledContextCheck, Error> {
        let (min_strata, _, win) = validate_sample_options(options)?;
        let active_limits = limits.or(self.model().limits).unwrap_or_default();
        let model_is_estimate = self.text_quality() != Quality::Exact;

        let finish = |mut estimate: SampledCount| {
            // An overestimate can overflow the reservation sum even if the
            // actual total is representable. Only reject a verified overflow.
            if !estimate.exact_fallback && estimate.tokens.checked_add(reserved_output).is_none() {
                estimate = exact_sampled_count(self, self.text_tokens(text)?, text.len() as u64);
            }
            Ok(SampledContextCheck {
                context: active_limits.check(estimate.tokens, reserved_output)?,
                provisional: model_is_estimate,
                estimate,
            })
        };

        // 1–2. No input/context cap to prove, or output alone already fails.
        if (active_limits.context_window.is_none() && active_limits.max_input_tokens.is_none())
            || active_limits.check(0, reserved_output)?.fits == Some(false)
        {
            return finish(self.estimate_sampled(text, options)?);
        }

        // 3. Proven O(1) upper bound: on byte-bounded backends (`tokens <= text.len()`),
        //    if the raw byte length already fits with zero overflow, `fits == Some(true)`
        //    is mathematically guaranteed regardless of unread content.
        let byte_bound = text.len() as u64;
        if self.bytes_upper_bound_tokens()
            && active_limits
                .check(byte_bound, reserved_output)
                .is_ok_and(|c| c.fits == Some(true))
        {
            let est = self.estimate_sampled(text, options)?;
            let bounded_tokens = est.tokens.min(byte_bound);
            let context = active_limits.check(bounded_tokens, reserved_output)?;
            return Ok(SampledContextCheck {
                provisional: model_is_estimate,
                estimate: est,
                context,
            });
        }

        // 3b. On large documents whose sampled 95% lower bound already strictly
        //     exceeds the effective input cap, use token width or a bounded prefix
        //     scan to mathematically prove `fits == Some(false)` without
        //     tokenizing the entire multi-megabyte tail. Near-limit or localized-blob documents
        //     (where `lower_bound_95 <= eff_limit`) still escalate cleanly to exact full counting.
        let effective_input_limit = match (
            active_limits
                .context_window
                .map(|cw| cw.saturating_sub(reserved_output)),
            active_limits.max_input_tokens,
        ) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        let max_budget_bytes = ((byte_bound as f64) * options.max_sample_fraction).floor() as u64;
        if let Some(eff_limit) = effective_input_limit
            && byte_bound > 0
            && (min_strata as u64).saturating_mul(win as u64) < max_budget_bytes
            && byte_bound > eff_limit.saturating_mul(4)
        {
            let est = self.estimate_sampled(text, options)?;
            // Sparse samples and inputs with absorbed frame padding can
            // already have fallen back to a full local count.
            if est.exact_fallback {
                return finish(est);
            }
            if est.lower_bound_95 > eff_limit {
                if self.exceeds_byte_capacity(byte_bound, eff_limit) {
                    return finish(est);
                }
                // On large multi-core over-limit documents (`eff_limit >= 16k`), counting one
                // proven zero-crossing prefix slice in parallel proves `tokens(text) > eff_limit`
                // 3-5x faster than a single-threaded ~450 KB `budget_prefix_hint` scan.
                #[cfg(feature = "parallel")]
                if eff_limit >= 16_384
                    && text.len() >= 131_072
                    && rayon::current_num_threads() > 1
                    && est.tokens > 0
                {
                    let est_bytes = (eff_limit as f64 / (est.tokens as f64 / byte_bound as f64)
                        * 1.25)
                        .ceil() as usize;
                    let target = est_bytes.clamp(65_536, text.len() / 2);
                    let search_hi = target.saturating_add(8_192).min(text.len() - 1);
                    if target < search_hi
                        && let Some(cut) = self.find_stream_flush_cut(text, target, search_hi)
                        && self.text_tokens(&text[..cut])? > eff_limit
                    {
                        return finish(est);
                    }
                }
                match self.budget_prefix_hint(text, eff_limit) {
                    Some(crate::PrefixHint::Fits(exact)) => {
                        return finish(exact_sampled_count(self, exact, byte_bound));
                    }
                    Some(
                        crate::PrefixHint::Exceeded { .. } | crate::PrefixHint::ExceededSeam { .. },
                    ) => return finish(est),
                    Some(crate::PrefixHint::Aborted { .. }) | None => {}
                }
            }
        }

        // 4. Unproven without reading the full document: escalate to full counting so a hard
        //    admission gate never approves an over-limit document with a localized dense blob.
        let exact = self.text_tokens(text)?;
        finish(exact_sampled_count(self, exact, byte_bound))
    }

    /// Opt-in provisional context check backed by stratified sampling.
    ///
    /// Evaluates [`Counter::estimate_sampled`] first and accepts the sampled verdict whenever
    /// both ends of a statistical guard band (at least 1%) agree on `limits`,
    /// marking `provisional = true` whenever the result has not escalated to a full count on
    /// an exact tokenizer. Because unread regions of a document can contain localized
    /// high-density payloads (e.g., Base64 attachments), use [`Counter::check_context_sampled`]
    /// for hard admission limits.
    pub fn check_context_sampled_provisional(
        &self,
        text: &str,
        reserved_output: u64,
        limits: Option<ModelLimits>,
        options: SampleOptions,
    ) -> Result<SampledContextCheck, Error> {
        let active_limits = limits.or(self.model().limits).unwrap_or_default();
        let model_is_estimate = self.text_quality() != Quality::Exact;
        let est = self.estimate_sampled(text, options)?;
        if est.exact_fallback
            || (active_limits.context_window.is_none() && active_limits.max_input_tokens.is_none())
        {
            let context = active_limits.check(est.tokens, reserved_output)?;
            return Ok(SampledContextCheck {
                provisional: !est.exact_fallback || model_is_estimate,
                estimate: est,
                context,
            });
        }
        // A flat sample has only the one-token rounding floor. Keep the
        // wider guard in that case because there is no measured variation.
        let guard_rel = if est.relative_error_95 <= 1.0 / est.tokens.max(1) as f64 {
            0.05
        } else {
            (est.relative_error_95 * 2.0).max(0.01)
        };
        let guard = ((est.tokens as f64) * guard_rel).ceil() as u64;
        let lo = est.tokens.saturating_sub(guard);
        let hi = est.tokens.saturating_add(guard);
        if lo > 0 && lo.checked_add(reserved_output).is_none() {
            return Err(Error::Invalid(
                "input plus output reservation exceeds u64".into(),
            ));
        }
        let sparse_sample = !text.is_empty()
            && (est.tokens == 0 || est.tokens.saturating_mul(20) < text.len() as u64);
        if sparse_sample {
            let safe_by_byte_bound = self.bytes_upper_bound_tokens()
                && active_limits
                    .check(text.len() as u64, reserved_output)
                    .is_ok_and(|c| {
                        c.input_overflow == 0
                            && c.output_overflow == 0
                            && c.context_overflow.unwrap_or(0) == 0
                    });
            if !safe_by_byte_bound {
                let exact = self.text_tokens(text)?;
                let context = active_limits.check(exact, reserved_output)?;
                return Ok(SampledContextCheck {
                    estimate: exact_sampled_count(self, exact, text.len() as u64),
                    context,
                    provisional: model_is_estimate,
                });
            }
            if est.tokens == 0 {
                let context = active_limits.check(0, reserved_output)?;
                return Ok(SampledContextCheck {
                    provisional: true,
                    estimate: est,
                    context,
                });
            }
        }
        if guard > 0 && hi.checked_add(reserved_output).is_some() {
            let check_lo = active_limits.check(lo, reserved_output)?;
            let check_hi = active_limits.check(hi, reserved_output)?;
            if check_lo.fits == check_hi.fits
                && (check_lo.input_overflow == 0) == (check_hi.input_overflow == 0)
                && (check_lo.context_overflow == Some(0)) == (check_hi.context_overflow == Some(0))
            {
                let context = active_limits.check(est.tokens, reserved_output)?;
                return Ok(SampledContextCheck {
                    provisional: true,
                    estimate: est,
                    context,
                });
            }
        }
        let exact = self.text_tokens(text)?;
        let context = active_limits.check(exact, reserved_output)?;
        Ok(SampledContextCheck {
            estimate: exact_sampled_count(self, exact, text.len() as u64),
            context,
            provisional: model_is_estimate,
        })
    }
}

#[cfg(test)]
mod wave10_sample_tests {
    use super::*;
    use crate::Options;

    #[test]
    fn edge_seam_split_and_sample_cache_match_full_window() {
        let mut doc = String::new();
        for i in 0..40 {
            doc.push_str(&format!(
                "pub fn compute_metric_{i}(input: &[u8]) -> usize {{\n    let mut total = {i};\n    // JSON: {{\"key_{i}\": \"value\", \"nested\": [1, 2, 3]}} — 日本語テスト 🚀\n    for &b in input {{\n        total = total.wrapping_add(b as usize);\n    }}\n    total\n}}\n"
            ));
        }
        doc.push_str(&"a".repeat(200));
        doc.push_str("\n    indented trailing line with spaces    \n");

        let windows: Vec<(usize, usize)> = vec![
            (0, 1024),
            (17, 1041),
            (513, 1537),
            (1999, 3023),
            (doc.len() - 1024, doc.len()),
            (doc.len() - 400, doc.len() - 10),
        ];

        for model in ["gpt-6.3-astra", "gpt-4o", "claude-opus-5-5"] {
            let Ok(counter) = Counter::new(model, Options::default()) else {
                continue;
            };
            let use_halo = counter.can_index_token_spans();
            let mut spans_fast = Vec::new();
            let mut spans_ref = Vec::new();
            let mut no_cache = crate::SampleCache::None;

            counter.with_sample_cache(|cache| {
                for &(raw_s, raw_e) in &windows {
                    let s = doc.floor_char_boundary(raw_s);
                    let e = doc.floor_char_boundary(raw_e);
                    let fast = eval_window_in_slice(
                        &counter,
                        &doc,
                        s,
                        e,
                        use_halo,
                        &mut spans_fast,
                        cache,
                    )
                    .unwrap();
                    let reference = eval_window_in_slice(
                        &counter,
                        &doc,
                        s,
                        e,
                        use_halo,
                        &mut spans_ref,
                        &mut no_cache,
                    )
                    .unwrap();
                    assert_eq!(fast.used_spans, reference.used_spans, "{model} [{s}..{e}]");
                    assert!(
                        (fast.tokens - reference.tokens).abs() < 1e-12,
                        "{model} [{s}..{e}]: fast={} ref={}",
                        fast.tokens,
                        reference.tokens
                    );
                }
            });
        }
    }
}
