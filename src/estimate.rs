//! High-bandwidth, low-energy adaptive stratified token estimation alongside Lexcount's exact engines.
//!
//! [`Counter::estimate_sampled`] draws deterministic, jittered binary-tree strata across large
//! documents (eliminating periodic aliasing and length bias), tokenizes only the sampled windows
//! with the model's real tokenizer engine, and doubles the stratum count until the empirical 95%
//! confidence half-width (Taylor-linearized successive-differences ratio estimator) is
//! `<= max_relative_error` (default `0.01` = 1%).
//!
//! Edge-cutting bias is eliminated without per-model magic constants: span-capable engines
//! (`o200k`/`cl100k`, HF ByteLevel/Metaspace BPE, pure-Rust SentencePiece) use a 32-byte context
//! halo via `token_spans()` (exact partition of unity), while all other engines (Claude DFA,
//! HF Unigram, WordPiece, Kimi, Grok, Inkling) use a 32-byte telescoping left-halo
//! `count_interior(h..end) - count_interior(h..start)` that cancels left-edge cuts identically,
//! cancels right-edge cut bias in expectation, and suppresses prompt framing / synthetic prefixes.
//!
//! For huge files on disk, [`Counter::estimate_file_sampled`] reads only the sampled ~1.3 KiB
//! windows via safe random-access `pread` / `seek_read` (avoiding full-file I/O and RAM copies),
//! and [`Counter::check_context_sampled`] gates on conservative ~3.9σ confidence bounds with
//! automatic exact escalation near context-window limits.
use crate::{ContextCheck, Count, Counter, Error, ModelLimits, Quality};
use serde::{Deserialize, Serialize};
#[cfg(feature = "fs")]
use std::{fs::File, path::Path};

const HALO_BYTES: usize = 32;
const MAX_ALLOWED_STRATA: usize = 1 << 20;

/// Configuration for [`Counter::estimate_sampled`], [`Counter::estimate_file_sampled`], and
/// [`Counter::check_context_sampled`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SampleOptions {
    /// Target 95% confidence relative error half-width (default `0.01` = 1.0%).
    pub max_relative_error: f64,
    /// Target UTF-8 byte length of each sampled window (default `1024`).
    pub window_bytes: usize,
    /// Minimum number of strata sampled before checking early stopping (default `32`, rounded to even `>= 4`).
    pub min_strata: usize,
    /// Maximum number of strata sampled before returning the current estimate (default `1024`).
    pub max_strata: usize,
    /// Maximum fraction of `text.len()` allowed to be sampled before falling back to exact
    /// counting (default `0.25`). Prevents wasted work on small/medium inputs.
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
/// including empirical 95% confidence bounds.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SampledCount {
    /// Estimated (or exact, when `exact_fallback` is true) token count.
    pub tokens: u64,
    /// Conservative 95% lower bound (`tokens` when `exact_fallback` is true).
    pub lower_bound_95: u64,
    /// Conservative 95% upper bound (`tokens` when `exact_fallback` is true).
    pub upper_bound_95: u64,
    /// Fidelity tier (`Quality::Estimate` when sampled, or the counter's exact quality on fallback).
    pub quality: Quality,
    /// Method label (`"sampled:<method>"` or `<method>` on exact fallback).
    pub method: String,
    /// Empirical 95% confidence relative error half-width (e.g., `0.008` = `±0.8%`; `0.0` on exact fallback).
    pub relative_error_95: f64,
    /// Total UTF-8 bytes tokenized across all sampled strata (equals `total_bytes` on exact fallback).
    pub sampled_bytes: u64,
    /// Total UTF-8 byte length of the input document.
    pub total_bytes: u64,
    /// Number of strata evaluated (`0` on exact fallback).
    pub strata: usize,
    /// True when the input was small enough (or near a context limit) that exact counting ran directly.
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
    /// Context-window check evaluated against the model's limits (or caller override).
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

#[derive(Clone, Copy)]
struct StratumSample {
    start: u64,
    end: u64,
    tokens: u64,
    bytes: u64,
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
    strata: usize,
) -> SampledCount {
    let margin = if tokens == 0 && ci95 > 0.0 {
        total_bytes.saturating_sub(sampled_bytes)
    } else {
        ((tokens as f64) * ci95).ceil() as u64
    };
    SampledCount {
        tokens,
        lower_bound_95: tokens.saturating_sub(margin),
        upper_bound_95: tokens.saturating_add(margin),
        quality: Quality::Estimate,
        method: format!("sampled:{}", counter.text_method()),
        relative_error_95: ci95,
        sampled_bytes,
        total_bytes,
        strata,
        exact_fallback: false,
    }
}

/// Evaluate one fixed-width target window `[start, end)` inside `slice` with zero edge-cutting bias:
/// 1. On span-capable engines (`gpt-4o`, HF ByteLevel/Metaspace BPE, pure-Rust SentencePiece):
///    partition-of-unity 32-byte context halo via `token_spans()`, counting only tokens whose
///    `span.start` falls inside `[start, end)` (exact zero edge bias and zero length variance).
/// 2. On all other engines (Claude DFA, HF Unigram, WordPiece, Kimi, Grok, Inkling):
///    32-byte telescoping left-halo `count_interior(h..end) - count_interior(h..start)` where
///    `h = start - 32`: left-edge cuts at `h` cancel identically, right-edge cut bias at `end`
///    and `start` cancel in expectation, and interior mode suppresses prompt framing / dummy prefixes.
fn eval_window_in_slice(
    counter: &Counter,
    slice: &str,
    start: usize,
    end: usize,
    use_halo: bool,
    spans_buf: &mut Vec<std::ops::Range<usize>>,
) -> Result<(u64, u64), Error> {
    if end <= start || start >= slice.len() {
        return Ok((0, 0));
    }
    let end = end.min(slice.len());

    // 1. Partition-of-unity 32-byte context halo on span-capable engines (reusing `spans_buf`).
    if use_halo {
        let h_start = slice.floor_char_boundary(start.saturating_sub(HALO_BYTES));
        let h_end = slice.ceil_char_boundary(end.saturating_add(HALO_BYTES).min(slice.len()));
        let rel_start = start - h_start;
        let rel_end = end - h_start;
        match counter.token_spans_into(&slice[h_start..h_end], spans_buf) {
            Ok(()) => {
                let tok = spans_buf
                    .iter()
                    .filter(|r| r.start >= rel_start && r.start < rel_end)
                    .count() as u64;
                return Ok((tok, (end - start) as u64));
            }
            Err(Error::Unsupported(_)) => {}
            Err(e) => return Err(e),
        }
    }

    // 2. Universal 32-byte telescoping left-halo via frame-free interior counting:
    //    C(h, end) - C(h, start) cancels left-edge cuts identically and right-edge cut bias in expectation.
    let h_start = slice.floor_char_boundary(start.saturating_sub(HALO_BYTES));
    let full = counter.count_interior_slice(&slice[h_start..end])?;
    let prefix = if start > h_start {
        counter.count_interior_slice(&slice[h_start..start])?
    } else {
        0
    };
    Ok((full.saturating_sub(prefix), (end - start) as u64))
}

/// Compute Wolter's overlapping successive-differences 95% relative CI over equal-stratum
/// per-window token densities (`r_i = t_i / b_i`), using deduplicated unique byte coverage
/// for the finite-population correction `1 - f`. Equal-stratum density weighting avoids up to
/// 2x skew when dyadic refinement rounds draw narrower block widths than earlier rounds.
fn ratio_ci95_successive(
    samples: &[StratumSample],
    n: u64,
    r_hat: f64,
    unique_covered_bytes: u64,
) -> f64 {
    let m = samples.len();
    if m < 3 || r_hat <= 0.0 {
        return 1.0;
    }
    let f = ((unique_covered_bytes as f64) / (n as f64)).min(1.0);
    let mut diff_ss = 0.0f64;
    let mut prev_r = (samples[0].tokens as f64) / (samples[0].bytes as f64);
    for s in &samples[1..] {
        let r = (s.tokens as f64) / (s.bytes as f64);
        let d = r - prev_r;
        diff_ss += d * d;
        prev_r = r;
    }
    let var_r = (1.0 - f) * diff_ss / (2.0 * (m as f64) * ((m - 1) as f64));
    let ci = 1.96 * var_r.max(0.0).sqrt() / r_hat;
    if ci.is_finite() { ci } else { 1.0 }
}

fn stratum_mean_density(samples: &[StratumSample]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples
        .iter()
        .map(|s| (s.tokens as f64) / (s.bytes as f64))
        .sum();
    sum / (samples.len() as f64)
}

fn unique_union_bytes(sorted_samples: &[StratumSample]) -> u64 {
    let mut total = 0u64;
    let mut cur_end = 0u64;
    for s in sorted_samples {
        if s.end > cur_end {
            total = total.saturating_add(s.end - s.start.max(cur_end));
            cur_end = s.end;
        }
    }
    total
}

/// Shared adaptive jittered stratified sampling loop used by both in-memory `&str` and
/// random-access `pread` file estimation.
fn run_sampled_estimator(
    counter: &Counter,
    n: u64,
    options: SampleOptions,
    min_strata: usize,
    max_strata: usize,
    eval_batch: impl Fn(&[(u64, u64)]) -> Result<Vec<(u64, u64, u64)>, Error>,
) -> Result<SampledCount, Error> {
    let win = options.window_bytes as u64;
    let max_budget_bytes = ((n as f64) * options.max_sample_fraction).floor() as u64;
    let seed = n.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let budget_strata = usize::try_from(max_budget_bytes / win)
        .unwrap_or(max_strata)
        .max(min_strata)
        .min(max_strata);
    let effective_max_strata = budget_strata.max(min_strata);
    let cap = effective_max_strata.min(4096);
    let mut samples: Vec<StratumSample> = Vec::with_capacity(cap);
    let mut num_sub = min_strata;
    let mut last_ci95 = 1.0f64;

    loop {
        let mut occupied = vec![false; num_sub];
        let num_sub_u128 = u128::from(num_sub as u64);
        let n_u128 = u128::from(n);
        for s in &samples {
            let mid = s.start + (s.end - s.start) / 2;
            let slot = usize::try_from((u128::from(mid) * num_sub_u128) / n_u128)
                .unwrap_or(num_sub - 1)
                .min(num_sub - 1);
            occupied[slot] = true;
        }

        let mut targets: Vec<(u64, u64)> = Vec::new();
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
            // Partition [lo, hi) into disjoint equal-width blocks (<= win bytes each) and draw one
            // uniformly so every byte — including document and stratum boundaries — has exact 1/k
            // inclusion probability with zero cross-stratum overlap.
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

        let results = eval_batch(&targets)?;
        for (tokens, aligned_start, aligned_end) in results {
            let bytes = aligned_end.saturating_sub(aligned_start);
            if bytes > 0 {
                samples.push(StratumSample {
                    start: aligned_start,
                    end: aligned_end,
                    tokens,
                    bytes,
                });
            }
        }

        samples.sort_unstable_by_key(|s| (s.start, s.end));
        if samples.is_empty() {
            break;
        }
        let sampled_tokens: u64 = samples.iter().map(|s| s.tokens).sum();
        let unique_bytes = unique_union_bytes(&samples);
        let r_hat = stratum_mean_density(&samples);
        let ci95 = ratio_ci95_successive(&samples, n, r_hat, unique_bytes);
        last_ci95 = ci95;

        let can_double = num_sub.saturating_mul(2) <= effective_max_strata;
        // If empirical variance collapsed to exact zero on the initial pass (e.g., all initial
        // windows hit a uniform prefix/padding region of a bimodal document), double once more.
        let bimodal_double = ci95 == 0.0 && num_sub == min_strata && can_double;
        // Stop early on all-zero documents after one doubling rather than burning max_strata.
        let zero_doc_done = sampled_tokens == 0 && num_sub >= min_strata.saturating_mul(2);
        if (!bimodal_double && ci95 <= options.max_relative_error) || !can_double || zero_doc_done {
            let est = (r_hat * (n as f64)).round() as u64;
            return Ok(make_sampled_count(
                counter,
                est,
                ci95,
                unique_bytes,
                n,
                samples.len(),
            ));
        }
        num_sub = num_sub.saturating_mul(2);
    }

    let unique_bytes = unique_union_bytes(&samples);
    let est = if !samples.is_empty() {
        (stratum_mean_density(&samples) * (n as f64)).round() as u64
    } else {
        0
    };
    Ok(make_sampled_count(
        counter,
        est,
        last_ci95,
        unique_bytes,
        n,
        samples.len(),
    ))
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
fn eval_file_window_with_reader(
    counter: &Counter,
    file: &File,
    file_len: u64,
    range: (u64, u64),
    use_halo: bool,
    scratch: &mut FileWindowScratch,
    read_at: impl FnOnce(&mut [u8], u64) -> std::io::Result<()>,
) -> Result<(u64, u64, u64), Error> {
    let (start, end) = range;
    // 4-byte UTF-8 scalars at both `start` and `floor(start) - HALO_BYTES` can back up
    // by up to 3 bytes each (3 + 32 + 3 = 38 bytes); +8 guarantees full halo alignment.
    let margin = (HALO_BYTES + 8) as u64;
    let read_start = start.saturating_sub(margin);
    let read_end = end.saturating_add(margin).min(file_len);
    let read_len = usize::try_from(read_end.saturating_sub(read_start))
        .map_err(|_| Error::Invalid("sampled window exceeds addressable size".into()))?;
    if read_len == 0 {
        return Ok((0, start, start));
    }
    if scratch.read.len() < read_len {
        scratch.read.resize(read_len, 0);
    }
    let raw = &mut scratch.read[..read_len];
    read_at(raw, read_start)?;
    let at_eof = read_end == file_len;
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
        return Ok((0, start, start));
    }
    let origin = read_start + trim_left as u64;
    let rel_start_raw = usize::try_from(start.saturating_sub(origin)).unwrap_or(valid.len());
    let rel_end_raw = usize::try_from(end.saturating_sub(origin)).unwrap_or(valid.len());
    let rel_start = valid.floor_char_boundary(rel_start_raw.min(valid.len()));
    let rel_end = valid.floor_char_boundary(rel_end_raw.min(valid.len()));
    let (tok, bytes) = eval_window_in_slice(
        counter,
        valid,
        rel_start,
        rel_end,
        use_halo,
        &mut scratch.spans,
    )?;
    let aligned_start = origin + rel_start as u64;
    Ok((tok, aligned_start, aligned_start + bytes))
}

#[cfg(all(feature = "fs", any(unix, windows)))]
fn eval_file_window(
    counter: &Counter,
    file: &File,
    file_len: u64,
    range: (u64, u64),
    use_halo: bool,
    scratch: &mut FileWindowScratch,
) -> Result<(u64, u64, u64), Error> {
    eval_file_window_with_reader(
        counter,
        file,
        file_len,
        range,
        use_halo,
        scratch,
        |buf, off| read_exact_at_offset(file, buf, off),
    )
}

#[cfg(all(feature = "fs", not(any(unix, windows))))]
fn eval_file_window_serial(
    counter: &Counter,
    file: &mut File,
    file_len: u64,
    range: (u64, u64),
    use_halo: bool,
    scratch: &mut FileWindowScratch,
) -> Result<(u64, u64, u64), Error> {
    // Non-Unix/non-Windows targets (e.g. WASI) lack stateless pread; read serially with `&mut File`
    // without `try_clone()` to avoid shared-offset data races and WASI `Unsupported` errors.
    let (start, end) = range;
    let margin = (HALO_BYTES + 8) as u64;
    let read_start = start.saturating_sub(margin);
    let read_end = end.saturating_add(margin).min(file_len);
    let read_len = usize::try_from(read_end.saturating_sub(read_start))
        .map_err(|_| Error::Invalid("sampled window exceeds addressable size".into()))?;
    if read_len == 0 {
        return Ok((0, start, start));
    }
    if scratch.read.len() < read_len {
        scratch.read.resize(read_len, 0);
    }
    let raw = &mut scratch.read[..read_len];
    read_exact_at_offset_serial(file, raw, read_start)?;
    let at_eof = read_end == file_len;
    let (valid, trim_left) = match trim_utf8_window(raw, read_start == 0, at_eof) {
        Ok(res) => res,
        Err(e) if at_eof && file.metadata().ok().is_some_and(|m| m.len() > file_len) => {
            trim_utf8_window(raw, read_start == 0, false).map_err(|_| e)?
        }
        Err(e) => return Err(e),
    };
    if valid.is_empty() {
        return Ok((0, start, start));
    }
    let origin = read_start + trim_left as u64;
    let rel_start_raw = usize::try_from(start.saturating_sub(origin)).unwrap_or(valid.len());
    let rel_end_raw = usize::try_from(end.saturating_sub(origin)).unwrap_or(valid.len());
    let rel_start = valid.floor_char_boundary(rel_start_raw.min(valid.len()));
    let rel_end = valid.floor_char_boundary(rel_end_raw.min(valid.len()));
    let (tok, bytes) = eval_window_in_slice(
        counter,
        valid,
        rel_start,
        rel_end,
        use_halo,
        &mut scratch.spans,
    )?;
    let aligned_start = origin + rel_start as u64;
    Ok((tok, aligned_start, aligned_start + bytes))
}

impl Counter {
    /// Adaptive, confidence-bounded stratified exact sampling for large documents.
    ///
    /// Draws deterministic jittered windows across `text` with zero length bias, evaluates them
    /// with this counter's real tokenizer engine (using a 32-byte context halo via `token_spans()`
    /// on span-capable engines and a 32-byte telescoping interior left-halo on all other engines
    /// such as Claude DFA and HF Unigram), and doubles the stratum count until the empirical 95%
    /// confidence half-width is `<= options.max_relative_error` (default `0.01` = 1%). Falls back
    /// seamlessly to exact counting when `text` is small enough that sampling would cover
    /// `>= options.max_sample_fraction`.
    pub fn estimate_sampled(
        &self,
        text: &str,
        options: SampleOptions,
    ) -> Result<SampledCount, Error> {
        let (min_strata, max_strata, win) = validate_sample_options(options)?;
        let n = text.len() as u64;
        let max_budget_bytes = ((n as f64) * options.max_sample_fraction).floor() as u64;

        if n == 0 || (min_strata as u64).saturating_mul(win as u64) >= max_budget_bytes {
            let exact = if n == 0 { 0 } else { self.text_tokens(text)? };
            return Ok(exact_sampled_count(self, exact, n));
        }

        let use_halo = self.supports_token_spans();
        run_sampled_estimator(self, n, options, min_strata, max_strata, |targets| {
            let eval_one = |buf: &mut Vec<std::ops::Range<usize>>, &(raw_s, raw_e): &(u64, u64)| {
                let s = text.floor_char_boundary(raw_s as usize);
                let e = text.floor_char_boundary(raw_e as usize);
                let (tok, bytes) = eval_window_in_slice(self, text, s, e, use_halo, buf)?;
                let aligned_s = s as u64;
                Ok((tok, aligned_s, aligned_s + bytes))
            };
            #[cfg(feature = "parallel")]
            if targets.len() >= 16 {
                use rayon::prelude::*;
                return targets
                    .par_iter()
                    .map_init(|| Vec::with_capacity(win / 2 + 32), eval_one)
                    .collect();
            }
            let mut buf = Vec::with_capacity(win / 2 + 32);
            targets.iter().map(|t| eval_one(&mut buf, t)).collect()
        })
    }

    /// Random-access stratified sampling directly on a UTF-8 text file on disk without reading
    /// the entire file into memory.
    ///
    /// Small files (where sampling would cover `>= options.max_sample_fraction`) fall back to
    /// exact counting; non-regular files (such as pipes) are read into memory and passed to
    /// [`Counter::estimate_sampled`]. For large regular files (megabytes to tens of gigabytes,
    /// including `>= 4 GiB` files on 32-bit hosts), only the sampled ~1.3 KiB windows are read
    /// via safe `pread` / `seek_read` calls, keeping memory usage under ~1 MiB and avoiding
    /// whole-file I/O and UTF-8 validation bottlenecks.
    #[cfg(feature = "fs")]
    pub fn estimate_file_sampled(
        &self,
        path: impl AsRef<Path>,
        options: SampleOptions,
    ) -> Result<SampledCount, Error> {
        let file = File::open(path.as_ref())?;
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
            let mut text = String::new();
            std::io::Read::read_to_string(&mut file, &mut text)?;
            return self.estimate_sampled(&text, options);
        }
        let n = meta.len();
        let max_budget_bytes = ((n as f64) * options.max_sample_fraction).floor() as u64;

        if n == 0 || (min_strata as u64).saturating_mul(win as u64) >= max_budget_bytes {
            use std::io::{Read, Seek, SeekFrom};
            file.seek(SeekFrom::Start(0))?;
            let mut text = String::with_capacity(usize::try_from(n).unwrap_or(0));
            file.read_to_string(&mut text)?;
            let exact = if text.is_empty() {
                0
            } else {
                self.text_tokens(&text)?
            };
            return Ok(exact_sampled_count(self, exact, text.len() as u64));
        }

        let use_halo = self.supports_token_spans();
        let read_cap = win.saturating_add((HALO_BYTES + 8) * 2);
        #[cfg(not(any(unix, windows)))]
        let file_cell = std::cell::RefCell::new(&mut file);
        let result = run_sampled_estimator(self, n, options, min_strata, max_strata, |targets| {
            #[cfg(any(unix, windows))]
            {
                let eval_one = |scratch: &mut FileWindowScratch, &range: &(u64, u64)| {
                    eval_file_window(self, &file, n, range, use_halo, scratch)
                };
                #[cfg(feature = "parallel")]
                if targets.len() >= 16 {
                    use rayon::prelude::*;
                    return targets
                        .par_iter()
                        .map_init(
                            || FileWindowScratch {
                                spans: Vec::with_capacity(win / 2 + 32),
                                read: Vec::with_capacity(read_cap),
                            },
                            eval_one,
                        )
                        .collect();
                }
                let mut scratch = FileWindowScratch {
                    spans: Vec::with_capacity(win / 2 + 32),
                    read: Vec::with_capacity(read_cap),
                };
                targets.iter().map(|t| eval_one(&mut scratch, t)).collect()
            }
            #[cfg(not(any(unix, windows)))]
            {
                let mut f = file_cell.borrow_mut();
                let mut scratch = FileWindowScratch {
                    spans: Vec::with_capacity(win / 2 + 32),
                    read: Vec::with_capacity(read_cap),
                };
                targets
                    .iter()
                    .map(|&range| {
                        eval_file_window_serial(self, &mut f, n, range, use_halo, &mut scratch)
                    })
                    .collect()
            }
        });
        #[cfg(not(any(unix, windows)))]
        drop(file_cell);
        match result {
            Ok(est) => Ok(est),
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
    /// or a bounded `O(limit)` prefix scan proves overflow on a large clearly-over-limit input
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

        // 1. No input/context cap to prove: only output reservation matters.
        if active_limits.context_window.is_none() && active_limits.max_input_tokens.is_none() {
            let est = self.estimate_sampled(text, options)?;
            let context = active_limits.check(est.tokens, reserved_output)?;
            return Ok(SampledContextCheck {
                provisional: model_is_estimate,
                estimate: est,
                context,
            });
        }

        // 2. Proven output-only overflow: even 0 input tokens already fails a limit.
        let zero_check = active_limits.check(0, reserved_output)?;
        if zero_check.fits == Some(false) {
            let est = self.estimate_sampled(text, options)?;
            let context = active_limits.check(est.tokens, reserved_output)?;
            return Ok(SampledContextCheck {
                provisional: model_is_estimate,
                estimate: est,
                context,
            });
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

        // 3b. Proven O(limit) early-exit overflow check: on large documents whose sampled
        //     95% lower bound already strictly exceeds the effective input cap, run a bounded
        //     O(limit) prefix scan to mathematically prove `fits == Some(false)` without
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
            if !est.exact_fallback
                && est.lower_bound_95 > eff_limit
                && let Some(hint) = self.budget_prefix_hint(text, eff_limit)
            {
                match hint {
                    crate::PrefixHint::Fits(exact) => {
                        let context = active_limits.check(exact, reserved_output)?;
                        return Ok(SampledContextCheck {
                            estimate: exact_sampled_count(self, exact, byte_bound),
                            context,
                            provisional: model_is_estimate,
                        });
                    }
                    crate::PrefixHint::Exceeded { .. } => {
                        let context = active_limits.check(est.tokens, reserved_output)?;
                        return Ok(SampledContextCheck {
                            provisional: model_is_estimate,
                            estimate: est,
                            context,
                        });
                    }
                    crate::PrefixHint::Aborted { .. } => {}
                }
            }
        }

        // 4. Unproven without reading the full document: escalate to full counting so a hard
        //    admission gate never approves an over-limit document with a localized dense blob.
        let exact = self.text_tokens(text)?;
        let context = active_limits.check(exact, reserved_output)?;
        Ok(SampledContextCheck {
            estimate: exact_sampled_count(self, exact, byte_bound),
            context,
            provisional: model_is_estimate,
        })
    }

    /// Opt-in provisional context check backed by stratified sampling.
    ///
    /// Evaluates [`Counter::estimate_sampled`] first and accepts the sampled verdict whenever
    /// conservative ~3.9σ statistical bounds (`>= 1%` guard band) stay clear of `limits`,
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
        let guard_rel = if est.relative_error_95 == 0.0 {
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
