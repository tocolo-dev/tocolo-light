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
            method: self.method.clone(),
        }
    }
}

/// Result returned by [`Counter::check_context_sampled`], combining the sampled/exact count
/// with the verified [`ContextCheck`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SampledContextCheck {
    /// Sampled count (or exact count when escalated near the context window boundary).
    pub estimate: SampledCount,
    /// Context-window check evaluated against the model's limits (or caller override).
    pub context: ContextCheck,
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
    mid: usize,
    tokens: u64,
    bytes: usize,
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
    if options.min_strata > MAX_ALLOWED_STRATA || options.max_strata > MAX_ALLOWED_STRATA {
        return Err(Error::Invalid(format!(
            "min_strata and max_strata must be <= {MAX_ALLOWED_STRATA}"
        )));
    }
    let min_strata = options
        .min_strata
        .max(4)
        .checked_next_multiple_of(2)
        .ok_or_else(|| Error::Invalid("min_strata overflow".into()))?;
    let max_strata = options
        .max_strata
        .max(min_strata)
        .checked_next_multiple_of(2)
        .ok_or_else(|| Error::Invalid("max_strata overflow".into()))?;
    Ok((min_strata, max_strata, options.window_bytes))
}

fn exact_sampled_count(counter: &Counter, tokens: u64, total_bytes: usize) -> SampledCount {
    let total_bytes = total_bytes as u64;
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
    sampled_bytes: usize,
    total_bytes: usize,
    strata: usize,
) -> SampledCount {
    let margin = ((tokens as f64) * ci95).ceil() as u64;
    SampledCount {
        tokens,
        lower_bound_95: tokens.saturating_sub(margin),
        upper_bound_95: tokens.saturating_add(margin),
        quality: Quality::Estimate,
        method: format!("sampled:{}", counter.text_method()),
        relative_error_95: ci95,
        sampled_bytes: sampled_bytes as u64,
        total_bytes: total_bytes as u64,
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
) -> Result<(u64, usize), Error> {
    if end <= start || start >= slice.len() {
        return Ok((0, 0));
    }
    let end = end.min(slice.len());

    // 1. Partition-of-unity 32-byte context halo on span-capable engines.
    if use_halo {
        let h_start = slice.floor_char_boundary(start.saturating_sub(HALO_BYTES));
        let h_end = slice.ceil_char_boundary(end.saturating_add(HALO_BYTES).min(slice.len()));
        let rel_start = start - h_start;
        let rel_end = end - h_start;
        match counter.token_spans(&slice[h_start..h_end]) {
            Ok(spans) => {
                let tok = spans
                    .into_iter()
                    .filter(|r| r.start >= rel_start && r.start < rel_end)
                    .count() as u64;
                return Ok((tok, end - start));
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
    Ok((full.saturating_sub(prefix), end - start))
}

/// Compute Wolter's overlapping successive-differences Taylor-linearized ratio 95% relative CI
/// across position-sorted strata (`z_i = (t_i - r_hat * b_i) / b_bar`).
fn ratio_ci95_successive(
    samples: &[StratumSample],
    n: usize,
    r_hat: f64,
    sampled_bytes: usize,
) -> f64 {
    let m = samples.len();
    if m < 3 || r_hat <= 0.0 || sampled_bytes == 0 {
        return 1.0;
    }
    let b_bar = (sampled_bytes as f64) / (m as f64);
    let f = ((sampled_bytes as f64) / (n as f64)).min(1.0);
    let mut diff_ss = 0.0f64;
    let mut prev_z = ((samples[0].tokens as f64) - r_hat * (samples[0].bytes as f64)) / b_bar;
    for s in &samples[1..] {
        let z = ((s.tokens as f64) - r_hat * (s.bytes as f64)) / b_bar;
        let d = z - prev_z;
        diff_ss += d * d;
        prev_z = z;
    }
    let var_r = (1.0 - f) * diff_ss / (2.0 * (m as f64) * ((m - 1) as f64));
    1.96 * var_r.max(0.0).sqrt() / r_hat
}

/// Shared adaptive jittered stratified sampling loop used by both in-memory `&str` and
/// random-access `pread` file estimation.
fn run_sampled_estimator(
    counter: &Counter,
    n: usize,
    options: SampleOptions,
    min_strata: usize,
    max_strata: usize,
    eval_batch: impl Fn(&[(usize, usize)]) -> Result<Vec<(u64, usize)>, Error>,
) -> Result<SampledCount, Error> {
    let win = options.window_bytes;
    let max_budget_bytes = ((n as f64) * options.max_sample_fraction).floor() as usize;
    let seed = (n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let budget_strata = (max_budget_bytes / win)
        .max(min_strata)
        .checked_next_multiple_of(2)
        .unwrap_or(max_strata)
        .min(max_strata);
    let effective_max_strata = budget_strata.max(min_strata);
    let cap = effective_max_strata.min(4096);
    let mut samples: Vec<StratumSample> = Vec::with_capacity(cap);
    let mut num_sub = min_strata;
    let mut last_ci95 = 1.0f64;

    loop {
        let sub_len = (n as f64) / (num_sub as f64);
        let mut occupied = vec![false; num_sub];
        for s in &samples {
            let idx = ((s.mid as f64) / sub_len).floor() as usize;
            occupied[idx.min(num_sub - 1)] = true;
        }

        let mut targets: Vec<(usize, usize)> = Vec::new();
        for (s, &taken) in occupied.iter().enumerate() {
            if taken {
                continue;
            }
            let lo = ((s as f64) * sub_len).floor() as usize;
            let hi = (((s + 1) as f64) * sub_len).floor() as usize;
            let span = hi.saturating_sub(lo).saturating_sub(win).max(1) as u64;
            let h = splitmix64(
                seed ^ ((num_sub as u64)
                    .wrapping_mul(1_000_003)
                    .wrapping_add((s as u64).wrapping_mul(2_654_435_761))),
            );
            let start = (lo + (h % span) as usize).min(n);
            let end = start.saturating_add(win).min(n);
            if end > start {
                targets.push((start, end));
            }
        }

        let results = eval_batch(&targets)?;
        for ((start, end), (tokens, bytes)) in targets.into_iter().zip(results) {
            if bytes > 0 {
                samples.push(StratumSample {
                    mid: start + (end - start) / 2,
                    tokens,
                    bytes,
                });
            }
        }

        samples.sort_unstable_by_key(|s| s.mid);
        let sampled_bytes: usize = samples.iter().map(|s| s.bytes).sum();
        let sampled_tokens: u64 = samples.iter().map(|s| s.tokens).sum();
        if sampled_bytes == 0 {
            break;
        }
        let r_hat = (sampled_tokens as f64) / (sampled_bytes as f64);
        let ci95 = ratio_ci95_successive(&samples, n, r_hat, sampled_bytes);
        last_ci95 = ci95;

        if ci95 <= options.max_relative_error || num_sub >= effective_max_strata {
            let est = (r_hat * (n as f64)).round() as u64;
            return Ok(make_sampled_count(
                counter,
                est,
                ci95,
                sampled_bytes,
                n,
                samples.len(),
            ));
        }
        num_sub = num_sub.saturating_mul(2).min(effective_max_strata);
    }

    let sampled_bytes: usize = samples.iter().map(|s| s.bytes).sum();
    let sampled_tokens: u64 = samples.iter().map(|s| s.tokens).sum();
    let est = if sampled_bytes > 0 {
        (((sampled_tokens as f64) / (sampled_bytes as f64)) * (n as f64)).round() as u64
    } else {
        0
    };
    Ok(make_sampled_count(
        counter,
        est,
        last_ci95,
        sampled_bytes,
        n,
        samples.len(),
    ))
}

#[cfg(feature = "fs")]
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
            let n = file.seek_read(&mut buf[done..], offset + done as u64)?;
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
    #[cfg(not(any(unix, windows)))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut cloned = file.try_clone()?;
        cloned.seek(SeekFrom::Start(offset))?;
        cloned.read_exact(buf)
    }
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
fn eval_file_window(
    counter: &Counter,
    file: &File,
    file_len: usize,
    start: usize,
    end: usize,
    use_halo: bool,
) -> Result<(u64, usize), Error> {
    let read_start = start.saturating_sub(HALO_BYTES + 4);
    let read_end = end.saturating_add(HALO_BYTES + 4).min(file_len);
    let read_len = read_end.saturating_sub(read_start);
    if read_len == 0 {
        return Ok((0, 0));
    }
    let mut stack_buf = [0u8; 1280];
    let mut heap_buf;
    let raw: &mut [u8] = if read_len <= stack_buf.len() {
        &mut stack_buf[..read_len]
    } else {
        heap_buf = vec![0u8; read_len];
        &mut heap_buf
    };
    read_exact_at_offset(file, raw, read_start as u64)?;
    let (valid, trim_left) = trim_utf8_window(raw, read_start == 0, read_end == file_len)?;
    if valid.is_empty() {
        return Ok((0, 0));
    }
    let origin = read_start + trim_left;
    let rel_start = valid.floor_char_boundary(start.saturating_sub(origin).min(valid.len()));
    let rel_end = valid.floor_char_boundary(end.saturating_sub(origin).min(valid.len()));
    eval_window_in_slice(counter, valid, rel_start, rel_end, use_halo)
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
        let n = text.len();
        let max_budget_bytes = ((n as f64) * options.max_sample_fraction).floor() as usize;

        if n == 0 || min_strata.saturating_mul(win) >= max_budget_bytes {
            let exact = if n == 0 { 0 } else { self.text_tokens(text)? };
            return Ok(exact_sampled_count(self, exact, n));
        }

        let use_halo = self.token_spans("a").is_ok();
        run_sampled_estimator(self, n, options, min_strata, max_strata, |targets| {
            let eval_one = |&(raw_s, raw_e): &(usize, usize)| {
                let s = text.floor_char_boundary(raw_s);
                let e = text.floor_char_boundary(raw_e);
                eval_window_in_slice(self, text, s, e, use_halo)
            };
            #[cfg(feature = "parallel")]
            if targets.len() >= 16 {
                use rayon::prelude::*;
                return targets.par_iter().map(eval_one).collect();
            }
            targets.iter().map(eval_one).collect()
        })
    }

    /// Random-access stratified sampling directly on a UTF-8 text file on disk without reading
    /// the entire file into memory.
    ///
    /// Small files (where sampling would cover `>= options.max_sample_fraction`) or non-regular
    /// files (such as pipes) fall back seamlessly to reading the file and running exact counting.
    /// For large files (megabytes to tens of gigabytes), only the sampled ~1.3 KiB windows are
    /// read via safe `pread` / `seek_read` calls, keeping memory usage under ~1 MiB and avoiding
    /// whole-file I/O and UTF-8 validation bottlenecks.
    #[cfg(feature = "fs")]
    pub fn estimate_file_sampled(
        &self,
        path: impl AsRef<Path>,
        options: SampleOptions,
    ) -> Result<SampledCount, Error> {
        let (min_strata, max_strata, win) = validate_sample_options(options)?;
        // Open the file descriptor first and stat the open handle to avoid path TOCTOU races.
        let mut file = File::open(path.as_ref())?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            let mut text = String::new();
            std::io::Read::read_to_string(&mut file, &mut text)?;
            return self.estimate_sampled(&text, options);
        }
        let n = usize::try_from(meta.len())
            .map_err(|_| Error::Invalid("file exceeds addressable size".into()))?;
        let max_budget_bytes = ((n as f64) * options.max_sample_fraction).floor() as usize;

        if n == 0 || min_strata.saturating_mul(win) >= max_budget_bytes {
            let mut text = String::with_capacity(n);
            std::io::Read::read_to_string(&mut file, &mut text)?;
            let exact = if text.is_empty() {
                0
            } else {
                self.text_tokens(&text)?
            };
            return Ok(exact_sampled_count(self, exact, text.len()));
        }

        let use_halo = self.token_spans("a").is_ok();
        match run_sampled_estimator(self, n, options, min_strata, max_strata, |targets| {
            let eval_one =
                |&(s, e): &(usize, usize)| eval_file_window(self, &file, n, s, e, use_halo);
            #[cfg(feature = "parallel")]
            if targets.len() >= 16 {
                use rayon::prelude::*;
                return targets.par_iter().map(eval_one).collect();
            }
            targets.iter().map(eval_one).collect()
        }) {
            Ok(est) => Ok(est),
            // If the file shrank concurrently between metadata() and pread(), rewind and fall
            // back cleanly to reading the open handle instead of failing with UnexpectedEof.
            Err(Error::Io(ref io_err)) if io_err.kind() == std::io::ErrorKind::UnexpectedEof => {
                use std::io::{Read, Seek, SeekFrom};
                file.seek(SeekFrom::Start(0))?;
                let mut text = String::new();
                file.read_to_string(&mut text)?;
                self.estimate_sampled(&text, options)
            }
            Err(e) => Err(e),
        }
    }

    /// Two-stage confidence-bounded context check for large texts.
    ///
    /// Evaluates [`Counter::estimate_sampled`] first and checks conservative ~3.9σ safety bounds
    /// (`>= 1%` guard band) against `limits` (or the model's catalog limits). When the text is
    /// clearly inside or clearly beyond the context window, returns immediately at sampling speed;
    /// when the text sits inside the narrow uncertainty band near the limit, automatically
    /// escalates to exact counting (`estimate.exact_fallback == true`) so callers pushing context
    /// limits never suffer silent overflows.
    pub fn check_context_sampled(
        &self,
        text: &str,
        reserved_output: u64,
        limits: Option<ModelLimits>,
        options: SampleOptions,
    ) -> Result<SampledContextCheck, Error> {
        let active_limits = limits.or(self.model().limits).unwrap_or_default();
        let est = self.estimate_sampled(text, options)?;
        if est.exact_fallback
            || (active_limits.context_window.is_none() && active_limits.max_input_tokens.is_none())
        {
            let context = active_limits.check(est.tokens, reserved_output)?;
            return Ok(SampledContextCheck {
                estimate: est,
                context,
            });
        }
        // Conservative ~3.9σ + minimum 1% guard band before trusting a sampled fit/overflow verdict.
        // Never trust an all-zero or anomalously sparse (< 0.05 tok/byte, e.g., whitespace/padding)
        // sample when the raw byte length could still exceed the context limit if unsampled regions
        // contain dense text (catches sparse WordPiece whitespace and BPE space-padded bursts).
        let sparse_sample = !text.is_empty()
            && (est.tokens == 0 || est.tokens.saturating_mul(20) < text.len() as u64);
        if sparse_sample
            && active_limits
                .check(text.len() as u64, reserved_output)
                .map_or(true, |c| c.fits != Some(true))
        {
            let exact = self.text_tokens(text)?;
            let context = active_limits.check(exact, reserved_output)?;
            return Ok(SampledContextCheck {
                estimate: exact_sampled_count(self, exact, text.len()),
                context,
            });
        }
        let guard_rel = (est.relative_error_95 * 2.0).max(0.01);
        let guard = ((est.tokens as f64) * guard_rel).ceil() as u64;
        if guard > 0 {
            let lo = est.tokens.saturating_sub(guard);
            let hi = est.tokens.saturating_add(guard);
            if hi.checked_add(reserved_output).is_some() {
                let check_lo = active_limits.check(lo, reserved_output)?;
                let check_hi = active_limits.check(hi, reserved_output)?;
                if check_lo.fits == check_hi.fits
                    && (check_lo.input_overflow == 0) == (check_hi.input_overflow == 0)
                    && (check_lo.context_overflow == Some(0))
                        == (check_hi.context_overflow == Some(0))
                {
                    let context = active_limits.check(est.tokens, reserved_output)?;
                    return Ok(SampledContextCheck {
                        estimate: est,
                        context,
                    });
                }
            }
        }
        // Near the context-window boundary: escalate to exact counting for 0.00% error.
        let exact = self.text_tokens(text)?;
        let context = active_limits.check(exact, reserved_output)?;
        Ok(SampledContextCheck {
            estimate: exact_sampled_count(self, exact, text.len()),
            context,
        })
    }
}
