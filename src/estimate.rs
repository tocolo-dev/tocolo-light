//! High-bandwidth, low-energy adaptive stratified token estimation alongside Lexcount's exact engines.
//!
//! [`Counter::estimate_sampled`] draws deterministic, jittered binary-tree strata across large
//! documents (eliminating periodic aliasing and length bias), tokenizes only the sampled windows
//! with the model's real tokenizer engine (using a 32-byte context halo on span-capable engines
//! for zero edge-cutting bias), and doubles the stratum count until Cochran's empirical 95%
//! confidence half-width is `<= max_relative_error` (default `0.01` = 1%).
//!
//! For pushing large context windows (e.g., 1M tokens) safely to the edge,
//! [`Counter::check_context_sampled`] gates on conservative confidence bounds and automatically
//! escalates to exact counting only when the document falls inside the narrow uncertainty band
//! around the model's context limit.
use crate::{ContextCheck, Count, Counter, Error, ModelLimits, Quality};
use serde::{Deserialize, Serialize};

const HALO_BYTES: usize = 32;

/// Configuration for [`Counter::estimate_sampled`] and [`Counter::check_context_sampled`].
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SampleOptions {
    /// Target 95% confidence relative error half-width (default `0.01` = 1.0%).
    pub max_relative_error: f64,
    /// Target UTF-8 byte length of each sampled window (default `1024`).
    pub window_bytes: usize,
    /// Minimum number of strata sampled before checking early stopping (default `32`, rounded to even `>= 4`).
    pub min_strata: usize,
    /// Maximum number of strata sampled before returning the current estimate (default `256`).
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
            max_strata: 256,
            max_sample_fraction: 0.25,
        }
    }
}

/// Result returned by [`Counter::estimate_sampled`], including empirical 95% confidence bounds.
#[derive(Clone, Debug, Serialize, Deserialize)]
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
    pub sampled_bytes: usize,
    /// Total UTF-8 byte length of the input document.
    pub total_bytes: usize,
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
#[derive(Clone, Debug, Serialize)]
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
    start: usize,
    end: usize,
    tokens: u64,
    bytes: usize,
}

fn exact_sampled_count(counter: &Counter, tokens: u64, total_bytes: usize) -> SampledCount {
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
        sampled_bytes,
        total_bytes,
        strata,
        exact_fallback: false,
    }
}

/// Count tokens belonging strictly to `[start, end)` using a 32-byte context halo on
/// span-capable engines (zero edge-cutting bias via partition of unity), falling back to
/// plain slice counting when spans are unavailable.
fn count_window_halo(
    counter: &Counter,
    text: &str,
    start: usize,
    end: usize,
) -> Result<u64, Error> {
    let h_start = text.floor_char_boundary(start.saturating_sub(HALO_BYTES));
    let h_end = text.ceil_char_boundary(end.saturating_add(HALO_BYTES).min(text.len()));
    let rel_start = start - h_start;
    let rel_end = end - h_start;
    match counter.token_spans(&text[h_start..h_end]) {
        Ok(spans) => Ok(spans
            .into_iter()
            .filter(|r| r.start >= rel_start && r.start < rel_end)
            .count() as u64),
        Err(Error::Unsupported(_)) => counter.text_tokens(&text[start..end]),
        Err(e) => Err(e),
    }
}

fn count_windows(
    counter: &Counter,
    text: &str,
    bounds: &[(usize, usize)],
    use_halo: bool,
) -> Result<Vec<u64>, Error> {
    if bounds.is_empty() {
        return Ok(Vec::new());
    }
    if !use_halo {
        let slices: Vec<&str> = bounds.iter().map(|&(s, e)| &text[s..e]).collect();
        return counter.text_batch(&slices);
    }
    #[cfg(feature = "parallel")]
    if bounds.len() >= 16 {
        use rayon::prelude::*;
        return bounds
            .par_iter()
            .map(|&(s, e)| count_window_halo(counter, text, s, e))
            .collect();
    }
    bounds
        .iter()
        .map(|&(s, e)| count_window_halo(counter, text, s, e))
        .collect()
}

impl Counter {
    /// Adaptive, confidence-bounded stratified exact sampling for large documents.
    ///
    /// Draws deterministic jittered windows across `text` with zero length bias, evaluates them
    /// with this counter's real tokenizer engine (using a 32-byte context halo on span-capable
    /// engines to eliminate edge-cutting bias), and doubles the stratum count until Cochran's
    /// empirical 95% confidence half-width is `<= options.max_relative_error` (default `0.01` = 1%).
    /// Falls back seamlessly to exact counting when `text` is small enough that sampling would
    /// cover `>= options.max_sample_fraction` of the input.
    pub fn estimate_sampled(
        &self,
        text: &str,
        options: SampleOptions,
    ) -> Result<SampledCount, Error> {
        if !options.max_relative_error.is_finite()
            || options.max_relative_error <= 0.0
            || options.max_relative_error >= 1.0
        {
            return Err(Error::Invalid(
                "max_relative_error must be in (0.0, 1.0)".into(),
            ));
        }
        if options.window_bytes < 64 {
            return Err(Error::Invalid("window_bytes must be at least 64".into()));
        }
        if !options.max_sample_fraction.is_finite()
            || options.max_sample_fraction <= 0.0
            || options.max_sample_fraction > 1.0
        {
            return Err(Error::Invalid(
                "max_sample_fraction must be in (0.0, 1.0]".into(),
            ));
        }

        let n = text.len();
        let min_strata = options.min_strata.max(4).next_multiple_of(2);
        let max_strata = options.max_strata.max(min_strata).next_multiple_of(2);
        let win = options.window_bytes;
        let max_budget_bytes = ((n as f64) * options.max_sample_fraction).floor() as usize;

        if n == 0
            || min_strata.saturating_mul(win) >= max_budget_bytes
            || n < win.saturating_mul(min_strata)
        {
            let exact = if n == 0 { 0 } else { self.text_tokens(text)? };
            return Ok(exact_sampled_count(self, exact, n));
        }

        // Probe once on a tiny prefix to check whether this backend supports exact byte spans.
        let probe_end = text.ceil_char_boundary(1.min(n));
        let use_halo = self.token_spans(&text[..probe_end]).is_ok();

        let seed = (n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut samples: Vec<StratumSample> = Vec::with_capacity(max_strata);
        let mut num_sub = min_strata;
        let mut last_ci95 = 1.0f64;

        loop {
            if num_sub.saturating_mul(win) > max_budget_bytes && !samples.is_empty() {
                break;
            }
            let sub_len = (n as f64) / (num_sub as f64);
            let mut occupied = vec![false; num_sub];
            for s in &samples {
                let mid = (s.start + s.end) / 2;
                let idx = ((mid as f64) / sub_len).floor() as usize;
                occupied[idx.min(num_sub - 1)] = true;
            }

            let mut bounds: Vec<(usize, usize)> = Vec::new();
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
                let off = lo + (h % span) as usize;
                let start = text.floor_char_boundary(off.min(n));
                let end = text.floor_char_boundary(start.saturating_add(win).min(n));
                if end > start {
                    bounds.push((start, end));
                }
            }

            let counts = count_windows(self, text, &bounds, use_halo)?;
            for ((start, end), tokens) in bounds.into_iter().zip(counts) {
                samples.push(StratumSample {
                    start,
                    end,
                    tokens,
                    bytes: end - start,
                });
            }

            samples.sort_unstable_by_key(|s| s.start);
            let m = samples.len();
            let sampled_bytes: usize = samples.iter().map(|s| s.bytes).sum();
            let sampled_tokens: u64 = samples.iter().map(|s| s.tokens).sum();
            if sampled_bytes == 0 {
                break;
            }
            let r_hat = (sampled_tokens as f64) / (sampled_bytes as f64);
            let pairs = m / 2;
            let ci95 = if pairs >= 2 && r_hat > 0.0 {
                let f = ((sampled_bytes as f64) / (n as f64)).min(1.0);
                let mut pair_ss = 0.0f64;
                for h in 0..pairs {
                    let s0 = samples[2 * h];
                    let s1 = samples[2 * h + 1];
                    let r0 = (s0.tokens as f64) / (s0.bytes as f64);
                    let r1 = (s1.tokens as f64) / (s1.bytes as f64);
                    let d = r0 - r1;
                    pair_ss += d * d;
                }
                let var_r = (1.0 - f) * pair_ss / (4.0 * (pairs as f64) * (pairs as f64));
                1.96 * var_r.max(0.0).sqrt() / r_hat
            } else {
                0.0
            };
            last_ci95 = ci95;

            if ci95 <= options.max_relative_error || num_sub >= max_strata {
                let est = (r_hat * (n as f64)).round() as u64;
                return Ok(make_sampled_count(self, est, ci95, sampled_bytes, n, m));
            }
            num_sub = (num_sub * 2).min(max_strata);
        }

        let sampled_bytes: usize = samples.iter().map(|s| s.bytes).sum();
        let sampled_tokens: u64 = samples.iter().map(|s| s.tokens).sum();
        let est = if sampled_bytes > 0 {
            (((sampled_tokens as f64) / (sampled_bytes as f64)) * (n as f64)).round() as u64
        } else {
            0
        };
        Ok(make_sampled_count(
            self,
            est,
            last_ci95,
            sampled_bytes,
            n,
            samples.len(),
        ))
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
        if est.exact_fallback {
            let context = active_limits.check(est.tokens, reserved_output)?;
            return Ok(SampledContextCheck {
                estimate: est,
                context,
            });
        }
        // Conservative ~3.9σ + minimum 1% guard band before trusting a sampled fit/overflow verdict.
        let guard_rel = (est.relative_error_95 * 2.0).max(0.01);
        let guard = ((est.tokens as f64) * guard_rel).ceil() as u64;
        let lo = est.tokens.saturating_sub(guard);
        let hi = est.tokens.saturating_add(guard);
        let check_lo = active_limits.check(lo, reserved_output)?;
        let check_hi = active_limits.check(hi, reserved_output)?;
        if check_lo.fits == check_hi.fits {
            let context = active_limits.check(est.tokens, reserved_output)?;
            return Ok(SampledContextCheck {
                estimate: est,
                context,
            });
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
