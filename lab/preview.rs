//! Two internal policies. This file is shared verbatim by the measurement
//! harness and the optional single-family Rust preview.
use tocolo_light::{
    Family,
    v2::{
        Estimator as Base, Mode as Budget,
        boundary::{Boundary, stream::Stream},
        six::Six,
    },
};

const SLOTS: usize = 1 << 20;
type Corrected<'a> = Boundary<'a, SLOTS, 1, { 1 << 24 }, 1>;

/// Budget for one complete text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    /// One paired scan, with 2 KiB allocated to interior windows.
    Fast,
    /// Inspect two more neighbors and expand the long-context budget.
    #[default]
    Balanced,
}

impl Mode {
    /// Lowercase label used by the offline CLI.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Balanced => "balanced",
        }
    }
}

/// Estimate of text alone, with explicit family, method and sampling fields.
pub type Estimate = tocolo_light::Estimate<&'static str>;

/// Immutable, reusable and shareable. No tokenizer or allocator at runtime.
pub struct Estimator<'a> {
    family: Family,
    fixed: Corrected<'a>,
    longer: Six<'a, SLOTS, 2>,
}

impl<'a> Estimator<'a> {
    pub(crate) fn calibrated(family: Family, fixed: &'a [u8], extra: &'a [u8]) -> Self {
        let base = Base::from_family(family);
        Self {
            family,
            fixed: Corrected::new(base, fixed),
            longer: Six::from_parts(base, fixed, extra),
        }
    }

    /// The selected family. Resolving model names is outside the counting loop.
    pub const fn family(&self) -> Family {
        self.family
    }

    #[inline]
    fn score(&self, text: &str, mode: Mode) -> (u64, usize, &'static str) {
        let n = text.len();
        match mode {
            Mode::Fast => (
                self.fixed.tokens::<2, true, 32>(text, 2048),
                n.min(2048),
                "light-preview-corrected",
            ),
            Mode::Balanced => {
                let cap = Budget::Balanced.payload(n).max(4096);
                (
                    self.longer.tokens::<false>(text, cap),
                    n.min(cap),
                    "light-preview-six",
                )
            }
        }
    }

    /// Estimate a complete string. Only Fast and Balanced use bounded sampling.
    #[inline]
    pub fn tokens(&self, text: &str, mode: Mode) -> u64 {
        self.score(text, mode).0
    }

    /// Estimate including metadata. Sampled size excludes edge checks and context bytes.
    pub fn estimate(&self, text: &str, mode: Mode) -> Estimate {
        let (tokens, sampled_bytes, method) = self.score(text, mode);
        Estimate {
            tokens,
            quality: "estimate",
            method,
            family: self.family,
            mode: mode.name(),
            sampled_bytes,
            total_bytes: text.len(),
        }
    }

    /// Start an append-only estimate. Save a copy to restore an earlier prefix.
    pub fn session(&self) -> Session<'_> {
        Session {
            family: self.family,
            inner: self.fixed.stream(),
        }
    }
}

/// Live count for UTF-8 chunks. This always uses the unsampled Corrected scorer.
#[derive(Clone, Copy)]
pub struct Session<'a> {
    family: Family,
    inner: Stream<'a, SLOTS>,
}

impl Session<'_> {
    /// Append one valid string. A cumulative byte count overflow leaves state unchanged.
    pub fn push(&mut self, chunk: &str) -> Option<u64> {
        self.inner.push(chunk)
    }
    /// Return the cumulative count without changing state.
    pub fn estimate(&self) -> Estimate {
        Estimate {
            tokens: self.inner.tokens(),
            quality: "estimate",
            method: "light-preview-stream",
            family: self.family,
            mode: "incremental",
            sampled_bytes: self.inner.total_bytes(),
            total_bytes: self.inner.total_bytes(),
        }
    }
}
