//! Same two choices and streaming contract, updated calibration and a
//! conditional selection in the Balanced lookup. Kept private for evaluation.
#[path = "preview.rs"]
pub(crate) mod original;

pub use original::{Estimate, Mode};
use tocolo_light::{
    Family,
    v2::{
        Estimator as Base, Mode as Budget,
        fold::{Delta, Scan},
    },
};

/// Reuse Fast and its streaming session. Balanced shares the same tables.
pub struct Estimator<'a> {
    prior: original::Estimator<'a>,
    balanced: Scan<Delta<'a>>,
}

impl<'a> Estimator<'a> {
    pub(crate) fn calibrated(family: Family, fixed: &'a [u8], extra: &'a [u8]) -> Self {
        Self {
            prior: original::Estimator::calibrated(family, fixed, extra),
            balanced: Scan::new(Base::from_family(family), Delta::new(fixed, extra)),
        }
    }

    /// Resolved at initialization, before the counting loop.
    pub const fn family(&self) -> Family {
        self.prior.family()
    }

    #[inline]
    fn cap(s: &str) -> usize {
        Budget::Balanced.payload(s.len()).max(4096)
    }

    /// Count a single UTF-8 string with no allocation or model lookup.
    #[inline]
    pub fn tokens(&self, s: &str, mode: Mode) -> u64 {
        match mode {
            Mode::Fast => self.prior.tokens(s, mode),
            Mode::Balanced => self.balanced.tokens::<8>(s, Self::cap(s)),
        }
    }

    /// Report the raw-text count and payload inspected by this policy.
    pub fn estimate(&self, s: &str, mode: Mode) -> Estimate {
        match mode {
            Mode::Fast => Estimate {
                method: "light-revised-corrected",
                ..self.prior.estimate(s, mode)
            },
            Mode::Balanced => Estimate {
                tokens: self.tokens(s, mode),
                method: "light-revised-six",
                mode: mode.name(),
                family: self.family(),
                quality: "estimate",
                sampled_bytes: s.len().min(Self::cap(s)),
                total_bytes: s.len(),
            },
        }
    }

    /// Start a new incremental count using the revised Fast table.
    pub fn session(&self) -> Session<'_> {
        Session(self.prior.session())
    }
}

/// State is copyable to allow a caller to roll back to a previous prefix.
#[derive(Clone, Copy)]
pub struct Session<'a>(original::Session<'a>);

impl Session<'_> {
    /// Append a complete UTF-8 piece. Overflow leaves the session unchanged.
    pub fn push(&mut self, s: &str) -> Option<u64> {
        self.0.push(s)
    }

    /// Return the cumulative count and byte length of the entire prefix.
    pub fn estimate(&self) -> Estimate {
        Estimate {
            method: "light-revised-stream",
            ..self.0.estimate()
        }
    }
}
