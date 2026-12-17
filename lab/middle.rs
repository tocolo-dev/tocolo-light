//! Vary how much context to read by total byte length.
//! Keep an optional short-input dictionary independent of the main loop.
use super::{
    Estimator, Mode,
    boundary::Boundary,
    fold::{Delta, Scan},
    piece::Pieces,
};

/// One set of regions over a shared pair table and one residual.
pub struct Middle<'a> {
    pair: Boundary<'a, { 1 << 20 }, 1, { 1 << 24 }, 1>,
    extra: Scan<Delta<'a>>,
    small: Option<Pieces<'a>>,
}

impl<'a> Middle<'a> {
    /// The base and residual must belong to the same calibration.
    pub fn new(
        base: Estimator,
        fixed: &'a [u8],
        longer: &'a [u8],
        lexicon: Option<&'a [u8]>,
    ) -> Self {
        Self {
            pair: Boundary::new(base, fixed),
            extra: Scan::new(base, Delta::new(fixed, longer)),
            small: lexicon.map(|table| Pieces::new(base, table)),
        }
    }

    /// Reuse the established sampling budget. Use more context on small
    /// texts, and optionally on long strings where sampling limits work.
    pub fn scan<const SHORT: usize, const RESTORE: bool>(&self, s: &str) -> u64 {
        let n = s.len();
        if SHORT != 0
            && n <= SHORT
            && let Some(d) = &self.small
        {
            return d.tokens::<false>(s);
        }
        let cap = Mode::Balanced.payload(n).max(4096);
        if n <= 512 || (RESTORE && n >= 8192) {
            self.extra.tokens::<8>(s, cap)
        } else {
            self.pair.tokens::<2, true, 64>(s, cap)
        }
    }

    /// Baseline using the full residual regardless of length.
    pub fn all(&self, s: &str) -> u64 {
        self.extra
            .tokens::<8>(s, Mode::Balanced.payload(s.len()).max(4096))
    }
}
