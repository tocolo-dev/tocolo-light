//! Optional calibration from completed turns only. No past input bytes needed.
#![forbid(unsafe_code)]

const ONE: u64 = 1 << 24;

#[derive(Clone, Copy)]
struct Feedback {
    initial_estimate: u64,
    initial_report: u64,
    scale: u64,
}

impl Feedback {
    fn new(initial_estimate: u64, initial_report: u64) -> Self {
        Self {
            initial_estimate,
            initial_report,
            scale: ONE,
        }
    }

    // Call before sending a candidate. The original stream stays unscaled.
    fn preview(&self, previous: u64, candidate: u64) -> i128 {
        let delta = i128::from(candidate) - i128::from(previous);
        (delta * i128::from(self.scale) + i128::from(ONE / 2)) >> 24
    }

    // Only call on the chosen branch after the new report is available.
    fn observe(&mut self, estimate: u64, report: u64, prior: u64, wide: bool) {
        let x = estimate.saturating_sub(self.initial_estimate);
        let y = report.saturating_sub(self.initial_report);
        self.scale = if x == 0 || y == 0 {
            ONE
        } else {
            let n = u128::from(y) + u128::from(prior);
            let d = u128::from(x) + u128::from(prior);
            let (lo, hi) = if wide {
                (ONE / 2, 2 * ONE)
            } else {
                (7 * ONE / 8, 9 * ONE / 8)
            };
            ((n * u128::from(ONE) + d / 2) / d).clamp(lo.into(), hi.into()) as u64
        };
    }
}

// The replay can expose a new label only after all forecasts are fixed.
// Rows are independent histories. Each result is an estimated change.
fn main() {
    use std::io::{self, BufRead, Write};
    let mut out = io::BufWriter::new(io::stdout().lock());
    for row in io::stdin().lock().lines() {
        let row = row.unwrap();
        let mut fields = row
            .split_ascii_whitespace()
            .map(|s| s.parse::<u64>().unwrap());
        let wide = fields.next().unwrap() == 1;
        let mut previous = fields.next().unwrap();
        let initial = fields.next().unwrap();
        let state = Feedback::new(previous, initial);
        let mut usual = state;
        let mut no_prior = state;
        let mut frozen = state;
        let mut per_turn = state;
        let mut jumped = state;
        let mut constant = Feedback::new(previous, initial + 500);
        let mut j = 0;
        while let Some(next) = fields.next() {
            j += 1;
            let delta = usual.preview(previous, next);
            assert_eq!(constant.preview(previous, next), delta);
            let values = [
                state.preview(previous, next),
                delta,
                no_prior.preview(previous, next),
                frozen.preview(previous, next),
                per_turn.preview(previous, next),
                jumped.preview(previous, next),
            ];
            for v in values {
                write!(out, "{v} ").unwrap();
            }
            let actual = fields.next().unwrap();
            usual.observe(next, actual, 1024, wide);
            constant.observe(next, actual + 500, 1024, wide);
            no_prior.observe(next, actual, 0, wide);
            if j <= 2 {
                frozen = usual;
            }
            per_turn.observe(next, actual + 32 * j, 1024, wide);
            jumped.observe(next, actual + if j >= 2 { 500 } else { 0 }, 1024, wide);
            previous = next;
        }
        writeln!(out).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_is_pure_and_preserves_signed_changes() {
        let mut f = Feedback::new(4000, 4000);
        assert_eq!(f.preview(4000, 3998), -2);
        assert_eq!(f.preview(4000, 5000), 1000);
        f.observe(5024, 5152, 1024, false);
        assert_eq!(f.preview(5024, 5120), 102);
        assert_eq!(f.preview(5120, 5024), -102);
        assert_eq!(f.preview(5024, 5024), 0);
    }

    #[test]
    fn clamps_and_reset() {
        let mut f = Feedback::new(3, 3);
        f.observe(4, u64::MAX, 1024, false);
        assert_eq!(f.preview(0, 8), 9);
        f.observe(u64::MAX, 4, 1024, false);
        assert_eq!(f.preview(0, 8), 7);
        f.observe(u64::MAX, u64::MAX, u64::MAX, true);
        assert_eq!(f.preview(0, u64::MAX), i128::from(u64::MAX));
        f.observe(4, u64::MAX, 1024, true);
        assert_eq!(f.preview(0, u64::MAX), 2 * i128::from(u64::MAX));
        f.observe(2, 100, 0, true);
        assert_eq!(f.preview(0, 9), 9);
        f.observe(200, 2, 0, false);
        assert_eq!(f.preview(0, 8), 8);
    }
}
