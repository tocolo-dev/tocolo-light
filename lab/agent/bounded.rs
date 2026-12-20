// Private sampling experiment. Called from the same Rolling implementation.
#[inline]
fn interior<const STEP: usize, const CAP: usize, const WIDTH: usize>(
    table: &Pair128<'_>,
    b: &[u8],
) -> i128 {
    const {
        assert!(
            CAP == 0
                || (STEP == 2
                    && WIDTH >= 8
                    && WIDTH.is_power_of_two()
                    && CAP.is_power_of_two()
                    && CAP >= WIDTH
                    && CAP <= 16384)
        );
    }
    let body = b.len().saturating_sub(6) / 2;
    if CAP == 0 || body <= CAP / 2 {
        return i128::from(table.section::<STEP>(b));
    }
    let bins = CAP / WIDTH;
    let mut sum = 0_i64;
    for j in 0..bins {
        // A different phase in each stratum, using the inverse golden ratio.
        let phase = (j as u32 + 1).wrapping_mul(0x9e37_79b9) >> 16;
        let position = ((j as u128) << 16) + u128::from(phase);
        let skipped = ((body - CAP / 2) as u128 * position) >> (16 + bins.trailing_zeros());
        let start = WIDTH * j + 2 * skipped as usize;
        sum += table.section::<2>(&b[start..start + WIDTH + 6]);
    }
    i128::from(sum) * body as i128 / (CAP / 2) as i128
}

/// Approximate a one-off request without an initial count. Keep short
/// strings and potential run shortcuts on the existing public path.
pub fn fixed<const CAP: usize, const WIDTH: usize>(table: Pair128<'_>, text: &str) -> u64 {
    let n = text.len();
    if n <= 128 {
        return table.tokens(text);
    }
    let b = text.as_bytes();
    if !b[0].is_ascii() || super::run_candidate(b, table.profile()).is_some() {
        return table.tokens(text);
    }
    let edges = table.ends(b, (n - 6) / 2);
    let total = i128::from(edges) + interior::<2, CAP, WIDTH>(&table, b);
    ((total + 32) >> 6).clamp(1, n as i128) as u64
}

/// Use an exact prefix to correct half the observed relative error of
/// its estimate. No per-turn labels or parameter updates are needed.
pub struct Adjusted<'a, const CAP: usize, const WIDTH: usize> {
    raw: Rolling<'a, 2, CAP, WIDTH>,
    base: i128,
    numerator: i128,
    denominator: i128,
}

impl<'a, const CAP: usize, const WIDTH: usize> Adjusted<'a, CAP, WIDTH> {
    pub fn resume(table: Pair128<'a>, prefix: &str, base: u64) -> Option<Self> {
        let raw = Rolling::resume(table, prefix, base)?;
        let estimate = i128::from(table.tokens(prefix).max(1));
        let base = i128::from(base);
        let denominator = estimate * 2;
        let numerator = if base == 0 {
            denominator
        } else {
            estimate + base.min(denominator)
        };
        Some(Self {
            raw,
            base,
            numerator,
            denominator,
        })
    }
    pub fn push(&mut self, part: &str) -> Option<u64> {
        let mut next = self.raw;
        let delta = i128::from(next.push(part)?) - self.base;
        let scaled = delta
            .checked_mul(self.numerator)?
            .checked_add(self.denominator / 2)?;
        let corrected = self.base + scaled.div_euclid(self.denominator);
        self.raw = next;
        Some(corrected.clamp(i128::from(next.len > 0), next.len as i128) as u64)
    }
}
