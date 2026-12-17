//! Internal comparison of two routes. All underlying scores are frozen.
//! The methods here return counts to a benchmark, never provider usage.
use super::{
    Estimator, Mode,
    block::Block,
    boundary::Boundary,
    fold::{Delta, Scan},
    han::{Linear, Rates},
};

type Corrected<'a> = Boundary<'a, { 1 << 20 }, 1, { 1 << 24 }, 1>;
type Shared<'a> = Block<'a, { 1 << 20 }, 2, 4>;

/// Borrow previously learned parameters for one resolved family.
pub struct Policy<'a> {
    fast: Corrected<'a>,
    detailed: Scan<Delta<'a>>,
    blocks: Shared<'a>,
    chars: Rates<'a>,
    joint: Linear,
}

#[inline]
fn limit(anchor: u64, alternative: u64) -> u64 {
    // A Han-only estimate can overcount long transcripts. Keep the
    // ordinary pair score if it is smaller. Otherwise move halfway
    // toward the character score. Both counts are bounded by str.len().
    let sum = anchor + alternative;
    anchor.min((sum >> 1) + u64::from(sum & 3 == 3))
}

impl<'a> Policy<'a> {
    /// Attach the two paired tables, the shared correction and the
    /// character parameters. The existing Fast and Balanced loops share
    /// these slices with the new routes.
    pub fn new(
        base: Estimator,
        fixed: &'a [u8],
        extra: &'a [u8],
        shared: &'a [u8],
        chars: Rates<'a>,
        joint: Linear,
    ) -> Self {
        Self {
            fast: Corrected::new(base, fixed),
            detailed: Scan::new(base, Delta::new(fixed, extra)),
            blocks: Shared::new(base, fixed, shared),
            chars,
            joint,
        }
    }

    /// Original Fast with more detailed scores in half the windows
    /// once the input exceeds the 2 KiB budget.
    #[inline]
    pub fn sparse(&self, text: &str) -> u64 {
        if text.len() <= 2048 {
            self.fast.tokens::<2, true, 32>(text, 2048)
        } else {
            self.detailed.multirate::<32, 2, false>(text, 2048)
        }
    }

    /// One 2 KiB sample using either Han characters or byte pairs.
    #[inline]
    pub fn fast(&self, text: &str) -> u64 {
        match self.chars.sample::<true, 2048>(text) {
            Some(x) => self.joint.count(x, text.len()),
            None => self.sparse(text),
        }
    }

    /// Carry full detail through 8 KiB and distribute long samples over
    /// more, shorter windows. Keep the 16 KiB ceiling on very long text.
    #[inline]
    pub fn dense(&self, text: &str) -> u64 {
        let cap = Mode::Balanced.payload(text.len()).max(8192);
        self.detailed.multirate::<16, 1, true>(text, cap)
    }

    /// Reuse the 21 MiB candidate tables. The short-input path is the
    /// previous 128-byte switch. On long text keep Balanced's coverage
    /// while applying both corrections on a quarter of the windows.
    #[inline]
    pub fn selective(&self, text: &str) -> u64 {
        match text.len() {
            0..=128 => self.detailed.tokens::<8>(text, 4096),
            129..=4096 => self.fast.tokens::<2, true, 64>(text, 4096),
            n => self
                .detailed
                .multirate::<32, 4, false>(text, Mode::Balanced.payload(n)),
        }
    }

    /// Use one extra score per four bytes for medium-sized inputs when
    /// SHARED is set. The alternate path keeps the two-byte scorer.
    #[inline]
    pub fn ordinary<const SHARED: bool>(&self, text: &str) -> u64 {
        let n = text.len();
        if SHARED && (129..8192).contains(&n) {
            self.blocks.tokens::<4>(text, 4096)
        } else {
            self.dense(text)
        }
    }

    /// On long Han text, combine the two signals with a one-sided limit.
    /// Small eligible texts only need the character scan.
    #[inline]
    pub fn balanced<const SHARED: bool>(&self, text: &str) -> u64 {
        let count = self
            .chars
            .sample::<true, 4096>(text)
            .map(|x| self.joint.count(x, text.len()));
        self.combine::<SHARED>(text, count)
    }

    /// Use the same decision after either implementation of the linear fit.
    #[inline]
    pub fn combine<const SHARED: bool>(&self, text: &str, count: Option<u64>) -> u64 {
        if let Some(estimate) = count {
            let n = text.len();
            if n <= 4096 {
                return estimate;
            }
            let cap = Mode::Balanced.payload(n).max(4096);
            return limit(self.detailed.tokens::<8>(text, cap), estimate);
        }
        self.ordinary::<SHARED>(text)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::super::han::{BITS, FIELDS, SYMBOLS};
    use super::*;
    use std::vec;

    #[test]
    fn limit_never_increases_the_anchor_and_uses_even_ties() {
        assert_eq!(limit(90, 110), 90);
        assert_eq!(limit(105, 90), 98);
        assert_eq!(limit(105, 92), 98);
        for a in 1..180 {
            for b in 1..180 {
                let sum = a + b;
                let down = sum / 2;
                let mean = if sum & 1 == 0 || down & 1 == 0 {
                    down
                } else {
                    down + 1
                };
                let n = limit(a, b);
                assert!(a.min(b) <= n && n <= a);
                assert_eq!(n, a.min(mean));
            }
        }
        let n = isize::MAX as u64;
        assert_eq!(limit(n, n), n);
        assert_eq!(limit(n, n - 3), n - 1);
    }

    #[test]
    fn routes_and_budgets_at_their_edges() {
        let mut fixed = vec![0; (1 << 24) + (1 << 20)];
        fixed[..1 << 24].fill(96);
        let zeros = vec![0; 1 << 22];
        let chars = vec![0; 2 * SYMBOLS + BITS];
        // Give one eighth of a token to each ideograph. The deliberately
        // low estimate makes a routed result differ from ordinary scoring.
        let mut weights = [0; 2 * (FIELDS + 1)];
        weights[..2].copy_from_slice(&512_i16.to_le_bytes());
        let q = Policy::new(
            Estimator::new("o200k").unwrap(),
            &fixed,
            &zeros,
            &zeros,
            Rates::new(&chars),
            Linear::new(&weights),
        );
        for seed in ["ab\0C", "测试文章", "地球の水", "🦀❤️", "111", "数"] {
            let input = seed.repeat(131_096_usize.div_ceil(seed.len()));
            for edge in [0_usize, 24, 128, 2048, 4096, 8192, 32_768, 131_072] {
                for end in edge.saturating_sub(9)..=edge + 9 {
                    let s = &input[..input.floor_char_boundary(end)];
                    let n = s.len();
                    let fast = q.fast(s);
                    let shared = q.balanced::<true>(s);
                    let balanced = q.balanced::<false>(s);
                    for value in [fast, shared, balanced, q.selective(s)] {
                        assert!(value <= n as u64);
                        assert_eq!(value == 0, s.is_empty());
                    }
                    if n <= 128 {
                        assert_eq!(q.selective(s), q.dense(s));
                    } else if n <= 2048 {
                        assert_eq!(q.selective(s), q.sparse(s));
                    }
                    if let Some(x) = q.chars.sample::<true, 4096>(s) {
                        let han = q.joint.count(x, n);
                        assert_eq!(shared, balanced);
                        if n <= 4096 {
                            assert_eq!(balanced, han);
                        } else {
                            let cap = Mode::Balanced.payload(n).max(4096);
                            let plain = q.detailed.tokens::<8>(s, cap);
                            assert_eq!(balanced, limit(plain, han));
                        }
                        if n <= 2048 {
                            assert_eq!(fast, han);
                        }
                    } else {
                        assert_eq!(balanced, q.dense(s));
                        if (129..8192).contains(&n) {
                            assert_eq!(shared, q.blocks.tokens::<4>(s, 4096));
                        } else {
                            assert_eq!(shared, balanced);
                        }
                    }
                }
            }
        }
    }
}
