//! Vector byte scores for the difference estimator. The experimental binary
//! owns this dependency. The generic counting code can still build no_std.
use fearless_simd::{Level, dispatch, i8x16, i16x8, prelude::*, u8x16};
use tocolo_light::v2::boundary::{
    Boundary,
    density::{Prices, Scan},
};

pub type Fast<'a> = Boundary<'a, { 1 << 20 }, 1, { 1 << 24 }, 1>;

#[derive(Clone, Copy)]
struct Registers<S: Simd, const HIGH: bool> {
    cpu: S,
    high: i8x16<S>,
    low: i8x16<S>,
    repeat: i8x16<S>,
    first: i16x8<S>,
    second: i16x8<S>,
}

impl<S: Simd, const HIGH: bool> Registers<S, HIGH> {
    #[inline(always)]
    fn new(cpu: S, p: &Prices) -> Self {
        Self {
            cpu,
            high: i8x16::from_slice(cpu, &p.high),
            low: i8x16::from_slice(cpu, &p.low),
            repeat: i8x16::from_slice(cpu, &p.repeat),
            first: i16x8::splat(cpu, 0),
            second: i16x8::splat(cpu, 0),
        }
    }
}

impl<S: Simd, const HIGH: bool> Scan for Registers<S, HIGH> {
    #[inline(always)]
    fn block(&mut self, bytes: &[u8; 17]) {
        let now = u8x16::from_slice(self.cpu, &bytes[1..]);
        let key = now >> 4;
        let high = self.high.swizzle_dyn_within_blocks(key);
        let costs = if HIGH {
            high
        } else {
            let prev = u8x16::from_slice(self.cpu, &bytes[..16]);
            let low = self.low.swizzle_dyn_within_blocks(now & 15);
            let same = self.repeat.swizzle_dyn_within_blocks(key);
            prev.simd_eq(now).select(same, high + low)
        };
        // 256 blocks × [-128,127] fits in each i16 lane exactly.
        let (a, b) = costs.widen();
        self.first += a;
        self.second += b;
    }

    #[inline(always)]
    fn sum(self) -> i64 {
        let (a, b) = self.first.widen();
        let (c, d) = self.second.widen();
        i64::from((a + b + c + d).reduce_sum())
    }
}

#[inline(always)]
pub fn count<const CAP: usize, const LIMIT: usize, const ONLY: bool>(
    level: Level,
    scorer: &Fast<'_>,
    prices: &Prices,
    text: &str,
) -> u64 {
    dispatch!(level,s => scorer.adjust::<CAP,LIMIT,ONLY,_>(text,Registers::<_,false>::new(s,prices)))
}

#[inline(always)]
pub fn high<const CAP: usize>(level: Level, scorer: &Fast<'_>, prices: &Prices, text: &str) -> u64 {
    dispatch!(level,s => scorer.adjust::<CAP,4096,false,_>(text,Registers::<_,true>::new(s,prices)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tocolo_light::v2::boundary::density::Scalar;
    #[test]
    fn all_pair_prices_and_accumulator_limits() {
        for level in [Level::new(), Level::fallback()] {
            dispatch!(level, s => test(s));
        }
    }
    fn test<S: Simd>(simd: S) {
        for prices in [
            Prices::new(&[0; 48]),
            Prices::new(&[255; 48]),
            Prices {
                high: [-64; 16],
                low: [-64; 16],
                repeat: [-128; 16],
            },
            Prices {
                high: [63; 16],
                low: [64; 16],
                repeat: [127; 16],
            },
            Prices::new(&core::array::from_fn::<_, 48, _>(|i| (i as i8 - 23) as u8)),
        ] {
            // Exercise every adjacent pair, including invalid UTF-8,
            // and verify the partial sums after each block.
            for prev in 0..=255u8 {
                let mut scalar = Scalar::new(&prices);
                let mut vector = Registers::<_, false>::new(simd, &prices);
                let only = Prices {
                    high: prices.high,
                    low: [0; 16],
                    repeat: prices.high,
                };
                let mut simple = Registers::<_, true>::new(simd, &only);
                let mut control = Scalar::new(&only);
                for now in 0..=255u8 {
                    let b = core::array::from_fn(|j| if j % 2 == 0 { prev } else { now });
                    scalar.block(&b);
                    vector.block(&b);
                    assert_eq!(scalar.sum(), vector.sum());
                    simple.block(&b);
                    control.block(&b);
                    assert_eq!(control.sum(), simple.sum());
                }
            }
        }
    }
}
