//! Prefix-aligned sampling. One block in each adjacent pair keeps its
//! position when coverage falls by half. The other fades out gradually.
use super::super::{Mode, numbers, runs};
use super::{Delta, Lookup, Scan, TRI};

const PAIRS: usize = 16;
const UNIT: i64 = 1 << 16;
const LIMIT: usize = 1024;

#[inline]
const fn mix(mut x: u32) -> u32 {
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

#[inline]
const fn child(i: usize) -> usize {
    2 * i + (mix(i as u32) >> 31) as usize
}

const fn descend(mut i: usize, mut depth: u32) -> usize {
    while depth > 0 {
        i = child(i);
        depth -= 1;
    }
    i
}

// Every row selects a subset of the preceding row's blocks. A table
// covers the common lengths. Very long inputs compute the same rule.
const ROWS: usize = 9;
static POSITIONS: [[u32; LIMIT]; ROWS] = {
    let mut positions = [[0; LIMIT]; ROWS];
    let mut i = 0;
    while i < LIMIT {
        let mut j = 0;
        let mut at = i;
        while j < ROWS {
            positions[j][i] = ((at as u32) << 1) | ((i == child(i / 2)) as u32);
            at = child(at);
            j += 1;
        }
        i += 1;
    }
    positions
};

#[derive(Clone, Copy)]
struct Plan {
    depth: u32,
    blend: i64,
}

impl Plan {
    // Small keeps a 2 KiB target. Large starts at 4 KiB, holding
    // the sampling rate constant from 16 to 32 and 64 to 128 KiB.
    // Each hold doubles the target payload without a one-byte switch.
    fn new<const SMALL: bool>(pairs: usize) -> Self {
        let log = pairs.max(1).ilog2();
        let (depth, ramp) = if SMALL {
            (log.saturating_sub(10), log >= 10)
        } else {
            match log {
                0..=10 => (0, false),
                11 | 12 => (log - 11, true),
                13 | 14 => (2, log == 14),
                15 => (3, false),
                _ => (log - 13, true),
            }
        };
        let blend = if ramp {
            let off = pairs - (1usize << log);
            ((off as u128 * UNIT as u128) >> log) as i64
        } else {
            0
        };
        Self { depth, blend }
    }

    #[inline]
    fn count(self, pairs: usize) -> usize {
        pairs.div_ceil(PAIRS << self.depth)
    }

    #[inline]
    fn block(self, i: usize) -> (usize, i64) {
        let (block, keep) = if let Some(row) = POSITIONS.get(self.depth as usize) {
            let entry = row[i];
            ((entry >> 1) as usize, entry & 1 != 0)
        } else {
            (descend(i, self.depth), i == child(i / 2))
        };
        (
            block,
            if keep {
                UNIT + self.blend
            } else {
                UNIT - self.blend
            },
        )
    }
}

impl Delta<'_> {
    // R selects the multiple of the local correction. R=0 keeps
    // just the three-byte rate, R=1 reproduces the full lookup.
    #[inline(always)]
    fn fixed<const R: usize, const FOUR: bool>(&self, x: u64) -> i64 {
        if R == 1 {
            return self.point(x);
        }
        let center = (x >> 8) as u32;
        let raw = i64::from(self.tri[center as usize & (TRI - 1)]) - 64;
        if FOUR {
            let key = (center.wrapping_mul(0x9e37_79b9) >> 12) as usize;
            raw + 2 * i64::from(self.four[key] as i8)
        } else if R == 0 {
            raw
        } else {
            raw + (R as i64) * (self.point(x) - raw)
        }
    }

    #[inline(always)]
    fn points<const R: usize, const FOUR: bool>(&self, mut b: &[u8]) -> i64 {
        let mut sum = 0;
        while b.len() >= 22 {
            for i in 0..8 {
                let offset = i * 2;
                sum += self.fixed::<R, FOUR>(u64::from_le_bytes(
                    b[offset..offset + 8].try_into().unwrap(),
                ));
            }
            b = &b[16..];
        }
        while let Some(chunk) = b.first_chunk::<8>() {
            sum += self.fixed::<R, FOUR>(u64::from_le_bytes(*chunk));
            b = &b[2..];
        }
        sum
    }

    #[inline(always)]
    fn score<const R: usize>(&self, block: usize, b: &[u8]) -> i64 {
        // First 128 bytes keep full detail even on short prefixes.
        if R == 1 || block < 4 {
            self.points::<1, false>(b)
        } else if R == 0 {
            self.points::<0, true>(b)
        } else if (block ^ mix((block / R) as u32 ^ 0xb1ec_9f01) as usize) & (R - 1) == 0 {
            self.points::<R, false>(b)
        } else {
            self.points::<0, false>(b)
        }
    }
}

#[inline]
fn finish(total: i128, bytes: usize) -> u64 {
    ((total + 32) >> 6).clamp(1, bytes as i128) as u64
}

impl Scan<Delta<'_>> {
    /// Fixed absolute window positions and linearly changing weights.
    /// R=0 uses four-byte scores, R=1 uses six-byte scores and R=2
    /// or 4 selects one detailed window per group of R original windows.
    pub fn grid<const SMALL: bool, const R: usize>(&self, s: &str) -> u64 {
        const {
            assert!(matches!(R, 0 | 1 | 2 | 4));
        }
        let b = s.as_bytes();
        let n = b.len();
        let pairs = n.saturating_sub(6) / 2;
        let target = if SMALL { 1024 } else { 2048 };
        if pairs <= 4 * PAIRS || (R == 1 && pairs <= target) {
            return self.complete(s);
        }
        let family = self.base.family();
        let budget = if pairs <= target { n } else { 2 * target };
        if !b[0].is_ascii()
            && let Some(v) = runs::count(s, family.index() as usize, Mode::Fast, budget)
        {
            return v;
        }
        let candidate = numbers::candidate(b, family);
        let ends = i128::from(self.ends(b, pairs));
        if pairs <= target {
            if let Some(v) = candidate.filter(|v| v.matches(b)) {
                return v.for_family(family, n);
            }
            if R == 0 {
                let first = self.section::<8>(&b[..128 + 6]);
                let rest = self.lookup.points::<0, true>(&b[128..]);
                return finish(ends + i128::from(first + rest), n);
            }
            let mut sum = 0i64;
            for i in 0..pairs.div_ceil(PAIRS) {
                let start = 2 * PAIRS * i;
                sum += self
                    .lookup
                    .score::<R>(i, &b[start..n.min(start + 2 * PAIRS + 6)]);
            }
            return finish(ends + i128::from(sum), n);
        }
        let plan = Plan::new::<SMALL>(pairs);
        // At most 1024 blocks, 16 pairs each. The largest possible
        // weighted subtotal fits in i64. Extrapolation uses i128.
        let count = plan.count(pairs);
        debug_assert!(count <= LIMIT);
        let piece = |i| {
            let (j, w) = plan.block(i);
            let start = j * PAIRS;
            let used = pairs.saturating_sub(start).min(PAIRS);
            (j, w, used)
        };
        if let Some(v) = candidate.filter(|v| {
            v.matches(&b[..6])
                && v.matches(&b[n - 7..])
                && (0..count).all(|i| {
                    let (j, _, used) = piece(i);
                    let a = 2 * j * PAIRS;
                    used == 0 || v.matches(&b[a..a + 2 * used + 6])
                })
        }) {
            return v.for_family(family, n);
        }
        let mut sum = 0i64;
        let mut weight = 0i64;
        for i in 0..count {
            let (j, w, used) = piece(i);
            if used > 0 {
                let start = 2 * j * PAIRS;
                let raw = &b[start..start + 2 * used + 6];
                sum += w * self.lookup.score::<R>(j, raw);
                weight += w * used as i64;
            }
        }
        finish(
            ends + i128::from(sum) * pairs as i128 / i128::from(weight),
            n,
        )
    }
}

/// Retain the price of a full prefix on longer inputs or taper the
/// alternative scorer in the last quarter before the byte limit.
pub fn transition<const CAP: usize, const PREFIX: bool>(
    s: &str,
    price: impl Fn(&str) -> Option<u64>,
    base: impl Fn(&str) -> u64,
    initial: u8,
) -> u64 {
    const {
        assert!(matches!(CAP, 512 | 4096));
    }
    let n = s.len();
    if PREFIX && n > CAP {
        let (first, last) = s.split_at(s.floor_char_boundary(CAP));
        if let Some(a) = price(first) {
            return (a + base(last))
                .saturating_sub(initial as u64)
                .clamp(1, n as u64);
        }
    } else if n <= CAP
        && let Some(value) = price(s)
    {
        if PREFIX || n <= 3 * CAP / 4 {
            return value;
        }
        let span = (CAP / 4) as u64;
        let left = (CAP - n) as u64;
        return (value * left + base(s) * (span - left) + span / 2) / span;
    }
    base(s)
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::super::super::Estimator;
    use super::super::{FOUR, SIX};
    use super::*;
    use std::vec;

    #[test]
    fn every_other_block_survives_with_the_same_absolute_position() {
        for d in 0..=16 {
            for i in 0..LIMIT / 2 {
                let plan = Plan {
                    depth: d,
                    blend: UNIT,
                };
                let parent = Plan {
                    depth: d + 1,
                    blend: 0,
                };
                let entries = [plan.block(2 * i), plan.block(2 * i + 1)];
                let Some(&(block, weight)) = entries.iter().find(|(_, w)| *w > 0) else {
                    panic!()
                };
                assert_eq!(entries[0].1 + entries[1].1, 2 * UNIT);
                assert_eq!(weight, 2 * UNIT);
                assert_eq!(parent.block(i).0, block);
                assert_eq!(block >> (d + 1), i);
                assert_eq!(block, descend(i, d + 1));
            }
        }
    }

    #[test]
    fn cap_holds_over_the_full_address_range() {
        for exponent in 10..usize::BITS - 2 {
            let x = 1usize << exponent;
            for n in [x - 1, x, x + 1] {
                for (p, cap) in [(Plan::new::<true>(n), 128), (Plan::new::<false>(n), LIMIT)] {
                    assert!(p.count(n) <= cap);
                    assert!((0..UNIT).contains(&p.blend));
                    assert_eq!(p.block(0).0, 0);
                    let j = p.count(n) - 1;
                    assert_eq!(p.block(j).0 >> p.depth, j);
                }
            }
        }
    }

    #[test]
    fn real_endpoints_and_constant_rates() {
        let mut main = vec![80; TRI + FOUR];
        main[TRI..].fill(0);
        let extra = vec![0; SIX * 2];
        let scan = Scan::new(Estimator::new("o200k").unwrap(), Delta::new(&main, &extra));
        let s = "abcdef漢字".repeat(24000);
        for n in [
            0, 128, 2048, 4096, 4104, 8192, 16384, 32768, 65536, 131072, 262144,
        ] {
            for pos in (n as usize).saturating_sub(4)..=n as usize + 8 {
                let input = &s[..s.floor_char_boundary(pos)];
                let expected = scan.complete(input);
                for v in [
                    scan.grid::<true, 0>(input),
                    scan.grid::<false, 0>(input),
                    scan.grid::<false, 1>(input),
                    scan.grid::<false, 2>(input),
                    scan.grid::<false, 4>(input),
                ] {
                    assert_eq!(v, expected, "{pos}");
                }
            }
        }
    }

    #[test]
    fn fade_and_prefix_preserve_range_and_utf8_boundaries() {
        for seed in ["語", "hi", "🪴", "한글"] {
            let s = seed.repeat(2200);
            let guess = |t: &str| Some(t.len() as u64);
            let base = |t: &str| t.len().div_ceil(2) as u64;
            for k in 360..540 {
                let text = &s[..s.floor_char_boundary(k)];
                let n = text.len();
                let cut = text.floor_char_boundary(n.min(512));
                let fade = transition::<512, false>(text, guess, base, 1);
                let retained = transition::<512, true>(text, guess, base, 1);
                assert!((base(text)..=n as u64).contains(&fade));
                assert_eq!(
                    retained,
                    cut as u64 + base(&text[cut..]) - u64::from(cut < n)
                );
                if n <= 384 {
                    assert_eq!(fade, n as u64);
                }
                if n >= 512 {
                    assert_eq!(fade, base(text));
                }
                assert_eq!(transition::<512, true>(text, |_| None, base, 0), base(text));
            }
        }
    }
}
