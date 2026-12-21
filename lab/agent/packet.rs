//! Private implementation for the sampled read experiment. No new public modes.
use super::{
    budget, finish64, pair128::Pair128, phase, run_candidate, run_for_profile,
    segmented::SegmentScores, unicode_run,
};

struct Locations<const N: usize, const RULE: usize>;
impl<const N: usize, const RULE: usize> Locations<N, RULE> {
    const fn numerator(i: usize) -> usize {
        let x = i as u32;
        let p = match RULE {
            0 => phase(x + 1),
            1 => {
                let v = phase((x >> 1) + 1);
                if i.is_multiple_of(2) { v } else { !v }
            }
            2 => (x.wrapping_mul(0x9e37_79b9).wrapping_add(1 << 31) >> 16) as u16,
            3 => (x as u16).reverse_bits() ^ 0xa5a5,
            4 => (phase(x + 1) >> 4) | (((x as u16).reverse_bits() ^ phase((x >> 4) + 1)) & 0xf000),
            5 => (phase(x + 1) >> 1) + 16384,
            _ => panic!("unknown phase"),
        };
        (i << 16) + p as usize
    }

    const FRACTIONS: [u64; N] = {
        let mut out = [0; N];
        let mut i = 0;
        while i < N {
            out[i] = ((Self::numerator(i) as u128) << 64).div_ceil((N as u128) << 16) as u64;
            i += 1;
        }
        out
    };

    // With N<=2048 and slack<=2^31, the scaled rounding error is at most
    // 2^-31, below even one step of 1/(2048*65536). Round up so an
    // exact integer coordinate stays on the right side of the boundary.
    #[inline(always)]
    fn offset(i: usize, shift: u32, slack: usize) -> usize {
        if slack <= 1 << 31 {
            ((u128::from(Self::FRACTIONS[i] << shift) * slack as u128) >> 64) as usize
        } else {
            ((Self::numerator(i) as u128 * slack as u128) / (((N >> shift) as u128) << 16)) as usize
        }
    }
}

#[inline(never)]
pub fn count<const BYTES: usize, const N: usize, const RULE: usize, const GROUP: usize>(
    table: &Pair128<'_>,
    text: &str,
) -> u64 {
    const {
        assert!(BYTES >= 4 && BYTES.is_multiple_of(2) && N <= 2048 && N.is_multiple_of(4 * GROUP));
    }
    let n = text.len();
    let b = text.as_bytes();
    let cap = budget(n);
    if n <= cap + 7 {
        return table.tokens(text);
    }
    let shift = match cap {
        4096 => 2,
        8192 => 1,
        16384 => 0,
        _ => unreachable!(),
    };
    let blocks = N >> shift;
    let width = BYTES - 2;
    let take = blocks * width / 2;
    let body = (n - 6) / 2;
    if !b[0].is_ascii()
        && let Some(c) = unicode_run(text, table.profile(), cap)
    {
        return c;
    }
    let slack = body.saturating_sub(take);
    let at = |i| i * width + 2 * Locations::<N, RULE>::offset(i, shift, slack);
    if let Some(r) = run_candidate(b, table.profile()).filter(|r| {
        if body <= take {
            r.matches(b)
        } else {
            r.matches(&b[..6])
                && r.matches(&b[n - 7..])
                && (0..blocks).all(|i| {
                    let j = at(i);
                    r.matches(&b[j..j + width + 6])
                })
        }
    }) {
        return run_for_profile(r, table.profile(), n);
    }
    if body <= take {
        return finish64(table.ends(b, body) + table.section::<2>(b), n);
    }

    let mut sum = 0;
    for start in (0..blocks).step_by(GROUP) {
        let keys: [[u8; BYTES]; GROUP] =
            core::array::from_fn(|j| *b[at(start + j) + 1..].first_chunk().unwrap());
        for row in &keys {
            for j in 0..width / 2 {
                let w = u32::from_le_bytes(*row[2 * j..].first_chunk().unwrap());
                sum += table.point(u64::from(w) << 8);
            }
        }
    }
    sum -= 64 * take as i64;
    let total = i128::from(table.ends(b, body)) + i128::from(sum) * body as i128 / take as i128;
    ((total + 32) >> 6).clamp(1, n as i128) as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    fn positions<const N: usize, const R: usize>() {
        for s in 0..3 {
            let n = N >> s;
            for i in 0..n {
                let p = Locations::<N, R>::numerator(i) as u128;
                for b in [
                    0,
                    1,
                    2,
                    256,
                    9999,
                    1 << 30,
                    (1 << 31) - 1,
                    1 << 31,
                    (1 << 31) + 1,
                    usize::MAX,
                ] {
                    let expected = (b as u128 * p / ((n as u128) << 16)) as usize;
                    assert_eq!(Locations::<N, R>::offset(i, s, b), expected);
                }
            }
        }
    }
    #[test]
    fn fractions_preserve_integer_positions() {
        positions::<512, 0>();
        positions::<1024, 1>();
        positions::<1536, 0>();
        positions::<1536, 1>();
        positions::<1536, 2>();
        positions::<1536, 4>();
        positions::<2048, 4>();
    }
}
