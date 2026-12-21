//! Exact-cost variants for the frozen 24 KiB sampling plan.
use super::{Locations, Pair128, SegmentScores, count, run_candidate, unicode_run};

const WINDOWS: usize = 1536;
const WIDTH: usize = 16;
const PAIRS: usize = WINDOWS * (WIDTH / 2);
type Plan = Locations<WINDOWS, 0>;

// If slack is in pairs, the byte offset is twice floor(f * slack).
// Taking the high product with twice the slack first, then clearing its
// low bit, is identical. Use the same fraction and large-offset fallback.
#[inline(always)]
fn even_byte(fraction: u64, slack: usize) -> usize {
    debug_assert!(slack <= 1 << 31);
    ((u128::from(fraction) * (2 * slack as u128)) >> 64) as usize & !1
}

#[inline(never)]
fn large<const GROUP: usize, const LOAD: usize, const EVEN: bool>(
    table: &Pair128<'_>,
    text: &str,
) -> u64 {
    const {
        assert!(WINDOWS.is_multiple_of(GROUP) && (LOAD == 18 || LOAD == 20));
    }
    let n = text.len();
    debug_assert!(n >= 131072);
    let body = (n - 6) / 2;
    let slack = body - PAIRS;
    let b = text.as_bytes();
    if slack > 1 << 31 || run_candidate(b, table.profile()).is_some() {
        return count::<18, WINDOWS, 0, 32>(table, text);
    }
    if !b[0].is_ascii()
        && let Some(c) = unicode_run(text, table.profile(), 16384)
    {
        return c;
    }
    let mut sum = 0;
    let mut rows = [[0u8; LOAD]; GROUP];
    let (groups, _) = Plan::FRACTIONS.as_chunks::<GROUP>();
    for (block, fractions) in groups.iter().enumerate() {
        for j in 0..GROUP {
            let i = block * GROUP + j;
            let extra = if EVEN {
                even_byte(fractions[j], slack)
            } else {
                2 * Plan::offset(i, 0, slack)
            };
            // Even the last window ends by byte 2*body+5 (exclusive)
            // for LOAD=20. Two of those bytes never enter a key.
            let at = 1 + WIDTH * i + extra;
            rows[j] = *b[at..].first_chunk().unwrap();
        }
        for row in &rows {
            if LOAD == 18 {
                for j in 0..8 {
                    let word = u32::from_le_bytes(*row[2 * j..].first_chunk().unwrap());
                    sum += table.point(u64::from(word) << 8);
                }
            } else {
                for j in 0..4 {
                    let word = u64::from_le_bytes(*row[4 * j..].first_chunk().unwrap());
                    sum += table.point(word << 8) + table.point(word >> 8);
                }
            }
        }
    }
    let total = i128::from(table.ends(b, body))
        + i128::from(sum - 64 * PAIRS as i64) * body as i128 / PAIRS as i128;
    ((total + 32) >> 6).clamp(1, n as i128) as u64
}

#[inline(always)]
pub fn estimate<const GROUP: usize, const LOAD: usize, const EVEN: bool>(
    table: &Pair128<'_>,
    text: &str,
) -> u64 {
    if text.len() < 131072 {
        table.tokens(text)
    } else {
        large::<GROUP, LOAD, EVEN>(table, text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_division_and_both_offsets_agree() {
        for i in 0..WINDOWS {
            let p = Plan::numerator(i) as u128;
            for shift in 0..usize::BITS - 1 {
                let edge = 1usize << shift;
                for slack in [edge - 1, edge, edge + 1] {
                    let expected = (p * slack as u128 / ((WINDOWS as u128) << 16)) as usize;
                    assert_eq!(Plan::offset(i, 0, slack), expected);
                    if slack <= 1 << 31 {
                        assert_eq!(even_byte(Plan::FRACTIONS[i], slack), 2 * expected);
                    }
                }
            }
        }
    }
}
