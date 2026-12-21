//! Same tables with more separation between scoring positions for medium inputs.
use super::{Locations, Pair128, SegmentScores, count, run_candidate, unicode_run};

#[inline(always)]
pub fn frozen(c: &Pair128<'_>, s: &str) -> u64 {
    if s.len() < 131072 {
        c.tokens(s)
    } else {
        count::<18, 1536, 0, 32>(c, s)
    }
}

#[inline(always)]
fn adjustment(h: &[u8; 65536], x: u32) -> i64 {
    let i = x.wrapping_mul(0x9e37_79b9) >> 16;
    i64::from(h[i as usize] as i8)
}

#[inline(never)]
pub fn estimate<
    const N: usize,
    const LANES: usize,
    const STEP: usize,
    const EVERY: usize,
    const RULE: usize,
    const LOAD: usize,
>(
    c: &Pair128<'_>,
    a: &[u8; 65536],
    h: &[u8; 65536],
    s: &str,
) -> u64 {
    const GROUP: usize = 16;
    const {
        assert!(N.is_multiple_of(GROUP) && N * LANES * STEP <= 32768 - 8);
        assert!(STEP == 2 || STEP == 4 || STEP == 6);
        assert!(EVERY == 1 || (STEP == 2 && (EVERY == 2 || EVERY == 4)));
        assert!(LANES.is_multiple_of(4) && RULE <= 1);
        assert!(
            LOAD == if EVERY == 1 {
                (LANES - 1) * STEP + 4
            } else {
                LANES * STEP
            }
        );
    }
    let n = s.len();
    if !(32768..131072).contains(&n) {
        return frozen(c, s);
    }
    let b = s.as_bytes();
    if run_candidate(b, c.profile()).is_some() {
        return c.tokens(s);
    }
    if !b[0].is_ascii()
        && let Some(v) = unicode_run(s, c.profile(), 8192)
    {
        return v;
    }
    let body = (n - 6) / 2;
    let span = LANES * STEP;
    let slack = body * 2 - N * span;
    let mut rows = [[0u8; LOAD]; GROUP];
    let mut sum = 0i64;
    let (blocks, _) = Locations::<N, RULE>::FRACTIONS.as_chunks::<GROUP>();
    for (block, fractions) in blocks.iter().enumerate() {
        for j in 0..GROUP {
            let i = block * GROUP + j;
            // Restrict starts to the original pair alignment.
            let extra = ((u128::from(fractions[j]) * slack as u128) >> 64) as usize & !1;
            let at = 1 + i * span + extra;
            rows[j] = *b[at..].first_chunk().unwrap();
        }
        for row in &rows {
            if EVERY == 1 {
                for j in 0..LANES {
                    let w = u32::from_le_bytes(*row[STEP * j..].first_chunk().unwrap());
                    sum += i64::from(a[w as u16 as usize]) + adjustment(h, w);
                }
            } else {
                for j in 0..LANES / 2 {
                    let w = u32::from_le_bytes(*row[4 * j..].first_chunk().unwrap());
                    sum += i64::from(a[w as u16 as usize]) + i64::from(a[(w >> 16) as usize]);
                    if (2 * j).is_multiple_of(EVERY) {
                        sum += EVERY as i64 * adjustment(h, w);
                    }
                }
            }
        }
    }
    let take = (N * LANES) as i64;
    let total =
        i128::from(c.ends(b, body)) + i128::from(sum - 64 * take) * body as i128 / i128::from(take);
    ((total + 32) >> 6).clamp(1, n as i128) as u64
}
