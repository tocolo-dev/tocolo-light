//! Private long-input scorer. Keep all pair weights and a fraction of the residuals.
use super::packet::Locations;

#[inline(always)]
fn extra(t: &[u8; 65536], x: u32) -> i64 {
    let j = (x.wrapping_mul(0x9e37_79b9) >> 16) as usize;
    i64::from(t[j] as i8)
}

#[inline(never)]
pub fn count<const K: usize, const BYTES: usize, const N: usize, const RULE: usize>(
    a: &[u8; 65536],
    h: &[u8; 65536],
    s: &str,
    regular: impl Fn(&str) -> u64,
) -> u64 {
    let n = s.len();
    if n <= 128 {
        return regular(s);
    }
    let b = s.as_bytes();
    let shift = if n < 32768 {
        2
    } else if n < 131072 {
        1
    } else {
        0
    };
    let windows = N >> shift;
    let width = BYTES - if K == 1 { 2 } else { 0 };
    let body = (n - 6) / 2;
    let take = windows * width / 2;
    if body <= take {
        return regular(s);
    }
    let mut head = [255; 4];
    head[1..].copy_from_slice(&b[..3]);
    let mut tail = [255; 8];
    let end = &b[2 * body + 1..];
    tail[..end.len()].copy_from_slice(end);
    let score = |t: &[u8]| {
        let word = u32::from_le_bytes(*t.first_chunk().unwrap());
        i64::from(a[word as u16 as usize]) - 64 + extra(h, word)
    };
    let mut ends = score(&head);
    for j in (0..end.len() - 1).step_by(2) {
        ends += score(&tail[j..]);
    }
    let mut sum = 0;
    for start in (0..windows).step_by(16) {
        let input: [[u8; BYTES]; 16] = core::array::from_fn(|j| {
            let i = start + j;
            let pos = 1 + width * i + 2 * Locations::<N, RULE>::offset(i, shift, body - take);
            *b[pos..].first_chunk().unwrap()
        });
        for row in &input {
            if K == 1 {
                for j in 0..width / 2 {
                    sum += score(&row[j * 2..]) + 64;
                }
            } else {
                for j in 0..width / 4 {
                    let val = u32::from_le_bytes(*row[4 * j..].first_chunk().unwrap());
                    sum += i64::from(a[val as u16 as usize]) + i64::from(a[(val >> 16) as usize]);
                    if (j * 2).is_multiple_of(K) {
                        sum += K as i64 * extra(h, val);
                    }
                }
            }
        }
    }
    let total = i128::from(ends) + i128::from(sum - 64 * take as i64) * body as i128 / take as i128;
    ((total + 32) >> 6).clamp(1, n as i128) as u64
}
