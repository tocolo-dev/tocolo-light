//! Grouped single-lookup research loop. Long text only. No public estimator.
use super::packet::Locations;

#[inline(always)]
fn point<const KEY: u8, const SIZE: usize>(table: &[u8; SIZE], b: &[u8]) -> i64 {
    let bits = if KEY == 0 {
        usize::from(u16::from_le_bytes(*b.first_chunk().unwrap()))
    } else {
        let k = u32::from_le_bytes(*b.first_chunk().unwrap()) as usize;
        match KEY {
            1 | 3 => k,
            2 => (k & 65535) | ((k >> 6) & 0x3_0000),
            4 => (k & 65535) | ((k >> 5) & 0x7_0000),
            5 => k ^ ((k >> 3) & 0x3_0000),
            _ => unreachable!(),
        }
    };
    i64::from(table[bits & (SIZE - 1)])
}

#[inline(never)]
pub fn count<const KEY: u8, const SIZE: usize, const BYTES: usize, const N: usize>(
    table: &[u8; SIZE],
    text: &str,
) -> u64 {
    const {
        assert!(KEY < 6 && SIZE.is_power_of_two() && BYTES >= 16 && N.is_multiple_of(64));
    }
    let b = text.as_bytes();
    let n = b.len();
    assert!(n > 128);
    let shift = if n < 32768 {
        2
    } else if n < 131072 {
        1
    } else {
        0
    };
    let blocks = N >> shift;
    let width = BYTES - if KEY == 0 { 0 } else { 2 };
    let take = blocks * width / 2;
    let body = (n - 6) / 2;
    let mut head = [255; 4];
    head[1..].copy_from_slice(&b[..3]);
    let mut tail = [255; 8];
    let end = &b[2 * body + 1..];
    tail[..end.len()].copy_from_slice(end);
    let score = |s: &[u8]| point::<KEY, SIZE>(table, s);
    let mut ends = score(&head) - 64;
    for j in (0..end.len() - 1).step_by(2) {
        ends += score(&tail[j..]) - 64;
    }
    let total = if body <= take {
        let mut s = 0;
        for j in 0..body {
            s += score(&b[1 + 2 * j..]) - 64;
        }
        i128::from(s + ends)
    } else {
        let mut s = 0;
        for start in (0..blocks).step_by(16) {
            let input: [[u8; BYTES]; 16] = core::array::from_fn(|j| {
                let i = start + j;
                let pos = 1 + width * i + 2 * Locations::<N, 0>::offset(i, shift, body - take);
                *b[pos..].first_chunk().unwrap()
            });
            for a in &input {
                for j in 0..width / 2 {
                    s += score(&a[2 * j..]);
                }
            }
        }
        i128::from(ends) + i128::from(s - 64 * take as i64) * body as i128 / take as i128
    };
    ((total + 32) >> 6).clamp(1, n as i128) as u64
}
