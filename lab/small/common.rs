// Fixed positions across equal strata, aligned to the trained two-byte stride.
const fn phase(mut x: u32) -> u16 {
    x = x.wrapping_mul(0x9e37_79b9);
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
    ((x ^ (x >> 15)).wrapping_mul(0x846c_a68b) >> 16) as u16
}

const PHASES: [u16; 512] = {
    let mut values = [0; 512];
    let mut i = 0;
    while i < values.len() {
        values[i] = phase(i as u32 + 1);
        i += 1;
    }
    values
};

#[inline]
fn offset(slack: usize, i: usize, count: usize) -> usize {
    let position = (i << 16) + usize::from(PHASES[i]);
    ((slack as u128 * position as u128) >> (16 + count.trailing_zeros())) as usize
}

// Most families group runs of digits. Two families use the ordinary score
// for mixtures, and the repeated-byte price only for identical digits.
#[inline]
fn candidate(b: &[u8]) -> Option<u8> {
    let first = b[0];
    let last = b[b.len() - 1];
    if first.is_ascii_digit() && last.is_ascii_digit() {
        Some(if VARIABLE_DIGITS { first } else { b'0' })
    } else if first.is_ascii() && first == last && b.get(1) == Some(&first) {
        Some(first)
    } else {
        None
    }
}

#[inline]
fn matches(byte: u8, b: &[u8]) -> bool {
    if !VARIABLE_DIGITS && byte == b'0' {
        b.iter().all(u8::is_ascii_digit)
    } else {
        b.iter().all(|&x| x == byte)
    }
}

fn repeated(byte: u8, n: usize) -> u64 {
    static RATES: &[u8; 256] = include_bytes!("ascii.bin");
    let rate = u16::from_le_bytes(RATES.as_chunks::<2>().0[byte as usize]);
    (u128::from(rate) * n as u128)
        .div_ceil(768)
        .clamp(1, n as u128) as u64
}

// A long repeated scalar is checked at the phase of each sample.
// The compact data file holds only this family's 48-character probes.
fn unicode(text: &str, budget: usize) -> Option<u64> {
    let first = text.chars().next()?;
    let w = first.len_utf8();
    let b = text.as_bytes();
    let n = b.len();
    if n != w {
        let prefix = &b[..w];
        if b.get(w..2 * w) != Some(prefix) || !n.is_multiple_of(w) || &b[n - w..] != prefix {
            return None;
        }
        if n == budget {
            if b[w..] != b[..n - w] {
                return None;
            }
        } else {
            let count = budget / 64;
            for i in 0..count {
                let at = 64 * i + 2 * offset((n - budget) / 2, i, count);
                let start = if i == 0 { at } else { at - 2 };
                let chunk = &b[start..at + 64];
                let pos = start % w;
                if chunk[..w] != b[pos..pos + w] || chunk[w..] != chunk[..chunk.len() - w] {
                    return None;
                }
            }
        }
    }
    let index = match first as usize {
        c @ 128..0xd800 => c - 128,
        c @ 0xe000..0x10000 => c - 128 - 0x800,
        c @ 0x1f000..0x1fc00 => c - 128 - 0x800 - 0xf000,
        _ => return None,
    };
    static RATES: &[u8; 66432] = include_bytes!("unicode.bin");
    Some(
        (u128::from(RATES[index]) * (n / w) as u128)
            .div_ceil(48)
            .clamp(1, n as u128) as u64,
    )
}

#[inline]
fn finish(total: i64, n: usize) -> u64 {
    ((total + 32) >> 6).clamp(1, n as i64) as u64
}
