pub(super) fn budget(n: usize) -> usize {
    match n {
        0..32768 => 4096,
        32768..131072 => 8192,
        _ => 16384,
    }
}

#[inline(always)]
fn detail(x: u64, scale: i64) -> i64 {
    static TABLE: &[u8; 1 << 22] = include_bytes!("six.bin");
    let center = (x >> 8) as u32;
    let h = (x & 0xffff_ffff_ffff).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let [tag, delta] = TABLE.as_chunks::<2>().0[(h >> 43) as usize];
    let hit = i64::from(tag == (h >> 35) as u8);
    base(center) + scale * (correction(center) + hit * i64::from(delta as i8))
}

// Eight pairs per iteration on full text. Sixteen on sampled text so the
// compiler sees all independent reads of a 32-byte window together.
#[inline(always)]
fn section<const PAIRS: usize>(mut b: &[u8], point: impl Fn(u64) -> i64) -> i64 {
    let mut sum = 0;
    while b.len() >= 2 * PAIRS + 6 {
        for i in 0..PAIRS {
            let start = i * 2;
            sum += point(u64::from_le_bytes(b[start..start + 8].try_into().unwrap()));
        }
        b = &b[2 * PAIRS..];
    }
    while let Some(word) = b.first_chunk::<8>() {
        sum += point(u64::from_le_bytes(*word));
        b = &b[2..];
    }
    sum
}

fn endpoints(b: &[u8], body: usize) -> i64 {
    let n = b.len() - 2 * body;
    let (first, mut last) = if let Some(start) = b.first_chunk::<8>() {
        let end = u64::from_le_bytes(*b.last_chunk::<8>().unwrap());
        (u64::from_le_bytes(*start), !(!end >> (8 * (8 - n))))
    } else {
        let mut pad = [255; 8];
        pad[..n].copy_from_slice(b);
        let word = u64::from_le_bytes(pad);
        (word, word)
    };
    let mut ends = detail((first << 16) | 65535, 1);
    for _ in 1..n.div_ceil(2) {
        ends += detail(last, 1);
        last = (last >> 16) | 0xffff_0000_0000_0000;
    }
    ends
}

#[inline]
fn wide(text: &str, width: usize, sample: impl Fn(usize, &[u8]) -> i64) -> u64 {
    let b = text.as_bytes();
    let n = b.len();
    if n == 0 {
        return 0;
    }
    let body = n.saturating_sub(6) / 2;
    let cap = budget(n);
    let take = cap / 2;
    let coverage = if body <= take { n } else { cap };
    if !b[0].is_ascii()
        && let Some(v) = unicode(text, coverage)
    {
        return v;
    }
    let run = candidate(b);
    if body <= take {
        if let Some(byte) = run.filter(|&v| matches(v, b)) {
            return repeated(byte, n);
        }
        return finish(endpoints(b, body) + section::<8>(b, |x| detail(x, 1)), n);
    }
    let count = cap / width;
    let chunk = |i| {
        let pos = width * i + 2 * offset(body - take, i, count);
        &b[pos..pos + width + 6]
    };
    if let Some(byte) = run.filter(|&v| {
        matches(v, &b[..6]) && matches(v, &b[n - 7..]) && (0..count).all(|i| matches(v, chunk(i)))
    }) {
        return repeated(byte, n);
    }
    let sum: i64 = (0..count).map(|i| sample(i, chunk(i))).sum();
    let total = i128::from(endpoints(b, body)) + i128::from(sum) * body as i128 / take as i128;
    ((total + 32) >> 6).clamp(1, n as i128) as u64
}
