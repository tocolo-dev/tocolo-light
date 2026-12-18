// Four bytes cover a pair plus its neighbors. Direct ignores the last byte.
#[inline(always)]
fn pairs(text: &str, cap: usize, point: impl Fn(u32) -> i64) -> u64 {
    let b = text.as_bytes();
    let n = b.len();
    if n == 0 {
        return 0;
    }
    let body = n.saturating_sub(3) / 2;
    let take = cap / 2;
    let coverage = if body <= take { n } else { cap };
    if !b[0].is_ascii()
        && let Some(count) = unicode(text, coverage)
    {
        return count;
    }
    let mut run = candidate(b);
    if body <= take
        && let Some(byte) = run.filter(|&v| matches(v, b))
    {
        return repeated(byte, n);
    }

    // FF pads real document ends only. Each score uses units of 1/64 token.
    let at = |i: usize| b.get(i).copied().unwrap_or(255);
    let mut ends = point(u32::from_le_bytes([255, b[0], at(1), at(2)]));
    if n >= 3 {
        let j = (n - 1) & !1;
        ends += point(u32::from_le_bytes([b[j - 1], b[j], at(j + 1), 255]));
    }
    let window = |mut chunk: &[u8]| {
        let mut sum = 0;
        while chunk.len() >= 18 {
            for j in 0..8 {
                let i = 2 * j;
                sum += point(u32::from_le_bytes(chunk[i..i + 4].try_into().unwrap()));
            }
            chunk = &chunk[16..];
        }
        while let Some(w) = chunk.first_chunk::<4>() {
            sum += point(u32::from_le_bytes(*w));
            chunk = &chunk[2..];
        }
        sum
    };
    if body <= take {
        return finish(ends + window(&b[1..]), n);
    }

    let count = cap / 32;
    let mut sum = 0;
    run = run.filter(|&v| matches(v, &b[..3]) && matches(v, &b[n - 3..]));
    for i in 0..count {
        let start = 1 + 32 * i + 2 * offset(body - take, i, count);
        let part = &b[start..start + 34];
        sum += window(part);
        run = run.filter(|&v| matches(v, part));
    }
    if let Some(byte) = run {
        return repeated(byte, n);
    }
    // Match the original scorer's 12 fractional bits before extrapolation.
    let total = i128::from(ends * 64) + i128::from(sum * 64) * body as i128 / take as i128;
    ((total + 2048) >> 12).clamp(1, n as i128) as u64
}
