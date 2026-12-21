// Integer division at every sample. Read the context separately from
// the pair and verify all seven outputs for each algorithm and profile.
fn direct<const KEY: u8>(b: &[u8], weights: &[u8]) -> [i64; 7] {
    let n = b.len();
    let mut text = Vec::with_capacity(n + 3);
    text.push(255);
    text.extend_from_slice(b);
    text.extend_from_slice(&[255, 255]);
    let score = |j: usize| {
        let pair = usize::from(text[j]) + 256 * usize::from(text[j + 1]);
        let z = usize::from(text[j + 2]);
        let offset = match KEY {
            0 => 0,
            1 => z % 4,
            2 => z / 64,
            3 => z % 8,
            4 => z / 32,
            5 => (z ^ (z / 8)) % 4,
            _ => unreachable!(),
        };
        i64::from(weights[pair + 65536 * offset]) - 64
    };
    let count = if n < 32768 {
        128
    } else if n < 131072 {
        256
    } else {
        512
    };
    let body = (n - 6) / 2;
    let ends = score(0) + (2 * body + 2..n).step_by(2).map(score).sum::<i64>();
    let round = |s: i64| ((s + 32) >> 6).clamp(1, n as i64);
    let all = round((0..n).step_by(2).map(score).sum());
    let mut out = [all; 7];
    for (z, (width, windows)) in [
        (32, count),
        (32, count * 3 / 2),
        (32, count * 2),
        (16, count * 2),
        (16, count * 3),
        (16, count * 4),
    ]
    .into_iter()
    .enumerate()
    {
        let take = width * windows / 2;
        if body <= take {
            continue;
        }
        let mut total = 0;
        for i in 0..windows {
            let frac = (i << 16) + usize::from(phase(i as u32 + 1));
            let at = 2 + width * i + 2 * ((body - take) * frac / (windows << 16));
            total += (at..at + width).step_by(2).map(score).sum::<i64>();
        }
        out[z + 1] = round(ends + total * body as i64 / take as i64);
    }
    out
}
