// A separate calculation with per-lane positions, division and signed loads.
impl Table {
    fn partial(
        &self,
        b: &[u8],
        params: &[(usize, usize, usize, usize)],
        fallback: i64,
    ) -> Vec<i64> {
        let n = b.len();
        let mut pad = Vec::with_capacity(n + 3);
        pad.push(255);
        pad.extend_from_slice(b);
        pad.extend_from_slice(&[255, 255]);
        let body = (n - 6) / 2;
        let ends = self.point(&pad)
            + (2 * body + 2..n)
                .step_by(2)
                .map(|j| self.point(&pad[j..]))
                .sum::<i64>();
        let divisor = if n < 32768 {
            4
        } else if n < 131072 {
            2
        } else {
            1
        };
        let mut result = vec![];
        for &(k, w, blocks, rule) in params {
            let count = blocks / divisor;
            let take = count * w / 2;
            if body <= take {
                result.push(fallback);
                continue;
            }
            let mut total = 0;
            for j in 0..count {
                let z = coordinate(j, rule);
                let pos = 2 + w * j + 2 * ((body - take) * ((j << 16) + z) / (count << 16));
                for lane in 0..w / 2 {
                    let rest = &pad[pos + 2 * lane..];
                    let key = usize::from(rest[0]) + 256 * usize::from(rest[1]);
                    let base = i64::from(self.pair[key]) - 64;
                    total += base;
                    if lane % k == 0 {
                        total += (self.point(rest) - base) * k as i64;
                    }
                }
            }
            let raw = ends + total * body as i64 / take as i64;
            result.push(((raw + 32) >> 6).clamp(1, n as i64));
        }
        result
    }
}
