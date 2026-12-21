// Appended after the scalar pair calculation in probe.rs.
impl Table {
    fn coverage(&self, b: &[u8]) -> Vec<i64> {
        let n = b.len();
        assert!((32768..131072).contains(&n));
        let body = (n - 6) / 2;
        let mut pad = vec![255];
        pad.extend_from_slice(b);
        pad.extend_from_slice(&[255, 255]);
        let end = self.point(&pad)
            + (2 * body + 2..n)
                .step_by(2)
                .map(|j| self.point(&pad[j..]))
                .sum::<i64>();
        let mut scores = Vec::with_capacity(body);
        for j in (2..2 * body + 2).step_by(2) {
            let v = u32::from_le_bytes(pad[j..j + 4].try_into().unwrap());
            let h = (v.wrapping_mul(0x9e37_79b9) >> 16) as usize;
            scores.push((self.pair[(v & 65535) as usize], self.extra[h] as i8));
        }
        let mut results = Vec::new();
        for shift in 0..8u32 {
            for &(points, lanes, stride, period, mirror) in CONFIG {
                let windows = points / lanes;
                let span = lanes * stride / 2;
                let slack = body - windows * span;
                let mut total = 0;
                for i in 0..windows {
                    let phase_index = if mirror { i / 2 } else { i };
                    let mut p = phase(1 + phase_index as u32 + shift * 8192);
                    if mirror && i % 2 == 1 {
                        p = !p;
                    }
                    let pos = i * span + slack * ((i << 16) + p as usize) / (windows << 16);
                    for j in 0..lanes {
                        let (a, h) = scores[pos + j * stride / 2];
                        total += i64::from(a) - 64;
                        if j % period == 0 {
                            total += period as i64 * i64::from(h);
                        }
                    }
                }
                let score = end + total * body as i64 / points as i64;
                results.push(((score + 32) >> 6).clamp(1, n as i64));
            }
        }
        results
    }
}
