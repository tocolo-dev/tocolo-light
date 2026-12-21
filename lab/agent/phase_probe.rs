// Alternative layouts for the scalar accuracy probe. No runtime selection logic.
// Each pair of consecutive antithetic phases has mean 0.5. The reversed bits
// ensure balanced coverage of the phase range at every power-of-two prefix.
fn coordinate(i: usize, rule: usize) -> usize {
    let j = i as u32;
    let random = phase(j + 1);
    let mirror = phase((j >> 1) + 1);
    let p = match rule {
        0 => random,
        1 => {
            if i % 2 == 0 {
                mirror
            } else {
                !mirror
            }
        }
        2 => (j.wrapping_mul(0x9e37_79b9).wrapping_add(1 << 31) >> 16) as u16,
        3 => (j as u16).reverse_bits() ^ 0xa5a5,
        4 => (random >> 4) | (((j as u16).reverse_bits() ^ phase((j >> 4) + 1)) & 0xf000),
        5 => (random >> 1) + 16384,
        _ => unreachable!(),
    };
    usize::from(p)
}

impl Table {
    fn grid(&self, text: &[u8]) -> Vec<i64> {
        let n = text.len();
        let blocks = if n < 32768 {
            128
        } else if n < 131072 {
            256
        } else {
            512
        };
        let mut padded = Vec::with_capacity(n + 3);
        padded.push(255);
        padded.extend_from_slice(text);
        padded.extend_from_slice(&[255; 2]);
        let point = |i| self.point(&padded[i..]);
        let body = (n - 6) / 2;
        let end = point(0) + (2 * body + 2..n).step_by(2).map(point).sum::<i64>();
        let mut outputs = self.score(text);
        for (width, count) in [
            (32, blocks),
            (16, blocks * 2),
            (32, blocks * 3 / 2),
            (16, blocks * 3),
            (32, blocks * 2),
            (16, blocks * 4),
        ] {
            let take = width * count / 2;
            for rule in 0..6 {
                if body <= take {
                    outputs.push(outputs[0]);
                    continue;
                }
                let mut sum = 0;
                for i in 0..count {
                    let phase = coordinate(i, rule);
                    let start =
                        2 + width * i + 2 * ((body - take) * ((i << 16) + phase) / (count << 16));
                    sum += (start..start + width).step_by(2).map(point).sum::<i64>();
                }
                outputs
                    .push(((end + sum * body as i64 / take as i64 + 32) >> 6).clamp(1, n as i64));
            }
        }
        outputs
    }
}
