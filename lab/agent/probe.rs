//! Independent scalar calculation for studying the error of a single long request.
//! Uses only the local numeric packs and length-prefixed development inputs.
#![forbid(unsafe_code)]
use std::{
    env, fs,
    io::{self, Write},
};

struct Table {
    pair: Vec<u8>,
    extra: Vec<u8>,
}

fn phase(mut x: u32) -> u16 {
    x = x.wrapping_mul(0x9e37_79b9);
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
    ((x ^ (x >> 15)).wrapping_mul(0x846c_a68b) >> 16) as u16
}

impl Table {
    fn point(&self, word: &[u8]) -> i64 {
        let w = u32::from_le_bytes(word[..4].try_into().unwrap());
        let j = w.wrapping_mul(0x9e37_79b9) >> 16;
        i64::from(self.pair[w as u16 as usize]) - 64 + i64::from(self.extra[j as usize] as i8)
    }

    // The scalar positions match the first-pass estimate at (32, 512, 2) above
    // 128 KiB, except for the explicit repeated-character shortcuts. Check
    // the baseline against the original library on every development request.
    fn score(&self, text: &[u8]) -> Vec<i64> {
        let n = text.len();
        assert!(n > 128 && n < (1 << 25));
        let cap = if n < 32768 {
            4096
        } else if n < 131072 {
            8192
        } else {
            16384
        };
        let blocks = cap / 32;
        let body = (n - 6) / 2;
        let mut pad = Vec::with_capacity(n + 3);
        pad.push(255);
        pad.extend_from_slice(text);
        pad.extend_from_slice(&[255, 255]);
        let point = |i| self.point(&pad[i..]);
        let end = point(0) + (2 * body + 2..n).step_by(2).map(point).sum::<i64>();
        let round = |sum: i64| ((sum + 32) >> 6).clamp(1, n as i64);
        let full = round((0..n).step_by(2).map(point).sum());
        let sample = |span: usize, count: usize, stride: usize, swap: bool| {
            if span * count >= body * 2 {
                return full;
            }
            let slack = body - span * count / 2;
            let mut sum = 0;
            for i in 0..count {
                let p = phase(i as u32 + 1);
                let at = 2 + i * span + 2 * (slack * ((i << 16) + usize::from(p)) / (count << 16));
                let shift = if swap { (p & 1) as usize } else { 0 };
                for k in (0..span).step_by(stride) {
                    sum += point(at + shift + k);
                }
            }
            let take = span / stride * count;
            round(end + sum * body as i64 / take as i64)
        };
        let mut out = vec![full];
        for (span, count, stride, swap) in [
            (32, blocks, 2, false),
            (32, blocks, 2, true),
            (16, 2 * blocks, 2, false),
            (16, 3 * blocks / 2, 2, false),
            (16, 3 * blocks, 2, false),
            (24, 2 * blocks, 2, false),
            (32, 3 * blocks / 2, 2, false),
            (32, 2 * blocks, 2, false),
            (48, blocks, 2, false),
            (64, blocks, 2, false),
            (64, blocks, 4, false),
            (64, blocks, 4, true),
            (96, blocks, 6, false),
        ] {
            out.push(sample(span, count, stride, swap));
        }
        out
    }
}

fn main() {
    let mut files = env::args().skip(1);
    let pack = fs::read(files.next().unwrap()).unwrap();
    assert_eq!(pack.len(), 8 + 2 * 65536);
    assert_eq!(&pack[..4], b"P\x10\0\x10");
    let table = Table {
        pair: pack[8..65544].to_vec(),
        extra: pack[65544..].to_vec(),
    };
    let mut out = io::BufWriter::new(io::stdout().lock());
    for path in files {
        let data = fs::read(path).unwrap();
        let mut rows = &data[..];
        while !rows.is_empty() {
            let n = u32::from_le_bytes(rows[..4].try_into().unwrap()) as usize;
            let text = &rows[4..n + 4];
            for x in table.score(text) {
                out.write_all(&x.to_le_bytes()).unwrap();
            }
            rows = &rows[4 + n..];
        }
    }
    out.flush().unwrap();
}
