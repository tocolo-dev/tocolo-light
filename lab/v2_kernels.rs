//! Experiment only. Time the interior of the frozen o200k dense rule.
//! Interval endpoints have three bytes of left context. Sum parity is
//! checked before timing. No edges, sampling decisions or rounding here.
use fearless_simd::{Level, dispatch, prelude::*, u32x4};
use rayon::{ThreadPoolBuilder, join};
use std::{hint::black_box, time::Instant};

static TABLE: &[u8; 26 * 262144] = include_bytes!("../src/v2/context.bin");
const MULTIPLIER: u32 = 0x9e37_79b9;

#[inline(always)]
fn rate(word: u32, hash: u32) -> i64 {
    let (p, h) = TABLE.split_at(26 << 17);
    let pairs = &p.as_chunks::<2>().0.as_chunks::<65536>().0[0];
    let context = &h.as_chunks::<131072>().0[0];
    let baseline = i16::from_le_bytes(pairs[(word >> 16) as usize]);
    let correction = context[hash as usize & 131071] as i8;
    i64::from(baseline) + 128 * i64::from(correction)
}

#[inline(always)]
fn scalar(b: &[u8]) -> i64 {
    let mut total = 0;
    let mut i = 0;
    while i + 19 <= b.len() {
        for j in 0..16 {
            let x = u32::from_le_bytes(b[i + j..i + j + 4].try_into().unwrap());
            total += rate(x, x.wrapping_mul(MULTIPLIER) >> 15);
        }
        i += 16;
    }
    for w in b[i..].windows(4) {
        let x = u32::from_le_bytes(w.try_into().unwrap());
        total += rate(x, x.wrapping_mul(MULTIPLIER) >> 15);
    }
    total
}

#[inline(always)]
fn vector<S: Simd>(s: S, b: &[u8]) -> i64 {
    let mut total = 0;
    let mut i = 0;
    while i + 19 <= b.len() {
        for off in (0..16).step_by(4) {
            let words = u32x4::from_fn(s, |j| {
                let start = i + off + j;
                u32::from_le_bytes(b[start..start + 4].try_into().unwrap())
            });
            let hashes = (words * MULTIPLIER) >> 15;
            for j in 0..4 {
                total += rate(words[j], hashes[j]);
            }
        }
        i += 16;
    }
    total + scalar(&b[i..])
}

fn two(b: &[u8]) -> i64 {
    let mid = b.len().saturating_sub(3) / 2;
    let (a, z) = join(|| scalar(&b[..b.len().min(mid + 3)]), || scalar(&b[mid..]));
    a + z
}

fn elapsed(inputs: &[String], op: impl Fn(&[u8]) -> i64) -> f64 {
    let batch = |n| {
        let started = Instant::now();
        for _ in 0..n {
            for t in inputs {
                black_box(op(black_box(t.as_bytes())));
            }
        }
        started.elapsed().as_secs_f64() * 1e9
    };
    let mut n = 1;
    while batch(n) < 2e6 {
        n *= 2;
    }
    let mut samples = [0.0; 11];
    for v in &mut samples {
        *v = batch(n) / (n * inputs.len()) as f64;
    }
    samples.sort_by(f64::total_cmp);
    samples[5]
}

fn main() {
    let level = Level::new();
    let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    let simd = |b: &[u8]| dispatch!(level, s => vector(s,b));
    for path in std::env::args().skip(1) {
        let inputs: Vec<String> = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        pool.install(|| {
            for s in &inputs {
                let b = s.as_bytes();
                assert_eq!(scalar(b), simd(b));
                assert_eq!(scalar(b), two(b));
            }
        });
        let single = elapsed(&inputs, scalar);
        let vectorized = elapsed(&inputs, simd);
        // Compare computing inside an existing worker with submitting from outside.
        let inside = pool.install(|| elapsed(&inputs, two));
        let outside = elapsed(&inputs, |b| pool.install(|| two(b)));
        let bytes: usize = inputs.iter().map(String::len).sum();
        println!(
            "{path} {} {} {single:.1} {vectorized:.1} {inside:.1} {outside:.1}",
            inputs.len(),
            bytes
        );
    }
}
