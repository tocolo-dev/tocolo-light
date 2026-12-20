//! End-to-end estimate of a total for a set of documents. No fitting.
//! Timing includes building length bins, selecting a sample, both counters
//! and aggregation. There is no per-document accuracy guarantee.
#![forbid(unsafe_code)]
#[allow(dead_code)]
#[path = "../metered.rs"]
mod metered;
use light::v3::{Estimator, Mode, indexed::Indexed};
use rayon::prelude::*;
use std::{env, fs, path::PathBuf};
use tocolo::{Counter, Options, SampleOptions};

// Deterministic draws let the Python implementation check the Rust results.
fn draw(seed: &mut u64, n: usize) -> usize {
    *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((u128::from(z ^ (z >> 31)) * n as u128) >> 64) as usize
}

fn estimate(
    texts: &[String],
    counter: &Counter,
    proxy: impl Fn(&String) -> u64 + Send + Sync,
    mut seed: u64,
) -> u64 {
    let mut bins: [Vec<usize>; usize::BITS as usize + 1] = std::array::from_fn(|_| Vec::new());
    for (i, text) in texts.iter().enumerate() {
        let index = usize::BITS - text.len().leading_zeros();
        bins[index as usize].push(i);
    }
    let mut sample = Vec::new();
    let mut sums = Vec::new();
    let weights: Vec<_> = texts.par_iter().with_min_len(16).map(proxy).collect();
    for bin in bins.iter_mut().filter(|b| !b.is_empty()) {
        let n = bin.len();
        let k = n.div_ceil(32).max(2).min(n);
        let total: u64 = bin.iter().map(|&i| weights[i]).sum();
        let mut observed = 0;
        for j in 0..k {
            let idx = j + draw(&mut seed, n - j);
            bin.swap(j, idx);
            sample.push(texts[bin[j]].as_str());
            observed += weights[bin[j]];
        }
        // Fall back to a sample mean for a zero denominator.
        let (a, b) = if observed == 0 {
            (n as u64, k as u64)
        } else {
            (total, observed)
        };
        sums.push((k, a, b));
    }
    let exact = counter.text_batch(&sample).unwrap();
    let mut start = 0;
    let mut total = 0u128;
    for (k, a, b) in sums {
        let y: u64 = exact[start..start + k].iter().sum();
        total += (u128::from(y) * u128::from(a) + u128::from(b / 2)) / u128::from(b);
        start += k;
    }
    u64::try_from(total).unwrap()
}

fn main() {
    let mut args = env::args().skip(1);
    let spec = args.next().unwrap();
    let (seed, model) = spec.split_once(':').unwrap();
    let seed: u64 = seed.parse().unwrap();
    let mut rows = Vec::new();
    for path in args {
        rows.extend(serde_json::from_slice::<Vec<String>>(&fs::read(path).unwrap()).unwrap());
    }
    let v3 = Estimator::new(model).unwrap();
    let family = v3.profile().name();
    let data = PathBuf::from(env::var_os("TOCOLO_LIGHT_DATA").unwrap()).join("target");
    let cache = data.join("assets");
    let base = fs::read(data.join(format!("lab/boundary/machine-corrected-{family}.bin"))).unwrap();
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("distilled");
    let table = fs::read(dir.join(format!("front-4-{family}.bin"))).unwrap();
    let indexed = Indexed::new(v3.profile(), &base, None, &table);
    let full = Counter::new(
        model,
        Options {
            cache: Some(&cache),
            exact_text: true,
        },
    )
    .unwrap();
    assert_eq!(full.text_quality().to_string(), "exact");
    let five = |s: &String| indexed.count::<128, false, false, 32>(s);
    let sel = |s: &String| v3.tokens(s);
    let generic = Estimator::universal();
    let quick = v3.with_mode(Mode::Tiny);
    let universal = |s: &String| generic.tokens(s);
    let tiny = |s: &String| quick.tokens(s);
    let bytes = |s: &String| s.len() as u64;
    let chars = |s: &String| s.chars().count() as u64;
    let sample = |t: &[String], window_bytes, min_strata, max_strata| {
        let mut options = SampleOptions {
            window_bytes,
            min_strata,
            max_strata,
            ..SampleOptions::default()
        };
        if min_strata != max_strata {
            options.max_relative_error = 0.05;
        }
        t.par_iter()
            .map(|s| full.estimate_sampled(s, options).unwrap().tokens)
            .sum()
    };
    // No per-row output is needed for a total. Sum within each parallel block.
    let ops: &[metered::Method<[String]>] = &[
        ("batch", &|t| full.text_batch(t).unwrap().into_iter().sum()),
        ("regular_par", &|t| {
            t.par_iter().map(|s| full.text_tokens(s).unwrap()).sum()
        }),
        ("sample256_par", &|t| sample(t, 64, 4, 4)),
        ("sample1024_par", &|t| sample(t, 128, 8, 8)),
        ("adaptive_par", &|t| sample(t, 128, 4, 32)),
        ("sel_par", &|t| t.par_iter().with_min_len(16).map(sel).sum()),
        ("tiny_par", &|t| {
            t.par_iter().with_min_len(16).map(tiny).sum()
        }),
        ("universal_par", &|t| {
            t.par_iter().with_min_len(16).map(universal).sum()
        }),
        ("five_par", &|t| {
            t.par_iter().with_min_len(16).map(five).sum()
        }),
        ("rate32_par", &|t| estimate(t, &full, bytes, seed)),
        ("char32_par", &|t| estimate(t, &full, chars, seed)),
        ("sel32_par", &|t| estimate(t, &full, sel, seed)),
        ("tiny32_par", &|t| estimate(t, &full, tiny, seed)),
        ("universal32_par", &|t| estimate(t, &full, universal, seed)),
        ("five32_par", &|t| estimate(t, &full, five, seed)),
    ];
    metered::serve_inputs(&[rows], Vec::as_slice, ops, |_| {});
}
