//! End-to-end estimate of a total for a set of documents. No fitting.
//! Timing includes building length bins, selecting a sample, both counters
//! and aggregation. There is no per-document accuracy guarantee.
#![forbid(unsafe_code)]
#[allow(dead_code)]
#[path = "../metered.rs"]
mod metered;
use light::v3::{Estimator, experimental::Specialized, indexed::Indexed};
use rayon::prelude::*;
use std::{env, fs, path::PathBuf};
use tocolo::{Counter, Options};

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
    proxy: impl Fn(&String) -> u64 + Sync,
    mut seed: u64,
    stride: usize,
    parallel: bool,
) -> u64 {
    let mut bins: [Vec<usize>; usize::BITS as usize + 1] = std::array::from_fn(|_| Vec::new());
    for (i, text) in texts.iter().enumerate() {
        let index = usize::BITS - text.len().leading_zeros();
        bins[index as usize].push(i);
    }
    let mut sample = Vec::new();
    let mut sums = Vec::new();
    let weights: Vec<u64> = if parallel {
        texts.par_iter().with_min_len(16).map(&proxy).collect()
    } else {
        texts.iter().map(&proxy).collect()
    };
    for bin in bins.iter_mut().filter(|b| !b.is_empty()) {
        let n = bin.len();
        let k = n.div_ceil(stride).max(2).min(n);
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
    let exact: Vec<u64> = if parallel {
        counter.text_batch(&sample).unwrap()
    } else {
        sample
            .iter()
            .map(|s| counter.text_tokens(s).unwrap())
            .collect()
    };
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
    let mut storage = vec![0; Specialized::STORAGE_BYTES];
    let hot = Specialized::new(v3.profile(), &mut storage).unwrap();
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
    let specialized = |s: &String| hot.tokens(s);
    let bytes = |s: &String| s.len() as u64;
    let ops: &[metered::Method<[String]>] = &[
        ("regular", &|t| {
            t.iter().map(|s| full.text_tokens(s).unwrap()).sum()
        }),
        ("batch", &|t| full.text_batch(t).unwrap().into_iter().sum()),
        ("sel", &|t| t.iter().map(sel).sum()),
        ("five", &|t| t.iter().map(five).sum()),
        ("specialized", &|t| t.iter().map(specialized).sum()),
        ("rate32", &|t| estimate(t, &full, bytes, seed, 32, false)),
        ("rate12", &|t| estimate(t, &full, bytes, seed, 12, false)),
        ("sel32", &|t| estimate(t, &full, sel, seed, 32, false)),
        ("five32", &|t| estimate(t, &full, five, seed, 32, false)),
        ("specialized32", &|t| {
            estimate(t, &full, specialized, seed, 32, false)
        }),
        ("rate32_par", &|t| estimate(t, &full, bytes, seed, 32, true)),
        ("rate12_par", &|t| estimate(t, &full, bytes, seed, 12, true)),
        ("sel32_par", &|t| estimate(t, &full, sel, seed, 32, true)),
        ("five32_par", &|t| estimate(t, &full, five, seed, 32, true)),
        ("specialized32_par", &|t| {
            estimate(t, &full, specialized, seed, 32, true)
        }),
    ];
    metered::serve_inputs(&[rows], Vec::as_slice, ops, |_| {});
}
