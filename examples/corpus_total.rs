//! Estimate an aggregate across many documents with a few exact calls.
//! Run with cargo run --release --offline --example corpus_total.
//!
//! Both counters must refer to the same raw-text tokenizer. This example
//! uses exact counts from a small local fixture so it needs no tokenizer
//! dependency. In a real job use |_, text| counter.text_tokens(text).
//! An aggregate estimate cannot enforce a context window or predict a bill.
#![forbid(unsafe_code)]
use std::convert::Infallible;
use tocolo_light::v3::Estimator;

#[derive(Default, Clone, Copy)]
struct Bin {
    rows: usize,
    remaining: usize,
    needed: usize,
    sampled: usize,
    proxy: u64,
    sample_proxy: u64,
    sample_exact: u64,
}

#[derive(Debug, PartialEq)]
enum Error<E> {
    Exact(E),
    Overflow,
}

// SplitMix64 for reproducible sampling. Multiply-high maps a draw to a row.
fn draw(seed: &mut u64, n: usize) -> usize {
    *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((u128::from(z ^ (z >> 31)) * n as u128) >> 64) as usize
}

/// Return (estimated total, number of exact calls). Two passes, constant
/// scratch space. Each length bin gets a sample without replacement.
fn estimate<S: AsRef<str>, E>(
    docs: &[S],
    light: Estimator,
    mut seed: u64,
    mut exact: impl FnMut(usize, &str) -> Result<u64, E>,
) -> Result<(u64, usize), Error<E>> {
    let mut bins = [Bin::default(); usize::BITS as usize + 1];
    let index = |s: &str| (usize::BITS - s.len().leading_zeros()) as usize;
    for doc in docs {
        bins[index(doc.as_ref())].rows += 1;
    }
    for b in &mut bins {
        b.remaining = b.rows;
        b.needed = b.rows.div_ceil(32).max(2).min(b.rows);
    }
    for (i, doc) in docs.iter().enumerate() {
        let text = doc.as_ref();
        let b = &mut bins[index(text)];
        let proxy = light.tokens(text);
        b.proxy = b.proxy.checked_add(proxy).ok_or(Error::Overflow)?;
        if b.needed != 0 && draw(&mut seed, b.remaining) < b.needed {
            let count = exact(i, text).map_err(Error::Exact)?;
            b.sample_exact = b.sample_exact.checked_add(count).ok_or(Error::Overflow)?;
            b.sample_proxy += proxy; // bounded by the checked total above
            b.sampled += 1;
            b.needed -= 1;
        }
        b.remaining -= 1;
    }
    let mut total = 0u64;
    let mut sampled = 0;
    for b in bins.iter().filter(|b| b.rows > 0) {
        // Scale this bin by the observed exact-to-estimated ratio. If
        // the sample has zero proxy mass, use its exact per-row mean.
        let (x, d) = if b.sample_proxy == 0 {
            (b.rows as u64, b.sampled as u64)
        } else {
            (b.proxy, b.sample_proxy)
        };
        let value =
            (u128::from(x) * u128::from(b.sample_exact) + u128::from(d / 2)) / u128::from(d);
        total = total
            .checked_add(u64::try_from(value).map_err(|_| Error::Overflow)?)
            .ok_or(Error::Overflow)?;
        sampled += b.sampled;
    }
    Ok((total, sampled))
}

fn main() {
    let light = Estimator::new("gpt-5.5").unwrap();
    let mut rows = include_str!("../tests/accuracy.tsv").lines();
    let profile = rows.next().unwrap().split('\t').next().unwrap();
    assert_eq!(profile, light.profile().name());
    let (labels, docs): (Vec<u64>, Vec<_>) = rows
        .map(|line| {
            let (value, rest) = line.split_once('\t').unwrap();
            (
                value.parse::<u64>().unwrap(),
                rest.rsplit_once('\t').unwrap().1,
            )
        })
        .unzip();
    let (tokens, sampled) =
        estimate(&docs, light, 853821, |i, _| Ok::<_, Infallible>(labels[i])).unwrap();
    println!(
        "{} raw texts, {profile}, {:?}, {sampled} sampled exactly",
        docs.len(),
        light.mode()
    );
    println!(
        "Ratio estimate {tokens} tokens, fixture total {} tokens",
        labels.iter().sum::<u64>()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_without_replacement_and_keeps_small_bins() {
        let light = Estimator::new("gpt-5.5").unwrap();
        let mut docs = vec!["word"; 65];
        docs.extend(["", "hi", "12345678", "12345678"]);
        let reference = docs.iter().map(|s| 2 * light.tokens(s)).sum();
        for seed in 0..32 {
            let mut seen = vec![false; docs.len()];
            let answer = estimate(&docs, light, seed, |i, t| {
                assert!(!seen[i]);
                seen[i] = true;
                Ok::<_, Infallible>(2 * light.tokens(t))
            })
            .unwrap();
            assert_eq!(answer, (reference, 7));
            assert_eq!(seen.iter().filter(|&&v| v).count(), 7);
            assert!(seen[65..].iter().all(|&v| v));
        }
    }

    #[test]
    fn empty_text_prefixes_errors_and_overflow() {
        let e = Estimator::new("gpt-5.5").unwrap();
        let none: [&str; 0] = [];
        assert_eq!(estimate(&none, e, 0, |_, _| Err(())), Ok((0, 0)));
        assert_eq!(
            estimate(&[""; 96], e, 1, |_, _| Ok::<_, ()>(1)),
            Ok((96, 3))
        );
        assert_eq!(
            estimate(&["a"], e, 1, |_, _| Err("offline")),
            Err(Error::Exact("offline"))
        );
        assert_eq!(
            estimate(&["x", "y"], e, 2, |_, _| Ok::<_, ()>(u64::MAX)),
            Err(Error::Overflow)
        );
        assert_eq!(
            estimate(&["x"; 3], e, 2, |_, _| Ok::<_, ()>(u64::MAX / 2)),
            Err(Error::Overflow)
        );
    }
}
