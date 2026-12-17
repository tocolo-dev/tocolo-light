//! Supplement the batch meter with one clock interval per call.
//! Counts travel back with timings, in the original corpus order.

use super::Operation;
use std::{
    hint::black_box,
    io::{self, BufRead, Write},
    time::Instant,
};

fn shuffled(n: usize, mut state: u64) -> Vec<usize> {
    assert_ne!(state, 0);
    let mut order: Vec<_> = (0..n).collect();
    for i in (1..n).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let j = ((u128::from(state) * (i + 1) as u128) >> 64) as usize;
        order.swap(i, j);
    }
    order
}

fn sample(texts: &[String], op: &dyn Fn(&str) -> u64, seed: u64) -> Vec<(u64, u64)> {
    let order = shuffled(texts.len(), seed);
    let mut result = vec![(0, 0); texts.len()];
    for i in order {
        let text = black_box(texts[i].as_str());
        let start = Instant::now();
        let count = black_box(op(black_box(text)));
        let elapsed = start.elapsed().as_nanos();
        result[i] = (count, elapsed.try_into().unwrap());
    }
    result
}

pub(super) fn serve(files: impl Iterator<Item = String>, ops: &[Operation]) {
    let mut texts = Vec::new();
    for file in files {
        texts.extend(serde_json::from_slice::<Vec<String>>(&std::fs::read(file).unwrap()).unwrap());
    }
    assert!(!texts.is_empty());
    println!("{}", texts.len());
    io::stdout().flush().unwrap();
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let (name, seed) = line.split_once(' ').unwrap();
        let op: &dyn Fn(&str) -> u64 = if name == "floor" {
            &|_| 0
        } else {
            ops.iter().find(|o| o.0 == name).unwrap().1
        };
        let values = sample(&texts, op, seed.parse().unwrap());
        println!("{}", serde_json::to_string(&values).unwrap());
        io::stdout().flush().unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_is_repeatable_and_complete() {
        for n in [0, 1, 2, 33, 309, 2601, 13_169] {
            let mut a = shuffled(n, u64::MAX);
            assert_eq!(a, shuffled(n, u64::MAX));
            if n > 2 {
                assert_ne!(a, shuffled(n, 7));
            }
            a.sort_unstable();
            assert_eq!(a, (0..n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn preserves_input_order_and_byte_counts() {
        let texts: Vec<_> = ["", "😇", "a", "ab", "水"].map(String::from).into();
        let rows = sample(&texts, &|s| s.len() as u64, 17);
        assert_eq!(
            rows.iter().map(|p| p.0).collect::<Vec<_>>(),
            [0, 4, 1, 2, 3]
        );
    }
}
