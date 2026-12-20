//! Individual in-memory calls on a single pass, timed separately.
//! The optional memory traversal is outside each measured interval.
#![forbid(unsafe_code)]
use light::v3::{Estimator, experimental::Segmented};
use std::{env, fs, hint::black_box, path::Path, time::Instant};
use tocolo::{Counter, Options};

type Call<'a> = &'a dyn Fn(&str) -> u64;

#[inline(never)]
fn between_calls(memory: &[u64]) -> u64 {
    black_box(memory)
        .as_chunks::<8>()
        .0
        .iter()
        .fold(0u64, |acc, line| acc.wrapping_add(line[0]))
}

#[inline(never)]
fn once(op: Call<'_>, text: &str) -> (u64, u128) {
    let start = Instant::now();
    let value = black_box(op(black_box(text)));
    (value, start.elapsed().as_nanos())
}

fn main() {
    let mut args = env::args().skip(1);
    let model = args.next().unwrap();
    let data = Path::new(&env::var_os("TOCOLO_LIGHT_DATA").unwrap()).join("target/assets");
    let pack = fs::read(args.next().unwrap()).unwrap();
    let texts: Vec<String> =
        serde_json::from_slice(&fs::read(args.next().unwrap()).unwrap()).unwrap();
    let index: usize = args.next().unwrap().parse().unwrap();
    let mib: usize = args.next().unwrap().parse().unwrap();
    assert!(index < 3 && matches!(mib, 0 | 8) && args.next().is_none());
    let full = Counter::new(
        &model,
        Options {
            cache: Some(&data),
            exact_text: true,
        },
    )
    .unwrap();
    assert_eq!(full.text_quality().to_string(), "exact");
    let light = Segmented::from_weights(&pack).unwrap();
    assert_eq!(light.profile(), Estimator::new(&model).unwrap().profile());
    let ops: [Call; 3] = [
        &|s| full.text_tokens(s).unwrap(),
        &|s| light.tokens(s),
        &|s| s.len().div_ceil(4) as u64,
    ];
    for &f in &ops {
        black_box(once(f, "Warm up the raw counter. 今天好。"));
    }
    let memory: Vec<u64> = (0..(mib << 17) as u64)
        .map(|x| x.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .collect();
    let checksum = between_calls(&memory);
    let n = texts.len();
    let mut values = vec![[(0, 0); 3]; n];
    // The source order is already shuffled. Each input visits each method
    // position once across the three processes. Rotate the first input too.
    for step in 0..n {
        let i = (step + index * (n / 3)) % n;
        let text = texts[i].as_str();
        for j in 0..3 {
            let k = (i + index + j) % 3;
            if !memory.is_empty() {
                assert_eq!(black_box(between_calls(&memory)), checksum);
            }
            values[i][k] = once(ops[k], text);
        }
    }
    println!("{}", serde_json::to_string(&values).unwrap());
}
