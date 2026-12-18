//! External, dependency-free parity and timing consumer for single-family packages.
//! The driver emits the mode list alongside this file for each subset.
#![forbid(unsafe_code)]

use light_text::{Estimator, FAMILY};
use std::hint::black_box;
use std::io::{self, BufRead, Write};
use std::time::Instant;

struct Case {
    counter: Estimator,
    mode: &'static str,
    method: &'static str,
    index: usize,
}

include!("cases.rs");

fn coverage(mode: &str, len: usize) -> usize {
    match mode {
        "direct" => len.min(4096),
        "fast" => len.min(2048),
        "selective" if len <= 4103 => len,
        _ => match len {
            0..=4095 => len,
            4096..=32767 => 4096,
            32768..=131071 => 8192,
            _ => 16384,
        },
    }
}

fn number(chunk: &[u8]) -> usize {
    u32::from_le_bytes(chunk.try_into().unwrap()) as usize
}

fn verify(texts: &[&str], cases: &[Case], expected: &[u8]) {
    assert_eq!(expected.len(), 16 * texts.len());
    for case in cases {
        let col = 4 * case.index;
        for (i, &s) in texts.iter().enumerate() {
            let start = 16 * i + col;
            let goal = number(&expected[start..start + 4]) as u64;
            let count = case.counter.estimate(s);
            assert_eq!(
                count.tokens,
                goal,
                "{FAMILY} {} row {i} n={}",
                case.mode,
                s.len()
            );
            assert_eq!(case.counter.tokens(s), goal);
            assert_eq!(count.family, FAMILY);
            assert_eq!(count.quality, "estimate");
            assert_eq!(count.mode, case.mode);
            assert_eq!(count.method, case.method);
            assert_eq!(count.total_bytes, s.len());
            assert_eq!(count.sampled_bytes, coverage(case.mode, s.len()));
            assert_eq!(count.sampled(), s.len() > count.sampled_bytes);
        }
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let name = args.next().unwrap();
    let (kind, model) = name.split_once(':').unwrap();
    let text = std::fs::read(args.next().unwrap()).unwrap();
    let mut rest = text.as_slice();
    let mut texts = Vec::new();
    while !rest.is_empty() {
        let len = number(&rest[..4]);
        texts.push(std::str::from_utf8(&rest[4..4 + len]).unwrap());
        rest = &rest[4 + len..];
    }
    let cases = choices(Estimator::new(model).unwrap());
    if kind == "check" {
        let answers = std::fs::read(args.next().unwrap()).unwrap();
        verify(&texts, &cases, &answers);
        println!("{}", texts.len() * cases.len());
        return;
    }
    assert_eq!(kind, "time");
    println!("{}", texts.len());
    io::stdout().flush().unwrap();
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let (mode, reps) = line.split_once(' ').unwrap();
        let reps: usize = reps.parse().unwrap();
        if mode == "verify" {
            assert!(Estimator::new("unregistered").is_none());
            println!("true");
        } else {
            let estimator = cases.iter().find(|m| m.mode == mode).unwrap().counter;
            if reps == 0 {
                let counts: Vec<_> = texts.iter().map(|s| estimator.tokens(s)).collect();
                println!("{counts:?}");
            } else {
                let start = Instant::now();
                for _ in 0..reps {
                    for s in &texts {
                        black_box(estimator.tokens(black_box(s)));
                    }
                }
                println!("{}", start.elapsed().as_nanos());
            }
        }
        io::stdout().flush().unwrap();
    }
}
