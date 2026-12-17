//! Shared in-memory batch loop and supervisor protocol.
use std::hint::black_box;
use std::io::{self, BufRead, Write};
use std::time::Instant;

pub type Method<'a, T> = (&'static str, &'a dyn Fn(&T) -> u64);
pub type Operation<'a> = Method<'a, str>;

fn batch<T, U: ?Sized>(
    texts: &[T],
    as_input: fn(&T) -> &U,
    op: &dyn Fn(&U) -> u64,
    reps: usize,
) -> u128 {
    let start = Instant::now();
    for _ in 0..reps {
        for text in texts {
            black_box(op(black_box(as_input(text))));
        }
    }
    start.elapsed().as_nanos()
}

pub fn serve(files: impl Iterator<Item = String>, ops: &[Operation], verify: impl Fn(&[String])) {
    let mut texts = Vec::new();
    for file in files {
        texts.extend(serde_json::from_slice::<Vec<String>>(&std::fs::read(file).unwrap()).unwrap());
    }
    serve_inputs(&texts, String::as_str, ops, verify);
}

/// Parsing and preparation happen outside the timed loop. Keep these items
/// borrowed so a prepared batch, a string and a media part use the same meter.
pub fn serve_inputs<T, U: ?Sized>(
    texts: &[T],
    as_input: fn(&T) -> &U,
    ops: &[Method<U>],
    verify: impl Fn(&[T]),
) {
    assert!(!texts.is_empty());
    println!("{}", texts.len());
    io::stdout().flush().unwrap();
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let (name, n) = line.split_once(' ').unwrap();
        let reps = n.parse().unwrap();
        if name == "verify" {
            verify(texts);
            println!("true");
        } else {
            let op = ops.iter().find(|op| op.0 == name).unwrap().1;
            if reps == 0 {
                let counts = texts.iter().map(|s| op(as_input(s))).collect::<Vec<u64>>();
                println!("{}", serde_json::to_string(&counts).unwrap());
            } else {
                println!("{}", batch(texts, as_input, op, reps));
            }
        }
        io::stdout().flush().unwrap();
    }
}
