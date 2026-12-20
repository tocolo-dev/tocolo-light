//! Compare a new seed at each decision with keeping the original checkpoint.
//! Only the prior raw count is available when previewing a candidate.
#![forbid(unsafe_code)]
use light::v3::experimental::Pair128;
use std::{
    env, fs,
    io::{self, BufRead, Write},
};

fn main() {
    let mut args = env::args_os().skip(1);
    let pack = fs::read(args.next().unwrap()).unwrap();
    let table = Pair128::from_weights(&pack).unwrap();
    let data = fs::read_to_string(args.next().unwrap()).unwrap();
    assert!(args.next().is_none());
    let mut text = data.as_str();
    let mut output = io::BufWriter::new(io::stdout().lock());
    for input in io::stdin().lock().lines() {
        // Each row starts with the prefix size, then pairs of prior
        // counts and byte lengths of new additions. No final count.
        let row = input.unwrap();
        let mut items = row
            .split_ascii_whitespace()
            .map(|s| s.parse::<usize>().unwrap());
        let mut end = items.next().unwrap();
        let mut continuing = None;
        while let Some(prior) = items.next() {
            let next = end + items.next().unwrap();
            let chunk = &text[end..next];
            let mut fresh = table.resume(&text[..end], prior as u64).unwrap();
            let start = fresh.tokens();
            let old = continuing.get_or_insert(fresh).push(chunk).unwrap();
            let total = fresh.push(chunk).unwrap();
            assert_eq!(fresh.total_bytes(), next);
            assert_eq!(start, prior as u64);
            writeln!(output, "{old} {total}").unwrap();
            end = next;
        }
        text = &text[end..];
    }
    assert!(text.is_empty());
}
