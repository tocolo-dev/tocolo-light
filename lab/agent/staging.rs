//! Compare the current and previous Rust implementations in fresh processes, one method at a time.
#![forbid(unsafe_code)]
use std::env;
use std::fs;
use std::hint::black_box;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Instant;

// The build inserts batch, pressure, burst and serve from the timing harness.

fn main() {
    let mut args = env::args().skip(1);
    let key = args.next().unwrap();
    let (method, model) = key.split_once(':').unwrap();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let i = light::v3::Profile::resolve(model).unwrap().index();
    let path = root.join(format!("agentlab/families/all4-1-{i}.tlp"));
    let start = Instant::now();
    let data = fs::read(path).unwrap();
    match method {
        "before" => {
            let c = prior::v3::experimental::Pair128::from_weights(&data).unwrap();
            assert_eq!(c.profile().index(), i);
            serve(args, &[("before", &|s| c.tokens(s))], start);
        }
        "after" => {
            let c = light::v3::experimental::Pair128::from_weights(&data).unwrap();
            assert_eq!(c.profile().index(), i);
            serve(args, &[("after", &|s| c.tokens(s))], start);
        }
        "check" => {
            let a = prior::v3::experimental::Pair128::from_weights(&data).unwrap();
            let b = light::v3::experimental::Pair128::from_weights(&data).unwrap();
            let check = |s: &str| {
                let x = a.estimate(s);
                let y = b.estimate(s);
                assert_eq!(x.tokens, y.tokens);
                assert_eq!(x.family.index(), y.family.index());
                assert_eq!(x.family.index(), i);
                assert_eq!(x.method, y.method);
                assert_eq!(x.quality, y.quality);
                assert_eq!(x.mode.name(), y.mode.name());
                assert_eq!(x.total_bytes, y.total_bytes);
                assert_eq!(x.total_bytes, s.len());
                assert_eq!(x.sampled_bytes, y.sampled_bytes);
                assert_eq!(x.tokens, a.tokens(s));
                assert_eq!(x.tokens, b.tokens(s));
                x.tokens
            };
            serve(args, &[("check", &check)], start);
        }
        _ => panic!("Unknown read order"),
    }
}
