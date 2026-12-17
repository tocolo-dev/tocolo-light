//! Evaluate an explicit pair of private tables on JSON texts, without a tokenizer.
#![forbid(unsafe_code)]
mod preview;

use preview::{Estimator, Mode};
use std::{fs, io};
use tocolo_light::v2::{Estimator as Base, Mode as Old};

fn main() {
    let mut args = std::env::args().skip(1);
    let fixed = fs::read(args.next().unwrap()).unwrap();
    let extra = fs::read(args.next().unwrap()).unwrap();
    let model = args.next().unwrap();
    let base = Base::new(&model).unwrap();
    // A group of routes may share one batch only when routing agrees.
    for name in args {
        assert_eq!(Base::new(&name).unwrap().family(), base.family());
    }
    let scorer = Estimator::calibrated(base.family(), &fixed, &extra);
    let texts: Vec<String> = serde_json::from_reader(io::stdin().lock()).unwrap();
    let results: Vec<_> = texts
        .iter()
        .map(|s| {
            let fast = scorer.estimate(s, Mode::Fast);
            let balanced = scorer.estimate(s, Mode::Balanced);
            assert_eq!(fast.tokens, scorer.tokens(s, Mode::Fast));
            assert_eq!(balanced.tokens, scorer.tokens(s, Mode::Balanced));
            let mut stream = scorer.session();
            let (first, last) = s.split_at(s.floor_char_boundary(s.len() / 2));
            stream.push(first).unwrap();
            let full = stream.push(last).unwrap();
            assert_eq!(stream.estimate().tokens, full);
            if !fast.sampled() {
                assert_eq!(fast.tokens, full)
            }
            [
                s.len().div_ceil(4) as u64,
                s.chars().count().div_ceil(4) as u64,
                base.with_mode(Old::Fast).tokens(s),
                base.tokens(s),
                fast.tokens,
                balanced.tokens,
                full,
            ]
        })
        .collect();
    serde_json::to_writer(io::stdout().lock(), &(scorer.family().name(), results)).unwrap();
}
