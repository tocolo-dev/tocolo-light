//! Compare fixed-position samples and two ways of leaving the phrase scorer.
#![forbid(unsafe_code)]

mod metered;
mod revised;

use metered::Operation;
use revised::{Estimator, Mode};
use std::{fs, path::Path};
use tocolo::{Counter, Options};
use tocolo_light::v2::{
    Estimator as Base,
    fold::{Delta, Scan, grid::transition},
    han::{FIELDS, Linear, Rates},
    lexicon::{Lexicon, SIZE},
    policy::Policy,
};

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    assert!(matches!(kind, "exact" | "light"));
    let base = Base::new(model).unwrap();
    let family = base.family().name();
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let read = |name| fs::read(folder.join(format!("{name}-{family}.bin"))).unwrap();
    let counter = (kind == "exact").then(|| {
        let cache = folder.ancestors().nth(2).unwrap().join("assets");
        let counter = Counter::new(
            model,
            Options {
                cache: Some(&cache),
                exact_text: true,
            },
        )
        .unwrap();
        assert_eq!(counter.text_quality().to_string(), "exact");
        counter
    });
    let fixed = read("machine-corrected");
    let extra = read("machine-delta");
    let blocks = read("machine-block");
    let bits = read("han/pairs");
    let params = read("han/linear");
    let joint = Linear::new(&params[2 * (FIELDS + 1)..]);
    let policy = Policy::new(base, &fixed, &extra, &blocks, Rates::new(&bits), joint);
    let candidate = Estimator::calibrated(base.family(), &fixed, &extra);
    let scan = Scan::new(base, Delta::new(&fixed, &extra));
    let alphabet = fs::read(folder.join("lexicon/codes.bin")).unwrap();
    let cost = read("lexicon/cost");
    let data = read("lexicon/proposal-trie");
    let mut rows = vec![0; SIZE];
    let trie = Lexicon::<true>::new(
        &alphabet,
        &cost,
        &data,
        rows.as_mut_slice().try_into().unwrap(),
    );
    let mut prices = vec![0; SIZE];
    let shortcut = trie.additive(prices.as_mut_slice().try_into().unwrap());
    let prior = |s: &str| policy.selective(s);
    let tiny = |s: &str| if s.len() == 1 { 1 } else { prior(s) };
    let price = |s: &str| {
        shortcut
            .as_ref()
            .and_then(|x| x.estimate(s))
            .or_else(|| trie.separated(s, tiny))
    };
    let separated = |s: &str| price(s).unwrap_or_else(|| prior(s));
    let four = |s: &str| scan.grid::<false, 0>(s);
    let quarter = |s: &str| scan.grid::<false, 4>(s);
    let ops: &[Operation] = &[
        ("bytes4", &|s| s.len().div_ceil(4) as u64),
        ("chars4", &|s| s.chars().count().div_ceil(4) as u64),
        ("next_fast", &|s| candidate.tokens(s, Mode::Fast)),
        ("next_balanced", &|s| candidate.tokens(s, Mode::Balanced)),
        ("selective", &prior),
        ("separated", &separated),
        ("short_selective", &|s| {
            if s.len() <= 512 {
                separated(s)
            } else {
                prior(s)
            }
        }),
        ("grid_fast", &|s| scan.grid::<true, 0>(s)),
        ("grid_four", &four),
        ("grid_full", &|s| scan.grid::<false, 1>(s)),
        ("grid_half", &|s| scan.grid::<false, 2>(s)),
        ("grid_quarter", &quarter),
        ("fade512", &|s| {
            transition::<512, false>(s, price, four, cost[0])
        }),
        ("prefix512", &|s| {
            transition::<512, true>(s, price, four, cost[0])
        }),
        ("fade4096", &|s| {
            transition::<4096, false>(s, price, four, cost[0])
        }),
        ("prefix4096", &|s| {
            transition::<4096, true>(s, price, four, cost[0])
        }),
        ("fade_quarter", &|s| {
            transition::<4096, false>(s, price, quarter, cost[0])
        }),
        ("regular", &|s| {
            counter.as_ref().unwrap().text_tokens(s).unwrap()
        }),
    ];
    metered::serve(args, ops, |texts| {
        for s in texts {
            let mut stream = candidate.session();
            assert_eq!(stream.push(s).unwrap(), stream.estimate().tokens);
            let detailed = candidate.estimate(s, Mode::Balanced).tokens;
            if s.len() <= 4103 {
                assert_eq!(scan.grid::<false, 1>(s), detailed);
            }
            if s.len() <= 2055 {
                assert_eq!(scan.grid::<true, 0>(s), four(s));
            }
            assert_eq!(price(s), trie.separated(s, tiny));
            for (_, op) in &ops[7..ops.len() - 1] {
                let count = op(s);
                assert_eq!(count == 0, s.is_empty());
                assert!(count <= s.len() as u64);
            }
        }
    });
}
