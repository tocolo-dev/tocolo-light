//! Compare space handling paths that must return the same price.
#![forbid(unsafe_code)]
mod metered;
use metered::Operation;
use std::{fs, path::Path};
use tocolo::{Counter, Options};
use tocolo_light::v2::{
    Estimator,
    han::{FIELDS, Linear, Rates},
    lexicon::{Lexicon, SIZE},
    policy::Policy,
};

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    assert!(matches!(kind, "light" | "exact"));
    let base = Estimator::new(model).unwrap();
    let family = base.family().name();
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let read = |name| fs::read(folder.join(format!("{name}-{family}.bin"))).unwrap();
    let counter = (kind == "exact").then(|| {
        let cache = folder.ancestors().nth(2).unwrap().join("assets");
        let c = Counter::new(
            model,
            Options {
                cache: Some(&cache),
                exact_text: true,
            },
        )
        .unwrap();
        assert_eq!(c.text_quality().to_string(), "exact");
        c
    });
    let fixed = read("machine-corrected");
    let extra = read("machine-delta");
    let blocks = read("machine-block");
    let bits = read("han/pairs");
    let params = read("han/linear");
    let joint = Linear::new(&params[2 * (FIELDS + 1)..]);
    let policy = Policy::new(base, &fixed, &extra, &blocks, Rates::new(&bits), joint);
    let codes = fs::read(folder.join("lexicon/codes.bin")).unwrap();
    let cost = read("lexicon/cost");
    let tree = read("lexicon/proposal-trie");
    let mut storage = vec![0; SIZE];
    let trie = Lexicon::<true>::new(
        &codes,
        &cost,
        &tree,
        storage.as_mut_slice().try_into().unwrap(),
    );
    let prior = |s: &str| policy.selective(s);
    let tiny = |s: &str| if s.len() == 1 { 1 } else { prior(s) };
    let price = |s: &str| trie.separated(s, tiny);
    let ordinary = |s: &str| price(s).unwrap_or_else(|| prior(s));
    let choose = |s: &str| {
        if s.as_bytes().last().is_some_and(u8::is_ascii) {
            trie.with_ascii(s, tiny)
        } else {
            trie.spaced::<3>(s)
        }
    };
    let ops: &[Operation] = &[
        ("selective", &prior),
        ("separated", &ordinary),
        ("spaces", &|s| {
            trie.spaced::<0>(s).unwrap_or_else(|| ordinary(s))
        }),
        ("variable", &|s| {
            trie.spaced::<1>(s).unwrap_or_else(|| ordinary(s))
        }),
        ("following", &|s| {
            trie.spaced::<2>(s).unwrap_or_else(|| ordinary(s))
        }),
        ("double", &|s| {
            trie.spaced::<3>(s).unwrap_or_else(|| ordinary(s))
        }),
        ("ascii_gaps", &|s| {
            trie.with_ascii(s, tiny).unwrap_or_else(|| ordinary(s))
        }),
        ("choose_end", &|s| choose(s).unwrap_or_else(|| ordinary(s))),
        ("regular", &|s| {
            counter.as_ref().unwrap().text_tokens(s).unwrap()
        }),
        ("accepted", &|s| {
            if trie.spaced::<2>(s).is_some() { 2 } else { 1 }
        }),
        ("chosen", &|s| 1 + u64::from(choose(s).is_some())),
    ];
    metered::serve(args, ops, |texts| {
        for s in texts {
            let expected = price(s);
            for answer in [
                trie.spaced::<0>(s),
                trie.spaced::<1>(s),
                trie.spaced::<2>(s),
                trie.spaced::<3>(s),
                trie.with_ascii(s, tiny),
                choose(s),
            ] {
                if answer.is_some() {
                    assert_eq!(answer, expected);
                }
            }
        }
    });
}
