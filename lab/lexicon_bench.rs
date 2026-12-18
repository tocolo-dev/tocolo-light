//! Compare sparse endings, longer phrase coverage and mixed-script scoring.
#![forbid(unsafe_code)]

mod metered;
mod revised;

use metered::Operation;
use revised::{Estimator, Mode};
use std::{
    fs,
    io::{self, Write},
    path::Path,
};
use tocolo::{Counter, Options};
use tocolo_light::v2::{
    Estimator as Base,
    han::{FIELDS, Linear, Rates},
    kana::{CACHE, Phrases, prepare},
    lexicon::{Lexicon, SIZE},
    policy::Policy,
};

fn probe(dir: &Path, family: &str, counter: &Counter) {
    let raw = fs::read(dir.join("codes.bin")).unwrap();
    let symbols = String::from_utf16(
        &raw.as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let mut output = io::BufWriter::new(io::stdout().lock());
    let mut text = String::with_capacity(32);
    let mut price = |s: &str| {
        let value = u8::try_from(counter.text_tokens(s).unwrap()).unwrap();
        output.write_all(&[value]).unwrap();
    };
    for guarded in [true, false] {
        for c in symbols.chars() {
            text.clear();
            if guarded {
                text.push('3');
            }
            text.push(c);
            if guarded {
                text.push('7');
            }
            price(&text);
        }
    }
    for name in [
        String::from("calibration.bin"),
        format!("hints-{family}.bin"),
    ] {
        let words = fs::read_to_string(dir.join(name)).unwrap();
        for term in words.split_terminator('\0') {
            assert!((2..=10).contains(&term.chars().count()));
            text.clear();
            text.push('3');
            text.push_str(term);
            text.push('7');
            price(&text);
        }
    }
    output.flush().unwrap();
}

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    let base = Base::new(model).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let read = |name| fs::read(dir.join(format!("{name}-{family}.bin"))).unwrap();
    let reference = matches!(kind, "probe" | "exact").then(|| {
        let cache = dir.ancestors().nth(2).unwrap().join("assets");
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
    if kind == "probe" {
        return probe(&dir.join("lexicon"), family, reference.as_ref().unwrap());
    }
    assert!(matches!(kind, "light" | "exact"));
    let fixed = read("machine-corrected");
    let extra = read("machine-delta");
    let candidate = Estimator::calibrated(base.family(), &fixed, &extra);
    let shared = read("machine-block");
    let bits = read("han/pairs");
    let params = read("han/linear");
    let joint = Linear::new(&params[2 * (FIELDS + 1)..]);
    let policy = Policy::new(base, &fixed, &extra, &shared, Rates::new(&bits), joint);
    let prior = |s: &str| policy.selective(s);
    let tiny = |s: &str| if s.len() == 1 { 1 } else { prior(s) };
    let mut singles = vec![0; CACHE];
    prepare(
        &fs::read(dir.join("kana/codes.bin")).unwrap(),
        &read("kana/singles"),
        singles.as_mut_slice().try_into().unwrap(),
    );
    let sparse = read("kana/expanded");
    let control = Phrases::<17>::new(singles.as_slice().try_into().unwrap(), &sparse);
    let alphabet = fs::read(dir.join("lexicon/codes.bin")).unwrap();
    let cost = read("lexicon/cost");
    let first = read("lexicon/trained");
    let second = read("lexicon/extended");
    let mut rows1 = vec![0; SIZE];
    let mut rows2 = vec![0; SIZE];
    let raw_training = read("lexicon/training-trie");
    let raw_proposals = read("lexicon/proposal-trie");
    let mut rows3 = vec![0; SIZE];
    let mut rows4 = vec![0; SIZE];
    let local = Lexicon::<true>::new(
        &alphabet,
        &cost,
        &raw_training,
        rows3.as_mut_slice().try_into().unwrap(),
    );
    let trie = Lexicon::<true>::new(
        &alphabet,
        &cost,
        &raw_proposals,
        rows4.as_mut_slice().try_into().unwrap(),
    );
    let trained = Lexicon::<false>::new(
        &alphabet,
        &cost,
        &first,
        rows1.as_mut_slice().try_into().unwrap(),
    );
    let full = Lexicon::<false>::new(
        &alphabet,
        &cost,
        &second,
        rows2.as_mut_slice().try_into().unwrap(),
    );

    let mut prices = vec![0; SIZE];
    let additive = trie.additive(prices.as_mut_slice().try_into().unwrap());
    let separated = |s: &str| trie.separated(s, tiny).unwrap_or_else(|| prior(s));
    let shortcut = |s: &str| {
        additive
            .as_ref()
            .and_then(|table| table.estimate(s))
            .unwrap_or_else(|| separated(s))
    };
    let fast = |s: &str| candidate.tokens(s, Mode::Fast);
    let short_fast = |s: &str| {
        if s.len() > 512 {
            return fast(s);
        }
        additive
            .as_ref()
            .and_then(|table| table.estimate(s))
            .or_else(|| trie.separated(s, fast))
            .unwrap_or_else(|| fast(s))
    };
    let short_selective = |s: &str| {
        if s.len() > 512 { prior(s) } else { shortcut(s) }
    };

    macro_rules! estimate {
        ($data:ident,$n:literal,$test:literal,$initial:literal,$cap:literal) => {
            &|s| {
                $data
                    .estimate::<$n, $test, $initial, $cap>(s, prior)
                    .unwrap_or_else(|| prior(s))
            }
        };
    }
    let ops: &[Operation] = &[
        ("bytes4", &|s| s.len().div_ceil(4) as u64),
        ("chars4", &|s| s.chars().count().div_ceil(4) as u64),
        ("next_fast", &|s| candidate.tokens(s, Mode::Fast)),
        ("next_balanced", &|s| candidate.tokens(s, Mode::Balanced)),
        ("selective", &prior),
        ("expanded", &|s| {
            control
                .estimate::<4, 4096, true, false>(s, prior)
                .unwrap_or_else(|| prior(s))
        }),
        ("trained4", estimate!(trained, 4, true, true, 4096)),
        ("trained10", estimate!(trained, 10, true, true, 4096)),
        ("index2", estimate!(full, 2, true, true, 4096)),
        ("index4", estimate!(full, 4, true, true, 4096)),
        ("unanchored", estimate!(full, 10, true, false, 4096)),
        ("linear10", estimate!(full, 10, false, true, 4096)),
        ("index10", estimate!(full, 10, true, true, 4096)),
        ("triples10", &|s| {
            full.specialized(s, prior).unwrap_or_else(|| prior(s))
        }),
        ("brief10", estimate!(full, 10, true, true, 512)),
        ("joined10", &|s| {
            full.mixed::<false, false>(s, prior)
                .unwrap_or_else(|| prior(s))
        }),
        ("mixed10", &|s| {
            full.mixed::<true, false>(s, prior)
                .unwrap_or_else(|| prior(s))
        }),
        ("rapid10", &|s| {
            full.mixed::<true, true>(s, tiny)
                .unwrap_or_else(|| prior(s))
        }),
        ("local10", &|s| {
            trained
                .mixed::<true, true>(s, tiny)
                .unwrap_or_else(|| prior(s))
        }),
        ("walk", &|s| {
            trie.mixed::<true, true>(s, tiny)
                .unwrap_or_else(|| prior(s))
        }),
        ("walk_local", &|s| {
            local
                .mixed::<true, true>(s, tiny)
                .unwrap_or_else(|| prior(s))
        }),
        ("separated", &separated),
        ("shortcut", &shortcut),
        ("short_selective", &short_selective),
        ("short_fast", &short_fast),
        ("regular", &|s| {
            reference.as_ref().unwrap().text_tokens(s).unwrap()
        }),
    ];
    metered::serve(args, ops, |texts| {
        for s in texts {
            assert_eq!(shortcut(s), separated(s));
            if s.len() > 512 {
                assert_eq!(short_selective(s), prior(s));
                assert_eq!(short_fast(s), fast(s));
            } else {
                assert_eq!(short_selective(s), separated(s));
                assert_eq!(
                    short_fast(s),
                    trie.separated(s, fast).unwrap_or_else(|| fast(s))
                );
            }
            let mut stream = candidate.session();
            assert_eq!(stream.push(s).unwrap(), stream.estimate().tokens);
            assert_eq!(
                candidate.estimate(s, Mode::Balanced).tokens,
                candidate.tokens(s, Mode::Balanced)
            );
            let expected = full.estimate::<10, false, true, 4096>(s, prior);
            assert_eq!(full.estimate::<10, true, true, 4096>(s, prior), expected);
            assert_eq!(full.specialized(s, prior), expected);
            assert_eq!(
                full.mixed::<true, false>(s, prior),
                full.mixed::<true, true>(s, tiny)
            );
            assert_eq!(
                trained.mixed::<true, false>(s, prior),
                trained.mixed::<true, true>(s, tiny)
            );
            assert_eq!(
                expected.filter(|_| s.len() <= 512),
                full.estimate::<10, true, true, 512>(s, prior)
            );
            assert_eq!(
                trie.mixed::<true, true>(s, tiny),
                full.mixed::<true, false>(s, prior)
            );
            assert_eq!(
                local.mixed::<true, true>(s, tiny),
                trained.mixed::<true, false>(s, prior)
            );
            for (name, f) in &ops[6..ops.len() - 1] {
                let value = f(s);
                assert_eq!(value == 0, s.is_empty());
                assert!(value <= s.len() as u64);
                if s.is_ascii() || s.len() > 4096 {
                    assert_eq!(
                        value,
                        if *name == "short_fast" {
                            fast(s)
                        } else {
                            prior(s)
                        }
                    );
                }
            }
        }
    });
}
