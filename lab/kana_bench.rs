//! Measure one compact character dictionary across two writing systems.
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
    guard::Guard,
    han::{
        FIELDS, Linear, Rates,
        phrase::{
            Trial,
            packed::{CHARS, Packed},
        },
        scan::{Cached, ENTRIES},
    },
    kana::{CACHE, Phrases, prepare},
    policy::Policy,
};

fn probe(dir: &Path, codes: &[u8], c: &Counter) {
    let mut symbols = vec!['\0'];
    for &pair in codes.as_chunks::<2>().0 {
        symbols.push(char::from_u32(u16::from_le_bytes(pair).into()).unwrap());
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut sample = String::with_capacity(14);
    let mut price = |key: u64| {
        sample.clear();
        sample.push('3');
        for n in (0..4).rev() {
            let rank = ((key >> (n * 15)) & 32767) as usize;
            if rank != 0 {
                sample.push(symbols[rank]);
            }
        }
        sample.push('7');
        let cost = u8::try_from(c.text_tokens(&sample).unwrap()).unwrap();
        out.write_all(&[cost]).unwrap();
    };
    for j in 1..symbols.len() {
        price(j as u64);
    }
    let all = fs::read(dir.join("kana/keys.bin")).unwrap();
    let (words, rest) = all.as_chunks::<8>();
    assert!(rest.is_empty());
    for &word in words {
        let key = u64::from_le_bytes(word);
        assert!((1 << 15..1 << 60).contains(&key));
        price(key);
    }
    out.flush().unwrap();
}

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    let base = Base::new(model).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let read = |k| fs::read(dir.join(format!("{k}-{family}.bin"))).unwrap();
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
    let alphabet = fs::read(dir.join("kana/codes.bin")).unwrap();
    if kind == "probe" {
        return probe(dir, &alphabet, reference.as_ref().unwrap());
    }
    assert!(matches!(kind, "exact" | "light"));
    let bits = read("han/pairs");
    let rates = Rates::new(&bits);
    let words = read("phrases/words");
    let fixed = read("machine-corrected");
    let extra = read("machine-delta");
    let shared = read("machine-block");
    let params = read("han/linear");
    let joint = Linear::new(&params[2 * (FIELDS + 1)..]);
    let mut data = vec![0; ENTRIES];
    let cached = Cached::new(rates, joint, data.as_mut_slice().try_into().unwrap());
    let candidate = Estimator::calibrated(base.family(), &fixed, &extra);
    let policy = Policy::new(base, &fixed, &extra, &shared, rates, joint);
    let trial = Trial::new(
        Guard {
            policy,
            rates,
            joint,
            cached,
        },
        &words,
        &read("phrases/coefficients"),
    );
    let ending = read("phrases/ending");
    let folded = read("phrases/folded");
    let mut characters = vec![0; CHARS];
    let prior = Packed::new(
        &trial,
        &ending,
        &folded,
        characters.as_mut_slice().try_into().unwrap(),
    );
    let mut prices = vec![0; CACHE];
    prepare(
        &alphabet,
        &read("kana/singles"),
        prices.as_mut_slice().try_into().unwrap(),
    );
    let prices = prices.as_slice().try_into().unwrap();
    let small_data = read("kana/small");
    let observed_data = read("kana/observed");
    let expanded_data = read("kana/expanded");
    let small = Phrases::<15>::new(prices, &small_data);
    let observed = Phrases::<17>::new(prices, &observed_data);
    let full = Phrases::<17>::new(prices, &expanded_data);
    let plain = |s: &str| trial.prior().policy.selective(s);
    let back = |s: &str| prior.tokens::<false, 4096>(s);
    let brief = |s: &str| prior.brief::<512>(s);
    let ops: &[Operation] = &[
        ("bytes4", &|s| s.len().div_ceil(4) as u64),
        ("chars4", &|s| s.chars().count().div_ceil(4) as u64),
        ("next_fast", &|s| candidate.tokens(s, Mode::Fast)),
        ("next_balanced", &|s| candidate.tokens(s, Mode::Balanced)),
        ("selective", &plain),
        ("folded", &back),
        ("brief512", &brief),
        ("isolated", &|s| {
            full.estimate::<1, 4096, true, false>(s, plain)
                .unwrap_or_else(|| plain(s))
        }),
        ("pairs", &|s| {
            full.estimate::<2, 4096, true, false>(s, plain)
                .unwrap_or_else(|| plain(s))
        }),
        ("observed", &|s| {
            observed
                .estimate::<4, 4096, true, false>(s, plain)
                .unwrap_or_else(|| plain(s))
        }),
        ("small", &|s| {
            small
                .estimate::<4, 4096, true, false>(s, plain)
                .unwrap_or_else(|| plain(s))
        }),
        ("pure", &|s| {
            full.estimate::<4, 4096, false, false>(s, plain)
                .unwrap_or_else(|| plain(s))
        }),
        ("expanded", &|s| {
            full.estimate::<4, 4096, true, false>(s, plain)
                .unwrap_or_else(|| plain(s))
        }),
        ("compact", &|s| {
            full.estimate::<4, 512, true, false>(s, plain)
                .unwrap_or_else(|| plain(s))
        }),
        ("kana", &|s| {
            full.estimate::<4, 4096, true, true>(s, plain)
                .unwrap_or_else(|| back(s))
        }),
        ("regular", &|s| {
            reference.as_ref().unwrap().text_tokens(s).unwrap()
        }),
    ];
    metered::serve(args, ops, |texts| {
        for s in texts {
            let mut stream = candidate.session();
            assert_eq!(stream.push(s).unwrap(), stream.estimate().tokens);
            assert_eq!(
                candidate.estimate(s, Mode::Balanced).tokens,
                candidate.tokens(s, Mode::Balanced)
            );
            for (name, f) in &ops[7..ops.len() - 1] {
                let result = f(s);
                assert_eq!(result == 0, s.is_empty());
                assert!(result <= s.len() as u64);
                if s.is_ascii() || s.len() > 4096 {
                    assert_eq!(result, if *name == "kana" { back(s) } else { plain(s) });
                }
            }
        }
    });
}
