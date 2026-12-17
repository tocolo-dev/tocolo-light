//! The same single-read estimate using several address or word layouts.
#![forbid(unsafe_code)]
mod latency;
mod metered;
mod revised;

use metered::Operation;
use revised::{Estimator, Mode};
use std::{fs, path::Path};
use tocolo::{Counter, Options, SampleOptions};
use tocolo_light::v2::{Estimator as Base, boundary::Boundary};

type Flat<'a, const W: usize> = Boundary<'a, 0, 1, W, 1>;
type Rows<'a, const P: usize, const PACKED: bool> = Boundary<'a, 0, 1, { 1 << 24 }, P, PACKED>;

fn group<const P: usize>(raw: &[u8]) -> Vec<u8> {
    let count = 1 << 24;
    assert_eq!(raw.len(), P * count);
    let mut output = vec![0; raw.len()];
    for (i, row) in output.as_chunks_mut::<P>().0.iter_mut().enumerate() {
        for j in 0..P {
            row[j] = raw[j * count + i];
        }
    }
    output
}

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    let base = Base::new(model).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let file = |k| dir.join(format!("{k}-{family}.bin"));
    let read = |k| fs::read(file(k)).unwrap();
    let fixed = read("machine-corrected");
    let extra = read("machine-delta");
    let candidate = Estimator::calibrated(base.family(), &fixed, &extra);
    let original = read("quick-direct");
    let direct = Flat::<{ 1 << 24 }>::new(base, &original);
    let two = read("suffix-2");
    let three = read("suffix-3");
    let four = read("suffix-4");
    let flat2 = Flat::<{ 1 << 26 }>::new(base, &two);
    let flat3 = Flat::<{ 1 << 27 }>::new(base, &three);
    let flat4 = Flat::<{ 1 << 28 }>::new(base, &four);
    let t2 = group::<4>(&two);
    let t3 = group::<8>(&three);
    let t4 = group::<16>(&four);
    let adj2 = Rows::<4, false>::new(base, &t2);
    let adj3 = Rows::<8, false>::new(base, &t3);
    let adj4 = Rows::<16, false>::new(base, &t4);
    let pack2 = Rows::<4, true>::new(base, &t2);
    let pack3 = Rows::<8, true>::new(base, &t3);
    let pack4 = Rows::<16, true>::new(base, &t4);
    let fast = |s: &str| candidate.tokens(s, Mode::Fast);
    let balanced = |s: &str| candidate.tokens(s, Mode::Balanced);
    let short = |s: &str| flat2.tokens::<2, true, 32>(s, 4096);
    let long = |s: &str| flat3.tokens::<2, true, 32>(s, 4096);
    let wide = |s: &str| flat4.tokens::<2, true, 32>(s, 4096);
    let mixed = |s: &str| if s.len() <= 128 { balanced(s) } else { long(s) };
    let mixed4 = |s: &str| {
        if s.len() <= 128 {
            balanced(s)
        } else {
            pack4.tokens::<2, true, 32>(s, 4096)
        }
    };
    assert!(matches!(kind, "light" | "exact"));
    let reference = (kind == "exact").then(|| {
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
    let ops: &[Operation] = &[
        ("bytes4", &|s| s.len().div_ceil(4) as u64),
        ("chars4", &|s| s.chars().count().div_ceil(4) as u64),
        ("direct4", &|s| direct.tokens::<2, true, 32>(s, 4096)),
        ("suffix2", &short),
        ("suffix3", &long),
        ("suffix4", &wide),
        ("adjacent2", &|s| adj2.tokens::<2, true, 32>(s, 4096)),
        ("adjacent3", &|s| adj3.tokens::<2, true, 32>(s, 4096)),
        ("adjacent4", &|s| adj4.tokens::<2, true, 32>(s, 4096)),
        ("packed2", &|s| pack2.tokens::<2, true, 32>(s, 4096)),
        ("packed3", &|s| pack3.tokens::<2, true, 32>(s, 4096)),
        ("packed4", &|s| pack4.tokens::<2, true, 32>(s, 4096)),
        ("switch3", &mixed),
        ("switch4", &mixed4),
        ("next_fast", &fast),
        ("next_balanced", &balanced),
        ("regular", &|s| {
            reference.as_ref().unwrap().text_tokens(s).unwrap()
        }),
        ("sampled", &|s| {
            reference
                .as_ref()
                .unwrap()
                .estimate_sampled(s, SampleOptions::default())
                .unwrap()
                .tokens
        }),
    ];
    let mut paths = args.peekable();
    if paths.next_if(|s| s == "--latency").is_some() {
        latency::serve(paths, ops);
        return;
    }
    metered::serve(paths, ops, |texts| {
        assert_eq!(candidate.family(), base.family());
        for s in texts {
            let mut stream = candidate.session();
            let count = stream.push(s).unwrap();
            assert_eq!(stream.estimate().tokens, count);
            assert_eq!(candidate.estimate(s, Mode::Balanced).tokens, balanced(s));
            if s.len() <= 2048 {
                assert_eq!(fast(s), count);
            }
            assert_eq!(short(s), adj2.tokens::<2, true, 32>(s, 4096));
            assert_eq!(short(s), pack2.tokens::<2, true, 32>(s, 4096));
            assert_eq!(long(s), adj3.tokens::<2, true, 32>(s, 4096));
            assert_eq!(long(s), pack3.tokens::<2, true, 32>(s, 4096));
            assert_eq!(wide(s), adj4.tokens::<2, true, 32>(s, 4096));
            assert_eq!(wide(s), pack4.tokens::<2, true, 32>(s, 4096));
        }
    });
}
