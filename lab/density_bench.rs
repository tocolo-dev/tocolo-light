//! Compare equal sampling budgets. Check scalar and vector implementations
//! on the same full UTF-8 input before starting the measurement loop.
#![forbid(unsafe_code)]
mod density_simd;
mod metered;
mod revised;

use density_simd::{Fast, count, high};
use fearless_simd::Level;
use metered::Operation;
use revised::{Estimator, Mode};
use std::{fs, path::Path};
use tocolo::{Counter, Options};
use tocolo_light::v2::{
    Estimator as Base,
    boundary::{
        Boundary,
        density::{Prices, Scalar},
    },
};

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    let base = Base::new(model).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let read = |k| fs::read(dir.join(format!("{k}-{family}.bin"))).unwrap();
    let fixed = read("machine-corrected");
    let extra = read("machine-delta");
    let table = read("quick-direct");
    let candidate = Estimator::calibrated(base.family(), &fixed, &extra);
    let direct = Boundary::<0, 1, { 1 << 24 }, 1>::new(base, &table);
    let fast = Fast::new(base, &fixed);
    let prices = Prices::new(&read("density/rates"));
    let paired = Prices::new(&read("density/paired"));
    let raw: [u8; 16] = read("density/high").try_into().unwrap();
    let top = Prices {
        high: raw.map(|b| b as i8),
        low: [0; 16],
        repeat: raw.map(|b| b as i8),
    };
    let cpu = Level::new();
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
        ("next_fast", &|s| candidate.tokens(s, Mode::Fast)),
        ("next_balanced", &|s| candidate.tokens(s, Mode::Balanced)),
        ("narrow512", &|s| fast.tokens::<2, true, 16>(s, 512)),
        ("narrow1024", &|s| fast.tokens::<2, true, 16>(s, 1024)),
        ("narrow2048", &|s| fast.tokens::<2, true, 16>(s, 2048)),
        ("coarse", &|s| {
            count::<512, 2048, true>(cpu, &fast, &prices, s)
        }),
        ("scalar512", &|s| {
            fast.adjust::<512, 2048, false, _>(s, Scalar::new(&prices))
        }),
        ("vector512", &|s| {
            count::<512, 2048, false>(cpu, &fast, &prices, s)
        }),
        ("vector512x8", &|s| {
            count::<512, 4096, false>(cpu, &fast, &prices, s)
        }),
        ("vector1024", &|s| {
            count::<1024, 4096, false>(cpu, &fast, &prices, s)
        }),
        ("vector2048", &|s| {
            count::<2048, 4096, false>(cpu, &fast, &prices, s)
        }),
        ("paired512", &|s| {
            count::<512, 2048, false>(cpu, &fast, &paired, s)
        }),
        ("paired512x8", &|s| {
            count::<512, 4096, false>(cpu, &fast, &paired, s)
        }),
        ("paired1024", &|s| {
            count::<1024, 4096, false>(cpu, &fast, &paired, s)
        }),
        ("high512", &|s| high::<512>(cpu, &fast, &top, s)),
        ("high1024", &|s| high::<1024>(cpu, &fast, &top, s)),
        ("regular", &|s| {
            reference.as_ref().unwrap().text_tokens(s).unwrap()
        }),
    ];
    metered::serve(args, ops, |texts| {
        for s in texts {
            macro_rules! check {
                ($cap:literal, $limit:literal, $only:literal, $p:ident) => {{
                    let scalar = fast.adjust::<$cap, $limit, $only, _>(s, Scalar::new(&$p));
                    assert_eq!(scalar, count::<$cap, $limit, $only>(cpu, &fast, &$p, s));
                    assert_eq!(scalar == 0, s.is_empty());
                    assert!(scalar <= s.len() as u64);
                    if s.len() <= $cap + 4 {
                        assert_eq!(scalar, fast.tokens::<2, true, 16>(s, $cap));
                    }
                }};
            }
            check!(512, 2048, true, prices);
            check!(512, 2048, false, prices);
            check!(512, 4096, false, prices);
            check!(1024, 4096, false, prices);
            check!(2048, 4096, false, prices);
            check!(512, 2048, false, paired);
            check!(512, 4096, false, paired);
            check!(1024, 4096, false, paired);
            assert_eq!(
                high::<512>(cpu, &fast, &top, s),
                fast.adjust::<512, 4096, false, _>(s, Scalar::new(&top))
            );
            assert_eq!(
                high::<1024>(cpu, &fast, &top, s),
                fast.adjust::<1024, 4096, false, _>(s, Scalar::new(&top))
            );
            let reference = candidate.estimate(s, Mode::Balanced);
            assert_eq!(reference.tokens, candidate.tokens(s, Mode::Balanced));
            let mut stream = candidate.session();
            let first = stream.push(s).unwrap();
            assert_eq!(first, stream.estimate().tokens);
        }
    });
}
