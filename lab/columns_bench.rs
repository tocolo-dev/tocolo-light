//! Compare consecutive per-family scores with vector-valued scoring.
#![forbid(unsafe_code)]
#[expect(dead_code, reason = "use the generic loop with indexed requests")]
mod metered;
mod revised;

use metered::Method;
use revised::{Estimator, Mode};
use std::{fs, hint::black_box, path::Path};
use tocolo_light::{Family, v2::columns::Columns};

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let families: Vec<_> = spec
        .split(',')
        .map(|s| Family::resolve(s).unwrap())
        .collect();
    let mut texts = Vec::new();
    for file in args {
        texts.extend(serde_json::from_slice::<Vec<String>>(&fs::read(file).unwrap()).unwrap());
    }
    match families.len() {
        1 => run::<1>(families, texts),
        4 => run::<4>(families, texts),
        8 => run::<8>(families, texts),
        16 => run::<16>(families, texts),
        19 => run::<19>(families, texts),
        _ => panic!("unexpected family count"),
    }
}

fn run<const N: usize>(families: Vec<Family>, texts: Vec<String>) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let family: [Family; N] = families.try_into().unwrap();
    let read =
        |k: &str, f: Family| fs::read(dir.join(format!("technical-{k}-{}.bin", f.name()))).unwrap();
    let fixed = family.map(|f| read("corrected", f));
    let extra = family.map(|f| read("delta", f));
    let individual: [Estimator<'_>; N] =
        std::array::from_fn(|j| Estimator::calibrated(family[j], &fixed[j], &extra[j]));
    let raw = fs::read(dir.join(format!("columns/tables-{N}.bin"))).unwrap();
    let all = Columns::new(family, &raw);

    let per_family =
        |s: &str, mode| -> [u64; N] { std::array::from_fn(|j| individual[j].tokens(s, mode)) };
    let verify = |s: &str| {
        let a = per_family(s, Mode::Fast);
        let b = per_family(s, Mode::Balanced);
        assert_eq!(all.tokens::<false, 1>(s), a);
        assert_eq!(all.tokens::<false, 4>(s), a);
        assert_eq!(all.tokens::<true, 1>(s), b);
        assert_eq!(all.tokens::<true, 4>(s), b);
    };
    let count = texts.len();
    let mut order: Vec<usize> = (0..count).collect();
    // Same text/family pairs, requests grouped by family.
    order.sort_by_key(|j| j % N);
    let ids: Vec<_> = (0..count).collect();
    let rotating = ids.clone();
    let score = |j: usize, mode| individual[j % N].tokens(&texts[j], mode);
    // Force the full result to be materialized in memory in both paths.
    // The first column is also checked in the external report.
    let ops: &[Method<'_, usize>] = &[
        ("rotating_fast", &|&j| score(rotating[j], Mode::Fast)),
        ("rotating_balanced", &|&j| {
            score(rotating[j], Mode::Balanced)
        }),
        ("grouped_fast", &|&j| score(order[j], Mode::Fast)),
        ("grouped_balanced", &|&j| score(order[j], Mode::Balanced)),
        ("serial_fast", &|&j| {
            black_box(per_family(&texts[j], Mode::Fast))[0]
        }),
        ("serial_balanced", &|&j| {
            black_box(per_family(&texts[j], Mode::Balanced))[0]
        }),
        ("one_fast", &|&j| {
            black_box(all.tokens::<false, 1>(&texts[j]))[0]
        }),
        ("one_balanced", &|&j| {
            black_box(all.tokens::<true, 1>(&texts[j]))[0]
        }),
        ("four_fast", &|&j| {
            black_box(all.tokens::<false, 4>(&texts[j]))[0]
        }),
        ("four_balanced", &|&j| {
            black_box(all.tokens::<true, 4>(&texts[j]))[0]
        }),
    ];
    metered::serve_inputs(
        &ids,
        |i| i,
        ops,
        |_| {
            for (j, m) in individual.iter().enumerate() {
                assert_eq!(m.family(), family[j]);
                let test = "Hi🦀";
                let mut p = m.session();
                let a = p.push(test).unwrap();
                assert_eq!(p.estimate().tokens, a);
                assert_eq!(m.estimate(test, Mode::Fast).tokens, a);
            }
            for s in &texts {
                verify(s);
            }
            for n in (0usize..=68).chain([
                2047, 2048, 2049, 2050, 2051, 2052, 2053, 4095, 4096, 4097, 4103, 4104, 32767,
                32768, 32769, 131071, 131072, 131073, 300001,
            ]) {
                for pattern in [
                    "\0",
                    ":",
                    "90123",
                    "ñ",
                    "🙂",
                    "𠀀",
                    "a",
                    "z10E4,20_",
                    "aゼ🧠?",
                ] {
                    let mut s = pattern.repeat(n.div_ceil(pattern.len()));
                    s.truncate(s.floor_char_boundary(n));
                    verify(&s);
                    if n > 2048 {
                        let i = s.floor_char_boundary(s.len() / 2);
                        s.insert(i, 'x');
                        verify(&s);
                    }
                }
            }
        },
    );
}
