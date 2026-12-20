//! Compare real ordered batch APIs with input construction outside the
//! timed loop. Every method materializes a Vec<u64> and returns its sum.
#![forbid(unsafe_code)]
#[allow(dead_code)]
mod metered;
use light::v3::{Estimator, indexed::Indexed};
use rayon::prelude::*;
use std::{env, fs, hint::black_box, path::PathBuf};
use tocolo::{Counter, Options};

fn main() {
    let mut args = env::args().skip(1);
    let spec = args.next().unwrap();
    let (size, model) = spec.split_once(':').unwrap();
    let size = size.parse::<usize>().unwrap();
    let mut rows = Vec::new();
    for file in args {
        rows.extend(serde_json::from_slice::<Vec<String>>(&fs::read(file).unwrap()).unwrap());
    }
    assert!(size > 0 && !rows.is_empty());
    let sets: Vec<_> = rows.chunks(size).collect();
    let light = Estimator::new(model).unwrap();
    let family = light.profile().name();
    let data = PathBuf::from(env::var_os("TOCOLO_LIGHT_DATA").unwrap()).join("target");
    let cache = data.join("assets");
    let base = fs::read(data.join(format!("lab/boundary/machine-corrected-{family}.bin"))).unwrap();
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("distilled");
    let table = fs::read(dir.join(format!("front-4-{family}.bin"))).unwrap();
    let indexed = Indexed::new(light.profile(), &base, None, &table);
    let full = Counter::new(
        model,
        Options {
            cache: Some(&cache),
            exact_text: true,
        },
    )
    .unwrap();
    assert_eq!(full.text_quality().to_string(), "exact");

    let five = |s: &String| indexed.count::<128, false, false, 32>(s);
    let v3 = |s: &String| light.tokens(s);
    let exact = |s: &String| full.text_tokens(s).unwrap();
    let cost = |values: Vec<u64>| black_box(values).into_iter().sum::<u64>();
    let ops: &[metered::Method<[String]>] = &[
        ("regular", &|s| cost(s.iter().map(exact).collect())),
        ("batch", &|s| cost(full.text_batch(s).unwrap())),
        ("five", &|s| cost(s.iter().map(five).collect())),
        ("five_parallel", &|s| {
            cost(s.par_iter().with_min_len(8).map(five).collect())
        }),
        ("sel", &|s| cost(s.iter().map(v3).collect())),
        ("sel_parallel", &|s| {
            cost(s.par_iter().with_min_len(8).map(v3).collect())
        }),
        ("bytes4", &|s| {
            cost(s.iter().map(|t| t.len().div_ceil(4) as u64).collect())
        }),
    ];
    metered::serve_inputs(
        &sets,
        |s| s,
        ops,
        |groups| {
            for texts in groups {
                assert_eq!(
                    full.text_batch(texts).unwrap(),
                    texts.iter().map(exact).collect::<Vec<_>>()
                );
                assert_eq!(
                    texts
                        .par_iter()
                        .with_min_len(8)
                        .map(five)
                        .collect::<Vec<_>>(),
                    texts.iter().map(five).collect::<Vec<_>>()
                );
                assert_eq!(
                    texts.par_iter().with_min_len(8).map(v3).collect::<Vec<_>>(),
                    texts.iter().map(v3).collect::<Vec<_>>()
                );
            }
        },
    );
}
