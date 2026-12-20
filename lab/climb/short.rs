//! Short-string policies in the isolated benchmark, using resident weights.
#![forbid(unsafe_code)]
mod metered;
use light::v3::{
    Estimator,
    packed::{Indexed, segments::Segments},
};
use std::{env, fs, path::PathBuf};
use tocolo::{Counter, Options};

fn main() {
    let mut args = env::args().skip(1);
    let model = args.next().unwrap();
    let data = PathBuf::from(env::var_os("TOCOLO_LIGHT_DATA").unwrap()).join("target");
    let assets = data.join("assets");
    let full = Counter::new(
        &model,
        Options {
            cache: Some(&assets),
            exact_text: true,
        },
    )
    .unwrap();
    assert_eq!(full.text_quality().to_string(), "exact");
    let e = Estimator::new(&model).unwrap();
    let p = e.profile();
    let family = p.name();
    let base = fs::read(data.join(format!("lab/boundary/machine-corrected-{family}.bin"))).unwrap();
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_owned();
    let learned = fs::read(dir.join(format!("distilled/front-4-{family}.bin"))).unwrap();
    let dir = dir.join("word_counts");
    let table = fs::read(dir.join(format!("{family}.bin"))).unwrap();
    let a = fs::read(dir.join("shared-16.bin")).unwrap();
    let b = fs::read(dir.join("shared-17.bin")).unwrap();
    let c = fs::read(dir.join("shared-18.bin")).unwrap();
    let scores = Indexed::new(p, &base, None, &learned);
    let book = Segments::new(&scores, &table, &b, e);
    let small = Segments::new(&scores, &table, &a, e);
    let big = Segments::new(&scores, &table, &c, e);
    let ops: &[metered::Operation] = &[
        ("regular", &|s| full.text_tokens(s).unwrap()),
        ("five", &|s| scores.count::<128, false, false, 32>(s)),
        ("sel", &|s| e.tokens(s)),
        ("words", &|s| book.count::<128, 1, false, 20, 0>(s)),
        ("stride", &|s| book.count::<128, 2, false, 20, 0>(s)),
        ("scan", &|s| book.count::<128, 1, true, 20, 0>(s)),
        ("long512", &|s| book.count::<512, 1, false, 20, 0>(s)),
        ("long2048", &|s| book.count::<2048, 1, false, 20, 0>(s)),
        ("long4096", &|s| book.count::<4096, 1, false, 20, 0>(s)),
        ("dict16", &|s| small.count::<128, 1, false, 16, 0>(s)),
        ("dict17", &|s| book.count::<128, 1, false, 17, 0>(s)),
        ("dict18", &|s| big.count::<128, 1, false, 18, 0>(s)),
        ("bare", &|s| book.count::<128, 1, false, 17, 1>(s)),
        ("fullv3", &|s| book.count::<128, 1, false, 17, 2>(s)),
        ("halfv3", &|s| book.count::<128, 2, false, 17, 2>(s)),
        ("bare16", &|s| small.count::<128, 1, false, 16, 1>(s)),
        ("bare18", &|s| big.count::<128, 1, false, 18, 1>(s)),
    ];
    metered::serve(args, ops, |_| {});
}
