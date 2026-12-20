//! A preselected two-tier policy with one change to the five-byte estimator.
//! On <=128 bytes, use the tagged correction in both alignments.
#![forbid(unsafe_code)]
#[path = "../metered.rs"]
mod metered;
use light::v3::{Estimator, experimental::Specialized, packed::Indexed};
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
    let read =
        |name: &str| fs::read(data.join(format!("lab/boundary/{name}-{family}.bin"))).unwrap();
    let old = read("machine-corrected");
    let detail = read("machine-delta");
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("distilled");
    let learned = fs::read(dir.join(format!("front-4-{family}.bin"))).unwrap();
    let scores = Indexed::new(p, &old, Some(&detail), &learned);
    let mut storage = vec![0; Specialized::STORAGE_BYTES];
    let hot = Specialized::new(p, &mut storage).unwrap();
    let ops: &[metered::Operation] = &[
        ("regular", &|s| full.text_tokens(s).unwrap()),
        ("chars4", &|s| s.chars().count().div_ceil(4) as u64),
        ("bytes4", &|s| s.len().div_ceil(4) as u64),
        ("sel", &|s| e.tokens(s)),
        ("specialized", &|s| hot.tokens(s)),
        ("five", &|s| scores.count::<128, false, false, 32>(s)),
        ("six", &|s| scores.count::<128, true, true, 64>(s)),
        ("tier", &|s| scores.count::<128, true, false, 32>(s)),
    ];
    metered::serve(args, ops, |_| {});
}
