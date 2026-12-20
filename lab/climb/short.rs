//! Short-string policies in the isolated benchmark, using resident weights.
#![forbid(unsafe_code)]
mod metered;
use light::v3::{
    Estimator,
    experimental::Segmented,
    packed::{Indexed, segments::Segments},
};
use std::{
    env, fs,
    hint::black_box,
    path::{Path, PathBuf},
    time::Instant,
};
use tocolo::{Counter, Options};

// Stop each timer before the counter or its backing storage is dropped.
fn first_count(action: &str, model: &str, data: &Path, dir: &Path) {
    let text = black_box("Summarize the following examples. 日本語でもお願いします。");
    let assets = data.join("assets");
    let start = Instant::now();
    let report = |n: u64| {
        let ns = start.elapsed().as_nanos();
        println!("[{ns},{n}]");
    };
    match action {
        "regular" => {
            let full = Counter::new(
                model,
                Options {
                    cache: Some(&assets),
                    exact_text: true,
                },
            )
            .unwrap();
            report(full.text_tokens(text).unwrap());
            assert_eq!(full.text_quality().to_string(), "exact");
        }
        "segmented" => {
            let p = Estimator::new(model).unwrap().profile();
            let bytes = fs::read(dir.join(format!("packs/{}.tlw", p.name()))).unwrap();
            let c = Segmented::from_weights(&bytes).unwrap();
            assert_eq!(c.profile(), p);
            report(c.tokens(text));
        }
        "sel" => report(Estimator::new(model).unwrap().tokens(text)),
        "five" => {
            let p = Estimator::new(model).unwrap().profile();
            let base =
                fs::read(data.join(format!("lab/boundary/machine-corrected-{}.bin", p.name())))
                    .unwrap();
            let adj = fs::read(dir.join(format!("distilled/front-4-{}.bin", p.name()))).unwrap();
            report(Indexed::new(p, &base, None, &adj).count::<128, false, false, 32>(text));
        }
        _ => panic!("Unknown activation experiment"),
    }
}

fn main() {
    let mut args = env::args().skip(1);
    let model = args.next().unwrap();
    let data = PathBuf::from(env::var_os("TOCOLO_LIGHT_DATA").unwrap()).join("target");
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    if let Some((method, id)) = model.split_once(':') {
        return first_count(method, id, &data, dir);
    }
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
    let learned = fs::read(dir.join(format!("distilled/front-4-{family}.bin"))).unwrap();
    let weights = fs::read(dir.join(format!("packs/{family}.tlw"))).unwrap();
    let actual = Segmented::from_weights(&weights).unwrap();
    assert_eq!(p, actual.profile());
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
        ("segmented", &|s| actual.tokens(s)),
        ("chars4", &|s| s.chars().count().div_ceil(4) as u64),
        ("bytes4", &|s| s.len().div_ceil(4) as u64),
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
