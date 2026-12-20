//! In-memory, warm counters with the same batch protocol for every method.
//! A separate process measures startup. In particular, specializations and
//! the much larger historical calibration tables are prepared before timing.
#![forbid(unsafe_code)]
mod metered;
#[allow(dead_code)]
mod revised;
use legacy::v2::{
    Estimator as Prior,
    boundary::Boundary,
    han::{FIELDS, Linear, Rates},
    policy::Policy,
};
use light::v3::{Estimator, Mode, experimental::Specialized, indexed::Indexed};
use std::{env, fs, hint::black_box, path::PathBuf, time::Instant};
use tocolo::{Counter, Options, SampleOptions};

fn main() {
    let mut args = env::args().skip(1);
    let spec = args.next().unwrap();
    let (action, model) = spec.split_once(':').unwrap_or(("count", &spec));
    let data = PathBuf::from(env::var_os("TOCOLO_LIGHT_DATA").unwrap()).join("target");
    let assets = data.join("assets");
    let tables = data.join("lab/boundary");
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("distilled");
    let new_counter = || {
        Counter::new(
            model,
            Options {
                cache: Some(&assets),
                exact_text: true,
            },
        )
        .unwrap()
    };
    if action != "count" {
        let text = black_box("Summarize the following examples. 日本語でもお願いします。");
        let start = Instant::now();
        let result = match action {
            "regular" => new_counter().text_tokens(text).unwrap(),
            "sel" => Estimator::new(model).unwrap().tokens(text),
            "specialized" => {
                let mut bytes = vec![0; Specialized::STORAGE_BYTES];
                let p = Estimator::new(model).unwrap().profile();
                let q = Specialized::new(p, &mut bytes).unwrap();
                let n = black_box(q).tokens(text);
                black_box(&bytes);
                n
            }
            "five" => {
                let p = Estimator::new(model).unwrap().profile();
                let family = p.name();
                let raw = fs::read(tables.join(format!("machine-corrected-{family}.bin"))).unwrap();
                let bits = fs::read(directory.join(format!("front-4-{family}.bin"))).unwrap();
                Indexed::new(p, &raw, None, &bits).count::<128, false, false, 32>(text)
            }
            _ => panic!("Unknown startup method"),
        };
        let ns = start.elapsed().as_nanos();
        println!("[{ns},{result}]");
        return;
    }
    let e = Estimator::new(model).unwrap();
    let family = e.profile().name();
    let old = Prior::new(model).unwrap();
    let read = |label: &str| fs::read(tables.join(format!("{label}-{family}.bin"))).unwrap();
    let fixed = read("machine-corrected");
    let residual = read("machine-delta");
    let shared = read("machine-block");
    let direct = read("quick-direct");
    let bits = read("han/pairs");
    let reg = read("han/linear");
    let policy = Policy::new(
        old,
        &fixed,
        &residual,
        &shared,
        Rates::new(&bits),
        Linear::new(&reg[2 * (FIELDS + 1)..]),
    );
    let quick = Boundary::<0, 1, { 1 << 24 }, 1>::new(old, &direct);
    let coef = fs::read(directory.join(format!("front-4-{family}.bin"))).unwrap();
    let indexed = Indexed::new(e.profile(), &fixed, Some(&residual), &coef);
    let candidate = revised::Estimator::calibrated(old.family(), &fixed, &residual);
    let mut memory = vec![0; Specialized::STORAGE_BYTES];
    let hot = Specialized::new(e.profile(), &mut memory).unwrap();
    let full = new_counter();
    assert_eq!(full.text_quality().to_string(), "exact");
    let long = |s: &str| Mode::Selective.payload(s.len()) < s.len();
    let ops: &[metered::Operation] = &[
        ("floor", &|s| s.len() as u64),
        ("bytes4", &|s| s.len().div_ceil(4) as u64),
        ("chars4", &|s| s.chars().count().div_ceil(4) as u64),
        ("regular", &|s| full.text_tokens(s).unwrap()),
        ("sampled", &|s| {
            full.estimate_sampled(s, SampleOptions::default())
                .unwrap()
                .tokens
        }),
        ("fallback", &|s| {
            u64::from(
                full.estimate_sampled(s, SampleOptions::default())
                    .unwrap()
                    .exact_fallback,
            )
        }),
        ("recount", &|s| full.recount(s).unwrap().tokens),
        ("direct4", &|s| quick.tokens::<2, true, 32>(s, 4096)),
        ("selective", &|s| policy.selective(s)),
        ("next_fast", &|s| candidate.tokens(s, revised::Mode::Fast)),
        ("next_balanced", &|s| {
            candidate.tokens(s, revised::Mode::Balanced)
        }),
        ("tiny", &|s| e.with_mode(Mode::Tiny).tokens(s)),
        ("fast", &|s| e.with_mode(Mode::Fast).tokens(s)),
        ("sel", &|s| e.tokens(s)),
        ("balanced", &|s| e.with_mode(Mode::Balanced).tokens(s)),
        ("full", &|s| e.with_mode(Mode::Full).tokens(s)),
        ("universal", &|s| Estimator::universal().tokens(s)),
        ("dual", &|s| e.prepare(s).averaged_tokens()),
        ("edit", &|s| e.editable(s).tokens()),
        ("specialized", &|s| hot.tokens(s)),
        ("five", &|s| indexed.count::<128, false, false, 32>(s)),
        ("single", &|s| indexed.count::<0, false, false, 32>(s)),
        ("five64", &|s| indexed.count::<64, false, false, 64>(s)),
        ("fivewide", &|s| indexed.count::<128, false, false, 64>(s)),
        ("six", &|s| indexed.count::<128, true, true, 64>(s)),
        ("hybrid", &|s| {
            if long(s) {
                hot.tokens(s)
            } else {
                indexed.count::<128, true, true, 64>(s)
            }
        }),
        ("precise", &|s| {
            if long(s) {
                e.with_mode(Mode::Balanced).tokens(s)
            } else {
                indexed.count::<128, true, true, 64>(s)
            }
        }),
        ("sprint", &|s| {
            if long(s) {
                hot.tokens(s)
            } else {
                indexed.count::<128, false, false, 64>(s)
            }
        }),
        ("brief", &|s| {
            if s.len() <= 128 {
                e.prepare(s).averaged_tokens()
            } else {
                e.tokens(s)
            }
        }),
    ];
    metered::serve(args, ops, |_| {});
}
