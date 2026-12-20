//! Compare existing APIs with exact short-text routing and signed packed
//! lookups. All counters and tables are reusable and prepared before timing.
#![forbid(unsafe_code)]
mod metered;
use light::v3::{Estimator, Mode, experimental::Specialized, indexed::Indexed, packed, packed_hot};
use std::{env, fs, path::PathBuf};
use tocolo::{Counter, Options, SampleOptions};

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
    let original = Indexed::new(p, &old, Some(&detail), &learned);
    let indexed = packed::Indexed::new(p, &old, Some(&detail), &learned);
    let mut buf = vec![0; Specialized::STORAGE_BYTES];
    let mut storage = vec![0; packed_hot::Specialized::STORAGE_BYTES];
    let prior = Specialized::new(p, &mut buf).unwrap();
    let hot = packed_hot::Specialized::new(p, &mut storage).unwrap();
    assert_eq!(
        Specialized::STORAGE_BYTES,
        packed_hot::Specialized::STORAGE_BYTES
    );
    let exact = |s: &str| full.text_tokens(s).unwrap();
    let five = |s: &str| indexed.count::<128, false, false, 32>(s);
    let six = |s: &str| indexed.count::<128, true, true, 64>(s);
    let long = |s: &str| Mode::Selective.payload(s.len()) < s.len();
    let fixed = |bytes, count| SampleOptions {
        window_bytes: bytes,
        min_strata: count,
        max_strata: count,
        ..SampleOptions::default()
    };
    let small = fixed(64, 4);
    let medium = fixed(128, 8);
    let adaptive = SampleOptions {
        window_bytes: 128,
        min_strata: 4,
        max_strata: 32,
        max_relative_error: 0.05,
        ..SampleOptions::default()
    };
    let sample = |s: &str, options| full.estimate_sampled(s, options).unwrap();
    let ops: &[metered::Operation] = &[
        ("regular", &exact),
        ("sel", &|s| e.tokens(s)),
        ("five", &five),
        ("specialized", &|s| prior.tokens(s)),
        ("packed_hot", &|s| hot.tokens(s)),
        ("six", &|s| original.count::<128, true, true, 64>(s)),
        ("packed_six", &six),
        ("hybrid", &|s| {
            if long(s) {
                prior.tokens(s)
            } else {
                original.count::<128, true, true, 64>(s)
            }
        }),
        ("packed_hybrid", &|s| {
            if long(s) { hot.tokens(s) } else { six(s) }
        }),
        ("short_v3", &|s| {
            if s.len() <= 128 {
                exact(s)
            } else {
                e.tokens(s)
            }
        }),
        ("short_five", &|s| {
            if s.len() <= 128 { exact(s) } else { five(s) }
        }),
        ("short_hot", &|s| {
            if s.len() <= 128 {
                exact(s)
            } else {
                hot.tokens(s)
            }
        }),
        ("first_kib", &|s| {
            if s.len() <= 1024 { exact(s) } else { five(s) }
        }),
        ("sample256", &|s| sample(s, small).tokens),
        ("sample1024", &|s| sample(s, medium).tokens),
        ("adaptive", &|s| sample(s, adaptive).tokens),
        ("flag256", &|s| u64::from(sample(s, small).exact_fallback)),
        ("flag1024", &|s| u64::from(sample(s, medium).exact_fallback)),
        ("flagadaptive", &|s| {
            u64::from(sample(s, adaptive).exact_fallback)
        }),
    ];
    metered::serve(args, ops, |_| {});
}
