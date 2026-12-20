//! A prefilter may discard a usable input. Never admit on an estimate alone.
#![forbid(unsafe_code)]

use light::v3::{
    Estimator,
    experimental::{Compact, Segmented},
    plain::Plain,
};
use std::{
    env, fs,
    hint::black_box,
    io::{self, BufRead, Write},
    path::Path,
    time::Instant,
};
use tocolo::{Counter, Options};

// The Python builder inserts the same worker protocol as compare.rs here.
// WORKER

// Zero means skipped. One means verified but too large. A fit carries
// its exact raw token count plus one, or two in the decision-only task.
#[inline(always)]
fn checked<const DECIDE: bool>(text: &str, exact: &Counter, cap: u64) -> u64 {
    if DECIDE {
        return 1 + u64::from(exact.fits(text, cap).unwrap());
    }
    let actual = exact.text_tokens(text).unwrap();
    if actual <= cap { actual + 1 } else { 1 }
}

#[inline(always)]
fn screen<const DECIDE: bool>(text: &str, n: u64, exact: &Counter, cap: u64) -> u64 {
    if n * 10 > cap * 11 {
        0
    } else {
        checked::<DECIDE>(text, exact, cap)
    }
}

fn main() {
    match env::var("LIGHT_FILTER_CHECK").as_deref() {
        Ok("count") => run::<false>(),
        Ok("fits") => run::<true>(),
        _ => panic!("Unknown budget check"),
    }
}

fn run<const DECIDE: bool>() {
    let mut args = env::args().skip(1);
    let key = args.next().unwrap();
    let (method, model) = key.split_once(':').unwrap();
    let cap: u64 = env::var("LIGHT_FILTER_CAP").unwrap().parse().unwrap();
    let lab = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let assets = Path::new(&env::var_os("TOCOLO_LIGHT_DATA").unwrap()).join("target/assets");
    let start = Instant::now();
    let c = Counter::new(
        model,
        Options {
            cache: Some(&assets),
            exact_text: true,
        },
    )
    .unwrap();
    assert_eq!(c.text_quality().to_string(), "exact");
    if method == "regular" {
        return serve(
            args,
            &[("regular", &|s| checked::<DECIDE>(s, &c, cap))],
            start,
        );
    }
    if method == "bytes4" {
        return serve(
            args,
            &[("bytes4", &|s| {
                screen::<DECIDE>(s, s.len().div_ceil(4) as u64, &c, cap)
            })],
            start,
        );
    }
    let profile = Estimator::new(model).unwrap().profile();
    let name = profile.name();
    macro_rules! runner {
        ($label:literal,$file:expr,$constructor:expr) => {{
            let data = fs::read($file).unwrap();
            let scorer = $constructor(&data).unwrap();
            assert_eq!(scorer.profile(), profile);
            serve(
                args,
                &[($label, &|s| screen::<DECIDE>(s, scorer.tokens(s), &c, cap))],
                start,
            );
        }};
    }
    match method {
        "compact" => runner!(
            "compact",
            lab.join(format!("packs/{name}.tlc")),
            Compact::from_weights
        ),
        "segmented" => runner!(
            "segmented",
            lab.parent().unwrap().join(format!("packs/{name}.tlw")),
            Segmented::from_weights
        ),
        "plain48" => runner!(
            "plain48",
            lab.join(format!("plain/{name}-plain48.tlp")),
            Plain::<16384, 16384, 16384>::new
        ),
        "plain128" => runner!(
            "plain128",
            lab.join(format!("plain/{name}-plain128.tlp")),
            Plain::<65536, 0, 65536>::new
        ),
        _ => panic!("Unknown filter"),
    }
}
