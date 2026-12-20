//! Materialize each ordered result vector. The four-worker pool exists before timing.
#![forbid(unsafe_code)]
use light::v3::{
    Estimator,
    experimental::{Compact, Segmented},
    plain::Plain,
};
use rayon::prelude::*;
use std::{
    env, fs,
    hint::black_box,
    io::{self, BufRead, Write},
    path::Path,
    time::Instant,
};
use tocolo::{Counter, Options};

fn serve(
    paths: impl Iterator<Item = String>,
    name: &str,
    start: Instant,
    count: impl Fn(&[String]) -> Vec<u64>,
) {
    let setup = start.elapsed().as_nanos();
    let mut texts = Vec::new();
    for file in paths {
        texts.extend(serde_json::from_slice::<Vec<String>>(&fs::read(file).unwrap()).unwrap());
    }
    let width = match env::var("LIGHT_WIDTH").unwrap().parse().unwrap() {
        0 => texts.len(),
        n => n,
    };
    let mut scratch = Vec::new();
    println!("{}", texts.len());
    io::stdout().flush().unwrap();
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let (op, arg) = line.split_once(' ').unwrap();
        let repeat: usize = arg.parse().unwrap();
        match op {
            "setup" => println!("{setup}"),
            "noop" => println!("0"),
            "pressure" => {
                pressure(&mut scratch, repeat);
                println!("0");
            }
            _ => {
                assert_eq!(op, name);
                if repeat == 0 {
                    let out: Vec<_> = texts.chunks(width).flat_map(&count).collect();
                    println!("{}", serde_json::to_string(&out).unwrap());
                } else {
                    let now = Instant::now();
                    for _ in 0..repeat {
                        for batch in texts.chunks(width) {
                            black_box(count(black_box(batch)));
                        }
                    }
                    println!("{}", now.elapsed().as_nanos());
                }
            }
        }
        io::stdout().flush().unwrap();
    }
}

// PRESSURE

fn main() {
    let mut args = env::args().skip(1);
    let key = args.next().unwrap();
    let (name, model) = key.split_once(':').unwrap();
    let lab = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let assets = Path::new(&env::var_os("TOCOLO_LIGHT_DATA").unwrap()).join("target/assets");
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build_global()
        .unwrap();
    assert_eq!(rayon::broadcast(|c| c.index()).len(), 4);
    let start = Instant::now();
    if matches!(name, "regular" | "loop") {
        let c = Counter::new(
            model,
            Options {
                cache: Some(&assets),
                exact_text: true,
            },
        )
        .unwrap();
        assert_eq!(c.text_quality().to_string(), "exact");
        if name == "regular" {
            return serve(args, name, start, |t| c.text_batch(t).unwrap());
        }
        return serve(args, name, start, |t| {
            t.iter().map(|s| c.text_tokens(s).unwrap()).collect()
        });
    }
    let p = Estimator::new(model).unwrap().profile();
    let family = p.name();
    macro_rules! run {
        ($file:expr, $new:expr) => {{
            let data = fs::read($file).unwrap();
            let c = $new(&data).unwrap();
            assert_eq!(p, c.profile());
            let count = |s: &String| c.tokens(s);
            if name.ends_with("_par") {
                serve(args, name, start, |t| {
                    t.par_iter().with_min_len(4).map(count).collect()
                })
            } else {
                serve(args, name, start, |t| t.iter().map(count).collect())
            }
        }};
    }
    match name.strip_suffix("_par").unwrap_or(name) {
        "segmented" => run!(
            lab.parent().unwrap().join(format!("packs/{family}.tlw")),
            Segmented::from_weights
        ),
        "compact" => run!(
            lab.join(format!("packs/{family}.tlc")),
            Compact::from_weights
        ),
        "plain48" => run!(
            lab.join(format!("plain/{family}-plain48.tlp")),
            Plain::<16384, 16384, 16384>::new
        ),
        "plain128" => run!(
            lab.join(format!("plain/{family}-plain128.tlp")),
            Plain::<65536, 0, 65536>::new
        ),
        _ => panic!("Unknown batch method"),
    }
}
