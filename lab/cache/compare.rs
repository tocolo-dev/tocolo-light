//! One counter per fresh process for timing. The all-method path is for verification.
#![forbid(unsafe_code)]
use light::v3::{
    Estimator,
    experimental::{Compact, Segmented},
};
use std::{
    env, fs,
    hint::black_box,
    io::{self, BufRead, Write},
    path::Path,
    time::Instant,
};
use tocolo::{Counter, Options, SampleOptions};

type Op<'a> = (&'static str, &'a dyn Fn(&str) -> u64);

#[inline(never)]
fn batch(texts: &[String], count: &dyn Fn(&str) -> u64, reps: usize) -> u128 {
    let start = Instant::now();
    for _ in 0..reps {
        for s in texts {
            black_box(count(black_box(s)));
        }
    }
    start.elapsed().as_nanos()
}

fn pressure(buf: &mut Vec<u8>, mib: usize) {
    if mib == 0 {
        return;
    }
    assert!(mib <= 128);
    buf.resize(mib << 20, 197);
    black_box(
        black_box(&buf)
            .iter()
            .step_by(128)
            .map(|&x| u64::from(x))
            .sum::<u64>(),
    );
}

fn burst(
    texts: &[String],
    count: &dyn Fn(&str) -> u64,
    scratch: &mut Vec<u8>,
    width: usize,
    mib: usize,
) -> Vec<u128> {
    assert!(width > 0);
    let mut observed = Vec::with_capacity(texts.len().div_ceil(width));
    for chunk in texts.chunks(width) {
        pressure(scratch, mib);
        observed.push(batch(chunk, count, 1));
    }
    observed
}

fn serve(args: impl Iterator<Item = String>, ops: &[Op<'_>], start: Instant) {
    let setup = start.elapsed().as_nanos();
    let mut texts = Vec::new();
    for path in args {
        texts.extend(serde_json::from_slice::<Vec<String>>(&fs::read(path).unwrap()).unwrap());
    }
    assert!(!texts.is_empty());
    let mut scratch = Vec::new();
    println!("{}", texts.len());
    io::stdout().flush().unwrap();
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let (request, repeat) = line.split_once(' ').unwrap();
        let n: usize = repeat.parse().unwrap();
        match request {
            "setup" => println!("{setup}"),
            "noop" => println!("0"),
            "pressure" => {
                pressure(&mut scratch, n);
                println!("0");
            }
            "burst" => {
                assert_eq!(ops.len(), 1);
                let data = burst(&texts, ops[0].1, &mut scratch, n >> 8, n & 255);
                println!("{}", serde_json::to_string(&data).unwrap());
            }
            name => {
                let count = ops.iter().find(|op| op.0 == name).unwrap().1;
                if n == 0 {
                    let data = texts.iter().map(|s| count(s)).collect::<Vec<_>>();
                    println!("{}", serde_json::to_string(&data).unwrap());
                } else {
                    println!("{}", batch(&texts, count, n));
                }
            }
        }
        io::stdout().flush().unwrap();
    }
}

fn main() {
    let mut args = env::args().skip(1);
    let key = args.next().unwrap();
    let (name, model) = key.split_once(':').unwrap();
    let lab = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let parent = lab.parent().unwrap();
    let assets = Path::new(&env::var_os("TOCOLO_LIGHT_DATA").unwrap()).join("target/assets");
    let create = || {
        let c = Counter::new(
            model,
            Options {
                cache: Some(&assets),
                exact_text: true,
            },
        )
        .unwrap();
        assert_eq!(c.text_quality().to_string(), "exact");
        c
    };
    let small = || {
        let family = Estimator::new(model).unwrap().profile().name();
        fs::read(lab.join(format!("packs/{family}.tlc"))).unwrap()
    };
    let large = || {
        let family = Estimator::new(model).unwrap().profile().name();
        fs::read(parent.join(format!("packs/{family}.tlw"))).unwrap()
    };
    let chars = |s: &str| s.chars().count().div_ceil(4) as u64;
    let bytes = |s: &str| s.len().div_ceil(4) as u64;
    let start = Instant::now();
    match name {
        "regular" => {
            let c = create();
            serve(args, &[("regular", &|s| c.text_tokens(s).unwrap())], start);
        }
        "sampled" => {
            let c = create();
            serve(
                args,
                &[("sampled", &|s| {
                    c.estimate_sampled(s, SampleOptions::default())
                        .unwrap()
                        .tokens
                })],
                start,
            );
        }
        "segmented" => {
            let data = large();
            let c = Segmented::from_weights(&data).unwrap();
            assert_eq!(c.profile(), Estimator::new(model).unwrap().profile());
            serve(args, &[("segmented", &|s| c.tokens(s))], start);
        }
        "compact" => {
            let data = small();
            let c = Compact::from_weights(&data).unwrap();
            assert_eq!(c.profile(), Estimator::new(model).unwrap().profile());
            serve(args, &[("compact", &|s| c.tokens(s))], start);
        }
        "sel" => {
            let c = Estimator::new(model).unwrap();
            serve(args, &[("sel", &|s| c.tokens(s))], start);
        }
        "chars4" => serve(args, &[("chars4", &chars)], start),
        "bytes4" => serve(args, &[("bytes4", &bytes)], start),
        "all" => {
            let c = create();
            let v = Estimator::new(model).unwrap();
            let big = large();
            let s = Segmented::from_weights(&big).unwrap();
            let lean = small();
            let k = Compact::from_weights(&lean).unwrap();
            assert_eq!(s.profile(), v.profile());
            assert_eq!(k.profile(), v.profile());
            let sample = |s: &str| c.estimate_sampled(s, SampleOptions::default()).unwrap();
            serve(
                args,
                &[
                    ("regular", &|s| c.text_tokens(s).unwrap()),
                    ("sampled", &|s| sample(s).tokens),
                    ("fallback", &|s| u64::from(sample(s).exact_fallback)),
                    ("segmented", &|t| s.tokens(t)),
                    ("compact", &|t| k.tokens(t)),
                    ("reported", &|t| k.estimate(t).tokens),
                    ("sel", &|s| v.tokens(s)),
                    ("chars4", &chars),
                    ("bytes4", &bytes),
                ],
                start,
            );
        }
        _ => panic!("unknown method"),
    }
}
