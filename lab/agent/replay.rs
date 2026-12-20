//! Private replay harness. One initialized Rust implementation per process.
//! Input materialization, verification and the pipes stay outside the wall clock.
#![forbid(unsafe_code)]
use light::v3::{Estimator, append::Rolling, experimental::Pair128};
use std::{
    env, fs,
    hint::black_box,
    io::{self, BufRead, Write},
    path::Path,
    time::Instant,
};
use tocolo::{Counter, Options, SampleOptions};

struct Episode {
    request: String,
    stops: Vec<usize>,
    known: u64,
}

impl Episode {
    fn new((parts, known): (Vec<String>, u64)) -> Self {
        let mut request = String::new();
        let mut stops = Vec::new();
        for part in parts {
            assert!(!part.is_empty());
            request.push_str(&part);
            stops.push(request.len());
        }
        assert!(stops.len() > 1);
        Self {
            request,
            stops,
            known,
        }
    }
}

struct Replay {
    start: Instant,
    file: String,
}

impl Replay {
    /// The only precomputed count available to an estimator is the first
    /// request in each episode. Never pass it to a one-shot measurement.
    fn serve<S>(
        &self,
        make: impl Fn() -> S,
        mut count: impl FnMut(&mut S, &str, &str, Option<u64>) -> u64,
    ) {
        let setup = self.start.elapsed().as_nanos();
        let entries: Vec<(Vec<String>, u64)> =
            serde_json::from_slice(&fs::read(&self.file).unwrap()).unwrap();
        let cases: Vec<_> = entries.into_iter().map(Episode::new).collect();
        let steps = cases[0].stops.len();
        assert!(cases.iter().all(|x| x.stops.len() == steps));
        let mut states = Vec::with_capacity(cases.len());
        let mut values = vec![0u64; cases.len() * steps];
        let mut seeded = false;
        println!("{}", cases.len());
        io::stdout().flush().unwrap();
        for line in io::stdin().lock().lines() {
            let line = line.unwrap();
            let (op, repeat) = line.split_once(' ').unwrap();
            let n = repeat.parse::<usize>().unwrap();
            match op {
                "noop" => println!("0"),
                "setup" => println!("{setup}"),
                "values" => println!("{}", serde_json::to_string(&values).unwrap()),
                "whole" => {
                    assert!(n > 0 && !seeded);
                    let start = Instant::now();
                    for _ in 0..n {
                        for (x, out) in cases.iter().zip(&mut values) {
                            let input = black_box(x.request.as_str());
                            *out = black_box(count(&mut make(), input, input, None));
                        }
                    }
                    println!("{}", start.elapsed().as_nanos());
                }
                "seed" => {
                    assert_eq!(n, 1);
                    assert!(!seeded);
                    states.clear();
                    let start = Instant::now();
                    for (x, out) in cases.iter().zip(&mut values) {
                        let input = black_box(&x.request[..x.stops[0]]);
                        let mut state = make();
                        *out = black_box(count(&mut state, input, input, Some(x.known)));
                        states.push(state);
                    }
                    black_box(&states);
                    let ns = start.elapsed().as_nanos();
                    seeded = true;
                    println!("{ns}");
                }
                "advance" => {
                    assert!(seeded && n == 1);
                    let start = Instant::now();
                    // Interleave independent sessions to avoid pre-warming
                    // the previous request just before counting its successor.
                    for (j, outputs) in values.chunks_exact_mut(cases.len()).enumerate().skip(1) {
                        for ((x, state), out) in cases.iter().zip(&mut states).zip(outputs) {
                            let full = black_box(&x.request[..x.stops[j]]);
                            let added = black_box(&full[x.stops[j - 1]..]);
                            *out = black_box(count(state, full, added, None));
                        }
                    }
                    black_box(&states);
                    let ns = start.elapsed().as_nanos();
                    seeded = false;
                    println!("{ns}");
                }
                _ => panic!("unknown command"),
            }
            io::stdout().flush().unwrap();
        }
    }

    fn recount(&self, mut count: impl FnMut(&str) -> u64) {
        self.serve(|| (), |_, s, _, _| count(s));
    }

    fn additive(&self, mut count: impl FnMut(&str) -> u64) {
        self.serve(
            || 0,
            |total, _, chunk, known| {
                *total = known.unwrap_or_else(|| *total + count(chunk));
                *total
            },
        );
    }

    fn rolling<const STEP: usize>(&self, table: Pair128<'_>, mode: &str) {
        self.serve(
            || Rolling::<'_, STEP>::resume(table, "", 0).unwrap(),
            |s, _, chunk, known| {
                if let Some(y) = known
                    && mode != "scan"
                {
                    let seed = if mode == "auto" {
                        table.tokens(chunk)
                    } else {
                        y
                    };
                    *s = Rolling::resume(table, chunk, seed).unwrap();
                    seed
                } else {
                    s.push(chunk).unwrap()
                }
            },
        )
    }
}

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
    let run = Replay {
        file: args.next().unwrap(),
        start: Instant::now(),
    };
    match name {
        "regular" | "sampled" | "stream" | "exact_add" => {
            let c = Counter::new(
                model,
                Options {
                    cache: Some(&assets),
                    exact_text: true,
                },
            )
            .unwrap();
            assert_eq!(c.text_quality().to_string(), "exact");
            match name {
                "regular" => run.recount(|s| c.text_tokens(s).unwrap()),
                "sampled" => run.recount(|s| {
                    c.estimate_sampled(s, SampleOptions::default())
                        .unwrap()
                        .tokens
                }),
                "stream" => run.serve(|| c.stream(), |s, _, delta, _| s.push(delta).unwrap()),
                _ => run.additive(|s| c.text_tokens(s).unwrap()),
            }
        }
        "hf" | "hf_add" | "hf_ids" => {
            let tok = tokenizers::from_file(args.next().unwrap()).unwrap();
            let options = tokenizers::EncodeOptions::no_specials()
                .without_padding()
                .without_truncation();
            let mut ids = Vec::with_capacity(1 << 18);
            if name == "hf_ids" {
                use sha2::{Digest, Sha256};
                let entries: Vec<(Vec<String>, u64)> =
                    serde_json::from_slice(&fs::read(&run.file).unwrap()).unwrap();
                let mut rows = Vec::new();
                for (parts, _) in entries {
                    let mut request = String::new();
                    let mut row = Vec::new();
                    for part in parts {
                        request.push_str(&part);
                        ids.clear();
                        tok.encode_into(&request, &options, &mut ids).unwrap();
                        let bytes: Vec<_> = ids.iter().flat_map(|x| x.id().to_le_bytes()).collect();
                        use std::fmt::Write as _;
                        let mut hash = String::with_capacity(64);
                        for b in Sha256::digest(&bytes) {
                            write!(&mut hash, "{b:02x}").unwrap();
                        }
                        row.push((ids.len(), hash));
                    }
                    rows.push(row);
                }
                println!("{}", serde_json::to_string(&rows).unwrap());
                return;
            }
            let encode = |text: &str| {
                ids.clear();
                tok.encode_into(text, &options, &mut ids).unwrap();
                ids.len() as u64
            };
            if name == "hf" {
                run.recount(encode)
            } else {
                run.additive(encode)
            }
        }
        "legacy" => {
            let c = Estimator::new(model).unwrap();
            run.serve(|| c.stream(), |s, _, chunk, _| s.push(chunk).unwrap());
        }
        "bytes4" => run.recount(|s| s.len().div_ceil(4) as u64),
        "chars4" => run.recount(|s| s.chars().count().div_ceil(4) as u64),
        "bytes_add" => run.additive(|s| s.len().div_ceil(4) as u64),
        _ => {
            let profile = Estimator::new(model).unwrap().profile();
            let file = format!("plain/{}-plain128.tlp", profile.name());
            let data = fs::read(lab.join(file)).unwrap();
            let c = Pair128::from_weights(&data).unwrap();
            assert_eq!(c.profile(), profile);
            match name {
                "pair" => run.recount(|s| c.tokens(s)),
                "half" => run.recount(|s| c.half(s)),
                "pair_add" => run.additive(|s| c.tokens(s)),
                "rolling" | "auto" | "scan" => run.rolling::<2>(c, name),
                "both" => run.rolling::<1>(c, name),
                "both_scan" => run.rolling::<1>(c, "scan"),
                _ => panic!("unknown method"),
            }
        }
    }
}

#[cfg(test)]
mod checks;
