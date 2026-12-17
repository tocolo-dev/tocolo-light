//! Offline span extraction and cross-family checks inside the private crate.
#![forbid(unsafe_code)]
use std::{
    fs,
    io::{self, BufRead, BufReader, BufWriter, Read, Write},
    path::Path,
};
use tocolo::{Counter, Error, Options};
use tocolo_light::v2::{Estimator, Mode, boundary::Boundary, stride::Triples};

fn tokenizer(model: &str, cache: &Path) -> Counter {
    let reference = Counter::new(
        model,
        Options {
            cache: Some(cache),
            exact_text: true,
        },
    )
    .unwrap();
    assert_eq!(reference.text_quality().to_string(), "exact");
    reference
}

fn spans(model: &str, cache: &Path, files: impl Iterator<Item = String>) {
    let reference = tokenizer(model, cache);
    eprintln!("{}", reference.text_method());
    let mut out = BufWriter::new(io::stdout().lock());
    for file in files {
        for raw in BufReader::new(fs::File::open(file).unwrap()).lines() {
            let text: String = serde_json::from_str(&raw.unwrap()).unwrap();
            let mut mask = vec![0u8; text.len()];
            let mut cursor = 0;
            match reference.token_spans(&text) {
                Ok(ranges) => {
                    for range in ranges {
                        if range.start != cursor || range.is_empty() || range.end > mask.len() {
                            cursor = 0;
                            break;
                        }
                        mask[range.start] = 1;
                        cursor = range.end;
                    }
                }
                Err(Error::Unsupported(_)) => (),
                Err(e) => panic!("Unexpected span error: {e}"),
            }
            if cursor != mask.len() {
                // Never synthesize boundaries for normalization or dropped bytes.
                mask.fill(2);
            }
            out.write_all(&mask).unwrap();
        }
    }
    out.flush().unwrap();
}

fn score(model: &str, folder: &Path, files: impl Iterator<Item = String>) {
    let base = Estimator::new(model).unwrap();
    let family = base.family().name();
    let fast = base.with_mode(Mode::Fast);
    let read = |name| fs::read(folder.join(format!("{name}-{family}.bin"))).unwrap();
    let direct = read("direct8");
    let paired = read("paired");
    let corrected = read("corrected8");
    let direct = Boundary::<0, 1, { 1 << 24 }, 1>::new(base, &direct);
    let paired = Boundary::<{ 1 << 20 }, 1>::new(base, &paired);
    let corrected = Boundary::<{ 1 << 20 }, 1, { 1 << 24 }, 1>::new(base, &corrected);
    let counts = |t: &str| {
        let cap = Mode::Balanced.payload(t.len()).max(4096);
        let quick = fast.tokens(t);
        let balanced = base.tokens(t);
        [
            quick,
            balanced,
            direct.tokens::<2, true, 32>(t, 4096),
            paired.tokens::<2, true, 16>(t, 4096),
            corrected.tokens::<2, true, 32>(t, 4096),
            if t.len() <= 512 { balanced } else { quick },
            direct.tokens::<2, true, 64>(t, cap),
            corrected.tokens::<2, true, 64>(t, cap),
            corrected.tokens::<2, true, 32>(t, 8192),
        ]
    };
    let mut out = BufWriter::new(io::stdout().lock());
    for file in files {
        let with_stride = file == "-stride";
        let texts: Vec<String> = if file == "-" || with_stride {
            let mut text = String::new();
            io::stdin().read_to_string(&mut text).unwrap();
            vec![text]
        } else {
            serde_json::from_slice(&fs::read(file).unwrap()).unwrap()
        };
        for t in texts {
            for n in counts(&t) {
                out.write_all(&n.to_le_bytes()).unwrap();
            }
            if with_stride {
                let weights = read("stride3");
                let stride = Triples::new(base, &weights);
                out.write_all(&stride.tokens::<128>(&t).to_le_bytes())
                    .unwrap();
                out.write_all(&stride.tokens::<64>(&t).to_le_bytes())
                    .unwrap();
            }
        }
    }
    out.flush().unwrap();
}

fn main() {
    let mut args = std::env::args().skip(1);
    let task = args.next().unwrap();
    let model = args.next().unwrap();
    let folder = args.next().unwrap();
    match task.as_str() {
        "reference" => {
            let text = io::read_to_string(io::stdin().lock()).unwrap();
            let reference = tokenizer(&model, Path::new(&folder));
            println!("{}", reference.text_tokens(&text).unwrap());
        }
        "spans" => spans(&model, Path::new(&folder), args),
        "score" => score(&model, Path::new(&folder), args),
        _ => panic!("Unknown task"),
    }
}
