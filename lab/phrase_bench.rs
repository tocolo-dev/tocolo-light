//! Offline phrase calibration and comparisons with the frozen controls.
#![forbid(unsafe_code)]
mod metered;
mod revised;

use metered::Operation;
use revised::{Estimator, Mode};
use std::{
    fs,
    io::{self, Write},
    path::Path,
};
use tocolo::{Counter, Options};
use tocolo_light::v2::{
    Estimator as Base,
    guard::Guard,
    han::{
        FIELDS, FIRST, Linear, Rates, SYMBOLS,
        phrase::{
            Book, Trial,
            packed::{CHARS, Packed},
        },
        scan::{Cached, ENTRIES},
    },
    policy::Policy,
};

fn price(counter: &Counter, chars: impl IntoIterator<Item = char>) -> u8 {
    let mut text = [0u8; 14];
    let mut used = 1;
    text[0] = b'3';
    for c in chars {
        used += c.encode_utf8(&mut text[used..]).len();
    }
    text[used] = b'7';
    let n = counter
        .text_tokens(std::str::from_utf8(&text[..=used]).unwrap())
        .unwrap();
    n.try_into().unwrap()
}

fn probe(dir: &Path, c: &Counter, table: &[u8]) {
    let mut guard = None;
    for (cp, &pair) in table[..2 * SYMBOLS].as_chunks::<2>().0.iter().enumerate() {
        let ch = char::from_u32((cp + FIRST) as u32).unwrap();
        let delta = price(c, [ch])
            .checked_sub(1 + (u16::from_le_bytes(pair) >> 12) as u8)
            .unwrap();
        assert_eq!(*guard.get_or_insert(delta), delta);
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    out.write_all(&[guard.unwrap()]).unwrap();
    for value in (0x2000..=0x206f)
        .chain(0x3000..=0x303f)
        .chain(0xff01..=0xff60)
    {
        out.write_all(&[price(c, [char::from_u32(value).unwrap()])])
            .unwrap();
    }
    let bytes = fs::read(dir.join("phrases/keys.bin")).unwrap();
    let (keys, extra) = bytes.as_chunks::<8>();
    assert!(extra.is_empty());
    for &word in keys {
        let key = u64::from_le_bytes(word);
        let n = (64 - key.leading_zeros()).div_ceil(15);
        assert!((2..=4).contains(&n));
        let chars = (0..n).rev().map(|p| {
            let sample = ((key >> (15 * p)) & 32767) as usize;
            assert!((1..=SYMBOLS).contains(&sample));
            char::from_u32((sample + FIRST - 1) as u32).unwrap()
        });
        out.write_all(&[price(c, chars)]).unwrap();
    }
    out.flush().unwrap();
}

fn features(dir: &Path, b: &Book<'_>) {
    let texts: Vec<String> =
        serde_json::from_slice(&fs::read(dir.join("han/training.json")).unwrap()).unwrap();
    let mut out = io::BufWriter::new(io::stdout().lock());
    for (i, s) in texts.iter().enumerate() {
        if let Some(f) = b.features::<4>(s) {
            let two = b.features::<2>(s).unwrap();
            let three = b.features::<3>(s).unwrap();
            assert_eq!(&two.x[..13], &f.x[..13]);
            assert_eq!(&three.x[..14], &f.x[..14]);
            assert_eq!(two.x[15], f.x[15]);
            assert_eq!(three.x[15], f.x[15]);
            assert!(f.x[..15].iter().all(|&v| v >= 0));
            out.write_all(&(i as u32).to_le_bytes()).unwrap();
            out.write_all(&i32::from(f.repeated).to_le_bytes()).unwrap();
            for n in f.x {
                out.write_all(&n.to_le_bytes()).unwrap();
            }
        }
    }
    out.flush().unwrap();
}

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    let base = Base::new(model).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let read = |k| fs::read(dir.join(format!("{k}-{family}.bin"))).unwrap();
    let reference = matches!(kind, "exact" | "probe").then(|| {
        let cache = dir.ancestors().nth(2).unwrap().join("assets");
        let c = Counter::new(
            model,
            Options {
                cache: Some(&cache),
                exact_text: true,
            },
        )
        .unwrap();
        assert_eq!(c.text_quality().to_string(), "exact");
        c
    });
    let bits = read("han/pairs");
    if kind == "probe" {
        return probe(dir, reference.as_ref().unwrap(), &bits);
    }
    let rates = Rates::new(&bits);
    let words = read("phrases/words");
    if kind == "features" {
        return features(dir, &Book::new(rates, &words));
    }
    assert!(matches!(kind, "exact" | "light"));
    let fixed = read("machine-corrected");
    let extra = read("machine-delta");
    let shared = read("machine-block");
    let params = read("han/linear");
    let joint = Linear::new(&params[2 * (FIELDS + 1)..]);
    let mut data = vec![0; ENTRIES];
    let cached = Cached::new(rates, joint, data.as_mut_slice().try_into().unwrap());
    let candidate = Estimator::calibrated(base.family(), &fixed, &extra);
    let policy = Policy::new(base, &fixed, &extra, &shared, rates, joint);
    let original = Guard {
        policy,
        rates,
        joint,
        cached,
    };
    let trial = Trial::new(original, &words, &read("phrases/coefficients"));
    let ending = read("phrases/ending");
    let folded = read("phrases/folded");
    let mut characters = vec![0; CHARS];
    let index = Packed::new(
        &trial,
        &ending,
        &folded,
        characters.as_mut_slice().try_into().unwrap(),
    );
    let old = trial.prior();
    let ops: &[Operation] = &[
        ("bytes4", &|s| s.len().div_ceil(4) as u64),
        ("chars4", &|s| s.chars().count().div_ceil(4) as u64),
        ("next_fast", &|s| candidate.tokens(s, Mode::Fast)),
        ("selective", &|s| old.policy.selective(s)),
        ("next_balanced", &|s| candidate.tokens(s, Mode::Balanced)),
        ("adaptive", &|s| old.adaptive(s)),
        ("split", &|s| old.protected::<false, true, true>(s)),
        ("dense", &|s| old.policy.dense(s)),
        ("phrase2", &|s| trial.tokens::<2, 4096, true>(s)),
        ("phrase3", &|s| trial.tokens::<3, 4096, true>(s)),
        ("phrase4", &|s| trial.tokens::<4, 4096, true>(s)),
        ("uncut", &|s| trial.tokens::<4, 4096, false>(s)),
        ("phrase128", &|s| trial.tokens::<4, 128, true>(s)),
        ("phrase512", &|s| trial.tokens::<4, 512, true>(s)),
        ("folded", &|s| index.tokens::<false, 4096>(s)),
        ("ending", &|s| index.tokens::<true, 4096>(s)),
        ("ending128", &|s| index.tokens::<true, 128>(s)),
        ("ending512", &|s| index.tokens::<true, 512>(s)),
        ("brief128", &|s| index.brief::<128>(s)),
        ("brief512", &|s| index.brief::<512>(s)),
        ("regular", &|s| {
            reference.as_ref().unwrap().text_tokens(s).unwrap()
        }),
    ];
    metered::serve(args, ops, |texts| {
        assert_eq!(candidate.family(), base.family());
        for s in texts {
            let mut stream = candidate.session();
            let count = stream.push(s).unwrap();
            assert_eq!(stream.estimate().tokens, count);
            assert_eq!(
                candidate.estimate(s, Mode::Balanced).tokens,
                candidate.tokens(s, Mode::Balanced)
            );
            if s.len() <= 2048 {
                assert_eq!(candidate.tokens(s, Mode::Fast), count);
            }
            assert_eq!(
                index.tokens::<true, 4096>(s),
                index.tokens::<false, 4096>(s)
            );
            for (name, f) in &ops[8..ops.len() - 1] {
                let z = f(s);
                assert_eq!(z == 0, s.is_empty());
                assert!(z <= s.len() as u64);
                if s.is_ascii() || s.len() > 4096 {
                    let expected = if name.starts_with("brief") {
                        old.policy.selective(s)
                    } else {
                        old.adaptive(s)
                    };
                    assert_eq!(z, expected);
                }
            }
        }
    });
}
