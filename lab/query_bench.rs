//! Measure the same Rust scan with and without synthetic calibration examples.
#![forbid(unsafe_code)]
mod metered;
mod preview;

use metered::Operation;
use preview::{Estimator, Mode};
use std::{fs, path::Path};
use tocolo::{Counter, Options};
use tocolo_light::v2::{Estimator as Base, piece::Pieces};

/// Do not parse syntax. Inspect one word on very short inputs only.
#[inline]
fn statement(s: &str) -> bool {
    let bytes = s.as_bytes().trim_ascii_start();
    let word = |x: &[u8]| {
        bytes
            .get(..x.len())
            .is_some_and(|head| head.eq_ignore_ascii_case(x))
            && bytes.get(x.len()).is_some_and(u8::is_ascii_whitespace)
    };
    match bytes.first() {
        Some(b'S' | b's') => word(b"select"),
        Some(b'W' | b'w') => word(b"with"),
        Some(b'I' | b'i') => word(b"insert"),
        Some(b'C' | b'c') => word(b"create"),
        _ => false,
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    let base = Base::new(model).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let read = |k| fs::read(dir.join(format!("{k}-{family}.bin"))).unwrap();
    let old = read("command-corrected");
    let extra = read("six-delta");
    let fixed = read("query-corrected");
    let longer = read("query-delta");
    let partial = read("query-only-delta");
    let name = match family {
        "qwen3" | "qwen3.5" | "minimax" | "command-a" => "expanded",
        _ => "forward",
    };
    let load = |k| fs::read(dir.join(format!("{k}/{family}-{name}.bin"))).unwrap();
    let original = load("commands");
    let extended = load("queries");
    let previous = Estimator::calibrated(base.family(), &old, &extra);
    let changed = Estimator::calibrated(base.family(), &fixed, &longer);
    let frozen = Estimator::calibrated(base.family(), &old, &partial);
    let a = Pieces::new(base, &original);
    let b = Pieces::new(base, &extended);
    let supported = family != "mistral-legacy";
    let new = |s: &str| changed.tokens(s, Mode::Balanced);
    let new_pieces = |s: &str| {
        if supported {
            b.tokens::<false>(s)
        } else {
            new(s)
        }
    };
    let short = |s: &str| {
        if s.len() <= 160 {
            new_pieces(s)
        } else {
            new(s)
        }
    };
    let prose = |s: &str| {
        if s.len() <= 160 && !statement(s) {
            new_pieces(s)
        } else {
            new(s)
        }
    };
    let reference = (kind == "exact").then(|| {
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
    let ops: &[Operation] = &[
        ("bytes4", &|s| s.len().div_ceil(4) as u64),
        ("chars4", &|s| s.chars().count().div_ceil(4) as u64),
        ("fast", &|s| previous.tokens(s, Mode::Fast)),
        ("balanced", &|s| previous.tokens(s, Mode::Balanced)),
        ("partial", &|s| frozen.tokens(s, Mode::Balanced)),
        ("query_fast", &|s| changed.tokens(s, Mode::Fast)),
        ("query_balanced", &new),
        ("previous_pieces", &|s| {
            if supported {
                a.tokens::<false>(s)
            } else {
                previous.tokens(s, Mode::Balanced)
            }
        }),
        ("query_pieces", &new_pieces),
        ("through160", &short),
        ("prose160", &prose),
        ("regular", &|s| {
            reference.as_ref().unwrap().text_tokens(s).unwrap()
        }),
    ];
    metered::serve(args, ops, |texts| {
        assert_eq!(previous.family(), changed.family());
        for s in texts {
            let estimate = changed.estimate(s, Mode::Fast);
            assert_eq!(estimate.tokens, changed.tokens(s, Mode::Fast));
            assert_eq!(frozen.tokens(s, Mode::Fast), previous.tokens(s, Mode::Fast));
            assert_eq!(changed.estimate(s, Mode::Balanced).tokens, new(s));
            let mut state = changed.session();
            let (head, tail) = s.split_at(s.floor_char_boundary(s.len() / 2));
            state.push(head).unwrap();
            let full = state.push(tail).unwrap();
            assert_eq!(state.estimate().tokens, full);
            if s.len() <= 2048 {
                assert_eq!(full, estimate.tokens)
            }
            for k in [new(s), short(s), prose(s)] {
                assert!((1..=s.len() as u64).contains(&k));
            }
        }
    });
}

#[test]
fn leading_word() {
    for s in [
        "\nSelect *",
        "SELECT\nfoo",
        "  with a",
        "create\tview",
        "INSERT into",
    ] {
        assert!(statement(s))
    }
    for s in [
        "selection",
        "  ",
        "",
        "Without",
        "¿SELECT",
        "creating",
        "Select.",
        "世界",
    ] {
        assert!(!statement(s))
    }
}
