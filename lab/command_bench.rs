//! Compare alternate Unicode spellings, prediction budgets and short-text routing.
#![forbid(unsafe_code)]
mod metered;

use metered::Operation;
use std::{fs, path::Path};
use tocolo::{Counter, Options, SampleOptions};
use tocolo_light::v2::{Estimator, Mode, boundary::Boundary, piece::Pieces};

type Direct<'a> = Boundary<'a, 0, 1, { 1 << 24 }, 1>;
type Corrected<'a> = Boundary<'a, { 1 << 20 }, 1, { 1 << 24 }, 1>;

fn main() {
    let mut args = std::env::args().skip(1).peekable();
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    let base = Estimator::new(model).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let load = |key| fs::read(dir.join(format!("{key}-{family}.bin"))).unwrap();
    let old = load("world-corrected");
    let direct = load("command-direct");
    let corrected = load("command-corrected");
    let previous = Corrected::new(base, &old);
    let cheap = Direct::new(base, &direct);
    let current = Corrected::new(base, &corrected);
    let vocab = |folder, key| fs::read(dir.join(format!("{folder}/{family}-{key}.bin"))).unwrap();
    let baseline = vocab("pieces", "forward");
    let standard = vocab("commands", "forward");
    let nfc = matches!(family, "qwen3" | "qwen3.5" | "minimax" | "command-a");
    let extra = nfc.then(|| vocab("commands", "expanded"));
    let original = Pieces::new(base, &baseline);
    let raw = Pieces::new(base, &standard);
    let enhanced = Pieces::new(base, extra.as_deref().unwrap_or(&standard));
    let missing = family == "mistral-legacy";
    let cap = |s: &str| Mode::Balanced.payload(s.len()).max(4096);
    let old_fixed = |s: &str| previous.tokens::<2, true, 64>(s, cap(s));
    let old_walk = |s: &str| {
        if missing {
            old_fixed(s)
        } else {
            original.tokens::<false>(s)
        }
    };
    let fixed = |s: &str| current.tokens::<2, true, 64>(s, cap(s));
    let simple = |s: &str| cheap.tokens::<2, true, 64>(s, cap(s));
    let walk = |s: &str| {
        if missing {
            fixed(s)
        } else {
            enhanced.tokens::<false>(s)
        }
    };
    let raw_walk = |s: &str| {
        if missing {
            fixed(s)
        } else {
            raw.tokens::<false>(s)
        }
    };
    // Use the cheaper count as a routing signal where raw byte length
    // cannot distinguish a short phrase from many short tokens.
    let selective = |s: &str| {
        if s.len() <= 32 {
            return walk(s);
        }
        let estimate = fixed(s);
        if s.len() <= 128 && estimate <= 16 {
            walk(s)
        } else {
            estimate
        }
    };
    let reference = (kind == "exact").then(|| {
        let cache = dir.ancestors().nth(2).unwrap().join("assets");
        let counter = Counter::new(
            model,
            Options {
                cache: Some(&cache),
                exact_text: true,
            },
        )
        .unwrap();
        assert_eq!(counter.text_quality().to_string(), "exact");
        counter
    });
    let ops: &[Operation] = &[
        ("bytes4", &|s| s.len().div_ceil(4) as u64),
        ("chars4", &|s| s.chars().count().div_ceil(4) as u64),
        ("fast", &|s| base.with_mode(Mode::Fast).tokens(s)),
        ("balanced", &|s| base.tokens(s)),
        ("corrected", &old_fixed),
        ("short64", &|s| {
            if s.len() <= 64 {
                old_walk(s)
            } else {
                old_fixed(s)
            }
        }),
        ("forward", &old_walk),
        ("direct10", &simple),
        ("corrected10", &fixed),
        ("overlap10", &|s| current.overlap::<4096>(s)),
        ("cap512", &|s| current.tokens::<2, true, 32>(s, 512)),
        ("cap1024", &|s| current.tokens::<2, true, 32>(s, 1024)),
        ("cap2048", &|s| current.tokens::<2, true, 32>(s, 2048)),
        ("physical", &raw_walk),
        ("expanded", &walk),
        ("cut32", &|s| if s.len() <= 32 { walk(s) } else { fixed(s) }),
        ("cut48", &|s| if s.len() <= 48 { walk(s) } else { fixed(s) }),
        ("cut64", &|s| if s.len() <= 64 { walk(s) } else { fixed(s) }),
        ("cut80", &|s| if s.len() <= 80 { walk(s) } else { fixed(s) }),
        ("cut96", &|s| if s.len() <= 96 { walk(s) } else { fixed(s) }),
        ("cut128", &|s| {
            if s.len() <= 128 { walk(s) } else { fixed(s) }
        }),
        ("direct64", &|s| {
            if s.len() <= 64 { walk(s) } else { simple(s) }
        }),
        ("select", &selective),
        ("select_utf8", &|s| {
            if s.len() <= 48 || (s.len() <= 96 && !s.is_ascii()) {
                walk(s)
            } else {
                fixed(s)
            }
        }),
        ("regular", &|s| {
            reference.as_ref().unwrap().text_tokens(s).unwrap()
        }),
        ("sampled", &|s| {
            reference
                .as_ref()
                .unwrap()
                .estimate_sampled(s, SampleOptions::default())
                .unwrap()
                .tokens
        }),
    ];
    if args.peek().is_some_and(|s| s == "--stdin") {
        use std::io::Read;
        let mut text = String::new();
        if std::io::stdin().read_to_string(&mut text).is_err() {
            eprintln!("Expected UTF-8 input");
            std::process::exit(2)
        }
        let counts: serde_json::Map<_, _> = ops
            .iter()
            .filter(|(k, _)| !matches!(*k, "regular" | "sampled"))
            .map(|(k, f)| ((*k).to_string(), serde_json::json!(f(&text))))
            .collect();
        let result = serde_json::json!({"quality":"estimate","family":family,"total_bytes":text.len(),"raw_text_counts":counts});
        println!("{result:#}");
        return;
    }
    metered::serve(args, ops, |texts| {
        for s in texts {
            assert!((1..=s.len() as u64).contains(&fixed(s)));
            if !nfc && s.len() <= 128 {
                assert_eq!(raw_walk(s), walk(s));
            }
        }
    });
}
