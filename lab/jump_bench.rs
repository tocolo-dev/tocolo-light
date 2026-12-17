//! Independent prefix probes and sampled dictionary walks.
#![forbid(unsafe_code)]
mod metered;
mod preview;

use metered::Operation;
use preview::{Estimator, Mode};
use std::{fs, path::Path};
use tocolo::{Counter, Options};
use tocolo_light::v2::{
    Estimator as Base,
    middle::Middle,
    piece::{
        Pieces,
        jump::{self, Jump, SLOTS},
    },
};

fn zeroed<T: Copy + Default>() -> Box<[T; SLOTS]> {
    vec![T::default(); SLOTS]
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!())
}

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    let base = Base::new(model).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let read = |k| fs::read(dir.join(format!("{k}-{family}.bin"))).unwrap();
    let fixed = read("query-corrected");
    let longer = read("query-delta");
    let tables = Estimator::calibrated(base.family(), &fixed, &longer);
    let balanced = |s: &str| tables.tokens(s, Mode::Balanced);
    let fast = |s: &str| tables.tokens(s, Mode::Fast);
    let suffix = match family {
        "qwen3" | "qwen3.5" | "minimax" | "command-a" => "expanded",
        _ => "forward",
    };
    let bytes = fs::read(dir.join(format!("queries/{family}-{suffix}.bin"))).unwrap();
    let pieces = Pieces::new(base, &bytes);
    let mut raw = zeroed();
    let mut tags = zeroed();
    jump::prepare(&pieces, &mut raw, &mut tags);
    let index = Jump::new(&pieces, &raw, &tags);
    let missing = family == "mistral-legacy";
    let original = read("command-corrected");
    let residual = read("query-only-delta");
    let middle = Middle::new(
        base,
        &original,
        &residual,
        (!missing).then_some(bytes.as_slice()),
    );
    let full = |s: &str| {
        if missing {
            balanced(s)
        } else {
            pieces.tokens::<false>(s)
        }
    };
    let jump = |s: &str| {
        if missing {
            balanced(s)
        } else {
            index.tokens::<false>(s)
        }
    };
    let tagged = |s: &str| {
        if missing {
            balanced(s)
        } else {
            index.tokens::<true>(s)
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

    macro_rules! sample {
        ($n:literal) => {
            (concat!("sample", stringify!($n)), &|s| {
                if missing {
                    balanced(s)
                } else {
                    pieces.sample::<$n>(s)
                }
            })
        };
    }
    let ops: &[Operation] = &[
        ("query_fast", &fast),
        ("query_balanced", &balanced),
        ("query_pieces", &full),
        ("jump", &jump),
        ("tagged", &tagged),
        ("through160", &|s| {
            if s.len() <= 160 { full(s) } else { balanced(s) }
        }),
        ("jump160", &|s| {
            if s.len() <= 160 { jump(s) } else { balanced(s) }
        }),
        ("jump_fast", &|s| {
            if s.len() <= 160 { jump(s) } else { fast(s) }
        }),
        ("partial", &|s| middle.all(s)),
        ("middle", &|s| middle.scan::<0, false>(s)),
        ("restore", &|s| middle.scan::<0, true>(s)),
        ("word48", &|s| middle.scan::<48, true>(s)),
        ("word96", &|s| middle.scan::<96, true>(s)),
        ("word160", &|s| middle.scan::<160, true>(s)),
        sample!(128),
        sample!(256),
        sample!(512),
        sample!(1024),
        sample!(2048),
        sample!(4096),
        ("regular", &|s| {
            reference.as_ref().unwrap().text_tokens(s).unwrap()
        }),
    ];
    metered::serve(args, ops, |texts| {
        assert_eq!(tables.family(), base.family());
        for s in texts {
            let y = full(s);
            assert_eq!(jump(s), y);
            let meta = tables.estimate(s, Mode::Fast);
            assert_eq!(meta.tokens, fast(s));
            if !meta.sampled() {
                let mut stream = tables.session();
                assert_eq!(stream.push(s), Some(stream.estimate().tokens));
                assert_eq!(meta.tokens, stream.estimate().tokens);
            }
            if s.len() <= 4096 && !missing {
                assert_eq!(pieces.sample::<4096>(s), y);
            }
        }
    })
}
