//! Benchmark frozen lab models, including a workload alternating two families.
#![forbid(unsafe_code)]
mod metered;

use metered::Operation;
use std::{cell::Cell, path::Path};
use tocolo::{Counter, Options, SampleOptions};
use tocolo_light::v2::{Estimator, Mode, boundary::Boundary};

struct Data {
    base: Estimator,
    regular: Counter,
    weights: [Vec<u8>; 8],
}

impl Data {
    fn load(model: &str) -> Self {
        let base = Estimator::new(model).unwrap();
        let family = base.family().name();
        assert!(matches!(family, "o200k" | "cl100k"));
        let regular = Counter::new(
            model,
            Options {
                cache: None,
                exact_text: true,
            },
        )
        .unwrap();
        assert_eq!(regular.text_quality().to_string(), "exact");
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let weights = [
            "single",
            "paired",
            "dense",
            "tagged",
            "direct",
            "corrected",
            "direct8",
            "corrected8",
        ]
        .map(|name| std::fs::read(folder.join(format!("{name}-{family}.bin"))).unwrap());
        Data {
            base,
            regular,
            weights,
        }
    }
}

struct Models<'a> {
    regular: &'a Counter,
    fast: Estimator,
    balanced: Estimator,
    single: Boundary<'a, { 1 << 19 }, 1>,
    paired: Boundary<'a, { 1 << 20 }, 1>,
    dense: Boundary<'a, { 1 << 21 }, 1>,
    tagged: Boundary<'a, { 1 << 20 }, 4>,
    direct: Boundary<'a, 0, 1, { 1 << 24 }>,
    corrected: Boundary<'a, { 1 << 20 }, 1, { 1 << 24 }>,
    direct8: Boundary<'a, 0, 1, { 1 << 24 }, 1>,
    corrected8: Boundary<'a, { 1 << 20 }, 1, { 1 << 24 }, 1>,
}

impl<'a> Models<'a> {
    fn new(data: &'a Data) -> Self {
        let base = data.base;
        let [
            single,
            paired,
            dense,
            tagged,
            direct,
            corrected,
            direct8,
            corrected8,
        ] = &data.weights;
        Self {
            regular: &data.regular,
            fast: base.with_mode(Mode::Fast),
            balanced: base,
            single: Boundary::new(base, single),
            paired: Boundary::new(base, paired),
            dense: Boundary::new(base, dense),
            tagged: Boundary::new(base, tagged),
            direct: Boundary::new(base, direct),
            corrected: Boundary::new(base, corrected),
            direct8: Boundary::new(base, direct8),
            corrected8: Boundary::new(base, corrected8),
        }
    }
}

fn cap(text: &str) -> usize {
    Mode::Balanced.payload(text.len()).max(4096)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let id = args.next().unwrap();
    let alternate = id == "alternate";
    let data = Data::load(if alternate { "gpt-4o" } else { &id });
    let other = alternate.then(|| Data::load("gpt-4"));
    let first = Models::new(&data);
    let second = other.as_ref().map(Models::new);
    let phase = Cell::new(false);
    let select = || {
        if let Some(next) = &second
            && phase.replace(!phase.get())
        {
            return next;
        }
        &first
    };
    let ops: &[Operation] = &[
        ("fast", &|s| select().fast.tokens(s)),
        ("balanced", &|s| select().balanced.tokens(s)),
        ("regular", &|s| select().regular.text_tokens(s).unwrap()),
        ("single", &|s| {
            select().single.tokens::<2, false, 32>(s, 4096)
        }),
        ("direct", &|s| {
            select().direct.tokens::<2, true, 32>(s, 4096)
        }),
        ("direct8", &|s| {
            select().direct8.tokens::<2, true, 32>(s, 4096)
        }),
        ("corrected8", &|s| {
            select().corrected8.tokens::<2, true, 32>(s, 4096)
        }),
        ("paired", &|s| {
            select().paired.tokens::<2, true, 16>(s, 4096)
        }),
        ("paired2k", &|s| {
            select().paired.tokens::<2, true, 16>(s, 2048)
        }),
        ("adaptive", &|s| {
            select().paired.tokens::<2, true, 64>(s, cap(s))
        }),
        ("corrected", &|s| {
            select().corrected.tokens::<2, true, 32>(s, 4096)
        }),
        ("dense", &|s| {
            select().dense.tokens::<1, false, 64>(s, cap(s))
        }),
        ("tagged", &|s| {
            select().tagged.tokens::<1, false, 64>(s, cap(s))
        }),
        // The second experiment varies only the sampled positions and
        // budget. Keep the tables and both exact endpoints fixed.
        ("direct2k", &|s| {
            select().direct8.tokens::<2, true, 16>(s, 2048)
        }),
        ("direct_auto", &|s| {
            select().direct8.tokens::<2, true, 64>(s, cap(s))
        }),
        ("corrected2k", &|s| {
            select().corrected8.tokens::<2, true, 16>(s, 2048)
        }),
        ("corrected4k", &|s| {
            select().corrected8.tokens::<2, true, 16>(s, 4096)
        }),
        ("corrected8k", &|s| {
            select().corrected8.tokens::<2, true, 32>(s, 8192)
        }),
        ("corrected_auto", &|s| {
            select().corrected8.tokens::<2, true, 64>(s, cap(s))
        }),
        ("bytes4", &|s| s.len().div_ceil(4) as u64),
        ("chars4", &|s| s.chars().count().div_ceil(4) as u64),
        ("switch512", &|s| {
            let model = select();
            if s.len() <= 512 {
                model.balanced
            } else {
                model.fast
            }
            .tokens(s)
        }),
        ("sampled", &|s| {
            select()
                .regular
                .estimate_sampled(s, SampleOptions::default())
                .unwrap()
                .tokens
        }),
    ];
    metered::serve(args, ops, |texts| {
        // An even number of requests resets the alternating selector on each pass.
        assert!(!alternate || texts.len().is_multiple_of(2));
        for text in texts.iter().filter(|s| s.len() <= 2048) {
            let kernel = &first.paired;
            let expected = kernel.tokens::<2, true, 16>(text, 2048);
            assert_eq!(expected, kernel.tokens::<2, true, 64>(text, 4096));
        }
    });
}
