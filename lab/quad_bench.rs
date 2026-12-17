//! Same calibration texts and labels throughout. Timed models only borrow tables.
#![forbid(unsafe_code)]
mod metered;
mod revised;

use metered::Operation;
use revised::{Estimator, Mode};
use std::{fs, path::Path};
use tocolo::{Counter, Options};
use tocolo_light::v2::{
    Estimator as Base, Mode as Budget, block::Block, boundary::Boundary, four::Four, quad::Quad,
    stride::Triples,
};

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    let base = Base::new(model).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let read = |k| fs::read(dir.join(format!("{k}-{family}.bin"))).unwrap();
    let fixed = read("machine-corrected");
    let extra = read("machine-delta");
    let tags = read("machine-block");
    let candidate = Estimator::calibrated(base.family(), &fixed, &extra);
    let blocks = Block::<{ 1 << 20 }, 2, 4>::new(base, &fixed, &tags);
    let d = read("quick-direct");
    let direct = Boundary::<0, 1, { 1 << 24 }, 1>::new(base, &d);
    let t = read("quick-stride");
    let stride = Triples::new(base, &t);
    let p = read("quick-patch");
    let patch = Four::<2, false, { 1 << 20 }, { 1 << 20 }>::new(base, &p);
    let old_p = read("four-patch");
    let old_patch = Four::<2, false, { 1 << 20 }, { 1 << 20 }>::new(base, &old_p);
    let old_d = read("command-direct");
    let old_direct = Boundary::<0, 1, { 1 << 24 }, 1>::new(base, &old_d);
    let old_t = read("world-stride");
    let old_stride = Triples::new(base, &old_t);
    let a = read("quick-flank");
    let flank = Quad::<false>::new(base, &a);
    let b = read("quick-quad");
    let quad = Quad::<true>::new(base, &b);
    let cap = |s: &str| Budget::Balanced.payload(s.len()).max(4096);
    let fast = |s: &str| candidate.tokens(s, Mode::Fast);
    let balanced = |s: &str| candidate.tokens(s, Mode::Balanced);
    let middle = |s: &str| blocks.tokens::<4>(s, cap(s));
    let two = |s: &str| direct.tokens::<2, true, 32>(s, 2048);
    let four = |s: &str| direct.tokens::<2, true, 32>(s, 4096);
    let compact = |s: &str| quad.tokens::<2048>(s);
    let long = |s: &str| quad.tokens::<4096>(s);
    let short_block = |s: &str| if s.len() <= 128 { middle(s) } else { four(s) };
    assert!(matches!(kind, "light" | "exact"));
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
        ("stride", &|s| stride.tokens::<128>(s)),
        ("patch", &|s| patch.tokens::<128>(s)),
        ("flank", &|s| flank.tokens::<4096>(s)),
        ("quad2", &compact),
        ("quad4", &long),
        ("direct2", &two),
        ("direct4", &four),
        ("through128", &short_block),
        ("next_fast", &fast),
        ("blocks", &middle),
        ("next_balanced", &balanced),
        ("old_stride", &|s| old_stride.tokens::<128>(s)),
        ("old_direct", &|s| old_direct.tokens::<2, true, 32>(s, 4096)),
        ("old_patch", &|s| old_patch.tokens::<128>(s)),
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
            assert_eq!(candidate.estimate(s, Mode::Balanced).tokens, balanced(s));
            if s.len() <= 2048 {
                assert_eq!(two(s), four(s));
                assert_eq!(compact(s), long(s));
                assert_eq!(fast(s), count);
            }
        }
    });
}
