//! Compare independent and common correction tables on identical requests.
#![forbid(unsafe_code)]
mod metered;
mod routing;

use metered::Operation;
use std::{fs, path::Path};
use tocolo_light::v2::{Estimator, Mode, boundary::Boundary};

type Scorer<'a, const N: usize> = Boundary<'a, N, 1, { 1 << 24 }, 1>;
type Corrected<'a> = Scorer<'a, { 1 << 20 }>;

struct Models<'a> {
    fast: Estimator,
    balanced: Estimator,
    direct: Scorer<'a, 0>,
    corrected: Corrected<'a>,
    averaged: Corrected<'a>,
    shared: Corrected<'a>,
    copied: Corrected<'a>,
    small16: Scorer<'a, { 1 << 16 }>,
    small18: Scorer<'a, { 1 << 18 }>,
}

fn main() {
    let mut args = std::env::args().skip(1);
    let cfg = args.next().unwrap();
    let mut fields = cfg.split(',');
    let order = fields.next().unwrap();
    let n = fields.next().unwrap().parse().unwrap();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let common = fs::read(dir.join("shared-context.bin")).unwrap();
    let tables: Vec<_> = fields
        .map(|family| {
            let base = Estimator::new(family).unwrap();
            assert_eq!(base.family().name(), family);
            let data = ["direct8", "corrected8", "shared", "small16", "small18"]
                .map(|kind| fs::read(dir.join(format!("{kind}-{family}.bin"))).unwrap());
            (base, data, common.clone())
        })
        .collect();
    let models: Vec<_> = tables
        .iter()
        .map(|&(base, ref weights, ref copy)| {
            let [direct, corrected, rates, small16, small18] = weights;
            assert_ne!(copy.as_ptr(), common.as_ptr());
            Models {
                fast: base.with_mode(Mode::Fast),
                balanced: base,
                direct: Scorer::new(base, direct),
                corrected: Scorer::new(base, corrected),
                // Hold the original rates fixed to isolate the benefit of refitting.
                averaged: Scorer::from_parts(base, &corrected[..1 << 24], &common),
                // Same rates and same correction values. Only their location changes.
                shared: Scorer::from_parts(base, rates, &common),
                copied: Scorer::from_parts(base, rates, copy),
                small16: Scorer::new(base, small16),
                small18: Scorer::new(base, small18),
            }
        })
        .collect();
    let select = routing::selector(order, n, &models);
    let cap = |s: &str| Mode::Balanced.payload(s.len()).max(4096);
    let ops: &[Operation] = &[
        ("fixed_o200k", &|s| {
            models[0].corrected.tokens::<2, true, 64>(s, cap(s))
        }),
        ("fast", &|s| select().fast.tokens(s)),
        ("balanced", &|s| select().balanced.tokens(s)),
        ("direct_auto", &|s| {
            select().direct.tokens::<2, true, 64>(s, cap(s))
        }),
        ("corrected_auto", &|s| {
            select().corrected.tokens::<2, true, 64>(s, cap(s))
        }),
        ("averaged", &|s| {
            select().averaged.tokens::<2, true, 64>(s, cap(s))
        }),
        ("shared", &|s| {
            select().shared.tokens::<2, true, 64>(s, cap(s))
        }),
        ("copied", &|s| {
            select().copied.tokens::<2, true, 64>(s, cap(s))
        }),
        ("small16", &|s| {
            select().small16.tokens::<2, true, 64>(s, cap(s))
        }),
        ("small18", &|s| {
            select().small18.tokens::<2, true, 64>(s, cap(s))
        }),
    ];
    metered::serve(args, ops, |texts| assert_eq!(texts.len(), n));
}
