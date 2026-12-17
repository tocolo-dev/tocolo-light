//! Small two-byte tables across many pre-resolved families.
#![forbid(unsafe_code)]
mod metered;
mod routing;

use metered::Operation;
use std::{fs, path::Path};
use tocolo_light::v2::{Estimator, Mode, boundary::Boundary, stride::Triples};

type Pairs<'a, const N: usize> = Boundary<'a, N, 1, 65536, 1>;
type Full<'a, const N: usize> = Boundary<'a, N, 1, { 1 << 24 }, 1>;

struct Family<'a> {
    base: Estimator,
    stride: Triples<'a>,
    direct: Full<'a, 0>,
    corrected: Full<'a, { 1 << 20 }>,
    pairs: Pairs<'a, 0>,
    pooled: Pairs<'a, { 1 << 20 }>,
    compact: Pairs<'a, { 1 << 18 }>,
    split: Triples<'a, 262144, 131072>,
}

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let mut fields = spec.split(',');
    let order = fields.next().unwrap();
    let n = fields.next().unwrap().parse().unwrap();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let shared = fs::read(dir.join("compact-context.bin")).unwrap();
    let tables: Vec<_> = fields
        .map(|family| {
            let base = Estimator::new(family).unwrap();
            assert_eq!(base.family().name(), family);
            let weights = [
                "stride3",
                "direct8",
                "corrected8",
                "pairs",
                "pooled",
                "compact",
                "split",
            ]
            .map(|name| fs::read(dir.join(format!("{name}-{family}.bin"))).unwrap());
            (base, weights)
        })
        .collect();
    let models: Vec<_> = tables
        .iter()
        .map(|&(base, ref weights)| Family {
            base,
            stride: Triples::new(base, &weights[0]),
            direct: Full::new(base, &weights[1]),
            corrected: Full::new(base, &weights[2]),
            pairs: Pairs::new(base, &weights[3]),
            pooled: Pairs::from_parts(base, &weights[4], &shared),
            compact: Pairs::new(base, &weights[5]),
            split: Triples::from_bytes(base, &weights[6]),
        })
        .collect();
    let pick = routing::selector(order, n, &models);
    let cap = |s: &str| Mode::Balanced.payload(s.len()).max(4096);
    let ops: &[Operation] = &[
        ("fixed_o200k", &|s| {
            models[0].corrected.tokens::<2, true, 64>(s, cap(s))
        }),
        ("fast", &|s| pick().base.with_mode(Mode::Fast).tokens(s)),
        ("balanced", &|s| pick().base.tokens(s)),
        ("stride3", &|s| pick().stride.tokens::<128>(s)),
        ("direct_auto", &|s| {
            pick().direct.tokens::<2, true, 64>(s, cap(s))
        }),
        ("corrected_auto", &|s| {
            pick().corrected.tokens::<2, true, 64>(s, cap(s))
        }),
        ("pairs", &|s| pick().pairs.tokens::<2, true, 64>(s, cap(s))),
        ("pooled", &|s| {
            pick().pooled.tokens::<2, true, 64>(s, cap(s))
        }),
        ("compact", &|s| {
            pick().compact.tokens::<2, true, 64>(s, cap(s))
        }),
        ("split", &|s| pick().split.tokens::<128>(s)),
    ];
    metered::serve(args, ops, |texts| assert_eq!(texts.len(), n));
}
