//! Same routed requests in two orders with all weights resident.
#![forbid(unsafe_code)]
mod metered;
mod routing;

use metered::Operation;
use std::{fs, path::Path};
use tocolo_light::v2::{Estimator, Mode, boundary::Boundary, stride::Triples};

struct Tables {
    base: Estimator,
    data: [Vec<u8>; 4],
}

impl Tables {
    fn load(family: &str) -> Self {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let base = Estimator::new(family).unwrap();
        assert_eq!(base.family().name(), family);
        let data = ["stride3", "direct8", "corrected8", "paired"]
            .map(|name| fs::read(dir.join(format!("{name}-{family}.bin"))).unwrap());
        Self { base, data }
    }
}

struct Models<'a> {
    fast: Estimator,
    balanced: Estimator,
    stride: Triples<'a>,
    direct: Boundary<'a, 0, 1, { 1 << 24 }, 1>,
    corrected: Boundary<'a, { 1 << 20 }, 1, { 1 << 24 }, 1>,
    paired: Boundary<'a, { 1 << 20 }, 1>,
}

fn main() {
    let mut args = std::env::args().skip(1);
    let config = args.next().unwrap();
    let mut fields = config.split(',');
    let order = fields.next().unwrap();
    let requests: usize = fields.next().unwrap().parse().unwrap();
    let tables: Vec<_> = fields.map(Tables::load).collect();
    let models: Vec<_> = tables
        .iter()
        .map(|entry| {
            let [s, d, c, p] = &entry.data;
            Models {
                fast: entry.base.with_mode(Mode::Fast),
                balanced: entry.base,
                stride: Triples::new(entry.base, s),
                direct: Boundary::new(entry.base, d),
                corrected: Boundary::new(entry.base, c),
                paired: Boundary::new(entry.base, p),
            }
        })
        .collect();
    let select = routing::selector(order, requests, &models);
    let cap = |s: &str| Mode::Balanced.payload(s.len()).max(4096);
    let ops: &[Operation] = &[
        // The same single-family scorer in both text orders isolates the
        // cost of reordering inputs without a change of scoring tables.
        ("fixed_o200k", &|s| {
            models[0].corrected.tokens::<2, true, 64>(s, cap(s))
        }),
        ("fast", &|s| select().fast.tokens(s)),
        ("balanced", &|s| select().balanced.tokens(s)),
        ("stride3", &|s| select().stride.tokens::<128>(s)),
        ("direct_auto", &|s| {
            select().direct.tokens::<2, true, 64>(s, cap(s))
        }),
        ("corrected_auto", &|s| {
            select().corrected.tokens::<2, true, 64>(s, cap(s))
        }),
        ("paired", &|s| {
            select().paired.tokens::<2, true, 16>(s, 4096)
        }),
    ];
    metered::serve(args, ops, |texts| assert_eq!(texts.len(), requests));
}
