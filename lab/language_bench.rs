//! Compare training coverage, byte alignment and short-text policies in isolation.
#![forbid(unsafe_code)]
mod metered;

use metered::Operation;
use std::{fs, path::Path};
use tocolo_light::v2::{Estimator, Mode, boundary::Boundary, stride::Triples};

type Direct<'a> = Boundary<'a, 0, 1, { 1 << 24 }, 1>;
type Corrected<'a> = Boundary<'a, { 1 << 20 }, 1, { 1 << 24 }, 1>;

fn main() {
    let mut args = std::env::args().skip(1).peekable();
    let base = Estimator::new(&args.next().unwrap()).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let load = |key| fs::read(dir.join(format!("{key}-{family}.bin"))).unwrap();
    let data = [
        "stride3",
        "direct8",
        "corrected8",
        "wide-stride",
        "wide-direct",
        "wide-corrected",
        "dual-direct",
        "dual-corrected",
    ]
    .map(load);
    let stride = Triples::new(base, &data[0]);
    let direct = Direct::new(base, &data[1]);
    let corrected = Corrected::new(base, &data[2]);
    let wider = Triples::new(base, &data[3]);
    let broad = Direct::new(base, &data[4]);
    let adjusted = Corrected::new(base, &data[5]);
    let dual = Direct::new(base, &data[6]);
    let dual_c = Corrected::new(base, &data[7]);
    let cap = |s: &str| Mode::Balanced.payload(s.len()).max(4096);
    let ops: &[Operation] = &[
        ("bytes4", &|s| s.len().div_ceil(4) as u64),
        ("chars4", &|s| s.chars().count().div_ceil(4) as u64),
        ("fast", &|s| base.with_mode(Mode::Fast).tokens(s)),
        ("balanced", &|s| base.tokens(s)),
        ("stride3", &|s| stride.tokens::<128>(s)),
        ("direct", &|s| direct.tokens::<2, true, 64>(s, cap(s))),
        ("corrected", &|s| corrected.tokens::<2, true, 64>(s, cap(s))),
        ("old_overlap", &|s| corrected.overlap::<4096>(s)),
        ("wide_stride", &|s| wider.tokens::<128>(s)),
        ("wide_direct", &|s| broad.tokens::<2, true, 64>(s, cap(s))),
        ("wide_corrected", &|s| {
            adjusted.tokens::<2, true, 64>(s, cap(s))
        }),
        ("dual_direct", &|s| dual.tokens::<2, true, 64>(s, cap(s))),
        ("dual_corrected", &|s| {
            dual_c.tokens::<2, true, 64>(s, cap(s))
        }),
        ("overlap_direct", &|s| dual.overlap::<4096>(s)),
        ("overlap_corrected", &|s| dual_c.overlap::<4096>(s)),
        ("overlap_short", &|s| dual_c.overlap::<256>(s)),
        ("hybrid", &|s| {
            if s.len() <= 256 {
                dual_c.overlap::<256>(s)
            } else {
                dual.tokens::<2, true, 64>(s, cap(s))
            }
        }),
    ];
    if args.peek().is_some_and(|s| s == "--stdin") {
        use std::io::Read;
        let mut s = String::new();
        if std::io::stdin().read_to_string(&mut s).is_err() {
            eprintln!("Expected UTF-8 on standard input");
            std::process::exit(2);
        }
        let counts: serde_json::Map<_, _> = ops
            .iter()
            .map(|(k, f)| ((*k).to_string(), serde_json::json!(f(&s))))
            .collect();
        let n = s.len();
        let result = serde_json::json!({
            "quality":"estimate","family":family,"total_bytes":n,"raw_text_counts":counts,
            "sampled":{
                "fast":n>2048,"balanced":n>Mode::Balanced.payload(n),
                "stride3_and_wide_stride":n.div_ceil(3)>1026,
                "boundary_methods":n.saturating_sub(3)/2>cap(&s)/2
            }
        });
        println!("{result:#}");
        return;
    }
    metered::serve(args, ops, |data| {
        for s in data {
            let d = dual.tokens::<2, true, 64>(s, cap(s));
            let c = dual_c.tokens::<2, true, 64>(s, cap(s));
            if s.len() > 4096 {
                assert_eq!(dual.overlap::<4096>(s), d);
                assert_eq!(dual_c.overlap::<4096>(s), c);
            }
            if s.len() > 256 {
                assert_eq!(dual_c.overlap::<256>(s), c);
            } else {
                assert_eq!(dual_c.overlap::<4096>(s), dual_c.overlap::<256>(s));
            }
        }
    });
}
