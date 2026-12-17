//! Measure caller dispatch, exact single-document splits and independent batches.
#![forbid(unsafe_code)]
#[allow(dead_code)]
mod metered;

use rayon::{ThreadPool, ThreadPoolBuilder, prelude::*};
use std::{fs, path::Path};
use tocolo_light::v2::{Estimator, Mode, boundary::Boundary};

fn exercise<const N: usize>(
    pool: &ThreadPool,
    lanes: usize,
    size: usize,
    data: &[String],
    weights: &[u8],
) {
    let scorer = Boundary::<N, 1, { 1 << 24 }, 1>::new(Estimator::default(), weights);
    let one =
        |s: &String| scorer.tokens::<2, true, 64>(s, Mode::Balanced.payload(s.len()).max(4096));
    let sequential = |rows: &[String]| rows.iter().map(one).sum::<u64>();
    let parallel = |rows: &[String]| {
        if size == 1 {
            scorer.partitioned(&rows[0], lanes, |lane| {
                pool.install(|| (0..lanes).into_par_iter().map(lane).sum())
            })
        } else {
            // Split into a few more groups than workers to limit scheduler
            // overhead but let another worker help with a long sub-batch.
            let chunk = size.div_ceil(lanes * 4);
            pool.install(|| rows.par_chunks(chunk).map(sequential).sum::<u64>())
        }
    };
    let dispatch = |rows: &[String]| pool.install(|| sequential(rows));
    assert!(data.len().is_multiple_of(size));
    let batches = data.chunks_exact(size).collect::<Vec<_>>();
    let ops: &[metered::Method<[String]>] = &[
        ("serial", &sequential),
        ("parallel", &parallel),
        ("dispatch", &dispatch),
    ];
    metered::serve_inputs(
        &batches,
        |b| *b,
        ops,
        |items| {
            // Every input has the same arithmetic, independent of thread count.
            for batch in items {
                assert_eq!(parallel(batch), sequential(batch));
            }
        },
    );
}

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let pieces = spec.split(':').collect::<Vec<_>>();
    let [method, size, threads, caller] = pieces.as_slice() else {
        panic!("Bad benchmark spec");
    };
    let lanes: usize = threads.parse().unwrap();
    let batch: usize = size.parse().unwrap();
    let data: Vec<String> =
        serde_json::from_slice(&fs::read(args.next().unwrap()).unwrap()).unwrap();
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let weights = fs::read(folder.join(format!("{method}8-o200k.bin"))).unwrap();
    let pool = ThreadPoolBuilder::new().num_threads(lanes).build().unwrap();
    let run = || match *method {
        "direct" => exercise::<0>(&pool, lanes, batch, &data, &weights),
        "corrected" => exercise::<{ 1 << 20 }>(&pool, lanes, batch, &data, &weights),
        _ => panic!("Unknown method"),
    };
    match *caller {
        "outside" => run(),
        "inside" => pool.install(run),
        _ => panic!("Unknown caller"),
    }
}
