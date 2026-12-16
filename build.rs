//! Expand compact calibration data once, on the build host. The runtime
//! reads final costs directly and never parses or allocates model tables.
use std::{env, fs, path::PathBuf};

#[path = "src/groups.rs"]
mod groups;
#[path = "src/pairs.rs"]
mod pairs;
#[allow(dead_code)]
#[path = "src/scan.rs"]
mod scan;
#[path = "src/weights.rs"]
mod weights;

fn word(bytes: &[u8]) -> u16 {
    u16::from_le_bytes([bytes[0], bytes[1]])
}

fn main() {
    for path in [
        "groups.rs",
        "pairs.rs",
        "scan.rs",
        "weights.rs",
        "corrections.bin",
        "density.bin",
        "tiers.bin",
    ] {
        println!("cargo:rerun-if-changed=src/{path}");
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("missing Cargo output directory"));
    let profiles = weights::WEIGHTS.len();
    let mut rates = Vec::with_capacity(profiles * scan::EXPANDED);
    let classes: Vec<_> = (0..scan::EXPANDED).map(groups::coarse).collect();
    for row in &weights::WEIGHTS {
        rates.extend(classes.iter().map(|&id| row[id].to_le_bytes()));
    }
    // Sparse records contain one feature ID and one signed delta per profile.
    let deltas = include_bytes!("src/corrections.bin");
    let stride = 2 + profiles * 2;
    assert_eq!(deltas.len() % stride, 0);
    let mut previous = scan::FEATURES - 1;
    for row in deltas.chunks_exact(stride) {
        let id = word(row) as usize;
        assert!(id > previous && id < scan::EXPANDED);
        previous = id;
        for (family, delta) in row[2..].as_chunks::<2>().0.iter().enumerate() {
            let cell = &mut rates[family * scan::EXPANDED + id];
            let value = i16::from_le_bytes(*cell)
                .checked_add(word(delta) as i16)
                .expect("correction overflow");
            *cell = value.to_le_bytes();
        }
    }
    fs::write(out.join("rates.bin"), rates.as_flattened()).unwrap();

    // Tiny mode uses raw pairs from all 256 byte values, including partial
    // Unicode code points. Its own smoother was trained on the same windows.
    let (keys, table) = include_bytes!("src/density.bin").split_at(65536 * 2);
    assert_eq!(table.len() % profiles, 0);
    let mut dense = Vec::with_capacity(profiles * 65536);
    for row in table.chunks_exact(table.len() / profiles) {
        dense.extend(
            keys.as_chunks::<2>()
                .0
                .iter()
                .map(|key| row[word(key) as usize]),
        );
    }
    fs::write(out.join("density.bin"), dense).unwrap();
}
