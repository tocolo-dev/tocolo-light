//! Expand compact calibration data once, on the build host. The runtime
//! reads final costs directly and never parses or allocates model tables.
use std::{collections::HashMap, env, fs, path::PathBuf};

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
        "v2/runs.bin",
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

    // Deduplicate the 1.69 MiB Unicode repeated-scalar table into 16-scalar
    // pages (~392 KiB total, 4.3x smaller binary/RAM, O(1) runtime lookup).
    let runs = include_bytes!("src/v2/runs.bin");
    const SCALARS: usize = 0x10000 - 0x800 - 128 + 0xc00;
    const PAGE: usize = 16;
    assert_eq!(runs.len(), profiles * SCALARS);
    assert_eq!(SCALARS % PAGE, 0);
    let mut seen: HashMap<[u8; PAGE], u16> = HashMap::new();
    let mut pages = Vec::new();
    let mut index = Vec::with_capacity((runs.len() / PAGE) * 2);
    for &block in runs.as_chunks::<PAGE>().0 {
        let next = seen.len();
        let id = *seen.entry(block).or_insert_with(|| {
            pages.extend_from_slice(&block);
            u16::try_from(next).expect("runs page index overflow")
        });
        index.extend_from_slice(&id.to_le_bytes());
    }
    fs::write(out.join("runs_pages.bin"), &pages).unwrap();
    fs::write(out.join("runs_index.bin"), &index).unwrap();
}
