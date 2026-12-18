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
    if env::var_os("CARGO_FEATURE_V2").is_some() || env::var_os("CARGO_FEATURE_V3").is_some() {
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

    // Expand unified all-26 v3 parameter tables once on the build host.
    if env::var_os("CARGO_FEATURE_V3").is_some() {
        println!("cargo:rerun-if-changed=src/v3/shared.bin");
        println!("cargo:rerun-if-changed=src/v3/families.bin");
        expand_v3(&out, profiles);
    }
}

fn u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn expand_v3(out: &std::path::Path, profiles: usize) {
    let shared = fs::read("src/v3/shared.bin").expect("missing src/v3/shared.bin");
    assert_eq!(&shared[..4], b"TLV3");
    assert_eq!(u32_le(&shared[4..8]), 2);
    let s3 = u32_le(&shared[8..12]) as usize;
    let s4 = u32_le(&shared[12..16]) as usize;
    let s6 = u32_le(&shared[16..20]) as usize;
    let rank6 = u32_le(&shared[20..24]) as usize;
    assert_eq!((s3, s4, s6, rank6), (1 << 17, 1 << 17, 1 << 20, 5));
    let mut pos = 24;
    let t3 = &shared[pos..pos + s3];
    pos += s3;
    let t4 = &shared[pos..pos + s4];
    pos += s4;
    let t6 = &shared[pos..pos + s6];
    pos += s6;
    let u1 = &shared[pos..pos + s6];
    pos += s6;
    let u2 = &shared[pos..pos + s6];
    pos += s6;
    let u3 = &shared[pos..pos + s6];
    pos += s6;
    let u4 = &shared[pos..pos + s6];
    pos += s6;
    let u5 = &shared[pos..pos + s6];
    pos += s6;
    assert_eq!(pos, shared.len());

    // Bit-pack [tag:8, u1:6, u2:5, u3:5, u4:4, u5:4] into ONE aligned u32 per 6-byte slot.
    let mut six = Vec::with_capacity(s6 * 4);
    for i in 0..s6 {
        let q1 = u1[i] as i8;
        let q2 = u2[i] as i8;
        let q3 = u3[i] as i8;
        let q4 = u4[i] as i8;
        let q5 = u5[i] as i8;
        assert!((-31..=31).contains(&q1));
        assert!((-15..=15).contains(&q2));
        assert!((-15..=15).contains(&q3));
        assert!((-7..=7).contains(&q4));
        assert!((-7..=7).contains(&q5));
        let word = u32::from(t6[i])
            | ((u32::from(u1[i]) & 0x3f) << 8)
            | ((u32::from(u2[i]) & 0x1f) << 14)
            | ((u32::from(u3[i]) & 0x1f) << 19)
            | ((u32::from(u4[i]) & 0x0f) << 24)
            | ((u32::from(u5[i]) & 0x0f) << 28);
        six.extend_from_slice(&word.to_le_bytes());
    }
    fs::write(out.join("v3_tri_tags.bin"), t3).unwrap();
    fs::write(out.join("v3_four_tags.bin"), t4).unwrap();
    fs::write(out.join("v3_six.bin"), &six).unwrap();

    // Decode MST parent-delta encoded per-family Pair(64K), Tri(128K), Four(128K)
    // and lay them out contiguously per family (320 KiB/fam) for cache locality.
    let fam_raw = fs::read("src/v3/families.bin").expect("missing src/v3/families.bin");
    assert_eq!(&fam_raw[..4], b"TLV3");
    assert_eq!(u32_le(&fam_raw[4..8]), 2);
    assert_eq!(u32_le(&fam_raw[8..12]) as usize, profiles);
    assert_eq!(u32_le(&fam_raw[12..16]) as usize, s3);
    assert_eq!(u32_le(&fam_raw[16..20]) as usize, s4);
    assert_eq!(u32_le(&fam_raw[20..24]) as usize, rank6);
    let mut fpos = 24;
    let m6 = &fam_raw[fpos..fpos + profiles * rank6 * 2];
    fpos += profiles * rank6 * 2;
    let order = &fam_raw[fpos..fpos + profiles];
    fpos += profiles;
    let parent = &fam_raw[fpos..fpos + profiles];
    fpos += profiles;

    const PAIRS: usize = 1 << 16;
    let decode_mst = |enc: &[u8], stride: usize| -> Vec<Vec<u8>> {
        let mut out_rows = vec![vec![0u8; stride]; profiles];
        for (slot_i, &fam_u8) in order.iter().enumerate() {
            let fam = usize::from(fam_u8);
            let par = parent[fam];
            let chunk = &enc[slot_i * stride..(slot_i + 1) * stride];
            if par == 255 {
                out_rows[fam].copy_from_slice(chunk);
            } else {
                let p_row = out_rows[usize::from(par)].clone();
                for (dst, (&pv, &dv)) in out_rows[fam].iter_mut().zip(p_row.iter().zip(chunk)) {
                    *dst = pv.wrapping_add(dv);
                }
            }
        }
        out_rows
    };

    let p_bytes = profiles * PAIRS;
    let t_bytes = profiles * s3;
    let f_bytes = profiles * s4;
    let pairs = decode_mst(&fam_raw[fpos..fpos + p_bytes], PAIRS);
    fpos += p_bytes;
    let tris = decode_mst(&fam_raw[fpos..fpos + t_bytes], s3);
    fpos += t_bytes;
    let fours = decode_mst(&fam_raw[fpos..fpos + f_bytes], s4);
    fpos += f_bytes;
    assert_eq!(fpos, fam_raw.len());

    let fam_stride = PAIRS + s3 + s4;
    let mut fams = Vec::with_capacity(profiles * fam_stride);
    for fi in 0..profiles {
        fams.extend_from_slice(&pairs[fi]);
        fams.extend_from_slice(&tris[fi]);
        fams.extend_from_slice(&fours[fi]);
    }
    fs::write(out.join("v3_m6.bin"), m6).unwrap();
    fs::write(out.join("v3_fams.bin"), &fams).unwrap();
}
