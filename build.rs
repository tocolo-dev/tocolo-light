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

// Ten modern frontier families (one per major provider/generation) used to
// derive the zero-disk-cost model-agnostic Universal profile (row 26).
const FRONTIER: [usize; 10] = [0, 3, 5, 6, 8, 11, 12, 15, 17, 21];

fn word(bytes: &[u8]) -> u16 {
    u16::from_le_bytes([bytes[0], bytes[1]])
}

fn u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Exact round-ties-even median of 10 integer values (pure integer arithmetic).
fn median10(mut vals: [i32; 10]) -> i32 {
    vals.sort_unstable();
    let sum = vals[4] + vals[5];
    let half = sum.div_euclid(2);
    if (sum & 1) != 0 && (half & 1) != 0 {
        half + 1
    } else {
        half
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_V2");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_V3");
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

    let has_v2 = env::var_os("CARGO_FEATURE_V2").is_some();
    let has_v3 = env::var_os("CARGO_FEATURE_V3").is_some();

    // Losslessly expand MST-encoded v2 tables (bit-exact with original raw layout).
    if has_v2 {
        println!("cargo:rerun-if-changed=src/v2/fast.bin");
        println!("cargo:rerun-if-changed=src/v2/context.bin");
        expand_v2("src/v2/fast.bin", &out.join("v2_fast.bin"), profiles);
        expand_v2("src/v2/context.bin", &out.join("v2_context.bin"), profiles);
    }

    // Deduplicate the 1.69 MiB Unicode repeated-scalar table into 16-scalar
    // pages (~392 KiB total, 4.3x smaller binary/RAM, O(1) runtime lookup).
    // When v3 is enabled, also append row 26 = element-wise frontier median.
    if has_v2 || has_v3 {
        let runs = include_bytes!("src/v2/runs.bin");
        const SCALARS: usize = 0x10000 - 0x800 - 128 + 0xc00;
        const PAGE: usize = 16;
        assert_eq!(runs.len(), profiles * SCALARS);
        assert_eq!(SCALARS % PAGE, 0);
        let mut seen: HashMap<[u8; PAGE], u16> = HashMap::new();
        let mut pages = Vec::new();
        let rows = profiles + usize::from(has_v3);
        let mut index = Vec::with_capacity((rows * SCALARS / PAGE) * 2);
        let mut push_block = |block: [u8; PAGE]| {
            let next = seen.len();
            let id = *seen.entry(block).or_insert_with(|| {
                pages.extend_from_slice(&block);
                u16::try_from(next).expect("runs page index overflow")
            });
            index.extend_from_slice(&id.to_le_bytes());
        };
        for &block in runs.as_chunks::<PAGE>().0 {
            push_block(block);
        }
        if has_v3 {
            let mut univ_runs = vec![0u8; SCALARS];
            for s in 0..SCALARS {
                let mut vals = [0i32; 10];
                for (k, &fi) in FRONTIER.iter().enumerate() {
                    vals[k] = i32::from(runs[fi * SCALARS + s]);
                }
                univ_runs[s] = median10(vals) as u8;
            }
            for &block in univ_runs.as_chunks::<PAGE>().0 {
                push_block(block);
            }
        }
        fs::write(out.join("runs_pages.bin"), &pages).unwrap();
        fs::write(out.join("runs_index.bin"), &index).unwrap();
    }

    // Expand unified all-26 (+ Universal row 26) Option A v3 parameter tables.
    if has_v3 {
        println!("cargo:rerun-if-changed=src/v3/shared.bin");
        println!("cargo:rerun-if-changed=src/v3/families.bin");
        // Emit compact repeat-rate table (27 rows x 256 i16 = 13.5 KiB) for embedded & whole runs.
        let mut repeat_all = Vec::with_capacity((profiles + 1) * 256 * 2);
        for fi in 0..profiles {
            for b in 0..256 {
                repeat_all.extend_from_slice(&rates[fi * scan::EXPANDED + scan::REPEAT + b]);
            }
        }
        for b in 0..256 {
            let mut vals = [0i32; 10];
            for (k, &fi) in FRONTIER.iter().enumerate() {
                vals[k] = i32::from(i16::from_le_bytes(
                    rates[fi * scan::EXPANDED + scan::REPEAT + b],
                ));
            }
            let med = median10(vals) as i16;
            repeat_all.extend_from_slice(&med.to_le_bytes());
        }
        fs::write(out.join("v3_repeat.bin"), &repeat_all).unwrap();
        expand_v3(&out, profiles);
    }
}

fn expand_v2(src_path: &str, dst_path: &std::path::Path, profiles: usize) {
    const PAIRS: usize = 1 << 16;
    const BUCKETS: usize = 1 << 17;
    let raw = fs::read(src_path).expect("missing v2 table");
    assert_eq!(&raw[..4], b"TLV2");
    assert_eq!(u32_le(&raw[4..8]), 1);
    let mut pos = 8;
    let op = &raw[pos..pos + profiles];
    pos += profiles;
    let pp = &raw[pos..pos + profiles];
    pos += profiles;
    let oc = &raw[pos..pos + profiles];
    pos += profiles;
    let pc = &raw[pos..pos + profiles];
    pos += profiles;
    let lo_bytes = &raw[pos..pos + profiles * PAIRS];
    pos += profiles * PAIRS;
    let hi_bytes = &raw[pos..pos + profiles * PAIRS];
    pos += profiles * PAIRS;
    let ctx_bytes = &raw[pos..pos + profiles * BUCKETS];
    pos += profiles * BUCKETS;
    assert_eq!(pos, raw.len());

    let mut pairs = vec![vec![0i16; PAIRS]; profiles];
    for (slot_i, &fam_u8) in op.iter().enumerate() {
        let fam = usize::from(fam_u8);
        let par = pp[fam];
        let lo = &lo_bytes[slot_i * PAIRS..(slot_i + 1) * PAIRS];
        let hi = &hi_bytes[slot_i * PAIRS..(slot_i + 1) * PAIRS];
        if par == 255 {
            for i in 0..PAIRS {
                pairs[fam][i] = i16::from_le_bytes([lo[i], hi[i]]);
            }
        } else {
            let prev = pairs[usize::from(par)].clone();
            for i in 0..PAIRS {
                let d = i16::from_le_bytes([lo[i], hi[i]]);
                pairs[fam][i] = prev[i].wrapping_add(d);
            }
        }
    }

    let mut ctx = vec![vec![0u8; BUCKETS]; profiles];
    for (slot_i, &fam_u8) in oc.iter().enumerate() {
        let fam = usize::from(fam_u8);
        let par = pc[fam];
        let ch = &ctx_bytes[slot_i * BUCKETS..(slot_i + 1) * BUCKETS];
        if par == 255 {
            ctx[fam].copy_from_slice(ch);
        } else {
            let prev = ctx[usize::from(par)].clone();
            for i in 0..BUCKETS {
                ctx[fam][i] = prev[i].wrapping_add(ch[i]);
            }
        }
    }

    let mut out = Vec::with_capacity(profiles * (PAIRS * 2 + BUCKETS));
    for row in &pairs {
        for &v in row {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    for row in &ctx {
        out.extend_from_slice(row);
    }
    fs::write(dst_path, &out).unwrap();
}

fn expand_v3(out: &std::path::Path, profiles: usize) {
    const PAIRS: usize = 1 << 16;
    let shared = fs::read("src/v3/shared.bin").expect("missing src/v3/shared.bin");
    assert_eq!(&shared[..4], b"TLV3");
    assert_eq!(u32_le(&shared[4..8]), 3);
    let s4 = u32_le(&shared[8..12]) as usize;
    let s3 = u32_le(&shared[12..16]) as usize;
    let sw = u32_le(&shared[16..20]) as usize;
    assert_eq!(u32_le(&shared[20..24]), 0);
    assert_eq!((s4, s3, sw), (1 << 16, 1 << 15, 1 << 17));
    let mut pos = 24;
    let four_tags = &shared[pos..pos + s4];
    pos += s4;
    let tri_tags = &shared[pos..pos + s3];
    pos += s3;
    let word_tags = &shared[pos..pos + sw * 3];
    pos += sw * 3;
    assert_eq!(pos, shared.len());
    fs::write(out.join("v3_four_tags.bin"), four_tags).unwrap();
    fs::write(out.join("v3_tri_tags.bin"), tri_tags).unwrap();
    fs::write(out.join("v3_word_tags.bin"), word_tags).unwrap();

    let fam_raw = fs::read("src/v3/families.bin").expect("missing src/v3/families.bin");
    assert_eq!(&fam_raw[..4], b"TLV3");
    assert_eq!(u32_le(&fam_raw[4..8]), 3);
    assert_eq!(u32_le(&fam_raw[8..12]) as usize, profiles);
    assert_eq!(u32_le(&fam_raw[12..16]) as usize, s4);
    assert_eq!(u32_le(&fam_raw[16..20]) as usize, s3);
    assert_eq!(u32_le(&fam_raw[20..24]) as usize, sw);
    let mut fpos = 24;
    let order_p = &fam_raw[fpos..fpos + profiles];
    fpos += profiles;
    let parent_p = &fam_raw[fpos..fpos + profiles];
    fpos += profiles;
    let order_w = &fam_raw[fpos..fpos + profiles];
    fpos += profiles;
    let parent_w = &fam_raw[fpos..fpos + profiles];
    fpos += profiles;

    let decode_mst = |enc: &[u8], stride: usize, order: &[u8], parent: &[u8]| -> Vec<Vec<u8>> {
        let mut out_rows = vec![vec![0u8; stride]; profiles];
        for (slot_i, &fam_u8) in order.iter().enumerate() {
            let fam = usize::from(fam_u8);
            let par = parent[fam];
            let chunk = &enc[slot_i * stride..(slot_i + 1) * stride];
            if par == 255 {
                out_rows[fam].copy_from_slice(chunk);
            } else {
                let prev = out_rows[usize::from(par)].clone();
                for (dst, (&pv, &dv)) in out_rows[fam].iter_mut().zip(prev.iter().zip(chunk)) {
                    *dst = pv.wrapping_add(dv);
                }
            }
        }
        out_rows
    };

    let p_bytes = profiles * PAIRS;
    let f_bytes = profiles * s4;
    let t_bytes = profiles * s3;
    let w_stride = sw / 2;
    let w_bytes = profiles * w_stride;
    let pairs = decode_mst(&fam_raw[fpos..fpos + p_bytes], PAIRS, order_p, parent_p);
    fpos += p_bytes;
    let fours = decode_mst(&fam_raw[fpos..fpos + f_bytes], s4, order_p, parent_p);
    fpos += f_bytes;
    let tris = decode_mst(&fam_raw[fpos..fpos + t_bytes], s3, order_p, parent_p);
    fpos += t_bytes;

    // Decode per-nibble MST deltas for Words128K (2 x 4-bit counts per byte).
    let w_enc = &fam_raw[fpos..fpos + w_bytes];
    fpos += w_bytes;
    assert_eq!(fpos, fam_raw.len());
    let mut words = vec![vec![0u8; w_stride]; profiles];
    for (slot_i, &fam_u8) in order_w.iter().enumerate() {
        let fam = usize::from(fam_u8);
        let par = parent_w[fam];
        let chunk = &w_enc[slot_i * w_stride..(slot_i + 1) * w_stride];
        if par == 255 {
            words[fam].copy_from_slice(chunk);
        } else {
            let prev = words[usize::from(par)].clone();
            for (dst, (&pv, &dv)) in words[fam].iter_mut().zip(prev.iter().zip(chunk)) {
                let lo = (pv & 0xf).wrapping_add(dv & 0xf) & 0xf;
                let hi = ((pv >> 4).wrapping_add(dv >> 4)) & 0xf;
                *dst = lo | (hi << 4);
            }
        }
    }

    // Lay out Pair(64K) + Four(64K) contiguously per family (128 KiB/fam) for L2 locality.
    let mut fams = Vec::with_capacity((profiles + 1) * (PAIRS + s4));
    for fi in 0..profiles {
        fams.extend_from_slice(&pairs[fi]);
        fams.extend_from_slice(&fours[fi]);
    }
    let mut u_pairs = vec![0u8; PAIRS];
    for i in 0..PAIRS {
        let mut vals = [0i32; 10];
        for (k, &fi) in FRONTIER.iter().enumerate() {
            vals[k] = i32::from(pairs[fi][i]);
        }
        u_pairs[i] = median10(vals).clamp(0, 255) as u8;
    }
    let mut u_fours = vec![0u8; s4];
    for i in 0..s4 {
        let mut vals = [0i32; 10];
        for (k, &fi) in FRONTIER.iter().enumerate() {
            vals[k] = i32::from(fours[fi][i] as i8);
        }
        u_fours[i] = (median10(vals).clamp(-128, 127) as i8) as u8;
    }
    fams.extend_from_slice(&u_pairs);
    fams.extend_from_slice(&u_fours);
    fs::write(out.join("v3_fams.bin"), &fams).unwrap();

    // Lay out ShortTri32 (32 KiB/fam) + Universal row 26.
    let mut tris_all = Vec::with_capacity((profiles + 1) * s3);
    for row in &tris {
        tris_all.extend_from_slice(row);
    }
    let mut u_tris = vec![0u8; s3];
    for i in 0..s3 {
        let mut vals = [0i32; 10];
        for (k, &fi) in FRONTIER.iter().enumerate() {
            vals[k] = i32::from(tris[fi][i] as i8);
        }
        u_tris[i] = (median10(vals).clamp(-128, 127) as i8) as u8;
    }
    tris_all.extend_from_slice(&u_tris);
    fs::write(out.join("v3_tris.bin"), &tris_all).unwrap();

    // Lay out Words128K (64 KiB/fam) + Universal row 26 (populated when >= 8/10 frontier agree).
    let mut words_all = Vec::with_capacity((profiles + 1) * w_stride);
    for row in &words {
        words_all.extend_from_slice(row);
    }
    let mut u_words = vec![0u8; w_stride];
    for slot in 0..sw {
        let mut active = [0u8; 10];
        let mut nz = 0usize;
        for &fi in &FRONTIER {
            let v = (words[fi][slot >> 1] >> (4 * (slot & 1))) & 0xf;
            if v != 0 {
                active[nz] = v;
                nz += 1;
            }
        }
        if nz >= 8 {
            active[..nz].sort_unstable();
            let med = active[nz / 2];
            u_words[slot >> 1] |= med << (4 * (slot & 1));
        }
    }
    words_all.extend_from_slice(&u_words);
    fs::write(out.join("v3_words.bin"), &words_all).unwrap();
}
