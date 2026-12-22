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
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_V3");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_UNIVERSAL_ONLY");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_UNIVERSAL_SLIM");
    for path in [
        "groups.rs",
        "pairs.rs",
        "scan.rs",
        "weights.rs",
        "corrections.bin",
        "density.bin",
        "tiers.bin",
        "runs.bin",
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

    let has_v3 = env::var_os("CARGO_FEATURE_V3").is_some();
    let has_univ_only = !has_v3 && env::var_os("CARGO_FEATURE_UNIVERSAL_ONLY").is_some();
    let is_slim = !has_v3 && env::var_os("CARGO_FEATURE_UNIVERSAL_SLIM").is_some();

    // Unpack pre-paged TLR1 Unicode repeated-scalar table (all 27 rows under `v3`,
    // or a single ~20 KiB Universal row under `universal-only`).
    if has_v3 || has_univ_only {
        let blob = include_bytes!("src/runs.bin");
        const SCALARS: usize = 0x10000 - 0x800 - 128 + 0xc00;
        const PAGE: usize = 16;
        assert_eq!(&blob[..4], b"TLR1");
        let rows = u32_le(&blob[4..8]) as usize;
        let page = u32_le(&blob[8..12]) as usize;
        let npages = u32_le(&blob[12..16]) as usize;
        assert_eq!((rows, page), (profiles + 1, PAGE));
        let p_start = 16;
        let p_end = p_start + npages * PAGE;
        let pages = &blob[p_start..p_end];
        let index = &blob[p_end..];
        let pages_per_row = SCALARS / PAGE;
        assert_eq!(index.len(), rows * pages_per_row * 2);
        if has_v3 {
            fs::write(out.join("runs_pages.bin"), pages).unwrap();
            fs::write(out.join("runs_index.bin"), index).unwrap();
        } else {
            // Re-compact only row 26 (Universal) for sub-1 MiB edge builds.
            let u_start = profiles * pages_per_row * 2;
            let u_index_raw = &index[u_start..u_start + pages_per_row * 2];
            let mut remap: HashMap<u16, u16> = HashMap::new();
            let mut u_pages = Vec::new();
            let mut u_index = Vec::with_capacity(pages_per_row * 2);
            for slot in u_index_raw.as_chunks::<2>().0 {
                let old_id = word(slot);
                let next_id = remap.len();
                let new_id = *remap.entry(old_id).or_insert_with(|| {
                    let off = usize::from(old_id) * PAGE;
                    u_pages.extend_from_slice(&pages[off..off + PAGE]);
                    u16::try_from(next_id).expect("universal runs page overflow")
                });
                u_index.extend_from_slice(&new_id.to_le_bytes());
            }
            fs::write(out.join("runs_pages.bin"), &u_pages).unwrap();
            fs::write(out.join("runs_index.bin"), &u_index).unwrap();
        }
    }

    // Expand unified Option A v3 parameter tables (all 27 rows under `v3`,
    // or single Universal row under `universal-only`).
    if has_v3 || has_univ_only {
        println!("cargo:rerun-if-changed=src/v3/shared.bin");
        println!("cargo:rerun-if-changed=src/v3/families.bin");
        let mut repeat_all = Vec::with_capacity(if has_v3 { (profiles + 1) * 512 } else { 512 });
        if has_v3 {
            for fi in 0..profiles {
                for b in 0..256 {
                    repeat_all.extend_from_slice(&rates[fi * scan::EXPANDED + scan::REPEAT + b]);
                }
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
        expand_v3(&out, profiles, has_v3, is_slim);
    }
}

fn expand_v3(out: &std::path::Path, profiles: usize, all_families: bool, is_slim: bool) {
    const PAIRS: usize = 1 << 16;
    let shared = fs::read("src/v3/shared.bin").expect("missing src/v3/shared.bin");
    assert_eq!(&shared[..4], b"TLV3");
    assert_eq!(u32_le(&shared[4..8]), 4);
    let s4 = u32_le(&shared[8..12]) as usize;
    let s3 = u32_le(&shared[12..16]) as usize;
    let sw = u32_le(&shared[16..20]) as usize;
    assert_eq!(u32_le(&shared[20..24]), 4);
    assert_eq!((s4, s3, sw), (1 << 16, 1 << 15, 1 << 17));
    let mut pos = 24;
    let four_tags = &shared[pos..pos + s4];
    pos += s4;
    let tri_tags = &shared[pos..pos + s3];
    pos += s3;
    let word_tags13 = &shared[pos..pos + sw * 2];
    pos += sw * 2;
    assert_eq!(pos, shared.len());
    fs::write(out.join("v3_four_tags.bin"), four_tags).unwrap();
    if !is_slim {
        fs::write(out.join("v3_tri_tags.bin"), tri_tags).unwrap();
    }

    let fam_raw = fs::read("src/v3/families.bin").expect("missing src/v3/families.bin");
    assert_eq!(&fam_raw[..4], b"TLV3");
    assert_eq!(u32_le(&fam_raw[4..8]), 4);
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

    // Derive Universal row 26 Pair2, Four64, and ShortTri32 tables.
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
    let mut u_tris = vec![0u8; s3];
    for i in 0..s3 {
        let mut vals = [0i32; 10];
        for (k, &fi) in FRONTIER.iter().enumerate() {
            vals[k] = i32::from(tris[fi][i] as i8);
        }
        u_tris[i] = (median10(vals).clamp(-128, 127) as i8) as u8;
    }

    if all_families {
        // Lay out Pair(64K) + Four(64K) contiguously per family (128 KiB/fam) for L2 locality.
        let mut fams = Vec::with_capacity((profiles + 1) * (PAIRS + s4));
        for fi in 0..profiles {
            fams.extend_from_slice(&pairs[fi]);
            fams.extend_from_slice(&fours[fi]);
        }
        fams.extend_from_slice(&u_pairs);
        fams.extend_from_slice(&u_fours);
        fs::write(out.join("v3_fams.bin"), &fams).unwrap();

        // Lay out ShortTri32 (32 KiB/fam) + Universal row 26.
        let mut tris_all = Vec::with_capacity((profiles + 1) * s3);
        for row in &tris {
            tris_all.extend_from_slice(row);
        }
        tris_all.extend_from_slice(&u_tris);
        fs::write(out.join("v3_tris.bin"), &tris_all).unwrap();
    } else {
        // Keep the exact same split layout (`FOUR_TAGS` + `TRI_TAGS` + contiguous `[Pair2 | Four64]`
        // + `ShortTri32`) under `universal-only`: faster L1D/L2 locality and ~9 KiB smaller gzip
        // than interleaved `(tag, val)` pairs, while remaining 100% bit-exact with `v3`.
        let mut fams = Vec::with_capacity(PAIRS + s4);
        fams.extend_from_slice(&u_pairs);
        fams.extend_from_slice(&u_fours);
        fs::write(out.join("v3_fams.bin"), &fams).unwrap();
        if !is_slim {
            fs::write(out.join("v3_tris.bin"), &u_tris).unwrap();
        }
    }

    // Build 4-way SWAR single-u64 inline word table (`256 KiB` full/universal-only, or
    // zero-extra-disk rank-folded `128 KiB` 64K table under `universal-slim`).
    let mut word_quads_128 = Vec::with_capacity(sw);
    let tag_pairs = word_tags13.as_chunks::<2>().0;
    for slot in 0..sw {
        let tag13 = word(&tag_pairs[slot]);
        assert!(tag13 <= 0x1fff, "13-bit word tag overflow");
        let lane = if tag13 == 0 {
            0u16
        } else {
            let mut active = [0u8; 10];
            let mut nz = 0usize;
            for &fi in &FRONTIER {
                let v = (words[fi][slot >> 1] >> (4 * (slot & 1))) & 0xf;
                if v != 0 {
                    active[nz] = v;
                    nz += 1;
                }
            }
            let u_cnt = if nz >= 8 {
                active[..nz].sort_unstable();
                let med = active[nz / 2];
                if med <= 7 { u16::from(med) } else { 0 }
            } else {
                0
            };
            (tag13 << 3) | u_cnt
        };
        word_quads_128.push(lane);
    }
    if is_slim {
        // Fold adjacent 4-way buckets `(2*b, 2*b+1)` into 16,384 buckets (`128 KiB`),
        // interleaving by descending frequency rank (`lane 0, 1, 2, 3`) and skipping
        // empty or duplicate 13-bit tags.
        let buckets128 = sw / 4;
        let buckets64 = buckets128 / 2;
        let mut slim_bytes = Vec::with_capacity(buckets64 * 8);
        for b in 0..buckets64 {
            let a = &word_quads_128[(2 * b) * 4..(2 * b + 1) * 4];
            let c = &word_quads_128[(2 * b + 1) * 4..(2 * b + 2) * 4];
            let mut out_lanes = [0u16; 4];
            let mut n = 0usize;
            for r in 0..4 {
                for e in [a[r], c[r]] {
                    if n == 4 {
                        break;
                    }
                    if (e & 0xfff8) == 0 || (e & 0x7) == 0 {
                        continue;
                    }
                    if out_lanes[..n].iter().any(|&x| (x & 0xfff8) == (e & 0xfff8)) {
                        continue;
                    }
                    out_lanes[n] = e;
                    n += 1;
                }
            }
            for lane in out_lanes {
                slim_bytes.extend_from_slice(&lane.to_le_bytes());
            }
        }
        fs::write(out.join("v3_word_quads.bin"), &slim_bytes).unwrap();
    } else {
        let mut word_quads = Vec::with_capacity(sw * 2);
        for lane in word_quads_128 {
            word_quads.extend_from_slice(&lane.to_le_bytes());
        }
        fs::write(out.join("v3_word_quads.bin"), &word_quads).unwrap();
    }

    // Emit per-family 4-bit nibble rows for the 26 specific families only (Universal
    // lives inline inside `v3_word_quads.bin`, saving 64 KiB in full builds and
    // eliminating `v3_words.bin` entirely in `universal-only` edge builds).
    if all_families {
        let mut words_all = Vec::with_capacity(profiles * w_stride);
        for row in &words {
            words_all.extend_from_slice(row);
        }
        fs::write(out.join("v3_words.bin"), &words_all).unwrap();
    }
}
