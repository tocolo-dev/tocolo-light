//! ARCHIVED PROTOTYPE (TLV3 v3, 24-bit word tags, historical reference only).
//!
//! Superseded by `lab/train_v3.rs`, which is the active reproducible `TLV3 v5`
//! table trainer verified with `--check` against `src/v3/{shared,families}.bin`.
#![forbid(unsafe_code)]
use std::{
    collections::HashMap,
    fs,
    io::{BufRead, BufReader, Cursor, Read},
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
    thread,
    time::Instant,
};

const N_FAMS: usize = 26;
const PAIR_SLOTS: usize = 1 << 16;
const FOUR_SLOTS: usize = 1 << 16;
const TRI_SLOTS: usize = 1 << 15; // 32,768 slots (32 KiB tags + 32 KiB/fam)
const WORD_SLOTS: usize = 1 << 17; // 131,072 words (384 KiB 24-bit tags + 64 KiB/fam 4-bit counts)
const STAGE1_COLS: usize = PAIR_SLOTS + FOUR_SLOTS;
const MULT64: u64 = 0x9e37_79b9_7f4a_7c15;
const FRONTIER: [usize; 10] = [0, 3, 5, 6, 8, 11, 12, 15, 17, 21];

const PROFILES: [(&str, bool, bool); N_FAMS] = [
    ("o200k", true, true),
    ("cl100k", true, true),
    ("claude-legacy", false, false),
    ("claude-modern", false, false),
    ("gemma3", false, false),
    ("gemma4", true, true),
    ("gemini4", false, false),
    ("llama3", true, true),
    ("llama4", true, true),
    ("qwen3", true, true),
    ("qwen3.5", true, true),
    ("qwen4", true, true),
    ("deepseek", true, true),
    ("mistral-legacy", true, true),
    ("mistral", true, true),
    ("kimi", true, false), // exact total, no .starts spans
    ("glm5", true, true),
    ("grok", false, false),
    ("minimax", true, true),
    ("command-a", true, true),
    ("command-a-plus", true, true),
    ("mistral-large", true, true),
    ("glm4", true, true),
    ("grok-early", false, false),
    ("gemma2", false, false),
    ("mistral-small-3.1", true, true),
];

fn byte_group(b: u8) -> usize {
    match b {
        255 => 0,
        32 => 1,
        b'a'..=b'z' => 2,
        b'A'..=b'Z' => 3,
        b'0'..=b'9' => 4,
        10 | 13 => 5,
        9 => 6,
        b',' | b';' | b':' | b'.' => 7,
        b'(' | b')' | b'[' | b']' | b'{' | b'}' => 8,
        b'"' | b'\'' => 9,
        b'_' => 10,
        0..=31 | 127 => 16,
        33..=126 => 11,
        128..=191 => 12,
        192..=223 => 13,
        224..=239 => 14,
        240..=254 => 15,
    }
}

fn u32le(r: &mut impl Read) -> u32 {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).unwrap();
    u32::from_le_bytes(b)
}

fn median10(mut vals: [i32; 10]) -> i32 {
    vals.sort_unstable();
    let sum = vals[4] + vals[5];
    let half = sum.div_euclid(2);
    if (sum & 1) != 0 && (half & 1) != 0 { half + 1 } else { half }
}

fn load_repeat_rates(rates_path: &Path) -> [[i16; 256]; N_FAMS] {
    let raw = fs::read(rates_path).unwrap();
    let expanded = raw.len() / (N_FAMS * 2);
    let mut out = [[0i16; 256]; N_FAMS];
    for f in 0..N_FAMS {
        for b in 0..256 {
            let o = (f * expanded + 316 + b) * 2;
            out[f][b] = i16::from_le_bytes([raw[o], raw[o + 1]]);
        }
    }
    out
}

struct RowData {
    texts: Vec<Vec<u8>>,
    y: Vec<[f32; N_FAMS]>,
    base_w: Vec<f32>,
    is_agent: Vec<bool>,
    v2_ranges: Vec<(String, usize, usize)>,
}

fn load_v2_split(v2_dir: &Path, name: &str, domain_scale: f32, out: &mut RowData) {
    let start = out.texts.len();
    let d = v2_dir.join(name);
    let f = BufReader::new(fs::File::open(d.join("texts.jsonl")).unwrap());
    let mut texts = Vec::new();
    for line in f.lines() {
        texts.push(serde_json::from_str::<String>(&line.unwrap()).unwrap().into_bytes());
    }
    let lf = BufReader::new(fs::File::open(d.join("labels.tsv")).unwrap());
    let mut ys = Vec::with_capacity(texts.len());
    for line in lf.lines() {
        let mut row = [0f32; N_FAMS];
        for (j, tok) in line.unwrap().split('\t').enumerate() {
            if j < N_FAMS { row[j] = tok.parse::<f32>().unwrap(); }
        }
        ys.push(row);
    }
    assert_eq!(texts.len(), ys.len());
    for (t, y) in texts.into_iter().zip(ys.into_iter()) {
        let mut sum = 0.0f32;
        for &v in &y { sum += v; }
        let ymean = sum / N_FAMS as f32;
        let w = domain_scale / ymean.max(12.0);
        out.texts.push(t);
        out.y.push(y);
        out.base_w.push(w);
        out.is_agent.push(false);
    }
    out.v2_ranges.push((name.to_string(), start, out.texts.len()));
}

fn load_agentlab_all26(agent_dir: &Path, proxy_dir: &Path, out: &mut RowData) {
    let mut design_texts = Vec::with_capacity(130_706);
    {
        let mut cur = Cursor::new(fs::read(agent_dir.join("adapt/literal/natural/design.bin")).unwrap());
        let n_rows = u32le(&mut cur) as usize;
        for _ in 0..n_rows {
            let n = u32le(&mut cur) as usize;
            for _ in 0..5 { let _ = u32le(&mut cur); }
            let mut buf = vec![0u8; n];
            cur.read_exact(&mut buf).unwrap();
            design_texts.push(buf);
        }
    }
    let mut design_y = vec![[0f32; N_FAMS]; design_texts.len()];
    for p in 0..N_FAMS {
        let path = if PROFILES[p].1 {
            agent_dir.join(format!("families/counts-{p}.bin"))
        } else {
            proxy_dir.join(format!("counts-{p}.bin"))
        };
        let raw = fs::read(&path).unwrap_or_else(|e| panic!("missing {}: {e}", path.display()));
        assert_eq!(raw.len(), design_texts.len() * 4);
        for (j, ch) in raw.chunks_exact(4).enumerate() {
            design_y[j][p] = u32::from_le_bytes(ch.try_into().unwrap()) as f32;
        }
    }
    for (t, y) in design_texts.into_iter().zip(design_y.into_iter()) {
        let ymean: f32 = y.iter().sum::<f32>() / N_FAMS as f32;
        let w = 2.0 / ymean.max(32.0);
        out.texts.push(t);
        out.y.push(y);
        out.base_w.push(w);
        out.is_agent.push(true);
    }

    let extra_specs: [(&str, f32); 9] = [
        ("web_fit/risk.bin", 4.0),
        ("web_fit/du.bin", 4.0),
        ("web_fit/groups.bin", 4.0),
        ("structure/tiles.bin", 1.5),
        ("passages/context.bin", 2.0),
        ("passages/documents.bin", 1.0),
        ("shapes/symbol.bin", 3.0),
        ("shapes/keyword.bin", 3.0),
        ("shapes/format.bin", 3.0),
    ];
    let mut extra_texts = Vec::with_capacity(80_000);
    let mut extra_scale = Vec::with_capacity(80_000);
    for (rel, sc) in extra_specs {
        let mut cur = Cursor::new(fs::read(agent_dir.join(rel)).unwrap());
        let n_rows = u32le(&mut cur) as usize;
        for _ in 0..n_rows {
            let n = u32le(&mut cur) as usize;
            let mut buf = vec![0u8; n];
            cur.read_exact(&mut buf).unwrap();
            extra_texts.push(buf);
            extra_scale.push(sc);
        }
    }
    let mut extra_y = vec![[0f32; N_FAMS]; extra_texts.len()];
    for p in 0..N_FAMS {
        let path = if PROFILES[p].1 {
            agent_dir.join(format!("shapes/train/reference-{p}.bin"))
        } else {
            proxy_dir.join(format!("reference-{p}.bin"))
        };
        let raw = fs::read(&path).unwrap_or_else(|e| panic!("missing {}: {e}", path.display()));
        assert_eq!(raw.len(), extra_texts.len() * 4);
        for (j, ch) in raw.chunks_exact(4).enumerate() {
            extra_y[j][p] = u32::from_le_bytes(ch.try_into().unwrap()) as f32;
        }
    }
    for ((t, y), sc) in extra_texts.into_iter().zip(extra_y.into_iter()).zip(extra_scale.into_iter()) {
        let ymean: f32 = y.iter().sum::<f32>() / N_FAMS as f32;
        let w = sc / ymean.max(32.0);
        out.texts.push(t);
        out.y.push(y);
        out.base_w.push(w);
        out.is_agent.push(true);
    }
}

/// Add synthetic 256-byte uniform ASCII runs (98 printable + whitespace bytes) using exact rates.bin
/// so Stage-1 Pair2+Four64 learns exact embedded-run rates even inside Stream/Fragment/Mode::Full!
fn append_uniform_run_anchors(rep_rates: &[[i16; 256]; N_FAMS], out: &mut RowData) {
    let mut bytes = vec![9u8, 10, 13];
    bytes.extend(32u8..=126);
    for b in bytes {
        let t = vec![b; 256];
        let mut y = [0f32; N_FAMS];
        for f in 0..N_FAMS {
            // Exact token count for 256 bytes from rates.bin (1/4096 tok/byte)
            let rate = f64::from(rep_rates[f][b as usize]);
            let num = (rate * 768.0 + 2048.0).floor() / 4096.0;
            y[f] = ((num * 256.0 / 768.0).max(1.0)) as f32;
        }
        out.texts.push(t);
        out.y.push(y);
        out.base_w.push(8.0);
        out.is_agent.push(false);
    }
}

/// Compute exact-span + coarse 17x17 byte-class priors for the 18 span families,
/// and shrunk NNLS convex-combination priors for the 8 non-span families (kimi + 7 proxies)!
fn compute_all26_priors(bdir: &Path, data: &RowData) -> Vec<[f64; PAIR_SLOTS]> {
    let t0 = Instant::now();
    let span_slices = [
        ("profiles", data.v2_ranges[0].1, data.v2_ranges[1].2),
        ("language", data.v2_ranges[2].1, data.v2_ranges[2].2),
        ("world", data.v2_ranges[3].1, data.v2_ranges[3].2),
        ("commands", data.v2_ranges[4].1, data.v2_ranges[4].2),
        ("queries", data.v2_ranges[5].1, data.v2_ranges[5].2),
        ("technical", data.v2_ranges[6].1, data.v2_ranges[6].2),
        ("machine", data.v2_ranges[7].1, data.v2_ranges[7].2),
    ];
    let mut coarse = [0usize; PAIR_SLOTS];
    for a in 0..256 {
        for b in 0..256 {
            coarse[a | (b << 8)] = byte_group(a as u8) * 17 + byte_group(b as u8);
        }
    }
    let span_fams: Vec<usize> = (0..N_FAMS).filter(|&i| PROFILES[i].2).collect();
    let span_priors: Vec<(usize, [f64; PAIR_SLOTS])> = thread::scope(|s| {
        let handles: Vec<_> = span_fams
            .iter()
            .map(|&fi| {
                let fam = PROFILES[fi].0;
                let coarse_ref = &coarse;
                let slices_ref = &span_slices;
                s.spawn(move || {
                    let mut ob = vec![0.0f64; PAIR_SLOTS];
                    let mut freq = vec![0.0f64; PAIR_SLOTS];
                    for &(sdir, lo, hi) in slices_ref {
                        let starts = fs::read(bdir.join(sdir).join(format!("{fam}.starts"))).unwrap();
                        let mut off = 0usize;
                        for idx in lo..hi {
                            let t = &data.texts[idx];
                            let n = t.len();
                            let st = &starts[off..off + n];
                            off += n;
                            if n == 0 || st[0] != 1 { continue; }
                            let k0 = 255usize | (usize::from(t[0]) << 8);
                            ob[k0] += f64::from(st[0]);
                            freq[k0] += 1.0;
                            for i in 1..n {
                                let kk = usize::from(t[i - 1]) | (usize::from(t[i]) << 8);
                                ob[kk] += f64::from(st[i]);
                                freq[kk] += 1.0;
                            }
                        }
                        assert_eq!(off, starts.len());
                    }
                    let mut grp_ob = [0.25f64; 17 * 17];
                    let mut grp_den = [1.0f64; 17 * 17];
                    for p in 0..PAIR_SLOTS {
                        let g = coarse_ref[p];
                        grp_ob[g] += ob[p];
                        grp_den[g] += freq[p];
                    }
                    let mut prior = [0.0f64; PAIR_SLOTS];
                    for p in 0..PAIR_SLOTS {
                        let g = coarse_ref[p];
                        let gr = grp_ob[g] / grp_den[g];
                        prior[p] = (ob[p] + 2.0 * gr) / (freq[p] + 2.0);
                    }
                    for a in 0..256 { prior[a | (255 << 8)] = 0.0; }
                    (fi, prior)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut priors = vec![[0.0f64; PAIR_SLOTS]; N_FAMS];
    for (fi, pr) in &span_priors { priors[*fi] = *pr; }

    // Fit NNLS convex combination of the 18 span families for each non-span family using v2 calibration totals!
    let v2_end = data.v2_ranges.last().unwrap().2;
    let m = span_fams.len();
    // Build normal equations G (18x18) on relative-weighted v2 totals
    let mut gram = vec![vec![0.0f64; m]; m];
    for idx in (0..v2_end).step_by(4) {
        let w = f64::from(data.base_w[idx]);
        for a in 0..m {
            let ya = f64::from(data.y[idx][span_fams[a]]);
            for b in a..m {
                gram[a][b] += w * ya * f64::from(data.y[idx][span_fams[b]]);
            }
        }
    }
    for a in 0..m { for b in 0..a { gram[a][b] = gram[b][a]; } }
    for fi in 0..N_FAMS {
        if PROFILES[fi].2 { continue; }
        let mut rhs = vec![0.0f64; m];
        for idx in (0..v2_end).step_by(4) {
            let w = f64::from(data.base_w[idx]);
            let yt = f64::from(data.y[idx][fi]);
            for a in 0..m { rhs[a] += w * yt * f64::from(data.y[idx][span_fams[a]]); }
        }
        // Projected coordinate descent NNLS (c >= 0, with mild L2 shrinkage toward uniform)
        let mut c = vec![1.0 / m as f64; m];
        let lam = 1e-4 * (0..m).map(|a| gram[a][a]).sum::<f64>() / m as f64;
        for _ in 0..200 {
            for a in 0..m {
                let mut dot = 0.0;
                for b in 0..m { if b != a { dot += gram[a][b] * c[b]; } }
                c[a] = ((rhs[a] - dot + lam / m as f64) / (gram[a][a] + lam)).max(0.0);
            }
        }
        // Shrink 10% toward uniform mean of 18 span families for robustness (as in v3_fit.py)
        let csum: f64 = c.iter().sum();
        let mut pr = [0.0f64; PAIR_SLOTS];
        for p in 0..PAIR_SLOTS {
            let mut v = 0.0;
            let mut mean18 = 0.0;
            for (a, &sf) in span_fams.iter().enumerate() {
                v += c[a] * priors[sf][p];
                mean18 += priors[sf][p];
            }
            pr[p] = 0.90 * v + 0.10 * (csum * mean18 / m as f64);
        }
        priors[fi] = pr;
        let top2: Vec<_> = {
            let mut pairs: Vec<(f64, &str)> = c.iter().enumerate().map(|(a, &v)| (v, PROFILES[span_fams[a]].0)).collect();
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
            pairs.into_iter().take(3).filter(|x| x.0 > 0.05).collect()
        };
        println!("  NNLS prior for {:14} (sum={:.3}): {:?}", PROFILES[fi].0, csum, top2);
    }
    println!("Computed all-26 priors in {:.2}s", t0.elapsed().as_secs_f64());
    priors
}

fn select_tags<const SLOTS: usize>(data: &RowData, mask_bits: u32, force_uniform: bool) -> [u8; SLOTS] {
    let shift = 64 - SLOTS.trailing_zeros();
    let n = data.texts.len();
    let threads = 16usize;
    let maps: Vec<HashMap<u32, u32>> = thread::scope(|s| {
        let mut handles = Vec::new();
        for tid in 0..threads {
            let lo = n * tid / threads;
            let hi = n * (tid + 1) / threads;
            handles.push(s.spawn(move || {
                let mut m: HashMap<u32, u32> = HashMap::with_capacity(200_000);
                for idx in lo..hi {
                    let b = &data.texts[idx];
                    if b.len() < 4 { continue; }
                    let step = (b.len() / 256).max(1);
                    let mut p = 0;
                    while p + 4 <= b.len() {
                        let w = u32::from_le_bytes(b[p..p + 4].try_into().unwrap()) & mask_bits;
                        *m.entry(w).or_insert(0) += 1;
                        p += step;
                    }
                }
                m
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut merged: HashMap<u32, u32> = HashMap::with_capacity(2_000_000);
    for m in maps {
        for (w, c) in m { *merged.entry(w).or_insert(0) += c; }
    }
    let mut best_cnt = vec![0u32; SLOTS];
    let mut best_w = vec![0u32; SLOTS];
    for (w, c) in merged {
        if c < 3 { continue; }
        let h = u64::from(w).wrapping_mul(MULT64);
        let slot = (h >> shift) as usize;
        if c > best_cnt[slot] || (c == best_cnt[slot] && w < best_w[slot]) {
            best_cnt[slot] = c;
            best_w[slot] = w;
        }
    }
    if force_uniform {
        // Reserve slots for the 98 printable/whitespace uniform ASCII 4-grams [b, b, b, b]
        let mut bytes = vec![9u8, 10, 13];
        bytes.extend(32u8..=126);
        for b in bytes {
            let w = u32::from_le_bytes([b, b, b, b]) & mask_bits;
            let h = u64::from(w).wrapping_mul(MULT64);
            let slot = (h >> shift) as usize;
            best_cnt[slot] = u32::MAX;
            best_w[slot] = w;
        }
    }
    let mut tags = [0u8; SLOTS];
    for slot in 0..SLOTS {
        if best_cnt[slot] > 0 {
            tags[slot] = (u64::from(best_w[slot]).wrapping_mul(MULT64) >> (shift - 8)) as u8;
        }
    }
    tags
}

struct SparseMatrix {
    row_ptr: Vec<usize>,
    col_idx: Vec<u32>,
    col_val: Vec<i16>,
    csc_ptr: Vec<usize>,
    csc_row: Vec<u32>,
    csc_val: Vec<i16>,
    n_rows: usize,
}

fn build_stage1_sparse(data: &RowData, four_tags: &[u8; FOUR_SLOTS]) -> SparseMatrix {
    let t0 = Instant::now();
    let n_texts = data.texts.len();
    let threads = 16usize;
    let chunks: Vec<Vec<Vec<(u32, i16)>>> = thread::scope(|s| {
        let mut handles = Vec::new();
        for tid in 0..threads {
            let lo = n_texts * tid / threads;
            let hi = n_texts * (tid + 1) / threads;
            handles.push(s.spawn(move || {
                let mut rows_out = Vec::with_capacity((hi - lo) * 2);
                let mut counts = vec![0i32; STAGE1_COLS];
                let mut active = Vec::with_capacity(4096);
                let mut padded = Vec::with_capacity(65550);
                for idx in lo..hi {
                    let text = &data.texts[idx];
                    if text.is_empty() {
                        rows_out.push(vec![]);
                        rows_out.push(vec![]);
                        continue;
                    }
                    let is_agent = data.is_agent[idx];
                    padded.clear();
                    if is_agent { padded.extend_from_slice(b"\"}\n"); } else { padded.extend_from_slice(&[255, 255, 255]); }
                    padded.extend_from_slice(text);
                    padded.extend_from_slice(&[255, 255, 255]);
                    for start in [0usize, 1usize] {
                        let mut add_win = |w: u32, sign: i32| {
                            let p0 = (w & 0xffff) as usize;
                            let p1 = ((w >> 8) & 0xffff) as usize;
                            if counts[p0] == 0 { active.push(p0); }
                            counts[p0] += sign;
                            if counts[p1] == 0 { active.push(p1); }
                            counts[p1] += sign;
                            let hv = u64::from(w).wrapping_mul(MULT64);
                            let slot = (hv >> 48) as usize;
                            if four_tags[slot] == (hv >> 40) as u8 {
                                let h = PAIR_SLOTS + slot;
                                if counts[h] == 0 { active.push(h); }
                                counts[h] += sign;
                            }
                        };
                        if is_agent {
                            let pre = [b'"', b'}', b'\n', 255, 255];
                            add_win(u32::from_le_bytes(pre[start..start + 4].try_into().unwrap()), -1);
                            let mut pos = start;
                            let limit = 3 + text.len() + 2;
                            while pos + 4 <= limit {
                                add_win(u32::from_le_bytes(padded[pos..pos + 4].try_into().unwrap()), 1);
                                pos += 2;
                            }
                        } else {
                            let mut i = start;
                            while i < text.len() {
                                add_win(u32::from_le_bytes(padded[2 + i..6 + i].try_into().unwrap()), 1);
                                i += 2;
                            }
                        }
                        let mut row = Vec::with_capacity(active.len());
                        for j in active.drain(..) {
                            let c = std::mem::take(&mut counts[j]);
                            if c != 0 { row.push((j as u32, c.clamp(i16::MIN as i32, i16::MAX as i32) as i16)); }
                        }
                        row.sort_unstable_by_key(|x| x.0);
                        rows_out.push(row);
                    }
                }
                rows_out
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let n_rows = n_texts * 2;
    let mut row_ptr = Vec::with_capacity(n_rows + 1);
    row_ptr.push(0);
    let mut col_counts = vec![0usize; STAGE1_COLS];
    let mut nnz = 0usize;
    for rows in &chunks {
        for r in rows {
            nnz += r.len();
            row_ptr.push(nnz);
            for &(c, _) in r { col_counts[c as usize] += 1; }
        }
    }
    let mut col_idx = Vec::with_capacity(nnz);
    let mut col_val = Vec::with_capacity(nnz);
    for rows in chunks {
        for r in rows {
            for (c, v) in r { col_idx.push(c); col_val.push(v); }
        }
    }
    let mut csc_ptr = vec![0usize; STAGE1_COLS + 1];
    for c in 0..STAGE1_COLS { csc_ptr[c + 1] = csc_ptr[c] + col_counts[c]; }
    let mut csc_row = vec![0u32; nnz];
    let mut csc_val = vec![0i16; nnz];
    let mut cur = csc_ptr[..STAGE1_COLS].to_vec();
    for r in 0..n_rows {
        for p in row_ptr[r]..row_ptr[r + 1] {
            let c = col_idx[p] as usize;
            let dst = cur[c];
            csc_row[dst] = r as u32;
            csc_val[dst] = col_val[p];
            cur[c] = dst + 1;
        }
    }
    println!("Built Stage-1 sparse ({n_rows} rows, {:.1}M nnz) in {:.2}s", nnz as f64 / 1e6, t0.elapsed().as_secs_f64());
    SparseMatrix { row_ptr, col_idx, col_val, csc_ptr, csc_row, csc_val, n_rows }
}

fn fit_stage1_one(x: &SparseMatrix, data: &RowData, fi: usize, pair_prior: &[f64; PAIR_SLOTS]) -> ([u8; PAIR_SLOTS], [i8; FOUR_SLOTS]) {
    let n_rows = x.n_rows;
    let mut y = vec![0.0f64; n_rows];
    let mut w_row = vec![0.0f64; n_rows];
    for (i, &yi) in data.y.iter().enumerate() {
        if data.texts[i].is_empty() { continue; }
        let val = f64::from(yi[fi]);
        let sc = f64::from(data.base_w[i]);
        y[2 * i] = val;
        y[2 * i + 1] = if data.is_agent[i] { val } else { (val - 1.0).max(0.0) };
        w_row[2 * i] = sc;
        w_row[2 * i + 1] = sc;
    }
    let mut prior = vec![0.0f64; STAGE1_COLS];
    prior[..PAIR_SLOTS].copy_from_slice(pair_prior);
    let mut pen = vec![0.0f64; STAGE1_COLS];
    for j in 0..PAIR_SLOTS { pen[j] = 0.5; }
    for j in PAIR_SLOTS..STAGE1_COLS { pen[j] = 0.4; }

    let mut res0 = vec![0.0f64; n_rows];
    for r in 0..n_rows {
        let mut s = 0.0;
        for p in x.row_ptr[r]..x.row_ptr[r + 1] {
            s += f64::from(x.col_val[p]) * prior[x.col_idx[p] as usize];
        }
        res0[r] = (y[r] - s) * w_row[r];
    }
    let mut diag = vec![0.0f64; STAGE1_COLS];
    let mut rhs = vec![0.0f64; STAGE1_COLS];
    for c in 0..STAGE1_COLS {
        let mut d = pen[c];
        let mut b = 0.0;
        for p in x.csc_ptr[c]..x.csc_ptr[c + 1] {
            let r = x.csc_row[p] as usize;
            let v = f64::from(x.csc_val[p]);
            d += v * v * w_row[r];
            b += v * res0[r];
        }
        diag[c] = d;
        rhs[c] = b;
    }
    let inv: Vec<f64> = diag.iter().map(|&d| 1.0 / d).collect();
    let mut u = vec![0.0f64; STAGE1_COLS];
    let mut r_cg = rhs;
    let mut d_cg: Vec<f64> = (0..STAGE1_COLS).map(|c| r_cg[c] * inv[c]).collect();
    let mut norm: f64 = (0..STAGE1_COLS).map(|c| r_cg[c] * d_cg[c]).sum();
    let norm0 = norm.max(1e-30);
    let mut xd = vec![0.0f64; n_rows];
    let mut ap = vec![0.0f64; STAGE1_COLS];
    for _ in 0..60 {
        if norm / norm0 < 1e-10 { break; }
        for r in 0..n_rows {
            let mut s = 0.0;
            for p in x.row_ptr[r]..x.row_ptr[r + 1] {
                s += f64::from(x.col_val[p]) * d_cg[x.col_idx[p] as usize];
            }
            xd[r] = s * w_row[r];
        }
        let mut denom = 0.0;
        for c in 0..STAGE1_COLS {
            let mut s = pen[c] * d_cg[c];
            for p in x.csc_ptr[c]..x.csc_ptr[c + 1] {
                s += f64::from(x.csc_val[p]) * xd[x.csc_row[p] as usize];
            }
            ap[c] = s;
            denom += d_cg[c] * s;
        }
        let alpha = norm / denom.max(1e-30);
        let mut new_norm = 0.0;
        for c in 0..STAGE1_COLS {
            u[c] += alpha * d_cg[c];
            r_cg[c] -= alpha * ap[c];
            new_norm += r_cg[c] * r_cg[c] * inv[c];
        }
        let beta = new_norm / norm.max(1e-30);
        for c in 0..STAGE1_COLS { d_cg[c] = r_cg[c] * inv[c] + beta * d_cg[c]; }
        norm = new_norm;
    }

    let mut wi = vec![0i32; STAGE1_COLS];
    let mut pri64 = vec![0.0f64; STAGE1_COLS];
    for c in 0..STAGE1_COLS {
        pri64[c] = prior[c] * 64.0;
        let (lo, hi) = if c < PAIR_SLOTS { (-64, 191) } else { (-128, 127) };
        wi[c] = ((prior[c] + u[c]) * 64.0).round().clamp(lo as f64, hi as f64) as i32;
    }
    let mut err64 = vec![0.0f64; n_rows];
    for r in 0..n_rows {
        let mut s = 0i64;
        for p in x.row_ptr[r]..x.row_ptr[r + 1] {
            s += i64::from(x.col_val[p]) * i64::from(wi[x.col_idx[p] as usize]);
        }
        err64[r] = y[r] * 64.0 - s as f64;
    }
    let mut order: Vec<(usize, f64)> = (0..STAGE1_COLS)
        .filter_map(|c| {
            let p0 = x.csc_ptr[c];
            let p1 = x.csc_ptr[c + 1];
            if p0 == p1 { return None; }
            let d: f64 = (p0..p1).map(|p| { let v = f64::from(x.csc_val[p]); v * v * w_row[x.csc_row[p] as usize] }).sum();
            Some((c, d))
        })
        .collect();
    order.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    for _ in 0..6 {
        let mut changed = false;
        for &(c, d) in &order {
            let mut mom = -pen[c] * (f64::from(wi[c]) - pri64[c]);
            for p in x.csc_ptr[c]..x.csc_ptr[c + 1] {
                let r = x.csc_row[p] as usize;
                mom += f64::from(x.csc_val[p]) * w_row[r] * err64[r];
            }
            let (lo, hi) = if c < PAIR_SLOTS { (-64, 191) } else { (-128, 127) };
            let step = (mom / (d + pen[c])).round() as i32;
            let next = (wi[c] + step).clamp(lo, hi);
            let delta = next - wi[c];
            if delta != 0 {
                wi[c] = next;
                changed = true;
                let df = delta as f64;
                for p in x.csc_ptr[c]..x.csc_ptr[c + 1] {
                    err64[x.csc_row[p] as usize] -= f64::from(x.csc_val[p]) * df;
                }
            }
        }
        if !changed { break; }
        order.reverse();
    }
    let mut base = [0u8; PAIR_SLOTS];
    let mut four = [0i8; FOUR_SLOTS];
    for c in 0..PAIR_SLOTS { base[c] = (wi[c] + 64) as u8; }
    for c in 0..FOUR_SLOTS { four[c] = wi[PAIR_SLOTS + c] as i8; }
    (base, four)
}

fn fit_stage2_tri_one(
    data: &RowData,
    fi: usize,
    base: &[u8; PAIR_SLOTS],
    four: &[i8; FOUR_SLOTS],
    four_tags: &[u8; FOUR_SLOTS],
    tri_tags: &[u8; TRI_SLOTS],
) -> [i8; TRI_SLOTS] {
    let mut sum_diag = vec![1.5f64; TRI_SLOTS];
    let mut rows: Vec<(Vec<(u16, i16)>, f64, f64)> = Vec::new();
    let mut counts = vec![0i32; TRI_SLOTS];
    let mut active = Vec::with_capacity(512);
    let mut pad = [255u8; 1040];
    for (idx, t) in data.texts.iter().enumerate() {
        if t.is_empty() || t.len() > 1024 || data.is_agent[idx] { continue; }
        let n = t.len();
        pad[3..3 + n].copy_from_slice(t);
        pad[3 + n..6 + n].fill(255);
        let y = f64::from(data.y[idx][fi]);
        let sc = f64::from(data.base_w[idx]);
        for start in [0usize, 1usize] {
            let target = if start == 0 { y } else { (y - 1.0).max(0.0) };
            let mut s1 = 0i64;
            let mut i = start;
            while i < n {
                let x = u32::from_le_bytes(pad[2 + i..6 + i].try_into().unwrap());
                s1 += i64::from(base[(x & 0xffff) as usize]) + i64::from(base[((x >> 8) & 0xffff) as usize]) - 128;
                let hv4 = u64::from(x).wrapping_mul(MULT64);
                let slot4 = (hv4 >> 48) as usize;
                if four_tags[slot4] == (hv4 >> 40) as u8 { s1 += i64::from(four[slot4]); }
                let hv3 = u64::from(x & 0xff_ffff).wrapping_mul(MULT64);
                let slot3 = (hv3 >> 49) as usize;
                if tri_tags[slot3] == (hv3 >> 41) as u8 {
                    if counts[slot3] == 0 { active.push(slot3); }
                    counts[slot3] += 1;
                }
                i += 2;
            }
            let res = target * 64.0 - s1 as f64;
            let mut row = Vec::with_capacity(active.len());
            for j in active.drain(..) {
                let c = std::mem::take(&mut counts[j]);
                sum_diag[j] += f64::from(c) * f64::from(c) * sc;
                row.push((j as u16, c as i16));
            }
            if !row.is_empty() { rows.push((row, res, sc)); }
        }
    }
    let mut csc_cnt = vec![0usize; TRI_SLOTS];
    for (r, _, _) in &rows { for &(c, _) in r { csc_cnt[c as usize] += 1; } }
    let mut csc_ptr = vec![0usize; TRI_SLOTS + 1];
    for c in 0..TRI_SLOTS { csc_ptr[c + 1] = csc_ptr[c] + csc_cnt[c]; }
    let nnz = csc_ptr[TRI_SLOTS];
    let mut csc_row = vec![0u32; nnz];
    let mut csc_val = vec![0i16; nnz];
    let mut cur = csc_ptr[..TRI_SLOTS].to_vec();
    for (ri, (r, _, _)) in rows.iter().enumerate() {
        for &(c, v) in r {
            let dst = cur[c as usize];
            csc_row[dst] = ri as u32;
            csc_val[dst] = v;
            cur[c as usize] = dst + 1;
        }
    }
    let mut wi = [0i32; TRI_SLOTS];
    let mut err: Vec<f64> = rows.iter().map(|r| r.1).collect();
    let mut order: Vec<(usize, f64)> = (0..TRI_SLOTS).filter(|&c| csc_ptr[c] < csc_ptr[c + 1]).map(|c| (c, sum_diag[c])).collect();
    order.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    for _ in 0..8 {
        let mut changed = false;
        for &(c, diag) in &order {
            let mut mom = -1.5 * f64::from(wi[c]);
            for p in csc_ptr[c]..csc_ptr[c + 1] {
                let ri = csc_row[p] as usize;
                mom += f64::from(csc_val[p]) * rows[ri].2 * err[ri];
            }
            let next = (wi[c] + (mom / diag).round() as i32).clamp(-128, 127);
            let delta = next - wi[c];
            if delta != 0 {
                wi[c] = next;
                changed = true;
                let df = delta as f64;
                for p in csc_ptr[c]..csc_ptr[c + 1] {
                    err[csc_row[p] as usize] -= f64::from(csc_val[p]) * df;
                }
            }
        }
        if !changed { break; }
        order.reverse();
    }
    let mut out = [0i8; TRI_SLOTS];
    for c in 0..TRI_SLOTS { out[c] = wi[c] as i8; }
    out
}

/// Prim MST on L1 distance across 26 family rows for lossless parent-delta encoding!
fn build_mst(rows: &[Vec<u8>]) -> ([u8; N_FAMS], [u8; N_FAMS]) {
    let n = rows.len();
    let len = rows[0].len();
    let mut dist = vec![vec![0i64; n]; n];
    for i in 0..n {
        for j in i + 1..n {
            let d: i64 = (0..len)
                .map(|k| (i16::from(rows[i][k]) - i16::from(rows[j][k])).abs() as i64)
                .sum();
            dist[i][j] = d;
            dist[j][i] = d;
        }
    }
    let root = (0..n).min_by_key(|&i| dist[i].iter().sum::<i64>()).unwrap();
    let mut in_tree = [false; N_FAMS];
    in_tree[root] = true;
    let mut parent = [255u8; N_FAMS];
    let mut order = [0u8; N_FAMS];
    order[0] = root as u8;
    for step in 1..n {
        let mut best = (i64::MAX, 0usize, 0usize);
        for u in 0..n {
            if !in_tree[u] { continue; }
            for v in 0..n {
                if !in_tree[v] && dist[u][v] < best.0 {
                    best = (dist[u][v], u, v);
                }
            }
        }
        parent[best.2] = best.1 as u8;
        in_tree[best.2] = true;
        order[step] = best.2 as u8;
    }
    (order, parent)
}

fn encode_mst(rows: &[Vec<u8>], order: &[u8; N_FAMS], parent: &[u8; N_FAMS]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows.len() * rows[0].len());
    for &fam_u8 in order {
        let fam = fam_u8 as usize;
        let par = parent[fam];
        if par == 255 {
            out.extend_from_slice(&rows[fam]);
        } else {
            let p = &rows[par as usize];
            for (&v, &pv) in rows[fam].iter().zip(p.iter()) {
                out.push(v.wrapping_sub(pv));
            }
        }
    }
    out
}

// =========================================================================
// Evaluation (including sampled 16 KiB vs mix24 24 KiB + Universal row 26!)
// =========================================================================

const PHASES: [u16; 512] = {
    let mut values = [0; 512];
    let mut i = 0;
    while i < 512 {
        let mut x = (i as u32 + 1).wrapping_mul(0x9e37_79b9);
        x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
        values[i] = ((x ^ (x >> 15)).wrapping_mul(0x846c_a68b) >> 16) as u16;
        i += 1;
    }
    values
};

const MIX24_FRAC: [u64; 1536] = {
    let mut out = [0u64; 1536];
    let mut i = 0;
    while i < 1536 {
        let mut x = (i as u32 + 1).wrapping_mul(0x9e37_79b9);
        x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
        let ph = ((x ^ (x >> 15)).wrapping_mul(0x846c_a68b) >> 16) as u64;
        let num = ((i as u64) << 16) + ph;
        // floor(num * 2^64 / (1536 << 16))
        out[i] = (((num as u128) << 64) / ((1536u128) << 16)) as u64;
        i += 1;
    }
    out
};

#[inline(always)]
fn paired_offset(slack: usize, i: usize, count: usize) -> usize {
    let position = ((i as u64) << 16) + u64::from(PHASES[i]);
    let fraction = position << (48 - count.trailing_zeros());
    ((u128::from(fraction) * slack as u128) >> 64) as usize
}

#[inline(always)]
fn spaces(word: u64) -> u64 {
    const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    let x = word ^ 0x2020_2020_2020_2020;
    let bits = !(((x & LOW) + LOW) | x | LOW);
    bits.wrapping_mul(0x0002_0408_1020_4081) >> 56
}

fn scalar_rate(runs: &[u8], prof: usize, ch: char) -> Option<u8> {
    const SCALARS: usize = 0x10000 - 0x800 - 128 + 0xc00;
    let cp = ch as u32;
    let idx = match cp {
        0x80..=0xd7ff => (cp - 0x80) as usize,
        0xe000..=0xffff => (cp - 0x880) as usize,
        0x1f000..=0x1fbff => (0x10000 - 0x800 - 128) + (cp - 0x1f000) as usize,
        _ => return None,
    };
    let r = if prof < N_FAMS {
        runs[prof * SCALARS + idx]
    } else {
        let mut vals = [0i32; 10];
        for (k, &fi) in FRONTIER.iter().enumerate() { vals[k] = i32::from(runs[fi * SCALARS + idx]); }
        median10(vals) as u8
    };
    (r != 0).then_some(r)
}

fn whole_run(b: &[u8], prof: usize, rep: &[i16; 256], uruns: &[u8]) -> Option<i64> {
    let n = b.len();
    if n == 0 { return Some(0); }
    let first = b[0];
    if first >= 128 {
        let s = std::str::from_utf8(b).ok()?;
        let ch = s.chars().next()?;
        let w = ch.len_utf8();
        if n % w != 0 { return None; }
        let pat = &b[..w];
        if n > w && (b.get(w..2 * w) != Some(pat) || &b[n - w..] != pat || b[w..] != b[..n - w]) {
            return None;
        }
        let rate = scalar_rate(uruns, prof, ch)?;
        let count = n / w;
        return Some((((count as u128 * u128::from(rate) + 31) / 64).clamp(1, n as u128)) as i64);
    }
    if first.is_ascii_digit() && b[n - 1].is_ascii_digit() {
        let var_dig = matches!(prof, 16 | 22);
        let ok = if var_dig { b.iter().all(|&c| c == first) } else { b.iter().all(u8::is_ascii_digit) };
        if ok {
            let r = rep[if var_dig { first as usize } else { b'0' as usize }];
            let num = (i64::from(r) * 768 + 2048) / 4096;
            return Some(((num as u128 * n as u128).div_ceil(768).clamp(1, n as u128)) as i64);
        }
    } else if n >= 2 && b[n - 1] == first && b[1] == first && b.iter().all(|&c| c == first) {
        let r = rep[first as usize];
        let num = (i64::from(r) * 768 + 2048) / 4096;
        return Some(((num as u128 * n as u128).div_ceil(768).clamp(1, n as u128)) as i64);
    }
    None
}

struct FullModel {
    four_tags: [u8; FOUR_SLOTS],
    tri_tags: [u8; TRI_SLOTS],
    word_tags: Vec<u8>,       // 3 * WORD_SLOTS
    pair: Vec<[u8; PAIR_SLOTS]>, // 27 rows
    four: Vec<[i8; FOUR_SLOTS]>, // 27 rows
    tri: Vec<[i8; TRI_SLOTS]>,   // 27 rows
    words: Vec<Vec<u8>>,         // 27 rows x 65536 bytes (2 nibbles/byte)
    rep: Vec<[i16; 256]>,        // 27 rows
}

impl FullModel {
    #[inline(always)]
    fn pt(&self, prof: usize, x: u32, use_tri: bool) -> i64 {
        let p = &self.pair[prof];
        let mut s = i64::from(p[(x & 0xffff) as usize]) + i64::from(p[((x >> 8) & 0xffff) as usize]) - 128;
        let hv4 = u64::from(x).wrapping_mul(MULT64);
        let s4 = (hv4 >> 48) as usize;
        if self.four_tags[s4] == (hv4 >> 40) as u8 { s += i64::from(self.four[prof][s4]); }
        if use_tri {
            let hv3 = u64::from(x & 0xff_ffff).wrapping_mul(MULT64);
            let s3 = (hv3 >> 49) as usize;
            if self.tri_tags[s3] == (hv3 >> 41) as u8 { s += i64::from(self.tri[prof][s3]); }
        }
        s
    }

    #[inline(always)]
    fn word_lookup(&self, prof: usize, h: u64) -> Option<u8> {
        let slot = (h >> 47) as usize;
        let tag = ((h >> 20) & 0xff_ffff) as u32;
        let o = slot * 3;
        let stored = u32::from(self.word_tags[o])
            | (u32::from(self.word_tags[o + 1]) << 8)
            | (u32::from(self.word_tags[o + 2]) << 16);
        if stored == tag {
            let b = self.words[prof][slot >> 1];
            let nib = (b >> (4 * (slot & 1))) & 0xf;
            if nib != 0 { return Some(nib); }
        }
        None
    }

    fn count_selective(&self, b: &[u8], prof: usize, uruns: &[u8], use_mix24: bool) -> i64 {
        let n = b.len();
        if n == 0 { return 0; }
        if let Some(v) = whole_run(b, prof, &self.rep[prof], uruns) {
            return v;
        }
        if n <= 128 {
            let mut pad = [255u8; 144];
            pad[8..8 + n].copy_from_slice(b);
            let mut start = 0usize;
            let mut sum = 0i64;
            let score_seg = |s: usize, e: usize| -> i64 {
                let len = e - s;
                if len <= 16 {
                    let shift = 8 * 8usize.saturating_sub(len);
                    let head = u64::from_le_bytes(pad[s + 8..s + 16].try_into().unwrap()) & (u64::MAX >> shift);
                    let tail = u64::from_le_bytes(pad[e..e + 8].try_into().unwrap()) >> shift;
                    let x = head ^ tail.rotate_left(23) ^ (len as u64).wrapping_mul(0xd6e8_feb8_6659_fd93);
                    let h = x.wrapping_mul(MULT64);
                    let h = h ^ (h >> 31);
                    if let Some(kc) = self.word_lookup(prof, h) { return i64::from(kc) * 128; }
                }
                let mut acc = 0i64;
                for i in s..e {
                    let x = u32::from_le_bytes(pad[i + 7..i + 11].try_into().unwrap());
                    acc += self.pt(prof, x, true);
                }
                acc + 64 * i64::from(e == n)
            };
            for offset in (0..n).step_by(64) {
                let mut mask = 0u64;
                for j in 0..8 {
                    let w = u64::from_le_bytes(pad[8 + offset + 8 * j..16 + offset + 8 * j].try_into().unwrap());
                    mask |= spaces(w) << (8 * j);
                }
                if offset == 0 { mask &= !1; }
                while mask != 0 {
                    let end = offset + mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    sum += score_seg(start, end);
                    start = end;
                }
            }
            sum += score_seg(start, n);
            return ((sum + 64) >> 7).clamp(1, n as i64);
        }

        let body = (n - 6) / 2;
        let cap = if n < 32768 { 4096 } else if n < 131072 { 8192 } else { 16384 };
        let take = cap / 2;
        if body <= take {
            let mut pad = Vec::with_capacity(n + 8);
            pad.push(255);
            pad.extend_from_slice(b);
            pad.extend_from_slice(&[255; 7]);
            let use_tri = n <= 512;
            let mut sum = 0i64;
            let mut i = 0usize;
            while i < n {
                let x = u32::from_le_bytes(pad[i..i + 4].try_into().unwrap());
                sum += self.pt(prof, x, use_tri);
                i += 2;
            }
            return ((sum + 32) >> 6).clamp(1, n as i64);
        }

        // Endpoints
        let mut ends = self.pt(prof, u32::from_le_bytes([255, b[0], b[1], b[2]]), false);
        let mut idx = 2 * body + 2;
        while idx < n {
            let at = |j: usize| b.get(j).copied().unwrap_or(255);
            ends += self.pt(prof, u32::from_le_bytes([b[idx - 1], b[idx], at(idx + 1), at(idx + 2)]), false);
            idx += 2;
        }
        let var_dig = matches!(prof, 16 | 22);
        if use_mix24 && n >= 131072 {
            // 1536 x 16B = 24 KiB sampled!
            const WINDOWS: usize = 1536;
            const WIDTH: usize = 16;
            const PAIRS: usize = WINDOWS * (WIDTH / 2);
            let slack = body - PAIRS;
            let mut sum64 = 0i64;
            let mut sum4096 = 0i64;
            for i in 0..WINDOWS {
                let extra = ((u128::from(MIX24_FRAC[i]) * (2 * slack as u128)) >> 64) as usize & !1;
                let at = 1 + WIDTH * i + extra;
                let row = &b[at..at + WIDTH + 2];
                let b0 = row[0];
                if b0 < 128 && !(var_dig && b0.is_ascii_digit()) && row[8] == b0 && row[16] == b0 && row.iter().all(|&c| c == b0) {
                    sum4096 += (WIDTH as i64) * i64::from(self.rep[prof][b0 as usize]);
                } else {
                    for k in 0..8 {
                        let x = u32::from_le_bytes(row[2 * k..2 * k + 4].try_into().unwrap());
                        sum64 += self.pt(prof, x, false);
                    }
                }
            }
            let sample4096 = (sum64 << 6) + sum4096;
            let total = i128::from(ends) * 64 + i128::from(sample4096) * body as i128 / PAIRS as i128;
            return ((total + 2048) >> 12).clamp(1, n as i128) as i64;
        }

        const BLOCK: usize = 32;
        let count = cap / BLOCK;
        let slack = body - take;
        let mut sum64 = 0i64;
        let mut sum4096 = 0i64;
        for i in 0..count {
            let at = BLOCK * i + (paired_offset(2 * slack, i, count) & !1) + 1;
            let row = &b[at..at + BLOCK + 2];
            let b0 = row[0];
            if b0 < 128 && !(var_dig && b0.is_ascii_digit()) && row[16] == b0 && row[32] == b0 && row.iter().all(|&c| c == b0) {
                sum4096 += (BLOCK as i64) * i64::from(self.rep[prof][b0 as usize]);
            } else {
                for k in 0..16 {
                    let x = u32::from_le_bytes(row[2 * k..2 * k + 4].try_into().unwrap());
                    sum64 += self.pt(prof, x, false);
                }
            }
        }
        let sample4096 = (sum64 << 6) + sum4096;
        let total = i128::from(ends) * 64 + i128::from(sample4096) * body as i128 / take as i128;
        ((total + 2048) >> 12).clamp(1, n as i128) as i64
    }
}

fn main() {
    let t_start = Instant::now();
    let climb = PathBuf::from(std::env::var_os("TOCOLO_LIGHT_CLIMB")
        .expect("Set TOCOLO_LIGHT_CLIMB to the archived prototype workspace"));
    let data = std::env::var_os("TOCOLO_LIGHT_DATA").map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let v2_dir = data.join("target/lab/v2");
    let bdir = data.join("target/lab/boundary");
    let agent_dir = climb.join("target/climb/cache/agentlab");
    let proxy_dir = climb.join("target/climb/cache/all26");
    let out_dir = proxy_dir.join("out");
    fs::create_dir_all(&out_dir).unwrap();

    let rep_rates = load_repeat_rates(&climb.join("target/wasm32-unknown-unknown/debug/build/tocolo-light/a4e6b90e33435093/out/rates.bin"));
    let uruns = fs::read(climb.join("src/v2/runs.bin")).unwrap();

    let mut data = RowData { texts: vec![], y: vec![], base_w: vec![], is_agent: vec![], v2_ranges: vec![] };
    for (split, sc) in [
        ("fit", 1.0f32), ("formats", 0.5), ("sentences6", 1.0), ("wiki7", 1.0),
        ("commands10", 1.2), ("queries13", 1.2), ("technical14", 1.0), ("machine16", 1.0),
    ] {
        load_v2_split(&v2_dir, split, sc, &mut data);
    }
    let priors = compute_all26_priors(&bdir, &data);
    load_agentlab_all26(&agent_dir, &proxy_dir, &mut data);
    append_uniform_run_anchors(&rep_rates, &mut data);
    println!("Loaded {} total training rows across all 26 families in {:.1}s", data.texts.len(), t_start.elapsed().as_secs_f64());

    let four_tags = select_tags::<FOUR_SLOTS>(&data, 0xffff_ffff, true);
    let tri_tags = select_tags::<TRI_SLOTS>(&data, 0x00ff_ffff, false);
    let x1 = build_stage1_sparse(&data, &four_tags);

    // Train all 26 families across 16 parallel workers!
    let t_fit = Instant::now();
    let next_fam = AtomicUsize::new(0);
    let mut pairs_26 = vec![[0u8; PAIR_SLOTS]; N_FAMS];
    let mut fours_26 = vec![[0i8; FOUR_SLOTS]; N_FAMS];
    let mut tris_26 = vec![[0i8; TRI_SLOTS]; N_FAMS];

    let results: Vec<(usize, [u8; PAIR_SLOTS], [i8; FOUR_SLOTS], [i8; TRI_SLOTS])> = thread::scope(|s| {
        let mut handles = Vec::new();
        for _ in 0..16 {
            let nf = &next_fam; let xr = &x1; let dr = &data; let pr = &priors; let ft = &four_tags; let tt = &tri_tags;
            handles.push(s.spawn(move || {
                let mut local = Vec::new();
                loop {
                    let fi = nf.fetch_add(1, Ordering::Relaxed);
                    if fi >= N_FAMS { break; }
                    let tf = Instant::now();
                    let (p, f4) = fit_stage1_one(xr, dr, fi, &pr[fi]);
                    let t3 = fit_stage2_tri_one(dr, fi, &p, &f4, ft, tt);
                    println!("  Trained prof={fi:2} ({:17}) in {:.1}s", PROFILES[fi].0, tf.elapsed().as_secs_f64());
                    local.push((fi, p, f4, t3));
                }
                local
            }));
        }
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    for (fi, p, f4, t3) in results {
        pairs_26[fi] = p;
        fours_26[fi] = f4;
        tris_26[fi] = t3;
    }
    // Enforce >= +1/64 token per 2 bytes on all 98 uniform printable/whitespace ASCII 4-grams
    // so long embedded uniform runs inside Mode::Full / Stream / Fragment never quantize to 0.
    let mut uniform_bytes = vec![9u8, 10, 13];
    uniform_bytes.extend(32u8..=126);
    for fi in 0..N_FAMS {
        for &b in &uniform_bytes {
            let w = u32::from_le_bytes([b, b, b, b]);
            let hv4 = u64::from(w).wrapping_mul(MULT64);
            let s4 = (hv4 >> 48) as usize;
            assert_eq!(four_tags[s4], (hv4 >> 40) as u8);
            let pk = usize::from(b) | (usize::from(b) << 8);
            let cur = 2 * (i32::from(pairs_26[fi][pk]) - 64) + i32::from(fours_26[fi][s4]);
            if cur < 1 {
                fours_26[fi][s4] = (i32::from(fours_26[fi][s4]) + (1 - cur)).clamp(-128, 127) as i8;
            }
        }
    }
    println!("Trained ALL 26 families (Stage 1 + Stage 2) in {:.1}s!", t_fit.elapsed().as_secs_f64());

    // Extract Words128K de-interleaved (3-byte shared tags + 26 x 64 KiB nibble rows) from shared-17-all26.bin!
    let shared17 = fs::read(proxy_dir.join("shared-17-all26.bin")).unwrap();
    assert_eq!(shared17.len(), WORD_SLOTS * 16);
    let mut word_tags = vec![0u8; WORD_SLOTS * 3];
    let mut word_rows: Vec<Vec<u8>> = vec![vec![0u8; WORD_SLOTS / 2]; N_FAMS];
    for slot in 0..WORD_SLOTS {
        let base = slot * 16;
        word_tags[slot * 3..slot * 3 + 3].copy_from_slice(&shared17[base..base + 3]);
        for fi in 0..N_FAMS {
            let nib = (shared17[base + 3 + fi / 2] >> (4 * (fi % 2))) & 0xf;
            word_rows[fi][slot >> 1] |= nib << (4 * (slot & 1));
        }
    }

    // Export TLV3 v3 shared.bin and families.bin (lossless MST parent-delta!)
    let mut shared_bin = Vec::with_capacity(24 + FOUR_SLOTS + TRI_SLOTS + word_tags.len());
    shared_bin.extend_from_slice(b"TLV3");
    shared_bin.extend_from_slice(&3u32.to_le_bytes()); // format version 3!
    shared_bin.extend_from_slice(&(FOUR_SLOTS as u32).to_le_bytes());
    shared_bin.extend_from_slice(&(TRI_SLOTS as u32).to_le_bytes());
    shared_bin.extend_from_slice(&(WORD_SLOTS as u32).to_le_bytes());
    shared_bin.extend_from_slice(&0u32.to_le_bytes()); // reserved
    shared_bin.extend_from_slice(&four_tags);
    shared_bin.extend_from_slice(&tri_tags);
    shared_bin.extend_from_slice(&word_tags);
    fs::write(out_dir.join("shared.bin"), &shared_bin).unwrap();

    let pair_vecs: Vec<Vec<u8>> = pairs_26.iter().map(|a| a.to_vec()).collect();
    let four_vecs: Vec<Vec<u8>> = fours_26.iter().map(|a| a.iter().map(|&v| v as u8).collect()).collect();
    let tri_vecs: Vec<Vec<u8>> = tris_26.iter().map(|a| a.iter().map(|&v| v as u8).collect()).collect();
    let (order_p, parent_p) = build_mst(&pair_vecs);
    let (order_w, parent_w) = build_mst(&word_rows);

    // Encode word nibble deltas cleanly per-nibble mod 16 (maximizes 0x00 bytes when sibling families agree!)
    let mut words_enc = Vec::with_capacity(N_FAMS * (WORD_SLOTS / 2));
    for &fam_u8 in &order_w {
        let fam = fam_u8 as usize;
        let par = parent_w[fam];
        if par == 255 {
            words_enc.extend_from_slice(&word_rows[fam]);
        } else {
            let p = &word_rows[par as usize];
            for (&v, &pv) in word_rows[fam].iter().zip(p.iter()) {
                let lo = (v & 0xf).wrapping_sub(pv & 0xf) & 0xf;
                let hi = ((v >> 4).wrapping_sub(pv >> 4)) & 0xf;
                words_enc.push(lo | (hi << 4));
            }
        }
    }

    let mut fam_bin = Vec::new();
    fam_bin.extend_from_slice(b"TLV3");
    fam_bin.extend_from_slice(&3u32.to_le_bytes());
    fam_bin.extend_from_slice(&(N_FAMS as u32).to_le_bytes());
    fam_bin.extend_from_slice(&(FOUR_SLOTS as u32).to_le_bytes());
    fam_bin.extend_from_slice(&(TRI_SLOTS as u32).to_le_bytes());
    fam_bin.extend_from_slice(&(WORD_SLOTS as u32).to_le_bytes());
    fam_bin.extend_from_slice(&order_p);
    fam_bin.extend_from_slice(&parent_p);
    fam_bin.extend_from_slice(&order_w);
    fam_bin.extend_from_slice(&parent_w);
    fam_bin.extend_from_slice(&encode_mst(&pair_vecs, &order_p, &parent_p));
    fam_bin.extend_from_slice(&encode_mst(&four_vecs, &order_p, &parent_p));
    fam_bin.extend_from_slice(&encode_mst(&tri_vecs, &order_p, &parent_p));
    fam_bin.extend_from_slice(&words_enc);
    fs::write(out_dir.join("families.bin"), &fam_bin).unwrap();
    println!("Wrote shared.bin ({} B) and families.bin ({} B)", shared_bin.len(), fam_bin.len());

    // Derive Universal row 26 exactly as build.rs will!
    let mut u_pair = [0u8; PAIR_SLOTS];
    for i in 0..PAIR_SLOTS {
        let mut vals = [0i32; 10];
        for (k, &fi) in FRONTIER.iter().enumerate() { vals[k] = i32::from(pairs_26[fi][i]); }
        u_pair[i] = median10(vals).clamp(0, 255) as u8;
    }
    let mut u_four = [0i8; FOUR_SLOTS];
    for i in 0..FOUR_SLOTS {
        let mut vals = [0i32; 10];
        for (k, &fi) in FRONTIER.iter().enumerate() { vals[k] = i32::from(fours_26[fi][i]); }
        u_four[i] = median10(vals).clamp(-128, 127) as i8;
    }
    let mut u_tri = [0i8; TRI_SLOTS];
    for i in 0..TRI_SLOTS {
        let mut vals = [0i32; 10];
        for (k, &fi) in FRONTIER.iter().enumerate() { vals[k] = i32::from(tris_26[fi][i]); }
        u_tri[i] = median10(vals).clamp(-128, 127) as i8;
    }
    let mut u_words = vec![0u8; WORD_SLOTS / 2];
    for slot in 0..WORD_SLOTS {
        let mut vals = [0i32; 10];
        let mut nz = 0usize;
        for (k, &fi) in FRONTIER.iter().enumerate() {
            let v = (word_rows[fi][slot >> 1] >> (4 * (slot & 1))) & 0xf;
            if v != 0 { nz += 1; }
            vals[k] = i32::from(v);
        }
        // Only populate Universal word entry when >= 8 of 10 frontier families agree it's consistent
        if nz >= 8 {
            let mut active: Vec<i32> = vals.into_iter().filter(|&v| v > 0).collect();
            active.sort_unstable();
            let med = active[active.len() / 2] as u8;
            u_words[slot >> 1] |= med << (4 * (slot & 1));
        }
    }
    let mut u_rep = [0i16; 256];
    for b in 0..256 {
        let mut vals = [0i32; 10];
        for (k, &fi) in FRONTIER.iter().enumerate() { vals[k] = i32::from(rep_rates[fi][b]); }
        u_rep[b] = median10(vals) as i16;
    }
    pairs_26.push(u_pair);
    fours_26.push(u_four);
    tris_26.push(u_tri);
    word_rows.push(u_words);
    let mut rep_all: Vec<[i16; 256]> = rep_rates.to_vec();
    rep_all.push(u_rep);

    let model = FullModel {
        four_tags,
        tri_tags,
        word_tags,
        pair: pairs_26,
        four: fours_26,
        tri: tris_26,
        words: word_rows,
        rep: rep_all,
    };

    // Evaluate ALL 26 families (exact 19, proxies 7, Universal 26) on v2 dev panels (NO policy19!)
    println!("\n=== ALL-26 + UNIVERSAL EVALUATION ON V2 DEV PANELS (sampled 16 KiB) ===");
    for panel in ["phrases21", "requests9", "field14", "read18", "documents17", "challenge10"] {
        let d = v2_dir.join(panel);
        let texts: Vec<Vec<u8>> = BufReader::new(fs::File::open(d.join("texts.jsonl")).unwrap())
            .lines()
            .map(|l| serde_json::from_str::<String>(&l.unwrap()).unwrap().into_bytes())
            .collect();
        let ys: Vec<[i64; N_FAMS]> = BufReader::new(fs::File::open(d.join("labels.tsv")).unwrap())
            .lines()
            .map(|l| {
                let mut r = [0i64; N_FAMS];
                for (j, tok) in l.unwrap().split('\t').enumerate() { if j < N_FAMS { r[j] = tok.parse().unwrap(); } }
                r
            })
            .collect();
        let mut ex_y = 0i64; let mut ex_abs = 0i64;
        let mut pr_y = 0i64; let mut pr_abs = 0i64;
        let mut un_y = 0i64; let mut un_abs = 0i64;
        let mut per_proxy = [(0i64, 0i64); N_FAMS];
        for (t, yrow) in texts.iter().zip(ys.iter()) {
            if t.is_empty() { continue; }
            let u_est = model.count_selective(t, 26, &uruns, false);
            for fi in 0..N_FAMS {
                let est = model.count_selective(t, fi, &uruns, false);
                let y = yrow[fi];
                let d = (est - y).abs();
                if PROFILES[fi].1 { ex_y += y; ex_abs += d; }
                else { pr_y += y; pr_abs += d; per_proxy[fi].0 += d; per_proxy[fi].1 += y; }
                if FRONTIER.contains(&fi) {
                    un_y += y;
                    un_abs += (u_est - y).abs();
                }
            }
        }
        println!(
            "  {:13} | Exact19 WAPE={:5.2}% | Proxy7 WAPE={:5.2}% | Univ-vs-10Frontier={:5.2}%",
            panel,
            ex_abs as f64 / ex_y as f64 * 100.0,
            pr_abs as f64 / pr_y as f64 * 100.0,
            un_abs as f64 / un_y as f64 * 100.0
        );
        if panel == "documents17" || panel == "field14" {
            print!("    Proxies:");
            for fi in [2, 3, 4, 6, 17, 23, 24] {
                print!(" {}={:.2}%", PROFILES[fi].0, per_proxy[fi].0 as f64 / per_proxy[fi].1 as f64 * 100.0);
            }
            println!();
        }
    }

    // Compare 16 KiB vs mix24 (24 KiB >= 128 KiB) across ALL 19 exact families on agent panels!
    println!("\n=== ALL-19 EXACT FAMILIES ON AGENT PANELS: 16 KiB vs mix24 (24 KiB >= 128 KiB) ===");
    let exact19: Vec<usize> = (0..N_FAMS).filter(|&i| PROFILES[i].1).collect();
    for (pname, dir, key) in [
        ("val/plain", agent_dir.join("recheck/truth/validation/plain"), "reference"),
        ("val/rec", agent_dir.join("recheck/truth/validation/records"), "reference"),
        ("coding/rec", agent_dir.join("recheck/truth/coding/records"), "reference"),
        ("smith/plain", agent_dir.join("recheck/truth/smith/plain"), "reference"),
        ("smith/rec", agent_dir.join("recheck/truth/smith/records"), "reference"),
        ("transfer/rec", agent_dir.join("recheck/truth/transfer/records"), "reference"),
        ("code/plain", agent_dir.join("shapes/confirm/code/plain"), "regular"),
        ("code/rec", agent_dir.join("shapes/confirm/code/records"), "regular"),
        ("search/plain", agent_dir.join("shapes/confirm/search/plain"), "regular"),
        ("search/rec", agent_dir.join("shapes/confirm/search/records"), "regular"),
        ("multi/rec", agent_dir.join("shapes/confirm/multibyte/records"), "regular"),
    ] {
        let texts: Vec<Vec<u8>> = serde_json::from_slice::<Vec<String>>(&fs::read(dir.join("text.json")).unwrap())
            .unwrap()
            .into_iter()
            .map(|s| s.into_bytes())
            .collect();
        for use_mix24 in [false, true] {
            let mut sum_y = 0i64; let mut sum_abs = 0i64;
            let mut o5 = 0usize; let mut o10 = 0usize;
            for &fi in &exact19 {
                let jval: serde_json::Value = serde_json::from_slice(&fs::read(dir.join(format!("{fi}.json"))).unwrap()).unwrap();
                let ys: Vec<i64> = jval[key].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
                for (t, &y) in texts.iter().zip(ys.iter()) {
                    let est = model.count_selective(t, fi, &uruns, use_mix24);
                    let d = (est - y).abs();
                    sum_y += y; sum_abs += d;
                    if 20 * d > y { o5 += 1; }
                    if 10 * d > y { o10 += 1; }
                }
            }
            let tag = if use_mix24 { "mix24" } else { "16KiB" };
            println!("  {:13} [{}] | WAPE={:5.2}% | >5%={:4} | >10%={:3}",
                pname, tag, sum_abs as f64 / sum_y as f64 * 100.0, o5, o10);
        }
    }
    println!("\nTotal all26-fit runtime: {:.1}s", t_start.elapsed().as_secs_f64());
}
