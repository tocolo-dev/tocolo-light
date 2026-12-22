//! Reproducible standalone trainer for unified all-26 `TLV3` v5 tables
//! (`src/v3/shared.bin` and `src/v3/families.bin`).
//!
//! Compile and run with no external crates:
//!
//! ```sh
//! rustc --edition 2024 -C opt-level=3 lab/train_v3.rs -o target/train_v3
//! target/train_v3 \
//!   --v2-dir target/lab/v2 \
//!   --boundary-dir target/lab/boundary \
//!   --agent-dir /path/to/agentlab \
//!   --proxy-dir /path/to/all26 \
//!   --rates /path/to/out/rates.bin \
//!   --words-dir src/v3 \
//!   --out-dir target/v3_rebuilt
//! ```
//!
//! Pass `--check` to verify byte-for-byte identity against `--out-dir`
//! (`shared.bin` and `families.bin`) without overwriting them.

use std::{
    collections::{HashMap, HashSet},
    env, fs,
    io::{BufRead, BufReader, Cursor, Read},
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
    thread,
    time::Instant,
};

const N_FAMS: usize = 26;
const PAIR_SLOTS: usize = 1 << 16;
const FOUR_SLOTS: usize = 1 << 16;
const TRI_SLOTS: usize = 1 << 15;
const WORD_SLOTS: usize = 1 << 17;
const WORD_BUCKETS: usize = WORD_SLOTS / 4;
const MULT64: u64 = 0x9e37_79b9_7f4a_7c15;
const MULT32: u32 = 0x9e37_79b9;
const TLV3_VERSION: u32 = 5;
const FRONTIER: [usize; 10] = [0, 3, 5, 6, 8, 11, 12, 15, 17, 21];

// (name, has_local_exact_agentlab_counts, has_exact_boundary_starts)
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
    ("kimi", true, false),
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

#[inline(always)]
const fn four_slot_tag(w: u32) -> (usize, u8) {
    let h = w.wrapping_mul(MULT32);
    ((h >> 16) as usize, (h >> 8) as u8)
}

#[inline(always)]
const fn tri_slot_tag(w: u32) -> (usize, u8) {
    let h = (w & 0xff_ffff).wrapping_mul(MULT32);
    ((h >> 17) as usize, (h >> 9) as u8)
}

#[inline(always)]
const fn is_trail_punct(b: u8) -> bool {
    const LO: u64 = (1u64 << b'!')
        | (1u64 << b'"')
        | (1u64 << b'\'')
        | (1u64 << b')')
        | (1u64 << b',')
        | (1u64 << b'.')
        | (1u64 << b':')
        | (1u64 << b';')
        | (1u64 << b'?');
    (b < 64 && ((LO >> b) & 1) != 0) || (b & !0x20) == b']'
}

#[inline(always)]
const fn is_peel_prev(b: u8) -> bool {
    b >= 0x80 || b.is_ascii_alphanumeric()
}

#[inline(always)]
fn spaces(word: u64) -> u64 {
    const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    let x = word ^ 0x2020_2020_2020_2020;
    let bits = !(((x & LOW) + LOW) | x | LOW);
    bits.wrapping_mul(0x0002_0408_1020_4081) >> 56
}

fn u32le(r: &mut impl Read) -> u32 {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).unwrap();
    u32::from_le_bytes(b)
}

fn unescape_json_str(line: &str) -> Vec<u8> {
    let b = line.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 1;
    let end = b.len() - 1;
    while i < end {
        if b[i] == b'\\' {
            i += 1;
            match b[i] {
                b'"' => out.push(b'"'),
                b'\\' => out.push(b'\\'),
                b'/' => out.push(b'/'),
                b'b' => out.push(8),
                b'f' => out.push(12),
                b'n' => out.push(b'\n'),
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                b'u' => {
                    let h = u16::from_str_radix(std::str::from_utf8(&b[i + 1..i + 5]).unwrap(), 16)
                        .unwrap();
                    i += 4;
                    let cp = if (0xD800..=0xDBFF).contains(&h) {
                        let l =
                            u16::from_str_radix(std::str::from_utf8(&b[i + 3..i + 7]).unwrap(), 16)
                                .unwrap();
                        i += 6;
                        0x10000 + ((u32::from(h) - 0xD800) << 10) + (u32::from(l) - 0xDC00)
                    } else {
                        u32::from(h)
                    };
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(
                        char::from_u32(cp).unwrap().encode_utf8(&mut buf).as_bytes(),
                    );
                }
                c => out.push(c),
            }
            i += 1;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    out
}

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
    let texts: Vec<Vec<u8>> = BufReader::new(fs::File::open(d.join("texts.jsonl")).unwrap())
        .lines()
        .map(|l| unescape_json_str(&l.unwrap()))
        .collect();
    let ys: Vec<[f32; N_FAMS]> = BufReader::new(fs::File::open(d.join("labels.tsv")).unwrap())
        .lines()
        .map(|l| {
            let mut row = [0f32; N_FAMS];
            for (j, tok) in l.unwrap().split('\t').enumerate() {
                if j < N_FAMS {
                    row[j] = tok.parse().unwrap();
                }
            }
            row
        })
        .collect();
    for (t, y) in texts.into_iter().zip(ys.into_iter()) {
        let ymean: f32 = y.iter().sum::<f32>() / N_FAMS as f32;
        out.texts.push(t);
        out.y.push(y);
        out.base_w.push(domain_scale / ymean.max(12.0));
        out.is_agent.push(false);
    }
    out.v2_ranges
        .push((name.to_string(), start, out.texts.len()));
}

fn load_agentlab(agent_dir: &Path, proxy_dir: &Path, out: &mut RowData) {
    let mut design_texts = Vec::with_capacity(130_706);
    {
        let mut cur =
            Cursor::new(fs::read(agent_dir.join("adapt/literal/natural/design.bin")).unwrap());
        let n_rows = u32le(&mut cur) as usize;
        for _ in 0..n_rows {
            let n = u32le(&mut cur) as usize;
            for _ in 0..5 {
                let _ = u32le(&mut cur);
            }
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
        for (j, ch) in fs::read(&path).unwrap().chunks_exact(4).enumerate() {
            design_y[j][p] = u32::from_le_bytes(ch.try_into().unwrap()) as f32;
        }
    }
    for (t, y) in design_texts.into_iter().zip(design_y.into_iter()) {
        let ymean: f32 = y.iter().sum::<f32>() / N_FAMS as f32;
        out.texts.push(t);
        out.y.push(y);
        out.base_w.push(2.0 / ymean.max(32.0));
        out.is_agent.push(true);
    }
    let es = out.texts.len();
    for (rel, sc) in [
        ("web_fit/risk.bin", 4.0f32),
        ("web_fit/du.bin", 4.0),
        ("web_fit/groups.bin", 4.0),
        ("structure/tiles.bin", 1.5),
        ("passages/context.bin", 2.0),
        ("passages/documents.bin", 1.0),
        ("shapes/symbol.bin", 3.0),
        ("shapes/keyword.bin", 3.0),
        ("shapes/format.bin", 3.0),
    ] {
        let mut cur = Cursor::new(fs::read(agent_dir.join(rel)).unwrap());
        let n_rows = u32le(&mut cur) as usize;
        for _ in 0..n_rows {
            let n = u32le(&mut cur) as usize;
            let mut buf = vec![0u8; n];
            cur.read_exact(&mut buf).unwrap();
            out.texts.push(buf);
            out.y.push([0f32; N_FAMS]);
            out.base_w.push(sc);
            out.is_agent.push(true);
        }
    }
    let extra_total = out.texts.len() - es;
    for p in 0..N_FAMS {
        let path = if PROFILES[p].1 {
            agent_dir.join(format!("shapes/train/reference-{p}.bin"))
        } else {
            proxy_dir.join(format!("reference-{p}.bin"))
        };
        let raw = fs::read(&path).unwrap();
        assert_eq!(raw.len(), extra_total * 4);
        for (j, ch) in raw.chunks_exact(4).enumerate() {
            out.y[es + j][p] = u32::from_le_bytes(ch.try_into().unwrap()) as f32;
        }
    }
    for j in es..out.texts.len() {
        let ymean: f32 = out.y[j].iter().sum::<f32>() / N_FAMS as f32;
        out.base_w[j] /= ymean.max(32.0);
    }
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

fn append_uniform_run_anchors(rep_rates: &[[i16; 256]; N_FAMS], out: &mut RowData) {
    let mut bytes = vec![9u8, 10, 13];
    bytes.extend(32u8..=126);
    for b in bytes {
        let mut y = [0f32; N_FAMS];
        for f in 0..N_FAMS {
            let num = (f64::from(rep_rates[f][b as usize]) * 768.0 + 2048.0).floor() / 4096.0;
            y[f] = ((num * 256.0 / 768.0).max(1.0)) as f32;
        }
        out.texts.push(vec![b; 256]);
        out.y.push(y);
        out.base_w.push(8.0);
        out.is_agent.push(false);
    }
}

fn compute_pair2_priors(bdir: &Path, data: &RowData) -> Vec<Vec<f64>> {
    let span_slices = [
        ("profiles", data.v2_ranges[0].1, data.v2_ranges[1].2),
        ("language", data.v2_ranges[2].1, data.v2_ranges[2].2),
        ("world", data.v2_ranges[3].1, data.v2_ranges[3].2),
        ("commands", data.v2_ranges[4].1, data.v2_ranges[4].2),
        ("queries", data.v2_ranges[5].1, data.v2_ranges[5].2),
        ("technical", data.v2_ranges[6].1, data.v2_ranges[6].2),
        ("machine", data.v2_ranges[7].1, data.v2_ranges[7].2),
    ];
    let mut coarse = vec![0usize; PAIR_SLOTS];
    for a in 0..256 {
        for b in 0..256 {
            coarse[a | (b << 8)] = byte_group(a as u8) * 17 + byte_group(b as u8);
        }
    }
    let span_fams: Vec<usize> = (0..N_FAMS).filter(|&i| PROFILES[i].2).collect();
    let span_priors: Vec<(usize, Vec<f64>)> = thread::scope(|s| {
        let hs: Vec<_> = span_fams
            .iter()
            .map(|&fi| {
                let fam = PROFILES[fi].0;
                let cr = &coarse;
                let sr = &span_slices;
                s.spawn(move || {
                    let mut ob = vec![0.0f64; PAIR_SLOTS];
                    let mut freq = vec![0.0f64; PAIR_SLOTS];
                    for &(sdir, lo, hi) in sr {
                        let starts =
                            fs::read(bdir.join(sdir).join(format!("{fam}.starts"))).unwrap();
                        let mut off = 0usize;
                        for idx in lo..hi {
                            let t = &data.texts[idx];
                            let n = t.len();
                            let st = &starts[off..off + n];
                            off += n;
                            if n == 0 || st[0] != 1 {
                                continue;
                            }
                            let k0 = 255usize | (usize::from(t[0]) << 8);
                            ob[k0] += f64::from(st[0]);
                            freq[k0] += 1.0;
                            for i in 1..n {
                                let kk = usize::from(t[i - 1]) | (usize::from(t[i]) << 8);
                                ob[kk] += f64::from(st[i]);
                                freq[kk] += 1.0;
                            }
                        }
                    }
                    let mut go = [0.25f64; 17 * 17];
                    let mut gd = [1.0f64; 17 * 17];
                    for p in 0..PAIR_SLOTS {
                        let g = cr[p];
                        go[g] += ob[p];
                        gd[g] += freq[p];
                    }
                    let mut pr = vec![0.0f64; PAIR_SLOTS];
                    for p in 0..PAIR_SLOTS {
                        let g = cr[p];
                        pr[p] = (ob[p] + 2.0 * go[g] / gd[g]) / (freq[p] + 2.0);
                    }
                    for a in 0..256 {
                        pr[a | (255 << 8)] = 0.0;
                    }
                    (fi, pr)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut priors = vec![vec![0.0f64; PAIR_SLOTS]; N_FAMS];
    for (fi, pr) in span_priors {
        priors[fi] = pr;
    }
    let v2_end = data.v2_ranges.last().unwrap().2;
    let m = span_fams.len();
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
    for a in 0..m {
        for b in 0..a {
            gram[a][b] = gram[b][a];
        }
    }
    for fi in 0..N_FAMS {
        if PROFILES[fi].2 {
            continue;
        }
        let mut rhs = vec![0.0f64; m];
        for idx in (0..v2_end).step_by(4) {
            let w = f64::from(data.base_w[idx]);
            let yt = f64::from(data.y[idx][fi]);
            for a in 0..m {
                rhs[a] += w * yt * f64::from(data.y[idx][span_fams[a]]);
            }
        }
        let mut c = vec![1.0 / m as f64; m];
        let lam = 1e-4 * (0..m).map(|a| gram[a][a]).sum::<f64>() / m as f64;
        for _ in 0..200 {
            for a in 0..m {
                let mut dot = 0.0;
                for b in 0..m {
                    if b != a {
                        dot += gram[a][b] * c[b];
                    }
                }
                c[a] = ((rhs[a] - dot + lam / m as f64) / (gram[a][a] + lam)).max(0.0);
            }
        }
        let csum: f64 = c.iter().sum();
        let mut pr = vec![0.0f64; PAIR_SLOTS];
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
    }
    priors
}

struct SparseMatrix {
    row_ptr: Vec<usize>,
    col_idx: Vec<u32>,
    col_val: Vec<i16>,
    csc_ptr: Vec<usize>,
    csc_row: Vec<u32>,
    csc_val: Vec<i16>,
    n_rows: usize,
    n_cols: usize,
}

fn build_sparse_pair2(data: &RowData, four_tags: Option<&[u8]>, threads: usize) -> SparseMatrix {
    let n_texts = data.texts.len();
    let n_cols = if four_tags.is_some() {
        PAIR_SLOTS + FOUR_SLOTS
    } else {
        PAIR_SLOTS
    };
    let chunks: Vec<Vec<Vec<(u32, i16)>>> = thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|tid| {
                let lo = n_texts * tid / threads;
                let hi = n_texts * (tid + 1) / threads;
                s.spawn(move || {
                    let mut rows_out = Vec::with_capacity((hi - lo) * 2);
                    let mut counts = vec![0i32; n_cols];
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
                        if is_agent {
                            padded.extend_from_slice(b"\"}\n");
                        } else {
                            padded.extend_from_slice(&[255, 255, 255]);
                        }
                        padded.extend_from_slice(text);
                        padded.extend_from_slice(&[255, 255, 255]);
                        for start in [0usize, 1usize] {
                            let mut add_win = |w: u32, sign: i32| {
                                let p0 = (w & 0xffff) as usize;
                                let p1 = ((w >> 8) & 0xffff) as usize;
                                if counts[p0] == 0 {
                                    active.push(p0);
                                }
                                counts[p0] += sign;
                                if counts[p1] == 0 {
                                    active.push(p1);
                                }
                                counts[p1] += sign;
                                if let Some(tags) = four_tags {
                                    let (slot, tag) = four_slot_tag(w);
                                    if tags[slot] == tag {
                                        let h = PAIR_SLOTS + slot;
                                        if counts[h] == 0 {
                                            active.push(h);
                                        }
                                        counts[h] += sign;
                                    }
                                }
                            };
                            if is_agent {
                                let pre = [b'"', b'}', b'\n', 255, 255];
                                add_win(
                                    u32::from_le_bytes(pre[start..start + 4].try_into().unwrap()),
                                    -1,
                                );
                                let mut pos = start;
                                let limit = 3 + text.len() + 2;
                                while pos + 4 <= limit {
                                    add_win(
                                        u32::from_le_bytes(
                                            padded[pos..pos + 4].try_into().unwrap(),
                                        ),
                                        1,
                                    );
                                    pos += 2;
                                }
                            } else {
                                let mut i = start;
                                while i < text.len() {
                                    add_win(
                                        u32::from_le_bytes(
                                            padded[2 + i..6 + i].try_into().unwrap(),
                                        ),
                                        1,
                                    );
                                    i += 2;
                                }
                            }
                            let mut row = Vec::with_capacity(active.len());
                            for j in active.drain(..) {
                                let c = std::mem::take(&mut counts[j]);
                                if c != 0 {
                                    row.push((
                                        j as u32,
                                        c.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                                    ));
                                }
                            }
                            row.sort_unstable_by_key(|x| x.0);
                            rows_out.push(row);
                        }
                    }
                    rows_out
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let n_rows = n_texts * 2;
    let mut row_ptr = Vec::with_capacity(n_rows + 1);
    row_ptr.push(0);
    let mut col_counts = vec![0usize; n_cols];
    let mut nnz = 0usize;
    for rows in &chunks {
        for r in rows {
            nnz += r.len();
            row_ptr.push(nnz);
            for &(c, _) in r {
                col_counts[c as usize] += 1;
            }
        }
    }
    let mut col_idx = Vec::with_capacity(nnz);
    let mut col_val = Vec::with_capacity(nnz);
    for rows in chunks {
        for r in rows {
            for (c, v) in r {
                col_idx.push(c);
                col_val.push(v);
            }
        }
    }
    let mut csc_ptr = vec![0usize; n_cols + 1];
    for c in 0..n_cols {
        csc_ptr[c + 1] = csc_ptr[c] + col_counts[c];
    }
    let mut csc_row = vec![0u32; nnz];
    let mut csc_val = vec![0i16; nnz];
    let mut cur = csc_ptr[..n_cols].to_vec();
    for r in 0..n_rows {
        for p in row_ptr[r]..row_ptr[r + 1] {
            let c = col_idx[p] as usize;
            let dst = cur[c];
            csc_row[dst] = r as u32;
            csc_val[dst] = col_val[p];
            cur[c] = dst + 1;
        }
    }
    SparseMatrix {
        row_ptr,
        col_idx,
        col_val,
        csc_ptr,
        csc_row,
        csc_val,
        n_rows,
        n_cols,
    }
}

fn fit_stage1_one(
    x: &SparseMatrix,
    data: &RowData,
    fi: usize,
    pair_prior: &[f64],
    pen_pair: f64,
    pen_four: f64,
) -> (Vec<u8>, Vec<i8>) {
    let n_rows = x.n_rows;
    let n_cols = x.n_cols;
    let mut y = vec![0.0f64; n_rows];
    let mut w_row = vec![0.0f64; n_rows];
    for (i, &yi) in data.y.iter().enumerate() {
        if data.texts[i].is_empty() {
            continue;
        }
        let val = f64::from(yi[fi]);
        let sc = f64::from(data.base_w[i]);
        y[2 * i] = val;
        y[2 * i + 1] = if data.is_agent[i] {
            val
        } else {
            (val - 1.0).max(0.0)
        };
        w_row[2 * i] = sc;
        w_row[2 * i + 1] = sc;
    }
    let mut prior = vec![0.0f64; n_cols];
    prior[..PAIR_SLOTS].copy_from_slice(pair_prior);
    let mut pen = vec![pen_four; n_cols];
    for p in pen.iter_mut().take(PAIR_SLOTS) {
        *p = pen_pair;
    }
    let mut res0 = vec![0.0f64; n_rows];
    for r in 0..n_rows {
        let mut s = 0.0;
        for p in x.row_ptr[r]..x.row_ptr[r + 1] {
            s += f64::from(x.col_val[p]) * prior[x.col_idx[p] as usize];
        }
        res0[r] = (y[r] - s) * w_row[r];
    }
    let mut diag = vec![0.0f64; n_cols];
    let mut rhs = vec![0.0f64; n_cols];
    for c in 0..n_cols {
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
    let mut u = vec![0.0f64; n_cols];
    let mut r_cg = rhs;
    let mut d_cg: Vec<f64> = (0..n_cols).map(|c| r_cg[c] * inv[c]).collect();
    let mut norm: f64 = (0..n_cols).map(|c| r_cg[c] * d_cg[c]).sum();
    let norm0 = norm.max(1e-30);
    let mut xd = vec![0.0f64; n_rows];
    let mut ap = vec![0.0f64; n_cols];
    for _ in 0..45 {
        if norm / norm0 < 1e-8 {
            break;
        }
        for r in 0..n_rows {
            let mut s = 0.0;
            for p in x.row_ptr[r]..x.row_ptr[r + 1] {
                s += f64::from(x.col_val[p]) * d_cg[x.col_idx[p] as usize];
            }
            xd[r] = s * w_row[r];
        }
        let mut denom = 0.0;
        for c in 0..n_cols {
            let mut s = pen[c] * d_cg[c];
            for p in x.csc_ptr[c]..x.csc_ptr[c + 1] {
                s += f64::from(x.csc_val[p]) * xd[x.csc_row[p] as usize];
            }
            ap[c] = s;
            denom += d_cg[c] * s;
        }
        let alpha = norm / denom.max(1e-30);
        let mut new_norm = 0.0;
        for c in 0..n_cols {
            u[c] += alpha * d_cg[c];
            r_cg[c] -= alpha * ap[c];
            new_norm += r_cg[c] * r_cg[c] * inv[c];
        }
        let beta = new_norm / norm.max(1e-30);
        for c in 0..n_cols {
            d_cg[c] = r_cg[c] * inv[c] + beta * d_cg[c];
        }
        norm = new_norm;
    }
    let mut wi = vec![0i32; n_cols];
    let mut pri64 = vec![0.0f64; n_cols];
    for c in 0..n_cols {
        pri64[c] = prior[c] * 64.0;
        let (lo, hi) = if c < PAIR_SLOTS {
            (-64, 191)
        } else {
            (-128, 127)
        };
        wi[c] = ((prior[c] + u[c]) * 64.0)
            .round()
            .clamp(lo as f64, hi as f64) as i32;
    }
    let mut err64 = vec![0.0f64; n_rows];
    for r in 0..n_rows {
        let mut s = 0i64;
        for p in x.row_ptr[r]..x.row_ptr[r + 1] {
            s += i64::from(x.col_val[p]) * i64::from(wi[x.col_idx[p] as usize]);
        }
        err64[r] = y[r] * 64.0 - s as f64;
    }
    let mut order: Vec<(usize, f64)> = (0..n_cols)
        .filter_map(|c| {
            let p0 = x.csc_ptr[c];
            let p1 = x.csc_ptr[c + 1];
            if p0 == p1 {
                return None;
            }
            let d: f64 = (p0..p1)
                .map(|p| {
                    let v = f64::from(x.csc_val[p]);
                    v * v * w_row[x.csc_row[p] as usize]
                })
                .sum();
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
            let (lo, hi) = if c < PAIR_SLOTS {
                (-64, 191)
            } else {
                (-128, 127)
            };
            let next = (wi[c] + (mom / (d + pen[c])).round() as i32).clamp(lo, hi);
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
        if !changed {
            break;
        }
        order.reverse();
    }
    let mut base = vec![0u8; PAIR_SLOTS];
    let mut four = vec![0i8; if n_cols > PAIR_SLOTS { FOUR_SLOTS } else { 0 }];
    for c in 0..PAIR_SLOTS {
        base[c] = (wi[c] + 64) as u8;
    }
    if n_cols > PAIR_SLOTS {
        for c in 0..FOUR_SLOTS {
            four[c] = wi[PAIR_SLOTS + c] as i8;
        }
    }
    (base, four)
}

fn collect_4gram_stats_all26(
    data: &RowData,
    pair_only: &[Vec<u8>],
    threads: usize,
) -> HashMap<u32, (u32, f32, [f32; N_FAMS])> {
    let n_texts = data.texts.len();
    let maps: Vec<HashMap<u32, (u32, f32, [f32; N_FAMS])>> = thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|tid| {
                let lo = n_texts * tid / threads;
                let hi = n_texts * (tid + 1) / threads;
                s.spawn(move || {
                    let mut m: HashMap<u32, (u32, f32, [f32; N_FAMS])> =
                        HashMap::with_capacity(200_000);
                    let mut padded = Vec::with_capacity(65550);
                    let mut seen: HashMap<u32, i32> = HashMap::with_capacity(256);
                    for idx in lo..hi {
                        let t = &data.texts[idx];
                        if t.is_empty() {
                            continue;
                        }
                        let is_agent = data.is_agent[idx];
                        let sc = data.base_w[idx];
                        padded.clear();
                        if is_agent {
                            padded.extend_from_slice(b"\"}\n");
                        } else {
                            padded.extend_from_slice(&[255, 255, 255]);
                        }
                        padded.extend_from_slice(t);
                        padded.extend_from_slice(&[255, 255, 255]);
                        seen.clear();
                        let mut s_pair = [0i64; N_FAMS];
                        let mut add = |w: u32, sign: i32| {
                            *seen.entry(w).or_insert(0) += sign;
                            let p0 = (w & 0xffff) as usize;
                            let p1 = ((w >> 8) & 0xffff) as usize;
                            let sg = i64::from(sign);
                            for k in 0..N_FAMS {
                                s_pair[k] += sg
                                    * (i64::from(pair_only[k][p0]) + i64::from(pair_only[k][p1])
                                        - 128);
                            }
                        };
                        if is_agent {
                            let pre = [b'"', b'}', b'\n', 255, 255];
                            add(u32::from_le_bytes(pre[0..4].try_into().unwrap()), -1);
                            let mut pos = 0;
                            let limit = 3 + t.len() + 2;
                            while pos + 4 <= limit {
                                add(
                                    u32::from_le_bytes(padded[pos..pos + 4].try_into().unwrap()),
                                    1,
                                );
                                pos += 2;
                            }
                        } else {
                            let mut i = 0;
                            while i < t.len() {
                                add(
                                    u32::from_le_bytes(padded[2 + i..6 + i].try_into().unwrap()),
                                    1,
                                );
                                i += 2;
                            }
                        }
                        let mut res = [0.0f32; N_FAMS];
                        for k in 0..N_FAMS {
                            res[k] = data.y[idx][k] - (s_pair[k] as f32) / 64.0;
                        }
                        for (&w, &c) in &seen {
                            if c == 0 {
                                continue;
                            }
                            let cf = c as f32;
                            let e = m.entry(w).or_insert((0, 0.0, [0.0; N_FAMS]));
                            e.0 += c.unsigned_abs();
                            e.1 += cf * cf * sc;
                            for k in 0..N_FAMS {
                                e.2[k] += cf * sc * res[k];
                            }
                        }
                    }
                    m
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut merged: HashMap<u32, (u32, f32, [f32; N_FAMS])> = HashMap::with_capacity(2_500_000);
    for m in maps {
        for (w, (c, h, g)) in m {
            let e = merged.entry(w).or_insert((0, 0.0, [0.0; N_FAMS]));
            e.0 += c;
            e.1 += h;
            for k in 0..N_FAMS {
                e.2[k] += g[k];
            }
        }
    }
    merged
}

fn select_four_tags(stats: &HashMap<u32, (u32, f32, [f32; N_FAMS])>) -> Vec<u8> {
    let mut by_freq: Vec<(u32, u32)> = stats
        .iter()
        .filter(|&(_, &(c, _, _))| c >= 3)
        .map(|(&w, &(c, _, _))| (c, w))
        .collect();
    by_freq.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let top_k: HashSet<u32> = by_freq.iter().take(32768).map(|&(_, w)| w).collect();
    let mut best_score = vec![-1.0f64; FOUR_SLOTS];
    let mut best_w = vec![0u32; FOUR_SLOTS];
    for (&w, &(c, h, g)) in stats {
        if c < 3 {
            continue;
        }
        let g2: f64 = g.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let score = if top_k.contains(&w) {
            1e18 + f64::from(c)
        } else {
            g2 / (f64::from(h) + 100.0)
        };
        let (slot, _) = four_slot_tag(w);
        if score > best_score[slot] || (score == best_score[slot] && w < best_w[slot]) {
            best_score[slot] = score;
            best_w[slot] = w;
        }
    }
    let mut bytes = vec![9u8, 10, 13];
    bytes.extend(32u8..=126);
    for b in bytes {
        let w = u32::from_le_bytes([b, b, b, b]);
        let (slot, _) = four_slot_tag(w);
        best_score[slot] = f64::INFINITY;
        best_w[slot] = w;
    }
    let mut tags = vec![0u8; FOUR_SLOTS];
    for slot in 0..FOUR_SLOTS {
        if best_score[slot] >= 0.0 {
            tags[slot] = four_slot_tag(best_w[slot]).1;
        }
    }
    tags
}

fn apply_uniform_floor(pairs: &[Vec<u8>], fours: &mut [Vec<i8>]) {
    let mut ubytes = vec![9u8, 10, 13];
    ubytes.extend(32u8..=126);
    for fi in 0..N_FAMS {
        for &b in &ubytes {
            let w = u32::from_le_bytes([b, b, b, b]);
            let (s4, _) = four_slot_tag(w);
            let pk = usize::from(b) | (usize::from(b) << 8);
            let cur = 2 * (i32::from(pairs[fi][pk]) - 64) + i32::from(fours[fi][s4]);
            if cur < 1 {
                fours[fi][s4] = (i32::from(fours[fi][s4]) + (1 - cur)).clamp(-128, 127) as i8;
            }
        }
    }
}

struct WordsData {
    word_tags13: Vec<u8>,
    word_quads: Vec<u64>,
    words_26: Vec<Vec<u8>>,
    order_w: [u8; N_FAMS],
    parent_w: [u8; N_FAMS],
    words_enc: Vec<u8>,
}

fn load_words_data(dir: &Path) -> WordsData {
    let sh = fs::read(dir.join("shared.bin")).unwrap();
    let word_tags13 = sh[24 + FOUR_SLOTS + TRI_SLOTS..].to_vec();
    let fb = fs::read(dir.join("families.bin")).unwrap();
    let mut q = 24 + 2 * N_FAMS;
    let mut order_w = [0u8; N_FAMS];
    order_w.copy_from_slice(&fb[q..q + N_FAMS]);
    q += N_FAMS;
    let mut parent_w = [0u8; N_FAMS];
    parent_w.copy_from_slice(&fb[q..q + N_FAMS]);
    q += N_FAMS;
    q += N_FAMS * (PAIR_SLOTS + FOUR_SLOTS + TRI_SLOTS);
    let words_enc = fb[q..q + N_FAMS * (WORD_SLOTS / 2)].to_vec();
    let ws = WORD_SLOTS / 2;
    let mut words_26 = vec![vec![0u8; ws]; N_FAMS];
    for (step, &fu8) in order_w.iter().enumerate() {
        let fam = usize::from(fu8);
        let par = parent_w[fam];
        let src = &words_enc[step * ws..(step + 1) * ws];
        if par == 255 {
            words_26[fam].copy_from_slice(src);
        } else {
            let p = usize::from(par);
            for i in 0..ws {
                let pv = words_26[p][i];
                let dv = src[i];
                words_26[fam][i] = ((pv & 0xf).wrapping_add(dv & 0xf) & 0xf)
                    | ((((pv >> 4).wrapping_add(dv >> 4)) & 0xf) << 4);
            }
        }
    }
    let mut word_quads = vec![0u64; WORD_BUCKETS];
    for bucket in 0..WORD_BUCKETS {
        let mut quad = 0u64;
        for w in 0..4 {
            let slot = bucket * 4 + w;
            let raw = u16::from_le_bytes([word_tags13[slot * 2], word_tags13[slot * 2 + 1]]);
            if raw == 0 {
                continue;
            }
            let mut vals = [0u8; 10];
            let mut nz = 0usize;
            for &fi in &FRONTIER {
                let v = (words_26[fi][slot >> 1] >> (4 * (slot & 1))) & 0xf;
                if v != 0 {
                    vals[nz] = v;
                    nz += 1;
                }
            }
            let u_cnt: u16 = if nz >= 8 {
                vals[..nz].sort_unstable();
                let med = vals[nz / 2];
                if med <= 7 { u16::from(med) } else { 0 }
            } else {
                0
            };
            quad |= u64::from((raw << 3) | u_cnt) << (16 * w);
        }
        word_quads[bucket] = quad;
    }
    WordsData {
        word_tags13,
        word_quads,
        words_26,
        order_w,
        parent_w,
        words_enc,
    }
}

#[inline(always)]
fn probe_word_raw(
    word_quads: &[u64],
    words_26: &[Vec<u8>],
    prof: usize,
    pad: &[u8],
    s: usize,
    e: usize,
) -> Option<u8> {
    let len = e - s;
    if len > 16 {
        return None;
    }
    let shift = 8 * 8usize.saturating_sub(len);
    let head = u64::from_le_bytes(pad[s + 8..s + 16].try_into().unwrap()) & (u64::MAX >> shift);
    let tail = u64::from_le_bytes(pad[e..e + 8].try_into().unwrap()) >> shift;
    let x = head ^ tail.rotate_left(23) ^ (len as u64).wrapping_mul(0xd6e8_feb8_6659_fd93);
    let h = x.wrapping_mul(MULT64);
    let h = h ^ (h >> 31);
    let bucket = (h >> 49) as usize;
    let t = ((h >> 17) & 0xfff8).max(8);
    let q = word_quads[bucket];
    let diff = (q & 0xfff8_fff8_fff8_fff8) ^ t.wrapping_mul(0x0001_0001_0001_0001);
    let z = diff.wrapping_sub(0x0001_0001_0001_0001) & !diff & 0x8000_8000_8000_8000;
    if z == 0 {
        return None;
    }
    let tz = z.trailing_zeros() as usize;
    let slot = bucket * 4 + (tz >> 4);
    Some((words_26[prof][slot >> 1] >> (4 * (slot & 1))) & 0xf)
}

#[inline(always)]
fn probe_word_peel(
    word_quads: &[u64],
    words_26: &[Vec<u8>],
    prof: usize,
    pad: &[u8],
    s: usize,
    e: usize,
) -> Option<u8> {
    if let Some(nib) = probe_word_raw(word_quads, words_26, prof, pad, s, e) {
        return (nib != 0).then_some(nib);
    }
    let len = e - s;
    if (2..=17).contains(&len)
        && is_trail_punct(pad[8 + e - 1])
        && is_peel_prev(pad[8 + e - 2])
        && let Some(nib) = probe_word_raw(word_quads, words_26, prof, pad, s, e - 1)
        && nib != 0
    {
        return Some(nib + 1);
    }
    None
}

fn short_segments(pad: &[u8], n: usize, out: &mut Vec<(usize, usize)>) {
    out.clear();
    let mut start = 0usize;
    for offset in (0..n).step_by(64) {
        let mut mask = 0u64;
        for j in 0..8 {
            let w = u64::from_le_bytes(
                pad[8 + offset + 8 * j..16 + offset + 8 * j]
                    .try_into()
                    .unwrap(),
            );
            mask |= spaces(w) << (8 * j);
        }
        if offset == 0 {
            mask &= !1;
        }
        while mask != 0 {
            let end = offset + mask.trailing_zeros() as usize;
            mask &= mask - 1;
            out.push((start, end));
            start = end;
        }
    }
    out.push((start, n));
}

fn train_short_tri_all26(
    data: &RowData,
    v2_end: usize,
    pairs: &[Vec<u8>],
    fours: &[Vec<i8>],
    four_tags: &[u8],
    wd: &WordsData,
    threads: usize,
) -> ([u8; TRI_SLOTS], Vec<[i8; TRI_SLOTS]>) {
    const SHORT_W: f32 = 2.5;
    const MED_W: f32 = 1.5;
    const TRI_PEN: f64 = 2.0;

    let short_idx: Vec<usize> = (0..v2_end)
        .filter(|&i| !data.texts[i].is_empty() && data.texts[i].len() <= 512)
        .collect();
    let maps: Vec<HashMap<u32, (u32, f32, [f32; N_FAMS])>> = thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|tid| {
                let lo = short_idx.len() * tid / threads;
                let hi = short_idx.len() * (tid + 1) / threads;
                let slice = &short_idx[lo..hi];
                s.spawn(move || {
                    let mut m: HashMap<u32, (u32, f32, [f32; N_FAMS])> =
                        HashMap::with_capacity(150_000);
                    let mut pad = [255u8; 528];
                    let mut seen: HashMap<u32, f32> = HashMap::with_capacity(256);
                    let mut segs = Vec::with_capacity(48);
                    for &idx in slice {
                        let t = &data.texts[idx];
                        let n = t.len();
                        let sc = data.base_w[idx];
                        if n <= 192 {
                            pad[..208].fill(255);
                            pad[8..8 + n].copy_from_slice(t);
                            short_segments(&pad, n, &mut segs);
                            seen.clear();
                            let mut s1 = [0i64; N_FAMS];
                            for &(ss, ee) in &segs {
                                let mut any_miss = false;
                                for fi in 0..N_FAMS {
                                    if let Some(kc) = probe_word_peel(
                                        &wd.word_quads,
                                        &wd.words_26,
                                        fi,
                                        &pad,
                                        ss,
                                        ee,
                                    ) {
                                        s1[fi] += i64::from(kc) * 128;
                                    } else {
                                        any_miss = true;
                                        let mut acc = 0i64;
                                        for i in ss..ee {
                                            let x = u32::from_le_bytes(
                                                pad[i + 7..i + 11].try_into().unwrap(),
                                            );
                                            let mut val =
                                                i64::from(pairs[fi][(x & 0xffff) as usize])
                                                    + i64::from(
                                                        pairs[fi][((x >> 8) & 0xffff) as usize],
                                                    )
                                                    - 128;
                                            let (s4, t4) = four_slot_tag(x);
                                            if four_tags[s4] == t4 {
                                                val += i64::from(fours[fi][s4]);
                                            }
                                            acc += val;
                                        }
                                        s1[fi] += acc + 64 * i64::from(ee == n);
                                    }
                                }
                                if any_miss {
                                    for i in ss..ee {
                                        let x = u32::from_le_bytes(
                                            pad[i + 7..i + 11].try_into().unwrap(),
                                        );
                                        *seen.entry(x & 0xff_ffff).or_insert(0.0) += 0.5;
                                    }
                                }
                            }
                            if !seen.is_empty() {
                                let mut res = [0.0f32; N_FAMS];
                                for fi in 0..N_FAMS {
                                    res[fi] = data.y[idx][fi] - (s1[fi] as f32) / 128.0;
                                }
                                let w_eff = sc * SHORT_W;
                                for (&w, &cf) in &seen {
                                    let e = m.entry(w).or_insert((0, 0.0, [0.0; N_FAMS]));
                                    e.0 += 1;
                                    e.1 += cf * cf * w_eff;
                                    for fi in 0..N_FAMS {
                                        e.2[fi] += cf * w_eff * res[fi];
                                    }
                                }
                            }
                            continue;
                        }
                        pad[0..3].fill(255);
                        pad[3..3 + n].copy_from_slice(t);
                        pad[3 + n..6 + n].fill(255);
                        for start in [0usize, 1usize] {
                            seen.clear();
                            let mut s1 = [0i64; N_FAMS];
                            let mut i = start;
                            while i < n {
                                let x = u32::from_le_bytes(pad[2 + i..6 + i].try_into().unwrap());
                                let p0 = (x & 0xffff) as usize;
                                let p1 = ((x >> 8) & 0xffff) as usize;
                                let (s4, t4) = four_slot_tag(x);
                                let hit4 = four_tags[s4] == t4;
                                for fi in 0..N_FAMS {
                                    let mut val =
                                        i64::from(pairs[fi][p0]) + i64::from(pairs[fi][p1]) - 128;
                                    if hit4 {
                                        val += i64::from(fours[fi][s4]);
                                    }
                                    s1[fi] += val;
                                }
                                *seen.entry(x & 0xff_ffff).or_insert(0.0) += 1.0;
                                i += 2;
                            }
                            let mut res = [0.0f32; N_FAMS];
                            for fi in 0..N_FAMS {
                                let y = data.y[idx][fi];
                                res[fi] = (if start == 0 { y } else { (y - 1.0).max(0.0) })
                                    - (s1[fi] as f32) / 64.0;
                            }
                            let w_eff = sc * MED_W;
                            for (&w, &cf) in &seen {
                                let e = m.entry(w).or_insert((0, 0.0, [0.0; N_FAMS]));
                                e.0 += cf.round().max(1.0) as u32;
                                e.1 += cf * cf * w_eff;
                                for fi in 0..N_FAMS {
                                    e.2[fi] += cf * w_eff * res[fi];
                                }
                            }
                        }
                    }
                    m
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut stats: HashMap<u32, (u32, f32, [f32; N_FAMS])> = HashMap::with_capacity(1_500_000);
    for m in maps {
        for (w, (c, h, g)) in m {
            let e = stats.entry(w).or_insert((0, 0.0, [0.0; N_FAMS]));
            e.0 += c;
            e.1 += h;
            for fi in 0..N_FAMS {
                e.2[fi] += g[fi];
            }
        }
    }
    let mut best_score = vec![-1.0f64; TRI_SLOTS];
    let mut best_w = vec![0u32; TRI_SLOTS];
    for (&w, &(c, h, g)) in &stats {
        if c < 3 {
            continue;
        }
        let g2: f64 = g.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let score = g2 / (f64::from(h) + 200.0);
        let (slot, _) = tri_slot_tag(w);
        if score > best_score[slot] || (score == best_score[slot] && w < best_w[slot]) {
            best_score[slot] = score;
            best_w[slot] = w;
        }
    }
    let mut tri_tags = [0u8; TRI_SLOTS];
    for slot in 0..TRI_SLOTS {
        if best_score[slot] >= 0.0 {
            tri_tags[slot] = tri_slot_tag(best_w[slot]).1;
        }
    }

    let next_fam = AtomicUsize::new(0);
    let res: Vec<(usize, [i8; TRI_SLOTS])> = thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                let nf = &next_fam;
                let si = &short_idx;
                let tt = &tri_tags;
                s.spawn(move || {
                    let mut loc = Vec::new();
                    loop {
                        let fi = nf.fetch_add(1, Ordering::Relaxed);
                        if fi >= N_FAMS {
                            break;
                        }
                        let base = &pairs[fi];
                        let four = &fours[fi];
                        let mut sum_diag = vec![TRI_PEN; TRI_SLOTS];
                        let mut rows: Vec<(Vec<(u16, f32)>, f64, f64)> = Vec::new();
                        let mut counts = vec![0.0f32; TRI_SLOTS];
                        let mut active = Vec::with_capacity(512);
                        let mut pad = [255u8; 528];
                        let mut segs = Vec::with_capacity(48);
                        for &idx in si {
                            let t = &data.texts[idx];
                            let n = t.len();
                            let y = f64::from(data.y[idx][fi]);
                            let sc = f64::from(data.base_w[idx]);
                            if n <= 192 {
                                pad[..208].fill(255);
                                pad[8..8 + n].copy_from_slice(t);
                                short_segments(&pad, n, &mut segs);
                                let mut s1 = 0i64;
                                for &(ss, ee) in &segs {
                                    if let Some(kc) = probe_word_peel(
                                        &wd.word_quads,
                                        &wd.words_26,
                                        fi,
                                        &pad,
                                        ss,
                                        ee,
                                    ) {
                                        s1 += i64::from(kc) * 128;
                                    } else {
                                        let mut acc = 0i64;
                                        for i in ss..ee {
                                            let x = u32::from_le_bytes(
                                                pad[i + 7..i + 11].try_into().unwrap(),
                                            );
                                            acc += i64::from(base[(x & 0xffff) as usize])
                                                + i64::from(base[((x >> 8) & 0xffff) as usize])
                                                - 128;
                                            let (s4, t4) = four_slot_tag(x);
                                            if four_tags[s4] == t4 {
                                                acc += i64::from(four[s4]);
                                            }
                                            let (s3, t3) = tri_slot_tag(x);
                                            if tt[s3] == t3 {
                                                if counts[s3] == 0.0 {
                                                    active.push(s3);
                                                }
                                                counts[s3] += 0.5;
                                            }
                                        }
                                        s1 += acc + 64 * i64::from(ee == n);
                                    }
                                }
                                let res = y * 64.0 - (s1 as f64) * 0.5;
                                let w_eff = sc * f64::from(SHORT_W);
                                let mut row = Vec::with_capacity(active.len());
                                for j in active.drain(..) {
                                    let c = std::mem::take(&mut counts[j]);
                                    sum_diag[j] += f64::from(c) * f64::from(c) * w_eff;
                                    row.push((j as u16, c));
                                }
                                if !row.is_empty() {
                                    rows.push((row, res, w_eff));
                                }
                                continue;
                            }
                            let w_eff = sc * f64::from(MED_W);
                            pad[0..3].fill(255);
                            pad[3..3 + n].copy_from_slice(t);
                            pad[3 + n..6 + n].fill(255);
                            for start in [0usize, 1usize] {
                                let target = if start == 0 { y } else { (y - 1.0).max(0.0) };
                                let mut s1 = 0i64;
                                let mut i = start;
                                while i < n {
                                    let x =
                                        u32::from_le_bytes(pad[2 + i..6 + i].try_into().unwrap());
                                    s1 += i64::from(base[(x & 0xffff) as usize])
                                        + i64::from(base[((x >> 8) & 0xffff) as usize])
                                        - 128;
                                    let (s4, t4) = four_slot_tag(x);
                                    if four_tags[s4] == t4 {
                                        s1 += i64::from(four[s4]);
                                    }
                                    let (s3, t3) = tri_slot_tag(x);
                                    if tt[s3] == t3 {
                                        if counts[s3] == 0.0 {
                                            active.push(s3);
                                        }
                                        counts[s3] += 1.0;
                                    }
                                    i += 2;
                                }
                                let res = target * 64.0 - s1 as f64;
                                let mut row = Vec::with_capacity(active.len());
                                for j in active.drain(..) {
                                    let c = std::mem::take(&mut counts[j]);
                                    sum_diag[j] += f64::from(c) * f64::from(c) * w_eff;
                                    row.push((j as u16, c));
                                }
                                if !row.is_empty() {
                                    rows.push((row, res, w_eff));
                                }
                            }
                        }
                        let mut csc_cnt = vec![0usize; TRI_SLOTS];
                        for (r, _, _) in &rows {
                            for &(c, _) in r {
                                csc_cnt[c as usize] += 1;
                            }
                        }
                        let mut csc_ptr = vec![0usize; TRI_SLOTS + 1];
                        for c in 0..TRI_SLOTS {
                            csc_ptr[c + 1] = csc_ptr[c] + csc_cnt[c];
                        }
                        let nnz = csc_ptr[TRI_SLOTS];
                        let mut csc_row = vec![0u32; nnz];
                        let mut csc_val = vec![0.0f32; nnz];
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
                        let mut order: Vec<(usize, f64)> = (0..TRI_SLOTS)
                            .filter(|&c| csc_ptr[c] < csc_ptr[c + 1])
                            .map(|c| (c, sum_diag[c]))
                            .collect();
                        order.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                        for _ in 0..8 {
                            let mut changed = false;
                            for &(c, diag) in &order {
                                let mut mom = -TRI_PEN * f64::from(wi[c]);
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
                            if !changed {
                                break;
                            }
                            order.reverse();
                        }
                        let mut out = [0i8; TRI_SLOTS];
                        for c in 0..TRI_SLOTS {
                            out[c] = wi[c] as i8;
                        }
                        loc.push((fi, out));
                    }
                    loc
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let mut tris = vec![[0i8; TRI_SLOTS]; N_FAMS];
    for (fi, t3) in res {
        tris[fi] = t3;
    }
    (tri_tags, tris)
}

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
            if !in_tree[u] {
                continue;
            }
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
    for &fu8 in order {
        let fam = fu8 as usize;
        let par = parent[fam];
        if par == 255 {
            out.extend_from_slice(&rows[fam]);
        } else {
            for (&v, &pv) in rows[fam].iter().zip(rows[par as usize].iter()) {
                out.push(v.wrapping_sub(pv));
            }
        }
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut v2_dir = PathBuf::from("target/lab/v2");
    let mut bdir = PathBuf::from("target/lab/boundary");
    let mut agent_dir: Option<PathBuf> = None;
    let mut proxy_dir: Option<PathBuf> = None;
    let mut rates_path: Option<PathBuf> = None;
    let mut words_dir = PathBuf::from("src/v3");
    let mut out_dir = PathBuf::from("target/v3_rebuilt");
    let mut threads = thread::available_parallelism()
        .map_or(8, usize::from)
        .min(16);
    let mut check = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--v2-dir" => {
                v2_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--boundary-dir" => {
                bdir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--agent-dir" => {
                agent_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--proxy-dir" => {
                proxy_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--rates" => {
                rates_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--words-dir" => {
                words_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--out-dir" => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--threads" => {
                threads = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--check" => {
                check = true;
                i += 1;
            }
            other => panic!("unknown flag: {other}"),
        }
    }
    let agent_dir = agent_dir.expect("missing --agent-dir");
    let proxy_dir = proxy_dir.expect("missing --proxy-dir");
    let rates_path = rates_path.expect("missing --rates");

    let t0 = Instant::now();
    let rep_26 = load_repeat_rates(&rates_path);
    let wd = load_words_data(&words_dir);
    let mut data = RowData {
        texts: vec![],
        y: vec![],
        base_w: vec![],
        is_agent: vec![],
        v2_ranges: vec![],
    };
    for (split, sc) in [
        ("fit", 1.0f32),
        ("formats", 0.5),
        ("sentences6", 1.0),
        ("wiki7", 1.0),
        ("commands10", 1.2),
        ("queries13", 1.2),
        ("technical14", 1.0),
        ("machine16", 1.0),
    ] {
        load_v2_split(&v2_dir, split, sc, &mut data);
    }
    let v2_end = data.v2_ranges.last().unwrap().2;
    let priors = compute_pair2_priors(&bdir, &data);
    load_agentlab(&agent_dir, &proxy_dir, &mut data);
    append_uniform_run_anchors(&rep_26, &mut data);
    println!(
        "Loaded {} rows ({v2_end} v2 + {} agent/anchors) in {:.1}s",
        data.texts.len(),
        data.texts.len() - v2_end,
        t0.elapsed().as_secs_f64()
    );

    // Stage 1a: Pair2-only baseline for All-26 4-gram residual tag selection.
    let xp = build_sparse_pair2(&data, None, threads);
    let nf = AtomicUsize::new(0);
    let pair_only_res: Vec<_> = thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                let nf = &nf;
                let xp = &xp;
                let dr = &data;
                let pr = &priors;
                s.spawn(move || {
                    let mut loc = Vec::new();
                    loop {
                        let fi = nf.fetch_add(1, Ordering::Relaxed);
                        if fi >= N_FAMS {
                            break;
                        }
                        loc.push((fi, fit_stage1_one(xp, dr, fi, &pr[fi], 3.0, 0.0).0));
                    }
                    loc
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    drop(xp);
    let mut pair_only = vec![vec![]; N_FAMS];
    for (fi, p) in pair_only_res {
        pair_only[fi] = p;
    }
    let stats4 = collect_4gram_stats_all26(&data, &pair_only, threads);
    let four_tags = select_four_tags(&stats4);
    drop(stats4);

    // Stage 1b: Joint Pair2 + All-26 Tagged Four64 (Mul32) solve.
    let x1 = build_sparse_pair2(&data, Some(&four_tags), threads);
    let nf = AtomicUsize::new(0);
    let res1: Vec<_> = thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                let nf = &nf;
                let xr = &x1;
                let dr = &data;
                let pr = &priors;
                s.spawn(move || {
                    let mut loc = Vec::new();
                    loop {
                        let fi = nf.fetch_add(1, Ordering::Relaxed);
                        if fi >= N_FAMS {
                            break;
                        }
                        let (p, f4) = fit_stage1_one(xr, dr, fi, &pr[fi], 3.0, 3.5);
                        loc.push((fi, p, f4));
                    }
                    loc
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    drop(x1);
    let mut pairs = vec![vec![]; N_FAMS];
    let mut fours = vec![vec![]; N_FAMS];
    for (fi, p, f4) in res1 {
        pairs[fi] = p;
        fours[fi] = f4;
    }
    apply_uniform_floor(&pairs, &mut fours);

    // Stage 2: Co-adapted ShortTri32 (Mul32, All-26) on <=192 B word-miss + 193..512 B stride-2.
    let (tri_tags, tris) =
        train_short_tri_all26(&data, v2_end, &pairs, &fours, &four_tags, &wd, threads);

    // Serialize TLV3 v5 shared.bin and families.bin with MST delta encoding.
    let mut sh = Vec::with_capacity(24 + FOUR_SLOTS + TRI_SLOTS + wd.word_tags13.len());
    sh.extend_from_slice(b"TLV3");
    sh.extend_from_slice(&TLV3_VERSION.to_le_bytes());
    sh.extend_from_slice(&(FOUR_SLOTS as u32).to_le_bytes());
    sh.extend_from_slice(&(TRI_SLOTS as u32).to_le_bytes());
    sh.extend_from_slice(&(WORD_SLOTS as u32).to_le_bytes());
    sh.extend_from_slice(&4u32.to_le_bytes());
    sh.extend_from_slice(&four_tags);
    sh.extend_from_slice(&tri_tags);
    sh.extend_from_slice(&wd.word_tags13);

    let (op, pp) = build_mst(&pairs);
    let fv: Vec<Vec<u8>> = fours
        .iter()
        .map(|a| a.iter().map(|&x| x as u8).collect())
        .collect();
    let tv: Vec<Vec<u8>> = tris
        .iter()
        .map(|a| a.iter().map(|&x| x as u8).collect())
        .collect();
    let mut fb = Vec::new();
    fb.extend_from_slice(b"TLV3");
    fb.extend_from_slice(&TLV3_VERSION.to_le_bytes());
    fb.extend_from_slice(&(N_FAMS as u32).to_le_bytes());
    fb.extend_from_slice(&(FOUR_SLOTS as u32).to_le_bytes());
    fb.extend_from_slice(&(TRI_SLOTS as u32).to_le_bytes());
    fb.extend_from_slice(&(WORD_SLOTS as u32).to_le_bytes());
    fb.extend_from_slice(&op);
    fb.extend_from_slice(&pp);
    fb.extend_from_slice(&wd.order_w);
    fb.extend_from_slice(&wd.parent_w);
    fb.extend_from_slice(&encode_mst(&pairs, &op, &pp));
    fb.extend_from_slice(&encode_mst(&fv, &op, &pp));
    fb.extend_from_slice(&encode_mst(&tv, &op, &pp));
    fb.extend_from_slice(&wd.words_enc);

    if check {
        assert_eq!(
            sh,
            fs::read(out_dir.join("shared.bin")).unwrap(),
            "shared.bin mismatch"
        );
        assert_eq!(
            fb,
            fs::read(out_dir.join("families.bin")).unwrap(),
            "families.bin mismatch"
        );
        println!("TLV3 v5 --check OK ({:.1}s)", t0.elapsed().as_secs_f64());
    } else {
        fs::create_dir_all(&out_dir).unwrap();
        fs::write(out_dir.join("shared.bin"), &sh).unwrap();
        fs::write(out_dir.join("families.bin"), &fb).unwrap();
        println!(
            "Wrote TLV3 v5 shared.bin ({} B) and families.bin ({} B) to {} in {:.1}s",
            sh.len(),
            fb.len(),
            out_dir.display(),
            t0.elapsed().as_secs_f64()
        );
    }
}
