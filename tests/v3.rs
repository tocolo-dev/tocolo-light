//! Behavioral tests, independent byte-at-a-time oracle, Stream chunk-invariance,
//! and associative Fragment monoid checks for the unified all-26 v3 engine.
#![cfg(feature = "v3")]

use tocolo_light::{
    Family,
    v3::{self, Estimator, Fragment, JoinError, Mode, Profile, Stream},
};

const MODES: [Mode; 5] = [
    Mode::Tiny,
    Mode::Fast,
    Mode::Selective,
    Mode::Balanced,
    Mode::Full,
];

/// Independent, un-optimized byte-at-a-time reference oracle for `Mode::Full`
/// directly decoding `src/v3/shared.bin` and `src/v3/families.bin`!
struct Oracle {
    t3: Vec<u8>,
    t4: Vec<u8>,
    t6: Vec<u8>,
    u: [Vec<i8>; 5],
    m6: Vec<[i64; 5]>,
    pairs: Vec<Vec<u8>>,
    tris: Vec<Vec<i8>>,
    fours: Vec<Vec<i8>>,
}

impl Oracle {
    fn load() -> Self {
        let u32_le = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
        let sh = include_bytes!("../src/v3/shared.bin");
        assert_eq!(&sh[..4], b"TLV3");
        assert_eq!(u32_le(&sh[4..8]), 2);
        let s3 = u32_le(&sh[8..12]);
        let s4 = u32_le(&sh[12..16]);
        let s6 = u32_le(&sh[16..20]);
        let rank6 = u32_le(&sh[20..24]);
        assert_eq!(rank6, 5);
        let mut p = 24;
        let t3 = sh[p..p + s3].to_vec();
        p += s3;
        let t4 = sh[p..p + s4].to_vec();
        p += s4;
        let t6 = sh[p..p + s6].to_vec();
        p += s6;
        let u = core::array::from_fn(|_| {
            let plane: Vec<i8> = sh[p..p + s6].iter().map(|&v| v as i8).collect();
            p += s6;
            plane
        });

        let fb = include_bytes!("../src/v3/families.bin");
        assert_eq!(&fb[..4], b"TLV3");
        assert_eq!(u32_le(&fb[4..8]), 2);
        let rows = u32_le(&fb[8..12]);
        assert_eq!(u32_le(&fb[20..24]), 5);
        let mut q = 24;
        let mut m6 = Vec::with_capacity(rows);
        for _ in 0..rows {
            m6.push([
                i64::from(i16::from_le_bytes([fb[q], fb[q + 1]])),
                i64::from(i16::from_le_bytes([fb[q + 2], fb[q + 3]])),
                i64::from(i16::from_le_bytes([fb[q + 4], fb[q + 5]])),
                i64::from(i16::from_le_bytes([fb[q + 6], fb[q + 7]])),
                i64::from(i16::from_le_bytes([fb[q + 8], fb[q + 9]])),
            ]);
            q += 10;
        }
        let order = &fb[q..q + rows];
        q += rows;
        let parent = &fb[q..q + rows];
        q += rows;

        let decode = |enc: &[u8], stride: usize| -> Vec<Vec<u8>> {
            let mut out = vec![vec![0u8; stride]; rows];
            for (i, &fam_u8) in order.iter().enumerate() {
                let fam = usize::from(fam_u8);
                let par = parent[fam];
                let ch = &enc[i * stride..(i + 1) * stride];
                if par == 255 {
                    out[fam].copy_from_slice(ch);
                } else {
                    let prev = out[usize::from(par)].clone();
                    for (d, (&pv, &dv)) in out[fam].iter_mut().zip(prev.iter().zip(ch)) {
                        *d = pv.wrapping_add(dv);
                    }
                }
            }
            out
        };
        let p_bytes = rows * 65536;
        let t_bytes = rows * s3;
        let f_bytes = rows * s4;
        let pairs = decode(&fb[q..q + p_bytes], 65536);
        q += p_bytes;
        let tris: Vec<Vec<i8>> = decode(&fb[q..q + t_bytes], s3)
            .into_iter()
            .map(|r| r.into_iter().map(|v| v as i8).collect())
            .collect();
        q += t_bytes;
        let fours: Vec<Vec<i8>> = decode(&fb[q..q + f_bytes], s4)
            .into_iter()
            .map(|r| r.into_iter().map(|v| v as i8).collect())
            .collect();
        Self {
            t3,
            t4,
            t6,
            u,
            m6,
            pairs,
            tris,
            fours,
        }
    }

    fn full_no_runs(&self, text: &str, family: Family) -> u64 {
        if text.is_empty() {
            return 0;
        }
        let fi = usize::from(family.index());
        let b = text.as_bytes();
        let n = b.len();
        let mut padded = Vec::with_capacity(n + 7);
        padded.extend_from_slice(&[255, 255]);
        padded.extend_from_slice(b);
        padded.extend_from_slice(&[255; 5]);
        let mut sum = 0i128;
        for k in 0..n.div_ceil(2) {
            let s = &padded[2 * k..2 * k + 6];
            let w6 = u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], 0, 0]);
            let c4 = u32::from_le_bytes([s[1], s[2], s[3], s[4]]);
            let pl = u16::from_le_bytes([s[1], s[2]]) as usize;
            let pr = u16::from_le_bytes([s[2], s[3]]) as usize;
            let mut v64 = i64::from(self.pairs[fi][pl]) + i64::from(self.pairs[fi][pr]) - 128;
            let h3 = u64::from(c4 & 0xff_ffff).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let i3 = (h3 >> 47) as usize;
            if self.t3[i3] == (h3 >> 39) as u8 {
                v64 += i64::from(self.tris[fi][i3]);
            }
            let h4 = u64::from(c4).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let i4 = (h4 >> 47) as usize;
            if self.t4[i4] == (h4 >> 39) as u8 {
                v64 += i64::from(self.fours[fi][i4]);
            }
            let h6 = w6.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let i6 = (h6 >> 44) as usize;
            let mut d6 = 0i64;
            if self.t6[i6] == (h6 >> 36) as u8 {
                let m = self.m6[fi];
                d6 = (0..5).map(|c| m[c] * i64::from(self.u[c][i6])).sum();
            }
            sum += i128::from((v64 << 6) + d6);
        }
        ((sum + 2048) >> 12).clamp(1, n as i128) as u64
    }
}

#[test]
fn unrolled_full_agrees_with_independent_oracle_all_26_families() {
    let oracle = Oracle::load();
    for name in Family::NAMES {
        let c = Estimator::new(name).unwrap().with_mode(Mode::Full);
        let mut text = String::new();
        for i in 0..80 {
            text.push_str(["a", "Z", "0", "我", "é", "💪", "!", "\0", "\r\n", " "][i % 10]);
            assert_eq!(
                c.tokens(&text),
                oracle.full_no_runs(&text, c.family().unwrap()),
                "{name} len={}",
                text.len()
            );
        }
        for sample in [
            "hello, world!",
            "éa",
            "हb",
            "😀🙂",
            "e\u{301}",
            "𠀀a",
            "αβ",
            "\0a\0",
            "カタカナ",
        ] {
            assert_eq!(
                c.tokens(sample),
                oracle.full_no_runs(sample, c.family().unwrap())
            );
        }
    }
}

#[test]
fn stream_matches_full_bit_for_bit_across_arbitrary_splits() {
    let corpus = [
        "",
        "a",
        "aa",
        "aaaaaaa",
        "12345678901234567890",
        "77777777777777777777",
        "hello world!",
        "中中中中中中",
        "中中。中",
        "🔥",
        "🔥🔥🔥🔥🔥🔥",
        "𠀀𠀀𠀀",
        "The quick brown fox jumps over 123 lazy dogs! 中文日本語🚀\r\n\0end",
    ];
    for model in [
        "gpt-4o",
        "claude-modern",
        "gemini4",
        "glm5",
        "qwen4",
        "kimi",
    ] {
        let est = Estimator::new(model).unwrap().with_mode(Mode::Full);
        for &text in &corpus {
            let expected = est.tokens(text);
            // 1. Single-scalar chunks (worst-case tiny odd/even boundaries)
            let mut s1 = est.stream();
            for ch in text.chars() {
                let mut buf = [0u8; 4];
                s1.push(ch.encode_utf8(&mut buf));
            }
            assert_eq!(s1.tokens(), expected, "{model} char-by-char {text:?}");
            assert_eq!(s1.estimate(), est.estimate(text));

            // 2. Two-way split at every valid UTF-8 boundary
            for (idx, _) in text.char_indices() {
                let mut s2 = est.stream();
                s2.push(&text[..idx]);
                let checkpoint = s2;
                s2.push(&text[idx..]);
                assert_eq!(s2.tokens(), expected, "{model} split={idx} {text:?}");
                assert_eq!(checkpoint.tokens(), est.tokens(&text[..idx]));
            }
        }
        // 3. Long mixed chunking exercising the bulk fast path (>=12 B chunks)
        let long = "fn count(x: &str) -> u64 { /* 中文測試 🚀 12345 */ 42 }\n".repeat(120);
        let expected = est.tokens(&long);
        let mut s = est.stream();
        let mut pos = 0;
        let sizes = [1, 2, 3, 5, 7, 13, 19, 31, 64, 127, 256, 513];
        let mut k = 0;
        while pos < long.len() {
            let end = long.floor_char_boundary((pos + sizes[k % sizes.len()]).min(long.len()));
            let next = if end == pos {
                long.ceil_char_boundary(pos + 1)
            } else {
                end
            };
            s.push(&long[pos..next]);
            pos = next;
            k += 1;
        }
        assert_eq!(s.tokens(), expected, "{model} long mixed chunking");
    }
}

#[test]
fn fragment_monoid_is_associative_and_matches_full_bit_for_bit() {
    for model in ["gpt-4o", "claude-modern", "glm5", "qwen4"] {
        let est = Estimator::new(model).unwrap().with_mode(Mode::Full);
        let parts = [
            "",
            "a",
            "bc",
            "def",
            "ghij",
            "klmno",
            "pqrstu",
            "12345",
            "67890",
            "中文",
            "測試🚀",
            "System prompt: you are a helpful coding assistant. ",
            "User question: how do I count tokens fast in Rust?",
        ];
        // Pairwise join matches Full
        for &a in &parts {
            let fa = est.prepare(a);
            assert_eq!(fa.tokens(), est.tokens(a), "{model} single {a:?}");
            for &b in &parts {
                let fb = est.prepare(b);
                let joined = fa.join(fb).unwrap();
                let mut concat = String::with_capacity(a.len() + b.len());
                concat.push_str(a);
                concat.push_str(b);
                assert_eq!(joined.tokens(), est.tokens(&concat), "{model} {a:?}+{b:?}");
            }
        }
        // Three-way associativity: (a + b) + c == a + (b + c) == Full(a + b + c)
        let prefix = est.prepare("System: answer concisely.\n\nContext: ");
        let suffix = est.prepare("\n\nQuestion: summarize in 3 bullet points.");
        for insert in ["", "x", "123", "Hello world! 🚀", &"Rust ".repeat(1500)] {
            let mut full = String::new();
            full.push_str("System: answer concisely.\n\nContext: ");
            full.push_str(insert);
            full.push_str("\n\nQuestion: summarize in 3 bullet points.");
            let mid = est.prepare(insert);
            let left = prefix.join(mid).unwrap().join(suffix).unwrap();
            let right = prefix.join(mid.join(suffix).unwrap()).unwrap();
            let expected = est.tokens(&full);
            assert_eq!(left.tokens(), expected);
            assert_eq!(right.tokens(), expected);
            assert_eq!(prefix.splice(insert, suffix).unwrap(), expected);
        }
        // Pure run continuity across joins (including GLM-5 mixed vs repeated digits!)
        let d1 = est.prepare("77777");
        let d2 = est.prepare("777777");
        assert_eq!(d1.join(d2).unwrap().tokens(), est.tokens("77777777777"));
        let d3 = est.prepare("12345");
        assert_eq!(d1.join(d3).unwrap().tokens(), est.tokens("7777712345"));
        let u1 = est.prepare("🔥🔥");
        let u2 = est.prepare("🔥🔥🔥");
        assert_eq!(u1.join(u2).unwrap().tokens(), est.tokens("🔥🔥🔥🔥🔥"));
    }
    // Cross-family join fails closed
    let a = Fragment::new("gpt-4o", "hello").unwrap();
    let b = Fragment::new("claude-modern", "world").unwrap();
    assert_eq!(a.join(b).unwrap_err(), JoinError::DifferentFamily);
    assert!(Stream::new("nonexistent-model").is_err());
}

#[test]
fn profiles_metadata_sampling_and_glm_digits() {
    fn share<T: Send + Sync + Copy>() {}
    share::<Estimator>();
    share::<Stream>();
    share::<Fragment>();
    assert_eq!(v3::estimate("hello world").method, "tocolo-light-v3");
    assert_eq!(v3::estimate("hello world").family, Profile::Universal);
    assert_eq!(v3::estimate("hello world").family.name(), "universal");
    assert_eq!(
        v3::tokens("hello world"),
        v3::estimate("hello world").tokens
    );
    assert_eq!(Estimator::default().mode(), Mode::Selective);
    assert_eq!(Estimator::default().profile(), Profile::Universal);
    assert_eq!(Estimator::default().family(), None);

    for name in Family::NAMES {
        for mode in MODES {
            let c = Estimator::new(name).unwrap().with_mode(mode);
            for input in ["", "x", "hello, world!", "𠀀", "\u{10ffff}"] {
                let r = c.estimate(input);
                assert_eq!(r.tokens, c.tokens(input));
                assert_eq!(r.mode, mode);
                assert_eq!(r.method, "tocolo-light-v3");
                assert_eq!(r.quality, "estimate");
                assert_eq!(r.family.name(), *name);
                assert_eq!(r.total_bytes, input.len());
                assert_eq!(r.sampled_bytes, r.total_bytes);
                assert!(!r.sampled());
                assert_eq!(r.tokens == 0, input.is_empty());
            }
        }
    }

    // Sampling edges around every mode cutoff (including 4096..4106 with zero 7B island!)
    let phrase = "测🚀αe\u{301}?!\0";
    for n in [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 127, 128, 129, 511, 512, 516, 517, 2048, 2052, 2053, 4096, 4097,
        4103, 4104, 32767, 32768, 131071, 131072,
    ] {
        let mut s = phrase.repeat(n / phrase.len() + 1);
        s.truncate(s.floor_char_boundary(n));
        while s.len() < n {
            s.push('!');
        }
        for mode in MODES {
            let c = Estimator::default().with_mode(mode);
            let r = c.estimate(&s);
            assert_eq!(r, c.estimate(&s));
            assert_eq!(r.total_bytes, n);
            assert_eq!(r.sampled_bytes, mode.payload(n));
            assert_eq!(r.sampled(), r.sampled_bytes < n);
            assert!((usize::min(1, n) as u64..=n as u64).contains(&r.tokens));
        }
    }

    // GLM-4 and GLM-5 mixed digits vs uniform digits
    for name in ["glm4", "glm5"] {
        for mode in MODES {
            let c = Estimator::new(name).unwrap().with_mode(mode);
            assert_eq!(c.tokens(&"0".repeat(100)), 34);
            assert_eq!(c.tokens(&"7".repeat(100)), 67);
            assert!(c.tokens(&"1234567890".repeat(10)) > 50);
        }
    }
}

#[test]
fn v3_beats_v2_and_chars_per_four_on_accuracy_regression() {
    let mut lines = include_str!("accuracy.tsv").lines();
    let header = lines.next().unwrap().split('\t').collect::<Vec<_>>();
    let rows = lines
        .map(|line| line.split('\t').collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let families = &header[..header.len() - 1];
    assert_eq!((families.len(), rows.len()), (19, 80));
    let mut tot_v3_sel = 0u64;
    let mut tot_v3_bal = 0u64;
    #[cfg(feature = "v2")]
    let mut tot_v2_bal = 0u64;
    let mut tot_rule = 0u64;
    for (col, name) in families.iter().enumerate() {
        let c3 = Estimator::new(name).unwrap();
        #[cfg(feature = "v2")]
        let c2 = tocolo_light::v2::Estimator::new(name).unwrap();
        let mut err_sel = 0u64;
        let mut err_bal = 0u64;
        let mut err_rule = 0u64;
        for row in &rows {
            let text = row[families.len()];
            let truth = row[col].parse::<u64>().unwrap();
            err_rule += truth.abs_diff(text.chars().count().div_ceil(4) as u64);
            err_sel += truth.abs_diff(c3.with_mode(Mode::Selective).tokens(text));
            err_bal += truth.abs_diff(c3.with_mode(Mode::Balanced).tokens(text));
            #[cfg(feature = "v2")]
            {
                tot_v2_bal += truth.abs_diff(c2.tokens(text));
            }
        }
        assert!(err_sel < err_rule && err_bal < err_rule, "{name}");
        tot_v3_sel += err_sel;
        tot_v3_bal += err_bal;
        tot_rule += err_rule;
    }
    assert!(tot_v3_sel < tot_rule && tot_v3_bal < tot_rule);
    #[cfg(feature = "v2")]
    assert!(
        tot_v3_sel < tot_v2_bal && tot_v3_bal < tot_v2_bal,
        "v3 ({tot_v3_sel}/{tot_v3_bal}) should beat v2 ({tot_v2_bal}) and chars/4 ({tot_rule})"
    );
}

#[test]
fn fits_truncate_and_chunks_preserve_utf8_and_budget_invariants() {
    let docs = [
        "",
        "hello world",
        "🔥🚀✨😀🙂",
        "中文日本語한국어 — mixed UTF-8! ",
        "fn count(x: &str) -> u64 { /* 中文測試 🚀 12345 */ 42 }\n",
        "000000000000000000000000000000000000000000000000000000000000000000000000",
    ];
    let long = docs[4].repeat(180);
    let dense = "1234567890".repeat(400);
    let mut all_docs: Vec<&str> = docs.to_vec();
    all_docs.push(&long);
    all_docs.push(&dense);

    for model in ["gpt-4o", "claude-modern", "kimi", "glm5", "cl100k"] {
        let est = Estimator::new(model).unwrap();
        let full = est.with_mode(Mode::Full);
        for &doc in &all_docs {
            // fits() must agree with tokens() <= max_tokens across all modes and edge budgets.
            for mode in MODES {
                let c = est.with_mode(mode);
                let tok = c.tokens(doc);
                assert!(c.fits(doc, tok));
                if tok > 0 {
                    assert!(!c.fits(doc, tok - 1));
                }
                assert!(c.fits(doc, doc.len() as u64));
                assert!(c.fits(doc, u64::MAX));
            }
            assert_eq!(est.prefix_within_tokens(doc, 0), 0);
            assert_eq!(est.truncate(doc, 0), "");
            assert_eq!(est.chunks(doc, 0).count(), 0);

            for budget in [1u64, 2, 5, 16, 64, 256, 1024] {
                let cut = est.prefix_within_tokens(doc, budget);
                assert!(doc.is_char_boundary(cut));
                let prefix = est.truncate(doc, budget);
                assert_eq!(prefix.len(), cut);
                assert!(
                    full.tokens(prefix) <= budget,
                    "{model} budget={budget} got={} prefix={prefix:?}",
                    full.tokens(prefix)
                );
                if cut < doc.len() {
                    // Adding the next char should exceed budget (tight prefix).
                    let next = doc.ceil_char_boundary(cut + 1);
                    assert!(
                        full.tokens(&doc[..next]) > budget,
                        "{model} budget={budget} not tight at cut={cut} next={next}"
                    );
                }

                // Chunks must reconstruct doc losslessly and stay within budget (except >budget single chars).
                let pieces: Vec<&str> = est.chunks(doc, budget).collect();
                assert_eq!(pieces.concat(), doc, "{model} budget={budget}");
                for chunk in pieces {
                    assert!(!chunk.is_empty());
                    if chunk.chars().count() > 1 {
                        assert!(full.tokens(chunk) <= budget);
                    }
                }
            }
        }
    }
}

#[test]
fn universal_profile_shorthands_resolve_loose_and_raw_validation() {
    // 1. Universal no-arg profile works across all modes, streams, fragments, and runs.
    let u = Estimator::universal();
    assert_eq!(u, Estimator::default());
    assert_eq!(u, Estimator::new("universal").unwrap());
    assert_eq!(u, Estimator::new("AUTO").unwrap());
    assert_eq!(u.profile(), Profile::Universal);
    assert_eq!(u.profile().index(), v3::UNIVERSAL_INDEX);
    assert_eq!(
        Profile::from_index(v3::UNIVERSAL_INDEX),
        Some(Profile::Universal)
    );
    assert_eq!(Profile::from_index(v3::UNIVERSAL_INDEX + 1), None);

    let sample = "The quick brown fox jumps over 123 lazy dogs! 中文🚀\nfn main() {}";
    let full_u = u.with_mode(Mode::Full).tokens(sample);
    for mode in MODES {
        let est = u.with_mode(mode).estimate(sample);
        assert_eq!(est.family, Profile::Universal);
        assert_eq!(est.family.name(), "universal");
        assert!(est.tokens > 0 && est.tokens <= sample.len() as u64);
    }
    // Stream and Fragment parity for Universal (including ASCII and Unicode runs).
    for text in [sample, &"0".repeat(100), &"🔥".repeat(30), &"中".repeat(40)] {
        let want = u.with_mode(Mode::Full).tokens(text);
        let mut st = u.stream();
        let mid = text.floor_char_boundary(text.len() / 2);
        st.push(&text[..mid]);
        st.push(&text[mid..]);
        assert_eq!(st.tokens(), want);
        assert_eq!(st.profile(), Profile::Universal);
        assert_eq!(st.family(), None);
        let fa = u.prepare(&text[..mid]);
        let fb = u.prepare(&text[mid..]);
        assert_eq!(fa.join(fb).unwrap().tokens(), want);
    }
    // Cross-profile join (Universal vs o200k) fails closed.
    assert_eq!(
        Fragment::universal("hi")
            .join(Fragment::new("gpt", "there").unwrap())
            .unwrap_err(),
        JoinError::DifferentFamily
    );

    // 2. Universal beats both chars/4 and o200k cross-family on accuracy.tsv!
    let mut lines = include_str!("accuracy.tsv").lines();
    let header = lines.next().unwrap().split('\t').collect::<Vec<_>>();
    let rows = lines
        .map(|line| line.split('\t').collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let families = &header[..header.len() - 1];
    let o200k = Estimator::new("o200k").unwrap();
    let mut err_u = 0u64;
    let mut err_o = 0u64;
    let mut err_c4 = 0u64;
    for row in &rows {
        let text = row[families.len()];
        let pu = u.tokens(text);
        let po = o200k.tokens(text);
        let pc4 = text.chars().count().div_ceil(4) as u64;
        for cell in row.iter().take(families.len()) {
            let truth = cell.parse::<u64>().unwrap();
            err_u += truth.abs_diff(pu);
            err_o += truth.abs_diff(po);
            err_c4 += truth.abs_diff(pc4);
        }
    }
    assert!(
        err_u < err_o && err_u * 2 < err_c4,
        "universal ({err_u}) should beat o200k ({err_o}) and crush chars/4 ({err_c4})"
    );

    // 3. Clean provider/family shorthands work in both strict Family::resolve and v3::Estimator::new.
    for (alias, expected) in [
        ("gpt", "o200k"),
        ("openai", "o200k"),
        ("claude", "claude-modern"),
        ("anthropic", "claude-modern"),
        ("gemini", "gemini4"),
        ("google", "gemini4"),
        ("gemma", "gemma4"),
        ("llama", "llama4"),
        ("meta", "llama4"),
        ("qwen", "qwen4"),
        ("qwen-4", "qwen4"),
        ("deepseek", "deepseek"),
        ("mistral", "mistral"),
        ("kimi", "kimi"),
        ("moonshot", "kimi"),
        ("glm", "glm5"),
        ("glm-4", "glm4"),
        ("grok", "grok"),
        ("xai", "grok"),
        ("minimax", "minimax"),
        ("command", "command-a-plus"),
        ("cohere", "command-a-plus"),
    ] {
        assert_eq!(Family::resolve(alias).unwrap().name(), expected, "{alias}");
        assert_eq!(
            Estimator::new(alias).unwrap().profile().name(),
            expected,
            "{alias}"
        );
    }

    // 4. resolve_loose / Estimator::for_model handles future snapshots and falls back safely.
    for (input, expected) in [
        ("  GPT-4o  ", "o200k"),
        ("gpt-4o-2999-01-01", "o200k"),
        ("gpt-6-mini-2027", "o200k"),
        ("gpt-4-turbo-2027", "cl100k"),
        ("gpt-4.1-mini-2027", "o200k"),
        ("o3-pro-2027", "o200k"),
        ("openai/gpt-6-nano", "o200k"),
        ("claude-sonnet-5-5-20270101", "claude-modern"),
        ("claude-opus-4-7-2026", "claude-modern"),
        ("claude-3-5-sonnet-20241022", "claude-legacy"),
        ("claude-sonnet-4-6-2026", "claude-legacy"),
        ("anthropic/claude-6-opus", "claude-modern"),
        ("anthropic.claude-opus-5-v1:0", "claude-modern"),
        ("gemini-5-pro", "gemini4"),
        ("gemini-2.5-pro-2027", "gemma3"),
        ("google/gemini-3.1-pro-preview", "gemma4"),
        ("llama-5-70b", "llama4"),
        ("meta-llama/Llama-3.3-8B-Custom", "llama3"),
        ("my-org/llama-4-custom", "llama4"),
        ("qwen-5-72b", "qwen4"),
        ("qwen3-14b-custom", "qwen3"),
        ("qwen3.5-custom", "qwen3.5"),
        ("grok-5-fast", "grok"),
        ("grok-4.2-mini", "grok-early"),
        ("mistral-large-5", "mistral-large"),
        ("codestral-2027", "mistral"),
        ("glm-6-turbo", "glm5"),
        ("glm-4.9", "glm4"),
        ("command-a-plus-2027", "command-a-plus"),
        // Unrecognized / contradictory / empty / auto / non-ASCII -> Universal fallback!
        ("", "universal"),
        ("   ", "universal"),
        ("auto", "universal"),
        ("universal", "universal"),
        ("anthropic/gpt-4o", "universal"),
        ("openai/claude-5", "universal"),
        ("completely-unknown-llm-2028", "universal"),
        ("gpt-4o\0", "universal"),
        ("qwen🚲", "universal"),
        ("orange-model", "universal"),
    ] {
        assert_eq!(
            Estimator::for_model(input).profile().name(),
            expected,
            "for_model({input:?})"
        );
    }

    // 5. Stream::from_raw and Fragment::from_raw reject non-zero padding and bad empty states.
    let mut raw_st = u.stream().to_raw();
    assert!(Stream::from_raw(raw_st).is_some());
    raw_st[38] = 1;
    assert!(Stream::from_raw(raw_st).is_none());
    let mut raw_st2 = u.stream().to_raw();
    raw_st2[30] = 3; // bytes == 0 with tail_len != 2
    assert!(Stream::from_raw(raw_st2).is_none());

    let mut raw_fr = u.prepare("").to_raw();
    assert!(Fragment::from_raw(raw_fr).is_some());
    raw_fr[63] = 1;
    assert!(Fragment::from_raw(raw_fr).is_none());
    let mut raw_fr2 = u.prepare("").to_raw();
    raw_fr2[0] = 7; // bytes == 0 with non-zero interior sum
    assert!(Fragment::from_raw(raw_fr2).is_none());
    assert_eq!(
        full_u,
        Estimator::for_model("unknown-future-model")
            .with_mode(Mode::Full)
            .tokens(sample)
    );
}
