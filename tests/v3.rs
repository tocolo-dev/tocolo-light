//! Behavioral tests, independent byte-at-a-time oracle, Stream chunk-invariance,
//! and associative Fragment monoid checks for the unified all-26 v3 engine.
#![cfg(feature = "v3")]

use tocolo_light::{Estimator, Family, Fragment, JoinError, Mode, Profile, Stream, v3};

const MODES: [Mode; 5] = [
    Mode::Tiny,
    Mode::Fast,
    Mode::Selective,
    Mode::Balanced,
    Mode::Full,
];

/// Independent, un-optimized byte-at-a-time reference oracle for `Mode::Full`
/// and `Fragment::averaged_tokens`, directly decoding `TLV3` v5 `src/v3/shared.bin`
/// and `src/v3/families.bin` (including Universal row 26)!
struct Oracle {
    four_tags: Vec<u8>,
    pairs: Vec<Vec<u8>>,
    fours: Vec<Vec<i8>>,
}

impl Oracle {
    fn load() -> Self {
        let u32_le = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
        let sh = include_bytes!("../src/v3/shared.bin");
        assert_eq!(&sh[..4], b"TLV3");
        assert_eq!(u32_le(&sh[4..8]), 5);
        let s4 = u32_le(&sh[8..12]);
        let s3 = u32_le(&sh[12..16]);
        let sw = u32_le(&sh[16..20]);
        assert_eq!(u32_le(&sh[20..24]), 4);
        assert_eq!((s4, s3, sw), (1 << 16, 1 << 15, 1 << 17));
        let four_tags = sh[24..24 + s4].to_vec();

        let fb = include_bytes!("../src/v3/families.bin");
        assert_eq!(&fb[..4], b"TLV3");
        assert_eq!(u32_le(&fb[4..8]), 5);
        let rows = u32_le(&fb[8..12]);
        assert_eq!(u32_le(&fb[12..16]), s4);
        assert_eq!(u32_le(&fb[16..20]), s3);
        assert_eq!(u32_le(&fb[20..24]), sw);
        let mut q = 24;
        let order_p = &fb[q..q + rows];
        q += rows;
        let parent_p = &fb[q..q + rows];
        q += rows;
        q += 2 * rows; // order_w, parent_w

        let decode = |enc: &[u8], stride: usize| -> Vec<Vec<u8>> {
            let mut out = vec![vec![0u8; stride]; rows];
            for (i, &fam_u8) in order_p.iter().enumerate() {
                let fam = usize::from(fam_u8);
                let par = parent_p[fam];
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
        let f_bytes = rows * s4;
        let mut pairs = decode(&fb[q..q + p_bytes], 65536);
        q += p_bytes;
        let mut fours: Vec<Vec<i8>> = decode(&fb[q..q + f_bytes], s4)
            .into_iter()
            .map(|r| r.into_iter().map(|v| v as i8).collect())
            .collect();

        // Derive Universal row 26 identically to build.rs.
        const FRONTIER: [usize; 10] = [0, 3, 5, 6, 8, 11, 12, 15, 17, 21];
        let median10 = |mut vals: [i32; 10]| -> i32 {
            vals.sort_unstable();
            let sum = vals[4] + vals[5];
            let half = sum.div_euclid(2);
            if (sum & 1) != 0 && (half & 1) != 0 {
                half + 1
            } else {
                half
            }
        };
        let mut u_pairs = vec![0u8; 65536];
        for i in 0..65536 {
            let mut vals = [0i32; 10];
            for (k, &fi) in FRONTIER.iter().enumerate() {
                vals[k] = i32::from(pairs[fi][i]);
            }
            u_pairs[i] = median10(vals).clamp(0, 255) as u8;
        }
        let mut u_fours = vec![0i8; s4];
        for i in 0..s4 {
            let mut vals = [0i32; 10];
            for (k, &fi) in FRONTIER.iter().enumerate() {
                vals[k] = i32::from(fours[fi][i]);
            }
            u_fours[i] = median10(vals).clamp(-128, 127) as i8;
        }
        pairs.push(u_pairs);
        fours.push(u_fours);

        Self {
            four_tags,
            pairs,
            fours,
        }
    }

    fn window64(&self, fi: usize, x: u32) -> i64 {
        let mut v = i64::from(self.pairs[fi][(x & 0xffff) as usize])
            + i64::from(self.pairs[fi][((x >> 8) & 0xffff) as usize])
            - 128;
        let h4 = x.wrapping_mul(0x9e37_79b9);
        let s4 = (h4 >> 16) as usize;
        if self.four_tags[s4] == (h4 >> 8) as u8 {
            v += i64::from(self.fours[fi][s4]);
        }
        v
    }

    fn full_no_runs(&self, text: &str, profile: Profile) -> u64 {
        if text.is_empty() {
            return 0;
        }
        let fi = usize::from(profile.index());
        let b = text.as_bytes();
        let n = b.len();
        let mut padded = Vec::with_capacity(n + 4);
        padded.push(255);
        padded.extend_from_slice(b);
        padded.extend_from_slice(&[255; 3]);
        let mut sum = 0i128;
        for k in 0..n.div_ceil(2) {
            let x = u32::from_le_bytes(padded[2 * k..2 * k + 4].try_into().unwrap());
            sum += i128::from(self.window64(fi, x));
        }
        ((sum + 32) >> 6).clamp(1, n as i128) as u64
    }

    fn averaged_no_runs(&self, text: &str, profile: Profile) -> u64 {
        if text.is_empty() {
            return 0;
        }
        let fi = usize::from(profile.index());
        let b = text.as_bytes();
        let n = b.len();
        let mut padded = Vec::with_capacity(n + 4);
        padded.push(255);
        padded.extend_from_slice(b);
        padded.extend_from_slice(&[255; 3]);
        let mut sum = 0i128;
        for i in 0..n {
            let x = u32::from_le_bytes(padded[i..i + 4].try_into().unwrap());
            sum += i128::from(self.window64(fi, x));
        }
        ((sum + 128) >> 7).clamp(1, n as i128) as u64
    }
}

#[test]
fn unrolled_full_agrees_with_independent_oracle_all_26_families() {
    let oracle = Oracle::load();
    for idx in 0..=v3::UNIVERSAL_INDEX {
        let profile = Profile::from_index(idx).unwrap();
        let c = Estimator::from_profile(profile).with_mode(Mode::Full);
        let mut text = String::new();
        for i in 0..80 {
            text.push_str(["a", "Z", "0", "我", "é", "💪", "!", "\0", "\r\n", " "][i % 10]);
            assert_eq!(
                c.tokens(&text),
                oracle.full_no_runs(&text, profile),
                "{} len={}",
                profile.name(),
                text.len()
            );
            assert_eq!(
                c.prepare(&text).averaged_tokens(),
                oracle.averaged_no_runs(&text, profile),
                "avg {} len={}",
                profile.name(),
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
            assert_eq!(c.tokens(sample), oracle.full_no_runs(sample, profile));
            assert_eq!(
                c.prepare(sample).averaged_tokens(),
                oracle.averaged_no_runs(sample, profile)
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
fn v3_beats_v1_and_chars_per_four_on_accuracy_regression() {
    let mut lines = include_str!("accuracy.tsv").lines();
    let header = lines.next().unwrap().split('\t').collect::<Vec<_>>();
    let rows = lines
        .map(|line| line.split('\t').collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let families = &header[..header.len() - 1];
    assert_eq!((families.len(), rows.len()), (19, 80));
    let mut tot_v3_sel = 0u64;
    let mut tot_v3_bal = 0u64;
    let mut tot_v1_bal = 0u64;
    let mut tot_rule = 0u64;
    for (col, name) in families.iter().enumerate() {
        let c3 = Estimator::new(name).unwrap();
        let c1 = tocolo_light::v1::Estimator::new(name).unwrap();
        let mut err_sel = 0u64;
        let mut err_bal = 0u64;
        let mut err_rule = 0u64;
        for row in &rows {
            let text = row[families.len()];
            let truth = row[col].parse::<u64>().unwrap();
            err_rule += truth.abs_diff(text.chars().count().div_ceil(4) as u64);
            err_sel += truth.abs_diff(c3.with_mode(Mode::Selective).tokens(text));
            err_bal += truth.abs_diff(c3.with_mode(Mode::Balanced).tokens(text));
            tot_v1_bal += truth.abs_diff(c1.tokens(text));
        }
        assert!(err_sel < err_rule && err_bal < err_rule, "{name}");
        tot_v3_sel += err_sel;
        tot_v3_bal += err_bal;
        tot_rule += err_rule;
    }
    assert!(tot_v3_sel < tot_rule && tot_v3_bal < tot_rule);
    assert!(
        tot_v3_sel < tot_v1_bal && tot_v3_bal < tot_v1_bal,
        "v3 ({tot_v3_sel}/{tot_v3_bal}) should beat v1 ({tot_v1_bal}) and chars/4 ({tot_rule})"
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

    // 2. Universal beats chars/4 by >2x on tiny accuracy.tsv and beats o200k cross-family
    //    apples-to-apples on the shared 192 KiB Pair2+Four64 core!
    let mut lines = include_str!("accuracy.tsv").lines();
    let header = lines.next().unwrap().split('\t').collect::<Vec<_>>();
    let rows = lines
        .map(|line| line.split('\t').collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let families = &header[..header.len() - 1];
    let o200k_full = Estimator::new("o200k").unwrap().with_mode(Mode::Full);
    let mut err_u = 0u64;
    let mut err_o_full = 0u64;
    let mut err_c4 = 0u64;
    for row in &rows {
        let text = row[families.len()];
        let pu = u.tokens(text);
        let po = o200k_full.tokens(text);
        let pc4 = text.chars().count().div_ceil(4) as u64;
        for cell in row.iter().take(families.len()) {
            let truth = cell.parse::<u64>().unwrap();
            err_u += truth.abs_diff(pu);
            err_o_full += truth.abs_diff(po);
            err_c4 += truth.abs_diff(pc4);
        }
    }
    assert!(
        err_u < err_o_full && err_u * 2 < err_c4,
        "universal ({err_u}) should beat o200k-core ({err_o_full}) and crush chars/4 ({err_c4})"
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

    // 5. Stream::from_raw and Fragment::from_raw reject invalid padding, reserved bits, and bad empty states.
    let mut raw_st = u.stream().to_raw();
    assert!(Stream::from_raw(raw_st).is_some());
    raw_st[38] = 1; // bytes == 0 with tail != [255; 3]
    assert!(Stream::from_raw(raw_st).is_none());
    let mut raw_st2 = u.stream().to_raw();
    raw_st2[24] = 3; // prefix > bytes
    assert!(Stream::from_raw(raw_st2).is_none());
    let mut raw_st3 = u.stream().to_raw();
    raw_st3[35] |= 0x80; // reserved bit set
    assert!(Stream::from_raw(raw_st3).is_none());
    let mut raw_st4 = u.stream().to_raw();
    raw_st4[36] = v3::UNIVERSAL_INDEX + 1; // invalid profile index
    assert!(Stream::from_raw(raw_st4).is_none());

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

#[test]
fn stream_resume_tracks_exact_suffix_deltas_and_roundtrips() {
    let est = Estimator::new("gpt-4o").unwrap();
    // Reject inconsistent empty / out-of-range seeds.
    assert!(est.resume("", 1).is_none());
    assert!(est.resume("a", 0).is_none());
    assert!(est.resume("abc", 4).is_none());
    assert!(Stream::resume("nonexistent-model", "hi", 1).is_err());

    // Empty resume behaves cleanly.
    let mut empty = est.resume("", 0).unwrap();
    assert_eq!(empty.total_bytes(), 0);
    assert_eq!(empty.tokens(), 0);
    assert_eq!(empty.estimate().sampled_bytes, 0);
    assert_eq!(
        empty.push("hello world"),
        Some(est.with_mode(Mode::Full).tokens("hello world"))
    );
    assert_eq!(empty.estimate().sampled_bytes, 11);

    // Resuming with exact Full prefix count tracks suffix additions closely across every UTF-8 split.
    let doc = "System prompt: answer briefly.\nUser: こんにちは 🚀 123456!\nAssistant: sure thing.";
    for model in ["o200k", "claude-modern", "gemini4", "glm5", "universal"] {
        let e = Estimator::new(model).unwrap();
        let full = e.with_mode(Mode::Full);
        let whole = full.tokens(doc);
        for (idx, _) in doc.char_indices() {
            let prefix = &doc[..idx];
            let suffix = &doc[idx..];
            let seed = full.tokens(prefix);
            let mut st = e.resume(prefix, seed).unwrap();
            assert_eq!(st.tokens(), seed);
            assert_eq!(st.total_bytes(), prefix.len());
            assert_eq!(st.estimate().sampled_bytes, 0);
            assert_eq!(st.estimate().sampled(), !prefix.is_empty());

            // Round-trip via raw bytes before and after pushing.
            let restored = Stream::from_raw(st.to_raw()).unwrap();
            assert_eq!(restored.to_raw(), st.to_raw());

            // Pushing suffix in small pieces matches pushing all at once.
            let mut st_piece = restored;
            for ch in suffix.chars() {
                let mut buf = [0u8; 4];
                st_piece.push(ch.encode_utf8(&mut buf)).unwrap();
            }
            let total = st.push(suffix).unwrap();
            assert_eq!(st_piece.tokens(), total, "{model} split={idx}");
            assert_eq!(st.total_bytes(), doc.len());
            assert_eq!(st.estimate().sampled_bytes, suffix.len());
            // Rounding of the integer seed can differ by at most 1 token from an unseeded Full pass.
            assert!(
                total.abs_diff(whole) <= 1,
                "{model} split={idx} resumed={total} full={whole}"
            );
            assert_eq!(Stream::from_raw(st.to_raw()).unwrap().to_raw(), st.to_raw());
        }
    }
    // Convenience constructors work identically.
    assert!(Stream::resume_universal("hello", 1).is_some());
    assert!(Stream::resume_for_model("unknown-future-llm", "hello", 1).is_some());
    assert!(Stream::resume("gpt-4o", "hello", 1).unwrap().is_some());
}

#[test]
fn fragment_averaged_tokens_and_embedded_runs() {
    // 1. Fragment::averaged_tokens / averaged_estimate metadata & parity stability.
    for model in ["o200k", "claude-modern", "gemma3", "grok", "universal"] {
        let e = Estimator::new(model).unwrap();
        let tail = "fn tokenize(input: &str) -> u64 { /* stable suffix */ 42 }\n".repeat(40);
        let f_even = e.prepare("aa").join(e.prepare(&tail)).unwrap();
        let f_odd = e.prepare("aaa").join(e.prepare(&tail)).unwrap();
        let est_even = f_even.averaged_estimate();
        let est_odd = f_odd.averaged_estimate();
        assert_eq!(est_even.method, v3::AVERAGED_METHOD);
        assert_eq!(est_even.mode, Mode::Full);
        assert_eq!(est_even.tokens, f_even.averaged_tokens());
        assert_eq!(est_even.sampled_bytes, f_even.total_bytes());
        assert!(!est_even.sampled());
        // Adding 1 ASCII char 'a' cannot cause large parity flicker across a 2 KiB suffix.
        assert!(
            est_odd.tokens.abs_diff(est_even.tokens) <= 2,
            "{model}: even={} odd={}",
            est_even.tokens,
            est_odd.tokens
        );
        // Empty fragment averaged_tokens == 0.
        assert_eq!(e.prepare("").averaged_tokens(), 0);
        // Pure run fragment averaged_tokens == tokens.
        let r = e.prepare(&"0".repeat(100));
        assert_eq!(r.averaged_tokens(), r.tokens());
    }

    // 2. Embedded uniform runs stay accurate in BOTH sampled and full modes!
    let space_run = format!("prefix text: {} :suffix text", " ".repeat(4000));
    let eq_run = format!("header\n{}\nfooter", "=".repeat(4000));
    let long_space = format!(
        "{}{}{}",
        "normal prose words here. ".repeat(3000),
        " ".repeat(60000),
        "end.".repeat(2000)
    );
    for model in ["o200k", "qwen4", "claude-modern", "gemini4", "universal"] {
        let e = Estimator::new(model).unwrap();
        for mode in MODES {
            let c = e.with_mode(mode);
            let t_sp = c.tokens(&space_run);
            // 4000 spaces is ~32-125 tokens depending on family, NEVER 1 or 4000!
            assert!(
                (15..=400).contains(&t_sp),
                "{model} {mode:?} embedded spaces got {t_sp}"
            );
            let t_eq = c.tokens(&eq_run);
            assert!(
                (20..=700).contains(&t_eq),
                "{model} {mode:?} embedded '=' got {t_eq}"
            );
            let t_long = c.tokens(&long_space);
            assert!(
                t_long > 10_000 && t_long < 35_000,
                "{model} {mode:?} long_space={t_long}"
            );
        }
    }

    // 3. Short-text Words128K (<=128 B Selective / <=256 B Balanced) and ShortTri32 (<=512 B) boundaries.
    for edge in [
        " ",
        "  a",
        "a ",
        "hello world",
        &"a ".repeat(64),     // exact 128 B
        &"a ".repeat(65),     // 130 B (Selective: ShortTri32; Balanced: Words128K <=256 B)
        &"a ".repeat(128),    // exact 256 B (Balanced Words128K boundary)
        &"a ".repeat(129),    // 258 B (ShortTri32)
        &"word ".repeat(102), // 510 B
        &"word ".repeat(103), // 515 B (Pair2+Four64)
    ] {
        for model in ["o200k", "claude-modern", "kimi", "universal"] {
            let e = Estimator::new(model).unwrap();
            let t = e.tokens(edge);
            let tb = e.with_mode(Mode::Balanced).tokens(edge);
            assert!(
                t >= 1 && t <= edge.len() as u64 && tb >= 1 && tb <= edge.len() as u64,
                "{model} len={} got sel={t} bal={tb}",
                edge.len()
            );
            if edge.len() <= 128 || edge.len() > 256 {
                assert_eq!(t, tb, "{model} len={}", edge.len());
            }
        }
    }

    // 4. Sampling payloads across medium (`32–128 KiB`) and large (`>= 128 KiB`) tiers.
    assert_eq!(Mode::Selective.payload(10_000), 4096);
    assert_eq!(Mode::Selective.payload(100_000), 16_384);
    assert_eq!(Mode::Selective.payload(131_072), 24_576);
    assert_eq!(Mode::Balanced.payload(10_000), 8192);
    assert_eq!(Mode::Balanced.payload(100_000), 24_576);
    assert_eq!(Mode::Balanced.payload(131_072), 32_768);
}

#[test]
fn byte_stream_handles_arbitrary_utf8_splits_and_atomic_errors() {
    use tocolo_light::{ByteStream, Utf8StreamError};

    let sample = "ASCII + 2B: café мир مرحبا + 3B: 中文日本語한국어 + 4B: 🚀🧪👨‍👩‍👧‍👦!\n";
    let bytes = sample.as_bytes();
    for model in ["universal", "o200k", "claude-modern", "qwen4"] {
        let est = Estimator::new(model).unwrap().with_mode(Mode::Full);
        let expected = est.tokens(sample);

        // 1. Push strictly 1 byte at a time across every multi-byte boundary!
        let mut s1 = est.byte_stream();
        for &b in bytes {
            s1.push_bytes(&[b]).unwrap();
        }
        assert!(!s1.has_pending());
        assert_eq!(s1.finish().unwrap(), expected);

        // 2. Push in varied awkward chunk sizes (2, 3, 5, 7 bytes) + resume check.
        let mut s2 = ByteStream::new(model).unwrap();
        let mut pos = 0;
        let sizes = [2, 3, 5, 7, 1, 4, 11];
        let mut k = 0;
        while pos < bytes.len() {
            let end = (pos + sizes[k % sizes.len()]).min(bytes.len());
            s2.push_bytes(&bytes[pos..end]).unwrap();
            pos = end;
            k += 1;
        }
        assert_eq!(s2.finish().unwrap(), expected);

        let prefix = "ASCII + 2B: ";
        let ptok = est.tokens(prefix);
        let mut resumed = ByteStream::resume(model, prefix, ptok).unwrap().unwrap();
        for &b in &bytes[prefix.len()..] {
            resumed.push_bytes(&[b]).unwrap();
        }
        assert!(resumed.finish().unwrap().abs_diff(expected) <= 1);
    }

    // 3. Atomic rollback on invalid UTF-8 and IncompleteUtf8 on finish().
    let mut bs = ByteStream::universal();
    bs.push_bytes("hello ".as_bytes()).unwrap();
    let tok_before = bs.tokens();
    let emoji = "🚀".as_bytes();
    bs.push_bytes(&emoji[..2]).unwrap();
    assert!(bs.has_pending() && bs.pending_bytes() == 2);
    assert_eq!(bs.finish(), Err(Utf8StreamError::IncompleteUtf8));
    // Invalid continuation byte must roll back atomically without corrupting pending!
    assert_eq!(bs.push_bytes(&[0xFF]), Err(Utf8StreamError::InvalidUtf8));
    assert_eq!(bs.pending_bytes(), 2);
    assert_eq!(bs.tokens(), tok_before);
    // Completing the valid emoji succeeds after rejected chunk!
    bs.push_bytes(&emoji[2..]).unwrap();
    assert_eq!(bs.pending_bytes(), 0);
    assert_eq!(
        bs.finish().unwrap(),
        Estimator::universal()
            .with_mode(Mode::Full)
            .tokens("hello 🚀")
    );
    // Reject overlong / surrogate prefix immediately (even mid-chunk after valid prefix!).
    let mut bs2 = ByteStream::universal();
    bs2.push_bytes(b"ok").unwrap();
    let before = bs2.tokens();
    assert_eq!(
        bs2.push_bytes(b"good\xED\xA0\x80"),
        Err(Utf8StreamError::InvalidUtf8)
    );
    assert_eq!(bs2.tokens(), before);
    assert_eq!(bs2.pending_bytes(), 0);
}

#[test]
fn tokens_range_and_property_stress_invariants() {
    use tocolo_light::{TokenRange, tokens_range, tokens_range_with_mode};

    assert_eq!(
        tokens_range(""),
        TokenRange {
            low: 0,
            median: 0,
            high: 0
        }
    );
    let samples = [
        "hello world",
        "fn main() { println!(\"hello\"); }",
        "中文日本語한국어 mixed with 1234567890 🚀",
        &"The quick brown fox jumps over the lazy dog. ".repeat(200),
    ];
    for text in samples {
        for mode in [
            Mode::Tiny,
            Mode::Fast,
            Mode::Selective,
            Mode::Balanced,
            Mode::Full,
        ] {
            let r = tokens_range_with_mode(text, mode);
            let univ = Estimator::universal().with_mode(mode).tokens(text);
            assert!(r.low <= r.median && r.median <= r.high, "{mode:?} {r:?}");
            assert_eq!(r.median, univ);
        }
        assert_eq!(
            tokens_range(text),
            tokens_range_with_mode(text, Mode::Selective)
        );
    }

    // Deterministic PRNG property stress across 120 generated multi-script documents:
    // checks Fragment associativity, ByteStream arbitrary byte splits, and truncate monotonicity.
    let alphabet = [
        "a", "b", " ", "\n", "fn ", "()", "{}", "0123", "中", "文", "日", "한", "🚀", "é", "мир",
        "=====", "    ",
    ];
    let mut seed: u64 = 0x5EED_CAFE_1234_5678;
    let next_u64 = |s: &mut u64| -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    };
    let est_full = Estimator::new("gpt-4o").unwrap().with_mode(Mode::Full);
    for _ in 0..120 {
        let len_toks = (next_u64(&mut seed) % 40) as usize + 1;
        let mut doc = String::new();
        for _ in 0..len_toks {
            doc.push_str(alphabet[(next_u64(&mut seed) as usize) % alphabet.len()]);
        }
        let full = est_full.tokens(&doc);
        // 1. ByteStream random byte-level splits (mid-UTF-8!)
        let raw = doc.as_bytes();
        let mut bs = est_full.byte_stream();
        let mut pos = 0;
        while pos < raw.len() {
            let step = ((next_u64(&mut seed) as usize) % 7) + 1;
            let end = (pos + step).min(raw.len());
            bs.push_bytes(&raw[pos..end]).unwrap();
            pos = end;
        }
        assert_eq!(bs.finish().unwrap(), full);
        // 2. Fragment 3-way associativity
        let p1 = doc.floor_char_boundary((next_u64(&mut seed) as usize) % (doc.len() + 1));
        let p2 = doc.floor_char_boundary((next_u64(&mut seed) as usize) % (doc.len() + 1));
        let (a, b) = if p1 <= p2 { (p1, p2) } else { (p2, p1) };
        let fa = est_full.prepare(&doc[..a]);
        let fb = est_full.prepare(&doc[a..b]);
        let fc = est_full.prepare(&doc[b..]);
        let left = fa.join(fb).unwrap().join(fc).unwrap();
        let right = fa.join(fb.join(fc).unwrap()).unwrap();
        assert_eq!(left.tokens(), full);
        assert_eq!(right.tokens(), full);
        assert_eq!(left.averaged_tokens(), right.averaged_tokens());
        // 3. Truncate monotonicity
        let t4 = est_full.prefix_within_tokens(&doc, 4);
        let t12 = est_full.prefix_within_tokens(&doc, 12);
        assert!(t4 <= t12 && doc.is_char_boundary(t4) && doc.is_char_boundary(t12));
    }
}

#[test]
fn single_pass_tokens_range_is_bit_exact_with_individual_profiles() {
    use tocolo_light::{Profile, tokens_range_with_mode};

    let frontier: [u8; 10] = [0, 3, 5, 6, 8, 11, 12, 15, 17, 21];
    let long_mixed =
        "fn solve(x: &str) -> u64 { /* 中文日本語한국어 🚀 123456 */ 42 }\n".repeat(2500); // >131 KiB
    let med_mixed = "The quick brown fox jumps over 123 lazy dogs! 中文🚀\n".repeat(400); // ~21 KiB
    let big_40k = "alpha beta gamma delta 0123456789 中文測試 🚀\n".repeat(900); // ~40 KiB
    let embed_run = format!("prefix {} suffix", " ".repeat(8000));
    let ascii_run = "a".repeat(200_000);
    let digit_run = "1234567890".repeat(20_000);
    let unicode_run = "中".repeat(50_000);
    let cases = [
        "",
        "a",
        "hi",
        "hello world",
        "The quick brown fox jumps over 123 lazy dogs! 中文🚀",
        &"a ".repeat(64),      // 128 B
        &"word ".repeat(60),   // 300 B (ShortTri32)
        &"token ".repeat(400), // 2400 B (Pair2+Four64 exact)
        &med_mixed,            // ~21 KiB (4 KiB/8 KiB strata)
        &big_40k,              // ~40 KiB (8 KiB/16 KiB strata)
        &long_mixed,           // >131 KiB (mix24/bal32)
        &embed_run,
        &ascii_run,
        &digit_run,
        &unicode_run,
    ];
    for text in cases {
        for mode in [
            Mode::Tiny,
            Mode::Fast,
            Mode::Selective,
            Mode::Balanced,
            Mode::Full,
        ] {
            let fast = tokens_range_with_mode(text, mode);
            let median = Estimator::universal().with_mode(mode).tokens(text);
            let mut low = median;
            let mut high = median;
            for idx in frontier {
                let c = Estimator::from_profile(Profile::from_index(idx).unwrap())
                    .with_mode(mode)
                    .tokens(text);
                low = low.min(c);
                high = high.max(c);
            }
            assert_eq!(
                (fast.low, fast.median, fast.high),
                (low, median, high),
                "mismatch at mode={mode:?} len={}",
                text.len()
            );
        }
    }
}

#[test]
fn smart_chunking_boundaries_overlap_tools_fit_and_fmt_write() {
    use core::fmt::Write as _;
    use tocolo_light::{ChunkOptions, Message, SplitBoundary, Tool, media};

    let est = Estimator::new("gpt-4o").unwrap();
    let doc = "First paragraph has several short sentences here.\n\nSecond paragraph has more text about tokenization and RAG.\nThird line continues right here.\n\nFourth paragraph with 中文日本語 🚀 emoji.";

    // 1. Truncate_at snaps to clean word / line / paragraph boundaries.
    let tw = est.truncate_at(doc, 10, SplitBoundary::Word);
    assert!(tw.ends_with(char::is_whitespace));
    assert!(est.with_mode(Mode::Full).tokens(tw) <= 10);
    let tp = est.truncate_at(doc, 18, SplitBoundary::Paragraph);
    assert!(tp.ends_with("\n\n"));

    // 2. Non-overlapping chunks_with covers entire text cleanly across all 4 boundaries.
    for boundary in [
        SplitBoundary::Char,
        SplitBoundary::Word,
        SplitBoundary::Line,
        SplitBoundary::Paragraph,
    ] {
        let chunks: Vec<&str> = est
            .chunks_with(doc, ChunkOptions::new(16).with_boundary(boundary))
            .collect();
        assert_eq!(chunks.concat(), doc);
        assert!(chunks.len() >= 2);
        for c in &chunks {
            assert!(est.with_mode(Mode::Full).tokens(c) <= 16);
        }
    }

    // 3. Overlapping chunks always advance, repeat trailing context, and terminate even when overlap >= max.
    let ov: Vec<&str> = est
        .chunks_with(
            doc,
            ChunkOptions::new(16)
                .with_overlap(5)
                .with_boundary(SplitBoundary::Word),
        )
        .collect();
    assert!(ov.len() >= 3);
    assert!(ov[0].starts_with("First paragraph"));
    assert!(ov.last().unwrap().ends_with("emoji."));
    // Verify adjacent overlap shares text!
    let shared_word = ov[0].split_whitespace().last().unwrap();
    assert!(ov[1].contains(shared_word));
    // Adversarial overlap >= max_tokens must still terminate cleanly!
    let adv: Vec<&str> = est
        .chunks_with(
            "one two three four five six",
            ChunkOptions::new(3).with_overlap(99),
        )
        .collect();
    assert!(!adv.is_empty() && adv.len() < 30);
    assert_eq!(est.chunks_with(doc, ChunkOptions::new(0)).count(), 0);

    // 4. core::fmt::Write on Stream and ByteStream (zero String allocation!).
    let body = "hello world 🚀";
    let mut s = est.stream();
    write!(&mut s, "Turn {}: {body}", 42).unwrap();
    assert_eq!(
        s.tokens(),
        est.with_mode(Mode::Full).tokens("Turn 42: hello world 🚀")
    );
    let mut bs = est.byte_stream();
    write!(&mut bs, "Turn {}: {body}", 42).unwrap();
    assert_eq!(bs.finish().unwrap(), s.tokens());

    // 5. Tools, sliding-window fit_messages, and unified request_tokens.
    let tools = [
        Tool::new(
            "get_weather",
            "Fetch current weather for a city.",
            r#"{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}"#,
        ),
        Tool::new(
            "search_docs",
            "Search indexed docs.",
            r#"{"type":"object"}"#,
        ),
    ];
    let t_tok = est.tools_tokens(tools);
    assert!(t_tok > 30);
    assert_eq!(est.tools_tokens(core::iter::empty()), 0);

    let msgs = [
        Message::new("system", "You are a helpful coding assistant."),
        Message::new(
            "user",
            "Old turn one with plenty of words to push the budget up.",
        ),
        Message::new(
            "assistant",
            "Old reply one with even more words to fill context.",
        ),
        Message::new("user", "Old turn two talking about historical details."),
        Message::new("user", "Latest question: fix the bug."),
    ];
    let full_chat = est.chat_tokens(msgs);
    let plan_all = est.fit_messages(&msgs, full_chat, 1);
    assert_eq!(plan_all.dropped_count, 0);
    assert_eq!(plan_all.total_tokens, full_chat);

    let tight_budget = est.chat_tokens([msgs[0], msgs[4]]) + 2;
    let plan_trim = est.fit_messages(&msgs, tight_budget, 1);
    assert_eq!(plan_trim.kept_leading, 1);
    assert_eq!(plan_trim.drop_start, 1);
    assert_eq!(plan_trim.drop_end, 4);
    assert_eq!(plan_trim.dropped_count, 3);
    assert_eq!(plan_trim.kept_count, 2);
    assert!(plan_trim.total_tokens <= tight_budget);
    assert_eq!(plan_trim.total_tokens, est.chat_tokens([msgs[0], msgs[4]]));

    // Unified request_tokens = chat + tools + multimodal media parts
    let mp = media::Profile::new("gpt-6-astra").unwrap();
    let img = media::Part::Image {
        width: 2048,
        height: 2048,
        detail: media::Detail::High,
    };
    let req = est.request_tokens(msgs, tools, Some(mp), [img]).unwrap();
    assert_eq!(req, full_chat + t_tok + 3000);
}

#[test]
fn tlv3_v5_fourway_swar_table_invariants() {
    let u32_le = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
    let sh = include_bytes!("../src/v3/shared.bin");
    assert_eq!(&sh[..4], b"TLV3");
    assert_eq!(u32_le(&sh[4..8]), 5);
    let s4 = u32_le(&sh[8..12]);
    let s3 = u32_le(&sh[12..16]);
    let sw = u32_le(&sh[16..20]);
    assert_eq!(u32_le(&sh[20..24]), 4);
    assert_eq!(sh.len(), 24 + s4 + s3 + sw * 2);
    let tag_bytes = &sh[24 + s4 + s3..];
    let mut filled = 0usize;
    for bucket in tag_bytes.as_chunks::<8>().0 {
        let mut tags = [0u16; 4];
        let mut seen_zero = false;
        for (way, chunk) in bucket.as_chunks::<2>().0.iter().enumerate() {
            let tag = u16::from_le_bytes(*chunk);
            assert!(tag <= 0x1fff, "13-bit tag out of range: {tag}");
            if tag == 0 {
                seen_zero = true;
            } else {
                assert!(!seen_zero, "non-zero tag after empty lane in bucket");
                assert!(
                    !tags[..way].contains(&tag),
                    "duplicate 13-bit tag {tag} inside 4-way bucket"
                );
                filled += 1;
            }
            tags[way] = tag;
        }
    }
    assert!(
        filled > 120_000,
        "expected >120K filled 4-way slots, got {filled}"
    );
}

#[test]
fn tokens_batch_into_is_bit_exact_and_bytestream_ascii_matches_full() {
    use tocolo_light::{ByteStream, Utf8StreamError, tokens_batch_into};

    // Build a >550-item mixed-length corpus crossing the 512-item tile boundary,
    // including empty strings, tiny/short/med/long/mega strings, ASCII runs,
    // digit runs (for GLM-4 variable-digit coverage), and Unicode runs!
    let mut items: Vec<String> = Vec::with_capacity(560);
    items.push(String::new());
    items.push("a".into());
    items.push("hello world".into());
    items.push("0".repeat(48));
    items.push("0123456789".repeat(5));
    items.push("=".repeat(200));
    items.push(format!("a{}", " ".repeat(255))); // worst-case 256 space-split segments in <=256 B!
    items.push("中".repeat(80));
    items.push("🚀".repeat(60));
    items.push("The quick brown fox jumps over the lazy dog. ".repeat(4)); // ~180 B (Balanced <=256 B)
    items.push("fn main() { println!(\"hello world\"); }\n".repeat(10)); // ~390 B (ShortTri32)
    items.push("{\"id\":42,\"text\":\"mixed JSON + 中文 + emoji 🚀\"}\n".repeat(60)); // ~2.8 KiB
    items.push("The quick brown fox jumps over the lazy dog. ".repeat(3500)); // >128 KiB (mix24)
    for i in 0..548 {
        match i % 5 {
            0 => items.push(format!("short prompt #{i} with hello world")),
            1 => items.push(format!("medium prompt #{i}: {}", "word ".repeat(35))),
            2 => items.push(format!("tri prompt #{i}: {}", "token ".repeat(65))),
            3 => items.push(format!(
                "long doc #{i}: {}",
                "alpha beta gamma. ".repeat(45)
            )),
            _ => items.push(format!("run #{i}: {}", " ".repeat(20 + (i % 150)))),
        }
    }

    for model in ["universal", "o200k", "claude-modern", "glm4"] {
        let base = Estimator::new(model).unwrap();
        for mode in MODES {
            let est = base.with_mode(mode);
            let mut out = vec![u64::MAX; items.len()];
            let written = est.tokens_batch_into(&items, &mut out);
            assert_eq!(written, items.len());
            for (idx, (s, &got)) in items.iter().zip(out.iter()).enumerate() {
                assert_eq!(
                    got,
                    est.tokens(s),
                    "batch mismatch model={model} mode={mode:?} idx={idx} len={}",
                    s.len()
                );
            }
            // Short output buffer writes exact prefix without panicking.
            let mut short_out = [0u64; 7];
            assert_eq!(est.tokens_batch_into(&items, &mut short_out), 7);
            assert_eq!(&short_out[..], &out[..7]);
        }
    }

    // Convenience no-arg tokens_batch_into matches Universal Selective.
    let mut u_out = vec![0u64; 32];
    assert_eq!(tokens_batch_into(&items[..32], &mut u_out), 32);
    for (s, &got) in items[..32].iter().zip(u_out.iter()) {
        assert_eq!(got, tocolo_light::tokens(s));
    }

    // tokens_range_batch_into matches tokens_range_with_mode bit-for-bit across all 5 modes
    // and >512 items crossing the 256-item tile boundary.
    for mode in MODES {
        let mut r_out = vec![
            tocolo_light::TokenRange {
                low: u64::MAX,
                median: u64::MAX,
                high: u64::MAX,
            };
            items.len()
        ];
        assert_eq!(
            tocolo_light::tokens_range_batch_into(&items, mode, &mut r_out),
            items.len()
        );
        for (idx, (s, &got)) in items.iter().zip(r_out.iter()).enumerate() {
            assert_eq!(
                got,
                tocolo_light::tokens_range_with_mode(s, mode),
                "range batch mismatch mode={mode:?} idx={idx} len={}",
                s.len()
            );
            assert!(got.low <= got.median && got.median <= got.high);
        }
        let mut short_r = [tocolo_light::TokenRange {
            low: 0,
            median: 0,
            high: 0,
        }; 5];
        assert_eq!(
            tocolo_light::tokens_range_batch_into(&items, mode, &mut short_r),
            5
        );
        assert_eq!(&short_r[..], &r_out[..5]);
    }
    let empty_strs: [&str; 0] = [];
    let mut empty_r: [tocolo_light::TokenRange; 0] = [];
    assert_eq!(
        tocolo_light::tokens_range_batch_into(&empty_strs, Mode::Selective, &mut empty_r),
        0
    );

    // ByteStream ASCII fast path: pure ASCII runs, GLM-4 digit runs, normal prose,
    // and atomic rollback on invalid UTF-8 after ASCII chunks.
    for model in ["universal", "o200k", "glm4"] {
        let est = Estimator::new(model).unwrap().with_mode(Mode::Full);
        for sample in [
            "00000000000000000000000000000000",
            "01234567890123456789012345678901",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "The quick brown fox jumps over the lazy dog! 12345\n",
            "short",
        ] {
            let expected = est.tokens(sample);
            for step in [1usize, 2, 3, 4, 7, 16] {
                let mut bs = ByteStream::new(model).unwrap();
                for chunk in sample.as_bytes().chunks(step) {
                    let c = bs.push_bytes(chunk).unwrap();
                    assert_eq!(c, bs.tokens());
                }
                assert_eq!(bs.finish().unwrap(), expected, "{model} step={step}");
            }
        }
        let mut bs = ByteStream::new(model).unwrap();
        let before = bs.push_bytes(b"hello world ").unwrap();
        assert_eq!(
            bs.push_bytes(&[0xff, 0xfe]),
            Err(Utf8StreamError::InvalidUtf8)
        );
        assert_eq!(bs.tokens(), before);
        assert!(!bs.has_pending());
        assert_eq!(
            bs.push_bytes(b"again").unwrap(),
            est.tokens("hello world again")
        );
    }
}

#[test]
fn prefix_within_tokens_and_overlap_parity_stress() {
    use tocolo_light::{ChunkOptions, SplitBoundary};

    let odd_latin = format!("a{}", "é".repeat(400));
    let odd_emoji = format!("ab{}", "🔥".repeat(200));
    let cliff = format!("{}{}", " ".repeat(1200), "中文字測試！".repeat(300));
    let runs_and_paras = format!(
        "{}\n\n{}\n\n{}",
        "The quick brown fox jumps over 123 lazy dogs. ".repeat(40),
        "    ".repeat(40),
        "fn main() { println!(\"hello\"); }\n".repeat(40)
    );
    let cjk =
        "这是一个用于测试中文文本分词估算与重叠分块性能的长文档示例，包含标点符号和数字12345。\n"
            .repeat(60);
    let samples: [&str; 5] = [&odd_latin, &odd_emoji, &cliff, &runs_and_paras, &cjk];

    for model in ["universal", "gpt-4o", "claude-modern", "glm5", "kimi"] {
        let est = Estimator::new(model).unwrap();
        let full = est.with_mode(Mode::Full);
        for &doc in &samples {
            for budget in [1u64, 8, 31, 32, 33, 64, 128, 300, 600] {
                let cut = est.prefix_within_tokens(doc, budget);
                assert!(doc.is_char_boundary(cut));
                assert!(
                    full.tokens(&doc[..cut]) <= budget,
                    "{model} budget={budget} cut={cut}"
                );
                if cut < doc.len() {
                    let next = doc.ceil_char_boundary(cut + 1);
                    assert!(
                        full.tokens(&doc[..next]) > budget,
                        "{model} tight prefix failed budget={budget} cut={cut}"
                    );
                }
            }
            for boundary in [
                SplitBoundary::Char,
                SplitBoundary::Word,
                SplitBoundary::Line,
                SplitBoundary::Paragraph,
            ] {
                for (max_tok, ov_tok) in [(64u64, 16u64), (128, 32), (256, 64), (32, 31)] {
                    let opts = ChunkOptions::new(max_tok)
                        .with_overlap(ov_tok)
                        .with_boundary(boundary);
                    let chunks: Vec<&str> = est.chunks_with(doc, opts).collect();
                    assert!(!chunks.is_empty());
                    for (idx, &ch) in chunks.iter().enumerate() {
                        assert!(!ch.is_empty());
                        if ch.chars().count() > 1 {
                            assert!(
                                full.tokens(ch) <= max_tok,
                                "{model} {boundary:?} max={max_tok} ov={ov_tok} got={} ch_len={} ch_tail={:?}",
                                full.tokens(ch),
                                ch.len(),
                                &ch[ch.floor_char_boundary(ch.len().saturating_sub(24))..]
                            );
                        }
                        if idx + 1 < chunks.len() {
                            // Verify exact overlap suffix satisfies budget (`<= ov_tok`).
                            let cur_end = ch.as_ptr() as usize + ch.len();
                            let next_start = chunks[idx + 1].as_ptr() as usize;
                            assert!(next_start > ch.as_ptr() as usize);
                            if next_start < cur_end {
                                let overlap = &ch[ch.len() - (cur_end - next_start)..];
                                assert!(
                                    full.tokens(overlap) <= ov_tok,
                                    "{model} {boundary:?} ov={ov_tok} got={}",
                                    full.tokens(overlap)
                                );
                            }
                        }
                    }
                    let last = chunks.last().unwrap();
                    assert_eq!(
                        last.as_ptr() as usize + last.len(),
                        doc.as_ptr() as usize + doc.len()
                    );
                }
            }
        }
    }

    // Regression: non-monotone right-edge sentinel dip (e.g. "hello world today"
    // on o200k where len 9 -> 2, len 10 -> 3, len 11 -> 2) resolves to len 11.
    let o200k = Estimator::new("o200k").unwrap();
    let sample = "hello world today";
    let cut = o200k.prefix_within_tokens(sample, 2);
    assert!(o200k.with_mode(Mode::Full).tokens(&sample[..cut]) <= 2);
    let true_max = sample
        .char_indices()
        .map(|(i, c)| i + c.len_utf8())
        .filter(|&e| o200k.with_mode(Mode::Full).tokens(&sample[..e]) <= 2)
        .max()
        .unwrap_or(0);
    assert_eq!(cut, true_max);
}

#[test]
fn raw_stream_and_fragment_fuzz_never_panics() {
    // Adversarial deterministic fuzz over Stream::from_raw and Fragment::from_raw:
    // crafted extreme values (i128::MAX/MIN, usize::MAX, Scalar patterns with tiny
    // bytes, random noise) must either fail closed (None) or run all operations
    // without panicking.
    let mut seed = 0x517c_c1b7_2722_0a95u64;
    let mut next_u64 = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };

    // 1. Targeted crafted Stream states with extreme units, bytes, and Scalar patterns.
    let crafted_streams: &[[u8; 40]] = &[
        {
            let mut r = [0u8; 40];
            r[0..16].copy_from_slice(&i128::MAX.to_le_bytes());
            r[16..24].copy_from_slice(&(usize::MAX as u64).to_le_bytes());
            r[36] = 26;
            r
        },
        {
            let mut r = [0u8; 40];
            r[0..16].copy_from_slice(&i128::MIN.to_le_bytes());
            r[16..24].copy_from_slice(&1u64.to_le_bytes());
            // Pattern::Scalar('😀') with bytes == 1 (< 4)
            let packed = (0x1f600u32) | (3u32 << 28);
            r[32..36].copy_from_slice(&packed.to_le_bytes());
            r[36] = 0;
            r
        },
        {
            let mut r = [0u8; 40];
            r[0..16].copy_from_slice(&i128::MAX.to_le_bytes());
            r[16..24].copy_from_slice(&(usize::MAX as u64 - 1).to_le_bytes());
            r[36] = 0;
            r
        },
    ];
    for &raw in crafted_streams {
        if let Some(mut st) = Stream::from_raw(raw) {
            let _ = st.tokens();
            let _ = st.estimate();
            let _ = st.push("a");
            let _ = st.push("hello world 🚀");
            let _ = st.tokens();
        }
    }

    // 2. Targeted crafted Fragment states with extreme interiors, bytes, and Scalar patterns.
    let crafted_frags: &[[u8; 64]] = &[
        {
            let mut r = [0u8; 64];
            r[0..16].copy_from_slice(&i128::MAX.to_le_bytes());
            r[16..32].copy_from_slice(&i128::MAX.to_le_bytes());
            r[32..40].copy_from_slice(&(usize::MAX as u64).to_le_bytes());
            r[45] = 0;
            r
        },
        {
            let mut r = [0u8; 64];
            r[0..16].copy_from_slice(&i128::MIN.to_le_bytes());
            r[16..32].copy_from_slice(&i128::MIN.to_le_bytes());
            r[32..40].copy_from_slice(&1u64.to_le_bytes());
            r[40..44].copy_from_slice(&0x1f600u32.to_le_bytes());
            r[44] = 3; // Scalar('😀') with bytes == 1
            r[45] = 26;
            r
        },
    ];
    let unit = Fragment::new("o200k", "hello").unwrap();
    for &raw in crafted_frags {
        if let Some(f) = Fragment::from_raw(raw) {
            let _ = f.tokens();
            let _ = f.averaged_tokens();
            let _ = f.estimate();
            let _ = f.averaged_estimate();
            let _ = f.join(unit);
            let _ = f.join(f);
        }
    }

    // 3. Random noise over raw buffers (2,000 iterations each).
    for _ in 0..2000 {
        let mut rs = [0u8; 40];
        for chunk in rs.as_chunks_mut::<8>().0 {
            *chunk = next_u64().to_le_bytes();
        }
        rs[36] %= 28;
        if let Some(mut st) = Stream::from_raw(rs) {
            let _ = st.tokens();
            let _ = st.push("test");
        }
        let mut rf = [0u8; 64];
        for chunk in rf[..52].as_chunks_mut::<4>().0 {
            *chunk = (next_u64() as u32).to_le_bytes();
        }
        rf[44] %= 5;
        rf[45] %= 28;
        if let Some(f) = Fragment::from_raw(rf) {
            let _ = f.tokens();
            let _ = f.averaged_tokens();
            let _ = f.join(f);
        }
    }
}

#[test]
fn wave6_resume_empty_bedrock_loose_and_range_batch_all_regimes() {
    // 1. resume("", 0) matches stream() bit-for-bit even on uniform runs.
    for model in ["universal", "o200k", "claude-modern", "glm5"] {
        let est = Estimator::new(model).unwrap();
        for run in ["a".repeat(1000), "0123456789".repeat(100), "🚀".repeat(500)] {
            let mut s1 = est.stream();
            let mut s2 = est.resume("", 0).unwrap();
            assert_eq!(s1.push(&run), s2.push(&run));
            assert_eq!(s1.tokens(), est.with_mode(Mode::Full).tokens(&run));
            assert_eq!(s2.tokens(), est.with_mode(Mode::Full).tokens(&run));
        }
    }

    // 2. Bedrock cross-region prefixes, OpenRouter suffixes, and gemini-3.1-flash-lite.
    assert_eq!(
        Estimator::for_model("us.anthropic.claude-opus-4-7-v1:0")
            .profile()
            .name(),
        "claude-modern"
    );
    assert_eq!(
        Estimator::for_model("global.anthropic.claude-sonnet-4-6-v1:0")
            .profile()
            .name(),
        "claude-legacy"
    );
    assert_eq!(
        Estimator::for_model("eu.meta.llama4-scout-17b-instruct-v1:0")
            .profile()
            .name(),
        "llama4"
    );
    assert_eq!(
        Estimator::for_model("openai/gpt-4o:free").profile().name(),
        "o200k"
    );
    assert_eq!(
        Estimator::for_model("google/gemini-3.1-flash-lite-001")
            .profile()
            .name(),
        "gemma4"
    );
    // Contradictory Bedrock region + provider still falls back to Universal.
    assert_eq!(
        Estimator::for_model("us.anthropic.gpt-4o-v1:0")
            .profile()
            .name(),
        "universal"
    );

    // 3. prefix_within_tokens fast-path (>=32 tokens) matches exact Full invariant across UTF-8 & cliffs.
    let cliff_doc = format!(
        "Intro sentence. {} {} {} {}",
        "日本語テスト🚀".repeat(80),
        "a".repeat(500),
        "fn main() { println!(\"hello world\"); }\n".repeat(40),
        "0123456789".repeat(60)
    );
    for model in ["universal", "o200k", "claude-modern", "glm5"] {
        let est = Estimator::new(model).unwrap();
        let full = est.with_mode(Mode::Full);
        for budget in [32u64, 48, 64, 128, 256, 512, 1024] {
            let cut = est.prefix_within_tokens(&cliff_doc, budget);
            assert!(cliff_doc.is_char_boundary(cut));
            assert!(
                full.tokens(&cliff_doc[..cut]) <= budget,
                "{model} budget={budget} cut={cut}"
            );
            if cut < cliff_doc.len() {
                let next = cliff_doc.ceil_char_boundary(cut + 1);
                // If within budget it could only be after a >16 B dip; normally next exceeds budget.
                assert!(full.tokens(&cliff_doc[..next]) > budget || cliff_doc.len() - cut <= 16);
            }
        }
    }

    // 4. tokens_range_batch_into is 100% bit-exact with tokens_range_with_mode across all 5 modes & length regimes.
    let base = "The quick brown fox jumps over 123 lazy dogs! 中文🚀 fn main() {}\n";
    let mut docs: Vec<String> = Vec::new();
    for target in [
        0usize, 1, 16, 128, 129, 192, 193, 256, 257, 512, 513, 4096, 4097, 8192, 8193, 32768,
        131072, 140000,
    ] {
        if target == 0 {
            docs.push(String::new());
        } else {
            let mut s = base.repeat(target / base.len() + 2);
            let cut = s.floor_char_boundary(target);
            s.truncate(cut);
            docs.push(s);
        }
    }
    let mut batch_out = vec![
        v3::TokenRange {
            low: 0,
            median: 0,
            high: 0,
        };
        docs.len()
    ];
    for mode in [
        Mode::Tiny,
        Mode::Fast,
        Mode::Selective,
        Mode::Balanced,
        Mode::Full,
    ] {
        let written = v3::tokens_range_batch_into(&docs, mode, &mut batch_out);
        assert_eq!(written, docs.len());
        for (i, doc) in docs.iter().enumerate() {
            assert_eq!(
                batch_out[i],
                v3::tokens_range_with_mode(doc, mode),
                "mode={mode:?} doc_len={}",
                doc.len()
            );
        }
    }
}

#[test]
fn wave10_crlf_paragraph_chunks_raw_invariants_and_extreme_budgets() {
    use tocolo_light::v3::{ChunkOptions, SplitBoundary};
    let est = Estimator::new("gpt-4o").unwrap();

    // 1. Windows CRLF (\r\n\r\n) paragraph breaks are honored by truncate_at and chunks_with.
    let crlf_doc = "First paragraph line one.\r\nFirst paragraph line two.\r\n\r\nSecond paragraph line one.\r\nSecond paragraph line two.";
    let p1 = "First paragraph line one.\r\nFirst paragraph line two.\r\n\r\n";
    let p1_tok = est.with_mode(Mode::Full).tokens(p1);
    let cut = est.truncate_at(crlf_doc, p1_tok + 3, SplitBoundary::Paragraph);
    assert_eq!(cut, p1);
    let chunks: Vec<&str> = est
        .chunks_with(
            crlf_doc,
            ChunkOptions::new(p1_tok + 3).with_boundary(SplitBoundary::Paragraph),
        )
        .collect();
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0], p1);
    assert_eq!(chunks.concat(), crlf_doc);

    // 2. Extreme budgets & 4-byte emoji progress guarantee (`max_tokens = 1`, `overlap >= max_tokens`).
    let emojis = "🚀😀🎉中文";
    let e_chunks: Vec<&str> = est
        .chunks_with(
            emojis,
            ChunkOptions::new(1)
                .with_overlap(u64::MAX)
                .with_boundary(SplitBoundary::Paragraph),
        )
        .collect();
    assert_eq!(e_chunks.concat(), emojis);
    assert_eq!(
        est.truncate_at(emojis, u64::MAX, SplitBoundary::Word),
        emojis
    );
    assert!(est.fits(emojis, u64::MAX));
    assert_eq!(est.chunks_with(emojis, ChunkOptions::new(0)).count(), 0);

    // 3. Stream::from_raw rejects seeded==true on empty bytes and ASCII Pattern::Scalar.
    let mut bad_seeded = v3::Stream::universal().to_raw();
    bad_seeded[32..36].copy_from_slice(&(1u32 << 30).to_le_bytes());
    assert!(v3::Stream::from_raw(bad_seeded).is_none());

    let mut bad_scalar_frag = v3::Fragment::universal("hello").to_raw();
    bad_scalar_frag[44] = 3; // Pattern::Scalar
    bad_scalar_frag[40..44].copy_from_slice(&(b'a' as u32).to_le_bytes());
    assert!(v3::Fragment::from_raw(bad_scalar_frag).is_none());

    // 4. ByteStream 1-byte-at-a-time streaming with BOM + invalid byte atomic rollback.
    let sample = "\u{feff}hello 🚀 café 中文\n";
    let mut bs = est.byte_stream();
    for &byte in sample.as_bytes() {
        bs.push_bytes(&[byte]).unwrap();
    }
    let before_err = bs.tokens();
    assert_eq!(bs.push_bytes(&[0xf0, 0x9f]).unwrap(), before_err);
    assert_eq!(bs.pending_bytes(), 2);
    assert_eq!(
        bs.push_bytes(&[0x9a, 0x80, 0xff]),
        Err(v3::Utf8StreamError::InvalidUtf8)
    );
    assert_eq!(bs.pending_bytes(), 2);
    assert_eq!(bs.tokens(), before_err);
    bs.push_bytes(&[0x9a, 0x80]).unwrap();
    assert_eq!(
        bs.finish().unwrap(),
        est.with_mode(Mode::Full).tokens(&format!("{sample}🚀"))
    );

    // 5. fit_messages with u64::MAX budget and usize::MAX keep_leading never overflows.
    let msgs = [
        tocolo_light::Message::new("system", "sys"),
        tocolo_light::Message::new("user", "hello"),
    ];
    let plan = est.fit_messages(&msgs, u64::MAX, usize::MAX);
    assert_eq!(plan.kept_leading, 2);
    assert_eq!(plan.dropped_count, 0);
    assert_eq!(plan.total_tokens, est.chat_tokens(msgs));

    // 6. Wave 14 loose-routing coverage for voxtral, muse, embeddinggemma, and c4ai-aya.
    assert_eq!(
        Estimator::for_model("mistralai/Voxtral-4B-TTS-2603")
            .profile()
            .name(),
        "mistral"
    );
    assert_eq!(
        Estimator::for_model("voxtral-small-latest")
            .profile()
            .name(),
        "mistral"
    );
    assert_eq!(
        Estimator::for_model("meta-models/Muse-Glimmer-30B")
            .profile()
            .name(),
        "llama4"
    );
    assert_eq!(
        Estimator::for_model("google/embeddinggemma-2")
            .profile()
            .name(),
        "gemma4"
    );
    assert_eq!(
        Estimator::for_model("c4ai-aya-vision-32b").profile().name(),
        "command-a"
    );
    assert_eq!(
        Estimator::for_model("CohereLabs/c4ai-aya-vision-32b")
            .profile()
            .name(),
        "command-a"
    );
    assert_eq!(
        Estimator::for_model("CohereLabs/c4ai-command-a-03-2025")
            .profile()
            .name(),
        "command-a"
    );

    // 7. Wave 15 exact catalog expansion + honest universal fallback for unrelated vocabularies.
    for (model, expected) in [
        ("gpt-6-astra-healthcare", "o200k"),
        ("gpt-realtime-2", "o200k"),
        ("amazon.nova-pro-v1:0", "o200k"),
        ("microsoft/Phi-4-mini-instruct", "o200k"),
        ("microsoft/phi-4", "cl100k"),
        ("gemini-2.5-flash-preview-tts", "gemma3"),
        ("gemini-3.5-transcribe", "gemma4"),
        ("google/embeddinggemma-2", "gemma4"),
        ("gemini-4-live", "gemini4"),
        ("qwen-max", "qwen3"),
        ("qwen3.5-omni-flash-realtime", "qwen3.5"),
        ("mistralai/Devstral-2-123B-Instruct-2512", "mistral"),
        ("mistral-embed", "mistral-legacy"),
        (
            "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4",
            "mistral",
        ),
        ("MiniMax-M4", "minimax"),
        ("CohereLabs/command-a-plus-05-2026-bf16", "command-a-plus"),
        ("command-a-vision-07-2025", "command-a"),
        ("glm-4-32b-0414-128k", "glm4"),
    ] {
        assert_eq!(
            Estimator::new(model)
                .unwrap_or_else(|_| panic!("expected exact catalog hit for {model}"))
                .profile()
                .name(),
            expected,
            "wrong family for {model}"
        );
    }
    for unrelated in [
        "BAAI/bge-base-en-v1.5",
        "sentence-transformers/all-MiniLM-L6-v2",
        "openai/whisper-large-v3",
    ] {
        assert!(Estimator::new(unrelated).is_err());
        assert_eq!(
            Estimator::for_model(unrelated).profile().name(),
            "universal"
        );
    }
}

#[test]
fn wave18_core_numeric_invariants_and_adversarial_unicode_stress() {
    use tocolo_light::media::{Detail, Part, Profile as MediaProfile};
    use tocolo_light::{Message, Tool};

    // 1. Every single 1-byte ASCII scalar + multi-byte / ZWJ / combining / max-scalar / huge runs
    // must satisfy 1 <= tokens(s) <= s.len() across all 27 profiles x all 5 modes.
    let mut samples: Vec<String> = (0u8..=127u8).map(|b| String::from(b as char)).collect();
    samples.extend([
        String::new(),
        "é".to_owned(),
        "ж".to_owned(),
        "م".to_owned(),
        "中".to_owned(),
        "한".to_owned(),
        "\u{200D}".to_owned(),
        "\u{FE0F}".to_owned(),
        "\u{0301}".to_owned(),
        "🚀".to_owned(),
        "𐍈".to_owned(),
        "\u{10FFFF}".to_owned(),
        "e\u{0301}\u{0302}\u{0303}".to_owned(),
        "👨‍👩‍👧‍👦🇺🇸🇯🇵".to_owned(),
        "a".repeat(100_000),
        "0".repeat(100_000),
        "中".repeat(35_000),
        "🚀".repeat(26_000),
        "\r\n".repeat(50_000),
    ]);
    let modes = [
        Mode::Tiny,
        Mode::Fast,
        Mode::Selective,
        Mode::Balanced,
        Mode::Full,
    ];
    for idx in 0..=26u8 {
        let prof = Profile::from_index(idx).unwrap();
        for mode in modes {
            let est = Estimator::from_profile(prof).with_mode(mode);
            for s in &samples {
                let tok = est.tokens(s);
                if s.is_empty() {
                    assert_eq!(tok, 0);
                } else {
                    assert!(
                        tok >= 1 && tok <= s.len() as u64,
                        "invariant violated for prof={} mode={:?} len={} tok={}",
                        prof.name(),
                        mode,
                        s.len(),
                        tok
                    );
                }
            }
        }
    }
    // 2. tokens_range invariants on all adversarial inputs.
    for s in &samples {
        let r = tocolo_light::tokens_range(s);
        assert!(r.low <= r.median && r.median <= r.high && r.high <= s.len() as u64);
    }
    // 3. Stream, ByteStream, and Fragment exact agreement on combining/ZWJ/max-scalar/CRLF.
    let exotic = "e\u{0301}\u{0302}👨‍👩‍👧‍👦\r\n\r\n\u{10FFFF}🇺🇸🇯🇵\u{200D}中文🚀";
    let est = Estimator::new("gpt-4o").unwrap().with_mode(Mode::Full);
    let expected = est.tokens(exotic);
    let mut bs = est.byte_stream();
    for &b in exotic.as_bytes() {
        bs.push_bytes(&[b]).unwrap();
    }
    assert_eq!(bs.finish().unwrap(), expected);
    let mid = exotic.floor_char_boundary(exotic.len() / 2);
    let mut st = est.stream();
    st.push(&exotic[..mid]).unwrap();
    assert_eq!(st.push(&exotic[mid..]).unwrap(), expected);
    assert_eq!(
        est.prepare(&exotic[..mid])
            .join(est.prepare(&exotic[mid..]))
            .unwrap()
            .tokens(),
        expected
    );
    // 4. request_tokens with chat + tools + media (including missing media_profile & overflow).
    let msgs = [Message::new("user", "Describe these images.")];
    let tools = [Tool::new("tag", "Tag image", r#"{"type":"object"}"#)];
    let mp = MediaProfile::new("gpt-6.3-astra").unwrap();
    let img = Part::Image {
        width: 2048,
        height: 2048,
        detail: Detail::High,
    };
    let req_ok = est
        .request_tokens(msgs, tools, Some(mp), [img, img])
        .unwrap();
    assert_eq!(
        req_ok,
        est.chat_tokens(msgs) + est.tools_tokens(tools) + 6000
    );
    assert!(est.request_tokens(msgs, tools, None, [img]).is_err());
    let gem = MediaProfile::new("google/gemini-3-flash-preview").unwrap();
    assert!(
        est.request_tokens(
            msgs,
            tools,
            Some(gem),
            [Part::Audio {
                frames: u64::MAX,
                rate: 1
            }]
        )
        .is_err()
    );
}

#[test]
fn wave25_deepseek_bedrock_distill_routing_boundary_stepping_and_raw_validation() {
    use tocolo_light::{Family, Fragment, SplitBoundary, Stream};

    // 1. Bedrock DeepSeek & distill loose routing parity + negative guards.
    assert_eq!(
        Family::resolve_loose("us.deepseek.r1-v1:0").map(Family::name),
        Some("deepseek")
    );
    assert_eq!(
        Family::resolve_loose("deepseek.v3-v1:0").map(Family::name),
        Some("deepseek")
    );
    assert_eq!(
        Family::resolve_loose("deepseek-ai/r1").map(Family::name),
        Some("deepseek")
    );
    assert_eq!(
        Family::resolve_loose("deepseek-ai/deepseek-r1-distill-llama-70b").map(Family::name),
        Some("llama3")
    );
    assert_eq!(
        Family::resolve_loose("deepseek-ai/deepseek-r1-distill-qwen-14b").map(Family::name),
        Some("qwen3")
    );
    assert_eq!(
        Family::resolve_loose("us.deepseek.r1-distill-llama-70b-v1:0").map(Family::name),
        Some("llama3")
    );
    assert_eq!(
        Family::resolve_loose("deepseek-ai/r1-distill-llama-70b").map(Family::name),
        Some("llama3")
    );
    assert_eq!(
        Family::resolve_loose("us.deepseek.r1-distill-qwen-32b-v1:0").map(Family::name),
        Some("qwen3")
    );
    assert_eq!(
        Family::resolve_loose("deepseek-ai/r1-distill-qwen-14b").map(Family::name),
        Some("qwen3")
    );
    assert_eq!(Family::resolve_loose("r1"), None);
    assert_eq!(Family::resolve_loose("v3"), None);
    assert_eq!(Family::resolve_loose("anthropic/r1"), None);

    // 2. Repeated-whitespace / repeated-newline boundary stepping never exceeds budget
    // and honors consecutive boundaries across all SplitBoundary modes (including leading
    // single multi-byte non-ASCII whitespace scalars where starts_run == false).
    for fam in ["gpt-4o", "gemma3"] {
        let est = Estimator::new(fam).unwrap();
        let full = est.with_mode(Mode::Full);
        let samples = [
            "alpha   beta   gamma   delta",
            "line1\n\n\nline2\n\n\nline3\n\n\nline4",
            "para1\r\n\r\n\r\n\r\npara2\r\n\r\npara3",
            "中文\u{3000}\u{3000}日本語\u{3000}한국어",
            "\u{2006}hello world foo bar baz",
            "\u{3000}hello world foo bar baz",
            "\u{2001}hello world foo bar baz",
            "\u{00a0}hello world foo bar baz",
        ];
        for text in samples {
            for boundary in [
                SplitBoundary::Char,
                SplitBoundary::Word,
                SplitBoundary::Line,
                SplitBoundary::Paragraph,
            ] {
                for budget in 0..=20 {
                    let cut = est.prefix_within_tokens_at(text, budget, boundary);
                    assert!(text.is_char_boundary(cut));
                    assert!(
                        full.tokens(&text[..cut]) <= budget,
                        "budget violation fam={fam} boundary={boundary:?} budget={budget} cut={cut}"
                    );
                }
            }
        }
    }

    // 3. Stricter Stream::from_raw / Fragment::from_raw validation.
    let mut bad_frag = Fragment::new("gpt-4o", "ab").unwrap().to_raw();
    bad_frag[0] = 1; // non-zero interior for bytes == 2 < 4
    assert!(Fragment::from_raw(bad_frag).is_none());

    let mut bad_scalar_frag = Fragment::new("gpt-4o", "🚀🚀").unwrap().to_raw();
    bad_scalar_frag[32..40].copy_from_slice(&5u64.to_le_bytes()); // 5 not divisible by 4
    assert!(Fragment::from_raw(bad_scalar_frag).is_none());

    let mut st = Stream::new("gpt-4o").unwrap();
    st.push("🚀🚀").unwrap();
    let mut bad_scalar_stream = st.to_raw();
    bad_scalar_stream[16..24].copy_from_slice(&5u64.to_le_bytes());
    assert!(Stream::from_raw(bad_scalar_stream).is_none());
}

#[test]
fn wave29_embedded_nul_overlap_invariants_and_universal_range_parity() {
    use tocolo_light::{
        ByteStream, ChunkOptions, Fragment, SplitBoundary, Stream, tokens_range_batch_into,
        tokens_range_with_mode,
    };

    let long_nul = format!("{}\0y", "x".repeat(500));
    let nul_items: [&str; 6] = ["", "\0", "hello\0world", "\0\0\0", "a\0中文\0🚀", &long_nul];
    for fam in ["o200k", "universal", "claude-modern", "glm5"] {
        let est = Estimator::new(fam).unwrap();
        let full = est.with_mode(Mode::Full);
        let mut batch_out = [0u64; 6];
        assert_eq!(est.tokens_batch_into(&nul_items, &mut batch_out), 6);
        for (i, &s) in nul_items.iter().enumerate() {
            assert_eq!(
                batch_out[i],
                est.tokens(s),
                "batch mismatch fam={fam} i={i}"
            );
            let expected_full = full.tokens(s);
            let mut st = Stream::new(fam).unwrap();
            assert_eq!(st.push(s).unwrap(), expected_full);
            let mut bs = ByteStream::new(fam).unwrap();
            for &b in s.as_bytes() {
                bs.push_bytes(&[b]).unwrap();
            }
            assert_eq!(bs.finish().unwrap(), expected_full);
            assert_eq!(Fragment::new(fam, s).unwrap().tokens(), expected_full);
        }
    }
    for mode in [
        Mode::Tiny,
        Mode::Fast,
        Mode::Selective,
        Mode::Balanced,
        Mode::Full,
    ] {
        let mut rbatch = [tocolo_light::TokenRange {
            low: 0,
            median: 0,
            high: 0,
        }; 6];
        assert_eq!(tokens_range_batch_into(&nul_items, mode, &mut rbatch), 6);
        let u = Estimator::universal().with_mode(mode);
        for (i, &s) in nul_items.iter().enumerate() {
            let single = tokens_range_with_mode(s, mode);
            assert_eq!(rbatch[i], single);
            assert_eq!(single.median, u.tokens(s));
            assert!(single.low <= single.median && single.median <= single.high);
        }
    }

    let overlap_doc = "Alpha   beta   gamma   delta.\r\n\r\nLine one\n\n\nLine two with \u{3000}\u{3000} ideographic space.\r\n\r\nExotic: e\u{0301}\u{0302}👨‍👩‍👧‍👦 🚀😀🎉 中文日本語 한국어 end.";
    let long_win = format!("{}\r\n\r\n{}", "a".repeat(4096), "word ".repeat(60));
    for fam in ["o200k", "universal"] {
        let est = Estimator::new(fam).unwrap();
        let full = est.with_mode(Mode::Full);
        for doc in [overlap_doc, long_win.as_str()] {
            for boundary in [
                SplitBoundary::Char,
                SplitBoundary::Word,
                SplitBoundary::Line,
                SplitBoundary::Paragraph,
            ] {
                for (max_tok, ov) in [(10, 0), (10, 3), (10, 99), (1, 0), (1, 5)] {
                    let chunks: Vec<&str> = est
                        .chunks_with(
                            doc,
                            ChunkOptions::new(max_tok)
                                .with_overlap(ov)
                                .with_boundary(boundary),
                        )
                        .collect();
                    assert!(!chunks.is_empty());
                    assert!(doc.starts_with(chunks[0]));
                    assert!(doc.ends_with(*chunks.last().unwrap()));
                    if ov == 0 {
                        assert_eq!(chunks.concat(), doc);
                    }
                    for c in &chunks {
                        assert!(!c.is_empty());
                        if c.chars().count() > 1 {
                            assert!(
                                full.tokens(c) <= max_tok,
                                "chunk exceeded max_tok={max_tok} boundary={boundary:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn batches_borrow_each_input_once_across_all_passes() {
    use std::cell::Cell;
    struct Changing<'a> {
        first: &'a str,
        calls: Cell<usize>,
    }
    impl AsRef<str> for Changing<'_> {
        fn as_ref(&self) -> &str {
            let n = self.calls.get();
            self.calls.set(n + 1);
            if n == 0 { self.first } else { "" }
        }
    }
    let long = "hello 👩‍💻 world".repeat(64);
    let medium = "a".repeat(490);
    let source = [long.as_str(), &medium, "三", "", long.as_str()];
    let input: Vec<_> = source
        .iter()
        .cycle()
        .take(530)
        .map(|first| Changing {
            first,
            calls: Cell::new(0),
        })
        .collect();
    let n = input.len() - 1;
    let check_calls = || {
        for (i, t) in input.iter().enumerate() {
            assert_eq!(t.calls.replace(0), usize::from(i < n), "input {i}");
        }
    };
    for mode in MODES {
        let e = Estimator::for_model("gpt-4o").with_mode(mode);
        let mut ranges = vec![v3::tokens_range(""); n];
        assert_eq!(v3::tokens_range_batch_into(&input, mode, &mut ranges), n);
        check_calls();
        for (actual, t) in ranges.iter().zip(&input) {
            assert_eq!(*actual, v3::tokens_range_with_mode(t.first, mode));
        }
        let mut counts = vec![u64::MAX; n];
        assert_eq!(e.tokens_batch_into(&input, &mut counts), n);
        check_calls();
        for (actual, t) in counts.iter().zip(&input) {
            assert_eq!(*actual, e.tokens(t.first));
        }
    }
}

#[test]
fn snapshots_reject_contradictions_without_rejecting_split_scalars() {
    for idx in 0..=v3::UNIVERSAL_INDEX {
        let profile = Profile::from_index(idx).unwrap();
        for text in [
            "",
            "a",
            "\0",
            "ab",
            "00",
            "12",
            "22222",
            "09 ",
            "abc",
            "abcd",
            "é",
            "中",
            "🚀",
            "éé",
            "ééé",
            "中中中",
            "🚀🚀",
            "a🚀",
            "🚀a",
            "a🚀b",
            "🚀🦋",
            "é👩‍💻︎x",
        ] {
            for (split, _) in text.char_indices().chain([(text.len(), '\0')]) {
                let (left, right) = text.split_at(split);
                let f = Fragment::from_profile(profile, left)
                    .join(Fragment::from_profile(profile, right))
                    .unwrap();
                assert_eq!(Fragment::from_raw(f.to_raw()).unwrap().to_raw(), f.to_raw());
                let mut plain = Stream::from_profile(profile);
                plain.push(left).unwrap();
                let resumed =
                    Stream::resume_from_profile(profile, left, left.len() as u64).unwrap();
                for mut state in [plain, resumed] {
                    assert_eq!(
                        Stream::from_raw(state.to_raw()).unwrap().to_raw(),
                        state.to_raw()
                    );
                    state.push(right).unwrap();
                    assert_eq!(
                        Stream::from_raw(state.to_raw()).unwrap().to_raw(),
                        state.to_raw()
                    );
                }
            }
        }
    }
    let mut invalid = Vec::new();
    let mut seeded = Stream::resume_universal("a", 1).unwrap().to_raw();
    seeded[24..32].fill(0);
    invalid.push(("seed flag without prefix", seeded));
    let mut fractional = Stream::resume_universal("ab", 1).unwrap().to_raw();
    fractional[0] = 65;
    invalid.push(("fractional prefix count", fractional));
    for (name, text, position, byte) in [
        ("padding", "a", 37, 0),
        ("UTF-8", "ab", 39, 0xff),
        ("repeated ASCII", "aaaa", 38, b'x'),
        ("digits", "1234", 39, b'!'),
        ("scalar", "🚀🚀", 39, 0x81),
        ("partial code point", "ab🚀", 39, 0xc3),
    ] {
        let mut state = Stream::universal();
        state.push(text).unwrap();
        let mut raw = state.to_raw();
        raw[position] = byte;
        invalid.push((name, raw));
    }
    let accepted = invalid
        .iter()
        .filter(|(_, raw)| Stream::from_raw(*raw).is_some())
        .map(|(name, _)| *name)
        .collect::<Vec<_>>();
    assert!(
        accepted.is_empty(),
        "accepted invalid stream(s) {accepted:?}"
    );
    for (name, text, position, byte) in [
        ("padding", "a", 47, b'!'),
        ("suffix padding", "ab", 51, 9),
        ("overlap", "abcde", 49, b'!'),
        ("UTF-8", "a🚀b", 51, 0xff),
        ("repeated ASCII", "aaaaaaa", 47, b'x'),
        ("digits", "1234567", 51, b'!'),
        ("scalar", "🚀🚀", 51, 0x81),
        ("invalid head", "anything", 46, 0x80),
        ("partial code point", "hello there", 51, 0xc3),
    ] {
        let mut raw = Fragment::universal(text).to_raw();
        raw[position] = byte;
        assert!(
            Fragment::from_raw(raw).is_none(),
            "accepted {name} in {text:?}"
        );
    }
}
