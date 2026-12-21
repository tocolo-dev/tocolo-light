//! Behavioral tests and an independent, byte-at-a-time scoring oracle.
#![cfg(feature = "v2")]
use tocolo_light::{
    Family,
    v2::{self, Estimator, Mode},
};

const MODES: [Mode; 4] = [Mode::Tiny, Mode::Fast, Mode::Balanced, Mode::Full];

// Straight summation over a padded copy. This intentionally shares neither
// the optimized slice handling nor its implementation of the two end costs.
fn decode_v2(raw: &[u8]) -> Vec<u8> {
    const PROFILES: usize = Family::NAMES.len();
    const PAIRS: usize = 1 << 16;
    const BUCKETS: usize = 1 << 17;
    let u32_le = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    assert_eq!(&raw[..4], b"TLV2");
    assert_eq!(u32_le(&raw[4..8]), 1);
    let mut pos = 8;
    let op = &raw[pos..pos + PROFILES];
    pos += PROFILES;
    let pp = &raw[pos..pos + PROFILES];
    pos += PROFILES;
    let oc = &raw[pos..pos + PROFILES];
    pos += PROFILES;
    let pc = &raw[pos..pos + PROFILES];
    pos += PROFILES;
    let lo_bytes = &raw[pos..pos + PROFILES * PAIRS];
    pos += PROFILES * PAIRS;
    let hi_bytes = &raw[pos..pos + PROFILES * PAIRS];
    pos += PROFILES * PAIRS;
    let ctx_bytes = &raw[pos..pos + PROFILES * BUCKETS];
    pos += PROFILES * BUCKETS;
    assert_eq!(pos, raw.len());

    let mut pairs = vec![vec![0i16; PAIRS]; PROFILES];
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
                pairs[fam][i] = prev[i].wrapping_add(i16::from_le_bytes([lo[i], hi[i]]));
            }
        }
    }
    let mut ctx = vec![vec![0u8; BUCKETS]; PROFILES];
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
    let mut out = Vec::with_capacity(PROFILES * (PAIRS * 2 + BUCKETS));
    for row in &pairs {
        for &v in row {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    for row in &ctx {
        out.extend_from_slice(row);
    }
    out
}

fn direct(text: &str, family: Family, mode: Mode) -> u64 {
    static FAST_DEC: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    static CTX_DEC: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    if text.is_empty() {
        return 0;
    }
    let index = family.index() as usize;
    let fast = matches!(mode, Mode::Fast | Mode::Tiny);
    let bytes: &[u8] = if fast {
        FAST_DEC.get_or_init(|| decode_v2(include_bytes!("../src/v2/fast.bin")))
    } else {
        CTX_DEC.get_or_init(|| decode_v2(include_bytes!("../src/v2/context.bin")))
    };
    let size = 131072;
    let mut padded = vec![255; 3];
    padded.extend_from_slice(text.as_bytes());
    padded.extend_from_slice(&[255; 3]);
    let n = text.len();
    let step = if fast { 2 } else { 1 };
    let budget = mode.payload(n);
    let mut mask = vec![budget == n; n];
    if budget < n {
        let width = if mode == Mode::Tiny { 32 } else { 64 };
        let count = budget / width;
        for k in 0..count {
            let p = ((k + 1) as u64 * 2654435769) as u32;
            let q = (u64::from(p ^ (p >> 16)) * 2146121005) as u32;
            let phase = ((u64::from(q ^ (q >> 15)) * 2221713035) as u32 >> 16) as usize;
            let shift = (((n - budget) / step) as u64 * (k * 65536 + phase) as u64)
                / (65536 * count) as u64;
            let start = k * width + shift as usize * step;
            mask[start + if k == 0 { 3 } else { 0 }..start + width].fill(true);
        }
    }
    let mut edges = 0i128;
    let mut sum = 0i128;
    let mut available = 0;
    let mut taken = 0;
    for (j, slice) in padded.windows(4).enumerate() {
        let keep = !fast || j % 2 == 1;
        let mut cost = 0i128;
        if j <= n && (keep || j == 0 || j == n) {
            let key = usize::from(slice[2]) + 256 * usize::from(slice[3]);
            let address = index * size + key * 2;
            cost += i128::from(i16::from_le_bytes([bytes[address], bytes[address + 1]]));
        }
        if keep {
            let word = u32::from_le_bytes(slice.try_into().unwrap());
            let hash = (u64::from(word) * 2654435769) as u32;
            let address = (index + Family::NAMES.len()) * size + ((hash >> 15) as usize);
            cost += i128::from(bytes[address] as i8) * 128;
        }
        if j < 3 || j >= n {
            edges += cost;
        } else if keep {
            available += 1;
            if mask[j] {
                taken += 1;
                sum += cost;
            }
        }
    }
    let total = edges + sum * available / taken.max(1);
    ((total + 2048) / 4096).clamp(1, n as i128) as u64
}

#[test]
fn unrolled_scores_agree_with_direct_padded_sums() {
    for name in Family::NAMES {
        let c = Estimator::new(name).unwrap();
        let mut text = String::new();
        for i in 0..100 {
            // Keep the pure-run shortcuts out of this arithmetic check.
            text.push_str(["a", "Z", "0", "我", "é", "💪", "!", "\0", "\r\n", " "][i % 10]);
            for mode in [Mode::Full, Mode::Fast] {
                assert_eq!(
                    c.with_mode(mode).tokens(&text),
                    direct(&text, c.family(), mode),
                    "{name} {mode:?} {text:?}"
                );
            }
        }
        for value in [
            "éa",
            "हb",
            "😀🙂",
            "e\u{301}",
            "𠀀a",
            "αβ",
            "\0a\0",
            "カタカナ",
        ] {
            for mode in MODES {
                assert_eq!(
                    c.with_mode(mode).tokens(value),
                    direct(value, c.family(), mode)
                );
            }
        }
    }
}

#[test]
fn profiles_metadata_and_runs() {
    fn share<T: Send + Sync + Copy>() {}
    share::<Estimator>();
    assert!(Estimator::new("gpt-4o-typo").is_err());
    assert_eq!(Estimator::new("GPT-4O"), Ok(Estimator::default()));
    assert_eq!(Estimator::default().mode(), Mode::Balanced);
    assert_eq!(v2::estimate("hello world").tokens, 2);
    for name in Family::NAMES {
        for mode in MODES {
            let c = Estimator::new(name).unwrap().with_mode(mode);
            for input in ["", "x", "hello, world!", "𠀀", "\u{10ffff}"] {
                let r = c.estimate(input);
                assert_eq!(r.tokens, c.tokens(input));
                assert_eq!(r.mode, mode);
                assert_eq!(r.method, "tocolo-light-v2");
                assert_eq!(r.quality, "estimate");
                assert_eq!(r.family.name(), *name);
                assert_eq!(r.total_bytes, input.len());
                assert_eq!(r.sampled_bytes, r.total_bytes);
                assert!(!r.sampled());
                assert_eq!(r.tokens == 0, input.is_empty());
            }
        }
    }
    for mode in MODES {
        let g = Estimator::default().with_mode(mode);
        let q = Estimator::new("qwen3").unwrap().with_mode(mode);
        for n in [1, 2, 7, 128, 129, 2047, 2048, 2049, 32768, 131072] {
            let digits = "192753".repeat(n / 6 + 1);
            assert_eq!(g.tokens(&digits[..n]), n.div_ceil(3) as u64);
            assert_eq!(q.tokens(&digits[..n]), n as u64);
            assert_eq!(g.tokens(&" ".repeat(n)), n.div_ceil(128) as u64);
        }
        // GLM-4 and GLM-5 score mixed digit sequences locally rather than
        // mapping them onto the all-zeros repeat rate, while still using
        // each digit's own per-byte rate for uniform digit runs.
        for name in ["glm4", "glm5"] {
            let c = Estimator::new(name).unwrap().with_mode(mode);
            assert!(matches!(c.family().index(), 16 | 22));
            for n in [6, 30, 100, 2049, 4097] {
                let mixed = "1234567890".repeat(n / 10 + 1);
                let slice = &mixed[..n];
                assert_eq!(
                    c.tokens(slice),
                    direct(slice, c.family(), mode),
                    "{name} {mode:?} {n}"
                );
            }
            assert_eq!(c.tokens(&"0".repeat(100)), 34);
            assert_eq!(c.tokens(&"7".repeat(100)), 67);
            assert!(c.tokens(&"1234567890".repeat(10)) > 50);
        }
    }
}

#[test]
fn sampling_edges_are_safe_and_deterministic() {
    for n in [
        0, 1, 2, 3, 4, 15, 16, 17, 18, 19, 20, 255, 511, 512, 513, 514, 2047, 2048, 2049, 2050,
        4095, 4096, 4097, 8191, 8192, 16383, 16384, 16385, 65535, 65536, 65537, 32767, 32768,
        32769, 131071, 131072, 131073, 1048576,
    ] {
        let phrase = "测🚀αe\u{301}?!\0";
        let mut s = phrase.repeat(n / phrase.len() + 1);
        s.truncate(s.floor_char_boundary(n));
        while s.len() < n {
            s.push('!');
        }
        for mode in MODES {
            let c = Estimator::default().with_mode(mode);
            let r = c.estimate(&s);
            assert_eq!(r, c.estimate(&s.clone()));
            assert_eq!(r.total_bytes, n);
            assert_eq!(r.sampled_bytes, mode.payload(n));
            let cap = match mode {
                Mode::Full => usize::MAX,
                Mode::Tiny => 512,
                Mode::Fast => 2048,
                Mode::Balanced => 4096,
            };
            assert_eq!(r.sampled(), n > cap);
            assert!((usize::min(1, n) as u64..=n as u64).contains(&r.tokens));
            assert_eq!(r.tokens, direct(&s, c.family(), mode), "{mode:?} {n}");
        }
    }
}

#[test]
fn runs_require_one_scalar_at_every_observed_position() {
    // Columns come from distinct encodings, exercised at full and sampled lengths.
    for model in ["gpt-4o", "gpt-4", "qwen3"] {
        let c = Estimator::new(model).unwrap();
        for ch in [
            "é",
            "や",
            "中",
            "분",
            "🔥",
            "😀",
            "\u{80}",
            "\u{d7ff}",
            "\u{e000}",
            "\u{ffff}",
            "\u{1f000}",
            "\u{1fbff}",
        ] {
            let probe = c.tokens(&ch.repeat(48));
            for n in [1usize, 5, 192, 1024, 8193, 55000] {
                let s = ch.repeat(n);
                let expected = (probe * n as u64).div_ceil(48).clamp(1, s.len() as u64);
                for mode in MODES {
                    assert_eq!(
                        c.with_mode(mode).tokens(&s),
                        expected,
                        "{ch:?} {mode:?} {n}"
                    );
                }
            }
        }
        for mode in MODES {
            for s in ["😀😀!😀", "中中。中", "ééàé", "𠀀𠀀𠀀", "\u{1fc00}"] {
                assert_eq!(c.with_mode(mode).tokens(s), direct(s, c.family(), mode));
            }
            let mixed = format!("日日{}日", "月".repeat(12000));
            assert_eq!(
                c.with_mode(mode).tokens(&mixed),
                direct(&mixed, c.family(), mode)
            );
        }
    }
    assert_eq!(v2::estimate("🔥").tokens, 1);
    assert_eq!(v2::estimate(&"🔥".repeat(10000)).tokens, 10000);
}

#[test]
fn check_structured_examples_against_o200k() {
    // Synthetic regression examples. The reference counts are from
    // tiktoken 0.14.0 encode_ordinary. Preserve or improve the observed
    // absolute misses in tokens, including the two harder JSON examples.
    let examples = [
        (
            r#"{"role":"assistant","tool_calls":[{"type":"function","function":{"name":"resolve_weather","arguments":"{\"city\":\"Bern\",\"units\":\"metric\"}"}}]}"#,
            34,
            5,
            6,
        ),
        (
            r#"[{"offset":135,"tags":["rust","text"],"ids":[102,343,190]},{"offset":574,"tags":["bytes","pairs"],"ids":[199,800,100]}]"#,
            42,
            7,
            7,
        ),
        (
            "57,103.4830,-88.4023,204.9962,428.2387\n\
             58,102.6903,-87.4000,202.6842,429.0000\n\
             59,101.1961,-86.2676,198.1271,432.2671\n",
            66,
            1,
            1,
        ),
        (
            "event=report host=io-22 bytes=2291 duration=0.0021s trace=d15257f968e3",
            27,
            1,
            5,
        ),
    ];
    for (text, truth, dense, sparse) in examples {
        for mode in MODES {
            let count = Estimator::default().with_mode(mode).tokens(text);
            let limit = match mode {
                Mode::Balanced | Mode::Full => dense,
                Mode::Tiny | Mode::Fast => sparse,
            };
            assert!(
                count.abs_diff(truth) <= limit,
                "{mode:?}: {count} vs {truth}"
            );
        }
    }
}

#[test]
fn v2_beats_the_character_rule_on_each_exact_regression_profile() {
    let mut lines = include_str!("accuracy.tsv").lines();
    let header = lines.next().unwrap().split('\t').collect::<Vec<_>>();
    let rows = lines
        .map(|line| line.split('\t').collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let families = &header[..header.len() - 1];
    assert_eq!((families.len(), rows.len()), (19, 80));
    for (col, name) in families.iter().enumerate() {
        let c = Estimator::new(name).unwrap();
        let mut error = [0u64; 4];
        let mut rule = 0;
        for row in &rows {
            let text = row[families.len()];
            let truth = row[col].parse::<u64>().unwrap();
            rule += truth.abs_diff(text.chars().count().div_ceil(4) as u64);
            for (mode, score) in MODES.into_iter().zip(&mut error) {
                *score += truth.abs_diff(c.with_mode(mode).tokens(text));
            }
        }
        assert!(
            error.into_iter().all(|e| e < rule),
            "{name} {error:?} {rule}"
        );
    }
}
