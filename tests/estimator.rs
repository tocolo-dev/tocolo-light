use tocolo_light::{
    Family,
    v1::{Estimator, METHOD, Mode, estimate},
};

#[cfg(any(feature = "v3", feature = "universal-only"))]
#[test]
fn legacy_families_use_a_restorable_scoring_profile() {
    use tocolo_light::{ByteStream, Estimator, Fragment, Mode, Profile, Stream};

    for name in Family::NAMES {
        let family = Family::resolve(name).unwrap();
        let profile = Profile::Family(family);
        let expected = if cfg!(feature = "v3") {
            Estimator::new(name).unwrap()
        } else {
            assert!(Estimator::new(name).is_err());
            assert!(Profile::from_index(family.index()).is_none());
            Estimator::universal()
        };
        let est = Estimator::from_family(family);
        assert_eq!(est, expected);
        assert_eq!(Estimator::from_profile(profile), expected);
        assert_eq!(est.chat_overhead(), expected.chat_overhead());
        assert_eq!(est.tool_overhead(), expected.tool_overhead());

        for text in ["", "12345678901234567890", "日🦀", "a\0b"] {
            let full = expected.with_mode(Mode::Full).estimate(text);
            let mut stream = Stream::from_family(family);
            stream.push(text).unwrap();
            assert_eq!(Stream::from_raw(stream.to_raw()).unwrap().estimate(), full);
            let mut bytes = ByteStream::from_profile(profile);
            bytes.push_bytes(text.as_bytes()).unwrap();
            assert_eq!(bytes.estimate(), full);
            let resumed = Stream::resume_from_profile(profile, text, full.tokens).unwrap();
            assert_eq!(resumed.profile(), expected.profile());
            assert!(Stream::from_raw(resumed.to_raw()).is_some());
            let frag = Fragment::from_family(family, text);
            assert_eq!(Fragment::from_raw(frag.to_raw()).unwrap().estimate(), full);
            assert_eq!(frag.join(expected.prepare("")).unwrap().estimate(), full);
        }
    }
}

#[test]
fn registry_is_explicit() {
    for (name, expected) in [
        ("GPT-4o", "o200k"),
        ("openai/gpt-5.4", "o200k"),
        ("text-embedding-3-small", "cl100k"),
        ("gpt-4", "cl100k"),
        ("anthropic/claude-sonnet-4-6", "claude-legacy"),
        ("claude-opus-4-7", "claude-modern"),
        ("gemini-2.5-flash", "gemma3"),
        ("google/gemini-3.1-pro-preview", "gemma4"),
        ("Qwen/Qwen3-8B", "qwen3"),
        ("Qwen/Qwen3.5-9B", "qwen3.5"),
        ("meta-llama/Llama-3.1-8B-Instruct", "llama3"),
        ("deepseek-ai/DeepSeek-V4-Pro", "deepseek"),
        ("deepseek-ai/DeepSeek-R1-Distill-Qwen-32B", "qwen3"),
        (
            "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
            "mistral-small-3.1",
        ),
        ("mistralai/Mistral-Small-4-119B-2603", "mistral"),
        ("mistral-large-latest", "mistral-large"),
    ] {
        assert_eq!(Estimator::new(name).unwrap().family().name(), expected);
    }
    for bad in [
        "",
        "-",
        "gpt-4o ",
        "gpt-4o-2999-01-01",
        "anthropic/gpt-4o",
        "foo/gpt-4o",
        "gpt-4o\0",
        "qwen🚲",
    ] {
        assert!(Estimator::new(bad).is_err(), "{bad:?}");
    }
    assert!(Family::from_index(255).is_none());
}

#[test]
fn fixed_contract() {
    fn thread_safe<T: Send + Sync>() {}
    thread_safe::<Estimator>();
    assert_eq!(estimate("hello world").tokens, 2);
    assert_eq!(estimate("Hello, world!").tokens, 4);
    for name in Family::NAMES {
        let c = Estimator::new(name).unwrap();
        for mode in [Mode::Full, Mode::Balanced, Mode::Fast, Mode::Tiny] {
            let empty = c.with_mode(mode).estimate("");
            assert_eq!(empty.tokens, 0);
            assert_eq!(empty.quality, "estimate");
            assert_eq!(empty.method, METHOD);
            assert_eq!(empty.sampled_bytes, 0);
            assert!(!empty.sampled());
            assert_eq!(c.with_mode(mode).tokens("x"), 1);
        }
    }
}

#[test]
fn runs_and_family_digit_policies() {
    for mode in [Mode::Balanced, Mode::Fast, Mode::Full, Mode::Tiny] {
        let gpt = Estimator::default().with_mode(mode);
        let qwen = Estimator::new("qwen3").unwrap().with_mode(mode);
        for n in [
            1, 2, 3, 4, 8, 16, 255, 256, 257, 1023, 1024, 1025, 4097, 1_048_576,
        ] {
            let digits: &str = &"1234567890".repeat(n / 10 + 1)[..n];
            assert_eq!(gpt.tokens(digits), n.div_ceil(3) as u64);
            assert_eq!(qwen.tokens(digits), n as u64);
            assert_eq!(gpt.tokens(&" ".repeat(n)), n.div_ceil(128) as u64);
        }
    }
}

#[test]
fn every_script_and_utf8_boundary_is_safe() {
    let phrases = [
        "a",
        "中",
        "🌤",
        "💡a어",
        "öφ🎵🦀a你",
        "e\u{301}👨‍👦🇺🇸",
        "\0\r\n\t",
        "123\n",
        "A ._0 = 'x';",
        "\u{10ffff}𠀋",
    ];
    for (i, name) in Family::NAMES.iter().enumerate() {
        let c = Estimator::new(name).unwrap();
        for n in [
            1, 2, 15, 31, 32, 33, 252, 253, 254, 255, 256, 257, 258, 259, 260, 1021, 1022, 1023,
            1024, 1025, 1026, 1027, 1030, 3072,
        ] {
            for (j, phrase) in phrases.iter().enumerate() {
                let mut text = String::from(phrases[(i + j) % phrases.len()]);
                while text.len() < n {
                    text.push_str(phrase);
                }
                text.truncate(text.floor_char_boundary(n));
                while text.len() < n {
                    text.push('b');
                }
                let full = c.with_mode(Mode::Full).tokens(&text);
                for mode in [Mode::Balanced, Mode::Fast, Mode::Full, Mode::Tiny] {
                    let r = c.with_mode(mode).estimate(&text);
                    assert!((1..=n as u64).contains(&r.tokens));
                    assert_eq!(r.total_bytes, n);
                    assert_eq!(r.quality, "estimate");
                    let budget = mode.budget().unwrap_or(n);
                    assert_eq!(r.sampled(), n > budget);
                    assert!(r.sampled_bytes <= budget.min(n));
                    if n <= budget {
                        assert_eq!(r.tokens, full);
                    } else {
                        assert!(r.sampled_bytes > budget * 3 / 4);
                    }
                }
            }
        }
    }
}

#[test]
fn deterministic_over_diverse_unicode() {
    let mut state = 7141u32;
    let mut buf = String::new();
    for _ in 0..1800 {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        buf.push(char::from_u32(state % 0x110000).unwrap_or('�'));
        if state.is_multiple_of(4) {
            buf.push_str("foo_42 ");
        }
        let mode = if state.is_multiple_of(2) {
            Mode::Fast
        } else {
            Mode::Balanced
        };
        let c = Estimator::default().with_mode(mode);
        assert_eq!(c.estimate(&buf), c.estimate(&buf.clone()));
    }
}

#[test]
fn sample_looks_beyond_the_prefix() {
    let text = "word ".repeat(10_000);
    let mixed = format!("{text}{}", "1234567890".repeat(5000));
    for mode in [Mode::Tiny, Mode::Fast, Mode::Balanced] {
        let c = Estimator::new("qwen3").unwrap().with_mode(mode);
        assert!(c.tokens(&mixed) > 2 * c.tokens(&text.repeat(2)));
        assert_eq!(c.estimate(&mixed).sampled_bytes, mode.budget().unwrap());
    }
}
