use serde_json::Value;
use tocolo::{Backend, Quality, artifact, model, model_info};

// Windows are checkpoint-specific, even when two repositories publish identical bytes.
const GENERATION: &[(&str, u64)] = &[
    ("K-intelligence/Midm-2.0-Base-Instruct", 32_768),
    ("K-intelligence/Midm-2.0-Mini-Instruct", 32_768),
    ("LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct", 32_768),
    ("LGAI-EXAONE/EXAONE-3.5-32B-Instruct", 32_768),
    ("LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct", 32_768),
    ("LGAI-EXAONE/EXAONE-4.0-1.2B", 65_536),
    ("LGAI-EXAONE/EXAONE-4.0-32B", 131_072),
    ("LGAI-EXAONE/EXAONE-4.0.1-32B", 131_072),
    ("LGAI-EXAONE/EXAONE-4.5-33B", 262_144),
    ("LGAI-EXAONE/K-EXAONE-2.0-750B-A37B", 262_144),
    ("LGAI-EXAONE/K-EXAONE-236B-A23B", 262_144),
    ("Motif-Technologies/Motif-2-12.7B-Instruct", 32_768),
    ("Motif-Technologies/Motif-3", 262_144),
    ("kakaocorp/kanana-2-1.3b-instruct", 32_768),
    ("kakaocorp/kanana-2-30b-a3b-instruct-2601", 32_768),
    ("kakaocorp/kanana-2-30b-a3b-thinking-2601", 32_768),
    ("kakaocorp/kanana-2-3b-instruct", 32_768),
    ("kakaocorp/kanana-2-o-1.3b", 32_768),
    ("naver-hyperclovax/HyperCLOVAX-SEED-Omni-8B", 8_192),
    (
        "naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B",
        8_192,
    ),
    ("naver-hyperclovax/HyperCLOVAX-SEED-Think-14B", 131_072),
    ("naver-hyperclovax/HyperCLOVAX-SEED-Think-32B", 131_072),
    ("skt/A.X-4.0", 131_072),
    ("skt/A.X-4.0-Light", 16_384),
    ("skt/A.X-K1", 131_072),
    ("skt/A.X-K2", 262_144),
    ("trillionlabs/TxGravity-30B-A5B-Open", 8_192),
    ("upstage/Solar-Open-100B", 131_072),
    ("upstage/Solar-Open2-250B", 1_048_576),
];
// Use unscaled windows from the default serving examples. Both offer YaRN separately.
const REASONING: &[(&str, u64)] = &[
    ("Motif-Technologies/Motif-2-12.7B-Reasoning", 65_536),
    ("trillionlabs/Tri-21B-Think", 32_768),
];
// (maximum raw tokens, maximum framed tokens) for one sequence.
const EMBEDDINGS: &[(&str, Option<(u64, u64)>)] = &[
    ("NGA-KR/ko-embed-midm", Some((512, 512))),
    ("dragonkue/BGE-m3-ko", Some((8_190, 8_192))),
    ("dragonkue/multilingual-e5-small-ko-v2", Some((510, 512))),
    (
        "dragonkue/snowflake-arctic-embed-l-v2.0-ko",
        Some((8_190, 8_192)),
    ),
    ("jhgan/ko-sbert-nli", Some((126, 128))),
    ("jhgan/ko-sbert-sts", Some((126, 128))),
    ("jhgan/ko-sroberta-multitask", Some((126, 128))),
    ("kakaocorp/kanana-2-1.3b-embedding", Some((4_095, 4_096))),
    ("kakaocorp/kanana-2-3b-embedding", Some((4_095, 4_096))),
    ("nlpai-lab/KURE-Sparse-base", Some((8_190, 8_192))),
    ("nlpai-lab/KURE-Sparse-nano", Some((8_190, 8_192))),
    ("nlpai-lab/KURE-v1", Some((8_190, 8_192))),
    ("nlpai-lab/KURE-v2", None),
    ("nlpai-lab/KURE-v3", Some((8_192, 8_192))),
    ("nlpai-lab/KoE5", Some((510, 512))),
];

fn study() -> Value {
    serde_json::from_str(include_str!("../docs/evidence/korean-tokenizers.json")).unwrap()
}

fn checkpoints(study: &Value) -> impl Iterator<Item = &Value> {
    ["checkpoints", "additional_checkpoints"]
        .into_iter()
        .flat_map(|key| study[key].as_array().unwrap())
}

#[test]
fn catalog_pins_match_the_independent_korean_study() {
    let study = study();
    let mut seen = std::collections::BTreeSet::new();
    for evidence in checkpoints(&study) {
        let id = evidence["model"].as_str().unwrap();
        assert!(seen.insert(id), "duplicate study ID {id}");
        let origin = evidence["artifact"].as_str().unwrap_or(id);
        let row = model(id).unwrap();
        assert_eq!(row.id, id);
        assert_eq!(row.provider, origin.split_once('/').unwrap().0);
        assert_eq!(model(&id.to_ascii_lowercase()), Some(row));
        assert_eq!(model(&format!("openrouter/{id}")), Some(row));
        let (_, fallback) = model_info(&format!("{id}-2099-01-01")).unwrap();
        assert_eq!(fallback.raw_text.quality_with_cache, Quality::Estimate);
        assert_eq!(row.backend, Backend::Artifact);
        assert_eq!(row.artifact.as_deref(), Some(origin));
        let pin = artifact(origin).unwrap();
        assert_eq!(evidence["revision"], pin.revision, "{id}");
        assert_eq!(evidence["sha256"], pin.sha256, "{id}");
        assert_eq!(evidence["size"], pin.bytes, "{id}");
    }
    let suite: Value = serde_json::from_str(include_str!("fixtures/korean_text.json")).unwrap();
    let providers = suite["providers"].as_array().unwrap();
    let reviewed = tocolo::models()
        .iter()
        .filter(|r| r.backend == Backend::Artifact && providers.iter().any(|v| v == &r.provider))
        .map(|r| r.id.as_str())
        .collect();
    assert_eq!(seen, reviewed);
}

#[test]
fn midm_pro_keeps_the_observed_family_fit_separate_from_kt_checkpoints() {
    let id = "kt/midm-k-3.0-pro";
    let kt = model(id).unwrap();
    assert_eq!(kt.backend, Backend::Inferred);
    assert_eq!(kt.limits.unwrap().context_window, Some(261_795));
    assert!(!kt.single_user);
    let previous = model("K-intelligence/Midm-2.0-Base-Instruct").unwrap();
    assert_eq!(previous.backend, Backend::Artifact);
    assert_ne!(kt.artifact, previous.artifact);
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the full artifact cache"]
fn midm_estimate_stays_an_estimate_with_the_candidate_artifact_installed() {
    use tocolo::{CounterPool, Error};
    let id = "kt/midm-k-3.0-pro";
    let pool = CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    let counter = pool.open(id, false).unwrap();
    let count = counter.text("한국어 입력").unwrap();
    assert_eq!((count.tokens, count.quality), (4, Quality::Estimate));
    assert!(count.method.starts_with("partial:tokenizer.json:"));
    assert!(matches!(
        pool.open(id, true),
        Err(Error::ExactUnavailable(_))
    ));
}

#[test]
fn generation_windows_include_reserved_output() {
    assert_eq!(
        artifact("skt/A.X-K1").unwrap().sha256,
        artifact("skt/A.X-K2").unwrap().sha256
    );
    for (task, entries) in [("generation", GENERATION), ("reasoning", REASONING)] {
        for &(id, window) in entries {
            let row = model(id).unwrap();
            assert_eq!(row.task, task);
            assert!(row.single_user, "{id} should support a default user prompt");
            let limits = row.limits.unwrap();
            assert_eq!(
                limits.check(window - 1, 1).unwrap().fits,
                Some(true),
                "{id}"
            );
            let over = limits.check(window, 1).unwrap();
            assert_eq!(over.context_overflow, Some(1), "{id}");
            assert_eq!(over.fits, Some(false), "{id}");
        }
    }
}

#[test]
fn embedding_budgets_reserve_only_verified_special_positions() {
    for &(id, input) in EMBEDDINGS {
        let row = model(id).unwrap();
        assert_eq!(row.task, "embedding");
        let Some((max, window)) = input else {
            // KURE-v2 has different query expansion and document paths.
            assert_eq!(row.limits, None, "{id}");
            continue;
        };
        let limits = row.limits.unwrap();
        assert_eq!(limits.context_window, Some(window));
        assert_eq!(limits.max_input_tokens, Some(max));
        assert_eq!(
            artifact(id)
                .unwrap()
                .embedding_special_tokens
                .map_or(0, u64::from),
            window - max,
            "{id}"
        );
        assert_eq!(limits.check(max, 0).unwrap().fits, Some(true), "{id}");
        assert_eq!(limits.check(max + 1, 0).unwrap().input_overflow, 1, "{id}");
    }
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the full artifact cache"]
fn motif3_preserves_control_boundaries_and_korean_normalization() {
    use tocolo::CounterPool;
    let pool = CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    let c = pool.open("Motif-Technologies/Motif-3", true).unwrap();
    assert_eq!(c.model().limits.unwrap().context_window, Some(262_144));
    assert_eq!(c.text_quality(), Quality::Exact);
    // Separate from the original study. Tokenizers 0.22.2 and 0.23.2–3 agree.
    let study = study();
    let nfc = study["cases"][1].as_str().unwrap();
    let nfd = study["cases"][16].as_str().unwrap();
    assert_eq!(
        c.text_batch(&[nfc, nfd, "\x01", "!\x01!", "a\x01b", "ab", "\0"])
            .unwrap(),
        [6, 45, 0, 1, 2, 1, 1]
    );
    assert!(c.fits("\x01", 0).unwrap());
    assert_eq!(c.truncate("\x01", 0).unwrap(), "\x01");
    assert!(c.token_spans("!\x01!").is_err());
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the full artifact cache"]
fn strict_catalog_counts_match_all_korean_vectors_and_normalization_boundaries() {
    use sha2::{Digest, Sha256};
    use std::fmt::Write;
    use tocolo::CounterPool;

    let cache = std::env::var_os("TOCOLO_TEST_CACHE").unwrap();
    let pool = CounterPool::new(cache);
    let study = study();
    let texts: Vec<_> = study["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap())
        .collect();
    assert_eq!(texts.len(), 128);
    for evidence in checkpoints(&study) {
        let id = evidence["model"].as_str().unwrap();
        let c = pool.open(id, true).unwrap();
        assert_eq!(c.text_quality(), Quality::Exact);
        let counts = c.text_batch(&texts).unwrap();
        let digest = Sha256::digest(serde_json::to_vec(&counts).unwrap());
        let mut hex = String::with_capacity(64);
        for byte in digest {
            write!(hex, "{byte:02x}").unwrap();
        }
        assert_eq!(evidence["reference_counts_sha256"], hex, "{id}");
        // The same greeting in NFC and NFD can need different budgets.
        for i in [1, 16] {
            let n = counts[i];
            assert_eq!(c.text_tokens(texts[i]).unwrap(), n, "{id}");
            assert!(c.fits(texts[i], n).unwrap());
            assert!(!c.fits(texts[i], n - 1).unwrap());
            assert_eq!(c.truncate(texts[i], n).unwrap(), texts[i]);
        }
        pool.clear();
    }
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the full artifact cache"]
fn kanana_omni_expands_placeholders_at_their_text_boundaries() {
    use tocolo::{ContentPart, CounterPool, Detail, Error, Message, Request, Role};
    let pool = CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    let c = pool.open("kakaocorp/kanana-2-o-1.3b", true).unwrap();
    let image = ContentPart::ImageDimensions {
        width: 320,
        height: 320,
        detail: Detail::Auto,
    };
    let audio = ContentPart::AudioFrames {
        frames: 16_000,
        sample_rate: 16_000,
    };
    let text = |s: &str| ContentPart::Text { text: s.to_owned() };
    let request = |parts| {
        let mut user = Message::text(Role::User, "");
        user.content = parts;
        Request {
            messages: vec![user],
            ..Default::default()
        }
    };
    // Encoded after rendering the pinned template and replacing each pad token
    // by 100 vision or 13 audio tokens. Inner whitespace must survive trimming.
    for (s, expected) in [
        ("", 129),
        ("Hello", 130),
        ("  Hello  ", 132),
        ("좋아요", 130),
        ("🚀", 131),
        (" 한글 ", 131),
    ] {
        let r = request(vec![image.clone(), text(s), audio.clone()]);
        let count = c.count_request(&r).unwrap();
        assert_eq!(
            (count.total, count.quality),
            (expected, Quality::Estimate),
            "{s:?}"
        );
        assert_eq!((count.breakdown.images, count.breakdown.audio), (102, 15));
        let profile = c.profile_request(&r, None).unwrap();
        assert_eq!(profile.total, expected);
        assert_eq!(profile.breakdown, count.breakdown);
        assert_eq!(profile.context.fits, Some(true));
    }
    let mut split = vec![image.clone()];
    split.extend(vec![text("x"); 24]);
    split.push(audio);
    let profile = c.profile_request(&request(split), None).unwrap();
    assert_eq!(profile.sections[0].breakdown.text, profile.breakdown.text);
    assert_eq!(
        profile.sections[0].tokens + profile.breakdown.framing,
        profile.total
    );
    assert_eq!(profile.breakdown.framing, 12);
    for literal in [
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<|audio_start|>",
        "<|audio_end|>",
        "<|audio_pad|>",
    ] {
        assert!(c.text_tokens(literal).is_ok());
        assert!(matches!(c.user_message(literal), Err(Error::Invalid(_))));
        let mut parts = vec![text(&literal[..3]), text(&literal[3..])];
        assert!(matches!(
            c.count_request(&request(parts.clone())),
            Err(Error::Invalid(_))
        ));
        parts.push(image.clone());
        assert!(matches!(
            c.count_request(&request(parts)),
            Err(Error::Invalid(_))
        ));
    }
    for override_options in [false, true] {
        let mut input = serde_json::json!({"messages":[{"role":"user","content":"Hello"}]});
        if override_options {
            input["thinking_mode"] = Value::Null;
        }
        let count = c
            .chat_detailed(&serde_json::from_value(input).unwrap())
            .unwrap();
        assert_eq!(
            count.quality,
            if override_options {
                Quality::Estimate
            } else {
                Quality::Exact
            }
        );
        assert_eq!(
            count
                .warnings
                .iter()
                .any(|w| w == "chat_template_options_not_modeled"),
            override_options
        );
    }
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the full artifact cache"]
fn midm_retrieval_query_keeps_the_publishers_trailing_space() {
    let pool = tocolo::CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    let counter = pool.open("NGA-KR/ko-embed-midm", true).unwrap();
    let prompt = "Instruct: Given a question, retrieve passages that answer the question\nQuery: ";
    let query = "서울역에서 부산행 KTX는 몇 번 승강장에서 타나요?";
    // A token crosses the prompt boundary. Summing separate calls would give 32.
    assert_eq!(counter.text_tokens(prompt).unwrap(), 17);
    assert_eq!(counter.text_tokens(query).unwrap(), 15);
    assert_eq!(
        counter.text_tokens(&format!("{prompt}{query}")).unwrap(),
        30
    );
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the full artifact cache"]
fn korean_embedding_profiles_preserve_raw_limits_and_unknowns() {
    use tocolo::{CounterPool, Message, Request, Role};
    let pool = CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    for &(id, limit) in EMBEDDINGS {
        let c = pool.open(id, true).unwrap();
        let n = limit.map_or(8_192, |(raw, _)| raw);
        // KURE-v2 adds two markers but has no single known raw limit.
        let markers = limit.map_or(2, |(raw, framed)| framed - raw);
        // Each repetition is one raw token in these pinned tokenizers.
        for tokens in [n - 1, n, n + 1] {
            let request = Request {
                messages: vec![Message::text(Role::User, " 서울".repeat(tokens as usize))],
                ..Default::default()
            };
            let profile = c.profile_request(&request, None).unwrap();
            assert_eq!(profile.total, tokens + markers, "{id}");
            assert_eq!(profile.breakdown.text, tokens, "{id}");
            assert_eq!(profile.breakdown.framing, markers);
            assert_eq!(profile.quality, Quality::Estimate);
            assert_eq!(
                profile.context.fits,
                limit.map(|(max, _)| tokens <= max),
                "{id}"
            );
        }
        pool.clear();
    }
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the full artifact cache"]
fn korean_checkpoint_prompts_match_transformers() {
    use tocolo::{CounterPool, Message, Request, Role};

    let corpus = study();
    let texts = corpus["cases"].as_array().unwrap();
    let prompts: Value =
        serde_json::from_str(include_str!("../docs/evidence/korean-prompts.json")).unwrap();
    assert_eq!(prompts["cases_sha256"], corpus["cases_sha256"]);
    let pool = CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    let chat = prompts["single_user"].as_object().unwrap();
    assert_eq!(chat.len(), 3);
    for (id, rows) in chat {
        let c = pool.open(id, true).unwrap();
        let expected = rows.as_array().unwrap();
        assert_eq!(expected.len(), texts.len());
        for (s, n) in texts.iter().zip(expected) {
            let text = s.as_str().unwrap();
            let n = n.as_u64().unwrap();
            let count = c.user_message(text).unwrap();
            assert_eq!(count.quality, Quality::Exact);
            assert_eq!(count.tokens, n, "{id} {text:?}");
            let req = Request {
                messages: vec![Message::text(Role::User, text)],
                ..Default::default()
            };
            let request = c.count_request(&req).unwrap();
            assert_eq!(request.total, n, "{id} {text:?}");
            assert_eq!(request.quality, Quality::Exact);
        }
        pool.clear();
    }
    let c = pool.open("nlpai-lab/KURE-v3", true).unwrap();
    for prefix in ["query: ", "passage: "] {
        let rows = prompts["nlpai-lab/KURE-v3"][prefix].as_array().unwrap();
        assert_eq!(rows.len(), texts.len());
        for (s, n) in texts.iter().zip(rows) {
            let text = format!("{prefix}{}", s.as_str().unwrap());
            assert_eq!(
                c.text_tokens(&text).unwrap(),
                n.as_u64().unwrap(),
                "{text:?}"
            );
        }
    }
}
