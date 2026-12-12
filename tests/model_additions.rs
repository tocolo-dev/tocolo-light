use tocolo::{Quality, model_info};

const VOYAGE_API: &[&str] = &[
    "voyage-3",
    "voyage-3-large",
    "voyage-3.5",
    "voyage-3.5-lite",
    "voyage-4",
    "voyage-4-large",
    "voyage-4-lite",
    "voyage-code-3",
    "voyage-code-4",
];

#[test]
fn embedding_limits_are_per_input_and_reserve_automatic_boundaries() {
    for (id, window, reserved) in VOYAGE_API.iter().map(|&id| (id, 32_000, 0)).chain([
        ("kakaocorp/kanana-2-1.3b-embedding", 4_096, 1),
        ("kakaocorp/kanana-2-3b-embedding", 4_096, 1),
        ("MongoDB/voyage-4-nano", 32_768, 0),
        ("Alibaba-NLP/gte-multilingual-base", 8_192, 2),
        ("nomic-ai/nomic-embed-text-v1", 8_192, 2),
        ("jinaai/jina-embeddings-v5-text-small", 32_768, 0),
        // GTE caps raw inputs at 32,000 despite its 32,768-token tokenizer.
        ("Alibaba-NLP/gte-Qwen2-1.5B-instruct", 32_768, 768),
        ("Alibaba-NLP/gte-Qwen2-7B-instruct", 32_768, 768),
        ("CohereLabs/Cohere-embed-english-v3.0", 512, 2),
        ("CohereLabs/Cohere-embed-multilingual-v3.0", 512, 2),
        ("perplexity-ai/pplx-embed-v1-0.6b", 32_768, 768),
        ("perplexity-ai/pplx-embed-v1-4b", 32_768, 768),
        ("thenlper/gte-base", 512, 2),
        ("thenlper/gte-large", 512, 2),
        ("sentence-transformers/multi-qa-mpnet-base-dot-v1", 512, 2),
        ("sentence-transformers/paraphrase-MiniLM-L6-v2", 128, 2),
        ("sentence-transformers/all-MiniLM-L12-v2", 128, 2),
    ]) {
        let (model, caps) = model_info(id).unwrap();
        assert_eq!(model.task, "embedding", "{id}");
        assert_eq!(caps.raw_text.quality_with_cache, Quality::Exact, "{id}");
        assert!(model.vision.is_none() && model.video.is_none(), "{id}");
        let limits = model.limits.unwrap();
        let raw = window - reserved;
        assert_eq!(limits.context_window, Some(window), "{id}");
        assert_eq!(limits.max_input_tokens, Some(raw), "{id}");
        assert_eq!(limits.check(raw, 0).unwrap().fits, Some(true), "{id}");
        assert_eq!(limits.check(raw + 1, 0).unwrap().input_overflow, 1, "{id}");
    }
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "requires pinned embedding tokenizers"]
fn single_sequence_markers_are_counted_and_reserved_once() {
    use tocolo::{CounterPool, Message, Request, Role};
    let pool = CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    for (id, markers, request_cap) in [
        ("BAAI/bge-m3", 2, Some(8192)),
        ("sentence-transformers/all-MiniLM-L6-v2", 2, Some(256)),
        ("Qwen/Qwen3-Embedding-0.6B", 1, Some(32768)),
        ("kakaocorp/kanana-2-1.3b-embedding", 1, Some(4096)),
        ("kakaocorp/kanana-2-3b-embedding", 1, Some(4096)),
        ("nlpai-lab/KURE-v2", 2, None),
        ("perplexity-ai/pplx-embed-v1-0.6b", 0, Some(32000)),
        ("Alibaba-NLP/gte-Qwen2-1.5B-instruct", 0, Some(32000)),
    ] {
        let c = pool.open(id, true).unwrap();
        assert_eq!(c.request_limits().max_input_tokens, request_cap, "{id}");
        for text in ["Hello", "검색어: 토큰 수", "[CLS]", " <|endoftext|>"] {
            let req = Request {
                messages: vec![Message::text(Role::User, text)],
                ..Default::default()
            };
            let count = c.count_request(&req).unwrap();
            let raw = c.text_tokens(text).unwrap();
            assert_eq!(count.breakdown.text, raw, "{id}");
            assert_eq!(count.breakdown.framing, markers, "{id}");
            assert_eq!(count.total, raw + markers, "{id}");
            assert_eq!(count.quality, Quality::Estimate);
        }
        if id.starts_with("kakaocorp/") {
            for n in [4095, 4096] {
                let text = " 서울".repeat(n);
                assert_eq!(c.text_tokens(&text).unwrap(), n as u64);
                let req = Request {
                    messages: vec![Message::text(Role::User, text)],
                    ..Default::default()
                };
                let profile = c.profile_request(&req, None).unwrap();
                assert_eq!(profile.total, n as u64 + 1);
                let raw = c.check_context(n as u64, 0).unwrap();
                assert_eq!(raw.fits, Some(n == 4095));
                assert_eq!(profile.context.fits, raw.fits);
                assert_eq!(profile.context.input_overflow, raw.input_overflow);
            }
        }
    }
}

#[test]
fn decision_checkpoint_counts_serialized_input_only() {
    use tocolo::{Counter, Error, Message, Options, Request, Role};
    let c = Counter::new("kakaocorp/kanana-2-v-decide-3b-2611", Options::default()).unwrap();
    assert_eq!(c.model().task, "decision");
    assert_eq!(c.model().limits.unwrap().context_window, Some(20_480));
    assert!(c.text("serialized choice").is_ok());
    let req = Request {
        messages: vec![Message::text(Role::User, "x")],
        ..Default::default()
    };
    assert!(matches!(c.count_request(&req), Err(Error::Unsupported(_))));
    assert!(c.model().vision.is_none() && c.model().audio.is_none());
}

#[test]
fn qwen_checkpoints_do_not_shadow_hosted_estimates() {
    for id in ["Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-4B-Thinking-2507"] {
        let (model, caps) = model_info(id).unwrap();
        assert_eq!(model.artifact.as_deref(), Some(id));
        assert_eq!(caps.raw_text.quality_with_cache, Quality::Exact);
        assert_eq!(model.limits.unwrap().context_window, Some(262_144));
    }

    for id in ["qwen3.5-122b-a10b", "qwen3.6-35b-a3b"] {
        for prefix in ["", "qwen/", "alibaba/", "openrouter/qwen/"] {
            let route = format!("{prefix}{id}");
            let (model, caps) = model_info(&route).unwrap();
            assert_eq!(model.id, id, "{route}");
            assert_eq!(
                caps.raw_text.quality_with_cache,
                Quality::Estimate,
                "{route}"
            );
            assert!(model.vision.is_some() && model.video.is_some(), "{route}");
        }
    }
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the full artifact cache"]
fn voyage_reuses_engines_without_sharing_media_rules_or_request_quality() {
    use tocolo::{CounterPool, Detail, Message, Request, Role};

    let pool = CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    let multimodal = pool.open("voyage-multimodal-3.5", true).unwrap();
    assert!(multimodal.image(560, 100, Detail::Auto).is_ok());
    // HF Tokenizers 0.22.2, add_special_tokens=false. Voyage 3 splits the last marker.
    let markers = "<|endoftext|> <|im_end|> <|box_start|>";
    let input = Request {
        messages: vec![Message::text(Role::User, markers)],
        ..Default::default()
    };
    for id in VOYAGE_API.iter().copied().chain(["MongoDB/voyage-4-nano"]) {
        let counter = pool.open(id, true).unwrap();
        let raw = counter.text(markers).unwrap();
        assert_eq!(raw.quality, Quality::Exact, "{id}");
        assert_eq!(raw.tokens, if id == "voyage-3" { 8 } else { 5 }, "{id}");
        let request = counter.count_request(&input).unwrap();
        assert_eq!(request.total, raw.tokens, "{id}");
        assert_eq!(request.quality, Quality::Estimate, "{id}");
        assert!(counter.image(560, 100, Detail::Auto).is_err(), "{id}");
    }
    assert_eq!(pool.len(), 2);
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the full artifact cache"]
fn checkpoint_control_markers_can_be_counted_as_literal_text() {
    use tocolo::{CounterPool, SpecialTokens};

    // HF add_special_tokens=false still recognizes added tokens in the input.
    // For NeMo the literal count matches mistral-common with BOS and EOS disabled.
    let pool = CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    for (id, window, marker, literal) in [
        ("RecursiveSI/flint-v1.1", 262_144, "<|begin_of_text|>", 5),
        ("mistralai/Mistral-Nemo-Instruct-2407", 131_072, "[INST]", 4),
    ] {
        let counter = pool.open(id, true).unwrap();
        assert_eq!(
            counter.model().limits.unwrap().context_window,
            Some(window),
            "{id}"
        );
        assert_eq!(counter.text(marker).unwrap().tokens, 1, "{id}");
        let ordinary = counter
            .text_with_special(marker, SpecialTokens::OrdinaryOnly)
            .unwrap();
        assert_eq!(ordinary.tokens, literal, "{id}");
    }
}
