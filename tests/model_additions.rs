use tocolo::{Quality, model_info};

#[cfg(feature = "fs")]
#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the full artifact cache"]
fn liquid_vl_and_text_checkpoint_markers_are_not_interchangeable() {
    use tocolo::CounterPool;
    let pool = CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    for (id, expected) in [
        ("LiquidAI/LFM3-VL-2B", [4, 5]),
        ("LiquidAI/LFM3-1.7B", [1, 1]),
    ] {
        let counter = pool.open(id, true).unwrap();
        assert_eq!(
            counter.text_batch(&["<|audio|>", "<|audio_out|>"]).unwrap(),
            expected,
            "{id}"
        );
    }
    assert_eq!(pool.len(), 2);
}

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
        ("Snowflake/snowflake-arctic-embed-l-v2.0", 8_192, 2),
        (
            "ibm-granite/granite-embedding-311m-multilingual-r2",
            32_768,
            1,
        ),
        (
            "ibm-granite/granite-embedding-97m-multilingual-r2",
            32_768,
            2,
        ),
        ("ibm-granite/granite-embedding-small-english-r2", 8_192, 2),
        ("nomic-ai/nomic-embed-text-v1", 8_192, 2),
        ("jinaai/jina-embeddings-v5-text-small", 32_768, 0),
        // GTE caps raw inputs at 32,000 despite its 32,768-token tokenizer.
        ("Alibaba-NLP/gte-Qwen2-1.5B-instruct", 32_768, 768),
        ("Alibaba-NLP/gte-Qwen2-7B-instruct", 32_768, 768),
        ("CohereLabs/Cohere-embed-english-v3.0", 512, 2),
        ("CohereLabs/Cohere-embed-multilingual-v3.0", 512, 2),
        ("google/embeddinggemma-2", 8_192, 2),
        ("opensearch-project/opensearch-neural-embed-v1", 8_192, 1),
        ("perplexity-ai/pplx-embed-v2-context-0.6b", 262_144, 0),
        ("perplexity-ai/pplx-embed-v2-context-9b", 262_144, 0),
        ("perplexity-ai/pplx-embed-v1-0.6b", 32_768, 768),
        ("perplexity-ai/pplx-embed-v1-4b", 32_768, 768),
        ("microsoft/harrier-oss-v1-0.6b", 32_768, 1),
        ("microsoft/harrier-oss-v1-270m", 32_768, 2),
        ("microsoft/harrier-oss-v1-27b", 32_768, 2),
        ("nvidia/NV-Embed-v2", 32_768, 1),
        ("nvidia/Nemotron-3-Embed-1B-BF16", 32_768, 0),
        ("nvidia/Nemotron-3-Embed-8B-BF16", 32_768, 0),
        ("nvidia/Nemotron-3.5-Embed-1B-BF16", 32_768, 0),
        ("nvidia/Nemotron-3.5-Embed-8B-BF16", 32_768, 0),
        ("nvidia/llama-embed-nemotron-8b", 32_768, 1),
        ("thenlper/gte-small", 512, 2),
        ("thenlper/gte-base", 512, 2),
        ("thenlper/gte-large", 512, 2),
        ("sentence-transformers/multi-qa-mpnet-base-dot-v1", 512, 2),
        ("sentence-transformers/paraphrase-MiniLM-L6-v2", 128, 2),
        ("sentence-transformers/all-MiniLM-L12-v2", 128, 2),
    ]) {
        let (model, caps) = model_info(id).unwrap();
        assert_eq!(model.task, "embedding", "{id}");
        assert_eq!(caps.raw_text.quality_with_cache, Quality::Exact, "{id}");
        assert_eq!(
            model.vision.is_some(),
            id == "google/embeddinggemma-2" || id.starts_with("nvidia/Nemotron-3.5-Embed-"),
            "{id}"
        );
        assert!(model.video.is_none(), "{id}");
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
        ("Snowflake/snowflake-arctic-embed-l-v2.0", 2, Some(8192)),
        (
            "ibm-granite/granite-embedding-311m-multilingual-r2",
            1,
            Some(32768),
        ),
        (
            "ibm-granite/granite-embedding-97m-multilingual-r2",
            2,
            Some(32768),
        ),
        (
            "ibm-granite/granite-embedding-small-english-r2",
            2,
            Some(8192),
        ),
        ("thenlper/gte-small", 2, Some(512)),
        ("BAAI/bge-m3", 2, Some(8192)),
        ("sentence-transformers/all-MiniLM-L6-v2", 2, Some(256)),
        ("Qwen/Qwen3-Embedding-0.6B", 1, Some(32768)),
        ("kakaocorp/kanana-2-1.3b-embedding", 1, Some(4096)),
        ("kakaocorp/kanana-2-3b-embedding", 1, Some(4096)),
        ("nlpai-lab/KURE-v2", 2, None),
        ("microsoft/harrier-oss-v1-0.6b", 1, Some(32768)),
        ("microsoft/harrier-oss-v1-270m", 2, Some(32768)),
        ("microsoft/harrier-oss-v1-27b", 2, Some(32768)),
        ("nvidia/NV-Embed-v2", 1, Some(32768)),
        ("nvidia/Nemotron-3-Embed-1B-BF16", 0, Some(32768)),
        ("nvidia/Nemotron-3-Embed-8B-BF16", 0, Some(32768)),
        ("nvidia/llama-embed-nemotron-8b", 1, Some(32768)),
        ("google/embeddinggemma-2", 2, Some(8192)),
        (
            "opensearch-project/opensearch-neural-embed-v1",
            1,
            Some(8192),
        ),
        ("perplexity-ai/pplx-embed-v1-0.6b", 0, Some(32000)),
        ("perplexity-ai/pplx-embed-v2-context-0.6b", 0, Some(262144)),
        ("perplexity-ai/pplx-embed-v2-context-9b", 0, Some(262144)),
        ("perplexity-ai/pplx-embed-v2-late-0.6b", 0, None),
        ("perplexity-ai/pplx-embed-v2-late-9b", 0, None),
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
        if id.starts_with("perplexity-ai/pplx-embed-v2-") {
            let contextual = id.contains("-context-");
            for (text, n) in [
                ("[Q] ", 1),
                ("[Q]", 3),
                ("[D] ", 1),
                ("[D]", 2),
                ("[Q] नमस्ते दुनिया", 7),
                ("[D] 서울", 2),
                ("<|chunk_sep|>", if contextual { 1 } else { 6 }),
                ("[D] 서울<|chunk_sep|>도시", if contextual { 4 } else { 9 }),
            ] {
                assert_eq!(c.text_tokens(text).unwrap(), n, "{id} {text:?}");
            }
        }
        if id == "google/embeddinggemma-2" {
            use tocolo::{ContentPart, Detail};

            for n in [7932, 7933] {
                let mut message = Message::text(Role::User, " x".repeat(n));
                message.content.push(ContentPart::ImageDimensions {
                    width: 320,
                    height: 320,
                    detail: Detail::Auto,
                });
                let req = Request {
                    messages: vec![message],
                    ..Default::default()
                };
                let profile = c.profile_request(&req, None).unwrap();
                assert_eq!(profile.total, n as u64 + 260);
                assert_eq!(profile.context.fits, Some(n == 7932));
            }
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
fn nemotron_retrieval_uses_the_default_pixtral_grid() {
    use tocolo::{Counter, Detail, Error};

    // PixtralProcessor 5.23.0 with the checkpoint's 1120px longest edge.
    for id in [
        "nvidia/Nemotron-3.5-Embed-1B-BF16",
        "nvidia/Nemotron-3.5-Embed-8B-BF16",
        "nvidia/Nemotron-3.5-Rerank-1B-BF16",
        "nvidia/Nemotron-3.5-Rerank-8B-BF16",
    ] {
        let c = Counter::new(id, Default::default()).unwrap();
        for (w, h, tokens) in [
            (29, 28, 3),
            (28, 29, 4),
            (1121, 29, 41), // floor before patch padding
            (1920, 1080, 943),
            (1540, 1540, 1640),
        ] {
            let result = c.image(w, h, Detail::Auto).unwrap();
            assert_eq!(result.tokens, tokens, "{id} {w}×{h}");
            assert_eq!(result.quality, Quality::Formula);
        }
        assert!(matches!(
            c.image(1, 1121, Detail::Auto),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            c.image(1120, 1120, Detail::High),
            Err(Error::Unsupported(_))
        ));
    }
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "requires pinned Nemotron 3.5 embedding tokenizers"]
fn nemotron_embedding_matches_the_bare_user_template() {
    use tocolo::{ContentPart, CounterPool, Detail, Error, Message, Request, Role, TrimOptions};

    let pool = CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    let image = ContentPart::ImageDimensions {
        width: 100,
        height: 99,
        detail: Detail::Auto,
    };
    for size in [1, 8] {
        let c = pool
            .open(&format!("nvidia/Nemotron-3.5-Embed-{size}B-BF16"), true)
            .unwrap();
        let request = |content| {
            let mut msg = Message::text(Role::User, "");
            msg.content = content;
            Request {
                messages: vec![msg],
                ..Default::default()
            }
        };
        let count = |content| c.count_request(&request(content));
        // Full Transformers 5.23.0 apply_chat_template token counts. A literal
        // image marker in user text never consumes a real image slot.
        assert_eq!(c.text_tokens("[IMG]").unwrap(), 1);
        assert_eq!(count(vec![image.clone()]).unwrap().total, 20);
        for (text, expected) in [("[IMG]", 3), ("<s>", 3), ("[\u{200c}IMG]", 4)] {
            let input = ContentPart::Text { text: text.into() };
            assert_eq!(count(vec![input]).unwrap().total, expected);
        }
        for (text, expected) in [("안녕", 22), ("  안녕 ", 24), ("[IMG] <s>", 26), ("", 21)] {
            let input = ContentPart::Text { text: text.into() };
            let got = count(vec![image.clone(), input.clone()]).unwrap();
            assert_eq!(got.quality, Quality::Estimate);
            assert_eq!(got.breakdown.images, 20);
            assert_eq!(got.total, expected);
            assert_eq!(count(vec![input, image.clone()]).unwrap().total, expected);
        }
        // An empty caption still contributes a separator. Removing it can
        // be the only way to fit the image at the exact budget.
        for caption in ["cat", "cat dog fish", "안녕", ""] {
            let text = ContentPart::Text {
                text: caption.into(),
            };
            for content in [vec![text.clone(), image.clone()], vec![image.clone(), text]] {
                let input = request(content);
                let trim = |max_tokens| {
                    c.trim_request(
                        &input,
                        TrimOptions {
                            max_tokens,
                            truncate_last: true,
                            ..Default::default()
                        },
                    )
                };
                let trimmed = trim(20).unwrap();
                assert!(trimmed.truncated_last);
                assert_eq!(trimmed.count.total, 20);
                assert_eq!(trimmed.request, request(vec![image.clone()]));
                assert_eq!(c.count_request(&trimmed.request).unwrap(), trimmed.count);
                assert!(trim(19).is_err());
                if caption == "cat" {
                    assert_eq!(trim(21).unwrap().request, input);
                }
            }
        }
        assert!(matches!(
            count(vec![image.clone(), image.clone()]),
            Err(Error::Invalid(_))
        ));
    }
}

#[test]
#[cfg(feature = "fs")]
#[ignore = "requires both pinned Parse tokenizers"]
fn document_parser_controls_and_raw_normalized_markers_match_upstream() {
    let pool = tocolo::CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    for (id, coordinates) in [
        ("nvidia/NVIDIA-Nemotron-Parse-2.0", 2),
        ("nvidia/Nemotron-3.5-Parse", 7),
    ] {
        let c = pool.open(id, true).unwrap();
        for mode in ["text", "no_text"] {
            let mut prompt = format!(
                "</s><s><predict_bbox><predict_classes><output_markdown><predict_{mode}_in_pic>"
            );
            assert_eq!(c.text_tokens(&prompt).unwrap(), 6, "{id}");
            prompt.push('\n');
            assert_eq!(c.text_tokens(&prompt).unwrap(), 7, "{id}");
        }
        assert_eq!(c.text_tokens(" <x_0.0>").unwrap(), coordinates, "{id}");
        assert_eq!(c.text_tokens("SPL1T-TH1S-Pl3A5E").unwrap(), 0, "{id}");
    }
}

const DEBERTA: &[(&str, u64, u64)] = &[
    ("microsoft/deberta-v2-xlarge", 5, 8),
    ("microsoft/deberta-v2-xxlarge", 5, 8),
    ("microsoft/deberta-v3-base", 5, 9),
    ("microsoft/deberta-v3-large", 5, 9),
    ("microsoft/deberta-v3-small", 5, 9),
    ("microsoft/deberta-v3-xsmall", 5, 9),
    ("microsoft/mdeberta-v3-base", 8, 5),
];

#[test]
fn deberta_requires_the_pinned_vocabulary_before_decoding() {
    use tocolo::{Counter, Error};
    for &(id, _, _) in DEBERTA {
        let model = tocolo::model(id).unwrap();
        assert_eq!(model.task, "decision");
        assert_eq!(model.limits.unwrap().context_window, Some(512));
        let pin = tocolo::artifact(model.artifact.as_deref().unwrap()).unwrap();
        assert_eq!(pin.format.as_deref(), Some("deberta_transformers_5_23"));
        assert!(matches!(Counter::from_artifact_bytes(id, b"invalid", true),
                         Err(Error::Artifact(reason)) if reason.contains("checksum")));
    }
}

#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the pinned Microsoft DeBERTa vocabularies"]
fn deberta_counts_raw_transformers_inputs_without_truncation() {
    use tocolo::{Counter, Error};
    let path = std::path::PathBuf::from(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    for &(id, korean, extra) in DEBERTA {
        let bytes = std::fs::read(path.join(&tocolo::artifact(id).unwrap().sha256)).unwrap();
        let result = Counter::from_artifact_bytes(id, &bytes, true);
        if !cfg!(feature = "portable-spm") {
            assert!(
                matches!(result, Err(Error::Unsupported(message)) if message.contains("portable-spm"))
            );
            continue;
        }
        let c = result.unwrap();
        // Transformers 5.23, add_special_tokens=False, without the model's [CLS] and [SEP].
        let texts = [
            "",
            "[CLS]hello[SEP]",
            "Hello [MASK]  world\n",
            "한글 e\u{301}\t\t한글\r\n",
            "x▁<extra_id_0>y",
        ];
        assert_eq!(
            c.text_batch(&texts).unwrap(),
            [0, 3, 3, korean, extra],
            "{id}"
        );
        let count = c.text(&"the ".repeat(513)).unwrap();
        assert_eq!((count.tokens, count.quality), (513, Quality::Exact));
        for (raw, fits) in [(510, true), (511, false)] {
            assert_eq!(c.check_context(raw + 2, 0).unwrap().fits, Some(fits));
        }
    }
}

#[test]
fn decision_checkpoint_counts_serialized_input_only() {
    use tocolo::{Counter, Error, Message, Options, Request, Role};
    let req = Request {
        messages: vec![Message::text(Role::User, "x")],
        ..Default::default()
    };
    for (id, window) in [
        ("kakaocorp/kanana-2-v-decide-3b-2611", 20_480),
        ("facebook/bart-large-mnli", 1_024),
        ("Qwen/Qwen3Guard-Gen-0.6B", 32_768),
    ] {
        let c = Counter::new(id, Options::default()).unwrap();
        assert_eq!(c.model().task, "decision", "{id}");
        assert_eq!(
            c.model().limits.unwrap().context_window,
            Some(window),
            "{id}"
        );
        assert!(c.text("serialized choice").is_ok(), "{id}");
        assert!(
            matches!(c.count_request(&req), Err(Error::Unsupported(_))),
            "{id}"
        );
        assert!(
            c.model().vision.is_none() && c.model().audio.is_none(),
            "{id}"
        );
    }
}

#[test]
#[cfg(feature = "bundled-openai")]
fn mai_thinking_uses_bundled_ordinary_o200k_but_does_not_assume_chat_markers() {
    use tocolo::{Counter, Message, Options, Request, Role};
    let c = Counter::new(
        "MAI-Thinking-1",
        Options {
            cache: None,
            exact_text: true,
        },
    )
    .unwrap();
    let base = Counter::new("gpt-4o", Options::default()).unwrap();
    let limits = c.model().limits.unwrap();
    assert_eq!(limits.context_window, Some(256_000));
    assert_eq!(limits.max_output_tokens, Some(64_000));
    for s in ["hello", "확인해 주세요.", "<|endoftext|>", " \n\t000123"] {
        assert_eq!(c.text_tokens(s).unwrap(), base.text_tokens(s).unwrap());
        assert_eq!(c.text(s).unwrap().quality, Quality::Exact);
    }
    let req = Request {
        messages: vec![Message::text(Role::User, "hello")],
        ..Default::default()
    };
    assert_eq!(c.count_request(&req).unwrap().quality, Quality::Estimate);
}

#[test]
#[cfg(feature = "fs")]
#[ignore = "requires the pinned Aion tokenizer"]
fn aion_rejects_reserved_substrings_only_when_framed() {
    use tocolo::{CounterPool, Error, Message, Request, Role};
    let pool = CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    let c = pool.open("microsoft/Aion-1.0-Instruct-2.3B", true).unwrap();
    assert_eq!(
        c.user_message("안녕하세요").unwrap().quality,
        Quality::Exact
    );
    for marker in [
        "system",
        "user",
        "assistant",
        "end",
        "endofprompt",
        "tool",
        "/tool",
        "tool_call",
        "/tool_call",
        "tool_response",
    ] {
        let s = format!("앞<|{marker}|>뒤");
        assert!(c.text(&s).is_ok());
        assert!(matches!(c.user_message(&s), Err(Error::Invalid(_))));
        let request = Request {
            messages: vec![Message::text(Role::User, s)],
            ..Default::default()
        };
        assert!(matches!(c.count_request(&request), Err(Error::Invalid(_))));
    }
    assert!(c.user_message("<|tool_calls|>").is_ok());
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
#[ignore = "requires the pinned NeMo and Devstral tokenizers"]
fn mistral_hf_messages_identify_the_renderer_when_sdk_counts_differ() {
    use tocolo::{CounterPool, SpecialTokens};

    let pool = CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    for (id, full) in [
        ("mistralai/Mistral-Nemo-Instruct-2407", 4),
        ("mistralai/Devstral-Small-2-24B-Instruct-2512", 393),
    ] {
        let counter = pool.open(id, true).unwrap();
        let chat = counter.user_message("[INST]").unwrap();
        assert!(chat.method.starts_with("single_user:huggingface:"));
        assert_eq!(chat.tokens, full);
        let literal = counter
            .text_with_special("[INST]", SpecialTokens::OrdinaryOnly)
            .unwrap();
        assert_eq!(literal.tokens + 3, 7);
    }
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

#[test]
fn bolt_4gb_shares_only_the_raw_text_profile() {
    let (model, caps) = model_info("nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB").unwrap();
    assert_eq!(
        model.artifact.as_deref(),
        Some("nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16")
    );
    assert_eq!(caps.raw_text.quality_with_cache, Quality::Exact);
    assert!(!caps.single_user_template);
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the full artifact cache"]
fn bolt_4gb_counts_match_gguf_without_an_automatic_bos() {
    // llama.cpp 59b7165, GGUF f42033d1, add_special=false, parse_special=true.
    let pool = tocolo::CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    let counter = pool
        .open("nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB", true)
        .unwrap();
    for (input, expected) in [
        ("", 0),
        ("Hi", 1),
        ("hello\nworld", 3),
        ("한국어", 2),
        ("가", 2),
        ("<bos>", 1),
        ("<|tool_call>", 1),
        ("<0x61>", 6),
    ] {
        let count = counter.text(input).unwrap();
        assert_eq!(count.tokens, expected, "{input:?}");
        assert_eq!(count.quality, Quality::Exact);
    }
    assert!(matches!(
        counter.user_message("Hi"),
        Err(tocolo::Error::Unsupported(_))
    ));
}

#[test]
fn nemotron_checkpoint_budgets_follow_the_documented_deployment() {
    for (id, window, output) in [
        (
            "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16",
            65_536,
            Some(65_536),
        ),
        (
            "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16",
            65_536,
            Some(65_536),
        ),
        (
            "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB",
            65_536,
            Some(65_536),
        ),
        (
            "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16",
            262_144,
            None,
        ),
        (
            "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B",
            65_536,
            None,
        ),
        (
            "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16",
            262_144,
            None,
        ),
        (
            "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
            1_048_576,
            None,
        ),
    ] {
        let (model, _) = model_info(id).unwrap();
        let limits = model.limits.unwrap();
        assert_eq!(limits.context_window, Some(window), "{id}");
        assert_eq!(limits.max_output_tokens, output, "{id}");
        assert_eq!(
            limits.check(window - 1, 1).unwrap().fits,
            Some(true),
            "{id}"
        );
        assert_eq!(
            limits.check(window, 1).unwrap().context_overflow,
            Some(1),
            "{id}"
        );
    }
    // A hosted route can have its own output cap despite matching the checkpoint tokenizer.
    let limits = |id| model_info(id).unwrap().0.limits.unwrap();
    let hosted = limits("nvidia/nemotron-3.5-super-vl-120b-a12b");
    assert_eq!(hosted.check(1, 8_193).unwrap().output_overflow, 1);
    let local = limits("nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16");
    assert_eq!(local.check(1, 8_193).unwrap().fits, Some(true));
}

#[test]
fn nemotron_sigma_base_and_instruct_have_distinct_text_profiles() {
    for size in ["3B", "8B"] {
        for (suffix, window) in [("", 4_096), ("-instruct", 8_192)] {
            let id = format!("nvidia/Nemotron-Labs-Sigma-{size}{suffix}");
            let (model, caps) = model_info(&id).unwrap();
            assert_eq!(model.artifact.as_deref(), Some(id.as_str()));
            assert_eq!(caps.raw_text.quality_with_cache, Quality::Exact);
            assert_eq!(model.limits.unwrap().context_window, Some(window));
            assert!(!caps.single_user_template);
        }
    }
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the artifact cache"]
fn visual_retrievers_keep_marks_and_reserved_literals_without_query_augmentation() {
    let pool = tocolo::CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    for id in [
        "vultr/VultronRetrieverPrime-Qwen3.5-8B-v2",
        "athrael-soju/ColQwen3.5-4.5B-v4",
    ] {
        let c = pool.open(id, true).unwrap();
        assert!(c.text_method().starts_with("tokenizer.json+split:"));
        // Transformers 5.23 AutoTokenizer. The bare files split Hindi into
        // ten tokens, while the upstream Qwen pin splits the audio marker.
        assert_eq!(
            c.text_batch(&[
                "",
                "서울에서 부산까지",
                "नमस्ते दुनिया",
                "مَرْحَبًا بِالْعَالَمِ",
                "<|audio_start|>",
                "<|endoftext|>",
            ])
            .unwrap(),
            [0, 4, 6, 10, 1, 1],
            "{id}"
        );
    }

    assert_eq!(pool.len(), 1);
    let raw_file = std::path::PathBuf::from(std::env::var_os("TOCOLO_TEST_CACHE").unwrap()).join(
        &tocolo::artifact("athrael-soju/ColQwen3.5-4.5B-v4")
            .unwrap()
            .sha256,
    );
    let custom = tocolo::Counter::from_tokenizer_bytes(
        "standalone",
        tocolo::CustomFormat::HuggingFaceJson,
        &std::fs::read(raw_file).unwrap(),
    )
    .unwrap();
    assert_eq!(custom.text_tokens("नमस्ते दुनिया").unwrap(), 10);
}
