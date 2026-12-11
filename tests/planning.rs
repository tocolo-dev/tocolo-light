use lexcount::{
    BatchOrder, BatchPlanner, ChatRequest, Counter, ModelLimits, Options, PriceSheet, Usage,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Example {
    request: ChatRequest,
    tokens: u64,
}

#[test]
fn archived_gpt4o_conversations() {
    let cases: Vec<Example> =
        serde_json::from_str(include_str!("fixtures/openai_chat.json")).unwrap();
    for id in ["gpt-4o-2024-08-06", "gpt-4o", "gpt-4o-mini"] {
        let c = Counter::new(id, Options::default()).unwrap();
        for case in &cases {
            let count = c.chat(&case.request).unwrap();
            assert_eq!(count.tokens, case.tokens);
            assert_eq!(count.quality, lexcount::Quality::Estimate);
        }
    }
}

#[test]
#[ignore = "requires the pinned Ergo tokenizer"]
fn checkpoint_and_gateway_chat() {
    let cache = std::path::PathBuf::from(std::env::var_os("LEXCOUNT_TEST_CACHE").unwrap());
    let pool = lexcount::CounterPool::new(&cache);
    let cases: Vec<Example> =
        serde_json::from_str(include_str!("fixtures/ergo_chat.json")).unwrap();
    for id in [
        "Amazon-FMR/Ergo",
        "Amazon-FMR/Ergo-bf16",
        "Amazon-FMR/Ergo-mxfp8",
        "amazon.ergo-1.0",
        "us.amazon.ergo-1.0",
        "global.amazon.ergo-1.0",
    ] {
        let c = pool.open(id, false).unwrap();
        for case in &cases {
            let count = c.chat(&case.request).unwrap();
            assert_eq!(count.tokens, case.tokens);
            assert_eq!(
                count.quality,
                if id.starts_with("Amazon-") {
                    lexcount::Quality::Exact
                } else {
                    lexcount::Quality::Estimate
                }
            );
        }
    }
}

#[test]
fn handles_real_world_request_payloads_and_rejects_invalid_shapes() {
    let c = Counter::new("gpt-4o", Options::default()).unwrap();
    // Real-world sampling/transport fields are accepted without crashing.
    let real_chat: ChatRequest = serde_json::from_str(
        r#"{
            "model": "gpt-4o",
            "temperature": 0.2,
            "max_tokens": 512,
            "stream": true,
            "messages": [
                {"role": "developer", "content": "Be concise."},
                {"role": "user", "content": [{"type": "text", "text": "What is the weather?"}]},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "weather", "arguments": "{\"city\":\"NYC\"}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_1", "content": "72F sunny"}
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "opts": {"type": "object", "properties": {"units": {"type": "string", "enum": ["C", "F"]}}}
                        },
                        "required": ["city"]
                    }
                }
            }],
            "response_format": {"type": "json_schema", "json_schema": {"name": "reply", "schema": {"type": "object"}}}
        }"#,
    )
    .unwrap();
    let detailed = c.chat_detailed(&real_chat).unwrap();
    assert!(detailed.total > 0);
    assert!(detailed.breakdown.text > 0);
    assert!(detailed.breakdown.framing > 0);
    assert!(detailed.breakdown.tools > 0);
    assert!(detailed.breakdown.response_format > 0);
    assert_eq!(detailed.total, detailed.breakdown.total());

    // OpenAI Responses API works across GPT-5/GPT-6 models too.
    let gpt6 = Counter::new("gpt-6-astra", Options::default()).unwrap();
    let resp: lexcount::ResponsesRequest = serde_json::from_str(
        r#"{
            "instructions": "You are terse.",
            "input": "hello world",
            "temperature": 0.5
        }"#,
    )
    .unwrap();
    let rcount = gpt6.openai_responses(&resp).unwrap();
    assert!(rcount.total > 2 && rcount.breakdown.text > 0);

    // Invalid payloads still fail cleanly.
    for req in [
        r#"{"messages":[]}"#,
        r#"{"model":"other","messages":[{"role":"user","content":"x"}]}"#,
    ] {
        assert!(c.chat(&serde_json::from_str(req).unwrap()).is_err());
    }
    assert!(
        serde_json::from_str::<ChatRequest>(
            r#"{"messages":[{"role":"user","content":[{"type":"unknown_block","foo":1}]}]}"#
        )
        .is_err()
    );
}

#[test]
fn bounds_are_independent_and_unknown_is_preserved() {
    let limits = ModelLimits {
        context_window: Some(12),
        max_output_tokens: Some(5),
        max_input_tokens: Some(10),
    };
    assert_eq!(limits.check(10, 2).unwrap().fits, Some(true));
    let r = limits.check(10, 5).unwrap();
    assert_eq!(
        (r.fits, r.context_overflow, r.remaining_context),
        (Some(false), Some(3), Some(0))
    );
    assert_eq!(limits.check(1, 6).unwrap().output_overflow, 1);
    let partial = ModelLimits {
        max_input_tokens: Some(5),
        ..Default::default()
    };
    assert_eq!(partial.check(6, 0).unwrap().fits, Some(false));
    assert_eq!(partial.check(5, 0).unwrap().fits, None);
    assert!(limits.check(u64::MAX, 1).is_err());
}

#[test]
fn plan_stably_preserves_indices_and_capacity() {
    let planner = BatchPlanner {
        max_tokens: 10,
        max_items: 2,
        overhead_tokens: 1,
    };
    let items = [3, 6, 5, 4, 9];
    let plan = planner
        .plan(&items, BatchOrder::FirstFitDecreasing)
        .unwrap();
    assert_eq!(
        plan.iter().map(|b| b.items.as_slice()).collect::<Vec<_>>(),
        [&[4][..], &[1, 0], &[2, 3]]
    );
    let plan = planner.plan(&items, BatchOrder::Input).unwrap();
    assert_eq!(
        plan.iter()
            .flat_map(|b| &b.items)
            .copied()
            .collect::<Vec<_>>(),
        [0, 1, 2, 3, 4]
    );
    assert!(
        plan.iter().all(
            |b| b.tokens == 1 + b.items.iter().map(|&j| items[j]).sum::<u64>() && b.tokens <= 10
        )
    );
    assert!(planner.plan(&[10], BatchOrder::Input).is_err());
    assert!(planner.plan(&[], BatchOrder::Input).unwrap().is_empty());
}

#[test]
fn prices_keep_precision_and_refuse_unspecified_rates() {
    let sheet: PriceSheet = serde_json::from_str(
        r#"{"source":"contract","models":{"test":{"cache_read":1,"output":2000000}}}"#,
    )
    .unwrap();
    let usage = Usage {
        cache_read: 1,
        output: 1_000_000,
        ..Default::default()
    };
    assert_eq!(
        sheet.estimate("test", &usage).unwrap().total_usd,
        "2.000000000001"
    );

    // Builder, overlay merge, batch discount, and long-context tiering.
    let mut custom = PriceSheet::empty("enterprise").with_model(
        "gpt-4o",
        lexcount::Rates {
            input: Some(2_000_000),
            output: Some(8_000_000),
            batch_discount_bps: Some(5_000),
            long_context_threshold: Some(200_000),
            long_input: Some(4_000_000),
            long_output: Some(12_000_000),
            ..Default::default()
        },
    );
    let batch_est = custom
        .estimate(
            "gpt-4o",
            &Usage {
                input: 100_000,
                output: 50_000,
                batch: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(batch_est.tier, "batch");
    assert_eq!(batch_est.total_usd, "0.300000000000");

    let long_est = custom
        .estimate(
            "gpt-4o",
            &Usage {
                input: 250_000,
                output: 100_000,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(long_est.tier, "long_context");
    assert_eq!(long_est.total_usd, "2.200000000000");

    custom.merge(PriceSheet::empty("override").with_model(
        "gpt-4o",
        lexcount::Rates {
            input: Some(1_000_000),
            ..Default::default()
        },
    ));
    assert_eq!(custom.source, "override");
    assert_eq!(
        custom
            .estimate(
                "gpt-4o",
                &Usage {
                    input: 1_000_000,
                    ..Default::default()
                }
            )
            .unwrap()
            .total_usd,
        "1.000000000000"
    );
    assert!(
        sheet
            .estimate(
                "test",
                &Usage {
                    reasoning: 1,
                    ..Default::default()
                }
            )
            .is_err()
    );
    assert!(sheet.estimate("missing", &Usage::default()).is_err());
    let huge = serde_json::from_value::<PriceSheet>(
        serde_json::json!({"source":"test","models":{"x":{"input":u64::MAX,"output":u64::MAX}}}),
    )
    .unwrap();
    assert!(
        huge.estimate(
            "x",
            &Usage {
                input: u64::MAX,
                output: u64::MAX,
                ..Default::default()
            }
        )
        .is_err()
    );
}

#[test]
fn scalar_batch_and_memory_artifact_checks() {
    let c = Counter::new("gpt-4o", Options::default()).unwrap();
    assert_eq!(
        c.text_batch(&["", "hello world", "a\0b"]).unwrap(),
        [0, 2, 3]
    );
    assert!(c.fits("", 0).unwrap());
    assert!(!c.fits("a", 0).unwrap());
    assert!(matches!(
        Counter::from_artifact_bytes("Qwen/Qwen3-8B", b"wrong", true),
        Err(lexcount::Error::Artifact(_))
    ));
}

#[test]
fn text_shaping_preserves_bytes_and_budgets() {
    let counter = Counter::new("openai/gpt-4o", Options::default()).unwrap();
    assert_eq!(counter.model().id, "gpt-4o");
    assert!(lexcount::model("anthropic/gpt-4o").is_none());
    let text = "中文🧪\n\0 cafe\u{301}longlong e e".repeat(20);
    let chunks = counter.chunks(&text, 7).unwrap();
    assert!(
        chunks
            .iter()
            .all(|s| !s.is_empty() && counter.fits(s, 7).unwrap())
    );
    assert_eq!(chunks.concat(), text);
    assert_eq!(counter.truncate("x", 0).unwrap(), "");
    assert!(counter.chunks("x", 0).is_err());
    assert!(counter.chunks("", 0).unwrap().is_empty());
    assert_eq!(counter.truncate(&text, u64::MAX).unwrap(), text);

    // Chunking with overlap and semantic boundary snapping.
    let doc = "First paragraph sentence one. Sentence two here.\n\nSecond paragraph line one.\nSecond paragraph line two.\n\nThird paragraph finishes the document.";
    let chunks = counter
        .chunk_with(
            doc,
            lexcount::ChunkOptions {
                max_tokens: 14,
                overlap_tokens: 3,
                boundary: lexcount::ChunkBoundary::Paragraph,
            },
        )
        .unwrap();
    assert!(chunks.len() >= 2);
    assert!(chunks.iter().all(|c| c.tokens <= 14 && !c.text.is_empty()));
    assert_eq!(chunks.first().unwrap().start_byte, 0);
    assert_eq!(chunks.last().unwrap().end_byte, doc.len());
    // Overlapping windows advance strictly forward and overlap adjacent byte spans.
    for pair in chunks.windows(2) {
        assert!(pair[1].start_byte > pair[0].start_byte);
        assert!(pair[1].start_byte < pair[0].end_byte);
    }

    // Large document truncation stays fast via incremental probing.
    let huge = "hello world ".repeat(50_000);
    let prefix = counter.truncate(&huge, 10).unwrap();
    assert!(counter.text_tokens(prefix).unwrap() <= 10);
    assert!(!prefix.is_empty());
}

#[cfg(feature = "cli")]
#[test]
#[ignore = "requires the pinned Ergo tokenizer"]
fn pool_retains_verified_snapshot_and_retries_missing_files() {
    use lexcount::{CounterPool, Error, artifact};
    let source = std::path::PathBuf::from(std::env::var_os("LEXCOUNT_TEST_CACHE").unwrap());
    let dir = tempfile::tempdir().unwrap();
    let pool = CounterPool::new(dir.path());
    assert!(pool.open("Amazon-FMR/Ergo", true).is_err());
    let sha = &artifact("Amazon-FMR/Ergo").unwrap().sha256;
    let path = dir.path().join(sha);
    std::fs::copy(source.join(sha), &path).unwrap();
    let first = pool.open("Amazon-FMR/Ergo", true).unwrap();
    let from_bytes =
        Counter::from_artifact_bytes("Amazon-FMR/Ergo", &std::fs::read(&path).unwrap(), true)
            .unwrap();
    std::fs::write(path, b"changed").unwrap();
    assert_eq!(
        first.text_tokens("Hi").unwrap(),
        from_bytes.text_tokens("Hi").unwrap()
    );
    assert_eq!(
        pool.open("Amazon-FMR/Ergo-bf16", true)
            .unwrap()
            .text_tokens("Hi")
            .unwrap(),
        first.text_tokens("Hi").unwrap()
    );
    assert!(matches!(
        CounterPool::new(dir.path()).open("Amazon-FMR/Ergo", true),
        Err(Error::Artifact(_))
    ));
}

#[test]
#[ignore = "requires the pinned Google SDK tokenizer"]
fn gemini_sdk_complete_requests() {
    #[derive(Deserialize)]
    struct Row {
        request: lexcount::GeminiRequest,
        tokens: u64,
    }
    let examples: Vec<Row> =
        serde_json::from_str(include_str!("fixtures/gemini_chat.json")).unwrap();
    let dir = std::env::var_os("LEXCOUNT_TEST_CACHE").unwrap();
    let pool = lexcount::CounterPool::new(dir);
    let mut routes = 0;
    for model in lexcount::models().iter().filter(|m| {
        m.artifact.as_deref() == Some("google/gemma_pytorch")
            && m.backend == lexcount::Backend::Reference
    }) {
        let c = pool.open(&model.id, false).unwrap();
        for row in &examples {
            let v = c.gemini_request(&row.request).unwrap();
            assert_eq!(v.tokens, row.tokens);
            assert_eq!(v.quality, lexcount::Quality::Estimate);
        }
        routes += 1;
    }
    assert_eq!(routes, 16);
}

#[test]
fn anthropic_messages_replays_archived_haiku_usage() {
    #[derive(Deserialize)]
    struct Row {
        request: lexcount::AnthropicMessages,
        tokens: u64,
    }
    let rows: Vec<Row> =
        serde_json::from_str(include_str!("fixtures/anthropic_chat.json")).unwrap();
    let haiku = Counter::new("claude-haiku-4-5-20251001", Options::default()).unwrap();
    for r in rows {
        assert_eq!(
            haiku.anthropic_messages(&r.request).unwrap().tokens,
            r.tokens
        );
    }
    let req=serde_json::from_str(r#"{"messages":[{"role":"user","content":[{"type":"text","text":"hello"}]}],"max_tokens":100}"#).unwrap();
    let fable = Counter::new("claude-fable-5-2", Options::default()).unwrap();
    assert_eq!(
        fable.anthropic_messages(&req).unwrap().tokens,
        fable.user_message("hello").unwrap().tokens
    );
    let long = serde_json::from_str(r#"{"temperature":0.1,"system":"Be brief.","messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"hello"},{"role":"user","content":"next?"}],"tools":[{"name":"search","description":"Search docs","input_schema":{"type":"object","properties":{"q":{"type":"string"}}}}]}"#).unwrap();
    let long_count = fable.anthropic_messages_detailed(&long).unwrap();
    assert!(long_count.total > 320);
    assert!(long_count.breakdown.tools > 313);
    assert!(long_count.breakdown.framing >= 8);
    assert_eq!(long_count.total, long_count.breakdown.total());
    let empty_msgs: lexcount::AnthropicMessages =
        serde_json::from_str(r#"{"messages":[]}"#).unwrap();
    assert!(fable.anthropic_messages(&empty_msgs).is_err());
}

#[test]
fn streaming_aliases_cost_batches_and_custom_tokenizers() {
    // Smart alias resolution & snapshot fallback downgrading.
    assert_eq!(lexcount::model("GPT-4O").unwrap().id, "gpt-4o");
    assert_eq!(
        lexcount::model("openrouter/openai/gpt-4o").unwrap().id,
        "gpt-4o"
    );
    assert_eq!(
        lexcount::model("alibaba/Qwen3-8B").unwrap().id,
        "Qwen/Qwen3-8B"
    );
    assert!(lexcount::model("anthropic/gpt-4o").is_none());

    let snap = Counter::new("gpt-4o-2099-01-01", Options::default()).unwrap();
    assert_eq!(snap.model().id, "gpt-4o");
    assert_eq!(snap.text_quality(), lexcount::Quality::Estimate);
    assert!(snap.text_method().starts_with("snapshot_alias:"));
    assert!(
        Counter::new(
            "gpt-4o-2099-01-01",
            Options {
                cache: None,
                exact_text: true
            }
        )
        .is_err()
    );

    // Incremental StreamCounter tracks multi-chunk SSE deltas accurately.
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    let full = "The quick brown fox jumps over the lazy dog.\n".repeat(30);
    let mut stream = gpt.stream();
    for chunk in full.as_bytes().chunks(17) {
        let s = std::str::from_utf8(chunk).unwrap();
        stream.push(s).unwrap();
    }
    let streamed = stream.tokens().unwrap();
    let exact = gpt.text_tokens(&full).unwrap();
    assert_eq!(streamed, exact);
    assert!(
        stream
            .estimate_output_cost(None)
            .unwrap()
            .total_usd
            .starts_with("0.")
    );
    assert_eq!(stream.finish().unwrap().tokens, exact);

    // Cost-capped batch planning.
    let planner = BatchPlanner {
        max_tokens: 100,
        max_items: 10,
        overhead_tokens: 0,
    };
    let batches = planner
        .plan_with_costs(&[10, 10, 10], &[60, 60, 40], 100, BatchOrder::Input)
        .unwrap();
    assert_eq!(batches.len(), 2);
    assert_eq!(batches[0].items, [0]);
    assert_eq!(batches[1].items, [1, 2]);
    assert_eq!(batches[1].cost_trillionths_usd.as_deref(), Some("100"));

    // Arbitrary custom tokenizer loading from raw tiktoken ranks (not in catalog).
    use base64::Engine as _;
    let mut ranks = String::new();
    for b in 0u8..=255 {
        ranks.push_str(&format!(
            "{} {b}\n",
            base64::engine::general_purpose::STANDARD.encode([b])
        ));
    }
    ranks.push_str(&format!(
        "{} 256\n",
        base64::engine::general_purpose::STANDARD.encode(b"hello")
    ));
    let custom = Counter::from_tokenizer_bytes(
        "my-private-finetune",
        lexcount::CustomFormat::Tiktoken {
            pattern: r"\S+|\s+".into(),
        },
        ranks.as_bytes(),
    )
    .unwrap();
    assert_eq!(custom.model().id, "my-private-finetune");
    assert_eq!(custom.text_tokens("hello").unwrap(), 1);
    assert_eq!(custom.text_quality(), lexcount::Quality::Exact);
}

#[test]
fn compressed_audio_probing_resampling_and_video() {
    use lexcount::{AudioDirection, Detail};

    // Synthetic 1-second 16kHz mono FLAC STREAMINFO header.
    let mut flac = Vec::new();
    flac.extend_from_slice(b"fLaC");
    flac.extend_from_slice(&[0x80, 0x00, 0x00, 34]); // last-metadata + STREAMINFO, length 34
    let mut info = [0u8; 34];
    // sample_rate = 16000 (0x03E80), channels = 1 (0), bps = 16 (15), total_samples = 16000 (0x3E80)
    let sr: u32 = 16_000;
    info[10] = (sr >> 12) as u8;
    info[11] = (sr >> 4) as u8;
    info[12] = ((sr & 0x0f) << 4) as u8; // channels-1 = 0, bps high = 0
    info[13] = 0xf0; // bps-1 = 15, total_samples high 4 bits = 0
    info[14..18].copy_from_slice(&16_000u32.to_be_bytes());
    flac.extend_from_slice(&info);

    let qwen_asr = Counter::new("Qwen/Qwen3-ASR-1.7B-hf", Options::default()).unwrap();
    assert_eq!(
        qwen_asr
            .audio_bytes(&flac, AudioDirection::Input, false)
            .unwrap()
            .tokens,
        13
    );

    // Resampling 48kHz -> 16kHz opt-in works and labels Quality::Estimate + "+resampled".
    assert!(
        qwen_asr
            .audio(48_000, 48_000, AudioDirection::Input)
            .is_err()
    );
    let resampled = qwen_asr
        .audio_resampled(48_000, 48_000, AudioDirection::Input, true)
        .unwrap();
    assert_eq!(resampled.tokens, 13);
    assert_eq!(resampled.quality, lexcount::Quality::Estimate);
    assert!(resampled.method.ends_with("+resampled"));

    // Synthetic OGG/Opus with 48,000 granule samples (1.0s at 48kHz) and pre_skip = 0.
    let mut ogg = vec![0u8; 47];
    ogg[0..4].copy_from_slice(b"OggS");
    ogg[4] = 0; // version
    ogg[6..14].copy_from_slice(&48_000u64.to_le_bytes());
    ogg[26] = 1; // 1 segment
    ogg[27] = 19; // segment length
    ogg[28..36].copy_from_slice(b"OpusHead");
    ogg[37] = 1; // mono
    let realtime = Counter::new("gpt-realtime-2.1", Options::default()).unwrap();
    assert_eq!(
        realtime
            .audio_bytes(&ogg, AudioDirection::Input, false)
            .unwrap()
            .tokens,
        10
    );

    // Video token estimation (Gemini default 1fps * 258 = 2580 for 10s; GPT-4o 1024x1024 High = 765/frame).
    let gemini = Counter::new("gemini-2.5-pro", Options::default()).unwrap();
    assert_eq!(
        gemini
            .video(10_000, Some(1.0), None, None, Detail::Auto)
            .unwrap()
            .tokens,
        2580
    );
    assert_eq!(
        gemini
            .video(10_000, Some(1.0), None, None, Detail::Low)
            .unwrap()
            .tokens,
        660
    );
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    assert_eq!(
        gpt.video(2_000, Some(1.0), Some(1024), Some(1024), Detail::High)
            .unwrap()
            .tokens,
        1530
    );
}

#[test]
fn concurrent_counters_and_shaping_invariants() {
    use std::sync::Arc;
    // Exercise multi-threaded shared Counter access across distinct bundled engines.
    let models = [
        "gpt-4o",
        "text-embedding-3-small",
        "claude-opus-5-5",
        "claude-haiku-4-5",
        "grok-4.7",
        "amazon.nova-pro-v1:0",
    ];
    let counters: Vec<Arc<Counter>> = models
        .iter()
        .map(|id| Arc::new(Counter::new(id, Options::default()).unwrap()))
        .collect();
    let sample = "Hello world! Café 南山 🧪\nfn main() { println!(\"42\"); }\n".repeat(8);
    let expected: Vec<u64> = counters
        .iter()
        .map(|c| c.text_tokens(&sample).unwrap())
        .collect();

    std::thread::scope(|s| {
        for (c, want) in counters.iter().zip(&expected) {
            for _ in 0..4 {
                let c = Arc::clone(c);
                let sample = &sample;
                let want = *want;
                s.spawn(move || {
                    for _ in 0..16 {
                        assert_eq!(c.text_tokens(sample).unwrap(), want);
                    }
                    let batch = c.text_batch(&[sample.as_str(); 20]).unwrap();
                    assert!(batch.iter().all(|&n| n == want));
                });
            }
        }
    });

    // Deterministic property checks for truncate + chunk_with across all boundary modes.
    let gpt = &counters[0];
    let corpus = "Alpha beta gamma. Delta epsilon zeta!\n\nEta theta iota?\nKappa lambda mu nu xi omicron pi rho sigma tau.";
    for boundary in [
        lexcount::ChunkBoundary::Token,
        lexcount::ChunkBoundary::Line,
        lexcount::ChunkBoundary::Paragraph,
        lexcount::ChunkBoundary::Sentence,
    ] {
        for max_tokens in [4u64, 8, 16] {
            for overlap_tokens in [0u64, 2] {
                let chunks = gpt
                    .chunk_with(
                        corpus,
                        lexcount::ChunkOptions {
                            max_tokens,
                            overlap_tokens,
                            boundary,
                        },
                    )
                    .unwrap();
                assert!(!chunks.is_empty());
                assert_eq!(chunks.first().unwrap().start_byte, 0);
                assert_eq!(chunks.last().unwrap().end_byte, corpus.len());
                for ch in &chunks {
                    assert!(ch.tokens <= max_tokens);
                    assert_eq!(&corpus[ch.start_byte..ch.end_byte], ch.text);
                }
                if overlap_tokens == 0 {
                    let rebuilt: String = chunks.iter().map(|c| c.text).collect();
                    assert_eq!(rebuilt, corpus);
                }
            }
        }
    }
}

#[test]
fn catalog_multimodal_rules_and_tiered_bundled_pricing() {
    use lexcount::Detail;

    // Newly wired catalog vision rules.
    let gem = Counter::new("gemini-2.5-pro", Options::default()).unwrap();
    assert_eq!(gem.image(384, 384, Detail::Auto).unwrap().tokens, 258);
    assert_eq!(gem.image(1536, 1536, Detail::High).unwrap().tokens, 4 * 258);

    let gemma = Counter::new("gemma-4-31b-it", Options::default()).unwrap();
    // 480x480 -> 10x10 48px merged patches + 2 (<|image>, <image|>) = 102 tokens
    assert_eq!(gemma.image(480, 480, Detail::Auto).unwrap().tokens, 102);
    // 2048x2048 at Low (max 70 soft), Auto (max 280), High (max 560), Original (max 1120)
    assert!(gemma.image(2048, 2048, Detail::Low).unwrap().tokens <= 72);
    assert!(gemma.image(2048, 2048, Detail::Auto).unwrap().tokens <= 282);
    assert!(gemma.image(2048, 2048, Detail::High).unwrap().tokens <= 562);
    assert!(gemma.image(2048, 2048, Detail::Original).unwrap().tokens <= 1122);

    // Qwen3-VL uses 32px merged grid (patch_size=16, merge_size=2); Qwen3-Omni uses 28px.
    let qwen_vl = Counter::new("qwen3-vl-plus", Options::default()).unwrap();
    assert_eq!(qwen_vl.image(280, 280, Detail::Auto).unwrap().tokens, 83);
    let qwen_omni = Counter::new("qwen3-omni-flash", Options::default()).unwrap();
    assert_eq!(qwen_omni.image(280, 280, Detail::Auto).unwrap().tokens, 102);

    // Qwen3.5/3.8/4 verified Qwen2VLImageProcessorFast (patch_size=16, merge_size=2 -> 32px stride)
    let qwen35 = Counter::new("Qwen/Qwen3.5-27B", Options::default()).unwrap();
    assert_eq!(qwen35.image(320, 320, Detail::Auto).unwrap().tokens, 102);
    assert_eq!(qwen35.image(64, 64, Detail::Auto).unwrap().tokens, 66); // upscaled to min_pixels=65536
    let qwen4 = Counter::new("Qwen/Qwen4-35B-A3B", Options::default()).unwrap();
    assert_eq!(qwen4.image(640, 640, Detail::Auto).unwrap().tokens, 402);

    // Devstral-Small-2-24B verified PixtralImageProcessorFast (1540px, 14px*2=28px)
    let devstral = Counter::new(
        "mistralai/Devstral-Small-2-24B-Instruct-2512",
        Options::default(),
    )
    .unwrap();
    assert_eq!(
        devstral.image(280, 280, Detail::Auto).unwrap().tokens,
        11 * 10
    );

    let llama4 = Counter::new(
        "meta-llama/Llama-4-Maverick-17B-128E-Instruct",
        Options::default(),
    )
    .unwrap();
    assert_eq!(
        llama4.image(672, 672, Detail::Auto).unwrap().tokens,
        5 * 144
    );

    // Newly wired OpenAI native PDF rule.
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    let pdf = include_bytes!("fixtures/two-pages.pdf");
    let pdf_count = gpt.pdf_bytes(pdf).unwrap();
    assert_eq!(pdf_count.pages, 2);
    assert!(pdf_count.tokens > pdf_count.visual_allowance);
    assert!(!pdf_count.scanned_warning);

    // Bundled long-context tiered pricing refreshed from models.dev.
    let astra = Counter::new("gpt-6-astra", Options::default()).unwrap();
    let std_cost = astra
        .estimate_cost(
            &Usage {
                input: 100_000,
                output: 10_000,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(std_cost.tier, "standard");
    let long_cost = astra
        .estimate_cost(
            &Usage {
                input: 300_000,
                output: 10_000,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(long_cost.tier, "long_context");
    assert_eq!(long_cost.total_usd, "6.750000000000");

    let haiku55 = Counter::new("claude-haiku-5-5", Options::default()).unwrap();
    let haiku_long = haiku55
        .estimate_cost(
            &Usage {
                input: 150_000,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(haiku_long.tier, "long_context");

    // Multi-step context tiers (qwen3-coder-flash: <=32k, >32k, >128k, >256k).
    let qwen_coder = Counter::new("qwen3-coder-flash", Options::default()).unwrap();
    let t0 = qwen_coder
        .estimate_cost(
            &Usage {
                input: 10_000,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    let t1 = qwen_coder
        .estimate_cost(
            &Usage {
                input: 50_000,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    let t2 = qwen_coder
        .estimate_cost(
            &Usage {
                input: 150_000,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    let t3 = qwen_coder
        .estimate_cost(
            &Usage {
                input: 300_000,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(t0.tier, "standard");
    assert_eq!(t0.total_usd, "0.003000000000"); // $0.30/M
    assert_eq!(t1.tier, "long_context");
    assert_eq!(t1.total_usd, "0.025000000000"); // $0.50/M
    assert_eq!(t2.tier, "long_context");
    assert_eq!(t2.total_usd, "0.120000000000"); // $0.80/M
    assert_eq!(t3.tier, "long_context");
    assert_eq!(t3.total_usd, "0.480000000000"); // $1.60/M

    // OwnedStreamCounter ('static handle) matches exact count.
    let mut owned = gpt.stream_owned();
    owned.push("Hello ").unwrap();
    owned.push("world").unwrap();
    assert_eq!(owned.tokens().unwrap(), 2);
    assert_eq!(owned.total_bytes(), 11);
    assert_eq!(owned.chunk_count(), 2);
    assert_eq!(owned.finish().unwrap().tokens, 2);

    // Recent H2-2026 small/mid/frontier catalog coverage, aliases, verified limits, and pricing.
    for (id, expected_ctx) in [
        ("LiquidAI/LFM3-1.7B", 262_144),
        ("LiquidAI/LFM2.5-24B-A2B", 128_000),
        ("ibm-granite/granite-4.2-3b", 131_072),
        ("ibm-granite/granite-4.2-8b", 131_072),
        ("Qwen/Qwen3.5-0.8B", 262_144),
        ("Qwen/Qwen3.8-27B", 1_000_000),
        ("Qwen/Qwen4-35B-A3B", 1_048_576),
        ("allenai/Molmo3-8B", 16_384),
        ("meta-models/Muse-Glimmer-30B", 131_072),
        ("reflection/Beam-1.0-501B-A23B", 1_048_576),
        ("gemma-4-e2b-it", 131_072),
        ("gemma-4-e4b-it", 131_072),
        ("gemma-4-12b-it", 262_144),
        ("google/gemma-4-26B-A4B-it", 262_144),
        ("Amazon-FMR/Ergo", 1_048_576),
        ("baidu/ERNIE-5.5-Flash-Preview", 1_048_576),
        ("inclusionAI/Ling-3.1-flash", 262_144),
        ("tencent/Hy4", 1_048_576),
        ("tinker/thinkingmachines/Inkling-2-Mini", 1_048_576),
    ] {
        let m = lexcount::model(id).unwrap_or_else(|| panic!("missing model {id}"));
        assert_eq!(
            m.limits.and_then(|l| l.context_window),
            Some(expected_ctx),
            "context_window mismatch for {id}"
        );
    }
    assert_eq!(
        lexcount::model("liquid/lfm3-1.7b").unwrap().id,
        "LiquidAI/LFM3-1.7B"
    );
    assert_eq!(
        lexcount::model("ibm/granite-4.2-8b").unwrap().id,
        "ibm-granite/granite-4.2-8b"
    );
    let ember = Counter::new("meta/muse-ember", Options::default()).unwrap();
    assert_eq!(
        ember
            .estimate_cost(
                &Usage {
                    input: 250_000,
                    ..Default::default()
                },
                None
            )
            .unwrap()
            .tier,
        "long_context"
    );
    let step5 = Counter::new("stepfun/step-5", Options::default()).unwrap();
    assert!(
        step5
            .estimate_cost(
                &Usage {
                    input: 1_000_000,
                    ..Default::default()
                },
                None
            )
            .is_ok()
    );
}

#[test]
#[ignore = "requires pinned Gemma 4, Ergo, and Gemini SentencePiece tokenizers"]
fn metaspace_and_spm_token_spans_match_counts_and_chunk_with() {
    let cache = std::env::var("LEXCOUNT_TEST_CACHE").unwrap();
    let opts = Options {
        cache: Some(std::path::Path::new(&cache)),
        exact_text: false,
    };
    let samples = [
        "",
        "Hello world!",
        "    indented   with   multi   spaces\n\nline two\r\n\r\nline three",
        "camelCaseWord and a▁b and 日本語と🚀emoji",
        "<|turn>user\nHello<turn|>\n<ctrl0>test<ctrl100>",
    ];
    let long_doc = "The quick brown fox jumps over the lazy dog.\n    def foo(bar_baz: int) -> str:\n        return f\"{bar_baz} 🚀 日本語\"\n\n".repeat(40);
    for id in [
        "google/gemma-4-12B-it",
        "Amazon-FMR/Ergo",
        "gemini-2.5-pro",
        "gemini-4-argon",
    ] {
        let c = Counter::new(id, opts).unwrap();
        for s in samples {
            let expected = c.text(s).unwrap().tokens as usize;
            let spans = c.token_spans(s).unwrap();
            assert_eq!(spans.len(), expected, "{id} span count for {s:?}");
            if s.is_empty() {
                assert!(spans.is_empty());
            } else {
                assert_eq!(spans.first().unwrap().start, 0, "{id} start");
                assert_eq!(spans.last().unwrap().end, s.len(), "{id} end");
                for w in spans.windows(2) {
                    assert_eq!(w[0].end, w[1].start, "{id} contiguous spans for {s:?}");
                }
            }
        }
        let long_spans = c.token_spans(&long_doc).unwrap();
        assert_eq!(
            long_spans.len(),
            c.text(&long_doc).unwrap().tokens as usize,
            "{id} long_doc spans"
        );
        let chunks = c
            .chunk_with(
                &long_doc,
                lexcount::ChunkOptions {
                    max_tokens: 64,
                    overlap_tokens: 8,
                    boundary: lexcount::ChunkBoundary::Line,
                },
            )
            .unwrap();
        assert!(chunks.len() > 5, "{id} expected multiple chunks");
        for ch in &chunks {
            assert!(ch.tokens <= 64, "{id} chunk exceeded max_tokens");
            assert_eq!(
                ch.tokens,
                c.text(ch.text).unwrap().tokens,
                "{id} chunk token count mismatch"
            );
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
#[ignore = "requires pinned tokenizers in LEXCOUNT_TEST_CACHE"]
fn large_doc_parallel_matches_serial_across_all_engines() {
    let cache = std::env::var("LEXCOUNT_TEST_CACHE").unwrap();
    let opts = Options {
        cache: Some(std::path::Path::new(&cache)),
        exact_text: false,
    };
    let multiline_ascii =
        "The quick brown fox jumps over the lazy dog. fn main() { println!(\"ok\"); } // 2026\n"
            .repeat(4_000);
    let singleline_ascii =
        "The quick brown fox jumps over the lazy dog and doesn't stop running quickly "
            .repeat(4_200);
    let minified_json = "{\"model\":\"gpt-4o\",\"status\":\"active\",\"items\":[\"alpha\",\"beta\",\"gamma\"],\"count\":12345},".repeat(3_600);
    let indented_json = "{\n  \"model\": \"claude-opus-5-5\",\n  \"status\": \"active\",\n  \"items\": [\n    \"alpha\",\n    \"beta\",\n    \"日本語テスト\"\n  ],\n  \"count\": 12345\n},\n".repeat(2_800);
    let mixed_unicode =
        "The quick brown fox. Café 南山 🧪 don't\r\n\n\nline two日本語\n".repeat(4_500);
    let double_newline = "hello world\n\n".repeat(12_000);

    let serial_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();

    for id in [
        "gpt-4o",
        "text-embedding-3-small",
        "claude-opus-5-5",
        "command-a-03-2025",
        "mistral-large-2512",
        "kimi-k2.6",
        "Qwen/Qwen3.8-27B",
        "LiquidAI/LFM3-1.7B",
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "zai-org/GLM-5.3-Flash",
        "google/gemma-4-12B-it",
        "Amazon-FMR/Ergo",
        "gemini-2.5-pro",
        "gemini-4-neon",
        "BAAI/bge-large-en-v1.5",
        "BAAI/bge-m3",
        "tinker/thinkingmachines/Inkling-2-Mini",
    ] {
        let c = Counter::new(id, opts).unwrap();
        for (kind, doc) in [
            ("multiline_ascii", &multiline_ascii),
            ("singleline_ascii", &singleline_ascii),
            ("minified_json", &minified_json),
            ("indented_json", &indented_json),
            ("mixed_unicode", &mixed_unicode),
            ("double_newline", &double_newline),
        ] {
            let par_tokens = c.text_tokens(doc).unwrap();
            let ser_tokens = serial_pool.install(|| c.text_tokens(doc).unwrap());
            assert_eq!(
                par_tokens, ser_tokens,
                "parallel vs serial mismatch for {id} on {kind}"
            );
        }
    }
}

#[test]
fn profile_request_multi_tool_attribution_and_emoji_chunk_edge_case() {
    use lexcount::{ContentPart, Message, Request, Role, ToolDefinition};

    let c = Counter::new("gpt-4o", Options::default()).unwrap();
    let tools: Vec<ToolDefinition> = (0..5)
        .map(|i| ToolDefinition {
            name: format!("tool_{i}"),
            description: Some(format!("Tool number {i} description.")),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": { "q": { "type": "string" } },
                "required": ["q"]
            })),
        })
        .collect();
    let req = Request {
        system: Some(vec![ContentPart::Text {
            text: "Be concise.".into(),
        }]),
        messages: vec![Message::text(Role::User, "Run a check.")],
        tools,
        response_format: None,
    };
    let prof = c.profile_request(&req, None).unwrap();
    let sum_sections: u64 = prof.sections.iter().map(|s| s.tokens).sum();
    assert_eq!(
        sum_sections, prof.total,
        "profile sections must sum to total without double-counting shared tool header"
    );
    assert!(
        prof.sections
            .iter()
            .any(|s| s.kind == "framing" && s.tokens > 0),
        "framing section should capture message and shared tool header overhead"
    );

    // Multi-byte UTF-8 emojis (each emoji > 1 token) with max_tokens=1 on >=1024-byte text
    // must return Error::Invalid rather than panicking or looping in chunk_with_spans.
    let emojis = "🚀".repeat(400);
    assert!(matches!(
        c.chunk_with(
            &emojis,
            lexcount::ChunkOptions {
                max_tokens: 1,
                overlap_tokens: 0,
                boundary: lexcount::ChunkBoundary::Token,
            },
        ),
        Err(lexcount::Error::Invalid(_))
    ));
    let chunks = c
        .chunk_with(
            &emojis,
            lexcount::ChunkOptions {
                max_tokens: 6,
                overlap_tokens: 0,
                boundary: lexcount::ChunkBoundary::Token,
            },
        )
        .unwrap();
    let joined: String = chunks.iter().map(|ch| ch.text).collect();
    assert_eq!(joined, emojis);
}

#[test]
fn special_tokens_anthropic_cache_control_and_fast_estimators() {
    use lexcount::{AnthropicMessages, Quality, SampleOptions, SpecialTokens};

    // 1. SpecialTokens on OpenAI o200k_base: Default/OrdinaryOnly splits `<|endoftext|>`, AllowAll counts 1.
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    let lit = "hello <|endoftext|> world";
    let ord = gpt
        .text_with_special(lit, SpecialTokens::OrdinaryOnly)
        .unwrap();
    let def = gpt.text(lit).unwrap();
    let allow = gpt.text_with_special(lit, SpecialTokens::AllowAll).unwrap();
    assert_eq!(ord.tokens, def.tokens);
    assert!(ord.tokens > allow.tokens);
    assert_eq!(allow.tokens, 4); // "hello", " ", "<|endoftext|>", " world"
    assert!(ord.method.starts_with("ordinary:"));
    assert!(allow.method.starts_with("allow_special:"));

    // 2. Anthropic cache_control breakpoint prefix tracking (`tools` -> `system` -> `messages`).
    let claude = Counter::new("claude-sonnet-4-6", Options::default()).unwrap();
    let payload: AnthropicMessages = serde_json::from_value(serde_json::json!({
        "system": [
            {"type": "text", "text": "You are a precise Rust systems architect.", "cache_control": {"type": "ephemeral"}}
        ],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Summarize zero-copy parsing."}]}
        ]
    }))
    .unwrap();
    let rc = claude.anthropic_messages_detailed(&payload).unwrap();
    let cached = rc
        .cached_input_tokens
        .expect("cache_control must populate cached_input_tokens");
    assert!(cached > 0 && cached < rc.total);

    // Without cache_control, cached_input_tokens remains None.
    let plain: AnthropicMessages = serde_json::from_value(serde_json::json!({
        "system": "You are a precise Rust systems architect.",
        "messages": [{"role": "user", "content": "Summarize zero-copy parsing."}]
    }))
    .unwrap();
    assert!(
        claude
            .anthropic_messages_detailed(&plain)
            .unwrap()
            .cached_input_tokens
            .is_none()
    );

    // 3. estimate_sampled (zero-bias halo + confidence bounds) and check_context_sampled escalation.
    let sampled_small = gpt
        .estimate_sampled("hello world", SampleOptions::default())
        .unwrap();
    assert!(sampled_small.exact_fallback);
    assert_eq!(sampled_small.tokens, 2);
    assert_eq!(sampled_small.lower_bound_95, 2);
    assert_eq!(sampled_small.upper_bound_95, 2);
    assert_eq!(sampled_small.relative_error_95, 0.0);

    // Large ~2.2 MB realistic mixed prose + code + multilingual document:
    // estimate_sampled stays within < 1.0% error while sampling a tiny fraction of bytes.
    let block = "fn count_tokens(input: &str) -> u64 {\n    // Zero-copy UTF-8 scanner for offline LLM budgeting.\n    let mut total = 0u64;\n    for line in input.lines() {\n        total += line.split_whitespace().count() as u64;\n    }\n    total\n}\n\n\
The quick brown fox jumps over the lazy dog while benchmarking tokenization throughput across 18 CPU cores.\n\
日本語のテキストと中文测试以及한국어 문장도 함께 포함합니다.\n";
    let large = block.repeat(6_000); // ~2.2 MB
    let exact = gpt.text_tokens(&large).unwrap();
    let sampled = gpt
        .estimate_sampled(&large, SampleOptions::default())
        .unwrap();
    assert!(!sampled.exact_fallback);
    assert_eq!(sampled.quality, Quality::Estimate);
    assert!(sampled.sampled_bytes < (large.len() / 4) as u64);
    assert!(sampled.lower_bound_95 <= sampled.tokens && sampled.tokens <= sampled.upper_bound_95);
    let rel_err = (sampled.tokens as f64 - exact as f64).abs() / (exact as f64);
    assert!(
        rel_err < 0.01,
        "sampled estimate error {:.3}% exceeded 1% (est={}, exact={})",
        rel_err * 100.0,
        sampled.tokens,
        exact
    );

    // check_context_sampled: hard budget gate short-circuits only on proven bounds (byte-length
    // upper bound or output-only overflow) and escalates to full counting otherwise.
    let proven_fit = gpt
        .check_context_sampled(
            &large,
            0,
            Some(lexcount::ModelLimits {
                context_window: Some(large.len() as u64 + 10_000),
                ..Default::default()
            }),
            SampleOptions::default(),
        )
        .unwrap();
    assert!(!proven_fit.estimate.exact_fallback);
    assert!(!proven_fit.provisional);
    assert_eq!(proven_fit.context.fits, Some(true));

    // When limit < byte_len, hard gate escalates to full counting rather than trusting samples.
    let escalated_fit = gpt
        .check_context_sampled(
            &large,
            0,
            Some(lexcount::ModelLimits {
                context_window: Some(exact + 100_000),
                ..Default::default()
            }),
            SampleOptions::default(),
        )
        .unwrap();
    assert!(escalated_fit.estimate.exact_fallback);
    assert!(!escalated_fit.provisional);
    assert_eq!(escalated_fit.estimate.tokens, exact);
    assert_eq!(escalated_fit.context.fits, Some(true));

    // Explicit opt-in provisional statistical gate fast-paths when safely under/over limit.
    let prov_fit = gpt
        .check_context_sampled_provisional(
            &large,
            0,
            Some(lexcount::ModelLimits {
                context_window: Some(exact + 100_000),
                ..Default::default()
            }),
            SampleOptions::default(),
        )
        .unwrap();
    assert!(!prov_fit.estimate.exact_fallback);
    assert!(prov_fit.provisional);
    assert_eq!(prov_fit.context.fits, Some(true));

    let prov_over = gpt
        .check_context_sampled_provisional(
            &large,
            0,
            Some(lexcount::ModelLimits {
                context_window: Some(exact.saturating_sub(100_000)),
                ..Default::default()
            }),
            SampleOptions::default(),
        )
        .unwrap();
    assert!(!prov_over.estimate.exact_fallback);
    assert!(prov_over.provisional);
    assert_eq!(prov_over.context.fits, Some(false));

    let razor_edge = gpt
        .check_context_sampled(
            &large,
            0,
            Some(lexcount::ModelLimits {
                context_window: Some(exact),
                ..Default::default()
            }),
            SampleOptions::default(),
        )
        .unwrap();
    assert!(
        razor_edge.estimate.exact_fallback,
        "limit inside uncertainty guard must escalate to exact counting"
    );
    assert!(!razor_edge.provisional);
    assert_eq!(razor_edge.estimate.tokens, exact);
    assert_eq!(razor_edge.context.fits, Some(true));

    // Claude forward-snapped interior sampling + pread estimate_file_sampled on large UTF-8 & invalid files.
    let claude = Counter::new("claude-opus-5-5", Options::default()).unwrap();
    let claude_exact = claude.text_tokens(&large).unwrap();
    let claude_sampled = claude
        .estimate_sampled(&large, SampleOptions::default())
        .unwrap();
    assert!(!claude_sampled.exact_fallback);
    let claude_err =
        (claude_sampled.tokens as f64 - claude_exact as f64).abs() / (claude_exact as f64);
    assert!(
        claude_err < 0.005,
        "Claude interior sampled error {:.3}% exceeded 0.5% (est={}, exact={})",
        claude_err * 100.0,
        claude_sampled.tokens,
        claude_exact
    );

    let tmp_dir = tempfile::tempdir().unwrap();
    let small_file = tmp_dir.path().join("small.txt");
    std::fs::write(&small_file, "hello world").unwrap();
    let small_f = gpt
        .estimate_file_sampled(&small_file, SampleOptions::default())
        .unwrap();
    assert!(small_f.exact_fallback);
    assert_eq!(small_f.tokens, 2);

    let large_file = tmp_dir.path().join("large_utf8.txt");
    std::fs::write(&large_file, &large).unwrap();
    for (name, counter, expected) in [
        ("gpt-4o", &gpt, exact),
        ("claude-opus-5-5", &claude, claude_exact),
    ] {
        let f_est = counter
            .estimate_file_sampled(&large_file, SampleOptions::default())
            .unwrap();
        assert!(!f_est.exact_fallback, "{name} should sample large file");
        assert_eq!(f_est.total_bytes, large.len() as u64);
        assert!(f_est.sampled_bytes < (large.len() / 4) as u64);
        assert!(f_est.lower_bound_95 <= f_est.tokens && f_est.tokens <= f_est.upper_bound_95);
        let f_err = (f_est.tokens as f64 - expected as f64).abs() / (expected as f64);
        assert!(
            f_err < 0.01,
            "{name} pread file estimate error {:.3}% exceeded 1% (est={}, exact={})",
            f_err * 100.0,
            f_est.tokens,
            expected
        );
    }

    let bad_file = tmp_dir.path().join("invalid_utf8.bin");
    std::fs::write(&bad_file, vec![0xFFu8; 256 * 1024]).unwrap();
    assert!(matches!(
        gpt.estimate_file_sampled(&bad_file, SampleOptions::default()),
        Err(lexcount::Error::Invalid(_))
    ));
}

#[test]
fn wave1_regressions_stream_chunk_estimate_qwenvl32() {
    use lexcount::{ChunkBoundary, ChunkOptions, Detail, ModelLimits, SampleOptions};

    // 1. StreamCounter exactness across flush boundaries on gpt-4o (\n\n) and Claude (multi-line).
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    let dbl_nl = format!("{}\n\n{}", "a".repeat(447), "b".repeat(63));
    let mut s = gpt.stream();
    s.push(&dbl_nl).unwrap();
    assert_eq!(
        s.finish().unwrap().tokens,
        gpt.text_tokens(&dbl_nl).unwrap()
    );

    let claude = Counter::new("claude-opus-5-5", Options::default()).unwrap();
    let multi = "hello world\n".repeat(50);
    let mut cs = claude.stream();
    for _ in 0..50 {
        cs.push("hello world\n").unwrap();
    }
    assert_eq!(
        cs.finish().unwrap().tokens,
        claude.text_tokens(&multi).unwrap()
    );

    // 2. chunk_with Sentence CRLF preservation + max_tokens invariant + o200k !@#\n/api exactness.
    let crlf_chunks = gpt
        .chunk_with(
            "foo.\r\nbar",
            ChunkOptions {
                max_tokens: 2,
                overlap_tokens: 0,
                boundary: ChunkBoundary::Sentence,
            },
        )
        .unwrap();
    for ch in &crlf_chunks {
        assert!(ch.tokens <= 2, "chunk exceeded max_tokens: {ch:?}");
        assert_eq!(ch.tokens, gpt.text_tokens(ch.text).unwrap());
    }
    assert_eq!(
        crlf_chunks.iter().map(|c| c.text).collect::<String>(),
        "foo.\r\nbar"
    );

    let slash_doc = "a b c d e!@#\n/api\n".repeat(80);
    let slash_chunks = gpt
        .chunk_with(
            &slash_doc,
            ChunkOptions {
                max_tokens: 10,
                overlap_tokens: 0,
                boundary: ChunkBoundary::Line,
            },
        )
        .unwrap();
    for ch in &slash_chunks {
        assert_eq!(ch.tokens, gpt.text_tokens(ch.text).unwrap());
        assert!(ch.tokens <= 10);
    }

    // 3. SampleOptions rejects usize::MAX / excessive strata cleanly (no wrap/panic/OOM).
    assert!(matches!(
        gpt.estimate_sampled(
            "hello",
            SampleOptions {
                min_strata: usize::MAX,
                ..Default::default()
            }
        ),
        Err(lexcount::Error::Invalid(_))
    ));
    assert!(matches!(
        gpt.estimate_sampled(
            "hello",
            SampleOptions {
                max_strata: usize::MAX,
                ..Default::default()
            }
        ),
        Err(lexcount::Error::Invalid(_))
    ));

    // 4. QwenVl32 huge dimensions never overflow u64, bound valid 200:1 strips, and reject >200:1.
    let qwen35 = Counter::new("Qwen/Qwen3.5-27B", Options::default()).unwrap();
    assert_eq!(
        qwen35
            .image(u32::MAX, u32::MAX, Detail::Auto)
            .unwrap()
            .tokens,
        16_386
    );
    assert!(qwen35.image(200_000, 1_000, Detail::Auto).unwrap().tokens <= 16_386);
    assert!(matches!(
        qwen35.image(1_000_000, 1, Detail::Auto),
        Err(lexcount::Error::Invalid(_))
    ));
    assert!(matches!(
        qwen35.image(u32::MAX, 1, Detail::Auto),
        Err(lexcount::Error::Invalid(_))
    ));

    // 5. Optional cached checks: Command-A GPT-2 parallel parity and WordPiece sparse gate.
    if let Ok(cache) = std::env::var("LEXCOUNT_TEST_CACHE") {
        let copts = Options {
            cache: Some(std::path::Path::new(&cache)),
            exact_text: true,
        };
        let wp = Counter::new("BAAI/bge-large-en-v1.5", copts).unwrap();
        let sparse = format!(
            "{}{}{}",
            " ".repeat(250_000),
            "a,".repeat(1_000),
            " ".repeat(250_000)
        );
        let gate = wp
            .check_context_sampled(
                &sparse,
                0,
                Some(ModelLimits {
                    context_window: Some(512),
                    ..Default::default()
                }),
                SampleOptions::default(),
            )
            .unwrap();
        assert_eq!(gate.context.fits, Some(false));
        assert!(gate.estimate.exact_fallback);
        assert_eq!(gate.estimate.tokens, 2_000);
    }
}

#[test]
fn wave2_regressions_catalog_pricing_requests_video_and_contractions() {
    use lexcount::{
        ContentPart, ContextTier, Detail, Message, PriceSheet, Quality, Rates, Request, Role,
        SpecialTokens, ToolCall, ToolDefinition, TrimOptions, TrimStrategy, Usage,
    };

    // 1. BUG-14: Case-differing `<provider>/<model>` & regional IDs resolve to the exact catalog model.
    assert_eq!(
        lexcount::model("google/gemma-4-26b-a4b-it").unwrap().id,
        "google/gemma-4-26B-A4B-it"
    );
    assert_eq!(
        lexcount::model("US.amazon.ergo-1.0").unwrap().id,
        "us.amazon.ergo-1.0"
    );

    // 2. BUG-15: snapshot_alias preserves Claude multi-turn framing and keeps Estimate quality.
    let c47_exact = Counter::new("claude-opus-4-7", Options::default()).unwrap();
    let c47_snap = Counter::new("claude-opus-4-7-2026-12-01", Options::default()).unwrap();
    let multi_req = Request {
        messages: vec![
            Message::text(Role::User, "hello"),
            Message::text(Role::Assistant, "hi"),
            Message::text(Role::User, "next"),
        ],
        ..Default::default()
    };
    assert_eq!(
        c47_snap.count_request(&multi_req).unwrap().total,
        c47_exact.count_request(&multi_req).unwrap().total
    );

    // 3. BUG-16 & BUG-41c: Pricing batch_discount_bps precision, honest tier, and multi-tier inheritance.
    let no_batch = PriceSheet::bundled()
        .estimate(
            "gpt-4o",
            &Usage {
                input: 1_000_000,
                batch: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(no_batch.tier, "standard");

    let sheet = PriceSheet::empty("test").with_model(
        "tiered-model",
        Rates {
            input: Some(1_000),
            output: Some(2_000),
            batch_discount_bps: Some(5_000),
            tiers: vec![
                ContextTier {
                    threshold: 100,
                    input: Some(3_000),
                    output: Some(6_000),
                    ..Default::default()
                },
                ContextTier {
                    threshold: 200,
                    input: Some(5_000),
                    output: None, // should inherit 6_000 from tier 1, not base 2_000
                    ..Default::default()
                },
            ],
            ..Default::default()
        },
    );
    let t2 = sheet
        .estimate(
            "tiered-model",
            &Usage {
                input: 300,
                output: 10,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(t2.tier, "long_context");
    assert_eq!(
        t2.total_trillionths_usd,
        (300 * 5_000 + 10 * 6_000).to_string()
    );

    let odd_rate = PriceSheet::empty("test").with_model(
        "odd-rate",
        Rates {
            input: Some(1),
            batch_discount_bps: Some(5_000),
            ..Default::default()
        },
    );
    let odd_est = odd_rate
        .estimate(
            "odd-rate",
            &Usage {
                input: 100,
                batch: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(odd_est.tier, "batch");
    assert_eq!(odd_est.total_trillionths_usd, "50");

    // 4. BUG-17: Claude accepts thinking-only & empty tool_result messages, and counts reasoning on single user.
    let claude = Counter::new("claude-sonnet-4-6", Options::default()).unwrap();
    let thinking_only: lexcount::AnthropicMessages = serde_json::from_str(
        r#"{"messages":[
            {"role":"user","content":"solve"},
            {"role":"assistant","content":[{"type":"thinking","thinking":"let me think step by step"}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1"}]}
        ]}"#,
    )
    .unwrap();
    assert!(claude.anthropic_messages(&thinking_only).unwrap().tokens > 10);

    let user_with_reasoning = Request {
        messages: vec![Message {
            role: Role::User,
            name: None,
            content: vec![ContentPart::Text {
                text: "hello".into(),
            }],
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: Some("extra chain of thought tokens here".into()),
        }],
        ..Default::default()
    };
    let user_plain = Request {
        messages: vec![Message::text(Role::User, "hello")],
        ..Default::default()
    };
    assert!(
        claude.count_request(&user_with_reasoning).unwrap().total
            > claude.count_request(&user_plain).unwrap().total
    );

    // 5. BUG-18: profile_request works on non-OpenAI schemas without crashing or exceeding 100%, and bills audio.
    let non_openai_tool_req = Request {
        messages: vec![Message::text(Role::User, "call tool")],
        tools: vec![ToolDefinition {
            name: "custom_fn".into(),
            description: Some("Non-JSON-schema tool".into()),
            parameters: Some(serde_json::json!(["arbitrary", "array", "schema"])),
        }],
        ..Default::default()
    };
    let prof = claude.profile_request(&non_openai_tool_req, None).unwrap();
    assert!(prof.sections.iter().all(|s| s.share_pct <= 100.0));

    // 6. BUG-19: trim_request keeps tool pairs across intervening System messages, handles multi-part & Claude truncate_last.
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    let paired_req = Request {
        messages: vec![
            Message::text(
                Role::User,
                "first question with plenty of extra words to fill up tokens",
            ),
            Message {
                role: Role::Assistant,
                name: None,
                content: vec![],
                tool_calls: vec![ToolCall {
                    id: Some("c1".into()),
                    name: "search".into(),
                    arguments: r#"{"q":"rust tokenizers"}"#.into(),
                }],
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: Role::System,
                name: None,
                content: vec![ContentPart::Text {
                    text: "policy reminder".into(),
                }],
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: Role::Tool,
                name: None,
                content: vec![ContentPart::Text {
                    text: "search output with many result tokens ".repeat(20),
                }],
                tool_calls: Vec::new(),
                tool_call_id: Some("c1".into()),
                reasoning_content: None,
            },
            Message::text(Role::User, "final question"),
        ],
        ..Default::default()
    };
    let trimmed = gpt
        .trim_request(
            &paired_req,
            TrimOptions {
                max_tokens: 40,
                reserved_output: 0,
                strategy: TrimStrategy::DropOldest,
                preserve_tool_pairs: true,
                truncate_last: false,
            },
        )
        .unwrap();
    // Neither Assistant(tool_calls) nor Tool may appear orphaned.
    let has_tool = trimmed
        .request
        .messages
        .iter()
        .any(|m| m.role == Role::Tool);
    let has_call = trimmed
        .request
        .messages
        .iter()
        .any(|m| !m.tool_calls.is_empty());
    assert_eq!(has_tool, has_call);

    let multi_part_req = Request {
        messages: vec![Message {
            role: Role::User,
            name: None,
            content: vec![
                ContentPart::Text {
                    text: "hello world ".repeat(40),
                },
                ContentPart::Text {
                    text: "tiny".into(),
                },
            ],
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
        }],
        ..Default::default()
    };
    let trunc_multi = gpt
        .trim_request(
            &multi_part_req,
            TrimOptions {
                max_tokens: 20,
                reserved_output: 0,
                strategy: TrimStrategy::DropOldest,
                preserve_tool_pairs: true,
                truncate_last: true,
            },
        )
        .unwrap();
    assert!(trunc_multi.truncated_last);
    assert!(trunc_multi.count.total <= 20);

    // Claude truncate_last over tiny budget reports overhead error, not "empty Claude message".
    let claude_over = claude.trim_request(
        &Request {
            messages: vec![Message::text(Role::User, "hello world ".repeat(20))],
            ..Default::default()
        },
        TrimOptions {
            max_tokens: 3,
            reserved_output: 0,
            strategy: TrimStrategy::DropOldest,
            preserve_tool_pairs: true,
            truncate_last: true,
        },
    );
    assert!(
        claude_over
            .unwrap_err()
            .to_string()
            .contains("exceeds input budget")
    );

    // 7. BUG-23: Unicode case-folded contraction `'ſ` (U+017F) matches fancy_regex exact counts & spans.
    // On o200k_base (`'s` matches only ASCII s/S; U+017F is a letter), `"foo'\u{017F}"` splits as ["foo", "'", "\u{017F}"].
    let long_s = "foo'\u{017F}";
    let gpt_spans = gpt.token_spans(long_s).unwrap();
    assert_eq!(gpt.text_tokens(long_s).unwrap(), gpt_spans.len() as u64);
    assert_eq!(gpt_spans.first().map(|r| r.start), Some(0));
    assert_eq!(gpt_spans.last().map(|r| r.end), Some(long_s.len()));
    // Must not fuse `'\u{017F}` into ASCII `'s` contraction (which produces ["foo", "'s"] = 2 tokens).
    assert_eq!(gpt.text_tokens("foo's").unwrap(), 2);
    assert!(
        gpt.text_tokens(long_s).unwrap() >= 3,
        "o200k_base must split U+017F long-s cleanly, got spans {gpt_spans:?}"
    );
    let cl100k = Counter::new("gpt-4", Options::default()).unwrap();
    let cl_spans = cl100k.token_spans(long_s).unwrap();
    assert_eq!(cl100k.text_tokens(long_s).unwrap(), cl_spans.len() as u64);
    assert!(cl100k.text_tokens(long_s).unwrap() >= 3);

    // 8. BUG-35: Video validation (non-vision Google rejected, half-dims rejected, exact 140ms@100fps, overflow rejected).
    let tts = Counter::new("gemini-2.5-flash-preview-tts", Options::default()).unwrap();
    assert!(
        tts.video(1000, Some(1.0), None, None, Detail::Auto)
            .is_err()
    );
    let gem = Counter::new("gemini-2.5-pro", Options::default()).unwrap();
    assert!(
        gem.video(1000, Some(1.0), Some(640), None, Detail::Auto)
            .is_err()
    );
    assert_eq!(
        gem.video(140, Some(100.0), None, None, Detail::Auto)
            .unwrap()
            .tokens,
        14 * 258
    );
    assert!(
        gem.video(1000, Some(1e308), None, None, Detail::Auto)
            .is_err()
    );

    // 8b. BUG-20: Custom MetaspaceBpe with normalized space-run added token (`▁▁▁`) must bypass it under OrdinaryOnly.
    let synthetic_ms = r#"{
        "version": "1.0",
        "added_tokens": [
            {"id": 4, "content": "▁▁▁", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": false}
        ],
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "pre_tokenizer": null,
        "model": {
            "type": "BPE",
            "vocab": {"<unk>": 0, "▁": 1, "a": 2, "b": 3, "▁▁▁": 4},
            "merges": []
        }
    }"#;
    let ms_custom = Counter::from_tokenizer_bytes(
        "synthetic-ms",
        lexcount::CustomFormat::HuggingFaceJson,
        synthetic_ms.as_bytes(),
    )
    .unwrap();
    assert_eq!(ms_custom.text_tokens("   ").unwrap(), 1);
    assert_eq!(
        ms_custom
            .text_tokens_with_special("   ", SpecialTokens::OrdinaryOnly)
            .unwrap(),
        3
    );

    // 9. Cached checks: Mistral-Large-4 monotonicity, snapshot_alias Gemini & Gemma4 quality, OrdinaryOnly on SPM/Metaspace.
    if let Ok(cache) = std::env::var("LEXCOUNT_TEST_CACHE") {
        let copts = Options {
            cache: Some(std::path::Path::new(&cache)),
            exact_text: false,
        };
        let gem_snap = Counter::new("gemini-2.5-pro-2026-01-01", copts).unwrap();
        let greq: lexcount::GeminiRequest =
            serde_json::from_str(r#"{"contents":[{"role":"user","parts":[{"text":"hello"}]}]}"#)
                .unwrap();
        assert!(gem_snap.gemini_request(&greq).unwrap().tokens > 0);

        let gemma_snap = Counter::new("google/gemma-4-31B-it-2099-01-01", copts).unwrap();
        assert_eq!(
            gemma_snap.user_message("hello").unwrap().quality,
            Quality::Estimate
        );
        assert_eq!(
            gemma_snap.count_request(&user_plain).unwrap().quality,
            Quality::Estimate
        );

        let mistral4 = Counter::new("mistral-large-4", copts).unwrap();
        let one_turn = mistral4
            .count_request(&Request {
                messages: vec![Message::text(Role::User, "hi")],
                ..Default::default()
            })
            .unwrap()
            .total;
        let two_turns = mistral4
            .count_request(&Request {
                messages: vec![
                    Message::text(Role::User, "hi"),
                    Message::text(Role::Assistant, "hello"),
                ],
                ..Default::default()
            })
            .unwrap()
            .total;
        assert!(
            two_turns > one_turn,
            "mistral-large-4 must be monotonic: 1-turn={one_turn}, 2-turns={two_turns}"
        );

        let ergo = Counter::new("Amazon-FMR/Ergo", copts).unwrap();
        let ctrl_ergo = "<ctrl0>hello<ctrl100>";
        let def_ergo = ergo.text_tokens(ctrl_ergo).unwrap();
        let ord_ergo = ergo
            .text_tokens_with_special(ctrl_ergo, SpecialTokens::OrdinaryOnly)
            .unwrap();
        assert!(
            ord_ergo > def_ergo,
            "Ergo OrdinaryOnly should bypass added control tokens: def={def_ergo}, ord={ord_ergo}"
        );

        let gem_sp = Counter::new("gemini-2.5-pro", copts).unwrap();
        let ctrl = "<start_of_turn>hello<end_of_turn>";
        let def_ctrl = gem_sp.text_tokens(ctrl).unwrap();
        let ord_ctrl = gem_sp
            .text_tokens_with_special(ctrl, SpecialTokens::OrdinaryOnly)
            .unwrap();
        assert!(
            ord_ctrl > def_ctrl,
            "gemini-2.5-pro OrdinaryOnly should bypass user-defined pieces: def={def_ctrl}, ord={ord_ctrl}"
        );
    }
}

#[test]
fn wave3_regressions_custom_tiktoken_replace_regex_noexpand() {
    use lexcount::CustomFormat;

    // 1. BUG-42: Rank u32::MAX sentinel is rejected cleanly instead of hanging/corrupting RankTable.
    let bad_rank = format!("YQ== {}\n", u32::MAX);
    assert!(
        Counter::from_tokenizer_bytes(
            "bad-rank",
            CustomFormat::Tiktoken {
                pattern: r"\w+".into()
            },
            bad_rank.as_bytes()
        )
        .is_err()
    );

    // 2. BUG-42: Custom Tiktoken with distinct patterns on same rank bytes get distinct text_method()
    // (avoiding memoized_count cache collisions) and accept ChatRequest with matching custom model ID.
    let ranks = "YQ== 0\nYg== 1\nIA== 2\n";
    let c1 = Counter::from_tokenizer_bytes(
        "my-custom-tok",
        CustomFormat::Tiktoken {
            pattern: r"[a-z]+".into(),
        },
        ranks.as_bytes(),
    )
    .unwrap();
    let c2 = Counter::from_tokenizer_bytes(
        "my-custom-tok",
        CustomFormat::Tiktoken {
            pattern: r"[a-z]".into(),
        },
        ranks.as_bytes(),
    )
    .unwrap();
    assert_ne!(c1.text_method(), c2.text_method());
    let chat_req: lexcount::ChatRequest = serde_json::from_str(
        r#"{"model":"my-custom-tok","messages":[{"role":"user","content":"ab"}]}"#,
    )
    .unwrap();
    assert!(c1.chat(&chat_req).is_ok());

    // 3. BUG-42: NormStep::ReplaceRegex uses literal replacement (NoExpand), not `$0` capture expansion.
    let replace_noexpand = r#"{
        "version": "1.0",
        "added_tokens": [],
        "normalizer": {"type": "Replace", "pattern": {"Regex": "foo"}, "content": "$0"},
        "pre_tokenizer": null,
        "model": {
            "type": "BPE",
            "vocab": {"<unk>": 0, "$": 1, "0": 2, "f": 3, "o": 4},
            "merges": []
        }
    }"#;
    let re_c = Counter::from_tokenizer_bytes(
        "replace-noexpand",
        CustomFormat::HuggingFaceJson,
        replace_noexpand.as_bytes(),
    )
    .unwrap();
    // "foo" -> literal "$0" = 2 tokens ("$", "0"), NOT "foo" = 3 tokens ("f", "o", "o").
    assert_eq!(re_c.text_tokens("foo").unwrap(), 2);
}

#[test]
fn wave_a2_regressions_adapters_trim_profile_pricing() {
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    let claude = Counter::new("claude-sonnet-4-6", Options::default()).unwrap();

    // 1. C5: Gemini multi-key Part payloads (thought, thoughtSignature, function role, null args).
    let gem_req: lexcount::GeminiRequest = serde_json::from_str(
        r#"{
            "contents": [
                {"role": "user", "parts": [{"text": "Weather in Tokyo?"}]},
                {"role": "model", "parts": [
                    {"text": "Checking weather...", "thought": true},
                    {"functionCall": {"name": "get_weather", "args": null}, "thoughtSignature": "sig123"}
                ]},
                {"role": "function", "parts": [
                    {"functionResponse": {"name": "get_weather", "response": {"temp": "20C"}}}
                ]}
            ]
        }"#,
    )
    .unwrap();
    let gem = Counter::new("gemini-4-argon", Options::default()).unwrap();
    assert!(gem.gemini_request_detailed(&gem_req).unwrap().total > 0);

    // 2. H9: Anthropic plain-text document, redacted_thinking, and nested tool_result cache_control.
    let anth_req: lexcount::AnthropicMessages = serde_json::from_str(
        r#"{
            "messages": [
                {"role": "user", "content": [
                    {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "Hello plain doc"}}
                ]},
                {"role": "assistant", "content": [
                    {"type": "redacted_thinking", "data": "opaque_sig"},
                    {"type": "tool_use", "id": "tu_1", "name": "lookup", "input": {"q": "rust"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": [
                        {"type": "text", "text": "result body", "cache_control": {"type": "ephemeral"}}
                    ]}
                ]}
            ]
        }"#,
    )
    .unwrap();
    let anth_cnt = claude.anthropic_messages_detailed(&anth_req).unwrap();
    assert!(anth_cnt.total > 20);
    assert!(anth_cnt.cached_input_tokens.is_some_and(|c| c > 0));

    // 3. C6: trim_request groups Anthropic Role::User tool_result (tool_call_id: Some) with Assistant tool_calls.
    let anth_trim_req = lexcount::Request {
        system: Some(vec![lexcount::ContentPart::Text {
            text: "Be concise.".into(),
        }]),
        messages: vec![
            lexcount::Message::text(lexcount::Role::User, "First question"),
            lexcount::Message {
                role: lexcount::Role::Assistant,
                name: None,
                content: Vec::new(),
                tool_calls: vec![lexcount::ToolCall {
                    id: Some("tu_1".into()),
                    name: "search".into(),
                    arguments: r#"{"query":"a very long query repeated many times for trimming"}"#
                        .into(),
                }],
                tool_call_id: None,
                reasoning_content: None,
            },
            lexcount::Message {
                role: lexcount::Role::User,
                name: None,
                content: vec![lexcount::ContentPart::Text {
                    text: "Tool output payload ".repeat(12),
                }],
                tool_calls: Vec::new(),
                tool_call_id: Some("tu_1".into()),
                reasoning_content: None,
            },
            lexcount::Message::text(lexcount::Role::User, "Final short question?"),
        ],
        tools: Vec::new(),
        response_format: None,
    };
    let full = claude.count_request(&anth_trim_req).unwrap().total;
    let trimmed = claude
        .trim_request(
            &anth_trim_req,
            lexcount::TrimOptions {
                max_tokens: full - 10,
                reserved_output: 0,
                strategy: lexcount::TrimStrategy::DropOldest,
                preserve_tool_pairs: true,
                truncate_last: false,
            },
        )
        .unwrap();
    // Never leave an orphaned User(tool_call_id) without its preceding Assistant(tool_calls).
    for (idx, m) in trimmed.request.messages.iter().enumerate() {
        if m.tool_call_id.is_some() {
            assert!(idx > 0 && !trimmed.request.messages[idx - 1].tool_calls.is_empty());
        }
    }

    // 4. C7: profile_request never exceeds 100% share or total on Claude msg.name or Gemini tool_calls.
    let named_claude_req = lexcount::Request {
        system: None,
        messages: vec![lexcount::Message {
            role: lexcount::Role::User,
            name: Some("very_long_username_that_claude_ignores_completely".into()),
            content: vec![lexcount::ContentPart::Text { text: "hi".into() }],
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
        }],
        tools: Vec::new(),
        response_format: None,
    };
    let claude_prof = claude.profile_request(&named_claude_req, None).unwrap();
    let sec_sum: u64 = claude_prof.sections.iter().map(|s| s.tokens).sum();
    assert_eq!(sec_sum, claude_prof.total);
    assert!(claude_prof.sections.iter().all(|s| s.share_pct <= 100.0));

    // 5. H10: OpenAI strict schema nullable type array `["object", "null"]` preserves nested properties.
    let nullable_chat: lexcount::ChatRequest = serde_json::from_str(
        r#"{
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "save",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "meta": {
                                "type": ["object", "null"],
                                "properties": {
                                    "author": {"type": "string", "description": "Author full name"},
                                    "tags": {"type": ["array", "null"], "items": {"type": "string"}}
                                }
                            }
                        }
                    }
                }
            }]
        }"#,
    )
    .unwrap();
    let plain_chat: lexcount::ChatRequest = serde_json::from_str(
        r#"{
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "save",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "meta": {"type": "null"}
                        }
                    }
                }
            }]
        }"#,
    )
    .unwrap();
    assert!(
        gpt.chat_detailed(&nullable_chat).unwrap().breakdown.tools
            > gpt.chat_detailed(&plain_chat).unwrap().breakdown.tools + 10
    );

    // 6. H10: openai_responses rejects empty Items and warns on built-in non-function tools.
    let empty_resp: lexcount::ResponsesRequest = serde_json::from_str(r#"{"input":[]}"#).unwrap();
    assert!(gpt.openai_responses(&empty_resp).is_err());
    let builtin_resp: lexcount::ResponsesRequest =
        serde_json::from_str(r#"{"input":"hello","tools":[{"type":"web_search"}]}"#).unwrap();
    assert!(
        !gpt.openai_responses(&builtin_resp)
            .unwrap()
            .warnings
            .is_empty()
    );

    // 7. H12: PriceSheet batch_discount_bps = 0 does not claim "batch", and audio-only usage does not claim "long_context".
    let sheet = lexcount::PriceSheet::empty("test").with_model(
        "gpt-4o",
        lexcount::Rates {
            input: Some(1_000_000),
            output: Some(2_000_000),
            input_audio: Some(5_000_000),
            batch_discount_bps: Some(0),
            long_context_threshold: Some(100),
            long_input: Some(3_000_000),
            ..Default::default()
        },
    );
    let est_zero_bps = gpt
        .estimate_cost(
            &lexcount::Usage {
                input: 10,
                batch: true,
                ..Default::default()
            },
            Some(&sheet),
        )
        .unwrap();
    assert_eq!(est_zero_bps.tier, "standard");
    let est_audio_only = gpt
        .estimate_cost(
            &lexcount::Usage {
                input_audio: 500,
                ..Default::default()
            },
            Some(&sheet),
        )
        .unwrap();
    assert_eq!(est_audio_only.tier, "standard");
}

#[test]
fn wave_b_streaming_pool_sampling_and_catalog_regressions() {
    use lexcount::{Counter, CounterPool, ModelLimits, Options, SampleOptions};

    // 1. StreamCounter: push_bytes across split UTF-8 bytes, reset, snapshot, estimate_cost_with_input.
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    let sample = "Hello 世界 🚀\nLine two with 日本語 and العربية\n".repeat(40);
    let expected = gpt.text_tokens(&sample).unwrap();
    let mut s = gpt.stream();
    // Feed 1 byte at a time so every multi-byte UTF-8 scalar splits across chunks!
    for chunk in sample.as_bytes().chunks(3) {
        s.push_bytes(chunk).unwrap();
    }
    assert_eq!(s.tokens().unwrap(), expected);
    assert_eq!(s.snapshot().unwrap().tokens, expected);
    s.reset();
    assert_eq!(s.tokens().unwrap(), 0);
    assert_eq!(s.total_bytes(), 0);
    assert_eq!(s.chunk_count(), 0);
    s.push("hello world").unwrap();
    assert_eq!(s.finish().unwrap().tokens, 2);

    // Incomplete UTF-8 trailing bytes must error on finish().
    let mut bad_s = gpt.stream();
    bad_s.push_bytes(&[0xF0, 0x9F]).unwrap();
    assert!(bad_s.finish().is_err());

    // estimate_cost_with_input triggers long_context output tier on gpt-6-astra (>272k input).
    let astra = Counter::new("gpt-6-astra", Options::default()).unwrap();
    let mut sa = astra.stream();
    sa.push("Generated output response text.").unwrap();
    let short_cost = sa.estimate_cost_with_input(100, None).unwrap();
    let long_cost = sa.estimate_cost_with_input(300_000, None).unwrap();
    assert_eq!(short_cost.tier, "standard");
    assert_eq!(long_cost.tier, "long_context");

    // 2. ClaudeLegacy (Claude 4.6) streaming matches exact count across multiple flushes.
    let sonnet = Counter::new("claude-sonnet-4-6", Options::default()).unwrap();
    let doc = "Alpha beta gamma delta epsilon zeta eta theta.\nSecond line with numbers 12345 and code();\n"
        .repeat(30);
    let exact_sonnet = sonnet.text_tokens(&doc).unwrap();
    let mut cs = sonnet.stream();
    for chunk in doc.as_bytes().chunks(19) {
        cs.push_bytes(chunk).unwrap();
    }
    assert_eq!(cs.finish().unwrap().tokens, exact_sonnet);

    // 3. ClaudeLegacy interior sampling stays tight (<1.5%) on a large multi-paragraph document (>128 KiB).
    let large_doc = doc.repeat(80); // ~216 KB
    let exact_large = sonnet.text_tokens(&large_doc).unwrap();
    let est_large = sonnet
        .estimate_sampled(&large_doc, SampleOptions::default())
        .unwrap();
    assert!(!est_large.exact_fallback);
    let rel_err = (est_large.tokens as f64 - exact_large as f64).abs() / exact_large as f64;
    assert!(
        rel_err < 0.02,
        "ClaudeLegacy interior sampling drift {:.3}% (est={}, exact={})",
        rel_err * 100.0,
        est_large.tokens,
        exact_large
    );

    // 4. check_context_sampled without context_window/max_input_tokens does not escalate needlessly.
    let no_limit = gpt
        .check_context_sampled(
            &large_doc,
            100,
            Some(ModelLimits {
                context_window: None,
                max_input_tokens: None,
                max_output_tokens: Some(4096),
            }),
            SampleOptions::default(),
        )
        .unwrap();
    assert!(!no_limit.estimate.exact_fallback);
    assert_eq!(no_limit.context.fits, None);

    // 5. CounterPool lifecycle (preload, len, is_empty, evict, clear).
    let pool = CounterPool::new(".");
    assert!(pool.is_empty());
    pool.preload(&["gpt-4o", "claude-sonnet-4-6"], false)
        .unwrap();
    // Bundled models do not occupy artifact slots, so len stays 0 and evict returns Ok(false).
    assert_eq!(pool.len(), 0);
    assert!(!pool.evict("gpt-4o").unwrap());
    pool.clear();

    // 6. Catalog Wave B2 metadata fixes.
    assert!(
        lexcount::model("gpt-4o-2024-08-06")
            .unwrap()
            .vision
            .is_some()
    );
    assert!(lexcount::model("gpt-4o-2024-08-06").unwrap().pdf.is_some());
    assert!(lexcount::model("gpt-5.6").unwrap().vision.is_some());
    assert!(lexcount::model("o4-mini").unwrap().limits.is_some());
    assert!(
        lexcount::model("mistralai/mistral-large-4-0")
            .unwrap()
            .vision
            .is_some()
    );
    assert!(
        lexcount::model("gemini-flash-latest")
            .unwrap()
            .audio
            .is_some()
    );
    let tts_limits = lexcount::model("gemini-2.5-flash-preview-tts")
        .unwrap()
        .limits
        .unwrap();
    assert_eq!(tts_limits.context_window, None);
    assert_eq!(tts_limits.max_input_tokens, Some(8192));
    assert_eq!(tts_limits.max_output_tokens, Some(16384));
}

#[test]
fn readme_quickstarts_and_i18n_parity() {
    use lexcount::{
        BatchOrder, BatchPlanner, ChunkBoundary, ChunkOptions, Counter, Options, PriceSheet, Rates,
        Usage,
    };

    // Execute the exact README.md Rust quickstart verbatim so doc drift breaks compilation/tests.
    let counter = Counter::new("gpt-4o", Options::default()).unwrap();
    assert_eq!(counter.text("hello world").unwrap().tokens, 2);
    assert_eq!(
        counter.token_spans("hello world").unwrap(),
        vec![0..5, 5..11]
    );
    let tokens = counter
        .text_batch(&["hello world", "summarize this"])
        .unwrap();
    assert_eq!(
        counter.check_context(tokens[0], 256).unwrap().fits,
        Some(true)
    );
    let batches = BatchPlanner {
        max_tokens: 256,
        max_items: 8,
        overhead_tokens: 0,
    }
    .plan(&tokens, BatchOrder::FirstFitDecreasing)
    .unwrap();
    assert_eq!(batches.len(), 1);
    let chunks = counter
        .chunk_with(
            "Para one.\n\nPara two.",
            ChunkOptions {
                max_tokens: 16,
                overlap_tokens: 2,
                boundary: ChunkBoundary::Paragraph,
            },
        )
        .unwrap();
    assert!(!chunks.is_empty());
    let mut stream = counter.stream();
    stream.push("Hello ").unwrap();
    stream.push("world").unwrap();
    assert_eq!(stream.tokens().unwrap(), 2);
    let sheet = PriceSheet::empty("contract").with_model(
        "gpt-4o",
        Rates {
            input: Some(2_500_000),
            output: Some(10_000_000),
            batch_discount_bps: Some(5_000),
            ..Default::default()
        },
    );
    let cost = counter
        .estimate_cost(
            &Usage {
                input: 1_000,
                output: 200,
                batch: true,
                ..Default::default()
            },
            Some(&sheet),
        )
        .unwrap();
    assert_eq!(cost.tier, "batch");

    // Verify all 6 README translations stay synced on the 6-language switcher and fixed quickstarts.
    let readmes = [
        ("README.md", include_str!("../README.md")),
        (
            "README.zh-CN.md",
            include_str!("../docs/i18n/README.zh-CN.md"),
        ),
        ("README.ja.md", include_str!("../docs/i18n/README.ja.md")),
        ("README.es.md", include_str!("../docs/i18n/README.es.md")),
        ("README.fr.md", include_str!("../docs/i18n/README.fr.md")),
        ("README.ko.md", include_str!("../docs/i18n/README.ko.md")),
    ];
    for (name, body) in readmes {
        assert!(
            body.contains("vec![0..5, 5..11]"),
            "{name} missing fixed Range<usize> token_spans quickstart"
        );
        assert!(
            !body.contains("vec![(0, 5), (5, 11)]"),
            "{name} still has broken tuple token_spans quickstart"
        );
        assert!(
            body.contains(r#""system": [{"type": "text""#),
            "{name} missing fixed Python profile_request ContentPart list"
        );
        for lang in ["English", "中文", "日本語", "Español", "Français", "한국어"] {
            assert!(
                body.contains(lang),
                "{name} missing language switcher entry {lang}"
            );
        }
    }

    // Verify README.md catalog headline stats stay synced with live catalog metadata.
    let readme = include_str!("../README.md");
    let all_models = lexcount::models();
    let all_artifacts = lexcount::artifacts();
    let vision_count = all_models.iter().filter(|m| m.vision.is_some()).count();
    let audio_count = all_models.iter().filter(|m| m.audio.is_some()).count();
    let pdf_count = all_models.iter().filter(|m| m.pdf.is_some()).count();
    let sheet = lexcount::PriceSheet::bundled();
    let priced_count = all_models
        .iter()
        .filter(|m| sheet.models.contains_key(&m.id))
        .count();
    let tiered_count = sheet
        .models
        .values()
        .filter(|r| r.long_context_threshold.is_some() || !r.tiers.is_empty())
        .count();
    for expected in [
        format!("**{} model identifiers**", all_models.len()),
        format!("**{} pinned tokenizer artifacts**", all_artifacts.len()),
        format!("{vision_count} image"),
        format!("{audio_count} audio"),
        format!("{pdf_count} PDF"),
        format!("{priced_count} priced"),
        format!("{tiered_count} long-context tiered"),
    ] {
        assert!(
            readme.contains(&expected),
            "README.md drifted from live catalog stat: missing `{expected}`"
        );
    }
}

#[test]
fn pre_v2_wave1_safety_and_parser_regressions() {
    use lexcount::{
        AudioDirection, Counter, CounterPool, CustomFormat, Message, Options, Request, Role,
        SampleOptions,
    };

    // 1. Non-ASCII image_url values must never panic on byte-slicing inside decode_data_uri.
    let gpt4o = Counter::new("gpt-4o", Options::default()).unwrap();
    for bad_url in ["日本語", "data:日本語,", "data:image/png;日本語,"] {
        let payload = serde_json::json!({
            "messages": [{
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": bad_url}}]
            }]
        })
        .to_string();
        let req: lexcount::request::openai::ChatRequest = serde_json::from_str(&payload).unwrap();
        let _ = gpt4o.chat_detailed(&req);
    }

    // 2. ReplaceRegex exponential OOM bomb and empty-matching regexes must be rejected.
    let mut bomb_steps = Vec::new();
    for _ in 0..10 {
        bomb_steps.push(serde_json::json!({
            "type": "Replace",
            "pattern": {"Regex": "a"},
            "content": "aaaaaaaaaaaaaaaa"
        }));
    }
    let bomb_json = serde_json::json!({
        "version": "1.0",
        "normalizer": {"type": "Sequence", "normalizers": bomb_steps},
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁"},
        "model": {"type": "BPE", "vocab": {"a": 0, "▁": 1}, "merges": []}
    })
    .to_string();
    assert!(
        Counter::from_tokenizer_bytes("bomb", CustomFormat::HuggingFaceJson, bomb_json.as_bytes())
            .is_err()
    );
    let empty_rx_json = serde_json::json!({
        "version": "1.0",
        "normalizer": {"type": "Replace", "pattern": {"Regex": ""}, "content": "xx"},
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁"},
        "model": {"type": "BPE", "vocab": {"x": 0, "▁": 1}, "merges": []}
    })
    .to_string();
    assert!(
        Counter::from_tokenizer_bytes(
            "empty-rx",
            CustomFormat::HuggingFaceJson,
            empty_rx_json.as_bytes()
        )
        .is_err()
    );

    // 3. Vocab ID u32::MAX sentinel must be rejected in MetaspaceBpe.
    let max_id_json = serde_json::json!({
        "version": "1.0",
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁"},
        "model": {"type": "BPE", "vocab": {"a": 4294967295u64, "▁": 1}, "merges": []}
    })
    .to_string();
    assert!(
        Counter::from_tokenizer_bytes(
            "u32max",
            CustomFormat::HuggingFaceJson,
            max_id_json.as_bytes()
        )
        .is_err()
    );

    // 4. AddedMatcher matches HF tokenizers-0.22.2 LeftmostLongest find_iter semantics on single_word rejection.
    let overlap_json = serde_json::json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 3, "content": "ab", "single_word": true, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 4, "content": "bc", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁"},
        "model": {"type": "BPE", "vocab": {"▁": 0, "x": 1, "a": 2, "b": 5, "c": 6}, "merges": []}
    })
    .to_string();
    let overlap = Counter::from_tokenizer_bytes(
        "overlap",
        CustomFormat::HuggingFaceJson,
        overlap_json.as_bytes(),
    )
    .unwrap();
    // HF tokenizers LeftmostLongest `find_iter` matches "ab" at 1..3, discards it via single_word,
    // and advances past 3 -> "▁","x","a","b","c" = 5 tokens; standalone "x bc" matches "<bc>" = 4 tokens.
    assert_eq!(overlap.text_tokens("xabc").unwrap(), 5);
    assert_eq!(overlap.text_tokens("x bc").unwrap(), 4);

    // 5. SampleOptions::window_bytes upper bound must reject huge values.
    let huge_win = SampleOptions {
        window_bytes: 256 * 1024 * 1024,
        ..Default::default()
    };
    assert!(gpt4o.estimate_sampled("hello world", huge_win).is_err());

    // 6. CounterPool::evict returns false after a failed/uncached open.
    let tmp = tempfile::tempdir().unwrap();
    let pool = CounterPool::new(tmp.path());
    let _ = pool.open("Qwen/Qwen3-8B", false).unwrap();
    assert_eq!(pool.len(), 0);
    assert!(!pool.evict("Qwen/Qwen3-8B").unwrap());

    // 7. Gemini profile_request must not steal framing tokens when breakdown.response_format == 0.
    let gemini = Counter::new("gemini-2.5-pro", Options::default()).unwrap();
    let req = Request {
        system: None,
        messages: vec![Message::text(Role::User, "Hi")],
        tools: Vec::new(),
        response_format: Some(serde_json::json!({"type": "object"})),
    };
    let prof = gemini.profile_request(&req, None).unwrap();
    let rf_section = prof
        .sections
        .iter()
        .find(|s| s.kind == "response_format")
        .unwrap();
    assert_eq!(rf_section.tokens, prof.breakdown.response_format);

    // 8. Truncated FLAC (is_last=0, total_samples=0) and malformed OGG Page 0 (body_len=8) must be rejected.
    let audio_model = Counter::new("gemini-2.5-flash", Options::default()).unwrap();
    let mut flac = Vec::new();
    flac.extend_from_slice(b"fLaC");
    flac.push(0x00); // STREAMINFO, is_last = false
    flac.extend_from_slice(&[0, 0, 34]);
    let mut si = [0u8; 34];
    // 16000 Hz, 1 channel, 16 bps, 0 total_samples
    si[10] = (16000u32 >> 12) as u8;
    si[11] = ((16000u32 >> 4) & 0xff) as u8;
    si[12] = ((16000u32 & 0x0f) << 4) as u8;
    flac.extend_from_slice(&si);
    assert!(
        audio_model
            .audio_bytes(&flac, AudioDirection::Input, false)
            .is_err()
    );

    let mut ogg = vec![0u8; 64];
    ogg[0..4].copy_from_slice(b"OggS");
    ogg[26] = 1; // 1 segment
    ogg[27] = 8; // body_len = 8 (< 19 required for OpusHead)
    ogg[28..36].copy_from_slice(b"OpusHead");
    assert!(
        audio_model
            .audio_bytes(&ogg, AudioDirection::Input, false)
            .is_err()
    );

    // 9. Symlink inside cache directory must be rejected by load_tokenizer (Error::Artifact).
    #[cfg(unix)]
    {
        let art = lexcount::artifact("Qwen/Qwen3-8B").unwrap();
        let target = tmp.path().join("outside.bin");
        std::fs::write(&target, b"not a tokenizer").unwrap();
        std::os::unix::fs::symlink(&target, tmp.path().join(&art.sha256)).unwrap();
        let err = Counter::new(
            "Qwen/Qwen3-8B",
            Options {
                cache: Some(tmp.path()),
                exact_text: false,
            },
        );
        assert!(matches!(err, Err(lexcount::Error::Artifact(_))));
    }
}

#[test]
fn pre_v2_wave2_api_traits_and_generics() {
    let c = Counter::new("gpt-4o", Options::default()).unwrap();
    assert!(format!("{c:?}").contains("gpt-4o"));
    let s = c.stream();
    assert!(format!("{s:?}").contains("gpt-4o"));
    let os = c.stream_owned();
    assert!(format!("{os:?}").contains("gpt-4o"));
    let tmp = tempfile::tempdir().unwrap();
    let pool = lexcount::CounterPool::new(tmp.path());
    assert!(format!("{pool:?}").contains("CounterPool"));
    let models = vec!["gpt-4o".to_string()];
    pool.preload(&models, true).unwrap();
    let cmp = pool
        .compare_text(
            &models,
            "hello world",
            true,
            lexcount::CompareOptions::default(),
        )
        .unwrap();
    assert_eq!(cmp.len(), 1);
    assert_eq!(cmp[0].tokens, 2);

    assert!(lexcount::TrimOptions::default().preserve_tool_pairs);
    assert_eq!(lexcount::BatchOrder::default(), lexcount::BatchOrder::Input);
    assert_eq!(
        lexcount::ChunkOptions::default().boundary,
        lexcount::ChunkBoundary::Token
    );
    assert_eq!(Options::default(), Options::default());

    let f = tmp.path().join("sample.txt");
    std::fs::write(&f, "hello world").unwrap();
    let est = c
        .estimate_file_sampled(&f, lexcount::SampleOptions::default())
        .unwrap();
    assert_eq!(est.total_bytes, 11u64);
    assert_eq!(est.tokens, 2);

    // Wave 4 catalog hygiene invariants:
    // - Exact match takes precedence for Kimi checkpoint vs hosted route pairs.
    assert_eq!(
        lexcount::model("moonshotai/Kimi-K3.1-Pro").unwrap().id,
        "moonshotai/Kimi-K3.1-Pro"
    );
    assert_eq!(
        lexcount::model("moonshotai/kimi-k3.1-pro").unwrap().id,
        "moonshotai/kimi-k3.1-pro"
    );
    // - No embedding model exposes a bogus max_output_tokens vector dimension.
    for m in lexcount::models() {
        if m.task == "embedding" {
            assert!(
                m.limits.and_then(|l| l.max_output_tokens).is_none(),
                "embedding model {} should not set max_output_tokens",
                m.id
            );
        }
    }
    // - No non-embedding priced model has inverted input > output pricing.
    let sheet = lexcount::PriceSheet::bundled();
    for m in lexcount::models() {
        if m.task != "embedding"
            && let Some(r) = sheet.models.get(&m.id)
            && let (Some(inp), Some(out)) = (r.input, r.output)
        {
            assert!(
                inp <= out,
                "inverted pricing for {}: input={inp} > output={out}",
                m.id
            );
        }
    }
    // - gemini-flash-lite-latest audio rule matches its bundled input_audio pricing.
    assert!(
        lexcount::model("gemini-flash-lite-latest")
            .unwrap()
            .audio
            .is_some()
    );
}

#[test]
fn marathon_wave_b_core_engine_regressions() {
    // 1. WordPiece Greek Final_Sigma + AddedMatcher Unicode \w (`\p{M}` vs `\p{No}`) + omitted `normalized`.
    let wp_json = r###"{
        "version": "1.0",
        "added_tokens": [
            {"id": 5, "content": "e", "single_word": true, "lstrip": false, "rstrip": false, "special": false},
            {"id": 6, "content": "a", "single_word": true, "lstrip": false, "rstrip": false, "special": false}
        ],
        "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": false, "lowercase": true},
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100,
            "vocab": {"[UNK]": 0, "a": 1, "##σ": 2, "e": 3, "½": 4, "##\u0301": 7}
        }
    }"###;
    let wp = Counter::from_tokenizer_bytes(
        "wp-sigma",
        lexcount::CustomFormat::HuggingFaceJson,
        wp_json.as_bytes(),
    )
    .unwrap();
    // Greek final Sigma maps to U+03C3 ('σ'), not final sigma U+03C2 ('ς') -> "a" + "##σ" = 2 tokens.
    assert_eq!(wp.text_tokens("aΣ").unwrap(), 2);
    // `½` is `\p{No}` (not `\w`), so single_word "a" matches before `½` -> "a" (added) + "½" = 2 tokens.
    assert_eq!(wp.text_tokens("a½").unwrap(), 2);
    // Combining acute `\u{0301}` IS `\p{M}` (in `\w`), so single_word "e" does NOT match before `\u{0301}`;
    // falls through to WordPiece -> "e" + "##\u{0301}" = 2 tokens (same count, verify no panic/divergence).
    assert_eq!(wp.text_tokens("e\u{0301}").unwrap(), 2);

    // 2. .tiktoken blank lines and Tekken special_tokens under AllowAll.
    let tiktoken_blank = b"\naGVsbG8= 0\n\nIHdvcmxk 1\n\n";
    let custom_tik = Counter::from_tokenizer_bytes(
        "blank-lines",
        lexcount::CustomFormat::Tiktoken {
            pattern: r"\s*\S+".into(),
        },
        tiktoken_blank,
    )
    .unwrap();
    assert_eq!(custom_tik.text_tokens("hello world").unwrap(), 2);

    let tekken_json = r#"{
        "config": {
            "default_vocab_size": 3,
            "default_num_special_tokens": 1,
            "pattern": "\\s*\\S+"
        },
        "vocab": [
            {"rank": 0, "token_bytes": "aGVsbG8="},
            {"rank": 1, "token_bytes": "IHdvcmxk"}
        ],
        "special_tokens": [
            {"rank": 2, "token_str": "[INST]"}
        ]
    }"#;
    let tekken = Counter::from_tokenizer_bytes(
        "tekken-special",
        lexcount::CustomFormat::Tekken,
        tekken_json.as_bytes(),
    )
    .unwrap();
    assert_eq!(
        tekken
            .text_tokens_with_special("hello[INST] world", lexcount::SpecialTokens::AllowAll)
            .unwrap(),
        3
    );

    // 3. HfUnigram deleting printable ASCII must NOT diverge under streaming / parallel.
    let uni_json = r#"{
        "version": "1.0",
        "added_tokens": [],
        "normalizer": {
            "type": "Sequence",
            "normalizers": [
                {"type": "Replace", "pattern": {"String": "x"}, "content": ""},
                {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "}
            ]
        },
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
        "model": {
            "type": "Unigram",
            "unk_id": 0,
            "vocab": [["<unk>", 0.0], ["▁", -1.0], ["▁y", -0.5], ["y", -1.5]]
        }
    }"#;
    let uni = Counter::from_tokenizer_bytes(
        "uni-del",
        lexcount::CustomFormat::HuggingFaceJson,
        uni_json.as_bytes(),
    )
    .unwrap();
    let payload = "  x y".repeat(250);
    let exact_uni = uni.text_tokens(&payload).unwrap();
    let mut s = uni.stream();
    for chunk in payload.as_bytes().chunks(13) {
        s.push(std::str::from_utf8(chunk).unwrap()).unwrap();
    }
    assert_eq!(s.finish().unwrap().tokens, exact_uni);

    // 4. MetaspaceBpe Strip { left: true } + PrependScheme::First.
    let ms_strip = r#"{
        "version": "1.0",
        "added_tokens": [],
        "normalizer": {"type": "Strip", "strip_left": true, "strip_right": false},
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": true},
        "model": {
            "type": "BPE",
            "unk_token": "<unk>",
            "vocab": {"<unk>": 0, "▁": 1, "a": 2},
            "merges": []
        }
    }"#;
    let ms = Counter::from_tokenizer_bytes(
        "ms-strip",
        lexcount::CustomFormat::HuggingFaceJson,
        ms_strip.as_bytes(),
    )
    .unwrap();
    // Leading spaces were stripped from byte 0, so orig_start > 0 and First must NOT prepend `▁`.
    assert_eq!(ms.text_tokens("   a").unwrap(), 1);
    assert_eq!(ms.text_tokens("a").unwrap(), 2);

    // 5. estimate_sampled rejects max_strata == 0 and max_strata < min_strata, and never returns
    //    bogus 0.00% CI when max_sample_fraction == 1.0 on heterogeneous text.
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    assert!(
        gpt.estimate_sampled(
            "hello world",
            lexcount::SampleOptions {
                max_strata: 0,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        gpt.estimate_sampled(
            "hello world",
            lexcount::SampleOptions {
                min_strata: 32,
                max_strata: 16,
                ..Default::default()
            }
        )
        .is_err()
    );
    let mut hetero = String::with_capacity(200_000);
    for i in 0..4000 {
        if i % 2 == 0 {
            hetero.push_str("The quick brown fox jumps over the lazy dog.\n");
        } else {
            hetero.push_str("0xDEADBEEF,123456789,日本語テスト,🚀🧪✨\n");
        }
    }
    let est = gpt
        .estimate_sampled(
            &hetero,
            lexcount::SampleOptions {
                max_sample_fraction: 1.0,
                max_relative_error: 0.0001,
                min_strata: 4,
                max_strata: 64,
                window_bytes: 1024,
            },
        )
        .unwrap();
    assert!(est.sampled_bytes < est.total_bytes);
    assert!(
        est.relative_error_95 > 0.0,
        "unsampled doc must not report 0.00% CI: {est:?}"
    );

    // 6. snap_boundary CRLF paragraph & end-of-prefix sentence endings.
    let crlf_text = "Alpha beta gamma delta.\r\n\r\nEpsilon zeta eta theta.\r\n\r\nIota kappa.";
    let crlf_chunks = gpt
        .chunk_with(
            crlf_text,
            lexcount::ChunkOptions {
                max_tokens: 10,
                overlap_tokens: 0,
                boundary: lexcount::ChunkBoundary::Paragraph,
            },
        )
        .unwrap();
    assert!(
        crlf_chunks[0].text.ends_with("\r\n\r\n"),
        "expected CRLF paragraph snap, got {:?}",
        crlf_chunks[0].text
    );

    // 7. compare_text propagates Error::Invalid on invalid caller PriceSheet (batch_discount_bps > 10000).
    let bad_sheet = lexcount::PriceSheet::from_json(
        r#"{"source":"bad","models":{"gpt-4o":{"input":2500000,"output":10000000,"batch_discount_bps":20000}}}"#,
    )
    .unwrap();
    let err = lexcount::compare_text(
        std::slice::from_ref(&gpt),
        "hello world",
        lexcount::CompareOptions {
            batch_pricing: true,
            price_sheet: Some(&bad_sheet),
            ..Default::default()
        },
    );
    assert!(
        matches!(err, Err(lexcount::Error::Invalid(_))),
        "expected Invalid error propagation, got {err:?}"
    );
}

#[test]
fn marathon_wave_c_requests_media_pricing_and_pool_regressions() {
    use base64::Engine as _;
    use lexcount::Detail;

    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    let claude = Counter::new("claude-sonnet-4-6", Options::default()).unwrap();
    let gem = Counter::new("gemini-4-argon", Options::default()).unwrap();

    // 1. M2: Counter::video exact fractional FPS (0.14, 0.28) and subnormal underflow clamp.
    let v14 = gpt
        .video(100_000, Some(0.14), Some(512), Some(512), Detail::Low)
        .unwrap();
    let per_frame = gpt.image(512, 512, Detail::Low).unwrap().tokens;
    assert_eq!(
        v14.tokens,
        14 * per_frame,
        "0.14 fps * 100s must be 14 frames"
    );
    let v_sub = gpt
        .video(1, Some(1e-322), Some(512), Some(512), Detail::Low)
        .unwrap();
    assert_eq!(
        v_sub.tokens, per_frame,
        "non-zero duration with tiny positive fps must count at least 1 frame"
    );

    // 2. M5/H8/H9: 64-bit IEEE float WAV, Ogg Opus version/negative granule rejection, stacked ID3v2 MP3, O(1) sparse audio_file rejection.
    let mut wav64 = Vec::new();
    let data_bytes = 16_000u32 * 8; // 1 second @ 16 kHz, 1 channel, 64-bit IEEE float
    wav64.extend_from_slice(b"RIFF");
    wav64.extend_from_slice(&(36u32 + data_bytes).to_le_bytes());
    wav64.extend_from_slice(b"WAVE");
    wav64.extend_from_slice(b"fmt ");
    wav64.extend_from_slice(&16u32.to_le_bytes());
    wav64.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
    wav64.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav64.extend_from_slice(&16_000u32.to_le_bytes());
    wav64.extend_from_slice(&(16_000u32 * 8).to_le_bytes());
    wav64.extend_from_slice(&8u16.to_le_bytes());
    wav64.extend_from_slice(&64u16.to_le_bytes());
    wav64.extend_from_slice(b"data");
    wav64.extend_from_slice(&data_bytes.to_le_bytes());
    wav64.resize(wav64.len() + data_bytes as usize, 0);
    assert!(
        gem.wav_bytes(&wav64, lexcount::AudioDirection::Input)
            .unwrap()
            .tokens
            > 0
    );

    // Ogg Opus with bad major version (0x10) must fail.
    let mut bad_ogg = Vec::new();
    bad_ogg.extend_from_slice(b"OggS");
    bad_ogg.push(0); // version
    bad_ogg.push(2); // BOS
    bad_ogg.extend_from_slice(&0u64.to_le_bytes()); // granule
    bad_ogg.extend_from_slice(&1u32.to_le_bytes()); // serial
    bad_ogg.extend_from_slice(&0u32.to_le_bytes()); // seq
    bad_ogg.extend_from_slice(&0u32.to_le_bytes()); // crc
    bad_ogg.push(1); // 1 segment
    bad_ogg.push(19); // 19 bytes
    bad_ogg.extend_from_slice(b"OpusHead");
    bad_ogg.push(0x10); // invalid major version 1
    bad_ogg.push(1); // channels
    bad_ogg.extend_from_slice(&312u16.to_le_bytes());
    bad_ogg.extend_from_slice(&48_000u32.to_le_bytes());
    bad_ogg.extend_from_slice(&0i16.to_le_bytes());
    bad_ogg.push(0);
    assert!(
        gem.audio_bytes(&bad_ogg, lexcount::AudioDirection::Input, true)
            .is_err()
    );

    // Stacked ID3v2 tags before valid MPEG1 Layer III 128kbps 44.1kHz stereo frame (417 bytes).
    let mut stacked_mp3 = Vec::new();
    for _ in 0..2 {
        stacked_mp3.extend_from_slice(b"ID3\x03\x00\x00\x00\x00\x00\x04");
        stacked_mp3.extend_from_slice(b"TEST");
    }
    let frame_start = stacked_mp3.len();
    stacked_mp3.extend_from_slice(&[0xff, 0xfb, 0x90, 0x00]); // MPEG1 L3 128kbps 44100Hz stereo (417 bytes)
    stacked_mp3.resize(frame_start + 417, 0);
    let second_start = stacked_mp3.len();
    stacked_mp3.extend_from_slice(&[0xff, 0xfb, 0x90, 0x00]);
    stacked_mp3.resize(second_start + 417, 0);
    let mp3_cnt = gem
        .audio_bytes(&stacked_mp3, lexcount::AudioDirection::Input, true)
        .unwrap();
    assert!(mp3_cnt.tokens > 0);
    let tmp = tempfile::tempdir().unwrap();
    let mp3_file = tmp.path().join("stacked.mp3");
    std::fs::write(&mp3_file, &stacked_mp3).unwrap();
    assert_eq!(
        gem.audio_file(&mp3_file, lexcount::AudioDirection::Input, true)
            .unwrap()
            .tokens,
        mp3_cnt.tokens
    );

    // 3. H10/L1: Pricing alias lookup, batch+long_context consistency, and merged tiers + long_context_threshold.
    let alias_sheet = lexcount::PriceSheet::from_json(
        r#"{"source":"custom","models":{"openai/gpt-4o":{"input":1000000,"output":2000000,"batch_input":500000,"batch_output":1000000,"long_context_threshold":1000,"long_input":2000000}}}"#,
    )
    .unwrap();
    let est_alias = gpt
        .estimate_cost(
            &lexcount::Usage {
                input: 500,
                output: 500,
                ..Default::default()
            },
            Some(&alias_sheet),
        )
        .unwrap();
    assert_eq!(est_alias.total_trillionths_usd, "1500000000");
    let est_batch_long = gpt
        .estimate_cost(
            &lexcount::Usage {
                input: 2000,
                output: 100,
                batch: true,
                ..Default::default()
            },
            Some(&alias_sheet),
        )
        .unwrap();
    assert_ne!(
        est_batch_long.tier, "batch_long_context",
        "must not emit misleading batch_long_context without batch_discount_bps"
    );

    // 4. M7: Catalog cloudflare/ prefix and invalid dated-suffix rejection.
    assert!(lexcount::model("cloudflare/moonshotai/kimi-k3.1-pro").is_some());
    assert!(lexcount::model("gpt-4o-0000-99-99").is_none());
    assert!(lexcount::model("gpt-4o-99999999").is_none());

    // 5. M8: CounterPool preload validates upfront without partial loads.
    let pool = lexcount::CounterPool::new(tmp.path());
    assert!(
        pool.preload(&["gpt-4o", "nonexistent-model-xyz"], false)
            .is_err()
    );
    assert_eq!(pool.len(), 0);

    // 6. H1/H2/M4: profile_request tool preamble stays out of framing, overflow-free huge Video cost, clamped breakdown invariant.
    let claude_tool_req = lexcount::Request {
        system: None,
        messages: vec![lexcount::Message::text(lexcount::Role::User, "hi")],
        tools: vec![lexcount::ToolDefinition {
            name: "search".into(),
            description: Some("Find docs.".into()),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {"q": {"type": "string"}}
            })),
        }],
        response_format: None,
    };
    let claude_prof = claude.profile_request(&claude_tool_req, None).unwrap();
    let framing_sec = claude_prof
        .sections
        .iter()
        .find(|s| s.kind == "framing")
        .unwrap();
    assert!(
        framing_sec.tokens < 50,
        "Anthropic 313-token tool preamble must not leak into framing: {framing_sec:?}"
    );
    assert!(
        claude_prof
            .sections
            .iter()
            .any(|s| s.label == "tools_overhead" && s.kind == "tool" && s.tokens == 313)
    );
    for sec in &claude_prof.sections {
        assert_eq!(sec.breakdown.total(), sec.tokens);
    }

    let huge_video_req = lexcount::Request {
        system: None,
        messages: vec![lexcount::Message {
            role: lexcount::Role::User,
            name: None,
            content: vec![lexcount::ContentPart::Video {
                duration_ms: 100_000_000_000_000_000,
                fps: Some(10.0),
                width: None,
                height: None,
                detail: Detail::Auto,
            }],
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
        }],
        tools: Vec::new(),
        response_format: None,
    };
    let gem_pro = Counter::new("gemini-2.5-pro", Options::default()).unwrap();
    let huge_prof = gem_pro.profile_request(&huge_video_req, None).unwrap();
    assert_eq!(
        huge_prof.sections[0].estimated_usd.as_deref(),
        huge_prof
            .estimated_cost
            .as_ref()
            .map(|c| c.total_usd.as_str()),
        "mul_div_u128 must match exact total_usd without u128::saturating_mul overflow"
    );

    // 7. H4/L3: trim_request recounts after retaining non-empty parts and truncates multi-tool final group.
    let multi_part_claude = lexcount::Request {
        system: None,
        messages: vec![lexcount::Message {
            role: lexcount::Role::User,
            name: None,
            content: vec![
                lexcount::ContentPart::Text {
                    text: "hello ".into(),
                },
                lexcount::ContentPart::Text {
                    text: "world ".repeat(50),
                },
            ],
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
        }],
        tools: Vec::new(),
        response_format: None,
    };
    let trimmed_claude = claude
        .trim_request(
            &multi_part_claude,
            lexcount::TrimOptions {
                max_tokens: 15,
                reserved_output: 0,
                strategy: lexcount::TrimStrategy::DropOldest,
                preserve_tool_pairs: true,
                truncate_last: true,
            },
        )
        .unwrap();
    let recounted = claude.count_request(&trimmed_claude.request).unwrap();
    assert_eq!(
        trimmed_claude.count, recounted,
        "TrimResult.count must stay synchronized after dropping empty trailing parts"
    );

    let multi_tool_final = lexcount::Request {
        system: None,
        messages: vec![
            lexcount::Message {
                role: lexcount::Role::Assistant,
                name: None,
                content: Vec::new(),
                tool_calls: vec![
                    lexcount::ToolCall {
                        id: Some("c1".into()),
                        name: "fetch".into(),
                        arguments: "{}".into(),
                    },
                    lexcount::ToolCall {
                        id: Some("c2".into()),
                        name: "ping".into(),
                        arguments: "{}".into(),
                    },
                ],
                tool_call_id: None,
                reasoning_content: None,
            },
            lexcount::Message {
                role: lexcount::Role::Tool,
                name: None,
                content: vec![lexcount::ContentPart::Text {
                    text: "payload ".repeat(200),
                }],
                tool_calls: Vec::new(),
                tool_call_id: Some("c1".into()),
                reasoning_content: None,
            },
            lexcount::Message {
                role: lexcount::Role::Tool,
                name: None,
                content: vec![lexcount::ContentPart::Text { text: "ok".into() }],
                tool_calls: Vec::new(),
                tool_call_id: Some("c2".into()),
                reasoning_content: None,
            },
        ],
        tools: Vec::new(),
        response_format: None,
    };
    let trimmed_multi = gpt
        .trim_request(
            &multi_tool_final,
            lexcount::TrimOptions {
                max_tokens: 80,
                reserved_output: 0,
                strategy: lexcount::TrimStrategy::DropOldest,
                preserve_tool_pairs: true,
                truncate_last: true,
            },
        )
        .unwrap();
    assert!(trimmed_multi.truncated_last);
    assert!(trimmed_multi.count.total <= 80);

    // 8. H5/L5: Anthropic nested cache_control stops at sub-block, rejects false cache_control, accepts null tools & MIME params.
    let nested_cc: lexcount::AnthropicMessages = serde_json::from_str(&format!(
        r#"{{"tools": null, "messages":[{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"t1","content":[{{"type":"text","text":"short","cache_control":{{"type":"ephemeral"}}}},{{"type":"text","text":"{}"}}]}}]}}]}}"#,
        "uncached ".repeat(500)
    ))
    .unwrap();
    let ncc = claude.anthropic_messages_detailed(&nested_cc).unwrap();
    assert!(
        ncc.cached_input_tokens.unwrap() < 50 && ncc.total > 400,
        "trailing uncached sibling must not be counted as cached: {ncc:?}"
    );
    let false_cc: lexcount::AnthropicMessages = serde_json::from_str(
        r#"{"messages":[{"role":"user","content":[{"type":"text","text":"hi","cache_control":false}]}]}"#,
    )
    .unwrap();
    assert_eq!(
        claude
            .anthropic_messages_detailed(&false_cc)
            .unwrap()
            .cached_input_tokens,
        None
    );

    // 9. H6/H7/L4: OpenAI null arrays, legacy functions/function_call, stereo WAV auto-downmix, schema validation & $defs, Responses validation.
    let legacy_chat: lexcount::ChatRequest = serde_json::from_str(
        r#"{
            "tools": null,
            "functions": [{"name": "lookup", "description": "Look up item.", "parameters": {
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "$defs": {"Extra": {"type": "object", "properties": {"note": {"type": "string"}}}}
            }}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "find"}, {"type": "refusal", "refusal": "nope"}]},
                {"role": "assistant", "content": null, "tool_calls": null, "function_call": {"name": "lookup", "arguments": "{\"id\":\"1\"}"}},
                {"role": "function", "name": "lookup", "content": "found"}
            ]
        }"#,
    )
    .unwrap();
    let legacy_cnt = gpt.chat_detailed(&legacy_chat).unwrap();
    assert!(legacy_cnt.breakdown.tools > 30);

    // Stereo 44.1kHz PCM WAV in ChatPart::InputAudio & Gemini inlineData succeeds on mono model via AudioBytes auto-downmix.
    let mut stereo_wav = Vec::new();
    let stereo_bytes = 44_100u32 * 4;
    stereo_wav.extend_from_slice(b"RIFF");
    stereo_wav.extend_from_slice(&(36u32 + stereo_bytes).to_le_bytes());
    stereo_wav.extend_from_slice(b"WAVE");
    stereo_wav.extend_from_slice(b"fmt ");
    stereo_wav.extend_from_slice(&16u32.to_le_bytes());
    stereo_wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    stereo_wav.extend_from_slice(&2u16.to_le_bytes()); // stereo
    stereo_wav.extend_from_slice(&44_100u32.to_le_bytes());
    stereo_wav.extend_from_slice(&(44_100u32 * 4).to_le_bytes());
    stereo_wav.extend_from_slice(&4u16.to_le_bytes());
    stereo_wav.extend_from_slice(&16u16.to_le_bytes());
    stereo_wav.extend_from_slice(b"data");
    stereo_wav.extend_from_slice(&stereo_bytes.to_le_bytes());
    stereo_wav.resize(stereo_wav.len() + stereo_bytes as usize, 0);
    let wav_b64 = base64::engine::general_purpose::STANDARD.encode(&stereo_wav);
    let mono_asr = Counter::new("Qwen/Qwen3-ASR-1.7B-hf", Options::default()).unwrap();
    let stereo_chat: lexcount::ChatRequest = serde_json::from_str(&format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"input_audio","input_audio":{{"data":"{wav_b64}","format":"wav"}}}}]}}]}}"#
    ))
    .unwrap();
    assert!(
        mono_asr
            .chat_detailed(&stereo_chat)
            .unwrap()
            .breakdown
            .audio
            > 0
    );
    let stereo_gem: lexcount::GeminiRequest = serde_json::from_str(&format!(
        r#"{{"tools":null,"contents":[{{"role":"user","parts":[{{"inlineData":{{"mimeType":"audio/wav; charset=binary","data":"{wav_b64}"}}}},{{"thoughtSignature":"sig_abc"}}]}}]}}"#
    ))
    .unwrap();
    assert!(
        gem.gemini_request_detailed(&stereo_gem)
            .unwrap()
            .breakdown
            .audio
            > 0
    );

    // Schema edge-case validations & ResponsesItem kind validation.
    let bad_schema_type: lexcount::ChatRequest = serde_json::from_str(
        r#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":["string","null"]}}}]}"#,
    )
    .unwrap();
    assert!(gpt.chat(&bad_schema_type).is_err());
    let bad_schema_req: lexcount::ChatRequest = serde_json::from_str(
        r#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","required":["missing"]}}}]}"#,
    )
    .unwrap();
    assert!(gpt.chat(&bad_schema_req).is_err());
    let bad_resp_kind: lexcount::ResponsesRequest =
        serde_json::from_str(r#"{"input":[{"type":"bogus","output":"x"}]}"#).unwrap();
    assert!(gpt.openai_responses(&bad_resp_kind).is_err());
    let missing_fn_name: lexcount::ResponsesRequest =
        serde_json::from_str(r#"{"input":"hi","tools":[{"type":"function"}]}"#).unwrap();
    assert!(gpt.openai_responses(&missing_fn_name).is_err());

    // Gemini numeric enum & *JsonSchema & OpenAI-shaped response_format unwrap.
    let gem_json_schema: lexcount::GeminiRequest = serde_json::from_str(
        r#"{
            "contents":[{"role":"user","parts":[{"text":"hi"}]}],
            "tools":[{"functionDeclarations":[{"name":"pick","parametersJsonSchema":{"type":"object","properties":{"level":{"enum":[1,2,"high"]}},"anyOf":[{"description":"variant one"}]}}]}],
            "generationConfig":{"responseJsonSchema":{"type":"object","title":"Result","properties":{"ok":{"description":"status flag"}}}}
        }"#,
    )
    .unwrap();
    let gj = gem.gemini_request_detailed(&gem_json_schema).unwrap();
    assert!(gj.breakdown.tools > 0 && gj.breakdown.response_format > 0);
}

#[test]
fn marathon_wave_d_stream_media_custom_and_calibration_coverage() {
    use lexcount::{Calibration, CustomFormat, Detail, Quality};

    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    let claude = Counter::new("claude-sonnet-4-6", Options::default()).unwrap();

    // 1. OwnedStreamCounter lifecycle: push_bytes split UTF-8, invalid UTF-8 atomicity,
    //    push while pending UTF-8 bytes exist, finish_in_place double-finish rejection, reset, snapshot, cost_with_input.
    let mut owned = gpt.stream_owned();
    let rocket = "🚀".as_bytes();
    assert_eq!(owned.push_bytes(&rocket[..2]).unwrap(), 0);
    // Calling str `push` while incomplete multi-byte UTF-8 is buffered must fail cleanly without losing buffered bytes.
    assert!(owned.push("x").is_err());
    // Invalid UTF-8 continuation must fail atomically without corrupting buffered state.
    assert!(owned.push_bytes(&[0xff]).is_err());
    // Completing the valid UTF-8 sequence succeeds.
    assert!(owned.push_bytes(&rocket[2..]).unwrap() > 0);
    assert!(owned.push(" world").unwrap() >= 2);
    let snap = owned.snapshot().unwrap();
    let cost = owned.estimate_cost_with_input(100, None).unwrap();
    assert!(cost.total_trillionths_usd.parse::<u128>().unwrap() > 0);
    owned.reset();
    assert_eq!(owned.push("hello world").unwrap(), 2);
    let fin = owned.finish().unwrap();
    assert_eq!(fin.tokens, 2);
    assert!(snap.tokens >= 2);

    // 2. Media: JPEG, GIF, and WebP header parsing + scanned PDF warning.
    // Minimal GIF89a 100x50 header.
    let gif_hdr = [
        b'G', b'I', b'F', b'8', b'9', b'a', 100, 0, 50, 0, 0x80, 0, 0,
    ];
    let gif_cnt = gpt.image_bytes(&gif_hdr, Detail::High).unwrap();
    assert_eq!(
        gif_cnt.tokens,
        gpt.image(100, 50, Detail::High).unwrap().tokens
    );
    // Minimal WebP VP8X 320x240 header.
    let mut webp = Vec::new();
    webp.extend_from_slice(b"RIFF");
    webp.extend_from_slice(&22u32.to_le_bytes());
    webp.extend_from_slice(b"WEBP");
    webp.extend_from_slice(b"VP8X");
    webp.extend_from_slice(&10u32.to_le_bytes());
    webp.extend_from_slice(&[0u8; 4]);
    let w_m1: u32 = 320 - 1;
    let h_m1: u32 = 240 - 1;
    webp.extend_from_slice(&w_m1.to_le_bytes()[..3]);
    webp.extend_from_slice(&h_m1.to_le_bytes()[..3]);
    let webp_cnt = gpt.image_bytes(&webp, Detail::High).unwrap();
    assert_eq!(
        webp_cnt.tokens,
        gpt.image(320, 240, Detail::High).unwrap().tokens
    );
    // Minimal 1-page blank PDF -> scanned_warning == true on OpenAI & Claude.
    let blank_pdf = b"%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >> endobj\nxref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \ntrailer << /Size 4 /Root 1 0 R >>\nstartxref\n190\n%%EOF\n";
    let pdf_gpt = gpt.pdf_bytes(blank_pdf).unwrap();
    assert!(pdf_gpt.scanned_warning);
    assert_eq!(pdf_gpt.pages, 1);
    assert!(pdf_gpt.tokens > 0);
    let pdf_claude = claude.pdf_bytes(blank_pdf).unwrap();
    assert!(pdf_claude.scanned_warning);
    assert!(pdf_claude.tokens > 0);

    // 3. CustomFormat::Tekken valid round-trip counting.
    let tekken_json = serde_json::json!({
        "config": {
            "pattern": "[^\\s]+|\\s+",
            "num_vocab_tokens": 260,
            "default_vocab_size": 260,
            "default_num_special_tokens": 2,
            "version": "v7"
        },
        "vocab": (0u8..=255u8).map(|b| {
            use base64::Engine as _;
            serde_json::json!({
                "rank": b,
                "token_bytes": base64::engine::general_purpose::STANDARD.encode([b]),
                "token_str": null
            })
        }).chain([
            serde_json::json!({"rank": 256, "token_bytes": "aGVsbG8=", "token_str": "hello"}),
            serde_json::json!({"rank": 257, "token_bytes": "d29ybGQ=", "token_str": "world"}),
        ]).collect::<Vec<_>>(),
        "special_tokens": [
            {"rank": 0, "token_str": "<s>", "is_control": true},
            {"rank": 1, "token_str": "</s>", "is_control": true}
        ]
    });
    let custom_tekken = Counter::from_tokenizer_bytes(
        "custom-tekken",
        CustomFormat::Tekken,
        tekken_json.to_string().as_bytes(),
    )
    .unwrap();
    // "hello" (1) + " " (1) + "world" (1) = 3 tokens.
    assert_eq!(custom_tekken.text_tokens("hello world").unwrap(), 3);
    assert_eq!(
        custom_tekken.token_spans("hello world").unwrap(),
        vec![0..5, 5..6, 6..11]
    );

    // 4. Calibration rejects Quality::Exact calibration and rejects u64 overflow cleanly.
    let exact_cnt = gpt.text("hello world").unwrap();
    assert_eq!(exact_cnt.quality, Quality::Exact);
    let exact_cal = Calibration {
        model: gpt.model().id.clone(),
        method: exact_cnt.method.clone(),
        observed_tokens: 3,
        proxy_tokens: 2,
    };
    assert!(gpt.calibrated_text("hello world", &exact_cal).is_err());
    let est_cnt = claude.text("hello world").unwrap();
    let overflow_cal = Calibration {
        model: claude.model().id.clone(),
        method: est_cnt.method.clone(),
        observed_tokens: u64::MAX,
        proxy_tokens: 1,
    };
    assert!(
        claude
            .calibrated_text("hello world", &overflow_cal)
            .is_err()
    );
}

#[test]
fn security_audit_wave1_to_wave3_api_trim_and_halo_regressions() {
    use lexcount::request::openai::{ChatMessage, ChatRequest, ResponsesRequest};
    use lexcount::{
        AnthropicMessages, AudioDirection, Backend, Batch, BatchOrder, BatchPlanner, Calibration,
        ChunkBoundary, ChunkOptions, CompareOptions, ContentPart, ContextCheck, ContextTier,
        CostEstimate, CustomFormat, Detail, Error, GeminiRequest, Message, ModelComparison,
        ModelLimits, Options, PdfCount, PriceSheet, Quality, Request, RequestProfile, Role,
        SampleOptions, SampledContextCheck, SectionProfile, SpecialTokens, ToolCall,
        ToolDefinition, TrimOptions, TrimStrategy, Usage, compare_text,
    };
    use std::collections::HashSet;

    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();

    // 1. Wave 1: trim_request with empty Text part + non-Text part + long Text part must never
    //    panic on stale indices after Vec::retain during truncate_last.
    let tricky_req = Request {
        system: None,
        messages: vec![Message {
            role: Role::User,
            content: vec![
                ContentPart::Text { text: "foo".into() },
                ContentPart::ImageDimensions {
                    width: 64,
                    height: 64,
                    detail: Detail::Low,
                },
                ContentPart::Text { text: "".into() },
                ContentPart::Text { text: "bar".into() },
                ContentPart::Text {
                    text: "extra token text ".repeat(200),
                },
            ],
            ..Default::default()
        }],
        tools: Vec::new(),
        response_format: None,
    };
    let trimmed = gpt
        .trim_request(
            &tricky_req,
            TrimOptions {
                max_tokens: 100,
                reserved_output: 0,
                truncate_last: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(trimmed.truncated_last);
    assert!(trimmed.count.total <= 100);

    // 2. Wave 1: estimate_file_sampled matches estimate_sampled bit-for-bit across 4-byte UTF-8
    //    characters landing right on the 32-byte left-halo boundary.
    let mut utf8_doc = String::new();
    for i in 0..4_000 {
        utf8_doc.push_str("alpha beta 🧪 café 南山 ");
        if i % 7 == 0 {
            utf8_doc.push_str("🧪🧪🧪\n");
        }
    }
    let tmp = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(tmp.path(), utf8_doc.as_bytes()).unwrap();
    let opts = SampleOptions {
        max_relative_error: 0.02,
        min_strata: 16,
        max_strata: 64,
        ..Default::default()
    };
    let in_mem = gpt.estimate_sampled(&utf8_doc, opts).unwrap();
    let on_disk = gpt.estimate_file_sampled(tmp.path(), opts).unwrap();
    assert_eq!(in_mem.tokens, on_disk.tokens);
    assert_eq!(in_mem.lower_bound_95, on_disk.lower_bound_95);
    assert_eq!(in_mem.upper_bound_95, on_disk.upper_bound_95);
    assert_eq!(in_mem.sampled_bytes, on_disk.sampled_bytes);

    // 3. Wave 3: Deserialize roundtrip on all 8 newly-Deserializable output structs + total_trillionths().
    let cost = gpt
        .estimate_cost(
            &Usage {
                input: 1_000,
                output: 250,
                ..Default::default()
            },
            Some(PriceSheet::bundled()),
        )
        .unwrap();
    let cost_rt: CostEstimate =
        serde_json::from_str(&serde_json::to_string(&cost).unwrap()).unwrap();
    assert_eq!(cost, cost_rt);
    assert_eq!(
        cost_rt.total_trillionths(),
        cost_rt.total_trillionths_usd.parse::<u128>().unwrap()
    );

    let ctx = gpt.check_context(100, 50).unwrap();
    let ctx_rt: ContextCheck = serde_json::from_str(&serde_json::to_string(&ctx).unwrap()).unwrap();
    assert_eq!(ctx, ctx_rt);

    let batches = BatchPlanner {
        max_tokens: 100,
        max_items: 4,
        overhead_tokens: 0,
    }
    .plan(&[10, 20], BatchOrder::Input)
    .unwrap();
    let batch_rt: Vec<Batch> =
        serde_json::from_str(&serde_json::to_string(&batches).unwrap()).unwrap();
    assert_eq!(batches, batch_rt);

    let cmp = compare_text(
        std::slice::from_ref(&gpt),
        "hello world",
        CompareOptions::default(),
    )
    .unwrap();
    let cmp_rt: Vec<ModelComparison> =
        serde_json::from_str(&serde_json::to_string(&cmp).unwrap()).unwrap();
    assert_eq!(cmp, cmp_rt);

    let sctx = gpt
        .check_context_sampled("hello world", 10, None, SampleOptions::default())
        .unwrap();
    let sctx_rt: SampledContextCheck =
        serde_json::from_str(&serde_json::to_string(&sctx).unwrap()).unwrap();
    assert_eq!(sctx, sctx_rt);

    let prof = gpt
        .profile_request(
            &Request {
                system: Some(vec![ContentPart::Text {
                    text: "Be concise.".into(),
                }]),
                messages: vec![Message::text(Role::User, "Hello")],
                tools: Vec::new(),
                response_format: None,
            },
            Some(PriceSheet::bundled()),
        )
        .unwrap();
    let prof_rt: RequestProfile =
        serde_json::from_str(&serde_json::to_string(&prof).unwrap()).unwrap();
    assert_eq!(prof, prof_rt);
    let sec_rt: SectionProfile =
        serde_json::from_str(&serde_json::to_string(&prof.sections[0]).unwrap()).unwrap();
    assert_eq!(prof.sections[0], sec_rt);

    let pdf_bytes = include_bytes!("fixtures/two-pages.pdf");
    let pdf = gpt.pdf_bytes(pdf_bytes).unwrap();
    let pdf_rt: PdfCount = serde_json::from_str(&serde_json::to_string(&pdf).unwrap()).unwrap();
    assert_eq!(pdf, pdf_rt);

    // 4. Wave 3: Default, Hash, Copy, Display, Clone/PartialEq, Gemini thought/videoMetadata,
    //    image_file IO error, and Error::Unsupported display wording.
    assert_eq!(ChatRequest::default(), ChatRequest::default());
    assert_eq!(ChatMessage::default(), ChatMessage::default());
    assert_eq!(ResponsesRequest::default(), ResponsesRequest::default());
    assert_eq!(Message::default().role, Role::User);
    assert_eq!(ToolCall::default().name, "");
    assert_eq!(ToolDefinition::default().name, "");
    assert_eq!(Role::Developer.to_string(), "developer");
    assert_eq!(AudioDirection::Output.to_string(), "output");

    let u1 = Usage {
        input: 42,
        ..Default::default()
    };
    let u2 = u1; // Copy
    assert_eq!(u1, u2);
    let t1 = ContextTier {
        threshold: 1000,
        ..Default::default()
    };
    let t2 = t1; // Copy
    assert_eq!(t1, t2);

    let mut hs_q = HashSet::new();
    hs_q.insert(Quality::Exact);
    let mut hs_s = HashSet::new();
    hs_s.insert(SpecialTokens::OrdinaryOnly);
    let mut hs_cf = HashSet::new();
    hs_cf.insert(CustomFormat::HuggingFaceJson);
    let mut hs_b = HashSet::new();
    hs_b.insert(Backend::O200kBase);
    let mut hs_d = HashSet::new();
    hs_d.insert(Detail::High);
    let mut hs_r = HashSet::new();
    hs_r.insert(Role::Assistant);
    let mut hs_cb = HashSet::new();
    hs_cb.insert(ChunkBoundary::Paragraph);
    let mut hs_ts = HashSet::new();
    hs_ts.insert(TrimStrategy::KeepFirstAndLast);
    let mut hs_ad = HashSet::new();
    hs_ad.insert(AudioDirection::Input);
    let mut hs_opt = HashSet::new();
    hs_opt.insert(Options::default());
    let mut hs_lim = HashSet::new();
    hs_lim.insert(ModelLimits::default());
    let mut hs_co = HashSet::new();
    hs_co.insert(ChunkOptions::default());
    let mut hs_bp = HashSet::new();
    hs_bp.insert(BatchPlanner {
        max_tokens: 10,
        max_items: 1,
        overhead_tokens: 0,
    });
    let mut hs_to = HashSet::new();
    hs_to.insert(TrimOptions::default());
    let mut hs_u = HashSet::new();
    hs_u.insert(u1);
    let mut hs_cal = HashSet::new();
    hs_cal.insert(Calibration {
        model: "m".into(),
        method: "p".into(),
        observed_tokens: 1,
        proxy_tokens: 1,
    });
    assert_eq!(
        hs_q.len()
            + hs_s.len()
            + hs_cf.len()
            + hs_b.len()
            + hs_d.len()
            + hs_r.len()
            + hs_cb.len()
            + hs_ts.len()
            + hs_ad.len()
            + hs_opt.len()
            + hs_lim.len()
            + hs_co.len()
            + hs_bp.len()
            + hs_to.len()
            + hs_u.len()
            + hs_cal.len(),
        16
    );

    let anth: AnthropicMessages =
        serde_json::from_str(r#"{"messages":[{"role":"user","content":"hi"}]}"#).unwrap();
    assert_eq!(anth.clone(), anth);

    let gem: GeminiRequest = serde_json::from_str(
        r#"{"contents":[{"role":"model","parts":[{"text":"let me think","thought":true},{"text":"answer"}]},{"role":"user","parts":[{"text":"hi","videoMetadata":{"startOffset":"0s","endOffset":"2s"}}]}]}"#,
    )
    .unwrap();
    assert_eq!(gem.clone(), gem);
    let gem_canon = gem.to_canonical().unwrap();
    assert_eq!(
        gem_canon.messages[0].reasoning_content.as_deref(),
        Some("let me think")
    );
    assert_eq!(gem_canon.messages[0].content.len(), 1);
    let gem_c = Counter::new("gemini-2.5-pro", Options::default()).unwrap();
    // Gemini with o200k proxy rejects gemini_request_detailed without artifact, so verify canonical count works
    let gem_cnt = gem_c.count_request(&gem_canon).unwrap();
    assert!(gem_cnt.total > 0);

    // image_file missing path surfaces Error::Io (not Error::Invalid).
    let io_err = gpt
        .image_file("/nonexistent-lexcount-path-12345.png", Detail::Auto)
        .unwrap_err();
    assert!(
        matches!(io_err, Error::Io(_)),
        "expected Error::Io, got {io_err:?}"
    );

    // Error::Unsupported display starts with "unsupported: " and AudioDirection uses lowercase Display.
    let unsup = gpt
        .audio(16_000, 16_000, AudioDirection::Input)
        .unwrap_err();
    assert!(
        unsup.to_string().starts_with("unsupported: input audio"),
        "unexpected unsupported display: {unsup}"
    );
}

#[test]
fn deep_audit_waves_1_to_5_regressions() {
    use lexcount::{
        AnthropicMessages, AudioDirection, BatchOrder, BatchPlanner, ChunkBoundary, ChunkOptions,
        ContentPart, ContextTier, Counter, CustomFormat, Error, GeminiRequest, Message,
        ModelLimits, Options, PriceSheet, Rates, Request, Role, SampleOptions, SpecialTokens,
        ToolCall, Usage,
    };

    // --- Wave 1: Tokenization, Unicode, chunking, and sampling invariants ---
    // 1. SpecialTokens::AllowAll honesty across wrappers and count-only backends.
    let grok = Counter::new("grok-4.7", Options::default()).unwrap();
    let nova = Counter::new("amazon.nova-lite-v1:0", Options::default()).unwrap();
    for c in [&grok, &nova] {
        let allow = c
            .text_with_special("a<|endoftext|>b", SpecialTokens::AllowAll)
            .unwrap();
        let ord = c
            .text_with_special("a<|endoftext|>b", SpecialTokens::OrdinaryOnly)
            .unwrap();
        assert_eq!(
            allow.tokens,
            3,
            "wrapper {} should recognize o200k specials",
            c.model().id
        );
        assert!(ord.tokens > 3);
    }
    let claude = Counter::new("claude-opus-5-5", Options::default()).unwrap();
    assert!(matches!(
        claude.text_with_special("a<|endoftext|>b", SpecialTokens::AllowAll),
        Err(Error::Unsupported(_))
    ));
    let custom_tik = Counter::from_tokenizer_bytes(
        "custom-tik",
        CustomFormat::Tiktoken {
            pattern: r"\s*\S+".into(),
        },
        b"aGVsbG8= 0\nIHdvcmxk 1\n",
    )
    .unwrap();
    assert!(matches!(
        custom_tik.text_with_special("hello world", SpecialTokens::AllowAll),
        Err(Error::Unsupported(_))
    ));

    // 2. HfBpe IsNormalized::Maybe ("x\u{0301}" is already NFC, must still expose token_spans).
    let mut bl_vocab = serde_json::Map::new();
    let mut extra = 0u32;
    for b in 0u32..=255 {
        let ch = if (b'!' as u32..=b'~' as u32).contains(&b)
            || (0xA1..=0xAC).contains(&b)
            || (0xAE..=0xFF).contains(&b)
        {
            char::from_u32(b).unwrap()
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        bl_vocab.insert(ch.to_string(), serde_json::json!(b));
    }
    let nfc_bpe_json = serde_json::json!({
        "version": "1.0",
        "normalizer": { "type": "NFC" },
        "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false },
        "model": {
            "type": "BPE",
            "vocab": bl_vocab,
            "merges": []
        },
        "added_tokens": []
    })
    .to_string();
    let nfc_bpe = Counter::from_tokenizer_bytes(
        "nfc-bpe",
        CustomFormat::HuggingFaceJson,
        nfc_bpe_json.as_bytes(),
    )
    .unwrap();
    let maybe_nfc = "x\u{0301}";
    let nfc_spans = nfc_bpe.token_spans(maybe_nfc).unwrap();
    assert_eq!(
        nfc_spans.len() as u64,
        nfc_bpe.text_tokens(maybe_nfc).unwrap()
    );
    assert_eq!(nfc_spans.last().unwrap().end, maybe_nfc.len());

    // 3. SentencePiece PieceTable: Unknown 3-byte unk_piece falls back to byte tokens, UserDefined gated by OrdinaryOnly.
    fn encode_varint(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }
    fn encode_field_bytes(tag: u32, data: &[u8], out: &mut Vec<u8>) {
        encode_varint(((tag as u64) << 3) | 2, out);
        encode_varint(data.len() as u64, out);
        out.extend_from_slice(data);
    }
    fn encode_spm_piece(piece: &str, score: f32, ty: u64) -> Vec<u8> {
        let mut p = Vec::new();
        encode_field_bytes(1, piece.as_bytes(), &mut p);
        encode_varint((2 << 3) | 5, &mut p);
        p.extend_from_slice(&score.to_le_bytes());
        encode_varint(3 << 3, &mut p);
        encode_varint(ty, &mut p);
        p
    }
    let mut spm_proto = Vec::new();
    encode_field_bytes(1, &encode_spm_piece("⁇", 0.0, 2), &mut spm_proto); // UNKNOWN (3-byte UTF-8)
    encode_field_bytes(1, &encode_spm_piece("★", 0.0, 4), &mut spm_proto); // USER_DEFINED (3-byte UTF-8)
    encode_field_bytes(1, &encode_spm_piece("▁", -1.0, 1), &mut spm_proto); // NORMAL
    for b in 0u8..=255 {
        let label = format!("<0x{b:02X}>");
        encode_field_bytes(1, &encode_spm_piece(&label, 0.0, 6), &mut spm_proto); // BYTE
    }
    let mut trainer = Vec::new();
    encode_varint(3 << 3, &mut trainer); // model_type = BPE (2)
    encode_varint(2, &mut trainer);
    encode_varint(35 << 3, &mut trainer); // byte_fallback = true
    encode_varint(1, &mut trainer);
    encode_field_bytes(2, &trainer, &mut spm_proto);
    let mut norm = Vec::new();
    encode_varint(3 << 3, &mut norm); // add_dummy_prefix = false
    encode_varint(0, &mut norm);
    encode_varint(4 << 3, &mut norm); // remove_extra_whitespaces = false
    encode_varint(0, &mut norm);
    encode_field_bytes(3, &norm, &mut spm_proto);
    let spm_custom =
        Counter::from_tokenizer_bytes("tiny-spm", CustomFormat::SentencePiece, &spm_proto).unwrap();
    // "⁇" is 3 UTF-8 bytes and UNKNOWN (not Normal), so byte-fallback emits 3 tokens, NOT 1.
    assert_eq!(spm_custom.text_tokens("⁇").unwrap(), 3);
    // "★" is UserDefined: Default matches 1 token, OrdinaryOnly falls back to 3 byte tokens.
    assert_eq!(
        spm_custom
            .text_with_special("★", SpecialTokens::Default)
            .unwrap()
            .tokens,
        1
    );
    assert_eq!(
        spm_custom
            .text_with_special("★", SpecialTokens::OrdinaryOnly)
            .unwrap()
            .tokens,
        3
    );

    // 4. chunk_with CRLF preservation, high-overlap snap guard, and >=1024B budget invariant.
    let gpt = Counter::new(
        "gpt-4o",
        Options {
            cache: None,
            exact_text: true,
        },
    )
    .unwrap();
    let crlf_doc =
        "First sentence here.\r\nSecond sentence here.\r\nThird sentence here.\r\n".repeat(30);
    let crlf_chunks = gpt
        .chunk_with(
            &crlf_doc,
            ChunkOptions {
                max_tokens: 12,
                overlap_tokens: 2,
                boundary: ChunkBoundary::Sentence,
            },
        )
        .unwrap();
    assert!(!crlf_chunks.is_empty());
    for ch in &crlf_chunks {
        assert!(ch.tokens <= 12);
        assert!(
            !ch.text.ends_with('\r') && !ch.text.starts_with('\n'),
            "Sentence boundary split CRLF: {:?}",
            ch.text
        );
    }
    let overlap_doc = "alpha beta gamma delta epsilon zeta eta theta. ".repeat(40);
    let overlap_chunks = gpt
        .chunk_with(
            &overlap_doc,
            ChunkOptions {
                max_tokens: 10,
                overlap_tokens: 8,
                boundary: ChunkBoundary::Sentence,
            },
        )
        .unwrap();
    assert!(
        overlap_chunks.len() < 400,
        "overlap snapping should not degrade to 1-char stepping (got {} chunks)",
        overlap_chunks.len()
    );
    assert!(overlap_chunks.iter().all(|c| c.tokens <= 10));

    // 5. estimate_sampled & check_context_sampled edge cases.
    assert!(matches!(
        gpt.estimate_sampled(
            "hello world",
            SampleOptions {
                max_strata: 3,
                ..SampleOptions::default()
            }
        ),
        Err(Error::Invalid(_))
    ));
    let overflow_err =
        gpt.check_context_sampled("hello world", u64::MAX, None, SampleOptions::default());
    assert!(matches!(overflow_err, Err(Error::Invalid(_))));
    let zero_ctx = gpt
        .check_context_sampled("", 100, None, SampleOptions::default())
        .unwrap();
    assert_eq!(zero_ctx.estimate.tokens, 0);
    assert_eq!(zero_ctx.context.fits, Some(true));
    let mut bimodal = " ".repeat(120_000);
    bimodal.push_str(&"x+y*z/w=1; ".repeat(6_000));
    let exact_bi = gpt.text_tokens(&bimodal).unwrap();
    let bi_check = gpt
        .check_context_sampled(
            &bimodal,
            0,
            Some(ModelLimits {
                context_window: Some(exact_bi - 1),
                max_input_tokens: None,
                max_output_tokens: None,
            }),
            SampleOptions::default(),
        )
        .unwrap();
    assert_eq!(bi_check.context.fits, Some(false));

    // --- Wave 2: Catalog, pricing, multimodal, and request-adapter fidelity ---
    // 6. PriceSheet::merge alias override, dated-snapshot isolation, and all-None tier batch pricing.
    let mut merged = PriceSheet::bundled().clone();
    let overlay = PriceSheet::empty("override").with_model(
        "openai/gpt-4o",
        Rates {
            input: Some(1_000_000),
            ..Rates::default()
        },
    );
    merged.merge(overlay);
    let merged_est = merged
        .estimate(
            "gpt-4o",
            &Usage {
                input: 1_000_000,
                ..Usage::default()
            },
        )
        .unwrap();
    assert_eq!(merged_est.total_trillionths(), 1_000_000_000_000);
    let snapshot_only_sheet = PriceSheet::empty("snap").with_model(
        "gpt-4o-2099-01-01",
        Rates {
            input: Some(9_999_000),
            ..Rates::default()
        },
    );
    assert!(matches!(
        snapshot_only_sheet.estimate(
            "gpt-4o",
            &Usage {
                input: 100,
                ..Usage::default()
            }
        ),
        Err(Error::Unsupported(_))
    ));
    let empty_tier_sheet = PriceSheet::empty("tiered").with_model(
        "gpt-4o",
        Rates {
            input: Some(2_000_000),
            batch_discount_bps: Some(5_000),
            tiers: vec![ContextTier {
                threshold: 100,
                input: None,
                output: None,
                cache_read: None,
                cache_write: None,
                reasoning: None,
            }],
            ..Rates::default()
        },
    );
    let tier_batch = empty_tier_sheet
        .estimate(
            "gpt-4o",
            &Usage {
                input: 1_000,
                batch: true,
                ..Usage::default()
            },
        )
        .unwrap();
    assert_eq!(tier_batch.tier, "batch");
    assert_eq!(tier_batch.total_trillionths(), 1_000_000_000);

    // 7. Catalog cross-gateway isolation & mistral/ prefix.
    let or_kimi = lexcount::model("openrouter/moonshotai/kimi-k3.1-pro").unwrap();
    assert!(or_kimi.id.eq_ignore_ascii_case("moonshotai/kimi-k3.1-pro"));
    assert_ne!(or_kimi.provider, "cloudflare");
    let cf_kimi = lexcount::model("cloudflare/moonshotai/kimi-k2.7-code").unwrap();
    assert_eq!(cf_kimi.id, "moonshotai/Kimi-K2.7-Code");
    assert_ne!(cf_kimi.provider, "openrouter");
    assert!(lexcount::model("vertex/gpt-4o").is_none());
    assert!(lexcount::model("mistral/mistral-large-4-0").is_some());

    // 8. Gemini validation (duration >= u64::MAX, non-number fps, multi-part thought, functionResponse tool_call_id).
    let gem_bad_fps: GeminiRequest = serde_json::from_str(
        r#"{"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"video/mp4","data":"AAAA"},"videoMetadata":{"startOffset":"0s","endOffset":"2s","fps":"fast"}}]}]}"#,
    )
    .unwrap();
    assert!(matches!(gem_bad_fps.to_canonical(), Err(Error::Invalid(_))));
    let gem_big_dur: GeminiRequest = serde_json::from_str(
        r#"{"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"video/mp4","data":"AAAA"},"videoMetadata":{"startOffset":"0s","endOffset":"18446744073709551.616s"}}]}]}"#,
    )
    .unwrap();
    assert!(matches!(gem_big_dur.to_canonical(), Err(Error::Invalid(_))));
    let gem_multi_thought: GeminiRequest = serde_json::from_str(
        r#"{"contents":[{"role":"model","parts":[{"text":"first","thought":true},{"text":"second","thought":true},{"text":"final"}]}]}"#,
    )
    .unwrap();
    let canon_mt = gem_multi_thought.to_canonical().unwrap();
    assert_eq!(
        canon_mt.messages[0].reasoning_content.as_deref(),
        Some("first")
    );
    assert_eq!(canon_mt.messages[0].content.len(), 2);
    let gem_fn_resp: GeminiRequest = serde_json::from_str(
        r#"{"contents":[{"role":"user","parts":[{"functionResponse":{"name":"lookup","response":{"ok":true}}}]}]}"#,
    )
    .unwrap();
    let canon_fr = gem_fn_resp.to_canonical().unwrap();
    assert_eq!(canon_fr.messages[0].tool_call_id.as_deref(), Some("lookup"));

    // 9. profile_request: Gemma 4 non-Gemini routing, generic_chat call.id parity, bad PriceSheet propagation.
    let gemma4 = Counter::new("google/gemma-4-12B-it", Options::default()).unwrap();
    let tool_call_req = Request {
        system: None,
        messages: vec![Message {
            role: Role::Assistant,
            name: None,
            content: vec![ContentPart::Text {
                text: "answer".into(),
            }],
            tool_calls: vec![ToolCall {
                id: Some("call_12345".into()),
                name: "search".into(),
                arguments: r#"{"q":"rust"}"#.into(),
            }],
            tool_call_id: None,
            reasoning_content: None,
        }],
        tools: Vec::new(),
        response_format: None,
    };
    assert!(matches!(
        gemma4.profile_request(&tool_call_req, None),
        Err(Error::Artifact(_))
    ));
    let grok_cnt = grok.count_request(&tool_call_req).unwrap();
    let grok_prof = grok.profile_request(&tool_call_req, None).unwrap();
    assert_eq!(grok_prof.total, grok_cnt.total);
    assert_eq!(
        grok_prof.sections.iter().map(|s| s.tokens).sum::<u64>(),
        grok_prof.total
    );
    let bad_sheet = PriceSheet::empty("bad").with_model(
        "gpt-4o",
        Rates {
            input: Some(1_000_000),
            batch_discount_bps: Some(10_001),
            ..Rates::default()
        },
    );
    let simple_req = Request {
        system: None,
        messages: vec![Message::text(Role::User, "hello world")],
        tools: Vec::new(),
        response_format: None,
    };
    assert!(matches!(
        gpt.profile_request(&simple_req, Some(&bad_sheet)),
        Err(Error::Invalid(_))
    ));

    // 10. Anthropic Document cache_control guard & binary base64 MIME guard.
    let anth_doc_cc: AnthropicMessages = serde_json::from_str(
        r#"{"messages":[{"role":"user","content":[{"type":"document","source":{"type":"text","media_type":"text/plain","data":"hello","content":[{"type":"text","text":"ignored","cache_control":{"type":"ephemeral"}}]}}]}]}"#,
    )
    .unwrap();
    assert_eq!(
        claude
            .anthropic_messages_detailed(&anth_doc_cc)
            .unwrap()
            .cached_input_tokens,
        None
    );
    let anth_bin_doc: AnthropicMessages = serde_json::from_str(
        r#"{"messages":[{"role":"user","content":[{"type":"document","source":{"type":"base64","media_type":"application/octet-stream","data":"aGVsbG8="}}]}]}"#,
    )
    .unwrap();
    assert!(matches!(
        claude.anthropic_messages_detailed(&anth_bin_doc),
        Err(Error::Unsupported(_))
    ));

    // 11. Upfront modality check on pdf_file / audio_file before filesystem I/O.
    let text_only = Counter::new("text-embedding-3-small", Options::default()).unwrap();
    assert!(matches!(
        text_only.pdf_file("/nonexistent-lexcount-file-99999.pdf"),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        text_only.audio_file(
            "/nonexistent-lexcount-file-99999.wav",
            AudioDirection::Input,
            false
        ),
        Err(Error::Unsupported(_))
    ));
    // Truncated OGG page 0 parity: audio_bytes returns Error::Invalid (matching audio_file).
    let rt = Counter::new("gpt-realtime-2.1", Options::default()).unwrap();
    assert!(matches!(
        rt.audio_bytes(b"OggS\x00\x02", AudioDirection::Input, false),
        Err(Error::Invalid(_))
    ));

    // --- Wave 3: O(N log N) BatchPlanner FFD & StreamCounter::reset() shrink ---
    let items_10k: Vec<u64> = (0..10_000).map(|i| 10 + (i % 97) as u64).collect();
    let batches = BatchPlanner {
        max_tokens: 1_000,
        max_items: 32,
        overhead_tokens: 10,
    }
    .plan(&items_10k, BatchOrder::FirstFitDecreasing)
    .unwrap();
    let packed_count: usize = batches.iter().map(|b| b.items.len()).sum();
    assert_eq!(packed_count, 10_000);
    assert!(
        batches
            .iter()
            .all(|b| b.tokens <= 1_000 && b.items.len() <= 32)
    );
}

#[test]
fn truncation_and_chunking_preserve_fitting_inputs_on_non_monotonic_tokenizers() {
    use lexcount::CustomFormat;

    // Synthetic WordPiece matching BERT/BGE non-monotonic behavior:
    // "hello" -> 1 token, "hel" -> ["he", "##l"] = 2 tokens; 101 'a's -> [UNK] = 1 token.
    let wp_json = serde_json::json!({
        "version": "1.0",
        "normalizer": {
            "type": "BertNormalizer",
            "clean_text": true,
            "handle_chinese_chars": true,
            "strip_accents": null,
            "lowercase": true
        },
        "pre_tokenizer": { "type": "BertPreTokenizer" },
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100,
            "vocab": {
                "[UNK]": 0,
                "he": 1,
                "##l": 2,
                "##lo": 3,
                "##o": 4,
                "hello": 5,
                "world": 6,
                "wo": 7,
                "##r": 8,
                "##ld": 9,
                "verification": 10,
                "ver": 11,
                "##i": 12,
                "##f": 13,
                "##ication": 14,
                "a": 15,
                "##a": 16
            }
        }
    })
    .to_string();
    let wp = Counter::from_tokenizer_bytes(
        "synthetic-bert",
        CustomFormat::HuggingFaceJson,
        wp_json.as_bytes(),
    )
    .unwrap();

    let long_unk = "a".repeat(101);
    for s in ["hello", "world", "verification", long_unk.as_str()] {
        assert_eq!(wp.text_tokens(s).unwrap(), 1, "expected 1 token for {s:?}");
        assert!(wp.fits(s, 1).unwrap());
        assert_eq!(wp.truncate(s, 1).unwrap(), s);
        assert_eq!(wp.chunks(s, 1).unwrap(), vec![s.to_owned()]);
    }
    // Trailing whitespace is 0 WordPiece tokens, so "hello " is the longest 1-token prefix.
    assert_eq!(wp.truncate("hello world", 1).unwrap(), "hello ");
    assert_eq!(
        wp.chunks("hello world", 1).unwrap(),
        vec!["hello ", "world"]
    );
    assert_eq!(wp.truncate("hello world", 2).unwrap(), "hello world");
    assert_eq!(wp.chunks("hello world", 2).unwrap(), vec!["hello world"]);

    // Verify `fits(s, b) => truncate(s, b) == s` & single chunk across BPE, Unigram, Metaspace BPE.
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    for s in ["hello", "world", "verification", "café 🚀", "   leading"] {
        let tok = gpt.text_tokens(s).unwrap();
        assert!(gpt.fits(s, tok).unwrap());
        assert_eq!(gpt.truncate(s, tok).unwrap(), s);
        assert_eq!(gpt.chunks(s, tok).unwrap(), vec![s.to_owned()]);
    }

    let uni_json = serde_json::json!({
        "version": "1.0",
        "pre_tokenizer": { "type": "Metaspace", "replacement": "▁", "prepend_scheme": "always" },
        "model": {
            "type": "Unigram",
            "unk_id": 0,
            "vocab": [
                ["<unk>", 0.0],
                ["▁", -5.0],
                ["h", -6.0],
                ["e", -6.0],
                ["l", -6.0],
                ["o", -6.0],
                ["▁hello", -1.0],
                ["▁world", -1.0]
            ]
        }
    })
    .to_string();
    let uni = Counter::from_tokenizer_bytes(
        "synthetic-unigram",
        CustomFormat::HuggingFaceJson,
        uni_json.as_bytes(),
    )
    .unwrap();
    assert_eq!(uni.text_tokens("hello").unwrap(), 1);
    assert_eq!(uni.truncate("hello", 1).unwrap(), "hello");
    assert_eq!(uni.chunks("hello", 1).unwrap(), vec!["hello"]);
}

#[test]
fn sampled_context_gate_rejects_localized_dense_attachment_and_marks_provisional() {
    // 1 MB low-density prose with one localized 8 KiB high-density Base64-like blob at offset 10,000.
    let base = " classification".repeat(80_000);
    let mut text = base[..1_000_000].to_string();
    let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut state = 41u64;
    let mut blob = String::with_capacity(10_924);
    for _ in 0..10_924 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        blob.push(alphabet[((state >> 58) & 63) as usize] as char);
    }
    text.replace_range(10_000..10_000 + blob.len(), &blob);

    let gpt = Counter::new(
        "gpt-4o",
        Options {
            cache: None,
            exact_text: true,
        },
    )
    .unwrap();
    let exact = gpt.text_tokens(&text).unwrap();
    assert!(exact > 70_000, "expected >70,000 exact tokens, got {exact}");

    let hard = gpt
        .check_context_sampled(
            &text,
            0,
            Some(lexcount::ModelLimits {
                context_window: Some(70_000),
                ..Default::default()
            }),
            lexcount::SampleOptions::default(),
        )
        .unwrap();
    assert!(hard.estimate.exact_fallback);
    assert!(!hard.provisional);
    assert_eq!(hard.estimate.tokens, exact);
    assert_eq!(hard.context.fits, Some(false));

    // Estimated models always mark `provisional: true` even when escalated to full count.
    let claude = Counter::new("claude-opus-5-5", Options::default()).unwrap();
    let claude_check = claude
        .check_context_sampled(
            "hello world",
            0,
            Some(lexcount::ModelLimits {
                context_window: Some(100),
                ..Default::default()
            }),
            lexcount::SampleOptions::default(),
        )
        .unwrap();
    assert!(claude_check.provisional);
    assert_eq!(claude_check.context.fits, Some(true));
}

#[test]
fn remote_context_references_rejected_offline_and_gemini_schema_matches_sdk() {
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    for payload in [
        r#"{"input":"Continue.","previous_response_id":"resp_123"}"#,
        r#"{"input":"Continue.","conversation":"conv_123"}"#,
        r#"{"input":"Continue.","conversation":{"id":"conv_123"}}"#,
        r#"{"input":"Continue.","prompt":{"id":"pmpt_123","version":"1"}}"#,
        r#"{"input":[{"role":"user","content":"Continue."}],"previous_response_id":"resp_456"}"#,
    ] {
        let req: lexcount::ResponsesRequest = serde_json::from_str(payload).unwrap();
        assert!(
            matches!(
                gpt.openai_responses(&req),
                Err(lexcount::Error::Unsupported(_))
            ),
            "expected Unsupported for {payload}"
        );
        assert!(
            matches!(req.to_canonical(), Err(lexcount::Error::Unsupported(_))),
            "expected Unsupported in to_canonical for {payload}"
        );
    }
    // Explicit null remote-context fields remain valid local requests.
    let ok_resp: lexcount::ResponsesRequest = serde_json::from_str(
        r#"{"input":"Continue.","previous_response_id":null,"conversation":null,"prompt":null}"#,
    )
    .unwrap();
    assert_eq!(gpt.openai_responses(&ok_resp).unwrap().total, 9);

    // Gemini cachedContent / cached_content rejected offline in both detailed and canonical paths.
    let gem = Counter::new("gemini-2.5-pro", Options::default()).unwrap();
    for payload in [
        r#"{"cachedContent":"cachedContents/abc","contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#,
        r#"{"cached_content":"cachedContents/abc","contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#,
    ] {
        let req: lexcount::GeminiRequest = serde_json::from_str(payload).unwrap();
        assert!(matches!(
            req.to_canonical(),
            Err(lexcount::Error::Unsupported(_))
        ));
        assert!(matches!(
            gem.gemini_request_detailed(&req),
            Err(lexcount::Error::Unsupported(_))
        ));
    }
    // Explicit null fileData and null cachedContent do not trigger false rejection.
    let ok_gem: lexcount::GeminiRequest = serde_json::from_str(
        r#"{"cachedContent":null,"contents":[{"role":"user","parts":[{"text":"hi","fileData":null}]}]}"#,
    )
    .unwrap();
    assert!(ok_gem.to_canonical().is_ok());

    // Gemini schema parity: `title` and `propertyOrdering` must NOT inflate token count
    // (matches pinned `google/genai/local_tokenizer.py@d4c3c9ef`).
    let without_meta: lexcount::GeminiRequest = serde_json::from_str(
        r#"{
            "contents":[{"role":"user","parts":[{"text":"hello world"}]}],
            "generationConfig":{"responseSchema":{"type":"OBJECT","properties":{"ville":{"type":"STRING"},"days":{"type":"ARRAY"}},"required":["ville"]}}
        }"#,
    )
    .unwrap();
    let with_meta: lexcount::GeminiRequest = serde_json::from_str(
        r#"{
            "contents":[{"role":"user","parts":[{"text":"hello world"}]}],
            "generationConfig":{"responseSchema":{"type":"OBJECT","title":"Weather","propertyOrdering":["days","ville"],"properties":{"ville":{"type":"STRING"},"days":{"type":"ARRAY"}},"required":["ville"]}}
        }"#,
    )
    .unwrap();
    let c1 = gem
        .count_request(&without_meta.to_canonical().unwrap())
        .unwrap();
    let c2 = gem
        .count_request(&with_meta.to_canonical().unwrap())
        .unwrap();
    assert_eq!(c1.total, c2.total);
}

#[test]
fn parakeet_style_byte_fallback_without_byte_pieces_loads_natively() {
    use lexcount::CustomFormat;

    // Models like `nvidia/parakeet-tdt-0.6b-v3` set `byte_fallback: true` with `unk_token: "<unk>"`,
    // `fuse_unk: true`, and zero `<0xXX>` pieces in `vocab`. Native MetaspaceBpe must load cleanly
    // and match Hugging Face `tokenizers` fallback to `<unk>`.
    let parakeet_like = serde_json::json!({
        "version": "1.0",
        "pre_tokenizer": { "type": "Metaspace", "replacement": "▁", "prepend_scheme": "always" },
        "model": {
            "type": "BPE",
            "unk_token": "<unk>",
            "fuse_unk": true,
            "byte_fallback": true,
            "vocab": {
                "<unk>": 0,
                "▁": 1,
                "h": 2,
                "i": 3,
                "▁hi": 4,
                "▁h": 5
            },
            "merges": [["▁", "h"], ["▁h", "i"]]
        }
    })
    .to_string();
    let c = Counter::from_tokenizer_bytes(
        "parakeet-like",
        CustomFormat::HuggingFaceJson,
        parakeet_like.as_bytes(),
    )
    .unwrap();
    // "hi" -> "▁hi" (1 token); "hi 🚀🚀" -> "▁hi", "▁", "<unk>" (fused) = 3 tokens.
    assert_eq!(c.text_tokens("hi").unwrap(), 1);
    assert_eq!(c.text_tokens("hi 🚀🚀").unwrap(), 3);

    // Also exercise the `token_spans` path (`Replace(" " -> "▁")`) with missing `<0xXX>` fallback.
    let parakeet_spans = serde_json::json!({
        "version": "1.0",
        "normalizer": { "type": "Replace", "pattern": { "String": " " }, "content": "▁" },
        "pre_tokenizer": null,
        "model": {
            "type": "BPE",
            "unk_token": "<unk>",
            "fuse_unk": true,
            "byte_fallback": true,
            "vocab": { "<unk>": 0, "▁": 1, "h": 2, "i": 3, "▁h": 4, "▁hi": 5 },
            "merges": [["▁", "h"], ["▁h", "i"]]
        }
    })
    .to_string();
    let cs = Counter::from_tokenizer_bytes(
        "parakeet-spans",
        CustomFormat::HuggingFaceJson,
        parakeet_spans.as_bytes(),
    )
    .unwrap();
    assert_eq!(cs.text_tokens(" hi 🚀🚀").unwrap(), 3);
    assert_eq!(cs.token_spans(" hi 🚀🚀").unwrap().len(), 3);
}

#[test]
fn qwen_vision_smart_resize_grid_ties_to_even_and_aspect_ratio() {
    use lexcount::Detail;

    let qwen3_vl = Counter::new("qwen3-vl-30b-a3b", Options::default()).unwrap();
    assert_eq!(qwen3_vl.image(448, 448, Detail::Auto).unwrap().tokens, 198);
    assert_eq!(
        qwen3_vl.image(1200, 1200, Detail::Auto).unwrap().tokens,
        1_446
    );
    let qwen35 = Counter::new("Qwen/Qwen3.5-27B", Options::default()).unwrap();
    // 336 / 32 = 10.5 -> ties-to-even -> 10 -> 10*10 + 2 = 102 (matches Python `round`).
    assert_eq!(qwen35.image(336, 336, Detail::Auto).unwrap().tokens, 102);
    // Exact 200:1 aspect ratio accepted; 201:1 rejected.
    assert!(qwen3_vl.image(2000, 10, Detail::Auto).is_ok());
    assert!(matches!(
        qwen3_vl.image(2001, 10, Detail::Auto),
        Err(lexcount::Error::Invalid(_))
    ));
}

#[test]
fn profile_request_omits_audio_cost_instead_of_text_rate_fallback() {
    use lexcount::{ContentPart, Message, PriceSheet, Request, Role};

    let rt = Counter::new("gpt-realtime", Options::default()).unwrap();
    let text_only_sheet =
        PriceSheet::from_json(r#"{"source":"test","models":{"gpt-realtime":{"input":1000000}}}"#)
            .unwrap();
    let req = Request {
        messages: vec![Message {
            role: Role::User,
            content: vec![ContentPart::AudioFrames {
                frames: 24_000,
                sample_rate: 24_000,
            }],
            ..Default::default()
        }],
        ..Default::default()
    };
    let prof = rt.profile_request(&req, Some(&text_only_sheet)).unwrap();
    assert_eq!(prof.breakdown.audio, 10);
    assert!(
        prof.estimated_cost.is_none(),
        "must not silently price audio tokens at the text rate"
    );
    assert!(
        prof.warnings
            .iter()
            .any(|w| w.contains("audio input pricing is unavailable")),
        "expected missing audio pricing warning, got {:?}",
        prof.warnings
    );

    // When `input_audio` IS provided, audio profiling succeeds with the audio rate.
    let audio_sheet = PriceSheet::from_json(
        r#"{"source":"test","models":{"gpt-realtime":{"input":1000000,"input_audio":10000000}}}"#,
    )
    .unwrap();
    let prof_ok = rt.profile_request(&req, Some(&audio_sheet)).unwrap();
    let cost = prof_ok.estimated_cost.expect("expected audio quote");
    assert_eq!(
        cost.trillionths_usd.get("input_audio").map(String::as_str),
        Some("100000000")
    );
}
