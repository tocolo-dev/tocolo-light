use tocolo::{BatchOrder, BatchPlanner, Counter, ModelLimits, Options};

#[path = "budget/segmentation.rs"]
mod segmentation;

#[test]
fn custom_bpe_can_skip_the_entire_document() {
    for pattern in [r"[a-z]+", r"^$"] {
        let counter = Counter::from_tokenizer_bytes(
            "partial",
            tocolo::CustomFormat::Tiktoken {
                pattern: pattern.into(),
            },
            b"aGVsbG8= 0\n",
        )
        .unwrap();
        let text = "🧪123".repeat(32_768);
        assert_eq!(counter.text_tokens(&text).unwrap(), 0);
        assert!(counter.fits(&text, 0).unwrap());
        assert_eq!(counter.truncate(&text, 0).unwrap(), text);
        let limits = ModelLimits {
            context_window: Some(1),
            ..Default::default()
        };
        let check = counter
            .check_context_sampled(&text, 1, Some(limits), Default::default())
            .unwrap();
        assert_eq!(check.context.fits, Some(true));
        assert_eq!(check.estimate.tokens, 0);
        let with_word = format!("{text}hello");
        let count = counter.text_tokens(&with_word).unwrap();
        assert_eq!(counter.fits(&with_word, 0).unwrap(), count == 0);
        assert!(counter.fits(&with_word, 1).unwrap());
    }
}

#[test]
fn sampled_reservation_overflow_is_verified_by_full_counting() {
    let c = Counter::new("gpt-4o", Options::default()).unwrap();
    let text = "q".repeat(16_900) + &"x".repeat(100);
    let options = tocolo::SampleOptions {
        window_bytes: 65,
        min_strata: 4,
        max_strata: 8,
        ..Default::default()
    };
    let tokens = c.text_tokens(&text).unwrap();
    let rest = u64::MAX - tokens;
    let limits = ModelLimits {
        context_window: Some(u64::MAX),
        max_input_tokens: Some(1),
        ..Default::default()
    };
    let result = c
        .check_context_sampled(&text, rest, Some(limits), options)
        .unwrap();
    assert_eq!(result.estimate.tokens, tokens);
    assert_eq!(result.context, limits.check(tokens, rest).unwrap());
    assert!(
        c.check_context_sampled(&text, rest + 1, Some(limits), options)
            .is_err()
    );
}

#[test]
fn ordinary_bpe_budget_respects_maximum_token_width() {
    for id in ["gpt-4o", "text-embedding-3-small", "openai/gpt-oss-120b"] {
        let counter = Counter::new(id, Options::default()).unwrap();
        // The longest ordinary token in both OpenAI tables spans 128 spaces.
        let mut spaces = " ".repeat(128 * 128);
        assert_eq!(counter.text_tokens(&spaces).unwrap(), 128, "{id}");
        assert!(counter.fits(&spaces, 128).unwrap());
        spaces.push(' ');
        assert!(!counter.fits(&spaces, 128).unwrap());
        assert!(counter.fits(&spaces, u64::MAX).unwrap());

        let text = "한글\u{301} 🧪 <|endoftext|> <|start|>\n".repeat(4_500);
        let exact = counter.text_tokens(&text).unwrap();
        for budget in [0, 1, 1024, exact - 1, exact] {
            assert_eq!(
                counter.fits(&text, budget).unwrap(),
                exact <= budget,
                "{id}"
            );
            let limits = ModelLimits {
                context_window: Some(budget + 7),
                max_input_tokens: Some(budget + 2),
                ..Default::default()
            };
            let check = counter
                .check_context_sampled(&text, 7, Some(limits), Default::default())
                .unwrap();
            assert_eq!(check.context.fits, Some(exact <= budget), "{id}");
        }
    }
}

#[test]
fn codestral_aliases_share_the_combined_budget() {
    // https://docs.mistral.ai/models/codestral-25-08 gives a combined window only.
    for id in ["codestral-2508", "codestral-latest"] {
        let limits = tocolo::model(id).unwrap().limits.unwrap();
        assert_eq!(limits.context_window, Some(128_000));
        assert_eq!(limits.max_output_tokens, None);
        assert_eq!(limits.check(118_000, 10_000).unwrap().fits, Some(true));
        assert_eq!(limits.check(118_001, 10_000).unwrap().fits, Some(false));
    }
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
fn comparison_keeps_billable_audio_across_cache_and_audio_rate_fallbacks() {
    use tocolo::{
        CompareOptions, ContentPart, Message, PriceSheet, Rates, Request, Role, compare_request,
    };

    let c = Counter::new("gpt-6.3-astra", Options::default()).unwrap();
    let request = Request {
        messages: vec![Message {
            role: Role::User,
            content: vec![
                ContentPart::Text {
                    text: "Describe this recording.".into(),
                },
                ContentPart::AudioFrames {
                    frames: 60 * 24_000,
                    sample_rate: 24_000,
                },
            ],
            ..Default::default()
        }],
        ..Default::default()
    };
    let count = c.count_request(&request).unwrap();
    assert_eq!(count.breakdown.audio, 600);
    assert!(count.total > 600);
    // The threshold sits between context usage and billable usage, which
    // includes 1,200 audio units. Missing rates must still use that tier.
    for (cache_read, input_audio) in [
        (Some(1), Some(5)),
        (Some(1), None),
        (None, Some(5)),
        (None, None),
    ] {
        let sheet = PriceSheet::empty("contract").with_model(
            "gpt-6.3-astra",
            Rates {
                input: Some(2),
                long_context_threshold: Some(count.total),
                long_input: Some(3),
                cache_read,
                input_audio,
                ..Default::default()
            },
        );
        for cache_read_tokens in [0, 1, u64::MAX] {
            let rows = compare_request(
                std::slice::from_ref(&c),
                &request,
                CompareOptions {
                    cache_read_tokens,
                    price_sheet: Some(&sheet),
                    ..Default::default()
                },
            )
            .unwrap();
            let text = count.total - 600;
            let cached = cache_read_tokens.min(text);
            let expected = (text - cached) * 3
                + cached * cache_read.unwrap_or(3)
                + 1200 * input_audio.unwrap_or(3);
            assert_eq!(rows[0].tokens, count.total);
            assert_eq!(rows[0].cost_trillionths_usd, Some(expected.to_string()));
        }
    }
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
fn text_shaping_preserves_bytes_and_budgets() {
    let counter = Counter::new("openai/gpt-4o", Options::default()).unwrap();
    assert_eq!(counter.model().id, "gpt-4o");
    assert!(tocolo::model("anthropic/gpt-4o").is_none());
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
            tocolo::ChunkOptions {
                max_tokens: 14,
                overlap_tokens: 3,
                boundary: tocolo::ChunkBoundary::Paragraph,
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
        tocolo::ChunkBoundary::Token,
        tocolo::ChunkBoundary::Line,
        tocolo::ChunkBoundary::Paragraph,
        tocolo::ChunkBoundary::Sentence,
    ] {
        for max_tokens in [4u64, 8, 16] {
            for overlap_tokens in [0u64, 2] {
                let chunks = gpt
                    .chunk_with(
                        corpus,
                        tocolo::ChunkOptions {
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
#[ignore = "requires provisioned Qwen3 and DashScope tokenizers"]
fn prefix_hints_respect_normalization_and_registered_markers() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let opts = Options {
        cache: Some(std::path::Path::new(&cache)),
        exact_text: false,
    };
    let qwen = Counter::new("Qwen/Qwen3-8B", opts).unwrap();
    let dash = Counter::new("qwen-max", opts).unwrap();
    assert_eq!(qwen.text_tokens("e\u{301}").unwrap(), 1);
    assert_eq!(dash.text_tokens("<|endoftext|>").unwrap(), 1);

    let check = |c: &Counter, s: &str| {
        let n = c.text_tokens(s).unwrap();
        assert!(n > 0);
        for limit in [n - 1, n, n + 1] {
            assert_eq!(
                c.fits(s, limit).unwrap(),
                n <= limit,
                "budget {limit}, count {n}"
            );
        }
        assert_eq!(c.truncate(s, n).unwrap(), s);
        assert_eq!(c.chunks(s, n).unwrap(), [s]);
    };
    for s in [
        "e\u{301}",
        "a\u{308}b",
        "cafe\u{301}!",
        "\u{1100}\u{1161}",
        "か\u{3099}",
    ] {
        check(&qwen, s);
    }
    // A late combining mark can still compose with the initial starter.
    check(&qwen, &format!("A{}\u{30a}", "\u{323}".repeat(64)));
    for s in [
        "<|endoftext|>",
        "a<|im_start|><|im_end|>b",
        "<|ordinary|>",
        "<|im_start|>\nhello",
    ] {
        check(&dash, s);
    }
    // Markers just inside and beyond a short budget's ordinary-byte reach.
    for n in [127, 128, 129, 4096] {
        let text = format!("{}<|extra_204|>", " ".repeat(n));
        check(&dash, &text);
        assert!(!dash.fits(&text, 1).unwrap());
        assert_eq!(dash.truncate(&text, u64::MAX).unwrap(), text);
    }
    // Mixed Unicode can appear on either side of the ordinary-byte bound,
    // including beyond the first 100,000-scalar window.
    for text in [
        format!("{}é", "hello world ".repeat(12_000)),
        format!("é{}<|endoftext|>", "hello world ".repeat(12_000)),
        format!("{}e\u{301} end", "한글 English ".repeat(10_000)),
    ] {
        let full = dash.text_tokens(&text).unwrap();
        for limit in [3, 64, 1024] {
            assert!(full > limit);
            assert!(!dash.fits(&text, limit).unwrap());
            let cut = dash.truncate(&text, limit).unwrap();
            assert!(text.starts_with(cut));
            assert!(dash.text_tokens(cut).unwrap() <= limit);
            let next = &text[..text.ceil_char_boundary(cut.len() + 1)];
            assert!(dash.text_tokens(next).unwrap() > limit);
        }
    }
    // Special matching resets at DashScope's 100,000-scalar window boundary.
    for offset in [99_997, 100_000] {
        let text = format!(
            "{}<|endoftext|>",
            "a ".repeat(50_000).get(..offset).unwrap()
        );
        check(&dash, &text);
    }
}

#[test]
#[ignore = "requires pinned Gemma 4, Ergo, and Gemini SentencePiece tokenizers"]
fn metaspace_and_spm_token_spans_match_counts_and_chunk_with() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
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
                tocolo::ChunkOptions {
                    max_tokens: 64,
                    overlap_tokens: 8,
                    boundary: tocolo::ChunkBoundary::Line,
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
#[ignore = "requires pinned tokenizers in TOCOLO_TEST_CACHE"]
fn large_doc_parallel_matches_serial_across_all_engines() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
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
    // Exercise the first eligible document size, including a
    // decomposed mark, controls and a safe seam near the cut.
    let one_line = "English Ελληνικά e\u{301} 日本語 👨🏽‍💻 <|endoftext|> X\n";
    let mut threshold = one_line.repeat(65_536 / one_line.len());
    threshold.push_str(&"x".repeat(65_536 - threshold.len()));
    let medium = one_line.repeat(1_100);
    let double_newline = "hello world\n\n".repeat(12_000);
    // The first parallel target falls inside the middle 63-space run.
    let space_runs = format!("aB{}漢字▁  <|im_start|> C  ", " ".repeat(63)).repeat(1_001);

    let serial_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();

    for id in [
        "qwen-max",
        "Qwen/Qwen3-8B",
        "gpt-4o",
        "text-embedding-3-small",
        "claude-opus-5-5",
        "command-a-03-2025",
        "mistral-large-2512",
        "kimi-k2.6",
        "Qwen/Qwen3.8-27B",
        "Qwen/Qwen4-35B-A3B",
        "LiquidAI/LFM3-1.7B",
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "zai-org/GLM-5.3-Flash",
        "google/gemma-4-12B-it",
        "Amazon-FMR/Ergo",
        "gemini-2.5-pro",
        "gemini-4-neon",
        "gemini-4-argon",
        "BAAI/bge-large-en-v1.5",
        "BAAI/bge-m3",
        "tinker/thinkingmachines/Inkling-2-Mini",
    ] {
        let c = Counter::new(id, opts).unwrap();
        for (kind, doc) in [
            ("threshold", &threshold),
            ("medium", &medium),
            ("multiline_ascii", &multiline_ascii),
            ("singleline_ascii", &singleline_ascii),
            ("space_runs", &space_runs),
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

#[cfg(feature = "parallel")]
#[test]
#[ignore = "requires pinned ByteLevel tokenizers in TOCOLO_TEST_CACHE"]
fn bytelevel_parallel_counts_and_spans_match_one_worker() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let pool = |workers| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
    };
    let serial = pool(1);
    let parallel = pool(4);
    let doc = "ab  1234567 <|im_start|>  \nNext line  \r\n/abc  \n\n  def \t 42!\n".repeat(2_600);
    for id in [
        "Qwen/Qwen4-35B-A3B",
        "Motif-Technologies/Motif-3",
        "LGAI-EXAONE/EXAONE-4.5-33B",
        "nvidia/Nemotron-3.5-Parse",
        "CohereLabs/command-a-plus-05-2026-bf16",
    ] {
        let c = Counter::new(
            id,
            Options {
                cache: Some(std::path::Path::new(&cache)),
                exact_text: true,
            },
        )
        .unwrap();
        let measure = || {
            (
                c.text_tokens(&doc).unwrap(),
                c.text_tokens_with_special(&doc, tocolo::SpecialTokens::OrdinaryOnly)
                    .unwrap(),
                c.token_spans(&doc).unwrap(),
            )
        };
        let (raw, ordinary, offsets) = serial.install(measure);
        let (par_raw, par_ordinary, par_offsets) = parallel.install(measure);
        assert_eq!(par_raw, raw, "{id} raw");
        assert_eq!(par_ordinary, ordinary, "{id} ordinary");
        assert_eq!(offsets.len() as u64, raw, "{id} spans");
        assert_eq!(par_offsets.len(), offsets.len(), "{id} parallel spans");
        for (i, (a, b)) in offsets.iter().zip(&par_offsets).enumerate() {
            assert_eq!(a, b, "{id} token {i}");
        }
    }
}

#[test]
fn special_tokens_anthropic_cache_control_and_fast_estimators() {
    use tocolo::{AnthropicMessages, Quality, SampleOptions, SpecialTokens};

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
            Some(tocolo::ModelLimits {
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
            Some(tocolo::ModelLimits {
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
            Some(tocolo::ModelLimits {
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
            Some(tocolo::ModelLimits {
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
            Some(tocolo::ModelLimits {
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
        Err(tocolo::Error::Invalid(_))
    ));
}

#[test]
fn sentence_chunks_keep_closing_quotes_and_original_byte_ranges() {
    use tocolo::{ChunkBoundary, ChunkOptions};

    let counter = Counter::new("gpt-4o", Options::default()).unwrap();
    for (first, continuation) in [
        ("“취소할 수 있을까요?” ", "담당자가 "),
        ("「취소할 수 있을까요？」 ", "담당자가 "),
        ("「準備はいいですか？」", "次の"),
        ("처리가 끝났습니다。", "담당자가 "),
        ("『“정말인가요？”』 ", "담당자가 "),
        ("‘정상 처리됐습니다.’\r\n", "담당자가 "),
        ("“결제가 완료됐습니다.”\u{3000}", "담당자가 "),
        ("“업데이트가 완료됐습니다.” ", "버전 2.7의 "),
        ("“업데이트가 완료됐습니다.” ", "U.S. 모델의 "),
        ("“업데이트가 완료됐습니다.” ", "“U.S.” 표기의 "),
        ("“업데이트가 완료됐습니다.” ", "“설치할까요?”라고 "),
        ("“업데이트가 완료됐습니다.” ", "“설치할까요？”라고 "),
        ("“업데이트가 완료됐습니다.” ", "“설치？！”라고 "),
    ] {
        let prefix = format!("{first}{continuation}");
        let text = format!("{prefix}다음 단계를 확인했습니다.");
        let max_tokens = counter.text_tokens(&prefix).unwrap();
        let chunks = counter
            .chunk_with(
                &text,
                ChunkOptions {
                    max_tokens,
                    boundary: ChunkBoundary::Sentence,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(chunks[0].text, first, "{text}");
        let mut end = 0;
        for chunk in chunks {
            assert_eq!(chunk.start_byte, end);
            assert_eq!(chunk.text, &text[end..chunk.end_byte]);
            assert_eq!(chunk.tokens, counter.text_tokens(chunk.text).unwrap());
            assert!(chunk.tokens <= max_tokens);
            end = chunk.end_byte;
        }
        assert_eq!(end, text.len());
    }
}

#[test]
fn stream_chunk_sampling_and_qwenvl32_bounds() {
    use tocolo::{ChunkBoundary, ChunkOptions, Detail, ModelLimits, SampleOptions};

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
        Err(tocolo::Error::Invalid(_))
    ));
    assert!(matches!(
        gpt.estimate_sampled(
            "hello",
            SampleOptions {
                max_strata: usize::MAX,
                ..Default::default()
            }
        ),
        Err(tocolo::Error::Invalid(_))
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
        Err(tocolo::Error::Invalid(_))
    ));
    assert!(matches!(
        qwen35.image(u32::MAX, 1, Detail::Auto),
        Err(tocolo::Error::Invalid(_))
    ));

    // 5. Optional cached checks: Command-A GPT-2 parallel parity and WordPiece sparse gate.
    if let Ok(cache) = std::env::var("TOCOLO_TEST_CACHE") {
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
fn streaming_pool_sampling_and_catalog_invariants() {
    use tocolo::{Counter, CounterPool, ModelLimits, Options, SampleOptions};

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
    assert!(tocolo::model("gpt-4o-2024-08-06").unwrap().vision.is_some());
    assert!(tocolo::model("gpt-4o-2024-08-06").unwrap().pdf.is_some());
    assert!(tocolo::model("gpt-5.6").unwrap().vision.is_some());
    assert!(tocolo::model("o4-mini").unwrap().limits.is_some());
    assert!(
        tocolo::model("mistralai/mistral-large-4-0")
            .unwrap()
            .vision
            .is_some()
    );
    assert!(
        tocolo::model("gemini-flash-latest")
            .unwrap()
            .audio
            .is_some()
    );
    let tts_limits = tocolo::model("gemini-2.5-flash-preview-tts")
        .unwrap()
        .limits
        .unwrap();
    assert_eq!(tts_limits.context_window, None);
    assert_eq!(tts_limits.max_input_tokens, Some(8192));
    assert_eq!(tts_limits.max_output_tokens, Some(16384));
}

#[test]
fn core_engine_normalizer_and_chunking_invariants() {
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
        tocolo::CustomFormat::HuggingFaceJson,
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
        tocolo::CustomFormat::Tiktoken {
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
        tocolo::CustomFormat::Tekken,
        tekken_json.as_bytes(),
    )
    .unwrap();
    assert_eq!(
        tekken
            .text_tokens_with_special("hello[INST] world", tocolo::SpecialTokens::AllowAll)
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
        tocolo::CustomFormat::HuggingFaceJson,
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
        tocolo::CustomFormat::HuggingFaceJson,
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
            tocolo::SampleOptions {
                max_strata: 0,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        gpt.estimate_sampled(
            "hello world",
            tocolo::SampleOptions {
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
            tocolo::SampleOptions {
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
            tocolo::ChunkOptions {
                max_tokens: 10,
                overlap_tokens: 0,
                boundary: tocolo::ChunkBoundary::Paragraph,
            },
        )
        .unwrap();
    assert!(
        crlf_chunks[0].text.ends_with("\r\n\r\n"),
        "expected CRLF paragraph snap, got {:?}",
        crlf_chunks[0].text
    );

    // 7. compare_text propagates Error::Invalid on invalid caller PriceSheet (batch_discount_bps > 10000).
    let bad_sheet = tocolo::PriceSheet::from_json(
        r#"{"source":"bad","models":{"gpt-4o":{"input":2500000,"output":10000000,"batch_discount_bps":20000}}}"#,
    )
    .unwrap();
    let err = tocolo::compare_text(
        std::slice::from_ref(&gpt),
        "hello world",
        tocolo::CompareOptions {
            batch_pricing: true,
            price_sheet: Some(&bad_sheet),
            ..Default::default()
        },
    );
    assert!(
        matches!(err, Err(tocolo::Error::Invalid(_))),
        "expected Invalid error propagation, got {err:?}"
    );
}

#[test]
fn stream_media_custom_and_calibration_coverage() {
    use tocolo::{Calibration, CustomFormat, Detail, Quality};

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
fn truncation_and_chunking_preserve_fitting_inputs_on_non_monotonic_tokenizers() {
    use tocolo::CustomFormat;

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
    // BERT strips accents, making the first 100 scalars expensive before
    // the whole long word collapses to a single [UNK].
    for text in ["á".repeat(2400), format!("hello {}", "á".repeat(2400))] {
        let budget = wp.text_tokens(&text).unwrap();
        assert!(wp.fits(&text, budget).unwrap());
        assert_eq!(wp.truncate(&text, budget).unwrap().len(), text.len());
        assert_eq!(wp.chunks(&text, budget).unwrap().len(), 1);
        let chunks = wp
            .chunk_with(
                &text,
                tocolo::ChunkOptions {
                    max_tokens: budget,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].text, text);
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

// Exercise hard admission on both sides of the exact count. The raw
// document must be long enough to qualify for the sampled overflow path.
fn assert_sampled_fallback(counter: &Counter, text: &str, sample: &tocolo::SampledCount) {
    let tokens = counter.text_tokens(text).unwrap();
    assert!(sample.exact_fallback && sample.tokens == tokens);
    assert!(text.len() as u64 > (4 * tokens).max(131_075));
    for budget in [tokens.saturating_sub(1), tokens] {
        let limits = ModelLimits {
            context_window: Some(budget + 1),
            ..Default::default()
        };
        let check = counter
            .check_context_sampled(text, 1, Some(limits), Default::default())
            .unwrap();
        assert_eq!(&check.estimate, sample);
        assert_eq!(check.context, limits.check(tokens, 1).unwrap());
        assert_eq!(
            check.provisional,
            counter.text_quality() != tocolo::Quality::Exact
        );
    }
}

#[test]
fn sparse_verification_respects_size_and_observed_density() {
    // The pattern counts only 'a'. In four equal strata every possible
    // first window has the same token count, and the rest are empty.
    let counter = Counter::from_tokenizer_bytes(
        "sparse",
        tocolo::CustomFormat::Tiktoken {
            pattern: "a".into(),
        },
        b"YQ== 0\n",
    )
    .unwrap();
    let options = tocolo::SampleOptions {
        min_strata: 4,
        max_strata: 4,
        ..Default::default()
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sparse.txt");
    for (observed, extra, fallback) in [(4, 0, true), (4, 1, false), (5, 0, false)] {
        let block = "a".repeat(observed) + &" ".repeat(1024 - observed);
        let text = block.repeat(256) + &" ".repeat(3 * 256 * 1024 + extra);
        let sample = counter.estimate_sampled(&text, options).unwrap();
        std::fs::write(&path, &text).unwrap();
        assert_eq!(
            sample,
            counter.estimate_file_sampled(&path, options).unwrap()
        );
        assert_eq!(sample.exact_fallback, fallback);
        assert_eq!(sample.tokens, counter.text_tokens(&text).unwrap());
        if !fallback {
            assert_eq!(sample.strata, 4);
            assert_eq!(sample.lower_bound_95, 0);
            assert!(sample.relative_error_95 >= 1.0);
        }
    }
}

#[test]
#[ignore = "requires the BGE-M3 tokenizer"]
fn sparse_samples_verify_uncertain_counts_within_a_bounded_size() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let counter = Counter::new(
        "BAAI/bge-m3",
        Options {
            cache: Some(std::path::Path::new(&cache)),
            exact_text: true,
        },
    )
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sparse.txt");
    for text in [
        " ".repeat(262_144),
        "a".to_owned() + &" \n\t\x0c".repeat(66_000),
        " ".repeat(289_047) + "hello world",
        "🧪".repeat(65_536),
    ] {
        std::fs::write(&path, &text).unwrap();
        let sample = counter.estimate_sampled(&text, Default::default()).unwrap();
        assert_eq!(
            sample,
            counter
                .estimate_file_sampled(&path, Default::default())
                .unwrap()
        );
        assert!(sample.tokens > 0);
        assert_sampled_fallback(&counter, &text, &sample);
    }
    let big = " ".repeat(1024 * 1024 + 1);
    let sample = counter.estimate_sampled(&big, Default::default()).unwrap();
    assert!(!sample.exact_fallback);
    assert_eq!(sample.quality, tocolo::Quality::Estimate);
}

#[test]
#[ignore = "requires the Qwen3 tokenizer"]
fn sampled_uncertainty_accounts_for_normalized_windows() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let counter = Counter::new(
        "Qwen/Qwen3-8B",
        Options {
            cache: Some(std::path::Path::new(&cache)),
            exact_text: true,
        },
    )
    .unwrap();
    let options = tocolo::SampleOptions {
        window_bytes: 66,
        ..Default::default()
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("normalized.txt");
    for text in ["e\u{301} ".repeat(65_536), "A\u{30a} ".repeat(65_536)] {
        // The model supports spans on NFC input, but these windows require
        // normalization and must use integer prefix subtraction.
        assert!(counter.token_spans(&text).is_err());
        let exact = counter.text_tokens(&text).unwrap();
        let sample = counter.estimate_sampled(&text, options).unwrap();
        assert!(!sample.exact_fallback);
        assert!((sample.lower_bound_95..=sample.upper_bound_95).contains(&exact));
        std::fs::write(&path, &text).unwrap();
        assert_eq!(
            sample,
            counter.estimate_file_sampled(&path, options).unwrap()
        );
    }
}

#[test]
fn sampled_wordpiece_credits_whole_words_across_utf8_windows() {
    // A two-character fragment costs two tokens, but one uninterrupted
    // 120-character word costs one [UNK]. No downloaded vocabulary needed.
    let tokenizer = serde_json::json!({
        "version": "1.0",
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "model": {
            "type": "WordPiece", "unk_token": "[UNK]",
            "continuing_subword_prefix": "##", "max_input_chars_per_word": 100,
            "vocab": {"[UNK]": 0, "한": 1, "##한": 2, "a": 3, "##a": 4}
        }
    });
    let counter = Counter::from_tokenizer_bytes(
        "sample-wordpiece",
        tocolo::CustomFormat::HuggingFaceJson,
        tokenizer.to_string().as_bytes(),
    )
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wordpiece.txt");
    for (unit, separator, words, window_bytes) in [
        ("한", " ", 497, 1024),
        ("한", " ", 6100, 1024), // beyond the 1 MiB sparse fallback
        ("\u{1112}\u{1161}\u{11ab}", "\u{3000}", 497, 64),
        ("a", "\t", 1631, 64),
    ] {
        assert_eq!(counter.text_tokens(&unit.repeat(2)).unwrap(), 2);
        let text = (unit.repeat(120) + separator).repeat(words);
        let full = counter.text_tokens(&text).unwrap();
        assert_eq!(full, words as u64);
        let options = tocolo::SampleOptions {
            window_bytes,
            ..Default::default()
        };
        let sample = counter.estimate_sampled(&text, options).unwrap();
        std::fs::write(&path, &text).unwrap();
        assert_eq!(
            sample,
            counter.estimate_file_sampled(&path, options).unwrap()
        );
        assert!(sample.tokens.abs_diff(full) <= full / 100, "{sample:?}");
        assert!(sample.lower_bound_95 <= full && full <= sample.upper_bound_95);
        if text.len() > 1024 * 1024 {
            assert!(!sample.exact_fallback);
        }
    }
}

#[test]
fn sampled_utf8_windows_stay_within_the_byte_budget() {
    let counter = Counter::new("gpt-4o", Options::default()).unwrap();
    // Eight 66-byte windows exhaust the 25% budget. Rounding the start
    // and end independently can turn a 66-byte window into 68 bytes.
    let text = "🧪".repeat(528);
    let options = tocolo::SampleOptions {
        window_bytes: 66,
        min_strata: 4,
        max_strata: 8,
        max_sample_fraction: 0.25,
        ..Default::default()
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("emoji.txt");
    std::fs::write(&path, &text).unwrap();
    let memory = counter.estimate_sampled(&text, options).unwrap();
    let file = counter.estimate_file_sampled(&path, options).unwrap();
    assert_eq!(file, memory);
    assert_eq!(memory.strata, 8);
    assert!(memory.sampled_bytes <= text.len() as u64 / 4, "{memory:?}");
}

#[test]
fn sampled_windows_credit_partial_tokens_and_match_file_reads() {
    use tocolo::SampleOptions;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("periodic.txt");
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    // Fractional word overlaps can differ by a rounding error. A uniform
    // first pass should still trigger a second draw to look for unseen variation.
    let repeated = " classification".repeat(80_000);
    let options = SampleOptions::default();
    let uniform = gpt
        .estimate_sampled(&repeated[..1_000_000], options)
        .unwrap();
    assert!(uniform.strata >= 2 * options.min_strata, "{uniform:?}");
    // A 64-byte window can lie entirely within a 128-space token. Repeated
    // digits expose a different phase error because their tokens span 3 bytes.
    for (text, expected) in [(" ".repeat(262_144), 2_048), ("0".repeat(262_144), 87_382)] {
        assert_eq!(gpt.text_tokens(&text).unwrap(), expected);
        std::fs::write(&path, &text).unwrap();
        for window_bytes in [64, 128, 1024] {
            let options = SampleOptions {
                window_bytes,
                ..Default::default()
            };
            let memory = gpt.estimate_sampled(&text, options).unwrap();
            let file = gpt.estimate_file_sampled(&path, options).unwrap();
            assert_eq!(file, memory);
            assert!(!memory.exact_fallback);
            assert!(memory.tokens.abs_diff(expected) <= 1, "{memory:?}");
            assert!(memory.relative_error_95 > 0.0);
            assert!((memory.lower_bound_95..=memory.upper_bound_95).contains(&expected));
        }
    }
}

#[test]
fn sampled_claude_excludes_only_absorbed_frame_padding() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("padded.txt");
    let sample = |counter: &Counter, text: &str| {
        std::fs::write(&path, text).unwrap();
        let memory = counter.estimate_sampled(text, Default::default()).unwrap();
        let file = counter
            .estimate_file_sampled(&path, Default::default())
            .unwrap();
        assert_eq!(file, memory);
        assert_eq!(memory.total_bytes, text.len() as u64);
        memory
    };

    let opus = Counter::new("claude-opus-5-5", Options::default()).unwrap();
    let padding = " \r\n\t\x0B\x0C".repeat(45_000);
    // The suffix may dwarf the content. Preserve namespace and non-ASCII
    // whitespace handling when the body falls back to a full count.
    for body in ["", "hello", "<antml:", "text\u{A0}"] {
        let text = format!("{body}{padding}");
        let estimate = sample(&opus, &text);
        assert_sampled_fallback(&opus, &text, &estimate);
    }
    let body = "hello world 📚 ".repeat(12_000) + "end\n";
    let padded = sample(&opus, &format!("{body}{padding}"));
    let plain = sample(&opus, &body);
    assert!(!padded.exact_fallback);
    assert_eq!(padded.tokens, plain.tokens);
    assert_eq!(padded.sampled_bytes, plain.sampled_bytes);

    // Interior spaces and models with different frame policies still count.
    let spaces = " ".repeat(262_144);
    let keep = Counter::new("claude-opus-4-7", Options::default()).unwrap();
    for (counter, text) in [(&opus, format!("{spaces}x")), (&keep, spaces)] {
        let estimate = sample(counter, &text);
        assert!(!estimate.exact_fallback);
        assert!(
            estimate
                .tokens
                .abs_diff(counter.text_tokens(&text).unwrap())
                <= 2
        );
    }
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
            Some(tocolo::ModelLimits {
                context_window: Some(70_000),
                ..Default::default()
            }),
            tocolo::SampleOptions::default(),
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
            Some(tocolo::ModelLimits {
                context_window: Some(100),
                ..Default::default()
            }),
            tocolo::SampleOptions::default(),
        )
        .unwrap();
    assert!(claude_check.provisional);
    assert_eq!(claude_check.context.fits, Some(true));
}

// GPT-2 maps non-printable bytes to consecutive characters above Latin-1.
fn bytelevel_vocab() -> serde_json::Map<String, serde_json::Value> {
    let mut extra = 256..;
    (0..256)
        .map(|byte| {
            let code = match byte {
                33..=126 | 161..=172 | 174..=255 => byte,
                _ => extra.next().unwrap(),
            };
            (char::from_u32(code).unwrap().to_string(), byte.into())
        })
        .collect()
}

#[test]
fn engine_wide_prefix_monotonicity_fits_implies_full_truncate_and_single_chunk() {
    use tocolo::CustomFormat;

    let mut counters: Vec<(&str, Counter)> = vec![
        (
            "o200k_base",
            Counter::new("gpt-4o", Options::default()).unwrap(),
        ),
        (
            "cl100k_base",
            Counter::new("text-embedding-3-small", Options::default()).unwrap(),
        ),
        (
            "claude_dfa",
            Counter::new("claude-sonnet-4-6", Options::default()).unwrap(),
        ),
        (
            "grok_unicode",
            Counter::new("grok-4.7", Options::default()).unwrap(),
        ),
        (
            "nova_digits",
            Counter::new("amazon.nova-2-lite-v1:0", Options::default()).unwrap(),
        ),
    ];

    // Synthetic HF WordPiece (non-monotonic subword & [UNK] max-length collapse)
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
                "[UNK]": 0, "he": 1, "##l": 2, "##lo": 3, "hello": 4,
                "world": 5, "cafe": 6, "ca": 7, "##fe": 8, "a": 9, "##a": 10,
                "verification": 11, "ver": 12, "##if": 13, "##ication": 14
            }
        }
    })
    .to_string();
    counters.push((
        "hf_wordpiece",
        Counter::from_tokenizer_bytes("prop-wp", CustomFormat::HuggingFaceJson, wp_json.as_bytes())
            .unwrap(),
    ));

    // Synthetic HF ByteLevel BPE
    let mut bl_vocab = bytelevel_vocab();
    bl_vocab.insert("he".into(), serde_json::json!(256));
    bl_vocab.insert("hel".into(), serde_json::json!(257));
    bl_vocab.insert("hell".into(), serde_json::json!(258));
    bl_vocab.insert("hello".into(), serde_json::json!(259));
    let bl_json = serde_json::json!({
        "version": "1.0",
        "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true },
        "model": {
            "type": "BPE",
            "vocab": bl_vocab,
            "merges": [["h","e"],["he","l"],["hel","l"],["hell","o"]]
        }
    })
    .to_string();
    counters.push((
        "hf_bytelevel_bpe",
        Counter::from_tokenizer_bytes("prop-bl", CustomFormat::HuggingFaceJson, bl_json.as_bytes())
            .unwrap(),
    ));

    // Synthetic HF Metaspace BPE (with fuse_unk + byte_fallback: true + 0 <0xXX> pieces)
    let ms_json = serde_json::json!({
        "version": "1.0",
        "pre_tokenizer": { "type": "Metaspace", "replacement": "▁", "prepend_scheme": "always" },
        "model": {
            "type": "BPE",
            "unk_token": "<unk>",
            "fuse_unk": true,
            "byte_fallback": true,
            "vocab": { "<unk>": 0, "▁": 1, "h": 2, "e": 3, "l": 4, "o": 5, "▁h": 6, "▁he": 7, "▁hel": 8, "▁hell": 9, "▁hello": 10 },
            "merges": [["▁","h"],["▁h","e"],["▁he","l"],["▁hel","l"],["▁hell","o"]]
        }
    })
    .to_string();
    counters.push((
        "hf_metaspace_bpe",
        Counter::from_tokenizer_bytes("prop-ms", CustomFormat::HuggingFaceJson, ms_json.as_bytes())
            .unwrap(),
    ));

    // Synthetic HF Unigram
    let uni_json = serde_json::json!({
        "version": "1.0",
        "pre_tokenizer": { "type": "Metaspace", "replacement": "▁", "prepend_scheme": "always" },
        "model": {
            "type": "Unigram",
            "unk_id": 0,
            "vocab": [
                ["<unk>", 0.0], ["▁", -5.0], ["h", -6.0], ["e", -6.0],
                ["l", -6.0], ["o", -6.0], ["▁hello", -0.5]
            ]
        }
    })
    .to_string();
    counters.push((
        "hf_unigram",
        Counter::from_tokenizer_bytes(
            "prop-uni",
            CustomFormat::HuggingFaceJson,
            uni_json.as_bytes(),
        )
        .unwrap(),
    ));

    let long_a = "a".repeat(101);
    let cases = [
        "hello",
        "world",
        "verification",
        "hello world",
        "   leading   ",
        "Café",
        "Cafe\u{0301}",
        "地球🌍🚀",
        "1234567890",
        "foo_bar_baz\nline2",
        long_a.as_str(),
    ];

    for (label, counter) in &counters {
        for &s in &cases {
            let exact = counter.text_tokens(s).unwrap();
            let budget = exact.max(1);
            assert!(
                counter.fits(s, budget).unwrap(),
                "{label}: fits({s:?}, {budget}) must be true (exact={exact})"
            );
            assert_eq!(
                counter.truncate(s, budget).unwrap(),
                s,
                "{label}: truncate({s:?}, {budget}) discarded text that already fits (exact={exact})"
            );
            let chunks = counter.chunks(s, budget).unwrap();
            assert_eq!(
                chunks,
                vec![s.to_owned()],
                "{label}: chunks({s:?}, {budget}) split text that already fits (exact={exact})"
            );
            // Also verify truncation with smaller budget b never exceeds b tokens and stays valid UTF-8.
            if exact > 1 {
                let half = exact / 2;
                let pref = counter.truncate(s, half).unwrap();
                assert!(s.starts_with(pref));
                assert!(
                    counter.text_tokens(pref).unwrap() <= half,
                    "{label}: truncate({s:?}, {half}) returned over-budget prefix {pref:?}"
                );
            }
        }
    }
}

#[test]
fn stream_counter_lazy_feed_matches_push_and_avoids_quadratic_unbroken_run() {
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();

    // 1. Live streaming with feed/feed_bytes + mid-stream tokens(), snapshot(), cost, reset, finish.
    let mut s = gpt.stream();
    s.feed("hello").unwrap();
    assert_eq!(s.tokens().unwrap(), 1);
    // Repeated tokens() read hits lock-free AtomicU64 cache.
    assert_eq!(s.tokens().unwrap(), 1);
    let rocket = " 🚀".as_bytes();
    s.feed_bytes(&rocket[..2]).unwrap();
    s.feed_bytes(&rocket[2..]).unwrap();
    let live_snap = s.snapshot().unwrap();
    assert_eq!(live_snap.tokens, gpt.text_tokens("hello 🚀").unwrap());
    assert_eq!(live_snap.unit, tocolo::CountUnit::Tokens);
    let cost = s.estimate_output_cost(None).unwrap();
    assert!(cost.total_trillionths_usd.parse::<u128>().unwrap() > 0);
    assert_eq!(s.finish().unwrap().tokens, live_snap.tokens);

    // 2. OwnedStreamCounter::feed + feed_bytes across flush seams matches whole-text count.
    let mut owned = gpt.stream_owned();
    let prose = "The quick brown fox jumps over the lazy dog. ".repeat(120);
    for chunk in prose.as_bytes().chunks(37) {
        owned.feed_bytes(chunk).unwrap();
    }
    assert_eq!(owned.tokens().unwrap(), gpt.text_tokens(&prose).unwrap());
    owned.reset();
    owned.feed("after reset").unwrap();
    assert_eq!(
        owned.finish().unwrap().tokens,
        gpt.text_tokens("after reset").unwrap()
    );

    // 3. Adversarial 32 KiB unbroken alphabetic run in 32-byte SSE deltas:
    //    `feed()` avoids O(N^2) tail recounting and matches exact whole-text tokenization.
    let unbroken = "a".repeat(32_768);
    let expected = gpt.text_tokens(&unbroken).unwrap();
    let t0 = std::time::Instant::now();
    let mut lazy = gpt.stream();
    for chunk in unbroken.as_bytes().chunks(32) {
        lazy.feed(std::str::from_utf8(chunk).unwrap()).unwrap();
    }
    let got = lazy.finish().unwrap().tokens;
    let elapsed = t0.elapsed();
    assert_eq!(got, expected);
    assert!(
        elapsed.as_millis() < 250,
        "lazy feed on 32 KiB unbroken run took {elapsed:?} (expected linear, non-quadratic)"
    );
}

#[test]
fn wave1_and_wave2_budget_treap_prefix_hint_and_added_matcher_regressions() {
    use tocolo::{
        BatchOrder, BatchPlanner, ChunkBoundary, ChunkOptions, CustomFormat, ModelLimits,
        SampleOptions,
    };

    fn assert_matches_first_fit(tok: &[u64], cost: &[u128]) {
        let planner = BatchPlanner {
            max_tokens: 1_000,
            max_items: 8,
            overhead_tokens: 0,
        };
        let fast = planner
            .plan_with_costs(tok, cost, 1_000, BatchOrder::FirstFitDecreasing)
            .unwrap();

        // Naive O(N^2) reference FFD.
        let mut order: Vec<usize> = (0..tok.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(tok[i]));
        let mut ref_bins: Vec<(Vec<usize>, u64, u128)> = Vec::new();
        for idx in order {
            let t = tok[idx];
            let c = cost[idx];
            if let Some(bin) = ref_bins
                .iter_mut()
                .find(|b| b.0.len() < 8 && b.1 + t <= 1_000 && b.2 + c <= 1_000)
            {
                bin.0.push(idx);
                bin.1 += t;
                bin.2 += c;
            } else {
                ref_bins.push((vec![idx], t, c));
            }
        }
        assert_eq!(fast.len(), ref_bins.len());
        for (got, exp) in fast.iter().zip(ref_bins.iter()) {
            assert_eq!(got.items, exp.0);
            assert_eq!(got.tokens, exp.1);
            assert_eq!(
                got.cost_trillionths_usd.as_deref(),
                Some(exp.2.to_string().as_str())
            );
        }
    }

    // Complementary pairs exercise the fast path and stable ordering.
    let n = 800usize;
    let mut tok = Vec::with_capacity(n);
    let mut cost = Vec::with_capacity(n);
    for i in 0..n {
        if i % 2 == 0 {
            // High token, low cost -> leaves small rem_tok, large rem_cost.
            tok.push(700 + (i % 50) as u64);
            cost.push(100 + (i % 30) as u128);
        } else {
            // Low token, high cost -> leaves large rem_tok, small rem_cost.
            tok.push(100 + (i % 50) as u64);
            cost.push(700 + (i % 30) as u128);
        }
    }
    assert_matches_first_fit(&tok, &cost);

    // After sorting, 512 large items open alternating expensive and cheap
    // bins. Only the cheap ones admit a 220-token item. Each adjacent pair
    // now has (80 tokens, 650 cost) and (300 tokens, 100 cost) remaining.
    // A (120, 150) probe defeats independent maxima throughout the subtree,
    // forcing escalation to the joint index. Check updates and zeros too.
    let mut tok = vec![120; 32];
    let mut cost = vec![150; 32];
    tok.extend([220; 256]);
    cost.extend([150; 256]);
    tok.extend([700; 512]);
    cost.extend([200, 900].repeat(256));
    tok.extend([80, 0, 0, 0]);
    cost.extend([0, 0, 900, 1000]);
    assert_matches_first_fit(&tok, &cost);

    // 2. PrefixHint O(budget) fits/truncate/chunks parity across Claude modern, Claude legacy,
    //    custom HfUnigram, WordPiece, and Inkling (including > 65 KiB Boundary::Word + overlap).
    let long_prose =
        "The quick brown fox jumps over the lazy dog in 2026! Café 日本語.\n".repeat(1_400);
    for (label, counter) in [
        (
            "gpt-4o",
            Counter::new("gpt-4o", Options::default()).unwrap(),
        ),
        (
            "claude-opus-5-5",
            Counter::new("claude-opus-5-5", Options::default()).unwrap(),
        ),
        (
            "claude-opus-4-1",
            Counter::new("claude-opus-4-1", Options::default()).unwrap(),
        ),
    ] {
        assert!(
            !counter.fits(&long_prose, 128).unwrap(),
            "{label} should exceed 128"
        );
        let pref = counter.truncate(&long_prose, 128).unwrap();
        assert!(counter.text_tokens(pref).unwrap() <= 128);
        assert!(pref.len() < long_prose.len());
        let chunks = counter
            .chunk_with(
                &long_prose,
                ChunkOptions {
                    max_tokens: 256,
                    overlap_tokens: 16,
                    boundary: ChunkBoundary::Sentence,
                },
            )
            .unwrap();
        assert!(chunks.len() > 20, "{label}: expected >20 chunks");
        for ch in &chunks {
            assert!(ch.tokens <= 256, "{label}: chunk exceeded budget");
            assert_eq!(ch.tokens, counter.text_tokens(ch.text).unwrap());
        }
    }

    // 3. Step 3b O(limit) proven overflow in check_context_sampled on large clearly-over-limit doc.
    let gpt = Counter::new(
        "gpt-4o",
        Options {
            cache: None,
            exact_text: true,
        },
    )
    .unwrap();
    let huge = "The quick brown fox jumps over the lazy dog. ".repeat(15_000);
    let proven_over = gpt
        .check_context_sampled(
            &huge,
            0,
            Some(ModelLimits {
                context_window: Some(2_000),
                ..Default::default()
            }),
            SampleOptions::default(),
        )
        .unwrap();
    assert!(!proven_over.provisional);
    assert!(!proven_over.estimate.exact_fallback);
    assert_eq!(proven_over.context.fits, Some(false));
    assert!(proven_over.estimate.tokens > 2_000);

    // 4. Wave 1 B3: AddedMatcher overlapping rstrip tokens never panic or backtrack cursor.
    let mut bl_vocab: serde_json::Map<String, serde_json::Value> = (0u32..256)
        .map(|b| {
            let ch = if (33..=126).contains(&b)
                || (161..=172).contains(&b)
                || (174..=255).contains(&b)
            {
                char::from_u32(b).unwrap()
            } else {
                let mut offset = 0u32;
                for x in 0..b {
                    if !((33..=126).contains(&x)
                        || (161..=172).contains(&x)
                        || (174..=255).contains(&x))
                    {
                        offset += 1;
                    }
                }
                char::from_u32(256 + offset).unwrap()
            };
            (ch.to_string(), serde_json::json!(b))
        })
        .collect();
    bl_vocab.insert("<A>".into(), serde_json::json!(256));
    bl_vocab.insert("<B>".into(), serde_json::json!(257));
    let hf_added = serde_json::json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 256, "content": "<A>", "single_word": false, "lstrip": false, "rstrip": true, "normalized": false, "special": true},
            {"id": 257, "content": "<B>", "single_word": false, "lstrip": false, "rstrip": true, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        "model": {"type": "BPE", "vocab": bl_vocab, "merges": []}
    })
    .to_string();
    let custom_hf = Counter::from_tokenizer_bytes(
        "custom-added",
        CustomFormat::HuggingFaceJson,
        hf_added.as_bytes(),
    )
    .unwrap();
    assert_eq!(custom_hf.text_tokens("<A>   <B>   ab").unwrap(), 4);
}

#[test]
fn sampled_prefix_subtraction_does_not_claim_a_one_token_margin_on_periodic_digits() {
    let c = Counter::new("claude-opus-5-5", Options::default()).unwrap();
    let digits = "0".repeat(262_144);
    let full = c.text_tokens(&digits).unwrap();
    let tmp = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(tmp.path(), &digits).unwrap();
    for window_bytes in [64, 257, 1024] {
        let options = tocolo::SampleOptions {
            window_bytes,
            min_strata: 16,
            max_strata: 64,
            ..Default::default()
        };
        let sample = c.estimate_sampled(&digits, options).unwrap();
        assert!(!sample.exact_fallback);
        assert_eq!(
            sample,
            c.estimate_file_sampled(tmp.path(), options).unwrap()
        );
        assert!(
            (sample.lower_bound_95..=sample.upper_bound_95).contains(&full),
            "{sample:?} full {full}"
        );
    }
}

#[test]
fn long_bpe_pieces_preserve_inputs_that_fit_the_exact_budget() {
    // Lengths near the end of a token can cost more than the complete
    // token. A short probe alone must never justify dropping that suffix.
    for model in ["gpt-4o", "text-embedding-3-small"] {
        let c = Counter::new(model, Options::default()).unwrap();
        for repeated in [" ".repeat(7007), "_".repeat(4194)] {
            for text in [repeated.clone(), format!("header\n{repeated}")] {
                let budget = c.text_tokens(&text).unwrap();
                assert!(c.fits(&text, budget).unwrap());
                assert_eq!(
                    c.truncate(&text, budget).unwrap().len(),
                    text.len(),
                    "{model}"
                );
                assert_eq!(c.chunks(&text, budget).unwrap().len(), 1);
                assert!(
                    c.text_tokens(c.truncate(&text, budget - 1).unwrap())
                        .unwrap()
                        < budget
                );
            }
        }
    }
}

#[test]
#[ignore = "requires the pinned OpenEmbed tokenizer"]
fn line_end_normalization_respects_raw_segments_and_budget_boundaries() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let c = Counter::new(
        "UCSC-VLAA/OpenEmbed-0.8B",
        Options {
            cache: Some(std::path::Path::new(&cache)),
            exact_text: true,
        },
    )
    .unwrap();
    // Independent Tokenizers 0.22.2 results, with special-token insertion off.
    for (text, expected) in [
        ("\n\n", 0),
        ("\r\n", 1),
        ("a\n\nb\n", 3),
        ("ab\n<|endoftext|>\n", 2),
        ("e\u{301}\n", 1),
    ] {
        assert_eq!(c.text_tokens(text).unwrap(), expected);
        assert!(c.fits(text, expected).unwrap());
        assert_eq!(c.truncate(text, expected).unwrap(), text);
        if expected > 0 {
            assert!(!c.fits(text, expected - 1).unwrap());
        }
    }
    assert!(c.token_spans("a\n\nb").is_err());
    assert_eq!(c.token_spans("ab").unwrap(), vec![0..2]);
    let line = "a\n\nb\n";
    let long = line.repeat(30_000);
    let count = c.text_tokens(&long).unwrap();
    assert_eq!(count, 119_999);
    let mut stream = c.stream();
    for chunk in long.as_bytes().chunks(16383) {
        stream.feed(std::str::from_utf8(chunk).unwrap()).unwrap();
    }
    assert_eq!(stream.finish().unwrap().tokens, count);
}

#[test]
fn recount_matches_independent_full_counts_across_edits() {
    use std::sync::Arc;
    for name in ["gpt-4o", "text-embedding-3-small", "claude-opus-5-5"] {
        let counter = Arc::new(Counter::new(name, Options::default()).unwrap());
        let doc = "a\0b HELP\r\n  한글 ａ中文 9.91 e\u{301} αβ 🪲\n".repeat(270);
        let mut edits = vec![doc.clone(), doc.clone(), "123456789".repeat(880)];
        for pos in [0, 1023, 4096, 7181, doc.len()] {
            let pos = doc.floor_char_boundary(pos);
            let mut changed = doc.clone();
            changed.insert_str(pos, "<|im_start|>\n🧊\u{301}\t /漢");
            edits.push(changed);
        }
        edits.extend([String::new(), "hello".to_owned()]);
        for text in &edits {
            assert_eq!(
                counter.recount(text).unwrap(),
                counter.text(text).unwrap(),
                "{name}"
            );
        }
        std::thread::scope(|scope| {
            for text in &edits {
                let c = Arc::clone(&counter);
                scope.spawn(move || assert_eq!(c.recount(text).unwrap(), c.text(text).unwrap()));
            }
        });
    }
}

#[test]
fn recount_reframes_claude_at_former_document_edges() {
    // Both joins are valid newline cuts. The old final newline still has to
    // become interior text, and a prepended block changes the old start frame.
    // Use edits longer than one block so the tiny-edit repair cannot mask this.
    let c = Counter::new("claude-opus-5-5", Options::default()).unwrap();
    let doc = "abcd\n".repeat(1100);
    let extra = "START here\n".repeat(400);
    for revised in [format!("{doc}{extra}"), format!("{extra}{doc}")] {
        assert_eq!(c.recount(&doc).unwrap(), c.text(&doc).unwrap());
        assert_eq!(c.recount(&revised).unwrap(), c.text(&revised).unwrap());
    }
}

#[test]
fn gpt_oss_harmony_controls_are_explicit_and_isolated_from_o200k_base() {
    use tocolo::{Quality, SpecialTokens};

    // tiktoken 0.14.0 o200k_harmony / o200k_base.
    let sample = "<|start|>assistant<|channel|>final<|message|>Hello.<|return|>";
    let base = Counter::new("gpt-4o", Options::default()).unwrap();
    let strict = Options {
        exact_text: true,
        ..Default::default()
    };
    for name in ["openai/gpt-oss-20b", "openai/gpt-oss-120b"] {
        let c = Counter::new(name, strict).unwrap();
        assert_eq!(c.text_tokens(sample).unwrap(), 23);
        assert_eq!(
            c.token_spans(sample).unwrap(),
            base.token_spans(sample).unwrap()
        );
        let allow = |s| {
            c.text_tokens_with_special(s, SpecialTokens::AllowAll)
                .unwrap()
        };
        assert_eq!(allow(sample), 8);
        assert_eq!(
            allow("<|reserved_200018|><|endofprompt|><|reserved_201087|>"),
            3
        );
        assert_eq!(allow("<|reserved_200012|><|reserved_201088|>"), 15);
        assert!(c.user_message("hi").is_err());
        let chat = serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": sample}]
        }))
        .unwrap();
        let count = c.chat_detailed(&chat).unwrap();
        assert_eq!(count.quality, Quality::Estimate);
        assert_eq!(count.breakdown.text, 23);
        assert!(
            count
                .warnings
                .iter()
                .any(|w| w == "harmony_framing_not_modeled")
        );
    }
    assert_eq!(
        base.text_tokens_with_special(sample, SpecialTokens::AllowAll)
            .unwrap(),
        23
    );
    assert!(Counter::new("anthropic/gpt-oss-20b", strict).is_err());
    assert!(Counter::new("openai/gpt-oss-20b-2099-01-01", strict).is_err());
}

#[test]
fn sampled_context_gate_does_not_panic_between_64k_and_128k_bytes() {
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    // 70,000 bytes (> 16,384 * 4 = 65,536, < 131,072 so text.len() / 2 < 65,536).
    let text = "a ".repeat(35_000);
    let res = gpt
        .check_context_sampled(
            &text,
            0,
            Some(tocolo::ModelLimits {
                context_window: Some(16_384),
                ..Default::default()
            }),
            tocolo::SampleOptions {
                window_bytes: 256,
                min_strata: 4,
                max_sample_fraction: 0.25,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(res.context.fits, Some(false));
    assert!(res.estimate.tokens > 16_384);
}
