use tocolo::{BatchOrder, BatchPlanner, Counter, Options, PriceSheet};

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
        Err(tocolo::Error::Artifact(_))
    ));
}

#[test]
#[ignore = "requires the pinned Ergo tokenizer"]
fn pool_retains_verified_snapshot_and_retries_missing_files() {
    use tocolo::{CounterPool, Error, artifact};
    let source = std::path::PathBuf::from(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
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
fn streaming_aliases_cost_batches_and_custom_tokenizers() {
    // Smart alias resolution & snapshot fallback downgrading.
    assert_eq!(tocolo::model("GPT-4O").unwrap().id, "gpt-4o");
    assert_eq!(
        tocolo::model("openrouter/openai/gpt-4o").unwrap().id,
        "gpt-4o"
    );
    assert_eq!(
        tocolo::model("alibaba/Qwen3-8B").unwrap().id,
        "Qwen/Qwen3-8B"
    );
    assert!(tocolo::model("anthropic/gpt-4o").is_none());

    let snap = Counter::new("gpt-4o-2099-01-01", Options::default()).unwrap();
    assert_eq!(snap.model().id, "gpt-4o");
    assert_eq!(snap.text_quality(), tocolo::Quality::Estimate);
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
        tocolo::CustomFormat::Tiktoken {
            pattern: r"\S+|\s+".into(),
        },
        ranks.as_bytes(),
    )
    .unwrap();
    assert_eq!(custom.model().id, "my-private-finetune");
    assert_eq!(custom.text_tokens("hello").unwrap(), 1);
    assert_eq!(custom.text_quality(), tocolo::Quality::Exact);
}

#[test]
fn custom_tiktoken_and_replace_regex_noexpand() {
    use tocolo::CustomFormat;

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
    let chat_req: tocolo::ChatRequest = serde_json::from_str(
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
fn readme_quickstarts_and_i18n_parity() {
    use tocolo::{
        BatchOrder, BatchPlanner, ChunkBoundary, ChunkOptions, Counter, Options, PriceSheet, Rates,
        Usage,
    };

    // Exercise the quickstart and the longer examples.
    let counter = Counter::new(
        "gpt-4o",
        Options {
            exact_text: true,
            ..Options::default()
        },
    )
    .unwrap();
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

    // Keep the five translations in sync including all runnable examples.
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
    fn examples(body: &str) -> Vec<&str> {
        body.split("```").skip(1).step_by(2).collect()
    }
    let expected = examples(readmes[0].1);
    assert_eq!(expected.len(), 4);
    assert!(expected.iter().any(|f| {
        f.starts_with("sh\ncargo run --release --locked --features cli -- -q text gpt-4o")
    }));
    assert!(include_str!("../docs/examples.md").contains("tocolo cache prune --dry-run"));
    let mut bundled = 0;
    let mut provisioned = 0;
    let mut estimated = 0;
    for model in tocolo::models() {
        let raw = model.capabilities().raw_text;
        if raw.quality_without_cache == tocolo::Quality::Exact {
            bundled += 1;
        } else if raw.quality_with_cache == tocolo::Quality::Exact {
            provisioned += 1;
        } else {
            estimated += 1;
        }
    }
    for (name, body) in readmes {
        assert_eq!(examples(body), expected, "{name} code examples");
        assert!(body.starts_with("# Tocolo\n"), "{name} project heading");
        for cue in ["toko-lo", "Token Counting Locally"] {
            assert!(body.contains(cue), "{name} missing {cue}");
        }
        // Compare targets after accounting for the extra docs/i18n directory.
        // A translated label alone does not prove that a link still works.
        fn destinations(body: &str, name: &str) -> Vec<String> {
            let translated = name != "README.md";
            let mut links: Vec<_> = body
                .split("](")
                .skip(1)
                .map(|tail| {
                    let link = tail.split_once(')').unwrap().0;
                    if !translated || link.contains("://") {
                        link.to_owned()
                    } else if let Some(root) = link.strip_prefix("../../") {
                        root.to_owned()
                    } else if let Some(docs) = link.strip_prefix("../") {
                        format!("docs/{docs}")
                    } else {
                        format!("docs/i18n/{link}")
                    }
                })
                .collect();
            links.push(if translated {
                format!("docs/i18n/{name}")
            } else {
                name.to_string()
            });
            links.sort_unstable();
            links
        }
        assert_eq!(
            destinations(body, name),
            destinations(readmes[0].1, "README.md"),
            "{name} link destinations"
        );
        let intro = body.split("## ").next().unwrap();
        for count in [tocolo::models().len(), bundled, provisioned, estimated] {
            assert!(
                intro
                    .split(|c: char| !c.is_ascii_digit())
                    .any(|n| n == count.to_string()),
                "{name} missing catalog count {count}"
            );
        }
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

    // Verify the detailed catalog stats stay synced with live catalog metadata.
    let coverage = include_str!("../docs/coverage.md");
    let all_models = tocolo::models();
    let all_artifacts = tocolo::artifacts();
    let files = all_artifacts
        .values()
        .map(|a| a.sha256.as_str())
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    let embeddings = all_models.iter().filter(|m| m.task == "embedding").count();
    let single_user = all_models.iter().filter(|m| m.single_user).count();
    let backend_count = |backend| all_models.iter().filter(|m| m.backend == backend).count();
    let vision_count = all_models.iter().filter(|m| m.vision.is_some()).count();
    let audio_count = all_models.iter().filter(|m| m.audio.is_some()).count();
    let pdf_count = all_models.iter().filter(|m| m.pdf.is_some()).count();
    let sheet = tocolo::PriceSheet::bundled();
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
        format!("**{} identifiers**", all_models.len()),
        format!("**{} pinned artifacts**", all_artifacts.len()),
        format!("{files} distinct files"),
        format!("**{embeddings}** entries are embedding models"),
        format!("{single_user} identifiers support a complete single-user request"),
        format!("| Bundled OpenAI encoding | {bundled} |"),
        format!("| Pinned model tokenizer | {provisioned} |"),
        format!(
            "| Reconstructed Claude tokenizer | {} |",
            backend_count(tocolo::Backend::Claude)
        ),
        format!(
            "| Published reference or corresponding checkpoint | {} |",
            backend_count(tocolo::Backend::Reference)
        ),
        format!(
            "| Inferred tokenizer or documented base configuration | {} |",
            backend_count(tocolo::Backend::Inferred)
                + backend_count(tocolo::Backend::MeasuredO200k)
        ),
        format!(
            "| General proxy | {} |",
            backend_count(tocolo::Backend::Proxy)
        ),
        format!("{vision_count} image"),
        format!("{audio_count} audio"),
        format!("{pdf_count} PDF"),
        format!("{priced_count} priced"),
        format!("{tiered_count} long-context tiered"),
    ] {
        assert!(
            coverage.contains(&expected),
            "docs/coverage.md drifted from live catalog stat: missing `{expected}`"
        );
    }
    let architecture = include_str!("../docs/architecture.md");
    for expected in [
        format!("**{} model IDs**", all_models.len()),
        format!("**{} pinned artifacts**", all_artifacts.len()),
        format!("{files} distinct SHA-256 digests"),
    ] {
        assert!(
            architecture.contains(&expected),
            "docs/architecture.md missing `{expected}`"
        );
    }
}

#[test]
fn parser_safety_and_added_token_invariants() {
    use tocolo::{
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
        let req: tocolo::request::openai::ChatRequest = serde_json::from_str(&payload).unwrap();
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
        let art = tocolo::artifact("Qwen/Qwen3-8B").unwrap();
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
        assert!(matches!(err, Err(tocolo::Error::Artifact(_))));
    }
}

#[test]
fn public_api_traits_and_generics() {
    let c = Counter::new("gpt-4o", Options::default()).unwrap();
    assert!(format!("{c:?}").contains("gpt-4o"));
    let s = c.stream();
    assert!(format!("{s:?}").contains("gpt-4o"));
    let os = c.stream_owned();
    assert!(format!("{os:?}").contains("gpt-4o"));
    let tmp = tempfile::tempdir().unwrap();
    let pool = tocolo::CounterPool::new(tmp.path());
    assert!(format!("{pool:?}").contains("CounterPool"));
    let models = vec!["gpt-4o".to_string()];
    pool.preload(&models, true).unwrap();
    let cmp = pool
        .compare_text(
            &models,
            "hello world",
            true,
            tocolo::CompareOptions::default(),
        )
        .unwrap();
    assert_eq!(cmp.len(), 1);
    assert_eq!(cmp[0].tokens, 2);

    assert!(tocolo::TrimOptions::default().preserve_tool_pairs);
    assert_eq!(tocolo::BatchOrder::default(), tocolo::BatchOrder::Input);
    assert_eq!(
        tocolo::ChunkOptions::default().boundary,
        tocolo::ChunkBoundary::Token
    );
    assert_eq!(Options::default(), Options::default());

    let f = tmp.path().join("sample.txt");
    std::fs::write(&f, "hello world").unwrap();
    let est = c
        .estimate_file_sampled(&f, tocolo::SampleOptions::default())
        .unwrap();
    assert_eq!(est.total_bytes, 11u64);
    assert_eq!(est.tokens, 2);

    // Wave 4 catalog hygiene invariants:
    // - Exact match takes precedence for Kimi checkpoint vs hosted route pairs.
    assert_eq!(
        tocolo::model("moonshotai/Kimi-K3.1-Pro").unwrap().id,
        "moonshotai/Kimi-K3.1-Pro"
    );
    assert_eq!(
        tocolo::model("moonshotai/kimi-k3.1-pro").unwrap().id,
        "moonshotai/kimi-k3.1-pro"
    );
    // - No embedding model exposes a bogus max_output_tokens vector dimension.
    for m in tocolo::models() {
        if m.task == "embedding" {
            assert!(
                m.limits.and_then(|l| l.max_output_tokens).is_none(),
                "embedding model {} should not set max_output_tokens",
                m.id
            );
        }
    }
    // - No non-embedding priced model has inverted input > output pricing.
    let sheet = tocolo::PriceSheet::bundled();
    for m in tocolo::models() {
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
        tocolo::model("gemini-flash-lite-latest")
            .unwrap()
            .audio
            .is_some()
    );
}

#[test]
fn parakeet_style_byte_fallback_without_byte_pieces_loads_natively() {
    use tocolo::CustomFormat;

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
fn model_capabilities_single_source_of_truth_matches_all_catalog_models() {
    let bundled_prices = PriceSheet::bundled();
    for m in tocolo::models() {
        let caps = m.capabilities();
        let c = Counter::new(&m.id, Options::default()).unwrap();
        assert_eq!(c.capabilities(), caps);
        assert_eq!(
            caps.raw_text.quality_without_cache,
            c.text_quality(),
            "quality_without_cache mismatch for {}",
            m.id
        );
        assert_eq!(caps.raw_text.backend, m.backend);
        assert_eq!(caps.raw_text.artifact, m.artifact);
        if let Some(repo) = m.artifact.as_deref() {
            let pin = tocolo::artifact(repo).unwrap();
            assert_eq!(
                caps.raw_text.artifact_sha256.as_deref(),
                Some(pin.sha256.as_str())
            );
            assert_eq!(
                caps.raw_text.artifact_revision.as_deref(),
                Some(pin.revision.as_str())
            );
        } else {
            assert!(caps.raw_text.artifact_sha256.is_none());
        }
        assert_eq!(caps.single_user_template, m.single_user);
        assert_eq!(caps.pdf, m.pdf);
        assert_eq!(caps.has_limits, m.limits.is_some());
        assert_eq!(
            caps.bundled_pricing,
            bundled_prices.models.contains_key(&m.id)
        );
        if let Some(v) = m.vision {
            let vc = caps.vision.as_ref().expect("expected vision capability");
            assert_eq!(vc.rule, v);
            assert_eq!(
                vc.processor_revision,
                tocolo::vision_spec(v).processor_revision
            );
        } else {
            assert!(caps.vision.is_none());
        }
    }
}

#[test]
#[ignore = "requires pinned tokenizers in TOCOLO_TEST_CACHE"]
fn manifest_per_digest_native_loader_gate() {
    use std::collections::BTreeMap;

    let cache = std::env::var("TOCOLO_TEST_CACHE")
        .expect("set TOCOLO_TEST_CACHE to run manifest_per_digest_native_loader_gate");
    let cache_dir = std::path::Path::new(&cache);

    // Deduplicate all pinned artifacts by SHA-256 while mapping back to a representative model ID.
    let mut by_sha: BTreeMap<String, (&str, &tocolo::Artifact)> = BTreeMap::new();
    for (repo, pin) in tocolo::artifacts() {
        by_sha
            .entry(pin.sha256.clone())
            .or_insert((repo.as_str(), pin));
    }

    let vectors = [
        "",
        "hello world",
        "Café 地球🌍",
        "   leading   trailing\n\nline2",
        "HTTPServer_v2(args)\t1234567890",
        "verification",
    ];
    let mut available = 0usize;
    let mut missing = Vec::new();
    let mut failures = Vec::new();

    for (sha, (repo, pin)) in &by_sha {
        let path = cache_dir.join(sha);
        if !path.is_file() {
            missing.push(format!("{repo} ({})", &sha[..12]));
            continue;
        }
        available += 1;
        // Find a catalog model backed by this repo to test the actual catalog construction path.
        let model_id = tocolo::models()
            .iter()
            .find(|m| m.artifact.as_deref() == Some(*repo))
            .map(|m| m.id.as_str());
        if let Some(id) = model_id {
            match Counter::new(
                id,
                Options {
                    cache: Some(cache_dir),
                    exact_text: false,
                },
            ) {
                Ok(c) => {
                    for &s in &vectors {
                        match c.text_tokens(s) {
                            Ok(tok) => {
                                if !s.is_empty()
                                    && tok > 0
                                    && let Ok(tr) = c.truncate(s, tok)
                                    && tr != s
                                {
                                    failures.push(format!(
                                        "{repo} ({id}): truncate({s:?}, {tok}) = {tr:?}"
                                    ));
                                }
                            }
                            Err(e) => failures.push(format!("{repo} ({id}) count error: {e}")),
                        }
                    }
                }
                Err(e) => failures.push(format!("{repo} ({id}) catalog open error: {e}")),
            }
        }
        // Also test direct raw HF tokenizer.json loading (and diff against hf-tokenizers if enabled).
        if pin.format.is_none() {
            let bytes = std::fs::read(&path).unwrap();
            match Counter::from_tokenizer_bytes(repo, tocolo::CustomFormat::HuggingFaceJson, &bytes)
            {
                Ok(c) => {
                    #[cfg(feature = "hf-tokenizers")]
                    {
                        let mut ref_tok = tokenizers::Tokenizer::from_bytes(&bytes).unwrap();
                        ref_tok.with_padding(None);
                        ref_tok.with_truncation(None).unwrap();
                        for &s in &vectors {
                            let ours = c.text_tokens(s).unwrap();
                            let theirs = ref_tok.encode(s, false).unwrap().len() as u64;
                            if ours != theirs {
                                failures.push(format!(
                                    "{repo} ({}) diff on {s:?}: ours={ours} vs hf={theirs}",
                                    &sha[..12]
                                ));
                            }
                        }
                    }
                    #[cfg(not(feature = "hf-tokenizers"))]
                    {
                        for &s in &vectors {
                            if let Err(e) = c.text_tokens(s) {
                                failures.push(format!("{repo} direct count error: {e}"));
                            }
                        }
                    }
                }
                Err(e) => failures.push(format!("{repo} ({}) native load failed: {e}", &sha[..12])),
            }
        }
    }

    assert!(
        available > 0,
        "no pinned digests found in {cache} ({} total digests)",
        by_sha.len()
    );
    assert!(
        failures.is_empty(),
        "per-digest loader gate failed on {}/{available} available digests (missing={}):\n{}",
        failures.len(),
        missing.len(),
        failures.join("\n")
    );
}

#[cfg(feature = "parallel")]
#[test]
fn batches_preserve_order_across_worker_counts_and_skewed_sizes() {
    let counter = Counter::new("gpt-4o", Options::default()).unwrap();
    let texts: Vec<String> = (0..1025)
        .map(|i| match i % 7 {
            0 => String::new(),
            1 => format!("문서 {i} 👩🏽‍💻"),
            2 => "a\0b".to_owned(),
            _ => "one two ".repeat(i % 41),
        })
        .collect();
    let expected: Vec<_> = texts
        .iter()
        .map(|s| counter.text_tokens(s).unwrap())
        .collect();
    for threads in [1, 2, 5] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        for size in [0, 1, 63, 64, 65, 125, 256, 1025] {
            let counts = pool.install(|| counter.text_batch(&texts[..size])).unwrap();
            assert_eq!(counts, &expected[..size]);
        }
        let long = "bonjour café ".repeat(16_384);
        let mixed = ["", &long, "word"];
        assert_eq!(
            pool.install(|| counter.text_batch(&mixed)).unwrap(),
            [0, counter.text_tokens(&long).unwrap(), 1]
        );
    }
}
