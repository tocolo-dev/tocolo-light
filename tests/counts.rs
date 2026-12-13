#![cfg(feature = "media")]
use serde_json::Value;
use std::{collections::HashSet, path::Path};
use tocolo::{Counter, Detail, Error, Options, Quality, artifact, models};
fn prepare(id: &str) -> Counter {
    Counter::new(id, Options::default()).unwrap()
}

fn vectors(counter: &Counter, key: &str) {
    let data: Value = serde_json::from_str(include_str!("fixtures/vectors.json")).unwrap();
    for (i, text) in data["texts"].as_array().unwrap().iter().enumerate() {
        let result = counter.text(text.as_str().unwrap()).unwrap();
        assert_eq!(
            result.tokens,
            data["counts"][key][i].as_u64().unwrap(),
            "{key} index {i}"
        );
        assert_eq!(result.quality, Quality::Exact);
    }
}
#[test]
fn official_tiktoken_counts() {
    vectors(&prepare("gpt-4o"), "o200k_base");
    vectors(&prepare("text-embedding-3-small"), "cl100k_base");
}

#[test]
fn catalog_integrity() {
    let mappings: Value = serde_json::from_str(include_str!("../data/text_mappings.json")).unwrap();
    assert!(models().windows(2).all(|w| w[0].id < w[1].id));
    for m in models() {
        assert_eq!(tocolo::model(&m.id).unwrap().id, m.id);
        if let Some(repo) = &m.artifact {
            let p = artifact(repo).unwrap();
            if repo.starts_with("cohere-public/") {
                assert!(p.revision.parse::<u64>().is_ok());
                assert!(
                    p.url
                        .as_ref()
                        .unwrap()
                        .ends_with(&format!("?generation={}", p.revision))
                );
            } else {
                assert_eq!(p.revision.len(), 40);
            }
            assert_eq!(p.sha256.len(), 64);
        }
        if m.backend == tocolo::Backend::Inferred {
            assert!(
                mappings[&m.id]["basis"].is_string(),
                "missing inference evidence for {}",
                m.id
            );
        }
        if m.backend == tocolo::Backend::Inferred && m.artifact.is_none() {
            let evidence = &mappings[&m.id];
            let expected_method = match evidence["basis"].as_str().unwrap() {
                "configured_model" => {
                    let base_id = evidence["base_model"].as_str().unwrap();
                    if let Some(base) = tocolo::model(base_id) {
                        assert!(matches!(
                            base.backend,
                            tocolo::Backend::MeasuredO200k | tocolo::Backend::O200kBase
                        ));
                    } else {
                        assert_eq!(base_id, "gpt-5.6-cyber");
                        assert_eq!(evidence["base_encoding"], "o200k_base");
                    }
                    "configured:o200k_base"
                }
                "digit_fit" => "nova_digit_o200k_v1",
                "grok_unicode_fit" => "grok_unicode_o200k_v2",
                other => panic!("Unrecognized bundled estimate basis {other}"),
            };
            assert_eq!(prepare(&m.id).text("").unwrap().method, expected_method);
        } else {
            assert_eq!(
                m.artifact.is_some(),
                matches!(
                    m.backend,
                    tocolo::Backend::Artifact
                        | tocolo::Backend::Reference
                        | tocolo::Backend::Inferred
                )
            );
        }
    }
}
#[test]
fn estimates_are_explicit() {
    for id in [
        "gpt-6.2-astra",
        "gpt-6.3-astra",
        "meta/muse-ember-1.1",
        "meta/muse-spark-1.3",
        "meta/muse-spark-1.3-contributor",
        "claude-opus-5-5",
        "MiniMax-M4",
        "Qwen/Qwen3-8B",
    ] {
        assert_eq!(
            prepare(id).text("こんにちは").unwrap().quality,
            Quality::Estimate
        );
        assert!(matches!(
            Counter::new(
                id,
                Options {
                    cache: None,
                    exact_text: true
                }
            ),
            Err(Error::ExactUnavailable(_))
        ));
    }
    assert!(matches!(
        Counter::new("gpt-4o-invented", Options::default()),
        Err(Error::UnknownModel(_))
    ));
}
#[test]
fn invalid_artifact_never_becomes_estimate() {
    let dir = std::env::temp_dir().join(format!("tocolo-corrupt-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join(&artifact("Qwen/Qwen3-8B").unwrap().sha256);
    std::fs::write(file, b"damaged").unwrap();
    assert!(matches!(
        Counter::new(
            "Qwen/Qwen3-8B",
            Options {
                cache: Some(&dir),
                exact_text: false
            }
        ),
        Err(Error::Artifact(_))
    ));
    std::fs::remove_dir_all(dir).unwrap();
}
#[test]
fn image_reference_examples() {
    for (id, w, h, detail, expected) in [
        ("gpt-4o", 1024, 1024, Detail::High, 765),
        ("gpt-4o", 1024, 1024, Detail::Low, 85),
        ("gpt-4o-mini", 512, 512, Detail::High, 8500),
        ("claude-opus-4-6", 1920, 1080, Detail::Auto, 1560),
        ("claude-opus-4-6", 1075, 1520, Detail::Auto, 1551),
        ("claude-opus-5-5", 1920, 1080, Detail::Auto, 2691),
        ("gpt-6-astra", 1024, 1024, Detail::High, 1229),
        ("gpt-6-astra", 2048, 2048, Detail::High, 3000),
        ("gpt-6-astra", 4096, 512, Detail::High, 2458),
        ("gpt-5.4", 2048, 2048, Detail::Low, 4916),
    ] {
        let result = prepare(id).image(w, h, detail).unwrap();
        assert_eq!(result.tokens, expected, "{id} {w}x{h}");
        assert_eq!(result.quality, Quality::Formula);
    }
}
#[test]
fn media_limits() {
    assert!(prepare("gpt-4o").image(0, 10, Detail::Low).is_err());
    assert!(
        prepare("gpt-6-astra")
            .image(6000, 6000, Detail::Original)
            .is_err()
    );
    assert!(
        prepare("gpt-6-astra")
            .image(6000, 6000, Detail::High)
            .is_ok()
    );
    assert!(prepare("gpt-4o").image(10, 10, Detail::Original).is_err());
    assert!(
        prepare("text-embedding-3-small")
            .image(16, 16, Detail::Auto)
            .is_err()
    );
    assert!(prepare("claude-opus-5-5").pdf_bytes(b"broken").is_err());
}
#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the fully provisioned artifact directory"]
fn all_pinned_tokenizers_match_reference() {
    let dir = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let mut seen = HashSet::new();
    for model in models() {
        if model.backend != tocolo::Backend::Artifact {
            continue;
        }
        let Some(repo) = &model.artifact else {
            continue;
        };
        let hash = &artifact(repo).unwrap().sha256;
        if seen.insert(hash) {
            let c = Counter::new(
                &model.id,
                Options {
                    cache: Some(Path::new(&dir)),
                    exact_text: true,
                },
            )
            .unwrap_or_else(|e| panic!("failed to load {} ({repo}): {e}", model.id));
            vectors(&c, hash);
            // Embedding tokenizers often ship caps. Long raw counts must survive them.
            assert!(c.text(&" hello".repeat(2048)).unwrap().tokens > 1000);
        }
    }
}

#[test]
fn files_use_native_media_semantics() {
    let pdf = include_bytes!("fixtures/two-pages.pdf");
    let c = prepare("claude-opus-5-5").pdf_bytes(pdf).unwrap();
    assert_eq!((c.pages, c.visual_allowance), (2, 3060));
    assert!(c.extracted_text.as_ref().unwrap().tokens >= 4);
    assert_eq!(
        c.tokens,
        c.visual_allowance + c.extracted_text.unwrap().tokens
    );
    let g = prepare("gemini-2.5-pro").pdf_bytes(pdf).unwrap();
    assert_eq!(g.tokens, 516);
    assert!(g.extracted_text.is_none());
    let image = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/square.png");
    assert_eq!(
        prepare("claude-opus-5-5")
            .image_file(image, Detail::Auto)
            .unwrap()
            .tokens,
        4
    );
}

#[test]
#[ignore = "requires a provisioned Qwen/Qwen3-8B tokenizer"]
fn one_provisioned_tokenizer() {
    let dir = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let repo = "Qwen/Qwen3-8B";
    let c = Counter::new(
        repo,
        Options {
            cache: Some(Path::new(&dir)),
            exact_text: true,
        },
    )
    .unwrap();
    // Newly assigned combining marks must not silently change Qwen's NFC behavior.
    assert_eq!(c.text("e\u{05c8}\u{0301}").unwrap().tokens, 4);
    vectors(&c, &artifact(repo).unwrap().sha256);
}

#[test]
fn claude_profiles_preserve_boundaries_and_exclude_frame() {
    for (id, text, expected) in [
        ("claude-opus-4-7", " hello", 2),
        ("claude-opus-4-8", " hello", 3),
        ("claude-sonnet-5", "a ", 2),
        ("claude-opus-5", "a ", 1),
        ("claude-opus-5-5", " hello", 3),
        ("claude-opus-4-5", "hello, world", 3),
        ("claude-opus-4-7", "", 0),
    ] {
        let c = prepare(id).text(text).unwrap();
        assert_eq!(c.tokens, expected, "{id}");
        assert_eq!(c.quality, Quality::Estimate);
    }
}

#[test]
#[ignore = "requires the pinned Google SentencePiece cache"]
fn gemini_reference_counts() {
    let dir = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let c = Counter::new(
        "gemini-2.5-pro",
        Options {
            cache: Some(Path::new(&dir)),
            exact_text: false,
        },
    )
    .unwrap();
    let vectors: Value = serde_json::from_str(include_str!("fixtures/vectors.json")).unwrap();
    let key = &artifact("google/gemma_pytorch").unwrap().sha256;
    for (i, t) in vectors["texts"].as_array().unwrap().iter().enumerate() {
        let result = c.text(t.as_str().unwrap()).unwrap();
        assert_eq!(result.tokens, vectors["counts"][key][i].as_u64().unwrap());
        assert_eq!(result.quality, Quality::Estimate);
    }
}

#[test]
fn grok_counts_emoji_sequences_and_preserves_ordinary_text() {
    let raw = prepare("gpt-4o");
    let family = "👨‍👩‍👧‍👦";
    for model in ["grok-4.5", "grok-4.6", "grok-4.7"] {
        let counter = prepare(model);
        assert_eq!(counter.text(family).unwrap().tokens, 1);
        assert_eq!(counter.text("🇨🇳🇯🇵🇺🇸 🧑‍🚀 👩🏻‍💻").unwrap().tokens, 7);
        for (text, expected) in [
            ("𝕳𝖊𝖑𝖑𝖔 𝓦𝓸𝓻𝓵𝓭 𝟙𝟚𝟛", 15),
            ("┌─┬─┐│├┼┤└┴┘╔═╗╚╝", 17),
            ("👩🏻‍💻𝕏👨‍👩‍👧‍👦", 3),
        ] {
            assert_eq!(counter.text(text).unwrap().tokens, expected);
        }
        let line = "─".repeat(32);
        assert_eq!(
            counter.text(&line).unwrap().tokens,
            raw.text(&line).unwrap().tokens
        );
        let mixed = format!("status {family} OK");
        let expected = raw.text("status ").unwrap().tokens + 1 + raw.text(" OK").unwrap().tokens;
        assert_eq!(counter.text(&mixed).unwrap().tokens, expected);
        for text in ["", "2026", "你好", "12 + 23", "☀︎", "a\u{301}"] {
            assert_eq!(
                counter.text(text).unwrap().tokens,
                raw.text(text).unwrap().tokens
            );
        }
    }
    assert_eq!(
        prepare("grok-4.3").text(family).unwrap().tokens,
        raw.text(family).unwrap().tokens
    );
}

#[test]
fn estimates_identify_measured_and_missing_tokenizers() {
    for (model, method) in [
        ("gpt-6-astra", "inferred:o200k_base"),
        ("gpt-6.1-terra", "inferred:o200k_base"),
        ("gpt-6.1-sol", "inferred:o200k_base"),
        ("gpt-6.2-sol", "inferred:o200k_base"),
        ("gpt-6.2-astra", "inferred:o200k_base"),
        ("gpt-6.3-astra", "inferred:o200k_base"),
        ("gpt-6.2-astra-healthcare", "configured:o200k_base"),
        ("codestral-latest", "o200k_base_proxy_missing_asset"),
        ("gemini-embedding-2", "o200k_base_proxy_missing_asset"),
        ("MiniMax-M4", "o200k_base_proxy_missing_asset"),
        ("gemini-3.5-flash-lite", "o200k_base_proxy_missing_asset"),
        ("qwen4-max", "o200k_base_proxy_missing_asset"),
        ("grok-4.7", "grok_unicode_o200k_v2"),
        ("mistral-embed", "o200k_base_proxy_missing_asset"),
        ("amazon.nova-pro-v1:0", "nova_digit_o200k_v1"),
        ("amazon.nova-2-lite-v1:0", "o200k_base_proxy_missing_asset"),
        ("grok-4.3", "o200k_base_proxy_missing_asset"),
        (
            "grok-4.20-multi-agent-0309",
            "o200k_base_proxy_missing_asset",
        ),
        (
            "gemini-3.1-flash-live-preview",
            "o200k_base_proxy_missing_asset",
        ),
        ("sonar-deep-research", "o200k_base_proxy_missing_asset"),
        ("sonar-reasoning-pro", "o200k_base_proxy_missing_asset"),
    ] {
        let result = prepare(model).text("hello world").unwrap();
        assert_eq!(result.quality, Quality::Estimate);
        assert_eq!(result.method, method);
        assert!(matches!(
            Counter::new(
                model,
                Options {
                    exact_text: true,
                    cache: None
                }
            ),
            Err(Error::ExactUnavailable(_))
        ));
    }
}

#[test]
#[ignore = "requires the provisioned common-prompt tokenizers"]
fn shared_corpus_regression() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let selected = std::env::var("TOCOLO_TEST_MODELS").ok();
    let cohort: Vec<String> =
        serde_json::from_str(include_str!("fixtures/proxy_cohort.json")).unwrap();
    let mut exercised = 0;
    for (corpus, report) in [
        (
            include_str!("fixtures/common_prompts.json"),
            include_str!("../docs/evidence/common-prompt-results.json"),
        ),
        (
            include_str!("fixtures/tokenizer_edges.json"),
            include_str!("../docs/evidence/tokenizer-edge-results.json"),
        ),
    ] {
        let inputs: Vec<Value> = serde_json::from_str(corpus).unwrap();
        let results: Value = serde_json::from_str(report).unwrap();
        assert_eq!(cohort.len(), results["models"].as_object().unwrap().len());
        for model in &cohort {
            if selected
                .as_ref()
                .is_some_and(|s| !s.split(',').any(|v| v == model))
            {
                continue;
            }
            let options = Options {
                cache: Some(Path::new(&cache)),
                exact_text: false,
            };
            let counter = Counter::new(model, options).unwrap();
            let backend = counter.model().backend;
            if matches!(
                backend,
                tocolo::Backend::Reference | tocolo::Backend::Inferred
            ) {
                assert!(matches!(
                    Counter::new(
                        model,
                        Options {
                            exact_text: true,
                            ..options
                        }
                    ),
                    Err(Error::ExactUnavailable(_))
                ));
            }
            let expected = &results["models"][model];
            for (i, input) in inputs.iter().enumerate() {
                assert_eq!(results["prompts"][i], input["id"]);
                let output = counter.text(input["text"].as_str().unwrap()).unwrap();
                assert_eq!(output.method, expected["method"], "{model}");
                assert_eq!(
                    output.tokens, expected["tokens"][i],
                    "{model} {}",
                    input["id"]
                );
                if let Some(truth) = expected["reference_tokens"].as_array() {
                    assert_eq!(output.tokens, truth[i], "{model} {}", input["id"]);
                }
            }
            exercised += 1;
        }
    }
    assert_eq!(
        exercised,
        2 * selected.map_or(cohort.len(), |s| s.split(',').count())
    );
}

#[test]
#[ignore = "requires the Kimi K3.1 Pro tokenizer"]
fn kimi_long_runs_and_unicode_windows() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let c = Counter::new(
        "kimi-k3.1-pro",
        Options {
            cache: Some(Path::new(&cache)),
            exact_text: false,
        },
    )
    .unwrap();
    for (text, expected) in [
        (" ".repeat(25_005) + "X", 101),
        ("a 我".repeat(133_333) + "xyz", 400_001),
        ("<|open|>[BOS]".to_owned(), 8),
    ] {
        assert_eq!(c.text(&text).unwrap().tokens, expected);
    }
}

/// Counts from DashScope 2.1.5 QwenTokenizer.encode with its default specials.
#[test]
#[ignore = "requires the Qwen-7B-Chat ranks"]
fn dashscope_unicode_markers_and_windows() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let counter = Counter::new(
        "qwen-max",
        Options {
            cache: Some(Path::new(&cache)),
            exact_text: false,
        },
    )
    .unwrap();
    for (text, tokens) in [
        ("e\u{301}".to_owned(), 1),
        (
            "<|extra_0|><|extra_204|><|extra_205|><|endoftext|>".to_owned(),
            12,
        ),
        ("a ".repeat(49_998) + "<|im_start|>", 50_003),
        ("aé ".repeat(33_333) + "ab\n        e\u{301}", 66_671),
        ("x y\n".repeat(50_003), 150_009),
    ] {
        assert_eq!(counter.text(&text).unwrap().tokens, tokens);
    }
}

/// Counts from the unfiltered xAI ranks and Python tiktoken.
#[test]
#[ignore = "requires the Grok 2 rank file"]
fn grok_words_keep_unicode_and_nonword_boundaries() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let options = Options {
        cache: Some(Path::new(&cache)),
        exact_text: false,
    };
    let counter = Counter::new("grok-4.3", options).unwrap();
    let multi = Counter::new("grok-4.20-multi-agent-0309", options).unwrap();
    assert!(matches!(
        multi.user_message("hello"),
        Err(Error::Unsupported(_))
    ));
    for (input, tokens) in [
        (" whispering nebula stardust".to_owned(), 4),
        (" A\r\n你好  123456 alpha <|endoftext|> 👩🏽‍⚕️".to_owned(), 23),
        ("don't XYZ École abc123".to_owned(), 6),
        ("a我  xyz 123\n".repeat(2_048) + "x", 14_337),
        (" ".repeat(25_005) + "X", 197),
    ] {
        let count = counter.text(&input).unwrap();
        assert_eq!(count.tokens, tokens);
        assert_eq!(count.quality, Quality::Estimate);
        assert!(count.method.starts_with("partial:grok_ascii_words_v1:"));
        let inherited = multi.text(&input).unwrap();
        assert_eq!(
            (inherited.tokens, inherited.quality),
            (tokens, Quality::Estimate)
        );
        assert!(
            inherited
                .method
                .starts_with("configured:grok_ascii_words_v1:")
        );
    }
    assert!(matches!(
        Counter::new(
            "grok-4.3",
            Options {
                exact_text: true,
                ..options
            }
        ),
        Err(Error::ExactUnavailable(_))
    ));
}

#[test]
#[ignore = "requires the pinned Ergo checkpoint in TOCOLO_TEST_CACHE"]
fn ergo_checkpoint_and_bedrock_alias_counts() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let report: Value =
        serde_json::from_str(include_str!("../docs/evidence/featured-text-results.json")).unwrap();
    let prompts: Vec<Value> =
        serde_json::from_str(include_str!("fixtures/common_prompts.json")).unwrap();
    for id in [
        "Amazon-FMR/Ergo",
        "Amazon-FMR/Ergo-bf16",
        "Amazon-FMR/Ergo-mxfp8",
        "amazon.ergo-1.0",
        "us.amazon.ergo-1.0",
        "global.amazon.ergo-1.0",
    ] {
        let counter = Counter::new(
            id,
            Options {
                cache: Some(Path::new(&cache)),
                exact_text: false,
            },
        )
        .unwrap();
        let row = &report["models"][id];
        let sha = row["tokenizer_sha256"].as_str().unwrap();
        for (i, p) in prompts.iter().enumerate() {
            let n = counter.text(p["text"].as_str().unwrap()).unwrap();
            assert_eq!(
                n.tokens,
                report["counts_by_tokenizer_sha256"][sha]["common_prompts"][i]
                    .as_u64()
                    .unwrap()
            );
            assert_eq!(n.method, row["method"]);
            assert_eq!(serde_json::to_value(n.quality).unwrap(), row["quality"]);
        }
        assert_eq!(counter.text("<bos>").unwrap().tokens, 1);
    }
}

#[test]
#[ignore = "requires the two Inkling 2 tokenizer assets in TOCOLO_TEST_CACHE"]
fn inkling_sdk_and_checkpoint_segmentation() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let options = Options {
        cache: Some(Path::new(&cache)),
        exact_text: true,
    };
    let sdk = Counter::new("tinker/thinkingmachines/Inkling-2-Small", options).unwrap();
    let checkpoint = Counter::new("thinkingmachines/Inkling-2-Small", options).unwrap();
    for (text, raw, hf) in [(" +++++", 2, 3), ("<|endoftext|>", 7, 1), ("你好", 2, 2)] {
        assert_eq!(sdk.text(text).unwrap().tokens, raw);
        assert_eq!(checkpoint.text(text).unwrap().tokens, hf);
    }
    assert_eq!(sdk.text("xchffff").unwrap().tokens, 2);
    assert_eq!(
        Counter::new("tinker/thinkingmachines/Inkling", Options::default())
            .unwrap()
            .text("你好")
            .unwrap()
            .tokens,
        1
    );
}

#[test]
fn gemini_embedding_visual_inputs_follow_the_fixed_budget() {
    let c = prepare("gemini-embedding-2");
    for (w, h) in [(1, 1), (128, 128), (16384, 16384)] {
        let count = c.image(w, h, Detail::Auto).unwrap();
        assert_eq!((count.tokens, count.quality), (258, Quality::Formula));
    }
    assert!(matches!(
        c.image(1, 16385, Detail::Auto),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        c.image(128, 128, Detail::High),
        Err(Error::Unsupported(_))
    ));
    let pdf = c
        .pdf_bytes(include_bytes!("fixtures/two-pages.pdf"))
        .unwrap();
    assert_eq!((pdf.pages, pdf.tokens, pdf.visual_allowance), (2, 516, 516));
    assert!(pdf.extracted_text.is_none());

    let mut doc = lopdf::Document::load_mem(include_bytes!("fixtures/two-pages.pdf")).unwrap();
    let pages_id = doc
        .catalog()
        .unwrap()
        .get(b"Pages")
        .unwrap()
        .as_reference()
        .unwrap();
    let mut kids: Vec<lopdf::Object> = doc.get_pages().into_values().map(Into::into).collect();
    for _ in 2..7 {
        let page = doc.add_object(lopdf::dictionary! { "Type" => "Page", "Parent" => pages_id });
        kids.push(page.into());
    }
    for limit in [6, 7] {
        let tree = doc.get_object_mut(pages_id).unwrap().as_dict_mut().unwrap();
        tree.set("Kids", kids[..limit].to_vec());
        tree.set("Count", limit as i64);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        if limit == 6 {
            assert_eq!(c.pdf_bytes(&bytes).unwrap().tokens, 1548);
        } else {
            assert!(matches!(c.pdf_bytes(&bytes), Err(Error::Invalid(_))));
        }
    }
}

#[test]
fn embedding_windows_reserve_checkpoint_boundaries_before_checking_raw_input() {
    // One sequence, with the prompt prefix included by the caller. Counts of
    // automatic specials come from Tokenizer.num_special_tokens_to_add(false).
    for (id, window, reserved) in [
        ("BAAI/bge-base-en-v1.5", 512, 2),
        ("intfloat/e5-base-v2", 512, 2),
        ("intfloat/e5-small-v2", 512, 2),
        ("intfloat/multilingual-e5-base", 512, 2),
        ("intfloat/multilingual-e5-large-instruct", 512, 2),
        ("intfloat/multilingual-e5-small", 512, 2),
        ("mixedbread-ai/mxbai-embed-large-v1", 512, 2),
        ("nomic-ai/nomic-embed-text-v2-moe", 512, 2),
        ("nomic-ai/nomic-embed-text-v1.5", 8_192, 2),
        ("jinaai/jina-embeddings-v3", 8_192, 2),
        ("jinaai/jina-embeddings-v4", 32_768, 0),
        ("nvidia/llama-nemotron-embed-1b-v2", 8_192, 1),
        ("UCSC-VLAA/OpenEmbed-0.8B", 262_144, 1),
        ("UCSC-VLAA/OpenEmbed-2B", 262_144, 1),
        ("UCSC-VLAA/OpenEmbed-4B", 262_144, 1),
        ("UCSC-VLAA/OpenEmbed-9B", 262_144, 1),
    ] {
        let m = tocolo::model(id).unwrap();
        assert_eq!(m.task, "embedding", "{id}");
        assert_eq!(m.artifact.as_deref(), Some(id));
        let limits = m.limits.unwrap();
        assert_eq!(limits.context_window, Some(window), "{id}");
        let raw = window - reserved;
        assert_eq!(limits.max_input_tokens, Some(raw), "{id}");
        assert_eq!(limits.check(raw, 0).unwrap().fits, Some(true), "{id}");
        assert_eq!(limits.check(raw + 1, 0).unwrap().input_overflow, 1, "{id}");
    }
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the full artifact cache"]
fn checkpoint_markers_count_without_automatic_templates() {
    // Pinned tokenizer.json, HF Tokenizers 0.22.2, add_special_tokens=false.
    let pool = tocolo::CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    let ling = "<role>HUMAN</role>hi<|role_end|><role>ASSISTANT</role><think>";
    for (id, text, expected) in [
        ("solar-mini-4-5", "Hi, how are you?", 6),
        ("solar-pro-4", "안녕하세요, 만나서 반갑습니다!", 6),
        ("inclusionAI/Ling-3.2-flash", ling, 12),
        ("inclusionAI/LingSante-3.1-flash", ling, 12),
        (
            "openbmb/MiniCPM5-15B-A2.5B",
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
            9,
        ),
        // Bare SentencePiece gives six and ten respectively for these inputs.
        ("Nanbeige/Nanbeige4.3-3B", "<|im_start|>", 1),
        ("Nanbeige/Nanbeige4.3-3B", "お誕生日おめでとう", 11),
        ("UCSC-VLAA/OpenEmbed-0.8B", "\n\n\n", 0),
        (
            "UCSC-VLAA/OpenEmbed-0.8B",
            "I'll don't we've they're 1234567890 !@#$%^&*()\r\n\n\n   trailing   ",
            30,
        ),
        ("UCSC-VLAA/OpenEmbed-2B", "hi\n\nthere", 3),
        ("UCSC-VLAA/OpenEmbed-4B", "\n\n<embedding>\n\n", 1),
        ("UCSC-VLAA/OpenEmbed-9B", "Cafe\u{301}\n<embedding>", 4),
    ] {
        let c = pool.open(id, true).unwrap();
        assert_eq!(c.text_tokens(text).unwrap(), expected, "{id}");
        assert_eq!(c.text_batch(&[text, ""]).unwrap(), [expected, 0], "{id}");
        assert!(c.fits(text, expected).unwrap(), "{id}");
        if expected > 0 {
            assert!(!c.fits(text, expected - 1).unwrap(), "{id}");
        }
        pool.clear();
    }
}
