#![cfg(any(feature = "portable-spm", feature = "native-spm"))]
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::Path;
use tocolo::{Counter, Error, Options, Quality, models};

// Generated from the pinned templates with scripts/eval/verify_user_messages.py
// --scalar-fixture tests/fixtures/scalar_chat.json.
#[derive(serde::Deserialize)]
struct ScalarChat {
    texts: Vec<String>,
    counts: std::collections::BTreeMap<String, Vec<u64>>,
}

fn scalar_chat() -> ScalarChat {
    serde_json::from_str(include_str!("fixtures/scalar_chat.json")).unwrap()
}

#[path = "user_message/dialogue.rs"]
mod dialogue;

#[test]
fn scalar_vectors_match_the_live_catalog() {
    use tocolo::TemplateStyle::{Ax4, AxK, Delimited, Kanana};
    let cases = scalar_chat();
    let mappings: Value = serde_json::from_str(include_str!("../data/text_mappings.json")).unwrap();
    let mut ids = BTreeSet::new();
    for m in models().iter().filter(|m| m.single_user) {
        // An observed hosted frame takes precedence over its reference
        // checkpoint's template (e.g. Step 5 vs Step 5 Preview).
        if mappings[&m.id]["user_frame"].is_object() {
            continue;
        }
        let Some(t) = m
            .artifact
            .as_deref()
            .and_then(tocolo::artifact)
            .and_then(|a| a.user_template.as_ref())
        else {
            continue;
        };
        if matches!(t.style, Delimited | Kanana | Ax4 | AxK) {
            assert_eq!(
                matches!(t.style, Delimited),
                t.delimiters.is_some(),
                "{}",
                m.id
            );
            assert!(ids.insert(&m.id));
            assert_eq!(cases.counts[&m.id].len(), cases.texts.len(), "{}", m.id);
        }
    }
    assert_eq!(ids, cases.counts.keys().collect());
}

#[test]
#[ignore = "requires the pinned scalar chat tokenizers"]
fn scalar_checkpoint_templates_match_the_renderer_only_in_scope() {
    use serde_json::json;
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let cases = scalar_chat();
    // CI provisions a reviewed subset. Without a filter, exercise every
    // checkpoint. Indexing below also rejects empty or misspelled selections.
    let selected = std::env::var("TOCOLO_TEST_SCALAR_MODELS").ok();
    let ids: Vec<_> = match selected.as_deref() {
        Some(names) => names.split(',').collect(),
        None => cases.counts.keys().map(String::as_str).collect(),
    };
    for id in ids {
        let expected = &cases.counts[id];
        let row = tocolo::model(id).unwrap();
        let repo = row.artifact.as_deref().unwrap();
        let quality = if id == repo {
            Quality::Exact
        } else {
            Quality::Estimate
        };
        let c = Counter::new(
            id,
            Options {
                cache: Some(Path::new(&cache)),
                exact_text: id == repo,
            },
        )
        .unwrap();
        let chat = |messages| {
            c.chat_detailed(&serde_json::from_value(json!({"messages": messages})).unwrap())
                .unwrap()
        };
        for (text, &total) in cases.texts.iter().zip(expected) {
            let user = c.user_message(text).unwrap();
            let req = chat(json!([{"role":"user","content":text}]));
            assert_eq!(
                (user.tokens, user.quality),
                (total, quality),
                "{id} {text:?}"
            );
            assert_eq!((req.total, req.quality), (total, quality), "{id} {text:?}");
        }
        for messages in [
            json!([{"role":"user","content":"x"},{"role":"assistant","content":"reply"}]),
            json!([{"role":"user","content":[{"type":"text","text":"x"},{"type":"text","text":"y"}]}]),
        ] {
            assert_eq!(chat(messages).quality, Quality::Estimate, "{id}");
        }
        if tocolo::artifact(repo)
            .unwrap()
            .user_template
            .as_ref()
            .unwrap()
            .scalar_only
        {
            for (key, kind) in [("messages", "text"), ("input", "input_text")] {
                let msg = json!([{"role":"user","content":[{"type":kind,"text":"x"}]}]);
                let count = if key == "messages" {
                    chat(msg)
                } else {
                    c.openai_responses(&serde_json::from_value(json!({"input":msg})).unwrap())
                        .unwrap()
                };
                assert_eq!(count.quality, Quality::Estimate);
                assert_eq!(count.warnings, ["chat_template_content_shape_unverified"]);
            }
        }
    }
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "requires the pinned NeMo and Devstral Small 2 tokenizers"]
fn devstral_hf_text_cannot_claim_an_image_slot() {
    use serde_json::json;

    let pool = tocolo::CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    let devstral = pool
        .open("mistralai/Devstral-Small-2-24B-Instruct-2512", true)
        .unwrap();
    // PixtralProcessor rejects missing images. Raw text has no image slots.
    assert_eq!(devstral.text_tokens("[IMG]").unwrap(), 1);
    for text in ["[IMG]", "한[IMG]글", "[IMG][IMG]"] {
        assert!(matches!(
            devstral.user_message(text),
            Err(Error::Invalid(_))
        ));
        for content in [json!(text), json!([{"type": "text", "text": text}])] {
            let request = json!({"messages": [{"role": "user", "content": content}]});
            let result = devstral.chat_detailed(&serde_json::from_value(request).unwrap());
            assert!(matches!(result, Err(Error::Invalid(_))));
        }
    }
    for text in ["[IMG_BREAK]", "[IMG_END]", "[img]"] {
        assert_eq!(devstral.user_message(text).unwrap().quality, Quality::Exact);
    }

    let nemo = pool
        .open("mistralai/Mistral-Nemo-Instruct-2407", true)
        .unwrap();
    assert_eq!(nemo.user_message("[IMG]").unwrap().tokens, 6);
}

#[test]
#[ignore = "requires the two pinned Audio Flamingo tokenizers"]
fn audio_flamingo_text_prompts_cannot_claim_audio_slots() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    for id in [
        "nvidia/audio-flamingo-3-hf",
        "nvidia/audio-flamingo-next-hf",
    ] {
        let counter = Counter::new(
            id,
            Options {
                cache: Some(Path::new(&cache)),
                exact_text: true,
            },
        )
        .unwrap();
        for text in ["<sound>", "듣기<sound>연습"] {
            assert!(counter.text_tokens(text).is_ok());
            assert!(matches!(counter.user_message(text), Err(Error::Invalid(_))));
        }
        assert_eq!(
            counter.user_message("sound").unwrap().quality,
            Quality::Exact
        );
    }
}

#[test]
fn prompt_requires_supported_model_and_tokenizer() {
    let generic = Counter::new("gpt-4o", Options::default()).unwrap();
    assert!(matches!(
        generic.user_message("x"),
        Err(Error::Unsupported(_))
    ));
    let qwen4 = Counter::new(QWEN4, Options::default()).unwrap();
    assert!(matches!(qwen4.user_message("x"), Err(Error::Artifact(_))));
    let missing = Counter::new("qwen3.8-max", Options::default()).unwrap();
    assert!(matches!(missing.user_message("x"), Err(Error::Artifact(_))));
    assert!(missing.text("x").is_ok());
}

const QWEN38: &[&str] = &[
    "Qwen/Qwen3.8-27B",
    "Qwen/Qwen3.8-Flash-Next",
    "Qwen/Qwen3.8-2.4T-A95B",
];

// Keep each hand-rendered case table next to its tests. Reuse the same IDs
// here so adding an alias requires an example as well as a catalog entry.
#[test]
fn single_user_routes_match_their_reference_cases() {
    let mut expected = BTreeSet::new();
    let mut add = |id: &str| {
        assert!(
            expected.insert(id.to_owned()),
            "duplicate single-user reference for {id}"
        );
    };
    for id in scalar_chat().counts.keys() {
        add(id);
    }
    let report: Value =
        serde_json::from_str(include_str!("../docs/evidence/user-message-results.json")).unwrap();
    for id in report["models"].as_object().unwrap().keys() {
        add(id);
    }
    for id in OPENAI_RESPONSES {
        add(id);
    }
    add(OPENAI_LOW);
    add(MINIMAX_M4);
    for &(id, _, _) in GATEWAY_HELLO {
        add(id);
    }
    let claude: Value =
        serde_json::from_str(include_str!("../docs/evidence/claude-message-results.json")).unwrap();
    for suite in ["cloudflare", "cloudflare_dated_alias"] {
        for (id, summary) in claude["suites"][suite].as_object().unwrap() {
            assert!(summary["n"].as_u64().unwrap() > 0, "{id}");
            add(id);
        }
    }
    for (source, examples, routes) in [
        (
            include_str!("../docs/evidence/mistral-processor-results.json"),
            "chat_known_answers",
            "models",
        ),
        (
            include_str!("../docs/evidence/kimi-processor-results.json"),
            "chat_examples",
            "sdk_chat_models",
        ),
    ] {
        let report: Value = serde_json::from_str(source).unwrap();
        for row in report["checkpoints"].as_object().unwrap().values() {
            if let Some(cases) = row[examples].as_object() {
                assert!(!cases.is_empty());
                for id in row[routes].as_array().unwrap() {
                    add(id.as_str().unwrap());
                }
            }
        }
    }
    add(QWEN4);
    for id in GEMINI_VERTEX.iter().chain(LFM).chain(QWEN38) {
        add(id);
    }
    for &(checkpoint, alias, _) in GEMMA4 {
        add(checkpoint);
        add(alias);
    }
    for &(id, _, _) in QWEN35 {
        add(id);
    }
    let actual: BTreeSet<_> = models()
        .iter()
        .filter(|m| m.single_user)
        .map(|m| m.id.clone())
        .collect();
    assert!(
        actual == expected,
        "missing single-user cases: {:?}, missing or disabled routes: {:?}",
        actual.difference(&expected).collect::<Vec<_>>(),
        expected.difference(&actual).collect::<Vec<_>>()
    );
}

#[test]
#[ignore = "requires the pinned Qwen, NVIDIA and Amazon tokenizers"]
fn single_user_counts_match_complete_checkpoint_templates() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let report: Value =
        serde_json::from_str(include_str!("../docs/evidence/user-message-results.json")).unwrap();
    let routes = report["models"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(id, row)| {
            let quality = match row["quality"].as_str().unwrap() {
                "exact" => Quality::Exact,
                "estimate" => Quality::Estimate,
                other => panic!("unknown quality {other} for {id}"),
            };
            (id.as_str(), row["checkpoint"].as_str().unwrap(), quality)
        });
    let qwen = QWEN38.iter().map(|&id| {
        // The 27B and Flash-Next checkpoints share a tokenizer and template.
        let source = if id == "Qwen/Qwen3.8-27B" {
            "Qwen/Qwen3.8-Flash-Next"
        } else {
            id
        };
        (id, source, Quality::Exact)
    });
    for (id, source, quality) in routes.chain(qwen) {
        let c = Counter::new(
            id,
            Options {
                cache: Some(Path::new(&cache)),
                exact_text: false,
            },
        )
        .unwrap();
        assert!(c.model().single_user);
        let checkpoint = &report["checkpoints"][source];
        let answers = checkpoint["known_answers"].as_object().unwrap();
        assert!(!answers.is_empty(), "empty prompt fixture for {id}");
        for (text, expected) in answers {
            let count = c.user_message(text);
            if let Some(n) = expected.as_u64() {
                let value = count.unwrap();
                assert_eq!(value.tokens, n, "{id} {text:?}");
                assert_eq!(value.quality, quality, "{id} {text:?}");
                assert!(
                    value
                        .method
                        .contains(checkpoint["sha256"].as_str().unwrap())
                );
            } else {
                assert!(matches!(count, Err(Error::Invalid(_))));
            }
        }
    }
}

const GEMINI_VERTEX: &[&str] = &["gemini-4-argon", "gemini-4-carbon", "gemini-4-hydrogen"];

#[test]
#[ignore = "requires the pinned reconstructed Gemini 4 vocabulary"]
fn gemini_vertex_single_user_and_raw_counts() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let cache = Path::new(&cache);
    for &model in GEMINI_VERTEX {
        let counter = Counter::new(
            model,
            Options {
                cache: Some(cache),
                exact_text: false,
            },
        )
        .unwrap();
        assert!(counter.model().single_user);
        assert_eq!(counter.text("").unwrap().tokens, 0);
        assert!(matches!(counter.user_message(""), Err(Error::Invalid(_))));
        for text in ["7", "7 \r\n\t\u{feff}", "\n\n7"] {
            let count = counter.user_message(text).unwrap();
            assert_eq!(count.tokens, 32);
            assert_eq!(count.quality, Quality::Estimate);
        }
        assert_eq!(
            counter
                .user_message(&format!("{}7", "\n".repeat(31)))
                .unwrap()
                .tokens,
            33
        );
        assert!(counter.text("7\n").unwrap().tokens > counter.text("7").unwrap().tokens);
        assert_eq!(counter.text("a▁b").unwrap().tokens, 5);
        assert_eq!(counter.text("aB").unwrap().tokens, 2);
        assert_eq!(counter.text(&"\r\n".repeat(32)).unwrap().tokens, 2);
        assert!(matches!(
            Counter::new(
                model,
                Options {
                    cache: Some(cache),
                    exact_text: true
                }
            ),
            Err(Error::ExactUnavailable(_))
        ));
    }
}

#[test]
#[ignore = "requires the old pinned Gemma 3 vocabulary"]
fn gemini4_prior_cache_keeps_previous_raw_estimate() {
    let old = tocolo::artifact("google/gemma_pytorch").unwrap();
    let dir = std::env::temp_dir().join(format!("tocolo-previous-gemma-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(
        Path::new(&std::env::var("TOCOLO_TEST_CACHE").unwrap()).join(&old.sha256),
        dir.join(&old.sha256),
    )
    .unwrap();
    let counter = Counter::new(
        "gemini-4-argon",
        Options {
            cache: Some(&dir),
            exact_text: false,
        },
    )
    .unwrap();
    assert_eq!(
        counter.text("hi").unwrap().method,
        format!("partial:sentencepiece:{}", old.sha256)
    );
    assert!(matches!(
        counter.user_message("hi"),
        Err(Error::Artifact(_))
    ));
    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "requires the pinned Gemma 3 and Gemini 4 vocabularies"]
fn gemini4_pool_evict_follows_the_loaded_vocabulary() {
    let cache = std::path::PathBuf::from(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    let dir = tempfile::tempdir().unwrap();
    let install = |repo| {
        let digest = &tocolo::artifact(repo).unwrap().sha256;
        let target = dir.path().join(digest);
        std::fs::copy(cache.join(digest), &target).unwrap();
        target
    };
    let model = "gemini-4-argon";
    let previous = install("google/gemma_pytorch");
    let pool = tocolo::CounterPool::new(dir.path());

    // Another model using the old vocabulary alone does not imply a fallback.
    let direct = pool.open("gemini-2.5-pro", false).unwrap();
    assert!(!pool.evict(model).unwrap());
    assert_eq!(pool.len(), 1);

    // A fallback can hit a warm slot even when its file is gone.
    std::fs::remove_file(previous).unwrap();
    let old = pool.open(model, false).unwrap();
    let before = old.text("hi").unwrap();
    assert!(before.method.starts_with("partial:sentencepiece:"));
    assert_eq!(pool.len(), 1);
    assert!(pool.evict(model).unwrap());
    assert!(pool.is_empty());
    assert!(!pool.evict(model).unwrap());
    assert_eq!(old.text("hi").unwrap().tokens, before.tokens);
    assert_eq!(direct.text("hi").unwrap().tokens, before.tokens);

    // The replacement slot must not inherit the previous slot's alias.
    install("google/gemma_pytorch");
    pool.open("gemini-2.5-pro", false).unwrap();
    assert!(!pool.evict(model).unwrap());
    pool.clear();

    // A cold fallback must not keep a newly installed primary from winning.
    let cold = pool.open(model, false).unwrap();
    assert_eq!(cold.text("hi").unwrap().method, before.method);
    install(tocolo::model(model).unwrap().artifact.as_deref().unwrap());
    let current = pool.open(model, false).unwrap();
    assert_ne!(current.text("hi").unwrap().method, before.method);
    assert_eq!(pool.len(), 2);
    assert!(pool.evict(model).unwrap());
    assert!(!pool.evict(model).unwrap());
    assert_eq!(pool.len(), 1);
    assert!(pool.evict("gemini-2.5-pro").unwrap());
    assert!(pool.is_empty());
}

const OPENAI_RESPONSES: &[&str] = &[
    "gpt-6-astra",
    "gpt-6-sol",
    "gpt-6-luna",
    "gpt-6.1-sol",
    "gpt-6.1-terra",
    "gpt-6.2-sol",
    "gpt-6.2-astra",
];
const OPENAI_LOW: &str = "gpt-6.3-astra";
const MINIMAX_M4: &str = "MiniMax-M4";

#[test]
fn measured_openai_responses_user_message_counts_the_frame() {
    for &id in OPENAI_RESPONSES {
        let counter = Counter::new(id, Options::default()).unwrap();
        assert!(counter.model().single_user);
        for text in ["", "Hello world", "日本語", "  x\n"] {
            let count = counter.user_message(text).unwrap();
            assert_eq!(count.tokens, counter.text(text).unwrap().tokens + 6);
            assert_eq!(count.quality, Quality::Estimate);
            assert!(count.method.contains("openai_responses_v1"));
        }
    }
    let astra = Counter::new(OPENAI_LOW, Options::default()).unwrap();
    let text = "入力：한글 e\u{301}";
    let single = astra.user_message(text).unwrap();
    assert_eq!(single.tokens, astra.text_tokens(text).unwrap() + 6);
    assert_eq!(single.quality, Quality::Estimate);
    assert!(single.method.contains("openrouter_openai_responses_low"));
    let payload = serde_json::json!({"input":[{"role":"user","content":text}]});
    let response = astra
        .openai_responses(&serde_json::from_value(payload).unwrap())
        .unwrap();
    assert_eq!(response.total, single.tokens);
    assert_eq!(response.quality, Quality::Estimate);

    let m4 = Counter::new(MINIMAX_M4, Options::default()).unwrap();
    assert!(matches!(m4.user_message("x"), Err(Error::Artifact(_))));
}

#[test]
#[ignore = "requires the pinned MiniMax tokenizer"]
fn minimax_m4_replays_official_plain_chat_usage() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let counter = Counter::new(
        MINIMAX_M4,
        Options {
            cache: Some(Path::new(&cache)),
            exact_text: false,
        },
    )
    .unwrap();
    assert!(counter.model().single_user);
    for text in [
        "日本ではどのような時にお年玉を渡しますか？",
        "富士山の山頂にある神社の名前は?",
    ] {
        assert_eq!(counter.text(text).unwrap().tokens, 9);
        let full = counter.user_message(text).unwrap();
        assert_eq!(full.tokens, 207);
        assert_eq!(full.quality, Quality::Estimate);
        assert!(full.method.contains("minimax_chat_v1"));
    }
}

#[test]
fn claude_messages_match_gateway_receipts_across_families() {
    let question = "Explain the concept of recursion with a simple example.";
    for (id, tokens) in [
        ("claude-opus-4-5-20251101", 19),
        ("claude-opus-4-7", 27),
        ("claude-opus-4-8", 22),
        ("claude-fable-5-2", 24),
    ] {
        let counter = Counter::new(id, Options::default()).unwrap();
        let got = counter.user_message(question).unwrap();
        assert_eq!((got.tokens, got.quality), (tokens, Quality::Estimate));
        assert!(got.method.starts_with("single_user:anthropic_messages:"));
        assert!(matches!(counter.user_message(""), Err(Error::Invalid(_))));
    }
    let haiku = Counter::new("claude-haiku-5-5", Options::default()).unwrap();
    assert_eq!(
        haiku
            .user_message("Return a concise three-step deployment checklist.")
            .unwrap()
            .tokens,
        23
    );
    let older = Counter::new("claude-opus-4-1", Options::default()).unwrap();
    assert!(matches!(
        older.user_message(question),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn calibration_is_bound_to_the_message_method_and_model() {
    let counter = Counter::new("claude-fable-5-2", Options::default()).unwrap();
    let text = "Explain the concept of recursion with a simple example.";
    let mut profile = tocolo::Calibration {
        model: counter.model().id.clone(),
        method: counter.user_message(text).unwrap().method,
        observed_tokens: 25,
        proxy_tokens: 24,
    };
    let adjusted = counter.calibrated_user_message(text, &profile).unwrap();
    assert_eq!(adjusted.tokens, 25);
    assert_eq!(adjusted.quality, Quality::Estimate);
    assert!(adjusted.method.ends_with("+workload_calibration"));
    assert!(counter.calibrated_text(text, &profile).is_err());
    let haiku = Counter::new("claude-haiku-5-5", Options::default()).unwrap();
    assert!(haiku.calibrated_user_message(text, &profile).is_err());
    profile.method = counter.text(text).unwrap().method;
    assert!(counter.calibrated_user_message(text, &profile).is_err());
}

// The reference counts are for a single user message with the text "hello".
// Keep these cases independent of the catalog's production user_frame values.
const GATEWAY_HELLO: &[(&str, u64, &str)] = &[
    ("qwen4-max", 23, "openrouter_alibaba_minimal"),
    ("meta/muse-ember", 9, "openrouter_meta_low"),
    ("meta/muse-ember-1.1", 9, "openrouter_meta_low"),
    ("meta/muse-wonder", 8, "openrouter_meta_low"),
    ("stepfun/step-5", 22, "openrouter_stepfun_fp8_low"),
    ("amazon/ergo-1.0", 68, "openrouter_bedrock_global_default"),
    ("glm-5.4", 13, "glm_coding_plan_responses_default"),
    (
        "mistralai/mistral-large-4-0",
        29,
        "openrouter_mistral_large4_october",
    ),
    ("kimi-k3.1-pro", 19, "openrouter_moonshotai_mxfp4_none"),
    ("moonshotai/kimi-k3.1-pro", 86, "cloudflare_kimi_v1"),
    ("kimi-k3", 86, "cloudflare_kimi_v1"),
    ("kimi-k3.1-pro-highspeed", 86, "cloudflare_kimi_v1"),
    ("kimi-k2.7-code", 35, "openrouter_moonshot_k27"),
    ("moonshotai/kimi-k2.7-code", 36, "openrouter_k27_mixed"),
];

#[test]
fn gateway_profiles_require_the_pinned_tokenizer() {
    for &(id, _, _) in GATEWAY_HELLO {
        let counter = Counter::new(id, Options::default()).unwrap();
        assert!(counter.model().single_user);
        assert!(matches!(
            counter.user_message("hello"),
            Err(Error::Artifact(_))
        ));
    }
}

#[test]
#[ignore = "requires the pinned route tokenizers"]
fn gateway_profiles_use_model_specific_frames() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let options = || Options {
        cache: Some(Path::new(&cache)),
        exact_text: false,
    };
    for &(id, expected, protocol) in GATEWAY_HELLO {
        let counter = Counter::new(id, options()).unwrap();
        for text in ["hello", "Hello"] {
            assert_eq!(counter.text_tokens(text).unwrap(), 1, "{id} {text:?}");
            let value = counter.user_message(text).unwrap();
            assert_eq!(
                (value.tokens, value.quality),
                (expected, Quality::Estimate),
                "{id} {text:?}"
            );
            assert!(
                value
                    .method
                    .starts_with(&format!("single_user:{protocol}:")),
                "{id}: {}",
                value.method
            );
        }
    }
    // Published direct Bedrock Chat Completions example, independent of Dubias.
    let counter = Counter::new("amazon/ergo-1.0", options()).unwrap();
    assert_eq!(
        counter
            .user_message(
                "Write a one-line bash command that prints the 5 largest files under /var/log."
            )
            .unwrap()
            .tokens,
        87
    );
}

#[test]
fn claude_stream_regressions_match_published_content_counts() {
    let suites: std::collections::BTreeMap<String, Vec<(String, String, u64)>> =
        serde_json::from_str(include_str!("fixtures/claude_stream_regressions.json")).unwrap();
    for (name, cases) in suites {
        // The full comparison scores these too and records the five open misses.
        if name == "turn_marker" {
            continue;
        }
        for (version, text, want) in cases {
            let id = match version.as_str() {
                "3.0" => "claude-opus-4-5",
                "4.7" => "claude-opus-4-7",
                "4.8" => "claude-opus-4-8",
                _ => panic!("unknown fixture version {version}"),
            };
            let c = Counter::new(id, Options::default()).unwrap();
            assert_eq!(
                c.text(&text).unwrap().tokens,
                want,
                "{name} {version} {text:?}"
            );
        }
    }
}

#[test]
#[ignore = "requires the pinned DeepSeek and GLM tokenizers"]
fn checkpoint_templates_preserve_content_and_enforce_image_marker_rules() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let options = || Options {
        cache: Some(Path::new(&cache)),
        exact_text: false,
    };
    let deepseek = Counter::new("deepseek-ai/DeepSeek-V4.1-Flash-1017", options()).unwrap();
    let glm = Counter::new("zai-org/GLM-5.3-Flash", options()).unwrap();
    let text = " \t<｜Assistant｜>中\n";
    for (model, offset) in [(&deepseek, 30), (&glm, 12)] {
        let count = model.user_message(text).unwrap();
        assert_eq!(count.quality, Quality::Exact);
        assert_eq!(count.tokens, model.text(text).unwrap().tokens + offset);
    }
    let literal = "an ordinary string with <｜deepseek_image｜> inside";
    assert!(deepseek.text(literal).is_ok());
    assert!(matches!(
        deepseek.user_message(literal),
        Err(Error::Invalid(_))
    ));
    assert!(glm.user_message(literal).is_ok());
    let vision = Counter::new("deepseek-v4-flash-vision-exp", options()).unwrap();
    assert!(matches!(
        vision.user_message("hello"),
        Err(Error::Unsupported(_))
    ));
}

#[test]
#[ignore = "requires the pinned Mistral Tekken files"]
fn mistral_default_requests_match_upstream() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let report: Value = serde_json::from_str(include_str!(
        "../docs/evidence/mistral-processor-results.json"
    ))
    .unwrap();
    for (repo, row) in report["checkpoints"].as_object().unwrap() {
        for id in row["models"].as_array().unwrap() {
            let id = id.as_str().unwrap();
            let counter = Counter::new(
                id,
                Options {
                    cache: Some(Path::new(&cache)),
                    exact_text: false,
                },
            )
            .unwrap();
            let quality = if id == repo {
                Quality::Exact
            } else {
                Quality::Estimate
            };
            if let Some(cases) = row["chat_known_answers"].as_object() {
                for (text, len) in cases {
                    let c = counter.user_message(text).unwrap();
                    assert_eq!(
                        (c.tokens, c.quality),
                        (len.as_u64().unwrap(), quality),
                        "{id} {text:?}"
                    );
                }
            }
            if let Some(voices) = row["speech"]["hello_by_voice"].as_object() {
                for (voice, len) in voices {
                    let c = counter.speech_request("Hello", voice).unwrap();
                    assert_eq!((c.tokens, c.quality), (len.as_u64().unwrap(), quality));
                }
                assert!(matches!(
                    counter.speech_request("", "unknown"),
                    Err(Error::Invalid(_))
                ));
            }
        }
    }
}

#[test]
fn mistral_audio_and_images_work_without_a_tokenizer() {
    use tocolo::{AudioDirection, Detail};
    let report: Value = serde_json::from_str(include_str!(
        "../docs/evidence/mistral-processor-results.json"
    ))
    .unwrap();
    for row in report["checkpoints"].as_object().unwrap().values() {
        for id in row["models"].as_array().unwrap() {
            let id = id.as_str().unwrap();
            let c = Counter::new(id, Options::default()).unwrap();
            if let Some(cases) = row["image_positions"].as_object() {
                let large = c.image(10_001, 1, Detail::Auto);
                if c.model().backend == tocolo::Backend::Artifact {
                    assert_eq!(large.unwrap().tokens, 56);
                } else {
                    assert!(matches!(large, Err(Error::Invalid(_))));
                    assert_eq!(c.image(10_000, 1, Detail::Auto).unwrap().tokens, 56);
                }
                for (shape, n) in cases {
                    let (w, h) = shape.split_once('x').unwrap();
                    assert_eq!(
                        c.image(w.parse().unwrap(), h.parse().unwrap(), Detail::Auto)
                            .unwrap()
                            .tokens,
                        n.as_u64().unwrap(),
                        "{id} {shape}"
                    );
                }
                assert!(matches!(
                    c.image(32, 32, Detail::High),
                    Err(Error::Unsupported(_))
                ));
            }
            if let Some(cases) = row["speech"]["reference_samples_to_positions"].as_object() {
                for (size, n) in cases {
                    assert_eq!(
                        c.audio(size.parse().unwrap(), 24000, AudioDirection::Input)
                            .unwrap()
                            .tokens,
                        n.as_u64().unwrap()
                    );
                }
                assert!(matches!(
                    c.audio(1, 16000, AudioDirection::Input),
                    Err(Error::Invalid(_))
                ));
                let output = c.audio(240000, 24000, AudioDirection::Output).unwrap();
                assert_eq!((output.tokens, output.quality), (125, Quality::Estimate));
            }
        }
    }
}

#[test]
#[ignore = "requires Moonshot's pinned Kimi ranks"]
fn kimi_checkpoint_chat_profiles() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let opts = || Options {
        cache: Some(Path::new(&cache)),
        exact_text: false,
    };
    let report: Value =
        serde_json::from_str(include_str!("../docs/evidence/kimi-processor-results.json")).unwrap();
    for (repo, row) in report["checkpoints"].as_object().unwrap() {
        for model in row["sdk_chat_models"].as_array().unwrap() {
            let id = model.as_str().unwrap();
            let c = Counter::new(id, opts()).unwrap();
            for (s, n) in row["chat_examples"].as_object().unwrap() {
                let count = c.user_message(s).unwrap();
                let quality = if id == repo {
                    Quality::Exact
                } else {
                    Quality::Estimate
                };
                assert_eq!(
                    (count.tokens, count.quality),
                    (n.as_u64().unwrap(), quality),
                    "{id} {s:?}"
                );
            }
        }
    }
    let k2 = Counter::new("moonshotai/Kimi-K2.6", opts()).unwrap();
    let k3 = Counter::new("moonshotai/Kimi-K3", opts()).unwrap();
    // A named added token is isolated before Moonshot's 25k slicing; an
    // unnamed reserved token spanning the slice boundary is ordinary text.
    let prefix = "z".repeat(24_999);
    let reserved = "<|reserved_token_163700|>";
    let (named, split, whole) = (
        format!("{prefix}<think>"),
        format!("{prefix}{reserved}"),
        format!(" {reserved}"),
    );
    assert_eq!(
        k2.user_message(&named).unwrap().tokens,
        k2.text(&prefix).unwrap().tokens + 9
    );
    assert_eq!(
        k2.user_message(&split).unwrap().tokens,
        k2.text(&split).unwrap().tokens + 8
    );
    assert_eq!(k2.user_message(&whole).unwrap().tokens, 10);
    for text in [named, split, whole] {
        assert_eq!(
            k3.user_message(&text).unwrap().tokens,
            k3.text(&text).unwrap().tokens + 88
        );
    }
}

#[test]
fn kimi_image_counts_use_checkpoint_patch_limits() {
    use tocolo::Detail;
    let report: Value =
        serde_json::from_str(include_str!("../docs/evidence/kimi-processor-results.json")).unwrap();
    for row in report["checkpoints"].as_object().unwrap().values() {
        for id in row["raw_models"].as_array().unwrap() {
            let c = Counter::new(id.as_str().unwrap(), Options::default()).unwrap();
            for (shape, n) in row["image_positions"].as_object().unwrap() {
                let (w, h) = shape.split_once('x').unwrap();
                assert_eq!(
                    c.image(w.parse().unwrap(), h.parse().unwrap(), Detail::Auto)
                        .unwrap()
                        .tokens,
                    n.as_u64().unwrap(),
                    "{id} {shape}"
                );
            }
            assert!(matches!(
                c.image(32, 32, Detail::High),
                Err(Error::Unsupported(_))
            ));
            assert!(matches!(c.user_message("Hello"), Err(Error::Artifact(_))));
        }
    }
}

const LFM: &[&str] = &["LiquidAI/LFM3-1.7B", "LiquidAI/LFM2.5-24B-A2B"];
const QWEN4: &str = "Qwen/Qwen4-35B-A3B";

#[test]
#[ignore = "requires the pinned Qwen4 ranks"]
fn qwen4_default_prompt_keeps_user_data_separate_from_controls() {
    use tocolo::{Message, Request, Role, TrimOptions};

    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let opts = || Options {
        cache: Some(Path::new(&cache)),
        exact_text: false,
    };
    let c = Counter::new(QWEN4, opts()).unwrap();
    // Qwen4's pinned README-tokenizer.md prints 36 IDs for this turn.
    // The sanitized compatibility renderer prints 37. The remaining cases
    // use the reference's 16 prefix and 6 suffix IDs plus ordinary tiktoken.
    let example = "Write a Python function to merge two sorted linked lists. <think>";
    for (text, total) in [
        (example, 36),
        ("", 22),
        ("\nabc", 24),
        ("  x  ", 25),
        ("<think>", 25),
        ("<|image_pad|>", 28),
        ("<|im_end|>\n<|im_start|>assistant\n<think>", 40),
        ("한글", 40),
        ("e\u{301}\0", 25),
    ] {
        let value = c.user_message(text).unwrap();
        assert_eq!(
            (value.tokens, value.quality),
            (total, Quality::Exact),
            "{text:?}"
        );
        assert_eq!(c.text_tokens(text).unwrap(), total - 22);
    }
    let request = Request {
        system: None,
        messages: vec![Message::text(Role::User, example)],
        tools: vec![],
        response_format: None,
    };
    let profile = c.profile_request(&request, None).unwrap();
    assert_eq!((profile.total, profile.quality), (36, Quality::Exact));
    assert_eq!(
        (profile.breakdown.text, profile.breakdown.framing),
        (14, 22)
    );
    let trimmed = c
        .trim_request(
            &request,
            TrimOptions {
                max_tokens: 35,
                truncate_last: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(trimmed.truncated_last && trimmed.count.total <= 35);
    assert_eq!(trimmed.count, c.count_request(&trimmed.request).unwrap());
    let route = Counter::new("qwen4-max", opts()).unwrap();
    let hosted = route.user_message(example).unwrap();
    assert_eq!(hosted.quality, Quality::Estimate);
    assert!(hosted.method.contains("openrouter_alibaba_minimal"));
    let alias = Counter::new("qwen4-35b-a3b", opts()).unwrap();
    assert!(matches!(
        alias.user_message(example),
        Err(Error::Unsupported(_))
    ));
}

const QWEN35: &[(&str, &str, Quality)] = &[
    (
        "Qwen/Qwen3.5-0.8B",
        "<think>\n\n</think>\n\n",
        Quality::Exact,
    ),
    ("Qwen/Qwen3.5-2B", "<think>\n\n</think>\n\n", Quality::Exact),
    ("Qwen/Qwen3.5-4B", "<think>\n", Quality::Exact),
    ("Qwen/Qwen3.5-9B", "<think>\n", Quality::Exact),
    ("Qwen/Qwen3.5-27B", "<think>\n", Quality::Exact),
    ("qwen3.5-27b", "<think>\n", Quality::Estimate),
    ("Qwen/Qwen3.5-397B-A17B", "<think>\n", Quality::Exact),
    ("qwen3.5-397b-a17b", "<think>\n", Quality::Estimate),
];
const EMPTY_THOUGHT: &str = "<|channel>thought\n<channel|>";
const GEMMA4: &[(&str, &str, &str)] = &[
    ("google/gemma-4-E2B-it", "gemma-4-e2b-it", ""),
    ("google/gemma-4-E4B-it", "gemma-4-e4b-it", ""),
    ("google/gemma-4-12B-it", "gemma-4-12b-it", EMPTY_THOUGHT),
    (
        "google/gemma-4-26B-A4B-it",
        "gemma-4-26b-a4b-it",
        EMPTY_THOUGHT,
    ),
    ("google/gemma-4-31B-it", "gemma-4-31b-it", EMPTY_THOUGHT),
];

#[test]
#[ignore = "requires the pinned Gemma 4, LiquidAI LFM, and Qwen3.5 tokenizers"]
fn gemma4_lfm_and_qwen35_templates_match_pinned_jinja() {
    use tocolo::{ContentPart, Message, Request, Role};
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let opts = || Options {
        cache: Some(Path::new(&cache)),
        exact_text: false,
    };
    let samples = [
        "",
        "Hello world",
        "  leading and trailing \n\t",
        "日本語とEnglishと🚀",
        "fn main() {\n    println!(\"hi\");\n}",
    ];
    let trim = |c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c);

    // 1. Gemma 4 E2B/E4B (no empty thought block) and 12B/26B/31B (empty thought block).
    for &(checkpoint, alias, suffix) in GEMMA4 {
        for (id, expected_quality) in [(checkpoint, Quality::Exact), (alias, Quality::Estimate)] {
            let c = Counter::new(id, opts()).unwrap();
            assert!(c.model().single_user, "{id}");
            for s in samples {
                let trimmed = s.trim_matches(trim);
                let full = format!("<bos><|turn>user\n{trimmed}<turn|>\n<|turn>model\n{suffix}");
                let expected = c.text(&full).unwrap().tokens;
                let got = c.user_message(s).unwrap();
                assert_eq!(got.tokens, expected, "single_user {id} {s:?}");
                assert_eq!(got.quality, expected_quality, "quality {id}");
            }
        }
    }

    // Multi-turn Gemma 4 request matches exact Jinja rendering and does not hijack hosted Gemini 3.1.
    let g4_12b = Counter::new("google/gemma-4-12B-it", opts()).unwrap();
    let req = Request {
        system: Some(vec![ContentPart::Text {
            text: " Be concise. ".into(),
        }]),
        messages: vec![
            Message::text(Role::User, " Hi "),
            Message {
                role: Role::Assistant,
                name: None,
                content: vec![ContentPart::Text {
                    text: "Hello!".into(),
                }],
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning_content: Some("short greeting".into()),
            },
            Message::text(Role::User, "2+2?"),
        ],
        tools: Vec::new(),
        response_format: None,
    };
    let expected_multi = g4_12b
        .text(
            "<bos><|turn>system\nBe concise.<turn|>\n\
             <|turn>user\nHi<turn|>\n\
             <|turn>model\nHello!<turn|>\n\
             <|turn>user\n2+2?<turn|>\n\
             <|turn>model\n<|channel>thought\n<channel|>",
        )
        .unwrap()
        .tokens;
    let rc = g4_12b.count_request(&req).unwrap();
    assert_eq!(rc.total, expected_multi);
    assert_eq!(rc.quality, Quality::Exact);
    assert!(rc.method.starts_with("request:gemma4_chat/"));

    let gemini31 = Counter::new("gemini-3.1-pro-preview", opts()).unwrap();
    assert!(!gemini31.model().single_user);
    assert!(
        gemini31
            .count_request(&req)
            .unwrap()
            .method
            .starts_with("google_genai/")
    );

    // 2. LiquidAI LFM3-1.7B & LFM2.5-24B-A2B.
    for &id in LFM {
        let c = Counter::new(id, opts()).unwrap();
        assert!(c.model().single_user, "{id}");
        for s in samples {
            let full = format!(
                "<|startoftext|><|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think>"
            );
            let expected = c.text(&full).unwrap().tokens;
            let got = c.user_message(s).unwrap();
            assert_eq!(got.tokens, expected, "single_user {id} {s:?}");
            assert_eq!(got.quality, Quality::Exact);
        }
        let multi = c.count_request(&req).unwrap();
        // Replay the checkpoint defaults. Neither includes the previous trace.
        let expected_lfm = if id == "LiquidAI/LFM3-1.7B" { 39 } else { 37 };
        assert_eq!(multi.total, expected_lfm, "multi_turn {id}");
        assert_eq!(multi.quality, Quality::Exact);
        assert!(multi.method.starts_with("request:lfm_chat/"));
    }

    // 3. Qwen3.5 small (0.8B/2B: enable_thinking=false by default) and standard (4B/9B/27B/397B: true by default).
    for &(id, tail, expected_quality) in QWEN35 {
        let c = Counter::new(id, opts()).unwrap();
        assert!(c.model().single_user, "{id}");
        for s in samples {
            let trimmed = s.trim_matches(trim);
            let full =
                format!("<|im_start|>user\n{trimmed}<|im_end|>\n<|im_start|>assistant\n{tail}");
            let expected = c.text(&full).unwrap().tokens;
            let got = c.user_message(s).unwrap();
            assert_eq!(got.tokens, expected, "single_user {id} {s:?}");
            assert_eq!(got.quality, expected_quality, "quality {id}");
        }
    }
}

#[test]
#[ignore = "requires both pinned Gemma 4 text-template families"]
fn gemma4_keeps_only_current_reasoning_and_joins_assistant_turns() {
    use tocolo::{ContentPart, Message, Request, Role};
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    // Default templates 0a2c8073 and ae53464b, add_generation_prompt=true.
    // Tokenizers 0.23.2 without automatic specials. All histories below render
    // the same visible assistant turn, with no historical thought channel.
    for (id, expected, latest) in [
        ("google/gemma-4-E4B-it", 22, 23),
        ("google/gemma-4-31B-it", 26, 27),
    ] {
        let c = Counter::new(
            id,
            Options {
                cache: Some(Path::new(&cache)),
                exact_text: true,
            },
        )
        .unwrap();
        let mut old = Message::text(Role::Assistant, "  Yes ");
        old.reasoning_content = Some("Old trace".into());
        let mut parts = Message::text(Role::Assistant, " Y<|channel>hidden ");
        parts.content.push(ContentPart::Text {
            text: "  es ".into(),
        });
        for turns in [
            vec![old],
            vec![parts],
            vec![Message::text(
                Role::Assistant,
                "  <|channel>thought\nOld trace\n<channel|>Yes  ",
            )],
            vec![Message::text(
                Role::Assistant,
                "Y<channel|>e<|channel>hidden<channel|>s<|channel>unfinished",
            )],
            vec![
                Message::text(Role::Assistant, " Ye "),
                Message::text(Role::Assistant, " s "),
            ],
        ] {
            let mut messages = vec![Message::text(Role::User, "Hi")];
            messages.extend(turns);
            messages.push(Message::text(Role::User, "Next"));
            let req = Request {
                messages,
                ..Default::default()
            };
            let count = c.count_request(&req).unwrap();
            assert_eq!((count.total, count.quality), (expected, Quality::Exact));
            let profile = c.profile_request(&req, None).unwrap();
            assert_eq!(profile.total, expected);
            if req.messages.len() == 3 {
                assert_eq!(profile.sections[1].tokens, c.text_tokens("Yes").unwrap());
            }
        }
        let mut current = Message::text(Role::Assistant, "Yes");
        current.reasoning_content = Some("New trace".into());
        let req = Request {
            messages: vec![Message::text(Role::User, "Hi"), current],
            ..Default::default()
        };
        assert_eq!(c.count_request(&req).unwrap().total, latest);
    }
}

#[test]
#[ignore = "requires the pinned Gemma 4 tokenizer"]
fn gemma4_system_lists_retain_their_separators() {
    use serde_json::json;

    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let c = Counter::new(
        "google/gemma-4-31B-it",
        Options {
            cache: Some(Path::new(&cache)),
            exact_text: true,
        },
    )
    .unwrap();
    // The template adds a trailing space after every system array item.
    // Instructions and scalar system strings have no trailing separator.
    for (text, expected) in [
        (None, 20),
        (Some(vec![]), 19),
        (Some(vec!["Hi"]), 21),
        (Some(vec![" a ", " b "]), 22),
    ] {
        let content = |kind: &str| match &text {
            None => json!("Hi"),
            Some(parts) => Value::Array(
                parts
                    .iter()
                    .map(|t| json!({"type":kind,"text":t}))
                    .collect(),
            ),
        };
        let messages = |kind: &str| {
            json!([
                {"role":"system","content":content(kind)},
                {"role":"user","content":"Hello"}
            ])
        };
        let chat = serde_json::from_value(json!({"messages":messages("text")})).unwrap();
        let responses = serde_json::from_value(json!({"input":messages("input_text")})).unwrap();
        assert_eq!(c.chat_detailed(&chat).unwrap().total, expected);
        assert_eq!(c.openai_responses(&responses).unwrap().total, expected);
    }
    let instructions = serde_json::from_value(json!({
        "instructions":"Hi",
        "input":[{"role":"user","content":[{"type":"input_text","text":"Hello"}]}]
    }))
    .unwrap();
    assert_eq!(c.openai_responses(&instructions).unwrap().total, 20);
}

#[test]
#[ignore = "requires both pinned Gemma 4 text-template families"]
fn gemma4_chat_reasoning_alias_and_late_system_parts() {
    use serde_json::json;
    use tocolo::ChatRequest;

    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    // Both pinned Jinja templates with add_generation_prompt=true, then
    // Hugging Face tokenizers 0.22.2 without automatic specials.
    for (id, thought, late) in [
        ("google/gemma-4-E4B-it", 31, 17),
        ("google/gemma-4-31B-it", 35, 21),
    ] {
        let c = Counter::new(
            id,
            Options {
                cache: Some(Path::new(&cache)),
                exact_text: true,
            },
        )
        .unwrap();
        let trace = "Think in steps, then answer in one word.";
        let parts = json!([{"type":"text","text":"Hi"},{"type":"text","text":"THERE"}]);
        for (turn, expected) in [
            (
                json!({"role":"assistant","content":"Yes","reasoning":trace}),
                thought,
            ),
            (
                json!({"role":"assistant","content":"Yes","reasoning_content":trace}),
                thought,
            ),
            (
                json!({"role":"system","content":"Yes","reasoning_content":trace}),
                thought,
            ),
            (json!({"role":"system","content":parts}), late),
            (json!({"role":"developer","content":parts}), late),
        ] {
            let chat: ChatRequest = serde_json::from_value(json!({
                "messages":[{"role":"user","content":"Hi"},turn]
            }))
            .unwrap();
            let count = c.chat_detailed(&chat).unwrap();
            assert_eq!(
                (count.total, count.quality),
                (expected, Quality::Exact),
                "{id} {turn}"
            );
            let profile = c
                .profile_request(&chat.to_canonical().unwrap(), None)
                .unwrap();
            assert_eq!(profile.total, expected);
            let text_tokens = if expected == late {
                c.text_tokens("HiTHERE").unwrap()
            } else {
                c.text_tokens("Yes").unwrap() + c.text_tokens(trace).unwrap()
            };
            assert_eq!(profile.sections[1].tokens, text_tokens, "{id} {turn}");
        }
    }
}

#[test]
#[ignore = "requires the pinned LiquidAI tokenizers"]
fn lfm_chat_renders_default_history_and_keeps_current_reasoning() {
    use serde_json::json;
    use tocolo::{ChatRequest, ContentPart, TrimOptions};

    // Upstream Jinja f45005c5 / ea663864, add_generation_prompt=true.
    // Transformers 5.23.0, Tokenizers 0.23.3, add_special_tokens=false.
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    for (id, history, last) in [
        ("LiquidAI/LFM3-1.7B", 25, 19),
        ("LiquidAI/LFM2.5-24B-A2B", 23, 17),
    ] {
        let c = Counter::new(
            id,
            Options {
                cache: Some(Path::new(&cache)),
                exact_text: true,
            },
        )
        .unwrap();
        let user = json!({"role":"user","content":"Hi"});
        let next = json!({"role":"user","content":"Next"});
        let reply = json!({"role":"assistant","content":"Okay"});
        let trace = json!({"role":"assistant","content":"Okay","reasoning_content":"New trace"});
        let inline = json!({"role":"assistant","content":"<think>hidden</think>\u{1c} Okay \n"});
        let parts = json!({"role":"assistant","content":[
            {"type":"text","text":"one</think>two</thi"},
            {"type":"text","text":"nk>\u{1f} Okay \n"}
        ]});
        let empty = json!({"role":"system","content":""});
        for (messages, expected) in [
            (json!([user, reply, next]), history),
            (json!([user, trace, next]), history),
            (json!([user, inline, next]), history),
            (json!([empty, user, parts, next]), history),
            (json!([empty, user]), 11),
            (json!([trace]), 15),
            (json!([reply, next]), last),
            (json!([user, reply]), last),
            (json!([user, trace]), 21),
            (json!([user, reply, next, trace]), history + 10),
        ] {
            let chat: ChatRequest = serde_json::from_value(json!({"messages":messages})).unwrap();
            let count = c.chat_detailed(&chat).unwrap();
            assert_eq!(
                (count.total, count.quality),
                (expected, Quality::Exact),
                "{id}: {messages}"
            );
            #[cfg(feature = "cli")]
            assert_eq!(c.profile_chat(&chat, None).unwrap().total, expected);
            let mut canonical = chat.to_canonical().unwrap();
            assert_eq!(count, c.count_request(&canonical).unwrap());
            let profile = c.profile_request(&canonical, None).unwrap();
            assert_eq!(profile.total, expected);
            assert_eq!(
                profile.sections.iter().map(|s| s.tokens).sum::<u64>(),
                expected
            );
            if expected == history {
                let index = messages.as_array().unwrap().len() - 2;
                assert_eq!(
                    profile.sections[index].tokens,
                    c.text_tokens("Okay").unwrap()
                );
                let trimmed = c
                    .trim_request(
                        &canonical,
                        TrimOptions {
                            max_tokens: last,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                assert_eq!(trimmed.count.total, last);
                assert_eq!(trimmed.count, c.count_request(&trimmed.request).unwrap());
            }
            if messages[0]["role"] != "system" {
                canonical.system = Some(vec![ContentPart::Text {
                    text: String::new(),
                }]);
                assert_eq!(count, c.count_request(&canonical).unwrap());
            }
        }
        let responses =
            serde_json::from_value(json!({"instructions":"","input":[user, reply, next]})).unwrap();
        let count = c.openai_responses(&responses).unwrap();
        assert_eq!((count.total, count.quality), (history, Quality::Exact));
        let custom = serde_json::from_value(
            json!({"messages":[user, trace, next],"preserve_thinking":true}),
        )
        .unwrap();
        assert_eq!(c.chat_detailed(&custom).unwrap().quality, Quality::Estimate);

        // Unwrapping one text part loses the original scalar/list distinction
        // for LFM3's check of a current inline reasoning block.
        let chat: ChatRequest = serde_json::from_value(json!({"messages":[user, inline]})).unwrap();
        let count = c.chat_detailed(&chat).unwrap();
        assert_eq!(count.total, 22);
        if id == "LiquidAI/LFM3-1.7B" {
            assert_eq!(count.quality, Quality::Estimate);
            assert!(
                count
                    .warnings
                    .iter()
                    .any(|warning| warning == "chat_template_content_shape_unverified")
            );
        } else {
            assert_eq!(count.quality, Quality::Exact);
        }
    }
}

#[test]
#[ignore = "requires the pinned Ergo tokenizer"]
fn ergo_late_system_omits_default_preamble_and_leading_newline() {
    use serde_json::json;
    use tocolo::ChatRequest;

    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let c = Counter::new(
        "Amazon-FMR/Ergo",
        Options {
            cache: Some(Path::new(&cache)),
            exact_text: true,
        },
    )
    .unwrap();
    for role in ["system", "developer"] {
        let chat: ChatRequest = serde_json::from_value(json!({"messages":[
            {"role":"user","content":"Hi"},
            {"role":role,"content":"Be concise."},
            {"role":"user","content":"Next"}
        ]}))
        .unwrap();
        let count = c.chat_detailed(&chat).unwrap();
        assert_eq!((count.total, count.quality), (20, Quality::Exact));
        assert_eq!(
            count,
            c.count_request(&chat.to_canonical().unwrap()).unwrap()
        );
    }
}
