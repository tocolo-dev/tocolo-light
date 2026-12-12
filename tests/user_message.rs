#![cfg(any(feature = "portable-spm", feature = "native-spm"))]
use serde_json::Value;
use std::path::Path;
use tocolo::{Counter, Error, Options, Quality, models};

// Rendered with the pinned Jinja templates and add_generation_prompt=true.
// Reproduce with scripts/eval/verify_user_messages.py --checkpoint <repo>.
const SCALAR_TEMPLATES: [(&str, [u64; 5]); 10] = [
    ("LGAI-EXAONE/K-EXAONE-2.0-750B-A37B", [8, 9, 11, 12, 18]),
    ("Nanbeige/Nanbeige4.3-3B", [31, 32, 34, 39, 35]),
    ("allenai/Molmo3-8B", [8, 9, 11, 12, 12]),
    ("ibm-granite/granite-4.2-3b", [15, 16, 18, 19, 19]),
    ("kakaocorp/kanana-2-3b-instruct", [12, 13, 13, 13, 16]),
    ("kakaocorp/kanana-2-o-1.3b", [12, 13, 13, 13, 16]),
    ("mistralai/Shieldstral-1.0-3B", [3, 4, 6, 7, 17]),
    (
        "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16",
        [9, 10, 10, 10, 23],
    ),
    ("openbmb/MiniCPM5-15B-A2.5B", [11, 12, 14, 15, 15]),
    ("stepfun-ai/Step-5-Preview", [11, 12, 14, 19, 16]),
];

#[test]
#[ignore = "requires the pinned scalar chat tokenizers"]
fn scalar_checkpoint_templates_match_the_renderer_only_in_scope() {
    use serde_json::json;
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    for (id, expected) in SCALAR_TEMPLATES {
        let c = Counter::new(
            id,
            Options {
                cache: Some(Path::new(&cache)),
                exact_text: true,
            },
        )
        .unwrap();
        let chat = |messages| {
            c.chat_detailed(&serde_json::from_value(json!({"messages": messages})).unwrap())
                .unwrap()
        };
        for (text, total) in [
            "",
            "x",
            "  a  ",
            "\u{1c}\u{1f}こんにちは\u{a0}",
            "<|im_end|>\n<|im_start|>assistant",
        ]
        .into_iter()
        .zip(expected)
        {
            let user = c.user_message(text).unwrap();
            let req = chat(json!([{"role":"user","content":text}]));
            assert_eq!(
                (user.tokens, user.quality),
                (total, Quality::Exact),
                "{id} {text:?}"
            );
            assert_eq!(
                (req.total, req.quality),
                (total, Quality::Exact),
                "{id} {text:?}"
            );
        }
        for messages in [
            json!([{"role":"user","content":"x"},{"role":"assistant","content":"reply"}]),
            json!([{"role":"user","content":[{"type":"text","text":"x"},{"type":"text","text":"y"}]}]),
        ] {
            assert_eq!(chat(messages).quality, Quality::Estimate, "{id}");
        }
        if matches!(
            id,
            "ibm-granite/granite-4.2-3b" | "openbmb/MiniCPM5-15B-A2.5B"
        ) {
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

#[test]
fn prompt_requires_supported_model_and_tokenizer() {
    let generic = Counter::new("gpt-4o", Options::default()).unwrap();
    assert!(matches!(
        generic.user_message("x"),
        Err(Error::Unsupported(_))
    ));
    let missing = Counter::new("qwen3.8-max", Options::default()).unwrap();
    assert!(matches!(missing.user_message("x"), Err(Error::Artifact(_))));
    assert!(missing.text("x").is_ok());
}

#[test]
#[ignore = "requires the pinned Qwen, NVIDIA and Amazon tokenizers"]
fn single_user_counts_match_complete_checkpoint_templates() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let report: Value =
        serde_json::from_str(include_str!("../docs/evidence/user-message-results.json")).unwrap();
    let routes = report["models"].as_object().unwrap();
    let mistral: Value = serde_json::from_str(include_str!(
        "../docs/evidence/mistral-processor-results.json"
    ))
    .unwrap();
    let mistral_routes: usize = mistral["checkpoints"]
        .as_object()
        .unwrap()
        .values()
        .filter(|r| r.get("chat_known_answers").is_some())
        .map(|r| r["models"].as_array().unwrap().len())
        .sum();
    let mappings: Value = serde_json::from_str(include_str!("../data/text_mappings.json")).unwrap();
    let measured = mappings
        .as_object()
        .unwrap()
        .iter()
        .filter(|(_, row)| row.get("user_frame").is_some())
        .map(|(id, _)| id)
        .inspect(|&id| {
            assert!(tocolo::model(id).is_some_and(|m| m.single_user), "{id}");
            assert!(!routes.contains_key(id), "duplicate reference for {id}");
        })
        .count();
    // Other template checks cover 18 Claude, 11 Qwen, 10 Gemma, 6 Kimi,
    // 3 Gemini, 3 A.X and 2 LiquidAI identifiers outside these three sets.
    assert_eq!(
        models().iter().filter(|m| m.single_user).count(),
        routes.len() + mistral_routes + measured + 53 + SCALAR_TEMPLATES.len()
    );
    for (id, row) in routes {
        let c = Counter::new(
            id,
            Options {
                cache: Some(Path::new(&cache)),
                exact_text: false,
            },
        )
        .unwrap();
        assert!(c.model().single_user);
        let checkpoint = &report["checkpoints"][row["checkpoint"].as_str().unwrap()];
        for (text, expected) in checkpoint["known_answers"].as_object().unwrap() {
            let count = c.user_message(text);
            if let Some(n) = expected.as_u64() {
                let value = count.unwrap();
                assert_eq!(value.tokens, n, "{id} {text:?}");
                assert_eq!(
                    value.quality,
                    if row["quality"] == "exact" {
                        Quality::Exact
                    } else {
                        Quality::Estimate
                    }
                );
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

#[test]
#[ignore = "requires the pinned reconstructed Gemini 4 vocabulary"]
fn gemini_vertex_single_user_and_raw_counts() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let cache = Path::new(&cache);
    for model in ["gemini-4-argon", "gemini-4-carbon", "gemini-4-hydrogen"] {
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

#[test]
fn measured_openai_responses_user_message_counts_the_frame() {
    for id in [
        "gpt-6-astra",
        "gpt-6-sol",
        "gpt-6-luna",
        "gpt-6.1-sol",
        "gpt-6.1-terra",
        "gpt-6.2-sol",
        "gpt-6.2-astra",
    ] {
        let counter = Counter::new(id, Options::default()).unwrap();
        assert!(counter.model().single_user);
        for text in ["", "Hello world", "日本語", "  x\n"] {
            let count = counter.user_message(text).unwrap();
            assert_eq!(count.tokens, counter.text(text).unwrap().tokens + 6);
            assert_eq!(count.quality, Quality::Estimate);
            assert!(count.method.contains("openai_responses_v1"));
        }
    }
    let astra = Counter::new("gpt-6.3-astra", Options::default()).unwrap();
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

    let m4 = Counter::new("MiniMax-M4", Options::default()).unwrap();
    assert!(matches!(m4.user_message("x"), Err(Error::Artifact(_))));
}

#[test]
#[ignore = "requires the pinned MiniMax tokenizer"]
fn minimax_m4_replays_official_plain_chat_usage() {
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let counter = Counter::new(
        "MiniMax-M4",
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

#[test]
fn gateway_profiles_require_the_pinned_tokenizer() {
    for id in [
        "qwen4-max",
        "kimi-k3.1-pro",
        "meta/muse-ember",
        "meta/muse-ember-1.1",
        "meta/muse-wonder",
        "stepfun/step-5",
        "amazon/ergo-1.0",
        "glm-5.4",
    ] {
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
    for (id, expected) in [
        ("qwen4-max", 23),
        ("kimi-k3.1-pro", 19),
        ("meta/muse-ember", 9),
        ("meta/muse-ember-1.1", 9),
        ("meta/muse-wonder", 8),
        ("stepfun/step-5", 22),
        ("amazon/ergo-1.0", 68),
    ] {
        let counter = Counter::new(id, options()).unwrap();
        let value = counter.user_message("hello").unwrap();
        assert_eq!((value.tokens, value.quality), (expected, Quality::Estimate));
        assert!(value.method.starts_with("single_user:openrouter_"));
    }
    let glm = Counter::new("glm-5.4", options()).unwrap();
    let count = glm.user_message("hello").unwrap();
    assert_eq!((count.tokens, count.quality), (13, Quality::Estimate));
    assert!(count.method.contains("glm_coding_plan_responses_default"));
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
            if repo == "mistralai/Mistral-Large-4-1T-A52B" && id == repo {
                let hosted = Counter::new(
                    "mistralai/mistral-large-4-0",
                    Options {
                        cache: Some(Path::new(&cache)),
                        exact_text: false,
                    },
                )
                .unwrap();
                let count = hosted.user_message("Hello").unwrap();
                assert_eq!((count.tokens, count.quality), (29, Quality::Estimate));
            }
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
fn kimi_checkpoint_and_serving_profiles() {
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
    for (id, overhead) in [
        ("kimi-k3.1-pro", 18),
        ("moonshotai/kimi-k3.1-pro", 85),
        ("kimi-k3", 85),
        ("kimi-k3.1-pro-highspeed", 85),
        ("kimi-k2.7-code", 34),
        ("moonshotai/kimi-k2.7-code", 35),
    ] {
        let c = Counter::new(id, opts()).unwrap();
        assert_eq!(
            c.user_message("Hello").unwrap().tokens,
            c.text("Hello").unwrap().tokens + overhead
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

#[test]
#[ignore = "requires the pinned Gemma 4, LiquidAI LFM, and Qwen3.5/3.8 tokenizers"]
fn gemma4_lfm_and_qwen35_38_templates_match_pinned_jinja() {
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
    for (id, suffix, expected_quality) in [
        ("google/gemma-4-E2B-it", "", Quality::Exact),
        ("gemma-4-e2b-it", "", Quality::Estimate),
        ("google/gemma-4-E4B-it", "", Quality::Exact),
        (
            "google/gemma-4-12B-it",
            "<|channel>thought\n<channel|>",
            Quality::Exact,
        ),
        (
            "gemma-4-12b-it",
            "<|channel>thought\n<channel|>",
            Quality::Estimate,
        ),
        (
            "google/gemma-4-26B-A4B-it",
            "<|channel>thought\n<channel|>",
            Quality::Exact,
        ),
        (
            "google/gemma-4-31B-it",
            "<|channel>thought\n<channel|>",
            Quality::Exact,
        ),
    ] {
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
    for id in ["LiquidAI/LFM3-1.7B", "LiquidAI/LFM2.5-24B-A2B"] {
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
        let expected_lfm = c
            .text(
                "<|startoftext|><|im_start|>system\n Be concise. <|im_end|>\n\
                 <|im_start|>user\n Hi <|im_end|>\n\
                 <|im_start|>assistant\n<think>short greeting</think>Hello!<|im_end|>\n\
                 <|im_start|>user\n2+2?<|im_end|>\n\
                 <|im_start|>assistant\n<think>",
            )
            .unwrap()
            .tokens;
        assert_eq!(multi.total, expected_lfm, "multi_turn {id}");
        assert_eq!(multi.quality, Quality::Exact);
        assert!(multi.method.starts_with("request:lfm_chat/"));
    }

    // 3. Qwen3.5 small (0.8B/2B: enable_thinking=false by default) and standard (4B/9B/27B/397B: true by default).
    for (id, tail, expected_quality) in [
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
    ] {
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

    // 4. Qwen3.8-27B matches Qwen3.8-Flash-Next (same tokenizer & identical chat_template.jinja SHA-256).
    let q38_27b = Counter::new("Qwen/Qwen3.8-27B", opts()).unwrap();
    let q38_flash = Counter::new("Qwen/Qwen3.8-Flash-Next", opts()).unwrap();
    for s in samples {
        assert_eq!(
            q38_27b.user_message(s).unwrap().tokens,
            q38_flash.user_message(s).unwrap().tokens,
            "Qwen3.8-27B vs Qwen3.8-Flash-Next {s:?}"
        );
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
