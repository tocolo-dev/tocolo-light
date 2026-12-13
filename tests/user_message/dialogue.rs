use serde_json::Value;
use std::path::Path;
use tocolo::{ChatRequest, Counter, Options, Quality, TrimOptions, TrimStrategy};

// Reference counts rendered independently of the additive estimator.
#[derive(serde::Deserialize)]
struct HistoryChat {
    messages: [Value; 6],
    counts: std::collections::BTreeMap<String, [Option<u64>; 6]>,
}

fn history_chat() -> HistoryChat {
    serde_json::from_str(include_str!("../fixtures/history_chat.json")).unwrap()
}

#[test]
fn history_frames_are_bound_to_the_catalog_and_template_pins() {
    use sha2::{Digest, Sha256};
    let profiles: Value =
        serde_json::from_str(include_str!("../../data/chat_frames.json")).unwrap();
    let pins: Value = serde_json::from_str(include_str!("../../data/artifacts.json")).unwrap();
    let cases = history_chat();
    let frames = profiles["frames"].as_object().unwrap();
    assert_eq!(frames.len(), cases.counts.len());
    assert!(!cases.counts.is_empty());
    let mut digest = Sha256::new();
    for (id, counts) in cases.counts {
        assert!(frames.contains_key(&id));
        let f = &frames[&id];
        assert!(counts[0].is_some() && counts[1].is_some());
        for (i, key) in [
            (2, "developer"),
            (3, "prior_reasoning"),
            (4, "late_system"),
            (5, "developer"),
        ] {
            assert_eq!(counts[i].is_some(), f[key].is_object(), "{id} {key}");
        }
        let model = tocolo::model(&id).unwrap();
        assert!(model.single_user && model.artifact.as_ref() == Some(&id));
        let pin = &pins[&id];
        let t = &pin["user_template"];
        for field in [
            id.as_str(),
            pin["sha256"].as_str().unwrap(),
            t["sha256"].as_str().unwrap(),
            t["style"].as_str().unwrap(),
            if t["trim"] == true {
                "trim"
            } else {
                "preserve"
            },
            t["tokenizer_config_sha256"].as_str().unwrap_or_default(),
            pin["pattern"].as_str().unwrap_or_default(),
        ] {
            digest.update(field.as_bytes());
            digest.update([0]);
        }
    }
    use std::fmt::Write as _;
    let mut hex = String::with_capacity(64);
    for byte in digest.finalize() {
        write!(hex, "{byte:02x}").unwrap();
    }
    assert_eq!(profiles["sources_sha256"], hex);
}

#[test]
#[ignore = "requires the pinned history tokenizers"]
fn estimated_histories_track_rendered_checkpoints_and_recount_after_trimming() {
    let cases = history_chat();
    let profiles: Value =
        serde_json::from_str(include_str!("../../data/chat_frames.json")).unwrap();
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let selected = std::env::var("TOCOLO_TEST_SCALAR_MODELS").ok();
    let mut measured = 0;
    for (id, expected) in cases.counts {
        if selected
            .as_ref()
            .is_some_and(|s| !s.split(',').any(|x| x == id))
        {
            continue;
        }
        let c = Counter::new(
            &id,
            Options {
                cache: Some(Path::new(&cache)),
                exact_text: true,
            },
        )
        .unwrap();
        for (i, (messages, rendered)) in cases.messages.iter().zip(expected).enumerate() {
            let chat: ChatRequest =
                serde_json::from_value(serde_json::json!({"messages":messages})).unwrap();
            let request = chat.to_canonical().unwrap();
            let got = c.chat_detailed(&chat).unwrap();
            assert_eq!(got.quality, Quality::Estimate, "{id}");
            assert_eq!(got, c.count_request(&request).unwrap(), "{id}");
            let Some(rendered) = rendered else {
                assert!(
                    !got.warnings
                        .iter()
                        .any(|s| s == "checkpoint_chat_framing_estimated"),
                    "{id} {i}"
                );
                continue;
            };
            let f = &profiles["frames"][&id];
            let mut warnings = vec!["checkpoint_chat_framing_estimated"];
            if (i == 1 || i == 5) && f["system"].is_null()
                || i == 4 && f["late_system"]["text"] == false
            {
                warnings.push("checkpoint_system_ignored");
            }
            if (i == 2 || i == 5) && f["developer"]["text"] == false {
                warnings.push("checkpoint_developer_ignored");
            }
            if i == 3 && f["prior_reasoning"]["text"] == false {
                warnings.push("checkpoint_prior_reasoning_ignored");
            }
            assert_eq!(got.warnings, warnings, "{id}");
            assert_eq!(got.total, rendered, "{id} {i}");
            if i == 1 {
                let mut top_level = request.clone();
                top_level.system = Some(top_level.messages.remove(0).content);
                assert_eq!(c.count_request(&top_level).unwrap(), got, "{id}");
                let profile = c.profile_request(&top_level, None).unwrap();
                assert_eq!(profile.total, rendered, "{id}");
                assert_eq!(profile.sections[0].kind, "system");
                assert_eq!(
                    profile.sections[0].tokens == 0,
                    f["system"].is_null(),
                    "{id}"
                );
            }
            measured += 1;
            let profile = c.profile_request(&request, None).unwrap();
            assert_eq!(profile.total, got.total, "{id}");
            assert_eq!(profile.breakdown, got.breakdown, "{id}");
            assert_eq!(
                profile.sections.iter().map(|s| s.tokens).sum::<u64>(),
                got.total,
                "{id}"
            );
            for strategy in [TrimStrategy::DropOldest, TrimStrategy::KeepFirstAndLast] {
                let options = TrimOptions {
                    strategy,
                    max_tokens: got.total - 1,
                    ..Default::default()
                };
                let trim = c.trim_request(&request, options).unwrap();
                assert_eq!(trim.dropped_messages, 1, "{id}");
                assert_eq!(trim.count, c.count_request(&trim.request).unwrap(), "{id}");
            }
        }
    }
    assert!(measured > 0);
}

#[test]
#[ignore = "requires Qwen3.8 27B and Phi-4 Mini tokenizers"]
fn trimming_respects_template_transitions() {
    use tocolo::Role::{Assistant, System, User};
    use tocolo::{Message, Request};

    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let mut named = Message::text(User, "How about e\u{301}?");
    named.name = Some("Mia".into());
    let mut answer = Message::text(Assistant, "Korea–Japan 관계에 대해");
    answer.reasoning_content = Some("Read the previous question.".into());
    let mut split = Message::text(User, "다음 중 선택하세요.");
    split.content.push(tocolo::ContentPart::Text {
        text: " A, B? #200".into(),
    });
    let scenarios = [
        // Moving an instruction to the front can increase the total.
        (
            "Qwen/Qwen3.8-27B",
            vec![
                Message::text(User, ""),
                Message::text(Assistant, ""),
                Message::text(System, "Use contextual examples."),
                Message::text(User, ""),
                Message::text(Assistant, ""),
                Message::text(User, ""),
            ],
        ),
        // Removing a named message switches away from the generic path.
        (
            "microsoft/Phi-4-mini-instruct",
            vec![
                named,
                answer,
                split,
                Message::text(Assistant, "두 번째 것을 고릅니다."),
                Message::text(User, "왜?"),
            ],
        ),
    ];
    for (id, messages) in scenarios {
        let counter = Counter::new(
            id,
            Options {
                cache: Some(Path::new(&cache)),
                exact_text: true,
            },
        )
        .unwrap();
        let req = Request {
            messages,
            ..Default::default()
        };
        let mut remaining = req.clone();
        let mut candidates = Vec::new();
        loop {
            let count = counter.count_request(&remaining).unwrap();
            candidates.push((remaining.clone(), count));
            let Some(i) = remaining.messages.iter().position(|m| m.role != System) else {
                break;
            };
            if i + 1 == remaining.messages.len() {
                break;
            }
            remaining.messages.remove(i);
        }
        if id.starts_with("Qwen/") {
            assert!(candidates[1].1.total < candidates[2].1.total);
        }
        for (_, c) in &candidates {
            let budget = c.total;
            let (want, count) = candidates.iter().find(|(_, x)| x.total <= budget).unwrap();
            let got = counter
                .trim_request(
                    &req,
                    TrimOptions {
                        max_tokens: budget,
                        ..Default::default()
                    },
                )
                .unwrap();
            assert_eq!(&got.request, want, "{id} {budget}");
            assert_eq!(&got.count, count, "{id} {budget}");
        }
    }
}

#[test]
#[ignore = "requires the Midm Base and hosted Qwen 3.8 Max tokenizers"]
fn history_estimates_are_scoped_to_the_checkpoint_and_input_shape() {
    use serde_json::json;
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let open = |id, exact_text| {
        Counter::new(
            id,
            Options {
                cache: Some(Path::new(&cache)),
                exact_text,
            },
        )
        .unwrap()
    };
    let local = open("K-intelligence/Midm-2.0-Base-Instruct", true);
    let ordinary =
        serde_json::from_value::<ChatRequest>(json!({"messages": history_chat().messages[0]}))
            .unwrap();
    let split: ChatRequest = serde_json::from_value(json!({"messages":[
        {"role":"user","content":[{"type":"text","text":"도서"},{"type":"text","text":"관"}]}
    ]}))
    .unwrap();
    let joined = local.chat_detailed(&split).unwrap();
    assert_eq!(joined.quality, Quality::Estimate);
    assert_eq!(
        joined.warnings,
        [
            "checkpoint_chat_framing_estimated",
            "chat_template_content_shape_unverified"
        ]
    );
    assert!(joined.breakdown.framing >= 500);

    let mut with_tools = ordinary.to_canonical().unwrap();
    with_tools.tools.push(tocolo::ToolDefinition {
        name: "search".into(),
        ..Default::default()
    });
    let tools = local.count_request(&with_tools).unwrap();
    assert!(tools.breakdown.tools > 0);
    assert_eq!(tools.warnings, ["generic_chat_framing"]);
    let hosted = open("qwen3.8-max", false).chat_detailed(&ordinary).unwrap();
    assert_eq!(hosted.quality, Quality::Estimate);
    assert!(!hosted.method.starts_with("request:checkpoint_chat/"));
}

#[test]
#[ignore = "requires the Midm Base tokenizer"]
fn chat_frames_trimming_to_single_non_user_preserves_checkpoint_framing() {
    use tocolo::{Message, Request, Role};
    let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
    let counter = Counter::new(
        "K-intelligence/Midm-2.0-Base-Instruct",
        Options {
            cache: Some(Path::new(&cache)),
            exact_text: true,
        },
    )
    .unwrap();
    let single_asst = Request {
        messages: vec![Message::text(Role::Assistant, "ok")],
        ..Default::default()
    };
    let single_count = counter.count_request(&single_asst).unwrap();
    assert!(
        single_count.method.starts_with("request:checkpoint_chat/"),
        "expected checkpoint_chat framing on single non-User message, got {}",
        single_count.method
    );
    let two_turn = Request {
        messages: vec![
            Message::text(Role::User, "Please summarize this paragraph. ".repeat(20)),
            Message::text(Role::Assistant, "ok"),
        ],
        ..Default::default()
    };
    let two_count = counter.count_request(&two_turn).unwrap();
    assert!(two_count.method.starts_with("request:checkpoint_chat/"));
    assert!(
        single_count.total <= two_count.total,
        "single non-User count {} should not exceed two-turn count {}",
        single_count.total,
        two_count.total
    );
    let trimmed = counter
        .trim_request(
            &two_turn,
            TrimOptions {
                max_tokens: single_count.total,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(trimmed.dropped_messages, 1);
    assert_eq!(trimmed.request, single_asst);
    assert_eq!(trimmed.count.method, single_count.method);
}
