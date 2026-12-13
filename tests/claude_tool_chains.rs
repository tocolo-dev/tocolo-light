//! Regression tests for measured Claude history shapes. See docs/studies/claude-tool-history.md.
use serde_json::{Value, json};
use tocolo::{AnthropicMessages, Counter, Options, Quality, RequestCount, TrimOptions};

fn count(c: &Counter, body: &Value) -> RequestCount {
    let req: AnthropicMessages = serde_json::from_value(body.clone()).unwrap();
    let result = c.anthropic_messages_detailed(&req).unwrap();
    assert_eq!(result.quality, Quality::Estimate);
    assert_eq!(result.total, result.breakdown.checked_total().unwrap());
    assert_eq!(c.anthropic_messages(&req).unwrap().tokens, result.total);
    #[cfg(feature = "cli")]
    {
        let profile = c.profile_anthropic(&req, None).unwrap();
        assert_eq!(profile.total, result.total);
        assert_eq!(profile.breakdown, result.breakdown);
        assert_eq!(
            profile.sections.iter().map(|s| s.tokens).sum::<u64>(),
            result.total
        );
        assert_eq!(
            profile
                .sections
                .iter()
                .map(|s| s.breakdown.text)
                .sum::<u64>(),
            result.breakdown.text
        );
        assert_eq!(
            profile
                .sections
                .iter()
                .map(|s| s.breakdown.tools)
                .sum::<u64>(),
            result.breakdown.tools
        );
        assert_eq!(
            profile
                .sections
                .iter()
                .map(|s| s.breakdown.response_format)
                .sum::<u64>(),
            result.breakdown.response_format
        );
        for section in &profile.sections {
            assert_eq!(section.breakdown.checked_total().unwrap(), section.tokens);
        }
    }
    result
}

fn chain(input: Value) -> Value {
    json!({
        "tools":[{"name":"lookup","description":"Look up a record.","input_schema":{"type":"object"}}],
        "messages":[
            {"role":"user","content":"Please look it up."},
            {"role":"assistant","content":[{"type":"tool_use","name":"lookup","id":"call1","input":input}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"call1","content":"Done."}]}
        ]
    })
}

fn prefix(body: &Value) -> Value {
    let mut first = body.clone();
    first["messages"].as_array_mut().unwrap().truncate(1);
    first
}

#[test]
fn completed_tool_increments_use_raw_strings_and_one_result_wrapper() {
    for (model, frame, key_cost) in [
        ("claude-haiku-4-5", 45, 15),
        ("claude-opus-4-5", 45, 15),
        ("claude-opus-4-7", 52, 19),
        ("claude-opus-4-8", 28, 19),
        ("claude-haiku-5-5", 28, 19),
        ("claude-opus-5", 28, 19),
        ("claude-sonnet-4-5-20250929", 45, 15),
        ("claude-sonnet-4-6", 45, 15),
        ("claude-opus-4-6", 45, 15),
        ("claude-opus-5-5", 28, 19),
        ("claude-sonnet-5", 28, 19),
        ("claude-sonnet-5-5", 28, 19),
    ] {
        let c = Counter::new(model, Options::default()).unwrap();
        for input in [
            json!({}),
            json!({"search":"한글\nR&D"}),
            json!({"search":"한글\nR&D","notes":"\"X,Y\": Z\\a"}),
        ] {
            let body = chain(input.clone());
            let args = input.as_object().unwrap();
            let visible = args
                .iter()
                .map(|(k, v)| {
                    // The Korean string contributes six interior tokens on
                    // the measured models. A standalone 4.x prompt can add one.
                    let value = v.as_str().unwrap();
                    let tokens = if value == "한글\nR&D" {
                        6
                    } else {
                        c.text_tokens(value).unwrap()
                    };
                    c.text_tokens(k).unwrap() + tokens
                })
                .sum::<u64>();
            let expected = frame
                + (args.len() as u64) * key_cost
                + visible
                + c.text_tokens("lookup").unwrap()
                + c.text_tokens("Done.").unwrap();
            let actual = count(&c, &body);
            assert_eq!(
                actual.total - count(&c, &prefix(&body)).total,
                expected,
                "{model}"
            );
            let wire: AnthropicMessages = serde_json::from_value(body).unwrap();
            let canon = wire.to_canonical().unwrap();
            assert_eq!(c.count_request(&canon).unwrap(), actual);
            let profile = c.profile_request(&canon, None).unwrap();
            assert_eq!(profile.total, actual.total);
            assert_eq!(
                profile.sections.iter().map(|s| s.tokens).sum::<u64>(),
                actual.total
            );
            assert_eq!(
                profile
                    .sections
                    .iter()
                    .filter(|s| s.kind == "message")
                    .map(|s| s.breakdown.tools)
                    .sum::<u64>(),
                expected - 6 - c.text_tokens("Done.").unwrap()
            );
        }
    }
}

#[test]
fn completed_manual_turn_strips_only_previous_thinking_on_the_measured_models() {
    let base = json!({"messages":[{"role":"user","content":"A"},{"role":"assistant","content":"B"},{"role":"user","content":"C"}]});
    for model in [
        "claude-haiku-4-5",
        "claude-sonnet-4-5",
        "claude-opus-4-5",
        "claude-sonnet-4-6",
        "claude-sonnet-5-5",
    ] {
        let c = Counter::new(model, Options::default()).unwrap();
        let plain = count(&c, &base);
        let mut body = base.clone();
        body["messages"][1]["content"] = json!([
            {"type":"thinking","thinking":"unused previous step"},
            {"type":"redacted_thinking","data":"opaque-data".repeat(100)},
            {"type":"text","text":"B"}
        ]);
        let history = count(&c, &body);
        body["thinking"] = json!({"type":"enabled","budget_tokens":2048});
        let configured = count(&c, &body);
        assert!(
            configured
                .warnings
                .iter()
                .any(|w| w == "anthropic_thinking_history_estimated")
        );
        if matches!(model, "claude-haiku-4-5" | "claude-sonnet-4-5") {
            assert_eq!(history.total, plain.total, "{model}");
            assert_eq!(configured.total, plain.total + 29);
            assert_eq!(configured.breakdown.text, plain.breakdown.text);
            assert!(
                configured
                    .warnings
                    .iter()
                    .any(|w| w == "anthropic_manual_thinking_overhead_estimated")
            );
        } else {
            assert!(history.breakdown.text > plain.breakdown.text, "{model}");
            assert_eq!(configured.total, history.total);
        }
    }
}

#[test]
fn user_text_after_a_tool_result_preserves_the_call_breakpoint() {
    for model in ["claude-haiku-4-5", "claude-sonnet-5-5"] {
        let c = Counter::new(model, Options::default()).unwrap();
        let mut body = chain(json!({"key":"A"}));
        body["messages"][1]["content"][0]["cache_control"] = json!({"type":"ephemeral"});
        let original = count(&c, &body);
        assert!(original.cached_input_tokens.is_some());
        for extra in ["more", "자세한 결과도 보여 주세요."] {
            body["messages"][2]["content"]
                .as_array_mut()
                .unwrap()
                .push(json!({"type":"text","text":extra}));
            let current = count(&c, &body);
            assert_eq!(current.breakdown.tools, original.breakdown.tools);
            assert_eq!(current.cached_input_tokens, original.cached_input_tokens);
            let wire: AnthropicMessages = serde_json::from_value(body.clone()).unwrap();
            assert_eq!(
                current.breakdown,
                c.count_request(&wire.to_canonical().unwrap())
                    .unwrap()
                    .breakdown
            );
        }
        assert_eq!(
            count(&c, &body).total,
            original.total
                + c.text_tokens("more").unwrap()
                + c.text_tokens("자세한 결과도 보여 주세요.").unwrap()
        );
    }
}

#[test]
fn system_tool_results_fail_before_they_can_turn_into_text() {
    let c = Counter::new("claude-sonnet-5-5", Options::default()).unwrap();
    let mut body = chain(json!({}));
    body["system"] = body["messages"][2]["content"].clone();
    let request: AnthropicMessages = serde_json::from_value(body).unwrap();
    assert!(request.to_canonical().is_err());
    assert!(c.anthropic_messages_detailed(&request).is_err());
    #[cfg(feature = "cli")]
    assert!(c.profile_anthropic(&request, None).is_err());
}

#[test]
fn previous_thoughts_expire_only_after_a_completed_serial_tool_loop() {
    let mut body = chain(json!({}));
    let thought = "private step ".repeat(32);
    body["messages"][1]["content"]
        .as_array_mut()
        .unwrap()
        .insert(0, json!({"type":"thinking","thinking":thought}));
    body["messages"].as_array_mut().unwrap().extend([
        json!({"role":"assistant","content":[
            {"type":"redacted_thinking","data":"opaque"},
            {"type":"tool_use","name":"lookup","id":"call2","input":{}}
        ]}),
        json!({"role":"user","content":[
            {"type":"tool_result","tool_use_id":"call2","content":[{"type":"text","text":"done"}]}
        ]}),
        json!({"role":"assistant","content":"Answer"}),
        json!({"role":"user","content":[{"type":"text","text":"다음 질문","cache_control":{"type":"ephemeral"}}]}),
    ]);
    for model in [
        "claude-haiku-4-5",
        "claude-sonnet-4-5",
        "claude-sonnet-4-6",
        "claude-sonnet-5-5",
    ] {
        let c = Counter::new(model, Options::default()).unwrap();
        let stripped = model.ends_with("4-5");
        let mut blank = body.clone();
        blank["messages"][1]["content"][0]["thinking"] = json!("");
        blank["messages"][3]["content"][0]["data"] = json!("");
        let old = count(&c, &blank);
        let current = count(&c, &body);
        let visible = if stripped {
            0
        } else {
            c.text_tokens(&thought).unwrap() + c.text_tokens("opaque").unwrap()
        };
        assert_eq!(current.total, old.total + visible, "{model}");
        assert_eq!(current.cached_input_tokens, Some(current.total));
        assert_eq!(
            c.count_request(&serialized_request(&body))
                .unwrap()
                .breakdown
                .text,
            current.breakdown.text
        );
        if !stripped {
            continue;
        }
        for scenario in ["unfinished", "mismatch", "mixed", "empty"] {
            let mut uncertain = body.clone();
            match scenario {
                "unfinished" => {
                    uncertain["messages"].as_array_mut().unwrap().pop();
                }
                "mismatch" => {
                    uncertain["messages"][4]["content"][0]["tool_use_id"] = json!("wrong")
                }
                "mixed" => uncertain["messages"][4]["content"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"type":"text","text":"also"})),
                _ => uncertain["messages"][4]["content"][0]["content"] = json!(""),
            }
            let actual = count(&c, &uncertain);
            assert_eq!(
                c.count_request(&serialized_request(&uncertain))
                    .unwrap()
                    .breakdown
                    .text,
                actual.breakdown.text
            );
            uncertain["messages"][1]["content"][0]["thinking"] = json!("");
            assert_eq!(
                actual.total,
                count(&c, &uncertain).total + c.text_tokens(&thought).unwrap(),
                "{model} {scenario}"
            );
        }
        let mut candidate = serialized_request(&body);
        candidate.messages.remove(0);
        check_first_and_last(&c, &candidate);
        // Holding the first call and result together makes the old thought
        // reappear when the answer is removed. Dropping more can cost more.
        let mut suffix = candidate.clone();
        let mut choices = vec![(0, c.count_request(&suffix).unwrap())];
        for range in [2..4, 2..3, 0..2] {
            suffix.messages.drain(range);
            let dropped = candidate.messages.len() - suffix.messages.len();
            choices.push((dropped, c.count_request(&suffix).unwrap()));
        }
        assert!(choices[2].1.total > choices[1].1.total);
        check_limits(&c, &candidate, true, &choices);
    }
}

#[test]
fn interrupted_thinking_stays_in_the_active_tool_turn() {
    let c = Counter::new("claude-sonnet-4-5", Options::default()).unwrap();
    let mut b = chain(json!({}));
    b["thinking"] = json!({"type":"enabled","budget_tokens":2048});
    b["messages"][1]["content"]
        .as_array_mut()
        .unwrap()
        .insert(0, json!({"type":"thinking","thinking":"kept thought"}));
    let with = count(&c, &b);
    b["messages"][1]["content"][0]["thinking"] = json!("");
    let without = count(&c, &b);
    assert_eq!(
        with.breakdown.text - without.breakdown.text,
        c.text_tokens("kept thought").unwrap()
    );
    assert!(
        with.warnings
            .iter()
            .any(|w| w == "anthropic_thinking_configuration_not_counted")
    );
}

#[test]
fn trimming_whole_tool_turns_matches_recounting_each_retained_history() {
    use tocolo::{Message, Role, TrimStrategy};
    for model in ["claude-sonnet-4-5", "claude-haiku-4-5", "claude-sonnet-5-5"] {
        let c = Counter::new(model, Options::default()).unwrap();
        let mut req = serialized_request(&chain(json!({"key":"value"})));
        let mut answer = Message::text(Role::Assistant, "Found it.");
        answer.reasoning_content = Some("This answer closes the tool loop.".into());
        req.messages.push(answer);
        req.messages.push(Message::text(Role::User, "Next?"));
        req.messages
            .insert(0, Message::text(Role::Developer, "Pinned"));
        // The developer message and final user always stay. The call and
        // result must travel together, including when we keep the first user.
        for (strategy, cuts) in [
            (TrimStrategy::DropOldest, [1..2, 1..3, 1..2]),
            (TrimStrategy::KeepFirstAndLast, [2..4, 2..3, 1..2]),
        ] {
            let mut expected = req.clone();
            for cut in cuts {
                expected.messages.drain(cut);
                let count = c.count_request(&expected).unwrap();
                let result = c
                    .trim_request(
                        &req,
                        TrimOptions {
                            max_tokens: count.total,
                            strategy,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                assert_eq!(result.request, expected);
                assert_eq!(result.count, count);
            }
        }
    }
}

#[test]
fn dropping_half_a_pair_recounts_the_survivor() {
    let c = Counter::new("claude-sonnet-5-5", Options::default()).unwrap();
    let body = chain(json!({"key":"value"}));
    let raw: AnthropicMessages = serde_json::from_value(body).unwrap();
    let req = raw.to_canonical().unwrap();
    for (drop, preserve) in [(0, true), (1, true), (2, false)] {
        let mut expected = req.clone();
        expected.messages.drain(..drop);
        let expected_count = c.count_request(&expected).unwrap();
        let opts = TrimOptions {
            max_tokens: expected_count.total,
            preserve_tool_pairs: preserve,
            ..Default::default()
        };
        let result = c.trim_request(&req, opts).unwrap();
        assert_eq!(result.dropped_messages, drop);
        assert_eq!(result.count, expected_count);
        assert_eq!(result.request, expected);
        if drop == 2 {
            assert!(
                c.trim_request(
                    &req,
                    TrimOptions {
                        preserve_tool_pairs: true,
                        ..opts
                    }
                )
                .is_err()
            );
        }
    }
}

fn check_setting(c: &Counter, body: &Value, added: u64) {
    let mut without = body.clone();
    without.as_object_mut().unwrap().remove("thinking");
    let plain = count(c, &without);
    let actual = count(c, body);
    assert_eq!(actual.total, plain.total + added);
    assert_eq!(actual.breakdown.framing, plain.breakdown.framing + added);
    assert_eq!(actual.breakdown.tools, plain.breakdown.tools);
    assert_eq!(actual.cached_input_tokens, plain.cached_input_tokens);
    let warning = if added == 29 {
        "anthropic_manual_thinking_overhead_estimated"
    } else {
        "anthropic_thinking_configuration_not_counted"
    };
    assert!(actual.warnings.iter().any(|w| w == warning));
}

#[test]
fn interleaved_thinking_requires_explicit_metadata_manual_thinking_and_tools() {
    let beta = "interleaved-thinking-2025-05-14";
    for (model, extra) in [
        ("claude-haiku-4-5", 148),
        ("claude-opus-4-5", 148),
        ("claude-sonnet-4-6", 18),
        ("claude-opus-4-6", 0),
    ] {
        let c = Counter::new(model, Options::default()).unwrap();
        let mut body = prefix(&chain(json!({})));
        let paired = |body: &Value, expected: u64| {
            let without = count(&c, body);
            let mut test = body.clone();
            test["betas"] = json!([beta, beta]);
            let with = count(&c, &test);
            assert_eq!(with.total, without.total + expected, "{model}");
            assert_eq!(with.breakdown.framing, without.breakdown.framing + expected);
            assert_eq!(
                with.warnings
                    .iter()
                    .any(|s| s == "anthropic_interleaved_thinking_overhead_estimated"),
                expected != 0
            );
            assert!(
                !with
                    .warnings
                    .iter()
                    .any(|s| s == "anthropic_beta_configuration_not_counted")
            );
        };
        paired(&body, 0);
        body["thinking"] = json!({"type":"enabled", "budget_tokens":2048});
        paired(&body, extra);
        body["tools"]
            .as_array_mut()
            .unwrap()
            .push(json!({"name":"second","input_schema":{"type":"object"}}));
        paired(&body, extra);
        body.as_object_mut().unwrap().remove("tools");
        paired(&body, 0);
    }

    let c = Counter::new("claude-haiku-4-5", Options::default()).unwrap();
    let mut body = prefix(&chain(json!({})));
    body["thinking"] = json!({"type":"enabled", "budget_tokens":2048});
    let base = count(&c, &body);
    body["anthropic_beta"] = json!(["some-other-setting"]);
    let unknown = count(&c, &body);
    assert_eq!(unknown.total, base.total);
    assert!(
        unknown
            .warnings
            .iter()
            .any(|s| s == "anthropic_beta_configuration_not_counted")
    );
    body["anthropic_beta"] = json!([beta]);
    body["cache_control"] = json!({"type":"ephemeral"});
    let cached = count(&c, &body);
    assert!(
        cached
            .warnings
            .iter()
            .any(|s| s == "anthropic_beta_configuration_not_counted")
    );
    assert_eq!(cached.cached_input_tokens, Some(cached.total));
}

#[test]
fn parameter_values_are_inside_the_invocation() {
    // Synthetic count_tokens controls changed only the value of one argument.
    for (model, base, object) in [
        ("claude-haiku-4-5", 619, 5),
        ("claude-sonnet-4-6", 620, 5),
        ("claude-opus-5-5", 421, 8),
    ] {
        let c = Counter::new(model, Options::default()).unwrap();
        let mut body = chain(json!({}));
        body["tools"][0] = json!({"name":"lookup_item","description":"Return the color of a synthetic tile.","input_schema":{"type":"object","properties":{"value":{}}}});
        body["messages"][0]["content"] = json!("Compare the sample colors.");
        body["messages"][1]["content"][0]["name"] = json!("lookup_item");
        body["messages"][2]["content"][0]["content"] = json!("ok");
        for (arg, extra) in [
            (json!("34"), 0),
            (json!(34), 0),
            (json!(false), 0),
            (json!(null), 0),
            (json!(-755), 1),
            (json!(3.75), 2),
            (json!([1, 2]), 5),
            (json!({"status":"blue"}), object),
            (json!("한글\nR&D"), 5),
        ] {
            body["messages"][1]["content"][0]["input"] = json!({"value":arg});
            let actual = count(&c, &body);
            assert_eq!(actual.total, base + extra, "{model} {arg}");
            let q: AnthropicMessages = serde_json::from_value(body.clone()).unwrap();
            assert_eq!(actual, c.count_request(&q.to_canonical().unwrap()).unwrap());
        }
    }
}

#[test]
fn manual_thinking_with_tools_requires_measured_shape_and_budget() {
    let mut base = prefix(&chain(json!({})));
    base["thinking"] = json!({"type":"enabled","budget_tokens":1024});
    for model in [
        "claude-haiku-4-5",
        "claude-haiku-4-5-20251001",
        "claude-sonnet-4-5",
        "claude-sonnet-4-5-20250929",
        "claude-opus-4-5",
        "claude-opus-4-5-20251101",
        "claude-opus-4-6",
        "claude-sonnet-4-6",
    ] {
        let c = Counter::new(model, Options::default()).unwrap();
        check_setting(&c, &base, 29);
        let mut auto = base.clone();
        auto["messages"][0]["content"] = json!([{"type":"text","text":"Hello"}]);
        auto["tool_choice"] = json!({"type":"auto"});
        check_setting(&c, &auto, 29);
        auto["tool_choice"]["disable_parallel_tool_use"] = json!(false);
        auto["thinking"]["budget_tokens"] = json!(16384);
        check_setting(&c, &auto, 29);
    }
    for model in ["claude-opus-4-7", "claude-sonnet-5-5"] {
        check_setting(&Counter::new(model, Options::default()).unwrap(), &base, 0);
    }
    let c = Counter::new("claude-haiku-4-5", Options::default()).unwrap();
    let marker = json!({"type":"ephemeral"});
    let format = json!({"type":"json_schema","schema":{"type":"object"}});
    for (key, value) in [
        ("system", json!("Please answer.")),
        ("output_config", json!({"format":format})),
        ("output_format", format),
        ("cache_control", marker.clone()),
        ("thinking", json!({"type":"enabled","budget_tokens":1023})),
        ("thinking", json!({"type":"enabled"})),
        ("thinking", json!({"type":"adaptive"})),
        ("tool_choice", json!({"type":"none"})),
        (
            "tool_choice",
            json!({"type":"auto","disable_parallel_tool_use":true}),
        ),
        ("output_config", json!({"effort":"high"})),
        (
            "output_config",
            json!({"task_budget":{"type":"tokens","total":4096}}),
        ),
        (
            "messages",
            json!([{"role":"user","content":[{"type":"text","text":"A"},{"type":"text","text":"B"}]}]),
        ),
        (
            "messages",
            json!([{"role":"user","content":"A"},{"role":"assistant","content":"B"},{"role":"user","content":"C"}]),
        ),
    ] {
        let mut body = base.clone();
        body[key] = value;
        check_setting(&c, &body, 0);
    }
    let mut b = base.clone();
    b["tools"][0]["input_examples"] = json!([{}]);
    check_setting(&c, &b, 0);
    let mut b = base.clone();
    b["tools"][0]["cache_control"] = marker.clone();
    check_setting(&c, &b, 0);
    base["messages"][0]["content"] = json!([{"type":"text","text":"A","cache_control":marker}]);
    check_setting(&c, &base, 0);
}

#[test]
fn breakpoints_separate_invocation_result_and_result_text() {
    let c = Counter::new("claude-sonnet-5-5", Options::default()).unwrap();
    let mut body = chain(json!({"page":3}));
    let first = count(&c, &prefix(&body)).total;
    let marker = json!({"type":"ephemeral"});
    body["messages"][1]["content"]
        .as_array_mut()
        .unwrap()
        .insert(
            0,
            json!({"type":"text","text":"Checking.","cache_control":marker}),
        );
    body["messages"][2]["content"][0]["content"] = json!([
        {"type":"text","text":"First."}, {"type":"text","text":"Second."}
    ]);
    let before = first + 3 + c.text_tokens("Checking.").unwrap();
    let call = 20
        + 19
        + c.text_tokens("lookup").unwrap()
        + c.text_tokens("page").unwrap()
        + c.text_tokens("3").unwrap();
    let until_first = before + call + 5 + c.text_tokens("First.").unwrap();
    let total = until_first + c.text_tokens("Second.").unwrap();
    for (pointer, expected) in [
        ("/messages/1/content/0", before),
        ("/messages/1/content/1", before + call),
        ("/messages/2/content/0/content/0", until_first),
        ("/messages/2/content/0", total),
        ("", total),
    ] {
        body.pointer_mut(pointer).unwrap()["cache_control"] = marker.clone();
        let result = count(&c, &body);
        assert_eq!(result.cached_input_tokens, Some(expected));
        assert_eq!(result.total, total);
    }
    let native: AnthropicMessages = serde_json::from_value(body.clone()).unwrap();
    let mut canonical = native.to_canonical().unwrap();
    canonical.messages[2].role = tocolo::Role::Tool;
    assert_eq!(c.count_request(&canonical).unwrap().total, total);
    let profile = c.profile_request(&canonical, None).unwrap();
    assert_eq!(profile.sections[1].breakdown.tools, call);
    assert_eq!(profile.sections[2].breakdown.tools, 2);
    #[cfg(feature = "cli")]
    assert_eq!(
        c.profile_anthropic(&native, None).unwrap().sections,
        c.profile_request(&native.to_canonical().unwrap(), None)
            .unwrap()
            .sections
    );

    let mut repeat = body["messages"].as_array().unwrap()[1..].to_vec();
    repeat[0]["content"][1]["id"] = json!("second");
    repeat[1]["content"][0]["tool_use_id"] = json!("second");
    body["messages"].as_array_mut().unwrap().extend(repeat);
    assert_eq!(count(&c, &body).total, first + 2 * (total - first));
}

fn check_serialized(c: &Counter, b: Value) -> u64 {
    let expected = b["messages"][1]["content"]
        .as_array()
        .unwrap()
        .iter()
        .map(|call| {
            12 + c.text_tokens(call["name"].as_str().unwrap()).unwrap()
                + c.text_tokens(&call["input"].to_string()).unwrap()
        })
        .sum::<u64>();
    let total = count(c, &prefix(&b)).breakdown.tools + expected;
    assert_eq!(count(c, &b).breakdown.tools, total);
    total
}

#[test]
fn parallel_frames_require_automatic_controls_and_all_calls_to_qualify() {
    let c = Counter::new("claude-sonnet-4-5", Options::default()).unwrap();
    let mut parallel = chain(json!({}));
    // Duplicate IDs cannot identify two distinct invocations.
    let invocation = parallel["messages"][1]["content"][0].clone();
    parallel["messages"][1]["content"]
        .as_array_mut()
        .unwrap()
        .push(invocation);
    check_serialized(&c, parallel.clone());
    parallel["messages"][1]["content"][1]["id"] = json!("call2");
    for controls in [
        json!({"tool_choice":{"type":"none"}}),
        json!({"tool_choice":{"type":"auto","disable_parallel_tool_use":true}}),
        json!({"tool_choice":{"type":"tool","name":"lookup"}}),
        json!({"thinking":{"type":"enabled","budget_tokens":1024}}),
        json!({"thinking":{"type":"adaptive"}}),
        json!({"context_management":{"edits":[]}}),
        json!({"output_config":{"effort":"high"}}),
    ] {
        let mut b = parallel.clone();
        b.as_object_mut()
            .unwrap()
            .extend(controls.as_object().unwrap().clone());
        check_serialized(&c, b);
    }
    for (path, value) in [
        ("/messages/1/content/1/id", json!(" ")),
        ("/messages/1/content/1/name", json!("absent")),
        (
            "/messages/1/content/1/input",
            json!({"x":[],"y":true,"z":null}),
        ),
    ] {
        let mut b = parallel.clone();
        *b.pointer_mut(path).unwrap() = value;
        // A single out-of-scope call disqualifies the entire block.
        let req = serialized_request(&b);
        let expected = check_serialized(&c, b);
        assert_eq!(c.count_request(&req).unwrap().breakdown.tools, expected);
    }
    for i in 3..=5 {
        let mut invocation = parallel["messages"][1]["content"][0].clone();
        invocation["id"] = json!(format!("call{i}"));
        parallel["messages"][1]["content"]
            .as_array_mut()
            .unwrap()
            .push(invocation);
        if i <= 4 {
            let base = count(&c, &prefix(&parallel)).breakdown.tools;
            assert_eq!(
                count(&c, &parallel).breakdown.tools - base,
                i * (20 + c.text_tokens("lookup").unwrap())
            );
        }
    }
    check_serialized(&c, parallel);
}

#[test]
fn ambiguous_and_unmeasured_invocations_keep_the_serialized_estimate() {
    let c = Counter::new("claude-sonnet-5-5", Options::default()).unwrap();
    for input in [
        json!([]),
        json!(1.5),
        json!(null),
        json!({"a":"","b":"","c":""}),
    ] {
        check_serialized(&c, chain(input));
    }
    for (path, value) in [
        ("/messages/1/content/0/name", json!("undeclared")),
        ("/messages/1/content/0/id", json!(null)),
        ("/messages/2/content/0/tool_use_id", json!("other")),
        ("/messages/2/content/0/content", json!("")),
        (
            "/messages/2/content/0/content",
            json!([{"type":"text","text":""}]),
        ),
        ("/tools", json!([])),
    ] {
        let mut b = chain(json!({}));
        *b.pointer_mut(path).unwrap() = value;
        check_serialized(&c, b);
    }
    let mut truncated = chain(json!({}));
    truncated["messages"].as_array_mut().unwrap().pop();
    check_serialized(&c, truncated);
    check_serialized(
        &Counter::new("claude-fable-5-2", Options::default()).unwrap(),
        chain(json!({"a":1})),
    );

    let native: AnthropicMessages = serde_json::from_value(chain(json!({}))).unwrap();
    let mut req = native.to_canonical().unwrap();
    let definitions = count(&c, &prefix(&chain(json!({})))).breakdown.tools;
    for raw in ["", "{", "null", "[1]"] {
        req.messages[1].tool_calls[0].arguments = raw.to_owned();
        assert_eq!(
            c.count_request(&req).unwrap().breakdown.tools,
            definitions + 12 + c.text_tokens("lookup").unwrap() + c.text_tokens(raw).unwrap()
        );
    }
}

#[test]
fn earlier_hidden_blocks_do_not_become_visible_text_or_cached_tokens() {
    let c = Counter::new("claude-haiku-4-5", Options::default()).unwrap();
    let mut body = json!({"messages":[
        {"role":"user","content":"A"},
        {"role":"assistant","content":[
            {"type":"thinking","thinking":"ignored"},
            {"type":"redacted_thinking","data":"hidden"},
            {"type":"text","text":"B"}]},
        {"role":"user","content":"C"},
        {"role":"assistant","content":[
            {"type":"redacted_thinking","data":"secret"},
            {"type":"text","text":"D"}]},
        {"role":"user","content":"E"}
    ]});
    let full = count(&c, &body);
    let native: AnthropicMessages = serde_json::from_value(body.clone()).unwrap();
    let req = native.to_canonical().unwrap();
    assert_eq!(req.messages[1].content.len(), 1);
    assert_eq!(c.count_request(&req).unwrap().breakdown, full.breakdown);
    assert_eq!(
        c.profile_request(&req, None).unwrap().sections[1].tokens,
        c.text_tokens("B").unwrap()
    );
    body["thinking"] = json!({"type":"enabled","budget_tokens":4096});
    check_setting(&c, &body, 29);
    body["messages"][3]["content"][1]["cache_control"] = json!({"type":"ephemeral"});
    check_setting(&c, &body, 0);
    let marked = count(&c, &body);
    assert_eq!(
        marked.cached_input_tokens,
        Some(full.total - 3 - c.text_tokens("E").unwrap())
    );
    body["messages"].as_array_mut().unwrap().pop();
    assert!(count(&c, &body).breakdown.text > full.breakdown.text - c.text_tokens("E").unwrap());
}

fn formatted(schema: Value) -> Value {
    json!({
        "messages":[{"role":"user","content":"Summarize."}],
        "output_config":{"format":{"type":"json_schema","schema":schema}}
    })
}

#[test]
fn object_schema_estimate_uses_the_pretty_inner_value_once_on_measured_profiles() {
    let schema = json!({
        "type":"object",
        "properties":{"quote":{"type":"string","description":"한글: \"a,b\""}, "tags":{"type":"array","items":{"type":"string"}}},
        "required":["quote","tags"], "additionalProperties":false
    });
    let body = formatted(schema.clone());
    for (model, overhead) in [
        ("claude-haiku-4-5-20251001", 81),
        ("claude-sonnet-4-5", 81),
        ("claude-opus-4-6", 81),
        ("claude-opus-5", 120),
        ("claude-sonnet-5-5", 120),
        ("claude-opus-5-5", 120),
        ("claude-opus-4-8", 140),
        ("claude-sonnet-5", 140),
    ] {
        let c = Counter::new(model, Options::default()).unwrap();
        let rendered = if overhead == 140 {
            body["output_config"]["format"].to_string()
        } else {
            serde_json::to_string_pretty(&schema).unwrap()
        };
        let expected = c.text_tokens(&rendered).unwrap() + overhead;
        let current = count(&c, &body);
        assert_eq!(current.breakdown.response_format, expected, "{model}");
        let mut legacy = body.clone();
        legacy["output_format"] = legacy["output_config"]["format"].take();
        assert_eq!(current, count(&c, &legacy));
        let native: AnthropicMessages = serde_json::from_value(body.clone()).unwrap();
        let req = native.to_canonical().unwrap();
        assert_eq!(current, c.count_request(&req).unwrap());
        let profile = c.profile_request(&req, None).unwrap();
        let response = profile
            .sections
            .iter()
            .find(|s| s.kind == "response_format")
            .unwrap();
        assert_eq!(response.tokens, expected);
        let mut manual = body.clone();
        manual["thinking"] = json!({"type":"enabled","budget_tokens":1024});
        check_setting(&c, &manual, if overhead == 81 { 29 } else { 0 });
    }
}

#[test]
fn oversized_or_extended_formats_keep_the_existing_fallback() {
    let c = Counter::new("claude-sonnet-4-6", Options::default()).unwrap();
    let mut deep = json!({"type":"string"});
    for _ in 0..40 {
        deep = json!({"type":"array","items":deep});
    }
    let mut extra = formatted(json!({"type":"object","properties":{}}));
    extra["output_config"]["format"]["extension"] = json!("unmeasured");
    for mut body in [
        extra,
        formatted(json!({})),
        formatted(json!({"type":"object","properties":{"x":deep}})),
        formatted(json!({"type":"object","properties":{"x":{"enum":vec!["x";4097]}}})),
    ] {
        let current = count(&c, &body);
        let compact = body["output_config"]["format"].to_string();
        assert_eq!(
            current.breakdown.response_format,
            c.text_tokens(&compact).unwrap() + 140
        );
        body["thinking"] = json!({"type":"enabled","budget_tokens":1024});
        check_setting(&c, &body, 0);
    }
}

#[test]
fn cached_schema_precedes_messages_and_disables_the_manual_frame() {
    let c = Counter::new("claude-sonnet-4-5", Options::default()).unwrap();
    let mut body = formatted(json!({"type":"object","properties":{"value":{"type":"number"}}}));
    body["thinking"] = json!({"type":"enabled","budget_tokens":4096});
    check_setting(&c, &body, 29);
    body["messages"][0]["content"] =
        json!([{"type":"text","text":"Summarize.","cache_control":{"type":"ephemeral"}}]);
    check_setting(&c, &body, 0);
    let first = count(&c, &body);
    assert_eq!(first.cached_input_tokens, Some(first.total));
    body["messages"][0]["content"]
        .as_array_mut()
        .unwrap()
        .push(json!({"type":"text","text":"Later."}));
    let longer = count(&c, &body);
    assert_eq!(longer.cached_input_tokens, Some(first.total));
    assert_eq!(longer.total, first.total + c.text_tokens("Later.").unwrap());
    assert_eq!(
        longer.breakdown.response_format,
        first.breakdown.response_format
    );
}

fn media_chain(input: Value, parts: Value) -> Value {
    let mut body = chain(input);
    body["messages"][2]["content"][0]["content"] = parts;
    body
}

fn unbound(body: &Value) -> Value {
    let mut other = body.clone();
    other["messages"][2]["content"][0]["tool_use_id"] = json!("different");
    other
}

fn serialized_request(body: &Value) -> tocolo::Request {
    let wire: AnthropicMessages = serde_json::from_value(body.clone()).unwrap();
    let bytes = serde_json::to_vec(&wire.to_canonical().unwrap()).unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

fn check_empty_media_call(c: &Counter, body: &Value, call: u64, reply: u64, document_frame: u64) {
    let current = count(c, body);
    let plain = count(c, &unbound(body));
    let lookup = c.text_tokens("lookup").unwrap();
    assert_eq!(
        current.breakdown.tools - count(c, &prefix(body)).breakdown.tools,
        call + lookup + reply
    );
    assert_eq!(
        current.total - plain.total,
        call + reply - 12 - c.text_tokens("{}").unwrap()
    );
    assert_eq!(current.breakdown.text, plain.breakdown.text);
    assert_eq!(current.breakdown.images, plain.breakdown.images);
    assert_eq!(current.breakdown.pdf, plain.breakdown.pdf);
    assert_eq!(current.warnings, plain.warnings);
    let req = serialized_request(body);
    let direct = c.count_request(&req).unwrap();
    // Canonical conversion flattens provider document boundaries. All
    // other components, including the matched media call, must agree.
    let mut native_content = current.breakdown.clone();
    native_content.framing -= document_frame;
    assert_eq!(direct.breakdown, native_content);
    let profile = c.profile_request(&req, None).unwrap();
    assert_eq!(profile.total + document_frame, current.total);
    assert_eq!(profile.breakdown, native_content);
    assert_eq!(profile.sections[1].breakdown.tools, call + lookup);
    assert_eq!(profile.sections[2].breakdown.tools, reply);
    let mut survivor = req.clone();
    survivor.messages.drain(..2);
    let expected = c.count_request(&survivor).unwrap();
    let trimmed = c
        .trim_request(
            &req,
            TrimOptions {
                max_tokens: expected.total,
                preserve_tool_pairs: false,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(trimmed.dropped_messages, 2);
    assert_eq!(trimmed.count, expected);
}

#[cfg(feature = "image")]
fn image_block() -> Value {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    json!({"type":"image","source":{"type":"base64","media_type":"image/png","data":STANDARD.encode(include_bytes!("fixtures/square.png"))}})
}

#[cfg(all(feature = "cli", feature = "image"))]
#[test]
fn native_profiles_capture_system_and_media_once_and_validate_all_roles() {
    let c = Counter::new("claude-sonnet-4-5", Options::default()).unwrap();
    let mut body = media_chain(json!({}), json!([image_block()]));
    body["system"] = json!([{"type":"text","text":"Be concise."}]);
    let wire: AnthropicMessages = serde_json::from_value(body.clone()).unwrap();
    let profile = c.profile_anthropic(&wire, None).unwrap();
    let canonical = c
        .profile_request(&wire.to_canonical().unwrap(), None)
        .unwrap();
    assert_eq!(profile.sections, canonical.sections);
    assert_eq!(
        profile.sections[0].tokens,
        c.text_tokens("Be concise.").unwrap()
    );
    assert_eq!(
        profile.sections[3].breakdown.images,
        profile.breakdown.images
    );
    assert!(profile.breakdown.images > 0);
    assert!(profile.sections.iter().any(|s| s.label == "tool:lookup"));
    for (field, bad) in [
        ("/messages/1/role", json!("system")),
        ("/messages/2/content/0/content/0/source/data", json!("?")),
        ("/system", json!([{"type":"thinking","thinking":"invalid"}])),
    ] {
        let mut invalid = body.clone();
        *invalid.pointer_mut(field).unwrap() = bad;
        let req = serde_json::from_value(invalid).unwrap();
        assert!(c.profile_anthropic(&req, None).is_err(), "{field}");
        assert!(c.anthropic_messages_detailed(&req).is_err(), "{field}");
    }
}

#[cfg(feature = "image")]
#[test]
fn image_tool_results_preserve_pixels_prefix_and_trim_totals() {
    let c = Counter::new("claude-sonnet-5-5", Options::default()).unwrap();
    let marker = json!({"type":"ephemeral"});
    let mut body = media_chain(
        json!({}),
        json!([
            {"type":"text","text":"Before."},image_block(),{"type":"text","text":"After."}
        ]),
    );
    body["messages"][1]["content"][0]["cache_control"] = marker.clone();
    check_empty_media_call(&c, &body, 20, 2, 0);
    let current = count(&c, &body);
    let call = current.cached_input_tokens.unwrap();
    body["messages"][2]["content"][0]["content"][1]["cache_control"] = marker;
    let marked = count(&c, &body);
    assert_eq!(marked.total, current.total);
    assert!(marked.breakdown.images > 0);
    assert_eq!(
        marked.cached_input_tokens,
        Some(call + 5 + c.text_tokens("Before.").unwrap() + marked.breakdown.images)
    );
    assert_eq!(
        marked.total,
        marked.cached_input_tokens.unwrap() + c.text_tokens("After.").unwrap()
    );

    let mut canonical = serde_json::to_value(serialized_request(&body)).unwrap();
    canonical["messages"][2]["role"] = json!("tool");
    canonical["messages"][2]["content"][1] =
        json!({"type":"image_dimensions","width":32,"height":32});
    let dimensions = serde_json::from_value(canonical).unwrap();
    assert_eq!(
        c.count_request(&dimensions).unwrap().breakdown,
        marked.breakdown
    );
}

#[test]
fn cited_text_tool_results_keep_the_citation_warning() {
    let c = Counter::new("claude-haiku-4-5", Options::default()).unwrap();
    let body = media_chain(
        json!({}),
        json!([
            {"type":"text","text":"Details."},
            {"type":"document","title":"Report","citations":{"enabled":true},"source":{"type":"text","media_type":"text/plain","data":"The report."}}
        ]),
    );
    check_empty_media_call(&c, &body, 31, 8, 36 + 11 + 482 + 16);
    assert_eq!(
        count(&c, &body).warnings,
        ["anthropic_citation_overhead_estimated"]
    );
}

#[cfg(feature = "pdf")]
#[test]
fn pdf_tool_results_preserve_document_accounting() {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    let c = Counter::new("claude-sonnet-5-5", Options::default()).unwrap();
    let bytes = include_bytes!("fixtures/two-pages.pdf");
    let body = media_chain(
        json!({}),
        json!([{"type":"document","source":{
            "type":"base64","media_type":"application/pdf","data":STANDARD.encode(bytes)
        }}]),
    );
    check_empty_media_call(&c, &body, 20, 2, 27 + 2 * 21);
    assert_eq!(
        count(&c, &body).breakdown.pdf,
        c.pdf_bytes(bytes).unwrap().tokens
    );
    let mut titled = body;
    titled["messages"][2]["content"][0]["content"][0]["title"] = json!("Summary");
    check_empty_media_call(&c, &titled, 20, 2, 27 + 2 * 21 + 11);

    // Titles and context become separate text parts before the canonical PDF.
    let mut with_context = titled.clone();
    with_context["messages"][2]["content"][0]["content"][0]["context"] = json!("Report");
    titled["messages"][2]["content"][0]["content"]
        .as_array_mut()
        .unwrap()
        .insert(0, json!({"type":"text","text":"Read this."}));
    for (body, extra) in [(with_context, 15), (titled, 0)] {
        let mut plain = count(&c, &unbound(&body));
        assert_eq!(count(&c, &body), plain);
        let frame = 27 + 2 * 21 + 11 + extra;
        plain.total -= frame;
        plain.breakdown.framing -= frame;
        assert_eq!(c.count_request(&serialized_request(&body)).unwrap(), plain);
    }
}

#[cfg(feature = "image")]
#[test]
fn only_one_media_result_from_an_empty_invocation_qualifies() {
    let c = Counter::new("claude-sonnet-5-5", Options::default()).unwrap();
    let image = image_block();
    let doc = json!({"type":"document","source":{"type":"text","data":"Document text"}});
    let base = media_chain(json!({}), json!([image]));
    let caption = json!({"type":"text","text":"Caption"});
    let mut outside = chain(json!({}));
    outside["messages"][2]["content"]
        .as_array_mut()
        .unwrap()
        .extend([caption.clone(), image.clone(), caption.clone()]);
    for body in [
        media_chain(json!({"key":"x"}), json!([image])),
        media_chain(json!({"key":1}), json!([image])),
        media_chain(json!({}), json!([image, image])),
        media_chain(json!({}), json!([caption, caption, image])),
        outside,
    ] {
        let plain = count(&c, &unbound(&body));
        assert_eq!(count(&c, &body), plain);
        assert_eq!(c.count_request(&serialized_request(&body)).unwrap(), plain);
    }
    // These provider-only flags and nesting boundaries disappear in conversion.
    let mut failed = base.clone();
    failed["messages"][2]["content"][0]["is_error"] = json!(true);
    let mut examples = base.clone();
    examples["tools"][0]["input_examples"] = json!([{}]);
    for body in [
        failed,
        examples,
        media_chain(json!({}), json!([image, doc])),
        media_chain(
            json!({}),
            json!([{"type":"document","source":{"type":"content","content":[image]}}]),
        ),
    ] {
        assert_eq!(count(&c, &body), count(&c, &unbound(&body)));
    }
    for (key, value) in [
        ("thinking", json!({"type":"adaptive"})),
        (
            "output_config",
            json!({"format":{"type":"json_schema","schema":{"type":"object"}}}),
        ),
        (
            "tool_choice",
            json!({"type":"auto","disable_parallel_tool_use":true}),
        ),
    ] {
        let mut body = base.clone();
        body[key] = value;
        assert_eq!(count(&c, &body), count(&c, &unbound(&body)));
    }
    let haiku = Counter::new("claude-haiku-4-5", Options::default()).unwrap();
    let mut forced = base.clone();
    forced["tool_choice"] = json!({"type":"any"});
    assert_eq!(count(&haiku, &forced), count(&haiku, &unbound(&forced)));
    let unsupported = Counter::new("claude-sonnet-5", Options::default()).unwrap();
    assert_eq!(
        count(&unsupported, &base),
        count(&unsupported, &unbound(&base))
    );
}

#[test]
fn a_new_multipart_user_turn_completes_reasoning_but_a_tool_reply_does_not() {
    let text = json!({"type":"text","text":"Next?"});
    for model in [
        "claude-opus-4-1",
        "claude-sonnet-4-20250514",
        "claude-haiku-4-5",
        "claude-sonnet-4-5",
        "claude-sonnet-4-6",
    ] {
        let c = Counter::new(model, Options::default()).unwrap();
        for next in [
            json!([text, text]),
            #[cfg(feature = "image")]
            json!([image_block(), text]),
            #[cfg(feature = "image")]
            json!([image_block()]),
        ] {
            let mut body = json!({"messages":[
                {"role":"user","content":"Ask"},
                {"role":"assistant","content":[{"type":"redacted_thinking","data":"hidden token ".repeat(15)},{"type":"text","text":"Reply"}]},
                {"role":"user","content":next}
            ]});
            let with = count(&c, &body);
            let raw: AnthropicMessages = serde_json::from_value(body.clone()).unwrap();
            assert_eq!(
                with.total,
                c.count_request(&raw.to_canonical().unwrap()).unwrap().total
            );
            body["messages"][1]["content"][0]["data"] = json!("");
            let without = count(&c, &body);
            assert_eq!(
                with.breakdown.text == without.breakdown.text,
                model != "claude-sonnet-4-6",
                "{model}"
            );
        }
    }
}

#[test]
fn keeping_the_first_message_finds_the_earliest_fit_even_when_a_thought_returns() {
    use tocolo::{Message, Request, Role};
    let c = Counter::new("claude-haiku-4-5", Options::default()).unwrap();
    // A new user hides the old thought. A following assistant exposes it
    // again. Compare every decision point to full requests in drop order.
    for mask in 0..32 {
        let mut first = Message::text(Role::Assistant, "ok");
        first.reasoning_content = Some("test x ".repeat(25));
        let mut request = Request {
            messages: vec![first],
            ..Default::default()
        };
        for i in 0..5 {
            let role = if mask & (1 << i) == 0 {
                Role::User
            } else {
                Role::Assistant
            };
            request.messages.push(Message::text(
                role,
                if i == 0 {
                    "big ".repeat(35)
                } else {
                    "go".into()
                },
            ));
        }
        check_first_and_last(&c, &request);
    }
}

#[test]
fn repeated_calls_only_use_declared_tools_regardless_of_list_size() {
    let c = Counter::new("claude-sonnet-4-5", Options::default()).unwrap();
    let sample = chain(json!({}));
    for size in [1, 16, 17, 64] {
        let mut wire = prefix(&sample);
        let tools = wire["tools"].as_array_mut().unwrap();
        for i in 1..size {
            tools.insert(
                0,
                json!({"name":format!("tool{i}"),"input_schema":{"type":"object"}}),
            );
        }
        let mut previous = count(&c, &wire);
        for (i, name) in ["unknown", "lookup", "unknown", "lookup"]
            .into_iter()
            .enumerate()
        {
            let id = format!("call{i}");
            wire["messages"].as_array_mut().unwrap().extend([
                json!({"role":"assistant","content":[{"type":"tool_use","id":id,"name":name,"input":{}}]}),
                json!({"role":"user","content":[{"type":"tool_result","tool_use_id":id,"content":"Done."}]}),
            ]);
            let actual = count(&c, &wire);
            assert_eq!(actual, c.count_request(&serialized_request(&wire)).unwrap());
            let measured = 45 + c.text_tokens(name).unwrap() + c.text_tokens("Done.").unwrap();
            assert_eq!(actual.total - previous.total == measured, name == "lookup");
            previous = actual;
        }
    }
}

#[test]
fn keeping_a_call_can_restore_a_pair_when_middle_turns_are_dropped() {
    use tocolo::{Message, Role};
    let c = Counter::new("claude-sonnet-4-5", Options::default()).unwrap();
    let mut req = serialized_request(&chain(json!({"key":"answer"})));
    req.messages.remove(0);
    req.messages
        .insert(1, Message::text(Role::User, "big ".repeat(60)));
    req.messages.insert(2, Message::text(Role::Assistant, "ok"));
    req.messages.push(Message::text(Role::User, "next"));
    req.messages.push(Message::text(Role::User, "end"));
    check_first_and_last(&c, &req);
    req.messages
        .insert(3, Message::text(Role::System, "pinned"));
    check_first_and_last(&c, &req);
}

fn check_first_and_last(c: &Counter, request: &tocolo::Request) {
    use tocolo::Role;
    let mut candidate = request.clone();
    let mut choices = vec![(0, c.count_request(&candidate).unwrap())];
    loop {
        let mut turns = candidate
            .messages
            .iter()
            .enumerate()
            .filter(|(_, m)| !matches!(m.role, Role::System | Role::Developer));
        let first = turns.next().unwrap().0;
        let Some((second, _)) = turns.next() else {
            break;
        };
        let drop = if turns.next().is_some() {
            second
        } else {
            first
        };
        candidate.messages.remove(drop);
        choices.push((choices.len(), c.count_request(&candidate).unwrap()));
    }
    check_limits(c, request, false, &choices);
}

fn check_limits(
    c: &Counter,
    request: &tocolo::Request,
    preserve_tool_pairs: bool,
    choices: &[(usize, RequestCount)],
) {
    for limit in choices.iter().flat_map(|(_, rc)| [rc.total, rc.total - 1]) {
        let Some((expected, count)) = choices.iter().find(|(_, rc)| rc.total <= limit) else {
            continue;
        };
        let trimmed = c
            .trim_request(
                request,
                TrimOptions {
                    max_tokens: limit,
                    strategy: tocolo::TrimStrategy::KeepFirstAndLast,
                    preserve_tool_pairs,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            trimmed.dropped_messages, *expected,
            "{request:?} at {limit}"
        );
        assert_eq!(&trimmed.count, count);
    }
}

#[test]
fn parallel_calls_share_one_message_frame_and_keep_result_text_separate() {
    let mut body = chain(json!({"key":"A\nB"}));
    let calls = json!([
        {"type":"tool_use","id":"one","name":"lookup","input":{"key":"A\nB"}},
        {"type":"tool_use","id":"two","name":"lookup","input":{},"cache_control":{"type":"ephemeral"}}
    ]);
    body["messages"][1]["content"] = calls;
    body["messages"][2]["content"] = json!([
        {"type":"tool_result","tool_use_id":"two","content":"ok"},
        {"type":"tool_result","tool_use_id":"one","content":"done"}
    ]);
    for model in [
        "claude-sonnet-4-5",
        "claude-haiku-4-5",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
    ] {
        let c = Counter::new(model, Options::default()).unwrap();
        let baseline = count(&c, &prefix(&body));
        let actual = count(&c, &body);
        let name = c.text_tokens("lookup").unwrap();
        let invocation =
            20 + name + 19 + c.text_tokens("key").unwrap() + c.text_tokens("A\nB").unwrap();
        let all = invocation + 20 + name;
        let reply_batch = if model.ends_with("-5-5") {
            3 + 2 * 22 + 2 * name
        } else {
            25 + 2 * 17 - 4 + 2 * name
        };
        assert_eq!(
            actual.breakdown.tools - baseline.breakdown.tools,
            all + reply_batch,
            "{model}"
        );
        assert_eq!(actual.cached_input_tokens, Some(baseline.total + 3 + all));
        let mut earlier = body.clone();
        earlier["messages"][1]["content"][0]["cache_control"] = json!({"type":"ephemeral"});
        earlier["messages"][1]["content"][1]
            .as_object_mut()
            .unwrap()
            .remove("cache_control");
        assert_eq!(
            count(&c, &earlier).cached_input_tokens,
            Some(baseline.total + 3 + invocation)
        );
        let canon = serialized_request(&body);
        let profile = c.profile_request(&canon, None).unwrap();
        // Canonical conversion retains only the first result ID. It
        // cannot establish a complete batch, even in reversed order.
        let mut canonical_breakdown = actual.breakdown.clone();
        canonical_breakdown.tools -= reply_batch;
        assert_eq!(profile.breakdown, canonical_breakdown);
        assert_eq!(profile.sections[1].breakdown.tools, all);
        assert_eq!(profile.sections[2].breakdown.tools, 0);
        assert_eq!(
            profile.sections[2].tokens,
            c.text_tokens("ok").unwrap() + c.text_tokens("done").unwrap()
        );
    }
}
