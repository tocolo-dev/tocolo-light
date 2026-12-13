//! Parallel call frames and matched reply frames have separate boundaries.
use serde_json::{Value, json};
use tocolo::{AnthropicMessages, Counter, Options, Quality, RequestCount};

fn batch(n: usize) -> Value {
    let mut calls = vec![json!({"type": "text", "text": "Checking."})];
    let mut results = Vec::new();
    for i in 0..n {
        let id = format!("ref-{i}");
        let input = if i == 0 {
            json!({})
        } else {
            json!({"key":"v"})
        };
        calls.push(json!({"type":"tool_use","name":"lookup","id":id,"input":input}));
        let content = if i == 0 {
            json!("one")
        } else {
            json!([{"type":"text","text":"two"}])
        };
        results.push(json!({"type":"tool_result","tool_use_id":id,"content":content}));
    }
    json!({
        "tools":[{"name":"lookup","input_schema":{"type":"object"}}],
        "messages":[
            {"role":"user","content":"Look up the values."},
            {"role":"assistant","content":calls},
            {"role":"user","content":results}
        ]
    })
}

fn count(c: &Counter, body: &Value) -> RequestCount {
    let q: AnthropicMessages = serde_json::from_value(body.clone()).unwrap();
    let result = c.anthropic_messages_detailed(&q).unwrap();
    assert_eq!(result.total, result.breakdown.checked_total().unwrap());
    assert_eq!(result.quality, Quality::Estimate);
    assert_eq!(c.anthropic_messages(&q).unwrap().tokens, result.total);
    #[cfg(feature = "cli")]
    {
        let p = c.profile_anthropic(&q, None).unwrap();
        assert_eq!(p.total, result.total);
        assert_eq!(p.breakdown, result.breakdown);
        assert_eq!(
            p.sections.iter().map(|s| s.tokens).sum::<u64>(),
            result.total
        );
    }
    result
}

// Change only a result ID. This leaves the charged assistant calls intact.
fn unmatched(body: &Value) -> Value {
    let mut changed = body.clone();
    changed["messages"][2]["content"][0]["tool_use_id"] = json!("unknown-id");
    changed
}

#[test]
fn complete_text_results_are_charged_once_per_reply_in_any_order() {
    for model in [
        "claude-haiku-4-5",
        "claude-opus-4-5-20251101",
        "claude-opus-4-7",
        "claude-opus-4-8",
        "claude-sonnet-5",
        "claude-opus-5",
        "claude-sonnet-4-5-20250929",
        "claude-sonnet-4-6",
        "claude-opus-4-6",
        "claude-haiku-5-5",
        "claude-sonnet-5-5",
        "claude-opus-5-5",
    ] {
        let c = Counter::new(model, Options::default()).unwrap();
        for n in [2, 3, 4, 5, 16] {
            let mut b = batch(n);
            let unpaired = count(&c, &unmatched(&b));
            let result = count(&c, &b);
            let names = n as u64 * c.text_tokens("lookup").unwrap();
            let expected = if model == "claude-opus-4-7" {
                27 + 22 * n as u64 + names
            } else if !model.contains("-4-") || model == "claude-opus-4-8" {
                3 + 22 * n as u64 + names
            } else {
                25 + 17 + 13 * (n - 1) as u64 + names
            };
            assert_eq!(result.total - unpaired.total, expected);
            b["messages"][2]["content"]
                .as_array_mut()
                .unwrap()
                .reverse();
            assert_eq!(count(&c, &b), result);
            b["messages"][2]["content"]
                .as_array_mut()
                .unwrap()
                .reverse();
            assert_eq!(result.breakdown.tools - unpaired.breakdown.tools, expected);
            for i in 0..n {
                let id = format!("longer-arbitrary-id-{i}");
                b["messages"][1]["content"][1 + i]["id"] = json!(id);
                b["messages"][2]["content"][i]["tool_use_id"] = json!(id);
            }
            assert_eq!(count(&c, &b), result);
            b["messages"][2]["content"]
                .as_array_mut()
                .unwrap()
                .push(json!({"type":"text","text":"Thanks."}));
            assert_eq!(
                count(&c, &b).total,
                result.total + c.text_tokens("Thanks.").unwrap()
            );
        }
    }
}

#[test]
fn wider_objects_charge_each_parameter_once_with_nonnegative_prefixes() {
    for (model, frame) in [("claude-haiku-4-5", 15), ("claude-sonnet-5-5", 19)] {
        let c = Counter::new(model, Options::default()).unwrap();
        for width in [1, 2, 5] {
            let mut b = batch(width);
            let calls = &mut b["messages"][1]["content"];
            for call in &mut calls.as_array_mut().unwrap()[1..] {
                call["input"] = json!({});
            }
            calls[width]["cache_control"] = json!({"type":"ephemeral"});
            let mut previous = count(&c, &b);
            for i in 0..14 {
                let key = format!("field{i}");
                for call in &mut b["messages"][1]["content"].as_array_mut().unwrap()[1..] {
                    call["input"][&key] = json!("blue");
                }
                let current = count(&c, &b);
                let added = frame + c.text_tokens(&key).unwrap() + c.text_tokens("blue").unwrap();
                assert_eq!(
                    current.total,
                    previous.total + width as u64 * added,
                    "{model} {width} {i}"
                );
                let prefix = current.cached_input_tokens.unwrap();
                assert!(prefix > previous.cached_input_tokens.unwrap() && prefix < current.total);
                if width > 1 {
                    // Even wide calls keep the same prefix if a result is missing.
                    assert_eq!(count(&c, &unmatched(&b)).cached_input_tokens, Some(prefix));
                    b["messages"][2]["content"]
                        .as_array_mut()
                        .unwrap()
                        .reverse();
                    assert_eq!(count(&c, &b), current);
                }
                previous = current;
            }
        }
    }
}

#[test]
fn malformed_or_incomplete_results_keep_the_unpaired_count() {
    let c = Counter::new("claude-haiku-4-5", Options::default()).unwrap();
    let fallback = |b: &Value| assert_eq!(count(&c, b), count(&c, &unmatched(b)));
    let mut multiple = batch(5);
    multiple["messages"][2]["content"][1]["content"] =
        json!([{"type":"text","text":"A"},{"type":"text","text":"B"}]);
    assert!(count(&c, &multiple).total > count(&c, &unmatched(&multiple)).total);
    for patch in [
        json!({"is_error":true}),
        json!({"tool_use_id":null}),
        json!({"tool_use_id":"ref-0"}),
        json!({"content":""}),
        json!({"content":[]}),
        json!({"content":[{"type":"document","source":{"type":"text","media_type":"text/plain","data":"Text"}}]}),
    ] {
        let mut b = batch(2);
        b["messages"][2]["content"][1]
            .as_object_mut()
            .unwrap()
            .extend(patch.as_object().unwrap().clone());
        fallback(&b);
    }
    let mut b = batch(2);
    let reply = b["messages"][2]["content"]
        .as_array_mut()
        .unwrap()
        .pop()
        .unwrap();
    fallback(&b);
    b["messages"]
        .as_array_mut()
        .unwrap()
        .push(json!({"role":"user","content":[reply]}));
    fallback(&b);
    let mut b = batch(2);
    b["messages"][1]["content"][2]["id"] = json!("ref-0");
    b["messages"][2]["content"][1]["tool_use_id"] = json!("ref-0");
    fallback(&b);
    for patch in [
        json!({"tool_choice":{"type":"any"}}),
        json!({"tool_choice":{"type":"auto","disable_parallel_tool_use":true}}),
        json!({"thinking":{"type":"enabled","budget_tokens":2048}}),
        json!({"context_management":{"edits":[]}}),
    ] {
        let mut b = batch(2);
        b.as_object_mut()
            .unwrap()
            .extend(patch.as_object().unwrap().clone());
        fallback(&b);
    }
    let other = Counter::new("claude-fable-5-2", Options::default()).unwrap();
    assert_eq!(
        count(&other, &batch(2)),
        count(&other, &unmatched(&batch(2)))
    );
}

#[test]
fn each_cache_marker_covers_only_results_already_seen() {
    let c = Counter::new("claude-sonnet-5-5", Options::default()).unwrap();
    let mut b = batch(2);
    let mark = json!({"type":"ephemeral"});
    let delta = |q: &Value| {
        count(&c, q).cached_input_tokens.unwrap()
            - count(&c, &unmatched(q)).cached_input_tokens.unwrap()
    };
    b["messages"][1]["content"][2]["cache_control"] = mark.clone();
    assert_eq!(delta(&b), 0);
    b["messages"][2]["content"][0]["cache_control"] = mark.clone();
    assert_eq!(delta(&b), 28);
    b["messages"][2]["content"][1]["content"][0]["cache_control"] = mark;
    assert_eq!(delta(&b), 53);
    let result = count(&c, &b);
    assert_eq!(result.cached_input_tokens, Some(result.total));
    let mut followed = b.clone();
    followed["messages"]
        .as_array_mut()
        .unwrap()
        .push(json!({"role":"assistant","content":"The sum is three."}));
    assert_eq!(delta(&followed), 53);
    assert_eq!(
        count(&c, &followed).total - count(&c, &unmatched(&followed)).total,
        53
    );
}

#[test]
fn canonical_form_cannot_prove_the_second_result_id() {
    let c = Counter::new("claude-haiku-4-5", Options::default()).unwrap();
    let b = batch(2);
    let mut broken = b.clone();
    broken["messages"][2]["content"][1]["tool_use_id"] = json!("different");
    let parse = |x: Value| serde_json::from_value::<AnthropicMessages>(x).unwrap();
    let complete = parse(b.clone());
    let canonical = complete.to_canonical().unwrap();
    assert_eq!(canonical, parse(broken.clone()).to_canonical().unwrap());
    let profile = c.profile_request(&canonical, None).unwrap();
    assert_eq!(profile.total, count(&c, &broken).total);
    assert_eq!(profile.total + 57, count(&c, &b).total);
    #[cfg(feature = "cli")]
    {
        let p = c.profile_anthropic(&complete, None).unwrap();
        assert_eq!(p.sections[2].breakdown.tools, 57);
        assert_eq!(
            p.sections[1].breakdown.tools,
            profile.sections[1].breakdown.tools
        );
    }
}

#[test]
fn reversed_different_names_use_the_actual_reply_at_the_breakpoint() {
    let mut b = batch(2);
    let mut other = b["tools"][0].clone();
    other["name"] = json!("lookup_station_by_color");
    b["tools"].as_array_mut().unwrap().push(other);
    b["messages"][1]["content"][2]["name"] = json!("lookup_station_by_color");
    b["messages"][2]["content"]
        .as_array_mut()
        .unwrap()
        .reverse();
    b["messages"][2]["content"][0]["cache_control"] = json!({"type":"ephemeral"});
    for (id, first, last) in [
        ("claude-opus-4-6", 25 + 17 + 7 - 4, 17 + 1),
        ("claude-opus-5-5", 3 + 22 + 9, 22 + 3),
    ] {
        let c = Counter::new(id, Options::default()).unwrap();
        let result = count(&c, &b);
        let fallback = count(&c, &unmatched(&b));
        assert_eq!(
            result.cached_input_tokens.unwrap() - fallback.cached_input_tokens.unwrap(),
            first
        );
        assert_eq!(result.total - fallback.total, first + last);
    }
}
