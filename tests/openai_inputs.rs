#![cfg(feature = "bundled-openai")]

use serde_json::{Value, json};
use tocolo::{ChatRequest, Counter, Options, Quality, RequestCount, ResponsesRequest};

fn responses(id: &str, wire: Value) -> RequestCount {
    let c = Counter::new(id, Options::default()).unwrap();
    let req: ResponsesRequest = serde_json::from_value(wire).unwrap();
    let result = c.openai_responses(&req).unwrap();
    assert_eq!(result.quality, Quality::Estimate);
    #[cfg(feature = "cli")]
    check_profile(&result, c.profile_responses(&req, None).unwrap());
    result
}

#[cfg(feature = "cli")]
fn check_profile(result: &RequestCount, profile: tocolo::RequestProfile) {
    assert_eq!(profile.total, result.total);
    assert_eq!(profile.breakdown, result.breakdown);
    assert_eq!(profile.warnings, result.warnings);
    assert_eq!(
        profile.sections.iter().map(|s| s.tokens).sum::<u64>(),
        result.total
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
            .map(|s| s.breakdown.framing)
            .sum::<u64>(),
        result.breakdown.framing
    );
}

fn chat(id: &str, wire: Value) -> RequestCount {
    let c = Counter::new(id, Options::default()).unwrap();
    let req: ChatRequest = serde_json::from_value(wire).unwrap();
    let result = c.chat_detailed(&req).unwrap();
    assert_eq!(result.quality, Quality::Estimate);
    #[cfg(feature = "cli")]
    check_profile(&result, c.profile_chat(&req, None).unwrap());
    result
}

#[test]
fn wire_decoders_reject_misplaced_context_but_allow_transport_controls() {
    let chat = json!({"messages":[{"role":"user","content":"Hi"}],
        "input":null,"stream":true,"metadata":{"key":"value"}});
    let responses = json!({"input":"Hi","messages":null,"store":false,
        "response_format":null,"text":{"format":{"type":"text"}}});
    assert!(serde_json::from_value::<ChatRequest>(chat.clone()).is_ok());
    assert!(serde_json::from_value::<ResponsesRequest>(responses.clone()).is_ok());
    let shared = [
        "contents",
        "content",
        "system",
        "thread",
        "system_instruction",
        "cachedContent",
        "generationConfig",
        "tool_config",
        "mcp_servers",
    ];
    for key in shared.into_iter().chain([
        "input",
        "instructions",
        "previous_response_id",
        "conversation",
        "prompt",
        "text",
    ]) {
        let mut body = chat.clone();
        body[key] = json!({"format":{"type":"json_schema"}});
        let err = serde_json::from_value::<ChatRequest>(body).unwrap_err();
        assert!(err.to_string().contains(key), "{err}");
    }
    for key in shared
        .into_iter()
        .chain(["messages", "functions", "response_format"])
    {
        let mut body = responses.clone();
        body[key] = json!([{"role":"user","content":"missing"}]);
        let err = serde_json::from_value::<ResponsesRequest>(body).unwrap_err();
        assert!(err.to_string().contains(key), "{err}");
    }
}

#[test]
fn direct_text_joins_parts_only_within_one_message() {
    let id = "gpt-5.6-luna";
    let wire = json!({"input":[{"role":"user","content":[{"type":"input_text","text":"What?"},{"type":"input_text","text":"<file>"}]}]});
    let result = responses(id, wire.clone());
    assert_eq!(result.breakdown.text, 4);
    assert_eq!(result.total, 10);
    assert_eq!(
        responses(id, json!({"input":"Hi","instructions":"Be brief."})).total,
        14
    );
    let turns = json!([{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"},{"role":"user","content":"Why?"}]);
    assert_eq!(responses(id, json!({"input":turns})).total, 20);
    assert_eq!(chat(id, json!({"messages":turns})).total, 20);
    assert_eq!(responses("gpt-5.4-nano", json!({"input":"Hi"})).total, 7);
    for id in ["gpt-6-astra", "gpt-6-sol"] {
        let low = responses(
            id,
            json!({"input":"Hi","instructions":"Be brief.","reasoning":{"effort":"low"}}),
        );
        assert_eq!(low.breakdown.framing, 10);
    }
    let medium = responses(
        "gpt-5.4",
        json!({"input":"Hi","reasoning":{"effort":"medium"}}),
    );
    assert_eq!(medium.total, 7);
    assert!(
        medium
            .warnings
            .iter()
            .any(|s| s == "chat_template_options_not_modeled")
    );
    for alias in ["openai/gpt-5.6-luna", "gpt-5.6-luna-2099-01-01"] {
        assert_eq!(responses(alias, wire.clone()).total, 12);
    }
    let mut alias_body = wire.clone();
    alias_body["model"] = json!("openai/gpt-5.6-luna");
    assert_eq!(responses(id, alias_body).total, 12);
    let c = Counter::new(id, Options::default()).unwrap();
    let req: ResponsesRequest = serde_json::from_value(wire).unwrap();
    assert_eq!(c.openai_responses_with_prior(&req, 25).unwrap().total, 37);
    assert_eq!(
        c.count_request(&req.to_canonical().unwrap()).unwrap().total,
        12
    );
}

fn ping(id: &str) -> Value {
    json!({"input":[{"role":"user","content":"Hi"},
      {"type":"function_call","name":"ping","arguments":"{}","call_id":id},
      {"type":"function_call_output","output":"OK","call_id":id}],
      "tools":[{"type":"function","name":"ping","description":"Ping the server.","strict":false,
      "parameters":{"type":"object","properties":{},"required":[],"additionalProperties":false}}]})
}

#[test]
fn serial_calls_charge_the_qualified_name_twice_and_not_the_id() {
    let id = "gpt-5.6-luna";
    let a = responses(id, ping("call_1"));
    let b = responses(id, ping("call_aH0zpYgYneTz25SR42XPq7Ve"));
    assert_eq!(a, b);
    assert_eq!(a.total, 60);
    let mut first = ping("call_1");
    first["input"].as_array_mut().unwrap().truncate(1);
    let plain = responses(id, first);
    assert_eq!(plain.total, 34);
    assert_eq!(a.total - plain.total, 26);
    let mut twice = ping("call_1");
    let messages = twice["input"].as_array_mut().unwrap();
    messages.push(json!({"role":"assistant","content":"Done."}));
    messages.push(json!({"role":"user","content":"Again"}));
    messages.extend(
        ping("call_2")["input"].as_array().unwrap()[1..]
            .iter()
            .cloned(),
    );
    assert_eq!(responses(id, twice.clone()).total, 99);
    twice["input"][5]["call_id"] = json!("call_1");
    twice["input"][6]["call_id"] = json!("call_1");
    let mut mismatch = ping("call_1");
    mismatch["input"][2]["call_id"] = json!("call_2");
    let mut deferred = ping("call_1");
    deferred["tools"][0]["defer_loading"] = json!(true);
    let mut prior_tool = ping("call_1");
    prior_tool["input"][2]["output"] = json!([{"type":"input_text","text":"OK"}]);
    let mut missing = ping("call_1");
    missing["input"].as_array_mut().unwrap().remove(1);
    let mut commentary = ping("call_1");
    commentary["input"]
        .as_array_mut()
        .unwrap()
        .insert(1, json!({"role":"assistant","content":"Checking."}));
    let mut disabled = ping("call_1");
    disabled["parallel_tool_calls"] = json!(false);
    let mut complex = ping("call_1");
    complex["tools"][0]["parameters"]["properties"] = json!({"query":{"$ref":"#/$defs/Query"}});
    let mut unmatched = ping("call_1");
    unmatched["input"][1]["name"] = json!("missing");
    // Declaration and call accounting are independent. Invalid links
    // retain the serialized IDs, with the same declaration in both paths.
    for body in [twice, mismatch, missing, unmatched] {
        let req: ResponsesRequest = serde_json::from_value(body.clone()).unwrap();
        let c = Counter::new(id, Options::default()).unwrap();
        let mut canonical = req.to_canonical().unwrap();
        canonical.tools.clear();
        let calls = c.count_request(&canonical).unwrap().breakdown.tools;
        assert_eq!(
            responses(id, body).breakdown.tools,
            plain.breakdown.tools + calls
        );
    }
    for body in [prior_tool, commentary, disabled] {
        assert_eq!(responses(id, body).breakdown.tools, a.breakdown.tools);
    }
    for mut body in [complex, deferred] {
        let full = responses(id, body.clone());
        body["input"] = json!("Hi");
        assert_eq!(full.total - responses(id, body).total, 26);
    }
    assert_eq!(responses("openai/gpt-5.6-luna", ping("call_1")).total, 54);
}

#[test]
fn responses_distinguish_namespace_tokens_from_the_call_charge() {
    let id = "gpt-5.6-luna";
    let counter = Counter::new(id, Options::default()).unwrap();
    let mut body = ping("call_1");
    body["tools"][0]["parameters"]["properties"] = json!({
        "name":{"type":"string","description":"Server name."},
        "wait":{"type":"integer","description":"Seconds to wait."}
    });
    body["tools"][0]["parameters"]["required"] = json!(["name"]);
    body["input"][1]["arguments"] = json!(r#"{"name":"test"}"#);
    let mut first = body.clone();
    first["input"] = json!("Hi");
    let rendered = "namespace functions {\n\n// Ping the server.\ntype ping = (_: {\n// Server name.\nname: string,\n// Seconds to wait.\nwait?: number,\n}) => any;\n\n} // namespace functions";
    let declaration = counter.text_tokens(rendered).unwrap() + 9;
    assert_eq!(responses(id, first.clone()).breakdown.tools, declaration);
    // Declaring strict mode with an optional property is outside the
    // supported template, even when every property has a description.
    let mut malformed = first.clone();
    malformed["tools"][0]["strict"] = json!(true);
    let raw: ResponsesRequest = serde_json::from_value(malformed.clone()).unwrap();
    assert_eq!(
        responses(id, malformed).breakdown.tools,
        counter
            .count_request(&raw.to_canonical().unwrap())
            .unwrap()
            .breakdown
            .tools
    );
    let full = responses(id, body);
    assert_eq!(
        full.breakdown.tools,
        declaration
            + 10
            + 2 * counter.text_tokens("functions.ping").unwrap()
            + counter.text_tokens(r#"{"name":"test"}"#).unwrap()
    );
    first["tools"][0]["parameters"]["properties"]["name"] = json!({"type":"string"});
    let req: ResponsesRequest = serde_json::from_value(first.clone()).unwrap();
    let canonical = counter.count_request(&req.to_canonical().unwrap()).unwrap();
    assert_eq!(
        responses(id, first.clone()).breakdown.tools,
        canonical.breakdown.tools
    );
    first["tools"][0]["strict"] = json!(true);
    first["tools"][0]["parameters"]["required"] = json!(["name", "wait"]);
    let strict = responses(id, first.clone());
    assert_eq!(strict.breakdown.framing, 6);
    let req: ResponsesRequest = serde_json::from_value(first).unwrap();
    assert_eq!(
        strict.breakdown.tools,
        counter
            .count_request(&req.to_canonical().unwrap())
            .unwrap()
            .breakdown
            .tools
    );
}

#[test]
fn described_string_arrays_keep_their_item_type() {
    let mut body = ping("call_1");
    body["input"] = json!("Hi");
    body["tools"][0]["parameters"] = json!({"type":"object","additionalProperties":false,"required":["hosts"],
        "properties":{"hosts":{"type":"array","description":"Servers.","items":{"type":"string"}}}});
    let c = Counter::new("gpt-5", Options::default()).unwrap();
    let rendered = "namespace functions {\n\n// Ping the server.\ntype ping = (_: {\n// Servers.\nhosts: string[],\n}) => any;\n\n} // namespace functions";
    let expected = c.text_tokens(rendered).unwrap() + 9;
    for id in ["gpt-5", "gpt-5.4-nano", "gpt-5.6-luna"] {
        assert_eq!(responses(id, body.clone()).breakdown.tools, expected);
    }
    body["tools"][0]["parameters"]["properties"]["hosts"]["items"]["pattern"] = json!("^host");
    let req: ResponsesRequest = serde_json::from_value(body.clone()).unwrap();
    assert_eq!(
        responses("gpt-5", body).breakdown.tools,
        c.count_request(&req.to_canonical().unwrap())
            .unwrap()
            .breakdown
            .tools
    );
}

#[cfg(feature = "cli")]
#[test]
fn profile_attributes_direct_tool_costs_once() {
    let c = Counter::new("gpt-5.6-luna", Options::default()).unwrap();
    let req: ResponsesRequest = serde_json::from_value(ping("call_1")).unwrap();
    let profile = c.profile_responses(&req, None).unwrap();
    let section = |label: &str| {
        profile
            .sections
            .iter()
            .find(|s| s.label == label)
            .unwrap()
            .tokens
    };
    let namespace = c
        .text_tokens("namespace functions {\n\n} // namespace functions")
        .unwrap();
    assert_eq!(section("tool:ping"), 18 - namespace);
    assert_eq!(section("tools_overhead"), 9 + namespace);
    assert_eq!(
        profile
            .sections
            .iter()
            .filter(|s| s.kind == "message")
            .map(|s| s.breakdown.tools)
            .sum::<u64>(),
        10 + 2 * c.text_tokens("functions.ping").unwrap() + c.text_tokens("{}").unwrap()
    );
}

#[test]
fn chat_declarations_have_their_own_overhead() {
    let id = "gpt-5.4";
    let mut body = json!({"messages":[{"role":"user","content":"Hi"}],
        "tools":[{"type":"function","function":{"name":"ping","description":"Ping the server.",
        "parameters":{"type":"object","properties":{},"required":[],"additionalProperties":false}}}]});
    assert_eq!(chat(id, body.clone()).total, 116);
    assert_eq!(chat("openai/gpt-5.4", body.clone()).total, 32);
    body["messages"].as_array_mut().unwrap().extend([
        json!({"role":"assistant","content":null,"tool_calls":[{"type":"function","id":"call_1","function":{"name":"ping","arguments":"{}"}}]}),
        json!({"role":"tool","content":"OK","tool_call_id":"call_1"})]);
    assert_eq!(chat(id, body.clone()).total, 141);
    body["messages"][1]["content"] = json!("");
    assert_eq!(chat(id, body.clone()).total, 141);
    body["messages"][1]["tool_calls"][0]["id"] = json!("call_2");
    // The orphaned ID changes the call estimate but keeps the declaration.
    assert_eq!(chat(id, body).total, 138);
}

#[test]
fn one_function_and_a_strict_format_share_an_instructed_prompt() {
    let id = "gpt-5.6-luna";
    let plain = json!({"instructions":"Reply briefly.",
        "input":[{"role":"user","content":"Check the service."}]});
    let mut tool = plain.clone();
    tool["tools"] = ping("call_1")["tools"].clone();
    tool["tools"][0]["parameters"]["strict"] = json!(true);
    let mut format = plain.clone();
    format["text"] = json!({"format":{"type":"json_schema","name":"status","strict":true,
        "schema":{"type":"object","additionalProperties":false,"required":["up"],
            "properties":{"up":{"type":"boolean"}}}}});
    let mut both = tool.clone();
    both["text"] = format["text"].clone();
    let text = responses(id, plain);
    let function = responses(id, tool);
    let schema = responses(id, format);
    let full = responses(id, both.clone());
    assert_eq!(full.total, function.total + schema.total - text.total);
    assert_eq!(full.breakdown.tools, function.breakdown.tools);
    assert_eq!(
        full.breakdown.response_format,
        schema.breakdown.response_format
    );
    assert_eq!(full.breakdown.framing, text.breakdown.framing);
    for (path, value) in [
        ("/text/format/strict", json!(false)),
        ("/tools/0/strict", json!(true)),
        ("/instructions", Value::Null),
        (
            "/input",
            json!([{"role":"user","content":"A"},{"role":"assistant","content":"B"}]),
        ),
    ] {
        let mut outside = both.clone();
        *outside.pointer_mut(path).unwrap() = value;
        let result = responses(id, outside.clone());
        outside.as_object_mut().unwrap().remove("text");
        let without_schema = responses(id, outside);
        assert_eq!(result.breakdown.tools, function.breakdown.tools, "{path}");
        assert_eq!(
            result.total,
            without_schema.total + result.breakdown.response_format
        );
        if path != "/text/format/strict" {
            assert_eq!(
                result.breakdown.response_format,
                schema.breakdown.response_format
            );
        }
    }
}

#[test]
fn strict_output_schema_follows_required_order_and_retains_string_enums() {
    let id = "gpt-5.6-luna";
    let mut body = json!({"input":"Hi","text":{"format":{"type":"json_schema","name":"response","strict":true,
       "schema":{"type":"object","additionalProperties":false,"required":["name","age"],
       "properties":{"name":{"type":"string"},"age":{"type":"integer"}}}}}});
    let flat = responses(id, body.clone());
    assert_eq!(flat.total, 35);
    assert_eq!(flat.breakdown.response_format, 28);
    body["text"]["format"]["schema"] = json!({"type":"object","additionalProperties":false,
      "required":["result"],"properties":{"result":{"type":"object","required":["verdict","reason"],
      "additionalProperties":false,"properties":{"reason":{"type":"string"},"verdict":{"type":"string","enum":["pass","fail","unknown"]}}}}});
    assert_eq!(responses(id, body.clone()).total, 53);
    let c = Counter::new(id, Options::default()).unwrap();
    for (pointer, field) in [
        ("/text/format/strict", json!(false)),
        ("/text/format/schema/additionalProperties", json!(true)),
        ("/text/format/schema/required", json!([])),
        (
            "/text/format/schema/properties/result/required",
            json!(["reason", "reason"]),
        ),
        (
            "/text/format/schema/properties/result/properties/reason",
            json!({"type":"string","description":"Reason"}),
        ),
    ] {
        let mut invalid = body.clone();
        *invalid.pointer_mut(pointer).unwrap() = field;
        let req: ResponsesRequest = serde_json::from_value(invalid.clone()).unwrap();
        assert_eq!(
            responses(id, invalid).breakdown.response_format,
            c.count_request(&req.to_canonical().unwrap())
                .unwrap()
                .breakdown
                .response_format
        );
    }
}

#[test]
fn computer_estimate_is_limited_to_a_single_bare_declaration() {
    let id = "gpt-5.4-mini";
    let mut body = json!({"input":[{"role":"user","content":"Hi"}],"tools":[{"type":"computer"}],
         "reasoning":{"context":"all_turns"},"tool_choice":"auto"});
    let result = responses(id, body.clone());
    assert_eq!(result.total, 818);
    assert_eq!(result.breakdown.tools, 811);
    assert!(
        result
            .warnings
            .iter()
            .any(|s| s.contains("computer") && !s.contains("omitted"))
    );
    let unknown = responses("gpt-5.6-luna", body.clone());
    assert_eq!(unknown.breakdown.tools, 0);
    assert!(unknown.warnings.iter().any(|w| w.contains("omitted")));
    body["context_management"] = json!([{"type":"compaction","compact_threshold":1000}]);
    let managed = responses(id, body.clone());
    assert_eq!(managed.total, result.total);
    assert!(
        managed
            .warnings
            .iter()
            .any(|s| s == "chat_template_options_not_modeled")
    );
    body["context_management"][0]["type"] = json!("other");
    assert_eq!(responses(id, body.clone()).breakdown.tools, 811);
    body.as_object_mut().unwrap().remove("context_management");
    body["tools"][0]["display_width"] = json!(640);
    let other = responses(id, body);
    assert_eq!(other.breakdown.tools, 0);
    assert!(other.warnings.iter().any(|s| s.contains("omitted")));
}

#[test]
fn initial_computer_cost_composes_with_explicit_functions() {
    let id = "gpt-5.4-mini";
    let regular = ping("unused")["tools"][0].clone();
    let mut body = json!({"input":"Hi","tools":[regular]});
    let base = responses(id, body.clone());
    let computer = json!({"type":"computer"});
    for choice in [
        json!("auto"),
        computer.clone(),
        json!({"type":"allowed_tools","mode":"required","tools":[computer,{"type":"function","name":"ping"}]}),
    ] {
        body["tools"] = json!([computer, regular]);
        body["tool_choice"] = choice;
        let estimated = responses(id, body.clone());
        assert_eq!(estimated.breakdown.tools, base.breakdown.tools + 811);
        assert_eq!(estimated.total, base.total + 811);
        body["tools"] = json!([regular, computer]);
        assert_eq!(responses(id, body.clone()), estimated);
    }
    body["tool_choice"] = json!("auto");
    #[cfg(feature = "cli")]
    {
        let c = Counter::new(id, Options::default()).unwrap();
        let req = serde_json::from_value(body.clone()).unwrap();
        let sections = c.profile_responses(&req, None).unwrap().sections;
        let tokens = |label: &str| sections.iter().find(|s| s.label == label).unwrap().tokens;
        assert_eq!(tokens("tool:computer"), 811);
        assert_eq!(
            tokens("tool:ping") + tokens("tools_overhead"),
            base.breakdown.tools
        );
    }
    body["tools"] = json!([computer, computer]);
    let duplicate = responses(id, body.clone());
    assert_eq!(duplicate.breakdown.tools, 0);
    assert!(duplicate.warnings.iter().any(|w| w.contains("omitted")));
    body["tools"] = json!([computer,{"type":"web_search"},
        {"type":"function","name":"ping","defer_loading":true,"async":true}]);
    let mixed = responses(id, body);
    assert!(mixed.breakdown.tools > 811);
    for warning in [
        "web_search",
        "responses_deferred_tool_not_modeled",
        "responses_async_tool_not_modeled",
    ] {
        assert!(mixed.warnings.iter().any(|w| w.contains(warning)));
    }
    assert!(
        !mixed
            .warnings
            .iter()
            .any(|w| w.contains("computer") && w.contains("omitted"))
    );
}

#[cfg(feature = "image")]
#[test]
fn chat_keeps_the_serial_frame_after_a_result_with_one_inline_image() {
    let image = json!({"type":"image_url","image_url":{"url":
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC"}});
    let request = json!({"messages":[
        {"role":"user","content":"Hi"},
        {"role":"assistant","content":null,"tool_calls":[{"type":"function","id":"call_1",
            "function":{"name":"ping","arguments":"{}"}}]},
        {"role":"tool","content":"OK","tool_call_id":"call_1"},
        {"role":"user","content":[{"type":"text","text":"hel"},image]}],
        "tools":[{"type":"function","function":{"name":"ping","description":"Ping the server.",
            "parameters":{"type":"object","properties":{},"required":[],"additionalProperties":false}}}]});
    for id in ["gpt-5-mini", "gpt-6.1-terra"] {
        let mut body = request.clone();
        let result = chat(id, body.clone());
        assert_eq!(result.total, 148);
        assert_eq!(result.breakdown.images, 2);
        body["messages"][3]["content"]
            .as_array_mut()
            .unwrap()
            .push(json!({"type":"text","text":"lo"}));
        // The image separates the two text runs, even when they would merge.
        assert_eq!(chat(id, body.clone()).total, 149);
        body["messages"][3]["content"][1]["image_url"]["detail"] = json!("high");
        assert_eq!(
            chat(id, body.clone()).breakdown.tools,
            result.breakdown.tools
        );
        body["messages"].as_array_mut().unwrap().extend([
            json!({"role":"assistant","content":"OK"}),
            json!({"role":"user","content":[image, image]}),
        ]);
        let more = chat(id, body);
        assert_eq!(more.breakdown.tools, result.breakdown.tools);
        assert!(more.breakdown.images > result.breakdown.images);
    }
    for id in ["openai/gpt-5-mini", "gpt-5-mini-2025-08-07"] {
        assert_eq!(chat(id, request.clone()).total, 61, "{id}");
    }
}

// These properties compare independent additions. Extending a string can
// legitimately reduce its BPE length.
#[test]
fn function_lists_share_a_frame_across_turns_and_tool_counts() {
    let user = json!({"role":"user","content":"Hi"});
    let turns = json!([user,{"role":"assistant","content":"OK"},{"role":"user","content":"Next"}]);
    for id in ["gpt-5.4", "gpt-6.1-terra", "gpt-6.3-astra"] {
        let mut tools = Vec::new();
        let mut previous = 0;
        for key in ["size", "color", "width", "height"] {
            tools.push(json!({"type":"function","function":{
                "name":format!("get_{key}"), "description":format!("Read the {key}."),
                "parameters":{"type":"object","properties":{},"additionalProperties":false}
            }}));
            let one = chat(id, json!({"messages":[user],"tools":tools}));
            let many = chat(id, json!({"messages":turns,"tools":tools}));
            assert!(one.breakdown.tools > previous, "{id} {key} {one:?}");
            assert_eq!(one.breakdown.tools, many.breakdown.tools, "{id} {key}");
            assert_eq!(one.total + 12, many.total);
            previous = one.breakdown.tools;
        }
        // A declaration with a schema that needs the generic estimator
        // must not switch off the frame of the other functions.
        tools.push(json!({"type":"function","function":{"name":"extra",
            "parameters":{"type":"object","properties":{"data":{"$ref":"#/$defs/Data"}}}}}));
        assert!(
            chat(id, json!({"messages":turns,"tools":tools}))
                .breakdown
                .tools
                > previous
        );
    }
}

#[test]
fn computer_cost_survives_more_turns_and_functions() {
    for id in ["gpt-5.4-mini", "gpt-5.5"] {
        let mut input = vec![json!({"role":"user","content":"Hi"})];
        for _ in 0..3 {
            let mut tools = Vec::new();
            let mut last = 0;
            for n in 0..=4 {
                let base = responses(id, json!({"input":input,"tools":tools}));
                let mut mixed = tools.clone();
                mixed.push(json!({"type":"computer"}));
                let counted = responses(id, json!({"input":input,"tools":mixed}));
                assert_eq!(
                    counted.breakdown.tools,
                    base.breakdown.tools + 811,
                    "{id} {n}"
                );
                assert!(counted.total > last);
                assert!(!counted.warnings.iter().any(|s| s.contains("omitted")));
                last = counted.total;
                let mut function = ping("unused")["tools"][0].clone();
                function["name"] = json!(format!("ping_{n}"));
                tools.push(function);
            }
            input.extend([
                json!({"role":"assistant","content":"OK"}),
                json!({"role":"user","content":"Next"}),
            ]);
        }
    }
}
