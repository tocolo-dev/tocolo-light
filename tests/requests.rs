use serde::Deserialize;
use tocolo::{ChatRequest, Counter, Options};

#[test]
fn request_model_cannot_upgrade_an_unrecognized_snapshot_to_exact() {
    use serde_json::json;
    use tocolo::{Error, Quality};
    let base = Counter::new("gpt-4o", Options::default()).unwrap();
    let snapshot = "gpt-4o-2099-01-01";
    let estimated = Counter::new(snapshot, Options::default()).unwrap();
    let messages = json!([{"role":"user","content":"Hello"}]);
    let chat = |id: &str| serde_json::from_value(json!({"model":id,"messages":messages})).unwrap();
    assert!(base.matches_model("openrouter/openai/gpt-4o"));
    assert!(base.chat(&chat("OPENAI/GPT-4O")).is_ok());
    assert!(!base.matches_model(snapshot));
    assert!(estimated.matches_model(snapshot));
    assert!(!estimated.matches_model("gpt-4o-2099-01-02"));
    assert!(matches!(
        estimated.chat(&chat("gpt-4o-2099-01-02")),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(base.chat(&chat(snapshot)), Err(Error::Invalid(_))));
    let request = serde_json::from_value(json!({"model":snapshot, "input":"Hi"})).unwrap();
    assert!(matches!(
        base.openai_responses(&request),
        Err(Error::Invalid(_))
    ));
    assert_eq!(
        estimated.chat(&chat(snapshot)).unwrap().quality,
        Quality::Estimate
    );
    let claude = Counter::new("claude-sonnet-4-6", Options::default()).unwrap();
    let anthropic = serde_json::from_value(json!({
        "model":"claude-sonnet-4-6-2099-01-01","messages":messages
    }))
    .unwrap();
    assert!(matches!(
        claude.anthropic_messages(&anthropic),
        Err(Error::Invalid(_))
    ));
    let gemini = Counter::new("gemini-embedding-2", Options::default()).unwrap();
    let embed = serde_json::from_value(json!({
        "model":"models/gemini-embedding-2-2099-01-01","content":{"parts":[{"text":"hello"}]}
    }))
    .unwrap();
    assert!(matches!(
        gemini.gemini_request_detailed(&embed),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn explicit_template_controls_warn_but_unrelated_settings_do_not() {
    use serde_json::json;
    use tocolo::{Quality, ResponsesRequest};
    let c = Counter::new("gpt-6.3-astra", Options::default()).unwrap();
    let mut wire = json!({"messages":[{"role":"user","content":"hello"}],
        "temperature":0,"stream":true,"reasoning":null,"chat_template_kwargs":{},"documents":[],
        "parallel_tool_calls":true,"tool_choice":"auto"});
    let plain: ChatRequest = serde_json::from_value(wire.clone()).unwrap();
    assert!(plain.template_options.is_empty());
    let base = c.chat_detailed(&plain).unwrap();
    assert!(
        !base
            .warnings
            .iter()
            .any(|w| w == "chat_template_options_not_modeled")
    );

    for (key, value) in [
        ("chat_template_kwargs", json!({"enable_thinking":false})),
        ("enable_thinking", json!(false)),
        ("chat_template", json!("custom")),
        ("reasoning_effort", json!("low")),
        ("conversational_mode", json!(true)),
        ("thinking_mode", json!(null)),
        ("add_generation_prompt", json!(null)),
        ("skip_reasoning", json!(true)),
        ("force_reasoning", json!(false)),
        ("skip_think", json!(true)),
        ("think_render_option", json!("all")),
        ("date_string", json!("01 Jan 2026")),
        ("current_date", json!("2026-03-01")),
        ("knowledge_cutoff", json!("2026-01")),
        ("model_identity", json!("custom")),
        ("platform_instruction_override", json!("alternate")),
        ("developer_instruction", json!("")),
        ("convert_first_system_msg", json!(false)),
        ("skip_thinking", json!(true)),
        ("grounding", json!("ENABLED")),
        ("documents", json!([{"text":"서울"}])),
        ("provider_system_prompt", json!(true)),
        ("default_system_prompt", json!(false)),
        ("parallel_tool_calls", json!(false)),
        (
            "tool_choice",
            json!({"type":"function","function":{"name":"f"}}),
        ),
        ("function_call", json!("none")),
    ] {
        wire[key] = value.clone();
        let chat: ChatRequest = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(chat.template_options.len(), 1);
        assert!(chat.template_options.contains_key(key));
        assert_eq!(serde_json::to_value(&chat).unwrap()[key], value);
        let result = c.chat_detailed(&chat).unwrap();
        assert_eq!(result.total, base.total);
        assert_eq!(result.quality, Quality::Estimate);
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w == "chat_template_options_not_modeled")
        );
        #[cfg(feature = "cli")]
        assert_eq!(
            c.profile_chat(&chat, None).unwrap().warnings,
            result.warnings
        );
        wire.as_object_mut().unwrap().remove(key);
    }
    let responses: ResponsesRequest = serde_json::from_value(json!({"input":"hello",
        "reasoning":{"effort":"low"}}))
    .unwrap();
    for result in [
        c.openai_responses(&responses).unwrap(),
        c.openai_responses_with_prior(&responses, 9).unwrap(),
    ] {
        assert_eq!(result.quality, Quality::Estimate);
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w == "chat_template_options_not_modeled")
        );
    }
    #[cfg(feature = "cli")]
    assert_eq!(
        c.profile_responses(&responses, None).unwrap().warnings,
        ["chat_template_options_not_modeled"]
    );
}

#[test]
fn responses_reports_unmodeled_async_functions() {
    use serde_json::json;
    use tocolo::{Quality, ResponsesRequest};
    let c = Counter::new("gpt-4o", Options::default()).unwrap();
    for enabled in [false, true] {
        let request: ResponsesRequest = serde_json::from_value(json!({
            "input":"서울",
            "tools":[{"type":"function","name":"read","async":enabled,"parameters":{"type":"object"}}]
        })).unwrap();
        let count = c.openai_responses(&request).unwrap();
        assert_eq!(
            count
                .warnings
                .iter()
                .any(|s| s == "responses_async_tool_not_modeled"),
            enabled
        );
        if enabled {
            assert_eq!(count.quality, Quality::Estimate);
        }
        #[cfg(feature = "cli")]
        assert_eq!(
            c.profile_responses(&request, None).unwrap().warnings,
            count.warnings
        );
    }
}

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
            assert_eq!(count.quality, tocolo::Quality::Estimate);
        }
    }
}

#[test]
#[ignore = "requires the pinned Ergo tokenizer"]
fn checkpoint_and_gateway_chat() {
    let cache = std::path::PathBuf::from(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    let pool = tocolo::CounterPool::new(&cache);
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
                    tocolo::Quality::Exact
                } else {
                    tocolo::Quality::Estimate
                }
            );
        }
    }
}

#[test]
fn canonical_json_never_drops_unrecognized_content() {
    use serde_json::{from_value, json};
    use tocolo::Request;

    let user = json!({"role": "user", "content": [{"type": "text", "text": "hello"}]});
    for (field, request) in [
        (
            "contents",
            json!({"messages":[{"role":"user","contents":user["content"]}]}),
        ),
        (
            "instructions",
            json!({"instructions":"Do not omit", "messages":[user]}),
        ),
        (
            "input_schema",
            json!({"messages":[user], "tools":[{"name":"find","input_schema":{}}]}),
        ),
        (
            "cache_control",
            json!({"messages":[user],"system":[{"type":"text","text":"s","cache_control":{}}]}),
        ),
        (
            "extra",
            json!({"messages":[{"role":"assistant","tool_calls":[{"name":"find","arguments":"{}","extra":1}]}]}),
        ),
    ] {
        let err = from_value::<Request>(request).unwrap_err();
        assert!(err.to_string().contains(field), "{err}");
    }
    let valid = json!({
        "messages":[user,{"role":"assistant","tool_calls":[{"name":"find","arguments":"{}"}]}],
        "tools":[{"name":"find","parameters":{"properties":{"contents":{"type":"string"}}}}]
    });
    let req = from_value::<Request>(valid).unwrap();
    assert_eq!(
        from_value::<Request>(serde_json::to_value(&req).unwrap()).unwrap(),
        req
    );

    // Responses uses a different function shape. Its transport options remain valid.
    let provider = from_value::<tocolo::ResponsesRequest>(json!({
        "input":"hello", "tools":[{"type":"function","name":"find","strict":true,
        "parameters":{"type":"object","properties":{}}}]
    }))
    .unwrap();
    assert_eq!(provider.to_canonical().unwrap().tools[0].name, "find");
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
    let resp: tocolo::ResponsesRequest = serde_json::from_str(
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
#[ignore = "requires the pinned Google SDK tokenizer"]
fn gemini_sdk_complete_requests() {
    #[derive(Deserialize)]
    struct Row {
        request: tocolo::GeminiRequest,
        tokens: u64,
    }
    let examples: Vec<Row> =
        serde_json::from_str(include_str!("fixtures/gemini_chat.json")).unwrap();
    let dir = std::env::var_os("TOCOLO_TEST_CACHE").unwrap();
    let pool = tocolo::CounterPool::new(dir);
    let mut routes = 0;
    for model in tocolo::models().iter().filter(|m| {
        m.artifact.as_deref() == Some("google/gemma_pytorch")
            && m.backend == tocolo::Backend::Reference
    }) {
        let c = pool.open(&model.id, false).unwrap();
        for row in &examples {
            let v = c.gemini_request(&row.request).unwrap();
            assert_eq!(v.tokens, row.tokens);
            assert_eq!(v.quality, tocolo::Quality::Estimate);
        }
        routes += 1;
    }
    assert_eq!(routes, 16);
}

#[test]
fn gemini_distinguishes_local_schema_estimates_from_tool_framing() {
    use serde_json::{from_value, json};
    use tocolo::GeminiRequest;

    let c = Counter::new("gemini-4-argon", Options::default()).unwrap();
    let plain = json!({"contents":[{"parts":[{"text":"hi"}]}]});
    let count = |payload| {
        c.gemini_request_detailed(&from_value(payload).unwrap())
            .unwrap()
    };
    let base = count(plain.clone());
    assert!(base.warnings.is_empty());
    for key in ["toolConfig", "tool_config"] {
        let mut req = plain.clone();
        req[key] = json!({"functionCallingConfig":{"mode":"ANY","allowedFunctionNames":["private_function"]}});
        let result = count(req);
        assert_eq!(result.total, base.total);
        assert_eq!(result.warnings.len(), 1);
        assert!(result.warnings[0].contains("functionDeclarations"));
        assert!(!result.warnings[0].contains("private_function"));
    }
    let req: GeminiRequest = from_value(json!({
        "contents": plain["contents"],
        "tools":[{"functionDeclarations":[{"name":"look_up", "parametersJsonSchema":{"type":"object"}}]}],
        "generationConfig":{"responseJsonSchema":{"type":"object"}}
    })).unwrap();
    let direct = c.gemini_request_detailed(&req).unwrap();
    assert_eq!(
        direct.warnings,
        [
            "gemini_tool_framing_not_counted",
            "gemini_response_schema_estimate"
        ]
    );
    let canonical = c.count_request(&req.to_canonical().unwrap()).unwrap();
    assert_eq!(direct, canonical);
    let history =
        count(json!({"contents":[{"role":"model","parts":[{"functionCall":{"name":"look_up"}}]}]}));
    assert_eq!(history.warnings, ["gemini_tool_framing_not_counted"]);
}

#[test]
fn gemini_text_output_formats_preserve_schema_counts_and_profiles() {
    use serde_json::{Value, json};
    use tocolo::{GeminiRequest, Request};

    let c = Counter::new("gemini-4-argon", Options::default()).unwrap();
    let parse = |config: Value| -> GeminiRequest {
        serde_json::from_value(json!({
            "contents":[{"parts":[{"text":"city"}]}],
            "generationConfig":config,
        }))
        .unwrap()
    };
    let schema = json!({
        "properties":{"city":{"description":"Korean city name"}},
        "required":["city"],
    });
    let format = json!({"text":{"mimeType":"APPLICATION_JSON","schema":schema}});
    let typed = parse(json!({"responseSchema":schema}));
    let expected = c.gemini_request_detailed(&typed).unwrap();
    assert_eq!(expected.warnings, ["gemini_response_schema_estimate"]);
    assert_eq!(
        expected.breakdown.response_format,
        2 * c.text_tokens("city").unwrap() + c.text_tokens("Korean city name").unwrap()
    );
    for config in [
        json!({"responseJsonSchema":schema}),
        json!({"responseFormat":format}),
        json!({"response_format":[{"audio":{}},format]}),
        json!({"responseFormat":[{"text":{"jsonSchema":schema}}]}),
    ] {
        let req = parse(config);
        let count = c.gemini_request_detailed(&req).unwrap();
        assert_eq!(count, expected);
        let canonical = req.to_canonical().unwrap();
        let bytes = serde_json::to_vec(&canonical).unwrap();
        let restored: Request = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(restored.response_format.as_ref(), Some(&schema));
        assert_eq!(c.count_request(&restored).unwrap(), expected);
        #[cfg(feature = "cli")]
        {
            let profile = c.profile_gemini(&req, None).unwrap();
            assert_eq!(profile.total, count.total);
            assert_eq!(profile.breakdown, count.breakdown);
            assert_eq!(profile.warnings, count.warnings);
            let section = profile
                .sections
                .iter()
                .find(|s| s.label == "response_format")
                .unwrap();
            assert_eq!(section.tokens, count.breakdown.response_format);
        }
    }

    let plain = c.gemini_request_detailed(&parse(json!({}))).unwrap();
    for format in [
        json!(null),
        json!([]),
        json!({"text":{"schema":null}}),
        json!([{"text":{"mimeType":"TEXT_PLAIN"}},{"image":{"schema":{"description":"ignored"}}}]),
    ] {
        let req = parse(json!({"responseFormat":format}));
        assert!(req.to_canonical().unwrap().response_format.is_none());
        assert_eq!(c.gemini_request_detailed(&req).unwrap(), plain);
    }
    let empty = parse(json!({"responseFormat":{"text":{"schema":{}}}}));
    let count = c.gemini_request_detailed(&empty).unwrap();
    assert_eq!(count.total, plain.total);
    assert_eq!(count.warnings, ["gemini_response_schema_estimate"]);
}

#[test]
fn claude_single_user_breakdown_matches_the_raw_profile() {
    use tocolo::{Backend, Message, Request, Role, models};
    for model in models()
        .iter()
        .filter(|m| m.backend == Backend::Claude && m.single_user)
    {
        let c = Counter::new(&model.id, Options::default()).unwrap();
        for text in ["a", "  ", "한글\r\n", "fn main() {}\n\n"] {
            let request = Request {
                messages: vec![Message::text(Role::User, text)],
                ..Default::default()
            };
            let result = c.count_request(&request).unwrap();
            let raw = c.text_tokens(text).unwrap();
            assert_eq!(result.breakdown.text, raw, "{}", model.id);
            assert_eq!(result.total, c.user_message(text).unwrap().tokens);
            assert_eq!(result.breakdown.framing, result.total - raw);
        }
    }
}

#[test]
fn anthropic_split_text_and_cache_prefixes_share_one_turn() {
    use serde_json::{Value, json};
    use tocolo::AnthropicMessages;
    let mark = json!({"type":"ephemeral"});
    for model in ["claude-sonnet-4-6", "claude-sonnet-5-5", "claude-haiku-5-5"] {
        let c = Counter::new(model, Options::default()).unwrap();
        let check = |value: &Value| {
            let req: AnthropicMessages = serde_json::from_value(value.clone()).unwrap();
            let direct = c.anthropic_messages_detailed(&req).unwrap();
            let canonical = c.count_request(&req.to_canonical().unwrap()).unwrap();
            assert_eq!(direct.total, canonical.total);
            assert_eq!(direct.breakdown, canonical.breakdown);
            direct
        };
        for (left, right) in [("ᄒ", "ᅡᆫ글을 보여 주세요."), ("Hello\n", "\nworld")] {
            let mut body = json!({"messages":[{"role":"user","content":[
                {"type":"text","text":left},{"type":"text","text":right}
            ]}]});
            let whole = check(&body);
            let combined = format!("{left}{right}");
            assert_eq!(whole.total, c.user_message(&combined).unwrap().tokens);
            assert_eq!(whole.breakdown.text, c.text_tokens(&combined).unwrap());
            assert_eq!(whole.cached_input_tokens, None);
            body["messages"][0]["content"][0]["cache_control"] = mark.clone();
            let first = check(&body);
            assert_eq!(first.total, whole.total);
            assert_eq!(
                first.cached_input_tokens,
                Some(c.user_message(left).unwrap().tokens.min(whole.total))
            );
            body["cache_control"] = mark.clone();
            assert_eq!(check(&body).cached_input_tokens, Some(whole.total));
            body["cache_control"] = Value::Null;
            body["messages"][0]["content"][1]["cache_control"] = mark.clone();
            assert_eq!(check(&body).cached_input_tokens, Some(whole.total));
        }
        let mut body = json!({"system":[{"type":"text","text":"Be concise."}],
            "messages":[{"role":"user","content":"hi"}]});
        let plain = check(&body);
        assert_eq!(
            plain.total,
            c.user_message("hi").unwrap().tokens + c.text_tokens("Be concise.").unwrap() + 1
        );
        body["system"][0]["cache_control"] = mark.clone();
        body["thinking"] = json!({"type":"disabled"});
        let marked = check(&body);
        assert_eq!(marked.total, plain.total);
        assert_eq!(
            marked.cached_input_tokens,
            Some(c.text_tokens("Be concise.").unwrap())
        );
        if model == "claude-sonnet-5-5" {
            body["system"][0]["text"] = json!(" ");
            assert_eq!(check(&body).cached_input_tokens, Some(0));
            body["system"][0]["cache_control"] = Value::Null;
            assert_eq!(check(&body).cached_input_tokens, None);
        }
    }
}

#[test]
fn anthropic_tool_schema_separators_preserve_string_contents() {
    use serde_json::json;
    use tocolo::AnthropicMessages;
    let c = Counter::new("claude-sonnet-5-5", Options::default()).unwrap();
    let count = |description: &str| {
        let req: AnthropicMessages = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"hi"}],
            "tools":[{"name":"lookup","description":description,"input_schema":{
                "type":"object","properties":{"x":{"enum":["a,b:c","\"끝\""]}}
            }}]
        }))
        .unwrap();
        c.anthropic_messages_detailed(&req).unwrap().breakdown.tools
    };
    let rendered = r#"{"properties": {"x": {"enum": ["a,b:c", "\"끝\""]}}, "type": "object"}"#;
    let plain = 286 + 19 + c.text_tokens("lookup").unwrap() + c.text_tokens(rendered).unwrap();
    assert_eq!(count(""), plain);
    assert_eq!(
        count("Look up."),
        plain + 5 + c.text_tokens("Look up.").unwrap()
    );
}

#[test]
fn claude_trim_recounts_haiku_prefill_after_removing_a_tool_pair() {
    use serde_json::json;
    use tocolo::{Request, TrimOptions, TrimStrategy};
    let request: Request = serde_json::from_value(json!({
        "tools":[{"name":"lookup","parameters":{"type":"object"}}],
        "messages":[
            {"role":"user","content":[{"type":"text","text":"yes"}]},
            {"role":"assistant","content":[],"tool_calls":[{"id":"call_1","name":"lookup","arguments":"{}"}]},
            {"role":"tool","tool_call_id":"call_1","content":[{"type":"text","text":"result"}]},
            {"role":"assistant","content":[{"type":"text","text":"yes"}]}
        ]
    })).unwrap();
    let mut compact = request.clone();
    compact.messages.drain(1..3);
    for model in ["claude-haiku-4-5", "claude-haiku-4-5-20251001"] {
        let c = Counter::new(model, Options::default()).unwrap();
        let expected = c.count_request(&compact).unwrap();
        for max_tokens in [expected.total, expected.total + 3] {
            let trimmed = c
                .trim_request(
                    &request,
                    TrimOptions {
                        strategy: TrimStrategy::KeepFirstAndLast,
                        max_tokens,
                        ..Default::default()
                    },
                )
                .unwrap();
            assert_eq!(trimmed.request, compact);
            assert_eq!(trimmed.count, expected);
            assert_eq!(trimmed.dropped_messages, 2);
        }
    }
}

#[cfg(feature = "image")]
#[test]
fn anthropic_simple_image_frame_is_separate_from_patches_and_prefixes() {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use serde_json::{Value, json};
    use tocolo::AnthropicMessages;
    let image = json!({"type":"image","source":{"type":"base64","media_type":"image/png",
        "data":STANDARD.encode(include_bytes!("fixtures/square.png"))}});
    let text = json!({"type":"text","text":"Explain."});
    for (model, base) in [
        ("claude-sonnet-4-20250514", 7),
        ("claude-haiku-4-5", 7),
        ("claude-sonnet-5-5", 8),
    ] {
        let c = Counter::new(model, Options::default()).unwrap();
        let check = |parts: Value, system: Value| {
            let request: AnthropicMessages = serde_json::from_value(json!({
                "system":system,"messages":[{"role":"user","content":parts}]
            }))
            .unwrap();
            let count = c.anthropic_messages_detailed(&request).unwrap();
            let canonical = c.count_request(&request.to_canonical().unwrap()).unwrap();
            assert_eq!(canonical.breakdown, count.breakdown);
            assert_eq!(c.anthropic_messages(&request).unwrap().tokens, count.total);
            count
        };
        let mut marked_text = text.clone();
        marked_text["cache_control"] = json!({"type":"ephemeral"});
        let mut marked_image = image.clone();
        marked_image["cache_control"] = json!({"type":"ephemeral"});
        let caption = c.text_tokens("Explain.").unwrap();
        for (parts, prefix, extra) in [
            (json!([image]), None, 0),
            (json!([marked_text, image]), Some(base + caption), caption),
            (json!([marked_image, text]), Some(base + 3 + 4), caption),
            (
                json!([text, marked_image]),
                Some(base + 3 + 4 + caption),
                caption,
            ),
        ] {
            let result = check(parts, Value::Null);
            assert_eq!(result.breakdown.images, 4);
            assert_eq!(result.breakdown.framing, base + 3);
            assert_eq!(result.total, base + 3 + 4 + extra);
            assert_eq!(result.cached_input_tokens, prefix);
        }
        assert_eq!(
            check(json!([image, image]), Value::Null).breakdown.framing,
            base
        );
        assert_eq!(
            check(json!([image, text]), json!("Be brief."))
                .breakdown
                .framing,
            base
        );
    }
}

#[test]
fn anthropic_rejects_direct_cache_markers_on_ineligible_blocks() {
    use serde_json::json;
    use tocolo::AnthropicMessages;
    let c = Counter::new("claude-sonnet-5-5", Options::default()).unwrap();
    for mut block in [
        json!({"type":"text","text":""}),
        json!({"type":"thinking","thinking":"prior"}),
        json!({"type":"redacted_thinking","data":"prior"}),
    ] {
        let message = |b: &serde_json::Value| {
            serde_json::from_value::<AnthropicMessages>(json!({"messages":[{
                "role":"assistant","content":[b,{"type":"text","text":"Answer."}]
            }]}))
            .unwrap()
        };
        assert!(c.anthropic_messages(&message(&block)).is_ok());
        block["cache_control"] = json!({"type":"ephemeral"});
        let req = message(&block);
        assert!(req.to_canonical().is_err());
        assert!(
            c.anthropic_messages(&req)
                .unwrap_err()
                .to_string()
                .contains("cache_control")
        );
    }
}

#[cfg(feature = "image")]
#[test]
fn claude_trimming_cannot_hide_the_image_frame_with_empty_caption_blocks() {
    use serde_json::json;
    use tocolo::{Request, TrimOptions};
    let c = Counter::new("claude-opus-5-5", Options::default()).unwrap();
    let req: Request = serde_json::from_value(json!({"messages":[{
        "role":"user", "content":[
            {"type":"image_dimensions","width":32,"height":32},
            {"type":"text","text":"hello world"},
            {"type":"text","text":"hello world"}
        ]
    }]}))
    .unwrap();
    let trim = |max_tokens| {
        c.trim_request(
            &req,
            TrimOptions {
                max_tokens,
                truncate_last: true,
                ..Default::default()
            },
        )
    };
    // Eight base tokens plus three framing the image and four patches.
    assert!(trim(12).is_err());
    assert!(trim(14).is_err());
    let trimmed = trim(15).unwrap();
    assert_eq!(trimmed.request.messages[0].content.len(), 1);
    assert_eq!(trimmed.count.total, 15);
    assert_eq!(trimmed.count, c.count_request(&trimmed.request).unwrap());
}

#[test]
fn anthropic_messages_replays_archived_haiku_usage() {
    #[derive(Deserialize)]
    struct Row {
        request: tocolo::AnthropicMessages,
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
    let empty_msgs: tocolo::AnthropicMessages = serde_json::from_str(r#"{"messages":[]}"#).unwrap();
    assert!(fable.anthropic_messages(&empty_msgs).is_err());
}

#[test]
fn anthropic_legacy_and_current_response_formats_count_the_same_schema_once() {
    use serde_json::{Value, json};
    use tocolo::{AnthropicMessages, Error, Quality};

    let c = Counter::new("claude-sonnet-4-6", Options::default()).unwrap();
    let format = json!({
        "type": "json_schema",
        "schema": {"type": "object", "properties": {"answer": {"type": "string"}}, "additionalProperties": false}
    });
    let request = |legacy: &Value, current: &Value| -> AnthropicMessages {
        serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "Hello"}],
            "output_format": legacy,
            "output_config": {"format": current}
        }))
        .unwrap()
    };
    let plain = c
        .anthropic_messages_detailed(&request(&Value::Null, &Value::Null))
        .unwrap();
    assert_eq!(plain.breakdown.response_format, 0);
    assert!(plain.warnings.is_empty());

    let legacy = request(&format, &Value::Null);
    let current = request(&Value::Null, &format);
    let canonical = legacy.to_canonical().unwrap();
    assert_eq!(canonical, current.to_canonical().unwrap());
    assert_eq!(canonical.response_format.as_ref(), Some(&format));
    let result = c.anthropic_messages_detailed(&legacy).unwrap();
    assert_eq!(result, c.anthropic_messages_detailed(&current).unwrap());
    assert_eq!(result, c.count_request(&canonical).unwrap());
    assert_eq!(result.quality, Quality::Estimate);
    assert_eq!(
        result.breakdown.response_format,
        c.text_tokens(&serde_json::to_string_pretty(&format["schema"]).unwrap())
            .unwrap()
            + 81
    );
    assert_eq!(result.total, result.breakdown.total());
    assert_eq!(
        result.warnings,
        ["anthropic_structured_output_instructions_estimated"]
    );

    let generic = json!({"type":"object","properties":{}});
    let fallback = c
        .anthropic_messages_detailed(&request(&generic, &Value::Null))
        .unwrap();
    assert_eq!(
        fallback.breakdown.response_format,
        c.text_tokens(&generic.to_string()).unwrap()
    );
    assert_eq!(
        fallback.warnings,
        ["anthropic_structured_output_instructions_not_counted"]
    );

    let ambiguous = request(&format, &format);
    assert!(matches!(ambiguous.to_canonical(), Err(Error::Invalid(_))));
    assert!(matches!(
        c.anthropic_messages(&ambiguous),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn anthropic_thinking_settings_warn_without_charging_the_output_budget() {
    use serde_json::json;
    let c = Counter::new("claude-sonnet-4-6", Options::default()).unwrap();
    for system in [json!(null), json!("Be concise")] {
        let count = |thinking, effort| {
            let request = serde_json::from_value(json!({
                "messages": [{"role": "user", "content": "Hello"}],
                "system": system,
                "thinking": thinking,
                "output_config": {"effort": effort}
            }))
            .unwrap();
            c.anthropic_messages_detailed(&request).unwrap()
        };
        let plain = count(json!(null), json!(null));
        assert_eq!(count(json!({"type": "disabled"}), json!(null)), plain);
        for (thinking, effort) in [
            (json!({"type": "enabled"}), json!(null)),
            (
                json!({"type": "enabled", "budget_tokens": 512}),
                json!(null),
            ),
            (
                json!({"type": "enabled", "budget_tokens": 2048}),
                json!("high"),
            ),
            (json!({"type": "adaptive"}), json!("medium")),
            (json!(null), json!("high")),
        ] {
            let result = count(thinking, effort);
            assert_eq!(result.total, plain.total);
            assert_eq!(result.breakdown, plain.breakdown);
            assert_eq!(
                result.warnings,
                ["anthropic_thinking_configuration_not_counted"]
            );
        }
    }
}

#[test]
fn anthropic_threads_require_complete_local_history() {
    use serde_json::{Value, json};
    use tocolo::{AnthropicMessages, Error};
    let c = Counter::new("claude-fable-5-2", Options::default()).unwrap();
    let body = |thread: Value| -> AnthropicMessages {
        serde_json::from_value(json!({
            "messages": [{"role":"user", "content":"Continue."}],
            "thread": thread,
        }))
        .unwrap()
    };
    let create = body(json!({"type":"create"}));
    assert_eq!(
        c.anthropic_messages(&create).unwrap(),
        c.anthropic_messages(&body(Value::Null)).unwrap()
    );
    for mode in ["continue", "unknown"] {
        let continuation = body(json!({"type":mode,"previous_message_id":"msg_private"}));
        assert!(!format!("{continuation:?}").contains("msg_private"));
        assert!(matches!(
            continuation.to_canonical(),
            Err(Error::Unsupported(_))
        ));
        let err = c.anthropic_messages_detailed(&continuation).unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)));
        assert!(err.to_string().contains("full conversation"));
        assert!(!err.to_string().contains("msg_private"));
        #[cfg(feature = "cli")]
        assert!(
            Counter::new("gpt-4o", Options::default())
                .unwrap()
                .count_anthropic_for_target(&continuation)
                .is_err()
        );
    }
}

#[test]
fn anthropic_distinguishes_omitted_task_budget_from_prior_thinking() {
    use serde_json::json;
    let c = Counter::new("claude-opus-5-5", Options::default()).unwrap();
    let mut data = json!({"messages":[{"role":"user","content":"Go."}]});
    let count = |data: &serde_json::Value| {
        c.anthropic_messages_detailed(&serde_json::from_value(data.clone()).unwrap())
            .unwrap()
    };
    let plain = count(&data);
    data["output_config"] = json!({"task_budget":{"type":"tokens","total":50000}});
    let configured = count(&data);
    assert_eq!(configured.total, plain.total);
    assert_eq!(configured.warnings, ["anthropic_task_budget_not_counted"]);
    let mut managed = data.clone();
    managed["context_management"] = json!({"edits":[{"type":"clear_tool_uses_20250919"}]});
    let result = count(&managed);
    assert_eq!(result.total, plain.total);
    assert_eq!(
        result.warnings,
        [
            "anthropic_task_budget_not_counted",
            "anthropic_context_management_not_counted",
        ]
    );
    data["messages"] = json!([
        {"role":"user","content":"Help."},
        {"role":"assistant","content":[
            {"type":"thinking","thinking":"Previous thought"},
            {"type":"redacted_thinking","data":"opaque"},
            {"type":"text","text":"Hello"}
        ]},
        {"role":"user","content":"Go."},
    ]);
    assert_eq!(
        count(&data).warnings,
        [
            "anthropic_task_budget_not_counted",
            "anthropic_thinking_history_estimated"
        ]
    );
}

#[test]
fn anthropic_manual_thinking_counts_a_frame_only_for_recorded_profiles() {
    use serde_json::{Value, json};
    use tocolo::{AnthropicMessages, Quality};

    // The published Messages request pair in docs/studies/claude-messages.md.
    let base = json!({"messages":[{"role":"user","content":[
        {"type":"text","text":"Two names for a pet pelican, be brief"}
    ]}]});
    for model in [
        "claude-sonnet-4-5",
        "claude-haiku-4-5-20251001",
        "claude-opus-4-6",
        "claude-sonnet-5-5",
    ] {
        let counter = Counter::new(model, Options::default()).unwrap();
        let count = |data: Value| {
            let request: AnthropicMessages = serde_json::from_value(data).unwrap();
            let result = counter.anthropic_messages_detailed(&request).unwrap();
            assert_eq!(result.quality, Quality::Estimate);
            assert_eq!(
                counter.anthropic_messages(&request).unwrap().tokens,
                result.total
            );
            result
        };
        let plain = count(base.clone());
        for budget in [1024, 2048, 16384] {
            let mut req = base.clone();
            req["thinking"] = json!({"type":"enabled","budget_tokens":budget});
            let estimated = count(req.clone());
            if model == "claude-sonnet-5-5" {
                assert_eq!(estimated.total, plain.total);
                assert_eq!(
                    estimated.warnings,
                    ["anthropic_thinking_configuration_not_counted"]
                );
                req["thinking"] = json!({"type":"between_tools"});
                assert_eq!(count(req), estimated);
                continue;
            }
            if model == "claude-sonnet-4-5" {
                assert_eq!((plain.total, estimated.total), (17, 46));
            }
            assert_eq!(estimated.total, plain.total + 29);
            assert_eq!(estimated.breakdown.text, plain.breakdown.text);
            assert_eq!(estimated.breakdown.framing, plain.breakdown.framing + 29);
            assert_eq!(
                estimated.warnings,
                ["anthropic_manual_thinking_overhead_estimated"]
            );
        }
        for (key, value) in [
            ("system", json!("Be concise.")),
            (
                "tools",
                json!([{"name":"search","input_schema":{"type":"object"}}]),
            ),
            (
                "output_config",
                json!({"format":{"type":"json_schema","schema":{}}}),
            ),
            ("cache_control", json!({"type":"ephemeral"})),
            (
                "messages",
                json!([
                    {"role":"user","content":"a"}, {"role":"assistant","content":"b"},
                    {"role":"user","content":"c"}
                ]),
            ),
        ] {
            let mut req = base.clone();
            req[key] = value;
            let control = count(req.clone());
            req["thinking"] = json!({"type":"enabled","budget_tokens":2048});
            let estimated = count(req);
            if key == "tools" && model != "claude-sonnet-5-5" {
                assert_eq!(estimated.total, control.total + 29, "{model} {key}");
                assert_eq!(estimated.breakdown.framing, control.breakdown.framing + 29);
                assert!(
                    estimated
                        .warnings
                        .iter()
                        .any(|w| w == "anthropic_manual_thinking_overhead_estimated")
                );
                continue;
            }
            assert_eq!(estimated.total, control.total, "{model} {key}");
            assert!(
                estimated
                    .warnings
                    .iter()
                    .any(|w| w == "anthropic_thinking_configuration_not_counted")
            );
        }
    }
}

#[test]
fn anthropic_parallel_tool_setting_is_visible_without_assuming_a_surcharge() {
    use serde_json::json;
    let counter = Counter::new("claude-sonnet-4-6", Options::default()).unwrap();
    for choice in ["auto", "any", "tool"] {
        let mut api = json!({
            "messages":[{"role":"user","content":"Read it."}],
            "tools":[{"name":"read","input_schema":{"type":"object"}}],
            "tool_choice":{"type":choice}
        });
        if choice == "tool" {
            api["tool_choice"]["name"] = json!("read");
        }
        let count = |body| {
            counter
                .anthropic_messages_detailed(&serde_json::from_value(body).unwrap())
                .unwrap()
        };
        let plain = count(api.clone());
        api["tool_choice"]["disable_parallel_tool_use"] = json!(false);
        assert_eq!(count(api.clone()), plain);
        api["tool_choice"]["disable_parallel_tool_use"] = json!(true);
        let serial = count(api.clone());
        assert_eq!(serial.breakdown, plain.breakdown);
        assert_eq!(
            serial.warnings,
            ["anthropic_parallel_tool_use_configuration_not_counted"]
        );
        api["tool_choice"]["disable_parallel_tool_use"] = json!("yes");
        assert!(serde_json::from_value::<tocolo::AnthropicMessages>(api).is_err());
    }
}

#[cfg(feature = "fs")]
#[test]
fn anthropic_tool_prompts_follow_model_and_choice_even_with_shared_tokenizers() {
    use serde_json::{Value, json};
    use tocolo::{AnthropicMessages, CounterPool, Error, Quality};

    let dir = tempfile::tempdir().unwrap();
    let pool = CounterPool::new(dir.path());
    let request = |choice: Value| -> AnthropicMessages {
        serde_json::from_value(json!({
            "messages": [{"role":"user", "content":"Hello"}],
            "tools": [{"name":"search", "input_schema":{"type":"object"}}],
            "tool_choice": choice
        }))
        .unwrap()
    };
    let default = request(Value::Null);
    let forced = request(json!({"type":"tool","name":"search"}));
    let canonical = default.to_canonical().unwrap();
    // Published "Tool use system prompt tokens" table. Adjacent model rows
    // intentionally share text engines, tool definitions and memoized work.
    for (model, normal, required) in [
        ("claude-opus-4-1", 313, Some(315)),
        ("claude-sonnet-4-20250514", 313, Some(315)),
        ("claude-haiku-4-5", 496, Some(588)),
        ("claude-haiku-4-5-20251001", 496, Some(588)),
        ("claude-sonnet-4-5", 496, Some(588)),
        ("claude-sonnet-4-5-20250929", 496, Some(588)),
        ("claude-opus-4-5", 496, Some(588)),
        ("claude-opus-4-5-20251101", 496, Some(588)),
        ("claude-opus-4-6", 497, Some(589)),
        ("anthropic/claude-sonnet-4-6", 497, Some(589)),
        ("claude-opus-4-7", 675, Some(804)),
        ("claude-opus-4-8", 290, Some(410)),
        ("claude-sonnet-5", 354, Some(474)),
        ("claude-opus-5", 286, Some(406)),
        ("claude-haiku-5-5", 286, Some(406)),
        ("claude-opus-5-5", 286, None),
        ("claude-sonnet-5-5", 286, None),
    ] {
        let c = pool.open(model, false).unwrap();
        let definition = if c.text_method() == "ctok_v3_r2" {
            15
        } else {
            19
        };
        let body = definition
            + c.text_tokens("search").unwrap()
            + c.text_tokens(r#"{"type": "object"}"#).unwrap();
        let direct = c.anthropic_messages_detailed(&default).unwrap();
        assert_eq!(direct.quality, Quality::Estimate);
        assert!(direct.warnings.is_empty());
        assert_eq!(direct.breakdown.tools, body + normal, "{model}");
        assert_eq!(direct, c.count_request(&canonical).unwrap());
        for choice in ["none", "auto"] {
            assert_eq!(
                direct,
                c.anthropic_messages_detailed(&request(json!({"type":choice})))
                    .unwrap()
            );
        }
        for (named, payload) in [(true, &forced), (false, &request(json!({"type":"any"})))] {
            let counted = c.anthropic_messages_detailed(payload);
            if let Some(n) = required {
                let selected_name = if named && model.contains("-4-") {
                    2 + c.text_tokens("search").unwrap()
                } else {
                    0
                };
                assert_eq!(
                    counted.unwrap().breakdown.tools,
                    body + n + selected_name,
                    "{model}"
                );
            } else {
                assert!(matches!(counted, Err(Error::Unsupported(_))), "{model}");
            }
        }
        assert_eq!(direct, c.anthropic_messages_detailed(&default).unwrap());
    }
    for model in ["claude-fable-5", "claude-fable-5-1", "claude-fable-5-2"] {
        let c = pool.open(model, false).unwrap();
        let direct = c.anthropic_messages_detailed(&default).unwrap();
        assert_eq!(direct.warnings, ["anthropic_tool_prompt_unpublished"]);
        assert_eq!(direct, c.count_request(&canonical).unwrap());
        if model != "claude-fable-5" {
            assert!(matches!(
                c.anthropic_messages(&forced),
                Err(Error::Unsupported(_))
            ));
        }
    }
}

#[cfg(feature = "image")]
#[test]
fn anthropic_images_respect_model_tiers_and_nested_cache_prefixes() {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use serde_json::json;
    use tocolo::{AnthropicMessages, Detail, Quality};

    // A solid black 1920x1080 lossless WebP. The two visual token totals
    // come from https://platform.claude.com/docs/en/build-with-claude/vision
    let screen = concat!(
        "UklGRngAAABXRUJQVlA4TGwAAAAvf8cNAQcQEf0PCEiS/u8PjOh/xn/+85///Oc///nPf/7zn//85z//",
        "+c9//vOf//znP//5z3/+85///Oc///nPf/7zn//85z//+c9//vOf//znP//5z3/+85///Oc///nPf/7z",
        "n//85z//7wU="
    );
    let icon = STANDARD.encode(include_bytes!("fixtures/square.png"));
    let suffix = "Compare the two icons.";
    let request: AnthropicMessages = serde_json::from_value(json!({
        "tools":[{"name":"lookup_icon","input_schema":{"type":"object","properties":{}}}],
        "messages":[
            {"role":"user","content":[
                {"type":"image","source":{"type":"base64","media_type":"image/webp","data":screen}},
                {"type":"text","text":"Find the toolbar icon."}
            ]},
            {"role":"assistant","content":[
                {"type":"tool_use","id":"call_1","name":"lookup_icon","input":{}}
            ]},
            {"role":"user","content":[
                {"type":"tool_result","tool_use_id":"call_1","cache_control":{"type":"ephemeral"},
                 "content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":icon}}]},
                {"type":"text","text":suffix}
            ]}
        ]
    })).unwrap();
    let bytes = STANDARD.decode(screen).unwrap();
    for (model, screen_tokens) in [
        ("claude-sonnet-4-6", 1560),
        ("claude-opus-4-7", 2691),
        ("claude-opus-5-5", 2691),
        ("claude-sonnet-5-5", 2691),
        ("claude-haiku-5-5", 2691),
        ("claude-fable-5-2", 2691),
    ] {
        let c = Counter::new(model, Options::default()).unwrap();
        let image = c.image_bytes(&bytes, Detail::Auto).unwrap();
        assert_eq!(image.quality, Quality::Formula);
        assert_eq!(image.tokens, screen_tokens, "{model}");
        let count = c.anthropic_messages_detailed(&request).unwrap();
        assert_eq!(count.quality, Quality::Estimate);
        // The nested 32x32 icon costs four 28px patches on either tier.
        assert_eq!(count.breakdown.images, screen_tokens + 4, "{model}");
        assert_eq!(count.total, count.breakdown.checked_total().unwrap());
        assert_eq!(
            count.cached_input_tokens,
            Some(count.total - c.text_tokens(suffix).unwrap()),
            "{model}"
        );
    }
}

#[test]
fn anthropic_tool_prompt_is_counted_once_before_the_cache_breakpoint() {
    use serde_json::{Value, json};
    use tocolo::{AnthropicMessages, Error, TrimOptions};
    let c = Counter::new("claude-sonnet-4-6", Options::default()).unwrap();
    let payload = |tools: Value, choice: Value| -> AnthropicMessages {
        serde_json::from_value(json!({
            "messages":[{"role":"user","content":"Hello"}],
            "tools": tools, "tool_choice": choice,
        }))
        .unwrap()
    };
    let named = json!({"type":"tool","name":"lookup"});
    let tool = json!({"name":"lookup","input_schema":{"type":"object"}});
    let next = json!({"name":"details","input_schema":{"type":"object"}});
    let mut cached = tool.clone();
    cached["cache_control"] = json!({"type":"ephemeral"});
    let count = |tools, choice| {
        c.anthropic_messages_detailed(&payload(tools, choice))
            .unwrap()
    };
    let prefix = count(json!([tool]), named.clone());
    let paired = count(json!([cached, next]), named.clone());
    assert_eq!(
        paired.cached_input_tokens,
        Some(count(json!([tool]), Value::Null).breakdown.tools)
    );
    let suffix = count(json!([next]), Value::Null);
    assert_eq!(
        paired.breakdown.tools,
        prefix.breakdown.tools + suffix.breakdown.tools - 497
    );
    assert_eq!(
        paired.total,
        count(json!([tool, next]), named.clone()).total
    );
    let automatic = count(json!([cached, next]), Value::Null);
    let named_delta = 589 - 497 + 2 + c.text_tokens("lookup").unwrap();
    assert_eq!(paired.total - automatic.total, named_delta);
    assert_eq!(paired.cached_input_tokens, automatic.cached_input_tokens);
    // By the end of the first message the selection has entered the prefix.
    let mut end = json!({
        "messages":[{"role":"user","content":[
            {"type":"text","text":"Hello","cache_control":{"type":"ephemeral"}}
        ]}],
        "tools":[tool,next], "tool_choice":named,
    });
    let marked = |body: &Value| {
        c.anthropic_messages_detailed(&serde_json::from_value(body.clone()).unwrap())
            .unwrap()
    };
    assert_eq!(marked(&end).cached_input_tokens, Some(paired.total));
    end["tool_choice"] = Value::Null;
    assert_eq!(marked(&end).cached_input_tokens, Some(automatic.total));
    let canonical = payload(json!([cached, next]), Value::Null)
        .to_canonical()
        .unwrap();
    let trim = |max_tokens| {
        c.trim_request(
            &canonical,
            TrimOptions {
                max_tokens,
                ..Default::default()
            },
        )
    };
    assert_eq!(trim(automatic.total).unwrap().count.total, automatic.total);
    assert!(trim(automatic.total - 1).is_err());

    let empty = count(json!([]), json!({"type":"none"}));
    assert_eq!(empty.breakdown.tools, 0);
    assert!(empty.warnings.is_empty());
    for invalid in [
        payload(json!([]), json!({"type":"any"})),
        payload(json!([{"name":"other"}]), named),
        serde_json::from_value(json!({
            "messages":[{"role":"user","content":"Hi"}], "tools":[tool],
            "tool_choice":{"type":"any"},"thinking":{"type":"enabled","budget_tokens":1024}
        }))
        .unwrap(),
    ] {
        assert!(matches!(invalid.to_canonical(), Err(Error::Invalid(_))));
        assert!(matches!(
            c.anthropic_messages(&invalid),
            Err(Error::Invalid(_))
        ));
    }
}

#[test]
fn anthropic_message_cache_prefix_includes_the_output_schema_once() {
    use serde_json::json;
    use tocolo::AnthropicMessages;

    let c = Counter::new("claude-sonnet-4-6", Options::default()).unwrap();
    let marker = json!({"type":"ephemeral"});
    let mut body = json!({
        "messages":[{"role":"user","content":[{"type":"text","text":"Hi"}]}],
        "tools":[{"name":"lookup","input_schema":{"type":"object"},"cache_control":marker}],
        "output_config":{"format":{"type":"json_schema","schema":{"type":"object"}}}
    });
    let count = |value: &serde_json::Value| {
        let request: AnthropicMessages = serde_json::from_value(value.clone()).unwrap();
        c.anthropic_messages_detailed(&request).unwrap()
    };
    let tool = count(&body);
    assert!(tool.breakdown.response_format > 0);
    assert_eq!(tool.cached_input_tokens, Some(tool.breakdown.tools));
    body["cache_control"] = marker.clone();
    let automatic = count(&body);
    assert_eq!(automatic.total, tool.total);
    assert_eq!(automatic.cached_input_tokens, Some(automatic.total));
    body["messages"][0]["content"][0]["cache_control"] = marker;
    assert_eq!(count(&body), automatic);
    body.as_object_mut().unwrap().remove("cache_control");
    assert_eq!(count(&body), automatic);
    body["messages"][0]["content"]
        .as_array_mut()
        .unwrap()
        .push(json!({"type":"text","text":"suffix"}));
    let longer = count(&body);
    assert!(longer.total > automatic.total);
    assert_eq!(longer.cached_input_tokens, automatic.cached_input_tokens);
}

#[test]
fn anthropic_tool_examples_follow_their_tool_and_cache_prefix() {
    use serde_json::{Value, json};
    use tocolo::{AnthropicMessages, Quality};

    let c = Counter::new("claude-sonnet-4-6", Options::default()).unwrap();
    let request = |examples: Value, suffix: Value| {
        serde_json::from_value::<AnthropicMessages>(json!({
            "messages": [{"role":"user","content":"Hello"}],
            "tools":[
                {"name":"search", "cache_control":{"type":"ephemeral"},
                 "input_schema":{"type":"object"}, "input_examples":examples},
                {"name":"detail","input_examples":suffix}
            ]
        }))
    };
    let count = |payload: &AnthropicMessages| c.anthropic_messages_detailed(payload).unwrap();
    let plain = count(&request(Value::Null, Value::Null).unwrap());
    assert!(plain.warnings.is_empty());
    assert_eq!(plain, count(&request(json!([]), json!([])).unwrap()));
    for bad in [
        json!({}),
        json!("text"),
        json!([null]),
        json!([{}, 1]),
        json!([[]]),
    ] {
        assert!(request(bad, Value::Null).is_err());
    }
    let a = json!([{"q":"한글 \u{0}","options":{"page":2}},{}]);
    let b = json!([{"id":13}]);
    let ta = c.text_tokens(&a.to_string()).unwrap();
    let tb = c.text_tokens(&b.to_string()).unwrap();
    let payload = request(a.clone(), b.clone()).unwrap();
    let expected = count(&payload);
    assert_eq!(expected.quality, Quality::Estimate);
    assert_eq!(
        expected.warnings,
        ["anthropic_tool_examples_format_estimated"]
    );
    assert_eq!(expected.total - plain.total, ta + tb);
    assert_eq!(expected.breakdown.tools - plain.breakdown.tools, ta + tb);
    let prefix = plain.cached_input_tokens.unwrap();
    assert_eq!(expected.cached_input_tokens, Some(prefix + ta));
    // Reuse the same names and schemas with different examples on a warm cache.
    let swapped = count(&request(b, a).unwrap());
    assert_eq!(swapped.cached_input_tokens, Some(prefix + tb));
    assert_eq!(count(&payload), expected);
    assert_eq!(count(&request(json!([]), Value::Null).unwrap()), plain);
    assert_eq!(
        c.count_request(&payload.to_canonical().unwrap())
            .unwrap()
            .total,
        plain.total
    );

    #[cfg(feature = "cli")]
    {
        let profile = c.profile_anthropic(&payload, None).unwrap();
        let section = |label| {
            profile
                .sections
                .iter()
                .find(|s| s.label == label)
                .unwrap()
                .tokens
        };
        assert_eq!(profile.total, expected.total);
        assert_eq!(section("tools_overhead"), 497);
        assert_eq!(section("tool:search") + 497, prefix + ta);
        assert_eq!(
            section("tool:detail") + prefix + ta,
            expected.breakdown.tools
        );
        let target = Counter::new("gpt-4o", Options::default()).unwrap();
        let translated = target.count_anthropic_for_target(&payload).unwrap();
        assert_eq!(translated.quality, Quality::Estimate);
        assert!(
            translated
                .warnings
                .iter()
                .any(|w| w == "anthropic_tool_examples_not_counted")
        );
    }
}

#[test]
fn haiku_prefill_continues_the_open_assistant_turn() {
    use serde_json::json;
    use tocolo::{AnthropicMessages, Quality};

    let c = Counter::new("claude-haiku-4-5", Options::default()).unwrap();
    let user = json!({"role":"user","content":"Complete the story"});
    let assistant = |content| json!({"role":"assistant", "content":content});
    for content in [
        json!("Once upon"),
        json!([{"type":"text","text":"Once upon"}]),
    ] {
        let req: AnthropicMessages = serde_json::from_value(json!({
            "messages":[user, assistant(content)]
        }))
        .unwrap();
        let direct = c.anthropic_messages_detailed(&req).unwrap();
        let canonical = c.count_request(&req.to_canonical().unwrap()).unwrap();
        assert_eq!(direct.total, canonical.total);
        assert_eq!(direct.quality, Quality::Estimate);
        assert_eq!(direct.breakdown.framing, 7);
        assert_eq!(
            direct.total,
            c.user_message("Complete the story").unwrap().tokens
                + c.text_tokens("Once upon").unwrap()
        );
    }
    for (messages, framing) in [
        (json!([user, assistant(json!("Once upon")), user]), 13),
        (
            json!([
                user,
                assistant(json!([{"type":"tool_use","name":"lookup","id":"a","input":{}}]))
            ]),
            10,
        ),
    ] {
        let req: AnthropicMessages = serde_json::from_value(json!({"messages":messages})).unwrap();
        assert_eq!(
            c.anthropic_messages_detailed(&req)
                .unwrap()
                .breakdown
                .framing,
            framing
        );
        assert_eq!(
            c.count_request(&req.to_canonical().unwrap())
                .unwrap()
                .breakdown
                .framing,
            framing
        );
    }
}

#[test]
fn profile_request_multi_tool_attribution_and_emoji_chunk_edge_case() {
    use tocolo::{ContentPart, Message, Request, Role, ToolDefinition};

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
            tocolo::ChunkOptions {
                max_tokens: 1,
                overlap_tokens: 0,
                boundary: tocolo::ChunkBoundary::Token,
            },
        ),
        Err(tocolo::Error::Invalid(_))
    ));
    let chunks = c
        .chunk_with(
            &emojis,
            tocolo::ChunkOptions {
                max_tokens: 6,
                overlap_tokens: 0,
                boundary: tocolo::ChunkBoundary::Token,
            },
        )
        .unwrap();
    let joined: String = chunks.iter().map(|ch| ch.text).collect();
    assert_eq!(joined, emojis);
}

#[test]
fn request_adapters_trim_profile_and_pricing_invariants() {
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    let claude = Counter::new("claude-sonnet-4-6", Options::default()).unwrap();

    // 1. C5: Gemini multi-key Part payloads (thought, thoughtSignature, function role, null args).
    let gem_req: tocolo::GeminiRequest = serde_json::from_str(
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
    let anth_req: tocolo::AnthropicMessages = serde_json::from_str(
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
    let anth_trim_req = tocolo::Request {
        system: Some(vec![tocolo::ContentPart::Text {
            text: "Be concise.".into(),
        }]),
        messages: vec![
            tocolo::Message::text(tocolo::Role::User, "First question"),
            tocolo::Message {
                role: tocolo::Role::Assistant,
                name: None,
                content: Vec::new(),
                tool_calls: vec![tocolo::ToolCall {
                    id: Some("tu_1".into()),
                    name: "search".into(),
                    arguments: r#"{"query":"a very long query repeated many times for trimming"}"#
                        .into(),
                }],
                tool_call_id: None,
                reasoning_content: None,
            },
            tocolo::Message {
                role: tocolo::Role::User,
                name: None,
                content: vec![tocolo::ContentPart::Text {
                    text: "Tool output payload ".repeat(12),
                }],
                tool_calls: Vec::new(),
                tool_call_id: Some("tu_1".into()),
                reasoning_content: None,
            },
            tocolo::Message::text(tocolo::Role::User, "Final short question?"),
        ],
        tools: Vec::new(),
        response_format: None,
    };
    let full = claude.count_request(&anth_trim_req).unwrap().total;
    let trimmed = claude
        .trim_request(
            &anth_trim_req,
            tocolo::TrimOptions {
                max_tokens: full - 10,
                reserved_output: 0,
                strategy: tocolo::TrimStrategy::DropOldest,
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
    let named_claude_req = tocolo::Request {
        system: None,
        messages: vec![tocolo::Message {
            role: tocolo::Role::User,
            name: Some("very_long_username_that_claude_ignores_completely".into()),
            content: vec![tocolo::ContentPart::Text { text: "hi".into() }],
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
    let nullable_chat: tocolo::ChatRequest = serde_json::from_str(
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
    let plain_chat: tocolo::ChatRequest = serde_json::from_str(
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
    let empty_resp: tocolo::ResponsesRequest = serde_json::from_str(r#"{"input":[]}"#).unwrap();
    assert!(gpt.openai_responses(&empty_resp).is_err());
    let builtin_resp: tocolo::ResponsesRequest =
        serde_json::from_str(r#"{"input":"hello","tools":[{"type":"web_search"}]}"#).unwrap();
    assert!(
        !gpt.openai_responses(&builtin_resp)
            .unwrap()
            .warnings
            .is_empty()
    );

    // 7. H12: PriceSheet batch_discount_bps = 0 does not claim "batch", and audio-only usage does not claim "long_context".
    let sheet = tocolo::PriceSheet::empty("test").with_model(
        "gpt-4o",
        tocolo::Rates {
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
            &tocolo::Usage {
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
            &tocolo::Usage {
                input_audio: 500,
                ..Default::default()
            },
            Some(&sheet),
        )
        .unwrap();
    assert_eq!(est_audio_only.tier, "standard");
}

#[test]
fn requests_media_pricing_and_pool_invariants() {
    use base64::Engine as _;
    use tocolo::Detail;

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
        gem.wav_bytes(&wav64, tocolo::AudioDirection::Input)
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
        gem.audio_bytes(&bad_ogg, tocolo::AudioDirection::Input, true)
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
        .audio_bytes(&stacked_mp3, tocolo::AudioDirection::Input, true)
        .unwrap();
    assert!(mp3_cnt.tokens > 0);
    let tmp = tempfile::tempdir().unwrap();
    let mp3_file = tmp.path().join("stacked.mp3");
    std::fs::write(&mp3_file, &stacked_mp3).unwrap();
    assert_eq!(
        gem.audio_file(&mp3_file, tocolo::AudioDirection::Input, true)
            .unwrap()
            .tokens,
        mp3_cnt.tokens
    );

    // 3. H10/L1: Pricing alias lookup, batch+long_context consistency, and merged tiers + long_context_threshold.
    let alias_sheet = tocolo::PriceSheet::from_json(
        r#"{"source":"custom","models":{"openai/gpt-4o":{"input":1000000,"output":2000000,"batch_input":500000,"batch_output":1000000,"long_context_threshold":1000,"long_input":2000000}}}"#,
    )
    .unwrap();
    let est_alias = gpt
        .estimate_cost(
            &tocolo::Usage {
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
            &tocolo::Usage {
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
    assert!(tocolo::model("cloudflare/moonshotai/kimi-k3.1-pro").is_some());
    assert!(tocolo::model("gpt-4o-0000-99-99").is_none());
    assert!(tocolo::model("gpt-4o-99999999").is_none());

    // 5. M8: CounterPool preload validates upfront without partial loads.
    let pool = tocolo::CounterPool::new(tmp.path());
    assert!(
        pool.preload(&["gpt-4o", "nonexistent-model-xyz"], false)
            .is_err()
    );
    assert_eq!(pool.len(), 0);

    // 6. H1/H2/M4: profile_request tool preamble stays out of framing, overflow-free huge Video cost, clamped breakdown invariant.
    let claude_tool_req = tocolo::Request {
        system: None,
        messages: vec![tocolo::Message::text(tocolo::Role::User, "hi")],
        tools: vec![tocolo::ToolDefinition {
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
        "Anthropic tool preamble must not leak into framing: {framing_sec:?}"
    );
    assert!(
        claude_prof
            .sections
            .iter()
            .any(|s| s.label == "tools_overhead" && s.kind == "tool" && s.tokens == 497)
    );
    for sec in &claude_prof.sections {
        assert_eq!(sec.breakdown.total(), sec.tokens);
    }

    let huge_video_req = tocolo::Request {
        system: None,
        messages: vec![tocolo::Message {
            role: tocolo::Role::User,
            name: None,
            content: vec![tocolo::ContentPart::Video {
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
    let multi_part_claude = tocolo::Request {
        system: None,
        messages: vec![tocolo::Message {
            role: tocolo::Role::User,
            name: None,
            content: vec![
                tocolo::ContentPart::Text {
                    text: "hello ".into(),
                },
                tocolo::ContentPart::Text {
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
            tocolo::TrimOptions {
                max_tokens: 15,
                reserved_output: 0,
                strategy: tocolo::TrimStrategy::DropOldest,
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

    let multi_tool_final = tocolo::Request {
        system: None,
        messages: vec![
            tocolo::Message {
                role: tocolo::Role::Assistant,
                name: None,
                content: Vec::new(),
                tool_calls: vec![
                    tocolo::ToolCall {
                        id: Some("c1".into()),
                        name: "fetch".into(),
                        arguments: "{}".into(),
                    },
                    tocolo::ToolCall {
                        id: Some("c2".into()),
                        name: "ping".into(),
                        arguments: "{}".into(),
                    },
                ],
                tool_call_id: None,
                reasoning_content: None,
            },
            tocolo::Message {
                role: tocolo::Role::Tool,
                name: None,
                content: vec![tocolo::ContentPart::Text {
                    text: "payload ".repeat(200),
                }],
                tool_calls: Vec::new(),
                tool_call_id: Some("c1".into()),
                reasoning_content: None,
            },
            tocolo::Message {
                role: tocolo::Role::Tool,
                name: None,
                content: vec![tocolo::ContentPart::Text { text: "ok".into() }],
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
            tocolo::TrimOptions {
                max_tokens: 80,
                reserved_output: 0,
                strategy: tocolo::TrimStrategy::DropOldest,
                preserve_tool_pairs: true,
                truncate_last: true,
            },
        )
        .unwrap();
    assert!(trimmed_multi.truncated_last);
    assert!(trimmed_multi.count.total <= 80);

    // 8. H5/L5: Anthropic nested cache_control stops at sub-block, rejects false cache_control, accepts null tools & MIME params.
    let nested_cc: tocolo::AnthropicMessages = serde_json::from_str(&format!(
        r#"{{"tools": null, "messages":[{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"t1","content":[{{"type":"text","text":"short","cache_control":{{"type":"ephemeral"}}}},{{"type":"text","text":"{}"}}]}}]}}]}}"#,
        "uncached ".repeat(500)
    ))
    .unwrap();
    let ncc = claude.anthropic_messages_detailed(&nested_cc).unwrap();
    assert!(
        ncc.cached_input_tokens.unwrap() < 50 && ncc.total > 400,
        "trailing uncached sibling must not be counted as cached: {ncc:?}"
    );
    let false_cc: tocolo::AnthropicMessages = serde_json::from_str(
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
    let legacy_chat: tocolo::ChatRequest = serde_json::from_str(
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
    let stereo_chat: tocolo::ChatRequest = serde_json::from_str(&format!(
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
    let stereo_gem: tocolo::GeminiRequest = serde_json::from_str(&format!(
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
    let bad_schema_type: tocolo::ChatRequest = serde_json::from_str(
        r#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":["string","null"]}}}]}"#,
    )
    .unwrap();
    assert!(gpt.chat(&bad_schema_type).is_err());
    let bad_schema_req: tocolo::ChatRequest = serde_json::from_str(
        r#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","required":["missing"]}}}]}"#,
    )
    .unwrap();
    assert!(gpt.chat(&bad_schema_req).is_err());
    let bad_resp_kind: tocolo::ResponsesRequest =
        serde_json::from_str(r#"{"input":[{"type":"bogus","output":"x"}]}"#).unwrap();
    assert!(gpt.openai_responses(&bad_resp_kind).is_err());
    let missing_fn_name: tocolo::ResponsesRequest =
        serde_json::from_str(r#"{"input":"hi","tools":[{"type":"function"}]}"#).unwrap();
    assert!(gpt.openai_responses(&missing_fn_name).is_err());

    for tool in [
        serde_json::json!(1),
        serde_json::json!({"name":"x"}),
        serde_json::json!({"type":"  "}),
        serde_json::json!({"type":"function","name":" "}),
        serde_json::json!({"type":"function","name":"x","description":7}),
        serde_json::json!({"type":"function","name":"x","parameters":[]}),
    ] {
        let mut req = missing_fn_name.clone();
        req.tools = vec![tool];
        assert!(matches!(
            gpt.openai_responses(&req),
            Err(tocolo::Error::Invalid(_))
        ));
    }

    // Gemini numeric enum & *JsonSchema & OpenAI-shaped response_format unwrap.
    let gem_json_schema: tocolo::GeminiRequest = serde_json::from_str(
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
fn api_trim_request_and_halo_invariants() {
    use std::collections::HashSet;
    use tocolo::request::openai::{ChatMessage, ChatRequest, ResponsesRequest};
    use tocolo::{
        AnthropicMessages, AudioDirection, Backend, Batch, BatchOrder, BatchPlanner, Calibration,
        ChunkBoundary, ChunkOptions, CompareOptions, ContentPart, ContextCheck, ContextTier,
        CostEstimate, CustomFormat, Detail, Error, GeminiRequest, Message, ModelComparison,
        ModelLimits, Options, PdfCount, PriceSheet, Quality, Request, RequestProfile, Role,
        SampleOptions, SampledContextCheck, SectionProfile, SpecialTokens, ToolCall,
        ToolDefinition, TrimOptions, TrimStrategy, Usage, compare_text,
    };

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
        .image_file("/nonexistent-tocolo-path-12345.png", Detail::Auto)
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
fn remote_context_references_rejected_offline_and_gemini_schema_matches_sdk() {
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    for payload in [
        r#"{"input":"Continue.","previous_response_id":"resp_123"}"#,
        r#"{"input":"Continue.","conversation":"conv_123"}"#,
        r#"{"input":"Continue.","conversation":{"id":"conv_123"}}"#,
        r#"{"input":"Continue.","prompt":{"id":"pmpt_123","version":"1"}}"#,
        r#"{"input":[{"role":"user","content":"Continue."}],"previous_response_id":"resp_456"}"#,
    ] {
        let req: tocolo::ResponsesRequest = serde_json::from_str(payload).unwrap();
        assert!(
            matches!(
                gpt.openai_responses(&req),
                Err(tocolo::Error::Unsupported(_))
            ),
            "expected Unsupported for {payload}"
        );
        assert!(
            matches!(req.to_canonical(), Err(tocolo::Error::Unsupported(_))),
            "expected Unsupported in to_canonical for {payload}"
        );
    }
    // Explicit null remote-context fields remain valid local requests.
    let ok_resp: tocolo::ResponsesRequest = serde_json::from_str(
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
        let req: tocolo::GeminiRequest = serde_json::from_str(payload).unwrap();
        assert!(matches!(
            req.to_canonical(),
            Err(tocolo::Error::Unsupported(_))
        ));
        assert!(matches!(
            gem.gemini_request_detailed(&req),
            Err(tocolo::Error::Unsupported(_))
        ));
    }
    // Explicit null fileData and null cachedContent do not trigger false rejection.
    let ok_gem: tocolo::GeminiRequest = serde_json::from_str(
        r#"{"cachedContent":null,"contents":[{"role":"user","parts":[{"text":"hi","fileData":null}]}]}"#,
    )
    .unwrap();
    assert!(ok_gem.to_canonical().is_ok());

    // Gemini schema parity: `title` and `propertyOrdering` must NOT inflate token count
    // (matches pinned `google/genai/local_tokenizer.py@d4c3c9ef`).
    let without_meta: tocolo::GeminiRequest = serde_json::from_str(
        r#"{
            "contents":[{"role":"user","parts":[{"text":"hello world"}]}],
            "generationConfig":{"responseSchema":{"type":"OBJECT","properties":{"ville":{"type":"STRING"},"days":{"type":"ARRAY"}},"required":["ville"]}}
        }"#,
    )
    .unwrap();
    let with_meta: tocolo::GeminiRequest = serde_json::from_str(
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
fn requests_keep_independent_acoustic_units_out_of_context_totals() {
    use tocolo::{AudioDirection, ContentPart, Error, Message, Request, Role};

    let clip = |rate| Request {
        messages: vec![Message {
            role: Role::User,
            content: vec![ContentPart::AudioFrames {
                frames: u64::from(rate),
                sample_rate: rate,
            }],
            ..Default::default()
        }],
        ..Default::default()
    };
    for (id, rate) in [
        ("openai/whisper-large-v3", 16_000),
        ("nvidia/parakeet-tdt-0.6b-v3", 16_000),
        ("CohereLabs/cohere-transcribe-03-2026", 16_000),
        ("nvidia/canary-1b-v2", 16_000),
        ("nvidia/nemotron-3.5-asr-streaming-0.6b", 16_000),
        ("BreezeBlue/Breeze-TTS-2", 24_000),
        ("fishaudio/s2-pro", 44_100),
        ("stepaudio-3-gen-preview", 44_100),
    ] {
        let c = Counter::new(id, Options::default()).unwrap();
        let valid = c
            .audio(u64::from(rate), rate, AudioDirection::Input)
            .unwrap();
        assert!(valid.tokens > 0);
        assert!(
            matches!(c.count_request(&clip(rate)), Err(Error::Unsupported(msg)) if msg.contains(&valid.unit.to_string())),
            "{id}"
        );
        assert!(
            matches!(
                c.profile_request(&clip(rate), None),
                Err(Error::Unsupported(_))
            ),
            "{id}"
        );
    }
    // Some older profiles report encoder_positions for actual prompt spans.
    for (id, expected) in [
        ("Qwen/Qwen3-ASR-1.7B-hf", 13),
        ("nvidia/canary-qwen-2.5b", 13),
        ("microsoft/Phi-4-multimodal-instruct", 13),
        ("nvidia/audio-flamingo-next-hf", 27),
        #[cfg(feature = "bundled-openai")]
        ("gpt-realtime", 10),
    ] {
        let c = Counter::new(id, Options::default()).unwrap();
        assert_eq!(
            c.count_request(&clip(16_000)).unwrap().breakdown.audio,
            expected,
            "{id}"
        );
    }
}

#[cfg(feature = "wav")]
#[test]
fn provider_adapters_cannot_relabel_whisper_encoder_positions_as_tokens() {
    use base64::Engine;
    use serde_json::json;
    use tocolo::{ContentPart, Error, Message, Request, Role};

    let c = Counter::new("openai/whisper-large-v3", Options::default()).unwrap();
    let bytes = include_bytes!("fixtures/silence.wav");
    let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
    let part = json!({"type":"input_audio", "input_audio":{"data":b64, "format":"wav"}});
    let messages = json!([{"role":"user", "content":[part]}]);
    let chat = serde_json::from_value(json!({"messages":messages})).unwrap();
    let responses = serde_json::from_value(json!({"input":[{"role":"user","content":[
        {"type":"input_audio","audio_url":format!("data:audio/wav;base64,{b64}")}
    ]}]}))
    .unwrap();
    let request = |part| Request {
        messages: vec![Message {
            role: Role::User,
            content: vec![part],
            ..Default::default()
        }],
        ..Default::default()
    };
    for result in [
        c.count_request(&request(ContentPart::WavBytes {
            data: bytes.to_vec(),
        })),
        c.count_request(&request(ContentPart::AudioBytes {
            data: bytes.to_vec(),
        })),
        c.chat_detailed(&chat),
        c.openai_responses(&responses),
    ] {
        assert!(
            matches!(&result, Err(Error::Unsupported(msg)) if msg.contains("encoder_positions")),
            "{result:?}"
        );
    }
}

#[test]
fn profile_request_omits_audio_cost_instead_of_text_rate_fallback() {
    use tocolo::{ContentPart, Message, PriceSheet, Request, Role};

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

#[test]
fn remote_context_with_caller_supplied_prior_and_cached_tokens() {
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    let chained: tocolo::ResponsesRequest =
        serde_json::from_str(r#"{"input":"Continue.","previous_response_id":"resp_abc123"}"#)
            .unwrap();
    assert!(matches!(
        gpt.openai_responses(&chained),
        Err(tocolo::Error::Unsupported(_))
    ));
    let with_prior = gpt.openai_responses_with_prior(&chained, 1_500).unwrap();
    assert_eq!(
        with_prior.total,
        with_prior.breakdown.checked_total().unwrap()
    );
    assert!(with_prior.total > 1_500);
    assert!(with_prior.breakdown.text >= 1_500);

    // Works with `conversation` and `prompt` references too when caller supplies prior_tokens.
    for payload in [
        r#"{"input":"Next step.","conversation":"conv_999"}"#,
        r#"{"input":"Next step.","prompt":{"id":"pmpt_999","version":"2"}}"#,
    ] {
        let req: tocolo::ResponsesRequest = serde_json::from_str(payload).unwrap();
        let res = gpt.openai_responses_with_prior(&req, 250).unwrap();
        assert_eq!(res.total, res.breakdown.checked_total().unwrap());
        assert!(res.total > 250);
    }

    // Gemini cachedContent rejected without cached_tokens, accepted with cached_tokens.
    let gem = Counter::new("gemini-2.5-pro", Options::default()).unwrap();
    let cached_req: tocolo::GeminiRequest = serde_json::from_str(
        r#"{"cachedContent":"cachedContents/doc1","contents":[{"role":"user","parts":[{"text":"Summarize."}]}]}"#,
    )
    .unwrap();
    assert!(matches!(
        gem.gemini_request_detailed(&cached_req),
        Err(tocolo::Error::Unsupported(_))
    ));
    // With cached_tokens supplied, the cached count is added to breakdown.text + cached_input_tokens
    // (tested using a Gemini model that doesn't require the optional Gemma file when uncached, or
    // via a local cached Gemma SDK file when TOCOLO_TEST_CACHE is set).
    let gem_inferred = Counter::new("gemini-2.5-flash-lite", Options::default()).unwrap();
    if let Ok(res) = gem_inferred.gemini_request_detailed_with_cached(&cached_req, 4_096) {
        assert_eq!(res.cached_input_tokens, Some(4_096));
        assert_eq!(res.total, res.breakdown.checked_total().unwrap());
        assert!(res.total > 4_096);
    }
    if let Ok(cache) = std::env::var("TOCOLO_TEST_CACHE") {
        let gem_cached = Counter::new(
            "gemini-2.5-pro",
            Options {
                cache: Some(std::path::Path::new(&cache)),
                exact_text: false,
            },
        )
        .unwrap();
        let res = gem_cached
            .gemini_request_detailed_with_cached(&cached_req, 4_096)
            .unwrap();
        assert_eq!(res.cached_input_tokens, Some(4_096));
        assert_eq!(res.total, res.breakdown.checked_total().unwrap());
        assert!(res.total > 4_096);
    }
}

#[test]
fn gemini_multimodal_function_results_survive_canonicalization() {
    use serde_json::json;
    use tocolo::{Error, GeminiRequest};
    let gem = Counter::new("gemini-4-argon", Options::default()).unwrap();
    let with_part = |part| {
        serde_json::from_value::<GeminiRequest>(json!({
            "contents": [{"role":"user","parts":[{"functionResponse":{
                "name":"lookup", "response":{"status":"ok"}, "parts":[part]
            }}]}]
        }))
        .unwrap()
    };
    let image = with_part(json!({"inlineData": {
        "mimeType": "image/png",
        "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    }}));
    let count = gem.gemini_request_detailed(&image).unwrap();
    assert!(count.breakdown.images > 0 && count.breakdown.tools > 0);
    let canonical = image.to_canonical().unwrap();
    assert_eq!(
        gem.count_request(&canonical).unwrap().breakdown,
        count.breakdown
    );
    let inline_text =
        with_part(json!({"inline_data":{"mime_type":"text/plain","data":"SGVsbG8="}}));
    let text_count = gem.gemini_request_detailed(&inline_text).unwrap();
    assert_eq!(
        text_count.breakdown.tools,
        count.breakdown.tools + gem.text_tokens("Hello").unwrap()
    );
    assert_eq!(
        gem.count_request(&inline_text.to_canonical().unwrap())
            .unwrap()
            .breakdown,
        text_count.breakdown
    );
    let remote = with_part(json!({"fileData":{"fileUri":"gs://bucket/photo.jpg"}}));
    assert!(matches!(
        gem.gemini_request_detailed(&remote),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(remote.to_canonical(), Err(Error::Unsupported(_))));
}

#[test]
fn trim_never_separates_parallel_responses_calls_from_their_results() {
    use tocolo::{ResponsesRequest, TrimOptions};
    let c = Counter::new("gpt-4o", Options::default()).unwrap();
    let payload: ResponsesRequest = serde_json::from_value(serde_json::json!({"input":[
        {"type":"function_call","call_id":"a","name":"weather","arguments":"{}"},
        {"type":"function_call","call_id":"b","name":"time","arguments":"{}"},
        {"type":"function_call_output","call_id":"b","output":"noon"},
        {"type":"function_call_output","call_id":"a","output":"rain"},
        {"type":"function_call","call_id":"c","name":"forecast","arguments":"{}"},
        {"type":"function_call_output","call_id":"c","output":"sun"},
        {"role":"user","content":"summarize"}
    ]}))
    .unwrap();
    let request = payload.to_canonical().unwrap();
    let opts = TrimOptions {
        max_tokens: c.count_request(&request).unwrap().total - 1,
        ..Default::default()
    };
    let trimmed = c.trim_request(&request, opts).unwrap();
    assert_eq!(trimmed.request.messages, request.messages[4..]);
    assert_eq!(trimmed.dropped_messages, 4);
    assert_eq!(trimmed.count, c.count_request(&trimmed.request).unwrap());
    let unpaired = c
        .trim_request(
            &request,
            TrimOptions {
                preserve_tool_pairs: false,
                ..opts
            },
        )
        .unwrap();
    assert_eq!(unpaired.dropped_messages, 1);
}

#[test]
fn astra_distinguishes_returned_media_from_unknown_reads() {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use serde_json::json;
    use tocolo::{Detail, Error, Quality, ResponsesRequest};
    let c = Counter::new("gpt-6.3-astra", Options::default()).unwrap();
    let video = c
        .video(2000, Some(2.0), Some(768), Some(432), Detail::Original)
        .unwrap();
    assert_eq!(video.tokens, 4 * 404);
    assert_eq!(video.quality, Quality::Estimate);
    assert!(video.method.contains("precompression"));
    assert_eq!(
        c.image(768, 432, Detail::Original).unwrap().quality,
        Quality::Estimate
    );
    let image = format!(
        "data:image/png;base64,{}",
        STANDARD.encode(include_bytes!("fixtures/square.png"))
    );
    let audio = format!(
        "data:audio/wav;base64,{}",
        STANDARD.encode(include_bytes!("fixtures/silence.wav"))
    );
    let frame = json!({"timestamp_seconds":0.0,"image_url":image});
    let read = |frames| {
        serde_json::from_value::<ResponsesRequest>(json!({"input":[
        {"type":"video_read_call_output","status":"completed","call_id":"call_1","execution":"client",
         "output":{"frames":frames, "audio":{"start_seconds":0,"audio_url":audio}}}
    ]})).unwrap()
    };
    let unavailable = serde_json::from_value::<ResponsesRequest>(json!({"input":[
        {"type":"video_read_call_output","call_id":"call_1","output":"Unavailable media"}
    ]}))
    .unwrap();
    assert!(c.openai_responses(&unavailable).unwrap().breakdown.text > 0);
    let req = read(json!([frame]));
    let count = c.openai_responses(&req).unwrap();
    assert!(count.breakdown.images > 0 && count.breakdown.audio > 0);
    let canonical = c.count_request(&req.to_canonical().unwrap()).unwrap();
    assert_eq!(count.breakdown.images, canonical.breakdown.images);
    assert_eq!(count.breakdown.audio, canonical.breakdown.audio);
    assert_eq!(count.breakdown.framing + 1, canonical.breakdown.framing);
    assert!(count.warnings.iter().any(|w| w.contains("compression")));
    assert!(
        Counter::new("gpt-4o", Options::default())
            .unwrap()
            .openai_responses(&req)
            .is_err()
    );
    assert!(c.openai_responses(&read(json!([frame, frame]))).is_err());
    assert!(matches!(
        c.openai_responses(&read(
            json!([{"timestamp_seconds":0,"image_url":"https://example.invalid/a.jpg"}])
        )),
        Err(Error::Unsupported(_))
    ));
    let part = |p| {
        serde_json::from_value::<ResponsesRequest>(json!({"input":[{"role":"user","content":[p]}]}))
            .unwrap()
    };
    let reference =
        part(json!({"type":"input_video_reference","execution":"server","file_id":"file-abc"}));
    assert!(matches!(
        c.openai_responses(&reference),
        Err(Error::Unsupported(_))
    ));
    assert!(c.openai_responses_with_prior(&reference, 10).is_err());
    assert!(
        c.openai_responses(&part(json!({"type":"input_audio","file_id":"file-abc"})))
            .is_err()
    );
    let plain = c
        .openai_responses(&part(json!({"type":"input_audio","audio_url":audio})))
        .unwrap();
    assert_eq!(plain.breakdown.audio, count.breakdown.audio);
}

#[test]
fn astra_audio_context_and_pricing_are_distinct() {
    use tocolo::{ContentPart, Message, Request, Role, Usage};
    let c = Counter::new("gpt-6.3-astra", Options::default()).unwrap();
    let req = Request {
        messages: vec![Message {
            role: Role::User,
            content: vec![ContentPart::AudioFrames {
                frames: 60 * 24_000,
                sample_rate: 24_000,
            }],
            ..Default::default()
        }],
        ..Default::default()
    };
    let profile = c.profile_request(&req, None).unwrap();
    assert_eq!(profile.breakdown.audio, 600);
    let cost = profile.estimated_cost.unwrap();
    assert_eq!(cost.trillionths_usd["input_audio"], "9600000000");
    assert!(c.billable_audio_input(u64::MAX).is_err());
    let media = c
        .estimate_cost(
            &Usage {
                input: 1616,
                input_audio: c.billable_audio_input(20).unwrap(),
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(media.total_trillionths(), 13_248_000_000);
    let long = c
        .estimate_cost(
            &Usage {
                input: 272_001,
                input_audio: 1_200,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(long.trillionths_usd["input_audio"], "19200000000");
}

#[test]
fn canonical_embeddings_account_for_one_input_without_chat_framing() {
    use tocolo::{Error, Message, Quality, Request, Role, TrimOptions};
    let c = Counter::new("text-embedding-3-small", Options::default()).unwrap();
    let input = Request {
        messages: vec![Message::text(Role::User, "hello world")],
        ..Default::default()
    };
    let count = c.count_request(&input).unwrap();
    assert_eq!(count.quality, Quality::Exact);
    assert_eq!(
        (count.total, count.breakdown.text, count.breakdown.framing),
        (2, 2, 0)
    );
    let profile = c.profile_request(&input, None).unwrap();
    assert_eq!(profile.breakdown, count.breakdown);
    assert_eq!(profile.sections[0].tokens, 2);

    let trimmed = c
        .trim_request(
            &input,
            TrimOptions {
                max_tokens: 1,
                truncate_last: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(trimmed.count.total, 1);
    assert_eq!(trimmed.count, c.count_request(&trimmed.request).unwrap());

    let chat: ChatRequest =
        serde_json::from_str(r#"{"messages":[{"role":"user","content":"hi"}]}"#).unwrap();
    assert!(c.chat(&chat).is_err());
    let response = serde_json::from_str(r#"{"input":"hi"}"#).unwrap();
    assert!(c.openai_responses(&response).is_err());

    let mut invalid = input.clone();
    invalid.messages[0].content.push(tocolo::ContentPart::Text {
        text: "more".into(),
    });
    assert!(c.count_request(&invalid).is_err());
    invalid.messages[0].content = vec![tocolo::ContentPart::ImageDimensions {
        width: 1,
        height: 1,
        detail: Default::default(),
    }];
    assert!(c.count_request(&invalid).is_err());
    invalid = input.clone();
    invalid.messages.push(input.messages[0].clone());
    assert!(matches!(c.count_request(&invalid), Err(Error::Invalid(_))));
    invalid.messages.pop();
    invalid.messages[0].role = Role::Assistant;
    assert!(c.count_request(&invalid).is_err());
    invalid.messages[0] = Message::text(Role::User, "");
    assert!(c.count_request(&invalid).is_err());
    invalid.messages[0] = input.messages[0].clone();
    invalid.system = Some(Vec::new());
    assert!(c.count_request(&invalid).is_err());
    assert_eq!(
        c.count_requests_batch(&[input.clone(), input]).unwrap(),
        vec![count.clone(), count]
    );
}

#[test]
fn provider_adapters_reject_context_from_a_second_wire_format() {
    use serde_json::json;
    use tocolo::{AnthropicMessages, GeminiRequest};
    let anthropic = json!({"messages":[{"role":"user","content":"Hello"}],
        "model":"claude-sonnet-5-5","max_tokens":128,"temperature":0.1,
        "metadata":{"user_id":"example"},"instructions":null});
    let gemini = json!({"contents":[{"parts":[{"text":"Hello"}]}],
        "safetySettings":[],"labels":{"application":"example"},"messages":null});
    assert!(serde_json::from_value::<AnthropicMessages>(anthropic.clone()).is_ok());
    assert!(serde_json::from_value::<GeminiRequest>(gemini.clone()).is_ok());
    for key in [
        "input",
        "response_format",
        "previous_response_id",
        "functions",
        "instructions",
        "body",
    ] {
        let mut a = anthropic.clone();
        let mut g = gemini.clone();
        a[key] = json!({"foreign":"content"});
        g[key] = a[key].clone();
        assert!(
            serde_json::from_value::<AnthropicMessages>(a).is_err(),
            "{key}"
        );
        assert!(serde_json::from_value::<GeminiRequest>(g).is_err(), "{key}");
    }
    let mut a = anthropic;
    a["cachedContent"] = json!("context");
    assert!(serde_json::from_value::<AnthropicMessages>(a).is_err());
    let mut g = gemini;
    g["messages"] = json!([{"role":"user","content":"lost"}]);
    assert!(serde_json::from_value::<GeminiRequest>(g).is_err());
}

#[test]
fn gemini_embedding_rest_adapter_distinguishes_generation_and_task_options() {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use serde_json::json;
    use tocolo::{GeminiRequest, Quality};
    let c = Counter::new("gemini-embedding-2", Options::default()).unwrap();
    let payload = json!({
        "model": "models/gemini-embedding-2", "outputDimensionality": 768,
        "content": {"parts": [
            {"text":"hello"},
            {"inlineData":{"mimeType":"image/png","data":STANDARD.encode(include_bytes!("fixtures/square.png"))}},
            {"inline_data":{"mime_type":"audio/wav","data":STANDARD.encode(include_bytes!("fixtures/silence.wav"))}}
        ]}
    });
    let req: GeminiRequest = serde_json::from_value(payload.clone()).unwrap();
    let count = c.gemini_request_detailed(&req).unwrap();
    let canonical = req.to_canonical().unwrap();
    assert_eq!(count, c.count_request(&canonical).unwrap());
    assert_eq!(count.quality, Quality::Estimate);
    assert_eq!(count.total, c.text_tokens("hello").unwrap() + 258 + 1);
    assert_eq!(count.breakdown.images, 258);
    assert_eq!(count.breakdown.audio, 1);
    assert_eq!(count.breakdown.framing, 0);
    let profile = c.profile_request(&canonical, None).unwrap();
    assert_eq!(profile.breakdown, count.breakdown);
    assert_eq!(
        profile.total,
        profile.sections.iter().map(|s| s.tokens).sum::<u64>()
    );

    let generation = Counter::new("gemini-2.5-flash", Options::default()).unwrap();
    assert!(generation.gemini_request(&req).is_err());
    assert!(c.gemini_request_detailed_with_cached(&req, 0).is_err());
    for invalid in [
        json!({"contents":[{"parts":[{"text":"hi"}]}]}),
        json!({"content":{"parts":[{"text":"hi"}]}, "contents":[]}),
        json!({"content":{"parts":[{"text":"hi"}]}, "model":"gemini-embedding-001"}),
        json!({"content":{"parts":[{"text":"hi"}]}, "title":"a title"}),
        json!({"content":{"parts":[{"text":"hi"}]}, "toolConfig":{}}),
        json!({"content":{"parts":[{"text":"hi"}]}, "task_type":"RETRIEVAL_DOCUMENT"}),
        json!({"content":{"parts":[{"fileData":{"fileUri":"gs://bucket/object"}}]}}),
    ] {
        let req: GeminiRequest = serde_json::from_value(invalid).unwrap();
        assert!(c.gemini_request(&req).is_err());
    }
}

#[test]
fn gemini_embedding_limits_apply_across_parts_before_token_rounding() {
    use tocolo::{ContentPart, Detail, Error, Message, Request, TrimOptions};
    let c = Counter::new("gemini-embedding-2", Options::default()).unwrap();
    let request = |parts| Request {
        messages: vec![Message {
            content: parts,
            ..Default::default()
        }],
        ..Default::default()
    };
    let image = ContentPart::ImageDimensions {
        width: 1,
        height: 1,
        detail: Detail::Auto,
    };
    let mut six = vec![image.clone(); 5];
    six.push(ContentPart::ImageBytes {
        data: include_bytes!("fixtures/square.png").to_vec(),
        detail: Detail::Auto,
    });
    assert_eq!(
        c.count_request(&request(six.clone())).unwrap().total,
        6 * 258
    );
    six.push(image.clone());
    assert!(matches!(
        c.count_request(&request(six)),
        Err(Error::Invalid(_))
    ));
    let pdf = ContentPart::PdfBytes {
        data: include_bytes!("fixtures/two-pages.pdf").to_vec(),
    };
    assert!(matches!(
        c.count_request(&request(vec![pdf; 2])),
        Err(Error::Invalid(_))
    ));

    let video = ContentPart::Video {
        duration_ms: 1000,
        fps: None,
        width: Some(1280),
        height: Some(720),
        detail: Detail::Auto,
    };
    assert!(c.count_request(&request(vec![video.clone()])).is_ok());
    assert!(matches!(
        c.count_request(&request(vec![video; 2])),
        Err(Error::Invalid(_))
    ));

    // Exactly 180 seconds. Each part rounds up independently, for 4501 tokens.
    let wav = include_bytes!("fixtures/silence.wav").to_vec(); // 16 samples / 16 kHz
    for first in [
        ContentPart::WavBytes { data: wav.clone() },
        ContentPart::AudioBytes { data: wav },
    ] {
        let audio = |extra: u64| {
            request(vec![
                first.clone(),
                ContentPart::AudioFrames {
                    frames: 180 * 48_000 - 48 + extra,
                    sample_rate: 48_000,
                },
            ])
        };
        assert_eq!(c.count_request(&audio(0)).unwrap().breakdown.audio, 4501);
        assert!(matches!(c.count_request(&audio(1)), Err(Error::Invalid(_))));
    }

    // Keep the estimate uncapped so the caller can detect provider truncation.
    let mixed = request(vec![
        image,
        ContentPart::Text {
            text: " hello".repeat(10_000),
        },
    ]);
    let profile = c.profile_request(&mixed, None).unwrap();
    assert!(profile.total > 8192);
    assert_eq!(profile.context.fits, Some(false));
    let trim = |max_tokens| {
        c.trim_request(
            &mixed,
            TrimOptions {
                max_tokens,
                truncate_last: true,
                ..Default::default()
            },
        )
    };
    let trimmed = trim(258).unwrap();
    assert_eq!(trimmed.count.total, 258);
    assert_eq!(trimmed.count, c.count_request(&trimmed.request).unwrap());
    assert!(trim(257).is_err());
}

#[test]
fn embedding_images_respect_processor_units_and_voyage_text_boundaries() {
    use tocolo::{ContentPart, CountUnit, Detail, Error, Message, Request};
    let image = ContentPart::ImageDimensions {
        width: 560,
        height: 100,
        detail: Detail::Auto,
    };
    let input = Request {
        messages: vec![Message {
            content: vec![
                ContentPart::Text { text: "he".into() },
                image,
                ContentPart::Text { text: "llo".into() },
            ],
            ..Default::default()
        }],
        ..Default::default()
    };
    let voyage = Counter::new("voyage-multimodal-3.5", Options::default()).unwrap();
    let count = voyage.count_request(&input).unwrap();
    assert_eq!(count.breakdown.text, voyage.text_tokens("hello").unwrap());
    assert_eq!(count.breakdown.images, 100);
    assert_eq!(count.total, count.breakdown.text + 100);
    let profile = voyage.profile_request(&input, None).unwrap();
    assert_eq!(profile.breakdown, count.breakdown);
    assert_eq!(profile.sections[0].tokens, count.total);

    let mistral =
        Counter::new("mistralai/Mistral-Multimodal-Embed-1B", Options::default()).unwrap();
    assert_eq!(
        mistral.image(560, 100, Detail::Auto).unwrap().unit,
        CountUnit::EncoderPositions
    );
    assert!(
        matches!(mistral.count_request(&input), Err(Error::Unsupported(msg)) if msg.contains("image()"))
    );
    assert!(mistral.profile_request(&input, None).is_err());
}

#[test]
fn open_embed_rejects_ambiguous_ordering_and_reserved_media_placeholders() {
    use tocolo::{ContentPart, Detail, Error, Message, Request};
    let counter = Counter::new("UCSC-VLAA/OpenEmbed-0.8B", Options::default()).unwrap();
    let image = ContentPart::ImageDimensions {
        width: 224,
        height: 224,
        detail: Detail::Auto,
    };
    let text = |s: &str| ContentPart::Text { text: s.into() };
    for content in [
        vec![text("query"), image.clone()],
        vec![image.clone(), image],
        vec![text("hello"), text("world")],
        vec![text("before<|image_pad|>")],
        vec![text("<|video_pad|>")],
    ] {
        let req = Request {
            messages: vec![Message {
                content,
                ..Default::default()
            }],
            ..Default::default()
        };
        assert!(matches!(
            counter.count_request(&req),
            Err(Error::Invalid(_))
        ));
    }
}

#[test]
fn embedding_gemma_separates_image_and_sequence_markers() {
    use serde_json::json;
    use tocolo::Quality;
    let c = Counter::new("google/embeddinggemma-2", Options::default()).unwrap();
    let image = json!({"type":"image_dimensions","width":320,"height":320});
    let text = json!({"type":"text","text":"hello"});
    let request = |content| {
        serde_json::from_value(json!({"messages":[{"role":"user","content":content}]})).unwrap()
    };
    // Transformers 5.23 EmbeddingGemma2Processor emits BOS, BOI, 256 image
    // placeholders, EOI and EOS. Optional caller text adds no extra separators.
    assert_eq!(c.request_limits().max_input_tokens, Some(8192));
    for parts in [json!([image]), json!([text, image]), json!([image, text])] {
        let count = c.count_request(&request(parts)).unwrap();
        assert_eq!(count.quality, Quality::Estimate);
        assert_eq!(count.breakdown.images, 258);
        assert_eq!(count.breakdown.framing, 2);
        assert_eq!(count.total, 260 + count.breakdown.text);
    }
    for parts in [
        json!([image, image]),
        json!([text, text]),
        json!([{"type":"text","text":""}]),
        json!([image, {"type":"text","text":"<|image|>"}]),
        json!([{"type":"text","text":"<|audio|>"}]),
        json!([{"type":"text","text":"<|video|>"}]),
    ] {
        assert!(c.count_request(&request(parts)).is_err());
    }
}

#[test]
fn jina_v4_keeps_single_image_framing_out_of_text_and_image_counts() {
    use serde_json::json;
    use tocolo::{Detail, Error, Quality};
    let c = Counter::new("jinaai/jina-embeddings-v4", Options::default()).unwrap();
    let image = json!({"type":"image_dimensions","width":448,"height":448});
    let text = json!({"type":"text","text":"Query: 사진"});
    let request = |content| {
        serde_json::from_value(json!({"messages":[{"role":"user","content":content}]})).unwrap()
    };
    // Qwen2VLImageProcessor grid [1, 32, 32] merged 2 × 2, two image delimiters,
    // and the checkpoint tokenizer applied to the single-image template.
    let input = request(json!([image]));
    let count = c.count_request(&input).unwrap();
    assert_eq!((count.total, count.quality), (267, Quality::Estimate));
    assert_eq!(count.breakdown.images, 258);
    assert_eq!(count.breakdown.framing, 9);
    assert_eq!(count.breakdown.text, 0);
    assert_eq!(c.profile_request(&input, None).unwrap().total, count.total);
    let raw = c.count_request(&request(json!([text]))).unwrap();
    assert_eq!(raw.total, c.text_tokens("Query: 사진").unwrap());
    assert_eq!(raw.breakdown.framing, 0);
    for parts in [
        json!([image, text]),
        json!([text, image]),
        json!([image, image]),
        json!([text, text]),
        json!([{"type":"video","duration_ms":1000,"width":448,"height":448}]),
    ] {
        assert!(c.count_request(&request(parts)).is_err());
    }
    assert!(matches!(
        c.video(1000, None, Some(448), Some(448), Detail::Auto),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        c.image(448, 448, Detail::High),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        c.image(2001, 10, Detail::Auto),
        Err(Error::Invalid(_))
    ));
    assert!(c.capabilities().video.is_none());
}

#[test]
fn embedding_clips_need_content_before_prompt_framing() {
    use serde_json::json;
    use tocolo::{Error, Request, TrimOptions};
    let input = |parts| -> Request {
        serde_json::from_value(json!({"messages":[{"role":"user","content":parts}]})).unwrap()
    };
    let video = |ms| json!({"type":"video","duration_ms":ms,"width":224,"height":224});
    let text = json!({"type":"text","text":"A short caption."});
    for model in ["gemini-embedding-2", "Qwen/Qwen3-VL-Embedding-2B"] {
        let c = Counter::new(model, Options::default()).unwrap();
        let empty = input(json!([video(0)]));
        assert!(matches!(c.count_request(&empty), Err(Error::Invalid(_))));
        assert!(c.profile_request(&empty, None).is_err());
        assert!(c.count_request(&input(json!([video(1)]))).is_ok());
        let mixed = input(json!([video(0), text]));
        assert!(c.count_request(&mixed).is_ok());
        if model.starts_with("Qwen/") {
            let lead = json!({"type":"text","text":"\nhello"});
            let plain = c.count_request(&input(json!([lead]))).unwrap();
            let absent = c.count_request(&input(json!([video(0), lead]))).unwrap();
            assert_eq!(absent.breakdown, plain.breakdown);
            let options = TrimOptions {
                max_tokens: 20,
                truncate_last: true,
                ..Default::default()
            };
            assert!(c.trim_request(&mixed, options).is_err());
        }
    }

    let c = Counter::new("gemini-embedding-2", Options::default()).unwrap();
    let audio = |frames| json!({"type":"audio_frames","frames":frames,"sample_rate":16000});
    assert!(c.count_request(&input(json!([audio(0)]))).is_err());
    assert_eq!(
        c.count_request(&input(json!([audio(0), audio(1)])))
            .unwrap()
            .total,
        1
    );
    #[cfg(feature = "wav")]
    {
        let mut wav = include_bytes!("fixtures/silence.wav")[..44].to_vec();
        wav[4..8].copy_from_slice(&36u32.to_le_bytes());
        wav[40..44].fill(0);
        for kind in ["wav_bytes", "audio_bytes"] {
            let empty = json!({"type":kind,"data":wav});
            assert!(matches!(
                c.count_request(&input(json!([empty]))),
                Err(Error::Invalid(_))
            ));
        }
    }
}

#[test]
fn qwen_vl_embeddings_follow_the_checkpoint_input_order() {
    use serde_json::json;
    let c = Counter::new("Qwen/Qwen3-VL-Embedding-2B", Options::default()).unwrap();
    let count = |content| {
        let request = json!({"messages":[{"role":"user","content":content}]});
        c.count_request(&serde_json::from_value(request).unwrap())
    };
    let image = json!({"type":"image_dimensions","width":128,"height":128});
    let video = json!({"type":"video","duration_ms":2000,"width":128,"height":128,"fps":1.0});
    let text = json!({"type":"text","text":"x"});
    assert_eq!(count(json!([image])).unwrap().total, 38);
    assert!(count(json!([video, image, text])).is_ok());
    for parts in [
        json!([text, text]),
        json!([text, image]),
        json!([image, video]),
        json!([image, image]),
        json!([video, video]),
    ] {
        assert!(count(parts).is_err());
    }
    for marker in ["<|image_pad|>", "<|video_pad|>"] {
        assert!(count(json!([{"type":"text","text":marker}])).is_err());
    }
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the full artifact cache"]
fn open_embed_raw_tokenizer_and_processor_have_distinct_normalizers() {
    use tocolo::{ContentPart, CounterPool, Detail, Message, Quality, Request};
    let pool = CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    let c = pool.open("UCSC-VLAA/OpenEmbed-0.8B", true).unwrap();
    let cases: Vec<(u32, u32, String, u64, u64)> =
        serde_json::from_str(include_str!("fixtures/open_embed.json")).unwrap();
    for (width, height, text, raw, total) in cases {
        let text = text.as_str();
        let mut content = vec![];
        if width > 0 {
            content.push(ContentPart::ImageDimensions {
                width,
                height,
                detail: Detail::Auto,
            });
        }
        if !text.is_empty() {
            content.push(ContentPart::Text { text: text.into() });
        }
        let req = Request {
            messages: vec![Message {
                content,
                ..Default::default()
            }],
            ..Default::default()
        };
        let count = c.count_request(&req).unwrap();
        assert_eq!(c.text_tokens(text).unwrap(), raw);
        assert_eq!(count.total, total, "{width}x{height} {text:?}");
        assert_eq!(count.quality, Quality::Estimate);
        assert!(count.method.contains("open_embed_transformers_5_23"));
        assert_eq!(
            c.profile_request(&req, None).unwrap().breakdown,
            count.breakdown
        );
        if width > 0 {
            assert_eq!(count.breakdown.framing, 4);
            assert_eq!(
                count.breakdown.images,
                c.image(width, height, Detail::Auto).unwrap().tokens
            );
        }
    }
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the full artifact cache"]
fn qwen_vl_embedding_counts_default_prompt_before_truncation() {
    use tocolo::{ContentPart, CounterPool, Detail, Message, Request, Role, compare_request};
    let pool = CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    let request = |text: &str| Request {
        messages: vec![Message::text(Role::User, text)],
        ..Default::default()
    };
    for model in ["Qwen/Qwen3-VL-Embedding-2B", "Qwen/Qwen3-VL-Embedding-8B"] {
        let c = pool.open(model, true).unwrap();
        // Qwen3VLProcessor 5.23.0 with the pinned template and default instruction.
        for (text, total) in [("x", 21), ("\n", 20), ("\n Hello", 21)] {
            let rc = c.count_request(&request(text)).unwrap();
            assert_eq!(rc.total, total);
            assert_eq!(rc.breakdown.text, c.text_tokens(text).unwrap());
            assert_eq!(rc.quality, tocolo::Quality::Estimate);
        }
        assert!(c.count_request(&request("<|image_pad|>")).is_err());
        let mut mixed = request("x");
        mixed.messages[0].content.insert(
            0,
            ContentPart::ImageDimensions {
                width: 128,
                height: 128,
                detail: Detail::Auto,
            },
        );
        let counted = c.count_request(&mixed).unwrap();
        assert_eq!(
            (
                counted.breakdown.images,
                counted.breakdown.framing,
                counted.total
            ),
            (18, 20, 39)
        );
        for n in [8_172, 8_173] {
            let req = request(&" x".repeat(n));
            let profile = c.profile_request(&req, None).unwrap();
            assert_eq!(profile.total, n as u64 + 20);
            assert_eq!(profile.context.fits, Some(n == 8_172));
            let rows = compare_request(std::slice::from_ref(&c), &req, Default::default()).unwrap();
            assert_eq!(rows[0].fits_context, profile.context.fits);
        }
    }
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the full artifact cache"]
fn open_embed_processor_reserves_the_pooling_position_once() {
    use tocolo::{CounterPool, Message, Request, Role, compare_request};
    let pool = CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    let c = pool.open("UCSC-VLAA/OpenEmbed-0.8B", true).unwrap();
    assert_eq!(c.check_context(262_143, 0).unwrap().fits, Some(true));
    assert_eq!(c.check_context(262_144, 0).unwrap().fits, Some(false));
    // The template adds the role, newline, two delimiters and pooling marker.
    for total in [262_144, 262_145] {
        let req = Request {
            messages: vec![Message::text(
                Role::User,
                " hello".repeat(total as usize - 5),
            )],
            ..Default::default()
        };
        let profile = c.profile_request(&req, None).unwrap();
        assert_eq!(profile.total, total);
        assert_eq!(profile.context.fits, Some(total == 262_144));
        assert_eq!(profile.context.input_overflow, total - 262_144);
        let rows = compare_request(std::slice::from_ref(&c), &req, Default::default()).unwrap();
        assert_eq!(rows[0].fits_context, profile.context.fits);
    }
}

#[test]
fn anthropic_only_estimates_client_defined_tools() {
    use serde_json::json;
    use tocolo::{AnthropicMessages, Error};
    let counter = Counter::new("claude-sonnet-4-6", Options::default()).unwrap();
    let read = |mut fields: serde_json::Value| {
        fields["messages"] = json!([{"role":"user","content":"hi"}]);
        serde_json::from_value::<AnthropicMessages>(fields).unwrap()
    };
    for config in [
        json!({"tools":[{"type":"web_search_20250305","name":"web_search"}]}),
        json!({"tools":[{"type":"mcp_toolset","mcp_server_name":"my-mcp"}]}),
        json!({"tools":[{"name":"lookup","input_schema":{"type":"object"},"defer_loading":true}]}),
        json!({"mcp_servers":[{"name":"example","authorization_token":"sensitive-value"}]}),
    ] {
        let input = read(config);
        assert!(!format!("{input:?}").contains("sensitive-value"));
        assert!(matches!(
            counter.anthropic_messages(&input),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(input.to_canonical(), Err(Error::Unsupported(_))));
    }
    let mut tool = json!({"name":"lookup","input_schema":{"type":"object"}});
    let first = read(json!({"tools":[tool]}));
    tool["type"] = json!("custom");
    tool["defer_loading"] = json!(false);
    let typed = read(json!({"tools":[tool], "mcp_servers":[]}));
    assert_eq!(
        counter.anthropic_messages_detailed(&first).unwrap(),
        counter.anthropic_messages_detailed(&typed).unwrap()
    );
    let invalid = read(json!({"tools":[{"input_schema":{}}]}));
    assert!(matches!(
        counter.anthropic_messages(&invalid),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn chat_does_not_discard_a_message_level_thinking_field() {
    use serde_json::json;

    for mut message in [
        json!({"thinking":"New trace"}),
        json!({"thinking":{"text":"New trace"}}),
        json!({"thinking":["New trace"]}),
        json!({"thinking":false}),
        json!({"thinking":"New trace","reasoning_content":"Other"}),
    ] {
        message["role"] = json!("assistant");
        message["content"] = json!("Okay");
        let error = serde_json::from_value::<ChatRequest>(
            json!({"messages":[{"role":"user","content":"Hi"},message]}),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("message-level thinking"));
        assert!(!error.contains("New trace"));
    }

    // A null placeholder carries no trace. Top-level options are handled separately.
    let reply = json!({"role":"assistant","content":"Okay","thinking":null});
    let req: ChatRequest = serde_json::from_value(json!({
        "messages":[reply], "thinking":{"type":"disabled"}
    }))
    .unwrap();
    assert!(req.messages[0].reasoning_content.is_none());
    assert!(req.template_options.contains_key("thinking"));
}

#[test]
fn chat_trace_has_one_unambiguous_string_spelling() {
    use serde_json::json;

    let message = json!({"role":"assistant","content":"ok","reasoning":"trace"});
    let parse = |m| serde_json::from_value::<ChatRequest>(json!({"messages":[m]}));
    assert_eq!(
        parse(message.clone()).unwrap().messages[0]
            .reasoning_content
            .as_deref(),
        Some("trace")
    );
    for (key, value) in [
        ("reasoning", json!({})),
        ("reasoning_content", json!("other")),
    ] {
        let mut invalid = message.clone();
        invalid[key] = value;
        assert!(parse(invalid).is_err());
    }
}

#[cfg(feature = "cli")]
#[test]
fn gemini_profile_preserves_mixed_tool_and_text_attribution() {
    use serde_json::json;
    use tocolo::GeminiRequest;

    let c = Counter::new("gemini-4-argon", Options::default()).unwrap();
    let req: GeminiRequest = serde_json::from_value(json!({
        "systemInstruction":{"parts":[{"text":"Be brief."}]},
        "contents":[
            {"role":"user","parts":[
                {"functionResponse":{"name":"fn","response":{"value":"yes"}}},
                {"text":"Detailed background text here."}
            ]},
            {"role":"function","parts":[{"text":"plain text"}]}
        ],
        "tools":[{"functionDeclarations":[{"name":"fn"},{"name":"lookup","description":"Search"}]}],
        "generationConfig":{"responseSchema":{"description":"A string"}}
    }))
    .unwrap();
    let direct = c.gemini_request_detailed(&req).unwrap();
    let profile = c.profile_gemini(&req, None).unwrap();
    assert_eq!(profile.total, direct.total);
    assert_eq!(profile.breakdown, direct.breakdown);
    assert_eq!(profile.warnings, direct.warnings);
    let s = &profile.sections;
    assert_eq!(s.len(), 6);
    assert_eq!(s[0].label, "system");
    assert_eq!(
        s[1].breakdown.text,
        c.text_tokens("Detailed background text here.").unwrap()
    );
    assert!(s[1].breakdown.tools > 0);
    assert_eq!(s[2].breakdown.tools, 0);
    assert_eq!(s[3].label, "tool:fn");
    assert_eq!(s[4].label, "tool:lookup");
    assert_eq!(s[5].tokens, direct.breakdown.response_format);
    assert_eq!(
        s.iter().map(|section| section.tokens).sum::<u64>(),
        direct.total
    );
}

#[cfg(feature = "bundled-openai")]
#[test]
fn direct_responses_one_user_part_matches_recorded_input_usage() {
    use serde_json::json;
    use tocolo::{Quality, ResponsesRequest};
    // ReqLLM cfae953f, fixtures/openai. The Luna control is RubyLLM
    // a450bbe4, chat_basic_chat_functionality ... returns_raw_responses.
    for (id, text, expected) in [
        ("gpt-5", "Hello world!", 9),
        ("gpt-5-mini", "Respond with a single word 'Hi'.", 14),
        ("gpt-5-nano", "Hi there!", 9),
        (
            "gpt-5.4",
            "What is the approximate land area of France? One sentence.",
            18,
        ),
        ("gpt-5.6-luna", "What is the capital of France?", 13),
        ("o3", "Hello world!", 9),
        (
            "o3-pro",
            "Write a very long story about dragons and adventures",
            15,
        ),
    ] {
        let c = Counter::new(id, Options::default()).unwrap();
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model":id, "input":[{"role":"user","content":[{"type":"input_text","text":text}]}]
        }))
        .unwrap();
        let n = c.openai_responses(&req).unwrap();
        assert_eq!(n.total, expected, "{id}");
        assert_eq!(n.breakdown.framing, 6);
        assert_eq!(n.breakdown.text, c.text_tokens(text).unwrap());
        assert_eq!(n.quality, Quality::Estimate);
        #[cfg(feature = "cli")]
        {
            let profile = c.profile_responses(&req, None).unwrap();
            assert_eq!(profile.total, n.total);
            assert_eq!(profile.breakdown, n.breakdown);
            assert_eq!(
                profile.sections.iter().map(|s| s.tokens).sum::<u64>(),
                n.total
            );
        }
    }
}

#[cfg(feature = "bundled-openai")]
#[test]
fn direct_family_framing_survives_new_components_and_options() {
    use serde_json::json;
    use tocolo::{Quality, ResponsesRequest};
    let c = Counter::new("gpt-5", Options::default()).unwrap();
    let item = json!({"role":"user","content":[{"type":"input_text","text":"Hello world!"}]});
    let request = |value| serde_json::from_value::<ResponsesRequest>(value).unwrap();
    let plain = request(json!({"input":[item]}));
    let low = request(json!({"input":[item],"reasoning":{"effort":"low"}}));
    let count = c.openai_responses(&low).unwrap();
    assert_eq!(count.total, 9);
    assert_eq!(count.quality, Quality::Estimate);
    assert!(
        count
            .warnings
            .iter()
            .any(|w| w == "chat_template_options_not_modeled")
    );
    for id in ["gpt-5.5", "gpt-5.6-sol"] {
        let other = Counter::new(id, Options::default()).unwrap();
        assert_eq!(other.openai_responses(&plain).unwrap().total, 9, "{id}");
    }
    for id in [
        "gpt-4o",
        "o4-mini",
        "gpt-5-2099-01-01",
        "openrouter/openai/gpt-5",
    ] {
        let other = Counter::new(id, Options::default()).unwrap();
        assert_eq!(other.openai_responses(&plain).unwrap().total, 10, "{id}");
    }
    let chat =
        serde_json::from_value(json!({"messages":[{"role":"user","content":"Hello world!"}]}))
            .unwrap();
    assert_eq!(c.chat_detailed(&chat).unwrap().total, 9);
    assert_eq!(c.openai_responses_with_prior(&plain, 9).unwrap().total, 19);
    for (body, frame) in [
        (json!({"input":"Hello world!"}), 6),
        (
            json!({"input":[{"role":"user","content":"Hello world!"}]}),
            6,
        ),
        (
            json!({"input":[{"role":"user","content":[{"type":"input_text","text":"a"},{"type":"input_text","text":"b"}]}]}),
            6,
        ),
        (json!({"input":[item,item]}), 10),
        (json!({"input":[item],"instructions":"System"}), 10),
        (
            json!({"input":[item],"tools":[{"type":"function","name":"f"}]}),
            6,
        ),
        (
            json!({"input":[item],"text":{"format":{"type":"json_schema","name":"answer","schema":{"type":"object"}}}}),
            6,
        ),
        (json!({"input":[item],"reasoning":{"effort":"high"}}), 6),
        (
            json!({"input":[item],"context_management":[{"type":"compaction"}]}),
            6,
        ),
        (
            json!({"input":[item,item],"context_management":[{"type":"compaction"}]}),
            10,
        ),
        (json!({"input":[item],"thinking":{"type":"disabled"}}), 6),
    ] {
        let req = request(body);
        assert_eq!(
            c.openai_responses(&req).unwrap().breakdown.framing,
            frame,
            "{req:?}"
        );
    }
}

#[test]
fn claude_trim_keeps_three_turns_when_the_shorter_frame_fits() {
    use tocolo::{Message, Request, Role, TrimOptions, TrimStrategy};

    let c = Counter::new("claude-opus-5-5", Options::default()).unwrap();
    let req = Request {
        messages: [
            Role::User,
            Role::Assistant,
            Role::User,
            Role::Assistant,
            Role::User,
        ]
        .into_iter()
        .map(|role| Message::text(role, "a"))
        .collect(),
        ..Default::default()
    };
    for strategy in [TrimStrategy::DropOldest, TrimStrategy::KeepFirstAndLast] {
        for (max_tokens, expected) in [(14, 2), (15, 3), (16, 3), (17, 3)] {
            let trimmed = c
                .trim_request(
                    &req,
                    TrimOptions {
                        max_tokens,
                        strategy,
                        ..Default::default()
                    },
                )
                .unwrap();
            assert_eq!(trimmed.request.messages.len(), expected);
            assert_eq!(trimmed.count, c.count_request(&trimmed.request).unwrap());
            assert!(trimmed.count.total <= max_tokens);
        }
    }
}

#[cfg(feature = "image")]
#[test]
fn anthropic_image_sources_agree_on_declared_format_and_header() {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use serde_json::json;
    use tocolo::AnthropicMessages;

    let c = Counter::new("claude-sonnet-5-5", Options::default()).unwrap();
    let png = STANDARD.encode(include_bytes!("fixtures/square.png"));
    // A valid 1x1 RGB BMP. Generic image sizing supports more formats than Messages.
    let bmp = "Qk06AAAAAAAAADYAAAAoAAAAAQAAAAEAAAABABgAAAAAAAQAAADEDgAAxA4AAAAAAAAAAAAAAAAAAA==";
    for (mime, data) in [
        ("image/jpeg", png.as_str()),
        ("text/plain", png.as_str()),
        ("image/bmp", bmp),
        ("image/png", "bad base64!"),
        ("image/png", "YWJj"),
    ] {
        let req: AnthropicMessages = serde_json::from_value(json!({"messages":[{
            "role":"user","content":[{"type":"image","source":{
                "type":"base64","media_type":mime,"data":data
            }}]
        }]}))
        .unwrap();
        assert!(c.anthropic_messages_detailed(&req).is_err(), "{mime}");
        assert!(req.to_canonical().is_err(), "{mime}");
    }
}

#[test]
fn unmeasured_claude_citations_warn_once_without_charging_a_guessed_overhead() {
    use serde_json::{Value, json};
    use tocolo::{AnthropicMessages, Quality};

    let c = Counter::new("claude-fable-5-2", Options::default()).unwrap();
    let document = json!({
        "type":"document",
        "source":{"type":"text","media_type":"text/plain","data":"One. Two. Three."}
    });
    let payload = |blocks: Value| -> AnthropicMessages {
        serde_json::from_value(json!({"messages":[{"role":"user","content":blocks}]})).unwrap()
    };
    let count = |req: &AnthropicMessages| c.anthropic_messages_detailed(req).unwrap();
    let plain = count(&payload(json!([document])));
    assert!(plain.warnings.is_empty());
    let mut cited = document.clone();
    cited["citations"] = json!({"enabled":false});
    assert!(count(&payload(json!([cited]))).warnings.is_empty());
    cited["citations"]["enabled"] = json!(true);
    let single = payload(json!([cited]));
    let warning = "anthropic_citation_overhead_not_counted";
    let result = count(&single);
    assert_eq!(result.quality, Quality::Estimate);
    assert_eq!(result.total, plain.total);
    assert_eq!(result.warnings, [warning]);
    let nested = payload(json!([{
        "type":"tool_result","tool_use_id":"call_1","content":[cited,cited]
    }]));
    let result = count(&nested);
    assert_eq!(result.breakdown.text, 2 * plain.breakdown.text);
    assert_eq!(result.warnings, [warning]);
    #[cfg(feature = "cli")]
    {
        let target = Counter::new("gpt-4o", Options::default()).unwrap();
        let translated = target.count_anthropic_for_target(&single).unwrap();
        assert_eq!(translated.quality, Quality::Estimate);
        assert!(translated.warnings.iter().any(|w| w == warning));
    }
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the full artifact cache"]
fn rendered_text_runs_preserve_media_and_profile_sections() {
    use tocolo::{ContentPart, CounterPool, Detail, Message, Request};
    let pool = CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    let text = |s: &str| ContentPart::Text { text: s.into() };
    let system = "Reply in English. Translate each caption into English.";
    let image = ContentPart::ImageDimensions {
        width: 224,
        height: 224,
        detail: Detail::Auto,
    };
    let audio = ContentPart::AudioFrames {
        frames: 16_000,
        sample_rate: 16_000,
    };
    for (model, media) in [
        ("Qwen/Qwen3.5-0.8B", image.clone()),
        ("zai-org/GLM-5.3-Flash", image),
        ("qwen3.8-omni-flash", audio),
    ] {
        let c = pool.open(model, false).unwrap();
        let mut req = Request {
            system: Some(vec![text(system)]),
            messages: vec![Message {
                content: vec![text("translate"), media.clone(), text("this")],
                ..Default::default()
            }],
            ..Default::default()
        };
        let whole = c.profile_request(&req, None).unwrap();
        req.messages[0].content.insert(2, text(""));
        assert_eq!(c.count_request(&req).unwrap().total, whole.total, "{model}");
        req.system = Some(system.chars().map(|ch| text(&ch.to_string())).collect());
        req.messages[0].content = vec![text("trans"), text("late"), media, text("th"), text("is")];
        let split = c.profile_request(&req, None).unwrap();
        assert_eq!(split.breakdown, whole.breakdown, "{model}");
        assert_eq!(split.sections, whole.sections, "{model}");
    }
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the full artifact cache"]
fn qwen_checkpoint_images_keep_their_token_boundaries() {
    use tocolo::{ContentPart, CounterPool, Detail, Message, Quality, Request};

    let pool = CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    let image = ContentPart::ImageDimensions {
        width: 256,
        height: 256,
        detail: Detail::Auto,
    };
    let text = |s: &str| ContentPart::Text { text: s.into() };
    // One model per pinned template. Totals from Transformers 5.23.0 with
    // 64 image pads per image and both vision delimiters, no extra BOS.
    for (id, image_only, repeated) in [
        ("Qwen/Qwen3.5-0.8B", 78, 604),
        ("Qwen/Qwen3.5-27B", 76, 602),
        ("Qwen/Qwen3.8-27B", 118, 644),
        ("aisingapore/Qwen-SEA-LION-v5-397B-A17B-Plus", 76, 602),
        ("aisingapore/Qwen-SEA-LION-v5-9B", 76, 602),
    ] {
        let c = pool.open(id, true).unwrap();
        let check = |content, expected: u64, images: u64| {
            let req = Request {
                messages: vec![Message {
                    content,
                    ..Default::default()
                }],
                ..Default::default()
            };
            let count = c.count_request(&req).unwrap();
            assert_eq!(count.quality, Quality::Estimate);
            assert_eq!(count.total, expected, "{id}");
            assert_eq!(count.breakdown.images, images * 66);
            let profile = c.profile_request(&req, None).unwrap();
            assert_eq!(profile.breakdown, count.breakdown);
            assert_eq!(profile.sections[0].breakdown.images, images * 66);
        };
        check(vec![image.clone()], image_only, 1);
        check(vec![text("\n"), image.clone(), text("\n")], image_only, 1);
        check(vec![image.clone(), text("7")], image_only + 1, 1);
        check(
            vec![text("hel"), image.clone(), text("lo")],
            image_only + 2,
            1,
        );
        let pattern = [image.clone(), text("1. What does this photo show?")];
        check(pattern.into_iter().cycle().take(16).collect(), repeated, 8);
    }
}

#[test]
fn gemini_response_format_accepts_snake_case_json_schema_alias() {
    use serde_json::json;
    use tocolo::GeminiRequest;

    let schema = json!({
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"]
    });
    let make = |key: &str| -> GeminiRequest {
        serde_json::from_value(json!({
            "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
            "generationConfig": {
                "responseFormat": {
                    "text": { (key): schema }
                }
            }
        }))
        .unwrap()
    };
    let no_schema: GeminiRequest = serde_json::from_value(json!({
        "contents": [{"role": "user", "parts": [{"text": "Hello"}]}]
    }))
    .unwrap();
    let canonical = make("schema");
    let camel = make("jsonSchema");
    let snake = make("json_schema");
    assert_eq!(snake, canonical);
    assert_eq!(camel, canonical);
    assert_ne!(snake, no_schema);
}

#[cfg(feature = "cli")]
#[test]
fn gemma4_gemini_request_requires_artifact_without_cache() {
    use serde_json::json;
    use tocolo::{Error, GeminiRequest, Quality};

    let req: GeminiRequest = serde_json::from_value(json!({
        "contents": [{"role": "user", "parts": [{"text": "Hello"}]}]
    }))
    .unwrap();
    for id in ["google/gemma-4-31B-it", "google/gemma-4-12B-it"] {
        let c = Counter::new(id, Options::default()).unwrap();
        assert!(
            matches!(c.gemini_request_detailed(&req), Err(Error::Artifact(_))),
            "{id} should require pinned tokenizer for gemini_request_detailed without cache"
        );
        let prof = c.profile_gemini(&req, None).unwrap();
        assert_eq!(prof.quality, Quality::Estimate);
        assert!(
            prof.warnings.iter().any(|w| w.contains("proxy tokenizer")),
            "{id} profile_gemini missing proxy tokenizer warning: {:?}",
            prof.warnings
        );
    }
}

#[cfg(feature = "cli")]
#[test]
fn openai_profile_chat_rejects_empty_messages_on_direct_gpt5_and_6() {
    use serde_json::json;
    use tocolo::Error;

    let empty: ChatRequest = serde_json::from_value(json!({"messages": []})).unwrap();
    for id in ["gpt-5", "gpt-5.4", "gpt-6.3-astra"] {
        let c = Counter::new(id, Options::default()).unwrap();
        assert!(
            matches!(c.chat_detailed(&empty), Err(Error::Invalid(_))),
            "{id} chat_detailed should reject empty messages"
        );
        assert!(
            matches!(c.profile_chat(&empty, None), Err(Error::Invalid(_))),
            "{id} profile_chat should reject empty messages"
        );
    }
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the full artifact cache"]
fn gemma4_and_lfm_keep_first_and_last_trimming_handles_restored_reasoning() {
    use tocolo::{CounterPool, Message, Request, Role, TrimOptions, TrimStrategy};

    let pool = CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    for id in [
        "google/gemma-4-31B-it",
        "LiquidAI/LFM2.5-24B-A2B",
        "LiquidAI/LFM3-1.7B",
    ] {
        let c = pool.open(id, true).unwrap();
        let mut first = Message::text(Role::Assistant, "ok");
        first.reasoning_content = Some("hidden reasoning chain of thought ".repeat(60));
        let req = Request {
            messages: vec![
                first,
                Message::text(Role::User, "long middle user turn ".repeat(25)),
                Message::text(Role::User, "short user"),
                Message::text(Role::Assistant, "mid"),
                Message::text(Role::Assistant, "end"),
            ],
            ..Default::default()
        };
        let mut drop1 = req.clone();
        drop1.messages.remove(1);
        let c1 = c.count_request(&drop1).unwrap();
        let mut drop2 = drop1.clone();
        drop2.messages.remove(1);
        let c2 = c.count_request(&drop2).unwrap();
        // Dropping the last surviving User turn restores message[0]'s hidden reasoning!
        assert!(
            c2.total > c1.total,
            "{id}: expected restored reasoning spike (drop2={} > drop1={})",
            c2.total,
            c1.total
        );
        let trimmed = c
            .trim_request(
                &req,
                TrimOptions {
                    max_tokens: c1.total,
                    strategy: TrimStrategy::KeepFirstAndLast,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            trimmed.dropped_messages, 1,
            "{id}: KeepFirstAndLast should find k=1 instead of skipping over the reasoning spike"
        );
        assert_eq!(trimmed.request, drop1);
    }
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the full artifact cache"]
fn non_assistant_reasoning_downgrades_quality_and_warns_on_ergo_lfm_gemma4() {
    use tocolo::{CounterPool, Message, Quality, Request, Role};

    let pool = CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    for id in [
        "Amazon-FMR/Ergo",
        "LiquidAI/LFM2.5-24B-A2B",
        "LiquidAI/LFM3-1.7B",
        "google/gemma-4-31B-it",
    ] {
        let c = pool.open(id, true).unwrap();
        for role in [Role::User, Role::System, Role::Developer] {
            let mut m = Message::text(role, "Hello");
            m.reasoning_content = Some("secret thought".into());
            let mut messages = vec![m];
            if role != Role::User {
                messages.push(Message::text(Role::User, "Hi"));
            }
            let req = Request {
                messages,
                ..Default::default()
            };
            let count = c.count_request(&req).unwrap();
            assert_eq!(
                count.quality,
                Quality::Estimate,
                "{id} {role:?} non-assistant reasoning must downgrade to Estimate"
            );
            assert!(
                count
                    .warnings
                    .iter()
                    .any(|w| w == "non_assistant_reasoning_ignored"),
                "{id} {role:?} missing non_assistant_reasoning_ignored warning: {:?}",
                count.warnings
            );
        }
    }

    // LfmChat: ignored non-assistant reasoning must not disable `lfm_assistant` rendering
    // (token count must match the same request without the ignored reasoning), and an empty
    // leading System turn with reasoning_content must still warn and downgrade.
    let lfm3 = pool.open("LiquidAI/LFM3-1.7B", true).unwrap();
    let plain_lfm = Request {
        messages: vec![
            Message::text(Role::User, "Hi"),
            Message::text(Role::Assistant, "Okay"),
            Message::text(Role::User, "Next"),
        ],
        ..Default::default()
    };
    let mut with_user_reasoning = plain_lfm.clone();
    with_user_reasoning.messages[0].reasoning_content = Some("ignored user thought".into());
    let base_lfm = lfm3.count_request(&plain_lfm).unwrap();
    let ignored_lfm = lfm3.count_request(&with_user_reasoning).unwrap();
    assert_eq!(base_lfm.quality, Quality::Exact);
    assert_eq!(ignored_lfm.total, base_lfm.total);
    assert_eq!(ignored_lfm.quality, Quality::Estimate);
    assert!(
        ignored_lfm
            .warnings
            .iter()
            .any(|w| w == "non_assistant_reasoning_ignored")
    );
    let mut empty_sys = Message::text(Role::System, "");
    empty_sys.reasoning_content = Some("ignored sys thought".into());
    let empty_sys_count = lfm3
        .count_request(&Request {
            messages: vec![empty_sys, Message::text(Role::User, "Hi")],
            ..Default::default()
        })
        .unwrap();
    assert_eq!(empty_sys_count.quality, Quality::Estimate);
    assert!(
        empty_sys_count
            .warnings
            .iter()
            .any(|w| w == "non_assistant_reasoning_ignored")
    );

    // Gemma 4: late System after the last User actually renders reasoning_content in the
    // upstream Jinja template (staying Exact with no warning), whereas a System before the
    // last User has its reasoning ignored and downgrades to Estimate with warning.
    let gemma4 = pool.open("google/gemma-4-31B-it", true).unwrap();
    let mut late_sys = Message::text(Role::System, "Yes");
    late_sys.reasoning_content = Some("rendered late system thought".into());
    let late_count = gemma4
        .count_request(&Request {
            messages: vec![Message::text(Role::User, "Hi"), late_sys.clone()],
            ..Default::default()
        })
        .unwrap();
    assert_eq!(late_count.quality, Quality::Exact);
    assert!(late_count.warnings.is_empty(), "{:?}", late_count.warnings);
    let mid_ignored = gemma4
        .count_request(&Request {
            messages: vec![
                Message::text(Role::User, "First"),
                late_sys,
                Message::text(Role::User, "Second"),
            ],
            ..Default::default()
        })
        .unwrap();
    assert_eq!(mid_ignored.quality, Quality::Estimate);
    assert!(
        mid_ignored
            .warnings
            .iter()
            .any(|w| w == "non_assistant_reasoning_ignored")
    );
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the full artifact cache"]
fn gemma4_leading_system_tool_calls_counted_and_profiled_without_skew() {
    use tocolo::{CounterPool, Message, Request, Role, ToolCall};

    let pool = CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    let c = pool.open("google/gemma-4-31B-it", true).unwrap();
    let mut sys = Message::text(Role::System, "Be helpful.");
    sys.tool_calls.push(ToolCall {
        id: Some("call_1".into()),
        name: "lookup".into(),
        arguments: r#"{"query":"tokyo"}"#.into(),
    });
    let req = Request {
        messages: vec![sys, Message::text(Role::User, "Hello")],
        ..Default::default()
    };
    let count = c.count_request(&req).unwrap();
    assert!(
        count.breakdown.tools > 0,
        "leading system tool_calls must be counted"
    );
    let prof = c.profile_request(&req, None).unwrap();
    assert_eq!(prof.total, count.total);
    assert_eq!(prof.breakdown, count.breakdown);
    assert_eq!(prof.sections[0].breakdown.tools, count.breakdown.tools);
    assert_eq!(
        prof.sections.iter().map(|s| s.tokens).sum::<u64>(),
        prof.total
    );
}

#[cfg(feature = "fs")]
#[test]
#[ignore = "set TOCOLO_TEST_CACHE to the full artifact cache"]
fn devstral_and_aion_multiturn_trim_avoids_single_user_marker_abort_and_recovers() {
    use tocolo::{CounterPool, Message, Request, Role, TrimOptions};

    let pool = CounterPool::new(std::env::var_os("TOCOLO_TEST_CACHE").unwrap());
    for (id, marker) in [
        ("mistralai/Devstral-Small-2-24B-Instruct-2512", "[IMG]"),
        ("microsoft/Aion-1.0-Instruct-2.3B", "<|end|>"),
    ] {
        let c = pool.open(id, true).unwrap();
        let req = Request {
            messages: vec![
                Message::text(Role::User, "older context ".repeat(30)),
                Message::text(Role::Assistant, "short reply"),
                Message::text(Role::User, format!("keep this prefix then {marker}")),
            ],
            ..Default::default()
        };
        let mut two_turn = req.clone();
        two_turn.messages.remove(0);
        let two_count = c.count_request(&two_turn).unwrap();
        // Budget fits two_turn (k=1 < n=2): binary search must not abort by probing single-user k=2.
        let fitted = c
            .trim_request(
                &req,
                TrimOptions {
                    max_tokens: two_count.total,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(fitted.dropped_messages, 1, "{id}");
        assert_eq!(fitted.request, two_turn, "{id}");

        // Tighter budget forces k=n (single-user with marker): `truncate_last: true` recovers cleanly.
        let tight_budget = two_count.total.saturating_sub(1);
        let recovered = c
            .trim_request(
                &req,
                TrimOptions {
                    max_tokens: tight_budget,
                    truncate_last: true,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(recovered.truncated_last, "{id}");
        assert!(recovered.count.total <= tight_budget, "{id}");

        // Leading-marker single-user content recovers cleanly by truncating down to empty text.
        let leading_marker = Request {
            messages: vec![
                Message::text(Role::User, "older context ".repeat(30)),
                Message::text(Role::Assistant, "short reply"),
                Message::text(Role::User, format!("{marker} trailing text")),
            ],
            ..Default::default()
        };
        let mut two_turn_lm = leading_marker.clone();
        two_turn_lm.messages.remove(0);
        let lm_budget = c
            .count_request(&two_turn_lm)
            .unwrap()
            .total
            .saturating_sub(1);
        let lm_recovered = c
            .trim_request(
                &leading_marker,
                TrimOptions {
                    max_tokens: lm_budget,
                    truncate_last: true,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(lm_recovered.truncated_last, "{id}");
        assert!(lm_recovered.count.total <= lm_budget, "{id}");

        // Multi-part final User message where Part 0 holds the marker and Part 1 is long:
        // emptying Part 1 during `truncate_last` must not abort when `cleanup_emptied_parts`
        // tests dropping the empty Part 1 (which would trigger the 1-part marker guard).
        let multi_part = Request {
            messages: vec![
                Message::text(Role::User, "older context ".repeat(30)),
                Message::text(Role::Assistant, "short reply"),
                Message {
                    role: Role::User,
                    content: vec![
                        tocolo::ContentPart::Text {
                            text: format!("safe prefix then {marker}"),
                        },
                        tocolo::ContentPart::Text {
                            text: "long trailing suffix ".repeat(40),
                        },
                    ],
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let single_mp_empty_p1 = Request {
            messages: vec![Message {
                role: Role::User,
                content: vec![
                    tocolo::ContentPart::Text {
                        text: format!("safe prefix then {marker}"),
                    },
                    tocolo::ContentPart::Text {
                        text: String::new(),
                    },
                ],
                ..Default::default()
            }],
            ..Default::default()
        };
        let mp_budget = c.count_request(&single_mp_empty_p1).unwrap().total;
        let mp_recovered = c
            .trim_request(
                &multi_part,
                TrimOptions {
                    max_tokens: mp_budget,
                    truncate_last: true,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(mp_recovered.truncated_last, "{id}");
        assert!(mp_recovered.count.total <= mp_budget, "{id}");
    }
}
