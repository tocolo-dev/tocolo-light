use lexcount::{ChatRequest, Counter, Options};
use serde::Deserialize;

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
            assert_eq!(count.quality, lexcount::Quality::Estimate);
        }
    }
}

#[test]
#[ignore = "requires the pinned Ergo tokenizer"]
fn checkpoint_and_gateway_chat() {
    let cache = std::path::PathBuf::from(std::env::var_os("LEXCOUNT_TEST_CACHE").unwrap());
    let pool = lexcount::CounterPool::new(&cache);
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
                    lexcount::Quality::Exact
                } else {
                    lexcount::Quality::Estimate
                }
            );
        }
    }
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
    let resp: lexcount::ResponsesRequest = serde_json::from_str(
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
        request: lexcount::GeminiRequest,
        tokens: u64,
    }
    let examples: Vec<Row> =
        serde_json::from_str(include_str!("fixtures/gemini_chat.json")).unwrap();
    let dir = std::env::var_os("LEXCOUNT_TEST_CACHE").unwrap();
    let pool = lexcount::CounterPool::new(dir);
    let mut routes = 0;
    for model in lexcount::models().iter().filter(|m| {
        m.artifact.as_deref() == Some("google/gemma_pytorch")
            && m.backend == lexcount::Backend::Reference
    }) {
        let c = pool.open(&model.id, false).unwrap();
        for row in &examples {
            let v = c.gemini_request(&row.request).unwrap();
            assert_eq!(v.tokens, row.tokens);
            assert_eq!(v.quality, lexcount::Quality::Estimate);
        }
        routes += 1;
    }
    assert_eq!(routes, 16);
}

#[test]
fn anthropic_messages_replays_archived_haiku_usage() {
    #[derive(Deserialize)]
    struct Row {
        request: lexcount::AnthropicMessages,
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
    let empty_msgs: lexcount::AnthropicMessages =
        serde_json::from_str(r#"{"messages":[]}"#).unwrap();
    assert!(fable.anthropic_messages(&empty_msgs).is_err());
}

#[test]
fn haiku_prefill_continues_the_open_assistant_turn() {
    use lexcount::{AnthropicMessages, Quality};
    use serde_json::json;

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
    use lexcount::{ContentPart, Message, Request, Role, ToolDefinition};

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
            lexcount::ChunkOptions {
                max_tokens: 1,
                overlap_tokens: 0,
                boundary: lexcount::ChunkBoundary::Token,
            },
        ),
        Err(lexcount::Error::Invalid(_))
    ));
    let chunks = c
        .chunk_with(
            &emojis,
            lexcount::ChunkOptions {
                max_tokens: 6,
                overlap_tokens: 0,
                boundary: lexcount::ChunkBoundary::Token,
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
    let gem_req: lexcount::GeminiRequest = serde_json::from_str(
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
    let anth_req: lexcount::AnthropicMessages = serde_json::from_str(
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
    let anth_trim_req = lexcount::Request {
        system: Some(vec![lexcount::ContentPart::Text {
            text: "Be concise.".into(),
        }]),
        messages: vec![
            lexcount::Message::text(lexcount::Role::User, "First question"),
            lexcount::Message {
                role: lexcount::Role::Assistant,
                name: None,
                content: Vec::new(),
                tool_calls: vec![lexcount::ToolCall {
                    id: Some("tu_1".into()),
                    name: "search".into(),
                    arguments: r#"{"query":"a very long query repeated many times for trimming"}"#
                        .into(),
                }],
                tool_call_id: None,
                reasoning_content: None,
            },
            lexcount::Message {
                role: lexcount::Role::User,
                name: None,
                content: vec![lexcount::ContentPart::Text {
                    text: "Tool output payload ".repeat(12),
                }],
                tool_calls: Vec::new(),
                tool_call_id: Some("tu_1".into()),
                reasoning_content: None,
            },
            lexcount::Message::text(lexcount::Role::User, "Final short question?"),
        ],
        tools: Vec::new(),
        response_format: None,
    };
    let full = claude.count_request(&anth_trim_req).unwrap().total;
    let trimmed = claude
        .trim_request(
            &anth_trim_req,
            lexcount::TrimOptions {
                max_tokens: full - 10,
                reserved_output: 0,
                strategy: lexcount::TrimStrategy::DropOldest,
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
    let named_claude_req = lexcount::Request {
        system: None,
        messages: vec![lexcount::Message {
            role: lexcount::Role::User,
            name: Some("very_long_username_that_claude_ignores_completely".into()),
            content: vec![lexcount::ContentPart::Text { text: "hi".into() }],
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
    let nullable_chat: lexcount::ChatRequest = serde_json::from_str(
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
    let plain_chat: lexcount::ChatRequest = serde_json::from_str(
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
    let empty_resp: lexcount::ResponsesRequest = serde_json::from_str(r#"{"input":[]}"#).unwrap();
    assert!(gpt.openai_responses(&empty_resp).is_err());
    let builtin_resp: lexcount::ResponsesRequest =
        serde_json::from_str(r#"{"input":"hello","tools":[{"type":"web_search"}]}"#).unwrap();
    assert!(
        !gpt.openai_responses(&builtin_resp)
            .unwrap()
            .warnings
            .is_empty()
    );

    // 7. H12: PriceSheet batch_discount_bps = 0 does not claim "batch", and audio-only usage does not claim "long_context".
    let sheet = lexcount::PriceSheet::empty("test").with_model(
        "gpt-4o",
        lexcount::Rates {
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
            &lexcount::Usage {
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
            &lexcount::Usage {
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
    use lexcount::Detail;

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
        gem.wav_bytes(&wav64, lexcount::AudioDirection::Input)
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
        gem.audio_bytes(&bad_ogg, lexcount::AudioDirection::Input, true)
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
        .audio_bytes(&stacked_mp3, lexcount::AudioDirection::Input, true)
        .unwrap();
    assert!(mp3_cnt.tokens > 0);
    let tmp = tempfile::tempdir().unwrap();
    let mp3_file = tmp.path().join("stacked.mp3");
    std::fs::write(&mp3_file, &stacked_mp3).unwrap();
    assert_eq!(
        gem.audio_file(&mp3_file, lexcount::AudioDirection::Input, true)
            .unwrap()
            .tokens,
        mp3_cnt.tokens
    );

    // 3. H10/L1: Pricing alias lookup, batch+long_context consistency, and merged tiers + long_context_threshold.
    let alias_sheet = lexcount::PriceSheet::from_json(
        r#"{"source":"custom","models":{"openai/gpt-4o":{"input":1000000,"output":2000000,"batch_input":500000,"batch_output":1000000,"long_context_threshold":1000,"long_input":2000000}}}"#,
    )
    .unwrap();
    let est_alias = gpt
        .estimate_cost(
            &lexcount::Usage {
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
            &lexcount::Usage {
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
    assert!(lexcount::model("cloudflare/moonshotai/kimi-k3.1-pro").is_some());
    assert!(lexcount::model("gpt-4o-0000-99-99").is_none());
    assert!(lexcount::model("gpt-4o-99999999").is_none());

    // 5. M8: CounterPool preload validates upfront without partial loads.
    let pool = lexcount::CounterPool::new(tmp.path());
    assert!(
        pool.preload(&["gpt-4o", "nonexistent-model-xyz"], false)
            .is_err()
    );
    assert_eq!(pool.len(), 0);

    // 6. H1/H2/M4: profile_request tool preamble stays out of framing, overflow-free huge Video cost, clamped breakdown invariant.
    let claude_tool_req = lexcount::Request {
        system: None,
        messages: vec![lexcount::Message::text(lexcount::Role::User, "hi")],
        tools: vec![lexcount::ToolDefinition {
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
        "Anthropic 313-token tool preamble must not leak into framing: {framing_sec:?}"
    );
    assert!(
        claude_prof
            .sections
            .iter()
            .any(|s| s.label == "tools_overhead" && s.kind == "tool" && s.tokens == 313)
    );
    for sec in &claude_prof.sections {
        assert_eq!(sec.breakdown.total(), sec.tokens);
    }

    let huge_video_req = lexcount::Request {
        system: None,
        messages: vec![lexcount::Message {
            role: lexcount::Role::User,
            name: None,
            content: vec![lexcount::ContentPart::Video {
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
    let multi_part_claude = lexcount::Request {
        system: None,
        messages: vec![lexcount::Message {
            role: lexcount::Role::User,
            name: None,
            content: vec![
                lexcount::ContentPart::Text {
                    text: "hello ".into(),
                },
                lexcount::ContentPart::Text {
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
            lexcount::TrimOptions {
                max_tokens: 15,
                reserved_output: 0,
                strategy: lexcount::TrimStrategy::DropOldest,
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

    let multi_tool_final = lexcount::Request {
        system: None,
        messages: vec![
            lexcount::Message {
                role: lexcount::Role::Assistant,
                name: None,
                content: Vec::new(),
                tool_calls: vec![
                    lexcount::ToolCall {
                        id: Some("c1".into()),
                        name: "fetch".into(),
                        arguments: "{}".into(),
                    },
                    lexcount::ToolCall {
                        id: Some("c2".into()),
                        name: "ping".into(),
                        arguments: "{}".into(),
                    },
                ],
                tool_call_id: None,
                reasoning_content: None,
            },
            lexcount::Message {
                role: lexcount::Role::Tool,
                name: None,
                content: vec![lexcount::ContentPart::Text {
                    text: "payload ".repeat(200),
                }],
                tool_calls: Vec::new(),
                tool_call_id: Some("c1".into()),
                reasoning_content: None,
            },
            lexcount::Message {
                role: lexcount::Role::Tool,
                name: None,
                content: vec![lexcount::ContentPart::Text { text: "ok".into() }],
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
            lexcount::TrimOptions {
                max_tokens: 80,
                reserved_output: 0,
                strategy: lexcount::TrimStrategy::DropOldest,
                preserve_tool_pairs: true,
                truncate_last: true,
            },
        )
        .unwrap();
    assert!(trimmed_multi.truncated_last);
    assert!(trimmed_multi.count.total <= 80);

    // 8. H5/L5: Anthropic nested cache_control stops at sub-block, rejects false cache_control, accepts null tools & MIME params.
    let nested_cc: lexcount::AnthropicMessages = serde_json::from_str(&format!(
        r#"{{"tools": null, "messages":[{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"t1","content":[{{"type":"text","text":"short","cache_control":{{"type":"ephemeral"}}}},{{"type":"text","text":"{}"}}]}}]}}]}}"#,
        "uncached ".repeat(500)
    ))
    .unwrap();
    let ncc = claude.anthropic_messages_detailed(&nested_cc).unwrap();
    assert!(
        ncc.cached_input_tokens.unwrap() < 50 && ncc.total > 400,
        "trailing uncached sibling must not be counted as cached: {ncc:?}"
    );
    let false_cc: lexcount::AnthropicMessages = serde_json::from_str(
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
    let legacy_chat: lexcount::ChatRequest = serde_json::from_str(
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
    let stereo_chat: lexcount::ChatRequest = serde_json::from_str(&format!(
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
    let stereo_gem: lexcount::GeminiRequest = serde_json::from_str(&format!(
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
    let bad_schema_type: lexcount::ChatRequest = serde_json::from_str(
        r#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":["string","null"]}}}]}"#,
    )
    .unwrap();
    assert!(gpt.chat(&bad_schema_type).is_err());
    let bad_schema_req: lexcount::ChatRequest = serde_json::from_str(
        r#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","required":["missing"]}}}]}"#,
    )
    .unwrap();
    assert!(gpt.chat(&bad_schema_req).is_err());
    let bad_resp_kind: lexcount::ResponsesRequest =
        serde_json::from_str(r#"{"input":[{"type":"bogus","output":"x"}]}"#).unwrap();
    assert!(gpt.openai_responses(&bad_resp_kind).is_err());
    let missing_fn_name: lexcount::ResponsesRequest =
        serde_json::from_str(r#"{"input":"hi","tools":[{"type":"function"}]}"#).unwrap();
    assert!(gpt.openai_responses(&missing_fn_name).is_err());

    // Gemini numeric enum & *JsonSchema & OpenAI-shaped response_format unwrap.
    let gem_json_schema: lexcount::GeminiRequest = serde_json::from_str(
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
    use lexcount::request::openai::{ChatMessage, ChatRequest, ResponsesRequest};
    use lexcount::{
        AnthropicMessages, AudioDirection, Backend, Batch, BatchOrder, BatchPlanner, Calibration,
        ChunkBoundary, ChunkOptions, CompareOptions, ContentPart, ContextCheck, ContextTier,
        CostEstimate, CustomFormat, Detail, Error, GeminiRequest, Message, ModelComparison,
        ModelLimits, Options, PdfCount, PriceSheet, Quality, Request, RequestProfile, Role,
        SampleOptions, SampledContextCheck, SectionProfile, SpecialTokens, ToolCall,
        ToolDefinition, TrimOptions, TrimStrategy, Usage, compare_text,
    };
    use std::collections::HashSet;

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
        .image_file("/nonexistent-lexcount-path-12345.png", Detail::Auto)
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
        let req: lexcount::ResponsesRequest = serde_json::from_str(payload).unwrap();
        assert!(
            matches!(
                gpt.openai_responses(&req),
                Err(lexcount::Error::Unsupported(_))
            ),
            "expected Unsupported for {payload}"
        );
        assert!(
            matches!(req.to_canonical(), Err(lexcount::Error::Unsupported(_))),
            "expected Unsupported in to_canonical for {payload}"
        );
    }
    // Explicit null remote-context fields remain valid local requests.
    let ok_resp: lexcount::ResponsesRequest = serde_json::from_str(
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
        let req: lexcount::GeminiRequest = serde_json::from_str(payload).unwrap();
        assert!(matches!(
            req.to_canonical(),
            Err(lexcount::Error::Unsupported(_))
        ));
        assert!(matches!(
            gem.gemini_request_detailed(&req),
            Err(lexcount::Error::Unsupported(_))
        ));
    }
    // Explicit null fileData and null cachedContent do not trigger false rejection.
    let ok_gem: lexcount::GeminiRequest = serde_json::from_str(
        r#"{"cachedContent":null,"contents":[{"role":"user","parts":[{"text":"hi","fileData":null}]}]}"#,
    )
    .unwrap();
    assert!(ok_gem.to_canonical().is_ok());

    // Gemini schema parity: `title` and `propertyOrdering` must NOT inflate token count
    // (matches pinned `google/genai/local_tokenizer.py@d4c3c9ef`).
    let without_meta: lexcount::GeminiRequest = serde_json::from_str(
        r#"{
            "contents":[{"role":"user","parts":[{"text":"hello world"}]}],
            "generationConfig":{"responseSchema":{"type":"OBJECT","properties":{"ville":{"type":"STRING"},"days":{"type":"ARRAY"}},"required":["ville"]}}
        }"#,
    )
    .unwrap();
    let with_meta: lexcount::GeminiRequest = serde_json::from_str(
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
fn profile_request_omits_audio_cost_instead_of_text_rate_fallback() {
    use lexcount::{ContentPart, Message, PriceSheet, Request, Role};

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
    let chained: lexcount::ResponsesRequest =
        serde_json::from_str(r#"{"input":"Continue.","previous_response_id":"resp_abc123"}"#)
            .unwrap();
    assert!(matches!(
        gpt.openai_responses(&chained),
        Err(lexcount::Error::Unsupported(_))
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
        let req: lexcount::ResponsesRequest = serde_json::from_str(payload).unwrap();
        let res = gpt.openai_responses_with_prior(&req, 250).unwrap();
        assert_eq!(res.total, res.breakdown.checked_total().unwrap());
        assert!(res.total > 250);
    }

    // Gemini cachedContent rejected without cached_tokens, accepted with cached_tokens.
    let gem = Counter::new("gemini-2.5-pro", Options::default()).unwrap();
    let cached_req: lexcount::GeminiRequest = serde_json::from_str(
        r#"{"cachedContent":"cachedContents/doc1","contents":[{"role":"user","parts":[{"text":"Summarize."}]}]}"#,
    )
    .unwrap();
    assert!(matches!(
        gem.gemini_request_detailed(&cached_req),
        Err(lexcount::Error::Unsupported(_))
    ));
    // With cached_tokens supplied, the cached count is added to breakdown.text + cached_input_tokens
    // (tested using a Gemini model that doesn't require the optional Gemma file when uncached, or
    // via a local cached Gemma SDK file when LEXCOUNT_TEST_CACHE is set).
    let gem_inferred = Counter::new("gemini-2.5-flash-lite", Options::default()).unwrap();
    if let Ok(res) = gem_inferred.gemini_request_detailed_with_cached(&cached_req, 4_096) {
        assert_eq!(res.cached_input_tokens, Some(4_096));
        assert_eq!(res.total, res.breakdown.checked_total().unwrap());
        assert!(res.total > 4_096);
    }
    if let Ok(cache) = std::env::var("LEXCOUNT_TEST_CACHE") {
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
    use lexcount::{Error, GeminiRequest};
    use serde_json::json;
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
    use lexcount::{ResponsesRequest, TrimOptions};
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
    use lexcount::{Detail, Error, Quality, ResponsesRequest};
    use serde_json::json;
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
    assert_eq!(
        count.breakdown,
        c.count_request(&req.to_canonical().unwrap())
            .unwrap()
            .breakdown
    );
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
    use lexcount::{ContentPart, Message, Request, Role, Usage};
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
    use lexcount::{Error, Message, Quality, Request, Role, TrimOptions};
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
    invalid.messages[0]
        .content
        .push(lexcount::ContentPart::Text {
            text: "more".into(),
        });
    assert!(c.count_request(&invalid).is_err());
    invalid.messages[0].content = vec![lexcount::ContentPart::ImageDimensions {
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
fn gemini_embedding_rest_adapter_distinguishes_generation_and_task_options() {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use lexcount::{GeminiRequest, Quality};
    use serde_json::json;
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
        json!({"content":{"parts":[{"text":"hi"}]}, "task_type":"RETRIEVAL_DOCUMENT"}),
        json!({"content":{"parts":[{"fileData":{"fileUri":"gs://bucket/object"}}]}}),
    ] {
        let req: GeminiRequest = serde_json::from_value(invalid).unwrap();
        assert!(c.gemini_request(&req).is_err());
    }
}

#[test]
fn gemini_embedding_limits_apply_across_parts_before_token_rounding() {
    use lexcount::{ContentPart, Detail, Error, Message, Request, TrimOptions};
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
    use lexcount::{ContentPart, CountUnit, Detail, Error, Message, Request};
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
    use lexcount::{ContentPart, Detail, Error, Message, Request};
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

#[cfg(feature = "fs")]
#[test]
#[ignore = "set LEXCOUNT_TEST_CACHE to the full artifact cache"]
fn open_embed_raw_tokenizer_and_processor_have_distinct_normalizers() {
    use lexcount::{ContentPart, CounterPool, Detail, Message, Quality, Request};
    let pool = CounterPool::new(std::env::var_os("LEXCOUNT_TEST_CACHE").unwrap());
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
#[ignore = "set LEXCOUNT_TEST_CACHE to the full artifact cache"]
fn open_embed_processor_reserves_the_pooling_position_once() {
    use lexcount::{CounterPool, Message, Request, Role, compare_request};
    let pool = CounterPool::new(std::env::var_os("LEXCOUNT_TEST_CACHE").unwrap());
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
