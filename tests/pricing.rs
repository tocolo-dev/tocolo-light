use tocolo::{Counter, Options, PriceSheet, Usage};

#[test]
fn gemini_transcribe_prices_audio_input_and_actual_text_output_separately() {
    for (id, rate) in [
        ("gemini-transcribe-1", 1_250_000_u128),
        ("gemini-transcribe-live-1", 2_500_000),
    ] {
        let sheet = PriceSheet::bundled();
        let usage = Usage {
            input_audio: 250,
            output: 40,
            ..Default::default()
        };
        assert_eq!(
            sheet.estimate(id, &usage).unwrap().total_trillionths(),
            250 * rate + 40 * (6 * rate)
        );
        assert!(sheet.estimate(id, &Usage { input: 1, ..usage }).is_err());
    }
}

#[test]
fn configured_routes_preserve_estimate_quality_and_long_context_prices() {
    use tocolo::Quality;
    for (id, input, read, output) in [
        (
            "gpt-6-luna-healthcare",
            100_000_u128,
            10_000_u128,
            500_000_u128,
        ),
        ("gpt-6.1-terra-healthcare", 1_000_000, 50_000, 5_000_000),
        ("gpt-6.3-astra-healthcare", 8_000_000, 400_000, 40_000_000),
    ] {
        let counter = Counter::new(id, Options::default()).unwrap();
        assert_eq!(
            counter.text("안녕하세요").unwrap().quality,
            Quality::Estimate
        );
        assert!(
            Counter::new(
                id,
                Options {
                    exact_text: true,
                    ..Default::default()
                }
            )
            .is_err()
        );
        for n in [272_000, 272_001] {
            let use_long = n > 272_000;
            let usage = Usage {
                input: n - 1,
                cache_read: 1,
                output: 1,
                ..Default::default()
            };
            let price = PriceSheet::bundled().estimate(id, &usage).unwrap();
            let in_cost = u128::from(n - 1) * input + read;
            let expected = if use_long {
                2 * in_cost + 3 * output / 2
            } else {
                in_cost + output
            };
            assert_eq!(price.total_trillionths(), expected, "{id} input {n}");
        }
    }
}

#[test]
fn prices_keep_precision_and_refuse_unspecified_rates() {
    let sheet: PriceSheet = serde_json::from_str(
        r#"{"source":"contract","models":{"test":{"cache_read":1,"output":2000000}}}"#,
    )
    .unwrap();
    let usage = Usage {
        cache_read: 1,
        output: 1_000_000,
        ..Default::default()
    };
    assert_eq!(
        sheet.estimate("test", &usage).unwrap().total_usd,
        "2.000000000001"
    );

    // Builder, overlay merge, batch discount, and long-context tiering.
    let mut custom = PriceSheet::empty("enterprise").with_model(
        "gpt-4o",
        tocolo::Rates {
            input: Some(2_000_000),
            output: Some(8_000_000),
            batch_discount_bps: Some(5_000),
            long_context_threshold: Some(200_000),
            long_input: Some(4_000_000),
            long_output: Some(12_000_000),
            ..Default::default()
        },
    );
    let batch_est = custom
        .estimate(
            "gpt-4o",
            &Usage {
                input: 100_000,
                output: 50_000,
                batch: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(batch_est.tier, "batch");
    assert_eq!(batch_est.total_usd, "0.300000000000");

    let long_est = custom
        .estimate(
            "gpt-4o",
            &Usage {
                input: 250_000,
                output: 100_000,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(long_est.tier, "long_context");
    assert_eq!(long_est.total_usd, "2.200000000000");

    custom.merge(PriceSheet::empty("override").with_model(
        "gpt-4o",
        tocolo::Rates {
            input: Some(1_000_000),
            ..Default::default()
        },
    ));
    assert_eq!(custom.source, "override");
    assert_eq!(
        custom
            .estimate(
                "gpt-4o",
                &Usage {
                    input: 1_000_000,
                    ..Default::default()
                }
            )
            .unwrap()
            .total_usd,
        "1.000000000000"
    );
    assert!(
        sheet
            .estimate(
                "test",
                &Usage {
                    reasoning: 1,
                    ..Default::default()
                }
            )
            .is_err()
    );
    assert!(sheet.estimate("missing", &Usage::default()).is_err());
    let huge = serde_json::from_value::<PriceSheet>(
        serde_json::json!({"source":"test","models":{"x":{"input":u64::MAX,"output":u64::MAX}}}),
    )
    .unwrap();
    assert!(
        huge.estimate(
            "x",
            &Usage {
                input: u64::MAX,
                output: u64::MAX,
                ..Default::default()
            }
        )
        .is_err()
    );
}

#[test]
fn pricing_tiers_requests_video_and_contraction_invariants() {
    use tocolo::{
        ContentPart, ContextTier, Detail, Message, PriceSheet, Quality, Rates, Request, Role,
        SpecialTokens, ToolCall, ToolDefinition, TrimOptions, TrimStrategy, Usage,
    };

    // 1. BUG-14: Case-differing `<provider>/<model>` & regional IDs resolve to the exact catalog model.
    assert_eq!(
        tocolo::model("google/gemma-4-26b-a4b-it").unwrap().id,
        "google/gemma-4-26B-A4B-it"
    );
    assert_eq!(
        tocolo::model("US.amazon.ergo-1.0").unwrap().id,
        "us.amazon.ergo-1.0"
    );

    // 2. BUG-15: snapshot_alias preserves Claude multi-turn framing and keeps Estimate quality.
    let c47_exact = Counter::new("claude-opus-4-7", Options::default()).unwrap();
    let c47_snap = Counter::new("claude-opus-4-7-2026-12-01", Options::default()).unwrap();
    let multi_req = Request {
        messages: vec![
            Message::text(Role::User, "hello"),
            Message::text(Role::Assistant, "hi"),
            Message::text(Role::User, "next"),
        ],
        ..Default::default()
    };
    assert_eq!(
        c47_snap.count_request(&multi_req).unwrap().total,
        c47_exact.count_request(&multi_req).unwrap().total
    );

    // 3. BUG-16 & BUG-41c: Pricing batch_discount_bps precision, honest tier, and multi-tier inheritance.
    let no_batch = PriceSheet::bundled()
        .estimate(
            "gpt-4o",
            &Usage {
                input: 1_000_000,
                batch: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(no_batch.tier, "standard");

    let sheet = PriceSheet::empty("test").with_model(
        "tiered-model",
        Rates {
            input: Some(1_000),
            output: Some(2_000),
            batch_discount_bps: Some(5_000),
            tiers: vec![
                ContextTier {
                    threshold: 100,
                    input: Some(3_000),
                    output: Some(6_000),
                    ..Default::default()
                },
                ContextTier {
                    threshold: 200,
                    input: Some(5_000),
                    output: None, // should inherit 6_000 from tier 1, not base 2_000
                    ..Default::default()
                },
            ],
            ..Default::default()
        },
    );
    let t2 = sheet
        .estimate(
            "tiered-model",
            &Usage {
                input: 300,
                output: 10,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(t2.tier, "long_context");
    assert_eq!(
        t2.total_trillionths_usd,
        (300 * 5_000 + 10 * 6_000).to_string()
    );

    let odd_rate = PriceSheet::empty("test").with_model(
        "odd-rate",
        Rates {
            input: Some(1),
            batch_discount_bps: Some(5_000),
            ..Default::default()
        },
    );
    let odd_est = odd_rate
        .estimate(
            "odd-rate",
            &Usage {
                input: 100,
                batch: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(odd_est.tier, "batch");
    assert_eq!(odd_est.total_trillionths_usd, "50");

    // 4. BUG-17: Claude accepts thinking-only & empty tool_result messages, and counts reasoning on single user.
    let claude = Counter::new("claude-sonnet-4-6", Options::default()).unwrap();
    let thinking_only: tocolo::AnthropicMessages = serde_json::from_str(
        r#"{"messages":[
            {"role":"user","content":"solve"},
            {"role":"assistant","content":[{"type":"thinking","thinking":"let me think step by step"}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1"}]}
        ]}"#,
    )
    .unwrap();
    assert!(claude.anthropic_messages(&thinking_only).unwrap().tokens > 10);

    let user_with_reasoning = Request {
        messages: vec![Message {
            role: Role::User,
            name: None,
            content: vec![ContentPart::Text {
                text: "hello".into(),
            }],
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: Some("extra chain of thought tokens here".into()),
        }],
        ..Default::default()
    };
    let user_plain = Request {
        messages: vec![Message::text(Role::User, "hello")],
        ..Default::default()
    };
    assert!(
        claude.count_request(&user_with_reasoning).unwrap().total
            > claude.count_request(&user_plain).unwrap().total
    );

    // 5. BUG-18: profile_request works on non-OpenAI schemas without crashing or exceeding 100%, and bills audio.
    let non_openai_tool_req = Request {
        messages: vec![Message::text(Role::User, "call tool")],
        tools: vec![ToolDefinition {
            name: "custom_fn".into(),
            description: Some("Non-JSON-schema tool".into()),
            parameters: Some(serde_json::json!(["arbitrary", "array", "schema"])),
        }],
        ..Default::default()
    };
    let prof = claude.profile_request(&non_openai_tool_req, None).unwrap();
    assert!(prof.sections.iter().all(|s| s.share_pct <= 100.0));

    // 6. BUG-19: trim_request keeps tool pairs across intervening System messages, handles multi-part & Claude truncate_last.
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    let paired_req = Request {
        messages: vec![
            Message::text(
                Role::User,
                "first question with plenty of extra words to fill up tokens",
            ),
            Message {
                role: Role::Assistant,
                name: None,
                content: vec![],
                tool_calls: vec![ToolCall {
                    id: Some("c1".into()),
                    name: "search".into(),
                    arguments: r#"{"q":"rust tokenizers"}"#.into(),
                }],
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: Role::System,
                name: None,
                content: vec![ContentPart::Text {
                    text: "policy reminder".into(),
                }],
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: Role::Tool,
                name: None,
                content: vec![ContentPart::Text {
                    text: "search output with many result tokens ".repeat(20),
                }],
                tool_calls: Vec::new(),
                tool_call_id: Some("c1".into()),
                reasoning_content: None,
            },
            Message::text(Role::User, "final question"),
        ],
        ..Default::default()
    };
    let trimmed = gpt
        .trim_request(
            &paired_req,
            TrimOptions {
                max_tokens: 40,
                reserved_output: 0,
                strategy: TrimStrategy::DropOldest,
                preserve_tool_pairs: true,
                truncate_last: false,
            },
        )
        .unwrap();
    // Neither Assistant(tool_calls) nor Tool may appear orphaned.
    let has_tool = trimmed
        .request
        .messages
        .iter()
        .any(|m| m.role == Role::Tool);
    let has_call = trimmed
        .request
        .messages
        .iter()
        .any(|m| !m.tool_calls.is_empty());
    assert_eq!(has_tool, has_call);

    let multi_part_req = Request {
        messages: vec![Message {
            role: Role::User,
            name: None,
            content: vec![
                ContentPart::Text {
                    text: "hello world ".repeat(40),
                },
                ContentPart::Text {
                    text: "tiny".into(),
                },
            ],
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
        }],
        ..Default::default()
    };
    let trunc_multi = gpt
        .trim_request(
            &multi_part_req,
            TrimOptions {
                max_tokens: 20,
                reserved_output: 0,
                strategy: TrimStrategy::DropOldest,
                preserve_tool_pairs: true,
                truncate_last: true,
            },
        )
        .unwrap();
    assert!(trunc_multi.truncated_last);
    assert!(trunc_multi.count.total <= 20);

    // Claude truncate_last over tiny budget reports overhead error, not "empty Claude message".
    let claude_over = claude.trim_request(
        &Request {
            messages: vec![Message::text(Role::User, "hello world ".repeat(20))],
            ..Default::default()
        },
        TrimOptions {
            max_tokens: 3,
            reserved_output: 0,
            strategy: TrimStrategy::DropOldest,
            preserve_tool_pairs: true,
            truncate_last: true,
        },
    );
    assert!(
        claude_over
            .unwrap_err()
            .to_string()
            .contains("exceeds input budget")
    );

    // 7. BUG-23: Unicode case-folded contraction `'ſ` (U+017F) matches fancy_regex exact counts & spans.
    // On o200k_base (`'s` matches only ASCII s/S; U+017F is a letter), `"foo'\u{017F}"` splits as ["foo", "'", "\u{017F}"].
    let long_s = "foo'\u{017F}";
    let gpt_spans = gpt.token_spans(long_s).unwrap();
    assert_eq!(gpt.text_tokens(long_s).unwrap(), gpt_spans.len() as u64);
    assert_eq!(gpt_spans.first().map(|r| r.start), Some(0));
    assert_eq!(gpt_spans.last().map(|r| r.end), Some(long_s.len()));
    // Must not fuse `'\u{017F}` into ASCII `'s` contraction (which produces ["foo", "'s"] = 2 tokens).
    assert_eq!(gpt.text_tokens("foo's").unwrap(), 2);
    assert!(
        gpt.text_tokens(long_s).unwrap() >= 3,
        "o200k_base must split U+017F long-s cleanly, got spans {gpt_spans:?}"
    );
    let cl100k = Counter::new("gpt-4", Options::default()).unwrap();
    let cl_spans = cl100k.token_spans(long_s).unwrap();
    assert_eq!(cl100k.text_tokens(long_s).unwrap(), cl_spans.len() as u64);
    assert!(cl100k.text_tokens(long_s).unwrap() >= 3);

    // 8. BUG-35: Video validation (non-vision Google rejected, half-dims rejected, exact 140ms@100fps, overflow rejected).
    let tts = Counter::new("gemini-2.5-flash-preview-tts", Options::default()).unwrap();
    assert!(
        tts.video(1000, Some(1.0), None, None, Detail::Auto)
            .is_err()
    );
    let gem = Counter::new("gemini-2.5-pro", Options::default()).unwrap();
    assert!(
        gem.video(1000, Some(1.0), Some(640), None, Detail::Auto)
            .is_err()
    );
    assert_eq!(
        gem.video(140, Some(100.0), None, None, Detail::Auto)
            .unwrap()
            .tokens,
        14 * 258
    );
    assert!(
        gem.video(1000, Some(1e308), None, None, Detail::Auto)
            .is_err()
    );

    // 8b. BUG-20: Custom MetaspaceBpe with normalized space-run added token (`▁▁▁`) must bypass it under OrdinaryOnly.
    let synthetic_ms = r#"{
        "version": "1.0",
        "added_tokens": [
            {"id": 4, "content": "▁▁▁", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": false}
        ],
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "pre_tokenizer": null,
        "model": {
            "type": "BPE",
            "vocab": {"<unk>": 0, "▁": 1, "a": 2, "b": 3, "▁▁▁": 4},
            "merges": []
        }
    }"#;
    let ms_custom = Counter::from_tokenizer_bytes(
        "synthetic-ms",
        tocolo::CustomFormat::HuggingFaceJson,
        synthetic_ms.as_bytes(),
    )
    .unwrap();
    assert_eq!(ms_custom.text_tokens("   ").unwrap(), 1);
    assert_eq!(
        ms_custom
            .text_tokens_with_special("   ", SpecialTokens::OrdinaryOnly)
            .unwrap(),
        3
    );

    // 9. Cached checks: Mistral-Large-4 monotonicity, snapshot_alias Gemini & Gemma4 quality, OrdinaryOnly on SPM/Metaspace.
    if let Ok(cache) = std::env::var("TOCOLO_TEST_CACHE") {
        let copts = Options {
            cache: Some(std::path::Path::new(&cache)),
            exact_text: false,
        };
        let gem_snap = Counter::new("gemini-2.5-pro-2026-01-01", copts).unwrap();
        let greq: tocolo::GeminiRequest =
            serde_json::from_str(r#"{"contents":[{"role":"user","parts":[{"text":"hello"}]}]}"#)
                .unwrap();
        assert!(gem_snap.gemini_request(&greq).unwrap().tokens > 0);

        let gemma_snap = Counter::new("google/gemma-4-31B-it-2099-01-01", copts).unwrap();
        assert_eq!(
            gemma_snap.user_message("hello").unwrap().quality,
            Quality::Estimate
        );
        assert_eq!(
            gemma_snap.count_request(&user_plain).unwrap().quality,
            Quality::Estimate
        );

        let mistral4 = Counter::new("mistral-large-4", copts).unwrap();
        let one_turn = mistral4
            .count_request(&Request {
                messages: vec![Message::text(Role::User, "hi")],
                ..Default::default()
            })
            .unwrap()
            .total;
        let two_turns = mistral4
            .count_request(&Request {
                messages: vec![
                    Message::text(Role::User, "hi"),
                    Message::text(Role::Assistant, "hello"),
                ],
                ..Default::default()
            })
            .unwrap()
            .total;
        assert!(
            two_turns > one_turn,
            "mistral-large-4 must be monotonic: 1-turn={one_turn}, 2-turns={two_turns}"
        );

        let ergo = Counter::new("Amazon-FMR/Ergo", copts).unwrap();
        let ctrl_ergo = "<ctrl0>hello<ctrl100>";
        let def_ergo = ergo.text_tokens(ctrl_ergo).unwrap();
        let ord_ergo = ergo
            .text_tokens_with_special(ctrl_ergo, SpecialTokens::OrdinaryOnly)
            .unwrap();
        assert!(
            ord_ergo > def_ergo,
            "Ergo OrdinaryOnly should bypass added control tokens: def={def_ergo}, ord={ord_ergo}"
        );

        let gem_sp = Counter::new("gemini-2.5-pro", copts).unwrap();
        let ctrl = "<start_of_turn>hello<end_of_turn>";
        let def_ctrl = gem_sp.text_tokens(ctrl).unwrap();
        let ord_ctrl = gem_sp
            .text_tokens_with_special(ctrl, SpecialTokens::OrdinaryOnly)
            .unwrap();
        assert!(
            ord_ctrl > def_ctrl,
            "gemini-2.5-pro OrdinaryOnly should bypass user-defined pieces: def={def_ctrl}, ord={ord_ctrl}"
        );
    }
}

#[test]
fn cross_domain_parity_and_invariants() {
    use tocolo::{
        AnthropicMessages, AudioDirection, BatchOrder, BatchPlanner, ChunkBoundary, ChunkOptions,
        ContentPart, ContextTier, Counter, CustomFormat, Error, GeminiRequest, Message,
        ModelLimits, Options, PriceSheet, Rates, Request, Role, SampleOptions, SpecialTokens,
        ToolCall, Usage,
    };

    // --- Wave 1: Tokenization, Unicode, chunking, and sampling invariants ---
    // 1. SpecialTokens::AllowAll honesty across wrappers and count-only backends.
    let grok = Counter::new("grok-4.7", Options::default()).unwrap();
    let nova = Counter::new("amazon.nova-lite-v1:0", Options::default()).unwrap();
    for c in [&grok, &nova] {
        let allow = c
            .text_with_special("a<|endoftext|>b", SpecialTokens::AllowAll)
            .unwrap();
        let ord = c
            .text_with_special("a<|endoftext|>b", SpecialTokens::OrdinaryOnly)
            .unwrap();
        assert_eq!(
            allow.tokens,
            3,
            "wrapper {} should recognize o200k specials",
            c.model().id
        );
        assert!(ord.tokens > 3);
    }
    let claude = Counter::new("claude-opus-5-5", Options::default()).unwrap();
    assert!(matches!(
        claude.text_with_special("a<|endoftext|>b", SpecialTokens::AllowAll),
        Err(Error::Unsupported(_))
    ));
    let custom_tik = Counter::from_tokenizer_bytes(
        "custom-tik",
        CustomFormat::Tiktoken {
            pattern: r"\s*\S+".into(),
        },
        b"aGVsbG8= 0\nIHdvcmxk 1\n",
    )
    .unwrap();
    assert!(matches!(
        custom_tik.text_with_special("hello world", SpecialTokens::AllowAll),
        Err(Error::Unsupported(_))
    ));

    // 2. HfBpe IsNormalized::Maybe ("x\u{0301}" is already NFC, must still expose token_spans).
    let mut bl_vocab = serde_json::Map::new();
    let mut extra = 0u32;
    for b in 0u32..=255 {
        let ch = if (b'!' as u32..=b'~' as u32).contains(&b)
            || (0xA1..=0xAC).contains(&b)
            || (0xAE..=0xFF).contains(&b)
        {
            char::from_u32(b).unwrap()
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        bl_vocab.insert(ch.to_string(), serde_json::json!(b));
    }
    let nfc_bpe_json = serde_json::json!({
        "version": "1.0",
        "normalizer": { "type": "NFC" },
        "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false },
        "model": {
            "type": "BPE",
            "vocab": bl_vocab,
            "merges": []
        },
        "added_tokens": []
    })
    .to_string();
    let nfc_bpe = Counter::from_tokenizer_bytes(
        "nfc-bpe",
        CustomFormat::HuggingFaceJson,
        nfc_bpe_json.as_bytes(),
    )
    .unwrap();
    let maybe_nfc = "x\u{0301}";
    let nfc_spans = nfc_bpe.token_spans(maybe_nfc).unwrap();
    assert_eq!(
        nfc_spans.len() as u64,
        nfc_bpe.text_tokens(maybe_nfc).unwrap()
    );
    assert_eq!(nfc_spans.last().unwrap().end, maybe_nfc.len());

    // 3. SentencePiece PieceTable: Unknown 3-byte unk_piece falls back to byte tokens, UserDefined gated by OrdinaryOnly.
    fn encode_varint(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }
    fn encode_field_bytes(tag: u32, data: &[u8], out: &mut Vec<u8>) {
        encode_varint(((tag as u64) << 3) | 2, out);
        encode_varint(data.len() as u64, out);
        out.extend_from_slice(data);
    }
    fn encode_spm_piece(piece: &str, score: f32, ty: u64) -> Vec<u8> {
        let mut p = Vec::new();
        encode_field_bytes(1, piece.as_bytes(), &mut p);
        encode_varint((2 << 3) | 5, &mut p);
        p.extend_from_slice(&score.to_le_bytes());
        encode_varint(3 << 3, &mut p);
        encode_varint(ty, &mut p);
        p
    }
    let mut spm_proto = Vec::new();
    encode_field_bytes(1, &encode_spm_piece("⁇", 0.0, 2), &mut spm_proto); // UNKNOWN (3-byte UTF-8)
    encode_field_bytes(1, &encode_spm_piece("★", 0.0, 4), &mut spm_proto); // USER_DEFINED (3-byte UTF-8)
    encode_field_bytes(1, &encode_spm_piece("▁", -1.0, 1), &mut spm_proto); // NORMAL
    for b in 0u8..=255 {
        let label = format!("<0x{b:02X}>");
        encode_field_bytes(1, &encode_spm_piece(&label, 0.0, 6), &mut spm_proto); // BYTE
    }
    let mut trainer = Vec::new();
    encode_varint(3 << 3, &mut trainer); // model_type = BPE (2)
    encode_varint(2, &mut trainer);
    encode_varint(35 << 3, &mut trainer); // byte_fallback = true
    encode_varint(1, &mut trainer);
    encode_field_bytes(2, &trainer, &mut spm_proto);
    let mut norm = Vec::new();
    encode_varint(3 << 3, &mut norm); // add_dummy_prefix = false
    encode_varint(0, &mut norm);
    encode_varint(4 << 3, &mut norm); // remove_extra_whitespaces = false
    encode_varint(0, &mut norm);
    encode_field_bytes(3, &norm, &mut spm_proto);
    let spm_custom =
        Counter::from_tokenizer_bytes("tiny-spm", CustomFormat::SentencePiece, &spm_proto).unwrap();
    // "⁇" is 3 UTF-8 bytes and UNKNOWN (not Normal), so byte-fallback emits 3 tokens, NOT 1.
    assert_eq!(spm_custom.text_tokens("⁇").unwrap(), 3);
    // "★" is UserDefined: Default matches 1 token, OrdinaryOnly falls back to 3 byte tokens.
    assert_eq!(
        spm_custom
            .text_with_special("★", SpecialTokens::Default)
            .unwrap()
            .tokens,
        1
    );
    assert_eq!(
        spm_custom
            .text_with_special("★", SpecialTokens::OrdinaryOnly)
            .unwrap()
            .tokens,
        3
    );

    // 4. chunk_with CRLF preservation, high-overlap snap guard, and >=1024B budget invariant.
    let gpt = Counter::new(
        "gpt-4o",
        Options {
            cache: None,
            exact_text: true,
        },
    )
    .unwrap();
    let crlf_doc =
        "First sentence here.\r\nSecond sentence here.\r\nThird sentence here.\r\n".repeat(30);
    let crlf_chunks = gpt
        .chunk_with(
            &crlf_doc,
            ChunkOptions {
                max_tokens: 12,
                overlap_tokens: 2,
                boundary: ChunkBoundary::Sentence,
            },
        )
        .unwrap();
    assert!(!crlf_chunks.is_empty());
    for ch in &crlf_chunks {
        assert!(ch.tokens <= 12);
        assert!(
            !ch.text.ends_with('\r') && !ch.text.starts_with('\n'),
            "Sentence boundary split CRLF: {:?}",
            ch.text
        );
    }
    let overlap_doc = "alpha beta gamma delta epsilon zeta eta theta. ".repeat(40);
    let overlap_chunks = gpt
        .chunk_with(
            &overlap_doc,
            ChunkOptions {
                max_tokens: 10,
                overlap_tokens: 8,
                boundary: ChunkBoundary::Sentence,
            },
        )
        .unwrap();
    assert!(
        overlap_chunks.len() < 400,
        "overlap snapping should not degrade to 1-char stepping (got {} chunks)",
        overlap_chunks.len()
    );
    assert!(overlap_chunks.iter().all(|c| c.tokens <= 10));

    // 5. estimate_sampled & check_context_sampled edge cases.
    assert!(matches!(
        gpt.estimate_sampled(
            "hello world",
            SampleOptions {
                max_strata: 3,
                ..SampleOptions::default()
            }
        ),
        Err(Error::Invalid(_))
    ));
    let overflow_err =
        gpt.check_context_sampled("hello world", u64::MAX, None, SampleOptions::default());
    assert!(matches!(overflow_err, Err(Error::Invalid(_))));
    let zero_ctx = gpt
        .check_context_sampled("", 100, None, SampleOptions::default())
        .unwrap();
    assert_eq!(zero_ctx.estimate.tokens, 0);
    assert_eq!(zero_ctx.context.fits, Some(true));
    let mut bimodal = " ".repeat(120_000);
    bimodal.push_str(&"x+y*z/w=1; ".repeat(6_000));
    let exact_bi = gpt.text_tokens(&bimodal).unwrap();
    let bi_check = gpt
        .check_context_sampled(
            &bimodal,
            0,
            Some(ModelLimits {
                context_window: Some(exact_bi - 1),
                max_input_tokens: None,
                max_output_tokens: None,
            }),
            SampleOptions::default(),
        )
        .unwrap();
    assert_eq!(bi_check.context.fits, Some(false));

    // --- Wave 2: Catalog, pricing, multimodal, and request-adapter fidelity ---
    // 6. PriceSheet::merge alias override, dated-snapshot isolation, and all-None tier batch pricing.
    let mut merged = PriceSheet::bundled().clone();
    let overlay = PriceSheet::empty("override").with_model(
        "openai/gpt-4o",
        Rates {
            input: Some(1_000_000),
            ..Rates::default()
        },
    );
    merged.merge(overlay);
    let merged_est = merged
        .estimate(
            "gpt-4o",
            &Usage {
                input: 1_000_000,
                ..Usage::default()
            },
        )
        .unwrap();
    assert_eq!(merged_est.total_trillionths(), 1_000_000_000_000);
    let snapshot_only_sheet = PriceSheet::empty("snap").with_model(
        "gpt-4o-2099-01-01",
        Rates {
            input: Some(9_999_000),
            ..Rates::default()
        },
    );
    assert!(matches!(
        snapshot_only_sheet.estimate(
            "gpt-4o",
            &Usage {
                input: 100,
                ..Usage::default()
            }
        ),
        Err(Error::Unsupported(_))
    ));
    let empty_tier_sheet = PriceSheet::empty("tiered").with_model(
        "gpt-4o",
        Rates {
            input: Some(2_000_000),
            batch_discount_bps: Some(5_000),
            tiers: vec![ContextTier {
                threshold: 100,
                input: None,
                output: None,
                cache_read: None,
                cache_write: None,
                reasoning: None,
            }],
            ..Rates::default()
        },
    );
    let tier_batch = empty_tier_sheet
        .estimate(
            "gpt-4o",
            &Usage {
                input: 1_000,
                batch: true,
                ..Usage::default()
            },
        )
        .unwrap();
    assert_eq!(tier_batch.tier, "batch");
    assert_eq!(tier_batch.total_trillionths(), 1_000_000_000);

    // 7. Catalog cross-gateway isolation & mistral/ prefix.
    let or_kimi = tocolo::model("openrouter/moonshotai/kimi-k3.1-pro").unwrap();
    assert!(or_kimi.id.eq_ignore_ascii_case("moonshotai/kimi-k3.1-pro"));
    assert_ne!(or_kimi.provider, "cloudflare");
    let cf_kimi = tocolo::model("cloudflare/moonshotai/kimi-k2.7-code").unwrap();
    assert_eq!(cf_kimi.id, "moonshotai/Kimi-K2.7-Code");
    assert_ne!(cf_kimi.provider, "openrouter");
    assert!(tocolo::model("vertex/gpt-4o").is_none());
    assert!(tocolo::model("mistral/mistral-large-4-0").is_some());

    // 8. Gemini validation (duration >= u64::MAX, non-number fps, multi-part thought, functionResponse tool_call_id).
    let gem_bad_fps: GeminiRequest = serde_json::from_str(
        r#"{"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"video/mp4","data":"AAAA"},"videoMetadata":{"startOffset":"0s","endOffset":"2s","fps":"fast"}}]}]}"#,
    )
    .unwrap();
    assert!(matches!(gem_bad_fps.to_canonical(), Err(Error::Invalid(_))));
    let gem_big_dur: GeminiRequest = serde_json::from_str(
        r#"{"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"video/mp4","data":"AAAA"},"videoMetadata":{"startOffset":"0s","endOffset":"18446744073709551.616s"}}]}]}"#,
    )
    .unwrap();
    assert!(matches!(gem_big_dur.to_canonical(), Err(Error::Invalid(_))));
    let gem_multi_thought: GeminiRequest = serde_json::from_str(
        r#"{"contents":[{"role":"model","parts":[{"text":"first","thought":true},{"text":"second","thought":true},{"text":"final"}]}]}"#,
    )
    .unwrap();
    let canon_mt = gem_multi_thought.to_canonical().unwrap();
    assert_eq!(
        canon_mt.messages[0].reasoning_content.as_deref(),
        Some("first")
    );
    assert_eq!(canon_mt.messages[0].content.len(), 2);
    let gem_fn_resp: GeminiRequest = serde_json::from_str(
        r#"{"contents":[{"role":"user","parts":[{"functionResponse":{"name":"lookup","response":{"ok":true}}}]}]}"#,
    )
    .unwrap();
    let canon_fr = gem_fn_resp.to_canonical().unwrap();
    assert_eq!(canon_fr.messages[0].tool_call_id.as_deref(), Some("lookup"));

    // 9. profile_request: Gemma 4 non-Gemini routing, generic_chat call.id parity, bad PriceSheet propagation.
    let gemma4 = Counter::new("google/gemma-4-12B-it", Options::default()).unwrap();
    let tool_call_req = Request {
        system: None,
        messages: vec![Message {
            role: Role::Assistant,
            name: None,
            content: vec![ContentPart::Text {
                text: "answer".into(),
            }],
            tool_calls: vec![ToolCall {
                id: Some("call_12345".into()),
                name: "search".into(),
                arguments: r#"{"q":"rust"}"#.into(),
            }],
            tool_call_id: None,
            reasoning_content: None,
        }],
        tools: Vec::new(),
        response_format: None,
    };
    assert!(matches!(
        gemma4.profile_request(&tool_call_req, None),
        Err(Error::Artifact(_))
    ));
    let grok_cnt = grok.count_request(&tool_call_req).unwrap();
    let grok_prof = grok.profile_request(&tool_call_req, None).unwrap();
    assert_eq!(grok_prof.total, grok_cnt.total);
    assert_eq!(
        grok_prof.sections.iter().map(|s| s.tokens).sum::<u64>(),
        grok_prof.total
    );
    let bad_sheet = PriceSheet::empty("bad").with_model(
        "gpt-4o",
        Rates {
            input: Some(1_000_000),
            batch_discount_bps: Some(10_001),
            ..Rates::default()
        },
    );
    let simple_req = Request {
        system: None,
        messages: vec![Message::text(Role::User, "hello world")],
        tools: Vec::new(),
        response_format: None,
    };
    assert!(matches!(
        gpt.profile_request(&simple_req, Some(&bad_sheet)),
        Err(Error::Invalid(_))
    ));

    // 10. Anthropic Document cache_control guard & binary base64 MIME guard.
    let anth_doc_cc: AnthropicMessages = serde_json::from_str(
        r#"{"messages":[{"role":"user","content":[{"type":"document","source":{"type":"text","media_type":"text/plain","data":"hello","content":[{"type":"text","text":"ignored","cache_control":{"type":"ephemeral"}}]}}]}]}"#,
    )
    .unwrap();
    assert_eq!(
        claude
            .anthropic_messages_detailed(&anth_doc_cc)
            .unwrap()
            .cached_input_tokens,
        None
    );
    let anth_bin_doc: AnthropicMessages = serde_json::from_str(
        r#"{"messages":[{"role":"user","content":[{"type":"document","source":{"type":"base64","media_type":"application/octet-stream","data":"aGVsbG8="}}]}]}"#,
    )
    .unwrap();
    assert!(matches!(
        claude.anthropic_messages_detailed(&anth_bin_doc),
        Err(Error::Unsupported(_))
    ));

    // 11. Upfront modality check on pdf_file / audio_file before filesystem I/O.
    let text_only = Counter::new("text-embedding-3-small", Options::default()).unwrap();
    assert!(matches!(
        text_only.pdf_file("/nonexistent-tocolo-file-99999.pdf"),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        text_only.audio_file(
            "/nonexistent-tocolo-file-99999.wav",
            AudioDirection::Input,
            false
        ),
        Err(Error::Unsupported(_))
    ));
    // Truncated OGG page 0 parity: audio_bytes returns Error::Invalid (matching audio_file).
    let rt = Counter::new("gpt-realtime-2.1", Options::default()).unwrap();
    assert!(matches!(
        rt.audio_bytes(b"OggS\x00\x02", AudioDirection::Input, false),
        Err(Error::Invalid(_))
    ));

    // --- Wave 3: O(N log N) BatchPlanner FFD & StreamCounter::reset() shrink ---
    let items_10k: Vec<u64> = (0..10_000).map(|i| 10 + (i % 97) as u64).collect();
    let batches = BatchPlanner {
        max_tokens: 1_000,
        max_items: 32,
        overhead_tokens: 10,
    }
    .plan(&items_10k, BatchOrder::FirstFitDecreasing)
    .unwrap();
    let packed_count: usize = batches.iter().map(|b| b.items.len()).sum();
    assert_eq!(packed_count, 10_000);
    assert!(
        batches
            .iter()
            .all(|b| b.tokens <= 1_000 && b.items.len() <= 32)
    );
}

#[test]
fn with_model_overrides_aliases_without_overwriting_dated_snapshots() {
    let usage = Usage {
        input: 1,
        ..Default::default()
    };
    let rates = |input| tocolo::Rates {
        input: Some(input),
        ..Default::default()
    };
    let mut sheet = PriceSheet::bundled()
        .clone()
        .with_model("openai/gpt-4o", rates(7));
    let counter = Counter::new("openai/gpt-4o", Options::default()).unwrap();
    assert_eq!(
        counter
            .estimate_cost(&usage, Some(&sheet))
            .unwrap()
            .total_trillionths(),
        7
    );
    sheet = sheet
        .with_model("gpt-4o", rates(11))
        .with_model("gpt-4o-2099-01-01", rates(19));
    for (id, expected) in [
        ("openai/gpt-4o", 11),
        ("gpt-4o", 11),
        ("gpt-4o-2099-01-01", 19),
        ("gpt-4o-2099-01-02", 11),
    ] {
        assert_eq!(
            sheet.estimate(id, &usage).unwrap().total_trillionths(),
            expected
        );
        let counter = Counter::new(id, Options::default()).unwrap();
        assert_eq!(
            counter
                .estimate_cost(&usage, Some(&sheet))
                .unwrap()
                .total_trillionths(),
            expected
        );
    }
}

#[test]
fn counter_prices_respect_the_requested_id_after_sorting_and_cloning() {
    use tocolo::{CompareOptions, CurrencyPricing, compare_text};
    let sheet = PriceSheet::from_json(
        r#"{"source":"contract","models":{
        "gpt-4o":{"input":11},
        "openrouter/openai/gpt-4o":{"input":17},
        "gpt-4o-2099-01-01":{"input":19}
    }}"#,
    )
    .unwrap();
    let local = CurrencyPricing::Local {
        currency: "KRW".into(),
        prices: sheet.clone(),
    };
    let usage = Usage {
        input: 1,
        ..Default::default()
    };
    let ids = ["gpt-4o-2099-01-01", "openrouter/openai/gpt-4o", "gpt-4o"];
    let counters = ids.map(|id| Counter::new(id, Options::default()).unwrap());
    for (id, counter) in ids.into_iter().zip(&counters) {
        let cloned = counter.clone();
        assert_eq!(cloned.model().id, "gpt-4o");
        assert_eq!(
            cloned.estimate_cost(&usage, Some(&sheet)).unwrap(),
            sheet.estimate(id, &usage).unwrap()
        );
        assert_eq!(
            cloned.currency_cost(&usage, &local).unwrap(),
            local.estimate(id, &usage).unwrap()
        );
        assert_eq!(
            cloned.estimate_cost(&usage, None).unwrap(),
            PriceSheet::bundled().estimate(id, &usage).unwrap()
        );
    }
    let rows = compare_text(
        &counters,
        "Hello",
        CompareOptions {
            price_sheet: Some(&sheet),
            sort_by_cost: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rows.len(), 3);
    for (row, (requested, cost)) in
        rows.iter()
            .zip([(None, "11"), (Some(ids[1]), "17"), (Some(ids[0]), "19")])
    {
        assert_eq!(row.model, "gpt-4o");
        assert_eq!(row.requested_model.as_deref(), requested);
        assert_eq!(row.cost_trillionths_usd.as_deref(), Some(cost));
        let json = serde_json::to_value(row).unwrap();
        assert_eq!(json.get("requested_model").is_some(), requested.is_some());
        assert_eq!(
            &serde_json::from_value::<tocolo::ModelComparison>(json).unwrap(),
            row
        );
    }
}

#[test]
fn astra_audio_rates_follow_canonical_id_across_tier_and_currency_boundaries() {
    use tocolo::{CurrencyPricing, Rates};
    let sheet = PriceSheet::bundled();
    let aliases = [
        "openai/gpt-6.3-astra",
        "openrouter/openai/gpt-6.3-astra",
        "GPT-6.3-ASTRA",
    ];
    for (billable, tier, rate) in [
        (272_000, "standard", 8_000_000_u128),
        (272_001, "long_context", 16_000_000),
    ] {
        let usage = Usage {
            input_audio: billable,
            ..Default::default()
        };
        let direct = sheet.estimate("gpt-6.3-astra", &usage).unwrap();
        assert_eq!(direct.tier, tier);
        assert_eq!(direct.total_trillionths(), u128::from(billable) * rate);
        for id in aliases {
            assert_eq!(sheet.estimate(id, &usage).unwrap(), direct, "{id}");
        }
    }

    // Directly keyed local overrides still need the model's billing semantics.
    // A distinct audio rate, however, must never inherit the standard text rate.
    for (audio, total) in [(5, "20"), (7, "14")] {
        let pricing = CurrencyPricing::Local {
            currency: "KRW".into(),
            prices: PriceSheet::empty("example").with_model(
                aliases[0],
                Rates {
                    input: Some(5),
                    input_audio: Some(audio),
                    long_context_threshold: Some(1),
                    long_input: Some(10),
                    ..Default::default()
                },
            ),
        };
        let usage = Usage {
            input_audio: 2,
            ..Default::default()
        };
        for id in [aliases[0], "gpt-6.3-astra"] {
            assert_eq!(
                pricing.estimate(id, &usage).unwrap().total_trillionths,
                total
            );
        }
    }
}

#[test]
fn local_currency_tariff_keeps_tiers_and_does_not_fall_back_to_usd() {
    use tocolo::CurrencyPricing;
    let local: CurrencyPricing = serde_json::from_str(
        r#"{
        "kind":"local", "currency":"KRW",
        "prices":{"source":"local example","models":{"gpt-4o":{
            "input":1250000000,"output":2000000000,
            "long_context_threshold":2000,"long_input":1500000000,
            "batch_discount_bps":5000
        }}}
    }"#,
    )
    .unwrap();
    let counter = tocolo::Counter::new("gpt-4o", Default::default()).unwrap();
    let fee = counter
        .currency_cost(
            &Usage {
                input: 1000,
                output: 100,
                batch: true,
                ..Default::default()
            },
            &local,
        )
        .unwrap();
    assert_eq!(fee.currency, "KRW");
    assert_eq!(fee.source, "local example");
    assert_eq!(fee.total, "0.725000000000");
    assert_eq!(fee.trillionths["input"], "625000000000");
    assert!(fee.exchange_rate.is_none());
    assert_eq!(
        local
            .estimate(
                "openai/gpt-4o",
                &Usage {
                    input: 3000,
                    ..Default::default()
                }
            )
            .unwrap()
            .total,
        "4.500000000000"
    );
    assert!(local.estimate("gpt-4o-mini", &Usage::default()).is_err());
    let json = serde_json::to_value(&fee).unwrap();
    assert!(json.get("total_usd").is_none());
    assert_eq!(fee, serde_json::from_value(json).unwrap());
}

#[test]
fn currency_conversion_rounds_per_line_to_even_without_intermediate_overflow() {
    use tocolo::{CurrencyPricing, ExchangeRate};
    let quote = |n, d, price| CurrencyPricing::ConvertUsd {
        currency: "EUR".into(),
        prices: Some(PriceSheet::empty("contract").with_model(
            "private",
            tocolo::Rates {
                input: Some(price),
                output: Some(price),
                ..Default::default()
            },
        )),
        rate: ExchangeRate {
            numerator: n,
            denominator: d,
            source: "example".into(),
        },
    };
    let usage = Usage {
        input: 1,
        output: 3,
        ..Default::default()
    };
    let fee = quote(1, 2, 1).estimate("private", &usage).unwrap();
    assert_eq!(fee.trillionths["input"], "0");
    assert_eq!(fee.trillionths["output"], "2");
    assert_eq!(fee.total_trillionths, "2");
    assert_eq!(fee.exchange_rate.unwrap().denominator, 2);
    let large = Usage {
        input: u64::MAX,
        ..Default::default()
    };
    let n = u64::MAX;
    assert_eq!(
        quote(n, n, n)
            .estimate("private", &large)
            .unwrap()
            .total_trillionths,
        (u128::from(n) * u128::from(n)).to_string()
    );
    assert!(quote(2, 1, n).estimate("private", &large).is_err());
    assert!(
        quote(1, 0, n)
            .estimate("private", &Usage::default())
            .is_err()
    );
    assert!(quote(0, 1, n).estimate("private", &usage).is_err());
    for n in 1..=17u64 {
        for d in 1..=23u64 {
            let fee = quote(n, d, 71).estimate("private", &usage).unwrap();
            let expected =
                |tokens: u64| ((tokens * n * 71) as f64 / d as f64).round_ties_even() as u64;
            assert_eq!(
                fee.total_trillionths,
                (expected(1) + expected(3)).to_string()
            );
        }
    }
}

#[test]
fn currency_requests_require_a_source_and_explicit_units() {
    use tocolo::{CurrencyPricing, ExchangeRate};
    for currency in ["", "usd", "KR", "EURO", "￥", "US1"] {
        let bad = CurrencyPricing::Local {
            currency: currency.into(),
            prices: PriceSheet::empty("fixture"),
        };
        assert!(matches!(
            bad.estimate("gpt-4o", &Usage::default()),
            Err(tocolo::Error::Invalid(_))
        ));
    }
    let bad = CurrencyPricing::ConvertUsd {
        currency: "EUR".into(),
        prices: None,
        rate: ExchangeRate {
            numerator: 1,
            denominator: 1,
            source: " ".into(),
        },
    };
    assert!(bad.estimate("gpt-4o", &Usage::default()).is_err());
    for json in [
        r#"{"kind":"local","currency":"KRW"}"#,
        r#"{"kind":"convert_usd","currency":"KRW","rate":{"numerator":1.5,"denominator":1,"source":"x"}}"#,
    ] {
        assert!(serde_json::from_str::<CurrencyPricing>(json).is_err());
    }
}

#[test]
fn serialized_totals_must_be_unsigned_and_fit_in_u128() {
    use tocolo::{CostEstimate, CurrencyCost, CurrencyPricing};
    let prices = PriceSheet::empty("sample").with_model(
        "m",
        tocolo::Rates {
            input: Some(u64::MAX),
            ..Default::default()
        },
    );
    let usage = Usage {
        input: u64::MAX,
        ..Default::default()
    };
    let mut cost = prices.estimate("m", &usage).unwrap();
    let local = CurrencyPricing::Local {
        currency: "KRW".into(),
        prices,
    }
    .estimate("m", &usage)
    .unwrap();
    let expected = u128::from(u64::MAX).pow(2);
    assert_eq!(cost.checked_total_trillionths(), Some(expected));
    let mut usd_json = serde_json::to_value(&cost).unwrap();
    let mut local_json = serde_json::to_value(&local).unwrap();
    assert_eq!(
        serde_json::from_value::<CostEstimate>(usd_json.clone()).unwrap(),
        cost
    );
    assert_eq!(
        serde_json::from_value::<CurrencyCost>(local_json.clone()).unwrap(),
        local
    );
    for bad in [
        "",
        "1.0",
        "+1",
        "-1",
        "42 ",
        "1e10",
        "340282366920938463463374607431768211456",
    ] {
        cost.total_trillionths_usd = bad.into();
        assert_eq!(cost.checked_total_trillionths(), None);
        usd_json["total_trillionths_usd"] = bad.into();
        local_json["total_trillionths"] = bad.into();
        assert!(serde_json::from_value::<CostEstimate>(usd_json.clone()).is_err());
        assert!(serde_json::from_value::<CurrencyCost>(local_json.clone()).is_err());
    }
}

#[test]
fn projected_cost_folds_only_missing_input_rates_before_rounding() {
    use tocolo::{CompareOptions, Rates};
    let c = Counter::new("gpt-6.3-astra", Options::default()).unwrap();
    let prices = PriceSheet::empty("sample").with_model(
        "gpt-6.3-astra",
        Rates {
            input: Some(1),
            batch_discount_bps: Some(5000),
            cache_read: Some(8),
            ..Default::default()
        },
    );
    let options = CompareOptions {
        price_sheet: Some(&prices),
        batch_pricing: true,
        cache_read_tokens: 1,
        ..Default::default()
    };
    let projected = options.estimate_cost(&c, 3, 1).unwrap();
    assert_eq!(projected.trillionths_usd["cache_read"], "4");
    assert_eq!(projected.trillionths_usd["input"], "1");
    assert_eq!(projected.total_trillionths(), 5);
    assert!(options.estimate_cost(&c, 3, 4).is_err());
    assert!(options.estimate_cost(&c, u64::MAX, u64::MAX).is_err());
    assert!(
        c.estimate_cost(
            &Usage {
                input_audio: 2,
                ..Default::default()
            },
            Some(&prices)
        )
        .is_err()
    );
}

#[test]
fn muse_rates_stay_separate_from_free_and_earlier_routes() {
    let sheet = PriceSheet::bundled();
    for (id, input, output, cached) in [
        ("meta/muse-ember-1.1", 70_000, 350_000, 2_000),
        ("meta/muse-spark-1.3", 1_250_000, 4_250_000, 150_000),
        ("meta/muse-spark-1.3-contributor", 100_000, 200_000, 2_000),
    ] {
        let rate = &sheet.models[id];
        assert_eq!(rate.input, Some(input));
        assert_eq!(rate.output, Some(output));
        assert_eq!(rate.cache_read, Some(cached));
        assert_eq!(rate.long_context_threshold, None);
        let model = tocolo::model(&format!("openrouter/{id}")).unwrap();
        assert_eq!(model.id, id);
        let limits = model.limits.unwrap();
        assert_eq!(limits.context_window, Some(1_048_576));
        assert_eq!(model.single_user, id == "meta/muse-ember-1.1");
    }
    assert_eq!(
        sheet.models["meta/muse-ember"].long_context_threshold,
        Some(200_000)
    );
    assert!(
        sheet
            .estimate("meta/muse-ember-1.1:free", &Usage::default())
            .is_err()
    );
}

#[test]
fn muse_direct_and_gateway_keep_distinct_ids_and_overrides() {
    let sheet = PriceSheet::bundled();
    for (direct, route) in [
        ("muse-wonder-1.0", "meta/muse-wonder"),
        ("muse-ember-1.0", "meta/muse-ember"),
        ("muse-ember-1.1", "meta/muse-ember-1.1"),
        ("muse-spark-1.1", "meta/muse-spark-1.1"),
        ("muse-spark-1.2", "meta/muse-spark-1.2"),
        (
            "muse-spark-1.2-contributor",
            "meta/muse-spark-1.2-contributor",
        ),
        ("muse-spark-1.3", "meta/muse-spark-1.3"),
        (
            "muse-spark-1.3-contributor",
            "meta/muse-spark-1.3-contributor",
        ),
    ] {
        let native = tocolo::model(direct).unwrap();
        assert_eq!(native.id, direct);
        assert!(!native.single_user);
        assert_eq!(native.limits.unwrap().context_window, Some(1_048_576));
        let gateway = format!("openrouter/{route}");
        assert_eq!(tocolo::model(&gateway).unwrap().id, route);
        let mut changed = sheet.models[direct].clone();
        changed.input = Some(42);
        let custom = sheet.clone().with_model(direct, changed);
        let unit = Usage {
            input: 1,
            ..Default::default()
        };
        assert_eq!(
            custom.estimate(direct, &unit).unwrap().total_trillionths(),
            42
        );
        assert_eq!(
            custom
                .estimate(&gateway, &unit)
                .unwrap()
                .total_trillionths(),
            u128::from(sheet.models[route].input.unwrap())
        );
    }
}

#[test]
fn muse_ember_direct_tier_counts_cached_tokens_and_reprices_the_whole_request() {
    let sheet = PriceSheet::bundled();
    for (cached, multiplier) in [(1, 1_u128), (2, 3)] {
        let usage = Usage {
            input: 199_999,
            cache_read: cached,
            output: 1,
            ..Default::default()
        };
        let cost = sheet.estimate("muse-ember-1.0", &usage).unwrap();
        assert_eq!(
            cost.total_trillionths(),
            (199_999 * 100_000 + u128::from(cached) * 4_000 + 500_000) * multiplier
        );
    }
}

#[test]
fn merge_preserves_distinct_canonical_and_gateway_keys_from_same_overlay() {
    let mut sheet = PriceSheet::bundled().clone();
    let overlay = PriceSheet::from_json(
        r#"{"source":"overlay","models":{
            "gpt-4o": {"input": 2500000, "output": 10000000},
            "openrouter/openai/gpt-4o": {"input": 3000000, "output": 12000000}
        }}"#,
    )
    .unwrap();
    sheet.merge(overlay);
    let unit = Usage {
        input: 1_000_000,
        ..Default::default()
    };
    assert_eq!(
        sheet.estimate("gpt-4o", &unit).unwrap().total_trillionths(),
        2_500_000_000_000
    );
    assert_eq!(
        sheet
            .estimate("openrouter/openai/gpt-4o", &unit)
            .unwrap()
            .total_trillionths(),
        3_000_000_000_000
    );
}
