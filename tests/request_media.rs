use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use serde_json::{Value, json};
use tocolo::{ContentPart, Counter, Error, GeminiRequest, Options};

fn inline(mime: &str, data: &str) -> Value {
    json!({"inlineData": {"mimeType": mime, "data": data}})
}

fn generation(parts: Vec<Value>) -> GeminiRequest {
    serde_json::from_value(json!({"contents":[{"role":"user","parts":parts}]})).unwrap()
}

fn tool_result(part: Value) -> Value {
    json!({"functionResponse":{"name":"lookup","response":{"status":"ok"},"parts":[part]}})
}

#[cfg(feature = "wav")]
#[test]
fn gemini_transcription_reports_only_the_audio_it_can_measure() {
    let model = "gemini-3.5-transcribe-preview";
    let c = Counter::new(model, Options::default()).unwrap();
    let wav = include_bytes!("fixtures/silence.wav");
    let audio = inline("audio/wav", &URL_SAFE_NO_PAD.encode(wav));
    let estimate = c
        .audio_bytes(wav, tocolo::AudioDirection::Input, false)
        .unwrap();
    for key in ["audioTranscriptionConfig", "audio_transcription_config"] {
        let mut body = json!({"model":model,"contents":[{"role":"user","parts":[audio]}]});
        body["generationConfig"] = json!({(key): {"languageCodes":["ko-KR"]}});
        let req = serde_json::from_value(body).unwrap();
        let result = c.gemini_request_detailed(&req).unwrap();
        assert_eq!(result.total, estimate.tokens);
        assert_eq!(result.breakdown.audio, result.total);
        assert_eq!(
            result.warnings,
            ["gemini_audio_transcription_config_not_counted"]
        );
        #[cfg(feature = "cli")]
        {
            let profile = c.profile_gemini(&req, None).unwrap();
            assert_eq!(profile.breakdown, result.breakdown);
            // A profile can also report missing pricing for this preview.
            assert!(profile.warnings.contains(&result.warnings[0]));
        }
    }
}

#[test]
fn every_gemini_inline_path_accepts_protojson_bytes() {
    let c = Counter::new("gemini-4-argon", Options::default()).unwrap();
    let expected = c.text("한글🌏").unwrap().tokens;
    for data in [
        "7ZWc6riA8J+Mjw==",
        "7ZWc6riA8J+Mjw",
        "7ZWc6riA8J-Mjw==",
        "7ZWc6riA\r\n8J-Mjw",
    ] {
        let text = inline("text/plain; charset=utf-8", data);
        let req = generation(vec![text.clone(), tool_result(text)]);
        let native = c.gemini_request_detailed(&req).unwrap();
        assert_eq!(native.breakdown.text, expected);
        assert_eq!(
            native.breakdown.tools,
            expected
                + c.text("lookup").unwrap().tokens
                + c.text("status").unwrap().tokens
                + c.text("ok").unwrap().tokens
        );
        assert_eq!(
            c.count_request(&req.to_canonical().unwrap()).unwrap().total,
            native.total
        );
    }
    let mut wav = *include_bytes!("fixtures/silence.wav");
    wav[49] = 0xff;
    wav[50] = 0xff;
    let encoded = URL_SAFE_NO_PAD.encode(wav);
    assert!(encoded.contains('_'));
    let req: GeminiRequest = serde_json::from_value(json!({
        "content": {"parts": [inline("audio/wav", &encoded)]}
    }))
    .unwrap();
    assert!(
        matches!(&req.to_canonical().unwrap().messages[0].content[0],
        ContentPart::AudioBytes { data } if data.as_slice() == wav)
    );
    for bad in [
        "A",
        "YQ=",
        "YQ===",
        "YX",
        "7ZWc6riA8J+M_w==",
        "7ZWc6riA8J-Mj/==",
    ] {
        // Exercise bytes directly, so invalid UTF-8 cannot hide invalid Base64.
        let req = generation(vec![inline("application/pdf", bad)]);
        assert!(
            matches!(req.to_canonical(), Err(Error::Invalid(_))),
            "{bad}"
        );
    }
}

fn video(metadata: Value) -> GeminiRequest {
    let mut part = inline("video/mp4", "AAAA");
    part["videoMetadata"] = metadata;
    generation(vec![part])
}

#[test]
fn gemini_does_not_count_whole_files_for_unsupported_slices() {
    let c = Counter::new("gemini-4-hydrogen", Options::default()).unwrap();
    let pdf = inline(
        "application/pdf",
        &STANDARD.encode(include_bytes!("fixtures/two-pages.pdf")),
    );
    let wav = inline(
        "audio/wav",
        &STANDARD.encode(include_bytes!("fixtures/silence.wav")),
    );
    let sheet = inline("application/vnd.ms-excel", "AAAA");
    for (base, field, settings) in [
        (&pdf, "documentMetadata", json!({})),
        (&pdf, "documentMetadata", json!({"startPage":1,"endPage":1})),
        (
            &pdf,
            "document_metadata",
            json!({"content_layers":["PAGE_TEXT"]}),
        ),
        (&wav, "audioMetadata", json!({"endOffset":"0.01s"})),
        (&wav, "audio_metadata", json!({"start_offset":"0.01s"})),
        (&sheet, "spreadsheetMetadata", json!({"sheetIndex":0})),
        (
            &sheet,
            "spreadsheet_metadata",
            json!({"visible_cells":"A1"}),
        ),
    ] {
        let mut part = base.clone();
        part[field] = settings;
        for req in [
            generation(vec![part.clone()]),
            generation(vec![tool_result(part)]),
        ] {
            assert!(matches!(req.to_canonical(), Err(Error::Unsupported(_))));
            assert!(matches!(
                c.gemini_request_detailed(&req),
                Err(Error::Unsupported(_))
            ));
        }
    }
    let mut with_null = pdf.clone();
    with_null["documentMetadata"] = Value::Null;
    assert_eq!(generation(vec![with_null]), generation(vec![pdf]));
}

#[test]
fn gemini_video_layers_require_a_supported_visual_selection() {
    let c = Counter::new("gemini-4-hydrogen", Options::default()).unwrap();
    for layers in [
        Value::Null,
        json!([]),
        json!(["FRAMES"]),
        json!(["AUDIO", "FRAMES"]),
        json!(["FRAMES", "AUDIO"]),
    ] {
        let req = video(json!({"endOffset":"2s","contentLayers":layers}));
        assert_eq!(
            c.gemini_request_detailed(&req).unwrap().breakdown.video,
            140
        );
        assert!(req.to_canonical().is_ok());
    }
    for layers in [
        json!(["AUDIO"]),
        json!(["TRANSCRIPT"]),
        json!(["FRAMES", "TRANSCRIPT"]),
    ] {
        let mut part = inline("video/mp4", "AAAA");
        part["video_metadata"] = json!({"end_offset":"2s","content_layers":layers});
        for req in [
            generation(vec![part.clone()]),
            generation(vec![tool_result(part)]),
        ] {
            assert!(matches!(req.to_canonical(), Err(Error::Unsupported(_))));
            assert!(matches!(
                c.gemini_request_detailed(&req),
                Err(Error::Unsupported(_))
            ));
        }
    }
    for meta in [
        json!({"endOffset":"2s","contentLayers":"FRAMES"}),
        json!({"endOffset":"2s","contentLayers":[{}]}),
        json!({"endOffset":"2s","contentLayers":[],"content_layers":[]}),
    ] {
        let req = video(meta);
        assert!(matches!(req.to_canonical(), Err(Error::Invalid(_))));
        assert!(matches!(
            c.gemini_request_detailed(&req),
            Err(Error::Invalid(_))
        ));
    }
}

#[test]
fn gemini_samples_the_original_interval_before_rounding_to_milliseconds() {
    let c = Counter::new("gemini-4-argon", Options::default()).unwrap();
    for (start, end, fps, frames) in [
        ("0s", "1.999999999s", 1.0, 1),
        ("0s", "2s", 1.0, 2),
        ("1.0001s", "2.000099999s", 2.0, 1),
        ("1.0001s", "2.0001s", 2.0, 2),
        ("0s", "0.119999999s", 25.0, 2),
        ("0s", "0.120000001s", 25.0, 3),
        ("0s", "3.999999999s", 0.5, 1),
        ("0s", "4s", 0.5, 2),
        ("315575999998.000000001s", "315576000000s", 1.0, 1),
        ("0s", "0s", 1.0, 0),
    ] {
        let req = video(json!({"startOffset":start,"endOffset":end,"fps":fps}));
        let actual = c.gemini_request_detailed(&req).unwrap().breakdown.video;
        assert_eq!(actual, frames * 70, "{start} to {end} at {fps} fps");
    }
}

#[test]
fn gemini_clips_are_translation_invariant_at_submillisecond_precision() {
    let ms = |meta| match video(meta).to_canonical().unwrap().messages[0].content[0] {
        ContentPart::Video { duration_ms, .. } => duration_ms,
        _ => panic!("expected video metadata"),
    };
    // The input range is measured before rounding the interval to milliseconds.
    assert_eq!(ms(json!({"endOffset":"1.0002s"})), 1001);
    assert_eq!(
        ms(json!({"start_offset":"0.0004s","end_offset":"1.0006s"})),
        1001
    );
    assert_eq!(
        ms(json!({"startOffset":"60s","endOffset":"60.000000001s"})),
        1
    );
    assert_eq!(
        ms(json!({"startOffset":"315575999999.999999999s","endOffset":"315576000000s"})),
        1
    );
    assert_eq!(ms(json!({"startOffset":"9.002s","endOffset":"9.0020s"})), 0);
    for meta in [
        json!({"startOffset":"0.0002s","endOffset":"0.0001s"}),
        json!({"startOffset":"1s","start_offset":"0s","endOffset":"2s"}),
        json!({"endOffset":"3s","end_offset":"2s"}),
    ] {
        assert!(matches!(video(meta).to_canonical(), Err(Error::Invalid(_))));
    }
    for input in [
        "1.",
        "1.s",
        ".s",
        "1.0000000001s",
        "-1s",
        "NaNs",
        "1e3s",
        "+2s",
        "315576000001s",
    ] {
        assert!(
            matches!(
                video(json!({"endOffset":input})).to_canonical(),
                Err(Error::Invalid(_))
            ),
            "{input}"
        );
    }
}

#[test]
fn gemini_rejects_conflicting_inline_types_at_each_level() {
    let png = STANDARD.encode(include_bytes!("fixtures/square.png"));
    let wav = STANDARD.encode(include_bytes!("fixtures/silence.wav"));
    for (mime, b64) in [
        ("image/jpeg", &png),
        ("image/bogus", &png),
        ("audio/mp3", &wav),
        ("audio/flac", &wav),
        ("audio/ogg", &wav),
        ("audio/opus", &wav),
    ] {
        let part = inline(mime, b64);
        let embedding =
            serde_json::from_value::<GeminiRequest>(json!({"content":{"parts":[part]}})).unwrap();
        for req in [
            generation(vec![part.clone()]),
            generation(vec![tool_result(part)]),
            embedding,
        ] {
            assert!(
                matches!(req.to_canonical(), Err(Error::Invalid(_))),
                "{mime}"
            );
        }
    }
    generation(vec![
        inline("Image/PNG", &png),
        inline("audio/x-wav; charset=binary", &wav),
    ])
    .to_canonical()
    .unwrap();
    for invalid in [
        inline("audio/aiff", &wav),
        inline("audio/x-aiff", &STANDARD.encode(b"FORM\0\0\0\x04AIFC")),
        inline("audio/opus", &STANDARD.encode(b"OggS")),
    ] {
        for part in [invalid.clone(), tool_result(invalid)] {
            assert!(matches!(
                generation(vec![part]).to_canonical(),
                Err(Error::Invalid(_))
            ));
        }
    }
}

fn chat(part: Value) -> Result<tocolo::Request, Error> {
    let req: tocolo::ChatRequest =
        serde_json::from_value(json!({"messages":[{"role":"user","content":[part]}]})).unwrap();
    req.to_canonical()
}

fn responses(part: Value) -> Result<tocolo::Request, Error> {
    let req: tocolo::ResponsesRequest =
        serde_json::from_value(json!({"input":[{"role":"user","content":[part]}]}))
            .map_err(|e| Error::Invalid(e.to_string()))?;
    req.to_canonical()
}

#[test]
fn openai_checks_the_declared_format_on_messages_and_tool_results() {
    let png = STANDARD.encode(include_bytes!("fixtures/square.png"));
    let wav = STANDARD.encode(include_bytes!("fixtures/silence.wav"));
    let url = format!("data:image/png;base64,{png}");
    let image = |url: &str| json!({"type":"input_image","image_url":url});
    for mime in ["text/plain", "image/jpeg"] {
        let wrong = format!("data:{mime};base64,{png}");
        assert!(chat(json!({"type":"image_url","image_url":{"url":wrong}})).is_err());
        assert!(responses(image(&wrong)).is_err());
        let tool: tocolo::ResponsesRequest = serde_json::from_value(json!({
            "input":[{"type":"function_call_output","call_id":"call_1","output":[image(&wrong)]}]
        }))
        .unwrap();
        assert!(tool.to_canonical().is_err());
    }
    assert!(responses(image(&url)).is_ok());
    assert!(chat(json!({"type":"image_url","image_url":{"url":url}})).is_ok());
    assert!(
        chat(json!({"type":"input_audio","input_audio":{"format":"flac","data":wav}})).is_err()
    );
    for part in [
        json!({"type":"input_audio","audio_url":format!("data:audio/mp3;base64,{wav}")}),
        json!({"type":"input_file","file_data":format!("data:audio/ogg;base64,{wav}")}),
        json!({"type":"input_file","file_data":format!("data:image/webp;base64,{png}")}),
        json!({"type":"input_file","file_data":url,"file_url":"https://example.invalid/file"}),
        json!({"type":"input_file","file_id":"remote","file_data":url}),
        json!({"type":"input_image","file_id":"remote","image_url":url}),
    ] {
        assert!(responses(part.clone()).is_err(), "{}", part["type"]);
    }
    assert!(chat(json!({"type":"file","file":{"file_id":"remote","file_data":url}})).is_err());
    assert!(responses(json!({"type":"input_image","file_id":null,"image_url":url})).is_ok());
    // Other wire protocols retain their original Base64 requirements.
    assert!(chat(json!({"type":"input_audio","input_audio":{"format":"wav","data":wav.trim_end_matches('=')}})).is_err());
}

#[test]
fn openai_inline_json_files_count_utf8_like_named_files() {
    let payload = STANDARD.encode(r#"{"키":"value"}"#);
    let raw = json!({"type":"input_file","file_data":payload,"filename":"item.json"});
    let uri = json!({"type":"input_file","file_data":format!("data:application/json;charset=utf-8;base64,{payload}")});
    let a = responses(raw).unwrap();
    assert!(
        matches!(&a.messages[0].content[0], ContentPart::Text { text } if text == r#"{"키":"value"}"#)
    );
    assert_eq!(responses(uri).unwrap(), a);
}

fn resolved(parts: Vec<Value>, level: &str) -> GeminiRequest {
    serde_json::from_value(json!({
        "generation_config":{"media_resolution":level},
        "contents":[{"parts":parts}]
    }))
    .unwrap()
}

#[cfg(all(feature = "image", feature = "wav"))]
#[test]
fn gemini_media_resolution_is_per_part_and_flows_through_the_tool_history() {
    use tocolo::{AudioDirection, Quality, TrimOptions};
    let c = Counter::new("gemini-4-argon", Options::default()).unwrap();
    let png = inline(
        "image/png",
        &URL_SAFE_NO_PAD.encode(include_bytes!("fixtures/square.png")),
    );
    let wav = include_bytes!("fixtures/silence.wav");
    let mut clip = inline("video/mp4", "AAAA");
    clip["video_metadata"] = json!({"start_offset":"0.125s","end_offset":"2.5s"});
    let mut low = png.clone();
    low["mediaResolution"] = json!({"level":"MEDIA_RESOLUTION_LOW"});
    let mut ultra = png.clone();
    ultra["media_resolution"] = json!({"level":"MEDIA_RESOLUTION_ULTRA_HIGH"});
    let req: GeminiRequest = serde_json::from_value(json!({
        "generationConfig":{"mediaResolution":"MEDIA_RESOLUTION_MEDIUM"},
        "contents":[
            {"role":"user","parts":[{"text":"확인해 주세요"},png,inline("audio/wav",&STANDARD.encode(wav))]},
            {"role":"model","parts":[{"functionCall":{"name":"look","args":{"label":"x"}},"thoughtSignature":"opaque"}]},
            {"role":"function","parts":[{"function_response":{"name":"look","response":{"status":"ok"},"parts":[low,ultra,clip]}}]},
            {"role":"user","parts":[{"text":"Thanks"}]}
        ]
    })).unwrap();
    let detail = c.gemini_request_detailed(&req).unwrap();
    let b = &detail.breakdown;
    assert_eq!(detail.quality, Quality::Estimate);
    assert_eq!(b.images, 529 + 256 + 2209);
    assert_eq!(b.video, 140);
    assert_eq!(
        b.audio,
        c.audio_bytes(wav, AudioDirection::Input, false)
            .unwrap()
            .tokens
    );
    assert_eq!(
        b.tools,
        ["look", "label", "x", "look", "status", "ok"]
            .iter()
            .map(|s| c.text_tokens(s).unwrap())
            .sum::<u64>()
    );
    assert!(detail.warnings.iter().any(|w| w.contains("static visual")));
    assert_eq!(detail.total, b.total());
    assert_eq!(c.gemini_request(&req).unwrap().tokens, detail.total);
    let canonical = req.to_canonical().unwrap();
    let counted = c.count_request(&canonical).unwrap();
    assert_eq!(counted.breakdown, *b);
    assert_eq!(
        c.profile_request(&canonical, None).unwrap().total,
        detail.total
    );
    #[cfg(feature = "cli")]
    {
        let profile = c.profile_gemini(&req, None).unwrap();
        assert_eq!(profile.breakdown, *b);
        assert_eq!(profile.warnings, detail.warnings);
        assert_eq!(profile.sections[0].breakdown.images, 529);
        assert_eq!(profile.sections[2].breakdown.images, 256 + 2209);
        assert_eq!(profile.sections[2].breakdown.video, 140);
        assert_eq!(
            profile.sections.iter().map(|s| s.tokens).sum::<u64>(),
            detail.total
        );
    }
    let trimmed = c
        .trim_request(
            &canonical,
            TrimOptions {
                max_tokens: c.text_tokens("Thanks").unwrap(),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(trimmed.dropped_messages, 3);
    assert_eq!(trimmed.count, c.count_request(&trimmed.request).unwrap());
    assert_eq!(trimmed.count.breakdown.images, 0);
}

#[test]
fn gemini_resolutions_are_explicit_and_incompatible_overrides_fail() {
    let c = Counter::new("gemini-4-argon", Options::default()).unwrap();
    let image = inline(
        "image/png",
        &STANDARD.encode(include_bytes!("fixtures/square.png")),
    );
    let mut clip = inline("video/mp4", "AAAA");
    clip["videoMetadata"] = json!({"endOffset":"1.9s","fps":2.0});
    for (level, images, video) in [
        ("MEDIA_RESOLUTION_UNSPECIFIED", 1089, 210),
        ("MEDIA_RESOLUTION_LOW", 256, 210),
        ("MEDIA_RESOLUTION_MEDIUM", 529, 210),
        ("MEDIA_RESOLUTION_HIGH", 1089, 840),
    ] {
        let req = resolved(vec![clip.clone()], level);
        assert_eq!(
            c.gemini_request_detailed(&req).unwrap().breakdown.video,
            video
        );
        let req = resolved(vec![image.clone()], level);
        let result = c.gemini_request_detailed(&req);
        if cfg!(feature = "image") {
            assert_eq!(result.unwrap().breakdown.images, images);
        } else {
            assert!(matches!(result, Err(Error::Unsupported(_))));
        }
    }
    let mut inherit = image.clone();
    inherit["mediaResolution"] = json!({"level":"MEDIA_RESOLUTION_UNSPECIFIED"});
    let mut high = image.clone();
    high["mediaResolution"] = json!("MEDIA_RESOLUTION_HIGH");
    let req = resolved(vec![inherit, high], "MEDIA_RESOLUTION_LOW");
    assert!(req.to_canonical().is_ok());
    #[cfg(feature = "image")]
    assert_eq!(
        c.gemini_request_detailed(&req).unwrap().breakdown.images,
        256 + 1089
    );
    for field in [
        json!({"numTokens":512}),
        json!({"num_tokens":0}),
        json!({"resolution":"MEDIA_RESOLUTION_LOW"}),
        json!({"level":"medium"}),
        json!({"level":false}),
        json!([]),
    ] {
        let mut part = image.clone();
        part["mediaResolution"] = field;
        for req in [
            generation(vec![part.clone()]),
            generation(vec![tool_result(part)]),
        ] {
            assert!(req.to_canonical().is_err());
            assert!(c.gemini_request(&req).is_err());
        }
    }
    let mut dynamic = clip.clone();
    dynamic["mediaProcessing"] = json!("AGENTIC");
    clip["mediaResolution"] = json!({"level":"MEDIA_RESOLUTION_ULTRA_HIGH"});
    for req in [
        resolved(vec![image], "MEDIA_RESOLUTION_ULTRA_HIGH"),
        generation(vec![dynamic]),
        generation(vec![tool_result(clip)]),
        generation(vec![inline("video/mp4", "AAAA")]),
        generation(vec![tool_result(
            json!({"fileData":{"fileUri":"gs://example/video"}}),
        )]),
    ] {
        assert!(matches!(req.to_canonical(), Err(Error::Unsupported(_))));
        assert!(matches!(
            c.gemini_request_detailed(&req),
            Err(Error::Unsupported(_))
        ));
    }
}

#[cfg(feature = "pdf")]
#[test]
fn unmeasured_openai_prompts_disclose_the_fixed_pdf_allowance_once() {
    let c = Counter::new("gpt-4.1-mini", Options::default()).unwrap();
    let bytes = include_bytes!("fixtures/two-pages.pdf");
    let expected = c.pdf_bytes(bytes).unwrap();
    assert!(!expected.scanned_warning);
    let file = json!({"type":"input_file","filename":"example.pdf",
        "file_data":format!("data:application/pdf;base64,{}",STANDARD.encode(bytes))});
    for detail in ["low", "high", "auto"] {
        let mut explicit = file.clone();
        explicit["detail"] = json!(detail);
        let req =
            serde_json::from_value(json!({"input":[{"role":"user","content":[file,explicit]}]}))
                .unwrap();
        let count = c.openai_responses(&req).unwrap();
        assert_eq!(count.breakdown.pdf, expected.tokens * 2);
        assert_eq!(
            count
                .warnings
                .iter()
                .filter(|w| w.contains("fixed visual allowance"))
                .count(),
            1
        );
        #[cfg(feature = "cli")]
        assert_eq!(
            c.profile_responses(&req, None).unwrap().warnings,
            count.warnings
        );
    }
}

#[cfg(feature = "pdf")]
#[test]
fn gemini_legacy_pdf_allowance_is_disclosed_once_per_request() {
    let cache = std::env::var_os("TOCOLO_TEST_CACHE").map(std::path::PathBuf::from);
    let c = Counter::new(
        "gemini-2.5-flash",
        Options {
            cache: cache.as_deref(),
            ..Options::default()
        },
    )
    .unwrap();
    let pdf = include_bytes!("fixtures/two-pages.pdf");
    let data = inline("application/pdf", &URL_SAFE_NO_PAD.encode(pdf));
    let req = generation(vec![data.clone(), data]);
    let count = c.count_request(&req.to_canonical().unwrap()).unwrap();
    assert_eq!(count.breakdown.pdf, 4 * 258);
    assert_eq!(count.warnings.len(), 1);
    assert!(count.warnings[0].contains("258 tokens per page"));
    // The native adapter requires the pinned SDK tokenizer even without text.
    if cache.is_some() {
        let native = c.gemini_request_detailed(&req).unwrap();
        assert_eq!(native.breakdown, count.breakdown);
        assert_eq!(native.warnings, count.warnings);
    }
    #[cfg(feature = "cli")]
    {
        let profile = c.profile_gemini(&req, None).unwrap();
        assert_eq!(profile.breakdown, count.breakdown);
        assert!(profile.warnings.contains(&count.warnings[0]));
    }
}

#[cfg(feature = "pdf")]
#[test]
fn gemini_explicit_pdf_resolution_keeps_native_text_and_cannot_be_dropped() {
    let c = Counter::new("gemini-4-argon", Options::default()).unwrap();
    let pdf = include_bytes!("fixtures/two-pages.pdf");
    let data = inline("application/pdf", &URL_SAFE_NO_PAD.encode(pdf));
    let default = generation(vec![tool_result(data.clone())]);
    let count = c.gemini_request_detailed(&default).unwrap();
    assert_eq!(count.breakdown.pdf, 2 * 520);
    assert!(
        !count
            .warnings
            .iter()
            .any(|w| w.contains("258 tokens per page"))
    );
    let double = generation(vec![tool_result(data.clone()), tool_result(data.clone())]);
    let both = c.gemini_request_detailed(&double).unwrap();
    assert_eq!(both.breakdown.pdf, 2 * count.breakdown.pdf);
    assert_eq!(
        both.warnings
            .iter()
            .filter(|w| w.contains("PDF tool results"))
            .count(),
        1
    );
    assert!(
        count
            .warnings
            .iter()
            .any(|w| w.contains("PDF tool results"))
    );
    assert_eq!(
        c.count_request(&default.to_canonical().unwrap())
            .unwrap()
            .total,
        count.total
    );
    // Both pages contain one line ending at ET, with a separator between pages.
    let text = c.text_tokens("hello world\n\nsecond page\n").unwrap();
    for (level, page) in [
        ("MEDIA_RESOLUTION_LOW", 266),
        ("MEDIA_RESOLUTION_MEDIUM", 520),
        ("MEDIA_RESOLUTION_HIGH", 1102),
    ] {
        let req = resolved(vec![data.clone(), tool_result(data.clone())], level);
        let count = c.gemini_request_detailed(&req).unwrap();
        assert_eq!(count.breakdown.pdf, 2 * (2 * page + text), "{level}");
        assert_eq!(c.gemini_request(&req).unwrap().tokens, count.total);
        assert!(matches!(req.to_canonical(), Err(Error::Unsupported(_))));
        #[cfg(feature = "cli")]
        assert_eq!(
            c.profile_gemini(&req, None).unwrap().breakdown,
            count.breakdown
        );
    }
}

#[test]
fn gemini_signatures_do_not_mask_unknown_payloads_or_ambiguous_parts() {
    let c = Counter::new("gemini-4-argon", Options::default()).unwrap();
    for part in [
        json!({"text":"yes","functionCall":{"name":"fn"}}),
        json!({"text":"yes","inlineData":{"mimeType":"text/plain","data":"eQ=="}}),
        json!({"executableCode":{"language":"PYTHON"},"thoughtSignature":"sig"}),
        json!({"code_execution_result":{"output":"done"},"thought_signature":"sig"}),
        tool_result(
            json!({"inlineData":{"mimeType":"text/plain","data":"eQ=="},"fileData":{"fileUri":"gs://example"}}),
        ),
        json!({}),
    ] {
        let req = generation(vec![part]);
        assert!(req.to_canonical().is_err());
        assert!(c.gemini_request(&req).is_err());
    }
    let req = generation(vec![
        json!({"text":"yes"}),
        json!({"thoughtSignature":"sig"}),
    ]);
    let result = c.gemini_request_detailed(&req).unwrap();
    assert_eq!(result.total, c.text_tokens("yes").unwrap());
    assert!(result.warnings.iter().any(|w| w.contains("signature")));
    let attached = generation(vec![
        json!({"text":"yes","thoughtSignature":"opaque-1"}),
        json!({"text":"no","thought_signature":"opaque-2"}),
    ]);
    let counted = c.gemini_request_detailed(&attached).unwrap();
    assert_eq!(
        counted.warnings,
        ["gemini_thought_signature_context_not_counted"]
    );
    assert_eq!(counted.total, result.total + c.text_tokens("no").unwrap());
    #[cfg(feature = "cli")]
    assert_eq!(
        c.profile_gemini(&attached, None).unwrap().warnings,
        counted.warnings
    );
    let mut mixed = inline("text/plain", "eQ==");
    mixed["text"] = json!("must not be dropped");
    let request = json!({"contents":[{"parts":[tool_result(mixed)]}]});
    assert!(serde_json::from_value::<GeminiRequest>(request).is_err());
}

#[test]
fn chat_refusals_count_as_text_and_audio_references_never_count_as_plain_text() {
    use tocolo::ChatRequest;
    let parse = |message: Value| {
        serde_json::from_value::<ChatRequest>(json!({
            "messages":[{"role":"user","content":"Guess"},message]
        }))
    };
    let c = Counter::new("gpt-4o", Options::default()).unwrap();
    let expected = parse(json!({
        "role":"assistant","content":[{"type":"refusal","refusal":"I can't help."}]
    }))
    .unwrap();
    let refusal = parse(json!({
        "role":"assistant","refusal":"I can't help.","content":null,"audio":null
    }))
    .unwrap();
    assert_eq!(refusal, expected);
    let mixed = parse(json!({
        "role":"assistant","content":"I'm sorry.","refusal":"I can't help."
    }))
    .unwrap();
    assert_eq!(
        c.chat_detailed(&mixed).unwrap().breakdown.text,
        c.chat_detailed(&expected).unwrap().breakdown.text + c.text_tokens("I'm sorry.").unwrap()
    );
    let json = serde_json::to_value(&mixed).unwrap();
    assert_eq!(serde_json::from_value::<ChatRequest>(json).unwrap(), mixed);
    let err =
        parse(json!({"role":"assistant","content":"A transcript.","audio":{"id":"private_ref"}}))
            .unwrap_err()
            .to_string();
    assert!(err.contains("audio") && !err.contains("private_ref"));
    assert!(parse(json!({"role":"user","refusal":"no"})).is_err());
}

#[path = "request_media/documents.rs"]
mod documents;
