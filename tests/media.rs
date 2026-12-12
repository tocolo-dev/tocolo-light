use tocolo::{Counter, Options, Usage};

#[test]
fn compressed_audio_probing_resampling_and_video() {
    use tocolo::{AudioDirection, Detail};

    // Synthetic 1-second 16kHz mono FLAC STREAMINFO header.
    let mut flac = Vec::new();
    flac.extend_from_slice(b"fLaC");
    flac.extend_from_slice(&[0x80, 0x00, 0x00, 34]); // last-metadata + STREAMINFO, length 34
    let mut info = [0u8; 34];
    // sample_rate = 16000 (0x03E80), channels = 1 (0), bps = 16 (15), total_samples = 16000 (0x3E80)
    let sr: u32 = 16_000;
    info[10] = (sr >> 12) as u8;
    info[11] = (sr >> 4) as u8;
    info[12] = ((sr & 0x0f) << 4) as u8; // channels-1 = 0, bps high = 0
    info[13] = 0xf0; // bps-1 = 15, total_samples high 4 bits = 0
    info[14..18].copy_from_slice(&16_000u32.to_be_bytes());
    flac.extend_from_slice(&info);

    let qwen_asr = Counter::new("Qwen/Qwen3-ASR-1.7B-hf", Options::default()).unwrap();
    assert_eq!(
        qwen_asr
            .audio_bytes(&flac, AudioDirection::Input, false)
            .unwrap()
            .tokens,
        13
    );

    // Resampling 48kHz -> 16kHz opt-in works and labels Quality::Estimate + "+resampled".
    assert!(
        qwen_asr
            .audio(48_000, 48_000, AudioDirection::Input)
            .is_err()
    );
    let resampled = qwen_asr
        .audio_resampled(48_000, 48_000, AudioDirection::Input, true)
        .unwrap();
    assert_eq!(resampled.tokens, 13);
    assert_eq!(resampled.quality, tocolo::Quality::Estimate);
    assert!(resampled.method.ends_with("+resampled"));

    // Synthetic OGG/Opus with 48,000 granule samples (1.0s at 48kHz) and pre_skip = 0.
    let mut ogg = vec![0u8; 47];
    ogg[0..4].copy_from_slice(b"OggS");
    ogg[4] = 0; // version
    ogg[6..14].copy_from_slice(&48_000u64.to_le_bytes());
    ogg[26] = 1; // 1 segment
    ogg[27] = 19; // segment length
    ogg[28..36].copy_from_slice(b"OpusHead");
    ogg[37] = 1; // mono
    let realtime = Counter::new("gpt-realtime-2.1", Options::default()).unwrap();
    assert_eq!(
        realtime
            .audio_bytes(&ogg, AudioDirection::Input, false)
            .unwrap()
            .tokens,
        10
    );

    // Video token estimation (Gemini default 1fps * 258 = 2580 for 10s; GPT-4o 1024x1024 High = 765/frame).
    let gemini = Counter::new("gemini-2.5-pro", Options::default()).unwrap();
    assert_eq!(
        gemini
            .video(10_000, Some(1.0), None, None, Detail::Auto)
            .unwrap()
            .tokens,
        2580
    );
    assert_eq!(
        gemini
            .video(10_000, Some(1.0), None, None, Detail::Low)
            .unwrap()
            .tokens,
        660
    );
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    assert_eq!(
        gpt.video(2_000, Some(1.0), Some(1024), Some(1024), Detail::High)
            .unwrap()
            .tokens,
        1530
    );
}

#[test]
fn catalog_multimodal_rules_and_tiered_bundled_pricing() {
    use tocolo::Detail;

    // Newly wired catalog vision rules.
    let gem = Counter::new("gemini-2.5-pro", Options::default()).unwrap();
    assert_eq!(gem.image(384, 384, Detail::Auto).unwrap().tokens, 258);
    assert_eq!(gem.image(1536, 1536, Detail::High).unwrap().tokens, 4 * 258);

    let gemma = Counter::new("gemma-4-31b-it", Options::default()).unwrap();
    // 480x480 -> 10x10 48px merged patches + 2 (<|image>, <image|>) = 102 tokens
    assert_eq!(gemma.image(480, 480, Detail::Auto).unwrap().tokens, 102);
    // 2048x2048 at Low (max 70 soft), Auto (max 280), High (max 560), Original (max 1120)
    assert!(gemma.image(2048, 2048, Detail::Low).unwrap().tokens <= 72);
    assert!(gemma.image(2048, 2048, Detail::Auto).unwrap().tokens <= 282);
    assert!(gemma.image(2048, 2048, Detail::High).unwrap().tokens <= 562);
    assert!(gemma.image(2048, 2048, Detail::Original).unwrap().tokens <= 1122);

    // Qwen3-VL uses 32px merged grid (patch_size=16, merge_size=2); Qwen3-Omni uses 28px.
    let qwen_vl = Counter::new("qwen3-vl-plus", Options::default()).unwrap();
    assert_eq!(qwen_vl.image(280, 280, Detail::Auto).unwrap().tokens, 83);
    let qwen_omni = Counter::new("qwen3-omni-flash", Options::default()).unwrap();
    assert_eq!(qwen_omni.image(280, 280, Detail::Auto).unwrap().tokens, 102);

    // Qwen3.5/3.8/4 verified Qwen2VLImageProcessorFast (patch_size=16, merge_size=2 -> 32px stride)
    let qwen35 = Counter::new("Qwen/Qwen3.5-27B", Options::default()).unwrap();
    assert_eq!(qwen35.image(320, 320, Detail::Auto).unwrap().tokens, 102);
    assert_eq!(qwen35.image(64, 64, Detail::Auto).unwrap().tokens, 66); // upscaled to min_pixels=65536
    let qwen4 = Counter::new("Qwen/Qwen4-35B-A3B", Options::default()).unwrap();
    assert_eq!(qwen4.image(640, 640, Detail::Auto).unwrap().tokens, 402);

    // Devstral-Small-2-24B verified PixtralImageProcessorFast (1540px, 14px*2=28px)
    let devstral = Counter::new(
        "mistralai/Devstral-Small-2-24B-Instruct-2512",
        Options::default(),
    )
    .unwrap();
    assert_eq!(
        devstral.image(280, 280, Detail::Auto).unwrap().tokens,
        11 * 10
    );

    let llama4 = Counter::new(
        "meta-llama/Llama-4-Maverick-17B-128E-Instruct",
        Options::default(),
    )
    .unwrap();
    assert_eq!(
        llama4.image(672, 672, Detail::Auto).unwrap().tokens,
        5 * 144
    );

    // Newly wired OpenAI native PDF rule.
    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    let pdf = include_bytes!("fixtures/two-pages.pdf");
    let pdf_count = gpt.pdf_bytes(pdf).unwrap();
    assert_eq!(pdf_count.pages, 2);
    assert!(pdf_count.tokens > pdf_count.visual_allowance);
    assert!(!pdf_count.scanned_warning);

    // Bundled long-context tiered pricing refreshed from models.dev.
    let astra = Counter::new("gpt-6-astra", Options::default()).unwrap();
    let std_cost = astra
        .estimate_cost(
            &Usage {
                input: 100_000,
                output: 10_000,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(std_cost.tier, "standard");
    let long_cost = astra
        .estimate_cost(
            &Usage {
                input: 300_000,
                output: 10_000,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(long_cost.tier, "long_context");
    assert_eq!(long_cost.total_usd, "6.750000000000");

    let haiku55 = Counter::new("claude-haiku-5-5", Options::default()).unwrap();
    let haiku_long = haiku55
        .estimate_cost(
            &Usage {
                input: 150_000,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(haiku_long.tier, "long_context");

    // Multi-step context tiers (qwen3-coder-flash: <=32k, >32k, >128k, >256k).
    let qwen_coder = Counter::new("qwen3-coder-flash", Options::default()).unwrap();
    let t0 = qwen_coder
        .estimate_cost(
            &Usage {
                input: 10_000,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    let t1 = qwen_coder
        .estimate_cost(
            &Usage {
                input: 50_000,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    let t2 = qwen_coder
        .estimate_cost(
            &Usage {
                input: 150_000,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    let t3 = qwen_coder
        .estimate_cost(
            &Usage {
                input: 300_000,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(t0.tier, "standard");
    assert_eq!(t0.total_usd, "0.003000000000"); // $0.30/M
    assert_eq!(t1.tier, "long_context");
    assert_eq!(t1.total_usd, "0.025000000000"); // $0.50/M
    assert_eq!(t2.tier, "long_context");
    assert_eq!(t2.total_usd, "0.120000000000"); // $0.80/M
    assert_eq!(t3.tier, "long_context");
    assert_eq!(t3.total_usd, "0.480000000000"); // $1.60/M

    // OwnedStreamCounter ('static handle) matches exact count.
    let mut owned = gpt.stream_owned();
    owned.push("Hello ").unwrap();
    owned.push("world").unwrap();
    assert_eq!(owned.tokens().unwrap(), 2);
    assert_eq!(owned.total_bytes(), 11);
    assert_eq!(owned.chunk_count(), 2);
    assert_eq!(owned.finish().unwrap().tokens, 2);

    // Recent H2-2026 small/mid/frontier catalog coverage, aliases, verified limits, and pricing.
    for (id, expected_ctx) in [
        ("LiquidAI/LFM3-1.7B", 262_144),
        ("LiquidAI/LFM2.5-24B-A2B", 128_000),
        ("ibm-granite/granite-4.2-3b", 131_072),
        ("ibm-granite/granite-4.2-8b", 131_072),
        ("Qwen/Qwen3.5-0.8B", 262_144),
        ("Qwen/Qwen3.8-27B", 1_000_000),
        ("Qwen/Qwen4-35B-A3B", 1_048_576),
        ("allenai/Molmo3-8B", 16_384),
        ("meta-models/Muse-Glimmer-30B", 131_072),
        ("reflection/Beam-1.0-501B-A23B", 1_048_576),
        ("gemma-4-e2b-it", 131_072),
        ("gemma-4-e4b-it", 131_072),
        ("gemma-4-12b-it", 262_144),
        ("google/gemma-4-26B-A4B-it", 262_144),
        ("Amazon-FMR/Ergo", 1_048_576),
        ("baidu/ERNIE-5.5-Flash-Preview", 1_048_576),
        ("inclusionAI/Ling-3.1-flash", 262_144),
        ("tencent/Hy4", 1_048_576),
        ("tinker/thinkingmachines/Inkling-2-Mini", 1_048_576),
    ] {
        let m = tocolo::model(id).unwrap_or_else(|| panic!("missing model {id}"));
        assert_eq!(
            m.limits.and_then(|l| l.context_window),
            Some(expected_ctx),
            "context_window mismatch for {id}"
        );
    }
    assert_eq!(
        tocolo::model("liquid/lfm3-1.7b").unwrap().id,
        "LiquidAI/LFM3-1.7B"
    );
    assert_eq!(
        tocolo::model("ibm/granite-4.2-8b").unwrap().id,
        "ibm-granite/granite-4.2-8b"
    );
    let ember = Counter::new("meta/muse-ember", Options::default()).unwrap();
    assert_eq!(
        ember
            .estimate_cost(
                &Usage {
                    input: 250_000,
                    ..Default::default()
                },
                None
            )
            .unwrap()
            .tier,
        "long_context"
    );
    let step5 = Counter::new("stepfun/step-5", Options::default()).unwrap();
    assert!(
        step5
            .estimate_cost(
                &Usage {
                    input: 1_000_000,
                    ..Default::default()
                },
                None
            )
            .is_ok()
    );
}

#[test]
fn qwen_vision_smart_resize_grid_ties_to_even_and_aspect_ratio() {
    use tocolo::Detail;

    let qwen3_vl = Counter::new("qwen3-vl-30b-a3b", Options::default()).unwrap();
    assert_eq!(qwen3_vl.image(448, 448, Detail::Auto).unwrap().tokens, 198);
    assert_eq!(
        qwen3_vl.image(1200, 1200, Detail::Auto).unwrap().tokens,
        1_446
    );
    let qwen35 = Counter::new("Qwen/Qwen3.5-27B", Options::default()).unwrap();
    // 336 / 32 = 10.5 -> ties-to-even -> 10 -> 10*10 + 2 = 102 (matches Python `round`).
    assert_eq!(qwen35.image(336, 336, Detail::Auto).unwrap().tokens, 102);
    // Exact 200:1 aspect ratio accepted; 201:1 rejected.
    assert!(qwen3_vl.image(2000, 10, Detail::Auto).is_ok());
    assert!(matches!(
        qwen3_vl.image(2001, 10, Detail::Auto),
        Err(tocolo::Error::Invalid(_))
    ));
}

#[test]
fn vision_processors_manifest_covers_all_rules_and_golden_cases() {
    let specs = tocolo::vision_specs();
    assert_eq!(
        specs.len(),
        34,
        "expected all 34 Vision variants in data/vision_processors.json"
    );
    // Every model declaring a vision rule in data/models.json must resolve to a pinned VisionSpec.
    for m in tocolo::models() {
        if let Some(rule) = m.vision {
            let spec = tocolo::vision_spec(rule);
            assert!(
                !spec.reference_source.is_empty(),
                "empty reference_source for {rule:?}"
            );
            assert!(
                !spec.processor_revision.is_empty(),
                "empty processor_revision for {rule:?}"
            );
            assert!(
                !spec.golden_cases.is_empty(),
                "expected at least one golden case for {rule:?}"
            );
        }
    }
    // Replay every golden dimension case from data/vision_processors.json against Counter::image.
    for (rule, spec) in specs {
        for case in &spec.golden_cases {
            let c = Counter::new(&case.model, Options::default()).unwrap();
            assert_eq!(
                c.model().vision,
                Some(*rule),
                "golden case model {} has vision {:?}, expected {rule:?}",
                case.model,
                c.model().vision
            );
            let res = c.image(case.width, case.height, case.detail).unwrap();
            assert_eq!(
                res.tokens, case.tokens,
                "vision golden mismatch for {rule:?} ({} {}x{} {:?})",
                case.model, case.width, case.height, case.detail
            );
            assert_eq!(res.unit, rule.unit());
        }
    }
}

#[test]
fn audio_and_text_counts_report_accurate_machine_readable_units() {
    use tocolo::{AudioDirection, CountUnit};

    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    assert_eq!(gpt.text("hello world").unwrap().unit, CountUnit::Tokens);

    let rt = Counter::new("gpt-realtime", Options::default()).unwrap();
    assert_eq!(
        rt.audio(24_000, 24_000, AudioDirection::Input)
            .unwrap()
            .unit,
        CountUnit::AudioTokens
    );
    assert_eq!(
        rt.audio(24_000, 24_000, AudioDirection::Output)
            .unwrap()
            .unit,
        CountUnit::AudioTokens
    );

    let whisper = Counter::new("openai/whisper-large-v2", Options::default()).unwrap();
    let w_cnt = whisper
        .audio(16_000, 16_000, AudioDirection::Input)
        .unwrap();
    assert_eq!(w_cnt.tokens, 1_500);
    assert_eq!(w_cnt.unit, CountUnit::EncoderPositions);

    let higgs = Counter::new(
        "bosonai/higgs-audio-v2-generation-3B-base",
        Options::default(),
    )
    .or_else(|_| Counter::new("BreezeBlue/Breeze-TTS-2", Options::default()))
    .unwrap();
    assert_eq!(
        higgs
            .audio(24_000, 24_000, AudioDirection::Input)
            .unwrap()
            .unit,
        CountUnit::CodecFrames
    );

    let nemotron = Counter::new(
        "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B",
        Options::default(),
    )
    .unwrap();
    assert_eq!(
        nemotron
            .audio(16_000, 16_000, AudioDirection::Input)
            .unwrap()
            .unit,
        CountUnit::Placeholders
    );

    // Every model with audio rules reports matching units in Model::capabilities().
    for m in tocolo::models() {
        let caps = m.capabilities();
        match (&m.audio, &caps.audio) {
            (Some(rules), Some(ac)) => {
                assert_eq!(
                    rules.input.map(|r| (r, r.unit())),
                    ac.input.as_ref().map(|d| (d.rule, d.unit))
                );
                assert_eq!(
                    rules.output.map(|r| (r, r.unit())),
                    ac.output.as_ref().map(|d| (d.rule, d.unit))
                );
            }
            (None, None) => {}
            _ => panic!("audio capability mismatch for {}", m.id),
        }
    }
}

#[test]
fn wave1_and_wave2_ogg_eos_granule_and_multipage_pdf_regressions() {
    use lopdf::dictionary;
    use tocolo::AudioDirection;

    // 1. Wave 1 B2: Ogg Opus whose trailing EOS page carries granule_position = 0
    //    must preserve the prior max granule duration (5.0s) instead of collapsing to 0s.
    fn ogg_page(header_type: u8, granule: u64, seq: u32, payload: &[u8]) -> Vec<u8> {
        let mut p = Vec::new();
        p.extend_from_slice(b"OggS");
        p.push(0); // version
        p.push(header_type);
        p.extend_from_slice(&granule.to_le_bytes());
        p.extend_from_slice(&1u32.to_le_bytes()); // serial
        p.extend_from_slice(&seq.to_le_bytes());
        p.extend_from_slice(&0u32.to_le_bytes()); // crc (not checked by parser)
        p.push(1); // 1 segment
        p.push(payload.len() as u8);
        p.extend_from_slice(payload);
        p
    }
    let mut opus_head = Vec::from(&b"OpusHead"[..]);
    opus_head.push(1); // version
    opus_head.push(2); // channels
    opus_head.extend_from_slice(&312u16.to_le_bytes()); // pre-skip
    opus_head.extend_from_slice(&48_000u32.to_le_bytes()); // input sample rate
    opus_head.extend_from_slice(&0i16.to_le_bytes()); // gain
    opus_head.push(0); // mapping

    let mut ogg = Vec::new();
    ogg.extend_from_slice(&ogg_page(0x02, 0, 0, &opus_head));
    ogg.extend_from_slice(&ogg_page(0x00, 48_000 * 5 + 312, 1, b"audio-data"));
    ogg.extend_from_slice(&ogg_page(0x04, 0, 2, b"")); // trailing EOS with granule == 0

    let gem = Counter::new("gemini-2.5-pro", Options::default()).unwrap();
    let cnt = gem.audio_bytes(&ogg, AudioDirection::Input, true).unwrap();
    assert_eq!(cnt.tokens, 32 * 5);

    // 2. Wave 2 A2: Multi-page PDF with shared indirect font and shared/unique content streams
    //    produces exact extracted text token counts matching lopdf::Document::extract_text.
    let mut doc = lopdf::Document::with_version("1.4");
    let pages_id = doc.new_object_id();
    let font_id = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type1",
        "BaseFont" => "Helvetica",
    });
    let resources_id = doc.add_object(dictionary! {
        "Font" => dictionary! { "F1" => font_id },
    });
    let shared_stream_id = doc.add_object(lopdf::Stream::new(
        dictionary! {},
        b"BT /F1 12 Tf (Shared header paragraph.) Tj ET\n".to_vec(),
    ));
    let mut kids = Vec::new();
    for p in 1..=3 {
        let body = lopdf::Stream::new(
            dictionary! {},
            format!("BT /F1 12 Tf (Page {p} unique body text.) Tj ET\n").into_bytes(),
        );
        let body_id = doc.add_object(body);
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "Resources" => resources_id,
            "Contents" => vec![shared_stream_id.into(), body_id.into()],
        });
        kids.push(page_id.into());
    }
    doc.objects.insert(
        pages_id,
        lopdf::Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Kids" => kids,
            "Count" => 3,
        }),
    );
    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_id,
    });
    doc.trailer.set("Root", catalog_id);
    let mut pdf_buf = Vec::new();
    doc.save_to(&mut pdf_buf).unwrap();

    let gpt = Counter::new("gpt-4o", Options::default()).unwrap();
    let pdf_res = gpt.pdf_bytes(&pdf_buf).unwrap();
    let expected_text = doc.extract_text(&[1, 2, 3]).unwrap();
    let expected_tok = gpt.text_tokens(&expected_text).unwrap();
    assert_eq!(pdf_res.pages, 3);
    assert_eq!(
        pdf_res.extracted_text.as_ref().map(|c| c.tokens),
        Some(expected_tok)
    );
    assert!(
        expected_tok >= 20,
        "expected >= 20 extracted tokens, got {expected_tok}"
    );
}

#[cfg(feature = "pdf")]
#[test]
fn pdf_text_spacing_does_not_depend_on_numeric_spelling() {
    let counter = Counter::new("gpt-4o", Options::default()).unwrap();
    let tokens = |offset: &str| {
        let mut pdf = lopdf::Document::load_mem(include_bytes!("fixtures/two-pages.pdf")).unwrap();
        let text =
            format!("BT /F1 12 Tf [(foo) {offset} (bar) {offset} (foo) {offset} (bar)] TJ ET");
        pdf.change_page_content(pdf.get_pages()[&1], text.into_bytes())
            .unwrap();
        let mut bytes = Vec::new();
        pdf.save_to(&mut bytes).unwrap();
        counter
            .pdf_bytes(&bytes)
            .unwrap()
            .extracted_text
            .unwrap()
            .tokens
    };
    let spaced = tokens("-220");
    assert_ne!(spaced, tokens("0"));
    assert_eq!(spaced, tokens("-220.0"));
    assert_eq!(spaced, tokens("-220.5"));
}

#[test]
fn nova_video_follows_duration_instead_of_standalone_image_billing() {
    use tocolo::{Detail, Error, Quality, VideoRule};
    let make = |id| Counter::new(id, Options::default()).unwrap();
    let video = |c: &Counter, ms| c.video(ms, None, None, None, Detail::Auto);
    for id in [
        "amazon.nova-lite-v1:0",
        "amazon.nova-pro-v1:0",
        "amazon.nova-2-lite-v1:0",
    ] {
        let c = make(id);
        let v2 = id == "amazon.nova-2-lite-v1:0";
        assert_eq!(
            c.capabilities().video,
            Some(if v2 {
                VideoRule::Nova2Lite
            } else {
                VideoRule::NovaLitePro
            })
        );
        for (ms, expected) in [
            (0, 0),
            (1, 288),
            (1001, 576),
            (10000, 2880),
            (30000, 8640),
            (960000, 276480),
        ] {
            let clip = video(&c, ms).unwrap();
            assert_eq!(clip.tokens, expected);
            assert_eq!(clip.quality, Quality::Estimate);
            assert_eq!(
                clip,
                c.video(ms, Some(1.0), Some(3840), Some(2160), Detail::Auto)
                    .unwrap()
            );
        }
        assert!(c.video(1000, Some(2.0), None, None, Detail::Auto).is_err());
        assert!(c.video(1000, None, Some(1), None, Detail::Auto).is_err());
        assert!(c.video(1000, None, Some(0), Some(1), Detail::Auto).is_err());
        assert!(c.video(1000, None, None, None, Detail::High).is_err());
        for ms in [960001, 1200000, 3600000, u64::MAX] {
            if v2 {
                assert!(matches!(video(&c, ms), Err(Error::Unsupported(_))));
            } else {
                assert_eq!(video(&c, ms).unwrap().tokens, 276480);
            }
        }
        if v2 {
            let image = c.image(640, 480, Detail::Auto).unwrap();
            assert_eq!(image.quality, Quality::Formula);
            assert_eq!(image.tokens, 230);
            assert!(c.image(640, 480, Detail::High).is_err());
        }
    }
    let micro = make("amazon.nova-micro-v1:0");
    assert!(micro.capabilities().video.is_none());
    assert!(video(&micro, 10000).is_err());
}

#[test]
fn embedding_processors_keep_vision_and_text_budgets_distinct() {
    use tocolo::{CountUnit, Detail, Quality};
    let counter = |id| Counter::new(id, Options::default()).unwrap();
    let gemini = counter("gemini-embedding-2");
    let clip = |ms, fps| gemini.video(ms, fps, None, None, Detail::Auto);
    assert_eq!(clip(120_000, None).unwrap().tokens, 7920);
    assert_eq!(clip(60_000, Some(2.)).unwrap().tokens, 7920);
    assert_eq!(clip(240_000, Some(0.5)).unwrap().tokens, 7920);
    assert_eq!(clip(1, None).unwrap().tokens, 66);
    assert_eq!(clip(0, None).unwrap().tokens, 0);
    assert!(clip(120_001, None).is_err());
    assert!(clip(60_001, Some(2.)).is_err());
    assert!(
        gemini
            .video(1000, None, Some(0), Some(128), Detail::Auto)
            .is_err()
    );
    assert!(gemini.video(1000, None, None, None, Detail::High).is_err());
    assert_eq!(
        gemini
            .video(1000, None, Some(256), Some(128), Detail::Auto)
            .unwrap()
            .tokens,
        66
    );
    assert_eq!(gemini.image(256, 128, Detail::Auto).unwrap().tokens, 258);

    for id in ["voyage-multimodal-3", "voyage-multimodal-3.5"] {
        let c = counter(id);
        // Client config clamps each image to 50k..2M pixels before integer division.
        assert_eq!(c.image(10, 10, Detail::Auto).unwrap().tokens, 89);
        assert_eq!(c.image(1000, 501, Detail::Auto).unwrap().tokens, 894);
        assert_eq!(c.image(4000, 4000, Detail::Auto).unwrap().tokens, 3571);
        assert!(c.image(4001, 4000, Detail::Auto).is_err());
        let video = c.video(1999, Some(2.), Some(1000), Some(501), Detail::Auto);
        if id.ends_with(".5") {
            // At 2 fps, 1999 ms has three whole frames but only one pair.
            assert_eq!(video.unwrap().tokens, 894);
            let count = |ms| c.video(ms, Some(2.), Some(1000), Some(501), Detail::Auto);
            for ms in [0, 499, 500, 999] {
                assert!(count(ms).is_err());
            }
            assert_eq!(count(1000).unwrap().tokens, 894);
            assert_eq!(count(2000).unwrap().tokens, 1789);
            assert!(
                c.video(u64::MAX, Some(1000.), Some(4000), Some(4000), Detail::Auto)
                    .is_err()
            );
        } else {
            assert!(video.is_err());
        }
    }
    let m = counter("mistralai/Mistral-Multimodal-Embed-1B");
    let image = m.image(200, 900, Detail::Auto).unwrap();
    assert_eq!(image.unit, CountUnit::EncoderPositions);
    assert_eq!(image.tokens, 64);
    assert_eq!(m.capabilities().vision.unwrap().unit, image.unit);
    assert!(
        m.video(1000, None, Some(200), Some(900), Detail::Auto)
            .is_err()
    );

    for id in [
        "embed-v4.0",
        "embed-v5.0-fast",
        "embed-v5.0-pro",
        "gpt-6.2-astra",
        "gpt-5.5-pro",
    ] {
        assert_eq!(
            counter(id).image(224, 224, Detail::Auto).unwrap().quality,
            Quality::Estimate
        );
    }
}

#[test]
fn visual_processors_merge_frames_and_respect_sampling_defaults() {
    use tocolo::Detail;
    let run = |id, ms, fps, side| {
        Counter::new(id, Options::default())
            .unwrap()
            .video(ms, fps, Some(side), Some(side), Detail::Auto)
            .unwrap()
            .tokens
    };
    // DashScope defaults to two FPS, adds one clip marker pair, and bounds total pixels.
    assert_eq!(run("qwen4-max", 10_000, None, 320), 1002);
    assert_eq!(run("qwen3.7-plus", 10_000, Some(1.), 320), 502);
    assert_eq!(run("qwen3.6-plus", 0, None, 320), 0);
    assert_eq!(run("qwen3.8-max", 1, None, 320), 202);
    assert_eq!(run("qwen3.5-plus", 4_000_000, None, 2048), 64_002);
    // These processors insert a pair of markers per temporal grid.
    assert_eq!(run("MiniMax-M3.1-Flash", 10_000, None, 280), 510);
    for id in ["Qwen/Qwen3-VL-Embedding-2B", "Qwen/Qwen3-VL-Embedding-8B"] {
        assert_eq!(run(id, 10_000, None, 320), 510);
        assert_eq!(run(id, 120_000, None, 320), 3264);
    }
}

#[test]
fn short_embedding_limits_reserve_special_positions_and_report_overflow() {
    for (model, limit) in [
        ("sentence-transformers/all-MiniLM-L6-v2", 254),
        ("sentence-transformers/all-mpnet-base-v2", 382),
        ("BAAI/bge-m3", 8190),
        ("intfloat/multilingual-e5-large", 510),
        ("Qwen/Qwen3-VL-Embedding-8B", 8192),
        ("Qwen/Qwen3-Embedding-4B", 32768),
        ("voyage-multimodal-3.5", 32000),
        ("embed-v5.0-fast", 128000),
    ] {
        let c = Counter::new(model, Options::default()).unwrap();
        assert_eq!(
            c.check_context(limit, 0).unwrap().fits,
            Some(true),
            "{model}"
        );
        assert_eq!(
            c.check_context(limit + 1, 0).unwrap().fits,
            Some(false),
            "{model}"
        );
    }
}

#[test]
fn nano_omni_centers_audio_and_uses_a_separate_temporal_grid() {
    use tocolo::{AudioDirection, CountUnit, Detail, Quality};
    let c = Counter::new(
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        Options::default(),
    )
    .unwrap();
    for (frames, expected) in [(1279, 1), (1280, 2), (16000, 13)] {
        let count = c.audio(frames, 16000, AudioDirection::Input).unwrap();
        assert_eq!(
            (count.tokens, count.quality, count.unit),
            (expected, Quality::Estimate, CountUnit::Placeholders)
        );
    }
    assert!(c.audio(1280, 24000, AudioDirection::Input).is_err());
    assert_eq!(
        c.video(3000, None, Some(1024), Some(1024), Detail::Auto)
            .unwrap()
            .tokens,
        516
    );
    assert_eq!(c.image(1024, 1024, Detail::Auto).unwrap().tokens, 1026);
    assert_eq!(c.image(528, 528, Detail::Auto).unwrap().tokens, 291);
    assert!(c.image(u32::MAX, 1, Detail::Auto).is_err());
    assert!(
        c.video(u64::MAX, Some(1000.), Some(512), Some(512), Detail::Auto)
            .is_err()
    );
}

#[test]
fn glm_stills_enlarge_the_short_side_before_grid_rounding() {
    use tocolo::Detail;
    for id in ["glm-4.5v", "glm-4.6v", "glm-4.6v-flash"] {
        let c = Counter::new(id, Options::default()).unwrap();
        for (w, h, n) in [(1, 1, 11), (27, 270, 12), (270, 27, 12), (28, 280, 12)] {
            assert_eq!(
                c.image(w, h, Detail::Auto).unwrap().tokens,
                n,
                "{id} {w}x{h}"
            );
        }
        assert!(c.image(0, 1, Detail::Auto).is_err());
        assert!(c.image(1, u32::MAX, Detail::Auto).is_err());
    }
}

#[cfg(all(
    unix,
    feature = "fs",
    feature = "image",
    feature = "pdf",
    feature = "wav"
))]
#[test]
fn explicit_inputs_must_resolve_to_regular_files() {
    use std::{fs::File, io::ErrorKind, os::unix::fs::symlink, path::Path};
    use tocolo::{AudioDirection, CustomFormat, Detail, Error};

    fn rejected<T>(result: Result<T, Error>) {
        assert!(matches!(result, Err(Error::Io(err)) if err.kind() == ErrorKind::InvalidInput));
    }

    let device = "/dev/null";
    let image = Counter::new("gpt-4o", Options::default()).unwrap();
    let pdf = Counter::new("claude-sonnet-4-6", Options::default()).unwrap();
    let audio = Counter::new("Qwen/Qwen3-ASR-1.7B-hf", Options::default()).unwrap();
    rejected(image.image_file(device, Detail::Low));
    rejected(pdf.pdf_file(device));
    rejected(tocolo::PriceSheet::from_file(device));
    rejected(audio.audio_file(device, AudioDirection::Input, false));
    rejected(audio.wav_file(device, AudioDirection::Input));
    rejected(image.estimate_file_sampled(device, Default::default()));
    assert!(matches!(
        image.estimate_open_file_sampled(File::open(device).unwrap(), Default::default()),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        Counter::from_tokenizer_file("local", CustomFormat::HuggingFaceJson, device),
        Err(Error::Invalid(_))
    ));

    let tmp = tempfile::tempdir().unwrap();
    let alias = tmp.path().join("alias.png");
    symlink(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/square.png"),
        &alias,
    )
    .unwrap();
    assert_eq!(
        image.image_file(alias, Detail::Low).unwrap().tokens,
        image
            .image_bytes(include_bytes!("fixtures/square.png"), Detail::Low)
            .unwrap()
            .tokens
    );
}
