use tocolo::{Counter, Options, Usage};

#[test]
fn nemotron_pages_separate_encoder_memory_from_the_shared_prefix() {
    use tocolo::{CountUnit, Detail, Error, Message, Quality, Request, Role};
    let legacy = Counter::new("nvidia/NVIDIA-Nemotron-Parse-2.0", Options::default()).unwrap();
    let current = Counter::new("nvidia/Nemotron-3.5-Parse", Options::default()).unwrap();
    let prompt = Request {
        messages: vec![Message::text(Role::User, "read page")],
        ..Default::default()
    };
    for (c, limit) in [(&legacy, 9_000), (&current, 16_384)] {
        assert_eq!(c.model().limits.unwrap().context_window, Some(limit));
        assert!(matches!(
            c.count_request(&prompt),
            Err(Error::Unsupported(_))
        ));
        for (w, h) in [(1, 2049), (1665, 1)] {
            assert!(matches!(
                c.image(w, h, Detail::Auto),
                Err(Error::Invalid(_))
            ));
        }
    }
    for (w, h, expected) in [
        (64, 16, 2),
        (65, 17, 5),
        (512, 512, 257),
        (1920, 1080, 1535),
        // The upstream float resize gives height 1520. Integer arithmetic
        // would yield 1521 and consume an extra 26 positions.
        (1792, 1638, 2471),
        (2480, 3508, 2945),
        (1664, 2048, 3329),
    ] {
        let mem = legacy.image(w, h, Detail::Auto).unwrap();
        assert_eq!((mem.unit, mem.tokens), (CountUnit::EncoderPositions, 3329));
        let prefix = current.image(w, h, Detail::Auto).unwrap();
        assert_eq!(
            (prefix.unit, prefix.quality, prefix.tokens),
            (CountUnit::Tokens, Quality::Formula, expected)
        );
    }
}

#[test]
fn nemotron_video_counts_sampled_visual_positions_without_inventing_speech() {
    use tocolo::{AudioDirection, Detail, Quality};
    for (id, expected, quality) in [
        (
            "nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-BF16",
            7 * 258,
            Quality::Formula,
        ),
        (
            "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
            4 * 258,
            Quality::Formula,
        ),
        (
            "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16",
            4 * 258,
            Quality::Formula,
        ),
        (
            "nvidia/nemotron-3.5-super-vl-120b-a12b",
            4 * 258,
            Quality::Estimate,
        ),
    ] {
        let c = Counter::new(id, Options::default()).unwrap();
        assert_eq!(c.image(512, 512, Detail::Auto).unwrap().quality, quality);
        let video = c
            .video(3500, Some(2.0), Some(512), Some(512), Detail::Auto)
            .unwrap();
        assert_eq!(
            (video.tokens, video.quality),
            (expected, Quality::Estimate),
            "{id}"
        );
        assert!(c.audio(16000, 16000, AudioDirection::Input).is_err());
    }
}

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
    // Mistral supports 256K for this checkpoint despite a larger max_position_embeddings value.
    assert_eq!(
        devstral.model().limits.unwrap().context_window,
        Some(262_144)
    );
    assert_eq!(
        devstral.image(280, 280, Detail::Auto).unwrap().tokens,
        11 * 10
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
        // LFM2.5 has a 128,000-token vocabulary and 131,072 positions.
        ("LiquidAI/LFM2.5-24B-A2B", 131_072),
        ("LiquidAI/LFM3-VL-2B", 128_000),
        ("ibm-granite/granite-4.2-3b", 131_072),
        ("ibm-granite/granite-4.2-8b", 131_072),
        ("Qwen/Qwen3.5-0.8B", 262_144),
        // Qwen3.8 checkpoints support 262,144 tokens before optional extension.
        ("Qwen/Qwen3.8-27B", 262_144),
        ("Qwen/Qwen3.8-2.4T-A95B", 262_144),
        ("Qwen/Qwen3.8-Flash-Next", 262_144),
        ("qwen3.8-max", 1_000_000),
        ("qwen3.8-flash", 1_000_000),
        ("Qwen/Qwen4-35B-A3B", 1_048_576),
        ("Qwen/Qwen3.6-27B", 262_144),
        ("deepseek-ai/DeepSeek-V4-Flash", 1_048_576),
        ("deepseek-ai/DeepSeek-V4-Pro", 1_048_576),
        ("deepseek-ai/DeepSeek-V4.1-Flash-1017", 1_048_576),
        ("moonshotai/Kimi-K2.6", 262_144),
        ("zai-org/GLM-5.2", 1_048_576),
        ("zai-org/GLM-5.3", 1_048_576),
        ("zai-org/GLM-5.3-Flash", 1_048_576),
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
fn transferred_image_rules_stay_estimates() {
    use tocolo::{Detail, Quality};
    for (documented, related) in [
        ("gpt-5.6-sol", "gpt-5.6"),
        ("o3", "o3-pro"),
        ("gpt-5.4", "gpt-5.4-pro"),
        ("gpt-6-astra", "gpt-6.3-astra"),
    ] {
        let image = |model| {
            Counter::new(model, Options::default())
                .unwrap()
                .image(512, 512, Detail::Auto)
                .unwrap()
        };
        let source = image(documented);
        let transfer = image(related);
        assert_eq!(source.tokens, transfer.tokens);
        assert_eq!(source.quality, Quality::Formula);
        assert_eq!(transfer.quality, Quality::Estimate);
    }
}

#[test]
fn openai_resize_preserves_exact_grid_boundaries_in_both_orientations() {
    use tocolo::{Detail::*, Error};
    // Local sizing rules, computed separately with rational scales. Moving a
    // single pixel across a boundary can add an entire row or column.
    for (id, detail, w, h, expected) in [
        ("gpt-4o", High, 37_632, 75_312, 1105),
        ("gpt-4o", High, 37_632, 75_313, 1445),
        ("gpt-5.4", Auto, 1659, 1659, 3000),
        ("gpt-5.4", Original, 8800, 1220, 5866),
        ("gpt-5.4", Original, 8800, 1221, 6092),
        ("gpt-5.5", Auto, 3311, 3311, 12000),
        ("gpt-5.5", Auto, 4356, 5625, 11933),
        ("gpt-5.5", Auto, 10400, 4771, 11739),
        ("gpt-6-astra", High, u32::MAX, 1, 2458),
        ("gpt-6-astra", Original, 6400, 4800, 36000),
    ] {
        let c = Counter::new(id, Options::default()).unwrap();
        for (w, h) in [(w, h), (h, w)] {
            assert_eq!(
                c.image(w, h, detail).unwrap().tokens,
                expected,
                "{id} {w}×{h}"
            );
        }
    }
    // At the edge cap, 3289 scales to 448.5. Rounding to 449 requires
    // 15 rows of 2048 patches, beyond the 30,000-patch ceiling.
    let c = Counter::new("gpt-6-astra", Options::default()).unwrap();
    for (w, h) in [(6400, 4801), (480590, 3289), (3289, 480590)] {
        assert!(matches!(c.image(w, h, Original), Err(Error::Invalid(_))));
    }
}

#[test]
fn deprecated_openai_images_support_only_unresized_patch_counts() {
    use tocolo::{Detail::*, Error, Quality};

    // The current guide publishes multipliers but omits these models from
    // the sizing table. Stop at the earlier guide's no-resize boundaries.
    for (model, seven_patches, full_budget) in [
        ("o4-mini", 13, 2642),
        ("gpt-5-mini", 9, 1844),
        ("gpt-5-nano", 11, 2304),
    ] {
        let c = Counter::new(model, Options::default()).unwrap();
        for detail in [Low, Auto, High] {
            let result = c.image(193, 32, detail).unwrap();
            assert_eq!(result.tokens, seven_patches);
            assert_eq!(result.quality, Quality::Estimate);
        }
        assert_eq!(c.image(1536, 1024, Auto).unwrap().tokens, full_budget);
        assert_eq!(c.image(1024, 1536, High).unwrap().tokens, full_budget);
        assert!(c.image(512, 512, Low).is_ok());
        assert!(c.image(2048, 1, High).is_ok());
        for (w, h, detail) in [
            (1, 1, Original),
            (513, 1, Low),
            (1, 2049, Auto),
            (1537, 1024, High),
            (1024, 1537, Auto),
            (u32::MAX, u32::MAX, High),
        ] {
            assert!(matches!(c.image(w, h, detail), Err(Error::Unsupported(_))));
        }
    }
}

#[test]
fn gemma4_images_resize_up_and_down_before_pooling() {
    use tocolo::Detail::*;

    for model in [
        "google/gemma-4-12B-it",
        "gemma-4-31b-it",
        "google/embeddinggemma-2",
    ] {
        let c = Counter::new(model, Options::default()).unwrap();
        // Gemma processors resize even tiny inputs to the target area.
        // A square fills a 16×16 merged grid at the default budget of 280.
        for (detail, expected) in [(Low, 66), (Auto, 258), (High, 531), (Original, 1091)] {
            for edge in [1, 480, 2048, u32::MAX] {
                assert_eq!(c.image(edge, edge, detail).unwrap().tokens, expected);
            }
        }
        // At 960×672 the 20×14 grid fits exactly. One more pixel of width
        // forces the shorter side below a complete 14th row.
        for (w, h, expected) in [
            (959, 672, 268),
            (960, 672, 282),
            (961, 672, 262),
            (1, 281, 282),
            (u32::MAX, 1, 282),
        ] {
            assert_eq!(c.image(w, h, Auto).unwrap().tokens, expected);
            assert_eq!(c.image(h, w, Auto).unwrap().tokens, expected);
        }
    }
}

#[test]
fn llama4_images_include_only_the_selected_tiles_and_delimiters() {
    use tocolo::{Detail, Quality};

    let model = "meta-llama/Llama-4-Maverick-17B-128E-Instruct";
    let c = Counter::new(model, Options::default()).unwrap();
    for (w, h, expected) in [
        (336, 336, 147), // overview only
        (337, 336, 437), // two local tiles plus the overview
        (672, 672, 727),
        (1920, 1080, 2322), // best fit is 5×3, not 16 local tiles
        (2048, 2048, 2467),
        (u32::MAX, u32::MAX, 2467),
    ] {
        assert_eq!(c.image(w, h, Detail::Auto).unwrap().tokens, expected);
        assert_eq!(c.image(h, w, Detail::Auto).unwrap().tokens, expected);
    }
    assert_eq!(
        c.image(336, 336, Detail::Auto).unwrap().quality,
        Quality::Formula
    );
    let hosted = Counter::new("meta.llama4-scout-17b-instruct-v1:0", Options::default()).unwrap();
    assert_eq!(
        hosted.image(336, 336, Detail::Auto).unwrap().quality,
        Quality::Estimate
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
    // The Python grid at this large metadata-only size is 144 x 8, plus two markers.
    let embed = Counter::new("Qwen/Qwen3-VL-Embedding-2B", Options::default()).unwrap();
    assert_eq!(
        embed
            .image(3_435_973_749, 212_097_145, Detail::Auto)
            .unwrap()
            .tokens,
        1154
    );
    // Exact 200:1 aspect ratio accepted; 201:1 rejected.
    assert!(qwen3_vl.image(2000, 10, Detail::Auto).is_ok());
    assert!(matches!(
        qwen3_vl.image(2001, 10, Detail::Auto),
        Err(tocolo::Error::Invalid(_))
    ));
}

#[test]
fn vision_processors_manifest_covers_all_rules_and_golden_cases() {
    use std::collections::BTreeSet;

    let specs = tocolo::vision_specs();
    let used: BTreeSet<_> = tocolo::models().iter().filter_map(|m| m.vision).collect();
    assert!(!used.is_empty());
    assert_eq!(specs.keys().copied().collect::<BTreeSet<_>>(), used);
    for (rule, spec) in specs {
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
fn pdf_pages_without_text_warn_even_in_mixed_documents() {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use serde_json::json;
    use tocolo::Quality;
    let build = |first: &[u8], second: &[u8]| {
        let mut pdf = lopdf::Document::load_mem(include_bytes!("fixtures/two-pages.pdf")).unwrap();
        for (page, stream) in [(1, first), (2, second)] {
            pdf.change_page_content(pdf.get_pages()[&page], stream.to_vec())
                .unwrap();
        }
        let mut bytes = Vec::new();
        pdf.save_to(&mut bytes).unwrap();
        bytes
    };
    let empty = b"BT /F1 10 Tf T* ET";
    let drawn = b"BT /F1 10 Tf (a page) Tj ET";
    let blank = build(empty, b"BT /F1 10 Tf (   ) Tj ET");
    let first = build(empty, drawn);
    let second = build(drawn, empty);
    let prefixed = build(&[empty.as_slice(), b" ", drawn.as_slice()].concat(), empty);
    for id in [
        "gpt-4o",
        "claude-sonnet-4-6",
        "claude-opus-5-5",
        "claude-fable-5-2",
    ] {
        let c = Counter::new(id, Options::default()).unwrap();
        let no_text = c.pdf_bytes(&blank).unwrap();
        assert!(no_text.scanned_warning);
        assert_eq!(no_text.tokens, no_text.visual_allowance);
        assert_eq!(no_text.extracted_text.unwrap().tokens, 0);
        let mixed = c.pdf_bytes(&first).unwrap();
        assert_eq!(mixed, c.pdf_bytes(&second).unwrap());
        assert_eq!(mixed, c.pdf_bytes(&prefixed).unwrap());
        assert_eq!(mixed.pages, 2);
        assert!(mixed.scanned_warning);
        assert_eq!(
            mixed.tokens,
            mixed.visual_allowance + c.text_tokens("a page\n").unwrap()
        );
        if id.starts_with("claude-") {
            assert_eq!(mixed.visual_allowance, 3060);
            let body = serde_json::from_value(json!({
                "messages":[{"role":"user","content":[
                    {"type":"document","source":{"type":"base64","media_type":"application/pdf","data":STANDARD.encode(&first)}},
                    {"type":"text","text":"요약해 주세요."}
                ]}]
            })).unwrap();
            let receipt = c.anthropic_messages_detailed(&body).unwrap();
            assert_eq!(receipt.quality, Quality::Estimate);
            assert_eq!(receipt.breakdown.pdf, mixed.tokens);
            assert!(
                receipt
                    .warnings
                    .iter()
                    .any(|w| w.contains("no extractable text"))
            );
        }
    }
}

#[cfg(feature = "pdf")]
#[test]
fn pdf_text_spacing_does_not_depend_on_numeric_spelling() {
    let counter = Counter::new("gpt-4o", Options::default()).unwrap();
    let array = |operands: &str| {
        let mut pdf = lopdf::Document::load_mem(include_bytes!("fixtures/two-pages.pdf")).unwrap();
        let text = format!("BT /F1 12 Tf [{operands}] TJ ET");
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
    let tokens = |offset: &str| {
        array(&format!(
            "(foo) {offset} (bar) {offset} (foo) {offset} (bar)"
        ))
    };
    let spaced = tokens("-220");
    assert_ne!(spaced, tokens("0"));
    assert_eq!(spaced, tokens("-220.0"));
    assert_eq!(spaced, tokens("-220.5"));
    assert_eq!(spaced, array("(foo bar foo bar)"));
    for explicit in [
        "(foo ) -220 (bar ) -220.5 (foo ) -220 (bar)",
        "(foo) -220 ( bar) -220.5 ( foo) -220 ( bar)",
        "(foo) -220 () ( bar) -220 -220 (foo ) -220 (bar)",
    ] {
        assert_eq!(spaced, array(explicit), "{explicit}");
    }
    // Literal double spaces are user text, even around a large adjustment.
    let literal = array("(foo  bar  foo  bar)");
    assert_ne!(spaced, literal);
    assert_eq!(
        literal,
        array("(foo ) -220 ( bar ) -220 ( foo ) -220 ( bar)")
    );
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
    // A 16px side rounds to zero. Upscaling an 80:1 strip needs 18 cells
    // before the clip budget limits each of the 4,000 pairs to 16.
    let hosted = Counter::new("qwen4-max", Options::default()).unwrap();
    for (w, h) in [(1280, 16), (16, 1280), (3200, 16), (1280, 17)] {
        let video = hosted
            .video(400_000, Some(20.), Some(w), Some(h), Detail::Auto)
            .unwrap();
        assert_eq!(video.tokens, 64_002, "{w}x{h}");
    }
    assert_eq!(
        hosted
            .video(364_000, Some(20.), Some(1280), Some(16), Detail::Auto)
            .unwrap()
            .tokens,
        65_522
    );
    // These processors insert a pair of markers per temporal grid.
    assert_eq!(run("MiniMax-M3.1-Flash", 10_000, None, 280), 510);
    for id in ["Qwen/Qwen3-VL-Embedding-2B", "Qwen/Qwen3-VL-Embedding-8B"] {
        // The 128-cell video minimum scales a 320px square to 12 x 12.
        assert_eq!(run(id, 10_000, None, 320), 730);
        assert_eq!(run(id, 120_000, None, 320), 4672);
        // Native 512px frames use 256 cells plus two markers per pair.
        assert_eq!(run(id, 5_000, None, 512), 516);
        assert_eq!(run(id, 5_999, None, 512), 516);
        assert_eq!(run(id, 6_000, None, 512), 774);
        assert_eq!(run(id, 2_399, Some(2.5), 512), 516);
        assert_eq!(run(id, 2_400, Some(2.5), 512), 774);
    }
}

#[test]
fn short_embedding_limits_reserve_special_positions_and_report_overflow() {
    for (model, limit) in [
        ("sentence-transformers/all-MiniLM-L6-v2", 254),
        ("sentence-transformers/all-mpnet-base-v2", 382),
        ("BAAI/bge-m3", 8190),
        ("intfloat/multilingual-e5-large", 510),
        ("Qwen/Qwen3-VL-Embedding-2B", 8172),
        ("Qwen/Qwen3-VL-Embedding-8B", 8172),
        // Each pinned single-sequence processor appends <|endoftext|>.
        ("Qwen/Qwen3-Embedding-0.6B", 32767),
        ("Qwen/Qwen3-Embedding-4B", 32767),
        ("Qwen/Qwen3-Embedding-8B", 32767),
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
fn command_a_vision_counts_tiles_and_thumbnail_only_at_high_detail() {
    use tocolo::{CountUnit, Detail::*, Error, Quality};
    let c = Counter::new("command-a-vision-07-2025", Options::default()).unwrap();
    for (w, h, detail, expected) in [
        // Cohere's API example resizes to 1024 × 2048, eight tiles and a preview.
        (10_000, 20_000, High, 2304),
        (20_000, 10_000, Auto, 2304),
        (20_000, 10_000, Low, 256),
        (768, 768, Auto, 256),
        (769, 512, Auto, 768),
        (512, 512, High, 512),
        (513, 513, High, 1280),
        (1536, 2048, High, 3328),
        (u32::MAX, u32::MAX, Auto, 2560),
        (1, u32::MAX, Auto, 1280),
    ] {
        let count = c.image(w, h, detail).unwrap();
        assert_eq!(
            (count.tokens, count.quality, count.unit),
            (expected, Quality::Estimate, CountUnit::Tokens),
            "{w}x{h} {detail:?}"
        );
    }
    assert!(matches!(c.image(0, 500, Auto), Err(Error::Invalid(_))));
    assert!(matches!(
        c.image(512, 512, Original),
        Err(Error::Unsupported(_))
    ));
    let caps = c.capabilities();
    assert!(caps.vision.is_some() && caps.video.is_none());
    for dim in [None, Some(512)] {
        assert!(matches!(
            c.video(1000, None, dim, dim, Auto),
            Err(Error::Unsupported(_))
        ));
    }
}

#[test]
fn kanana_omni_image_grid_includes_markers_and_rejects_video() {
    use tocolo::{CountUnit, Detail, Error, Quality};
    let c = Counter::new("kakaocorp/kanana-2-o-1.3b", Options::default()).unwrap();
    assert_eq!(c.model().limits.unwrap().context_window, Some(32_768));
    for (w, h, expected) in [
        (1, 1, 102),
        (200, 1, 144),
        (336, 336, 102), // ties round to even
        (337, 337, 123),
        (400, 400, 146),
        (1280, 1280, 1602),
        (1920, 1080, 1592),
        (4032, 3024, 1566),
        (u32::MAX, u32::MAX, 1602),
    ] {
        let count = c.image(w, h, Detail::Auto).unwrap();
        assert_eq!(
            (count.tokens, count.quality, count.unit),
            (expected, Quality::Estimate, CountUnit::Tokens),
            "{w}x{h}"
        );
    }
    for (w, h) in [(0, 320), (320, 0), (201, 1), (1, 201)] {
        assert!(matches!(
            c.image(w, h, Detail::Auto),
            Err(Error::Invalid(_))
        ));
    }
    assert!(matches!(
        c.image(320, 320, Detail::High),
        Err(Error::Unsupported(_))
    ));
    for dim in [None, Some(320)] {
        assert!(matches!(
            c.video(1000, None, dim, dim, Detail::Auto),
            Err(Error::Unsupported(_))
        ));
    }
    #[cfg(feature = "image")]
    assert_eq!(
        c.image_bytes(include_bytes!("fixtures/square.png"), Detail::Auto)
            .unwrap()
            .tokens,
        102
    );
}

#[test]
fn kanana_omni_rounds_audio_after_flooring_mel_frames() {
    use tocolo::{
        AudioDirection::{Input, Output},
        CountUnit, Error, Quality,
    };
    let c = Counter::new("kakaocorp/kanana-2-o-1.3b", Options::default()).unwrap();
    for (frames, expected) in [
        (400, 3),
        (1280, 3),
        (1439, 3),
        (1440, 4),
        (16_000, 15),
        (960_000, 752), // first complete chunk
        (960_159, 752),
        (960_160, 753),
        (28_800_000, 22_502),
    ] {
        let count = c.audio(frames, 16_000, Input).unwrap();
        assert_eq!(
            (count.tokens, count.quality, count.unit),
            (expected, Quality::Estimate, CountUnit::Placeholders),
            "{frames} samples"
        );
    }
    for frames in [0, 399, 28_800_001, u64::MAX] {
        assert!(matches!(
            c.audio(frames, 16_000, Input),
            Err(Error::Invalid(_))
        ));
    }
    assert!(matches!(c.audio(8000, 8000, Input), Err(Error::Invalid(_))));
    assert!(matches!(
        c.audio(16_000, 16_000, Output),
        Err(Error::Unsupported(_))
    ));
}

#[cfg(feature = "wav")]
#[test]
fn kanana_omni_checks_channel_and_rate_before_counting_wav_frames() {
    use tocolo::{AudioDirection::Input, Error, Quality};
    let c = Counter::new("kakaocorp/kanana-2-o-1.3b", Options::default()).unwrap();
    for (channels, sample_rate) in [(1, 16_000), (1, 8000), (2, 16_000)] {
        let spec = hound::WavSpec {
            channels,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut wav = Vec::new();
        let mut writer = hound::WavWriter::new(std::io::Cursor::new(&mut wav), spec).unwrap();
        for _ in 0..sample_rate * u32::from(channels) {
            writer.write_sample(0_i16).unwrap();
        }
        writer.finalize().unwrap();
        for result in [c.wav_bytes(&wav, Input), c.audio_bytes(&wav, Input, false)] {
            if channels == 1 && sample_rate == 16_000 {
                assert_eq!(result.unwrap().tokens, 15);
            } else {
                assert!(matches!(result, Err(Error::Invalid(_))));
            }
        }
        let estimate = c.audio_bytes(&wav, Input, true).unwrap();
        assert_eq!((estimate.tokens, estimate.quality), (15, Quality::Estimate));
    }
}

#[test]
fn phi_crops_keep_row_separators_and_match_mask_boundaries() {
    use tocolo::{CountUnit, Detail, Error, Quality};

    // Phi-3 and 3.5 ship different crop budgets. At the aspect-ratio limit
    // the resized short side is exactly one pixel.
    for (id, limit, square) in [
        ("microsoft/Phi-3-vision-128k-instruct", 16 * 336, 2509),
        ("microsoft/Phi-3.5-vision-instruct", 4 * 336, 757),
    ] {
        let c = Counter::new(id, Options::default()).unwrap();
        assert_eq!(c.image(448, 448, Detail::Auto).unwrap().tokens, square);
        assert!(c.image(limit, 1, Detail::Auto).is_ok());
        assert!(matches!(
            c.image(1, limit + 1, Detail::Auto),
            Err(Error::Invalid(_))
        ));
    }
    let c = Counter::new("microsoft/Phi-4-multimodal-instruct", Options::default()).unwrap();
    // Transformers 5.23.0 Phi4MultimodalImageProcessor with dynamic_hd=36.
    for (w, h, tokens) in [
        (448, 28, 290),
        (448, 29, 307),
        (449, 448, 561),
        (448, 449, 562),
        (2689, 2688, 9585),
        (3240, 2180, 6481),
        (2180, 3240, 6513),
    ] {
        let count = c.image(w, h, Detail::Auto).unwrap();
        assert_eq!(
            (count.tokens, count.quality, count.unit),
            (tokens, Quality::Formula, CountUnit::Tokens),
            "{w}x{h}"
        );
    }
    assert!(c.image(448, 10, Detail::Auto).is_ok());
    assert!(matches!(
        c.image(448, 9, Detail::Auto),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        c.image(448, 448, Detail::High),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn microsoft_image_processors_distinguish_grids_and_encoder_positions() {
    use tocolo::{CountUnit, Detail, Error};

    // Fara1.5 reads nested processor_config.json before preprocessor_config.json.
    // The latter would incorrectly upscale a 64×64 screenshot to 66 positions.
    for id in [
        "microsoft/Fara1.5-4B",
        "microsoft/Fara1.5-9B",
        "microsoft/Fara1.5-27B",
    ] {
        let c = Counter::new(id, Options::default()).unwrap();
        assert_eq!(c.image(64, 64, Detail::Auto).unwrap().tokens, 6);
        assert_eq!(c.image(1920, 1080, Detail::Auto).unwrap().tokens, 2042);
        assert!(matches!(
            c.image(201, 1, Detail::Auto),
            Err(Error::Invalid(_))
        ));
    }
    let c = Counter::new("microsoft/Fara-7B", Options::default()).unwrap();
    assert_eq!(c.image(1920, 1080, Detail::Auto).unwrap().tokens, 2693);
    let c = Counter::new("microsoft/Florence-2-base", Options::default()).unwrap();
    let image = c.image(1280, 720, Detail::Auto).unwrap();
    assert_eq!(
        (image.tokens, image.unit),
        (577, CountUnit::EncoderPositions)
    );
    assert!(matches!(
        c.video(1000, None, Some(1280), Some(720), Detail::Auto),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn phi4_audio_keeps_only_complete_windows_before_compression() {
    use tocolo::{
        AudioDirection::{Input, Output},
        CountUnit, Error, Quality,
    };

    let c = Counter::new("microsoft/Phi-4-multimodal-instruct", Options::default()).unwrap();
    // Transformers 5.23.0 Phi4MultimodalFeatureExtractor at 16 kHz.
    for (frames, tokens) in [
        (400, 1),
        (1679, 1),
        (1680, 2),
        (2959, 2),
        (2960, 3),
        (8000, 6),
        (16_000, 13),
        (640_000, 500),
        (28_800_000, 22_500),
    ] {
        let count = c.audio(frames, 16_000, Input).unwrap();
        assert_eq!(
            (count.tokens, count.quality, count.unit),
            (tokens, Quality::Formula, CountUnit::Placeholders),
            "{frames} samples"
        );
    }
    assert!(matches!(
        c.audio(399, 16_000, Input),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(c.audio(8000, 8000, Input), Err(Error::Invalid(_))));
    assert!(matches!(
        c.audio(16_000, 16_000, Output),
        Err(Error::Unsupported(_))
    ));
    let resampled = c.audio_resampled(8000, 8000, Input, true).unwrap();
    assert_eq!(
        (resampled.tokens, resampled.quality),
        (13, Quality::Estimate)
    );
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

#[test]
fn gemini_generation_uses_separate_image_page_video_and_audio_budgets() {
    use tocolo::{AudioDirection, Detail, Quality};
    for id in [
        "gemini-3-flash-preview",
        "gemini-3.8-flash",
        "gemini-4-argon",
        "gemini-4-hydrogen",
    ] {
        let c = Counter::new(id, Options::default()).unwrap();
        for (w, h, expected) in [
            (96, 92, 1088),
            (597, 566, 1088),
            (128, 128, 1089),
            (400, 301, 1102),
            (1280, 800, 1092),
            (1, u32::MAX, 1120),
        ] {
            let count = c.image(w, h, Detail::Auto).unwrap();
            assert_eq!(
                (count.tokens, count.quality),
                (expected, Quality::Estimate),
                "{id} {w}×{h}"
            );
            assert_eq!(count.tokens, c.image(h, w, Detail::Auto).unwrap().tokens);
        }
        assert_eq!(
            c.audio(16000, 16000, AudioDirection::Input).unwrap().tokens,
            25
        );
        let pdf = c
            .pdf_bytes(include_bytes!("fixtures/two-pages.pdf"))
            .unwrap();
        assert_eq!(
            (pdf.tokens, pdf.visual_allowance, pdf.pages),
            (1040, 1040, 2)
        );
        assert_eq!(pdf.quality, Quality::Estimate);
        assert!(pdf.extracted_text.is_none());
        let video = |ms, w, h| {
            c.video(ms, None, Some(w), Some(h), Detail::Auto)
                .unwrap()
                .tokens
        };
        assert_eq!(video(0, 160, 90), 0);
        assert_eq!(video(1, 160, 90), 66);
        assert_eq!(video(1334, 160, 90), 66);
        assert_eq!(video(1334, 176, 144), 63);
        assert_eq!(video(4000, 256, 144), 264);
        assert_eq!(
            c.video(1000, None, None, None, Detail::Auto)
                .unwrap()
                .tokens,
            70
        );
        assert_eq!(
            c.video(1000, None, None, None, Detail::High)
                .unwrap()
                .tokens,
            280
        );
        assert!(c.video(1000, None, None, None, Detail::Original).is_err());
        assert!(
            c.video(u64::MAX, Some(1000.0), None, None, Detail::Auto)
                .is_err()
        );
    }
    // An image-output model reports a fixed input charge on the same asset.
    for id in ["gemini-3.1-flash-image", "gemini-3.1-flash-lite-image"] {
        let count = Counter::new(id, Options::default())
            .unwrap()
            .image(96, 92, Detail::Auto)
            .unwrap();
        assert_eq!((count.tokens, count.quality), (1120, Quality::Estimate));
    }
    let old = Counter::new("gemini-2.5-flash", Options::default()).unwrap();
    assert_eq!(
        old.audio(16000, 16000, AudioDirection::Input)
            .unwrap()
            .tokens,
        32
    );
    assert_eq!(
        old.pdf_bytes(include_bytes!("fixtures/two-pages.pdf"))
            .unwrap()
            .tokens,
        516
    );
    assert_eq!(old.image(96, 92, Detail::Auto).unwrap().tokens, 258);
}
