#![cfg(feature = "wav")]
use lexcount::{
    AudioDirection::{Input, Output},
    Counter, Error, Options, Quality,
};

fn model(id: &str) -> Counter {
    Counter::new(id, Options::default()).unwrap()
}

#[test]
fn realtime_counts_one_contiguous_clip_by_direction() {
    for (id, rate) in [
        ("gpt-audio-mini", 20),
        ("gpt-audio-1.5", 20),
        ("gpt-4o-mini-tts", 25),
        ("gemini-2.5-flash-preview-tts", 25),
        ("gpt-realtime-2.1-mini", 20),
    ] {
        assert_eq!(
            model(id).audio(24_000, 24_000, Output).unwrap().tokens,
            rate
        );
    }
    let c = model("gpt-realtime-2.1");
    for (n, direction, expected) in [
        (0, Input, 0),
        (1, Input, 1),
        (2400, Input, 1),
        (2401, Input, 2),
        (24000, Input, 10),
        (24000, Output, 20),
    ] {
        let result = c.audio(n, 24000, direction).unwrap();
        assert_eq!(
            (result.tokens, result.quality),
            (expected, Quality::Estimate)
        );
    }
    assert!(matches!(
        c.audio(u64::MAX, 1, Output),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(c.audio(0, 0, Input), Err(Error::Invalid(_))));
    assert_eq!(
        model("gemini-4-live")
            .audio(16000, 16000, Output)
            .unwrap()
            .tokens,
        25
    );
    assert!(matches!(
        model("gemini-3.8-flash-tts").audio(100, 16000, Input),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        model("gemini-3.5-transcribe").audio(100, 16000, Output),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        model("gpt-4o").audio(1, 16000, Output),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn qwen_positions_match_upstream_processor() {
    let report: serde_json::Value = serde_json::from_str(include_str!(
        "../docs/evidence/speech-processor-results.json"
    ))
    .unwrap();
    for id in report["model_ids"].as_array().unwrap() {
        let c = model(id.as_str().unwrap());
        for (samples, n) in report["single_clip_samples_to_audio_positions"]
            .as_object()
            .unwrap()
        {
            let count = c.audio(samples.parse().unwrap(), 16000, Input).unwrap();
            assert_eq!(
                (count.tokens, count.quality),
                (n.as_u64().unwrap(), Quality::Formula)
            );
        }
        assert!(matches!(
            c.audio(24000, 24000, Input),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            c.audio(16000, 16000, Output),
            Err(Error::Unsupported(_))
        ));
    }
}

#[test]
fn fish_counts_semantic_frames_from_native_pcm() {
    for id in ["fishaudio/drama-3", "fishaudio/s2-pro"] {
        let c = model(id);
        for (frames, expected) in [(1, 1), (2048, 1), (2049, 2), (44100, 22)] {
            for (dir, quality) in [(Input, Quality::Formula), (Output, Quality::Estimate)] {
                let count = c.audio(frames, 44100, dir).unwrap();
                assert_eq!((count.tokens, count.quality), (expected, quality));
            }
        }
        assert!(matches!(
            c.audio(48000, 48000, Input),
            Err(Error::Invalid(_))
        ));
    }
}

#[test]
fn wav_counts_channel_frames_and_rejects_truncation() {
    let path = std::env::temp_dir().join(format!("lexcount-audio-{}.wav", std::process::id()));
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: 16000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&path, spec).unwrap();
    for _ in 0..3200 {
        writer.write_sample(0_i16).unwrap();
    }
    writer.finalize().unwrap();
    let c = model("gpt-realtime-2");
    assert_eq!(c.wav_file(&path, Input).unwrap().tokens, 1);
    assert!(matches!(
        model("Qwen/Qwen3-ASR-1.7B-hf").wav_file(&path, Input),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        model("salesforce-sovereign-intelligence/SOV-Transcribe-1").wav_file(&path, Input),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        model("nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B").wav_file(&path, Input),
        Err(Error::Invalid(_))
    ));
    let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.set_len(file.metadata().unwrap().len() - 1).unwrap();
    drop(file);
    assert!(matches!(c.wav_file(&path, Input), Err(Error::Invalid(_))));
    std::fs::write(&path, b"invalid header").unwrap();
    assert!(matches!(c.wav_file(&path, Input), Err(Error::Invalid(_))));
    std::fs::remove_file(path).unwrap();
}

#[test]
fn gemini_developer_and_qwen_follow_model_specific_directions() {
    let flash = model("gemini-2.5-flash");
    for (frames, expected) in [
        (0, 0),
        (1, 1),
        (750, 1),
        (751, 2),
        (88_800, 119),
        (103_680, 139),
    ] {
        let count = flash.audio(frames, 24_000, Input).unwrap();
        assert_eq!((count.tokens, count.quality), (expected, Quality::Estimate));
    }
    assert!(matches!(
        model("gemini-4-neon").audio(24_000, 24_000, Output),
        Err(Error::Unsupported(_))
    ));
    let omni = model("qwen3.5-omni-plus-realtime");
    for (frames, input, output) in [
        (0, 0, 0),
        (1, 7, 13),
        (24_000, 7, 13),
        (24_001, 8, 13),
        (48_000, 14, 25),
        (240_000, 70, 125),
    ] {
        assert_eq!(omni.audio(frames, 24_000, Input).unwrap().tokens, input);
        assert_eq!(omni.audio(frames, 24_000, Output).unwrap().tokens, output);
    }
    assert_eq!(
        model("qwen-audio-3.1-realtime-plus")
            .audio(240_000, 24_000, Input)
            .unwrap()
            .tokens,
        125
    );
    assert!(matches!(
        model("qwen3.8-omni-flash").audio(24_000, 24_000, Output),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn wav_with_streamed_sizes_uses_complete_pcm_frames_to_eof() {
    let path = std::env::temp_dir().join(format!("lexcount-streamed-{}.wav", std::process::id()));
    let mut bytes = b"RIFF\xff\xff\xff\xffWAVEfmt \x10\0\0\0\x01\0\x01\0\xc0\x5d\0\0\x80\xbb\0\0\x02\0\x10\0data\xff\xff\xff\xff".to_vec();
    bytes.resize(bytes.len() + 88_800 * 2, 0);
    std::fs::write(&path, &bytes).unwrap();
    let model = model("gemini-2.5-flash");
    assert_eq!(model.wav_file(&path, Input).unwrap().tokens, 119);
    bytes.pop();
    std::fs::write(&path, &bytes).unwrap();
    assert!(matches!(
        model.wav_file(&path, Input),
        Err(Error::Invalid(_))
    ));
    std::fs::remove_file(path).unwrap();
}

#[test]
fn voxtral_offline_transcription_counts_audio_context_positions() {
    for variant in ["mini", "small"] {
        for suffix in ["3-0", "3", "latest"] {
            let c = model(&format!("voxtral-{variant}-transcribe-{suffix}"));
            for (samples, positions) in [(0, 0), (1, 1), (1280, 1), (1281, 2), (160000, 125)] {
                let result = c.audio(samples, 16000, Input).unwrap();
                assert_eq!(
                    (result.tokens, result.quality),
                    (positions, Quality::Estimate)
                );
                assert_eq!(result.method, "voxtral_transcribe_audio_positions");
            }
            assert!(matches!(
                c.audio(16000, 16000, Output),
                Err(Error::Unsupported(_))
            ));
        }
    }
}

#[test]
fn voxtral_2507_pads_each_clip_to_the_next_chunk() {
    let report: serde_json::Value =
        serde_json::from_str(include_str!("../docs/evidence/voxtral-audio-results.json")).unwrap();
    for id in report["model_ids"].as_array().unwrap() {
        let c = model(id.as_str().unwrap());
        for (samples, positions) in report["samples_to_audio_positions"].as_object().unwrap() {
            let result = c.audio(samples.parse().unwrap(), 16000, Input).unwrap();
            assert_eq!(
                (result.tokens, result.quality),
                (positions.as_u64().unwrap(), Quality::Formula)
            );
        }
        assert!(matches!(
            c.audio(48000, 48000, Input),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            c.audio(16000, 16000, Output),
            Err(Error::Unsupported(_))
        ));
    }
}

#[test]
fn sov_and_phonon_match_checkpoint_lengths() {
    let report: serde_json::Value =
        serde_json::from_str(include_str!("../docs/evidence/sov-phonon-results.json")).unwrap();
    let sov = model("salesforce-sovereign-intelligence/SOV-Transcribe-1");
    for (samples, expected) in report["sov_samples_16000hz_to_audio_placeholders"]
        .as_object()
        .unwrap()
    {
        let got = sov.audio(samples.parse().unwrap(), 16_000, Input).unwrap();
        assert_eq!(
            (got.tokens, got.quality),
            (expected.as_u64().unwrap(), Quality::Formula)
        );
    }
    assert!(matches!(
        sov.audio(1, 24_000, Input),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        sov.audio(1, 16_000, Output),
        Err(Error::Unsupported(_))
    ));

    let phonon = model("gradium/phonon-31m-en");
    for (latents, samples) in report["phonon_latent_frames_to_decoded_samples_24000hz"]
        .as_object()
        .unwrap()
    {
        let got = phonon
            .audio(samples.as_u64().unwrap(), 24_000, Output)
            .unwrap();
        assert_eq!(
            (got.tokens, got.quality),
            (latents.parse().unwrap(), Quality::Estimate)
        );
    }
    assert_eq!(phonon.audio(1921, 24_000, Output).unwrap().tokens, 2);
    assert_eq!(phonon.audio(0, 24_000, Output).unwrap().tokens, 0);
    assert!(matches!(
        phonon.audio(1, 24_000, Input),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn qwen_tts_next_matches_published_original_duration_pairs() {
    let c = model("qwen-audio-3.1-tts-next");
    // Centiseconds and output usage reported in the synthesis experiment.
    for (centiseconds, reported) in [
        (660, 1320),
        (3208, 6416),
        (6996, 13992),
        (3736, 7472),
        (12000, 24000),
    ] {
        let result = c.audio(centiseconds * 480, 48_000, Output).unwrap();
        assert_eq!(
            (result.tokens, result.quality),
            (reported, Quality::Estimate)
        );
    }
    assert!(matches!(
        c.audio(1, 48000, Input),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn nemotron_transcribe_matches_audio_placeholders_in_complete_requests() {
    let report: serde_json::Value = serde_json::from_str(include_str!(
        "../docs/evidence/nemotron-transcribe-results.json"
    ))
    .unwrap();
    let counter = model(report["model"].as_str().unwrap());
    for (samples, positions) in report["samples_16000hz_to_audio_placeholders"]
        .as_object()
        .unwrap()
    {
        let count = counter
            .audio(samples.parse().unwrap(), 16_000, Input)
            .unwrap();
        assert_eq!(
            count.tokens,
            positions.as_u64().unwrap(),
            "{samples} samples"
        );
        assert_eq!(count.quality, Quality::Formula);
        assert_eq!(count.method, "nemotron_transcribe_audio_positions");
    }
    assert!(matches!(
        counter.audio(16000, 8000, Input),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        counter.audio(16000, 16000, Output),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn whisper_counts_one_padded_encoder_window() {
    for id in [
        "openai/whisper-large-v2",
        "openai/whisper-large-v3",
        "openai/whisper-large-v3-turbo",
        "distil-whisper/distil-large-v3",
        "distil-whisper/distil-large-v3.5",
    ] {
        let c = model(id);
        for frames in [0, 1, 16000, 479999, 480000] {
            let count = c.audio(frames, 16000, Input).unwrap();
            assert_eq!(count.tokens, 1500);
            assert_eq!(count.quality, Quality::Formula);
        }
        assert!(matches!(
            c.audio(480001, 16000, Input),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            c.audio(16000, 8000, Input),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            c.audio(16000, 16000, Output),
            Err(Error::Unsupported(_))
        ));
    }
}

#[test]
fn parakeet_counts_match_checkpoint_frontends() {
    let report: serde_json::Value =
        serde_json::from_str(include_str!("../docs/evidence/parakeet-results.json")).unwrap();
    for (id, cases) in report["samples_16000hz_to_valid_encoder_positions"]
        .as_object()
        .unwrap()
    {
        let counter = model(id);
        for (samples, expected) in cases.as_object().unwrap() {
            let count = counter.audio(samples.parse().unwrap(), 16_000, Input);
            if let Some(positions) = expected.as_u64() {
                let count = count.unwrap();
                assert_eq!(
                    (count.tokens, count.quality),
                    (positions, Quality::Formula),
                    "{id} at {samples}"
                );
            } else {
                assert!(matches!(count, Err(Error::Invalid(_))));
            }
        }
        assert!(matches!(
            counter.audio(16000, 8000, Input),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            counter.audio(16000, 16000, Output),
            Err(Error::Unsupported(_))
        ));
    }
}

#[test]
fn muse_spark_open_counts_embedded_audio() {
    let c = model("meta-models/Muse-Spark-Open-816B-A42B");
    for (samples, positions) in [
        (0, 0),
        (1, 1),
        (1919, 1),
        (1920, 1),
        (1921, 2),
        (240000, 125),
    ] {
        let count = c.audio(samples, 24_000, Input).unwrap();
        assert_eq!((count.tokens, count.quality), (positions, Quality::Formula));
    }
    assert!(matches!(
        c.audio(16000, 16000, Input),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        c.audio(24000, 24000, Output),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn mimo_patch_counts_match_the_checkpoint_frontends() {
    let report: serde_json::Value =
        serde_json::from_str(include_str!("../docs/evidence/mimo-results.json")).unwrap();
    for (id, checkpoint) in report["checkpoints"].as_object().unwrap() {
        let c = model(id);
        for (length, expected) in checkpoint["samples_to_positions"].as_object().unwrap() {
            let count = c.audio(length.parse().unwrap(), 24_000, Input);
            if let Some(positions) = expected.as_u64() {
                let count = count.unwrap();
                assert_eq!((count.tokens, count.quality), (positions, Quality::Formula));
            } else {
                assert!(matches!(count, Err(Error::Invalid(_))));
            }
        }
        assert!(matches!(
            c.audio(16_000, 16_000, Input),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            c.audio(24_000, 24_000, Output),
            Err(Error::Unsupported(_))
        ));
    }
}

#[test]
fn gemma_and_cohere_match_the_reference_clip_suite() {
    let report: serde_json::Value = serde_json::from_str(include_str!(
        "../docs/evidence/gemma-cohere-audio-results.json"
    ))
    .unwrap();
    for (id, checkpoint) in report["checkpoints"].as_object().unwrap() {
        let counter = model(id);
        for (frames, expected) in checkpoint["samples_to_positions"].as_object().unwrap() {
            let result = counter.audio(frames.parse().unwrap(), 16_000, Input);
            match expected.as_u64() {
                Some(n) => {
                    let count = result.unwrap();
                    assert_eq!(
                        (count.tokens, count.quality),
                        (n, Quality::Formula),
                        "{id} at {frames}"
                    );
                }
                None => assert!(matches!(result, Err(Error::Invalid(_))), "{id} at {frames}"),
            }
        }
        assert!(matches!(
            counter.audio(1000, 8000, Input),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            counter.audio(1000, 16000, Output),
            Err(Error::Unsupported(_))
        ));
    }
}

#[test]
fn gemini_embedding_audio_uses_the_accepted_clip_duration() {
    let counter = model("gemini-embedding-2");
    for (frames, rate, want) in [(0, 24000, 0), (88800, 24000, 93), (2880000, 16000, 4500)] {
        let count = counter.audio(frames, rate, Input).unwrap();
        assert_eq!((count.tokens, count.quality), (want, Quality::Estimate));
    }
    assert!(matches!(
        counter.audio(2880001, 16000, Input),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        counter.audio(88800, 24000, Output),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn muse_transcribe_counts_acoustic_chunks_in_the_contiguous_stream() {
    let c = model("muse-voice-transcribe-1.0");
    for (length, tokens, quality) in [
        (0, 0, Quality::Formula),
        (1, 1, Quality::Estimate),
        (1919, 1, Quality::Estimate),
        (1920, 1, Quality::Formula),
        (1921, 2, Quality::Estimate),
        (17280, 9, Quality::Formula),
        (240000, 125, Quality::Formula),
    ] {
        let count = c.audio(length, 24000, Input).unwrap();
        assert_eq!((count.tokens, count.quality), (tokens, quality));
    }
    assert!(matches!(
        c.audio(16000, 16000, Input),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        c.audio(24000, 24000, Output),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn higgs_tts_counts_generated_codec_frames_once_across_codebooks() {
    let report: serde_json::Value =
        serde_json::from_str(include_str!("../docs/evidence/higgs-audio-results.json")).unwrap();
    for id in ["bosonai/higgs-tts-3-4b", "bosonai/higgs-audio-v3-tts-4b"] {
        let c = model(id);
        for (frames, samples) in report["codec_frames_to_decoded_samples"]
            .as_object()
            .unwrap()
        {
            let got = c.audio(samples.as_u64().unwrap(), 24_000, Output).unwrap();
            assert_eq!(
                (got.tokens, got.quality),
                (frames.parse().unwrap(), Quality::Estimate)
            );
        }
        assert_eq!(c.audio(0, 24_000, Output).unwrap().tokens, 0);
        assert_eq!(c.audio(961, 24_000, Output).unwrap().tokens, 2);
        assert_eq!(c.audio(441_000, 44_100, Output).unwrap().tokens, 250);
        assert!(matches!(
            c.audio(960, 24_000, Input),
            Err(Error::Unsupported(_))
        ));
    }
}

#[test]
fn qwen_audio_asr_flash_matches_documented_waveforms() {
    let c = model("qwen-audio-3.1-asr-flash");
    for (samples, positions) in [
        (60_527, 48),
        (99_650, 78),
        (0, 0),
        (1, 1),
        (1280, 1),
        (1281, 2),
        (4_800_000, 3750),
    ] {
        let got = c.audio(samples, 16_000, Input).unwrap();
        assert_eq!((got.tokens, got.quality), (positions, Quality::Estimate));
    }
    assert!(matches!(
        c.audio(4_800_001, 16_000, Input),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        c.audio(0, 16_000, Output),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn breeze_counts_positions_across_all_sixteen_codebooks() {
    let counter = model("BreezeBlue/Breeze-TTS-2");
    for (direction, quality) in [(Input, Quality::Formula), (Output, Quality::Estimate)] {
        for (samples, expected) in [
            (0, 0),
            (1, 1),
            (1919, 1),
            (1920, 1),
            (1921, 2),
            (240000, 125),
        ] {
            let value = counter.audio(samples, 24000, direction).unwrap();
            assert_eq!((value.tokens, value.quality), (expected, quality));
        }
        assert!(matches!(
            counter.audio(44100, 44100, direction),
            Err(Error::Invalid(_))
        ));
    }
}

#[test]
fn ming_tts_counts_acoustic_prompt_and_decode_positions() {
    let replay: serde_json::Value =
        serde_json::from_str(include_str!("../docs/evidence/ming-audio-results.json")).unwrap();
    for (id, evidence) in replay["models"].as_object().unwrap() {
        let c = model(id);
        for (steps, frames) in evidence["decoded_positions_to_pcm"].as_object().unwrap() {
            let count = c.audio(frames.as_u64().unwrap(), 44_100, Output).unwrap();
            assert_eq!(
                (count.tokens, count.quality),
                (steps.parse().unwrap(), Quality::Estimate)
            );
        }
        assert!(matches!(
            c.audio(24_000, 24_000, Output),
            Err(Error::Invalid(_))
        ));
        if let Some(inputs) = evidence["input_pcm_to_positions"].as_object() {
            for (frames, steps) in inputs {
                let count = c.audio(frames.parse().unwrap(), 44_100, Input).unwrap();
                assert_eq!(
                    (count.tokens, count.quality),
                    (steps.as_u64().unwrap(), Quality::Formula)
                );
            }
            assert!(matches!(c.audio(0, 44_100, Input), Err(Error::Invalid(_))));
        } else {
            assert!(matches!(
                c.audio(44_100, 44_100, Input),
                Err(Error::Unsupported(_))
            ));
        }
    }
}

#[test]
fn canary_context_positions_and_step_gen_temporal_frames() {
    let canary = model("nvidia/canary-qwen-2.5b");
    for (samples, expected) in [(320, 1), (1280, 1), (1439, 1), (1440, 2), (160000, 125)] {
        let count = canary.audio(samples, 16000, Input).unwrap();
        assert_eq!((count.tokens, count.quality), (expected, Quality::Formula));
    }
    for (samples, rate) in [(0, 16000), (319, 16000), (16000, 8000)] {
        assert!(matches!(
            canary.audio(samples, rate, Input),
            Err(Error::Invalid(_))
        ));
    }
    assert!(matches!(
        canary.audio(16000, 16000, Output),
        Err(Error::Unsupported(_))
    ));
    let step = model("stepaudio-3-gen-preview");
    for direction in [Input, Output] {
        for (samples, rate, expected) in [
            (0, 44100, 0),
            (1, 44100, 1),
            (3528, 44100, 1),
            (3529, 44100, 2),
            (480000, 48000, 125),
        ] {
            let count = step.audio(samples, rate, direction).unwrap();
            assert_eq!((count.tokens, count.quality), (expected, Quality::Estimate));
        }
    }
}
