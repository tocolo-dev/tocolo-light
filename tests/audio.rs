#![cfg(feature = "wav")]
use tocolo::{
    AudioDirection::{Input, Output},
    Counter, Error, Options, Quality,
};

fn model(id: &str) -> Counter {
    Counter::new(id, Options::default()).unwrap()
}

#[test]
fn gemini_transcribe_uses_audio_duration_and_independent_token_limits() {
    use tocolo::CountUnit;
    for (id, seconds, max_in, max_out) in [
        ("gemini-transcribe-1", 28_800, 1_048_576, 262_144),
        ("gemini-transcribe-live-1", 600, 32_768, 8_192),
    ] {
        let c = model(id);
        for rate in [8_000, 16_000] {
            let end = seconds * u64::from(rate);
            let ten = c.audio(10 * u64::from(rate), rate, Input).unwrap();
            assert_eq!(
                (ten.tokens, ten.unit, ten.quality),
                (250, CountUnit::AudioTokens, Quality::Estimate)
            );
            assert_eq!(c.audio(1, rate, Input).unwrap().tokens, 1);
            assert_eq!(c.audio(end, rate, Input).unwrap().tokens, 25 * seconds);
            assert!(matches!(
                c.audio(end + 1, rate, Input),
                Err(Error::Invalid(_))
            ));
            assert!(matches!(
                c.audio(1, rate, Output),
                Err(Error::Unsupported(_))
            ));
        }
        // Google documents separate token caps, with no combined window.
        let limits = c.check_context(max_in, max_out).unwrap();
        assert_eq!((limits.input_overflow, limits.output_overflow), (0, 0));
        assert_eq!(limits.fits, None);
        assert_eq!(c.check_context(max_in + 1, 0).unwrap().fits, Some(false));
        assert_eq!(c.check_context(1, max_out + 1).unwrap().fits, Some(false));
    }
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
    for id in [
        "gemini-3.5-transcribe",
        "gemini-3.5-transcribe-preview",
        "gemini-3.5-transcribe-live",
        "gemini-3.5-transcribe-live-preview",
    ] {
        let transcribe = model(id);
        assert_eq!(transcribe.model().id, id);
        let count = transcribe.audio(16001, 16000, Input).unwrap();
        assert_eq!((count.tokens, count.quality), (26, Quality::Estimate));
        assert!(matches!(
            transcribe.audio(100, 16000, Output),
            Err(Error::Unsupported(_))
        ));
    }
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

fn wav_count(c: &Counter, bytes: &[u8]) -> Result<tocolo::Count, Error> {
    let count = c.wav_bytes(bytes, Input);
    #[cfg(feature = "fs")]
    {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), bytes).unwrap();
        let disk = c.wav_file(file.path(), Input);
        assert_eq!(
            disk.as_ref().map_err(ToString::to_string),
            count.as_ref().map_err(ToString::to_string)
        );
    }
    count
}

#[test]
fn wav_counts_channel_frames_and_rejects_truncation() {
    let mut bytes = Vec::new();
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: 16000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::new(std::io::Cursor::new(&mut bytes), spec).unwrap();
    for _ in 0..3200 {
        writer.write_sample(0_i16).unwrap();
    }
    writer.finalize().unwrap();
    let c = model("gpt-realtime-2");
    assert_eq!(wav_count(&c, &bytes).unwrap().tokens, 1);
    for id in [
        "Qwen/Qwen3-ASR-1.7B-hf",
        "salesforce-sovereign-intelligence/SOV-Transcribe-1",
        "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B",
    ] {
        assert!(matches!(
            wav_count(&model(id), &bytes),
            Err(Error::Invalid(_))
        ));
    }
    bytes.pop();
    assert!(matches!(wav_count(&c, &bytes), Err(Error::Invalid(_))));
    assert!(matches!(
        wav_count(&c, b"invalid header"),
        Err(Error::Invalid(_))
    ));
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
    let mut bytes = b"RIFF\xff\xff\xff\xffWAVEfmt \x10\0\0\0\x01\0\x01\0\xc0\x5d\0\0\x80\xbb\0\0\x02\0\x10\0data\xff\xff\xff\xff".to_vec();
    bytes.resize(bytes.len() + 88_800 * 2, 0);
    let model = model("gemini-2.5-flash");
    assert_eq!(wav_count(&model, &bytes).unwrap().tokens, 119);
    bytes.pop();
    assert!(matches!(wav_count(&model, &bytes), Err(Error::Invalid(_))));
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
    let one_hour = 3_600 * 16_000;
    assert_eq!(
        counter.audio(one_hour, 16_000, Input).unwrap().tokens,
        45_000
    );
    assert!(matches!(
        counter.audio(one_hour + 1, 16_000, Input),
        Err(Error::Invalid(_))
    ));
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

#[test]
fn canary_and_nemotron_asr_distinguish_symmetric_and_causal_padding() {
    use tocolo::CountUnit;
    // Whole-clip attention masks and encoder lengths in Transformers 5.23.0.
    for (id, counts) in [
        ("nvidia/canary-1b-v2", [1, 1, 1, 2, 2, 2, 13, 375]),
        (
            "nvidia/nemotron-speech-streaming-en-0.6b",
            [2, 2, 2, 2, 2, 3, 14, 376],
        ),
        (
            "nvidia/nemotron-3.5-asr-streaming-0.6b",
            [2, 2, 2, 2, 2, 3, 14, 376],
        ),
    ] {
        let c = model(id);
        for (frames, expected) in [320, 1280, 1439, 1440, 1599, 1600, 16_000, 480_000]
            .into_iter()
            .zip(counts)
        {
            let count = c.audio(frames, 16_000, Input).unwrap();
            assert_eq!(
                (count.tokens, count.unit, count.quality),
                (expected, CountUnit::EncoderPositions, Quality::Formula),
                "{id}, {frames} samples"
            );
        }
        assert!(matches!(
            c.audio(16_000, 8000, Input),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            c.audio(16_000, 16_000, Output),
            Err(Error::Unsupported(_))
        ));
    }
    // Canary normalizes each feature with a sample variance.
    assert!(matches!(
        model("nvidia/canary-1b-v2").audio(319, 16_000, Input),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn vibevoice_and_audio_flamingo_count_the_complete_acoustic_span() {
    use tocolo::CountUnit;
    let c = model("microsoft/VibeVoice-ASR-HF");
    for (samples, expected) in [
        (1, 3),
        (3200, 3),
        (3201, 4),
        (24_000, 10),
        (86_400_000, 27_002),
    ] {
        let count = c.audio(samples, 24_000, Input).unwrap();
        assert_eq!(
            (count.tokens, count.unit, count.quality),
            (expected, CountUnit::Placeholders, Quality::Formula)
        );
    }
    for n in [0, 86_400_001] {
        assert!(matches!(c.audio(n, 24_000, Input), Err(Error::Invalid(_))));
    }
    let estimate = c.audio_resampled(16_000, 16_000, Input, true).unwrap();
    assert_eq!((estimate.tokens, estimate.quality), (10, Quality::Estimate));

    for (id, markers, max_seconds) in [
        ("nvidia/audio-flamingo-3-hf", 0, 600),
        ("nvidia/audio-flamingo-next-hf", 2, 1800),
    ] {
        let c = model(id);
        for (samples, positions) in [
            (320, 0),
            (321, 1),
            (16_000, 25),
            (480_001, 750),
            (480_321, 751),
            (max_seconds * 16_000, max_seconds * 25),
            (u64::MAX, max_seconds * 25),
        ] {
            let count = c.audio(samples, 16_000, Input).unwrap();
            assert_eq!(
                (count.tokens, count.unit, count.quality),
                (
                    positions + markers,
                    CountUnit::Placeholders,
                    Quality::Formula
                ),
                "{id}, {samples} samples"
            );
        }
    }
}

#[test]
fn wave2_audio_container_hardening() {
    let realtime = model("gpt-realtime-2.1");

    // 1. BUG-27: WAV with odd-length JUNK metadata chunk succeeds cleanly.
    let mut odd_wav = Vec::new();
    odd_wav.extend_from_slice(b"RIFF");
    odd_wav.extend_from_slice(&0u32.to_le_bytes());
    odd_wav.extend_from_slice(b"WAVE");
    odd_wav.extend_from_slice(b"JUNK");
    odd_wav.extend_from_slice(&5u32.to_le_bytes()); // odd length 5 + 1 pad byte
    odd_wav.extend_from_slice(&[0u8; 6]);
    odd_wav.extend_from_slice(b"fmt ");
    odd_wav.extend_from_slice(&16u32.to_le_bytes());
    odd_wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    odd_wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    odd_wav.extend_from_slice(&24_000u32.to_le_bytes()); // 24 kHz
    odd_wav.extend_from_slice(&48_000u32.to_le_bytes()); // byte rate
    odd_wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    odd_wav.extend_from_slice(&16u16.to_le_bytes()); // 16-bit
    odd_wav.extend_from_slice(b"data");
    odd_wav.extend_from_slice(&(24_000u32 * 2).to_le_bytes());
    odd_wav.resize(odd_wav.len() + 24_000 * 2, 0);
    let riff_len = (odd_wav.len() - 8) as u32;
    odd_wav[4..8].copy_from_slice(&riff_len.to_le_bytes());
    assert_eq!(realtime.wav_bytes(&odd_wav, Input).unwrap().tokens, 10);

    // 2. BUG-27: Crafted 64-byte WAV smuggling a fake `data` header inside a `fact` chunk cannot bypass truncation.
    let mut smuggled = Vec::new();
    smuggled.extend_from_slice(b"RIFF\x38\x00\x00\x00WAVE");
    smuggled.extend_from_slice(
        b"fmt \x10\x00\x00\x00\x01\x00\x01\x00\xc0\x5d\x00\x00\x80\xbb\x00\x00\x02\x00\x10\x00",
    );
    smuggled.extend_from_slice(b"fact\x0c\x00\x00\x00\x00\x00\x00\x00data\x00\x00\x00\x40"); // smuggled 1 GiB data inside fact
    smuggled.extend_from_slice(b"data\x00\x00\x00\x00"); // real 0-byte data
    assert_eq!(realtime.wav_bytes(&smuggled, Input).unwrap().tokens, 0);

    // 3. BUG-28 & BUG-36: MP3 CRC-16 Xing offset, VBRI header, and JPEG APP2 non-MP3 rejection.
    // JPEG starting with FF D8 FF E2 (APP2 ICC profile) must NOT be misidentified as MP3.
    let jpeg_app2 = [
        0xff, 0xd8, 0xff, 0xe2, 0x02, 0x1c, 0x49, 0x43, 0x43, 0x5f, 0x50, 0x52, 0x4f, 0x46,
    ];
    assert!(matches!(
        realtime.audio_bytes(&jpeg_app2, Input, false),
        Err(Error::Unsupported(_))
    ));

    // MPEG1 Layer III mono 128kbps 48kHz WITH CRC-16 (h1 bit 0 = 0 => 0xFA) + Xing header at +4+2+17 = +23.
    let mut mp3_crc = vec![0u8; 384];
    mp3_crc[0] = 0xff;
    mp3_crc[1] = 0xfa; // MPEG1, Layer III, protection_bit=0 (has 2-byte CRC-16)
    mp3_crc[2] = 0x94; // 128 kbps, 48 kHz
    mp3_crc[3] = 0xc0; // mono
    let xing_off = 4 + 2 + 17;
    mp3_crc[xing_off..xing_off + 4].copy_from_slice(b"Xing");
    mp3_crc[xing_off + 4..xing_off + 8].copy_from_slice(&1u32.to_be_bytes());
    mp3_crc[xing_off + 8..xing_off + 12].copy_from_slice(&100u32.to_be_bytes()); // 100 * 1152 / 48000 = 2.4s => 24 tokens
    assert_eq!(
        realtime.audio_bytes(&mp3_crc, Input, false).unwrap().tokens,
        24
    );

    // Fraunhofer VBRI header at fixed offset +36.
    let mut mp3_vbri = vec![0u8; 384];
    mp3_vbri[0..4].copy_from_slice(&[0xff, 0xfb, 0x94, 0xc0]); // MPEG1 L3 no-CRC 128kbps 48kHz mono
    mp3_vbri[36..40].copy_from_slice(b"VBRI");
    mp3_vbri[50..54].copy_from_slice(&100u32.to_be_bytes()); // 100 frames => 2.4s => 24 tokens
    assert_eq!(
        realtime
            .audio_bytes(&mp3_vbri, Input, false)
            .unwrap()
            .tokens,
        24
    );

    // 4. BUG-36: Streamed FLAC (total_samples == 0 with trailing audio bytes) is rejected cleanly.
    let mut streamed_flac = Vec::new();
    streamed_flac.extend_from_slice(b"fLaC");
    streamed_flac.extend_from_slice(&[0x80, 0x00, 0x00, 34]);
    let mut finfo = [0u8; 34];
    let sr: u32 = 16_000;
    finfo[10] = (sr >> 12) as u8;
    finfo[11] = (sr >> 4) as u8;
    finfo[12] = ((sr & 0x0f) << 4) as u8;
    finfo[13] = 0xf0; // total_samples = 0
    streamed_flac.extend_from_slice(&finfo);
    streamed_flac.extend_from_slice(&[0xff, 0xf8, 0x00, 0x00]); // trailing FLAC audio frame
    assert!(matches!(
        realtime.audio_bytes(&streamed_flac, Input, false),
        Err(Error::Invalid(_))
    ));

    // 5. BUG-36: OGG/Opus rejects channels == 0 and ignores fake `OggS\0` inside page payload.
    let mut ogg_zero_ch = vec![0u8; 47];
    ogg_zero_ch[0..4].copy_from_slice(b"OggS");
    ogg_zero_ch[26] = 1;
    ogg_zero_ch[27] = 19;
    ogg_zero_ch[28..36].copy_from_slice(b"OpusHead");
    ogg_zero_ch[37] = 0; // invalid 0 channels
    assert!(matches!(
        realtime.audio_bytes(&ogg_zero_ch, Input, false),
        Err(Error::Invalid(_))
    ));

    // OGG/Opus with a 2nd page (OpusTags) whose payload embeds a spoofed `OggS\0` with giant granule.
    let mut ogg_spoof = Vec::new();
    let mut p0 = vec![0u8; 47];
    p0[0..4].copy_from_slice(b"OggS");
    p0[6..14].copy_from_slice(&48_000u64.to_le_bytes()); // real granule = 1.0s => 10 tokens
    p0[14..18].copy_from_slice(&[1, 2, 3, 4]); // serial
    p0[26] = 1;
    p0[27] = 19;
    p0[28..36].copy_from_slice(b"OpusHead");
    p0[37] = 1;
    ogg_spoof.extend_from_slice(&p0);
    let mut fake_inside = vec![0u8; 32];
    fake_inside[0..5].copy_from_slice(b"OggS\0");
    fake_inside[6..14].copy_from_slice(&(48_000u64 * 1000).to_le_bytes());
    let mut p1 = vec![0u8; 28 + fake_inside.len()];
    p1[0..4].copy_from_slice(b"OggS");
    p1[6..14].copy_from_slice(&48_000u64.to_le_bytes());
    p1[14..18].copy_from_slice(&[1, 2, 3, 4]);
    p1[26] = 1;
    p1[27] = fake_inside.len() as u8;
    p1[28..].copy_from_slice(&fake_inside);
    ogg_spoof.extend_from_slice(&p1);
    assert_eq!(
        realtime
            .audio_bytes(&ogg_spoof, Input, false)
            .unwrap()
            .tokens,
        10
    );
}

fn ogg_page(flags: u8, serial: u32, granule: i64, body: &[u8]) -> Vec<u8> {
    let mut page = vec![0u8; 27];
    page[..4].copy_from_slice(b"OggS");
    page[5] = flags;
    page[6..14].copy_from_slice(&granule.to_le_bytes());
    page[14..18].copy_from_slice(&serial.to_le_bytes());
    page[26] = u8::try_from(body.len().div_ceil(255)).unwrap();
    page.extend(body.chunks(255).map(|s| s.len() as u8));
    page.extend_from_slice(body);
    page
}

fn opus_count(bytes: &[u8]) -> Result<tocolo::Count, Error> {
    let c = model("gemini-3.8-flash");
    let count = c.audio_bytes(bytes, Input, false);
    #[cfg(feature = "fs")]
    {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), bytes).unwrap();
        let disk = c.audio_file(file.path(), Input, false);
        assert_eq!(
            disk.as_ref().map_err(ToString::to_string),
            count.as_ref().map_err(ToString::to_string)
        );
    }
    count
}

#[test]
fn opus_uses_each_chains_pre_skip_and_highest_granule() {
    let mut head = *b"OpusHead\x01\x01\x38\x01\x80\xbb\0\0\0\0\0";
    let mut clip = ogg_page(0, 1, 0, &head);
    // All 255 lacing entries are needed. The fake page in the payload is inert.
    let mut payload = ogg_page(4, 1, i64::MAX, &[]);
    payload.resize(255 * 255, 0);
    clip.extend(ogg_page(0, 1, 48_312, &payload));
    clip.extend(ogg_page(0, 1, -1, &[]));
    clip.extend(ogg_page(2, 99, -2, &[0; 19]));
    clip.extend(ogg_page(4, 1, 24_000, &[]));
    head[10..12].copy_from_slice(&100u16.to_le_bytes());
    clip.extend(ogg_page(2, 2, 0, &head));
    clip.extend(ogg_page(4, 2, 48_100, b"audio"));
    assert_eq!(opus_count(&clip).unwrap().tokens, 50);

    // An empty chain contributes zero even when pre-skip exceeds its granule.
    clip.extend(ogg_page(2, 3, 0, &head));
    assert_eq!(opus_count(&clip).unwrap().tokens, 50);
    clip.extend(ogg_page(4, 3, -2, &[]));
    assert!(
        matches!(opus_count(&clip), Err(Error::Invalid(s)) if s == "invalid negative OGG granule position")
    );
}

#[test]
fn opus_preserves_container_and_page_errors() {
    let head = b"OpusHead\x01\x01\0\0\x80\xbb\0\0\0\0\0";
    let mut clip = ogg_page(2, 7, 0, head);
    assert!(
        matches!(opus_count(&clip[..46]), Err(Error::Invalid(s)) if s == "truncated or invalid OGG container")
    );
    assert!(matches!(
        opus_count(&ogg_page(2, 7, 0, &[0; 19])),
        Err(Error::Unsupported(_))
    ));
    let another = ogg_page(4, 7, 0, &[0; 256]);
    for (end, message) in [
        (26, "truncated or corrupt OGG page header"),
        (28, "truncated OGG segment table"),
        (another.len() - 1, "truncated OGG page payload"),
    ] {
        let partial = [&clip[..], &another[..end]].concat();
        assert!(matches!(opus_count(&partial), Err(Error::Invalid(s)) if s == message));
    }
    let overflowing = ogg_page(2, 7, i64::MAX, head).repeat(3);
    assert!(
        matches!(opus_count(&overflowing), Err(Error::Invalid(s)) if s == "OGG/Opus sample count overflows u64")
    );

    // These two public entry points historically describe a bad first page differently.
    clip[4] = 1;
    let c = model("gemini-3.8-flash");
    assert!(
        matches!(c.audio_bytes(&clip, Input, false), Err(Error::Invalid(s)) if s == "truncated or invalid OGG container")
    );
    #[cfg(feature = "fs")]
    {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), clip).unwrap();
        assert!(
            matches!(c.audio_file(file.path(), Input, false), Err(Error::Invalid(s)) if s == "truncated or corrupt OGG page header")
        );
    }
}

// Synthetic MPEG frames with independently computed stream and header CRC-16/ARC.
// The two Info variants reproduce the timelines of the observed Lavc recordings.
fn lavc_mp3(header: [u8; 4]) -> Vec<u8> {
    let (frame_len, count, xing, encoder, padding, checksums) = match header {
        [0xff, 0xe3, 0x48, 0xc0] => (288, 65, 13, b"Lavc61.3.", 960, 0xd59f_bd7bu32),
        [0xff, 0xfb, 0x50, 0x00] => (208, 124, 36, b"Lavc57.10", 1344, 0x3a87_2308),
        [0xff, 0xfa, 0x94, 0xc0] => (384, 100, 23, b"Lavc57.10", 1344, 0x59bd_c7b1),
        _ => unreachable!(),
    };
    let mut frame = vec![0u8; frame_len];
    frame[..4].copy_from_slice(&header);
    let mut bytes = frame.repeat(count + 1);
    let size = (bytes.len() as u32).to_be_bytes();
    let marker = if header[1] == 0xfa { b"Xing" } else { b"Info" };
    bytes[xing..xing + 4].copy_from_slice(marker);
    bytes[xing + 7] = 15;
    bytes[xing + 8..xing + 12].copy_from_slice(&(count as u32).to_be_bytes());
    bytes[xing + 12..xing + 16].copy_from_slice(&size);
    let tag = &mut bytes[xing + 120..xing + 156];
    tag[..9].copy_from_slice(encoder);
    tag[21..24].copy_from_slice(&((576u32 << 12) | padding).to_be_bytes()[1..]);
    tag[28..32].copy_from_slice(&size);
    tag[32..36].copy_from_slice(&checksums.to_be_bytes());
    bytes
}

#[test]
fn gemini_resolution_uses_lavc_delay_and_padding_only_for_input() {
    for (header, adjusted, coded, legacy) in [
        ([0xff, 0xe3, 0x48, 0xc0], 113, 117, 150),
        ([0xff, 0xfb, 0x50, 0x00], 80, 81, 104),
        ([0xff, 0xfa, 0x94, 0xc0], 59, 60, 77),
    ] {
        let mut clip = b"ID3\x03\0\0\0\0\0\x04TEST".to_vec();
        clip.extend(lavc_mp3(header));
        clip.extend_from_slice(b"TAG");
        clip.extend_from_slice(&[0; 125]);
        #[cfg(feature = "fs")]
        let file = tempfile::NamedTempFile::new().unwrap();
        #[cfg(feature = "fs")]
        std::fs::write(file.path(), &clip).unwrap();
        for (id, direction, expected) in [
            ("gemini-3-flash-preview", Input, adjusted),
            ("gemini-3.8-flash", Input, adjusted),
            ("gemini-4-argon", Input, adjusted),
            ("gemini-2.5-flash", Input, legacy),
            ("gemini-3.1-flash-live-preview", Input, coded),
            ("gemini-3.1-flash-live-preview", Output, coded),
        ] {
            let c = model(id);
            let count = c.audio_bytes(&clip, direction, false).unwrap();
            assert_eq!(
                (count.tokens, count.quality),
                (expected, Quality::Estimate),
                "{id} {direction}"
            );
            #[cfg(feature = "fs")]
            assert_eq!(c.audio_file(file.path(), direction, false).unwrap(), count);
        }
    }
}

#[test]
fn gemini_resolution_ignores_incomplete_or_stale_lavc_tags() {
    let c = model("gemini-3.8-flash");
    let clip = lavc_mp3([0xff, 0xe3, 0x48, 0xc0]);
    let check = |bytes: &[u8], expected, case| {
        let count = c.audio_bytes(bytes, Input, false).unwrap();
        assert_eq!(count.tokens, expected, "{case}");
        #[cfg(feature = "fs")]
        {
            let file = tempfile::NamedTempFile::new().unwrap();
            std::fs::write(file.path(), bytes).unwrap();
            assert_eq!(
                c.audio_file(file.path(), Input, false).unwrap(),
                count,
                "{case}"
            );
        }
    };
    // This mono MPEG-2.5 frame has its Info marker at 13 and encoder tag at 133.
    // Recompute the header CRC so each rejection tests the specified field.
    let reseal = |bytes: &mut [u8]| {
        bytes[167..169].fill(0);
        let mut crc = 0u16;
        for &byte in &bytes[..190] {
            for bit in 0..8 {
                let feedback = (crc ^ u16::from(byte >> bit)) & 1;
                crc = (crc >> 1) ^ (feedback * 0xa001);
            }
        }
        bytes[167..169].copy_from_slice(&crc.to_be_bytes());
    };
    let mut valid = clip.clone();
    reseal(&mut valid);
    assert_eq!(valid, clip);
    for (case, offset, value) in [
        ("short metadata frame", 2, &[0x28][..]),
        ("missing fields", 20, &[1]),
        ("unknown flag", 20, &[31]),
        ("stale Xing length", 28, &[0x41]),
        ("stale encoder length", 164, &[0x41]),
        ("other encoder", 133, b"LAME3.100"),
        ("invalid version", 137, b"x"),
        ("reserved delay", 154, &[0xff, 0xf3, 0xc0]),
        ("reserved padding", 154, &[0x24, 0x0f, 0xff]),
        ("no adjustment", 154, &[0, 0, 0]),
        ("invalid first audio frame", 288, &[0]),
        ("different sample rate", 290, &[0x44]),
    ] {
        let mut bytes = clip.clone();
        bytes[offset..offset + value.len()].copy_from_slice(value);
        reseal(&mut bytes);
        check(&bytes, 117, case);
    }
    let mut stale = clip.clone();
    stale[167] ^= 1;
    check(&stale, 117, "bad header checksum");
    for end in [25, 156, 168, 189, 288, 575, clip.len() - 1] {
        check(&clip[..end], 117, "truncated input");
    }
    // Two frames contain 1,152 samples. Neither a larger trim nor a trim of
    // exactly 1,152 may turn them into an empty clip.
    let mut short = clip[..3 * 288].to_vec();
    short[24] = 2;
    short[25..29].copy_from_slice(&864u32.to_be_bytes());
    short[161..165].copy_from_slice(&864u32.to_be_bytes());
    short[165..167].copy_from_slice(&0xa7c2u16.to_be_bytes());
    for padding in [960u16, 576] {
        short[155..157].copy_from_slice(&padding.to_be_bytes());
        reseal(&mut short);
        check(&short, 4, "impossible trim");
    }
}

#[cfg(feature = "fs")]
#[test]
fn headerless_vbr_uses_the_same_bounded_frame_samples_from_disk_and_bytes() {
    // MPEG-1 Layer III at 48 kHz. Both bitrates encode 1,152 samples per
    // frame, despite occupying 96 and 960 bytes respectively.
    let frame = |rate: u8, len: usize| {
        let mut bytes = vec![0xff, 0xfb, rate, 0xc0];
        bytes.resize(len, 0);
        bytes
    };
    let intro = frame(0x14, 96).repeat(64);
    let body = frame(0xe4, 960);
    let c = model("gpt-realtime-2.1");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mixed.mp3");
    for body_frames in [64, 640] {
        let mut clip = b"ID3\x03\x00\x00\x00\x00\x00\x04TEST".to_vec();
        clip.extend_from_slice(&intro);
        clip.extend_from_slice(&body.repeat(body_frames));
        clip.extend_from_slice(b"TAG");
        clip.extend_from_slice(&[0; 125]);
        std::fs::write(&path, &clip).unwrap();

        let expected = c
            .audio((64 + body_frames as u64) * 1152, 48_000, Input)
            .unwrap();
        let bytes = c.audio_bytes(&clip, Input, false).unwrap();
        assert_eq!(bytes, c.audio_file(&path, Input, false).unwrap());
        assert_eq!(bytes.tokens, expected.tokens);
        assert_eq!(bytes.unit, expected.unit);
        assert_eq!(bytes.quality, Quality::Estimate);
    }
    // A quiet passage hidden between louder sections in a short VBR
    // recording. Sampling can miss it or overrepresent it.
    let mut uneven = body.repeat(153);
    uneven.extend_from_slice(&intro.repeat(3));
    uneven.extend_from_slice(&body.repeat(321));
    std::fs::write(&path, &uneven).unwrap();
    let expected = c.audio((153 + 192 + 321) * 1152, 48_000, Input).unwrap();
    let probe = c.audio_bytes(&uneven, Input, false).unwrap();
    assert_eq!(probe.tokens, expected.tokens);
    assert_eq!(probe, c.audio_file(&path, Input, false).unwrap());

    // Both orders matter. A low-bitrate intro or outro can occupy only a
    // small fraction of the bytes while carrying half the audio duration.
    for (first, second) in [(&intro[..96], &body[..]), (&body[..], &intro[..96])] {
        let mut clip = first.repeat(1024);
        clip.extend_from_slice(&second.repeat(1024));
        std::fs::write(&path, &clip).unwrap();
        let expected = c.audio(2048 * 1152, 48_000, Input).unwrap();
        let bytes = c.audio_bytes(&clip, Input, false).unwrap();
        assert_eq!(bytes, c.audio_file(&path, Input, false).unwrap());
        assert_eq!(bytes.quality, Quality::Estimate);
        assert!(
            bytes.tokens.abs_diff(expected.tokens) * 100 <= expected.tokens * 3,
            "{bytes:?} versus {expected:?}"
        );
    }
}

// Header-only fixtures for 320 sample frames at 8 kHz. The counters do not
// inspect PCM samples or decompress packets.
fn aiff_clip() -> Vec<u8> {
    let mut b = b"FORM\0\0\0\0AIFFCOMM\0\0\0\x12".to_vec();
    b.extend_from_slice(&2u16.to_be_bytes());
    b.extend_from_slice(&320u32.to_be_bytes());
    b.extend_from_slice(&16u16.to_be_bytes());
    b.extend_from_slice(&[0x40, 0x0b, 0xfa, 0, 0, 0, 0, 0, 0, 0]);
    b.extend_from_slice(b"ANNO\0\0\0\x01x\0SSND");
    b.extend_from_slice(&1290u32.to_be_bytes());
    b.extend_from_slice(&2u32.to_be_bytes()); // offset
    b.extend_from_slice(&0u32.to_be_bytes()); // unblocked
    b.resize(b.len() + 1282, 0);
    let size = (b.len() - 8) as u32;
    b[4..8].copy_from_slice(&size.to_be_bytes());
    b
}

fn vorbis_clip() -> Vec<u8> {
    let mut id = [0; 30];
    id[..7].copy_from_slice(b"\x01vorbis");
    id[11] = 1;
    id[12..16].copy_from_slice(&8000u32.to_le_bytes());
    id[28..].copy_from_slice(&[0xa9, 1]);
    let mut b = ogg_page(2, 7, 0, &id);
    let mut comment = [0; 16];
    comment[..7].copy_from_slice(b"\x03vorbis");
    comment[15] = 1;
    let mut setup = [0; 255];
    setup[..7].copy_from_slice(b"\x05vorbis");
    for (i, mut page) in [
        ogg_page(0, 7, 0, &comment),
        ogg_page(0, 7, -1, &setup),
        ogg_page(1, 7, 0, &[1]),
        ogg_page(0, 7, 0, &[0]),
        ogg_page(4, 7, 320, &[0]),
    ]
    .into_iter()
    .enumerate()
    {
        page[18..22].copy_from_slice(&(i as u32 + 1).to_le_bytes());
        b.extend(page);
    }
    b
}

#[test]
fn gemini_inline_audio_respects_declared_codec_and_endpoint() {
    use base64::Engine as _;
    use base64::engine::general_purpose::URL_SAFE_NO_PAD;
    use serde_json::json;
    use tocolo::GeminiRequest;

    let c = model("gemini-3.8-flash");
    let part = |mime: &str, bytes: &[u8]| json!({"inlineData":{"mimeType":mime, "data":URL_SAFE_NO_PAD.encode(bytes)}});
    let request = |mime: &str, bytes: &[u8]| {
        serde_json::from_value::<GeminiRequest>(
            json!({"contents":[{"role":"user","parts":[part(mime, bytes)]}]}),
        )
        .unwrap()
    };
    let aiff = aiff_clip();
    let vorbis = vorbis_clip();
    let mut opus = ogg_page(2, 1, 0, b"OpusHead\x01\x01\0\0\x80\xbb\0\0\0\0\0");
    opus.extend(ogg_page(4, 1, 1920, b"audio"));
    let expected = c.audio(320, 8000, Input).unwrap().tokens;
    for (mime, bytes) in [
        ("audio/aiff", &aiff),
        ("Audio/X-AIFF", &aiff),
        ("audio/ogg", &vorbis),
        ("audio/ogg", &opus),
        ("audio/opus", &opus),
    ] {
        let req = request(mime, bytes);
        let result = c.gemini_request_detailed(&req).unwrap();
        assert_eq!(result.breakdown.audio, expected);
        assert_eq!(result.total, expected);
    }
    for (mime, bytes) in [
        ("audio/aiff", &opus),
        ("audio/ogg", &aiff),
        ("audio/opus", &vorbis),
    ] {
        assert!(matches!(
            request(mime, bytes).to_canonical(),
            Err(Error::Invalid(_))
        ));
    }
    let embedding: GeminiRequest =
        serde_json::from_value(json!({"content":{"parts":[part("audio/aiff", &aiff)]}})).unwrap();
    assert!(matches!(
        embedding.to_canonical(),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn gemini_generation_accepts_aiff_and_vorbis_only_on_supported_inputs() {
    for b in [aiff_clip(), vorbis_clip()] {
        #[cfg(feature = "fs")]
        let file = tempfile::NamedTempFile::new().unwrap();
        #[cfg(feature = "fs")]
        std::fs::write(file.path(), &b).unwrap();
        for id in ["gemini-2.5-flash", "gemini-3.8-flash", "gemini-4-argon"] {
            let c = model(id);
            let expected = c.audio(320, 8000, Input).unwrap();
            assert_eq!(c.audio_bytes(&b, Input, false).unwrap(), expected);
            #[cfg(feature = "fs")]
            assert_eq!(c.audio_file(file.path(), Input, false).unwrap(), expected);
        }
        for id in [
            "gpt-realtime-2.1",
            "gemini-3.1-flash-live-preview",
            "gemini-embedding-2",
        ] {
            let c = model(id);
            assert!(matches!(
                c.audio_bytes(&b, Input, false),
                Err(Error::Unsupported(_))
            ));
            #[cfg(feature = "fs")]
            assert!(matches!(
                c.audio_file(file.path(), Input, false),
                Err(Error::Unsupported(_))
            ));
        }
    }
}

#[test]
fn gemini_rejects_inconsistent_aiff_and_vorbis_clocks() {
    let c = model("gemini-3.8-flash");
    let reject = |b: &[u8]| {
        let err = c.audio_bytes(b, Input, false).unwrap_err();
        assert!(matches!(err, Error::Invalid(_) | Error::Unsupported(_)));
        #[cfg(feature = "fs")]
        {
            let file = tempfile::NamedTempFile::new().unwrap();
            std::fs::write(file.path(), b).unwrap();
            assert_eq!(
                c.audio_file(file.path(), Input, false)
                    .unwrap_err()
                    .to_string(),
                err.to_string()
            );
        }
    };
    let aiff = aiff_clip();
    reject(&aiff[..aiff.len() - 1]);
    // AIFC, empty channels, wrong frame count, negative or fractional sample
    // rate, a bad sound offset and a nonzero block size.
    for (i, v) in [
        (11, b'C'),
        (21, 0),
        (25, 0),
        (28, 0xc0),
        (37, 1),
        (59, 3),
        (63, 1),
    ] {
        let mut bad = aiff.clone();
        bad[i] = v;
        reject(&bad);
    }
    let ogg = vorbis_clip();
    reject(&ogg[..58]);
    reject(&ogg[..ogg.len() - 1]);
    let end = ogg.len() - 29;
    for (offset, data) in [
        (5, &[0][..]),   // missing BOS
        (35, &[1]),      // unknown codec version
        (39, &[0]),      // channels
        (40, &[0; 4]),   // rate
        (56, &[0x9a]),   // reversed block sizes
        (57, &[0]),      // framing
        (86, &[1]),      // comment signature
        (390, &[0]),     // missing continuation
        (end - 1, &[1]), // invalid first audio packet marker
        (end + 5, &[0]), // missing EOS
        (end + 6, &i64::MAX.to_le_bytes()),
        (end + 14, &[8]),  // foreign stream
        (end + 18, &[10]), // sequence gap
    ] {
        let mut bad = ogg.clone();
        bad[offset..offset + data.len()].copy_from_slice(data);
        reject(&bad);
    }
    reject(&ogg.repeat(2));
}
