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
    let report: serde_json::Value =
        serde_json::from_str(include_str!("../docs/speech-processor-results.json")).unwrap();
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
    let c = model("fishaudio/drama-3");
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
    let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.set_len(file.metadata().unwrap().len() - 1).unwrap();
    drop(file);
    assert!(matches!(c.wav_file(&path, Input), Err(Error::Invalid(_))));
    std::fs::write(&path, b"invalid header").unwrap();
    assert!(matches!(c.wav_file(&path, Input), Err(Error::Invalid(_))));
    std::fs::remove_file(path).unwrap();
}
