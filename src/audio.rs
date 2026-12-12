use crate::{Count, CountUnit, Counter, Error, Quality};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
#[cfg(any(feature = "wav", feature = "fs"))]
use std::io::{Read, Seek, SeekFrom};
#[cfg(feature = "fs")]
use std::path::Path;

/// Direction of an audio clip relative to the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AudioDirection {
    /// Audio submitted as input to the model.
    Input,
    /// Audio generated as output by the model.
    Output,
}

impl std::fmt::Display for AudioDirection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Input => "input",
            Self::Output => "output",
        })
    }
}

/// Model-specific audio token or codec-frame accounting method.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioMethod {
    /// 10 tokens per second.
    Rate10,
    /// 20 tokens per second.
    Rate20,
    /// 25 tokens per second.
    Rate25,
    /// Gemini Embedding 2 (25 tokens/s, up to 180 s).
    GeminiEmbedding,
    /// 32 tokens per second (Gemini Developer API audio input).
    Rate32,
    /// Qwen 7 tokens per second.
    Qwen7,
    /// Qwen 12.5 tokens per second.
    Qwen12_5,
    /// Qwen3-ASR 16 kHz encoder positions.
    Qwen3Asr,
    /// Qwen Audio 3.1 ASR Flash 12.5 positions/s (up to 5 min).
    QwenAsrFlash,
    /// Fish Audio DAC 44.1 kHz semantic codec frames.
    FishDac,
    /// Breeze TTS 2 24 kHz 16-codebook frames.
    BreezeCodec,
    /// Ming 3.0 TTS 44.1 kHz acoustic latent positions.
    MingLatents,
    /// Voxtral Small Transcribe 3 (12.5 positions/s).
    VoxtralTranscribe,
    /// Voxtral Small 2507 16 kHz chunked encoder positions.
    VoxtralChunked,
    /// Voxtral TTS 24 kHz reference clip positions.
    VoxtralTtsReference,
    /// Voxtral TTS semantic output frame rate.
    VoxtralTtsOutput,
    /// NVIDIA Canary-Qwen SALM 16 kHz encoder positions.
    CanarySalm,
    /// StepAudio 3 Gen temporal frame rate.
    StepGenFrames,
    /// NVIDIA Nemotron Transcribe 16 kHz positions for one clip up to one hour.
    NemotronTranscribe,
    /// NVIDIA Nano Omni centered 16 kHz Parakeet placeholders.
    NemotronOmni,
    /// Kanana-2-O mono 16 kHz audio placeholders including both delimiters.
    KananaOmni,
    /// Phi-4 Multimodal 16 kHz audio placeholder positions.
    Phi4Multimodal,
    /// VibeVoice ASR 24 kHz audio span including both markers.
    VibeVoiceAsr,
    /// Audio Flamingo 3 16 kHz audio placeholders.
    AudioFlamingo3,
    /// Audio Flamingo Next 16 kHz audio span including both markers.
    AudioFlamingoNext,
    /// Canary-1B-v2 16 kHz noncausal encoder positions.
    CanaryV2,
    /// Nemotron streaming ASR whole-clip 16 kHz causal encoder positions.
    NemotronAsrStreaming,
    /// Salesforce SOV-Transcribe-1 16 kHz positions.
    SovTranscribe,
    /// Whisper / Distil-Whisper padded 30 s encoder window (1,500 positions).
    WhisperWindow,
    /// Cohere Transcribe 16 kHz encoder positions.
    CohereTranscribe,
    /// Gemma 4 E2B/E4B Conformer 16 kHz audio placeholder positions.
    Gemma4Conformer,
    /// Gemma 4 12B unified 16 kHz audio placeholder positions.
    Gemma4Unified,
    /// Meta Muse Spark Open 24 kHz embedded audio positions.
    MuseSparkOpen,
    /// Meta Muse Voice Transcribe 24 kHz 80 ms acoustic chunks.
    MuseVoiceTranscribe,
    /// Xiaomi MiMo V2.6 24 kHz SGLang audio patch positions.
    MimoAudioPatches,
    /// NVIDIA Parakeet TDT v2 NeMo 16 kHz frontend positions.
    ParakeetNemoV2,
    /// NVIDIA Parakeet TDT v3 Transformers 16 kHz frontend positions.
    ParakeetTransformersV3,
    /// Gradium Phonon 31M output latent frames.
    PhononLatents,
    /// Boson Higgs TTS 3 output codec frames (25/s).
    HiggsCodecFrames,
    /// Qwen TTS Next audio duration pairs.
    QwenTtsNext,
}

impl AudioMethod {
    /// Native sample rate (Hz) required by [`Counter::audio`], or `None` if
    /// the local rule uses the supplied rate. This describes counting only.
    /// See [`Counter::audio_resampled`] for other rates.
    #[must_use]
    pub const fn required_sample_rate(self) -> Option<u32> {
        match self {
            Self::Qwen3Asr
            | Self::ParakeetNemoV2
            | Self::NemotronOmni
            | Self::KananaOmni
            | Self::Phi4Multimodal
            | Self::AudioFlamingo3
            | Self::AudioFlamingoNext
            | Self::CanaryV2
            | Self::NemotronAsrStreaming
            | Self::ParakeetTransformersV3
            | Self::CanarySalm
            | Self::NemotronTranscribe
            | Self::CohereTranscribe
            | Self::Gemma4Conformer
            | Self::Gemma4Unified
            | Self::WhisperWindow
            | Self::SovTranscribe
            | Self::VoxtralChunked => Some(16_000),
            Self::MimoAudioPatches
            | Self::MuseSparkOpen
            | Self::VibeVoiceAsr
            | Self::MuseVoiceTranscribe
            | Self::BreezeCodec
            | Self::VoxtralTtsReference => Some(24_000),
            Self::MingLatents | Self::FishDac => Some(44_100),
            _ => None,
        }
    }

    /// Return the machine-readable measurement [`CountUnit`] reported by this audio method.
    #[must_use]
    pub const fn unit(self) -> CountUnit {
        match self {
            Self::Rate10
            | Self::Rate20
            | Self::Rate25
            | Self::Rate32
            | Self::GeminiEmbedding
            | Self::Qwen7
            | Self::Qwen12_5
            | Self::MuseVoiceTranscribe => CountUnit::AudioTokens,
            Self::FishDac | Self::BreezeCodec | Self::HiggsCodecFrames | Self::VoxtralTtsOutput => {
                CountUnit::CodecFrames
            }
            Self::NemotronTranscribe
            | Self::NemotronOmni
            | Self::KananaOmni
            | Self::Phi4Multimodal
            | Self::VibeVoiceAsr
            | Self::AudioFlamingo3
            | Self::AudioFlamingoNext
            | Self::Gemma4Conformer
            | Self::Gemma4Unified => CountUnit::Placeholders,
            Self::Qwen3Asr
            | Self::QwenAsrFlash
            | Self::MingLatents
            | Self::VoxtralTranscribe
            | Self::VoxtralChunked
            | Self::VoxtralTtsReference
            | Self::CanarySalm
            | Self::CanaryV2
            | Self::NemotronAsrStreaming
            | Self::StepGenFrames
            | Self::SovTranscribe
            | Self::WhisperWindow
            | Self::CohereTranscribe
            | Self::MuseSparkOpen
            | Self::MimoAudioPatches
            | Self::ParakeetNemoV2
            | Self::ParakeetTransformersV3
            | Self::PhononLatents
            | Self::QwenTtsNext => CountUnit::EncoderPositions,
        }
    }
}

/// Supported input and output [`AudioMethod`] rules for a model.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AudioRules {
    /// Input audio accounting method, if supported.
    pub input: Option<AudioMethod>,
    /// Output audio accounting method, if supported.
    pub output: Option<AudioMethod>,
}

impl Counter {
    /// Count one contiguous clip in PCM sample frames (one frame per time step,
    /// independent of channel count). Direction refers to the model.
    pub fn audio(
        &self,
        frames: u64,
        sample_rate: u32,
        direction: AudioDirection,
    ) -> Result<Count, Error> {
        if sample_rate == 0 {
            return Err(Error::Invalid("audio sample rate must be positive".into()));
        }
        let method = self.audio_method(direction)?;
        let (tokens, quality, name) = match method {
            AudioMethod::QwenAsrFlash => {
                if frames > u64::from(sample_rate) * 300 {
                    return Err(Error::Invalid(
                        "Qwen Audio 3.1 ASR Flash accepts clips up to five minutes".into(),
                    ));
                }
                duration_count(
                    frames,
                    sample_rate,
                    25,
                    2,
                    "qwen_audio_3_1_asr_flash_input_positions",
                )?
            }
            AudioMethod::Qwen3Asr => {
                if sample_rate != 16_000 {
                    return Err(Error::Invalid(
                        "Qwen3-ASR expects a clip at 16000 Hz".into(),
                    ));
                }
                // The single-clip processor pads to half a second, then handles
                // each complete second and the final partial chunk separately.
                let mel = frames.max(8_000) / 160;
                (
                    (mel / 100) * 13 + (mel % 100).div_ceil(8),
                    Quality::Formula,
                    "qwen3_asr_audio_positions",
                )
            }
            AudioMethod::MimoAudioPatches => {
                if sample_rate != 24_000 || frames <= 480 {
                    return Err(Error::Invalid(
                        "MiMo expects more than 480 sample frames at 24000 Hz after resampling"
                            .into(),
                    ));
                }
                // Centered mel windows add the last hop. The encoder and patch
                // grouping round up successively by 2, 2 and 4.
                (
                    1 + frames / 3_840,
                    if self.model().id.starts_with("XiaomiMiMo/") {
                        Quality::Formula
                    } else {
                        Quality::Estimate
                    },
                    "mimo_audio_patch_positions",
                )
            }
            AudioMethod::MuseSparkOpen | AudioMethod::MuseVoiceTranscribe => {
                if sample_rate != 24_000 {
                    return Err(Error::Invalid(format!(
                        "{} expects a mono clip at 24000 Hz",
                        self.model.id
                    )));
                }
                let positions = frames.div_ceil(1_920);
                if matches!(method, AudioMethod::MuseVoiceTranscribe) {
                    // Meta publishes the complete 80 ms chunk size. Its treatment
                    // of a partial chunk at stream close has no public reference.
                    let quality = if frames.is_multiple_of(1_920) {
                        Quality::Formula
                    } else {
                        Quality::Estimate
                    };
                    (positions, quality, "muse_voice_transcribe_acoustic_tokens")
                } else {
                    (
                        positions,
                        Quality::Formula,
                        "muse_spark_open_audio_positions",
                    )
                }
            }
            AudioMethod::MingLatents => {
                if sample_rate != 44_100
                    || (matches!(direction, AudioDirection::Input) && frames == 0)
                {
                    return Err(Error::Invalid(
                        "Ming TTS expects 44100 Hz PCM and a nonempty acoustic prompt".into(),
                    ));
                }
                // Four 882-sample encoder hops form one continuous latent.
                // The synthesis runtime can trim silence after decoding.
                let quality = match direction {
                    AudioDirection::Input => Quality::Formula,
                    AudioDirection::Output => Quality::Estimate,
                };
                (
                    frames.div_ceil(3_528),
                    quality,
                    "ming_3_tts_latent_positions",
                )
            }
            AudioMethod::BreezeCodec => {
                if sample_rate != 24_000 {
                    return Err(Error::Invalid(
                        "Breeze TTS 2 expects PCM resampled to 24000 Hz".into(),
                    ));
                }
                let quality = match direction {
                    AudioDirection::Input => Quality::Formula,
                    AudioDirection::Output => Quality::Estimate,
                };
                (frames.div_ceil(1_920), quality, "breeze_tts_2_codec_frames")
            }
            AudioMethod::FishDac => {
                if sample_rate != 44_100 {
                    return Err(Error::Invalid("Fish DAC expects a clip at 44100 Hz".into()));
                }
                // One semantic token per codec frame. A rendered output clip
                // can be trimmed after synthesis, which loses framing information.
                let quality = match direction {
                    AudioDirection::Input => Quality::Formula,
                    AudioDirection::Output => Quality::Estimate,
                };
                (frames.div_ceil(2048), quality, "fish_dac_semantic_frames")
            }
            AudioMethod::Rate10 if self.model.id == "gpt-6.3-astra" => duration_count(
                frames,
                sample_rate,
                10,
                1,
                "astra_audio_context_10tps_billable_x2",
            )?,
            AudioMethod::Rate10 => {
                duration_count(frames, sample_rate, 10, 1, "audio_10_tokens_per_second")?
            }
            AudioMethod::Rate20 => {
                duration_count(frames, sample_rate, 20, 1, "audio_20_tokens_per_second")?
            }
            AudioMethod::GeminiEmbedding => {
                if frames > u64::from(sample_rate) * 180 {
                    return Err(Error::Invalid(
                        "Gemini Embedding 2 accepts up to 180 seconds of audio".into(),
                    ));
                }
                duration_count(
                    frames,
                    sample_rate,
                    25,
                    1,
                    "gemini_embedding_audio_25_tokens_per_second",
                )?
            }
            AudioMethod::Rate25 => {
                // A clip is one recording or one continuous streaming session.
                // The optional diarization setting has a shorter, caller-side limit.
                let seconds = match self.model.id.as_str() {
                    "gemini-transcribe-1" => Some(8 * 3600),
                    "gemini-transcribe-live-1" => Some(600),
                    _ => None,
                };
                if let Some(limit) = seconds
                    && frames > u64::from(sample_rate) * limit
                {
                    return Err(Error::Invalid(format!(
                        "{} accepts up to {limit} seconds per input",
                        self.model.id
                    )));
                }
                duration_count(frames, sample_rate, 25, 1, "audio_25_tokens_per_second")?
            }
            AudioMethod::Rate32 => duration_count(
                frames,
                sample_rate,
                32,
                1,
                "gemini_developer_audio_32_tokens_per_second",
            )?,
            AudioMethod::NemotronOmni => {
                if sample_rate != 16_000 || frames == 0 {
                    return Err(Error::Invalid(
                        "Nano Omni expects nonempty 16000 Hz audio".into(),
                    ));
                }
                // Centered STFT, then three symmetric stride-two convolutions.
                (
                    (1 + frames / 160).div_ceil(8),
                    Quality::Estimate,
                    "nemotron_omni_audio_placeholders",
                )
            }
            AudioMethod::VibeVoiceAsr => {
                if sample_rate != 24_000 || !(1..=86_400_000).contains(&frames) {
                    return Err(Error::Invalid(
                        "VibeVoice ASR expects nonempty mono 24000 Hz audio up to one hour".into(),
                    ));
                }
                // Count the acoustic span only. The template renders the
                // duration separately as text in the transcription instruction.
                (
                    frames.div_ceil(3200) + 2,
                    Quality::Formula,
                    "vibe_voice_asr_audio_with_markers",
                )
            }
            AudioMethod::AudioFlamingo3 | AudioMethod::AudioFlamingoNext => {
                if sample_rate != 16_000 || frames == 0 {
                    return Err(Error::Invalid(
                        "Audio Flamingo expects nonempty mono 16000 Hz audio".into(),
                    ));
                }
                let (seconds, markers, name) = if method == AudioMethod::AudioFlamingoNext {
                    (1800, 2, "audio_flamingo_next_audio_with_markers")
                } else {
                    (600, 0, "audio_flamingo3_audio_placeholders")
                };
                // The processor truncates to whole 30 s windows at its cap.
                // Sum the unmasked hops across windows, then apply stride-two
                // convolution (ceil) followed by average pooling (floor).
                let mel = frames.min(seconds * 16_000).div_ceil(160);
                (mel.div_ceil(2) / 2 + markers, Quality::Formula, name)
            }
            AudioMethod::NemotronAsrStreaming => {
                if sample_rate != 16_000 || frames == 0 {
                    return Err(Error::Invalid(
                        "Nemotron ASR expects nonempty mono 16000 Hz audio".into(),
                    ));
                }
                // One complete clip, without streaming cache overlap. Causal
                // padding adds one position after each stride-two convolution.
                let mut positions = frames / 160;
                for _ in 0..3 {
                    positions = positions / 2 + 1;
                }
                (
                    positions,
                    Quality::Formula,
                    "nemotron_asr_streaming_whole_clip_positions",
                )
            }
            AudioMethod::Phi4Multimodal => {
                if sample_rate != 16_000 || frames < 400 {
                    return Err(Error::Invalid(
                        "Phi-4 expects at least 25 ms of mono 16000 Hz audio".into(),
                    ));
                }
                // Only complete 25 ms windows count. The processor replaces
                // each tag with one placeholder per started group of eight hops.
                let windows = 1 + (frames - 400) / 160;
                (
                    windows.div_ceil(8),
                    Quality::Formula,
                    "phi4_multimodal_audio_placeholders",
                )
            }
            AudioMethod::KananaOmni => {
                if sample_rate != 16_000 || !(400..=28_800_000).contains(&frames) {
                    return Err(Error::Invalid(
                        "Kanana-2-O expects 25 ms to 1800 s of mono 16000 Hz audio".into(),
                    ));
                }
                // Each 6000-frame log-mel chunk fits exactly 750 placeholders.
                // Only the last chunk rounds up. Include the two audio delimiters.
                (
                    (frames / 160).div_ceil(8) + 2,
                    Quality::Estimate,
                    "kanana_omni_audio_with_markers",
                )
            }
            AudioMethod::ParakeetNemoV2 => {
                // The training checkpoint's NeMo frontend uses centered reflect padding.
                if sample_rate != 16_000 || frames <= 256 {
                    return Err(Error::Invalid(
                        "Parakeet v2 expects a mono 16000 Hz clip longer than 256 samples".into(),
                    ));
                }
                (
                    (frames / 160 + 1).div_ceil(8),
                    Quality::Formula,
                    "parakeet_v2_nemo_encoder_positions",
                )
            }
            AudioMethod::CanarySalm
            | AudioMethod::CanaryV2
            | AudioMethod::NemotronTranscribe
            | AudioMethod::ParakeetTransformersV3
            | AudioMethod::CohereTranscribe => {
                if sample_rate != 16_000 {
                    return Err(Error::Invalid(format!(
                        "{} expects a clip at 16000 Hz",
                        self.model.id
                    )));
                }
                // These frontends mask the incomplete final mel hop.
                let name = match method {
                    AudioMethod::CanarySalm | AudioMethod::CanaryV2 => {
                        if frames < 320 {
                            return Err(Error::Invalid("Canary expects at least two complete mel frames (320 samples) for per-feature normalization".into()));
                        }
                        if method == AudioMethod::CanaryV2 {
                            "canary_v2_encoder_positions"
                        } else {
                            "canary_salm_nemo_2_5_audio_positions"
                        }
                    }
                    AudioMethod::CohereTranscribe => {
                        if frames > 560_000 {
                            return Err(Error::Invalid(
                                "Cohere splits audio over 35 s at waveform-dependent boundaries. Count each processor chunk separately".into()
                            ));
                        }
                        "cohere_transcribe_encoder_positions"
                    }
                    AudioMethod::NemotronTranscribe => {
                        if frames > 3_600 * 16_000 {
                            return Err(Error::Invalid(
                                "Nemotron 3.5 Transcribe supports one clip up to one hour".into(),
                            ));
                        }
                        "nemotron_transcribe_audio_positions"
                    }
                    _ => "parakeet_v3_transformers_encoder_positions",
                };
                ((frames / 160).div_ceil(8), Quality::Formula, name)
            }
            AudioMethod::Gemma4Conformer => {
                if sample_rate != 16_000 {
                    return Err(Error::Invalid("Gemma 4 expects 16000 Hz audio".into()));
                }
                // The first valid mel frame ends at sample 160. Two stride-2
                // convolutions retain every fourth mel frame thereafter.
                let retained = frames.min(480_000);
                (
                    retained.saturating_sub(160).div_ceil(640),
                    Quality::Formula,
                    "gemma4_conformer_audio_positions",
                )
            }
            AudioMethod::Gemma4Unified => {
                if sample_rate != 16_000 || frames > 480_000 {
                    return Err(Error::Invalid(
                        "Gemma 4 12B expects one 16000 Hz window of up to 30 seconds".into(),
                    ));
                }
                (
                    frames.div_ceil(640),
                    Quality::Formula,
                    "gemma4_unified_audio_positions",
                )
            }
            AudioMethod::WhisperWindow => {
                if sample_rate != 16_000 || frames > 480_000 {
                    return Err(Error::Invalid(
                        "Whisper expects one mono 16000 Hz inference window of at most 30 seconds"
                            .into(),
                    ));
                }
                // The default processor pads each submitted window to 3000 mel frames.
                (1500, Quality::Formula, "whisper_padded_encoder_positions")
            }
            AudioMethod::SovTranscribe => {
                if sample_rate != 16_000 {
                    return Err(Error::Invalid(
                        "SOV-Transcribe-1 expects a clip at 16000 Hz".into(),
                    ));
                }
                // Even a submitted empty clip receives one padded window.
                (
                    frames.div_ceil(480_000).max(1) * 375,
                    Quality::Formula,
                    "sov_transcribe_audio_positions",
                )
            }
            AudioMethod::HiggsCodecFrames => duration_count(
                frames,
                sample_rate,
                25,
                1,
                "higgs_tts_3_output_codec_frames",
            )?,
            AudioMethod::StepGenFrames => duration_count(
                frames,
                sample_rate,
                25,
                2,
                "stepaudio_3_gen_temporal_positions",
            )?,
            AudioMethod::PhononLatents => {
                duration_count(frames, sample_rate, 25, 2, "phonon_output_latent_frames")?
            }
            AudioMethod::QwenTtsNext => duration_count(
                frames,
                sample_rate,
                200,
                1,
                "qwen_tts_next_original_audio_200_per_second",
            )?,
            AudioMethod::VoxtralTtsReference => {
                if sample_rate != 24_000 {
                    return Err(Error::Invalid(
                        "Voxtral TTS expects reference audio resampled to 24000 Hz".into(),
                    ));
                }
                // Mirror mistral-common's operation order, including binary64 rounding.
                let positions = ((frames as f64 / 24_000.) * 12.5).ceil() as u64;
                (
                    positions + 2,
                    Quality::Formula,
                    "voxtral_tts_reference_with_markers",
                )
            }
            AudioMethod::VoxtralTtsOutput => {
                duration_count(frames, sample_rate, 25, 2, "voxtral_tts_semantic_frames")?
            }
            AudioMethod::VoxtralChunked => {
                if sample_rate != 16_000 {
                    return Err(Error::Invalid(
                        "Voxtral 2507 expects a clip at 16000 Hz".into(),
                    ));
                }
                (
                    frames.div_ceil(480_000) * 375,
                    Quality::Formula,
                    "voxtral_2507_padded_positions",
                )
            }
            AudioMethod::VoxtralTranscribe => duration_count(
                frames,
                sample_rate,
                25,
                2,
                "voxtral_transcribe_audio_positions",
            )?,
            AudioMethod::Qwen7 | AudioMethod::Qwen12_5 => {
                // An absent clip contributes zero. For a submitted clip Qwen
                // applies a one-second minimum before conversion to tokens.
                let billable = if frames == 0 {
                    0
                } else {
                    frames.max(u64::from(sample_rate))
                };
                let (n, d, name) = match method {
                    AudioMethod::Qwen7 => (7, 1, "qwen_audio_7_tokens_per_second"),
                    _ => (25, 2, "qwen_audio_12_5_tokens_per_second"),
                };
                duration_count(billable, sample_rate, n, d, name)?
            }
        };
        Ok(Count {
            tokens,
            quality,
            unit: method.unit(),
            method: name.into(),
        })
    }

    /// Count PCM sample frames, optionally rescaling to the model's required sample rate
    /// when `allow_resample` is true.
    pub fn audio_resampled(
        &self,
        frames: u64,
        sample_rate: u32,
        direction: AudioDirection,
        allow_resample: bool,
    ) -> Result<Count, Error> {
        if sample_rate == 0 {
            return Err(Error::Invalid("audio sample rate must be positive".into()));
        }
        let method = self.audio_method(direction)?;
        if allow_resample
            && let Some(target_sr) = method.required_sample_rate()
            && target_sr != sample_rate
        {
            let resampled =
                (u128::from(frames) * u128::from(target_sr)).div_ceil(u128::from(sample_rate));
            let resampled = u64::try_from(resampled)
                .map_err(|_| Error::Invalid("resampled frame count exceeds u64".into()))?;
            let mut count = self.audio(resampled, target_sr, direction)?;
            count.quality = Quality::Estimate;
            count.method.push_str("+resampled");
            return Ok(count);
        }
        self.audio(frames, sample_rate, direction)
    }

    fn audio_method(&self, direction: AudioDirection) -> Result<AudioMethod, Error> {
        self.model
            .audio
            .as_ref()
            .and_then(|rules| match direction {
                AudioDirection::Input => rules.input,
                AudioDirection::Output => rules.output,
            })
            .ok_or_else(|| Error::Unsupported(format!("{direction} audio for {}", self.model.id)))
    }

    /// Inspect encoded audio bytes (WAV, FLAC, OGG/Opus, or MP3) from headers without
    /// decoding PCM samples.
    pub fn audio_bytes(
        &self,
        bytes: &[u8],
        direction: AudioDirection,
        allow_resample: bool,
    ) -> Result<Count, Error> {
        self.audio_bytes_with_duration(bytes, direction, allow_resample, false)
            .map(|(count, _, _)| count)
    }

    /// Keep the original duration for aggregate request limits. Per-clip token
    /// rounding loses this information, especially for short audio segments.
    pub(crate) fn audio_bytes_with_duration(
        &self,
        bytes: &[u8],
        direction: AudioDirection,
        allow_resample: bool,
        wav_only: bool,
    ) -> Result<(Count, u64, u32), Error> {
        self.audio_method(direction)?;
        let finish = |frames, rate, channels, estimate| {
            let count = self.finish_audio_probe(
                frames,
                rate,
                channels,
                direction,
                allow_resample,
                estimate,
            )?;
            Ok((count, frames, rate))
        };
        if wav_only || (bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE") {
            #[cfg(feature = "wav")]
            {
                let (channels, rate, frames) =
                    wav_layout(std::io::Cursor::new(bytes), bytes.len() as u64)?;
                return finish(frames, rate, channels, false);
            }
            #[cfg(not(feature = "wav"))]
            {
                return Err(Error::Unsupported(
                    "WAV header inspection requires the `wav` feature".into(),
                ));
            }
        }
        if let Some((frames, rate, channels)) = probe_flac(bytes)? {
            return finish(frames, rate, channels, false);
        }
        if let Some((frames, rate, channels)) = probe_ogg_opus(bytes)? {
            return finish(frames, rate, channels, false);
        }
        if let Some((frames, rate, channels)) = probe_mp3(bytes)? {
            return finish(frames, rate, channels, true);
        }
        Err(Error::Unsupported(
            "unrecognized audio container (supported: WAV, FLAC, OGG/Opus, MP3)".into(),
        ))
    }

    /// Probe a local WAV, FLAC, OGG/Opus, or MP3 file header and count audio tokens.
    ///
    /// Inspects WAV and FLAC headers directly via streaming file I/O (`O(1)` memory) without
    /// loading multi-hundred-megabyte audio payloads into RAM.
    #[cfg(feature = "fs")]
    pub fn audio_file(
        &self,
        path: impl AsRef<Path>,
        direction: AudioDirection,
        allow_resample: bool,
    ) -> Result<Count, Error> {
        self.audio_method(direction)?;
        let mut file = crate::file_input::input(path.as_ref())?;
        let size = file.metadata()?.len();
        let mut magic = [0u8; 12];
        let mut read_len = 0usize;
        while read_len < magic.len() {
            let n = file.read(&mut magic[read_len..])?;
            if n == 0 {
                break;
            }
            read_len += n;
        }
        file.seek(SeekFrom::Start(0))?;
        if read_len >= 12 && &magic[..4] == b"RIFF" && &magic[8..12] == b"WAVE" {
            #[cfg(feature = "wav")]
            {
                let (channels, sample_rate, duration) =
                    wav_layout(std::io::BufReader::new(file), size)?;
                return self.finish_audio_probe(
                    duration,
                    sample_rate,
                    channels,
                    direction,
                    allow_resample,
                    false,
                );
            }
            #[cfg(not(feature = "wav"))]
            {
                return Err(Error::Unsupported(
                    "WAV header inspection requires the `wav` feature".into(),
                ));
            }
        }
        if read_len >= 4 && &magic[..4] == b"fLaC" {
            let (frames, sample_rate, channels) =
                probe_flac_reader(std::io::BufReader::new(file), size)?;
            return self.finish_audio_probe(
                frames,
                sample_rate,
                channels,
                direction,
                allow_resample,
                false,
            );
        }
        if read_len >= 4 && &magic[..4] == b"OggS" {
            // Pass unbuffered `file` directly so seeking past page payloads does not discard
            // 8 KiB BufReader prefetch buffers on every page.
            let (frames, sample_rate, channels) = probe_ogg_opus_reader(file, size)?;
            return self.finish_audio_probe(
                frames,
                sample_rate,
                channels,
                direction,
                allow_resample,
                false,
            );
        }
        if let Some((frames, sample_rate, channels)) = probe_mp3_reader(file, size)? {
            return self.finish_audio_probe(
                frames,
                sample_rate,
                channels,
                direction,
                allow_resample,
                true,
            );
        }
        Err(Error::Unsupported(
            "unrecognized audio container (expected WAV, FLAC, OGG/Opus, or MP3)".into(),
        ))
    }

    fn finish_audio_probe(
        &self,
        frames: u64,
        sample_rate: u32,
        channels: u16,
        direction: AudioDirection,
        allow_resample: bool,
        force_estimate: bool,
    ) -> Result<Count, Error> {
        let mono_violation = self.check_mono_channel(channels, direction).is_err();
        if mono_violation && !allow_resample {
            self.check_mono_channel(channels, direction)?;
        }
        let mut count = self.audio_resampled(frames, sample_rate, direction, allow_resample)?;
        if force_estimate || mono_violation {
            count.quality = Quality::Estimate;
        }
        Ok(count)
    }

    fn check_mono_channel(&self, channels: u16, direction: AudioDirection) -> Result<(), Error> {
        if channels != 1
            && matches!(
                self.model.audio.as_ref().and_then(|a| match direction {
                    AudioDirection::Input => a.input,
                    AudioDirection::Output => a.output,
                }),
                Some(
                    AudioMethod::Qwen3Asr
                        | AudioMethod::FishDac
                        | AudioMethod::VoxtralTtsReference
                        | AudioMethod::VoxtralChunked
                        | AudioMethod::ParakeetNemoV2
                        | AudioMethod::NemotronOmni
                        | AudioMethod::KananaOmni
                        | AudioMethod::Phi4Multimodal
                        | AudioMethod::VibeVoiceAsr
                        | AudioMethod::AudioFlamingo3
                        | AudioMethod::AudioFlamingoNext
                        | AudioMethod::CanaryV2
                        | AudioMethod::NemotronAsrStreaming
                        | AudioMethod::ParakeetTransformersV3
                        | AudioMethod::CanarySalm
                        | AudioMethod::NemotronTranscribe
                        | AudioMethod::SovTranscribe
                        | AudioMethod::CohereTranscribe
                        | AudioMethod::Gemma4Conformer
                        | AudioMethod::Gemma4Unified
                        | AudioMethod::WhisperWindow
                        | AudioMethod::MuseVoiceTranscribe
                        | AudioMethod::MuseSparkOpen
                )
            )
        {
            return Err(Error::Invalid("this processor expects mono audio".into()));
        }
        Ok(())
    }

    /// Count a PCM or IEEE-float WAVE clip from its header.
    #[cfg(all(feature = "wav", feature = "fs"))]
    pub fn wav_file(
        &self,
        path: impl AsRef<Path>,
        direction: AudioDirection,
    ) -> Result<Count, Error> {
        self.audio_method(direction)?;
        let file = crate::file_input::input(path.as_ref())?;
        let size = file.metadata()?.len();
        self.wav_reader(std::io::BufReader::new(file), size, direction)
    }

    /// Count a PCM or IEEE-float WAVE clip directly from encoded bytes in memory.
    #[cfg(feature = "wav")]
    pub fn wav_bytes(&self, bytes: &[u8], direction: AudioDirection) -> Result<Count, Error> {
        self.audio_method(direction)?;
        self.wav_reader(std::io::Cursor::new(bytes), bytes.len() as u64, direction)
    }

    #[cfg(feature = "wav")]
    fn wav_reader(
        &self,
        reader: impl Read + Seek,
        size: u64,
        direction: AudioDirection,
    ) -> Result<Count, Error> {
        let (channels, sample_rate, duration) = wav_layout(reader, size)?;
        self.check_mono_channel(channels, direction)?;
        self.audio(duration, sample_rate, direction)
    }
}

#[cfg(any(feature = "wav", feature = "fs"))]
fn map_eof(err: std::io::Error, msg: impl Into<String>) -> Error {
    if err.kind() == std::io::ErrorKind::UnexpectedEof {
        Error::Invalid(msg.into())
    } else {
        Error::Io(err)
    }
}

/// Parse RIFF/WAVE `fmt ` and `data` chunks in a single pass with strict RIFF word-alignment
/// and truncation checks, supporting PCM, IEEE-float, `WAVE_FORMAT_EXTENSIBLE`, and streamed
/// `0xffffffff` sizes without second-parser differentials.
#[cfg(feature = "wav")]
fn wav_layout(mut reader: impl Read + Seek, size: u64) -> Result<(u16, u32, u64), Error> {
    const EXTENSIBLE_GUID_TAIL: [u8; 14] = [
        0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
    ];
    let mut riff = [0u8; 12];
    reader
        .read_exact(&mut riff)
        .map_err(|e| map_eof(e, "invalid WAV header: truncated RIFF/WAVE prefix"))?;
    if &riff[0..4] != b"RIFF" || &riff[8..12] != b"WAVE" {
        return Err(Error::Invalid(
            "invalid WAV: missing RIFF/WAVE header".into(),
        ));
    }
    let riff_size = u32::from_le_bytes(riff[4..8].try_into().unwrap());
    let mut fmt: Option<(u16, u32, u16)> = None;

    loop {
        let mut chunk = [0u8; 8];
        reader
            .read_exact(&mut chunk)
            .map_err(|e| map_eof(e, "incomplete WAV chunk"))?;
        let start = reader.stream_position()?;
        let declared = u32::from_le_bytes(chunk[4..].try_into().unwrap());
        let remaining = size.saturating_sub(start);

        if &chunk[..4] == b"fmt " {
            if declared < 16 || u64::from(declared) > remaining {
                return Err(Error::Invalid("invalid or truncated WAV fmt chunk".into()));
            }
            let mut head = [0u8; 16];
            reader
                .read_exact(&mut head)
                .map_err(|e| map_eof(e, "truncated WAV fmt chunk"))?;
            let format_tag = u16::from_le_bytes([head[0], head[1]]);
            let channels = u16::from_le_bytes([head[2], head[3]]);
            let sample_rate = u32::from_le_bytes(head[4..8].try_into().unwrap());
            let block_align = u16::from_le_bytes([head[12], head[13]]);
            let bits_per_sample = u16::from_le_bytes([head[14], head[15]]);
            if channels == 0 || sample_rate == 0 || block_align == 0 || bits_per_sample == 0 {
                return Err(Error::Invalid("invalid WAV format parameters".into()));
            }
            let mut read_so_far = 16u64;
            let effective_tag = if format_tag == 0xFFFE {
                if declared < 40 {
                    return Err(Error::Invalid(
                        "truncated WAVE_FORMAT_EXTENSIBLE fmt chunk".into(),
                    ));
                }
                let mut ext = [0u8; 24];
                reader
                    .read_exact(&mut ext)
                    .map_err(|e| map_eof(e, "truncated WAV extensible header"))?;
                read_so_far = 40;
                let cb_size = u16::from_le_bytes([ext[0], ext[1]]);
                if cb_size < 22 || ext[10..24] != EXTENSIBLE_GUID_TAIL {
                    return Err(Error::Invalid(
                        "unsupported WAVE_FORMAT_EXTENSIBLE GUID".into(),
                    ));
                }
                u16::from_le_bytes([ext[8], ext[9]])
            } else {
                format_tag
            };
            match effective_tag {
                1 => {
                    if bits_per_sample > 32 {
                        return Err(Error::Invalid("unsupported PCM bit depth".into()));
                    }
                    let expected_align = channels
                        .checked_mul(bits_per_sample.div_ceil(8))
                        .ok_or_else(|| {
                            Error::Invalid("WAV PCM block alignment exceeds u16".into())
                        })?;
                    if block_align != expected_align {
                        return Err(Error::Invalid(
                            "inconsistent WAV PCM block alignment".into(),
                        ));
                    }
                }
                3 => {
                    if !matches!(bits_per_sample, 32 | 64) {
                        return Err(Error::Invalid("unsupported WAV IEEE-float format".into()));
                    }
                    let expected_align =
                        channels.checked_mul(bits_per_sample / 8).ok_or_else(|| {
                            Error::Invalid("WAV IEEE-float block alignment exceeds u16".into())
                        })?;
                    if block_align != expected_align {
                        return Err(Error::Invalid("unsupported WAV IEEE-float format".into()));
                    }
                }
                _ => {
                    return Err(Error::Invalid(format!(
                        "unsupported WAV format tag {effective_tag}"
                    )));
                }
            }
            fmt = Some((channels, sample_rate, block_align));
            let leftover = u64::from(declared) - read_so_far;
            let pad = u64::from(declared % 2);
            let skip = leftover
                + if u64::from(declared) + pad <= remaining {
                    pad
                } else {
                    0
                };
            if skip > 0 {
                reader.seek(SeekFrom::Current(skip as i64))?;
            }
            continue;
        }

        if &chunk[..4] == b"data" {
            let (channels, sample_rate, block_align) = fmt.ok_or_else(|| {
                Error::Invalid("WAV data chunk encountered before fmt chunk".into())
            })?;
            let len = if declared == u32::MAX && riff_size == u32::MAX {
                remaining
            } else {
                let d = u64::from(declared);
                if d > remaining {
                    return Err(Error::Invalid("truncated WAV data".into()));
                }
                d
            };
            if len % u64::from(block_align) != 0 {
                return Err(Error::Invalid("incomplete WAV frame".into()));
            }
            return Ok((channels, sample_rate, len / u64::from(block_align)));
        }

        let declared_u64 = u64::from(declared);
        if declared_u64 > remaining {
            return Err(Error::Invalid("truncated WAV chunk".into()));
        }
        let pad = u64::from(declared % 2);
        let skip = declared_u64
            + if declared_u64 + pad <= remaining {
                pad
            } else {
                0
            };
        reader.seek(SeekFrom::Current(skip as i64))?;
    }
}

fn duration_count(
    frames: u64,
    sample_rate: u32,
    numerator: u128,
    denominator: u128,
    name: &'static str,
) -> Result<(u64, Quality, &'static str), Error> {
    let value = (u128::from(frames) * numerator).div_ceil(u128::from(sample_rate) * denominator);
    let count =
        u64::try_from(value).map_err(|_| Error::Invalid("audio count exceeds u64".into()))?;
    Ok((count, Quality::Estimate, name))
}

/// Pure-Rust FLAC STREAMINFO header probe: returns (total_samples, sample_rate, channels).
fn probe_flac(bytes: &[u8]) -> Result<Option<(u64, u32, u16)>, Error> {
    if bytes.len() < 4 || &bytes[..4] != b"fLaC" {
        return Ok(None);
    }
    if bytes.len() < 42 {
        return Err(Error::Invalid("truncated FLAC STREAMINFO".into()));
    }
    let block_type = bytes[4] & 0x7f;
    let block_len = ((bytes[5] as usize) << 16) | ((bytes[6] as usize) << 8) | (bytes[7] as usize);
    if block_type != 0 || block_len < 34 || bytes.len() < 8 + block_len {
        return Err(Error::Invalid("invalid FLAC STREAMINFO header".into()));
    }
    let info = &bytes[8..42];
    // Bytes 10..18 hold: sample_rate (20 bits), channels-1 (3 bits), bps-1 (5 bits), total_samples (36 bits).
    let sr =
        ((u32::from(info[10])) << 12) | ((u32::from(info[11])) << 4) | ((u32::from(info[12])) >> 4);
    let channels = u16::from((info[12] >> 1) & 0x07) + 1;
    let total_samples = ((u64::from(info[13] & 0x0f)) << 32)
        | ((u64::from(info[14])) << 24)
        | ((u64::from(info[15])) << 16)
        | ((u64::from(info[16])) << 8)
        | u64::from(info[17]);
    if sr == 0 {
        return Err(Error::Invalid("FLAC sample rate is zero".into()));
    }
    if total_samples == 0 {
        // In FLAC, total_samples == 0 denotes an unknown streamed length; reject if audio frames follow.
        let mut is_last = false;
        let mut pos = 4usize;
        while !is_last && pos + 4 <= bytes.len() {
            is_last = (bytes[pos] & 0x80) != 0;
            let len = ((bytes[pos + 1] as usize) << 16)
                | ((bytes[pos + 2] as usize) << 8)
                | (bytes[pos + 3] as usize);
            pos = pos.saturating_add(4).saturating_add(len);
            if pos > bytes.len() {
                return Err(Error::Invalid("truncated FLAC metadata block".into()));
            }
        }
        if !is_last || pos < bytes.len() {
            return Err(Error::Invalid(
                "FLAC STREAMINFO has unknown sample count (total_samples=0); supply duration or decode to WAV".into(),
            ));
        }
    }
    Ok(Some((total_samples, sr, channels)))
}

#[cfg(feature = "fs")]
fn probe_flac_reader(mut reader: impl Read + Seek, size: u64) -> Result<(u64, u32, u16), Error> {
    let mut head = [0u8; 42];
    reader
        .read_exact(&mut head)
        .map_err(|e| map_eof(e, "truncated FLAC STREAMINFO"))?;
    if &head[..4] != b"fLaC" {
        return Err(Error::Invalid("invalid FLAC magic".into()));
    }
    let block_type = head[4] & 0x7f;
    let block_len = ((head[5] as u64) << 16) | ((head[6] as u64) << 8) | (head[7] as u64);
    if block_type != 0 || block_len < 34 || 8 + block_len > size {
        return Err(Error::Invalid("invalid FLAC STREAMINFO header".into()));
    }
    let info = &head[8..42];
    let sr =
        ((u32::from(info[10])) << 12) | ((u32::from(info[11])) << 4) | ((u32::from(info[12])) >> 4);
    let channels = u16::from((info[12] >> 1) & 0x07) + 1;
    let total_samples = ((u64::from(info[13] & 0x0f)) << 32)
        | ((u64::from(info[14])) << 24)
        | ((u64::from(info[15])) << 16)
        | ((u64::from(info[16])) << 8)
        | u64::from(info[17]);
    if sr == 0 {
        return Err(Error::Invalid("FLAC sample rate is zero".into()));
    }
    if total_samples == 0 {
        let mut is_last = (head[4] & 0x80) != 0;
        let mut pos = 8u64.saturating_add(block_len);
        while !is_last && pos + 4 <= size {
            reader.seek(SeekFrom::Start(pos))?;
            let mut blk = [0u8; 4];
            reader
                .read_exact(&mut blk)
                .map_err(|e| map_eof(e, "truncated FLAC metadata block"))?;
            is_last = (blk[0] & 0x80) != 0;
            let len = ((blk[1] as u64) << 16) | ((blk[2] as u64) << 8) | (blk[3] as u64);
            pos = pos.saturating_add(4).saturating_add(len);
            if pos > size {
                return Err(Error::Invalid("truncated FLAC metadata block".into()));
            }
        }
        if !is_last || pos < size {
            return Err(Error::Invalid(
                "FLAC STREAMINFO has unknown sample count (total_samples=0); supply duration or decode to WAV".into(),
            ));
        }
    }
    Ok((total_samples, sr, channels))
}

/// Pure-Rust OGG/Opus header probe: parses OpusHead pre-skip/channels and walks Ogg pages for the final granule (48 kHz).
fn probe_ogg_opus(bytes: &[u8]) -> Result<Option<(u64, u32, u16)>, Error> {
    if bytes.len() < 4 || &bytes[..4] != b"OggS" {
        return Ok(None);
    }
    if bytes.len() < 47 || bytes[4] != 0 {
        return Err(Error::Invalid("truncated or invalid OGG container".into()));
    }
    let seg_count = bytes[26] as usize;
    let payload_start = 27 + seg_count;
    if bytes.len() < payload_start {
        return Err(Error::Invalid("truncated OGG segment table".into()));
    }
    let page0_body_len: usize = bytes[27..payload_start].iter().map(|&b| b as usize).sum();
    if bytes.len() < payload_start + page0_body_len {
        return Err(Error::Invalid("truncated OGG page payload".into()));
    }
    if page0_body_len < 19 || &bytes[payload_start..payload_start + 8] != b"OpusHead" {
        return Err(Error::Unsupported(
            "only Opus streams inside OGG containers are supported".into(),
        ));
    }
    if (bytes[payload_start + 8] & 0xF0) != 0 {
        return Err(Error::Invalid("unsupported OpusHead major version".into()));
    }
    let mut channels = u16::from(bytes[payload_start + 9]);
    if channels == 0 {
        return Err(Error::Invalid("OpusHead channel count is zero".into()));
    }
    let pre_skip = u16::from_le_bytes([bytes[payload_start + 10], bytes[payload_start + 11]]);
    let opus_serial = &bytes[14..18];

    // Walk framed Ogg pages sequentially so payload/tag bytes containing `OggS\0` cannot spoof
    // granule positions, supporting chained Opus streams and rejecting truncated/corrupt pages.
    let mut total_frames = 0u64;
    let mut cur_serial = opus_serial;
    let mut cur_pre_skip = u64::from(pre_skip);
    let mut cur_granule = 0u64;
    let mut pos = 0usize;
    while pos < bytes.len() {
        if pos + 27 > bytes.len() || &bytes[pos..pos + 4] != b"OggS" || bytes[pos + 4] != 0 {
            return Err(Error::Invalid(
                "truncated or corrupt OGG page header".into(),
            ));
        }
        let header_type = bytes[pos + 5];
        let segs = bytes[pos + 26] as usize;
        let Some(body_start) = (pos + 27).checked_add(segs) else {
            return Err(Error::Invalid("OGG segment table overflow".into()));
        };
        if body_start > bytes.len() {
            return Err(Error::Invalid("truncated OGG segment table".into()));
        }
        let body_len: usize = bytes[pos + 27..body_start]
            .iter()
            .map(|&b| b as usize)
            .sum();
        let Some(next_pos) = body_start.checked_add(body_len) else {
            return Err(Error::Invalid("OGG page body overflow".into()));
        };
        if next_pos > bytes.len() {
            return Err(Error::Invalid("truncated OGG page payload".into()));
        }
        let page_serial = &bytes[pos + 14..pos + 18];
        // Handle chained Opus streams starting with a new BOS OpusHead page.
        if pos > 0
            && (header_type & 0x02) != 0
            && body_len >= 19
            && &bytes[body_start..body_start + 8] == b"OpusHead"
        {
            if (bytes[body_start + 8] & 0xF0) != 0 {
                return Err(Error::Invalid("unsupported OpusHead major version".into()));
            }
            let ch = u16::from(bytes[body_start + 9]);
            if ch == 0 {
                return Err(Error::Invalid("OpusHead channel count is zero".into()));
            }
            if ch != 1 {
                channels = ch;
            }
            total_frames = total_frames
                .checked_add(cur_granule.saturating_sub(cur_pre_skip))
                .ok_or_else(|| Error::Invalid("OGG/Opus sample count overflows u64".into()))?;
            cur_serial = page_serial;
            cur_pre_skip = u64::from(u16::from_le_bytes([
                bytes[body_start + 10],
                bytes[body_start + 11],
            ]));
            cur_granule = 0;
        }
        if page_serial == cur_serial {
            let g_signed = i64::from_le_bytes(bytes[pos + 6..pos + 14].try_into().unwrap());
            if g_signed < -1 {
                return Err(Error::Invalid(
                    "invalid negative OGG granule position".into(),
                ));
            }
            if g_signed >= 0 {
                cur_granule = cur_granule.max(g_signed as u64);
            }
        }
        pos = next_pos;
    }
    let frames = total_frames
        .checked_add(cur_granule.saturating_sub(cur_pre_skip))
        .ok_or_else(|| Error::Invalid("OGG/Opus sample count overflows u64".into()))?;
    Ok(Some((frames, 48_000, channels)))
}

/// O(1)-RAM streaming OGG/Opus reader for `audio_file` that seeks over page payloads.
#[cfg(feature = "fs")]
fn probe_ogg_opus_reader(
    mut reader: impl Read + Seek,
    size: u64,
) -> Result<(u64, u32, u16), Error> {
    if size < 47 {
        return Err(Error::Invalid("truncated or invalid OGG container".into()));
    }
    let mut total_frames = 0u64;
    let mut channels = 0u16;
    let mut cur_serial = [0u8; 4];
    let mut cur_pre_skip = 0u64;
    let mut cur_granule = 0u64;
    let mut pos = 0u64;
    let mut seg_buf = [0u8; 255];

    while pos < size {
        if size - pos < 27 {
            return Err(Error::Invalid(
                "truncated or corrupt OGG page header".into(),
            ));
        }
        let mut hdr = [0u8; 27];
        reader
            .read_exact(&mut hdr)
            .map_err(|e| map_eof(e, "truncated or corrupt OGG page header"))?;
        if &hdr[..4] != b"OggS" || hdr[4] != 0 {
            return Err(Error::Invalid(
                "truncated or corrupt OGG page header".into(),
            ));
        }
        let header_type = hdr[5];
        let segs = hdr[26] as usize;
        let Some(body_start) = pos.checked_add(27 + segs as u64) else {
            return Err(Error::Invalid("OGG segment table overflow".into()));
        };
        if body_start > size {
            return Err(Error::Invalid("truncated OGG segment table".into()));
        }
        reader
            .read_exact(&mut seg_buf[..segs])
            .map_err(|e| map_eof(e, "truncated OGG segment table"))?;
        let body_len: u64 = seg_buf[..segs].iter().map(|&b| u64::from(b)).sum();
        let Some(next_pos) = body_start.checked_add(body_len) else {
            return Err(Error::Invalid("OGG page body overflow".into()));
        };
        if next_pos > size {
            return Err(Error::Invalid("truncated OGG page payload".into()));
        }
        let page_serial: [u8; 4] = hdr[14..18].try_into().unwrap();
        let is_bos = pos == 0 || (header_type & 0x02) != 0;
        let mut consumed = 0u64;
        if is_bos {
            if body_len >= 19 {
                let mut head = [0u8; 19];
                reader
                    .read_exact(&mut head)
                    .map_err(|e| map_eof(e, "truncated OGG page payload"))?;
                consumed = 19;
                if &head[..8] == b"OpusHead" {
                    if (head[8] & 0xF0) != 0 {
                        return Err(Error::Invalid("unsupported OpusHead major version".into()));
                    }
                    let ch = u16::from(head[9]);
                    if ch == 0 {
                        return Err(Error::Invalid("OpusHead channel count is zero".into()));
                    }
                    if pos == 0 {
                        channels = ch;
                    } else {
                        if ch != 1 {
                            channels = ch;
                        }
                        total_frames = total_frames
                            .checked_add(cur_granule.saturating_sub(cur_pre_skip))
                            .ok_or_else(|| {
                                Error::Invalid("OGG/Opus sample count overflows u64".into())
                            })?;
                    }
                    cur_serial = page_serial;
                    cur_pre_skip = u64::from(u16::from_le_bytes([head[10], head[11]]));
                    cur_granule = 0;
                } else if pos == 0 {
                    return Err(Error::Unsupported(
                        "only Opus streams inside OGG containers are supported".into(),
                    ));
                }
            } else if pos == 0 {
                return Err(Error::Unsupported(
                    "only Opus streams inside OGG containers are supported".into(),
                ));
            }
        }
        if page_serial == cur_serial {
            let g_signed = i64::from_le_bytes(hdr[6..14].try_into().unwrap());
            if g_signed < -1 {
                return Err(Error::Invalid(
                    "invalid negative OGG granule position".into(),
                ));
            }
            if g_signed >= 0 {
                cur_granule = cur_granule.max(g_signed as u64);
            }
        }
        let skip = body_len - consumed;
        if skip > 0 {
            reader.seek(SeekFrom::Current(skip as i64))?;
        }
        pos = next_pos;
    }
    let frames = total_frames
        .checked_add(cur_granule.saturating_sub(cur_pre_skip))
        .ok_or_else(|| Error::Invalid("OGG/Opus sample count overflows u64".into()))?;
    Ok((frames, 48_000, channels))
}

#[derive(Clone, Copy)]
struct Mp3FrameHeader {
    version: u8,
    sr_idx: usize,
    sample_rate: u32,
    kbps: u64,
    channels: u16,
    samples_per_frame: u64,
    has_crc: bool,
    frame_len: usize,
}

/// Returns `true` when `bytes` begins with a valid raw MP3 frame sync header
/// (verified against a second frame sync when at least two frames fit in `bytes`).
pub(crate) fn is_raw_mp3_bytes(bytes: &[u8]) -> bool {
    let Some(hdr) = parse_mp3_frame_header(bytes, 0) else {
        return false;
    };
    if bytes.len() < hdr.frame_len {
        return false;
    }
    if bytes.len() >= hdr.frame_len + 4 {
        parse_mp3_frame_header(bytes, hdr.frame_len)
            .is_some_and(|next| next.version == hdr.version && next.sr_idx == hdr.sr_idx)
    } else {
        true
    }
}

fn parse_mp3_frame_header(bytes: &[u8], pos: usize) -> Option<Mp3FrameHeader> {
    const SR_MPEG1: [u32; 3] = [44_100, 48_000, 32_000];
    const SR_MPEG2: [u32; 3] = [22_050, 24_000, 16_000];
    const SR_MPEG25: [u32; 3] = [11_025, 12_000, 8_000];
    const BR_MPEG1_L3: [u64; 15] = [
        0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
    ];
    const BR_MPEG2_L3: [u64; 15] = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160];

    if pos + 4 > bytes.len() || bytes[pos] != 0xff || (bytes[pos + 1] & 0xe0) != 0xe0 {
        return None;
    }
    let h1 = bytes[pos + 1];
    let h2 = bytes[pos + 2];
    let h3 = bytes[pos + 3];
    let version = (h1 >> 3) & 0x03; // 3 = MPEG1, 2 = MPEG2, 0 = MPEG2.5
    let layer = (h1 >> 1) & 0x03;
    let bitrate_idx = ((h2 >> 4) & 0x0f) as usize;
    let sr_idx = ((h2 >> 2) & 0x03) as usize;
    if version == 1 || layer != 1 || bitrate_idx == 0 || bitrate_idx == 15 || sr_idx == 3 {
        return None;
    }
    let sample_rate = match version {
        3 => SR_MPEG1[sr_idx],
        2 => SR_MPEG2[sr_idx],
        _ => SR_MPEG25[sr_idx],
    };
    let kbps = if version == 3 {
        BR_MPEG1_L3[bitrate_idx]
    } else {
        BR_MPEG2_L3[bitrate_idx]
    };
    let padding = usize::from((h2 >> 1) & 0x01);
    let coeff = if version == 3 { 144usize } else { 72usize };
    let frame_len = (coeff * (kbps as usize) * 1000) / (sample_rate as usize) + padding;
    if frame_len < 4 {
        return None;
    }
    let channel_mode = (h3 >> 6) & 0x03;
    let channels = if channel_mode == 3 { 1 } else { 2 };
    let samples_per_frame = if version == 3 { 1152 } else { 576 };
    let has_crc = (h1 & 0x01) == 0;
    Some(Mp3FrameHeader {
        version,
        sr_idx,
        sample_rate,
        kbps,
        channels,
        samples_per_frame,
        has_crc,
        frame_len,
    })
}

enum Mp3VbrHeader {
    None,
    /// Xing/Info metadata frame without a frame count field (`flags & 0x01 == 0`).
    MetaNoCount,
    /// Xing/Info/VBRI header carrying an explicit frame count.
    Frames(u32),
}

fn mp3_vbr_header(bytes: &[u8], pos: usize, hdr: Mp3FrameHeader) -> Mp3VbrHeader {
    let frame_end = pos.saturating_add(hdr.frame_len).min(bytes.len());
    // Check Xing / Info header (accounts for 2-byte CRC-16 when protection_bit == 0).
    let side_info = match (hdr.version == 3, hdr.channels == 1) {
        (true, true) => 17,
        (true, false) => 32,
        (false, true) => 9,
        (false, false) => 17,
    };
    let crc_len = if hdr.has_crc { 2 } else { 0 };
    let xing_pos = pos + 4 + crc_len + side_info;
    if xing_pos + 8 <= frame_end
        && (&bytes[xing_pos..xing_pos + 4] == b"Xing" || &bytes[xing_pos..xing_pos + 4] == b"Info")
    {
        let flags = u32::from_be_bytes(bytes[xing_pos + 4..xing_pos + 8].try_into().unwrap());
        if (flags & 0x01) != 0 && xing_pos + 12 <= frame_end {
            return Mp3VbrHeader::Frames(u32::from_be_bytes(
                bytes[xing_pos + 8..xing_pos + 12].try_into().unwrap(),
            ));
        }
        return Mp3VbrHeader::MetaNoCount;
    }
    // Check Fraunhofer VBRI header at fixed offset +36 from frame start.
    let vbri_pos = pos + 36;
    if vbri_pos + 18 <= frame_end && &bytes[vbri_pos..vbri_pos + 4] == b"VBRI" {
        return Mp3VbrHeader::Frames(u32::from_be_bytes(
            bytes[vbri_pos + 14..vbri_pos + 18].try_into().unwrap(),
        ));
    }
    Mp3VbrHeader::None
}

/// Walk unindexed clips up to 1 MiB after removing ID3 tags. For longer
/// clips use at most 128 KiB. Count a 32 KiB prefix and sample
/// equal byte strata across the rest, using the same offsets on disk and in memory.
fn probe_mp3_window<'a>(
    total_audio_bytes: u64,
    mut read: impl FnMut(u64, usize) -> Result<Cow<'a, [u8]>, Error>,
) -> Result<Option<(u64, u32, u16)>, Error> {
    if total_audio_bytes < 4 {
        return Ok(None);
    }
    const BUDGET: u64 = 128 * 1024;
    const STRATA: u64 = 32;
    // Enough for the next two headers even at the largest frame size.
    const REGION: u64 = 3 * 1024;
    let window_is_full_audio = total_audio_bytes <= BUDGET;
    let prefix_len = if window_is_full_audio {
        total_audio_bytes
    } else {
        BUDGET - STRATA * REGION
    };
    let prefix = read(0, prefix_len as usize)?;
    let window = prefix.as_ref();
    // Search for a validated MPEG Layer III frame sync word (11 set bits: 0xFF 0xE0..0xFF).
    let limit = 4096usize.min(window.len() - 4);
    let mut found = None;
    let mut i = 0usize;
    while i <= limit {
        if let Some(hdr) = parse_mp3_frame_header(window, i) {
            let has_vbr = !matches!(mp3_vbr_header(window, i, hdr), Mp3VbrHeader::None);
            let next_pos = i.saturating_add(hdr.frame_len);
            let next_valid = parse_mp3_frame_header(window, next_pos)
                .is_some_and(|n| n.version == hdr.version && n.sr_idx == hdr.sr_idx);
            let is_single_frame = i == 0
                && window_is_full_audio
                && next_pos <= window.len()
                && window.len().saturating_sub(next_pos) <= 128;
            if has_vbr || next_valid || is_single_frame {
                found = Some((i, hdr));
                break;
            }
        }
        i += 1;
    }
    let Some((pos, hdr)) = found else {
        return Ok(None);
    };
    let mut audio_start = pos;
    match mp3_vbr_header(window, pos, hdr) {
        Mp3VbrHeader::Frames(0) => {
            let next_pos = pos.saturating_add(hdr.frame_len);
            if parse_mp3_frame_header(window, next_pos).is_none() {
                return Ok(Some((0, hdr.sample_rate, hdr.channels)));
            }
            audio_start = next_pos;
        }
        Mp3VbrHeader::Frames(num_frames) => {
            return Ok(Some((
                u64::from(num_frames) * hdr.samples_per_frame,
                hdr.sample_rate,
                hdr.channels,
            )));
        }
        Mp3VbrHeader::MetaNoCount => {
            // Skip metadata-only Xing/Info frame so it does not skew sampled bitrate or frame count.
            audio_start = pos.saturating_add(hdr.frame_len);
        }
        Mp3VbrHeader::None => {}
    }

    // A minute of VBR speech or music can vary far more than the bounded
    // sample suggests. Extend only unindexed clips, after the Xing fast path.
    const WALK_LIMIT: u64 = 1024 * 1024;
    let complete;
    let window = if !window_is_full_audio && total_audio_bytes <= WALK_LIMIT {
        complete = match prefix {
            Cow::Borrowed(_) => read(0, total_audio_bytes as usize)?,
            Cow::Owned(mut bytes) => {
                let tail = read(prefix_len, (total_audio_bytes - prefix_len) as usize)?;
                bytes.extend_from_slice(&tail);
                Cow::Owned(bytes)
            }
        };
        complete.as_ref()
    } else {
        window
    };
    // Walk complete, consecutive headers. A silence-heavy intro can have
    // a radically different bitrate, so count its frames once and extrapolate
    // only over bytes not accounted for by the prefix.
    let same_stream =
        |header: Mp3FrameHeader| header.version == hdr.version && header.sr_idx == hdr.sr_idx;
    let run = |data: &[u8], start: usize| {
        let mut cur = start;
        let mut frames = 0u64;
        while let Some(frame) = parse_mp3_frame_header(data, cur).filter(|h| same_stream(*h)) {
            let next = cur + frame.frame_len;
            if next > data.len() {
                break;
            }
            frames += 1;
            cur = next;
        }
        (frames, (cur - start) as u64)
    };
    let (intro_frames, intro_bytes) = run(window, audio_start);
    let remaining = total_audio_bytes.saturating_sub(audio_start as u64 + intro_bytes);
    // Each stratum represents equal bytes. Weight their sample densities
    // equally, even when a probe contains only a few large complete frames.
    const SCALE: u128 = 1 << 32;
    let mut density = 0u128;
    let mut valid = 0u128;
    if total_audio_bytes > WALK_LIMIT {
        let span = total_audio_bytes - prefix_len;
        for index in 0..STRATA {
            let center = u128::from(span) * u128::from(2 * index + 1) / u128::from(2 * STRATA);
            let offset = prefix_len + center as u64 - REGION / 2;
            let region = read(offset, REGION as usize)?;
            // Require a second header at the expected frame boundary, so
            // apparent sync bytes in the payload cannot start a sample.
            let sync = memchr::memchr_iter(0xff, &region).find(|&p| {
                parse_mp3_frame_header(&region, p).is_some_and(|frame| {
                    same_stream(frame)
                        && parse_mp3_frame_header(&region, p + frame.frame_len)
                            .is_some_and(same_stream)
                })
            });
            if let Some(start) = sync {
                let (frames, bytes) = run(&region, start);
                // The second validated header guarantees one complete frame.
                density += u128::from(frames * hdr.samples_per_frame) * SCALE / u128::from(bytes);
                valid += 1;
            }
        }
    }
    let extra_samples = if remaining <= 4 && intro_frames != 0 {
        0
    } else if valid != 0 {
        (u128::from(remaining) * density).div_ceil(valid * SCALE)
    } else if intro_bytes != 0 {
        (u128::from(remaining) * u128::from(intro_frames * hdr.samples_per_frame))
            .div_ceil(u128::from(intro_bytes))
    } else {
        (u128::from(remaining) * 8 * u128::from(hdr.sample_rate))
            .div_ceil(u128::from(hdr.kbps) * 1000)
    };
    let frames_u128 = u128::from(intro_frames * hdr.samples_per_frame) + extra_samples;
    let frames = u64::try_from(frames_u128)
        .map_err(|_| Error::Invalid("MP3 sample count overflows u64".into()))?;
    Ok(Some((frames, hdr.sample_rate, hdr.channels)))
}

/// Pure-Rust MP3 header probe: skips stacked ID3v2 tags, validates MPEG Layer III framing + Xing/Info/VBRI VBR or CBR duration.
fn probe_mp3(bytes: &[u8]) -> Result<Option<(u64, u32, u16)>, Error> {
    // Never misidentify JPEG images (SOI `FF D8 FF`, e.g. APP2 ICC profiles `FF E2`) as raw MP3.
    if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        return Ok(None);
    }
    let mut offset = 0usize;
    while offset + 10 <= bytes.len() && &bytes[offset..offset + 3] == b"ID3" {
        if bytes[offset + 6..offset + 10]
            .iter()
            .any(|&b| (b & 0x80) != 0)
        {
            return Err(Error::Invalid("invalid ID3v2 synchsafe size".into()));
        }
        let size = ((bytes[offset + 6] as usize & 0x7f) << 21)
            | ((bytes[offset + 7] as usize & 0x7f) << 14)
            | ((bytes[offset + 8] as usize & 0x7f) << 7)
            | (bytes[offset + 9] as usize & 0x7f);
        let footer = if bytes[offset + 3] == 4 && (bytes[offset + 5] & 0x10) != 0 {
            10
        } else {
            0
        };
        offset = offset
            .saturating_add(10)
            .saturating_add(size)
            .saturating_add(footer);
    }
    if bytes.len() < offset.saturating_add(4) {
        return Ok(None);
    }
    let slice = &bytes[offset..];
    let mut total_audio_bytes = slice.len() as u64;
    if slice.len() >= 128 && &slice[slice.len() - 128..slice.len() - 125] == b"TAG" {
        total_audio_bytes -= 128;
    }
    probe_mp3_window(total_audio_bytes, |pos, len| {
        let start = pos as usize;
        Ok(Cow::Borrowed(&slice[start..start + len]))
    })
}

/// Streaming MP3 probe for `audio_file` with the same sample positions as `audio_bytes`.
#[cfg(feature = "fs")]
fn probe_mp3_reader(
    mut reader: impl Read + Seek,
    size: u64,
) -> Result<Option<(u64, u32, u16)>, Error> {
    if size < 4 {
        return Ok(None);
    }
    reader.seek(SeekFrom::Start(0))?;
    let mut magic3 = [0u8; 3];
    reader.read_exact(&mut magic3)?;
    if magic3 == [0xff, 0xd8, 0xff] {
        return Ok(None);
    }
    let mut offset = 0u64;
    while size.saturating_sub(offset) >= 10 {
        reader.seek(SeekFrom::Start(offset))?;
        let mut hdr = [0u8; 10];
        reader.read_exact(&mut hdr)?;
        if &hdr[..3] != b"ID3" {
            break;
        }
        if hdr[6..10].iter().any(|&b| (b & 0x80) != 0) {
            return Err(Error::Invalid("invalid ID3v2 synchsafe size".into()));
        }
        let tag_size = ((hdr[6] as u64 & 0x7f) << 21)
            | ((hdr[7] as u64 & 0x7f) << 14)
            | ((hdr[8] as u64 & 0x7f) << 7)
            | (hdr[9] as u64 & 0x7f);
        let footer = if hdr[3] == 4 && (hdr[5] & 0x10) != 0 {
            10
        } else {
            0
        };
        offset = offset
            .saturating_add(10)
            .saturating_add(tag_size)
            .saturating_add(footer);
    }
    if size.saturating_sub(offset) < 4 {
        return Ok(None);
    }
    let remaining = size - offset;
    // Check trailing 128-byte ID3v1 tag without reading the full file.
    let mut has_id3v1 = false;
    if remaining >= 128 {
        reader.seek(SeekFrom::Start(size - 128))?;
        let mut tag = [0u8; 3];
        if reader.read_exact(&mut tag).is_ok() && &tag == b"TAG" {
            has_id3v1 = true;
        }
    }
    let total_audio_bytes = remaining - if has_id3v1 { 128 } else { 0 };
    probe_mp3_window(total_audio_bytes, |pos, len| {
        reader.seek(SeekFrom::Start(offset + pos))?;
        let mut region = vec![0; len];
        reader.read_exact(&mut region)?;
        Ok(Cow::Owned(region))
    })
}
