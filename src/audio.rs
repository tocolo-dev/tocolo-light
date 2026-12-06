use crate::{Count, Counter, Error, Quality};
use serde::{Deserialize, Serialize};
#[cfg(feature = "wav")]
use std::{
    io::{Read, Seek, SeekFrom},
    path::Path,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
#[serde(rename_all = "lowercase")]
pub enum AudioDirection {
    Input,
    Output,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioMethod {
    Rate10,
    Rate20,
    Rate25,
    GeminiEmbedding,
    Rate32,
    Qwen7,
    Qwen12_5,
    Qwen3Asr,
    QwenAsrFlash,
    FishDac,
    BreezeCodec,
    MingLatents,
    VoxtralTranscribe,
    VoxtralChunked,
    VoxtralTtsReference,
    VoxtralTtsOutput,
    CanarySalm,
    StepGenFrames,
    NemotronTranscribe,
    SovTranscribe,
    WhisperWindow,
    CohereTranscribe,
    Gemma4Conformer,
    Gemma4Unified,
    MuseSparkOpen,
    MuseVoiceTranscribe,
    MimoAudioPatches,
    ParakeetNemoV2,
    ParakeetTransformersV3,
    PhononLatents,
    HiggsCodecFrames,
    QwenTtsNext,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct AudioRules {
    pub input: Option<AudioMethod>,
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
        let method = self
            .model
            .audio
            .as_ref()
            .and_then(|rules| match direction {
                AudioDirection::Input => rules.input,
                AudioDirection::Output => rules.output,
            })
            .ok_or_else(|| {
                Error::Unsupported(format!("{direction:?} audio for {}", self.model.id))
            })?;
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
                    Quality::Formula,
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
                duration_count(frames, sample_rate, 25, 1, "audio_25_tokens_per_second")?
            }
            AudioMethod::Rate32 => duration_count(
                frames,
                sample_rate,
                32,
                1,
                "gemini_developer_audio_32_tokens_per_second",
            )?,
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
                    AudioMethod::CanarySalm => {
                        if frames < 320 {
                            return Err(Error::Invalid("Canary expects at least two complete mel frames (320 samples) for per-feature normalization".into()));
                        }
                        "canary_salm_nemo_2_5_audio_positions"
                    }
                    AudioMethod::CohereTranscribe => {
                        if frames > 560_000 {
                            return Err(Error::Invalid(
                                "Cohere splits audio over 35 s at waveform-dependent boundaries. Count each processor chunk separately".into()
                            ));
                        }
                        "cohere_transcribe_encoder_positions"
                    }
                    AudioMethod::NemotronTranscribe => "nemotron_transcribe_audio_positions",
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
            method: name.into(),
        })
    }

    /// Count a PCM or IEEE-float WAVE clip from its header.
    #[cfg(feature = "wav")]
    pub fn wav_file(
        &self,
        path: impl AsRef<Path>,
        direction: AudioDirection,
    ) -> Result<Count, Error> {
        let file = std::fs::File::open(path)?;
        let size = file.metadata()?.len();
        self.wav_reader(std::io::BufReader::new(file), size, direction)
    }

    #[cfg(feature = "wav")]
    pub fn wav_bytes(&self, bytes: &[u8], direction: AudioDirection) -> Result<Count, Error> {
        self.wav_reader(std::io::Cursor::new(bytes), bytes.len() as u64, direction)
    }

    #[cfg(feature = "wav")]
    fn wav_reader(
        &self,
        reader: impl Read + Seek,
        size: u64,
        direction: AudioDirection,
    ) -> Result<Count, Error> {
        let (spec, duration) = wav_layout(reader, size)?;
        if spec.channels != 1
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
            return Err(Error::Invalid("this processor expects a mono WAV".into()));
        }
        self.audio(duration.into(), spec.sample_rate, direction)
    }
}

/// Some pipe writers leave both the RIFF and data sizes at 0xffffffff.
/// In that case the terminal data chunk runs to EOF. Give hound the actual
/// length so it can validate the format, block alignment and number of frames.
#[cfg(feature = "wav")]
fn wav_layout(mut reader: impl Read + Seek, size: u64) -> Result<(hound::WavSpec, u32), Error> {
    let invalid = |e: hound::Error| Error::Invalid(format!("invalid WAV: {e}"));
    let riff_size = hound::read_wave_header(&mut reader).map_err(invalid)?;
    loop {
        let mut chunk = [0; 8];
        reader
            .read_exact(&mut chunk)
            .map_err(|e| Error::Invalid(format!("incomplete WAV chunk: {e}")))?;
        let start = reader.stream_position()?;
        let declared = u32::from_le_bytes(chunk[4..].try_into().unwrap());
        let remaining = size.saturating_sub(start);
        if &chunk[..4] == b"data" {
            let len = if declared == u32::MAX && riff_size == u64::from(u32::MAX) + 8 {
                u32::try_from(remaining)
                    .map_err(|_| Error::Invalid("WAV data exceeds RIFF capacity".into()))?
            } else {
                declared
            };
            if u64::from(len) > remaining {
                return Err(Error::Invalid("truncated WAV data".into()));
            }
            reader.rewind()?;
            // The format parser stops at the data payload. No sample read or decode.
            let header = reader
                .take(start - 4)
                .chain(std::io::Cursor::new(len.to_le_bytes()));
            let wav = hound::WavReader::new(header).map_err(invalid)?;
            return Ok((wav.spec(), wav.duration()));
        }
        let padded = u64::from(declared) + u64::from(declared % 2);
        if padded > remaining {
            return Err(Error::Invalid("truncated WAV chunk".into()));
        }
        reader.seek(SeekFrom::Current(padded as i64))?;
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
