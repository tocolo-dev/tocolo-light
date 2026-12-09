use crate::{Count, Counter, Error, Quality};
use serde::{Deserialize, Serialize};
#[cfg(feature = "wav")]
use std::io::{Read, Seek, SeekFrom};
#[cfg(feature = "fs")]
use std::path::Path;

/// Direction of an audio clip relative to the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
#[serde(rename_all = "lowercase")]
pub enum AudioDirection {
    /// Audio submitted as input to the model.
    Input,
    /// Audio generated as output by the model.
    Output,
}

/// Model-specific audio token or codec-frame accounting method.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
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
    /// NVIDIA Nemotron Transcribe 16 kHz positions.
    NemotronTranscribe,
    /// Salesforce SOV-Transcribe-1 16 kHz positions.
    SovTranscribe,
    /// Whisper / Distil-Whisper padded 30 s encoder window (1,500 positions).
    WhisperWindow,
    /// Cohere Transcribe 16 kHz encoder positions.
    CohereTranscribe,
    /// Gemma 4 12B Conformer 16 kHz audio placeholder positions.
    Gemma4Conformer,
    /// Gemma 4 E2B/E4B unified 16 kHz audio placeholder positions.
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

/// Supported input and output [`AudioMethod`] rules for a model.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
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
        if allow_resample
            && let Some(target_sr) = required_sample_rate(method)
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

    /// Inspect encoded audio bytes (WAV, FLAC, OGG/Opus, or MP3) from headers without
    /// decoding PCM samples.
    pub fn audio_bytes(
        &self,
        bytes: &[u8],
        direction: AudioDirection,
        allow_resample: bool,
    ) -> Result<Count, Error> {
        if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
            #[cfg(feature = "wav")]
            {
                let (channels, sample_rate, duration) =
                    wav_layout(std::io::Cursor::new(bytes), bytes.len() as u64)?;
                if !allow_resample {
                    self.check_mono_channel(channels, direction)?;
                }
                return self.audio_resampled(duration, sample_rate, direction, allow_resample);
            }
            #[cfg(not(feature = "wav"))]
            {
                return Err(Error::Unsupported(
                    "WAV header inspection requires the `wav` feature".into(),
                ));
            }
        }
        if let Some((frames, sample_rate, channels)) = probe_flac(bytes)? {
            if !allow_resample {
                self.check_mono_channel(channels, direction)?;
            }
            return self.audio_resampled(frames, sample_rate, direction, allow_resample);
        }
        if let Some((frames, sample_rate, channels)) = probe_ogg_opus(bytes)? {
            if !allow_resample {
                self.check_mono_channel(channels, direction)?;
            }
            return self.audio_resampled(frames, sample_rate, direction, allow_resample);
        }
        if let Some((frames, sample_rate, channels)) = probe_mp3(bytes)? {
            if !allow_resample {
                self.check_mono_channel(channels, direction)?;
            }
            let mut count = self.audio_resampled(frames, sample_rate, direction, allow_resample)?;
            count.quality = Quality::Estimate;
            return Ok(count);
        }
        Err(Error::Invalid(
            "unrecognized audio container (supported: WAV, FLAC, OGG/Opus, MP3)".into(),
        ))
    }

    /// Probe a local WAV, FLAC, OGG/Opus, or MP3 file header and count audio tokens.
    #[cfg(feature = "fs")]
    pub fn audio_file(
        &self,
        path: impl AsRef<Path>,
        direction: AudioDirection,
        allow_resample: bool,
    ) -> Result<Count, Error> {
        let bytes = std::fs::read(path)?;
        self.audio_bytes(&bytes, direction, allow_resample)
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
        let file = std::fs::File::open(path)?;
        let size = file.metadata()?.len();
        self.wav_reader(std::io::BufReader::new(file), size, direction)
    }

    /// Count a PCM or IEEE-float WAVE clip directly from encoded bytes in memory.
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
        let (channels, sample_rate, duration) = wav_layout(reader, size)?;
        self.check_mono_channel(channels, direction)?;
        self.audio(duration, sample_rate, direction)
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
        .map_err(|e| Error::Invalid(format!("invalid WAV header: {e}")))?;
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
            .map_err(|e| Error::Invalid(format!("incomplete WAV chunk: {e}")))?;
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
                .map_err(|e| Error::Invalid(format!("truncated WAV fmt chunk: {e}")))?;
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
                    .map_err(|e| Error::Invalid(format!("truncated WAV extensible header: {e}")))?;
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
                    let expected_align = channels.saturating_mul(bits_per_sample.div_ceil(8));
                    if block_align != expected_align {
                        return Err(Error::Invalid(
                            "inconsistent WAV PCM block alignment".into(),
                        ));
                    }
                }
                3 => {
                    if bits_per_sample != 32 || block_align != channels.saturating_mul(4) {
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

fn required_sample_rate(method: AudioMethod) -> Option<u32> {
    match method {
        AudioMethod::Qwen3Asr
        | AudioMethod::ParakeetNemoV2
        | AudioMethod::ParakeetTransformersV3
        | AudioMethod::CanarySalm
        | AudioMethod::NemotronTranscribe
        | AudioMethod::CohereTranscribe
        | AudioMethod::Gemma4Conformer
        | AudioMethod::Gemma4Unified
        | AudioMethod::WhisperWindow
        | AudioMethod::SovTranscribe
        | AudioMethod::VoxtralChunked => Some(16_000),
        AudioMethod::MimoAudioPatches
        | AudioMethod::MuseSparkOpen
        | AudioMethod::MuseVoiceTranscribe
        | AudioMethod::BreezeCodec
        | AudioMethod::VoxtralTtsReference => Some(24_000),
        AudioMethod::MingLatents | AudioMethod::FishDac => Some(44_100),
        _ => None,
    }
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
        let mut pos = 4usize;
        while pos + 4 <= bytes.len() {
            let is_last = (bytes[pos] & 0x80) != 0;
            let len = ((bytes[pos + 1] as usize) << 16)
                | ((bytes[pos + 2] as usize) << 8)
                | (bytes[pos + 3] as usize);
            pos = pos.saturating_add(4).saturating_add(len);
            if pos > bytes.len() {
                return Err(Error::Invalid("truncated FLAC metadata block".into()));
            }
            if is_last {
                break;
            }
        }
        if pos < bytes.len() {
            return Err(Error::Invalid(
                "FLAC STREAMINFO has unknown sample count (total_samples=0); supply duration or decode to WAV".into(),
            ));
        }
    }
    Ok(Some((total_samples, sr, channels)))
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
    if bytes.len() < payload_start + 19 || &bytes[payload_start..payload_start + 8] != b"OpusHead" {
        return Err(Error::Unsupported(
            "only Opus streams inside OGG containers are supported".into(),
        ));
    }
    let channels = u16::from(bytes[payload_start + 9]);
    if channels == 0 {
        return Err(Error::Invalid("OpusHead channel count is zero".into()));
    }
    let pre_skip = u16::from_le_bytes([bytes[payload_start + 10], bytes[payload_start + 11]]);
    let opus_serial = &bytes[14..18];

    // Walk framed Ogg pages sequentially so payload/tag bytes containing `OggS\0` cannot spoof granule.
    let mut last_granule = 0u64;
    let mut pos = 0usize;
    while pos + 27 <= bytes.len() && &bytes[pos..pos + 4] == b"OggS" && bytes[pos + 4] == 0 {
        let segs = bytes[pos + 26] as usize;
        if pos + 27 + segs > bytes.len() {
            break;
        }
        let body_len: usize = bytes[pos + 27..pos + 27 + segs]
            .iter()
            .map(|&b| b as usize)
            .sum();
        let Some(next_pos) = (pos + 27 + segs).checked_add(body_len) else {
            break;
        };
        if next_pos > bytes.len() {
            break;
        }
        if &bytes[pos + 14..pos + 18] == opus_serial {
            let g = u64::from_le_bytes(bytes[pos + 6..pos + 14].try_into().unwrap());
            if g != u64::MAX {
                last_granule = g;
            }
        }
        pos = next_pos;
    }
    let frames = last_granule.saturating_sub(u64::from(pre_skip));
    Ok(Some((frames, 48_000, channels)))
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

fn mp3_vbr_frames(bytes: &[u8], pos: usize, hdr: Mp3FrameHeader) -> Option<u32> {
    // Check Xing / Info header (accounts for 2-byte CRC-16 when protection_bit == 0).
    let side_info = match (hdr.version == 3, hdr.channels == 1) {
        (true, true) => 17,
        (true, false) => 32,
        (false, true) => 9,
        (false, false) => 17,
    };
    let crc_len = if hdr.has_crc { 2 } else { 0 };
    let xing_pos = pos + 4 + crc_len + side_info;
    if xing_pos + 12 <= bytes.len()
        && (&bytes[xing_pos..xing_pos + 4] == b"Xing" || &bytes[xing_pos..xing_pos + 4] == b"Info")
    {
        let flags = u32::from_be_bytes(bytes[xing_pos + 4..xing_pos + 8].try_into().unwrap());
        if (flags & 0x01) != 0 {
            return Some(u32::from_be_bytes(
                bytes[xing_pos + 8..xing_pos + 12].try_into().unwrap(),
            ));
        }
    }
    // Check Fraunhofer VBRI header at fixed offset +36 from frame start.
    let vbri_pos = pos + 36;
    if vbri_pos + 18 <= bytes.len() && &bytes[vbri_pos..vbri_pos + 4] == b"VBRI" {
        return Some(u32::from_be_bytes(
            bytes[vbri_pos + 14..vbri_pos + 18].try_into().unwrap(),
        ));
    }
    None
}

/// Pure-Rust MP3 header probe: skips ID3v2 tags, validates MPEG Layer III framing + Xing/Info/VBRI VBR or CBR duration.
fn probe_mp3(bytes: &[u8]) -> Result<Option<(u64, u32, u16)>, Error> {
    // Never misidentify JPEG images (SOI `FF D8 FF`, e.g. APP2 ICC profiles `FF E2`) as raw MP3.
    if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        return Ok(None);
    }
    let mut offset = 0usize;
    if bytes.len() >= 10 && &bytes[..3] == b"ID3" {
        if bytes[6..10].iter().any(|&b| (b & 0x80) != 0) {
            return Err(Error::Invalid("invalid ID3v2 synchsafe size".into()));
        }
        let size = ((bytes[6] as usize & 0x7f) << 21)
            | ((bytes[7] as usize & 0x7f) << 14)
            | ((bytes[8] as usize & 0x7f) << 7)
            | (bytes[9] as usize & 0x7f);
        let footer = if (bytes[5] & 0x10) != 0 { 10 } else { 0 };
        offset = 10usize.saturating_add(size).saturating_add(footer);
    }
    if bytes.len() < offset.saturating_add(4) {
        return Ok(None);
    }
    // Search for a validated MPEG Layer III frame sync word (11 set bits: 0xFF 0xE0..0xFF).
    let limit = (offset + 4096).min(bytes.len() - 4);
    let mut found = None;
    let mut i = offset;
    while i <= limit {
        if let Some(hdr) = parse_mp3_frame_header(bytes, i) {
            let has_vbr = mp3_vbr_frames(bytes, i, hdr).is_some();
            let next_pos = i.saturating_add(hdr.frame_len);
            let next_valid = parse_mp3_frame_header(bytes, next_pos)
                .is_some_and(|n| n.version == hdr.version && n.sr_idx == hdr.sr_idx);
            let is_single_frame = i == offset
                && next_pos <= bytes.len()
                && bytes.len().saturating_sub(next_pos) <= 128;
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
    if let Some(num_frames) = mp3_vbr_frames(bytes, pos, hdr) {
        return Ok(Some((
            u64::from(num_frames) * hdr.samples_per_frame,
            hdr.sample_rate,
            hdr.channels,
        )));
    }
    let mut audio_bytes = bytes.len().saturating_sub(pos);
    if audio_bytes >= 128 && &bytes[bytes.len() - 128..bytes.len() - 125] == b"TAG" {
        audio_bytes -= 128;
    }
    let frames = (u128::from(audio_bytes as u64) * 8 * u128::from(hdr.sample_rate))
        .div_ceil(u128::from(hdr.kbps) * 1000) as u64;
    Ok(Some((frames, hdr.sample_rate, hdr.channels)))
}
