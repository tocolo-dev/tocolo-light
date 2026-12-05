use crate::{Count, Counter, Error, Quality};
use serde::{Deserialize, Serialize};
use std::{
    io::{Read, Seek, SeekFrom},
    path::Path,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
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
    Qwen3Asr,
    FishDac,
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
                duration_count(frames, sample_rate, 10, "audio_10_tokens_per_second")?
            }
            AudioMethod::Rate20 => {
                duration_count(frames, sample_rate, 20, "audio_20_tokens_per_second")?
            }
            AudioMethod::Rate25 => {
                duration_count(frames, sample_rate, 25, "audio_25_tokens_per_second")?
            }
        };
        Ok(Count {
            tokens,
            quality,
            method: name.into(),
        })
    }

    /// Count a PCM or IEEE-float WAVE clip from its header.
    pub fn wav_file(
        &self,
        path: impl AsRef<Path>,
        direction: AudioDirection,
    ) -> Result<Count, Error> {
        let file = std::fs::File::open(path)?;
        let size = file.metadata()?.len();
        let wav = hound::WavReader::new(std::io::BufReader::new(file))
            .map_err(|e| Error::Invalid(format!("invalid WAV: {e}")))?;
        let spec = wav.spec();
        let duration = wav.duration();
        if spec.channels != 1
            && matches!(
                self.model.audio.as_ref().and_then(|a| match direction {
                    AudioDirection::Input => a.input,
                    AudioDirection::Output => a.output,
                }),
                Some(AudioMethod::Qwen3Asr | AudioMethod::FishDac)
            )
        {
            return Err(Error::Invalid("this processor expects a mono WAV".into()));
        }
        // WavReader leaves the stream at the first sample. The RIFF data
        // chunk's four-byte size immediately precedes that position.
        let mut reader = wav.into_inner();
        let start = reader.stream_position()?;
        reader.seek(SeekFrom::Current(-4))?;
        let mut length = [0u8; 4];
        reader.read_exact(&mut length)?;
        if u64::from(u32::from_le_bytes(length)) > size.saturating_sub(start) {
            return Err(Error::Invalid("truncated WAV data".into()));
        }
        self.audio(duration.into(), spec.sample_rate, direction)
    }
}

fn duration_count(
    frames: u64,
    sample_rate: u32,
    rate: u128,
    name: &'static str,
) -> Result<(u64, Quality, &'static str), Error> {
    let value = (u128::from(frames) * rate).div_ceil(u128::from(sample_rate));
    let count =
        u64::try_from(value).map_err(|_| Error::Invalid("audio count exceeds u64".into()))?;
    Ok((count, Quality::Estimate, name))
}
