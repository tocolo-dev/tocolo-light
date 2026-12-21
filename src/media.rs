//! Zero-allocation, metadata-only token estimates for multimodal inputs.
//!
//! Computes exact model-specific visual, audio, and video token budgets from
//! dimensions, detail settings, frame counts, sample rates, and clip durations
//! in ~5–10 nanoseconds with zero image/audio decoding or heap allocations.
//!
//! Media rules are bound to specific model generations rather than text
//! tokenizer families: passing a text family name such as `"o200k"` returns
//! [`Error::Unsupported`].

use core::fmt;

/// Stable scoring method identifier for metadata-only media estimates.
pub const METHOD: &str = "tocolo-light-media-v1";

/// Visual detail level requested for an image or video part.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum Detail {
    /// Model's default detail policy.
    #[default]
    Auto = 0,
    /// Low-resolution / reduced-token preview mode.
    Low = 1,
    /// Medium-resolution mode (supported by Gemini 3/4).
    Medium = 2,
    /// High-resolution / tiled mode.
    High = 3,
    /// Original / unscaled detail ceiling where supported.
    Original = 4,
}

impl Detail {
    /// Convert a stable C ABI integer code (`0..=4`) into a [`Detail`].
    pub const fn from_code(code: i32) -> Option<Self> {
        match code {
            0 => Some(Self::Auto),
            1 => Some(Self::Low),
            2 => Some(Self::Medium),
            3 => Some(Self::High),
            4 => Some(Self::Original),
            _ => None,
        }
    }

    /// Lowercase canonical spelling.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Original => "original",
        }
    }
}

/// Model-specific multimodal token accounting rule set.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum Profile {
    /// OpenAI GPT-5.4 image patch rules.
    Gpt54 = 0,
    /// OpenAI GPT-5.5 image patch rules.
    Gpt55 = 1,
    /// OpenAI GPT-6 Astra image patch rules.
    Gpt6 = 2,
    /// Anthropic Claude standard image rules (e.g., `claude-sonnet-4-6`).
    Claude = 3,
    /// Anthropic Claude high-resolution image rules (e.g., `claude-opus-4-7`, `claude-sonnet-5-5`).
    ClaudeHigh = 4,
    /// Google Gemini 2.5 image + audio rules.
    Gemini25 = 5,
    /// Google Gemini 3 / 3.5 / 4 image, audio, and video rules.
    Gemini = 6,
    /// Google Gemma 4 image rules (`gemma-4-31B-it`).
    Gemma4 = 7,
    /// Google Gemma 4 conformer audio + image rules (`gemma-4-E2B-it`, `gemma-4-E4B-it`).
    GemmaConformer = 8,
    /// Google Gemma 4 unified audio + image rules (`gemma-4-12B-it`).
    GemmaUnified = 9,
    /// Meta Llama 4 image tile rules (`Llama-4-Scout`, `Llama-4-Maverick`).
    Llama4 = 10,
    /// Alibaba Qwen 3.5 / 4 image patch rules.
    Qwen = 11,
}

/// Canonical profile names in stable C ABI index order (`0..12`).
pub const PROFILE_NAMES: [&str; 12] = [
    "gpt-5.4",
    "gpt-5.5",
    "gpt-6",
    "claude",
    "claude-high",
    "gemini-2.5",
    "gemini",
    "gemma-4",
    "gemma-conformer",
    "gemma-unified",
    "llama-4",
    "qwen",
];

/// A single media attachment described purely by its metadata.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Part {
    /// Still image dimensions in pixels and requested [`Detail`].
    Image {
        /// Width in pixels (must be non-zero).
        width: u32,
        /// Height in pixels (must be non-zero).
        height: u32,
        /// Requested detail level.
        detail: Detail,
    },
    /// Audio clip described by PCM sample frame count and sample rate in Hz.
    Audio {
        /// Total PCM frames (samples per channel).
        frames: u64,
        /// Sample rate in Hz (must be non-zero).
        rate: u32,
    },
    /// Video clip sampled at one frame per whole second (at least one for non-empty clips).
    Video {
        /// Frame width in pixels (must be non-zero).
        width: u32,
        /// Frame height in pixels (must be non-zero).
        height: u32,
        /// Requested visual detail level (`Detail::Original` is unsupported).
        detail: Detail,
        /// Clip duration in milliseconds.
        millis: u64,
        /// Whether the clip includes an audio soundtrack.
        soundtrack: bool,
    },
}

/// Token breakdown returned by [`Profile::count`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Counts {
    /// Tokens attributed to still images.
    pub image: u64,
    /// Tokens attributed to audio (including video soundtracks).
    pub audio: u64,
    /// Tokens attributed to video visual frames.
    pub video: u64,
    /// Set to `true` when Gemma Conformer clips audio past its 30-second window.
    pub clipped_audio: bool,
}

/// Failure when resolving a media model profile or counting a media part.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    /// The model ID, media modality, or detail setting is not supported.
    Unsupported,
    /// Input dimensions, sample rate, aspect ratio, or clip length are invalid.
    Invalid,
    /// Arithmetic overflow while computing token counts.
    Overflow,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported => f.write_str("unsupported media model, modality, or detail level"),
            Self::Invalid => f.write_str("invalid media dimensions, sample rate, or duration"),
            Self::Overflow => f.write_str("media token count overflow"),
        }
    }
}

impl core::error::Error for Error {}

impl Counts {
    /// Total tokens across image, audio, and video components.
    pub fn total(self) -> Result<u64, Error> {
        self.image
            .checked_add(self.audio)
            .and_then(|v| v.checked_add(self.video))
            .ok_or(Error::Overflow)
    }

    /// Checked component-wise sum of two [`Counts`] values.
    pub fn plus(self, rhs: Self) -> Result<Self, Error> {
        let result = Self {
            image: self.image.checked_add(rhs.image).ok_or(Error::Overflow)?,
            audio: self.audio.checked_add(rhs.audio).ok_or(Error::Overflow)?,
            video: self.video.checked_add(rhs.video).ok_or(Error::Overflow)?,
            clipped_audio: self.clipped_audio || rhs.clipped_audio,
        };
        result.total()?;
        Ok(result)
    }
}

fn eq_ci(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b)
}

impl Profile {
    /// Stable zero-based C ABI profile index (`0..12`).
    pub const fn index(self) -> u8 {
        self as u8
    }

    /// Look up a media profile from its stable C ABI index (`0..12`).
    pub const fn from_index(index: u8) -> Option<Self> {
        use Profile::*;
        Some(match index {
            0 => Gpt54,
            1 => Gpt55,
            2 => Gpt6,
            3 => Claude,
            4 => ClaudeHigh,
            5 => Gemini25,
            6 => Gemini,
            7 => Gemma4,
            8 => GemmaConformer,
            9 => GemmaUnified,
            10 => Llama4,
            11 => Qwen,
            _ => return None,
        })
    }

    /// Canonical lowercase profile name.
    pub const fn name(self) -> &'static str {
        PROFILE_NAMES[self as usize]
    }

    /// Resolve a specific multimodal model ID (ASCII case-insensitive).
    ///
    /// A text tokenizer family may map to several different media policies, so
    /// family names (such as `"o200k"`) and unknown model IDs always return
    /// `Err(Error::Unsupported)`.
    pub fn new(id: &str) -> Result<Self, Error> {
        use Profile::*;
        if eq_ci(id, "gpt-5.4") || eq_ci(id, "openai/gpt-5.4") {
            Ok(Gpt54)
        } else if eq_ci(id, "gpt-5.5") || eq_ci(id, "openai/gpt-5.5") {
            Ok(Gpt55)
        } else if eq_ci(id, "gpt-6-astra") || eq_ci(id, "openai/gpt-6-astra") {
            Ok(Gpt6)
        } else if eq_ci(id, "claude-sonnet-4-6") || eq_ci(id, "anthropic/claude-sonnet-4-6") {
            Ok(Claude)
        } else if eq_ci(id, "claude-opus-4-7")
            || eq_ci(id, "anthropic/claude-opus-4-7")
            || eq_ci(id, "claude-sonnet-5-5")
            || eq_ci(id, "anthropic/claude-sonnet-5-5")
        {
            Ok(ClaudeHigh)
        } else if eq_ci(id, "gemini-2.5-flash")
            || eq_ci(id, "google/gemini-2.5-flash")
            || eq_ci(id, "gemini-2.5-pro")
            || eq_ci(id, "google/gemini-2.5-pro")
        {
            Ok(Gemini25)
        } else if eq_ci(id, "gemini-3-flash-preview")
            || eq_ci(id, "google/gemini-3-flash-preview")
            || eq_ci(id, "gemini-3-pro-preview")
            || eq_ci(id, "google/gemini-3-pro-preview")
            || eq_ci(id, "gemini-3.5-flash")
            || eq_ci(id, "google/gemini-3.5-flash")
            || eq_ci(id, "gemini-4-argon")
            || eq_ci(id, "google/gemini-4-argon")
            || eq_ci(id, "gemini-4-hydrogen")
            || eq_ci(id, "google/gemini-4-hydrogen")
        {
            Ok(Gemini)
        } else if eq_ci(id, "google/gemma-4-31B-it") || eq_ci(id, "gemma-4-31B-it") {
            Ok(Gemma4)
        } else if eq_ci(id, "google/gemma-4-E2B-it")
            || eq_ci(id, "gemma-4-E2B-it")
            || eq_ci(id, "google/gemma-4-E4B-it")
            || eq_ci(id, "gemma-4-E4B-it")
        {
            Ok(GemmaConformer)
        } else if eq_ci(id, "google/gemma-4-12B-it") || eq_ci(id, "gemma-4-12B-it") {
            Ok(GemmaUnified)
        } else if eq_ci(id, "meta-llama/Llama-4-Scout-17B-16E-Instruct")
            || eq_ci(id, "Llama-4-Scout-17B-16E-Instruct")
            || eq_ci(id, "meta-llama/Llama-4-Maverick-17B-128E-Instruct")
            || eq_ci(id, "Llama-4-Maverick-17B-128E-Instruct")
        {
            Ok(Llama4)
        } else if eq_ci(id, "Qwen/Qwen3.5-9B")
            || eq_ci(id, "Qwen3.5-9B")
            || eq_ci(id, "Qwen/Qwen4-35B-A3B")
            || eq_ci(id, "Qwen4-35B-A3B")
        {
            Ok(Qwen)
        } else {
            Err(Error::Unsupported)
        }
    }

    /// Count tokens for a single metadata-only [`Part`].
    pub fn count(self, part: Part) -> Result<Counts, Error> {
        let mut result = Counts::default();
        match part {
            Part::Image {
                width,
                height,
                detail,
            } => {
                let (w, h) = sides(width, height)?;
                result.image = self.image(w, h, detail)?;
            }
            Part::Audio { frames, rate } => {
                if rate == 0 {
                    return Err(Error::Invalid);
                }
                result.audio = match self {
                    Self::Gemini25 => per_second(frames, rate, 32)?,
                    Self::Gemini => per_second(frames, rate, 25)?,
                    Self::GemmaConformer if rate == 16_000 => {
                        result.clipped_audio = frames > 480_000;
                        frames.min(480_000).saturating_sub(160).div_ceil(640)
                    }
                    Self::GemmaUnified if rate == 16_000 && frames <= 480_000 => {
                        frames.div_ceil(640)
                    }
                    Self::GemmaConformer | Self::GemmaUnified => return Err(Error::Invalid),
                    _ => return Err(Error::Unsupported),
                };
            }
            Part::Video {
                width,
                height,
                detail,
                millis,
                soundtrack,
            } => {
                if self != Self::Gemini || detail == Detail::Original {
                    return Err(Error::Unsupported);
                }
                let (w, h) = sides(width, height)?;
                let budget = if detail == Detail::High { 280 } else { 70 };
                let frames = (millis / 1000).max(u64::from(millis > 0));
                result.video = grid(w, h, budget)
                    .checked_mul(frames)
                    .ok_or(Error::Overflow)?;
                if soundtrack {
                    result.audio = per_second(millis, 1000, 25)?;
                }
                result.total()?;
            }
        }
        Ok(result)
    }

    fn image(self, w: u64, h: u64, detail: Detail) -> Result<u64, Error> {
        use Detail::*;
        use Profile::*;
        if detail == Medium && self != Gemini {
            return Err(Error::Unsupported);
        }
        match self {
            Gpt54 | Gpt55 | Gpt6 => gpt(self, w, h, detail),
            Claude | ClaudeHigh if detail == Auto => Ok(claude(w, h, self == ClaudeHigh)),
            Gemini25 if matches!(detail, Auto | Low | High) => Ok(if detail == Low || w <= 384 {
                258
            } else {
                w.div_ceil(768) * h.div_ceil(768) * 258
            }),
            Gemini => Ok(grid(
                w,
                h,
                match detail {
                    Low => 280,
                    Medium => 560,
                    High | Auto => 1120,
                    Original => 2240,
                },
            )),
            Gemma4 | GemmaConformer | GemmaUnified => Ok(2 + grid(
                w,
                h,
                match detail {
                    Low => 70,
                    Auto => 280,
                    High => 560,
                    Original => 1120,
                    Medium => return Err(Error::Unsupported),
                },
            )),
            Llama4 if detail == Auto => Ok(llama(w, h)),
            Qwen if detail == Auto => qwen(w, h),
            _ => Err(Error::Unsupported),
        }
    }
}

fn sides(w: u32, h: u32) -> Result<(u64, u64), Error> {
    if w == 0 || h == 0 {
        return Err(Error::Invalid);
    }
    Ok((u64::from(w.max(h)), u64::from(w.min(h))))
}

fn per_second(n: u64, rate: u32, cost: u64) -> Result<u64, Error> {
    u64::try_from((u128::from(n) * u128::from(cost)).div_ceil(u128::from(rate)))
        .map_err(|_| Error::Overflow)
}

fn grid(w: u64, h: u64, cap: u64) -> u64 {
    // Round down each side separately. An extreme panorama gets a single row.
    let rows = (cap * h / w).isqrt();
    if rows == 0 {
        cap
    } else {
        rows * (cap * w / h).isqrt()
    }
}

fn gpt(profile: Profile, mut w: u64, mut h: u64, detail: Detail) -> Result<u64, Error> {
    use Detail::*;
    use Profile::*;
    let (edge, limit) = match (profile, detail) {
        (Gpt54, Low) => (2048, 6144),
        (_, Low) => (512, 0),
        (Gpt6, High) => (65535, 2500),
        (Gpt6, _) => (65535, 0),
        (Gpt55, Auto) | (_, Original) => (6000, 10000),
        _ => (2048, 2500),
    };
    if w > edge {
        h = ((h * edge + w / 2) / w).max(1);
        w = edge;
    }
    let mut cells = w.div_ceil(32) * h.div_ceil(32);
    if limit != 0 && cells > limit {
        let x = (limit * w / h).isqrt();
        let y = (limit * h / w).isqrt();
        // Set the more constrained side exactly. The other is first
        // truncated to pixels, then padded to the next whole patch.
        cells = if x * h <= y * w {
            x.max(1) * (32 * x * h / w).max(1).div_ceil(32)
        } else {
            y.max(1) * (32 * y * w / h).max(1).div_ceil(32)
        };
    }
    if cells > 30000 {
        return Err(Error::Invalid);
    }
    Ok((cells * 6).div_ceil(5))
}

fn claude(w: u64, h: u64, high: bool) -> u64 {
    let (edge, limit) = if high { (2576, 4784) } else { (1568, 1568) };
    let aspect = w as f64 / h as f64;
    let cost = |n: u64| {
        // Positive, bounded ties-to-even rounding, usable in core.
        let r = n as f64 / aspect;
        let whole = r as u64;
        let frac = r - whole as f64;
        let m = whole + u64::from(frac > 0.5 || (frac == 0.5 && whole & 1 == 1));
        n.div_ceil(28) * m.max(1).div_ceil(28)
    };
    let mut hi = w.min(edge);
    let mut best = cost(hi);
    if best <= limit {
        return best;
    }
    let mut lo = 1;
    best = 1;
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        let count = cost(mid);
        if count <= limit {
            lo = mid;
            best = count;
        } else {
            hi = mid;
        }
    }
    best
}

fn llama(w: u64, h: u64) -> u64 {
    let mut tiles = w.div_ceil(336) * h.div_ceil(336);
    if tiles > 16 {
        // Landscape orientation. With at most 16 tiles, any grid with
        // >4 rows is dominated by 4x4. Compare exact scales times w*h.
        let scale = (16 * h)
            .min(w)
            .max((8 * h).min(2 * w))
            .max((5 * h).min(3 * w))
            .max(4 * h);
        tiles = scale.div_ceil(h) * scale.div_ceil(w);
    }
    147 + if tiles > 1 { 145 * tiles } else { 0 }
}

fn qwen(w: u64, h: u64) -> Result<u64, Error> {
    if w > 200 * h {
        return Err(Error::Invalid);
    }
    let nearest = |n: u64| (n + 15 + ((n >> 5) & 1)) >> 5;
    let cells = nearest(w) * nearest(h);
    let total = if cells < 64 {
        // ceil(sqrt(n / d)) without a floating point dependency.
        let up = |n: u64, d: u64| ((64 * n - 1) / d).isqrt() + 1;
        up(w, h) * up(h, w)
    } else if cells > 16384 {
        grid(w, h, 16384)
    } else {
        cells
    };
    Ok(total + 2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use Detail::*;
    use Part::*;
    use Profile::*;

    #[test]
    fn model_specific_rules() {
        let img = |width, height, detail| Image {
            width,
            height,
            detail,
        };
        for (w, h, t) in [(1024, 1024, 1229), (2048, 2048, 3000), (4096, 512, 2458)] {
            assert_eq!(Gpt6.count(img(w, h, High)).unwrap().image, t);
        }
        assert_eq!(Gemini.count(img(1280, 800, Medium)).unwrap().image, 522);
        assert_eq!(Llama4.count(img(1920, 1080, Auto)).unwrap().image, 2322);
        assert_eq!(Gemma4.count(img(2048, 2048, Auto)).unwrap().image, 258);
        assert_ne!(
            Gpt54.count(img(4096, 4096, Auto)),
            Gpt55.count(img(4096, 4096, Auto))
        );
        assert_eq!(Profile::new("o200k"), Err(Error::Unsupported));
        assert_eq!(Profile::new("universal"), Err(Error::Unsupported));
        assert_eq!(Profile::new("openai/GPT-5.4"), Ok(Gpt54));
        assert_eq!(Profile::new("anthropic/claude-opus-4-7"), Ok(ClaudeHigh));
        assert_eq!(Claude.count(img(100, 100, High)), Err(Error::Unsupported));
        assert_eq!(Gpt6.count(img(0, 60, Auto)), Err(Error::Invalid));
        assert_eq!(Qwen.count(img(201, 1, Auto)), Err(Error::Invalid));
        for (i, &name) in PROFILE_NAMES.iter().enumerate() {
            let p = Profile::from_index(i as u8).unwrap();
            assert_eq!(p.index() as usize, i);
            assert_eq!(p.name(), name);
        }
        assert_eq!(Profile::from_index(12), None);
    }

    #[test]
    fn timing_units_and_limits() {
        let clip = |millis, soundtrack| Video {
            width: 320,
            height: 176,
            detail: Auto,
            millis,
            soundtrack,
        };
        let s = Gemini.count(clip(10_000, false)).unwrap();
        let a = Gemini.count(clip(10_000, true)).unwrap();
        assert_eq!((s.video, s.audio, a.video, a.audio), (660, 0, 660, 250));
        assert_eq!(a.total().unwrap(), 910);
        assert_eq!(Gemini.count(clip(999, false)).unwrap().video, 66);
        assert_eq!(Gemini.count(clip(0, true)).unwrap(), Counts::default());
        let sample = |frames, rate| Audio { frames, rate };
        assert_eq!(
            GemmaConformer.count(sample(480001, 16000)).unwrap().audio,
            750
        );
        assert!(
            GemmaConformer
                .count(sample(480001, 16000))
                .unwrap()
                .clipped_audio
        );
        assert_eq!(
            GemmaUnified.count(sample(480001, 16000)),
            Err(Error::Invalid)
        );
        assert_eq!(Gemini.count(sample(u64::MAX, 1)), Err(Error::Overflow));
        assert_eq!(Gemini.count(sample(1, 0)), Err(Error::Invalid));
        assert_eq!(
            Counts {
                image: u64::MAX,
                ..Counts::default()
            }
            .plus(a),
            Err(Error::Overflow)
        );
        for m in [
            Gpt54, Gpt55, Gpt6, ClaudeHigh, Gemini25, Gemini, Gemma4, Llama4, Qwen,
        ] {
            let big = Image {
                width: u32::MAX,
                height: u32::MAX,
                detail: Auto,
            };
            assert!(m.count(big).is_ok() || m.count(big) == Err(Error::Invalid));
        }
    }
}
