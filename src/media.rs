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
    /// OpenAI GPT-4o / GPT-4.1 512px tile rules (85 base + 170/tile).
    Gpt4o = 12,
    /// OpenAI GPT-5 / GPT-5.1 512px tile rules (70 base + 140/tile).
    Gpt5 = 13,
    /// OpenAI o1 / o3 512px tile rules (75 base + 150/tile).
    O3 = 14,
    /// OpenAI GPT-5.2 image patch rules.
    Gpt52 = 15,
    /// OpenAI GPT-5.6 image patch rules.
    Gpt56 = 16,
}

/// Canonical profile names in stable C ABI index order (`0..17`).
pub const PROFILE_NAMES: [&str; 17] = [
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
    "gpt-4o",
    "gpt-5",
    "o3",
    "gpt-5.2",
    "gpt-5.6",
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

fn cmp_ascii_ci(key_lower: &str, input: &str) -> core::cmp::Ordering {
    let kb = key_lower.as_bytes();
    let ib = input.as_bytes();
    let len = kb.len().min(ib.len());
    let mut i = 0;
    while i < len {
        let ord = kb[i].cmp(&ib[i].to_ascii_lowercase());
        if ord != core::cmp::Ordering::Equal {
            return ord;
        }
        i += 1;
    }
    kb.len().cmp(&ib.len())
}

// Sorted strictly by lowercase bare model ID:
// (bare_lower, provider_prefix, require_prefix, profile)
const MEDIA_MODELS: &[(&str, &str, bool, Profile)] = {
    use Profile::*;
    &[
        ("claude-fable-5", "anthropic", false, ClaudeHigh),
        ("claude-fable-5-1", "anthropic", false, ClaudeHigh),
        ("claude-fable-5-2", "anthropic", false, ClaudeHigh),
        ("claude-haiku-4-5", "anthropic", false, Claude),
        ("claude-haiku-4-5-20251001", "anthropic", false, Claude),
        ("claude-haiku-5-5", "anthropic", false, ClaudeHigh),
        ("claude-opus-4-1", "anthropic", false, Claude),
        ("claude-opus-4-5", "anthropic", false, Claude),
        ("claude-opus-4-5-20251101", "anthropic", false, Claude),
        ("claude-opus-4-6", "anthropic", false, Claude),
        ("claude-opus-4-7", "anthropic", false, ClaudeHigh),
        ("claude-opus-4-8", "anthropic", false, ClaudeHigh),
        ("claude-opus-5", "anthropic", false, ClaudeHigh),
        ("claude-opus-5-5", "anthropic", false, ClaudeHigh),
        ("claude-sonnet-4-20250514", "anthropic", false, Claude),
        ("claude-sonnet-4-5", "anthropic", false, Claude),
        ("claude-sonnet-4-5-20250929", "anthropic", false, Claude),
        ("claude-sonnet-4-6", "anthropic", false, Claude),
        ("claude-sonnet-5", "anthropic", false, ClaudeHigh),
        ("claude-sonnet-5-5", "anthropic", false, ClaudeHigh),
        ("cosmos-reason2-32b", "nvidia", false, Qwen),
        ("embeddinggemma-2", "google", false, Gemma4),
        ("gemini-2.5-flash", "google", false, Gemini25),
        ("gemini-2.5-flash-lite", "google", false, Gemini25),
        ("gemini-2.5-pro", "google", false, Gemini25),
        ("gemini-3-flash-preview", "google", false, Gemini),
        ("gemini-3-pro-preview", "google", false, Gemini),
        ("gemini-3.1-flash-lite", "google", false, Gemini),
        ("gemini-3.1-pro-preview", "google", false, Gemini),
        (
            "gemini-3.1-pro-preview-customtools",
            "google",
            false,
            Gemini,
        ),
        ("gemini-3.5-flash", "google", false, Gemini),
        ("gemini-3.5-flash-lite", "google", false, Gemini),
        ("gemini-3.6-flash", "google", false, Gemini),
        ("gemini-3.7-flash", "google", false, Gemini),
        ("gemini-3.8-flash", "google", false, Gemini),
        ("gemini-4-argon", "google", false, Gemini),
        ("gemini-4-carbon", "google", false, Gemini),
        ("gemini-4-hydrogen", "google", false, Gemini),
        ("gemini-4-neon", "google", false, Gemini),
        ("gemini-flash-latest", "google", false, Gemini25),
        ("gemini-flash-lite-latest", "google", false, Gemini25),
        ("gemini-pro-latest", "google", false, Gemini25),
        ("gemma-4-12b-it", "google", false, GemmaUnified),
        ("gemma-4-26b-a4b-it", "google", false, Gemma4),
        ("gemma-4-31b-it", "google", false, Gemma4),
        ("gemma-4-e2b-it", "google", false, GemmaConformer),
        ("gemma-4-e4b-it", "google", false, GemmaConformer),
        (
            "gemma-sea-lion-v5-e2b",
            "aisingapore",
            false,
            GemmaConformer,
        ),
        ("gpt-4.1", "openai", false, Gpt4o),
        ("gpt-4o", "openai", false, Gpt4o),
        ("gpt-4o-2024-08-06", "openai", false, Gpt4o),
        ("gpt-4o-2024-11-20", "openai", false, Gpt4o),
        ("gpt-5", "openai", false, Gpt5),
        ("gpt-5-pro", "openai", false, Gpt5),
        ("gpt-5.1", "openai", false, Gpt5),
        ("gpt-5.2", "openai", false, Gpt52),
        ("gpt-5.2-pro", "openai", false, Gpt52),
        ("gpt-5.3-codex", "openai", false, Gpt54),
        ("gpt-5.4", "openai", false, Gpt54),
        ("gpt-5.4-mini", "openai", false, Gpt54),
        ("gpt-5.4-nano", "openai", false, Gpt54),
        ("gpt-5.4-pro", "openai", false, Gpt54),
        ("gpt-5.5", "openai", false, Gpt55),
        ("gpt-5.5-pro", "openai", false, Gpt55),
        ("gpt-5.6", "openai", false, Gpt56),
        ("gpt-5.6-luna", "openai", false, Gpt56),
        ("gpt-5.6-sol", "openai", false, Gpt56),
        ("gpt-5.6-terra", "openai", false, Gpt56),
        ("gpt-6-astra", "openai", false, Gpt6),
        ("gpt-6-astra-healthcare", "openai", false, Gpt6),
        ("gpt-6-luna", "openai", false, Gpt6),
        ("gpt-6-sol", "openai", false, Gpt6),
        ("gpt-6.1-sol", "openai", false, Gpt6),
        ("gpt-6.1-sol-healthcare", "openai", false, Gpt6),
        ("gpt-6.1-terra", "openai", false, Gpt6),
        ("gpt-6.2-astra", "openai", false, Gpt6),
        ("gpt-6.2-astra-healthcare", "openai", false, Gpt6),
        ("gpt-6.2-sol", "openai", false, Gpt6),
        ("gpt-6.2-sol-healthcare", "openai", false, Gpt6),
        ("gpt-6.3-astra", "openai", false, Gpt6),
        (
            "llama-4-maverick-17b-128e-instruct",
            "meta-llama",
            false,
            Llama4,
        ),
        (
            "llama-4-scout-17b-16e-instruct",
            "meta-llama",
            false,
            Llama4,
        ),
        ("meta.llama4-maverick-17b-instruct-v1:0", "", false, Llama4),
        ("meta.llama4-scout-17b-instruct-v1:0", "", false, Llama4),
        ("o1", "openai", false, O3),
        ("o3", "openai", false, O3),
        ("o3-pro", "openai", false, O3),
        ("qwen-sea-lion-v5-27b", "aisingapore", false, Qwen),
        (
            "qwen-sea-lion-v5-397b-a17b-plus",
            "aisingapore",
            false,
            Qwen,
        ),
        ("qwen-sea-lion-v5-9b", "aisingapore", false, Qwen),
        ("qwen3-vl-30b-a3b", "qwen", false, Qwen),
        ("qwen3-vl-plus", "qwen", false, Qwen),
        ("qwen3.5-0.8b", "qwen", false, Qwen),
        ("qwen3.5-27b", "qwen", true, Qwen),
        ("qwen3.5-2b", "qwen", false, Qwen),
        ("qwen3.5-35b-a3b", "qwen", true, Qwen),
        ("qwen3.5-397b-a17b", "qwen", true, Qwen),
        ("qwen3.5-4b", "qwen", false, Qwen),
        ("qwen3.5-9b", "qwen", false, Qwen),
        ("qwen3.8-27b", "qwen", false, Qwen),
        ("qwen3.8-flash-next", "qwen", false, Qwen),
        ("qwen4-35b-a3b", "qwen", false, Qwen),
    ]
};

impl Profile {
    /// Stable zero-based C ABI profile index (`0..17`).
    pub const fn index(self) -> u8 {
        self as u8
    }

    /// Look up a media profile from its stable C ABI index (`0..17`).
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
            12 => Gpt4o,
            13 => Gpt5,
            14 => O3,
            15 => Gpt52,
            16 => Gpt56,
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
        let (org, bare) = match id.split_once('/') {
            Some((prefix, rest)) => (Some(prefix), rest),
            None => (None, id),
        };
        let idx = MEDIA_MODELS
            .binary_search_by(|&(key, _, _, _)| cmp_ascii_ci(key, bare))
            .map_err(|_| Error::Unsupported)?;
        let (_, provider, require_prefix, profile) = MEDIA_MODELS[idx];
        match org {
            Some(prefix) if !provider.is_empty() && prefix.eq_ignore_ascii_case(provider) => {
                Ok(profile)
            }
            None if !require_prefix => Ok(profile),
            _ => Err(Error::Unsupported),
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
            Gpt52 | Gpt54 | Gpt55 | Gpt56 | Gpt6 => gpt(self, w, h, detail),
            Gpt4o => openai_tiled(w, h, detail, 85, 170),
            Gpt5 => openai_tiled(w, h, detail, 70, 140),
            O3 => openai_tiled(w, h, detail, 75, 150),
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

fn openai_tiled(w: u64, h: u64, detail: Detail, base: u64, tile: u64) -> Result<u64, Error> {
    match detail {
        Detail::Low => Ok(base),
        Detail::Original | Detail::Medium => Err(Error::Unsupported),
        Detail::Auto | Detail::High => {
            let tiles = if w <= 2048 && h <= 768 {
                w.div_ceil(512) * h.div_ceil(512)
            } else if 768 * w >= 2048 * h {
                4 * (2048 * h / w).max(1).div_ceil(512)
            } else {
                (768 * w / h).div_ceil(512) * 2
            };
            Ok(base + tile * tiles)
        }
    }
}

fn gpt(profile: Profile, mut w: u64, mut h: u64, detail: Detail) -> Result<u64, Error> {
    use Detail::*;
    use Profile::*;
    let (edge, limit) = match (profile, detail) {
        (Gpt52, Original) => return Err(Error::Unsupported),
        (Gpt52, _) | (Gpt54, Low) => (2048, 6144),
        (Gpt54, Original) | (Gpt55, Original | Auto) => (6000, 10000),
        (Gpt6 | Gpt56, Original | Auto) => (65535, 0),
        (_, Low) => (512, 0),
        (Gpt6, High) => (65535, 2500),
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
        assert_eq!(Profile::from_index(17), None);
        // Verify sorted lowercase table invariant and key OpenAI tile / patch rules.
        for pair in MEDIA_MODELS.windows(2) {
            assert!(pair[0].0 < pair[1].0, "unsorted MEDIA_MODELS: {:?}", pair);
            assert!(pair[0].0.bytes().all(|b| !b.is_ascii_uppercase()));
        }
        assert_eq!(Profile::new("gpt-4o"), Ok(Gpt4o));
        assert_eq!(Profile::new("openai/gpt-4.1"), Ok(Gpt4o));
        assert_eq!(Profile::new("anthropic/gpt-4o"), Err(Error::Unsupported));
        assert_eq!(Gpt4o.count(img(1024, 1024, High)).unwrap().image, 765);
        assert_eq!(Gpt4o.count(img(2048, 4096, High)).unwrap().image, 1105);
        assert_eq!(Gpt4o.count(img(4096, 8192, Low)).unwrap().image, 85);
        assert_eq!(
            Gpt4o.count(img(1024, 1024, Original)),
            Err(Error::Unsupported)
        );
        assert_eq!(Profile::new("gpt-5"), Ok(Gpt5));
        assert_eq!(Gpt5.count(img(1024, 1024, Auto)).unwrap().image, 630);
        assert_eq!(Gpt5.count(img(1024, 1024, Low)).unwrap().image, 70);
        assert_eq!(Profile::new("o3"), Ok(O3));
        assert_eq!(O3.count(img(1024, 1024, High)).unwrap().image, 675);
        assert_eq!(O3.count(img(1024, 1024, Low)).unwrap().image, 75);
        assert_eq!(Profile::new("gpt-5.2"), Ok(Gpt52));
        assert_eq!(Gpt52.count(img(1024, 1024, Auto)).unwrap().image, 1229);
        assert_eq!(
            Gpt52.count(img(1024, 1024, Original)),
            Err(Error::Unsupported)
        );
        assert_eq!(Profile::new("gpt-5.6-sol"), Ok(Gpt56));
        assert_eq!(Gpt56.count(img(4096, 4096, Auto)).unwrap().image, 19661);
        assert_eq!(Gpt56.count(img(4096, 4096, High)).unwrap().image, 3000);
        // Hosted DashScope Qwen3.5 bare IDs must NOT collide with HF qwen_vl32 artifacts.
        assert_eq!(Profile::new("Qwen/Qwen3.5-27B"), Ok(Qwen));
        assert_eq!(Profile::new("qwen3.5-27b"), Err(Error::Unsupported));
        // Bedrock Llama 4 IDs resolve without a slash prefix.
        assert_eq!(Profile::new("gpt-6.3-astra"), Ok(Gpt6));
        assert_eq!(Profile::new("openai/gpt-6.3-astra"), Ok(Gpt6));
        assert_eq!(
            Profile::new("meta.llama4-scout-17b-instruct-v1:0"),
            Ok(Llama4)
        );
    }

    #[test]
    fn exhaustive_boundary_matrix_never_panics_or_overflows() {
        let details = [Auto, Low, Medium, High, Original];
        let dims = [
            (0, 0),
            (0, 1),
            (1, 0),
            (1, 1),
            (1, u32::MAX),
            (u32::MAX, 1),
            (u32::MAX, u32::MAX),
            (65535, 65535),
            (65536, 65536),
            (200, 1),
            (201, 1),
        ];
        for idx in 0..PROFILE_NAMES.len() as u8 {
            let p = Profile::from_index(idx).unwrap();
            for &detail in &details {
                for &(width, height) in &dims {
                    if let Ok(c) = p.count(Image {
                        width,
                        height,
                        detail,
                    }) {
                        assert!(c.total().is_ok());
                    }
                }
                for &millis in &[0u64, 1, 999, 1000, 1001, u64::MAX] {
                    for soundtrack in [false, true] {
                        if let Ok(c) = p.count(Video {
                            width: 1920,
                            height: 1080,
                            detail,
                            millis,
                            soundtrack,
                        }) {
                            assert!(c.total().is_ok());
                        }
                    }
                }
            }
            for &(frames, rate) in &[
                (0u64, 0u32),
                (0, 16_000),
                (1, 16_000),
                (160, 16_000),
                (161, 16_000),
                (480_000, 16_000),
                (480_001, 16_000),
                (u64::MAX, 1),
                (u64::MAX, u32::MAX),
            ] {
                if let Ok(c) = p.count(Audio { frames, rate }) {
                    assert!(c.total().is_ok());
                }
            }
        }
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
            Gpt54, Gpt55, Gpt6, ClaudeHigh, Gemini25, Gemini, Gemma4, Llama4, Qwen, Gpt4o, Gpt5,
            O3, Gpt52, Gpt56,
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
