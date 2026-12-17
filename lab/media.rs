//! Experimental estimates for media contributions to an input sequence.
//! Only metadata enters this module. No decoding, chat framing or billing.
#![forbid(unsafe_code)]

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Detail {
    Auto,
    Low,
    Medium,
    High,
    Original,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Profile {
    Gpt54,
    Gpt55,
    Gpt6,
    Claude,
    ClaudeHigh,
    Gemini25,
    Gemini,
    Gemma4,
    GemmaConformer,
    GemmaUnified,
    Llama4,
    Qwen,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Part {
    Image {
        width: u32,
        height: u32,
        detail: Detail,
    },
    Audio {
        frames: u64,
        rate: u32,
    },
    /// One visual sample per whole second, with at least one for a nonempty clip.
    Video {
        width: u32,
        height: u32,
        detail: Detail,
        millis: u64,
        soundtrack: bool,
    },
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Counts {
    pub image: u64,
    pub audio: u64,
    pub video: u64,
    /// The Gemma conformer only sees the first 30 seconds.
    pub clipped_audio: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    Unsupported,
    Invalid,
    Overflow,
}

impl Counts {
    pub fn total(self) -> Result<u64, Error> {
        self.image
            .checked_add(self.audio)
            .and_then(|v| v.checked_add(self.video))
            .ok_or(Error::Overflow)
    }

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

impl Profile {
    pub fn new(id: &str) -> Result<Self, Error> {
        use Profile::*;
        // A text tokenizer may correspond to several different media rules.
        // Never resolve a family name or an unknown ID to a default here.
        Ok(match id {
            "gpt-5.4" => Gpt54,
            "gpt-5.5" => Gpt55,
            "gpt-6-astra" => Gpt6,
            "claude-sonnet-4-6" => Claude,
            "claude-opus-4-7" | "claude-sonnet-5-5" => ClaudeHigh,
            "gemini-2.5-flash" => Gemini25,
            "gemini-3-flash-preview"
            | "gemini-3.5-flash"
            | "gemini-4-argon"
            | "gemini-4-hydrogen" => Gemini,
            "google/gemma-4-31B-it" => Gemma4,
            "google/gemma-4-E2B-it" | "google/gemma-4-E4B-it" => GemmaConformer,
            "google/gemma-4-12B-it" => GemmaUnified,
            "meta-llama/Llama-4-Scout-17B-16E-Instruct" => Llama4,
            "Qwen/Qwen3.5-9B" | "Qwen/Qwen4-35B-A3B" => Qwen,
            _ => return Err(Error::Unsupported),
        })
    }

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
        assert_eq!(Claude.count(img(100, 100, High)), Err(Error::Unsupported));
        assert_eq!(Gpt6.count(img(0, 60, Auto)), Err(Error::Invalid));
        assert_eq!(Qwen.count(img(201, 1, Auto)), Err(Error::Invalid));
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
