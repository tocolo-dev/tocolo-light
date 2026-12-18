//! Model-aware token estimates for UTF-8 text.
//!
//! ```
//! use tocolo_light::{Estimator, Mode};
//! let counter = Estimator::new("gpt-4o")?;
//! let count = counter.estimate("hello world");
//! assert_eq!(count.tokens, 2);
//! assert_eq!(count.quality, "estimate");
//! assert_eq!(counter.with_mode(Mode::Full).tokens(""), 0);
//! # Ok::<(), tocolo_light::UnknownModel>(())
//! ```
//!
//! All modes are approximate. A small or unusual region can be missed by
//! sampling. Use a real tokenizer for strict context limits or token spans.
#![no_std]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod catalog;
mod density;
#[cfg(any(feature = "v2", feature = "v3"))]
mod runs;
mod sample;
mod scan;
#[cfg(feature = "v2")]
pub mod v2;
#[cfg(feature = "v3")]
pub mod v3;

use core::fmt;

/// Version of the scoring method, independent of the crate version.
pub const METHOD: &str = "tocolo-light-v1";

/// A model ID or family name was not in the finite routing table.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub struct UnknownModel;

impl fmt::Display for UnknownModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("unknown Tocolo Light model or family")
    }
}
impl core::error::Error for UnknownModel {}

/// A calibrated family. Resolve a name once and reuse the result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Family(u8);

impl Family {
    /// Canonical profile names in stable numerical order.
    pub const NAMES: &'static [&'static str] = &catalog::NAMES;

    /// Resolve a listed identifier. Only ASCII case is ignored.
    pub fn resolve(name: &str) -> Result<Self, UnknownModel> {
        catalog::ALIASES
            .binary_search_by(|(key, _)| {
                key.bytes()
                    .cmp(name.bytes().map(|b| b.to_ascii_lowercase()))
            })
            .map(|index| Self(catalog::ALIASES[index].1))
            .map_err(|_| UnknownModel)
    }

    /// The canonical profile name.
    pub const fn name(self) -> &'static str {
        catalog::NAMES[self.0 as usize]
    }

    /// Stable, zero-based profile number used in the C ABI.
    pub const fn index(self) -> u8 {
        self.0
    }

    /// Look up a profile number, rejecting unknown values.
    pub const fn from_index(index: u8) -> Option<Self> {
        if (index as usize) < catalog::NAMES.len() {
            Some(Self(index))
        } else {
            None
        }
    }
}

/// How much raw text to inspect. No mode loads a tokenizer.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Mode {
    /// Score up to 1,024 UTF-8 bytes, spread over 16 windows for long inputs.
    #[default]
    Balanced = 0,
    /// Score up to 256 bytes, spread over 8 windows for long inputs.
    Fast = 1,
    /// Apply the same heuristic to every byte. Still an estimate.
    Full = 2,
    /// Score 32 raw bytes in four blocks with a separate, lower-precision rule.
    /// At or below 32 bytes, use the full estimator.
    Tiny = 3,
}

impl Mode {
    /// Lowercase spelling used in the CLI and adapters.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Balanced => "balanced",
            Self::Fast => "fast",
            Self::Full => "full",
            Self::Tiny => "tiny",
        }
    }

    /// Maximum payload bytes scored, excluding boundary checks.
    pub const fn budget(self) -> Option<usize> {
        match self {
            Self::Balanced => Some(1024),
            Self::Fast => Some(256),
            Self::Full => None,
            Self::Tiny => Some(sample::TINY_BYTES),
        }
    }
}

/// A raw-text estimate. This excludes all request framing, tools and media.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Estimate<M = Mode> {
    /// Estimated number of tokens. Zero for empty text.
    pub tokens: u64,
    /// Always `"estimate"`.
    pub quality: &'static str,
    /// Stable scoring method identifier.
    pub method: &'static str,
    /// Selected profile, after alias resolution.
    pub family: Family,
    /// Selected work budget.
    pub mode: M,
    /// Number of bytes scored, excluding boundary checks and lookbehind.
    pub sampled_bytes: usize,
    /// Size of the input in UTF-8 bytes.
    pub total_bytes: usize,
}

impl<M: Copy> Estimate<M> {
    /// Whether some of the payload was skipped.
    pub const fn sampled(self) -> bool {
        self.sampled_bytes < self.total_bytes
    }
}

/// Stateless, allocation-free and safe to share between threads.
/// The default uses `o200k` and [`Mode::Balanced`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Estimator {
    family: Family,
    mode: Mode,
}

impl Estimator {
    /// Resolve a family or model ID. Unrecognized names never fall back.
    pub fn new(name: &str) -> Result<Self, UnknownModel> {
        Family::resolve(name).map(Self::from_family)
    }

    /// Construct an estimator from a previously resolved family.
    pub const fn from_family(family: Family) -> Self {
        Self {
            family,
            mode: Mode::Balanced,
        }
    }

    /// Return a copy with the specified sampling budget.
    #[must_use]
    pub const fn with_mode(self, mode: Mode) -> Self {
        Self { mode, ..self }
    }

    /// The resolved family.
    pub const fn family(self) -> Family {
        self.family
    }

    /// The current sampling mode.
    pub const fn mode(self) -> Mode {
        self.mode
    }

    /// Estimate tokens and report sampling metadata.
    pub fn estimate(self, text: &str) -> Estimate {
        let (tokens, sampled_bytes) = sample::count(text, self.family, self.mode);
        Estimate {
            tokens,
            sampled_bytes,
            total_bytes: text.len(),
            family: self.family,
            mode: self.mode,
            quality: "estimate",
            method: METHOD,
        }
    }

    /// Estimate tokens without retaining metadata.
    pub fn tokens(self, text: &str) -> u64 {
        self.estimate(text).tokens
    }
}

/// Estimate raw text with the default `o200k` profile and balanced sampling.
pub fn estimate(text: &str) -> Estimate {
    Estimator::default().estimate(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn catalog_is_consistent() {
        assert_eq!(density::OFFSETS.len(), Family::NAMES.len());
        assert!(
            catalog::ALIASES
                .windows(2)
                .all(|pair| pair[0].0 < pair[1].0)
        );
        for (name, id) in catalog::ALIASES {
            assert!(name.is_ascii());
            assert_eq!(
                Family::resolve(name).unwrap(),
                Family::from_index(*id).unwrap()
            );
        }
        for (i, name) in Family::NAMES.iter().enumerate() {
            assert_eq!(Family::resolve(name).unwrap().index() as usize, i);
        }
    }
}
