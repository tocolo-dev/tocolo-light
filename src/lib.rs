//! Fast offline, `#![no_std]` token estimates for UTF-8 text.
//!
//! By default (`feature = "v3"`), the crate root exposes the unified all-26
//! (+ model-agnostic `Profile::Universal`) estimator, streaming counters, and
//! associative fragments. The legacy first-generation engine remains available
//! under [`v1`] (and is the only engine compiled under `--no-default-features`).
//! Use [`v1::Estimate`] for v1 results even if you disable default features.
//! A second dependency enabling v3 changes the default type parameters of [`Estimate`].
//!
//! ```
//! # #[cfg(feature = "v3")] {
//! use tocolo_light::{Estimator, Mode, tokens};
//!
//! // Zero-argument model-agnostic drop-in replacement for chars / 4:
//! assert!(tokens("hello world") >= 2);
//!
//! // Model-aware estimation (accepts full IDs or simple shorthands):
//! let counter = Estimator::new("gpt-4o")?;
//! let count = counter.estimate("hello world");
//! assert_eq!(count.tokens, 2);
//! assert_eq!(count.quality, "estimate");
//! assert_eq!(counter.with_mode(Mode::Full).tokens(""), 0);
//! # }
//! # Ok::<(), tocolo_light::UnknownModel>(())
//! ```
//!
//! All modes are approximate. A small or unusual region can be missed by
//! sampling. Use a real tokenizer for strict context limits or token spans.
#![no_std]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod catalog;
pub mod chat;
mod density;
#[cfg(target_arch = "wasm32")]
mod groups;
pub mod media;
#[cfg(target_arch = "wasm32")]
mod pairs;
#[cfg(any(feature = "v3", feature = "universal-only"))]
mod runs;
mod sample;
mod scan;
#[cfg(any(feature = "v3", feature = "universal-only"))]
pub mod v3;
#[cfg(target_arch = "wasm32")]
mod weights;

pub use crate::chat::{CHAT_METHOD, ChatOverhead, Message, TOOL_METHOD, Tool, ToolOverhead};
#[cfg(any(feature = "v3", feature = "universal-only"))]
pub use crate::chat::{ChatEstimate, FitPlan};
#[cfg(any(feature = "v3", feature = "universal-only"))]
pub use crate::v3::{
    AVERAGED_METHOD, ByteStream, ChunkOptions, Chunks, ChunksWith, Estimator, Fragment, JoinError,
    METHOD, Mode, Profile, SplitBoundary, Stream, TokenRange, UNIVERSAL_INDEX, Utf8StreamError,
    estimate, tokens, tokens_batch_into, tokens_range, tokens_range_batch_into,
    tokens_range_with_mode,
};

use core::fmt;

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

    /// Resolve a model identifier flexibly by trimming ASCII whitespace,
    /// trying an exact [`Self::resolve`] match first, and then applying
    /// provider/family prefix heuristics for newer snapshots or variants.
    ///
    /// Returns `None` for empty, non-ASCII, control-character, unrecognized,
    /// or contradictory provider/model identifiers (e.g. `"anthropic/gpt-4o"`).
    pub fn resolve_loose(name: &str) -> Option<Self> {
        let s = name.trim_ascii();
        if s.is_empty() || !s.bytes().all(|b| (0x20..0x7f).contains(&b)) {
            return None;
        }
        if let Ok(exact) = Self::resolve(s) {
            return Some(exact);
        }
        let (provider, stem) = if let Some((prefix, rest)) = s.rsplit_once('/') {
            let prov = prefix.rsplit_once('/').map_or(prefix, |(_, p)| p);
            (prov, rest)
        } else {
            let dotted = strip_bedrock_region(s);
            if let Some((prefix, rest)) = dotted.split_once('.')
                && provider_group(prefix).is_some()
            {
                (prefix, rest)
            } else {
                ("", s)
            }
        };
        if stem.is_empty() {
            return None;
        }
        let (fam, stem_group) = match match_stem_loose(stem) {
            Some(hit) => hit,
            None if provider_group(provider) == Some(5)
                && starts_with_ci(stem, "r1-distill-llama") =>
            {
                (Self(7), 5) // llama3 tokenizer, Bedrock/provider-qualified DeepSeek distill
            }
            None if provider_group(provider) == Some(5)
                && starts_with_ci(stem, "r1-distill-qwen") =>
            {
                (Self(9), 5) // qwen3 tokenizer, Bedrock/provider-qualified DeepSeek distill
            }
            None if provider_group(provider) == Some(5)
                && (has_token_prefix_ci(stem, "r1")
                    || has_token_prefix_ci(stem, "v3")
                    || has_token_prefix_ci(stem, "v4")) =>
            {
                (Self(12), 5) // Bedrock/provider-qualified DeepSeek (e.g. us.deepseek.r1-v1:0)
            }
            None => return None,
        };
        if let Some(pg) = provider_group(provider)
            && pg != stem_group
        {
            return None;
        }
        Some(fam)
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

/// A raw-text estimate. This excludes all request framing, tools and media.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Estimate<M = Mode, F = Profile> {
    /// Estimated number of tokens. Zero for empty text.
    pub tokens: u64,
    /// Always `"estimate"`.
    pub quality: &'static str,
    /// Stable scoring method identifier.
    pub method: &'static str,
    /// Selected profile, after alias resolution.
    pub family: F,
    /// Selected work budget.
    pub mode: M,
    /// Number of bytes scored, excluding boundary checks and lookbehind.
    pub sampled_bytes: usize,
    /// Size of the input in UTF-8 bytes.
    pub total_bytes: usize,
}

/// A raw-text estimate. This excludes all request framing, tools and media.
#[cfg(not(any(feature = "v3", feature = "universal-only")))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Estimate<M = v1::Mode, F = Family> {
    /// Estimated number of tokens. Zero for empty text.
    pub tokens: u64,
    /// Always `"estimate"`.
    pub quality: &'static str,
    /// Stable scoring method identifier.
    pub method: &'static str,
    /// Selected profile, after alias resolution.
    pub family: F,
    /// Selected work budget.
    pub mode: M,
    /// Number of bytes scored, excluding boundary checks and lookbehind.
    pub sampled_bytes: usize,
    /// Size of the input in UTF-8 bytes.
    pub total_bytes: usize,
}

impl<M: Copy, F: Copy> Estimate<M, F> {
    /// Whether some of the payload was skipped.
    pub const fn sampled(self) -> bool {
        self.sampled_bytes < self.total_bytes
    }
}

/// Legacy first-generation (`tocolo-light-v1`) estimator preserved for ABI v1
/// compatibility and ultra-slim `--no-default-features` builds (`~348 KiB` WASM).
pub mod v1 {
    use crate::{Family, UnknownModel, sample};

    /// Version of the first-generation scoring method, independent of the crate version.
    pub const METHOD: &str = "tocolo-light-v1";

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

    /// A first-generation raw-text estimate.
    pub type Estimate = crate::Estimate<Mode, Family>;

    /// Stateless, allocation-free v1 estimator safe to share between threads.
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

    /// Estimate raw text with the default `o200k` profile and v1 balanced sampling.
    pub fn estimate(text: &str) -> Estimate {
        Estimator::default().estimate(text)
    }
}

#[inline]
fn starts_with_ci(s: &str, prefix: &str) -> bool {
    let sb = s.as_bytes();
    let pb = prefix.as_bytes();
    sb.len() >= pb.len() && sb[..pb.len()].eq_ignore_ascii_case(pb)
}

#[inline]
fn has_token_prefix_ci(s: &str, prefix: &str) -> bool {
    starts_with_ci(s, prefix)
        && matches!(
            s.as_bytes().get(prefix.len()),
            None | Some(b'-' | b'.' | b'_' | b':')
        )
}

fn strip_bedrock_region(s: &str) -> &str {
    if let Some((region, rest)) = s.split_once('.')
        && (region.eq_ignore_ascii_case("us")
            || region.eq_ignore_ascii_case("eu")
            || region.eq_ignore_ascii_case("ap")
            || region.eq_ignore_ascii_case("ca")
            || region.eq_ignore_ascii_case("sa")
            || region.eq_ignore_ascii_case("me")
            || region.eq_ignore_ascii_case("af")
            || region.eq_ignore_ascii_case("global"))
    {
        rest
    } else {
        s
    }
}

fn provider_group(provider: &str) -> Option<u8> {
    if provider.eq_ignore_ascii_case("openai") {
        Some(0)
    } else if provider.eq_ignore_ascii_case("anthropic") {
        Some(1)
    } else if provider.eq_ignore_ascii_case("google") {
        Some(2)
    } else if provider.eq_ignore_ascii_case("meta")
        || provider.eq_ignore_ascii_case("meta-llama")
        || provider.eq_ignore_ascii_case("meta-models")
    {
        Some(3)
    } else if provider.eq_ignore_ascii_case("qwen") {
        Some(4)
    } else if provider.eq_ignore_ascii_case("deepseek")
        || provider.eq_ignore_ascii_case("deepseek-ai")
    {
        Some(5)
    } else if provider.eq_ignore_ascii_case("mistral") || provider.eq_ignore_ascii_case("mistralai")
    {
        Some(6)
    } else if provider.eq_ignore_ascii_case("moonshot")
        || provider.eq_ignore_ascii_case("moonshotai")
    {
        Some(7)
    } else if provider.eq_ignore_ascii_case("zai-org")
        || provider.eq_ignore_ascii_case("zhipu")
        || provider.eq_ignore_ascii_case("thudm")
    {
        Some(8)
    } else if provider.eq_ignore_ascii_case("xai") || provider.eq_ignore_ascii_case("x-ai") {
        Some(9)
    } else if provider.eq_ignore_ascii_case("minimax") || provider.eq_ignore_ascii_case("minimaxai")
    {
        Some(10)
    } else if provider.eq_ignore_ascii_case("cohere")
        || provider.eq_ignore_ascii_case("cohereforai")
        || provider.eq_ignore_ascii_case("coherelabs")
    {
        Some(11)
    } else {
        None
    }
}

fn match_stem_loose(stem: &str) -> Option<(Family, u8)> {
    // Provider groups match provider_group() above (0..=11).
    let (id, group) = if starts_with_ci(stem, "gpt-4o") || starts_with_ci(stem, "gpt-4.") {
        (0, 0) // o200k
    } else if starts_with_ci(stem, "cl100k")
        || starts_with_ci(stem, "gpt-3")
        || starts_with_ci(stem, "gpt-4")
        || starts_with_ci(stem, "text-embedding")
    {
        (1, 0) // cl100k
    } else if starts_with_ci(stem, "o200k")
        || starts_with_ci(stem, "gpt")
        || starts_with_ci(stem, "chatgpt")
        || starts_with_ci(stem, "codex")
        || has_token_prefix_ci(stem, "o1")
        || has_token_prefix_ci(stem, "o3")
        || has_token_prefix_ci(stem, "o4")
        || has_token_prefix_ci(stem, "o5")
    {
        (0, 0) // o200k
    } else if starts_with_ci(stem, "claude-opus-4-7")
        || starts_with_ci(stem, "claude-opus-4-8")
        || starts_with_ci(stem, "claude-opus-4-9")
        || starts_with_ci(stem, "claude-opus-4.7")
        || starts_with_ci(stem, "claude-opus-4.8")
        || starts_with_ci(stem, "claude-opus-4.9")
    {
        (3, 1) // claude-modern
    } else if starts_with_ci(stem, "claude-3")
        || starts_with_ci(stem, "claude-2")
        || starts_with_ci(stem, "claude-instant")
        || starts_with_ci(stem, "claude-sonnet-4")
        || starts_with_ci(stem, "claude-haiku-4")
        || starts_with_ci(stem, "claude-opus-4")
    {
        (2, 1) // claude-legacy
    } else if starts_with_ci(stem, "claude") {
        (3, 1) // claude-modern
    } else if starts_with_ci(stem, "gemini-embedding") {
        (24, 2) // gemma2
    } else if starts_with_ci(stem, "gemini-3.1-pro")
        || starts_with_ci(stem, "gemini-3.1-flash-lite")
        || starts_with_ci(stem, "gemini-3.5")
    {
        (5, 2) // gemma4
    } else if starts_with_ci(stem, "gemini-1")
        || starts_with_ci(stem, "gemini-2")
        || starts_with_ci(stem, "gemini-3")
        || starts_with_ci(stem, "gemini-live-2")
    {
        (4, 2) // gemma3
    } else if starts_with_ci(stem, "gemini") {
        (6, 2) // gemini4
    } else if starts_with_ci(stem, "gemma-2") || starts_with_ci(stem, "gemma2") {
        (24, 2) // gemma2
    } else if starts_with_ci(stem, "gemma-3") || starts_with_ci(stem, "gemma3") {
        (4, 2) // gemma3
    } else if starts_with_ci(stem, "gemma") || starts_with_ci(stem, "embeddinggemma") {
        (5, 2) // gemma4
    } else if starts_with_ci(stem, "llama-3") || starts_with_ci(stem, "llama3") {
        (7, 3) // llama3
    } else if starts_with_ci(stem, "llama") || starts_with_ci(stem, "muse-") {
        (8, 3) // llama4
    } else if starts_with_ci(stem, "qwen3.5")
        || starts_with_ci(stem, "qwen-3.5")
        || starts_with_ci(stem, "qwen3.6")
        || starts_with_ci(stem, "qwen-3.6")
        || starts_with_ci(stem, "qwen3.7")
        || starts_with_ci(stem, "qwen-3.7")
        || starts_with_ci(stem, "qwen3.8")
        || starts_with_ci(stem, "qwen-3.8")
    {
        (10, 4) // qwen3.5
    } else if starts_with_ci(stem, "qwen2")
        || starts_with_ci(stem, "qwen-2")
        || starts_with_ci(stem, "qwen3")
        || starts_with_ci(stem, "qwen-3")
        || starts_with_ci(stem, "qwq")
    {
        (9, 4) // qwen3
    } else if starts_with_ci(stem, "qwen") {
        (11, 4) // qwen4
    } else if starts_with_ci(stem, "deepseek-r1-distill-llama") {
        (7, 5) // llama3 tokenizer, published under deepseek-ai
    } else if starts_with_ci(stem, "deepseek-r1-distill-qwen") {
        (9, 5) // qwen3 tokenizer, published under deepseek-ai
    } else if starts_with_ci(stem, "deepseek") {
        (12, 5) // deepseek
    } else if starts_with_ci(stem, "mistral-large") {
        (21, 6) // mistral-large
    } else if starts_with_ci(stem, "mistral-small-3.1") {
        (25, 6) // mistral-small-3.1
    } else if starts_with_ci(stem, "mixtral") || starts_with_ci(stem, "mistral-7b") {
        (13, 6) // mistral-legacy
    } else if starts_with_ci(stem, "mistral")
        || starts_with_ci(stem, "ministral")
        || starts_with_ci(stem, "codestral")
        || starts_with_ci(stem, "devstral")
        || starts_with_ci(stem, "pixtral")
        || starts_with_ci(stem, "magistral")
        || starts_with_ci(stem, "voxtral")
    {
        (14, 6) // mistral
    } else if starts_with_ci(stem, "kimi") || starts_with_ci(stem, "moonshot") {
        (15, 7) // kimi
    } else if starts_with_ci(stem, "glm-4") || starts_with_ci(stem, "glm4") {
        (22, 8) // glm4
    } else if starts_with_ci(stem, "glm") {
        (16, 8) // glm5
    } else if starts_with_ci(stem, "grok-2")
        || starts_with_ci(stem, "grok-3")
        || starts_with_ci(stem, "grok-4.0")
        || starts_with_ci(stem, "grok-4.1")
        || starts_with_ci(stem, "grok-4.2")
        || starts_with_ci(stem, "grok-4.3")
        || starts_with_ci(stem, "grok-4-")
    {
        (23, 9) // grok-early
    } else if starts_with_ci(stem, "grok") {
        (17, 9) // grok
    } else if starts_with_ci(stem, "minimax") {
        (18, 10) // minimax
    } else if starts_with_ci(stem, "command-a-plus") || starts_with_ci(stem, "c4ai-command-a-plus")
    {
        (20, 11) // command-a-plus
    } else if starts_with_ci(stem, "command-a")
        || starts_with_ci(stem, "command-r")
        || starts_with_ci(stem, "c4ai-command-a")
        || starts_with_ci(stem, "c4ai-command-r")
        || starts_with_ci(stem, "c4ai-aya")
    {
        (19, 11) // command-a
    } else if starts_with_ci(stem, "command") {
        (20, 11) // command-a-plus
    } else {
        return None;
    };
    Some((Family(id), group))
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
