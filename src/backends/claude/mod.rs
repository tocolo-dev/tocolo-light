//! Token counting for the supported Claude models.
//!
//! Use the public Counter for an API shared with OpenAI encodings. This module
//! also exposes direct selection of Claude message profiles.
//!
//! The implementation and vocabulary are adapted from
//! [ctok](https://github.com/sanderland/ctok), licensed under the MIT License. The original license
//! text is included in `docs/licenses/ctok.txt`.

mod character;
mod compression;
mod constants;
mod engine;
mod model;
mod normalize;
mod properties;
mod stream;

#[cfg(test)]
mod test_cases;

use std::borrow::Cow;
use std::error::Error;
use std::fmt;

pub(super) use constants::is_ideographic_punctuation;
pub(crate) use engine::{ClaudeCache, may_cross_antml};
use model::{FamilyConfig, vocabulary};

/// Byte boundary of raw whitespace absorbed by a StripWhitespace frame.
/// Only ASCII can match, including the vertical tab omitted by is_ascii_whitespace.
pub(crate) fn trailing_whitespace_start(bytes: &[u8]) -> usize {
    bytes
        .iter()
        .rposition(|b| !matches!(b, b' ' | b'\t'..=b'\r'))
        .map_or(0, |i| i + 1)
}

/// Claude removes this reserved XML namespace before Unicode normalization.
/// Pure-byte equivalent of `(?i-u:<(/?)/?antml:(?:/?antml:)*)([^<>]) -> "<${1}${2}"`.
pub(super) fn strip_namespace(text: &str) -> Cow<'_, str> {
    let bytes = text.as_bytes();
    if memchr::memchr(b'<', bytes).is_none() || memchr::memchr(b':', bytes).is_none() {
        return Cow::Borrowed(text);
    }
    let mut out: Option<String> = None;
    let mut copied = 0usize;
    let mut pos = 0usize;
    while let Some(rel) = memchr::memchr(b'<', &bytes[pos..]) {
        let i = pos + rel;
        let mut p = i + 1;
        let leading_slash = bytes.get(p) == Some(&b'/');
        if leading_slash {
            p += 1;
        }
        if bytes.get(p) == Some(&b'/') {
            p += 1;
        }
        if p + 6 <= bytes.len() && bytes[p..p + 6].eq_ignore_ascii_case(b"antml:") {
            p += 6;
            loop {
                let q = if bytes.get(p) == Some(&b'/') {
                    p + 1
                } else {
                    p
                };
                if q + 6 <= bytes.len() && bytes[q..q + 6].eq_ignore_ascii_case(b"antml:") {
                    p = q + 6;
                } else {
                    break;
                }
            }
            if let Some(&next) = bytes.get(p)
                && next != b'<'
                && next != b'>'
            {
                let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
                buf.push_str(&text[copied..i]);
                buf.push('<');
                if leading_slash {
                    buf.push('/');
                }
                let ch_len = text[p..].chars().next().map_or(1, char::len_utf8);
                buf.push_str(&text[p..p + ch_len]);
                copied = p + ch_len;
                pos = copied;
                continue;
            }
        }
        pos = i + 1;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&text[copied..]);
            Cow::Owned(buf)
        }
        None => Cow::Borrowed(text),
    }
}

/// Claude message-framing and whitespace rules for a shared vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ClaudeVersion {
    /// Opus 4.7: eleven-token frame with trailing whitespace preserved.
    V4_7,
    /// Opus 4.8, Sonnet 5, and Fable 5: six-token frame with a newline tail.
    V4_8,
    /// Opus 5: six-token frame that absorbs raw trailing ASCII whitespace.
    V5,
    /// Fable 5.1: Opus 5 whitespace behavior with an eight-token frame.
    FableV5_1,
    /// Opus 5.5 and Sonnet 5.5: eight-token frame that absorbs raw trailing ASCII whitespace.
    V5_5,
}

impl ClaudeVersion {
    /// Resolve a supported model name, optionally followed by an eight-digit snapshot date.
    /// Unknown families and versions are rejected rather than assigned approximate rules.
    ///
    /// # Errors
    ///
    /// Returns [`ClaudeVersionError`] if the model name or its suffix is unsupported.
    pub fn for_model(model: &str) -> Result<Self, ClaudeVersionError> {
        let name = model
            .rsplit_once('-')
            .filter(|(_, suffix)| {
                suffix.len() == 8 && suffix.bytes().all(|byte| byte.is_ascii_digit())
            })
            .map_or(model, |(name, _)| name);
        match name {
            "claude-opus-4-7" => Ok(Self::V4_7),
            "claude-opus-4-8" | "claude-sonnet-5" | "claude-fable-5" => Ok(Self::V4_8),
            "claude-opus-5" => Ok(Self::V5),
            "claude-fable-5-1" => Ok(Self::FableV5_1),
            "claude-opus-5-5" | "claude-sonnet-5-5" => Ok(Self::V5_5),
            _ => Err(ClaudeVersionError::new(model)),
        }
    }

    /// Canonical profile name accepted by the upstream tokenizer.
    #[must_use]
    pub const fn encoding_name(self) -> &'static str {
        match self {
            Self::V4_7 => "claude_v4_7_r2",
            Self::V4_8 => "claude_v4_8_r2",
            Self::V5 => "claude_v5_r2",
            Self::FableV5_1 => "claude_fable_v5_1_r2",
            Self::V5_5 => "claude_v5_5_r2",
        }
    }
}

/// An unsupported Claude model name or snapshot suffix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClaudeVersionError {
    requested: String,
}

impl ClaudeVersionError {
    fn new(requested: &str) -> Self {
        Self {
            requested: requested.to_owned(),
        }
    }
}

impl fmt::Display for ClaudeVersionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "unsupported Claude model {:?}", self.requested)
    }
}

impl Error for ClaudeVersionError {}

/// A counter for one Claude message profile, sharing vocabulary tables across instances.
#[derive(Debug, Clone, Copy)]
pub struct ClaudeTokenizer {
    version: ClaudeVersion,
}

impl ClaudeTokenizer {
    /// Select a Claude message profile without loading its vocabulary yet.
    #[must_use]
    pub const fn new(version: ClaudeVersion) -> Self {
        Self { version }
    }

    pub(crate) const fn message_overhead(self) -> u64 {
        FamilyConfig::for_version(self.version).message_overhead as u64
    }

    pub(crate) fn content_count(self, text: &str) -> u64 {
        if text.is_empty() {
            return 0;
        }
        let config = FamilyConfig::for_version(self.version);
        engine::count(&strip_namespace(text), config, vocabulary())
    }

    pub(crate) fn absorbs_trailing_whitespace(self) -> bool {
        FamilyConfig::for_version(self.version).frame_tail == model::FrameTail::StripWhitespace
    }

    pub(crate) fn interior_count(self, text: &str) -> u64 {
        if text.is_empty() {
            return 0;
        }
        let config = FamilyConfig::for_version(self.version);
        engine::count_interior(&strip_namespace(text), config, vocabulary())
    }

    pub(crate) fn interior_count_with_cache<'a>(
        self,
        text: &'a str,
        cache: &mut ClaudeCache<'a>,
    ) -> u64 {
        if text.is_empty() {
            return 0;
        }
        let config = FamilyConfig::for_version(self.version);
        match strip_namespace(text) {
            Cow::Borrowed(stripped) => {
                engine::count_interior_with_cache(stripped, config, vocabulary(), cache)
            }
            Cow::Owned(stripped) => engine::count_interior(&stripped, config, vocabulary()),
        }
    }

    pub(crate) fn stream_chunk_count(self, text: &str, is_first: bool, is_last: bool) -> u64 {
        if text.is_empty() {
            return 0;
        }
        let config = FamilyConfig::for_version(self.version);
        engine::count_stream_chunk(
            &strip_namespace(text),
            config,
            vocabulary(),
            is_first,
            is_last,
        )
    }

    pub(crate) fn count_seam_segments_into(
        self,
        text: &str,
        seams: &[usize],
        base_idx: usize,
        dst: &mut [u64],
    ) {
        let mut cache = ClaudeCache::new();
        for (off, slot) in dst.iter_mut().enumerate() {
            let k = base_idx + off;
            let seg = &text[seams[k]..seams[k + 1]];
            *slot = if k == 0 {
                self.stream_chunk_count(seg, true, false)
            } else {
                self.interior_count_with_cache(seg, &mut cache)
            };
        }
    }

    #[inline]
    pub(crate) fn version_tag(self) -> usize {
        self.version as usize
    }

    #[inline]
    pub(crate) fn is_safe_seam(bytes: &[u8], pos: usize) -> bool {
        engine::is_safe_claude_seam(bytes, pos)
    }

    #[inline]
    pub(crate) fn is_absorbed_space_seam(bytes: &[u8], pos: usize) -> bool {
        engine::is_claude_absorbed_space_seam(bytes, pos)
    }

    /// Counts one user message, including the family-specific message frame.
    #[must_use]
    pub fn token_count(self, text: &str) -> u64 {
        self.content_count(text) + self.message_overhead()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_supported_model_families() {
        assert_eq!(
            ClaudeVersion::for_model("claude-opus-4-7-20260814"),
            Ok(ClaudeVersion::V4_7)
        );
        assert_eq!(
            ClaudeVersion::for_model("claude-sonnet-5"),
            Ok(ClaudeVersion::V4_8)
        );
        assert!(ClaudeVersion::for_model("claude-3-5-sonnet").is_err());
        for model in ["claude-opus-4-8", "claude-fable-5-20260904"] {
            assert_eq!(ClaudeVersion::for_model(model), Ok(ClaudeVersion::V4_8));
        }
        assert_eq!(
            ClaudeVersion::for_model("claude-opus-5"),
            Ok(ClaudeVersion::V5)
        );
        assert_eq!(
            ClaudeVersion::for_model("claude-fable-5-1-20260904"),
            Ok(ClaudeVersion::FableV5_1)
        );
        for model in [
            "claude-opus-5-5",
            "claude-sonnet-5-5",
            "claude-opus-5-5-20260921",
            "claude-sonnet-5-5-20260928",
        ] {
            assert_eq!(ClaudeVersion::for_model(model), Ok(ClaudeVersion::V5_5));
        }
        assert_eq!(
            ClaudeVersion::for_model("claude-opus-5-20260724"),
            Ok(ClaudeVersion::V5)
        );
        assert_eq!(
            ClaudeVersion::for_model("claude-sonnet-5-20260629"),
            Ok(ClaudeVersion::V4_8)
        );
        assert!(ClaudeVersion::for_model("claude-opus-4-20260904").is_err());
    }

    #[test]
    fn counts_both_supported_frames() {
        assert_eq!(
            ClaudeTokenizer::new(ClaudeVersion::V4_7).token_count("hello, world"),
            15
        );
        assert_eq!(
            ClaudeTokenizer::new(ClaudeVersion::V5).token_count("hello, world"),
            10
        );
    }

    #[test]
    fn counts_uppercase_characters_without_lowercase_mappings() {
        let ordinary = "ϒϓϔℂℇℋℌℍℐℑℒℕℙℚℛℜℝℤℨℬℭℰℱℳℾℿ";
        for character in ordinary.chars() {
            let text = character.to_string();
            assert_eq!(
                ClaudeTokenizer::new(ClaudeVersion::V4_7).token_count(&text),
                15
            );
            assert_eq!(
                ClaudeTokenizer::new(ClaudeVersion::V5).token_count(&text),
                10
            );
        }

        assert_eq!(
            ClaudeTokenizer::new(ClaudeVersion::V4_7).token_count("ⅅ"),
            16
        );
        assert_eq!(ClaudeTokenizer::new(ClaudeVersion::V5).token_count("ⅅ"), 11);
    }

    #[test]
    fn counts_confirmed_vocabulary_and_classification_updates() {
        let tokenizer = ClaudeTokenizer::new(ClaudeVersion::V4_7);
        for (text, expected) in [
            (".ヲււヲ.", 20),
            ("1././1", 15),
            ("a␀a", 15),
            ("ϴ", 15),
            ("漢〱漢", 18),
            ("5 〄 5", 18),
        ] {
            assert_eq!(tokenizer.token_count(text), expected, "{text:?}");
        }
    }
}
