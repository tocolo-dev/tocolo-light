//! Local input token counts for text and model-specific media.
//! Reuse a [Counter] for repeated requests. Its methods make no network calls.
//!
//! ```
//! use tocolo::{Counter, Options, Quality};
//! let counter = Counter::new("gpt-4o", Options::default())?;
//! let result = counter.text("hello world")?;
//! assert_eq!((result.tokens, result.quality), (2, Quality::Exact));
//! # Ok::<(), tocolo::Error>(())
//! ```
#![warn(missing_docs)]
pub mod request;
pub use request::{
    AnthropicMessages, ChatRequest, ContentPart, CountBreakdown, GeminiRequest, Message, Request,
    RequestCount, RequestProfile, ResponsesRequest, Role, SectionProfile, TemplateStyle, ToolCall,
    ToolDefinition, TrimOptions, TrimResult, TrimStrategy, UserTemplate,
};
mod budget;
mod estimate;
#[cfg(all(any(feature = "wasm", feature = "wasm-slim"), target_arch = "wasm32"))]
#[allow(missing_docs)]
mod wasm;
pub use budget::{
    Batch, BatchOrder, BatchPlanner, Chunk, ChunkBoundary, ChunkOptions, CompareOptions,
    ContextCheck, ModelComparison, ModelLimits, compare_request, compare_text,
};
pub use estimate::{SampleOptions, SampledContextCheck, SampledCount};
mod pricing;
pub use pricing::{
    ContextTier, CostEstimate, CurrencyCost, CurrencyPricing, ExchangeRate, PriceSheet, Rates,
    Usage,
};
mod recount;
mod stream;
pub use stream::{OwnedStreamCounter, StreamCounter};
mod audio;
pub use audio::{AudioDirection, AudioMethod, AudioRules};
mod calibration;
pub use calibration::Calibration;
mod backends;
mod catalog;
#[cfg(any(feature = "native-spm", feature = "portable-spm"))]
use backends::gemini4;
#[cfg(feature = "portable-spm")]
use backends::spm::Processor as Spm;
use backends::{
    bpe, claude, claude_legacy, grok, hf_bpe, hf_metaspace_bpe, inkling, nova, ranked, unigram,
    wordpiece,
};
#[cfg(feature = "ffi")]
#[allow(missing_docs)]
mod ffi;
#[cfg(all(feature = "native-spm", not(feature = "portable-spm")))]
struct Spm(sentencepiece::SentencePieceProcessor);
#[cfg(all(feature = "native-spm", not(feature = "portable-spm")))]
impl Spm {
    fn load(bytes: &[u8]) -> Result<Self, Error> {
        sentencepiece::SentencePieceProcessor::from_serialized_proto(bytes)
            .map(Self)
            .map_err(|e| Error::Artifact(e.to_string()))
    }
    fn count(&self, text: &str) -> Result<u64, Error> {
        self.0
            .encode(text)
            .map(|p| p.len() as u64)
            .map_err(|e| Error::Tokenization(e.to_string()))
    }
    fn is_nl_isolated(&self) -> bool {
        false
    }
    fn token_spans(&self, _text: &str) -> Result<Option<Vec<std::ops::Range<usize>>>, Error> {
        Ok(None)
    }
    // The optional C++ reference exposes only full encoding. Decline hints
    // that rely on the portable processor's internal segmentation tables.
    fn count_serial(&self, text: &str) -> Result<u64, Error> {
        self.count(text)
    }
    fn count_interior(&self, text: &str) -> Result<u64, Error> {
        self.count(text)
    }
    fn count_interior_with_cache<'a>(
        &self,
        text: &'a str,
        _cache: &mut backends::bpe::MergeCache<'a, (u64, bool)>,
    ) -> Result<u64, Error> {
        self.count(text)
    }
    fn count_streaming_segment_cached<'a>(
        &self,
        text: &'a str,
        ordinary_only: bool,
        _skip_user_non_space: bool,
        _cache: Option<&mut backends::bpe::MergeCache<'a, (u64, bool)>>,
    ) -> Result<u64, Error> {
        if ordinary_only {
            self.count_ordinary(text)
        } else {
            self.count_serial(text)
        }
    }
    fn count_gemini4_fused_cached<'a>(
        &self,
        _text: &'a str,
        _ordinary_only: bool,
        _skip_user_non_space: bool,
        _cache: Option<&mut backends::bpe::MergeCache<'a, (u64, bool)>>,
    ) -> Option<Result<u64, Error>> {
        None
    }
    fn supports_token_spans(&self) -> bool {
        false
    }
    fn append_token_spans_into(
        &self,
        _text: &str,
        _base: usize,
        _out: &mut Vec<std::ops::Range<usize>>,
    ) -> Result<bool, Error> {
        Ok(false)
    }
    fn append_token_spans_cached<'a>(
        &self,
        _text: &'a str,
        _base: usize,
        _cache: Option<&mut backends::bpe::SpanCache<'a>>,
        _out: &mut Vec<std::ops::Range<usize>>,
    ) -> Result<bool, Error> {
        Ok(false)
    }
    fn is_byte_bounded(&self) -> bool {
        false
    }
    fn max_token_bytes(&self) -> Option<u64> {
        None
    }
    fn can_stream_fast(&self) -> bool {
        false
    }
    fn has_user_non_space_in(&self, _text: &str) -> bool {
        false
    }
    fn can_stream_seam(&self) -> bool {
        false
    }
    fn can_stream_metaspace(&self) -> bool {
        false
    }
    fn stream_space_cross_prev(&self) -> Option<&[bool; 256]> {
        None
    }
    fn stream_space_cross_prev_all(&self) -> Option<&[bool; 256]> {
        None
    }
    fn can_stream_precompiled_bpe(&self) -> bool {
        false
    }
    fn is_precompiled_bpe_seam(&self, _bytes: &[u8], _pos: usize) -> bool {
        false
    }
    fn budget_prefix_hint(&self, _text: &str, _budget: u64) -> Option<PrefixHint> {
        None
    }
    fn count_ordinary(&self, _text: &str) -> Result<u64, Error> {
        Err(Error::Unsupported(
            "SpecialTokens::OrdinaryOnly requires the default portable-spm backend for SentencePiece"
                .into(),
        ))
    }
}
mod media;
#[cfg(feature = "fs")]
mod pool;
pub use catalog::{
    Artifact, AudioCapability, AudioDirectionCapability, Backend, Model, ModelCapabilities,
    PdfRule, RawTextCapability, VideoRule, Vision, VisionCapability, VisionGoldenCase, VisionSpec,
    artifact, artifacts, model, model_info, models, vision_spec, vision_specs,
};
pub use media::{Detail, PdfCount};
#[cfg(feature = "fs")]
pub use pool::CounterPool;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
#[cfg(feature = "fs")]
mod file_input;
use std::{borrow::Cow, path::Path, sync::Arc};
#[cfg(feature = "hf-tokenizers")]
use tokenizers::Tokenizer;

/// Errors returned by counter construction, artifact verification, and counting operations.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Model identifier was not found in the catalog.
    #[error("unknown model: {0}")]
    UnknownModel(String),
    /// Exact text tokenization was requested (`exact_text: true`), but only a proxy or fallback is available.
    #[error("exact text tokenizer unavailable: {0}")]
    ExactUnavailable(String),
    /// Tokenizer artifact is missing, unreadable, or failed byte-length / SHA-256 verification.
    #[error("invalid tokenizer artifact: {0}")]
    Artifact(String),
    /// Underlying tokenizer engine failed to process the input.
    #[error("tokenization failed: {0}")]
    Tokenization(String),
    /// Requested modality, detail level, format, or operation is not supported for this model or build.
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// Caller-supplied input, JSON payload, file header, or parameter is invalid.
    #[error("invalid input: {0}")]
    Invalid(String),
    /// Filesystem I/O error.
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

/// Configuration options for [`Counter::new`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Options<'a> {
    /// Directory containing verified tokenizer artifacts named by SHA-256.
    pub cache: Option<&'a Path>,
    /// Reject text proxies and dated-snapshot fallbacks when preparing the counter.
    pub exact_text: bool,
}

/// Epistemic fidelity tier reported alongside every token count.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Quality {
    /// Exact for the selected local tokenizer and, where applicable, its prompt formatting.
    /// A hosted service may apply additional formatting or charge for different units.
    Exact,
    /// Empirical reconstruction, hosted-route estimate, snapshot fallback, or calibrated proxy.
    Estimate,
    /// Deterministic vendor-documented multimodal sizing formula (image tiles/patches, audio rate, PDF pages).
    Formula,
}

impl std::fmt::Display for Quality {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Exact => "exact",
            Self::Estimate => "estimate",
            Self::Formula => "formula",
        })
    }
}

/// Controls how special or added control tokens appearing literally in user text
/// (such as `<|endoftext|>`, `<|im_start|>`, or `<bos>`) are counted.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecialTokens {
    /// Follow each tokenizer family's upstream SDK default: ordinary encoding for OpenAI
    /// (`tiktoken.encode_ordinary`) and `added_tokens` matching for Hugging Face
    /// (`Tokenizer::encode(text, false)`).
    #[default]
    Default,
    /// Treat all special/added control tokens as ordinary literal text (prompt-injection safe).
    OrdinaryOnly,
    /// Recognize registered special tokens as single tokens across OpenAI (`o200k`/`cl100k`),
    /// ranked BPE, and Hugging Face `tokenizer.json` backends.
    AllowAll,
}

/// Machine-readable measurement unit for [`Count::tokens`].
///
/// Audio models in particular may report audio tokens, padded encoder
/// positions (e.g. Whisper's 1,500-frame window), neural codec frames, or
/// in-context audio placeholders. Checking `unit` prevents invalid cross-model
/// comparisons or automated cost routing across incompatible units.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CountUnit {
    /// Standard text, multimodal vision/video, or complete request tokens.
    #[default]
    Tokens,
    /// Model-specific audio tokens. Context usage and billable units can differ.
    AudioTokens,
    /// Acoustic frontend / encoder positions or temporal latent frames (e.g. Whisper, Parakeet, Voxtral).
    EncoderPositions,
    /// Neural audio codec frames (e.g. Fish DAC, Breeze TTS, Higgs TTS, Voxtral semantic output).
    CodecFrames,
    /// In-context audio placeholder tokens inserted into a multimodal prompt (e.g. Gemma 4, Nemotron).
    Placeholders,
}

impl std::fmt::Display for CountUnit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Tokens => "tokens",
            Self::AudioTokens => "audio_tokens",
            Self::EncoderPositions => "encoder_positions",
            Self::CodecFrames => "codec_frames",
            Self::Placeholders => "placeholders",
        })
    }
}

/// Token count result annotated with fidelity [`Quality`], measurement [`CountUnit`],
/// and counting `method`.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Count {
    /// Number of units counted (tokens, audio tokens, encoder positions, codec frames, or placeholders).
    pub tokens: u64,
    /// Fidelity tier of the count (`exact`, `formula`, or `estimate`).
    pub quality: Quality,
    /// Machine-readable measurement unit of `tokens`.
    #[serde(default)]
    pub unit: CountUnit,
    /// Encoding, pinned file hash, or calculation used to obtain the count.
    pub method: String,
}

enum Engine {
    GrokUnicode,
    GrokWords(Box<bpe::CoreBPE>),
    NovaDigits,
    DashScope(Box<bpe::CoreBPE>),
    #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
    Gemini4(Box<Spm>),
    #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
    SentencePiece(Box<Spm>),
    Ranked(Box<bpe::CoreBPE>),
    Inkling(Box<inkling::Encoder>),
    Kimi(Box<bpe::CoreBPE>),
    ClaudeLegacy,
    ClaudeModern(claude::ClaudeTokenizer),
    Bpe(&'static bpe::CoreBPE),
    HfBpe(Box<hf_bpe::ByteLevelBpe>),
    HfMetaspaceBpe(Box<hf_metaspace_bpe::MetaspaceBpe>),
    WordPiece(Box<wordpiece::WordPiece>),
    HfUnigram(Box<unigram::HfUnigram>),
    #[cfg(feature = "hf-tokenizers")]
    HuggingFace(Box<HfFallbackEngine>),
}

#[cfg(feature = "hf-tokenizers")]
struct HfFallbackEngine {
    default: Tokenizer,
    ordinary: std::sync::OnceLock<Result<Tokenizer, String>>,
}

#[cfg(feature = "hf-tokenizers")]
impl HfFallbackEngine {
    fn new(default: Tokenizer) -> Self {
        Self {
            default,
            ordinary: std::sync::OnceLock::new(),
        }
    }

    fn ordinary_tokenizer(&self) -> Result<&Tokenizer, Error> {
        let res = self.ordinary.get_or_init(|| {
            let json_str = self.default.to_string(false).map_err(|e| e.to_string())?;
            let mut val: serde_json::Value =
                serde_json::from_str(&json_str).map_err(|e| e.to_string())?;
            if let Some(arr) = val.get_mut("added_tokens").and_then(|v| v.as_array_mut()) {
                for tok in arr {
                    if let Some(obj) = tok.as_object_mut() {
                        obj.insert("special".into(), serde_json::Value::Bool(true));
                    }
                }
            }
            let raw = serde_json::to_vec(&val).map_err(|e| e.to_string())?;
            let mut tok = Tokenizer::from_bytes(&raw).map_err(|e| e.to_string())?;
            tok.set_encode_special_tokens(true);
            tok.with_padding(None);
            tok.with_truncation(None).map_err(|e| e.to_string())?;
            Ok(tok)
        });
        res.as_ref().map_err(|e| Error::Tokenization(e.clone()))
    }
}

fn claude_engine(id: &str) -> (Engine, &'static str) {
    use claude::{ClaudeTokenizer, ClaudeVersion};
    let version = match id {
        // Shared-family estimates for IDs beyond the measured profiles.
        "claude-fable-5-2" | "claude-haiku-5-5" => ClaudeVersion::V5_5,
        _ => match ClaudeVersion::for_model(id) {
            Ok(v) => v,
            Err(_) => return (Engine::ClaudeLegacy, "ctok_v3_r2"),
        },
    };
    (
        Engine::ClaudeModern(ClaudeTokenizer::new(version)),
        version.encoding_name(),
    )
}

/// Tokenizer format accepted by [`Counter::from_tokenizer_bytes`] and [`Counter::from_tokenizer_file`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum CustomFormat {
    /// Hugging Face `tokenizer.json`.
    HuggingFaceJson,
    /// OpenAI / provider `.tiktoken` base64 rank file with an explicit pre-tokenization regex.
    Tiktoken {
        /// Pre-tokenization regex pattern applied before BPE rank merging.
        pattern: String,
    },
    /// Mistral `tekken.json`.
    Tekken,
    /// Google SentencePiece `.model` protobuf.
    SentencePiece,
}

impl CustomFormat {
    /// Parse a string format identifier (`"hf_json"`, `"tekken"`, `"sentencepiece"`, `"tiktoken"`).
    pub fn parse(format: &str, pattern: Option<&str>) -> Result<Self, Error> {
        match format {
            "hf_json" | "tokenizer.json" => Ok(Self::HuggingFaceJson),
            "tekken" => Ok(Self::Tekken),
            "sentencepiece" => Ok(Self::SentencePiece),
            "tiktoken" => Ok(Self::Tiktoken {
                pattern: pattern
                    .filter(|p| !p.is_empty())
                    .ok_or_else(|| Error::Invalid("tiktoken format requires pattern".into()))?
                    .to_owned(),
            }),
            other => Err(Error::Invalid(format!("unknown tokenizer format: {other}"))),
        }
    }
}

/// Immutable, thread-safe (`Send + Sync`), offline token counter bound to a resolved model.
#[derive(Clone)]
pub struct Counter {
    model: Cow<'static, Model>,
    // A tariff can be keyed by a specific spelling or dated snapshot.
    // Canonical counters need no additional allocation.
    requested_alias: Option<Arc<str>>,
    engine: Arc<Engine>,
    revisions: recount::Cache,
    quality: Quality,
    snapshot_fallback: bool,
    method: String,
}

impl std::fmt::Debug for Counter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Counter")
            .field("model", &self.model.id)
            .field("quality", &self.quality)
            .field("method", &self.method)
            .finish()
    }
}
#[cfg(feature = "fs")]
fn load_tokenizer(repo: &str, pin: &Artifact, directory: &Path) -> Result<Option<Engine>, Error> {
    use std::io::Read;
    let path = directory.join(&pin.sha256);
    let file = match file_input::nofollow(&path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            // ELOOP on symlink (or other open failure) is an integrity error, never a silent miss.
            return Err(Error::Artifact(format!(
                "cannot open cached artifact for {repo}: {e}"
            )));
        }
    };
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(Error::Artifact(format!(
            "cached artifact for {repo} is not a regular file"
        )));
    }
    if meta.len() != pin.bytes {
        return Err(Error::Artifact(format!("checksum mismatch for {repo}")));
    }
    let cap = usize::try_from(pin.bytes)
        .map_err(|_| Error::Artifact(format!("artifact size overflows usize for {repo}")))?;
    let mut bytes = Vec::with_capacity(cap);
    file.take(pin.bytes.saturating_add(1))
        .read_to_end(&mut bytes)?;
    decode_tokenizer(repo, pin, &bytes).map(Some)
}

#[cfg(not(feature = "fs"))]
fn load_tokenizer(
    _repo: &str,
    _pin: &Artifact,
    _directory: &Path,
) -> Result<Option<Engine>, Error> {
    Err(Error::Unsupported(
        "filesystem cache loading requires the `fs` feature; use Counter::from_artifact_bytes"
            .into(),
    ))
}

fn sha256_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for &b in digest.as_slice() {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn decode_tokenizer(repo: &str, pin: &Artifact, bytes: &[u8]) -> Result<Engine, Error> {
    if bytes.len() as u64 != pin.bytes || sha256_hex(bytes) != pin.sha256 {
        return Err(Error::Artifact(format!("checksum mismatch for {repo}")));
    }
    decode_tokenizer_payload(repo, pin, bytes)
}

fn decode_tokenizer_payload(repo: &str, pin: &Artifact, bytes: &[u8]) -> Result<Engine, Error> {
    if pin.format.as_deref() == Some("tml_h200k") {
        return Ok(Engine::Inkling(Box::new(inkling::Encoder::load(
            bytes, pin,
        )?)));
    }
    if pin.format.as_deref() == Some("xai_tok") {
        if pin.chunking.as_deref() != Some("grok_ascii_words_v1") {
            return Err(Error::Artifact(format!(
                "unknown xAI text profile for {repo}"
            )));
        }
        return Ok(Engine::GrokWords(Box::new(grok::word_ranks(bytes)?)));
    }
    if matches!(pin.format.as_deref(), Some("tekken" | "tiktoken")) {
        let bpe = Box::new(ranked::load(bytes, pin)?);
        return Ok(match pin.chunking.as_deref() {
            Some("kimi") => Engine::Kimi(bpe),
            Some("dashscope") => Engine::DashScope(bpe),
            None => Engine::Ranked(bpe),
            Some(other) => {
                return Err(Error::Artifact(format!(
                    "unrecognized chunking rule {other}"
                )));
            }
        });
    }
    #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
    if pin.format.as_deref() == Some("gemini4_spm_v1") {
        use std::io::Read;
        let max_decoded = MAX_CUSTOM_TOKENIZER_BYTES;
        let mut decoded = Vec::with_capacity(bytes.len().saturating_mul(4).min(max_decoded));
        let mut decoder = ruzstd::decoding::StreamingDecoder::new(bytes)
            .map_err(|e| Error::Artifact(e.to_string()))?
            .take(max_decoded as u64 + 1);
        decoder.read_to_end(&mut decoded)?;
        if decoded.len() > max_decoded {
            return Err(Error::Artifact(format!(
                "decompressed tokenizer for {repo} exceeds {max_decoded} bytes"
            )));
        }
        let sp = Spm::load(&decoded)?;
        return Ok(Engine::Gemini4(Box::new(sp)));
    }
    if pin.format.as_deref() == Some("deberta_transformers_5_23") {
        #[cfg(feature = "portable-spm")]
        return Ok(Engine::HfUnigram(Box::new(unigram::HfUnigram::deberta(
            bytes,
        )?)));
        #[cfg(not(feature = "portable-spm"))]
        return Err(Error::Unsupported("DeBERTa requires portable-spm".into()));
    }
    #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
    if pin.format.as_deref() == Some("sentencepiece") {
        let processor = Spm::load(bytes)?;
        return Ok(Engine::SentencePiece(Box::new(processor)));
    }
    #[cfg(not(any(feature = "native-spm", feature = "portable-spm")))]
    if matches!(
        pin.format.as_deref(),
        Some("sentencepiece" | "gemini4_spm_v1")
    ) {
        return Err(Error::Unsupported(
            "this tokenizer requires portable-spm or native-spm".into(),
        ));
    }
    // Some Qwen retrieval checkpoints serialize a Qwen2 split, but their pinned
    // tokenizer_config.json selects Qwen3.5's combining-mark-aware split.
    if matches!(pin.format.as_deref(), None | Some("tokenizer.json"))
        && let Some(pattern) = pin.pattern.as_deref()
    {
        validate_hf_json_safety(bytes, false)?;
        let native = hf_bpe::ByteLevelBpe::try_load_configured(bytes, None, Some(pattern))?
            .ok_or_else(|| Error::Artifact(format!("unexpected split profile for {repo}")))?;
        return Ok(Engine::HfBpe(Box::new(native)));
    }
    let extra = match pin.format.as_deref() {
        None | Some("tokenizer.json") => None,
        Some("canary_salm") => Some("<|audioplaceholder|>"),
        Some(other) => {
            return Err(Error::Artifact(format!(
                "unrecognized tokenizer format {other} for {repo}"
            )));
        }
    };
    load_hf_json_engine(bytes, extra)
}

const MAX_CUSTOM_TOKENIZER_BYTES: usize = 64 * 1024 * 1024;

/// Enforce adversarial DoS policy limits on Hugging Face `tokenizer.json` normalizers and
/// pre-tokenizers BEFORE any native loader or `hf-tokenizers` fallback runs, so enabling
/// `--features hf-tokenizers` can never silently bypass native safety bounds. Returns
/// `(model_type, has_byte_level_pretokenizer, scanned_full)` so [`load_hf_json_engine`] can
/// dispatch directly to the right native loader without re-parsing multi-megabyte JSON files.
/// When `scanned_full` is false, all three header fields appeared before `vocab`/`merges` and
/// the fast scanner exited early; either a native loader's full `#[derive(Deserialize)]` pass
/// verifies uniqueness and syntax of the whole document, or the caller re-runs with
/// `force_full = true` before falling back.
fn validate_hf_json_safety(
    bytes: &[u8],
    force_full: bool,
) -> Result<(Option<String>, bool, bool), Error> {
    #[derive(serde::Deserialize)]
    struct PartialModelHeader {
        #[serde(rename = "type")]
        kind: Option<String>,
    }
    #[derive(serde::Deserialize)]
    struct PartialHeader {
        normalizer: Option<serde_json::Value>,
        pre_tokenizer: Option<serde_json::Value>,
        model: Option<PartialModelHeader>,
    }

    fn walk_norm(
        val: &serde_json::Value,
        depth: usize,
        steps: &mut usize,
        expansion: &mut usize,
    ) -> Result<(), Error> {
        const MAX_DEPTH: usize = 16;
        const MAX_STEPS: usize = 32;
        const MAX_EXPANSION: usize = 256;
        if depth > MAX_DEPTH || *steps >= MAX_STEPS {
            return Err(Error::Artifact(
                "normalizer nesting or step count exceeds safety limit".into(),
            ));
        }
        let Some(obj) = val.as_object() else {
            return Ok(());
        };
        match obj.get("type").and_then(|v| v.as_str()) {
            Some("Sequence") => {
                if let Some(arr) = obj.get("normalizers").and_then(|v| v.as_array()) {
                    if arr.len() > MAX_STEPS {
                        return Err(Error::Artifact(
                            "normalizer sequence exceeds safety limit".into(),
                        ));
                    }
                    for sub in arr {
                        walk_norm(sub, depth + 1, steps, expansion)?;
                    }
                }
            }
            Some("Replace") => {
                *steps += 1;
                let to_len = obj
                    .get("content")
                    .and_then(|v| v.as_str())
                    .map_or(0, str::len);
                if let Some(pat) = obj.get("pattern").and_then(|v| v.as_object()) {
                    if let Some(s) = pat.get("String").and_then(|v| v.as_str()) {
                        if s.is_empty() {
                            return Err(Error::Artifact(
                                "empty-string Replace normalizer is not permitted".into(),
                            ));
                        }
                        if to_len > s.len() {
                            *expansion = expansion.saturating_mul(to_len.div_ceil(s.len()));
                            if *expansion > MAX_EXPANSION {
                                return Err(Error::Artifact(
                                    "normalizer expansion factor exceeds safety limit".into(),
                                ));
                            }
                        }
                    } else if let Some(r) = pat.get("Regex").and_then(|v| v.as_str()) {
                        if r.len() > 8192 || to_len > 64 {
                            return Err(Error::Artifact(
                                "regex Replace normalizer exceeds safety limit".into(),
                            ));
                        }
                        let re =
                            regex::Regex::new(r).map_err(|e| Error::Artifact(e.to_string()))?;
                        if re.is_match("") {
                            return Err(Error::Artifact(
                                "empty-matching regex Replace normalizer is not permitted".into(),
                            ));
                        }
                        if to_len > 1 {
                            *expansion = expansion.saturating_mul(to_len);
                            if *expansion > MAX_EXPANSION {
                                return Err(Error::Artifact(
                                    "normalizer expansion factor exceeds safety limit".into(),
                                ));
                            }
                        }
                    }
                }
            }
            Some("Prepend") => {
                *steps += 1;
                if obj
                    .get("prepend")
                    .and_then(|v| v.as_str())
                    .is_some_and(|p| p.len() > 64)
                {
                    return Err(Error::Artifact(
                        "Prepend normalizer string exceeds 64-byte safety limit".into(),
                    ));
                }
            }
            Some("Precompiled") => {
                *steps += 1;
                if let Some(b64) = obj.get("precompiled_charsmap").and_then(|v| v.as_str()) {
                    let max_exp =
                        hf_metaspace_bpe::PrecompiledCharsmap::validate_base64_expansion(b64)?;
                    *expansion = expansion.saturating_mul(max_exp);
                    if *expansion > MAX_EXPANSION {
                        return Err(Error::Artifact(
                            "PrecompiledCharsmap normalizer expansion exceeds safety limit".into(),
                        ));
                    }
                }
            }
            _ => {
                *steps += 1;
            }
        }
        Ok(())
    }

    fn walk_pretok(
        val: &serde_json::Value,
        depth: usize,
        splits: &mut usize,
        has_byte_level: &mut bool,
    ) -> Result<(), Error> {
        if depth > 16 {
            return Err(Error::Artifact(
                "pre-tokenizer nesting exceeds safety limit".into(),
            ));
        }
        let Some(obj) = val.as_object() else {
            return Ok(());
        };
        match obj.get("type").and_then(|v| v.as_str()) {
            Some("Sequence") => {
                if let Some(arr) = obj.get("pretokenizers").and_then(|v| v.as_array()) {
                    if arr.len() > 16 {
                        return Err(Error::Artifact(
                            "pre-tokenizer sequence exceeds safety limit".into(),
                        ));
                    }
                    for sub in arr {
                        walk_pretok(sub, depth + 1, splits, has_byte_level)?;
                    }
                }
            }
            Some("ByteLevel") => {
                *has_byte_level = true;
            }
            Some("Split") => {
                *splits += 1;
                if *splits > 8 {
                    return Err(Error::Artifact(
                        "Split pre-tokenizer count exceeds safety limit".into(),
                    ));
                }
                if let Some(r) = obj
                    .get("pattern")
                    .and_then(|p| p.get("Regex").or_else(|| p.get("String")))
                    .and_then(|v| v.as_str())
                    && (r.is_empty() || r.len() > 8192)
                {
                    return Err(Error::Artifact(
                        "Split pre-tokenizer pattern exceeds safety limit".into(),
                    ));
                }
            }
            _ => {}
        }
        Ok(())
    }

    struct HeaderSlices<'a> {
        norm: Option<&'a [u8]>,
        pretok: Option<&'a [u8]>,
        model_type: Option<&'a [u8]>,
        scanned_full: bool,
    }

    /// Fast single-pass byte-level JSON slice extractor for the 3 small header fields
    /// (`normalizer`, `pre_tokenizer`, and `model.type`). Scans inside `model` inline instead
    /// of rescanning multi-megabyte `vocab`/`merges` payloads, and exits immediately once all
    /// three keys are observed (setting `scanned_full = false`). Returns `None` on any
    /// escaped/duplicate/unusual syntax so the caller falls back to full `serde_json`.
    fn scan_hf_header_slices(bytes: &[u8]) -> Option<HeaderSlices<'_>> {
        #[inline(always)]
        fn skip_ws(b: &[u8], mut i: usize) -> usize {
            while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') {
                i += 1;
            }
            i
        }
        #[inline(always)]
        fn skip_string(b: &[u8], mut i: usize) -> Option<usize> {
            if b.get(i) != Some(&b'"') {
                return None;
            }
            i += 1;
            while i < b.len() {
                let rel = memchr::memchr2(b'"', b'\\', &b[i..])?;
                i += rel;
                if b[i] == b'"' {
                    return Some(i + 1);
                }
                i += 2; // Skip escaped byte (`\uXXXX` stays inside quotes cleanly).
            }
            None
        }
        fn skip_value(b: &[u8], start: usize) -> Option<usize> {
            let mut i = skip_ws(b, start);
            let first = *b.get(i)?;
            match first {
                b'"' => skip_string(b, i),
                b'{' | b'[' => {
                    let (open, close) = if first == b'{' {
                        (b'{', b'}')
                    } else {
                        (b'[', b']')
                    };
                    let mut depth = 1usize;
                    i += 1;
                    while i < b.len() && depth > 0 {
                        let rel = memchr::memchr3(b'"', open, close, &b[i..])?;
                        i += rel;
                        let c = b[i];
                        if c == b'"' {
                            i = skip_string(b, i)?;
                        } else if c == open {
                            depth += 1;
                            if depth > 256 {
                                return None;
                            }
                            i += 1;
                        } else {
                            depth -= 1;
                            i += 1;
                        }
                    }
                    (depth == 0).then_some(i)
                }
                _ => {
                    while i < b.len()
                        && !matches!(b[i], b' ' | b'\t' | b'\r' | b'\n' | b',' | b'}' | b']')
                    {
                        i += 1;
                    }
                    (i > start).then_some(i)
                }
            }
        }
        #[inline(always)]
        fn read_unescaped_key(b: &[u8], i: usize) -> Option<(&[u8], usize)> {
            if b.get(i) != Some(&b'"') {
                return None;
            }
            let k_end = skip_string(b, i)?;
            let key = &b[i + 1..k_end - 1];
            if memchr::memchr(b'\\', key).is_some() {
                return None;
            }
            let colon = skip_ws(b, k_end);
            if b.get(colon) != Some(&b':') {
                return None;
            }
            Some((key, skip_ws(b, colon + 1)))
        }

        let mut i = skip_ws(bytes, 0);
        if bytes.get(i) != Some(&b'{') {
            return None;
        }
        i = skip_ws(bytes, i + 1);
        if bytes.get(i) == Some(&b'}') {
            return (skip_ws(bytes, i + 1) == bytes.len()).then_some(HeaderSlices {
                norm: None,
                pretok: None,
                model_type: None,
                scanned_full: true,
            });
        }

        let mut norm: Option<&[u8]> = None;
        let mut pretok: Option<&[u8]> = None;
        let mut model_type: Option<&[u8]> = None;
        let mut seen_model = false;

        loop {
            let (key, v_start) = read_unescaped_key(bytes, i)?;
            if key == b"model" {
                if seen_model {
                    return None;
                }
                seen_model = true;
                if bytes.get(v_start) == Some(&b'{') {
                    let mut mi = skip_ws(bytes, v_start + 1);
                    if bytes.get(mi) == Some(&b'}') {
                        i = skip_ws(bytes, mi + 1);
                    } else {
                        loop {
                            let (mkey, mv_start) = read_unescaped_key(bytes, mi)?;
                            let mv_end = skip_value(bytes, mv_start)?;
                            if mkey == b"type" {
                                if model_type.replace(&bytes[mv_start..mv_end]).is_some() {
                                    return None;
                                }
                                let after = skip_ws(bytes, mv_end);
                                if norm.is_some()
                                    && pretok.is_some()
                                    && matches!(bytes.get(after), Some(b',' | b'}'))
                                {
                                    return Some(HeaderSlices {
                                        norm,
                                        pretok,
                                        model_type,
                                        scanned_full: false,
                                    });
                                }
                            }
                            mi = skip_ws(bytes, mv_end);
                            match bytes.get(mi)? {
                                b',' => mi = skip_ws(bytes, mi + 1),
                                b'}' => {
                                    i = skip_ws(bytes, mi + 1);
                                    break;
                                }
                                _ => return None,
                            }
                        }
                    }
                } else {
                    let v_end = skip_value(bytes, v_start)?;
                    if &bytes[v_start..v_end] != b"null" {
                        return None;
                    }
                    i = skip_ws(bytes, v_end);
                }
            } else {
                let v_end = skip_value(bytes, v_start)?;
                match key {
                    b"normalizer" if norm.replace(&bytes[v_start..v_end]).is_some() => {
                        return None;
                    }
                    b"pre_tokenizer" if pretok.replace(&bytes[v_start..v_end]).is_some() => {
                        return None;
                    }
                    _ => {}
                }
                i = skip_ws(bytes, v_end);
            }

            match bytes.get(i)? {
                b',' => i = skip_ws(bytes, i + 1),
                b'}' => {
                    return (skip_ws(bytes, i + 1) == bytes.len()).then_some(HeaderSlices {
                        norm,
                        pretok,
                        model_type,
                        scanned_full: true,
                    });
                }
                _ => return None,
            }
        }
    }

    let (parsed, scanned_full): (PartialHeader, bool) =
        if !force_full && let Some(slices) = scan_hf_header_slices(bytes) {
            let normalizer = match slices.norm {
                Some(s) => serde_json::from_slice::<Option<serde_json::Value>>(s)
                    .map_err(|e| Error::Artifact(e.to_string()))?,
                None => None,
            };
            let pre_tokenizer = match slices.pretok {
                Some(s) => serde_json::from_slice::<Option<serde_json::Value>>(s)
                    .map_err(|e| Error::Artifact(e.to_string()))?,
                None => None,
            };
            let model = match slices.model_type {
                Some(s) => Some(PartialModelHeader {
                    kind: serde_json::from_slice::<Option<String>>(s)
                        .map_err(|e| Error::Artifact(e.to_string()))?,
                }),
                None => None,
            };
            (
                PartialHeader {
                    normalizer,
                    pre_tokenizer,
                    model,
                },
                slices.scanned_full,
            )
        } else {
            (
                serde_json::from_slice(bytes).map_err(|e| Error::Artifact(e.to_string()))?,
                true,
            )
        };
    if let Some(ref norm) = parsed.normalizer {
        let mut steps = 0usize;
        let mut expansion = 1usize;
        walk_norm(norm, 0, &mut steps, &mut expansion)?;
    }
    let mut has_byte_level = false;
    if let Some(ref pt) = parsed.pre_tokenizer {
        let mut splits = 0usize;
        walk_pretok(pt, 0, &mut splits, &mut has_byte_level)?;
    }
    Ok((
        parsed.model.and_then(|m| m.kind),
        has_byte_level,
        scanned_full,
    ))
}

fn load_hf_json_engine(bytes: &[u8], extra_special: Option<&str>) -> Result<Engine, Error> {
    let (model_type, has_byte_level, scanned_full) = validate_hf_json_safety(bytes, false)?;
    match model_type.as_deref() {
        Some("WordPiece") if extra_special.is_none() => {
            if let Some(native) = wordpiece::WordPiece::try_load(bytes)? {
                return Ok(Engine::WordPiece(Box::new(native)));
            }
        }
        Some("Unigram") if extra_special.is_none() => {
            if let Some(native) = unigram::HfUnigram::try_load(bytes)? {
                return Ok(Engine::HfUnigram(Box::new(native)));
            }
        }
        Some("BPE") => {
            if has_byte_level {
                if let Some(native) = hf_bpe::ByteLevelBpe::try_load(bytes, extra_special)? {
                    return Ok(Engine::HfBpe(Box::new(native)));
                }
                if extra_special.is_none()
                    && let Some(native) = hf_metaspace_bpe::MetaspaceBpe::try_load(bytes)?
                {
                    return Ok(Engine::HfMetaspaceBpe(Box::new(native)));
                }
            } else {
                if extra_special.is_none()
                    && let Some(native) = hf_metaspace_bpe::MetaspaceBpe::try_load(bytes)?
                {
                    return Ok(Engine::HfMetaspaceBpe(Box::new(native)));
                }
                if let Some(native) = hf_bpe::ByteLevelBpe::try_load(bytes, extra_special)? {
                    return Ok(Engine::HfBpe(Box::new(native)));
                }
            }
        }
        None => {
            if let Some(native) = hf_bpe::ByteLevelBpe::try_load(bytes, extra_special)? {
                return Ok(Engine::HfBpe(Box::new(native)));
            }
            if extra_special.is_none() {
                if let Some(native) = hf_metaspace_bpe::MetaspaceBpe::try_load(bytes)? {
                    return Ok(Engine::HfMetaspaceBpe(Box::new(native)));
                }
                if let Some(native) = wordpiece::WordPiece::try_load(bytes)? {
                    return Ok(Engine::WordPiece(Box::new(native)));
                }
                if let Some(native) = unigram::HfUnigram::try_load(bytes)? {
                    return Ok(Engine::HfUnigram(Box::new(native)));
                }
            }
        }
        _ => {}
    }
    // No native loader accepted the document; if the fast header scanner exited early,
    // verify the full JSON document (duplicate keys, trailing syntax, and DoS limits) now.
    if !scanned_full {
        validate_hf_json_safety(bytes, true)?;
    }
    #[cfg(feature = "hf-tokenizers")]
    {
        let mut tokenizer =
            Tokenizer::from_bytes(bytes).map_err(|e| Error::Artifact(e.to_string()))?;
        if tokenizer.get_vocab(true).values().any(|&id| id == u32::MAX) {
            return Err(Error::Artifact(
                "tokenizer vocabulary ID u32::MAX is reserved".into(),
            ));
        }
        if let Some(tok) = extra_special {
            // NeMo SALM registers this locator on the inherited Qwen tokenizer.
            tokenizer
                .add_special_tokens([tokenizers::AddedToken::from(tok, true)])
                .map_err(|e| Error::Artifact(e.to_string()))?;
        }
        tokenizer.with_padding(None);
        tokenizer
            .with_truncation(None)
            .map_err(|e| Error::Artifact(e.to_string()))?;
        Ok(Engine::HuggingFace(Box::new(HfFallbackEngine::new(
            tokenizer,
        ))))
    }
    #[cfg(not(feature = "hf-tokenizers"))]
    {
        Err(Error::Unsupported(
            "this tokenizer.json requires the `hf-tokenizers` feature".into(),
        ))
    }
}

/// Single-pass prefix hint returned by `Counter::budget_prefix_hint`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum PrefixHint {
    /// Entire input fits within `budget` with this exact token count.
    Fits(u64),
    /// Mathematically proven that full `text` exceeds `budget`; `cut` is a safe byte boundary
    /// near the crossing point, with optional exact standalone token count for `&text[..cut]`.
    Exceeded {
        cut: usize,
        tokens_at_cut: Option<u64>,
    },
    /// Like `Exceeded`, where `cut > 0` is a proven `find_stream_flush_cut` seam with
    /// `count_stream_segment(&text[..cut], true, false) == seam_tokens` and optional next-seam
    /// candidate `over_cut` (`cut < over_cut <= text.len()`).
    ExceededSeam {
        cut: usize,
        seam_tokens: u64,
        over_cut: Option<usize>,
    },
    /// Encountered a single piece/seam-free run larger than `max_eager` at `cut` before proving
    /// `> budget`; caller must probe beyond `cut`.
    Aborted {
        cut: usize,
        tokens_at_cut: Option<u64>,
    },
}

impl Counter {
    /// Prepare a reusable counter. Missing assets can use an explicitly labeled
    /// proxy. An unreadable or invalid installed asset always produces an error.
    pub fn new(id: &str, options: Options<'_>) -> Result<Self, Error> {
        Self::prepare_with(id, options, |repo, pin, directory| {
            Ok(load_tokenizer(repo, pin, directory)?.map(Arc::new))
        })
    }

    fn prepare_with(
        id: &str,
        options: Options<'_>,
        mut load: impl FnMut(&str, &'static Artifact, &Path) -> Result<Option<Arc<Engine>>, Error>,
    ) -> Result<Self, Error> {
        let (model, snapshot_fallback) =
            catalog::resolve_model(id).ok_or_else(|| Error::UnknownModel(id.into()))?;
        if snapshot_fallback && options.exact_text {
            return Err(Error::ExactUnavailable(id.into()));
        }
        let (engine, quality, method) = match model.backend {
            Backend::Cl100kBase => (
                Engine::Bpe(bpe::cl100k_base_singleton()?),
                Quality::Exact,
                "cl100k_base",
            ),
            Backend::O200kBase => (
                Engine::Bpe(bpe::o200k_base_singleton()?),
                Quality::Exact,
                if model.uses_harmony() {
                    "o200k_harmony"
                } else {
                    "o200k_base"
                },
            ),
            Backend::MeasuredO200k => {
                if options.exact_text {
                    return Err(Error::ExactUnavailable(id.into()));
                }
                (
                    Engine::Bpe(bpe::o200k_base_singleton()?),
                    Quality::Estimate,
                    "inferred:o200k_base",
                )
            }
            Backend::Claude => {
                if options.exact_text {
                    return Err(Error::ExactUnavailable(id.into()));
                }
                let (engine, method) = claude_engine(&model.id);
                (engine, Quality::Estimate, method)
            }
            Backend::Proxy | Backend::Artifact | Backend::Reference | Backend::Inferred => {
                if options.exact_text && model.backend != Backend::Artifact {
                    return Err(Error::ExactUnavailable(id.into()));
                }
                let basis = catalog::inference_basis(model);
                if model.backend == Backend::Inferred && model.artifact.is_none() {
                    let (engine, method) = match basis {
                        Some("digit_fit") => (Engine::NovaDigits, "nova_digit_o200k_v1"),
                        Some("grok_unicode_fit") => (Engine::GrokUnicode, "grok_unicode_o200k_v2"),
                        Some("configured_model") => (
                            Engine::Bpe(bpe::o200k_base_singleton()?),
                            "configured:o200k_base",
                        ),
                        _ => {
                            return Err(Error::Artifact(format!(
                                "unrecognized bundled estimate for {id}"
                            )));
                        }
                    };
                    return Ok(Self::from_catalog(
                        id,
                        model,
                        Arc::new(engine),
                        Quality::Estimate,
                        method.into(),
                        snapshot_fallback,
                    ));
                }
                if let (Some(repo), Some(dir)) = (&model.artifact, options.cache) {
                    let pin = artifact(repo).expect("validated artifact registry");
                    if let Some(tokenizer) = load(repo, pin, dir)? {
                        return Ok(Self::from_engine(
                            id,
                            model,
                            pin,
                            tokenizer,
                            snapshot_fallback,
                        ));
                    }
                    // Prior installations of these routes provisioned Gemma 3.
                    if pin.format.as_deref() == Some("gemini4_spm_v1") {
                        let previous = "google/gemma_pytorch";
                        let pin = artifact(previous).expect("pinned Gemma 3");
                        if let Some(engine) = load(previous, pin, dir)? {
                            return Ok(Self::from_catalog(
                                id,
                                model,
                                engine,
                                Quality::Estimate,
                                format!("partial:sentencepiece:{}", pin.sha256),
                                snapshot_fallback,
                            ));
                        }
                    }
                }
                if options.exact_text {
                    return Err(Error::ExactUnavailable(id.into()));
                }
                let method = if model.artifact.is_some() {
                    "o200k_base_proxy_missing_asset"
                } else {
                    "o200k_base_proxy"
                };
                (
                    Engine::Bpe(bpe::o200k_base_singleton()?),
                    Quality::Estimate,
                    method,
                )
            }
        };
        Ok(Self::from_catalog(
            id,
            model,
            Arc::new(engine),
            quality,
            method.into(),
            snapshot_fallback,
        ))
    }
    /// Load the registry artifact supplied by the caller, verifying its exact length and digest.
    pub fn from_artifact_bytes(id: &str, bytes: &[u8], exact_text: bool) -> Result<Self, Error> {
        let (model, snapshot_fallback) =
            catalog::resolve_model(id).ok_or_else(|| Error::UnknownModel(id.into()))?;
        let repo = model
            .artifact
            .as_deref()
            .ok_or_else(|| Error::Unsupported(format!("{id} has no registry artifact")))?;
        if exact_text && (snapshot_fallback || model.backend != Backend::Artifact) {
            return Err(Error::ExactUnavailable(id.into()));
        }
        let pin = artifact(repo).expect("validated artifact registry");
        let engine = Arc::new(decode_tokenizer(repo, pin, bytes)?);
        Ok(Self::from_engine(id, model, pin, engine, snapshot_fallback))
    }

    /// Construct a counter directly from an arbitrary local tokenizer file or bytes
    /// (for private fine-tunes or newly released open-weight models not yet in the catalog).
    pub fn from_tokenizer_bytes(
        name: &str,
        format: CustomFormat,
        bytes: &[u8],
    ) -> Result<Self, Error> {
        if bytes.len() > MAX_CUSTOM_TOKENIZER_BYTES {
            return Err(Error::Artifact(format!(
                "custom tokenizer exceeds maximum supported size of {} MiB",
                MAX_CUSTOM_TOKENIZER_BYTES / (1024 * 1024)
            )));
        }
        let load_custom = || -> Result<(Engine, Cow<'static, str>), Error> {
            Ok(match format {
                CustomFormat::HuggingFaceJson => (
                    load_hf_json_engine(bytes, None)?,
                    Cow::Borrowed("tokenizer.json"),
                ),
                CustomFormat::Tiktoken { pattern } => {
                    let pat_hash = sha256_hex(pattern.as_bytes());
                    (
                        Engine::Ranked(Box::new(ranked::load(
                            bytes,
                            &synthetic_ranked_artifact("tiktoken", Some(pattern), "", bytes.len()),
                        )?)),
                        Cow::Owned(format!("tiktoken:{}", &pat_hash[..16])),
                    )
                }
                CustomFormat::Tekken => (
                    Engine::Ranked(Box::new(ranked::load(
                        bytes,
                        &synthetic_ranked_artifact("tekken", None, "", bytes.len()),
                    )?)),
                    Cow::Borrowed("tekken"),
                ),
                CustomFormat::SentencePiece => {
                    #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
                    {
                        (
                            Engine::SentencePiece(Box::new(Spm::load(bytes)?)),
                            Cow::Borrowed("sentencepiece"),
                        )
                    }
                    #[cfg(not(any(feature = "native-spm", feature = "portable-spm")))]
                    {
                        return Err(Error::Unsupported(
                            "SentencePiece custom tokenizers require portable-spm or native-spm"
                                .into(),
                        ));
                    }
                }
            })
        };
        #[cfg(feature = "parallel")]
        let (digest, (engine, fmt_label)) =
            if bytes.len() >= 1_048_576 && rayon::current_num_threads() > 1 {
                let (digest, loaded) = rayon::join(|| sha256_hex(bytes), load_custom);
                (digest, loaded?)
            } else {
                (sha256_hex(bytes), load_custom()?)
            };
        #[cfg(not(feature = "parallel"))]
        let (digest, (engine, fmt_label)) = (sha256_hex(bytes), load_custom()?);
        let custom_model = Model {
            id: name.to_owned(),
            provider: "custom".into(),
            task: "generation".into(),
            released: None,
            limits: None,
            backend: Backend::Artifact,
            artifact: None,
            pdf: None,
            vision: None,
            video: None,
            audio: None,
            single_user: false,
        };
        Ok(Self {
            revisions: recount::Cache::default(),
            model: Cow::Owned(custom_model),
            requested_alias: None,
            engine: Arc::new(engine),
            quality: Quality::Exact,
            snapshot_fallback: false,
            method: format!("custom:{fmt_label}:{digest}"),
        })
    }

    /// Construct a counter directly from a local tokenizer file on disk.
    #[cfg(feature = "fs")]
    pub fn from_tokenizer_file(
        name: &str,
        format: CustomFormat,
        path: impl AsRef<Path>,
    ) -> Result<Self, Error> {
        use std::io::Read;
        let file = file_input::input(path.as_ref()).map_err(|err| {
            if err.kind() == std::io::ErrorKind::InvalidInput {
                Error::Invalid("custom tokenizer path is not a regular file".into())
            } else {
                Error::Io(err)
            }
        })?;
        let meta = file.metadata()?;
        if meta.len() > MAX_CUSTOM_TOKENIZER_BYTES as u64 {
            return Err(Error::Artifact(format!(
                "custom tokenizer file exceeds maximum supported size of {} MiB",
                MAX_CUSTOM_TOKENIZER_BYTES / (1024 * 1024)
            )));
        }
        let mut bytes = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
        file.take(MAX_CUSTOM_TOKENIZER_BYTES as u64 + 1)
            .read_to_end(&mut bytes)?;
        Self::from_tokenizer_bytes(name, format, &bytes)
    }

    fn from_catalog(
        id: &str,
        model: &'static Model,
        engine: Arc<Engine>,
        quality: Quality,
        method: String,
        snapshot_fallback: bool,
    ) -> Self {
        let (quality, method) = if snapshot_fallback {
            (Quality::Estimate, format!("snapshot_alias:{method}"))
        } else {
            (quality, method)
        };
        Self {
            revisions: recount::Cache::default(),
            model: Cow::Borrowed(model),
            requested_alias: (id != model.id).then(|| Arc::from(id)),
            engine,
            quality,
            snapshot_fallback,
            method,
        }
    }

    fn from_engine(
        id: &str,
        model: &'static Model,
        pin: &Artifact,
        engine: Arc<Engine>,
        snapshot_fallback: bool,
    ) -> Self {
        Self::from_catalog(
            id,
            model,
            engine,
            if model.backend == Backend::Artifact {
                Quality::Exact
            } else {
                Quality::Estimate
            },
            format!(
                "{}{}:{}",
                match catalog::inference_basis(model) {
                    Some("partial_fit") => "partial:",
                    Some("configured_model") => "configured:",
                    Some(_) => "inferred:",
                    None => "",
                },
                match pin.format.as_deref() {
                    Some("xai_tok") => "grok_ascii_words_v1",
                    None | Some("tokenizer.json") if pin.pattern.is_some() =>
                        "tokenizer.json+split",
                    Some(format) => format,
                    None => "tokenizer.json",
                },
                pin.sha256
            ),
            snapshot_fallback,
        )
    }

    /// Catalog metadata for the resolved model backing this counter.
    #[must_use]
    pub fn model(&self) -> &Model {
        self.model.as_ref()
    }

    fn requested_id(&self) -> &str {
        self.requested_alias.as_deref().unwrap_or(&self.model.id)
    }

    /// Does a request target this counter's model, including reviewed aliases?
    ///
    /// A dated ID that only resolves through a fallback requires a counter
    /// opened for that specific ID. Other dates may have separate prices.
    #[must_use]
    pub fn matches_model(&self, id: &str) -> bool {
        id == self.requested_id()
            || matches!(catalog::resolve_model(id), Some((model, false)) if model.id == self.model.id)
    }

    /// Capabilities for this counter's requested ID, including any dated-snapshot
    /// fallback. Use [`Self::text_quality`] for the current cache state.
    #[must_use]
    pub fn capabilities(&self) -> ModelCapabilities {
        let mut caps = self
            .model
            .capabilities_for_resolution(self.snapshot_fallback);
        if self.model.provider == "custom" {
            caps.raw_text.quality_with_cache = self.quality;
            caps.raw_text.quality_without_cache = self.quality;
        }
        caps
    }
    /// Raw input content. The tokenizer's added-token matching is retained for HF
    /// artifacts; automatic special tokens, padding and truncation are disabled.
    pub fn text(&self, text: &str) -> Result<Count, Error> {
        Ok(Count {
            tokens: self.text_tokens(text)?,
            quality: self.quality,
            unit: CountUnit::Tokens,
            method: self.method.clone(),
        })
    }

    /// Count raw input text with explicit [`SpecialTokens`] control (`Default`, `OrdinaryOnly`, or `AllowAll`).
    pub fn text_with_special(&self, text: &str, special: SpecialTokens) -> Result<Count, Error> {
        let tokens = self.text_tokens_with_special(text, special)?;
        let method = match special {
            SpecialTokens::Default => self.method.clone(),
            SpecialTokens::OrdinaryOnly => format!("ordinary:{}", self.method),
            SpecialTokens::AllowAll => format!("allow_special:{}", self.method),
        };
        Ok(Count {
            tokens,
            quality: self.quality,
            unit: CountUnit::Tokens,
            method,
        })
    }

    /// Count raw input tokens with explicit [`SpecialTokens`] control without allocating a method label.
    pub fn text_tokens_with_special(
        &self,
        text: &str,
        special: SpecialTokens,
    ) -> Result<u64, Error> {
        if special == SpecialTokens::Default {
            return self.text_tokens(text);
        }
        let tokens = match (self.engine.as_ref(), special) {
            (Engine::Bpe(bpe), SpecialTokens::AllowAll) if self.model.uses_harmony() => {
                bpe.count_with_harmony_tokens(text) as u64
            }
            (Engine::Bpe(bpe), SpecialTokens::AllowAll) => {
                bpe.count_with_special_tokens(text) as u64
            }
            (Engine::Ranked(bpe), SpecialTokens::AllowAll) => {
                if !bpe.has_special_tokens() {
                    return Err(Error::Unsupported(format!(
                        "SpecialTokens::AllowAll is unavailable for {} (no special-token table)",
                        self.model.id
                    )));
                }
                bpe.count_with_special_tokens(text) as u64
            }
            (Engine::Kimi(bpe), SpecialTokens::AllowAll) => {
                let is_k3 = self
                    .model
                    .artifact
                    .as_deref()
                    .and_then(artifact)
                    .and_then(|pin| pin.user_template.as_ref())
                    .is_some_and(|t| t.style == TemplateStyle::KimiK3);
                if is_k3 {
                    return Err(Error::Unsupported(format!(
                        "SpecialTokens::AllowAll is unavailable for {} (Kimi K3 control table not bundled)",
                        self.model.id
                    )));
                }
                ranked::kimi_k2_message_content(bpe, text) as u64
            }
            (Engine::GrokUnicode, SpecialTokens::AllowAll) => {
                grok::count_with_special_tokens(text)?
            }
            (Engine::NovaDigits, SpecialTokens::AllowAll) => nova::count_with_special_tokens(text)?,
            (
                Engine::GrokWords(_)
                | Engine::Inkling(_)
                | Engine::ClaudeLegacy
                | Engine::ClaudeModern(_),
                SpecialTokens::AllowAll,
            ) => {
                return Err(Error::Unsupported(format!(
                    "SpecialTokens::AllowAll is unavailable for {} (no special-token table)",
                    self.model.id
                )));
            }
            (Engine::Bpe(bpe), SpecialTokens::OrdinaryOnly) => bpe.count_ordinary(text) as u64,
            (Engine::Ranked(bpe), SpecialTokens::OrdinaryOnly) => bpe.count_ordinary(text) as u64,
            (Engine::DashScope(bpe), SpecialTokens::OrdinaryOnly) => {
                ranked::dashscope_count_ordinary(bpe, text) as u64
            }
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            (Engine::SentencePiece(sp), SpecialTokens::OrdinaryOnly) => sp.count_ordinary(text)?,
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            (Engine::Gemini4(sp), SpecialTokens::OrdinaryOnly) => {
                gemini4::count_ordinary(sp, text)?
            }
            (Engine::HfBpe(bpe), SpecialTokens::OrdinaryOnly) => bpe.count_ordinary(text),
            (Engine::HfMetaspaceBpe(bpe), SpecialTokens::OrdinaryOnly) => bpe.count_ordinary(text),
            (Engine::WordPiece(wp), SpecialTokens::OrdinaryOnly) => wp.count_ordinary(text),
            (Engine::HfUnigram(uni), SpecialTokens::OrdinaryOnly) => uni.count_ordinary(text),
            #[cfg(feature = "hf-tokenizers")]
            (Engine::HuggingFace(hf), SpecialTokens::OrdinaryOnly) => hf
                .ordinary_tokenizer()?
                .encode_fast(text, false)
                .map_err(|e| Error::Tokenization(e.to_string()))?
                .len() as u64,
            // DashScope, HF JSON, and SentencePiece already recognize their registered special/
            // added/user-defined tokens under `Default`, and Grok/Nova/Inkling/Kimi/Claude count
            // ordinary text under `Default`.
            _ => self.text_tokens(text)?,
        };
        Ok(tokens)
    }

    /// Count without allocating a method label for each string.
    pub fn text_tokens(&self, text: &str) -> Result<u64, Error> {
        let tokens = match self.engine.as_ref() {
            Engine::DashScope(bpe) => ranked::dashscope_count(bpe, text) as u64,
            Engine::NovaDigits => nova::count(text)?,
            Engine::GrokUnicode => grok::count(text)?,
            Engine::GrokWords(words) => grok::count_with_word_ranks(words, text)?,
            Engine::Inkling(encoder) => encoder.count(text)?,
            Engine::Ranked(bpe) => bpe.count_ordinary(text) as u64,
            Engine::Kimi(bpe) => ranked::kimi_count(bpe, text) as u64,
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::Gemini4(sp) => gemini4::count(sp, text)?,
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::SentencePiece(sp) => sp.count(text)?,
            Engine::ClaudeLegacy => claude_legacy::count(text),
            Engine::ClaudeModern(tokenizer) => tokenizer.content_count(text),
            Engine::Bpe(bpe) => bpe.count_ordinary(text) as u64,
            Engine::HfBpe(bpe) => bpe.count(text),
            Engine::HfMetaspaceBpe(bpe) => bpe.count(text),
            Engine::WordPiece(wp) => wp.count(text),
            Engine::HfUnigram(uni) => uni.count(text),
            #[cfg(feature = "hf-tokenizers")]
            Engine::HuggingFace(hf) => hf
                .default
                .encode_fast(text, false)
                .map_err(|e| Error::Tokenization(e.to_string()))?
                .len() as u64,
        };
        Ok(tokens)
    }

    /// Return exact UTF-8 byte ranges (`start..end`) for each token in `text` on supported BPE and
    /// SentencePiece BPE backends (OpenAI `o200k`/`cl100k`, Mistral Tekken, Qwen tiktoken,
    /// native `tokenizer.json` ByteLevel-BPE without non-ASCII NFC rewrites, identity
    /// Metaspace BPE like Gemma 4 & Amazon Ergo, and SentencePiece BPE like Gemini 2.0–4).
    ///
    /// Note that byte-level BPE and byte-fallback models may split a multi-byte UTF-8 scalar across
    /// multiple tokens, so individual range endpoints are raw UTF-8 byte offsets into `text.as_bytes()`
    /// rather than guaranteed `&str` char boundaries. Custom tokenizers with unmatched regex gaps,
    /// `Removed` splitters, or `unk_token: None` without byte fallback may omit dropped bytes.
    ///
    /// Returns [`Error::Unsupported`] for backends that do not expose exact source byte spans
    /// (such as Claude's reconstructed DFA or non-identity normalized tokenizers).
    pub fn token_spans(&self, text: &str) -> Result<Vec<std::ops::Range<usize>>, Error> {
        #[cfg(feature = "parallel")]
        if let Some(parts) = self.token_spans_parallel_parts(text)? {
            let total_len: usize = parts.iter().map(Vec::len).sum();
            let mut out = Vec::with_capacity(total_len);
            for part in parts {
                out.extend(part);
            }
            return Ok(out);
        }
        self.token_spans_serial(text)
    }

    /// Internal chunked variant of [`Self::token_spans`] that preserves parallel chunk partitions
    /// without a serial O(N) flatten copy for callers like [`Self::chunk_with`].
    pub(crate) fn token_spans_chunked(&self, text: &str) -> Result<TokenSpans, Error> {
        #[cfg(feature = "parallel")]
        if let Some(parts) = self.token_spans_parallel_parts(text)? {
            return Ok(TokenSpans::from_parts(parts));
        }
        Ok(TokenSpans::Flat(self.token_spans_serial(text)?))
    }

    #[cfg(feature = "parallel")]
    fn token_spans_parallel_parts(
        &self,
        text: &str,
    ) -> Result<Option<Vec<Vec<std::ops::Range<usize>>>>, Error> {
        if self.is_span_newline_isolated_for(text)
            && let Some(_permit) = backends::split_permit(text.len())
        {
            let chunk_bytes = if matches!(self.engine.as_ref(), Engine::Kimi(_)) {
                backends::PARALLEL_MIN_CHUNK_BYTES
            } else {
                (text.len() / rayon::current_num_threads().max(1))
                    .max(backends::PARALLEL_MIN_CHUNK_BYTES)
            };
            let splits = match self.engine.as_ref() {
                Engine::Bpe(_)
                | Engine::GrokUnicode
                | Engine::GrokWords(_)
                | Engine::NovaDigits => {
                    backends::bpe::find_safe_bpe_splits(text, chunk_bytes, true)
                }
                Engine::Inkling(enc) if enc.is_o200k_fast() => {
                    backends::bpe::find_safe_bpe_splits(text, chunk_bytes, true)
                }
                Engine::Ranked(bpe) | Engine::Kimi(bpe) => {
                    backends::bpe::find_safe_bpe_splits(text, chunk_bytes, bpe.is_inline_safe())
                }
                Engine::HfBpe(bpe) => {
                    backends::bpe::find_safe_bpe_splits(text, chunk_bytes, bpe.can_inline_split())
                }
                Engine::HfMetaspaceBpe(bpe) => match bpe.stream_space_cross_prev() {
                    Some(crosses) => backends::hf_metaspace_bpe::find_safe_metaspace_splits(
                        text,
                        crosses,
                        chunk_bytes,
                        true,
                    ),
                    None => backends::hf_metaspace_bpe::find_safe_metaspace_splits(
                        text,
                        &[true; 256],
                        chunk_bytes,
                        false,
                    ),
                },
                #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
                Engine::SentencePiece(sp) | Engine::Gemini4(sp) => {
                    match sp.stream_space_cross_prev() {
                        Some(crosses) => backends::hf_metaspace_bpe::find_safe_metaspace_splits(
                            text,
                            crosses,
                            chunk_bytes,
                            true,
                        ),
                        None => Vec::new(),
                    }
                }
                _ => Vec::new(),
            };
            if splits.len() >= 3 {
                use rayon::prelude::*;
                let parts: Result<Vec<Vec<std::ops::Range<usize>>>, Error> = (0..splits.len() - 1)
                    .into_par_iter()
                    .map(|i| {
                        let base = splits[i];
                        let chunk = &text[base..splits[i + 1]];
                        let mut v = Vec::with_capacity(chunk.len() / 3 + 4);
                        self.token_spans_with_base(chunk, base, &mut v)?;
                        Ok(v)
                    })
                    .collect();
                return Ok(Some(parts?));
            }
        }
        Ok(None)
    }

    fn token_spans_serial(&self, text: &str) -> Result<Vec<std::ops::Range<usize>>, Error> {
        let flat = match self.engine.as_ref() {
            Engine::Bpe(bpe) => bpe.token_spans(text),
            Engine::Ranked(bpe) => bpe.token_spans(text),
            Engine::Kimi(bpe) => {
                let mut out = Vec::with_capacity(text.len() / 3 + 4);
                ranked::kimi_token_spans_into(bpe, text, &mut out);
                out
            }
            Engine::Inkling(enc) => {
                let mut out = Vec::with_capacity(text.len() / 3 + 4);
                enc.token_spans_into(text, &mut out)?;
                out
            }
            Engine::GrokUnicode => {
                let mut out = Vec::with_capacity(text.len() / 3 + 4);
                grok::token_spans_into(text, &mut out)?;
                out
            }
            Engine::GrokWords(words) => {
                let mut out = Vec::with_capacity(text.len() / 3 + 4);
                grok::token_spans_with_word_ranks_into(words, text, &mut out)?;
                out
            }
            Engine::NovaDigits => {
                let mut out = Vec::with_capacity(text.len() / 3 + 4);
                nova::token_spans_into(text, &mut out)?;
                out
            }
            Engine::HfBpe(bpe) => bpe.token_spans(text).ok_or_else(|| {
                Error::Unsupported(format!(
                    "token byte spans are unavailable when normalization may rewrite the source for {}",
                    self.model.id
                ))
            })?,
            Engine::HfMetaspaceBpe(bpe) => bpe.token_spans(text).ok_or_else(|| {
                Error::Unsupported(format!(
                    "token byte spans require identity space-replacement normalization for {}",
                    self.model.id
                ))
            })?,
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::SentencePiece(sp) => sp.token_spans(text)?.ok_or_else(|| {
                Error::Unsupported(format!(
                    "token byte spans require identity-space SentencePiece BPE for {}",
                    self.model.id
                ))
            })?,
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::Gemini4(sp) => backends::gemini4::token_spans(sp, text)?.ok_or_else(|| {
                Error::Unsupported(format!(
                    "token byte spans are unavailable for {}",
                    self.model.id
                ))
            })?,
            _ => {
                return Err(Error::Unsupported(format!(
                    "token byte spans are not supported for {} ({})",
                    self.model.id, self.method
                )));
            }
        };
        Ok(flat)
    }

    /// Return exact UTF-8 byte spans for every token, reusing `out`'s allocation.
    pub(crate) fn token_spans_into(
        &self,
        text: &str,
        out: &mut Vec<std::ops::Range<usize>>,
    ) -> Result<(), Error> {
        self.token_spans_with_base(text, 0, out)
    }

    /// Return exact UTF-8 byte spans shifted by `base` in a single pass (avoids a second shift loop
    /// during parallel `token_spans` assembly).
    pub(crate) fn token_spans_with_base(
        &self,
        text: &str,
        base: usize,
        out: &mut Vec<std::ops::Range<usize>>,
    ) -> Result<(), Error> {
        let shift = |v: &mut [std::ops::Range<usize>]| {
            if base > 0 {
                for r in v {
                    r.start += base;
                    r.end += base;
                }
            }
        };
        match self.engine.as_ref() {
            Engine::Bpe(bpe) => {
                bpe.token_spans_with_base(text, base, out);
                Ok(())
            }
            Engine::Ranked(bpe) => {
                bpe.token_spans_with_base(text, base, out);
                Ok(())
            }
            Engine::Kimi(bpe) => {
                ranked::kimi_token_spans_into(bpe, text, out);
                shift(out);
                Ok(())
            }
            Engine::Inkling(enc) => enc.token_spans_with_base(text, base, out),
            Engine::GrokUnicode => {
                grok::token_spans_into(text, out)?;
                shift(out);
                Ok(())
            }
            Engine::GrokWords(words) => {
                grok::token_spans_with_word_ranks_into(words, text, out)?;
                shift(out);
                Ok(())
            }
            Engine::NovaDigits => {
                nova::token_spans_into(text, out)?;
                shift(out);
                Ok(())
            }
            Engine::HfBpe(bpe) => {
                if bpe.token_spans_with_base(text, base, out) {
                    Ok(())
                } else {
                    Err(Error::Unsupported(format!(
                        "token byte spans are unavailable when normalization may rewrite the source for {}",
                        self.model.id
                    )))
                }
            }
            Engine::HfMetaspaceBpe(bpe) => {
                if bpe.token_spans_with_base(text, base, out) {
                    Ok(())
                } else {
                    Err(Error::Unsupported(format!(
                        "token byte spans require identity space-replacement for {}",
                        self.model.id
                    )))
                }
            }
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::SentencePiece(sp) => {
                out.clear();
                if sp.append_token_spans_into(text, base, out)? {
                    Ok(())
                } else {
                    Err(Error::Unsupported(format!(
                        "token byte spans require identity-space SentencePiece BPE for {}",
                        self.model.id
                    )))
                }
            }
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::Gemini4(sp) => {
                if backends::gemini4::token_spans_with_base(sp, text, base, out)? {
                    Ok(())
                } else {
                    Err(Error::Unsupported(format!(
                        "token byte spans are unavailable for {}",
                        self.model.id
                    )))
                }
            }
            _ => Err(Error::Unsupported(format!(
                "token byte spans are not supported for {} ({})",
                self.model.id, self.method
            ))),
        }
    }

    pub(crate) fn is_span_newline_isolated(&self) -> bool {
        match self.engine.as_ref() {
            Engine::Bpe(bpe) => bpe.is_nl_safe(),
            Engine::Ranked(bpe) => bpe.is_nl_safe(),
            Engine::Inkling(enc) => enc.is_o200k_fast(),
            Engine::GrokUnicode | Engine::GrokWords(_) | Engine::NovaDigits => true,
            Engine::HfBpe(bpe) => bpe.can_nl_split() || bpe.can_nl_lstrip_barrier_split(),
            Engine::HfMetaspaceBpe(bpe) => bpe.is_nl_safe_split(),
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::SentencePiece(sp) | Engine::Gemini4(sp) => sp.is_nl_isolated(),
            _ => false,
        }
    }

    pub(crate) fn is_span_newline_isolated_for(&self, text: &str) -> bool {
        match self.engine.as_ref() {
            Engine::Kimi(bpe) => bpe.is_nl_safe() && ranked::kimi_single_chunk(text),
            Engine::HfBpe(bpe) => {
                bpe.can_nl_split()
                    || bpe.can_nl_lstrip_barrier_split()
                    || (bpe.can_nfkc_nl_split() && bpe.has_isolated_nl_literal() && text.is_ascii())
            }
            _ => self.is_span_newline_isolated(),
        }
    }

    #[inline]
    pub(crate) fn is_kimi(&self) -> bool {
        matches!(self.engine.as_ref(), Engine::Kimi(_))
    }

    #[inline]
    pub(crate) fn count_kimi_ordinary(&self, text: &str) -> u64 {
        match self.engine.as_ref() {
            Engine::Kimi(bpe) => bpe.count_ordinary(text) as u64,
            _ => unreachable!("count_kimi_ordinary called on non-Kimi engine"),
        }
    }

    #[inline]
    pub(crate) fn count_kimi_tail(&self, text: &str, state: ranked::KimiStreamState) -> u64 {
        match self.engine.as_ref() {
            Engine::Kimi(bpe) => ranked::kimi_count_from(bpe, text, state),
            _ => unreachable!("count_kimi_tail called on non-Kimi engine"),
        }
    }
}

/// Chunked or flat storage for exact token byte spans so `chunk_with` avoids a serial O(N)
/// flatten copy after parallel `token_spans` computation.
pub(crate) enum TokenSpans {
    Flat(Vec<std::ops::Range<usize>>),
    #[cfg(feature = "parallel")]
    Chunked {
        parts: Vec<Vec<std::ops::Range<usize>>>,
        part_starts: Vec<usize>,
        part_end_bytes: Vec<usize>,
    },
}

impl TokenSpans {
    #[cfg(feature = "parallel")]
    fn from_parts(raw_parts: Vec<Vec<std::ops::Range<usize>>>) -> Self {
        let mut parts = Vec::with_capacity(raw_parts.len());
        let mut part_starts = Vec::with_capacity(raw_parts.len() + 1);
        let mut part_end_bytes = Vec::with_capacity(raw_parts.len());
        let mut acc = 0usize;
        for part in raw_parts {
            if let Some(last) = part.last() {
                part_starts.push(acc);
                part_end_bytes.push(last.end);
                acc += part.len();
                parts.push(part);
            }
        }
        part_starts.push(acc);
        Self::Chunked {
            parts,
            part_starts,
            part_end_bytes,
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Flat(v) => v.len(),
            #[cfg(feature = "parallel")]
            Self::Chunked { part_starts, .. } => *part_starts.last().unwrap_or(&0),
        }
    }

    #[inline]
    pub(crate) fn get(&self, idx: usize) -> Option<&std::ops::Range<usize>> {
        match self {
            Self::Flat(v) => v.get(idx),
            #[cfg(feature = "parallel")]
            Self::Chunked {
                parts, part_starts, ..
            } => {
                if idx >= *part_starts.last().unwrap_or(&0) {
                    return None;
                }
                let p = part_starts.partition_point(|&s| s <= idx).saturating_sub(1);
                parts.get(p).and_then(|v| v.get(idx - part_starts[p]))
            }
        }
    }

    /// Fused exact-boundary check: returns `Some(idx)` iff `span[idx - 1].end == pos` and
    /// `span[idx].start == pos` within `lo..hi`, avoiding separate `get()` lookups in chunked mode.
    #[inline]
    pub(crate) fn exact_boundary_at(&self, lo: usize, hi: usize, pos: usize) -> Option<usize> {
        if lo >= hi {
            return None;
        }
        match self {
            Self::Flat(v) => {
                let idx = lo + v[lo..hi].partition_point(|r| r.end <= pos);
                (idx > 0 && v[idx - 1].end == pos && v.get(idx).is_some_and(|r| r.start == pos))
                    .then_some(idx)
            }
            #[cfg(feature = "parallel")]
            Self::Chunked {
                parts,
                part_starts,
                part_end_bytes,
            } => {
                let p = part_end_bytes.partition_point(|&eb| eb <= pos);
                if p == parts.len() {
                    return None;
                }
                let p_start = part_starts[p];
                let p_end = part_starts[p + 1];
                if p_end <= lo || p_start > hi {
                    return None;
                }
                let local_lo = lo.saturating_sub(p_start);
                let local_hi = hi.min(p_end) - p_start;
                let local_idx =
                    local_lo + parts[p][local_lo..local_hi].partition_point(|r| r.end <= pos);
                let idx = p_start + local_idx;
                if idx == 0 {
                    return None;
                }
                let prev_end = if local_idx > 0 {
                    parts[p][local_idx - 1].end
                } else {
                    part_end_bytes[p - 1]
                };
                if prev_end != pos {
                    return None;
                }
                let cur_start = if local_idx < parts[p].len() {
                    parts[p][local_idx].start
                } else {
                    parts.get(p + 1).and_then(|next| next.first())?.start
                };
                (cur_start == pos).then_some(idx)
            }
        }
    }

    /// First global index in `lo..hi` whose span has `r.end > pos` (or `hi` if all `<= pos`).
    #[inline]
    pub(crate) fn partition_point_end(&self, lo: usize, hi: usize, pos: usize) -> usize {
        if lo >= hi {
            return lo;
        }
        match self {
            Self::Flat(v) => lo + v[lo..hi].partition_point(|r| r.end <= pos),
            #[cfg(feature = "parallel")]
            Self::Chunked {
                parts,
                part_starts,
                part_end_bytes,
            } => {
                let p = part_end_bytes.partition_point(|&eb| eb <= pos);
                if p == parts.len() {
                    return hi;
                }
                let p_start = part_starts[p];
                let p_end = part_starts[p + 1];
                if p_end <= lo {
                    return lo;
                }
                if p_start >= hi {
                    return hi;
                }
                let local_lo = lo.saturating_sub(p_start);
                let local_hi = hi.min(p_end) - p_start;
                p_start + local_lo + parts[p][local_lo..local_hi].partition_point(|r| r.end <= pos)
            }
        }
    }

    /// Advance `cursor` to the first span index `>= cursor` with `span.start >= start_byte`.
    #[inline]
    pub(crate) fn advance_start_cursor(&self, cursor: usize, start_byte: usize) -> usize {
        let len = self.len();
        if cursor >= len {
            return len;
        }
        match self {
            Self::Flat(v) => cursor + v[cursor..].partition_point(|r| r.start < start_byte),
            #[cfg(feature = "parallel")]
            Self::Chunked {
                parts,
                part_starts,
                part_end_bytes,
            } => {
                // Any part with `part_end_bytes[p] <= start_byte` has all `r.start < r.end <= start_byte`.
                let mut p = part_end_bytes.partition_point(|&eb| eb <= start_byte);
                while p < parts.len() {
                    let p_start = part_starts[p];
                    let p_end = part_starts[p + 1];
                    if p_end <= cursor {
                        p += 1;
                        continue;
                    }
                    let local_lo = cursor.saturating_sub(p_start);
                    let rel = parts[p][local_lo..].partition_point(|r| r.start < start_byte);
                    let idx = p_start + local_lo + rel;
                    if idx < p_end {
                        return idx;
                    }
                    p += 1;
                }
                len
            }
        }
    }
}

/// Borrowed per-worker token-piece cache hoisted on the worker's stack across sampled windows
/// sharing a document lifetime `'a` in [`Counter::estimate_sampled`] (zero heap allocation).
pub(crate) enum SampleCache<'a, 'c> {
    None,
    MergeUsize(&'c mut backends::bpe::MergeCache<'a, usize>),
    MergeU64(&'c mut backends::bpe::MergeCache<'a, u64>),
    #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
    MergeSpm(&'c mut backends::bpe::MergeCache<'a, (u64, bool)>),
    Claude(&'c mut claude::ClaudeCache<'a>),
}

impl Counter {
    /// Run `f` with a stack-allocated [`SampleCache`] matched to this counter's active backend
    /// (zero heap allocation and zero allocator contention across parallel workers).
    #[inline(never)]
    pub(crate) fn with_sample_cache<'a, R>(
        &self,
        f: impl FnOnce(&mut SampleCache<'a, '_>) -> R,
    ) -> R {
        match self.engine.as_ref() {
            Engine::Bpe(_) | Engine::Ranked(_) | Engine::Kimi(_) | Engine::HfBpe(_) => {
                let mut c = backends::bpe::MergeCache::<usize>::new();
                let mut sc = SampleCache::MergeUsize(&mut c);
                f(&mut sc)
            }
            Engine::HfMetaspaceBpe(_) | Engine::HfUnigram(_) => {
                let mut c = backends::bpe::MergeCache::<u64>::new();
                let mut sc = SampleCache::MergeU64(&mut c);
                f(&mut sc)
            }
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::SentencePiece(_) | Engine::Gemini4(_) => {
                let mut c = backends::bpe::MergeCache::<(u64, bool)>::new();
                let mut sc = SampleCache::MergeSpm(&mut c);
                f(&mut sc)
            }
            Engine::ClaudeModern(_) => {
                let mut c = claude::ClaudeCache::new();
                let mut sc = SampleCache::Claude(&mut c);
                f(&mut sc)
            }
            _ => {
                let mut sc = SampleCache::None;
                f(&mut sc)
            }
        }
    }

    /// True when `window` is guaranteed to succeed under `token_spans_into` with zero
    /// start-of-string prefix dependence and exact zero-crossing seams via `find_stream_flush_cut`.
    pub(crate) fn supports_edge_seam_split(&self, window: &str) -> bool {
        match self.engine.as_ref() {
            Engine::Bpe(bpe) => bpe.is_nl_safe(),
            Engine::Ranked(bpe) => bpe.is_nl_safe(),
            Engine::Kimi(bpe) => bpe.is_nl_safe() && ranked::kimi_single_chunk(window),
            Engine::Inkling(enc) => enc.is_o200k_fast(),
            Engine::GrokUnicode | Engine::GrokWords(_) | Engine::NovaDigits => true,
            Engine::HfBpe(bpe) => bpe.supports_token_spans_for(window),
            Engine::HfMetaspaceBpe(bpe) => bpe.supports_token_spans(),
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::SentencePiece(sp) | Engine::Gemini4(sp) => {
                sp.supports_token_spans() && sp.is_nl_isolated()
            }
            _ => false,
        }
    }

    /// Count an interior slice of a larger document reusing a hoisted per-worker [`SampleCache`].
    pub(crate) fn count_interior_with_cache<'a>(
        &self,
        text: &'a str,
        cache: &mut SampleCache<'a, '_>,
    ) -> Result<u64, Error> {
        match (self.engine.as_ref(), cache) {
            (Engine::Bpe(bpe), SampleCache::MergeUsize(c)) => {
                Ok(bpe.count_ordinary_with_cache(text, c) as u64)
            }
            (Engine::Ranked(bpe), SampleCache::MergeUsize(c)) => {
                Ok(bpe.count_ordinary_with_cache(text, c) as u64)
            }
            (Engine::Kimi(bpe), SampleCache::MergeUsize(c)) if ranked::kimi_single_chunk(text) => {
                Ok(bpe.count_ordinary_with_cache(text, c) as u64)
            }
            (Engine::HfBpe(bpe), SampleCache::MergeUsize(c)) => Ok(bpe.count_with_cache(text, c)),
            (Engine::HfMetaspaceBpe(bpe), SampleCache::MergeU64(c)) => {
                Ok(bpe.count_interior_with_cache(text, c))
            }
            (Engine::HfUnigram(uni), SampleCache::MergeU64(c)) => {
                Ok(uni.count_interior_with_cache(text, c))
            }
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            (Engine::SentencePiece(sp), SampleCache::MergeSpm(c)) => {
                sp.count_interior_with_cache(text, c)
            }
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            (Engine::Gemini4(sp), SampleCache::MergeSpm(c)) => {
                backends::gemini4::count_with_cache(sp, text, c)
            }
            (Engine::ClaudeModern(tokenizer), SampleCache::Claude(c)) => {
                Ok(tokenizer.interior_count_with_cache(text, c))
            }
            _ => self.count_interior_slice(text),
        }
    }
}

impl Counter {
    /// Count an interior slice of a larger document without prompt-start framing or synthetic
    /// document-start prefixes (e.g. Claude `frame_bow`/`frame_tail` or Unigram `orig_start == 0`).
    pub(crate) fn count_interior_slice(&self, text: &str) -> Result<u64, Error> {
        match self.engine.as_ref() {
            Engine::ClaudeModern(tokenizer) => Ok(tokenizer.interior_count(text)),
            Engine::ClaudeLegacy => Ok(backends::claude_legacy::count_interior(text)),
            Engine::HfMetaspaceBpe(bpe) => Ok(bpe.count_interior(text)),
            Engine::HfUnigram(uni) => Ok(uni.count_interior(text)),
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::SentencePiece(sp) => sp.count_interior(text),
            _ => self.text_tokens(text),
        }
    }

    /// Extra trailing bytes that [`StreamCounter`] must retain when an engine relies on
    /// runtime blocking-marker checks (so future deltas cannot complete a blocking added
    /// token overlapping the flush boundary). Returns `0` for statically seam-safe engines.
    pub(crate) fn stream_blocking_tail_margin(&self) -> usize {
        match self.engine.as_ref() {
            Engine::WordPiece(wp) if !wp.can_ws_split() => wp.blocking_max_len().saturating_add(4),
            Engine::HfBpe(bpe)
                if bpe.can_nl_split()
                    && !bpe.can_inline_space_split()
                    && !(!bpe.stages_inline_safe() && bpe.can_punct_space_split())
                    && bpe.blocking_inline_max_len() > 0
                    && bpe.blocking_inline_max_len() <= 128 =>
            {
                bpe.blocking_inline_max_len().saturating_add(4)
            }
            Engine::HfBpe(bpe)
                if !bpe.can_nl_split()
                    && !bpe.can_nl_lstrip_barrier_split()
                    && !bpe.can_nfkc_nl_split()
                    && !bpe.can_gpt2_nl_split()
                    && bpe.blocking_max_len() > 0 =>
            {
                bpe.blocking_max_len().saturating_add(4)
            }
            Engine::HfMetaspaceBpe(bpe)
                if !bpe.can_stream_split_static()
                    && !bpe.can_precompiled_prepend_seam_static()
                    && bpe.blocking_max_len() > 0 =>
            {
                bpe.blocking_max_len().saturating_add(4)
            }
            Engine::HfUnigram(uni)
                if !uni.can_seam_split_static() && uni.blocking_max_len() > 0 =>
            {
                uni.blocking_max_len().saturating_add(4)
            }
            _ => 0,
        }
    }

    /// True when `text` as a whole can be split along stream seams (checked once up front by
    /// `chunk_with_seams` so runtime blocking-marker models avoid rescanning `text` per cut).
    pub(crate) fn stream_seams_ready(&self, text: &str) -> bool {
        match self.engine.as_ref() {
            Engine::Bpe(bpe) => bpe.is_nl_safe(),
            Engine::Ranked(bpe) => bpe.is_nl_safe(),
            Engine::Kimi(bpe) => bpe.is_nl_safe() && ranked::kimi_single_chunk(text),
            Engine::GrokUnicode | Engine::GrokWords(_) | Engine::NovaDigits => true,
            Engine::Inkling(enc) => enc.is_o200k_fast(),
            Engine::HfBpe(bpe) => bpe.can_nl_split_in(text) || bpe.can_line_ends_inline_split(),
            Engine::HfMetaspaceBpe(bpe) => bpe.can_nl_split_in(text),
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::SentencePiece(sp) => sp.can_stream_seam(),
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::Gemini4(sp) => sp.is_nl_isolated(),
            Engine::WordPiece(wp) => wp.can_ws_split_in(text),
            Engine::ClaudeModern(_) | Engine::ClaudeLegacy => true,
            Engine::HfUnigram(uni) => uni.can_seam_split_in(text),
            _ => false,
        }
    }

    /// Find the rightmost mathematically proven zero-crossing flush seam in `[min_cut, max_cut]`
    /// for incremental [`StreamCounter`] flushing, or `None` if no proven seam exists.
    pub(crate) fn find_stream_flush_cut(
        &self,
        buf: &str,
        min_cut: usize,
        max_cut: usize,
    ) -> Option<usize> {
        self.find_stream_flush_cut_inner(buf, min_cut, max_cut, false)
    }

    /// Like [`Self::find_stream_flush_cut`], also allowing Claude Modern and Legacy's absorbed
    /// single-space word boundary (`<alpha> | ' ' | <alpha>`) which returns `(cut, 1)` so the
    /// streaming tail drains the absorbed space at `cut`.
    pub(crate) fn find_stream_flush_cut_with_skip(
        &self,
        buf: &str,
        min_cut: usize,
        max_cut: usize,
    ) -> Option<(usize, usize)> {
        if let Engine::ClaudeModern(_) = self.engine.as_ref() {
            let bytes = buf.as_bytes();
            let hi = max_cut.min(bytes.len().saturating_sub(1));
            let lo = min_cut.max(2);
            if hi < lo {
                return None;
            }
            for pos in (lo..=hi).rev() {
                if claude::ClaudeTokenizer::is_safe_seam(bytes, pos) {
                    return Some((pos, 0));
                }
                if claude::ClaudeTokenizer::is_absorbed_space_seam(bytes, pos) {
                    return Some((pos, 1));
                }
            }
            return None;
        }
        if matches!(self.engine.as_ref(), Engine::ClaudeLegacy) {
            let bytes = buf.as_bytes();
            let hi = max_cut.min(bytes.len().saturating_sub(1));
            let lo = min_cut.max(2);
            if hi < lo {
                return None;
            }
            for pos in (lo..=hi).rev() {
                if backends::claude_legacy::is_safe_seam(bytes, pos) {
                    return Some((pos, 0));
                }
                if backends::claude_legacy::is_absorbed_space_seam(bytes, pos) {
                    return Some((pos, 1));
                }
            }
            return None;
        }
        self.find_stream_flush_cut_inner(buf, min_cut, max_cut, false)
            .map(|cut| (cut, 0))
    }

    /// Find a stream flush seam in `[min_cut, max_cut]` when the caller already verified
    /// [`Self::stream_seams_ready`] on the complete document `buf` (zero per-cut marker scan).
    pub(crate) fn find_stream_flush_cut_checked(
        &self,
        buf: &str,
        min_cut: usize,
        max_cut: usize,
    ) -> Option<usize> {
        self.find_stream_flush_cut_inner(buf, min_cut, max_cut, true)
    }

    fn find_stream_flush_cut_inner(
        &self,
        buf: &str,
        min_cut: usize,
        max_cut: usize,
        whole_doc_verified: bool,
    ) -> Option<usize> {
        let bytes = buf.as_bytes();
        let hi = max_cut.min(bytes.len().saturating_sub(1));
        let lo = min_cut.max(1);
        if hi < lo {
            return None;
        }
        let is_ascii_ws = |b: u8| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c);
        let has_non_ws_in_prefix = |pos: usize, max_pos: usize| -> bool {
            if pos > max_pos {
                return false;
            }
            let b = bytes[pos];
            if b < 0x80 && !is_ascii_ws(b) {
                return true;
            }
            let end = buf.floor_char_boundary(max_pos.saturating_add(1).min(bytes.len()));
            pos < end && buf[pos..end].chars().any(|c| !c.is_whitespace())
        };
        let is_safe_nl_next = |pos: usize| -> bool {
            let b = bytes[pos];
            if b < 0x80 {
                !is_ascii_ws(b) && b != b'/'
            } else if buf.is_char_boundary(pos) {
                buf[pos..].chars().next().is_some_and(|ch| {
                    !ch.is_whitespace()
                        && !matches!(
                            unicode_general_category::get_general_category(ch),
                            unicode_general_category::GeneralCategory::NonspacingMark
                                | unicode_general_category::GeneralCategory::SpacingMark
                                | unicode_general_category::GeneralCategory::EnclosingMark
                        )
                })
            } else {
                false
            }
        };
        // Search in one reverse pass. The next scan resumes near max_cut,
        // even after a flush. Preferring an early newline to a
        // later inline seam would strand the whole intervening paragraph.
        let find_bpe_seam = |inline: bool, indented_nl: bool, json: bool, max_pos: usize| {
            (lo..=max_pos).rev().find(|&pos| {
                let prev = bytes[pos - 1];
                if prev == b'\n' {
                    if is_safe_nl_next(pos) {
                        return true;
                    }
                    // On `\s*[\r\n]+`-isolated BPEs with no flag/mixed-`\n` added tokens,
                    // indented lines (`\n    code`) are proven zero-crossing seams as long as a
                    // non-whitespace non-`/` ASCII byte follows the leading spaces.
                    if indented_nl && bytes[pos] == b' ' {
                        let mut p = pos + 1;
                        let lim = (pos + 64).min(bytes.len());
                        while p < lim && bytes[p] == b' ' {
                            p += 1;
                        }
                        return p < bytes.len()
                            && bytes[p] < 0x80
                            && !is_ascii_ws(bytes[p])
                            && bytes[p] != b'/';
                    }
                    return false;
                }
                if !inline || pos + 1 >= bytes.len() {
                    return false;
                }
                let next = bytes[pos + 1];
                if bytes[pos] == b' '
                    && (prev.is_ascii_alphanumeric()
                        || (prev.is_ascii_punctuation() && prev != b'\''))
                    && next < 0x80
                    && !is_ascii_ws(next)
                    && next != b'/'
                    && next != b'\''
                {
                    return true;
                }
                json && prev.is_ascii_alphabetic()
                    && bytes[pos] == b'"'
                    && matches!(next, b',' | b':' | b'}' | b']')
            })
        };
        let find_metaspace_seam = |crosses: Option<&[bool; 256]>, max_pos: usize| {
            (lo..=max_pos).rev().find(|&pos| {
                let prev = bytes[pos - 1];
                let b = bytes[pos];
                if b == b' '
                    && prev != b' '
                    && crosses.is_some_and(|table| !table[prev as usize])
                    && (pos < 3 || &bytes[pos - 3..pos] != backends::SP_BYTES)
                {
                    return true;
                }
                prev == b'\n'
                    && !matches!(b, b'\n' | b'\r')
                    && buf.is_char_boundary(pos)
                    && !bytes[pos..].starts_with(backends::SP_BYTES)
            })
        };
        let local_window = |pos: usize, margin: usize| -> &str {
            let win_lo = buf.floor_char_boundary(pos.saturating_sub(margin));
            let win_hi = buf.ceil_char_boundary(pos.saturating_add(margin).min(bytes.len()));
            &buf[win_lo..win_hi]
        };
        match self.engine.as_ref() {
            Engine::Bpe(bpe) if bpe.is_nl_safe() => find_bpe_seam(true, true, true, hi),
            Engine::Ranked(bpe) if bpe.is_nl_safe() => {
                let inline = bpe.is_inline_safe();
                find_bpe_seam(inline, inline, true, hi)
            }
            Engine::Kimi(bpe) if bpe.is_nl_safe() => {
                let inline = bpe.is_inline_safe();
                find_bpe_seam(inline, false, true, hi)
            }
            Engine::GrokUnicode => {
                // UAX #29 always breaks at `\n` and ASCII `' '`/`'"'`; avoid splitting right before
                // keycap-emoji starters (`0-9`, `#`, `*`) on inline space seams.
                (lo..=hi).rev().find(|&pos| {
                    let prev = bytes[pos - 1];
                    if prev == b'\n' {
                        if is_safe_nl_next(pos) {
                            return true;
                        }
                        if bytes[pos] == b' ' {
                            let mut p = pos + 1;
                            let lim = (pos + 64).min(bytes.len());
                            while p < lim && bytes[p] == b' ' {
                                p += 1;
                            }
                            return p < bytes.len()
                                && bytes[p] < 0x80
                                && !is_ascii_ws(bytes[p])
                                && bytes[p] != b'/';
                        }
                        return false;
                    }
                    if pos + 1 >= bytes.len() {
                        return false;
                    }
                    let next = bytes[pos + 1];
                    if bytes[pos] == b' '
                        && (prev.is_ascii_alphabetic()
                            || matches!(prev, b',' | b';' | b')' | b']' | b'}' | b':'))
                        && next < 0x80
                        && !is_ascii_ws(next)
                        && !matches!(next, b'/' | b'\'' | b'0'..=b'9' | b'#' | b'*')
                    {
                        return true;
                    }
                    prev.is_ascii_alphabetic()
                        && bytes[pos] == b'"'
                        && matches!(next, b',' | b':' | b'}' | b']')
                })
            }
            Engine::GrokWords(_) => find_bpe_seam(true, true, true, hi),
            Engine::Inkling(enc) if enc.is_o200k_fast() => find_bpe_seam(true, true, true, hi),
            Engine::NovaDigits => (lo..=hi).rev().find(|&pos| {
                let prev = bytes[pos - 1];
                if prev.is_ascii_digit() {
                    return true;
                }
                if prev == b'\n' {
                    if is_safe_nl_next(pos) {
                        return true;
                    }
                    if bytes[pos] == b' ' {
                        let mut p = pos + 1;
                        let lim = (pos + 64).min(bytes.len());
                        while p < lim && bytes[p] == b' ' {
                            p += 1;
                        }
                        return p < bytes.len()
                            && bytes[p] < 0x80
                            && !is_ascii_ws(bytes[p])
                            && bytes[p] != b'/';
                    }
                    return false;
                }
                if pos + 1 >= bytes.len() {
                    return false;
                }
                let next = bytes[pos + 1];
                (bytes[pos] == b' '
                    && (prev.is_ascii_alphanumeric()
                        || (prev.is_ascii_punctuation() && prev != b'\''))
                    && next < 0x80
                    && !is_ascii_ws(next)
                    && next != b'/'
                    && next != b'\'')
                    || (prev.is_ascii_alphabetic()
                        && bytes[pos] == b'"'
                        && matches!(next, b',' | b':' | b'}' | b']'))
            }),
            Engine::HfBpe(bpe) if bpe.can_nl_split() => {
                if bpe.can_inline_space_split() {
                    find_bpe_seam(true, bpe.stages_nl_safe(), false, hi)
                } else if !bpe.stages_inline_safe() && bpe.can_punct_space_split() {
                    let indented_nl = bpe.stages_nl_safe();
                    (lo..=hi).rev().find(|&pos| {
                        let prev = bytes[pos - 1];
                        if prev == b'\n' {
                            if is_safe_nl_next(pos) {
                                return true;
                            }
                            if indented_nl && bytes[pos] == b' ' {
                                let mut p = pos + 1;
                                let lim = (pos + 64).min(bytes.len());
                                while p < lim && bytes[p] == b' ' {
                                    p += 1;
                                }
                                return p < bytes.len()
                                    && bytes[p] < 0x80
                                    && !is_ascii_ws(bytes[p])
                                    && bytes[p] != b'/';
                            }
                            return false;
                        }
                        if pos + 1 >= bytes.len() {
                            return false;
                        }
                        let next = bytes[pos + 1];
                        bytes[pos] == b' '
                            && ((prev.is_ascii_punctuation() && prev != b'\'')
                                || prev.is_ascii_digit())
                            && next < 0x80
                            && !is_ascii_ws(next)
                            && next != b'/'
                            && next != b'\''
                    })
                } else if bpe.blocking_inline_max_len() > 0 && bpe.blocking_inline_max_len() <= 128
                {
                    let indented_nl = bpe.stages_nl_safe();
                    let allow_alpha = bpe.stages_inline_safe();
                    let inline_margin = bpe.blocking_inline_max_len().saturating_add(4);
                    let inline_lim = if whole_doc_verified {
                        hi
                    } else {
                        hi.min(bytes.len().saturating_sub(inline_margin))
                    };
                    (lo..=hi).rev().find(|&pos| {
                        let prev = bytes[pos - 1];
                        if prev == b'\n' {
                            if is_safe_nl_next(pos) {
                                return true;
                            }
                            if indented_nl && bytes[pos] == b' ' {
                                let mut p = pos + 1;
                                let lim = (pos + 64).min(bytes.len());
                                while p < lim && bytes[p] == b' ' {
                                    p += 1;
                                }
                                return p < bytes.len()
                                    && bytes[p] < 0x80
                                    && !is_ascii_ws(bytes[p])
                                    && bytes[p] != b'/';
                            }
                            return false;
                        }
                        if pos + 1 >= bytes.len() {
                            return false;
                        }
                        let next = bytes[pos + 1];
                        if !(bytes[pos] == b' '
                            && ((allow_alpha && prev.is_ascii_alphabetic())
                                || (prev.is_ascii_punctuation() && prev != b'\'')
                                || prev.is_ascii_digit())
                            && next < 0x80
                            && !is_ascii_ws(next)
                            && next != b'/'
                            && next != b'\'')
                        {
                            return false;
                        }
                        if !bpe.inline_space_crosses_prev(prev) {
                            return true;
                        }
                        pos <= inline_lim
                            && bpe.can_inline_split_local_raw(local_window(pos, inline_margin))
                    })
                } else {
                    find_bpe_seam(false, bpe.stages_nl_safe(), false, hi)
                }
            }
            Engine::HfBpe(bpe) if bpe.can_nl_lstrip_barrier_split() => {
                // `"\n"` is a raw `lstrip`-only added token (zero `rstrip`/`single_word`/mixed-`\n`
                // tokens, e.g. Motif-3), so every `\n | non-\n` boundary resets the added-token
                // cursor and prevents any subsequent `lstrip` token from crossing backwards.
                (lo..=hi).rev().find(|&pos| {
                    bytes[pos - 1] == b'\n'
                        && bytes[pos] < 0x80
                        && !matches!(bytes[pos], b'\n' | b'\r' | b'/')
                })
            }
            Engine::HfBpe(bpe) if bpe.can_nfkc_nl_split() => {
                let stages_nl = bpe.stages_nl_safe();
                let isolated_nl = bpe.has_isolated_nl_literal();
                let single_sp = bpe.can_nfkc_single_space_split();
                (lo..=hi).rev().find(|&pos| {
                    let prev = bytes[pos - 1];
                    if prev == b'\n' {
                        if pos < 2
                            || bytes[pos - 2] >= 0x80
                            || (!(stages_nl || isolated_nl) && is_ascii_ws(bytes[pos - 2]))
                        {
                            return false;
                        }
                        let b = bytes[pos];
                        if b < 0x80
                            && (isolated_nl || !is_ascii_ws(b))
                            && !matches!(b, b'\n' | b'\r' | b'/')
                            && pos + 1 < bytes.len()
                            && bytes[pos + 1] < 0x80
                        {
                            return true;
                        }
                        if stages_nl && b == b' ' {
                            let mut p = pos + 1;
                            let lim = (pos + 64).min(bytes.len());
                            while p < lim && bytes[p] == b' ' {
                                p += 1;
                            }
                            return p + 1 < bytes.len()
                                && bytes[p] < 0x80
                                && !is_ascii_ws(bytes[p])
                                && bytes[p] != b'/'
                                && bytes[p + 1] < 0x80;
                        }
                        return false;
                    }
                    single_sp
                        && prev.is_ascii_alphabetic()
                        && bytes[pos] == b' '
                        && pos + 2 < bytes.len()
                        && bytes[pos + 1].is_ascii_alphabetic()
                        && bytes[pos + 2] < 0x80
                })
            }
            Engine::HfBpe(bpe) if bpe.is_nfkc_nl_local_safe() => {
                let margin = bpe.blocking_max_len().saturating_add(4);
                let lim = if whole_doc_verified {
                    hi
                } else {
                    hi.min(bytes.len().saturating_sub(margin))
                };
                if lim < lo {
                    return None;
                }
                let isolated_nl = bpe.has_isolated_nl_literal();
                let stages_nl = bpe.stages_nl_safe();
                (lo..=lim).rev().find(|&pos| {
                    if bytes[pos - 1] != b'\n'
                        || pos < 2
                        || bytes[pos - 2] >= 0x80
                        || (!(stages_nl || isolated_nl) && is_ascii_ws(bytes[pos - 2]))
                    {
                        return false;
                    }
                    let b = bytes[pos];
                    let next_ok = b < 0x80
                        && (isolated_nl || !is_ascii_ws(b))
                        && !matches!(b, b'\n' | b'\r' | b'/')
                        && pos + 1 < bytes.len()
                        && bytes[pos + 1] < 0x80;
                    next_ok && bpe.can_nfkc_nl_split_local(local_window(pos, margin))
                })
            }
            Engine::HfBpe(bpe) if bpe.can_line_ends_inline_split() => {
                (lo..=hi).rev().find(|&pos| {
                    let prev = bytes[pos - 1];
                    pos + 1 < bytes.len()
                        && bytes[pos] == b' '
                        && (prev.is_ascii_alphabetic()
                            || matches!(prev, b',' | b';' | b')' | b']' | b'}' | b':'))
                        && {
                            let next = bytes[pos + 1];
                            next < 0x80 && !is_ascii_ws(next) && next != b'/' && next != b'\''
                        }
                })
            }
            Engine::HfBpe(bpe) if bpe.can_gpt2_nl_split() => {
                let single_sp = bpe.can_gpt2_single_space_split();
                (lo..=hi).rev().find(|&pos| {
                    let prev = bytes[pos - 1];
                    if prev == b'\n' {
                        return pos >= 2
                            && bytes[pos - 2] < 0x80
                            && !is_ascii_ws(bytes[pos - 2])
                            && bytes[pos] < 0x80
                            && !is_ascii_ws(bytes[pos])
                            && bytes[pos] != b'/';
                    }
                    single_sp
                        && bytes[pos] == b' '
                        && prev < 0x80
                        && !is_ascii_ws(prev)
                        && pos + 2 < bytes.len()
                        && (bytes[pos + 1].is_ascii_alphabetic()
                            || (bytes[pos + 1].is_ascii_punctuation() && bytes[pos + 1] != b'\''))
                        && bytes[pos + 2] < 0x80
                })
            }
            Engine::HfBpe(bpe) => {
                let gpt2 = bpe.is_gpt2_safe();
                let single_sp = gpt2 && bpe.can_gpt2_single_space_split();
                let find_cand = |max_pos: usize, allow_indented_nl: bool| {
                    if gpt2 {
                        (lo..=max_pos).rev().find(|&pos| {
                            let prev = bytes[pos - 1];
                            if prev == b'\n' {
                                return pos >= 2
                                    && bytes[pos - 2] < 0x80
                                    && !is_ascii_ws(bytes[pos - 2])
                                    && bytes[pos] < 0x80
                                    && !is_ascii_ws(bytes[pos])
                                    && bytes[pos] != b'/';
                            }
                            single_sp
                                && bytes[pos] == b' '
                                && prev < 0x80
                                && !is_ascii_ws(prev)
                                && pos + 2 < bytes.len()
                                && (bytes[pos + 1].is_ascii_alphabetic()
                                    || (bytes[pos + 1].is_ascii_punctuation()
                                        && bytes[pos + 1] != b'\''))
                                && bytes[pos + 2] < 0x80
                        })
                    } else {
                        find_bpe_seam(
                            bpe.can_inline_split_runtime(),
                            allow_indented_nl && bpe.stages_nl_safe(),
                            false,
                            max_pos,
                        )
                    }
                };
                if whole_doc_verified {
                    return find_cand(hi, true);
                }
                let margin = bpe.blocking_max_len().saturating_add(4);
                let lim = hi.min(bytes.len().saturating_sub(margin));
                if lim < lo {
                    return None;
                }
                // Forbid scanning past `lim` across spaces into unverified trailing bytes where
                // an incomplete `lstrip: true` token prefix could later consume the `\n`.
                let cand = find_cand(lim, false)?;
                if bpe.can_nl_split_in(buf) {
                    return Some(cand);
                }
                (lo..=cand).rev().find(|&pos| {
                    let prev = bytes[pos - 1];
                    let safe_pos = if prev == b'\n' {
                        (!gpt2
                            || (pos >= 2 && bytes[pos - 2] < 0x80 && !is_ascii_ws(bytes[pos - 2])))
                            && bytes[pos] < 0x80
                            && !is_ascii_ws(bytes[pos])
                            && bytes[pos] != b'/'
                    } else {
                        single_sp
                            && bytes[pos] == b' '
                            && prev < 0x80
                            && !is_ascii_ws(prev)
                            && pos + 2 < bytes.len()
                            && (bytes[pos + 1].is_ascii_alphabetic()
                                || (bytes[pos + 1].is_ascii_punctuation()
                                    && bytes[pos + 1] != b'\''))
                            && bytes[pos + 2] < 0x80
                    };
                    safe_pos && bpe.can_nl_split_local_raw(local_window(pos, margin))
                })
            }
            Engine::HfMetaspaceBpe(bpe) if bpe.can_stream_split_static() => {
                find_metaspace_seam(bpe.stream_space_cross_prev(), hi)
            }
            Engine::HfMetaspaceBpe(bpe) if bpe.can_metaspace_seam_static() => (lo..=hi)
                .rev()
                .find(|&pos| bpe.is_metaspace_seam_at(bytes, pos)),
            Engine::HfMetaspaceBpe(bpe) if bpe.can_precompiled_prepend_seam_static() => (lo..=hi)
                .rev()
                .find(|&pos| bpe.is_precompiled_prepend_seam_at(bytes, pos)),
            Engine::HfMetaspaceBpe(bpe) => {
                if whole_doc_verified {
                    return find_metaspace_seam(bpe.stream_space_cross_prev_runtime(), hi);
                }
                let margin = bpe.blocking_max_len().saturating_add(4);
                let lim = hi.min(bytes.len().saturating_sub(margin));
                if lim < lo {
                    return None;
                }
                let crosses = bpe.stream_space_cross_prev_runtime();
                let cand = find_metaspace_seam(crosses, lim)?;
                if has_non_ws_in_prefix(cand, lim) && bpe.can_nl_split_in(buf) {
                    return Some(cand);
                }
                let need_left_non_ws = !bpe.can_local_raw_nl_fallback();
                (lo..=lim).rev().find(|&pos| {
                    let prev = bytes[pos - 1];
                    let b = bytes[pos];
                    let safe_pos = if prev == b'\n' {
                        b < 0x80 && !is_ascii_ws(b)
                    } else {
                        b == b' '
                            && prev < 0x80
                            && !is_ascii_ws(prev)
                            && crosses.is_some_and(|table| !table[prev as usize])
                            && pos + 1 < bytes.len()
                            && bytes[pos + 1] < 0x80
                            && !is_ascii_ws(bytes[pos + 1])
                    };
                    if !safe_pos {
                        return false;
                    }
                    if need_left_non_ws && prev == b'\n' {
                        let win_lo = buf.floor_char_boundary(pos.saturating_sub(margin));
                        if !buf[win_lo..pos].chars().any(|c| !c.is_whitespace()) {
                            return false;
                        }
                    }
                    bpe.can_nl_split_local_raw(local_window(pos, margin))
                })
            }
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::Gemini4(sp) if sp.is_nl_isolated() => {
                // The extra Gemini 4 boundaries (case changes, CRLF and raw ▁)
                // do not cross the beginning of an ASCII space run.
                find_metaspace_seam(sp.stream_space_cross_prev(), hi)
            }
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::SentencePiece(sp) if sp.can_stream_metaspace() => {
                find_metaspace_seam(sp.stream_space_cross_prev_all(), hi)
            }
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::SentencePiece(sp) if sp.can_stream_precompiled_bpe() => (lo..=hi)
                .rev()
                .find(|&pos| sp.is_precompiled_bpe_seam(bytes, pos)),
            Engine::WordPiece(wp) if wp.can_ws_split() => {
                for pos in (lo..=hi).rev() {
                    if matches!(bytes[pos - 1], b' ' | b'\t' | b'\n' | b'\r')
                        && buf.is_char_boundary(pos)
                    {
                        return Some(pos);
                    }
                }
                None
            }
            Engine::WordPiece(wp) => {
                if whole_doc_verified {
                    return (lo..=hi).rev().find(|&pos| {
                        matches!(bytes[pos - 1], b' ' | b'\t' | b'\n' | b'\r')
                            && buf.is_char_boundary(pos)
                    });
                }
                let margin = wp.blocking_max_len().saturating_add(4);
                let lim = hi.min(bytes.len().saturating_sub(margin));
                if lim < lo {
                    return None;
                }
                let cand = (lo..=lim).rev().find(|&pos| {
                    matches!(bytes[pos - 1], b' ' | b'\t' | b'\n' | b'\r')
                        && buf.is_char_boundary(pos)
                        && has_non_ws_in_prefix(pos, lim)
                })?;
                if wp.can_ws_split_in(buf) {
                    return Some(cand);
                }
                (lo..=cand).rev().find(|&pos| {
                    matches!(bytes[pos - 1], b' ' | b'\t' | b'\n' | b'\r')
                        && bytes[pos] < 0x80
                        && !is_ascii_ws(bytes[pos])
                        && wp.can_ws_split_local_raw(local_window(pos, margin))
                })
            }
            Engine::ClaudeModern(_) => (lo.max(2)..=hi)
                .rev()
                .find(|&pos| claude::ClaudeTokenizer::is_safe_seam(bytes, pos)),
            Engine::ClaudeLegacy => (lo.max(2)..=hi)
                .rev()
                .find(|&pos| backends::claude_legacy::is_safe_seam(bytes, pos)),
            Engine::HfUnigram(uni) if uni.can_seam_split_static() => {
                (lo..=hi).rev().find(|&pos| uni.is_safe_seam_at(bytes, pos))
            }
            Engine::HfUnigram(uni) => {
                if whole_doc_verified {
                    return (lo..=hi).rev().find(|&pos| uni.is_safe_seam_at(bytes, pos));
                }
                let margin = uni.blocking_max_len().saturating_add(4);
                let lim = hi.min(bytes.len().saturating_sub(margin));
                if lim < lo {
                    return None;
                }
                let cand = (lo..=lim)
                    .rev()
                    .find(|&pos| uni.is_safe_seam_at(bytes, pos))?;
                uni.can_seam_split_in(buf).then_some(cand)
            }
            _ => None,
        }
    }

    /// True when `count_stream_segment(text, is_first, false)` can differ from
    /// `count_stream_segment(text, is_first, true)` (only Claude end-of-stream framing).
    #[inline]
    pub(crate) fn stream_is_last_sensitive(&self) -> bool {
        matches!(
            self.engine.as_ref(),
            Engine::ClaudeModern(_) | Engine::ClaudeLegacy
        )
    }

    /// Count a batch of consecutive seam-delimited segments into `dst`, hoisting a per-group
    /// `SampleCache` across all engines that support it when the group spans >= 4 KiB.
    pub(crate) fn count_seam_segments_into(
        &self,
        text: &str,
        seams: &[usize],
        base_idx: usize,
        dst: &mut [u64],
    ) -> Result<(), Error> {
        if dst.is_empty() {
            return Ok(());
        }
        let span_bytes = seams[base_idx + dst.len()].saturating_sub(seams[base_idx]);
        if dst.len() >= 2 && span_bytes >= 4_096 {
            return self.with_sample_cache(|cache| {
                let use_cache = !matches!(cache, SampleCache::None);
                for (off, slot) in dst.iter_mut().enumerate() {
                    let k = base_idx + off;
                    let start = seams[k];
                    let seg = &text[start..seams[k + 1]];
                    *slot = if start == 0 || !use_cache {
                        self.count_stream_segment(seg, start == 0, false)?
                    } else {
                        self.count_interior_with_cache(seg, cache)?
                    };
                }
                Ok(())
            });
        }
        for (off, slot) in dst.iter_mut().enumerate() {
            let k = base_idx + off;
            let start = seams[k];
            *slot = self.count_stream_segment(&text[start..seams[k + 1]], start == 0, false)?;
        }
        Ok(())
    }

    /// Count a seam-split streaming segment with exact head/tail framing semantics.
    pub(crate) fn count_stream_segment(
        &self,
        text: &str,
        is_first: bool,
        is_last: bool,
    ) -> Result<u64, Error> {
        match self.engine.as_ref() {
            Engine::ClaudeModern(tokenizer) => {
                Ok(tokenizer.stream_chunk_count(text, is_first, is_last))
            }
            Engine::ClaudeLegacy => Ok(backends::claude_legacy::count_stream_chunk(
                text, is_first, is_last,
            )),
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::SentencePiece(sp) => {
                if is_first {
                    sp.count(text)
                } else {
                    sp.count_interior(text)
                }
            }
            Engine::HfMetaspaceBpe(bpe) => Ok(if is_first {
                bpe.count(text)
            } else {
                bpe.count_interior(text)
            }),
            Engine::HfUnigram(uni) => Ok(if is_first {
                uni.count(text)
            } else {
                uni.count_interior(text)
            }),
            _ => self.text_tokens(text),
        }
    }

    /// Fast O(1) over-budget proof when every source byte is bounded by a finite maximum
    /// bytes-per-token upper bound and no normalizer, added-token strip flag, or `<unk>` fusion
    /// can collapse arbitrary runs into one token.
    #[inline]
    pub(crate) fn exceeds_byte_capacity(&self, bytes: u64, budget: u64) -> bool {
        let max_per_tok = match self.engine.as_ref() {
            Engine::Bpe(bpe) if bpe.covers_all_bytes() => Some(bpe.max_ordinary_token_bytes()),
            Engine::Ranked(bpe) | Engine::Kimi(bpe) if bpe.covers_all_bytes() => {
                Some(bpe.max_ordinary_token_bytes())
            }
            Engine::HfBpe(bpe) => bpe.max_token_bytes(),
            Engine::HfMetaspaceBpe(bpe) => bpe.max_token_bytes(),
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::SentencePiece(sp) | Engine::Gemini4(sp) => sp.max_token_bytes(),
            _ => None,
        };
        max_per_tok.is_some_and(|m| bytes > budget.saturating_mul(m))
    }

    /// True when every non-empty UTF-8 string produces at least 1 token on this engine
    /// (enables O(1) `fits(_, 0) == false` and `truncate(_, 0) == ""`).
    #[inline]
    pub(crate) fn nonempty_produces_at_least_one_token(&self) -> bool {
        match self.engine.as_ref() {
            Engine::Ranked(bpe) => bpe.covers_all_bytes(),
            Engine::Bpe(_)
            | Engine::Kimi(_)
            | Engine::DashScope(_)
            | Engine::Inkling(_)
            | Engine::GrokUnicode
            | Engine::GrokWords(_)
            | Engine::NovaDigits => true,
            Engine::HfBpe(bpe) => !bpe.can_erase_input(),
            Engine::HfMetaspaceBpe(bpe) => bpe.nonempty_produces_at_least_one_token(),
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::SentencePiece(sp) => sp.is_byte_bounded(),
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::Gemini4(sp) => sp.is_byte_bounded(),
            _ => false,
        }
    }

    /// Seam-stepping prefix hint shared by stream-seam-capable engines (`ClaudeModern`,
    /// `ClaudeLegacy`, `HfUnigram`, `GrokUnicode`, `GrokWords`, `Inkling`, `NovaDigits`).
    /// Steps forward across proven zero-crossing seams in bounded chunks so `fits`, `truncate`,
    /// and `chunks` run in O(budget) / O(N) instead of O(N) / O(N² / B).
    pub(crate) fn seam_budget_prefix_hint(&self, text: &str, budget: u64) -> Option<PrefixHint> {
        if text.is_empty() {
            return Some(PrefixHint::Fits(0));
        }
        let len = text.len();
        let mut prev = 0usize;
        let mut tokens = 0u64;
        while prev < len {
            let rem = budget.saturating_sub(tokens);
            let target_step = usize::try_from(rem.saturating_mul(3))
                .unwrap_or(usize::MAX)
                .clamp(256, 4096);
            let max_eager = usize::try_from(rem.saturating_mul(16))
                .unwrap_or(usize::MAX)
                .max(4096);
            let remaining = len - prev;
            if remaining <= target_step {
                let ct = self
                    .count_stream_segment(&text[prev..], prev == 0, true)
                    .ok()?;
                if tokens.saturating_add(ct) <= budget {
                    return Some(PrefixHint::Fits(tokens + ct));
                }
                if prev > 0 {
                    return Some(PrefixHint::ExceededSeam {
                        cut: prev,
                        seam_tokens: tokens,
                        over_cut: Some(len),
                    });
                }
                return Some(PrefixHint::Exceeded {
                    cut: 0,
                    tokens_at_cut: Some(0),
                });
            }
            let lo = prev + 1;
            let hi1 = (prev + target_step).min(len - 1);
            let seam = self.find_stream_flush_cut(text, lo, hi1).or_else(|| {
                let hi2 = (prev + max_eager).min(len - 1);
                if hi2 > hi1 {
                    self.find_stream_flush_cut(text, hi1 + 1, hi2)
                } else {
                    None
                }
            });
            let Some(cut) = seam else {
                if remaining <= max_eager {
                    let ct = self
                        .count_stream_segment(&text[prev..], prev == 0, true)
                        .ok()?;
                    if tokens.saturating_add(ct) <= budget {
                        return Some(PrefixHint::Fits(tokens + ct));
                    }
                    if prev > 0 {
                        return Some(PrefixHint::ExceededSeam {
                            cut: prev,
                            seam_tokens: tokens,
                            over_cut: Some(len),
                        });
                    }
                    return Some(PrefixHint::Exceeded {
                        cut: 0,
                        tokens_at_cut: Some(0),
                    });
                }
                return Some(PrefixHint::Aborted {
                    cut: prev,
                    tokens_at_cut: None,
                });
            };
            let ct = self
                .count_stream_segment(&text[prev..cut], prev == 0, false)
                .ok()?;
            if tokens.saturating_add(ct) <= budget {
                tokens += ct;
                prev = cut;
            } else {
                if prev > 0 {
                    return Some(PrefixHint::ExceededSeam {
                        cut: prev,
                        seam_tokens: tokens,
                        over_cut: Some(cut),
                    });
                }
                return Some(PrefixHint::Exceeded {
                    cut: 0,
                    tokens_at_cut: Some(0),
                });
            }
        }
        Some(PrefixHint::Fits(tokens))
    }

    pub(crate) fn budget_prefix_hint(&self, text: &str, budget: u64) -> Option<PrefixHint> {
        match self.engine.as_ref() {
            Engine::Bpe(bpe) => Some(bpe.budget_prefix_hint(text, budget)),
            Engine::Ranked(bpe) => Some(bpe.budget_prefix_hint(text, budget)),
            Engine::HfBpe(bpe) => bpe.budget_prefix_hint(text, budget),
            Engine::HfMetaspaceBpe(bpe) => bpe.budget_prefix_hint(text, budget),
            Engine::WordPiece(wp) => wp.budget_prefix_hint(text, budget),
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::SentencePiece(sp) => sp.budget_prefix_hint(text, budget),
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::Gemini4(sp) => backends::gemini4::budget_prefix_hint(sp, text, budget)
                .or_else(|| self.seam_budget_prefix_hint(text, budget)),
            Engine::Kimi(bpe) => Some(backends::ranked::kimi_budget_prefix_hint(bpe, text, budget)),
            Engine::DashScope(bpe) => {
                backends::ranked::dashscope_budget_prefix_hint(bpe, text, budget)
            }
            Engine::GrokUnicode => {
                if text.is_ascii()
                    && let Ok(bpe) = backends::bpe::o200k_base_singleton()
                {
                    return Some(bpe.budget_prefix_hint(text, budget));
                }
                self.seam_budget_prefix_hint(text, budget)
            }
            Engine::ClaudeModern(_)
            | Engine::ClaudeLegacy
            | Engine::GrokWords(_)
            | Engine::NovaDigits
            | Engine::HfUnigram(_) => self.seam_budget_prefix_hint(text, budget),
            Engine::Inkling(enc) if enc.is_o200k_fast() => {
                self.seam_budget_prefix_hint(text, budget)
            }
            _ => None,
        }
    }

    pub(crate) fn has_hf_engine(&self) -> bool {
        #[cfg(feature = "hf-tokenizers")]
        if matches!(self.engine.as_ref(), Engine::HuggingFace(_)) {
            return true;
        }
        matches!(
            self.engine.as_ref(),
            Engine::HfBpe(_)
                | Engine::HfMetaspaceBpe(_)
                | Engine::WordPiece(_)
                | Engine::HfUnigram(_)
        )
    }

    /// Count in input order. An empty batch produces an empty vector.
    /// Uses Hugging Face's batch path for the optional reference engine and
    /// automatically parallelizes substantial batches across rayon workers when
    /// compiled with `--features parallel`.
    pub fn text_batch<S: AsRef<str> + Sync>(&self, texts: &[S]) -> Result<Vec<u64>, Error> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        #[cfg(feature = "hf-tokenizers")]
        if let Engine::HuggingFace(hf) = self.engine.as_ref()
            && texts.len() >= 8
        {
            let inputs: Vec<&str> = texts.iter().map(AsRef::as_ref).collect();
            return hf
                .default
                .encode_batch_fast(inputs, false)
                .map(|encs| encs.into_iter().map(|e| e.len() as u64).collect())
                .map_err(|e| Error::Tokenization(e.to_string()));
        }
        #[cfg(feature = "parallel")]
        if texts.len() >= 2 {
            use rayon::prelude::*;
            let bytes = texts
                .iter()
                .fold(0usize, |n, text| n.saturating_add(text.as_ref().len()));
            // A large batch of short labels can cost less than waking the workers.
            // Avoid even initializing rayon below 8 KiB. At the crossover
            // aim for 16 chunks to share uneven rows on smaller pools.
            const BYTES_PER_WORKER: usize = 2048;
            if bytes >= 4 * BYTES_PER_WORKER {
                let workers = rayon::current_num_threads();
                let threshold = workers.clamp(4, 16) * BYTES_PER_WORKER;
                if workers > 1 && bytes >= threshold {
                    let rows = (texts.len().saturating_mul(threshold / 16) / bytes).max(1);
                    let mut counts = vec![0; texts.len()];
                    counts
                        .par_chunks_mut(rows)
                        .zip(texts.par_chunks(rows))
                        .try_for_each(|(out, chunk)| -> Result<(), Error> {
                            for (slot, text) in out.iter_mut().zip(chunk) {
                                *slot = self.text_tokens(text.as_ref())?;
                            }
                            Ok(())
                        })?;
                    return Ok(counts);
                }
            }
        }
        let mut counts = Vec::with_capacity(texts.len());
        for text in texts {
            counts.push(self.text_tokens(text.as_ref())?);
        }
        Ok(counts)
    }

    /// Return `true` when this counter's active text engine is strictly byte-bounded
    /// (`text_tokens(s) <= s.len()` for all UTF-8 strings `s`, with no expanding
    /// normalization or synthetic prefixes).
    #[must_use]
    pub fn bytes_upper_bound_tokens(&self) -> bool {
        match self.engine.as_ref() {
            Engine::Bpe(_)
            | Engine::Ranked(_)
            | Engine::Kimi(_)
            | Engine::Inkling(_)
            | Engine::GrokUnicode
            | Engine::GrokWords(_)
            | Engine::NovaDigits => true,
            Engine::HfBpe(bpe) => bpe.is_byte_bounded(),
            Engine::HfMetaspaceBpe(bpe) => bpe.nonempty_produces_at_least_one_token(),
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::SentencePiece(sp) => sp.is_byte_bounded(),
            _ => false,
        }
    }

    #[inline]
    pub(crate) fn supports_token_spans(&self) -> bool {
        match self.engine.as_ref() {
            Engine::Bpe(_)
            | Engine::Ranked(_)
            | Engine::Kimi(_)
            | Engine::Inkling(_)
            | Engine::GrokUnicode
            | Engine::GrokWords(_)
            | Engine::NovaDigits => true,
            Engine::HfBpe(bpe) => !bpe.can_erase_input(),
            Engine::HfMetaspaceBpe(bpe) => bpe.nonempty_produces_at_least_one_token(),
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::SentencePiece(sp) | Engine::Gemini4(sp) => sp.supports_token_spans(),
            _ => false,
        }
    }

    /// Deduplication key identifying functionally identical text tokenizers for multi-model
    /// `compare_text` routing (e.g. 15 `o200k_base` models share one key and tokenize once).
    pub(crate) fn engine_dedup_key(&self) -> (u8, usize) {
        match self.engine.as_ref() {
            Engine::Bpe(bpe) => (1, (*bpe) as *const backends::bpe::CoreBPE as usize),
            Engine::ClaudeModern(tok) => (2, tok.version_tag()),
            Engine::ClaudeLegacy => (3, 0),
            Engine::GrokUnicode => (4, 0),
            Engine::NovaDigits => (5, 0),
            _ => (6, Arc::as_ptr(&self.engine) as usize),
        }
    }

    /// Descriptive identifier of the active text counting backend or artifact hash.
    #[must_use]
    pub fn text_method(&self) -> &str {
        &self.method
    }

    /// Fidelity [`Quality`] tier of the active text counting backend.
    #[must_use]
    pub fn text_quality(&self) -> Quality {
        self.quality
    }
}

fn synthetic_ranked_artifact(
    format: &str,
    pattern: Option<String>,
    digest: &str,
    byte_len: usize,
) -> Artifact {
    Artifact {
        format: Some(format.into()),
        pattern,
        chunking: None,
        ordinary_vocab_size: None,
        url: None,
        revision: String::new(),
        sha256: digest.to_owned(),
        bytes: byte_len as u64,
        license: "custom".into(),
        user_template: None,
        embedding_special_tokens: None,
        speech_voices: None,
    }
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Counter>();
    assert_send_sync::<StreamCounter<'_>>();
    assert_send_sync::<OwnedStreamCounter>();
    #[cfg(feature = "fs")]
    assert_send_sync::<CounterPool>();
};

#[cfg(test)]
mod hf_header_safety_tests {
    use super::*;

    #[test]
    fn fast_header_early_exit_rejects_duplicate_and_malformed_payloads() {
        // 1. Duplicate `normalizer` smuggled after `model` (even when first normalizer is null).
        let dup_norm = br#"{
            "normalizer": null,
            "pre_tokenizer": null,
            "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},
            "normalizer": {"type": "Replace", "pattern": {"String": ""}, "content": "bomb"}
        }"#;
        assert!(matches!(
            Counter::from_tokenizer_bytes("dup-norm", CustomFormat::HuggingFaceJson, dup_norm),
            Err(Error::Artifact(_))
        ));

        // 2. Duplicate `type` inside `model`.
        let dup_type = br#"{
            "normalizer": null,
            "pre_tokenizer": null,
            "model": {"type": "BPE", "vocab": {"a": 0}, "merges": [], "type": "WordPiece"}
        }"#;
        assert!(matches!(
            Counter::from_tokenizer_bytes("dup-type", CustomFormat::HuggingFaceJson, dup_type),
            Err(Error::Artifact(_))
        ));

        // 3. Truncated / malformed JSON after early-exit point (both BPE and unknown model type).
        let bad_bpe = br#"{"normalizer":null,"pre_tokenizer":null,"model":{"type":"BPE", BAD"#;
        assert!(matches!(
            Counter::from_tokenizer_bytes("bad-bpe", CustomFormat::HuggingFaceJson, bad_bpe),
            Err(Error::Artifact(_))
        ));
        let bad_other =
            br#"{"normalizer":null,"pre_tokenizer":null,"model":{"type":"WordLevel", BAD"#;
        assert!(matches!(
            Counter::from_tokenizer_bytes("bad-other", CustomFormat::HuggingFaceJson, bad_other),
            Err(Error::Artifact(_))
        ));

        // 4. `model` before `normalizer` (single-pass full scan must still catch bomb).
        let model_first = br#"{
            "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},
            "pre_tokenizer": null,
            "normalizer": {"type": "Replace", "pattern": {"String": ""}, "content": "bomb"}
        }"#;
        assert!(matches!(
            Counter::from_tokenizer_bytes(
                "model-first",
                CustomFormat::HuggingFaceJson,
                model_first
            ),
            Err(Error::Artifact(_))
        ));
    }

    #[test]
    #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
    fn decode_tokenizer_verifies_sha256_before_zstd_decompression_and_caps_bomb() {
        // Construct a valid Zstd RLE stream expanding to 64.25 MiB (> MAX_CUSTOM_TOKENIZER_BYTES)
        // in only ~2 KiB of compressed input.
        let mut zstd_bomb = Vec::with_capacity(4096);
        zstd_bomb.extend_from_slice(&[0x28, 0xB5, 0x2F, 0xFD]); // Zstd magic
        zstd_bomb.push(0x00); // FHD: no FCS, window descriptor present
        zstd_bomb.push(0x38); // Window_Descriptor: exponent=7 => 128 KiB window
        let blocks = (MAX_CUSTOM_TOKENIZER_BYTES / 131_072) + 2;
        for idx in 0..blocks {
            let last = u32::from(idx + 1 == blocks);
            let hdr = (131_072u32 << 3) | (1u32 << 1) | last;
            zstd_bomb.extend_from_slice(&hdr.to_le_bytes()[..3]);
            zstd_bomb.push(0x00); // repeated byte
        }

        // 1. Direct payload decoder defense-in-depth cap rejects oversized zstd streams cleanly.
        let pin = crate::catalog::artifact("can1357/oh-my-pi-gemini4").unwrap();
        let err = decode_tokenizer_payload("can1357/oh-my-pi-gemini4", pin, &zstd_bomb)
            .err()
            .expect("oversized zstd stream must be rejected");
        assert!(
            matches!(&err, Error::Artifact(msg) if msg.contains("exceeds")),
            "expected decompressed size cap error, got: {err:?}"
        );

        // 2. Full `from_artifact_bytes` with exact `pin.bytes` length but mismatched SHA-256
        //    must fail with checksum mismatch BEFORE entering zstd decompression.
        let mut padded_bomb = zstd_bomb;
        padded_bomb.resize(pin.bytes as usize, 0);
        let err = Counter::from_artifact_bytes("gemini-4-argon", &padded_bomb, false)
            .expect_err("tampered artifact must be rejected");
        assert!(
            matches!(&err, Error::Artifact(msg) if msg.contains("checksum mismatch")),
            "expected pre-parse checksum mismatch error, got: {err:?}"
        );
    }
}
