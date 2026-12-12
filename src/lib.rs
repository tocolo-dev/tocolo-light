//! Local input token counts for text and model-specific media.
//! Reuse a [Counter] for repeated requests. Its methods make no network calls.
//!
//! ```
//! use lexcount::{Counter, Options, Quality};
//! let counter = Counter::new("gpt-4o", Options::default())?;
//! let result = counter.text("hello world")?;
//! assert_eq!((result.tokens, result.quality), (2, Quality::Exact));
//! # Ok::<(), lexcount::Error>(())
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
    fn budget_prefix_hint(&self, _text: &str, _budget: u64) -> Option<(usize, Option<u64>)> {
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
use std::fs;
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
    /// Exact token count from the model's official or pinned checkpoint tokenizer.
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
pub(crate) fn open_regular_nofollow(path: &Path) -> std::io::Result<fs::File> {
    let lmeta = fs::symlink_metadata(path)?;
    if !lmeta.file_type().is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "path is not a regular file",
        ));
    }
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc_o_nofollow() | libc_o_nonblock());
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        opts.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
        let file = opts.open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "path is not a regular file",
            ));
        }
        return Ok(file);
    }
    #[cfg(not(windows))]
    {
        let file = opts.open(path)?;
        if !file.metadata()?.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "path is not a regular file",
            ));
        }
        Ok(file)
    }
}

#[cfg(all(feature = "fs", unix))]
const fn libc_o_nofollow() -> i32 {
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly"
    ))]
    {
        0x0100
    }
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64",
            target_arch = "m68k"
        )
    ))]
    {
        0o100000
    }
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "mips",
            target_arch = "mips64",
            target_arch = "sparc",
            target_arch = "sparc64"
        )
    ))]
    {
        0x20000
    }
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        not(any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64",
            target_arch = "m68k",
            target_arch = "mips",
            target_arch = "mips64",
            target_arch = "sparc",
            target_arch = "sparc64"
        ))
    ))]
    {
        0o400000
    }
    #[cfg(any(target_os = "solaris", target_os = "illumos"))]
    {
        0x20000
    }
    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly",
        target_os = "linux",
        target_os = "android",
        target_os = "solaris",
        target_os = "illumos"
    )))]
    {
        0
    }
}

#[cfg(all(feature = "fs", unix))]
const fn libc_o_nonblock() -> i32 {
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly"
    ))]
    {
        0x0004
    }
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(target_arch = "mips", target_arch = "mips64")
    ))]
    {
        0x0080
    }
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(target_arch = "sparc", target_arch = "sparc64")
    ))]
    {
        0x4000
    }
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        not(any(
            target_arch = "mips",
            target_arch = "mips64",
            target_arch = "sparc",
            target_arch = "sparc64"
        ))
    ))]
    {
        0o4000
    }
    #[cfg(any(target_os = "solaris", target_os = "illumos"))]
    {
        0x80
    }
    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly",
        target_os = "linux",
        target_os = "android",
        target_os = "solaris",
        target_os = "illumos"
    )))]
    {
        0
    }
}

#[cfg(feature = "fs")]
fn load_tokenizer(repo: &str, pin: &Artifact, directory: &Path) -> Result<Option<Engine>, Error> {
    use std::io::Read;
    let path = directory.join(&pin.sha256);
    let file = match open_regular_nofollow(&path) {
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
        let mut decoded = Vec::new();
        ruzstd::decoding::StreamingDecoder::new(bytes)
            .map_err(|e| Error::Artifact(e.to_string()))?
            .read_to_end(&mut decoded)?;
        let sp = Spm::load(&decoded)?;
        return Ok(Engine::Gemini4(Box::new(sp)));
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
    let extra = (pin.format.as_deref() == Some("canary_salm")).then_some("<|audioplaceholder|>");
    load_hf_json_engine(bytes, extra)
}

const MAX_CUSTOM_TOKENIZER_BYTES: usize = 64 * 1024 * 1024;

/// Enforce adversarial DoS policy limits on Hugging Face `tokenizer.json` normalizers and
/// pre-tokenizers BEFORE any native loader or `hf-tokenizers` fallback runs, so enabling
/// `--features hf-tokenizers` can never silently bypass native safety bounds. Returns
/// `(model_type, has_byte_level_pretokenizer)` so [`load_hf_json_engine`] can dispatch directly
/// to the right native loader without re-parsing multi-megabyte JSON files up to 5x.
fn validate_hf_json_safety(bytes: &[u8]) -> Result<(Option<String>, bool), Error> {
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
                    let map = hf_metaspace_bpe::PrecompiledCharsmap::from_base64(b64)?;
                    *expansion = expansion.saturating_mul(map.max_expansion_factor());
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
                    .and_then(|p| p.get("Regex"))
                    .and_then(|v| v.as_str())
                    && (r.is_empty() || r.len() > 8192)
                {
                    return Err(Error::Artifact(
                        "Split pre-tokenizer regex exceeds safety limit".into(),
                    ));
                }
            }
            _ => {}
        }
        Ok(())
    }

    let parsed: PartialHeader =
        serde_json::from_slice(bytes).map_err(|e| Error::Artifact(e.to_string()))?;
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
    Ok((parsed.model.and_then(|m| m.kind), has_byte_level))
}

fn load_hf_json_engine(bytes: &[u8], extra_special: Option<&str>) -> Result<Engine, Error> {
    let (model_type, has_byte_level) = validate_hf_json_safety(bytes)?;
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

/// Three-way single-pass prefix hint returned by `Counter::budget_prefix_hint`.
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
        #[cfg(feature = "fs")]
        {
            Self::prepare(id, options, None)
        }
        #[cfg(not(feature = "fs"))]
        {
            Self::prepare(id, options)
        }
    }

    #[cfg(feature = "fs")]
    fn prepare(id: &str, options: Options<'_>, pool: Option<&CounterPool>) -> Result<Self, Error> {
        let load = |repo: &str, pin: &'static Artifact, directory: &Path| match pool {
            Some(pool) => pool.load(repo, pin),
            None => Ok(load_tokenizer(repo, pin, directory)?.map(Arc::new)),
        };
        Self::prepare_with(id, options, load)
    }

    #[cfg(not(feature = "fs"))]
    fn prepare(id: &str, options: Options<'_>) -> Result<Self, Error> {
        let load = |repo: &str, pin: &'static Artifact, directory: &Path| {
            Ok(load_tokenizer(repo, pin, directory)?.map(Arc::new))
        };
        Self::prepare_with(id, options, load)
    }

    fn prepare_with(
        id: &str,
        options: Options<'_>,
        load: impl Fn(&str, &'static Artifact, &Path) -> Result<Option<Arc<Engine>>, Error>,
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
                "o200k_base",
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
                        return Ok(Self::from_engine(model, pin, tokenizer, snapshot_fallback));
                    }
                    // Prior installations of these routes provisioned Gemma 3.
                    if pin.format.as_deref() == Some("gemini4_spm_v1") {
                        let previous = "google/gemma_pytorch";
                        let pin = artifact(previous).expect("pinned Gemma 3");
                        if let Some(engine) = load(previous, pin, dir)? {
                            return Ok(Self::from_catalog(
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
        Ok(Self::from_engine(model, pin, engine, snapshot_fallback))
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
        let digest = sha256_hex(bytes);
        let (engine, fmt_label) = match format {
            CustomFormat::HuggingFaceJson => (
                load_hf_json_engine(bytes, None)?,
                Cow::Borrowed("tokenizer.json"),
            ),
            CustomFormat::Tiktoken { pattern } => {
                let pat_hash = sha256_hex(pattern.as_bytes());
                (
                    Engine::Ranked(Box::new(ranked::load(
                        bytes,
                        &synthetic_ranked_artifact("tiktoken", Some(pattern), &digest, bytes.len()),
                    )?)),
                    Cow::Owned(format!("tiktoken:{}", &pat_hash[..16])),
                )
            }
            CustomFormat::Tekken => (
                Engine::Ranked(Box::new(ranked::load(
                    bytes,
                    &synthetic_ranked_artifact("tekken", None, &digest, bytes.len()),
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
                        "SentencePiece custom tokenizers require portable-spm or native-spm".into(),
                    ));
                }
            }
        };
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
        let file = fs::File::open(path.as_ref())?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(Error::Invalid(
                "custom tokenizer path is not a regular file".into(),
            ));
        }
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
            engine,
            quality,
            snapshot_fallback,
            method,
        }
    }

    fn from_engine(
        model: &'static Model,
        pin: &Artifact,
        engine: Arc<Engine>,
        snapshot_fallback: bool,
    ) -> Self {
        Self::from_catalog(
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
        match self.engine.as_ref() {
            Engine::Bpe(bpe) => Ok(bpe.token_spans(text)),
            Engine::Ranked(bpe) => Ok(bpe.token_spans(text)),
            Engine::HfBpe(bpe) => bpe.token_spans(text).ok_or_else(|| {
                Error::Unsupported(format!(
                    "token byte spans are unavailable when normalization may rewrite the source for {}",
                    self.model.id
                ))
            }),
            Engine::HfMetaspaceBpe(bpe) => bpe.token_spans(text).ok_or_else(|| {
                Error::Unsupported(format!(
                    "token byte spans require identity space-replacement normalization for {}",
                    self.model.id
                ))
            }),
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::SentencePiece(sp) => sp.token_spans(text)?.ok_or_else(|| {
                Error::Unsupported(format!(
                    "token byte spans require identity-space SentencePiece BPE for {}",
                    self.model.id
                ))
            }),
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::Gemini4(sp) => backends::gemini4::token_spans(sp, text)?.ok_or_else(|| {
                Error::Unsupported(format!(
                    "token byte spans are unavailable for {}",
                    self.model.id
                ))
            }),
            _ => Err(Error::Unsupported(format!(
                "token byte spans are not supported for {} ({})",
                self.model.id, self.method
            ))),
        }
    }

    /// Return exact UTF-8 byte spans for every token, reusing `out`'s allocation.
    pub(crate) fn token_spans_into(
        &self,
        text: &str,
        out: &mut Vec<std::ops::Range<usize>>,
    ) -> Result<(), Error> {
        match self.engine.as_ref() {
            Engine::Bpe(bpe) => {
                bpe.token_spans_into(text, out);
                Ok(())
            }
            Engine::Ranked(bpe) => {
                bpe.token_spans_into(text, out);
                Ok(())
            }
            Engine::HfBpe(bpe) => {
                if bpe.token_spans_into(text, out) {
                    Ok(())
                } else {
                    Err(Error::Unsupported(format!(
                        "token byte spans are unavailable when normalization may rewrite the source for {}",
                        self.model.id
                    )))
                }
            }
            Engine::HfMetaspaceBpe(bpe) => {
                if bpe.token_spans_into(text, out) {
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
                if sp.token_spans_into(text, out)? {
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
                if backends::gemini4::token_spans_into(sp, text, out)? {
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
            Engine::HfBpe(bpe) => bpe.can_nl_split(),
            Engine::HfMetaspaceBpe(bpe) => bpe.is_nl_safe_split(),
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::SentencePiece(sp) | Engine::Gemini4(sp) => sp.is_nl_isolated(),
            _ => false,
        }
    }

    /// Count an interior slice of a larger document without prompt-start framing or synthetic
    /// document-start prefixes (e.g. Claude `frame_bow`/`frame_tail` or Unigram `orig_start == 0`).
    pub(crate) fn count_interior_slice(&self, text: &str) -> Result<u64, Error> {
        match self.engine.as_ref() {
            Engine::ClaudeModern(tokenizer) => Ok(tokenizer.interior_count(text)),
            Engine::ClaudeLegacy => Ok(backends::claude_legacy::count_interior(text)),
            Engine::HfMetaspaceBpe(bpe) => Ok(bpe.count_interior(text)),
            Engine::HfUnigram(uni) => Ok(uni.count_interior(text)),
            _ => self.text_tokens(text),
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
        let bytes = buf.as_bytes();
        let hi = max_cut.min(bytes.len().saturating_sub(1));
        let lo = min_cut.max(1);
        if hi < lo {
            return None;
        }
        let is_ascii_ws = |b: u8| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c);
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
        let find_o200k_seam = |allow_inline: bool| -> Option<usize> {
            for pos in (lo..=hi).rev() {
                if bytes[pos - 1] == b'\n' && is_safe_nl_next(pos) {
                    return Some(pos);
                }
            }
            if allow_inline {
                let inline_hi = hi.min(bytes.len().saturating_sub(2));
                if inline_hi >= lo {
                    for pos in (lo..=inline_hi).rev() {
                        if bytes[pos - 1].is_ascii_alphabetic() {
                            let b = bytes[pos];
                            let next = bytes[pos + 1];
                            if (b == b' ' && next.is_ascii_alphabetic())
                                || (b == b'"' && matches!(next, b',' | b':' | b'}' | b']'))
                            {
                                return Some(pos);
                            }
                        }
                    }
                }
            }
            None
        };
        match self.engine.as_ref() {
            Engine::Bpe(bpe) if bpe.is_nl_safe() => find_o200k_seam(true),
            Engine::Ranked(bpe) if bpe.is_nl_safe() => find_o200k_seam(bpe.is_inline_safe()),
            Engine::GrokUnicode => find_o200k_seam(false),
            Engine::GrokWords(_) => find_o200k_seam(true),
            Engine::Inkling(enc) if enc.is_o200k_fast() => find_o200k_seam(true),
            Engine::NovaDigits => {
                for pos in (lo..=hi).rev() {
                    if bytes[pos - 1].is_ascii_digit()
                        || (bytes[pos - 1] == b'\n' && is_safe_nl_next(pos))
                    {
                        return Some(pos);
                    }
                }
                None
            }
            Engine::HfBpe(bpe) if bpe.can_nl_split() => {
                for pos in (lo..=hi).rev() {
                    if bytes[pos - 1] == b'\n' && is_safe_nl_next(pos) {
                        return Some(pos);
                    }
                }
                if bpe.can_inline_split() {
                    let inline_hi = hi.min(bytes.len().saturating_sub(2));
                    if inline_hi >= lo {
                        for pos in (lo..=inline_hi).rev() {
                            if bytes[pos] == b' '
                                && bytes[pos - 1].is_ascii_alphabetic()
                                && bytes[pos + 1].is_ascii_alphabetic()
                            {
                                return Some(pos);
                            }
                        }
                    }
                }
                None
            }
            Engine::HfMetaspaceBpe(bpe) if bpe.is_nl_safe_split() => {
                for pos in (lo..=hi).rev() {
                    let b = bytes[pos];
                    if bytes[pos - 1] == b'\n'
                        && !matches!(b, b'\n' | b'\r' | b' ')
                        && buf.is_char_boundary(pos)
                        && (pos + 3 > bytes.len() || &bytes[pos..pos + 3] != backends::SP_BYTES)
                    {
                        return Some(pos);
                    }
                }
                if let Some(sp_cross_prev) = bpe.stream_space_cross_prev() {
                    for pos in (lo..=hi).rev() {
                        let prev = bytes[pos - 1];
                        if bytes[pos] == b' '
                            && prev != b' '
                            && !sp_cross_prev[prev as usize]
                            && (pos < 3 || &bytes[pos - 3..pos] != backends::SP_BYTES)
                        {
                            return Some(pos);
                        }
                    }
                }
                None
            }
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::SentencePiece(sp) if sp.is_nl_isolated() => {
                for pos in (lo..=hi).rev() {
                    let b = bytes[pos];
                    if bytes[pos - 1] == b'\n'
                        && !matches!(b, b'\n' | b'\r' | b' ')
                        && buf.is_char_boundary(pos)
                        && (pos + 3 > bytes.len() || &bytes[pos..pos + 3] != backends::SP_BYTES)
                    {
                        return Some(pos);
                    }
                }
                if let Some(sp_cross_prev) = sp.stream_space_cross_prev() {
                    for pos in (lo..=hi).rev() {
                        let prev = bytes[pos - 1];
                        if bytes[pos] == b' '
                            && prev != b' '
                            && !sp_cross_prev[prev as usize]
                            && (pos < 3 || &bytes[pos - 3..pos] != backends::SP_BYTES)
                        {
                            return Some(pos);
                        }
                    }
                }
                None
            }
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::Gemini4(sp) if sp.is_nl_isolated() => {
                for pos in (lo..=hi).rev() {
                    let b = bytes[pos];
                    if bytes[pos - 1] == b'\n'
                        && !matches!(b, b'\n' | b'\r' | b' ')
                        && buf.is_char_boundary(pos)
                        && (pos + 3 > bytes.len() || &bytes[pos..pos + 3] != backends::SP_BYTES)
                    {
                        return Some(pos);
                    }
                }
                None
            }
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
            Engine::ClaudeModern(_) => (lo.max(2)..=hi)
                .rev()
                .find(|&pos| claude::ClaudeTokenizer::is_safe_seam(bytes, pos)),
            Engine::ClaudeLegacy => (lo.max(2)..=hi)
                .rev()
                .find(|&pos| backends::claude_legacy::is_safe_seam(bytes, pos)),
            Engine::HfUnigram(uni) => (lo..=hi).rev().find(|&pos| uni.is_safe_seam_at(bytes, pos)),
            _ => None,
        }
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
            Engine::HfUnigram(uni) => Ok(if is_first {
                uni.count(text)
            } else {
                uni.count_interior(text)
            }),
            _ => self.text_tokens(text),
        }
    }

    /// True when every non-empty UTF-8 string produces at least 1 token on this engine
    /// (enables O(1) `fits(_, 0) == false` and `truncate(_, 0) == ""`).
    #[inline]
    pub(crate) fn nonempty_produces_at_least_one_token(&self) -> bool {
        match self.engine.as_ref() {
            Engine::Bpe(_)
            | Engine::Ranked(_)
            | Engine::Kimi(_)
            | Engine::DashScope(_)
            | Engine::Inkling(_)
            | Engine::GrokUnicode
            | Engine::GrokWords(_)
            | Engine::NovaDigits => true,
            Engine::HfBpe(bpe) => !bpe.can_erase_input(),
            Engine::HfMetaspaceBpe(bpe) => bpe.is_byte_bounded(),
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
                return Some(PrefixHint::Exceeded {
                    cut: prev,
                    tokens_at_cut: None,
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
                    return Some(PrefixHint::Exceeded {
                        cut: prev,
                        tokens_at_cut: None,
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
                return Some(PrefixHint::Exceeded {
                    cut: prev,
                    tokens_at_cut: None,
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
    /// Uses Hugging Face's native batch path for `tokenizer.json` engines and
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
        {
            use rayon::prelude::*;
            let total_bytes: usize = texts
                .iter()
                .fold(0usize, |acc, s| acc.saturating_add(s.as_ref().len()));
            if texts.len() >= 64
                || (texts.len() >= 8 && total_bytes >= 32_768)
                || (texts.len() >= 2 && total_bytes >= 131_072)
            {
                return texts
                    .par_iter()
                    .map(|s| self.text_tokens(s.as_ref()))
                    .collect();
            }
        }
        texts.iter().map(|s| self.text_tokens(s.as_ref())).collect()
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
            Engine::HfMetaspaceBpe(bpe) => bpe.is_byte_bounded(),
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::SentencePiece(sp) => sp.is_byte_bounded(),
            _ => false,
        }
    }

    #[inline]
    pub(crate) fn supports_token_spans(&self) -> bool {
        match self.engine.as_ref() {
            Engine::Bpe(_) | Engine::Ranked(_) => true,
            Engine::HfBpe(bpe) => !bpe.can_erase_input(),
            Engine::HfMetaspaceBpe(bpe) => bpe.is_byte_bounded(),
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            Engine::SentencePiece(sp) | Engine::Gemini4(sp) => sp.is_byte_bounded(),
            #[cfg(feature = "hf-tokenizers")]
            Engine::HuggingFace(_) => true,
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
