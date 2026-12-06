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
mod audio;
pub use audio::{AudioDirection, AudioMethod, AudioRules};
mod calibration;
pub use calibration::Calibration;
mod catalog;
mod claude;
mod claude_legacy;
mod ffi;
mod gemini4;
mod grok;
mod inkling;
mod media;
mod message;
pub use message::{TemplateStyle, UserTemplate};
mod nova;
mod ranked;
pub use catalog::{Artifact, Backend, Model, PdfRule, Vision, artifact, model, models};
pub use media::{Detail, PdfCount};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{fs, path::Path};
use tokenizers::Tokenizer;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("unknown model: {0}")]
    UnknownModel(String),
    #[error("exact text tokenizer unavailable: {0}")]
    ExactUnavailable(String),
    #[error("invalid tokenizer artifact: {0}")]
    Artifact(String),
    #[error("tokenization failed: {0}")]
    Tokenization(String),
    #[error("unsupported input or detail: {0}")]
    Unsupported(String),
    #[error("invalid input: {0}")]
    Invalid(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Options<'a> {
    /// Directory containing verified tokenizer artifacts named by SHA-256.
    pub cache: Option<&'a Path>,
    /// Reject text proxies when preparing the counter.
    pub exact_text: bool,
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Quality {
    Exact,
    Estimate,
    Formula,
}

#[derive(Clone, Debug, Serialize)]
pub struct Count {
    pub tokens: u64,
    pub quality: Quality,
    /// Encoding, pinned file hash, or calculation used to obtain the count.
    pub method: String,
}

enum Engine {
    GrokUnicode,
    GrokWords(Box<tiktoken_rs::CoreBPE>),
    NovaDigits,
    DashScope(Box<tiktoken_rs::CoreBPE>),
    Gemini4(Box<sentencepiece::SentencePieceProcessor>),
    SentencePiece(Box<sentencepiece::SentencePieceProcessor>),
    Ranked(Box<tiktoken_rs::CoreBPE>),
    Inkling(Box<inkling::Encoder>),
    Kimi(Box<tiktoken_rs::CoreBPE>),
    ClaudeLegacy,
    ClaudeModern(crate::claude::ClaudeTokenizer),
    Bpe(fn() -> &'static tiktoken_rs::CoreBPE),
    HuggingFace(Box<Tokenizer>),
}

fn claude_engine(id: &str) -> (Engine, &'static str) {
    use crate::claude::{ClaudeTokenizer, ClaudeVersion};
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

pub struct Counter {
    model: &'static Model,
    engine: Engine,
    quality: Quality,
    method: String,
}
fn load_tokenizer(repo: &str, pin: &Artifact, directory: &Path) -> Result<Option<Engine>, Error> {
    let bytes = match fs::read(directory.join(&pin.sha256)) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    if bytes.len() as u64 != pin.bytes || format!("{:x}", Sha256::digest(&bytes)) != pin.sha256 {
        return Err(Error::Artifact(format!("checksum mismatch for {repo}")));
    }
    if pin.format.as_deref() == Some("tml_h200k") {
        return Ok(Some(Engine::Inkling(Box::new(inkling::Encoder::load(
            &bytes, pin,
        )?))));
    }
    if pin.format.as_deref() == Some("xai_tok") {
        if pin.chunking.as_deref() != Some("grok_ascii_words_v1") {
            return Err(Error::Artifact(format!(
                "unknown xAI text profile for {repo}"
            )));
        }
        return Ok(Some(Engine::GrokWords(Box::new(grok::word_ranks(&bytes)?))));
    }
    if matches!(pin.format.as_deref(), Some("tekken" | "tiktoken")) {
        let bpe = Box::new(ranked::load(&bytes, pin)?);
        return Ok(Some(match pin.chunking.as_deref() {
            Some("kimi") => Engine::Kimi(bpe),
            Some("dashscope") => Engine::DashScope(bpe),
            None => Engine::Ranked(bpe),
            Some(other) => {
                return Err(Error::Artifact(format!(
                    "unrecognized chunking rule {other}"
                )));
            }
        }));
    }
    if pin.format.as_deref() == Some("gemini4_spm_v1") {
        use std::io::Read;
        let mut decoded = Vec::new();
        ruzstd::decoding::StreamingDecoder::new(bytes.as_slice())
            .map_err(|e| Error::Artifact(e.to_string()))?
            .read_to_end(&mut decoded)?;
        let sp = sentencepiece::SentencePieceProcessor::from_serialized_proto(&decoded)
            .map_err(|e| Error::Artifact(e.to_string()))?;
        return Ok(Some(Engine::Gemini4(Box::new(sp))));
    }
    if pin.format.as_deref() == Some("sentencepiece") {
        let processor = sentencepiece::SentencePieceProcessor::from_serialized_proto(&bytes)
            .map_err(|e| Error::Artifact(e.to_string()))?;
        return Ok(Some(Engine::SentencePiece(Box::new(processor))));
    }
    let mut tokenizer = Tokenizer::from_bytes(bytes).map_err(|e| Error::Artifact(e.to_string()))?;
    if pin.format.as_deref() == Some("canary_salm") {
        // NeMo SALM registers this locator on the inherited Qwen tokenizer.
        tokenizer.add_special_tokens(&[tokenizers::AddedToken::from("<|audioplaceholder|>", true)]);
    }
    tokenizer.with_padding(None);
    tokenizer
        .with_truncation(None)
        .map_err(|e| Error::Artifact(e.to_string()))?;
    Ok(Some(Engine::HuggingFace(Box::new(tokenizer))))
}

impl Counter {
    /// Prepare a reusable counter. Missing assets can use an explicitly labeled
    /// proxy. An unreadable or invalid installed asset always produces an error.
    pub fn new(id: &str, options: Options<'_>) -> Result<Self, Error> {
        let model = model(id).ok_or_else(|| Error::UnknownModel(id.into()))?;
        let (engine, quality, method) = match model.backend {
            Backend::Cl100kBase => (
                Engine::Bpe(tiktoken_rs::cl100k_base_singleton),
                Quality::Exact,
                "cl100k_base",
            ),
            Backend::O200kBase => (
                Engine::Bpe(tiktoken_rs::o200k_base_singleton),
                Quality::Exact,
                "o200k_base",
            ),
            Backend::MeasuredO200k => {
                if options.exact_text {
                    return Err(Error::ExactUnavailable(id.into()));
                }
                (
                    Engine::Bpe(tiktoken_rs::o200k_base_singleton),
                    Quality::Estimate,
                    "inferred:o200k_base",
                )
            }
            Backend::Claude => {
                if options.exact_text {
                    return Err(Error::ExactUnavailable(id.into()));
                }
                let (engine, method) = claude_engine(id);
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
                            Engine::Bpe(tiktoken_rs::o200k_base_singleton),
                            "configured:o200k_base",
                        ),
                        _ => {
                            return Err(Error::Artifact(format!(
                                "unrecognized bundled estimate for {id}"
                            )));
                        }
                    };
                    return Ok(Self {
                        model,
                        engine,
                        quality: Quality::Estimate,
                        method: method.into(),
                    });
                }
                if let (Some(repo), Some(dir)) = (&model.artifact, options.cache) {
                    let pin = artifact(repo).expect("validated artifact registry");
                    if let Some(tokenizer) = load_tokenizer(repo, pin, dir)? {
                        return Ok(Self {
                            model,
                            engine: tokenizer,
                            quality: if model.backend == Backend::Artifact {
                                Quality::Exact
                            } else {
                                Quality::Estimate
                            },
                            method: format!(
                                "{}{}:{}",
                                match basis {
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
                        });
                    }
                    // Prior installations of these routes provisioned Gemma 3.
                    if pin.format.as_deref() == Some("gemini4_spm_v1") {
                        let previous = "google/gemma_pytorch";
                        let pin = artifact(previous).expect("pinned Gemma 3");
                        if let Some(engine) = load_tokenizer(previous, pin, dir)? {
                            return Ok(Self {
                                model,
                                engine,
                                quality: Quality::Estimate,
                                method: format!("partial:sentencepiece:{}", pin.sha256),
                            });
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
                    Engine::Bpe(tiktoken_rs::o200k_base_singleton),
                    Quality::Estimate,
                    method,
                )
            }
        };
        Ok(Self {
            model,
            engine,
            quality,
            method: method.into(),
        })
    }
    pub fn model(&self) -> &'static Model {
        self.model
    }
    /// Raw input content. The tokenizer's added-token matching is retained for HF
    /// artifacts; automatic special tokens, padding and truncation are disabled.
    pub fn text(&self, text: &str) -> Result<Count, Error> {
        let tokens = match &self.engine {
            Engine::DashScope(bpe) => ranked::dashscope_count(bpe, text) as u64,
            Engine::NovaDigits => nova::count(text),
            Engine::GrokUnicode => grok::count(text),
            Engine::GrokWords(words) => grok::count_with_word_ranks(words, text)?,
            Engine::Inkling(encoder) => encoder.count(text)?,
            Engine::Ranked(bpe) => bpe.count_ordinary(text) as u64,
            Engine::Kimi(bpe) => ranked::kimi_count(bpe, text) as u64,
            Engine::Gemini4(sp) => gemini4::count(sp, text)?,
            Engine::SentencePiece(sp) => sp
                .encode(text)
                .map_err(|e| Error::Tokenization(e.to_string()))?
                .len() as u64,
            Engine::ClaudeLegacy => claude_legacy::count(text),
            Engine::ClaudeModern(tokenizer) => tokenizer.content_count(text) as u64,
            Engine::Bpe(bpe) => bpe().count_ordinary(text) as u64,
            Engine::HuggingFace(hf) => hf
                .encode_fast(text, false)
                .map_err(|e| Error::Tokenization(e.to_string()))?
                .len() as u64,
        };
        Ok(Count {
            tokens,
            quality: self.quality,
            method: self.method.clone(),
        })
    }
}
