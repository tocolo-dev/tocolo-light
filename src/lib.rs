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
mod calibration;
pub use calibration::Calibration;
mod catalog;
mod ffi;
mod media;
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
    /// Directory containing verified tokenizer.json files named by SHA-256.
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
    Bpe(fn() -> &'static tiktoken_rs::CoreBPE),
    HuggingFace(Box<Tokenizer>),
}

pub struct Counter {
    model: &'static Model,
    engine: Engine,
    quality: Quality,
    method: String,
}
fn load_tokenizer(
    repo: &str,
    pin: &Artifact,
    directory: &Path,
) -> Result<Option<Tokenizer>, Error> {
    let bytes = match fs::read(directory.join(&pin.sha256)) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    if bytes.len() as u64 != pin.bytes || format!("{:x}", Sha256::digest(&bytes)) != pin.sha256 {
        return Err(Error::Artifact(format!("checksum mismatch for {repo}")));
    }
    let mut tokenizer = Tokenizer::from_bytes(bytes).map_err(|e| Error::Artifact(e.to_string()))?;
    tokenizer.with_padding(None);
    tokenizer
        .with_truncation(None)
        .map_err(|e| Error::Artifact(e.to_string()))?;
    Ok(Some(tokenizer))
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
            Backend::Proxy | Backend::Artifact | Backend::Reference => {
                if options.exact_text && model.backend != Backend::Artifact {
                    return Err(Error::ExactUnavailable(id.into()));
                }
                if let (Some(repo), Some(dir)) = (&model.artifact, options.cache) {
                    let pin = artifact(repo).expect("validated artifact registry");
                    if let Some(tokenizer) = load_tokenizer(repo, pin, dir)? {
                        return Ok(Self {
                            model,
                            engine: Engine::HuggingFace(Box::new(tokenizer)),
                            quality: if model.backend == Backend::Reference {
                                Quality::Estimate
                            } else {
                                Quality::Exact
                            },
                            method: format!("tokenizer.json:{}", pin.sha256),
                        });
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
            Engine::Bpe(bpe) => bpe().count_ordinary(text),
            Engine::HuggingFace(hf) => hf
                .encode_fast(text, false)
                .map_err(|e| Error::Tokenization(e.to_string()))?
                .len(),
        };
        Ok(Count {
            tokens: tokens as u64,
            quality: self.quality,
            method: self.method.clone(),
        })
    }
}
