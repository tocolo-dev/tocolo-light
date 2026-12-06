use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::LazyLock};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    Cl100kBase,
    O200kBase,
    Artifact,
    Reference,
    Inferred,
    MeasuredO200k,
    Proxy,
    Claude,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Vision {
    KimiK2,
    KimiK3,
    #[serde(rename = "mistral_1540")]
    Mistral1540,
    GeminiEmbedding,
    Tile85,
    Tile2833,
    Tile70,
    Tile75,
    ClaudeStandard,
    ClaudeHigh,
    Patch6,
    Patch56,
    Patch55,
    Patch54,
    Patch52,
    Patch41mini,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PdfRule {
    Claude,
    Gemini25,
    GeminiEmbedding,
}

/// A case-sensitive registry identifier. Hosted aliases can change upstream.
#[derive(Debug, Serialize, Deserialize)]
pub struct Model {
    pub id: String,
    pub provider: String,
    pub task: String,
    pub released: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limits: Option<crate::ModelLimits>,
    pub backend: Backend,
    pub artifact: Option<String>,
    pub pdf: Option<PdfRule>,
    pub vision: Option<Vision>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio: Option<crate::AudioRules>,
    /// Supports a checkpoint template or a measured one-user request profile.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub single_user: bool,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Artifact {
    pub format: Option<String>,
    pub pattern: Option<String>,
    pub chunking: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ordinary_vocab_size: Option<u32>,
    pub url: Option<String>,
    pub revision: String,
    pub sha256: String,
    pub bytes: u64,
    pub license: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_template: Option<crate::UserTemplate>,
    /// Preset voice placeholder lengths from the pinned speech tokenizer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speech_voices: Option<BTreeMap<String, u64>>,
}

#[derive(Deserialize)]
struct TextMapping<'a> {
    basis: &'a str,
    #[serde(borrow)]
    user_frame: Option<crate::message::ObservedFrame<'a>>,
}

static TEXT_MAPPINGS: LazyLock<BTreeMap<&str, TextMapping<'static>>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../data/text_mappings.json"))
        .expect("validated text mappings")
});

pub(crate) fn observed_user_frame(model: &Model) -> Option<crate::message::ObservedFrame<'static>> {
    TEXT_MAPPINGS.get(model.id.as_str())?.user_frame
}

pub(crate) fn inference_basis(model: &Model) -> Option<&'static str> {
    (model.backend == Backend::Inferred).then(|| TEXT_MAPPINGS[model.id.as_str()].basis)
}

static MODELS: LazyLock<Vec<Model>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../data/models.json")).expect("validated model registry")
});
static ARTIFACTS: LazyLock<BTreeMap<String, Artifact>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../data/artifacts.json"))
        .expect("validated artifact registry")
});

pub fn models() -> &'static [Model] {
    &MODELS
}
/// Accept an exact catalog ID or that ID prefixed by its exact catalog provider.
pub fn model(id: &str) -> Option<&'static Model> {
    exact_model(id).or_else(|| {
        let (provider, suffix) = id.split_once('/')?;
        exact_model(suffix).filter(|m| m.provider == provider)
    })
}

fn exact_model(id: &str) -> Option<&'static Model> {
    MODELS
        .binary_search_by_key(&id, |m| m.id.as_str())
        .ok()
        .map(|i| &MODELS[i])
}
pub fn artifact(repo: &str) -> Option<&'static Artifact> {
    ARTIFACTS.get(repo)
}
