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
    GeminiTiled,
    QwenVl28,
    QwenVl32,
    Llama4Vision,
    GemmaVision,
    Gemma4,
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
    #[serde(rename = "openai", alias = "open_ai")]
    OpenAi,
}

/// A registry identifier. Hosted aliases can change upstream.
#[derive(Debug, Clone, Serialize, Deserialize)]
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
    user_frame: Option<crate::request::templates::ObservedFrame<'a>>,
}

static TEXT_MAPPINGS: LazyLock<BTreeMap<&str, TextMapping<'static>>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../data/text_mappings.json"))
        .expect("validated text mappings")
});

pub(crate) fn observed_user_frame(
    model: &Model,
) -> Option<crate::request::templates::ObservedFrame<'static>> {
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
/// Resolve an exact catalog ID, a provider-prefixed ID (including common routing prefixes
/// like `openrouter/`, `vertex/`, `bedrock/`, `us.`/`eu.`/`apac.`/`global.`), case-insensitive
/// match, or an unrecognized dated snapshot (`-YYYY-MM-DD` / `-YYYYMMDD`) falling back to its base model.
pub fn model(id: &str) -> Option<&'static Model> {
    resolve_model(id).map(|(m, _)| m)
}

/// Resolve a model ID and report whether resolution required a dated-snapshot fallback.
pub(crate) fn resolve_model(id: &str) -> Option<(&'static Model, bool)> {
    if let Some(m) = exact_model(id) {
        return Some((m, false));
    }
    if let Some(m) = resolve_without_snapshot_fallback(id) {
        return Some((m, false));
    }
    if let Some(base) = strip_dated_suffix(id)
        && let Some(m) = resolve_without_snapshot_fallback(base)
    {
        return Some((m, true));
    }
    None
}

fn resolve_without_snapshot_fallback(id: &str) -> Option<&'static Model> {
    if let Some(m) = exact_model(id) {
        return Some(m);
    }
    // Strip well-known gateway/region routing prefixes (e.g. `openrouter/`, `vertex/`, `bedrock/`, `us.`).
    let stripped = strip_routing_prefix(id);
    if stripped != id
        && let Some(m) = exact_model(stripped)
    {
        return Some(m);
    }
    // Check `<provider>/<suffix>` while verifying provider compatibility (so `anthropic/gpt-4o` fails).
    if let Some((prefix, suffix)) = stripped.split_once('/') {
        if let Some(m) = find_case_insensitive(suffix)
            && provider_matches(prefix, &m.provider)
        {
            return Some(m);
        }
        if let Some(m) = MODELS.iter().find(|m| {
            m.id.split_once('/')
                .is_some_and(|(_, tail)| tail.eq_ignore_ascii_case(suffix))
                && provider_matches(prefix, &m.provider)
        }) {
            return Some(m);
        }
    }
    // Finally, try direct case-insensitive lookup on the unprefixed or gateway-stripped identifier.
    find_case_insensitive(stripped)
}

fn strip_routing_prefix(mut id: &str) -> &str {
    for prefix in ["openrouter/", "vertex/", "bedrock/", "azure/"] {
        if id.len() > prefix.len() && id[..prefix.len()].eq_ignore_ascii_case(prefix) {
            id = &id[prefix.len()..];
            break;
        }
    }
    for region in ["us.", "eu.", "apac.", "global."] {
        if id.len() > region.len() && id[..region.len()].eq_ignore_ascii_case(region) {
            let candidate = &id[region.len()..];
            // Only strip if the un-regioned ID isn't itself an exact catalog entry (e.g. `us.amazon.ergo-1.0`).
            if exact_model(id).is_none() {
                id = candidate;
            }
            break;
        }
    }
    id
}

fn provider_matches(prefix: &str, catalog_provider: &str) -> bool {
    if prefix.eq_ignore_ascii_case(catalog_provider) {
        return true;
    }
    let norm = |s: &str| match s.to_ascii_lowercase().as_str() {
        "qwen" | "alibaba" | "dashscope" => "alibaba",
        "mistral" | "mistralai" => "mistral",
        "zai" | "zai-org" | "zhipu" => "zai",
        "deepseek" | "deepseek-ai" => "deepseek",
        "minimax" | "minimaxai" => "minimax",
        "meta" | "meta-llama" | "meta-models" => "meta",
        "amazon" | "amazon-bedrock" | "amazon-fmr" => "amazon",
        "google" | "vertex" => "google",
        "moonshot" | "moonshotai" => "moonshotai",
        "liquid" | "liquidai" => "liquidai",
        "ibm" | "ibm-granite" => "ibm-granite",
        "allenai" => "allenai",
        "baidu" => "baidu",
        "tencent" => "tencent",
        "stepfun" | "stepfun-ai" => "stepfun",
        "inclusionai" => "inclusionai",
        "reflection" => "reflection",
        "radixark" => "radixark",
        other => {
            if other == "openai" {
                "openai"
            } else if other == "anthropic" {
                "anthropic"
            } else if other == "xai" || other == "x-ai" {
                "xai"
            } else if other == "cohere" || other == "coherelabs" {
                "cohere"
            } else if other == "nvidia" {
                "nvidia"
            } else {
                ""
            }
        }
    };
    let a = norm(prefix);
    !a.is_empty() && a == norm(catalog_provider)
}

fn strip_dated_suffix(id: &str) -> Option<&str> {
    // Match `-YYYY-MM-DD` (11 bytes)
    if id.len() > 11 {
        let tail = &id[id.len() - 11..];
        let b = tail.as_bytes();
        if b[0] == b'-'
            && b[5] == b'-'
            && b[8] == b'-'
            && b[1..5].iter().all(u8::is_ascii_digit)
            && b[6..8].iter().all(u8::is_ascii_digit)
            && b[9..11].iter().all(u8::is_ascii_digit)
        {
            return Some(&id[..id.len() - 11]);
        }
    }
    // Match `-YYYYMMDD` (9 bytes)
    if id.len() > 9 {
        let tail = &id[id.len() - 9..];
        let b = tail.as_bytes();
        if b[0] == b'-' && b[1..9].iter().all(u8::is_ascii_digit) {
            return Some(&id[..id.len() - 9]);
        }
    }
    None
}

fn find_case_insensitive(id: &str) -> Option<&'static Model> {
    if let Some(m) = exact_model(id) {
        return Some(m);
    }
    MODELS.iter().find(|m| m.id.eq_ignore_ascii_case(id))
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

pub fn artifacts() -> &'static BTreeMap<String, Artifact> {
    &ARTIFACTS
}
