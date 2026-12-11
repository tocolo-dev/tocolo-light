use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::LazyLock};

/// Text tokenization backend category recorded for a catalog [`Model`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    /// Bundled OpenAI `cl100k_base` BPE encoding.
    Cl100kBase,
    /// Bundled OpenAI `o200k_base` BPE encoding.
    O200kBase,
    /// Pinned external checkpoint tokenizer artifact (`data/artifacts.json`).
    Artifact,
    /// Pinned local reference tokenizer for a hosted model route.
    Reference,
    /// Empirically inferred family mapping or partial rule adaptation.
    Inferred,
    /// Hosted model empirically measured to track `o200k_base`.
    MeasuredO200k,
    /// Generic fallback proxy (`o200k_base`).
    Proxy,
    /// Bundled reconstructed Claude tokenizer DFA.
    Claude,
}

/// Model-specific image token sizing rule.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Vision {
    /// Kimi K2 14px patch grid (2x2 merged).
    KimiK2,
    /// Kimi K3 expanded 14px patch grid (2x2 merged).
    KimiK3,
    /// Mistral vision 1540px rescaled patch grid with row terminators.
    #[serde(rename = "mistral_1540")]
    Mistral1540,
    /// Gemini Embedding 2 fixed per-image budget.
    GeminiEmbedding,
    /// Gemini 2.0/2.5/3/4 768px tiled vision sizing (258 tokens/tile).
    GeminiTiled,
    /// Qwen VL/Omni 28px patch grid.
    QwenVl28,
    /// Qwen 3.5/3.8 VL 32px patch grid.
    QwenVl32,
    /// Llama 4 Scout/Maverick 336px tiles plus overview tokens.
    Llama4Vision,
    /// Gemma 4 variable aspect-ratio vision patch sizing.
    Gemma4,
    /// OpenAI 512px tile rule (85 base + 170/tile).
    Tile85,
    /// OpenAI 512px tile rule (2833 base + 5667/tile).
    Tile2833,
    /// OpenAI 512px tile rule (70 base + 140/tile).
    Tile70,
    /// OpenAI 512px tile rule (75 base + 150/tile).
    Tile75,
    /// Claude 28px standard-tier patch sizing.
    ClaudeStandard,
    /// Claude 28px high-tier patch sizing.
    ClaudeHigh,
    /// OpenAI GPT-6 32px patch sizing.
    Patch6,
    /// OpenAI GPT-5.6 32px patch sizing.
    Patch56,
    /// OpenAI GPT-5.5 32px patch sizing.
    Patch55,
    /// OpenAI GPT-5.4 32px patch sizing.
    Patch54,
    /// OpenAI GPT-5.2 32px patch sizing.
    Patch52,
    /// OpenAI GPT-4.1-mini 32px patch sizing (1.62x multiplier).
    Patch41mini,
}

/// Model-specific native PDF page accounting rule.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PdfRule {
    /// Claude selectable text plus standard-tier per-page visual allowance.
    Claude,
    /// Gemini 2.0/2.5/3/4 flat 258 tokens per page.
    Gemini25,
    /// Gemini Embedding 2 flat 258 tokens per page.
    GeminiEmbedding,
    /// OpenAI selectable text plus per-page image allowance.
    #[serde(rename = "openai", alias = "open_ai")]
    OpenAi,
}

/// A cataloged model entry. Hosted aliases can change upstream.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Model {
    /// Canonical catalog identifier.
    pub id: String,
    /// Provider or organization name.
    pub provider: String,
    /// Primary model task (`generation`, `embedding`, `audio`, etc.).
    pub task: String,
    /// Known release date (`YYYY-MM-DD`), when recorded.
    pub released: Option<String>,
    /// Context window and output token limits, when recorded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limits: Option<crate::ModelLimits>,
    /// Text counting backend category.
    pub backend: Backend,
    /// Key in [`artifacts`] for pinned external tokenizer files, if any.
    pub artifact: Option<String>,
    /// Native PDF accounting rule, if supported.
    pub pdf: Option<PdfRule>,
    /// Image sizing rule, if supported.
    pub vision: Option<Vision>,
    /// Audio input/output accounting rules, if supported.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio: Option<crate::AudioRules>,
    /// True when the model supports [`crate::Counter::user_message`].
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub single_user: bool,
}

/// Pinned external tokenizer artifact metadata (`data/artifacts.json`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Artifact {
    /// Tokenizer file format (`None` for standard `tokenizer.json`, or `"tiktoken"`, `"tekken"`, `"sentencepiece"`, etc.).
    pub format: Option<String>,
    /// Optional explicit regex pre-tokenization pattern for ranked BPE files.
    pub pattern: Option<String>,
    /// Optional provider-specific chunking profile (`"kimi"`, `"dashscope"`, `"grok_ascii_words_v1"`).
    pub chunking: Option<String>,
    /// Optional ordinary vocabulary cap (used by Mistral Tekken).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ordinary_vocab_size: Option<u32>,
    /// Source download URL at the pinned upstream revision.
    pub url: Option<String>,
    /// Pinned upstream commit hash or revision tag.
    pub revision: String,
    /// Expected lowercase hex SHA-256 digest.
    pub sha256: String,
    /// Expected exact byte length.
    pub bytes: u64,
    /// Upstream license identifier.
    pub license: String,
    /// Verified single-user chat template profile, if available.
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
    (model.backend == Backend::Inferred)
        .then(|| TEXT_MAPPINGS.get(model.id.as_str()).map(|m| m.basis))
        .flatten()
}

static MODELS: LazyLock<Vec<Model>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../data/models.json")).expect("validated model registry")
});
static ARTIFACTS: LazyLock<BTreeMap<String, Artifact>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../data/artifacts.json"))
        .expect("validated artifact registry")
});

/// Return all cataloged models sorted by canonical ID.
#[must_use]
pub fn models() -> &'static [Model] {
    &MODELS
}
/// Resolve an exact catalog ID, a provider-prefixed ID (including common routing prefixes
/// like `openrouter/`, `vertex/`, `bedrock/`, `us.`/`eu.`/`apac.`/`global.`), case-insensitive
/// match, or an unrecognized dated snapshot (`-YYYY-MM-DD` / `-YYYYMMDD`) falling back to its base model.
#[must_use]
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
    if let Some(m) = find_case_insensitive(id) {
        return Some(m);
    }
    // Strip well-known gateway/region routing prefixes (e.g. `openrouter/`, `vertex/`, `bedrock/`, `us.`).
    let (gateway, stripped) = strip_routing_prefix(id);
    if stripped != id {
        // When a gateway prefix was explicitly given, prefer an entry owned by that gateway
        // before falling back to a gateway-compatible canonical entry (preventing cross-gateway
        // misrouting like `openrouter/` -> `cloudflare` or `vertex/gpt-4o`).
        if let Some(gw) = gateway
            && let Some(m) = MODELS
                .iter()
                .find(|m| m.provider == gw && m.id.eq_ignore_ascii_case(stripped))
        {
            return Some(m);
        }
        if let Some(m) = exact_model(stripped).filter(|m| gateway_allows(gateway, m)) {
            return Some(m);
        }
        if let Some(m) = MODELS
            .iter()
            .find(|m| m.id.eq_ignore_ascii_case(stripped) && gateway_allows(gateway, m))
        {
            return Some(m);
        }
    }
    // Check `<provider>/<suffix>` while verifying provider compatibility (so `anthropic/gpt-4o` fails).
    if let Some((prefix, suffix)) = stripped.split_once('/') {
        if let Some(m) = MODELS.iter().find(|m| {
            m.id.eq_ignore_ascii_case(suffix)
                && provider_matches(prefix, &m.provider)
                && gateway_allows(gateway, m)
        }) {
            return Some(m);
        }
        if let Some(m) = MODELS.iter().find(|m| {
            m.id.split_once('/').is_some_and(|(head, tail)| {
                tail.eq_ignore_ascii_case(suffix)
                    && (provider_matches(prefix, &m.provider) || provider_matches(prefix, head))
            }) && gateway_allows(gateway, m)
        }) {
            return Some(m);
        }
    }
    None
}

fn gateway_allows(gateway: Option<&'static str>, model: &Model) -> bool {
    match gateway {
        None => true,
        Some("openrouter") => !matches!(model.provider.as_str(), "cloudflare" | "amazon-bedrock"),
        Some("cloudflare") => !matches!(model.provider.as_str(), "openrouter" | "amazon-bedrock"),
        Some("vertex") => matches!(
            model.provider.as_str(),
            "google"
                | "anthropic"
                | "mistral"
                | "mistralai"
                | "meta"
                | "deepseek"
                | "alibaba"
                | "moonshotai"
                | "zai"
                | "ai21"
        ),
        Some("bedrock") => !matches!(model.provider.as_str(), "openrouter" | "cloudflare"),
        Some("azure") => !matches!(
            model.provider.as_str(),
            "openrouter" | "cloudflare" | "amazon-bedrock"
        ),
        Some(_) => true,
    }
}

fn strip_routing_prefix(mut id: &str) -> (Option<&'static str>, &str) {
    let mut gateway = None;
    for (prefix, gw) in [
        ("openrouter/", "openrouter"),
        ("vertex/", "vertex"),
        ("bedrock/", "bedrock"),
        ("azure/", "azure"),
        ("cloudflare/", "cloudflare"),
    ] {
        if id.len() > prefix.len()
            && id.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
        {
            id = &id[prefix.len()..];
            gateway = Some(gw);
            break;
        }
    }
    for region in ["us.", "eu.", "apac.", "global."] {
        if id.len() > region.len()
            && id.as_bytes()[..region.len()].eq_ignore_ascii_case(region.as_bytes())
        {
            let candidate = &id[region.len()..];
            // Only strip if the un-regioned ID isn't itself a catalog entry (e.g. `us.amazon.ergo-1.0`).
            if find_case_insensitive(id).is_none() {
                id = candidate;
            }
            break;
        }
    }
    (gateway, id)
}

fn provider_matches(prefix: &str, catalog_provider: &str) -> bool {
    if prefix.eq_ignore_ascii_case(catalog_provider) {
        return true;
    }
    let norm = |s: &str| match s.to_ascii_lowercase().as_str() {
        "qwen" | "alibaba" | "dashscope" => "alibaba",
        "mistral" | "mistralai" => "mistral",
        "zai" | "zai-org" | "z-ai" | "zhipu" => "zai",
        "deepseek" | "deepseek-ai" => "deepseek",
        "minimax" | "minimaxai" => "minimax",
        "meta" | "meta-llama" | "meta-models" => "meta",
        "amazon" | "amazon-bedrock" | "amazon-fmr" => "amazon",
        "google" | "gemini" | "vertex" => "google",
        "moonshot" | "moonshotai" => "moonshotai",
        "liquid" | "liquidai" => "liquidai",
        "ibm" | "ibm-granite" => "ibm-granite",
        "stepfun" | "stepfun-ai" => "stepfun",
        "xiaomi" | "xiaomimimo" => "xiaomi",
        "xai" | "x-ai" => "xai",
        "cohere" | "coherelabs" => "cohere",
        "openai" => "openai",
        "anthropic" => "anthropic",
        "nvidia" => "nvidia",
        "allenai" => "allenai",
        "baidu" => "baidu",
        "tencent" => "tencent",
        "inclusionai" => "inclusionai",
        "reflection" => "reflection",
        "radixark" => "radixark",
        _ => "",
    };
    let a = norm(prefix);
    !a.is_empty() && a == norm(catalog_provider)
}

fn valid_snapshot_date(year: &[u8], month: &[u8], day: &[u8]) -> bool {
    let parse_u16 = |b: &[u8]| {
        std::str::from_utf8(b)
            .ok()
            .and_then(|s| s.parse::<u16>().ok())
    };
    let (Some(y), Some(m), Some(d)) = (parse_u16(year), parse_u16(month), parse_u16(day)) else {
        return false;
    };
    (2020..=2099).contains(&y) && (1..=12).contains(&m) && (1..=31).contains(&d)
}

fn strip_dated_suffix(id: &str) -> Option<&str> {
    let bytes = id.as_bytes();
    // Match `-YYYY-MM-DD` (11 ASCII bytes)
    if bytes.len() > 11 {
        let split = bytes.len() - 11;
        let b = &bytes[split..];
        if b[0] == b'-'
            && b[5] == b'-'
            && b[8] == b'-'
            && b[1..5].iter().all(u8::is_ascii_digit)
            && b[6..8].iter().all(u8::is_ascii_digit)
            && b[9..11].iter().all(u8::is_ascii_digit)
            && valid_snapshot_date(&b[1..5], &b[6..8], &b[9..11])
        {
            return Some(&id[..split]);
        }
    }
    // Match `-YYYYMMDD` (9 ASCII bytes)
    if bytes.len() > 9 {
        let split = bytes.len() - 9;
        let b = &bytes[split..];
        if b[0] == b'-'
            && b[1..9].iter().all(u8::is_ascii_digit)
            && valid_snapshot_date(&b[1..5], &b[5..7], &b[7..9])
        {
            return Some(&id[..split]);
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
/// Look up pinned artifact metadata by repository key.
#[must_use]
pub fn artifact(repo: &str) -> Option<&'static Artifact> {
    ARTIFACTS.get(repo)
}

/// Return the full map of pinned tokenizer artifacts keyed by repository ID.
#[must_use]
pub fn artifacts() -> &'static BTreeMap<String, Artifact> {
    &ARTIFACTS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unicode_model_ids_never_panic_on_prefix_or_suffix_slicing() {
        for bad in [
            "日本語モデル名-2026-01-01",
            "🚀abcdefghijk",
            "éééééééééééé",
            "こんにちは世界",
            "🔥/gpt-4o",
            "gpt-4o-2026-🚀",
        ] {
            assert!(model(bad).is_none());
        }
        assert_eq!(model("openrouter/openai/gpt-4o").unwrap().id, "gpt-4o");
        assert_eq!(model("openrouter/z-ai/glm-5").unwrap().id, "glm-5");
        assert_eq!(
            model("openrouter/xiaomimimo/mimo-v2.6-pro").unwrap().id,
            "mimo-v2.6-pro"
        );
        let (resolved, fallback) = resolve_model("gpt-4o-2099-01-01").unwrap();
        assert_eq!((resolved.id.as_str(), fallback), ("gpt-4o", true));
    }
}
