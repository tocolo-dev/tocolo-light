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

/// Provider-specific video input accounting. Image-only models may still
/// estimate a caller-selected sequence of independent image frames.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoRule {
    /// NVIDIA Nano Omni visual placeholder grid per pair of sampled frames.
    NemotronOmni,
    /// Nemotron Nano 12B v2 VL uses a single tile per supplied video frame.
    NemotronNanoVlV2,
    /// Google Cloud Gemini Embedding 2 with audio extraction off.
    GeminiEmbedding,
    /// Gemini 3 and 4 visual frame budget for static video processing.
    GeminiResolution,
    /// DashScope Qwen3.5+ paired frames and a shared clip budget.
    QwenHosted,
    /// Qwen3-VL embedding helper defaults (one FPS, up to 64 frames).
    QwenVlEmbedding,
    /// MiniMax M3's temporal patch grid.
    #[serde(rename = "minimax_m3")]
    MiniMaxM3,
    /// Voyage 3.5 pixels across sampled video frames.
    VoyageMultimodal,
    /// One requested read before interframe compression, audio separate.
    AstraRead,
    /// Nova Lite and Pro v1, one frame per second up to 960 frames.
    NovaLitePro,
    /// Nova 2 Lite, confirmed examples through 16 minutes.
    Nova2Lite,
}

/// Model-specific image sizing rule.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Vision {
    /// NVIDIA Nano Omni pixel shuffle after dynamic resizing.
    NemotronOmni,
    /// Llama 3.1 Nemotron Nano VL selects tiles by scale and aspect ratio.
    NemotronNanoVl,
    /// Nemotron Nano 12B v2 VL selects the nearest aspect ratio, with a thumbnail.
    NemotronNanoVlV2,
    /// Nemotron 3.5 Embed and Rerank default Pixtral document image grid.
    NemotronRetrieval,
    /// Nemotron Parse 2.0 fixed encoder memory, independent of decoder text.
    NemotronParse2,
    /// Nemotron 3.5 Parse visual prefix in the decoder's shared context.
    NemotronParse35,
    /// Kanana-2-O merged 32px image grid including both vision markers.
    KananaOmni,
    /// GLM-4.5V and 4.6V spatial grid for a duplicated still frame.
    Glm4v,
    /// GLM-5.3-Flash spatial grid.
    Glm5Flash,
    /// Cohere Command A Vision API tiles and high-detail preview.
    CohereCommandA,
    /// Cohere Embed 4 pixel estimate, also applied to Embed 5.
    CohereEmbed,
    /// Mistral contrastive encoder positions, independent of the text sequence.
    MistralEmbedding,
    /// MiMo V2.6 32px image grid.
    MimoV26,
    /// OpenEmbed still images using a 32px merged grid and two vision markers.
    OpenEmbed,
    /// Jina Embeddings v4 default 28px merged grid and two vision markers.
    JinaV4,
    /// Default processor config for Qwen3-VL embedding checkpoints.
    QwenVlEmbedding,
    /// DashScope 32px grid with optional high resolution.
    QwenHosted32,
    /// Qwen4-Max uses high resolution by default.
    Qwen4Max,
    /// MiniMax M3 14px patches merged in pairs along both axes.
    #[serde(rename = "minimax_m3")]
    MiniMaxM3,
    /// Voyage multimodal image pixel allowance.
    VoyageMultimodal,
    /// AWS Nova 2 Lite reported input tokens per image.
    Nova2Flat,
    /// Kimi K2 14px patch grid (2x2 merged).
    KimiK2,
    /// Kimi K3 expanded 14px patch grid (2x2 merged).
    KimiK3,
    /// Mistral vision 1540px rescaled patch grid with row terminators.
    #[serde(rename = "mistral_1540")]
    Mistral1540,
    /// Gemini Embedding 2 fixed per-image budget.
    GeminiEmbedding,
    /// Gemini 2.x and unresolved aliases using 768px tiles.
    GeminiTiled,
    /// Gemini 3 and 4 image input using a resolution-dependent grid.
    GeminiResolution,
    /// Gemini 3.1 Flash image-generation input allowance.
    GeminiImage,
    /// Gemini 3 Pro Image fixed 560-token image input.
    GeminiProImage,
    /// Fara1.5 nested Qwen processor settings with a 32px merged grid.
    Fara15,
    /// Florence-2 fixed visual sequence in the encoder.
    Florence2,
    /// Phi-3 Vision with a sixteen-crop budget.
    Phi3Vision,
    /// Phi-3.5 Vision with the default four-crop budget.
    Phi35Vision,
    /// Phi-4 Multimodal with a masked grid of up to 36 image crops.
    Phi4Multimodal,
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
    /// Legacy o4-mini patch estimate for images that need no resizing.
    PatchO4Mini,
    /// Legacy GPT-5 mini patch estimate for images that need no resizing.
    Patch5Mini,
    /// Legacy GPT-5 nano patch estimate for images that need no resizing.
    Patch5Nano,
}

impl Vision {
    /// Unit returned by the image processor.
    pub fn unit(self) -> crate::CountUnit {
        match self {
            Self::MistralEmbedding | Self::Florence2 | Self::NemotronParse2 => {
                crate::CountUnit::EncoderPositions
            }
            _ => crate::CountUnit::Tokens,
        }
    }
}

/// Model-specific native PDF page accounting rule.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PdfRule {
    /// Claude selectable text plus standard-tier per-page visual allowance.
    Claude,
    /// Gemini 2.x and unresolved aliases, 258 tokens per page.
    Gemini25,
    /// Estimated default page grid on Gemini 3 and 4.
    GeminiResolution,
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
    /// Dedicated provider video rule, when known. See [`crate::Counter::video`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub video: Option<VideoRule>,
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
    /// Split pattern for ranked BPE, or a checkpoint override of the single HF regex split.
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
    /// Automatic markers added by the pinned tokenizer to a single
    /// embedding input. Raw text operations always exclude this framing.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding_special_tokens: Option<u8>,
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

/// Golden dimension-to-token verification case for a [`VisionSpec`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionGoldenCase {
    /// Catalog model ID exercising this vision rule.
    pub model: String,
    /// Input image width in pixels.
    pub width: u32,
    /// Input image height in pixels.
    pub height: u32,
    /// Detail tier passed to [`crate::Counter::image`].
    pub detail: crate::Detail,
    /// Expected visual token count.
    pub tokens: u64,
}

/// Pinned multimodal image processor metadata and golden cases (`data/vision_processors.json`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionSpec {
    /// Upstream checkpoint or documentation source for this sizing rule.
    pub reference_source: String,
    /// Pinned upstream commit hash, tag, or documentation snapshot identifier.
    pub processor_revision: String,
    /// Merged patch or tile pixel stride, if grid-based.
    pub grid_px: Option<u32>,
    /// Dimension rounding policy (e.g. `ties_to_even`, `ceil`, `floor`, `fixed`, or `best_fit`).
    pub rounding: String,
    /// Maximum allowed aspect ratio (e.g. `200` for Qwen `smart_resize`), if bounded.
    pub max_aspect_ratio: Option<u32>,
    /// Fixed visual boundary marker tokens added per image (e.g. `2` for Qwen/Gemma 4).
    pub marker_tokens: u64,
    /// Golden dimension-to-token test cases verified in the test suite.
    pub golden_cases: Vec<VisionGoldenCase>,
}

/// Raw-text counting fidelity and artifact provenance for a [`Model`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawTextCapability {
    /// Text backend category.
    pub backend: Backend,
    /// Fidelity when the model's pinned artifact (if any) is present in the local cache.
    pub quality_with_cache: crate::Quality,
    /// Fidelity with an empty local cache (bundled engines or proxy estimates only).
    pub quality_without_cache: crate::Quality,
    /// Measurement unit for raw text counts (always [`crate::CountUnit::Tokens`]).
    pub unit: crate::CountUnit,
    /// Pinned artifact repository key, if an external tokenizer file is used.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact: Option<String>,
    /// Expected SHA-256 digest of the pinned artifact, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_sha256: Option<String>,
    /// Upstream revision of the pinned artifact, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_revision: Option<String>,
}

/// Vision sizing rule and pinned processor provenance for a [`Model`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionCapability {
    /// Image sizing rule.
    pub rule: Vision,
    /// Measurement unit. Separate encoder positions do not consume decoder context.
    pub unit: crate::CountUnit,
    /// Upstream checkpoint or documentation source.
    pub reference_source: String,
    /// Pinned upstream processor revision or documentation snapshot.
    pub processor_revision: String,
}

/// Audio sizing rule paired with its machine-readable measurement [`crate::CountUnit`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioDirectionCapability {
    /// Audio sizing method.
    pub rule: crate::AudioMethod,
    /// Machine-readable unit returned by [`crate::Counter::audio`] for this direction.
    pub unit: crate::CountUnit,
    /// Required input to the local formula in Hz. Absent for rate-independent rules.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_sample_rate: Option<u32>,
}

impl From<crate::AudioMethod> for AudioDirectionCapability {
    fn from(rule: crate::AudioMethod) -> Self {
        Self {
            rule,
            unit: rule.unit(),
            required_sample_rate: rule.required_sample_rate(),
        }
    }
}

/// Audio input and output capabilities for a [`Model`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioCapability {
    /// Input audio rule and unit, if supported.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input: Option<AudioDirectionCapability>,
    /// Output audio rule and unit, if supported.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<AudioDirectionCapability>,
}

/// Inspectable per-operation fidelity, measurement units, and provenance derived from
/// the catalog, pinned artifact manifest, vision processor registry, and bundled price sheet.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCapabilities {
    /// Raw-text counting fidelity and artifact metadata.
    pub raw_text: RawTextCapability,
    /// True when verified single-user chat template framing (`user_message`) is available.
    pub single_user_template: bool,
    /// Whether [`crate::Counter::rerank_pair`] is available with this checkpoint's tokenizer.
    #[serde(default)]
    pub rerank_pair: bool,
    /// Vision sizing metadata, if supported.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vision: Option<VisionCapability>,
    /// Dedicated provider video rule, when known. See [`crate::Counter::video`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub video: Option<VideoRule>,
    /// Audio input/output rules and measurement units, if supported.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio: Option<AudioCapability>,
    /// Native PDF page accounting rule, if supported.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pdf: Option<PdfRule>,
    /// True when bundled pricing rates exist in [`crate::PriceSheet::bundled`].
    pub bundled_pricing: bool,
    /// True when context-window or output limits are recorded for this model.
    pub has_limits: bool,
}

impl Model {
    // Only use the named checkpoint's own postprocessor. Identical tokenizer
    // bytes can back different wrappers (e.g. Qwen3 text and Qwen3-VL).
    pub(crate) fn embedding_special_tokens(&self) -> u64 {
        if self.task != "embedding"
            || !matches!(self.vision, None | Some(Vision::Gemma4))
            || self.artifact.as_deref() != Some(self.id.as_str())
        {
            return 0;
        }
        artifact(&self.id)
            .and_then(|pin| pin.embedding_special_tokens)
            .map_or(0, u64::from)
    }

    // GPT-OSS shares o200k_base ordinary ranks and boundaries. Only explicit
    // special-token matching and the chat framing caveat differ.
    pub(crate) fn uses_harmony(&self) -> bool {
        self.backend == Backend::O200kBase
            && matches!(
                self.id.as_str(),
                "openai/gpt-oss-20b" | "openai/gpt-oss-120b"
            )
    }

    /// Capabilities of this canonical catalog entry. Use [`model_info`] to account
    /// for an unrecognized dated snapshot falling back to this model.
    #[must_use]
    pub fn capabilities(&self) -> ModelCapabilities {
        self.capabilities_for_resolution(false)
    }

    pub(crate) fn capabilities_for_resolution(&self, snapshot_fallback: bool) -> ModelCapabilities {
        let (quality_with_cache, quality_without_cache) = match self.backend {
            _ if snapshot_fallback => (crate::Quality::Estimate, crate::Quality::Estimate),
            Backend::Cl100kBase | Backend::O200kBase => {
                (crate::Quality::Exact, crate::Quality::Exact)
            }
            Backend::Artifact => (crate::Quality::Exact, crate::Quality::Estimate),
            Backend::Reference
            | Backend::Inferred
            | Backend::MeasuredO200k
            | Backend::Claude
            | Backend::Proxy => (crate::Quality::Estimate, crate::Quality::Estimate),
        };
        let pin = self.artifact.as_deref().and_then(artifact);
        let raw_text = RawTextCapability {
            backend: self.backend,
            quality_with_cache,
            quality_without_cache,
            unit: crate::CountUnit::Tokens,
            artifact: self.artifact.clone(),
            artifact_sha256: pin.map(|p| p.sha256.clone()),
            artifact_revision: pin.map(|p| p.revision.clone()),
        };
        let vision = self.vision.map(|rule| {
            let spec = vision_spec(rule);
            VisionCapability {
                rule,
                unit: rule.unit(),
                reference_source: spec.reference_source.clone(),
                processor_revision: spec.processor_revision.clone(),
            }
        });
        let audio = self.audio.map(|rules| AudioCapability {
            input: rules.input.map(Into::into),
            output: rules.output.map(Into::into),
        });
        ModelCapabilities {
            raw_text,
            single_user_template: self.single_user,
            rerank_pair: !snapshot_fallback && self.supports_rerank_pair(),
            vision,
            video: self.video,
            audio,
            pdf: self.pdf,
            bundled_pricing: crate::PriceSheet::bundled().models.contains_key(&self.id),
            has_limits: self.limits.is_some(),
        }
    }
}

static VISION_SPECS: LazyLock<BTreeMap<Vision, VisionSpec>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../data/vision_processors.json"))
        .expect("validated vision processor registry")
});

/// Look up pinned processor metadata and golden test cases for a [`Vision`] rule.
#[must_use]
pub fn vision_spec(rule: Vision) -> &'static VisionSpec {
    VISION_SPECS
        .get(&rule)
        .expect("every Vision variant is documented in data/vision_processors.json")
}

/// Return all pinned multimodal vision processor specs keyed by [`Vision`] rule.
#[must_use]
pub fn vision_specs() -> &'static BTreeMap<Vision, VisionSpec> {
    &VISION_SPECS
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
/// This returns the canonical entry. Use [`model_info`] for the requested ID's capabilities.
#[must_use]
pub fn model(id: &str) -> Option<&'static Model> {
    resolve_model(id).map(|(m, _)| m)
}

/// Look up the canonical model and the requested ID's capabilities without loading
/// a tokenizer. If an unrecognized dated snapshot falls back to its base model,
/// raw-text counts are estimates even when the base tokenizer is cached.
///
/// ```
/// let (model, caps) = tocolo::model_info("gpt-4o-2099-01-01").unwrap();
/// assert_eq!(model.id, "gpt-4o");
/// assert_eq!(caps.raw_text.quality_with_cache, tocolo::Quality::Estimate);
/// ```
#[must_use]
pub fn model_info(id: &str) -> Option<(&'static Model, ModelCapabilities)> {
    let (model, snapshot_fallback) = resolve_model(id)?;
    Some((model, model.capabilities_for_resolution(snapshot_fallback)))
}

/// Resolve a model ID and report whether resolution required a dated-snapshot fallback.
pub(crate) fn resolve_model(id: &str) -> Option<(&'static Model, bool)> {
    if let Some(m) = exact_model(id) {
        return Some((m, false));
    }
    if let Some(m) = resolve_without_snapshot_fallback(id) {
        return Some((m, false));
    }
    if let Some(base) = strip_dated_suffix(id) {
        if let Some(m) = exact_model(base) {
            return Some((m, true));
        }
        if let Some(m) = resolve_without_snapshot_fallback(base) {
            return Some((m, true));
        }
    }
    None
}

struct CatalogIndex {
    lower_id: rustc_hash::FxHashMap<String, Vec<usize>>,
    lower_tail: rustc_hash::FxHashMap<String, Vec<usize>>,
}

static CATALOG_INDEX: LazyLock<CatalogIndex> = LazyLock::new(|| {
    let mut lower_id: rustc_hash::FxHashMap<String, Vec<usize>> = rustc_hash::FxHashMap::default();
    let mut lower_tail: rustc_hash::FxHashMap<String, Vec<usize>> =
        rustc_hash::FxHashMap::default();
    lower_id.reserve(MODELS.len());
    for (idx, m) in MODELS.iter().enumerate() {
        lower_id
            .entry(m.id.to_ascii_lowercase())
            .or_default()
            .push(idx);
        if let Some((_, tail)) = m.id.split_once('/') {
            lower_tail
                .entry(tail.to_ascii_lowercase())
                .or_default()
                .push(idx);
        }
    }
    CatalogIndex {
        lower_id,
        lower_tail,
    }
});

#[inline]
fn with_ascii_lower<R>(s: &str, f: impl FnOnce(&str) -> R) -> R {
    if s.len() <= 128 {
        let mut buf = [0u8; 128];
        buf[..s.len()].copy_from_slice(s.as_bytes());
        buf[..s.len()].make_ascii_lowercase();
        // SAFETY: `make_ascii_lowercase` only modifies ASCII bytes `A..=Z` -> `a..=z`,
        // preserving UTF-8 validity of `s`.
        let lower = unsafe { std::str::from_utf8_unchecked(&buf[..s.len()]) };
        f(lower)
    } else {
        let owned = s.to_ascii_lowercase();
        f(&owned)
    }
}

#[inline]
fn candidates_by_lower_id(id: &str) -> &'static [usize] {
    with_ascii_lower(id, |lower| {
        CATALOG_INDEX
            .lower_id
            .get(lower)
            .map_or(&[][..], Vec::as_slice)
    })
}

#[inline]
fn candidates_by_lower_tail(tail: &str) -> &'static [usize] {
    with_ascii_lower(tail, |lower| {
        CATALOG_INDEX
            .lower_tail
            .get(lower)
            .map_or(&[][..], Vec::as_slice)
    })
}

// Only explicit OpenRouter routes use this table. A bare native name can
// point to another release (e.g. DeepSeek V4 Flash). Free and batch variants
// need separate price and routing checks and are deliberately excluded.
static OPENROUTER_NAMES: LazyLock<BTreeMap<&str, &str>> = LazyLock::new(|| {
    let groups: BTreeMap<&str, BTreeMap<&str, &str>> =
        serde_json::from_str(include_str!("../data/openrouter_aliases.json"))
            .expect("invalid OpenRouter aliases");
    groups.into_values().flatten().collect()
});

fn resolve_without_snapshot_fallback(id: &str) -> Option<&'static Model> {
    if let Some(m) = find_case_insensitive(id) {
        return Some(m);
    }
    // Strip well-known gateway/region routing prefixes (e.g. `openrouter/`, `vertex/`, `bedrock/`, `us.`).
    let (gateway, stripped) = strip_routing_prefix(id);
    if stripped != id {
        let cands = candidates_by_lower_id(stripped);
        // When a gateway prefix was explicitly given, prefer an entry owned by that gateway
        // before falling back to a gateway-compatible canonical entry (preventing cross-gateway
        // misrouting like `openrouter/` -> `cloudflare` or `vertex/gpt-4o`).
        if let Some(gw) = gateway
            && let Some(&idx) = cands.iter().find(|&&i| MODELS[i].provider == gw)
        {
            return Some(&MODELS[idx]);
        }
        if gateway == Some("openrouter")
            && let Some(target) =
                with_ascii_lower(stripped, |key| OPENROUTER_NAMES.get(key).copied())
        {
            return exact_model(target);
        }
        if let Some(m) = exact_model(stripped).filter(|m| gateway_allows(gateway, m)) {
            return Some(m);
        }
        if let Some(&idx) = cands.iter().find(|&&i| gateway_allows(gateway, &MODELS[i])) {
            return Some(&MODELS[idx]);
        }
    }
    // Check `<provider>/<suffix>` while verifying provider compatibility (so `anthropic/gpt-4o` fails).
    if let Some((prefix, suffix)) = stripped.split_once('/') {
        if let Some(&idx) = candidates_by_lower_id(suffix).iter().find(|&&i| {
            let m = &MODELS[i];
            provider_matches(prefix, &m.provider) && gateway_allows(gateway, m)
        }) {
            return Some(&MODELS[idx]);
        }
        if let Some(&idx) = candidates_by_lower_tail(suffix).iter().find(|&&i| {
            let m = &MODELS[i];
            let head = m.id.split_once('/').map_or("", |(h, _)| h);
            (provider_matches(prefix, &m.provider) || provider_matches(prefix, head))
                && gateway_allows(gateway, m)
        }) {
            return Some(&MODELS[idx]);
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
    let norm = |s: &str| -> &'static str {
        if s.len() > 32 {
            return "";
        }
        let mut buf = [0u8; 32];
        buf[..s.len()].copy_from_slice(s.as_bytes());
        buf[..s.len()].make_ascii_lowercase();
        let lower = unsafe { std::str::from_utf8_unchecked(&buf[..s.len()]) };
        match lower {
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
        }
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
    let max_day = match m {
        // The accepted years exclude century exceptions.
        2 if y.is_multiple_of(4) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        _ => return false,
    };
    (2020..=2099).contains(&y) && (1..=max_day).contains(&d)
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
    candidates_by_lower_id(id).first().map(|&i| &MODELS[i])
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
    fn snapshot_fallback_requires_a_real_calendar_date() {
        for name in ["x-2024-02-29", "x-20280229", "x-2026-04-30", "x-20260131"] {
            assert_eq!(strip_dated_suffix(name), Some("x"), "{name}");
        }
        for name in [
            "x-2026-02-29",
            "x-20260230",
            "x-2024-02-30",
            "x-20260431",
            "x-2026-11-31",
            "x-20260001",
            "x-20260100",
            "x-2100-02-29",
        ] {
            assert_eq!(strip_dated_suffix(name), None, "{name}");
        }
    }

    #[test]
    fn cache_keys_are_lowercase_digests_with_one_length_each() {
        let mut sizes = BTreeMap::new();
        for (repo, pin) in artifacts() {
            assert_eq!(pin.sha256.len(), 64, "{repo}");
            assert!(
                pin.sha256
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
                "{repo}"
            );
            assert!(pin.bytes > 0, "{repo}");
            if let Some(size) = sizes.insert(&pin.sha256, pin.bytes) {
                assert_eq!(size, pin.bytes, "{repo}");
            }
        }
    }

    #[test]
    fn unknown_artifact_format_cannot_fall_back_to_plain_json() {
        let bytes = br#"{
            "normalizer":{"type":"BertNormalizer"},
            "pre_tokenizer":{"type":"BertPreTokenizer"},
            "model":{"type":"WordPiece","vocab":{"[UNK]":0,"a":1}}
        }"#;
        let mut pin = crate::synthetic_ranked_artifact(
            "canary_typo",
            None,
            &crate::sha256_hex(bytes),
            bytes.len(),
        );
        assert!(matches!(
            crate::decode_tokenizer("fixture", &pin, bytes),
            Err(crate::Error::Artifact(msg)) if msg.contains("canary_typo")
        ));
        pin.format = None;
        assert!(crate::decode_tokenizer("fixture", &pin, bytes).is_ok());
    }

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

    #[test]
    fn reviewed_gateway_names_resolve_only_when_qualified() {
        for (name, target) in OPENROUTER_NAMES.iter() {
            assert!(!name.contains(['~', ':']));
            assert_eq!(*name, name.to_ascii_lowercase());
            let qualified = format!("openrouter/{name}");
            let (resolved, fallback) = resolve_model(&qualified).unwrap();
            assert_eq!(resolved.id, *target, "{qualified}");
            assert!(!fallback);
            for variant in ["free", "batch", "unknown"] {
                assert!(model(&format!("{qualified}:{variant}")).is_none());
            }
        }
        assert!(model("openrouter/anthropic/nova-pro-v1").is_none());
        assert!(model("openrouter/amazon.nova-pro-v1:0").is_none());
        assert!(model("openrouter/~anthropic/claude-opus-latest").is_none());
        assert!(model("vertex/mongodb/voyage-4").is_none());
    }

    #[test]
    fn archived_gateway_routes_keep_their_original_deepseek_checkpoint() {
        for name in [
            "DeepSeek-V4-Flash",
            "DeepSeek-V4-Pro",
            "DeepSeek-V4-Flash-Vision-Exp",
        ] {
            let bare = name.to_ascii_lowercase();
            let checkpoint = format!("deepseek-ai/{name}");
            for route in [
                format!("openrouter/deepseek/{bare}"),
                format!("OpenRouter/DeepSeek/{name}"),
            ] {
                let (resolved, fallback) = resolve_model(&route).unwrap();
                assert_eq!(resolved.id, checkpoint);
                assert!(!fallback);
            }
            assert_eq!(model(&bare).unwrap().id, bare);
            assert_eq!(model(&format!("deepseek/{bare}")).unwrap().id, bare);
            assert!(model(&format!("openrouter/anthropic/{bare}")).is_none());
        }
    }
}
