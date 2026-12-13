//! Synchronous WebAssembly bindings for browser and edge JS runtimes. The host owns artifact storage.
use crate::{
    AudioDirection, BatchOrder, BatchPlanner, Calibration, ChatRequest, ChunkOptions, Counter,
    CustomFormat, Detail, ModelLimits, Options, OwnedStreamCounter, PriceSheet, Request,
    ResponsesRequest, TrimOptions, Usage,
};
use base64::Engine as _;
use std::collections::BTreeMap;
use wasm_bindgen::prelude::*;

fn error(e: impl std::fmt::Display) -> JsError {
    JsError::new(&e.to_string())
}

/// Install the matching Tocolo vocabulary once in this slim WASM instance.
/// Copies are verified against the compiled byte count and SHA-256 before decoding.
#[cfg(all(feature = "wasm-slim", not(feature = "bundled-openai")))]
#[wasm_bindgen(js_name = installOpenAiTable)]
pub fn install_openai_table(
    #[wasm_bindgen(unchecked_param_type = "string")] name: &JsValue,
    bytes: &[u8],
) -> Result<(), JsError> {
    let name = string_arg(name, "name")?;
    crate::backends::bpe::install_table(&name, bytes).map_err(error)
}

/// Accept either a JS non-negative safe `number` (`0..=2^53-1`) or a JS `BigInt` (`0..=2^64-1`),
/// rejecting negative values, fractional/non-finite numbers, and overflowing BigInts.
fn parse_u64(v: JsValue, name: &str) -> Result<u64, JsError> {
    if let Some(n) = v.as_f64() {
        if !n.is_finite() || n < 0.0 || n.fract() != 0.0 || n > 9_007_199_254_740_991.0 {
            return Err(JsError::new(&format!(
                "{name} must be a non-negative safe integer or u64 BigInt"
            )));
        }
        return Ok(n as u64);
    }
    u64::try_from(v).map_err(|_| {
        JsError::new(&format!(
            "{name} must be a non-negative safe integer or u64 BigInt"
        ))
    })
}

fn parse_opt_u64(v: JsValue, name: &str, default: u64) -> Result<u64, JsError> {
    if v.is_null() || v.is_undefined() {
        return Ok(default);
    }
    parse_u64(v, name)
}

fn parse_u32(v: JsValue, name: &str) -> Result<u32, JsError> {
    let n = parse_u64(v, name)?;
    u32::try_from(n).map_err(|_| JsError::new(&format!("{name} must fit in u32 (0..=4294967295)")))
}

fn parse_opt_u32(v: JsValue, name: &str) -> Result<Option<u32>, JsError> {
    if v.is_null() || v.is_undefined() {
        return Ok(None);
    }
    parse_u32(v, name).map(Some)
}

fn parse_u128(v: JsValue, name: &str) -> Result<u128, JsError> {
    if let Some(s) = v.as_string() {
        if s.contains(char::REPLACEMENT_CHARACTER) && v != s {
            return Err(JsError::new(&format!("{name} must be well-formed UTF-16")));
        }
        return s.parse::<u128>().map_err(|_| {
            JsError::new(&format!(
                "{name} must be a non-negative decimal integer string, safe integer, or u128 BigInt"
            ))
        });
    }
    if let Some(n) = v.as_f64() {
        if !n.is_finite() || n < 0.0 || n.fract() != 0.0 || n > 9_007_199_254_740_991.0 {
            return Err(JsError::new(&format!(
                "{name} must be a non-negative decimal integer string, safe integer, or u128 BigInt"
            )));
        }
        return Ok(n as u128);
    }
    u128::try_from(v).map_err(|_| {
        JsError::new(&format!(
            "{name} must be a non-negative decimal integer string, safe integer, or u128 BigInt"
        ))
    })
}

/// Deserialize a JSON integer (`u64` or `u128`) or decimal string as `u128`.
struct WasmU128(u128);

impl<'de> serde::Deserialize<'de> for WasmU128 {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct V;
        impl serde::de::Visitor<'_> for V {
            type Value = WasmU128;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a non-negative integer or decimal string")
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(WasmU128(u128::from(v)))
            }
            fn visit_u128<E: serde::de::Error>(self, v: u128) -> Result<Self::Value, E> {
                Ok(WasmU128(v))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                v.parse::<u128>().map(WasmU128).map_err(E::custom)
            }
        }
        deserializer.deserialize_any(V)
    }
}

// Keep strict counting, approximation and resampling opt-in. Option<bool>
// converts any truthy JavaScript value, including the string "false", into true.
fn parse_opt_in(value: JsValue, name: &str) -> Result<bool, JsError> {
    if value.is_undefined() || value.is_null() {
        return Ok(false);
    }
    value
        .as_bool()
        .ok_or_else(|| JsError::new(&format!("{name} must be a boolean")))
}

// Passing a JS non-string to wasm-bindgen's &str glue can trap before Rust
// runs. Check the type first. TextEncoder maps lone surrogates to U+FFFD,
// so compare to the original JS string only when that character is present.
fn string_arg(value: &JsValue, name: &str) -> Result<String, JsError> {
    let text = value
        .as_string()
        .ok_or_else(|| JsError::new(&format!("{name} must be a string")))?;
    if text.contains(char::REPLACEMENT_CHARACTER) && *value != text {
        return Err(JsError::new(&format!("{name} must be well-formed UTF-16")));
    }
    Ok(text)
}

fn opt_string_arg(value: &JsValue, name: &str) -> Result<Option<String>, JsError> {
    if value.is_undefined() || value.is_null() {
        return Ok(None);
    }
    string_arg(value, name).map(Some)
}

fn parse_detail(detail: Option<&str>) -> Result<Detail, JsError> {
    match detail.unwrap_or("auto") {
        "auto" => Ok(Detail::Auto),
        "low" => Ok(Detail::Low),
        "medium" => Ok(Detail::Medium),
        "high" => Ok(Detail::High),
        "original" => Ok(Detail::Original),
        other => Err(JsError::new(&format!("invalid detail: {other}"))),
    }
}

fn parse_direction(direction: &str) -> Result<AudioDirection, JsError> {
    match direction {
        "input" => Ok(AudioDirection::Input),
        "output" => Ok(AudioDirection::Output),
        other => Err(JsError::new(&format!("invalid audio direction: {other}"))),
    }
}

#[wasm_bindgen(js_name = modelsJson)]
pub fn models_json() -> Result<String, JsError> {
    serde_json::to_string(crate::models()).map_err(error)
}

#[wasm_bindgen(js_name = modelInfoJson)]
pub fn model_info_json(
    #[wasm_bindgen(unchecked_param_type = "string")] id: &JsValue,
) -> Result<String, JsError> {
    let id = string_arg(id, "id")?;
    let (info, capabilities) =
        crate::model_info(&id).ok_or_else(|| JsError::new(&format!("unknown model: {id}")))?;
    let mut val = serde_json::to_value(info).map_err(error)?;
    if let Some(obj) = val.as_object_mut() {
        obj.insert(
            "capabilities".into(),
            serde_json::to_value(capabilities).map_err(error)?,
        );
    }
    serde_json::to_string(&val).map_err(error)
}

#[wasm_bindgen(js_name = artifactsJson)]
pub fn artifacts_json() -> Result<String, JsError> {
    serde_json::to_string(crate::artifacts()).map_err(error)
}

#[derive(serde::Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct WasmCompareOptions {
    #[serde(default)]
    exact_text: bool,
    #[serde(default)]
    output_tokens: u64,
    #[serde(default)]
    cache_read_tokens: u64,
    #[serde(default)]
    batch_pricing: bool,
    prices: Option<PriceSheet>,
    #[serde(default)]
    only_fitting: bool,
    #[serde(default)]
    sort_by_cost: bool,
    /// Optional base64-encoded tokenizer artifact bytes keyed by model ID or artifact repo
    /// (enables exact comparison and `wasm-slim` usage without bundled OpenAI tables).
    #[serde(default)]
    artifacts: BTreeMap<String, String>,
}

impl WasmCompareOptions {
    fn as_compare_options(&self) -> crate::CompareOptions<'_> {
        crate::CompareOptions {
            output_tokens: self.output_tokens,
            cache_read_tokens: self.cache_read_tokens,
            batch_pricing: self.batch_pricing,
            price_sheet: self.prices.as_ref(),
            only_fitting: self.only_fitting,
            sort_by_cost: self.sort_by_cost,
        }
    }
}

fn prepare_compare(
    models_json: &str,
    options_json: Option<String>,
) -> Result<(Vec<Counter>, WasmCompareOptions), JsError> {
    let model_ids: Vec<String> = serde_json::from_str(models_json).map_err(error)?;
    let opts: WasmCompareOptions = options_json
        .as_deref()
        .map(serde_json::from_str)
        .transpose()
        .map_err(error)?
        .unwrap_or_default();
    let counters = model_ids
        .iter()
        .map(|id| {
            let repo = crate::model(id).and_then(|m| m.artifact.as_deref());
            let supplied = opts
                .artifacts
                .get(id)
                .or_else(|| repo.and_then(|r| opts.artifacts.get(r)));
            if let Some(b64) = supplied {
                let raw = base64::engine::general_purpose::STANDARD
                    .decode(b64.trim())
                    .map_err(|e| {
                        crate::Error::Invalid(format!("invalid artifact base64 for {id}: {e}"))
                    })?;
                return Counter::from_artifact_bytes(id, &raw, opts.exact_text);
            }
            Counter::new(
                id,
                Options {
                    cache: None,
                    exact_text: opts.exact_text,
                },
            )
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(error)?;
    Ok((counters, opts))
}

#[wasm_bindgen(js_name = compareTextJson)]
pub fn compare_text_json(
    #[wasm_bindgen(unchecked_param_type = "string")] models_json: &JsValue,
    #[wasm_bindgen(unchecked_param_type = "string")] text: &JsValue,
    #[wasm_bindgen(unchecked_optional_param_type = "string | null")] options_json: JsValue,
) -> Result<String, JsError> {
    let models_json = string_arg(models_json, "models_json")?;
    let text = string_arg(text, "text")?;
    let options_json = opt_string_arg(&options_json, "options_json")?;
    let (counters, opts) = prepare_compare(&models_json, options_json)?;
    let cmp = crate::compare_text(&counters, &text, opts.as_compare_options()).map_err(error)?;
    serde_json::to_string(&cmp).map_err(error)
}

#[wasm_bindgen(js_name = compareRequestJson)]
pub fn compare_request_json(
    #[wasm_bindgen(unchecked_param_type = "string")] models_json: &JsValue,
    #[wasm_bindgen(unchecked_param_type = "string")] request_json: &JsValue,
    #[wasm_bindgen(unchecked_optional_param_type = "string | null")] options_json: JsValue,
) -> Result<String, JsError> {
    let models_json = string_arg(models_json, "models_json")?;
    let request_json = string_arg(request_json, "request_json")?;
    let options_json = opt_string_arg(&options_json, "options_json")?;
    let request: Request = serde_json::from_str(&request_json).map_err(error)?;
    let (counters, opts) = prepare_compare(&models_json, options_json)?;
    let cmp =
        crate::compare_request(&counters, &request, opts.as_compare_options()).map_err(error)?;
    serde_json::to_string(&cmp).map_err(error)
}

#[wasm_bindgen(js_name = Counter)]
pub struct WasmCounter(Counter);

#[wasm_bindgen(js_class = Counter)]
impl WasmCounter {
    #[wasm_bindgen(constructor)]
    pub fn new(
        #[wasm_bindgen(unchecked_param_type = "string")] id: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "boolean | null")] exact: JsValue,
    ) -> Result<WasmCounter, JsError> {
        let id = string_arg(id, "id")?;
        Counter::new(
            &id,
            Options {
                cache: None,
                exact_text: parse_opt_in(exact, "exact")?,
            },
        )
        .map(Self)
        .map_err(error)
    }

    #[wasm_bindgen(js_name = fromArtifact)]
    pub fn from_artifact(
        #[wasm_bindgen(unchecked_param_type = "string")] id: &JsValue,
        bytes: &[u8],
        #[wasm_bindgen(unchecked_optional_param_type = "boolean | null")] exact: JsValue,
    ) -> Result<WasmCounter, JsError> {
        let id = string_arg(id, "id")?;
        Counter::from_artifact_bytes(&id, bytes, parse_opt_in(exact, "exact")?)
            .map(Self)
            .map_err(error)
    }

    #[wasm_bindgen(js_name = fromTokenizer)]
    pub fn from_tokenizer(
        #[wasm_bindgen(unchecked_param_type = "string")] name: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "string")] format: &JsValue,
        bytes: &[u8],
        #[wasm_bindgen(unchecked_optional_param_type = "string | null")] pattern: JsValue,
    ) -> Result<WasmCounter, JsError> {
        let name = string_arg(name, "name")?;
        let format = string_arg(format, "format")?;
        let pattern = opt_string_arg(&pattern, "pattern")?;
        let fmt = CustomFormat::parse(&format, pattern.as_deref()).map_err(error)?;
        Counter::from_tokenizer_bytes(&name, fmt, bytes)
            .map(Self)
            .map_err(error)
    }

    pub fn stream(&self) -> WasmStreamCounter {
        WasmStreamCounter(self.0.stream_owned())
    }

    /// Count an edited raw document, retaining at most one snapshot on this handle.
    /// Passing empty text releases it.
    #[wasm_bindgen(js_name = recountJson)]
    pub fn recount_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] text: &JsValue,
    ) -> Result<String, JsError> {
        let text = string_arg(text, "text")?;
        serde_json::to_string(&self.0.recount(&text).map_err(error)?).map_err(error)
    }

    #[wasm_bindgen(js_name = textJson)]
    pub fn text_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] text: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "string | null")] calibration_json: JsValue,
    ) -> Result<String, JsError> {
        let text = string_arg(text, "text")?;
        let calibration_json = opt_string_arg(&calibration_json, "calibration_json")?;
        let count = match calibration_json.as_deref() {
            Some(raw) => {
                let cal: Calibration = serde_json::from_str(raw).map_err(error)?;
                self.0.calibrated_text(&text, &cal).map_err(error)?
            }
            None => self.0.text(&text).map_err(error)?,
        };
        serde_json::to_string(&count).map_err(error)
    }

    #[wasm_bindgen(js_name = infoJson)]
    pub fn info_json(&self) -> Result<String, JsError> {
        serde_json::to_string(&serde_json::json!({
            "model": self.0.model().id,
            "quality": self.0.text_quality(),
            "unit": crate::CountUnit::Tokens,
            "method": self.0.text_method(),
        }))
        .map_err(error)
    }

    #[wasm_bindgen(js_name = textTokens)]
    pub fn text_tokens(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] text: &JsValue,
    ) -> Result<u64, JsError> {
        let text = string_arg(text, "text")?;
        self.0.text_tokens(&text).map_err(error)
    }

    #[wasm_bindgen(js_name = textBatchJson)]
    pub fn text_batch_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] texts_json: &JsValue,
    ) -> Result<String, JsError> {
        let texts_json = string_arg(texts_json, "texts_json")?;
        let texts: Vec<String> = serde_json::from_str(&texts_json).map_err(error)?;
        let counts = self.0.text_batch(&texts).map_err(error)?;
        serde_json::to_string(&counts).map_err(error)
    }

    /// Binary batch counting over one packed UTF-8 string + cumulative UTF-8 end byte offsets,
    /// returning a native `BigUint64Array` without JSON serialization.
    #[wasm_bindgen(js_name = textBatchPacked)]
    pub fn text_batch_packed(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] packed: &JsValue,
        ends: &[u32],
    ) -> Result<Vec<u64>, JsError> {
        let packed = string_arg(packed, "packed")?;
        if ends.is_empty() {
            if !packed.is_empty() {
                return Err(JsError::new("incomplete batch offsets"));
            }
            return Ok(Vec::new());
        }
        if ends.last().copied().map(|e| e as usize) != Some(packed.len()) {
            return Err(JsError::new("incomplete batch offsets"));
        }
        let mut slices = Vec::with_capacity(ends.len());
        let mut start = 0usize;
        for &end in ends {
            let end = end as usize;
            let s = packed
                .get(start..end)
                .ok_or_else(|| JsError::new("invalid UTF-8 batch offsets"))?;
            slices.push(s);
            start = end;
        }
        self.0.text_batch(&slices).map_err(error)
    }

    #[wasm_bindgen(js_name = textTokensWithSpecial)]
    pub fn text_tokens_with_special(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] text: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "string | null")] special: JsValue,
    ) -> Result<u64, JsError> {
        let text = string_arg(text, "text")?;
        let special = opt_string_arg(&special, "special")?;
        let mode = match special.as_deref().unwrap_or("default") {
            "default" => crate::SpecialTokens::Default,
            "ordinary_only" => crate::SpecialTokens::OrdinaryOnly,
            "allow_all" => crate::SpecialTokens::AllowAll,
            other => return Err(JsError::new(&format!("invalid special mode: {other}"))),
        };
        self.0.text_tokens_with_special(&text, mode).map_err(error)
    }

    pub fn quality(&self) -> String {
        match self.0.text_quality() {
            crate::Quality::Exact => "exact",
            crate::Quality::Estimate => "estimate",
            crate::Quality::Formula => "formula",
        }
        .into()
    }

    pub fn method(&self) -> String {
        self.0.text_method().into()
    }

    #[wasm_bindgen(js_name = textWithSpecialJson)]
    pub fn text_with_special_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] text: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "string | null")] special: JsValue,
    ) -> Result<String, JsError> {
        let text = string_arg(text, "text")?;
        let special = opt_string_arg(&special, "special")?;
        let mode = match special.as_deref().unwrap_or("default") {
            "default" => crate::SpecialTokens::Default,
            "ordinary_only" => crate::SpecialTokens::OrdinaryOnly,
            "allow_all" => crate::SpecialTokens::AllowAll,
            other => return Err(JsError::new(&format!("invalid special mode: {other}"))),
        };
        let count = self.0.text_with_special(&text, mode).map_err(error)?;
        serde_json::to_string(&count).map_err(error)
    }

    #[wasm_bindgen(js_name = estimateSampledJson)]
    pub fn estimate_sampled_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] text: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "string | null")] options_json: JsValue,
    ) -> Result<String, JsError> {
        let text = string_arg(text, "text")?;
        let options_json = opt_string_arg(&options_json, "options_json")?;
        let opts: crate::SampleOptions = options_json
            .as_deref()
            .map(serde_json::from_str)
            .transpose()
            .map_err(error)?
            .unwrap_or_default();
        let res = self.0.estimate_sampled(&text, opts).map_err(error)?;
        serde_json::to_string(&res).map_err(error)
    }

    #[wasm_bindgen(js_name = checkContextSampledJson)]
    pub fn check_context_sampled_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] text: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number | bigint | null")]
        reserved_output: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "string | null")] limits_json: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "string | null")] options_json: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "boolean | null")] provisional: JsValue,
    ) -> Result<String, JsError> {
        let text = string_arg(text, "text")?;
        let reserved_output = parse_opt_u64(reserved_output, "reserved_output", 0)?;
        let limits_json = opt_string_arg(&limits_json, "limits_json")?;
        let options_json = opt_string_arg(&options_json, "options_json")?;
        let limits: Option<ModelLimits> = limits_json
            .as_deref()
            .map(serde_json::from_str)
            .transpose()
            .map_err(error)?;
        let opts: crate::SampleOptions = options_json
            .as_deref()
            .map(serde_json::from_str)
            .transpose()
            .map_err(error)?
            .unwrap_or_default();
        let res = if parse_opt_in(provisional, "provisional")? {
            self.0
                .check_context_sampled_provisional(&text, reserved_output, limits, opts)
                .map_err(error)?
        } else {
            self.0
                .check_context_sampled(&text, reserved_output, limits, opts)
                .map_err(error)?
        };
        serde_json::to_string(&res).map_err(error)
    }

    pub fn fits(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] text: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number | bigint")] budget: JsValue,
    ) -> Result<bool, JsError> {
        let text = string_arg(text, "text")?;
        let budget = parse_u64(budget, "budget")?;
        self.0.fits(&text, budget).map_err(error)
    }

    pub fn truncate(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] text: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number | bigint")] budget: JsValue,
    ) -> Result<String, JsError> {
        let text = string_arg(text, "text")?;
        let budget = parse_u64(budget, "budget")?;
        self.0
            .truncate(&text, budget)
            .map(str::to_owned)
            .map_err(error)
    }

    /// Return the exact UTF-8 prefix byte length fitting `budget` without copying the output string.
    #[wasm_bindgen(js_name = truncateByteLen)]
    pub fn truncate_byte_len(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] text: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number | bigint")] budget: JsValue,
    ) -> Result<u32, JsError> {
        let text = string_arg(text, "text")?;
        let budget = parse_u64(budget, "budget")?;
        let n = self.0.truncate(&text, budget).map_err(error)?.len();
        u32::try_from(n).map_err(|_| JsError::new("truncated length exceeds u32"))
    }

    #[wasm_bindgen(js_name = chunksJson)]
    pub fn chunks_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] text: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number | bigint")] budget: JsValue,
    ) -> Result<String, JsError> {
        let text = string_arg(text, "text")?;
        let budget = parse_u64(budget, "budget")?;
        let chunks = self.0.chunks(&text, budget).map_err(error)?;
        serde_json::to_string(&chunks).map_err(error)
    }

    /// Return cumulative UTF-8 end byte offsets for `chunks(text, budget)` as a native `Uint32Array`.
    #[wasm_bindgen(js_name = chunksEndsU32)]
    pub fn chunks_ends_u32(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] text: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "number | bigint")] budget: JsValue,
    ) -> Result<Vec<u32>, JsError> {
        let text = string_arg(text, "text")?;
        let budget = parse_u64(budget, "budget")?;
        let chunks = self.0.chunks(&text, budget).map_err(error)?;
        let mut out = Vec::with_capacity(chunks.len());
        let mut cur = 0usize;
        for ch in chunks {
            cur += ch.len();
            out.push(u32::try_from(cur).map_err(|_| JsError::new("chunk offset exceeds u32"))?);
        }
        Ok(out)
    }

    #[wasm_bindgen(js_name = chunkWithJson)]
    pub fn chunk_with_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] text: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "string")] options_json: &JsValue,
    ) -> Result<String, JsError> {
        let text = string_arg(text, "text")?;
        let options_json = string_arg(options_json, "options_json")?;
        let opts: ChunkOptions = serde_json::from_str(&options_json).map_err(error)?;
        let chunks = self.0.chunk_with(&text, opts).map_err(error)?;
        serde_json::to_string(&chunks).map_err(error)
    }

    #[wasm_bindgen(js_name = checkContextJson)]
    pub fn check_context_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number | bigint")] input_tokens: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number | bigint | null")]
        reserved_output: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "string | null")] limits_json: JsValue,
    ) -> Result<String, JsError> {
        let input_tokens = parse_u64(input_tokens, "input_tokens")?;
        let reserved_output = parse_opt_u64(reserved_output, "reserved_output", 0)?;
        let limits_json = opt_string_arg(&limits_json, "limits_json")?;
        let limits: Option<ModelLimits> = limits_json
            .as_deref()
            .map(serde_json::from_str)
            .transpose()
            .map_err(error)?;
        let res = limits
            .or(self.0.model().limits)
            .unwrap_or_default()
            .check(input_tokens, reserved_output)
            .map_err(error)?;
        serde_json::to_string(&res).map_err(error)
    }

    #[wasm_bindgen(js_name = costJson)]
    pub fn cost_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] usage_json: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "string | null")] prices_json: JsValue,
    ) -> Result<String, JsError> {
        let usage_json = string_arg(usage_json, "usage_json")?;
        let prices_json = opt_string_arg(&prices_json, "prices_json")?;
        let usage: Usage = serde_json::from_str(&usage_json).map_err(error)?;
        let sheet: Option<PriceSheet> = prices_json
            .as_deref()
            .map(PriceSheet::from_json)
            .transpose()
            .map_err(error)?;
        let est = self
            .0
            .estimate_cost(&usage, sheet.as_ref())
            .map_err(error)?;
        serde_json::to_string(&est).map_err(error)
    }

    /// Price usage against a local tariff or an explicit USD exchange rate.
    #[wasm_bindgen(js_name = currencyCostJson)]
    pub fn currency_cost_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] usage_json: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "string")] pricing_json: &JsValue,
    ) -> Result<String, JsError> {
        let usage_json = string_arg(usage_json, "usage_json")?;
        let pricing_json = string_arg(pricing_json, "pricing_json")?;
        let usage = serde_json::from_str(&usage_json).map_err(error)?;
        let pricing = serde_json::from_str(&pricing_json).map_err(error)?;
        let value = self.0.currency_cost(&usage, &pricing).map_err(error)?;
        serde_json::to_string(&value).map_err(error)
    }

    #[wasm_bindgen(js_name = planBatchJson)]
    pub fn plan_batch_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] tokens_json: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "string")] planner_json: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "string | null")] order: JsValue,
    ) -> Result<String, JsError> {
        let tokens_json = string_arg(tokens_json, "tokens_json")?;
        let planner_json = string_arg(planner_json, "planner_json")?;
        let order = opt_string_arg(&order, "order")?;
        let tokens: Vec<u64> = serde_json::from_str(&tokens_json).map_err(error)?;
        let planner: BatchPlanner = serde_json::from_str(&planner_json).map_err(error)?;
        let order = parse_batch_order(order.as_deref().unwrap_or("input"))?;
        serde_json::to_string(&planner.plan(&tokens, order).map_err(error)?).map_err(error)
    }

    #[wasm_bindgen(js_name = planBatchWithCostsJson)]
    pub fn plan_batch_with_costs_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] tokens_json: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "string")] costs_json: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "string | number | bigint")]
        max_cost_trillionths: JsValue,
        #[wasm_bindgen(unchecked_param_type = "string")] planner_json: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "string | null")] order: JsValue,
    ) -> Result<String, JsError> {
        let tokens_json = string_arg(tokens_json, "tokens_json")?;
        let costs_json = string_arg(costs_json, "costs_json")?;
        let planner_json = string_arg(planner_json, "planner_json")?;
        let order = opt_string_arg(&order, "order")?;
        let tokens: Vec<u64> = serde_json::from_str(&tokens_json).map_err(error)?;
        let raw_costs: Vec<WasmU128> = serde_json::from_str(&costs_json).map_err(error)?;
        let costs: Vec<u128> = raw_costs.into_iter().map(|c| c.0).collect();
        let max_cost: u128 = parse_u128(max_cost_trillionths, "max_cost_trillionths")?;
        let planner: BatchPlanner = serde_json::from_str(&planner_json).map_err(error)?;
        let order = parse_batch_order(order.as_deref().unwrap_or("input"))?;
        serde_json::to_string(
            &planner
                .plan_with_costs(&tokens, &costs, max_cost, order)
                .map_err(error)?,
        )
        .map_err(error)
    }

    #[wasm_bindgen(js_name = imageJson)]
    pub fn image_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number | bigint")] width: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number | bigint")] height: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "string | null")] detail: JsValue,
    ) -> Result<String, JsError> {
        let width = parse_u32(width, "width")?;
        let height = parse_u32(height, "height")?;
        let detail = opt_string_arg(&detail, "detail")?;
        let detail = parse_detail(detail.as_deref())?;
        serde_json::to_string(&self.0.image(width, height, detail).map_err(error)?).map_err(error)
    }

    #[cfg(feature = "image")]
    #[wasm_bindgen(js_name = imageBytesJson)]
    pub fn image_bytes_json(
        &self,
        bytes: &[u8],
        #[wasm_bindgen(unchecked_optional_param_type = "string | null")] detail: JsValue,
    ) -> Result<String, JsError> {
        let detail = opt_string_arg(&detail, "detail")?;
        let detail = parse_detail(detail.as_deref())?;
        serde_json::to_string(&self.0.image_bytes(bytes, detail).map_err(error)?).map_err(error)
    }

    #[wasm_bindgen(js_name = audioJson)]
    pub fn audio_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number | bigint")] frames: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number | bigint")] sample_rate: JsValue,
        #[wasm_bindgen(unchecked_param_type = "string")] direction: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "boolean | null")] allow_resample: JsValue,
    ) -> Result<String, JsError> {
        let frames = parse_u64(frames, "frames")?;
        let sample_rate = parse_u32(sample_rate, "sample_rate")?;
        let direction = string_arg(direction, "direction")?;
        let dir = parse_direction(&direction)?;
        serde_json::to_string(
            &self
                .0
                .audio_resampled(
                    frames,
                    sample_rate,
                    dir,
                    parse_opt_in(allow_resample, "allow_resample")?,
                )
                .map_err(error)?,
        )
        .map_err(error)
    }

    #[wasm_bindgen(js_name = audioBytesJson)]
    pub fn audio_bytes_json(
        &self,
        bytes: &[u8],
        #[wasm_bindgen(unchecked_param_type = "string")] direction: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "boolean | null")] allow_resample: JsValue,
    ) -> Result<String, JsError> {
        let direction = string_arg(direction, "direction")?;
        let dir = parse_direction(&direction)?;
        serde_json::to_string(
            &self
                .0
                .audio_bytes(bytes, dir, parse_opt_in(allow_resample, "allow_resample")?)
                .map_err(error)?,
        )
        .map_err(error)
    }

    #[cfg(feature = "wav")]
    #[wasm_bindgen(js_name = wavBytesJson)]
    pub fn wav_bytes_json(
        &self,
        bytes: &[u8],
        #[wasm_bindgen(unchecked_param_type = "string")] direction: &JsValue,
    ) -> Result<String, JsError> {
        let direction = string_arg(direction, "direction")?;
        let dir = parse_direction(&direction)?;
        serde_json::to_string(&self.0.wav_bytes(bytes, dir).map_err(error)?).map_err(error)
    }

    #[cfg(feature = "pdf")]
    #[wasm_bindgen(js_name = pdfBytesJson)]
    pub fn pdf_bytes_json(&self, bytes: &[u8]) -> Result<String, JsError> {
        serde_json::to_string(&self.0.pdf_bytes(bytes).map_err(error)?).map_err(error)
    }

    #[wasm_bindgen(js_name = videoJson)]
    pub fn video_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number | bigint")] duration_ms: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number | null")] fps: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number | bigint | null")] width: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number | bigint | null")] height: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "string | null")] detail: JsValue,
    ) -> Result<String, JsError> {
        let duration_ms = parse_u64(duration_ms, "duration_ms")?;
        // Option<f64> would coerce booleans and numeric strings to a sampling rate.
        let fps = if fps.is_null() || fps.is_undefined() {
            None
        } else {
            Some(
                fps.as_f64()
                    .ok_or_else(|| JsError::new("video fps must be a number"))?,
            )
        };
        let width = parse_opt_u32(width, "width")?;
        let height = parse_opt_u32(height, "height")?;
        let detail = opt_string_arg(&detail, "detail")?;
        let detail = parse_detail(detail.as_deref())?;
        serde_json::to_string(
            &self
                .0
                .video(duration_ms, fps, width, height, detail)
                .map_err(error)?,
        )
        .map_err(error)
    }

    #[wasm_bindgen(js_name = anthropicMessagesJson)]
    pub fn anthropic_messages_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] json: &JsValue,
    ) -> Result<String, JsError> {
        let json = string_arg(json, "json")?;
        let request = serde_json::from_str(&json).map_err(error)?;
        serde_json::to_string(&self.0.anthropic_messages(&request).map_err(error)?).map_err(error)
    }

    #[wasm_bindgen(js_name = anthropicMessagesDetailedJson)]
    pub fn anthropic_messages_detailed_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] json: &JsValue,
    ) -> Result<String, JsError> {
        let json = string_arg(json, "json")?;
        let request = serde_json::from_str(&json).map_err(error)?;
        serde_json::to_string(
            &self
                .0
                .anthropic_messages_detailed(&request)
                .map_err(error)?,
        )
        .map_err(error)
    }

    #[wasm_bindgen(js_name = geminiRequestJson)]
    pub fn gemini_request_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] json: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number | bigint | null")]
        cached_tokens: JsValue,
    ) -> Result<String, JsError> {
        let json = string_arg(json, "json")?;
        let request = serde_json::from_str(&json).map_err(error)?;
        let count = if cached_tokens.is_undefined() || cached_tokens.is_null() {
            self.0.gemini_request(&request).map_err(error)?
        } else {
            let cached = parse_u64(cached_tokens, "cached_tokens")?;
            self.0
                .gemini_request_detailed_with_cached(&request, cached)
                .map_err(error)?
                .to_count()
        };
        serde_json::to_string(&count).map_err(error)
    }

    #[wasm_bindgen(js_name = geminiRequestDetailedJson)]
    pub fn gemini_request_detailed_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] json: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number | bigint | null")]
        cached_tokens: JsValue,
    ) -> Result<String, JsError> {
        let json = string_arg(json, "json")?;
        let request = serde_json::from_str(&json).map_err(error)?;
        let count = if cached_tokens.is_undefined() || cached_tokens.is_null() {
            self.0.gemini_request_detailed(&request).map_err(error)?
        } else {
            let cached = parse_u64(cached_tokens, "cached_tokens")?;
            self.0
                .gemini_request_detailed_with_cached(&request, cached)
                .map_err(error)?
        };
        serde_json::to_string(&count).map_err(error)
    }

    #[wasm_bindgen(js_name = chatJson)]
    pub fn chat_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] json: &JsValue,
    ) -> Result<String, JsError> {
        let json = string_arg(json, "json")?;
        let request: ChatRequest = serde_json::from_str(&json).map_err(error)?;
        serde_json::to_string(&self.0.chat(&request).map_err(error)?).map_err(error)
    }

    #[wasm_bindgen(js_name = chatDetailedJson)]
    pub fn chat_detailed_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] json: &JsValue,
    ) -> Result<String, JsError> {
        let json = string_arg(json, "json")?;
        let request: ChatRequest = serde_json::from_str(&json).map_err(error)?;
        serde_json::to_string(&self.0.chat_detailed(&request).map_err(error)?).map_err(error)
    }

    #[wasm_bindgen(js_name = openaiResponsesJson)]
    pub fn openai_responses_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] json: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "number | bigint | null")]
        prior_tokens: JsValue,
    ) -> Result<String, JsError> {
        let json = string_arg(json, "json")?;
        let request: ResponsesRequest = serde_json::from_str(&json).map_err(error)?;
        let count = if prior_tokens.is_undefined() || prior_tokens.is_null() {
            self.0.openai_responses(&request).map_err(error)?
        } else {
            let prior = parse_u64(prior_tokens, "prior_tokens")?;
            self.0
                .openai_responses_with_prior(&request, prior)
                .map_err(error)?
        };
        serde_json::to_string(&count).map_err(error)
    }

    #[wasm_bindgen(js_name = requestJson)]
    pub fn request_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] json: &JsValue,
    ) -> Result<String, JsError> {
        let json = string_arg(json, "json")?;
        let request: Request = serde_json::from_str(&json).map_err(error)?;
        serde_json::to_string(&self.0.count_request(&request).map_err(error)?).map_err(error)
    }

    #[wasm_bindgen(js_name = profileRequestJson)]
    pub fn profile_request_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] request_json: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "string | null")] prices_json: JsValue,
    ) -> Result<String, JsError> {
        let request_json = string_arg(request_json, "request_json")?;
        let prices_json = opt_string_arg(&prices_json, "prices_json")?;
        let request: Request = serde_json::from_str(&request_json).map_err(error)?;
        let prices = prices_json
            .as_deref()
            .map(PriceSheet::from_json)
            .transpose()
            .map_err(error)?;
        serde_json::to_string(
            &self
                .0
                .profile_request(&request, prices.as_ref())
                .map_err(error)?,
        )
        .map_err(error)
    }

    #[wasm_bindgen(js_name = tokenSpansJson)]
    pub fn token_spans_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] text: &JsValue,
    ) -> Result<String, JsError> {
        let text = string_arg(text, "text")?;
        let spans: Vec<[usize; 2]> = self
            .0
            .token_spans(&text)
            .map_err(error)?
            .into_iter()
            .map(|r| [r.start, r.end])
            .collect();
        serde_json::to_string(&spans).map_err(error)
    }

    /// Return flat `[start0, end0, start1, end1, ...]` UTF-8 byte offsets as a native `Uint32Array`.
    #[wasm_bindgen(js_name = tokenSpansU32)]
    pub fn token_spans_u32(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] text: &JsValue,
    ) -> Result<Vec<u32>, JsError> {
        let text = string_arg(text, "text")?;
        let spans = self.0.token_spans(&text).map_err(error)?;
        let mut out = Vec::with_capacity(spans.len().saturating_mul(2));
        for r in spans {
            out.push(u32::try_from(r.start).map_err(|_| JsError::new("span offset exceeds u32"))?);
            out.push(u32::try_from(r.end).map_err(|_| JsError::new("span offset exceeds u32"))?);
        }
        Ok(out)
    }

    #[wasm_bindgen(js_name = userMessageJson)]
    pub fn user_message_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] text: &JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "string | null")] calibration_json: JsValue,
    ) -> Result<String, JsError> {
        let text = string_arg(text, "text")?;
        let calibration_json = opt_string_arg(&calibration_json, "calibration_json")?;
        let count = match calibration_json.as_deref() {
            Some(raw) => {
                let cal: Calibration = serde_json::from_str(raw).map_err(error)?;
                self.0.calibrated_user_message(&text, &cal).map_err(error)?
            }
            None => self.0.user_message(&text).map_err(error)?,
        };
        serde_json::to_string(&count).map_err(error)
    }

    /// Count a query and one document with the checkpoint's default formatting.
    #[wasm_bindgen(js_name = rerankPairJson)]
    pub fn rerank_pair_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] query: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "string")] document: &JsValue,
    ) -> Result<String, JsError> {
        let query = string_arg(query, "query")?;
        let document = string_arg(document, "document")?;
        serde_json::to_string(&self.0.rerank_pair(&query, &document).map_err(error)?).map_err(error)
    }

    #[wasm_bindgen(js_name = speechRequestJson)]
    pub fn speech_request_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] text: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "string")] voice: &JsValue,
    ) -> Result<String, JsError> {
        let text = string_arg(text, "text")?;
        let voice = string_arg(voice, "voice")?;
        serde_json::to_string(&self.0.speech_request(&text, &voice).map_err(error)?).map_err(error)
    }

    #[wasm_bindgen(js_name = trimRequestJson)]
    pub fn trim_request_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] request_json: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "string")] options_json: &JsValue,
    ) -> Result<String, JsError> {
        let request_json = string_arg(request_json, "request_json")?;
        let options_json = string_arg(options_json, "options_json")?;
        let request: Request = serde_json::from_str(&request_json).map_err(error)?;
        let options: TrimOptions = serde_json::from_str(&options_json).map_err(error)?;
        serde_json::to_string(&self.0.trim_request(&request, options).map_err(error)?)
            .map_err(error)
    }

    #[wasm_bindgen(js_name = countRequestsBatchJson)]
    pub fn count_requests_batch_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] requests_json: &JsValue,
    ) -> Result<String, JsError> {
        let requests_json = string_arg(requests_json, "requests_json")?;
        let requests: Vec<Request> = serde_json::from_str(&requests_json).map_err(error)?;
        serde_json::to_string(&self.0.count_requests_batch(&requests).map_err(error)?)
            .map_err(error)
    }

    #[wasm_bindgen(js_name = trimRequestsBatchJson)]
    pub fn trim_requests_batch_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] requests_json: &JsValue,
        #[wasm_bindgen(unchecked_param_type = "string")] options_json: &JsValue,
    ) -> Result<String, JsError> {
        let requests_json = string_arg(requests_json, "requests_json")?;
        let options_json = string_arg(options_json, "options_json")?;
        let requests: Vec<Request> = serde_json::from_str(&requests_json).map_err(error)?;
        let options: TrimOptions = serde_json::from_str(&options_json).map_err(error)?;
        serde_json::to_string(
            &self
                .0
                .trim_requests_batch(&requests, options)
                .map_err(error)?,
        )
        .map_err(error)
    }
}

fn parse_batch_order(order: &str) -> Result<BatchOrder, JsError> {
    match order {
        "input" => Ok(BatchOrder::Input),
        "first_fit_decreasing" => Ok(BatchOrder::FirstFitDecreasing),
        other => Err(JsError::new(&format!("invalid batch order: {other}"))),
    }
}

#[wasm_bindgen(js_name = StreamCounter)]
pub struct WasmStreamCounter(OwnedStreamCounter);

#[wasm_bindgen(js_class = StreamCounter)]
impl WasmStreamCounter {
    pub fn push(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "string")] delta: &JsValue,
    ) -> Result<u64, JsError> {
        let delta = string_arg(delta, "delta")?;
        self.0.push(&delta).map_err(error)
    }

    pub fn feed(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "string")] delta: &JsValue,
    ) -> Result<(), JsError> {
        let delta = string_arg(delta, "delta")?;
        self.0.feed(&delta).map_err(error)
    }

    #[wasm_bindgen(js_name = pushBytes)]
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Result<u64, JsError> {
        self.0.push_bytes(bytes).map_err(error)
    }

    #[wasm_bindgen(js_name = feedBytes)]
    pub fn feed_bytes(&mut self, bytes: &[u8]) -> Result<(), JsError> {
        self.0.feed_bytes(bytes).map_err(error)
    }

    pub fn reset(&mut self) {
        self.0.reset();
    }

    pub fn tokens(&self) -> Result<u64, JsError> {
        self.0.tokens().map_err(error)
    }

    #[wasm_bindgen(js_name = totalBytes)]
    pub fn total_bytes(&self) -> u64 {
        self.0.total_bytes()
    }

    #[wasm_bindgen(js_name = chunkCount)]
    pub fn chunk_count(&self) -> u64 {
        self.0.chunk_count()
    }

    #[wasm_bindgen(js_name = statsJson)]
    pub fn stats_json(&self) -> Result<String, JsError> {
        let count = self.0.snapshot().map_err(error)?;
        serde_json::to_string(&serde_json::json!({
            "tokens": count.tokens,
            "quality": count.quality,
            "unit": count.unit,
            "method": count.method,
            "total_bytes": self.0.total_bytes(),
            "chunk_count": self.0.chunk_count(),
        }))
        .map_err(error)
    }

    #[wasm_bindgen(js_name = costJson)]
    pub fn cost_json(
        &self,
        #[wasm_bindgen(unchecked_optional_param_type = "string | null")] prices_json: JsValue,
    ) -> Result<String, JsError> {
        let prices_json = opt_string_arg(&prices_json, "prices_json")?;
        let sheet: Option<PriceSheet> = prices_json
            .as_deref()
            .map(PriceSheet::from_json)
            .transpose()
            .map_err(error)?;
        serde_json::to_string(&self.0.estimate_output_cost(sheet.as_ref()).map_err(error)?)
            .map_err(error)
    }

    #[wasm_bindgen(js_name = costWithInputJson)]
    pub fn cost_with_input_json(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number | bigint")] input_tokens: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "string | null")] prices_json: JsValue,
    ) -> Result<String, JsError> {
        let input_tokens = parse_u64(input_tokens, "input_tokens")?;
        let prices_json = opt_string_arg(&prices_json, "prices_json")?;
        let sheet: Option<PriceSheet> = prices_json
            .as_deref()
            .map(PriceSheet::from_json)
            .transpose()
            .map_err(error)?;
        serde_json::to_string(
            &self
                .0
                .estimate_cost_with_input(input_tokens, sheet.as_ref())
                .map_err(error)?,
        )
        .map_err(error)
    }

    #[wasm_bindgen(js_name = finishJson)]
    pub fn finish_json(&mut self) -> Result<String, JsError> {
        serde_json::to_string(&self.0.finish_in_place().map_err(error)?).map_err(error)
    }
}
