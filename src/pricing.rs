//! Explicit, offline, user-overridable pricing for disjoint usage categories.
//! Rates are integer microdollars per million tokens. Amounts are returned
//! in trillionths of a dollar so sub-microdollar line items retain exact precision.
use crate::{Counter, Error};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
#[cfg(feature = "fs")]
use std::path::Path;

/// Long-context rate override applied when total input tokens exceed `threshold`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextTier {
    /// Input token threshold above which this tier applies (`total_input_tokens > threshold`).
    pub threshold: u64,
    /// Input token rate (microdollars per million tokens).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<u64>,
    /// Output token rate (microdollars per million tokens).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<u64>,
    /// Cache-read token rate (microdollars per million tokens).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read: Option<u64>,
    /// Cache-write token rate (microdollars per million tokens).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write: Option<u64>,
    /// Reasoning token rate (microdollars per million tokens).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<u64>,
}

/// Per-model token rates in integer microdollars per million tokens.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rates {
    /// Standard input token rate.
    pub input: Option<u64>,
    /// Standard output token rate.
    pub output: Option<u64>,
    /// Prompt cache read token rate.
    pub cache_read: Option<u64>,
    /// Prompt cache write token rate.
    pub cache_write: Option<u64>,
    /// Audio input token rate.
    pub input_audio: Option<u64>,
    /// Audio output token rate.
    pub output_audio: Option<u64>,
    /// Reasoning token rate (when billed separately from output).
    pub reasoning: Option<u64>,
    /// Optional explicit batch-API input rate (microdollars per million tokens).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_input: Option<u64>,
    /// Optional explicit batch-API output rate (microdollars per million tokens).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_output: Option<u64>,
    /// Optional batch discount in basis points (e.g. 5000 = 50% off standard rates)
    /// when `usage.batch == true` and explicit `batch_*` rates are not set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_discount_bps: Option<u64>,
    /// Optional long-context token threshold (e.g. 200_000) above which `long_*` rates apply.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_context_threshold: Option<u64>,
    /// Long-context input rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_input: Option<u64>,
    /// Long-context output rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_output: Option<u64>,
    /// Long-context cache-read rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_cache_read: Option<u64>,
    /// Long-context cache-write rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_cache_write: Option<u64>,
    /// Long-context reasoning rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_reasoning: Option<u64>,
    /// Optional multi-step context tiers (e.g., 32k / 128k / 256k). When non-empty,
    /// the highest tier whose `threshold < total_input_tokens` overrides base rates.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tiers: Vec<ContextTier>,
}

/// Disjoint token counts billed by [`PriceSheet::estimate`] and [`Counter::estimate_cost`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Usage {
    /// Uncached text input tokens.
    pub input: u64,
    /// Output completion tokens.
    pub output: u64,
    /// Cached prompt tokens read from cache.
    pub cache_read: u64,
    /// Prompt tokens written to cache.
    pub cache_write: u64,
    /// Audio input tokens.
    pub input_audio: u64,
    /// Audio output tokens.
    pub output_audio: u64,
    /// Reasoning tokens (when billed separately).
    pub reasoning: u64,
    /// Set true to apply batch-API rates or `batch_discount_bps`.
    pub batch: bool,
}

impl Usage {
    /// Total input-side tokens used to evaluate long-context threshold tiers.
    pub fn total_input_tokens(&self) -> u64 {
        self.input
            .saturating_add(self.cache_read)
            .saturating_add(self.cache_write)
            .saturating_add(self.input_audio)
    }
}

/// Collection of per-model [`Rates`] with an explicit provenance label.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PriceSheet {
    /// Human-readable source identifier (e.g. `"contract"` or snapshot hash).
    pub source: String,
    /// Map of model IDs to [`Rates`].
    pub models: BTreeMap<String, Rates>,
}

/// Exact integer-precision USD cost breakdown produced by [`PriceSheet::estimate`].
#[derive(Clone, Debug, Serialize)]
pub struct CostEstimate {
    /// Provenance label copied from the [`PriceSheet`].
    pub source: String,
    /// Active pricing tier (`"standard"`, `"long_context"`, `"batch"`, or `"batch_long_context"`).
    pub tier: &'static str,
    /// Per-category cost in exact trillionths of a dollar (decimal strings preserve precision across JS/native).
    pub trillionths_usd: BTreeMap<&'static str, String>,
    /// Total cost in exact integer trillionths of a dollar.
    pub total_trillionths_usd: String,
    /// Total cost formatted as a 12-decimal USD string.
    pub total_usd: String,
}

impl PriceSheet {
    /// Return the bundled offline pricing snapshot (`data/pricing.json`).
    #[must_use]
    pub fn bundled() -> &'static Self {
        static PRICES: std::sync::LazyLock<PriceSheet> = std::sync::LazyLock::new(|| {
            serde_json::from_str(include_str!("../data/pricing.json"))
                .expect("reviewed price snapshot")
        });
        &PRICES
    }

    /// Create an empty price sheet with the given provenance label.
    pub fn empty(source: impl Into<String>) -> Self {
        Self {
            source: source.into(),
            models: BTreeMap::new(),
        }
    }

    /// Parse a [`PriceSheet`] from JSON.
    pub fn from_json(json: &str) -> Result<Self, Error> {
        serde_json::from_str(json).map_err(|e| Error::Invalid(e.to_string()))
    }

    /// Load a [`PriceSheet`] from a local JSON file.
    #[cfg(feature = "fs")]
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, Error> {
        let raw = std::fs::read_to_string(path)?;
        Self::from_json(&raw)
    }

    /// Insert or override [`Rates`] for `id` and return `self` for chaining.
    pub fn with_model(mut self, id: impl Into<String>, rates: Rates) -> Self {
        self.models.insert(id.into(), rates);
        self
    }

    /// Overlay another price sheet on top of this one (entries in `overlay` win).
    pub fn merge(&mut self, overlay: PriceSheet) {
        if !overlay.source.is_empty() {
            self.source = overlay.source;
        }
        for (k, v) in overlay.models {
            self.models.insert(k, v);
        }
    }

    /// Compute an exact [`CostEstimate`] for `id` and `usage`.
    pub fn estimate(&self, id: &str, usage: &Usage) -> Result<CostEstimate, Error> {
        let r = self
            .models
            .get(id)
            .or_else(|| crate::model(id).and_then(|m| self.models.get(&m.id)))
            .ok_or_else(|| Error::Unsupported(format!("no pricing for {id}")))?;

        let total_input = usage.total_input_tokens();
        let active_tier: Option<ContextTier> = if !r.tiers.is_empty() {
            r.tiers
                .iter()
                .filter(|t| total_input > t.threshold)
                .max_by_key(|t| t.threshold)
                .cloned()
        } else if r
            .long_context_threshold
            .is_some_and(|threshold| total_input > threshold)
        {
            Some(ContextTier {
                threshold: r.long_context_threshold.unwrap_or(0),
                input: r.long_input,
                output: r.long_output,
                cache_read: r.long_cache_read,
                cache_write: r.long_cache_write,
                reasoning: r.long_reasoning,
            })
        } else {
            None
        };
        let long_tier = active_tier.is_some();
        let tier = match (usage.batch, long_tier) {
            (false, false) => "standard",
            (false, true) => "long_context",
            (true, false) => "batch",
            (true, true) => "batch_long_context",
        };

        let apply_batch_discount = |rate: u64| -> Result<u64, Error> {
            let bps = r.batch_discount_bps.unwrap_or(0);
            if bps > 10_000 {
                return Err(Error::Invalid(
                    "batch_discount_bps cannot exceed 10000".into(),
                ));
            }
            Ok((u128::from(rate) * u128::from(10_000 - bps) / 10_000) as u64)
        };

        let resolve_rate = |base: Option<u64>,
                            long: Option<u64>,
                            explicit_batch: Option<u64>|
         -> Result<Option<u64>, Error> {
            let selected = if long_tier { long.or(base) } else { base };
            if !usage.batch {
                return Ok(selected);
            }
            if !long_tier && let Some(b) = explicit_batch {
                return Ok(Some(b));
            }
            match selected {
                Some(rate) if r.batch_discount_bps.is_some() => {
                    Ok(Some(apply_batch_discount(rate)?))
                }
                other => Ok(other),
            }
        };

        let effective_input = resolve_rate(
            r.input,
            active_tier.as_ref().and_then(|t| t.input),
            r.batch_input,
        )?;
        let effective_output = resolve_rate(
            r.output,
            active_tier.as_ref().and_then(|t| t.output),
            r.batch_output,
        )?;
        let effective_cache_read = resolve_rate(
            r.cache_read,
            active_tier.as_ref().and_then(|t| t.cache_read),
            None,
        )?;
        let effective_cache_write = resolve_rate(
            r.cache_write,
            active_tier.as_ref().and_then(|t| t.cache_write),
            None,
        )?;
        let effective_input_audio = resolve_rate(r.input_audio, None, None)?;
        let effective_output_audio = resolve_rate(r.output_audio, None, None)?;
        let effective_reasoning = resolve_rate(
            r.reasoning,
            active_tier.as_ref().and_then(|t| t.reasoning),
            None,
        )?;

        let mut items = BTreeMap::new();
        let mut total = 0u128;
        for (key, n, price) in [
            ("input", usage.input, effective_input),
            ("output", usage.output, effective_output),
            ("cache_read", usage.cache_read, effective_cache_read),
            ("cache_write", usage.cache_write, effective_cache_write),
            ("input_audio", usage.input_audio, effective_input_audio),
            ("output_audio", usage.output_audio, effective_output_audio),
            ("reasoning", usage.reasoning, effective_reasoning),
        ] {
            if n == 0 {
                continue;
            }
            let rate =
                price.ok_or_else(|| Error::Unsupported(format!("no {key} rate for {id}")))?;
            let amount = u128::from(n) * u128::from(rate);
            total = total
                .checked_add(amount)
                .ok_or_else(|| Error::Invalid("total cost overflow".into()))?;
            items.insert(key, amount.to_string());
        }
        const SCALE: u128 = 1_000_000_000_000;
        Ok(CostEstimate {
            source: self.source.clone(),
            tier,
            trillionths_usd: items,
            total_trillionths_usd: total.to_string(),
            total_usd: format!("{}.{:012}", total / SCALE, total % SCALE),
        })
    }
}

impl Counter {
    /// Estimate USD cost using a caller-supplied price sheet or the bundled snapshot.
    pub fn estimate_cost(
        &self,
        usage: &Usage,
        sheet: Option<&PriceSheet>,
    ) -> Result<CostEstimate, Error> {
        sheet
            .unwrap_or_else(|| PriceSheet::bundled())
            .estimate(&self.model.id, usage)
    }
}
