//! Explicit, offline, user-overridable pricing for disjoint usage categories.
//! Rates are integer microdollars per million tokens. Amounts are returned
//! in trillionths of a dollar so sub-microdollar line items retain exact precision.
use crate::{CompareOptions, Counter, Error};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::BTreeMap;
#[cfg(feature = "fs")]
use std::path::Path;

/// Long-context rate override applied when total input tokens exceed `threshold`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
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
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
    /// Billable audio input tokens. See [`Counter::billable_audio_input`].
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
    #[must_use]
    pub fn total_input_tokens(&self) -> u64 {
        self.input
            .saturating_add(self.cache_read)
            .saturating_add(self.cache_write)
            .saturating_add(self.input_audio)
    }

    #[inline]
    fn total_input_tokens_u128(&self) -> u128 {
        u128::from(self.input)
            + u128::from(self.cache_read)
            + u128::from(self.cache_write)
            + u128::from(self.input_audio)
    }
}

/// Collection of per-model [`Rates`] with an explicit provenance label.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PriceSheet {
    /// Human-readable source identifier (e.g. `"contract"` or snapshot hash).
    pub source: String,
    /// Map of model IDs to [`Rates`].
    pub models: BTreeMap<String, Rates>,
}

/// Exact integer-precision USD cost breakdown produced by [`PriceSheet::estimate`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CostEstimate {
    /// Provenance label copied from the [`PriceSheet`].
    pub source: String,
    /// Active pricing tier (`"standard"`, `"long_context"`, `"batch"`, or `"batch_long_context"`).
    pub tier: Cow<'static, str>,
    /// Per-category cost in exact trillionths of a dollar (decimal strings preserve precision across JS/native).
    pub trillionths_usd: BTreeMap<Cow<'static, str>, String>,
    /// Total cost in exact integer trillionths of a dollar.
    #[serde(deserialize_with = "read_trillionths")]
    pub total_trillionths_usd: String,
    /// Total cost formatted as a 12-decimal USD string.
    pub total_usd: String,
}

fn parse_trillionths(value: &str) -> Option<u128> {
    if value.starts_with('+') {
        None
    } else {
        value.parse().ok()
    }
}

fn read_trillionths<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    let value = String::deserialize(deserializer)?;
    parse_trillionths(&value).ok_or_else(|| {
        serde::de::Error::custom("expected an unsigned integer total in trillionths")
    })?;
    Ok(value)
}

impl CostEstimate {
    /// Integer total in trillionths of a US dollar. Library and deserialized
    /// totals are valid. For compatibility, a manually edited invalid field
    /// returns zero. Use [`Self::checked_total_trillionths`] to detect that case.
    #[must_use]
    pub fn total_trillionths(&self) -> u128 {
        self.checked_total_trillionths().unwrap_or(0)
    }

    /// Read the integer total, returning `None` for malformed or overflowing values.
    #[must_use]
    pub fn checked_total_trillionths(&self) -> Option<u128> {
        parse_trillionths(&self.total_trillionths_usd)
    }
}

/// A caller-provided number of target currency units per USD.
/// For example, 91/100 means 0.91 units per dollar. No live rate is fetched.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExchangeRate {
    /// Positive numerator of the exchange ratio.
    pub numerator: u64,
    /// Positive denominator of the exchange ratio.
    pub denominator: u64,
    /// Rate provenance, ideally including an effective date.
    pub source: String,
}

impl ExchangeRate {
    // Split before multiplying to avoid a false overflow for large amounts.
    // The product of the remainder and numerator fits in u128.
    fn convert(&self, amount: u128) -> Result<u128, Error> {
        let n = u128::from(self.numerator);
        let d = u128::from(self.denominator);
        let fraction = (amount % d) * n;
        let floor = (amount / d)
            .checked_mul(n)
            .and_then(|v| v.checked_add(fraction / d))
            .ok_or_else(|| Error::Invalid("currency conversion overflow".into()))?;
        let twice = 2 * (fraction % d);
        let up = twice > d || (twice == d && floor % 2 != 0);
        floor
            .checked_add(u128::from(up))
            .ok_or_else(|| Error::Invalid("currency rounding overflow".into()))
    }
}

/// Offline pricing, either a direct provider tariff or a conversion from USD.
/// The currency is an uppercase three-letter code. Codes are syntax-checked only.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CurrencyPricing {
    /// Tariff in millionths of the specified currency per million tokens.
    Local {
        /// Billing currency, for example KRW.
        currency: String,
        /// A custom price table. No fallback to the bundled USD rates.
        prices: PriceSheet,
    },
    /// Convert an explicit or bundled USD tariff at the supplied rate.
    ConvertUsd {
        /// Target currency.
        currency: String,
        /// Target units per USD.
        rate: ExchangeRate,
        /// Optional USD price table. Defaults to the bundled USD snapshot.
        prices: Option<PriceSheet>,
    },
}

/// A currency-labeled quote. Monetary values are decimal strings so callers
/// can round to their own settlement or display precision.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CurrencyCost {
    /// Three-letter currency of every amount.
    pub currency: String,
    /// Price table source.
    pub source: String,
    /// Applied tier.
    pub tier: Cow<'static, str>,
    /// Conversion provenance, absent for a local tariff.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exchange_rate: Option<ExchangeRate>,
    /// Per-category amount in trillionths of a currency unit.
    pub trillionths: BTreeMap<Cow<'static, str>, String>,
    /// Sum of the category amounts, in trillionths.
    #[serde(deserialize_with = "read_trillionths")]
    pub total_trillionths: String,
    /// Decimal total with 12 fractional digits.
    pub total: String,
}

impl CurrencyPricing {
    /// Price disjoint usage. Conversion rounds each category to the nearest
    /// trillionth, ties to even, before summing. No minor-unit rounding is applied.
    pub fn estimate(&self, id: &str, usage: &Usage) -> Result<CurrencyCost, Error> {
        let (currency, sheet, exchange) = match self {
            Self::Local { currency, prices } => (currency, prices, None),
            Self::ConvertUsd {
                currency,
                rate,
                prices,
            } => {
                if rate.numerator == 0 || rate.denominator == 0 || rate.source.trim().is_empty() {
                    return Err(Error::Invalid(
                        "a positive exchange ratio and rate source are required".into(),
                    ));
                }
                (
                    currency,
                    prices.as_ref().unwrap_or_else(|| PriceSheet::bundled()),
                    Some(rate),
                )
            }
        };
        if currency.len() != 3 || !currency.bytes().all(|c| c.is_ascii_uppercase()) {
            return Err(Error::Invalid(
                "currency must be three uppercase ASCII letters".into(),
            ));
        }
        let Amounts { tier, items, total } = sheet.calculate(id, usage, exchange, false)?;
        Ok(CurrencyCost {
            currency: currency.clone(),
            source: sheet.source.clone(),
            tier,
            exchange_rate: exchange.cloned(),
            trillionths: items,
            total_trillionths: total.to_string(),
            total: format_amount(total),
        })
    }
}

struct Amounts {
    tier: Cow<'static, str>,
    items: BTreeMap<Cow<'static, str>, String>,
    total: u128,
}

fn format_amount(total: u128) -> String {
    const SCALE: u128 = 1_000_000_000_000;
    format!("{}.{:012}", total / SCALE, total % SCALE)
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
    #[must_use]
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
        let raw = std::io::read_to_string(crate::file_input::input(path.as_ref())?)?;
        Self::from_json(&raw)
    }

    /// Override rates for `id` and its catalog aliases, preserving the sheet's source.
    /// Use [`Self::merge`] to apply many overrides in one pass.
    #[must_use]
    pub fn with_model(mut self, id: impl Into<String>, rates: Rates) -> Self {
        if self.models.is_empty() {
            self.models.insert(id.into(), rates);
        } else {
            self.merge(Self {
                source: String::new(),
                models: BTreeMap::from([(id.into(), rates)]),
            });
        }
        self
    }

    /// Overlay another price sheet on top of this one (entries in `overlay` win).
    pub fn merge(&mut self, overlay: PriceSheet) {
        if !overlay.source.is_empty() {
            self.source = overlay.source;
        }
        if overlay.models.is_empty() {
            return;
        }
        let mut winning_canon: rustc_hash::FxHashMap<&'static str, String> =
            rustc_hash::FxHashMap::default();
        let mut entries: Vec<(String, Rates, Option<&'static str>)> =
            Vec::with_capacity(overlay.models.len());
        for (k, v) in overlay.models {
            let canon_id = match crate::catalog::resolve_model(&k) {
                Some((canon, false)) => {
                    winning_canon.insert(canon.id.as_str(), k.clone());
                    Some(canon.id.as_str())
                }
                _ => None,
            };
            entries.push((k, v, canon_id));
        }
        if !winning_canon.is_empty() {
            self.models.retain(|existing, _| {
                !matches!(
                    crate::catalog::resolve_model(existing),
                    Some((em, false)) if winning_canon.contains_key(em.id.as_str())
                )
            });
        }
        for (k, v, canon_id) in entries {
            if canon_id.is_none_or(|cid| winning_canon.get(cid).is_some_and(|w| w == &k)) {
                self.models.insert(k, v);
            }
        }
    }

    /// Compute an exact [`CostEstimate`] for `id` and `usage`.
    pub fn estimate(&self, id: &str, usage: &Usage) -> Result<CostEstimate, Error> {
        self.estimate_usd(id, usage, false)
    }

    fn estimate_usd(
        &self,
        id: &str,
        usage: &Usage,
        allow_input_fallback: bool,
    ) -> Result<CostEstimate, Error> {
        let Amounts { tier, items, total } =
            self.calculate(id, usage, None, allow_input_fallback)?;
        Ok(CostEstimate {
            source: self.source.clone(),
            tier,
            trillionths_usd: items,
            total_trillionths_usd: total.to_string(),
            total_usd: format_amount(total),
        })
    }

    fn calculate(
        &self,
        id: &str,
        usage: &Usage,
        exchange: Option<&ExchangeRate>,
        allow_input_fallback: bool,
    ) -> Result<Amounts, Error> {
        let r = if let Some(rates) = self.models.get(id) {
            rates
        } else {
            let canonical = crate::model(id);
            canonical
                .and_then(|m| self.models.get(&m.id))
                .or_else(|| {
                    if std::ptr::eq(self, Self::bundled()) {
                        return None;
                    }
                    let canon_id = canonical?.id.as_str();
                    self.models.iter().find_map(|(k, rates)| {
                        matches!(
                            crate::catalog::resolve_model(k),
                            Some((km, false)) if km.id == canon_id
                        )
                        .then_some(rates)
                    })
                })
                .ok_or_else(|| Error::Unsupported(format!("no pricing for {id}")))?
        };

        if let Some(bps) = r.batch_discount_bps
            && bps > 10_000
        {
            return Err(Error::Invalid(
                "batch_discount_bps cannot exceed 10000".into(),
            ));
        }

        let total_input = usage.total_input_tokens_u128();
        let mut best_input: Option<(u64, usize, u64)> = None;
        let mut best_output: Option<(u64, usize, u64)> = None;
        let mut best_cache_read: Option<(u64, usize, u64)> = None;
        let mut best_cache_write: Option<(u64, usize, u64)> = None;
        let mut best_reasoning: Option<(u64, usize, u64)> = None;
        let mut max_threshold: Option<u64> = None;
        let consider_field =
            |slot: &mut Option<(u64, usize, u64)>, th: u64, ord: usize, val: Option<u64>| {
                if let Some(v) = val
                    && slot.is_none_or(|(prev_th, prev_ord, _)| (th, ord) >= (prev_th, prev_ord))
                {
                    *slot = Some((th, ord, v));
                }
            };
        for (ord, t) in r.tiers.iter().enumerate() {
            if total_input > u128::from(t.threshold) {
                max_threshold = Some(max_threshold.map_or(t.threshold, |m| m.max(t.threshold)));
                consider_field(&mut best_input, t.threshold, ord, t.input);
                consider_field(&mut best_output, t.threshold, ord, t.output);
                consider_field(&mut best_cache_read, t.threshold, ord, t.cache_read);
                consider_field(&mut best_cache_write, t.threshold, ord, t.cache_write);
                consider_field(&mut best_reasoning, t.threshold, ord, t.reasoning);
            }
        }
        if let Some(threshold) = r.long_context_threshold
            && total_input > u128::from(threshold)
        {
            let ord = r.tiers.len();
            max_threshold = Some(max_threshold.map_or(threshold, |m| m.max(threshold)));
            consider_field(&mut best_input, threshold, ord, r.long_input);
            consider_field(&mut best_output, threshold, ord, r.long_output);
            consider_field(&mut best_cache_read, threshold, ord, r.long_cache_read);
            consider_field(&mut best_cache_write, threshold, ord, r.long_cache_write);
            consider_field(&mut best_reasoning, threshold, ord, r.long_reasoning);
        }
        let active_tier: Option<ContextTier> = max_threshold.and_then(|threshold| {
            let merged = ContextTier {
                threshold,
                input: best_input.map(|x| x.2),
                output: best_output.map(|x| x.2),
                cache_read: best_cache_read.map(|x| x.2),
                cache_write: best_cache_write.map(|x| x.2),
                reasoning: best_reasoning.map(|x| x.2),
            };
            let has_any_override = merged.input.is_some()
                || merged.output.is_some()
                || merged.cache_read.is_some()
                || merged.cache_write.is_some()
                || merged.reasoning.is_some();
            has_any_override.then_some(merged)
        });
        let long_tier = active_tier.is_some();

        // Returns `(rate_per_token_trillionths, apply_bps_discount, used_batch_pricing, used_long_override)`.
        let bps_nonzero = r.batch_discount_bps.is_some_and(|bps| bps > 0);
        let resolve_rate = |base: Option<u64>,
                            long: Option<u64>,
                            explicit_batch: Option<u64>|
         -> Option<(u64, bool, bool, bool)> {
            let (selected, used_long) = if long_tier && long.is_some() {
                (long, true)
            } else {
                (base, false)
            };
            if !usage.batch {
                return selected.map(|rate| (rate, false, false, used_long));
            }
            // Standard-context explicit `batch_input`/`batch_output` rates apply only below the
            // active long-context threshold; above an active long-context tier, combine with
            // long-context rates only when `batch_discount_bps` is configured.
            if !long_tier && let Some(b) = explicit_batch {
                return Some((b, false, true, false));
            }
            match selected {
                Some(rate) if bps_nonzero => Some((rate, true, true, used_long)),
                Some(rate) => Some((rate, false, false, used_long)),
                None => None,
            }
        };

        let effective_input = resolve_rate(
            r.input,
            active_tier.as_ref().and_then(|t| t.input),
            r.batch_input,
        );
        let effective_output = resolve_rate(
            r.output,
            active_tier.as_ref().and_then(|t| t.output),
            r.batch_output,
        );
        let effective_cache_read = resolve_rate(
            r.cache_read,
            active_tier.as_ref().and_then(|t| t.cache_read),
            None,
        );
        let effective_cache_write = resolve_rate(
            r.cache_write,
            active_tier.as_ref().and_then(|t| t.cache_write),
            None,
        );
        // Standard Astra audio usage already includes the billing multiplier.
        // Its billable tokens share the ordinary input tier.
        // A tariff can be keyed by the provider's ID or a routing alias.
        // Resolve identity only for audio that could share the text rate.
        let effective_input_audio = if usage.input_audio != 0
            && r.input_audio.is_some()
            && r.input_audio == r.input
            && crate::model(id).is_some_and(|m| m.id == "gpt-6.3-astra")
        {
            effective_input
        } else {
            resolve_rate(r.input_audio, None, None)
        };
        let effective_output_audio = resolve_rate(r.output_audio, None, None);
        let effective_reasoning = resolve_rate(
            r.reasoning,
            active_tier.as_ref().and_then(|t| t.reasoning),
            None,
        );

        // A comparison or JSONL projection may lack dedicated rates. Fold
        // only the unpriced categories after selecting the tier, before rounding.
        let mut usage = *usage;
        if allow_input_fallback {
            for (units, rate) in [
                (&mut usage.cache_read, effective_cache_read),
                (&mut usage.input_audio, effective_input_audio),
            ] {
                if rate.is_none() {
                    usage.input =
                        usage
                            .input
                            .checked_add(std::mem::take(units))
                            .ok_or_else(|| {
                                Error::Invalid("combined billable input exceeds u64".into())
                            })?;
                }
            }
        }

        let mut items = BTreeMap::new();
        let mut total = 0u128;
        let mut any_batch_applied = false;
        let mut any_long_applied = false;
        let mut nonzero_lines = 0usize;
        let discount_factor = u128::from(10_000 - r.batch_discount_bps.unwrap_or(0));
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
            nonzero_lines += 1;
            let (rate, apply_bps, used_batch, used_long) =
                price.ok_or_else(|| Error::Unsupported(format!("no {key} rate for {id}")))?;
            if used_batch {
                any_batch_applied = true;
            }
            if used_long {
                any_long_applied = true;
            }
            let raw = u128::from(n)
                .checked_mul(u128::from(rate))
                .ok_or_else(|| Error::Invalid("total cost overflow".into()))?;
            let amount = if apply_bps {
                (raw / 10_000)
                    .checked_mul(discount_factor)
                    .and_then(|q| q.checked_add((raw % 10_000) * discount_factor / 10_000))
                    .ok_or_else(|| Error::Invalid("total cost overflow".into()))?
            } else {
                raw
            };
            let amount = match exchange {
                Some(rate) => rate.convert(amount)?,
                None => amount,
            };
            total = total
                .checked_add(amount)
                .ok_or_else(|| Error::Invalid("total cost overflow".into()))?;
            items.insert(Cow::Borrowed(key), amount.to_string());
        }
        let has_batch_pricing =
            bps_nonzero || (!long_tier && (r.batch_input.is_some() || r.batch_output.is_some()));
        let effective_batch =
            usage.batch && (any_batch_applied || (nonzero_lines == 0 && has_batch_pricing));
        let effective_long = long_tier && (any_long_applied || nonzero_lines == 0);
        let tier = Cow::Borrowed(match (effective_batch, effective_long) {
            (false, false) => "standard",
            (false, true) => "long_context",
            (true, false) => "batch",
            (true, true) => "batch_long_context",
        });
        Ok(Amounts { tier, items, total })
    }
}

impl Counter {
    /// Convert context tokens from the audio counter to billable input units.
    /// GPT-6.3 Astra bills twice its approximate audio context usage.
    /// Do not apply this to an already billed provider usage record.
    pub fn billable_audio_input(&self, context_tokens: u64) -> Result<u64, Error> {
        if self.model().id == "gpt-6.3-astra" {
            context_tokens
                .checked_mul(2)
                .ok_or_else(|| Error::Invalid("audio billing count overflow".into()))
        } else {
            Ok(context_tokens)
        }
    }

    /// Estimate a cost in the caller's billing or display currency.
    pub fn currency_cost(
        &self,
        usage: &Usage,
        pricing: &CurrencyPricing,
    ) -> Result<CurrencyCost, Error> {
        pricing.estimate(self.requested_id(), usage)
    }

    /// Estimate USD cost using a caller-supplied price sheet or the bundled snapshot.
    /// An explicit rate for the requested ID takes precedence over the base model.
    pub fn estimate_cost(
        &self,
        usage: &Usage,
        sheet: Option<&PriceSheet>,
    ) -> Result<CostEstimate, Error> {
        sheet
            .unwrap_or_else(|| PriceSheet::bundled())
            .estimate(self.requested_id(), usage)
    }
}

impl CompareOptions<'_> {
    /// Project the cost of a counted input with the same rules as [`crate::compare_request`].
    /// Both arguments are context counts. Audio is included in the total and
    /// converted to billable units here. Cache reads apply to non-audio input.
    /// Unpriced audio and cache reads use the ordinary input rate. For strict
    /// pricing of disjoint billable usage, use [`Counter::estimate_cost`].
    pub fn estimate_cost(
        &self,
        counter: &Counter,
        total_tokens: u64,
        audio_tokens: u64,
    ) -> Result<CostEstimate, Error> {
        let non_audio = total_tokens
            .checked_sub(audio_tokens)
            .ok_or_else(|| Error::Invalid("audio tokens exceed total input".into()))?;
        let cache_read = non_audio.min(self.cache_read_tokens);
        let usage = Usage {
            input: non_audio - cache_read,
            cache_read,
            input_audio: counter.billable_audio_input(audio_tokens)?,
            output: self.output_tokens,
            batch: self.batch_pricing,
            ..Default::default()
        };
        self.price_sheet
            .unwrap_or_else(|| PriceSheet::bundled())
            .estimate_usd(counter.requested_id(), &usage, true)
    }
}
