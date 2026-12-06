//! Explicit, offline prices for disjoint usage categories.
//! Rates are integer microdollars per million tokens. Amounts are returned
//! in trillionths of a dollar so sub-microdollar line items retain precision.
use crate::Error;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rates {
    pub input: Option<u64>,
    pub output: Option<u64>,
    pub cache_read: Option<u64>,
    pub cache_write: Option<u64>,
    pub input_audio: Option<u64>,
    pub output_audio: Option<u64>,
    pub reasoning: Option<u64>,
}
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Usage {
    pub input: u64,
    pub output: u64,
    pub cache_read: u64,
    pub cache_write: u64,
    pub input_audio: u64,
    pub output_audio: u64,
    pub reasoning: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PriceSheet {
    pub source: String,
    pub models: BTreeMap<String, Rates>,
}
#[derive(Debug, Serialize)]
pub struct CostEstimate {
    pub source: String,
    /// Decimal strings preserve precision across native and JavaScript consumers.
    pub trillionths_usd: BTreeMap<&'static str, String>,
    pub total_trillionths_usd: String,
    pub total_usd: String,
}
impl PriceSheet {
    pub fn bundled() -> &'static Self {
        static PRICES: std::sync::LazyLock<PriceSheet> = std::sync::LazyLock::new(|| {
            serde_json::from_str(include_str!("../data/pricing.json"))
                .expect("reviewed price snapshot")
        });
        &PRICES
    }
    pub fn estimate(&self, id: &str, usage: &Usage) -> Result<CostEstimate, Error> {
        let r = self
            .models
            .get(id)
            .or_else(|| crate::model(id).and_then(|m| self.models.get(&m.id)))
            .ok_or_else(|| Error::Unsupported(format!("no flat pricing for {id}")))?;
        let mut items = BTreeMap::new();
        let mut total = 0u128;
        for (key, n, price) in [
            ("input", usage.input, r.input),
            ("output", usage.output, r.output),
            ("cache_read", usage.cache_read, r.cache_read),
            ("cache_write", usage.cache_write, r.cache_write),
            ("input_audio", usage.input_audio, r.input_audio),
            ("output_audio", usage.output_audio, r.output_audio),
            ("reasoning", usage.reasoning, r.reasoning),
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
            trillionths_usd: items,
            total_trillionths_usd: total.to_string(),
            total_usd: format!("{}.{:012}", total / SCALE, total % SCALE),
        })
    }
}
