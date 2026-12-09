//! Per-section token and cost profiling for structured [`Request`] payloads.
use crate::request::{CountBreakdown, Request, Role, count_part, openai};
use crate::{ContextCheck, CostEstimate, Counter, Error, PriceSheet, Quality, Usage};
use serde::Serialize;

const USD_SCALE: u128 = 1_000_000_000_000;

/// Token and cost attribution for one logical section of a structured request
/// (system prompt, individual message, tool definition, response schema, or framing).
#[derive(Clone, Debug, Serialize)]
pub struct SectionProfile {
    /// Human-readable identifier (e.g., `"system"`, `"message[0]:user"`, `"tool:search"`,
    /// `"response_format"`, `"framing"`).
    pub label: String,
    /// Category: `"system"`, `"message"`, `"tool"`, `"response_format"`, or `"framing"`.
    pub kind: &'static str,
    /// Optional 0-based index within `messages` or `tools`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index: Option<usize>,
    /// Message role when `kind == "message"`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<Role>,
    /// Tokens attributed to this section.
    pub tokens: u64,
    /// Percentage of the request's total tokens (`0.0..=100.0`, rounded to 2 decimals).
    pub share_pct: f64,
    /// Per-modality token breakdown within this section.
    pub breakdown: CountBreakdown,
    /// Optional pro-rata input cost (USD string with 12 decimal places) when pricing is known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_usd: Option<String>,
}

/// Detailed request token and cost profile with per-section attribution and top contributors.
#[derive(Clone, Debug, Serialize)]
pub struct RequestProfile {
    /// Canonical model ID.
    pub model: String,
    /// Total tokens across the entire request.
    pub total: u64,
    /// Counting fidelity [`Quality`] tier.
    pub quality: Quality,
    /// Adapter and tokenizer method label.
    pub method: String,
    /// Overall per-category token breakdown.
    pub breakdown: CountBreakdown,
    /// Pre-flight context-window check for `total` input tokens.
    pub context: ContextCheck,
    /// Estimated input cost when pricing is available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_cost: Option<CostEstimate>,
    /// Ordered sections (`system`, `message[i]`, `tool:<name>`, `response_format`, `framing`).
    pub sections: Vec<SectionProfile>,
    /// Sections sorted descending by `tokens` (ties broken by original order).
    pub top_contributors: Vec<SectionProfile>,
    /// Non-fatal diagnostic warnings.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

fn format_trillionths(trillionths: u128) -> String {
    format!(
        "{}.{:012}",
        trillionths / USD_SCALE,
        trillionths % USD_SCALE
    )
}

fn share_pct(tokens: u64, total: u64) -> f64 {
    if total == 0 {
        return 0.0;
    }
    ((tokens as f64 / total as f64) * 10_000.0).round() / 100.0
}

impl Counter {
    /// Profile a canonical structured [`Request`], returning the exact [`crate::RequestCount`]
    /// totals alongside per-section token and optional input-cost attribution (`system`,
    /// each message, each tool definition, `response_format`, and residual `framing`) plus
    /// `top_contributors` sorted descending by token share.
    pub fn profile_request(
        &self,
        request: &Request,
        prices: Option<&PriceSheet>,
    ) -> Result<RequestProfile, Error> {
        let count = self.count_request(request)?;
        let context = self.check_context(count.total, 0)?;
        let estimated_cost = if count.breakdown.audio > 0 {
            self.estimate_cost(
                &Usage {
                    input: count.total.saturating_sub(count.breakdown.audio),
                    input_audio: count.breakdown.audio,
                    ..Default::default()
                },
                prices,
            )
            .or_else(|_| {
                self.estimate_cost(
                    &Usage {
                        input: count.total,
                        ..Default::default()
                    },
                    prices,
                )
            })
            .ok()
        } else {
            self.estimate_cost(
                &Usage {
                    input: count.total,
                    ..Default::default()
                },
                prices,
            )
            .ok()
        };
        let total_trillionths = estimated_cost
            .as_ref()
            .and_then(|c| c.total_trillionths_usd.parse::<u128>().ok());
        let audio_total_trillionths = estimated_cost
            .as_ref()
            .and_then(|c| c.trillionths_usd.get("input_audio"))
            .and_then(|s| s.parse::<u128>().ok());
        let non_audio_total_tokens = count.total.saturating_sub(count.breakdown.audio);
        let non_audio_total_trillionths = match (total_trillionths, audio_total_trillionths) {
            (Some(tot), Some(aud)) => Some(tot.saturating_sub(aud)),
            (Some(tot), None) => Some(tot),
            _ => None,
        };

        // Attribute costs by modality so mixed text+audio requests do not distort text sections
        // with higher audio token rates.
        let section_cost = |tokens: u64, bd: &CountBreakdown| -> Option<String> {
            let total_cost = total_trillionths?;
            if count.total == 0 {
                return Some(format_trillionths(0));
            }
            if let Some(aud_cost) = audio_total_trillionths
                && count.breakdown.audio > 0
            {
                let sec_aud = bd.audio.min(tokens);
                let sec_non_aud = tokens.saturating_sub(sec_aud);
                let aud_part = aud_cost.saturating_mul(u128::from(sec_aud))
                    / u128::from(count.breakdown.audio);
                let non_aud_part = if non_audio_total_tokens > 0 {
                    non_audio_total_trillionths
                        .unwrap_or(0)
                        .saturating_mul(u128::from(sec_non_aud))
                        / u128::from(non_audio_total_tokens)
                } else {
                    0
                };
                return Some(format_trillionths(aud_part.saturating_add(non_aud_part)));
            }
            let portion = total_cost.saturating_mul(u128::from(tokens)) / u128::from(count.total);
            Some(format_trillionths(portion))
        };

        let counts_msg_name = self.model.provider != "anthropic"
            && self.model.provider != "google"
            && !crate::request::templates::uses_open_weight_template(self);
        let is_gemini = self.model.provider == "google";

        let mut sections = Vec::with_capacity(request.messages.len() + request.tools.len() + 3);
        let mut scratch_warnings = Vec::new();
        let mut attributed_total = 0u64;

        if let Some(system) = &request.system {
            let mut bd = CountBreakdown::default();
            for part in system {
                count_part(self, part, &mut bd, &mut scratch_warnings)?;
            }
            let raw_tokens = bd.total();
            let tokens = raw_tokens.min(count.total.saturating_sub(attributed_total));
            attributed_total = attributed_total.saturating_add(tokens);
            sections.push(SectionProfile {
                label: "system".into(),
                kind: "system",
                index: None,
                role: Some(Role::System),
                tokens,
                share_pct: share_pct(tokens, count.total),
                estimated_usd: section_cost(tokens, &bd),
                breakdown: bd,
            });
        }

        let mut msg_tool_tokens = 0u64;
        for (idx, msg) in request.messages.iter().enumerate() {
            let mut bd = CountBreakdown::default();
            if counts_msg_name && let Some(name) = &msg.name {
                bd.framing = bd.framing.saturating_add(self.text_tokens(name)?);
            }
            for part in &msg.content {
                count_part(self, part, &mut bd, &mut scratch_warnings)?;
            }
            if let Some(reasoning) = &msg.reasoning_content {
                bd.text = bd.text.saturating_add(self.text_tokens(reasoning)?);
            }
            for call in &msg.tool_calls {
                let ct = if is_gemini {
                    crate::request::gemini::count_tool_call_tokens(self, call)?
                } else {
                    self.text_tokens(&call.name)?
                        .saturating_add(self.text_tokens(&call.arguments)?)
                };
                bd.tools = bd.tools.saturating_add(ct);
            }
            let remaining = count.total.saturating_sub(attributed_total);
            let raw_tokens = bd.total();
            let tokens = raw_tokens.min(remaining);
            msg_tool_tokens = msg_tool_tokens.saturating_add(bd.tools.min(tokens));
            attributed_total = attributed_total.saturating_add(tokens);
            let label = match &msg.name {
                Some(name) if !name.is_empty() => {
                    format!("message[{idx}]:{}({name})", msg.role.as_str())
                }
                _ => format!("message[{idx}]:{}", msg.role.as_str()),
            };
            sections.push(SectionProfile {
                label,
                kind: "message",
                index: Some(idx),
                role: Some(msg.role),
                tokens,
                share_pct: share_pct(tokens, count.total),
                estimated_usd: section_cost(tokens, &bd),
                breakdown: bd,
            });
        }

        if !request.tools.is_empty() {
            let uses_openai_tools = self.model.provider != "anthropic"
                && self.model.provider != "google"
                && !matches!(
                    self.model
                        .artifact
                        .as_deref()
                        .and_then(crate::artifact)
                        .and_then(|pin| pin.user_template.as_ref())
                        .map(|t| t.style),
                    Some(crate::request::TemplateStyle::MistralTekken)
                );
            let mut raw_weights = Vec::with_capacity(request.tools.len());
            let mut raw_sum = 0u64;
            for tool in &request.tools {
                let w = if uses_openai_tools
                    && let Ok(n) = openai::count_single_tool_body(self, tool)
                {
                    n
                } else {
                    let mut n: u64 = if self.model.backend == crate::Backend::Claude {
                        16
                    } else {
                        0
                    };
                    n = n.saturating_add(self.text_tokens(&tool.name)?);
                    if let Some(desc) = &tool.description {
                        n = n.saturating_add(self.text_tokens(desc)?);
                    }
                    if let Some(schema) = &tool.parameters {
                        n = n.saturating_add(self.text_tokens(&schema.to_string())?);
                    }
                    n
                };
                raw_sum = raw_sum.saturating_add(w);
                raw_weights.push(w);
            }
            let tool_cap = count
                .breakdown
                .tools
                .saturating_sub(msg_tool_tokens)
                .min(count.total.saturating_sub(attributed_total));
            // Allocate tool_cap proportionally and distribute any integer rounding remainder across
            // the first `rem` tools so tool tokens never leak into residual "framing".
            let mut allocs: Vec<u64> = if raw_sum <= tool_cap {
                raw_weights.clone()
            } else if raw_sum == 0 {
                vec![0; request.tools.len()]
            } else {
                raw_weights
                    .iter()
                    .map(|&raw_w| {
                        ((u128::from(raw_w) * u128::from(tool_cap)) / u128::from(raw_sum)) as u64
                    })
                    .collect()
            };
            if raw_sum > tool_cap && raw_sum > 0 {
                let allocated: u64 = allocs.iter().sum();
                let mut rem = tool_cap.saturating_sub(allocated);
                for slot in &mut allocs {
                    if rem == 0 {
                        break;
                    }
                    *slot += 1;
                    rem -= 1;
                }
            }
            for (idx, (tool, tokens)) in request.tools.iter().zip(allocs).enumerate() {
                let bd = CountBreakdown {
                    tools: tokens,
                    ..Default::default()
                };
                attributed_total = attributed_total.saturating_add(tokens);
                sections.push(SectionProfile {
                    label: format!("tool:{}", tool.name),
                    kind: "tool",
                    index: Some(idx),
                    role: None,
                    tokens,
                    share_pct: share_pct(tokens, count.total),
                    estimated_usd: section_cost(tokens, &bd),
                    breakdown: bd,
                });
            }
        }

        if let Some(schema) = &request.response_format {
            let remaining = count.total.saturating_sub(attributed_total);
            let tokens = if count.breakdown.response_format > 0 {
                count.breakdown.response_format.min(remaining)
            } else {
                self.text_tokens(&schema.to_string())?.min(remaining)
            };
            let bd = CountBreakdown {
                response_format: tokens,
                ..Default::default()
            };
            attributed_total = attributed_total.saturating_add(tokens);
            sections.push(SectionProfile {
                label: "response_format".into(),
                kind: "response_format",
                index: None,
                role: None,
                tokens,
                share_pct: share_pct(tokens, count.total),
                estimated_usd: section_cost(tokens, &bd),
                breakdown: bd,
            });
        }

        let framing_tokens = count.total.saturating_sub(attributed_total);
        if framing_tokens > 0 {
            let bd = CountBreakdown {
                framing: framing_tokens,
                ..Default::default()
            };
            sections.push(SectionProfile {
                label: "framing".into(),
                kind: "framing",
                index: None,
                role: None,
                tokens: framing_tokens,
                share_pct: share_pct(framing_tokens, count.total),
                estimated_usd: section_cost(framing_tokens, &bd),
                breakdown: bd,
            });
        }

        let mut top_contributors = sections.clone();
        top_contributors.sort_by_key(|s| std::cmp::Reverse(s.tokens));

        Ok(RequestProfile {
            model: self.model().id.clone(),
            total: count.total,
            quality: count.quality,
            method: count.method,
            breakdown: count.breakdown,
            context,
            estimated_cost,
            sections,
            top_contributors,
            warnings: count.warnings,
        })
    }
}
