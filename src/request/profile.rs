//! Per-section token and cost profiling for structured [`Request`] payloads.
use crate::request::{CountBreakdown, Request, Role, count_part, openai, templates};
use crate::{ContextCheck, CostEstimate, Counter, Error, PriceSheet, Quality, Usage};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

const USD_SCALE: u128 = 1_000_000_000_000;

/// Token and cost attribution for one logical section of a structured request
/// (system prompt, individual message, tool definition, response schema, or framing).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SectionProfile {
    /// Human-readable identifier (e.g., `"system"`, `"message[0]:user"`, `"tool:search"`,
    /// `"response_format"`, `"framing"`).
    pub label: String,
    /// Category: `"system"`, `"message"`, `"tool"`, `"response_format"`, or `"framing"`.
    pub kind: Cow<'static, str>,
    /// Optional 0-based index within `messages` or `tools`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index: Option<usize>,
    /// Message role when `kind == "message"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<Role>,
    /// Tokens attributed to this section.
    pub tokens: u64,
    /// Percentage of the request's total tokens (`0.0..=100.0`, rounded to 2 decimals).
    pub share_pct: f64,
    /// Per-modality token breakdown within this section.
    pub breakdown: CountBreakdown,
    /// Optional pro-rata input cost (USD string with 12 decimal places) when pricing is known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_usd: Option<String>,
}

/// Detailed request token and cost profile with per-section attribution and top contributors.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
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

/// Overflow-free exact floor division `floor(a * b / d)` when `b <= d <= u64::MAX`.
fn mul_div_u128(a: u128, b: u128, d: u128) -> u128 {
    debug_assert!(d > 0);
    (a / d).saturating_mul(b).saturating_add(((a % d) * b) / d)
}

fn clamp_breakdown(bd: &mut CountBreakdown, limit: u64) {
    if bd.total() <= limit {
        return;
    }
    let mut rem = limit;
    // Preserve audio tokens first so mixed text+audio pro-rata cost attribution stays accurate.
    for field in [
        &mut bd.audio,
        &mut bd.images,
        &mut bd.pdf,
        &mut bd.video,
        &mut bd.text,
        &mut bd.framing,
        &mut bd.tools,
        &mut bd.response_format,
    ] {
        let keep = (*field).min(rem);
        *field = keep;
        rem -= keep;
    }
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
        let mut cap = crate::request::SectionCapture::default();
        let count = self.count_request_with_capture(request, true, Some(&mut cap))?;
        self.profile_from_count(
            request,
            prices,
            count,
            cap,
            templates::SystemForm::Canonical,
        )
    }

    // Provider adapters may have extra framing, warnings and cache markers
    // that cannot be reconstructed from a canonical request alone.
    pub(super) fn profile_from_count(
        &self,
        request: &Request,
        prices: Option<&PriceSheet>,
        count: crate::RequestCount,
        mut cap: crate::request::SectionCapture,
        system_form: templates::SystemForm,
    ) -> Result<RequestProfile, Error> {
        let context = self.request_limits().check(count.total, 0)?;
        let mut warnings = count.warnings;
        let cost_res = if count.breakdown.audio > 0 {
            self.estimate_cost(
                &Usage {
                    input: count.total.saturating_sub(count.breakdown.audio),
                    input_audio: self.billable_audio_input(count.breakdown.audio)?,
                    ..Default::default()
                },
                prices,
            )
        } else {
            self.estimate_cost(
                &Usage {
                    input: count.total,
                    ..Default::default()
                },
                prices,
            )
        };
        let estimated_cost = match cost_res {
            Ok(est) => Some(est),
            Err(Error::Unsupported(reason)) => {
                if count.breakdown.audio > 0 {
                    warnings.push(format!(
                        "omitted estimated_cost because audio input pricing is unavailable ({reason})"
                    ));
                }
                None
            }
            Err(e) => return Err(e),
        };
        let total_trillionths = estimated_cost
            .as_ref()
            .and_then(CostEstimate::checked_total_trillionths);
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
                let aud_part = mul_div_u128(
                    aud_cost,
                    u128::from(sec_aud),
                    u128::from(count.breakdown.audio),
                );
                let non_aud_part = if non_audio_total_tokens > 0 {
                    mul_div_u128(
                        non_audio_total_trillionths.unwrap_or(0),
                        u128::from(sec_non_aud),
                        u128::from(non_audio_total_tokens),
                    )
                } else {
                    0
                };
                return Some(format_trillionths(aud_part.saturating_add(non_aud_part)));
            }
            let portion = mul_div_u128(total_cost, u128::from(tokens), u128::from(count.total));
            Some(format_trillionths(portion))
        };

        let template_style = self
            .model
            .artifact
            .as_deref()
            .and_then(crate::artifact)
            .and_then(|pin| pin.user_template.as_ref())
            .map(|t| t.style);
        let uses_ow_template = crate::request::templates::uses_open_weight_template(self);
        let is_claude = self.model.backend == crate::Backend::Claude;
        let is_gemini = self.model.provider == "google" && !uses_ow_template;
        let is_mistral = uses_ow_template
            && matches!(
                template_style,
                Some(crate::request::TemplateStyle::MistralTekken)
            );
        let is_gemma4_template = uses_ow_template
            && matches!(template_style, Some(crate::request::TemplateStyle::Gemma4));
        let is_openai = !is_claude
            && !uses_ow_template
            && !is_gemini
            && (self.model.provider == "openai"
                || matches!(
                    self.model.backend,
                    crate::Backend::O200kBase
                        | crate::Backend::Cl100kBase
                        | crate::Backend::MeasuredO200k
                ));
        let counts_msg_name = !is_claude && !is_gemini && !uses_ow_template;
        let assistant_only_reasoning = uses_ow_template
            && matches!(
                template_style,
                Some(crate::request::TemplateStyle::Ergo | crate::request::TemplateStyle::LfmChat)
            );
        let reasoning_start = if is_gemma4_template {
            templates::gemma_reasoning_start(request)
        } else {
            0
        };

        let mut sections = Vec::with_capacity(request.messages.len() + request.tools.len() + 4);
        let mut scratch_warnings = Vec::new();
        let mut attributed_total = 0u64;

        if let Some(system) = &request.system {
            let mut bd = if let Some(captured_sys) = cap.system.take() {
                captured_sys
            } else {
                let mut bd = CountBreakdown::default();
                if is_gemma4_template {
                    let text = templates::gemma_content(
                        self,
                        Role::System,
                        templates::SystemForm::Canonical,
                        system,
                        &mut bd,
                        &mut scratch_warnings,
                    )?;
                    bd.text = self.text_tokens(&text)?;
                } else {
                    for part in system {
                        count_part(self, part, &mut bd, &mut scratch_warnings)?;
                    }
                }
                bd
            };
            let raw_tokens = bd.total();
            let tokens = raw_tokens.min(count.total.saturating_sub(attributed_total));
            clamp_breakdown(&mut bd, tokens);
            attributed_total = attributed_total.saturating_add(tokens);
            sections.push(SectionProfile {
                label: "system".into(),
                kind: Cow::Borrowed("system"),
                index: None,
                role: Some(Role::System),
                tokens,
                share_pct: share_pct(tokens, count.total),
                estimated_usd: section_cost(tokens, &bd),
                breakdown: bd,
            });
        }

        // Turn-dependent framing prevents subtraction during trimming, but
        // the original message attribution is still valid for this profile.
        let captured_msgs = if cap.messages.len() == request.messages.len() {
            Some(std::mem::take(&mut cap.messages))
        } else {
            None
        };
        // A single templated turn already has a content breakdown. Recounting
        // its parts separately would lose merges across adjacent text blocks
        // and process each attachment twice.
        let single_template = captured_msgs.is_none()
            && template_style.is_some()
            && templates::single_user_parts(request).is_some();
        let mut msg_tool_tokens = 0u64;
        for (idx, msg) in request.messages.iter().enumerate() {
            let mut bd = if let Some(ref cm) = captured_msgs {
                cm[idx].clone()
            } else if single_template {
                CountBreakdown {
                    framing: 0,
                    ..count.breakdown.clone()
                }
            } else {
                let mut bd = CountBreakdown::default();
                if counts_msg_name {
                    if let Some(name) = &msg.name {
                        bd.framing = bd
                            .framing
                            .saturating_add(1)
                            .saturating_add(self.text_tokens(name)?);
                    }
                    if let Some(id) = &msg.tool_call_id {
                        bd.framing = bd
                            .framing
                            .saturating_add(1)
                            .saturating_add(self.text_tokens(id)?);
                    }
                }
                let gemini_tool_response =
                    is_gemini && (msg.role == Role::Tool || msg.tool_call_id.is_some());
                if is_gemma4_template {
                    let text = templates::gemma_content(
                        self,
                        msg.role,
                        if idx == 0 && request.system.is_none() {
                            system_form
                        } else {
                            templates::SystemForm::Body
                        },
                        &msg.content,
                        &mut bd,
                        &mut scratch_warnings,
                    )?;
                    bd.text = self.text_tokens(&text)?;
                } else {
                    for part in &msg.content {
                        match part {
                            crate::request::ContentPart::Text { text } if gemini_tool_response => {
                                bd.tools = bd.tools.saturating_add(self.text_tokens(text)?);
                            }
                            _ => count_part(self, part, &mut bd, &mut scratch_warnings)?,
                        }
                    }
                }
                if idx >= reasoning_start
                    && (!is_gemma4_template || msg.role != Role::Tool)
                    && let Some(reasoning) = &msg.reasoning_content
                    && !reasoning.is_empty()
                    && (!assistant_only_reasoning || msg.role == Role::Assistant)
                {
                    bd.text = bd.text.saturating_add(self.text_tokens(reasoning)?);
                }
                for call in &msg.tool_calls {
                    let ct = if is_gemini {
                        crate::request::gemini::count_tool_call_tokens(self, call)?
                    } else if is_claude {
                        super::anthropic::serialized_tool_call(self, &call.name, &call.arguments)?
                    } else if uses_ow_template && let Some(style) = template_style {
                        crate::request::templates::count_open_weight_tool_call(self, style, call)?
                    } else if is_openai {
                        let mut n = 4u64
                            .saturating_add(self.text_tokens(&call.name)?)
                            .saturating_add(self.text_tokens(&call.arguments)?);
                        if let Some(id) = &call.id {
                            n = n.saturating_add(self.text_tokens(id)?);
                        }
                        n
                    } else {
                        4u64.saturating_add(self.text_tokens(&call.name)?)
                            .saturating_add(self.text_tokens(&call.arguments)?)
                    };
                    bd.tools = bd.tools.saturating_add(ct);
                }
                bd
            };
            let remaining = count.total.saturating_sub(attributed_total);
            let raw_tokens = bd.total();
            let tokens = raw_tokens.min(remaining);
            clamp_breakdown(&mut bd, tokens);
            msg_tool_tokens = msg_tool_tokens.saturating_add(bd.tools);
            attributed_total = attributed_total.saturating_add(tokens);
            let label = match &msg.name {
                Some(name) if !name.is_empty() => {
                    format!("message[{idx}]:{}({name})", msg.role.as_str())
                }
                _ => format!("message[{idx}]:{}", msg.role.as_str()),
            };
            sections.push(SectionProfile {
                label,
                kind: Cow::Borrowed("message"),
                index: Some(idx),
                role: Some(msg.role),
                tokens,
                share_pct: share_pct(tokens, count.total),
                estimated_usd: section_cost(tokens, &bd),
                breakdown: bd,
            });
        }

        if !request.tools.is_empty() {
            let uses_openai_tools = !is_claude && !is_gemini && !is_mistral;
            let raw_weights = if let Some(weights) = cap
                .tool_weights
                .take()
                .filter(|w| w.len() == request.tools.len())
            {
                weights
            } else if uses_openai_tools
                && let Ok((_, weights)) =
                    openai::count_tool_definitions_with_weights(self, &request.tools)
                && weights.len() == request.tools.len()
            {
                weights
            } else {
                let mut raw_weights = Vec::with_capacity(request.tools.len());
                for tool in &request.tools {
                    let w = if is_gemini {
                        let mut strs = vec![tool.name.as_str()];
                        if let Some(desc) = tool.description.as_deref() {
                            strs.push(desc);
                        }
                        if let Some(schema) = &tool.parameters {
                            crate::request::gemini::json_schema_strings(schema, &mut strs);
                        }
                        let mut n = 0u64;
                        for s in strs {
                            n = n.saturating_add(self.text_tokens(s)?);
                        }
                        n
                    } else if uses_openai_tools
                        && let Ok(n) = openai::count_single_tool_body(self, tool)
                    {
                        n
                    } else if is_claude {
                        super::anthropic::tool_body_tokens(
                            self,
                            &tool.name,
                            tool.description.as_deref(),
                            tool.parameters.as_ref(),
                        )?
                    } else {
                        let mut n: u64 = 0;
                        n = n.saturating_add(self.text_tokens(&tool.name)?);
                        if let Some(desc) = &tool.description {
                            n = n.saturating_add(self.text_tokens(desc)?);
                        }
                        if let Some(schema) = &tool.parameters {
                            n = n.saturating_add(self.text_tokens(&schema.to_string())?);
                        }
                        n
                    };
                    raw_weights.push(w);
                }
                raw_weights
            };
            let raw_sum: u64 = raw_weights
                .iter()
                .fold(0u64, |acc, &w| acc.saturating_add(w));
            let tool_cap = count
                .breakdown
                .tools
                .saturating_sub(msg_tool_tokens)
                .min(count.total.saturating_sub(attributed_total));
            // Keep individual tool weights honest; scale down proportionally with largest-remainder
            // rounding if `raw_sum > tool_cap` (so zero-weight tools never receive residual +1),
            // and attribute any shared provider tool preamble (`tool_cap - raw_sum`, e.g., a model-specific
            // Anthropic prompt or +12 on OpenAI) to `"tools_overhead"`.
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
                let rem = tool_cap.saturating_sub(allocated) as usize;
                if rem > 0 {
                    let mut remainders: Vec<(u128, usize)> = raw_weights
                        .iter()
                        .enumerate()
                        .filter(|&(_, &w)| w > 0)
                        .map(|(i, &w)| {
                            (
                                (u128::from(w) * u128::from(tool_cap)) % u128::from(raw_sum),
                                i,
                            )
                        })
                        .collect();
                    remainders.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    for &(_, idx) in remainders.iter().take(rem) {
                        allocs[idx] += 1;
                    }
                }
            }
            let allocated_tools: u64 = allocs.iter().sum();
            for (idx, (tool, tokens)) in request.tools.iter().zip(allocs).enumerate() {
                let bd = CountBreakdown {
                    tools: tokens,
                    ..Default::default()
                };
                attributed_total = attributed_total.saturating_add(tokens);
                sections.push(SectionProfile {
                    label: format!("tool:{}", tool.name),
                    kind: Cow::Borrowed("tool"),
                    index: Some(idx),
                    role: None,
                    tokens,
                    share_pct: share_pct(tokens, count.total),
                    estimated_usd: section_cost(tokens, &bd),
                    breakdown: bd,
                });
            }
            let tools_overhead = tool_cap.saturating_sub(allocated_tools);
            if tools_overhead > 0 {
                let bd = CountBreakdown {
                    tools: tools_overhead,
                    ..Default::default()
                };
                attributed_total = attributed_total.saturating_add(tools_overhead);
                sections.push(SectionProfile {
                    label: "tools_overhead".into(),
                    kind: Cow::Borrowed("tool"),
                    index: None,
                    role: None,
                    tokens: tools_overhead,
                    share_pct: share_pct(tools_overhead, count.total),
                    estimated_usd: section_cost(tools_overhead, &bd),
                    breakdown: bd,
                });
            }
        }

        if request.response_format.is_some() {
            let remaining = count.total.saturating_sub(attributed_total);
            let tokens = count.breakdown.response_format.min(remaining);
            let bd = CountBreakdown {
                response_format: tokens,
                ..Default::default()
            };
            attributed_total = attributed_total.saturating_add(tokens);
            sections.push(SectionProfile {
                label: "response_format".into(),
                kind: Cow::Borrowed("response_format"),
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
                kind: Cow::Borrowed("framing"),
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
            warnings,
        })
    }
}
