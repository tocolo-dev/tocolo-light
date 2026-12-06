//! Accounting for the supported text-only subset of Chat Completions payloads.
//! Unknown serialization-affecting fields fail during deserialization.
use crate::{Count, Counter, Engine, Error, Quality};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ChatRequest {
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub tools: Vec<FunctionTool>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub name: Option<String>,
    pub reasoning_content: Option<String>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
pub enum FunctionTool {
    Function { function: FunctionDefinition },
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FunctionDefinition {
    pub name: String,
    pub description: String,
    pub parameters: ObjectSchema,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ObjectSchema {
    #[serde(rename = "type")]
    pub kind: String,
    pub properties: BTreeMap<String, Property>,
    #[serde(default)]
    pub required: Vec<String>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Property {
    #[serde(rename = "type")]
    pub kind: String,
    pub description: String,
    #[serde(rename = "enum")]
    pub values: Option<Vec<String>>,
}

impl Counter {
    pub fn chat(&self, request: &ChatRequest) -> Result<Count, Error> {
        if request
            .model
            .as_ref()
            .is_some_and(|id| crate::model(id).is_none_or(|m| m.id != self.model.id))
        {
            return Err(Error::Invalid("request model differs from counter".into()));
        }
        if request.messages.is_empty() {
            return Err(Error::Invalid("chat requires at least one message".into()));
        }
        if self
            .model
            .artifact
            .as_deref()
            .and_then(crate::artifact)
            .and_then(|pin| pin.user_template.as_ref())
            .is_some_and(|t| {
                matches!(t.style, crate::TemplateStyle::Ergo)
                    && t.sha256
                        == "e97f1384e4a5379843a16a329a5eb049e1ee51d4018525bd96685cfe389e871a"
            })
        {
            return self.ergo_chat(request);
        }
        if !matches!(
            self.model.id.as_str(),
            "gpt-4o" | "gpt-4o-mini" | "gpt-4o-2024-08-06"
        ) {
            return Err(Error::Unsupported(format!(
                "multi-turn chat for {}",
                self.model.id
            )));
        }
        // OpenAI Cookbook chat completion framing and assistant reply primer.
        let mut n = 3;
        for m in &request.messages {
            if !matches!(m.role.as_str(), "system" | "user" | "assistant")
                || m.reasoning_content.is_some()
            {
                return Err(Error::Unsupported(
                    "unsupported GPT-4o chat role or reasoning content".into(),
                ));
            }
            n += 3 + self.text_tokens(&m.role)? + self.text_tokens(&m.content)?;
            if let Some(name) = &m.name {
                n += 1 + self.text_tokens(name)?;
            }
        }
        if !request.tools.is_empty() {
            n += 12;
        }
        for FunctionTool::Function { function } in &request.tools {
            let params = &function.parameters;
            if params.kind != "object"
                || params
                    .required
                    .iter()
                    .any(|k| !params.properties.contains_key(k))
            {
                return Err(Error::Invalid(
                    "expected an object schema with declared required properties".into(),
                ));
            }
            let desc = function
                .description
                .strip_suffix('.')
                .unwrap_or(&function.description);
            n += 7 + self.text_tokens(&format!("{}:{desc}", function.name))?;
            if !params.properties.is_empty() {
                n += 3;
            }
            for (name, prop) in &params.properties {
                if !matches!(
                    prop.kind.as_str(),
                    "string" | "integer" | "number" | "boolean"
                ) {
                    return Err(Error::Unsupported(
                        "only scalar function properties are supported".into(),
                    ));
                }
                let desc = prop
                    .description
                    .strip_suffix('.')
                    .unwrap_or(&prop.description);
                n += self.text_tokens(&format!("{name}:{}:{desc}", prop.kind))?;
                if let Some(values) = &prop.values {
                    if prop.kind != "string" || values.is_empty() {
                        return Err(Error::Invalid("expected a nonempty string enum".into()));
                    }
                    for v in values {
                        n += 3 + self.text_tokens(v)?;
                    }
                } else {
                    n += 3;
                }
            }
        }
        Ok(Count {
            tokens: n,
            quality: Quality::Estimate,
            method: "openai_chat_completions/cookbook_gpt4o".into(),
        })
    }

    fn ergo_chat(&self, request: &ChatRequest) -> Result<Count, Error> {
        if !request.tools.is_empty() {
            return Err(Error::Unsupported(
                "Ergo multi-turn tool definitions".into(),
            ));
        }
        if !matches!(self.engine.as_ref(), Engine::HuggingFace(_)) {
            return Err(Error::Artifact(
                "install the Amazon-FMR/Ergo tokenizer to count chat".into(),
            ));
        }
        let default_system = !request
            .messages
            .iter()
            .any(|m| matches!(m.role.as_str(), "system" | "developer"));
        // The pinned default system turn through its terminal added token has
        // 40 tokens. Its successor starts a fresh segment at the newline.
        let mut rendered = String::new();
        for m in &request.messages {
            if m.name.is_some() || (m.role != "assistant" && m.reasoning_content.is_some()) {
                return Err(Error::Unsupported(
                    "unsupported named or reasoning-bearing Ergo message".into(),
                ));
            }
            let role = match m.role.as_str() {
                "system" | "developer" => "System",
                "user" => "User",
                "assistant" => "Assistant",
                _ => return Err(Error::Unsupported(format!("Ergo chat role {}", m.role))),
            };
            if default_system || !rendered.is_empty() {
                rendered.push('\n');
            }
            rendered.push_str(role);
            rendered.push_str("<ctrl0>");
            if m.role == "assistant" {
                rendered.push_str("<ctrl1>");
                rendered.push_str(m.reasoning_content.as_deref().unwrap_or(""));
                rendered.push_str("<ctrl2>");
            }
            rendered.push_str(&m.content);
            rendered.push_str("<ctrl100>");
        }
        rendered.push_str("\nAssistant<ctrl0><ctrl1>");
        Ok(Count {
            tokens: self.text_tokens(&rendered)? + if default_system { 40 } else { 0 },
            quality: if self.model.backend == crate::Backend::Artifact {
                Quality::Exact
            } else {
                Quality::Estimate
            },
            method: "ergo_chat/generation_prompt_e97f1384".into(),
        })
    }
}
