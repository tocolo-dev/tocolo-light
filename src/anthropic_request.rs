//! Native Anthropic Messages shapes with public input-usage measurements.
use crate::{Backend, Count, Counter, Error, Quality};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnthropicMessages {
    model: Option<String>,
    system: Option<Content>,
    messages: Vec<Message>,
    #[serde(rename = "max_tokens")]
    _max_tokens: Option<u64>,
    #[serde(rename = "stream")]
    _stream: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: String,
    content: Content,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Content {
    String(String),
    Blocks(Vec<Block>),
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum Block {
    Text { text: String },
}

impl Content {
    fn plain(&self) -> Result<&str, Error> {
        match self {
            Self::String(s) => Ok(s),
            Self::Blocks(blocks) => match blocks.as_slice() {
                [Block::Text { text }] => Ok(text),
                _ => Err(Error::Unsupported(
                    "expected exactly one Anthropic text block".into(),
                )),
            },
        }
    }
}

impl Counter {
    pub fn anthropic_messages(&self, request: &AnthropicMessages) -> Result<Count, Error> {
        if self.model.backend != Backend::Claude || !self.model.single_user {
            return Err(Error::Unsupported(format!(
                "Anthropic Messages for {}",
                self.model.id
            )));
        }
        if request
            .model
            .as_ref()
            .is_some_and(|id| crate::model(id).is_none_or(|m| m.id != self.model.id))
        {
            return Err(Error::Invalid("request model differs from counter".into()));
        }
        if let [message] = request.messages.as_slice()
            && message.role == "user"
            && request.system.is_none()
        {
            return self.user_message(message.content.plain()?);
        }
        if !matches!(
            self.model.id.as_str(),
            "claude-haiku-4-5" | "claude-haiku-4-5-20251001"
        ) {
            return Err(Error::Unsupported(format!(
                "custom system or conversation history for {}",
                self.model.id
            )));
        }
        let roles: Vec<_> = request.messages.iter().map(|m| m.role.as_str()).collect();
        let overhead = match (roles.as_slice(), request.system.as_ref()) {
            (["user"], Some(_)) => 7,
            (["user", "assistant", "user"], None) => 13,
            _ => {
                return Err(Error::Unsupported(
                    "unmeasured Haiku conversation shape".into(),
                ));
            }
        };
        let mut tokens = overhead;
        for part in request
            .system
            .iter()
            .chain(request.messages.iter().map(|m| &m.content))
        {
            let text = part.plain()?;
            if text.is_empty() {
                return Err(Error::Invalid("empty Claude message".into()));
            }
            tokens += self.text_tokens(text)?;
        }
        Ok(Count {
            tokens,
            quality: Quality::Estimate,
            method: format!("anthropic_messages/haiku45_plain/{}", self.text_method()),
        })
    }
}
