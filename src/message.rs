use crate::{Count, Counter, Engine, Error, Quality, artifact};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemplateStyle {
    Qwen,
    NemotronContentSafety,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct UserTemplate {
    pub style: TemplateStyle,
    /// Count of the fixed tokens outside the isolated message segment.
    pub fixed_tokens: u64,
    /// Digest of chat_template.jinja at the tokenizer's pinned revision.
    pub sha256: String,
}

impl Counter {
    /// Count the default checkpoint prompt containing one user string, including the
    /// generation prompt. Hosted aliases use a checkpoint estimate. Requires the
    /// pinned tokenizer even if raw text would otherwise fall back to a proxy.
    pub fn user_message(&self, text: &str) -> Result<Count, Error> {
        let (repo, profile) = self
            .model
            .artifact
            .as_deref()
            .filter(|_| self.model.single_user)
            .and_then(|repo| Some((repo, artifact(repo)?.user_template.as_ref()?)))
            .ok_or_else(|| {
                Error::Unsupported(format!("single-user template for {}", self.model.id))
            })?;
        if !matches!(self.engine, Engine::HuggingFace(_)) {
            return Err(Error::Artifact(format!(
                "install {repo} to count this prompt"
            )));
        }
        // Python str.strip (used by the Jinja trim filter) also removes the four
        // information separators U+001C..U+001F.
        let text =
            text.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c));
        let segment = match profile.style {
            TemplateStyle::Qwen => {
                if text.starts_with("<tool_response>") && text.ends_with("</tool_response>") {
                    return Err(Error::Invalid(
                        "Qwen's template requires a user query".into(),
                    ));
                }
                // Both delimiters are added tokens in the checkpoint.
                format!("<|im_start|>user\n{text}<|im_end|>")
            }
            TemplateStyle::NemotronContentSafety => {
                // Surround the payload and its leading space with the checkpoint's
                // newline added tokens. Policy and generation instructions are fixed.
                format!("\nuser: {text}\n<END CONVERSATION>\n")
            }
        };
        let tokens = self.text(&segment)?.tokens + profile.fixed_tokens;
        Ok(Count {
            tokens,
            quality: if self.model.id == repo {
                Quality::Exact
            } else {
                Quality::Estimate
            },
            method: format!("single_user:{}:{}", profile.sha256, self.method),
        })
    }
}
