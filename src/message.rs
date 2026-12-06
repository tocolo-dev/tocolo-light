use crate::{Count, Counter, Engine, Error, Quality, artifact};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemplateStyle {
    Qwen,
    NemotronContentSafety,
    Gemini4Vertex,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct UserTemplate {
    pub style: TemplateStyle,
    /// Count of the fixed tokens outside the isolated message segment.
    pub fixed_tokens: u64,
    /// Digest of the checkpoint template or public framing measurements.
    pub sha256: String,
}

impl Counter {
    /// Count a text-only single-user request. Gemini 4 uses measured Vertex framing.
    /// Checkpoint templates include the generation prompt. This operation requires
    /// the route’s pinned tokenizer.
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
        let trim = |c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c);
        let (content, prefix) = match (&self.engine, profile.style) {
            (Engine::Gemini4(sp), TemplateStyle::Gemini4Vertex) => {
                if text.is_empty() {
                    return Err(Error::Invalid("empty Gemini user message".into()));
                }
                (
                    crate::gemini4::count(sp, crate::gemini4::message_content(text))?,
                    "single_user:vertex",
                )
            }
            (Engine::HuggingFace(_), TemplateStyle::Qwen) => {
                // Jinja's trim filter uses Python str.strip, including U+001C..U+001F.
                let text = text.trim_matches(trim);
                if text.starts_with("<tool_response>") && text.ends_with("</tool_response>") {
                    return Err(Error::Invalid(
                        "Qwen's template requires a user query".into(),
                    ));
                }
                let segment = format!("<|im_start|>user\n{text}<|im_end|>");
                (self.text(&segment)?.tokens, "single_user")
            }
            (Engine::HuggingFace(_), TemplateStyle::NemotronContentSafety) => {
                let text = text.trim_matches(trim);
                let segment = format!("\nuser: {text}\n<END CONVERSATION>\n");
                (self.text(&segment)?.tokens, "single_user")
            }
            _ => {
                return Err(Error::Artifact(format!(
                    "install {repo} to count this prompt"
                )));
            }
        };
        let tokens = content + profile.fixed_tokens;
        Ok(Count {
            tokens,
            quality: if self.model.id == repo {
                Quality::Exact
            } else {
                Quality::Estimate
            },
            method: format!("{prefix}:{}:{}", profile.sha256, self.method),
        })
    }
}
