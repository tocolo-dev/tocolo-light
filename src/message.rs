use crate::{Count, Counter, Engine, Error, Quality, artifact};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemplateStyle {
    KimiK2,
    KimiK3,
    MistralTekken,
    Qwen,
    NemotronContentSafety,
    Ergo,
    Gemini4Vertex,
    DeepseekV4_1,
    Glm5Flash,
}

#[derive(Debug, Clone, Copy, Deserialize)]
pub(crate) struct ObservedFrame<'a> {
    pub protocol: &'a str,
    pub overhead: u64,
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
    /// Count a complete speech synthesis input with a checkpoint-defined preset voice.
    pub fn speech_request(&self, text: &str, voice: &str) -> Result<Count, Error> {
        let pin = self.model.artifact.as_deref().and_then(artifact);
        let voices = pin.and_then(|p| p.speech_voices.as_ref()).ok_or_else(|| {
            Error::Unsupported(format!("preset speech voices for {}", self.model.id))
        })?;
        let positions = voices
            .get(voice)
            .ok_or_else(|| Error::Invalid(format!("unknown preset voice {voice}")))?;
        if !matches!(self.engine.as_ref(), Engine::Ranked(_)) {
            return Err(Error::Artifact(format!(
                "install the speech tokenizer for {}",
                self.model.id
            )));
        }
        let content = self.text(text)?;
        // BOS, reference BEGIN_AUDIO, TEXT_TO_AUDIO, AUDIO_TO_TEXT, output BEGIN_AUDIO.
        Ok(Count {
            tokens: content.tokens + positions + 5,
            quality: content.quality,
            method: format!("speech_request:mistral_common:{voice}:{}", content.method),
        })
    }

    /// Count a text-only single-user request on the route’s measured API or checkpoint.
    /// Checkpoint templates include the generation prompt. External vocabulary profiles require the pinned tokenizer.
    pub fn user_message(&self, text: &str) -> Result<Count, Error> {
        if self.model.single_user {
            let claude_tokens = match self.engine.as_ref() {
                Engine::ClaudeModern(tokenizer) => Some(tokenizer.token_count(text) as u64),
                Engine::ClaudeLegacy => Some(crate::claude_legacy::message_count(text)),
                _ => None,
            };
            if let Some(tokens) = claude_tokens {
                if text.is_empty() {
                    return Err(Error::Invalid("empty Claude user message".into()));
                }
                return Ok(Count {
                    tokens,
                    method: format!("single_user:anthropic_messages:{}", self.method),
                    quality: Quality::Estimate,
                });
            }
        }
        if let Some(frame) = crate::catalog::observed_user_frame(self.model) {
            if self.model.artifact.is_some() && matches!(self.engine.as_ref(), Engine::Bpe(_)) {
                return Err(Error::Artifact(format!(
                    "install the tokenizer for {}",
                    self.model.id
                )));
            }
            return Ok(Count {
                tokens: self.text(text)?.tokens + frame.overhead,
                method: format!("single_user:{}:{}", frame.protocol, self.method),
                quality: Quality::Estimate,
            });
        }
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
        let (content, prefix) = match (self.engine.as_ref(), profile.style) {
            (Engine::Kimi(bpe), TemplateStyle::KimiK2) => (
                crate::ranked::kimi_k2_message_content(bpe, text) as u64,
                "single_user:kimi_k2",
            ),
            (Engine::Kimi(bpe), TemplateStyle::KimiK3) => (
                crate::ranked::kimi_count(bpe, text) as u64,
                "single_user:kimi_k3_default_max",
            ),
            (Engine::Ranked(_), TemplateStyle::MistralTekken) => {
                (self.text(text)?.tokens, "single_user:mistral_common")
            }
            #[cfg(any(feature = "native-spm", feature = "portable-spm"))]
            (Engine::Gemini4(sp), TemplateStyle::Gemini4Vertex) => {
                if text.is_empty() {
                    return Err(Error::Invalid("empty Gemini user message".into()));
                }
                (
                    crate::gemini4::count(sp, crate::gemini4::message_content(text))?,
                    "single_user:vertex",
                )
            }
            (Engine::HuggingFace(_), TemplateStyle::DeepseekV4_1) => {
                if text.contains("<｜deepseek_image｜>") {
                    return Err(Error::Invalid(
                        "DeepSeek requires an image content block for its image placeholder".into(),
                    ));
                }
                // The default thinking template isolates this segment between special tokens.
                let segment = format!("<｜User｜>{text}<｜Assistant｜>");
                (self.text(&segment)?.tokens, "single_user")
            }
            (Engine::HuggingFace(_), TemplateStyle::Glm5Flash) => {
                let segment = format!("<|user|>{text}<|assistant|>");
                (self.text(&segment)?.tokens, "single_user")
            }
            (Engine::HuggingFace(_), TemplateStyle::Ergo) => {
                // These control tokens isolate the user payload in Amazon’s template.
                let segment = format!("<ctrl0>{text}<ctrl100>");
                (self.text(&segment)?.tokens, "single_user")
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
