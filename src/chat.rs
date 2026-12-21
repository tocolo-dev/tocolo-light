//! Zero-allocation chat message list token estimation.
//!
//! Sums per-message role/content/name text token estimates plus documented
//! per-family chat-template framing overhead (`per_message`, `per_name`,
//! `reply_primer`). Excludes hidden provider system prompts, tool schemas,
//! and multimodal attachments (see [`crate::media`] for media parts).

#[cfg(feature = "v3")]
use crate::v3::{Estimator, Mode, Profile};

/// Scoring method identifier for chat message list estimates.
pub const CHAT_METHOD: &str = "tocolo-light-chat-v1";

/// Approximate template framing overhead for chat conversations.
///
/// Counts role/turn wrapper tokens added by standard chat templates
/// (e.g., ChatML `<|im_start|>role\n...<|im_end|>\n` + `<|im_start|>assistant\n`).
/// Does not include hidden provider system instructions or JSON tool schemas.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ChatOverhead {
    /// Fixed framing tokens added per message.
    pub per_message: u32,
    /// Extra framing tokens added when a message specifies a `name`.
    pub per_name: u32,
    /// Reply-primer tokens appended once for a non-empty message list.
    pub reply_primer: u32,
}

impl ChatOverhead {
    /// Return the approximate chat framing overhead for a profile index (`0..=26`).
    pub const fn for_profile_index(index: u8) -> Option<Self> {
        let (per_message, per_name, reply_primer) = match index {
            // o200k, cl100k, qwen3/3.5/4, deepseek, kimi, glm5/4, grok/early, minimax, command-a/+, universal
            0 | 1 | 9 | 10 | 11 | 12 | 15 | 16 | 17 | 18 | 19 | 20 | 22 | 23 | 26 => (3, 1, 3),
            // claude-legacy, claude-modern, llama3, llama4
            2 | 3 | 7 | 8 => (4, 1, 3),
            // gemma3, gemma4, gemini4, gemma2
            4 | 5 | 6 | 24 => (3, 1, 2),
            // mistral-legacy, mistral, mistral-large, mistral-small-3.1
            13 | 14 | 21 | 25 => (2, 1, 2),
            _ => return None,
        };
        Some(Self {
            per_message,
            per_name,
            reply_primer,
        })
    }
}

/// A single chat message with a speaker role, UTF-8 content, and optional name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Message<'a> {
    /// Speaker role (e.g., `"system"`, `"user"`, `"assistant"`, `"tool"`).
    pub role: &'a str,
    /// Message body text.
    pub content: &'a str,
    /// Optional participant or tool name.
    pub name: Option<&'a str>,
}

impl<'a> Message<'a> {
    /// Create a chat message without a `name` field.
    pub const fn new(role: &'a str, content: &'a str) -> Self {
        Self {
            role,
            content,
            name: None,
        }
    }

    /// Create a chat message with an optional participant or tool `name`.
    pub const fn with_name(role: &'a str, content: &'a str, name: &'a str) -> Self {
        Self {
            role,
            content,
            name: Some(name),
        }
    }
}

/// Token estimate for a sequence of chat [`Message`] values.
#[cfg(feature = "v3")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChatEstimate {
    /// Estimated total tokens (text + framing). Zero for an empty message list.
    pub tokens: u64,
    /// Number of messages counted.
    pub message_count: usize,
    /// Portion of `tokens` attributed to chat template framing overhead.
    pub framing_tokens: u64,
    /// Total UTF-8 bytes across all message roles, contents, and names.
    pub total_bytes: usize,
    /// Target model profile.
    pub family: Profile,
    /// Sampling mode applied to each message field.
    pub mode: Mode,
    /// Always `"estimate"`.
    pub quality: &'static str,
    /// Stable chat scoring method identifier (`"tocolo-light-chat-v1"`).
    pub method: &'static str,
}

#[cfg(feature = "v3")]
impl Profile {
    /// Return the approximate chat template framing overhead for this profile.
    pub const fn chat_overhead(self) -> ChatOverhead {
        match ChatOverhead::for_profile_index(self.index()) {
            Some(overhead) => overhead,
            None => ChatOverhead {
                per_message: 3,
                per_name: 1,
                reply_primer: 3,
            },
        }
    }
}

#[cfg(feature = "v3")]
impl Estimator {
    /// Return the approximate chat template framing overhead for this estimator's profile.
    pub const fn chat_overhead(self) -> ChatOverhead {
        self.profile().chat_overhead()
    }

    /// Estimate total tokens for a sequence of chat messages including per-message
    /// role/turn framing overhead and reply primer, with zero heap allocations.
    pub fn chat_tokens<'a, I>(self, messages: I) -> u64
    where
        I: IntoIterator<Item = Message<'a>>,
    {
        self.chat_estimate(messages).tokens
    }

    /// Estimate tokens and framing breakdown for a sequence of chat messages.
    pub fn chat_estimate<'a, I>(self, messages: I) -> ChatEstimate
    where
        I: IntoIterator<Item = Message<'a>>,
    {
        let overhead = self.chat_overhead();
        let mut text_tokens = 0u64;
        let mut framing_tokens = 0u64;
        let mut total_bytes = 0usize;
        let mut message_count = 0usize;
        for msg in messages {
            message_count = message_count.saturating_add(1);
            framing_tokens = framing_tokens.saturating_add(u64::from(overhead.per_message));
            total_bytes = total_bytes
                .saturating_add(msg.role.len())
                .saturating_add(msg.content.len());
            text_tokens = text_tokens
                .saturating_add(self.tokens(msg.role))
                .saturating_add(self.tokens(msg.content));
            if let Some(name) = msg.name {
                framing_tokens = framing_tokens.saturating_add(u64::from(overhead.per_name));
                total_bytes = total_bytes.saturating_add(name.len());
                text_tokens = text_tokens.saturating_add(self.tokens(name));
            }
        }
        if message_count > 0 {
            framing_tokens = framing_tokens.saturating_add(u64::from(overhead.reply_primer));
        }
        ChatEstimate {
            tokens: text_tokens.saturating_add(framing_tokens),
            message_count,
            framing_tokens,
            total_bytes,
            family: self.profile(),
            mode: self.mode(),
            quality: "estimate",
            method: CHAT_METHOD,
        }
    }
}
