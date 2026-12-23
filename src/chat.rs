//! Zero-allocation chat message list token estimation.
//!
//! Sums per-message role/content/name text token estimates plus documented
//! per-family chat-template framing overhead (`per_message`, `per_name`,
//! `reply_primer`). Excludes hidden provider system prompts, tool schemas,
//! and multimodal attachments (see [`crate::media`] for media parts).

#[cfg(any(feature = "v3", feature = "universal-only"))]
use crate::v3::{Estimator, Mode, Profile};

/// Scoring method identifier for chat message list estimates.
pub const CHAT_METHOD: &str = "tocolo-light-chat-v1";

/// Scoring method identifier for tool / function schema declaration estimates.
pub const TOOL_METHOD: &str = "tocolo-light-tools-v1";

/// Approximate framing overhead added when declaring tool / function definitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ToolOverhead {
    /// One-time base wrapper tokens added when at least one tool is declared.
    pub base: u32,
    /// Fixed wrapper tokens added per tool definition.
    pub per_tool: u32,
}

impl ToolOverhead {
    /// Return approximate tool-declaration framing overhead for a profile index (`0..=26`).
    pub const fn for_profile_index(index: u8) -> Option<Self> {
        let (base, per_tool) = match index {
            // o200k, cl100k, qwen3/3.5/4, deepseek, kimi, glm5/4, grok/early, minimax, command-a/+, universal
            0 | 1 | 9 | 10 | 11 | 12 | 15 | 16 | 17 | 18 | 19 | 20 | 22 | 23 | 26 => (12, 8),
            // claude-legacy, claude-modern, llama3, llama4
            2 | 3 | 7 | 8 => (16, 10),
            // gemma3, gemma4, gemini4, gemma2
            4 | 5 | 6 | 24 => (10, 7),
            // mistral-legacy, mistral, mistral-large, mistral-small-3.1
            13 | 14 | 21 | 25 => (8, 6),
            _ => return None,
        };
        Some(Self { base, per_tool })
    }
}

/// A tool / function declaration passed to an LLM API.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tool<'a> {
    /// Tool / function name (e.g., `"get_weather"`).
    pub name: &'a str,
    /// Natural-language description shown to the model.
    pub description: &'a str,
    /// JSON Schema string describing parameters (empty if no parameters).
    pub parameters_json: &'a str,
}

impl<'a> Tool<'a> {
    /// Create a tool declaration from name, description, and JSON Schema string.
    pub const fn new(name: &'a str, description: &'a str, parameters_json: &'a str) -> Self {
        Self {
            name,
            description,
            parameters_json,
        }
    }
}

/// Sliding-window eviction plan produced by `Estimator::fit_messages`.
///
/// Keeps `messages[..kept_leading]` pinned at the front and keeps the newest
/// suffix `messages[drop_end..]`, dropping `messages[drop_start..drop_end]` so
/// the combined chat token estimate fits within `max_tokens`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FitPlan {
    /// Number of leading pinned messages retained (`<= keep_leading`).
    pub kept_leading: usize,
    /// Start index of the dropped middle span (equals `kept_leading`).
    pub drop_start: usize,
    /// Exclusive end index of the dropped middle span.
    pub drop_end: usize,
    /// Number of dropped middle messages (`drop_end - drop_start`).
    pub dropped_count: usize,
    /// Total messages retained (`kept_leading + (messages.len() - drop_end)`).
    pub kept_count: usize,
    /// Estimated total chat tokens of the retained messages (including framing + reply primer).
    pub total_tokens: u64,
}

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
#[cfg(any(feature = "v3", feature = "universal-only"))]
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

#[cfg(any(feature = "v3", feature = "universal-only"))]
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

    /// Return the approximate tool-declaration framing overhead for this profile.
    pub const fn tool_overhead(self) -> ToolOverhead {
        match ToolOverhead::for_profile_index(self.index()) {
            Some(overhead) => overhead,
            None => ToolOverhead {
                base: 12,
                per_tool: 8,
            },
        }
    }
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
impl Estimator {
    /// Return the approximate chat template framing overhead for this estimator's profile.
    pub const fn chat_overhead(self) -> ChatOverhead {
        self.profile().chat_overhead()
    }

    /// Return the approximate tool-declaration framing overhead for this estimator's profile.
    pub const fn tool_overhead(self) -> ToolOverhead {
        self.profile().tool_overhead()
    }

    /// Estimate total tokens for a sequence of [`Tool`] declarations (name,
    /// description, JSON Schema parameters, plus provider framing overhead) with
    /// zero heap allocations. Returns `0` for an empty tool list.
    pub fn tools_tokens<'a, I>(self, tools: I) -> u64
    where
        I: IntoIterator<Item = Tool<'a>>,
    {
        let oh = self.tool_overhead();
        let mut total = 0u64;
        let mut count = 0usize;
        for tool in tools {
            count = count.saturating_add(1);
            total = total
                .saturating_add(u64::from(oh.per_tool))
                .saturating_add(self.tokens(tool.name))
                .saturating_add(self.tokens(tool.description))
                .saturating_add(self.tokens(tool.parameters_json));
        }
        if count > 0 {
            total = total.saturating_add(u64::from(oh.base));
        }
        total
    }

    /// Compute an O(N) single-pass sliding-window eviction plan for `messages`
    /// that keeps up to `keep_leading` leading messages (e.g. pinned system
    /// instructions) and retains as many newest trailing messages as fit within
    /// `max_tokens`. Zero heap allocations.
    ///
    /// If a required leading message is too large, the plan can keep fewer
    /// leading messages and no suffix. Even when all leading messages fit,
    /// the newest message can be dropped. Check both `kept_leading` and
    /// `drop_end` before applying the plan. Account for tools and media
    /// separately and preserve complete tool-call exchanges.
    pub fn fit_messages(
        self,
        messages: &[Message<'_>],
        max_tokens: u64,
        keep_leading: usize,
    ) -> FitPlan {
        let n = messages.len();
        if n == 0 {
            return FitPlan {
                kept_leading: 0,
                drop_start: 0,
                drop_end: 0,
                dropped_count: 0,
                kept_count: 0,
                total_tokens: 0,
            };
        }
        let oh = self.chat_overhead();
        let msg_cost = |m: &Message<'_>| -> u64 {
            let mut c = u64::from(oh.per_message)
                .saturating_add(self.tokens(m.role))
                .saturating_add(self.tokens(m.content));
            if let Some(name) = m.name {
                c = c
                    .saturating_add(u64::from(oh.per_name))
                    .saturating_add(self.tokens(name));
            }
            c
        };
        let pinned = keep_leading.min(n);
        let primer = u64::from(oh.reply_primer);
        let mut total = 0u64;
        let mut kept_leading = 0usize;
        for m in &messages[..pinned] {
            let cost = msg_cost(m);
            let base = if kept_leading == 0 { primer } else { total };
            let Some(next) = base.checked_add(cost) else {
                break;
            };
            if next > max_tokens {
                break;
            }
            total = next;
            kept_leading += 1;
        }
        // Only pull trailing turns if all requested leading pins fit (or keep_leading == 0).
        let mut drop_end = n;
        if kept_leading == pinned {
            let mut idx = n;
            while idx > pinned {
                idx -= 1;
                let cost = msg_cost(&messages[idx]);
                let base = if total == 0 { primer } else { total };
                let Some(next) = base.checked_add(cost) else {
                    break;
                };
                if next > max_tokens {
                    break;
                }
                total = next;
                drop_end = idx;
            }
        }
        let drop_start = kept_leading;
        let dropped_count = drop_end.saturating_sub(drop_start);
        FitPlan {
            kept_leading,
            drop_start,
            drop_end,
            dropped_count,
            kept_count: n - dropped_count,
            total_tokens: total,
        }
    }

    /// Unified one-call API request estimator combining chat messages, tool
    /// declarations, and optional metadata-only multimodal parts with zero heap
    /// allocations.
    pub fn request_tokens<'a, M, T, P>(
        self,
        messages: M,
        tools: T,
        media_profile: Option<crate::media::Profile>,
        media_parts: P,
    ) -> Result<u64, crate::media::Error>
    where
        M: IntoIterator<Item = Message<'a>>,
        T: IntoIterator<Item = Tool<'a>>,
        P: IntoIterator<Item = crate::media::Part>,
    {
        let mut total = self
            .chat_tokens(messages)
            .saturating_add(self.tools_tokens(tools));
        let mut parts_iter = media_parts.into_iter();
        if let Some(first) = parts_iter.next() {
            let mp = media_profile.ok_or(crate::media::Error::Unsupported)?;
            let mut acc = mp.count(first)?;
            for part in parts_iter {
                acc = acc.plus(mp.count(part)?)?;
            }
            total = total
                .checked_add(acc.total()?)
                .ok_or(crate::media::Error::Overflow)?;
        }
        Ok(total)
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
