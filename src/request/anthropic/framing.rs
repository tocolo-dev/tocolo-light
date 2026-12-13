//! Family-specific Messages framing shared by direct, canonical and profiling paths.
//! Keep measured corrections separate from provider-documented prompt costs.
use super::ToolChoice;
use crate::request::{Role, add_tokens};
use crate::{Counter, Error};
use serde_json::Value;

/// Measured base frame overhead for a Claude model family.
pub(in crate::request) fn claude_base_overhead(counter: &Counter) -> u64 {
    match counter.engine.as_ref() {
        crate::Engine::ClaudeModern(tokenizer) => tokenizer.message_overhead(),
        _ => 7, // Validated by the legacy ctok vocabulary without loading it for media-only requests.
    }
}

// One inline image, optionally with text. Public
// Messages recordings have three extra tokens beyond the visible patches
// and the base frame. Keep this out of the standalone image formula and
// compound requests. See docs/studies/claude-messages.md.
pub(super) fn single_image_frame<T>(
    parts: &[T],
    is_image: impl Fn(&T) -> bool,
    is_text: impl Fn(&T) -> bool,
) -> u64 {
    // Splitting a caption or retaining empty text during trimming must
    // not make the same single image cheaper.
    let mut seen = false;
    for part in parts {
        if !seen && is_image(part) {
            seen = true;
        } else if !is_text(part) {
            return 0;
        }
    }
    if seen { 3 } else { 0 }
}

// Scope these measurements to the two shapes with independent receipts.
// A role boundary in a tool loop can be very different from plain dialogue.
pub(super) fn text_frames<T>(
    counter: &Counter,
    messages: &[T],
    no_tools_or_format: bool,
    no_system: bool,
    system_text: Option<&str>,
    is_plain: impl Fn(&T, Role) -> bool,
) -> (u64, u64) {
    let base = claude_base_overhead(counter);
    if no_tools_or_format {
        if let [msg] = messages
            && let Some(system) = system_text
            && !system.is_empty()
            && system.trim().len() == system.len()
            && is_plain(msg, Role::User)
            && (matches!(counter.engine.as_ref(), crate::Engine::ClaudeModern(_))
                || matches!(
                    counter.model().id.as_str(),
                    "claude-opus-4-6" | "claude-sonnet-4-6"
                ))
        {
            return (base + 1, 3);
        }
        if no_system
            && let [user, assistant, last] = messages
            && matches!(base, 6 | 8)
            && is_plain(user, Role::User)
            && is_plain(assistant, Role::Assistant)
            && is_plain(last, Role::User)
        {
            return (base, 2);
        }
    }
    (base, 3)
}

// A final assistant text continues the response already opened by the
// base frame. Restrict this inference to the Haiku 4.5 profile with public
// turn measurements. It does not imply that newer models accept prefill.
pub(super) fn continues_reply(
    counter: &Counter,
    previous_user: bool,
    assistant_text: bool,
) -> bool {
    previous_user
        && assistant_text
        && matches!(
            counter.model().id.as_str(),
            "claude-haiku-4-5" | "claude-haiku-4-5-20251001"
        )
}

// Python-style JSON separators for schemas and structured tool values. Let serde perform
// escaping so commas, colons and quotes inside user strings remain intact.
struct SchemaFormat;

impl serde_json::ser::Formatter for SchemaFormat {
    fn begin_array_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        self.begin_array_value(writer, first)
    }

    fn begin_object_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
    ) -> std::io::Result<()> {
        writer.write_all(b": ")
    }
}

pub(super) fn spaced_json(value: &Value) -> Result<String, Error> {
    let mut json = serde_json::Serializer::with_formatter(Vec::new(), SchemaFormat);
    serde::Serialize::serialize(value, &mut json).map_err(|e| Error::Invalid(e.to_string()))?;
    String::from_utf8(json.into_inner()).map_err(|e| Error::Invalid(e.to_string()))
}

// Generic estimate for unmatched calls and unmeasured tool shapes.
pub(in crate::request) fn serialized_tool_call(
    counter: &Counter,
    name: &str,
    arguments: &str,
) -> Result<u64, Error> {
    let mut tokens = 12;
    add_tokens(&mut tokens, counter.text_tokens(name)?)?;
    add_tokens(&mut tokens, counter.text_tokens(arguments)?)?;
    Ok(tokens)
}

pub(in crate::request) fn tool_body_tokens(
    counter: &Counter,
    name: &str,
    description: Option<&str>,
    schema: Option<&Value>,
) -> Result<u64, Error> {
    // Observed first-turn overhead, separate from the once-per-list tool
    // prompt. See the Messages study. The rendered definition is private.
    let mut tokens = if matches!(counter.engine.as_ref(), crate::Engine::ClaudeLegacy) {
        15
    } else {
        19
    };
    add_tokens(&mut tokens, counter.text_tokens(name)?)?;
    if let Some(description) = description.filter(|s| !s.is_empty()) {
        add_tokens(&mut tokens, 5)?;
        add_tokens(&mut tokens, counter.text_tokens(description)?)?;
    }
    if let Some(schema) = schema {
        add_tokens(&mut tokens, counter.text_tokens(&spaced_json(schema)?)?)?;
    }
    Ok(tokens)
}

// The serialized shape and body accounting agree for canonical and
// provider tools without examples. Tool choice and cache markers only
// affect the surrounding prompt, so profiles can reuse these weights.
pub(super) fn weighted_tools<T: serde::Serialize>(
    counter: &Counter,
    tools: &[T],
    weight: impl Fn(&T) -> Result<u64, Error>,
) -> Result<(u64, Vec<u64>), Error> {
    crate::request::memoized_count_with_weights(counter, "anthropic_tools_w", tools, || {
        let mut total = 0;
        let mut weights = Vec::with_capacity(tools.len());
        for tool in tools {
            let w = weight(tool)?;
            add_tokens(&mut total, w)?;
            weights.push(w);
        }
        Ok((total, weights))
    })
}

// Anthropic's "Tool use system prompt tokens" table, checked 2026-12-12:
// https://platform.claude.com/docs/en/about-claude/pricing#tool-use
// Return the common tool prompt and the selection-dependent extra separately.
// Changing tool_choice preserves cached tools and system blocks.
// https://platform.claude.com/docs/en/build-with-claude/prompt-caching#what-invalidates-the-cache
pub(super) fn tool_prompt_tokens(
    counter: &Counter,
    choice: Option<&ToolChoice>,
    warnings: &mut Vec<String>,
) -> Result<(u64, u64), Error> {
    let model = counter.model().id.as_str();
    let forced = choice.is_some_and(ToolChoice::forced);
    if forced
        && matches!(
            model,
            "claude-opus-5-5" | "claude-sonnet-5-5" | "claude-fable-5-1" | "claude-fable-5-2"
        )
    {
        return Err(Error::Unsupported(format!(
            "{model} does not support forced tool use"
        )));
    }
    let (automatic, required) = match model {
        "claude-opus-4-1" | "claude-sonnet-4-20250514" => (313, 315),
        "claude-haiku-4-5"
        | "claude-haiku-4-5-20251001"
        | "claude-sonnet-4-5"
        | "claude-sonnet-4-5-20250929"
        | "claude-opus-4-5"
        | "claude-opus-4-5-20251101" => (496, 588),
        "claude-opus-4-6" | "claude-sonnet-4-6" => (497, 589),
        "claude-opus-4-7" => (675, 804),
        "claude-opus-4-8" => (290, 410),
        "claude-sonnet-5" => (354, 474),
        "claude-opus-5" | "claude-haiku-5-5" => (286, 406),
        "claude-opus-5-5" | "claude-sonnet-5-5" => return Ok((286, 0)),
        _ => {
            // Retain the previous estimate for models absent from the table.
            warnings.push("anthropic_tool_prompt_unpublished".into());
            return Ok((313, 0));
        }
    };
    let mut selection = if forced { required - automatic } else { 0 };
    // The selected name is rendered once outside the list on measured 4.x
    // requests. Don't transfer that adjustment to unverified 5.x layouts.
    if let Some(ToolChoice::Tool { name, .. }) = choice
        && (model.starts_with("claude-sonnet-4-")
            || model.starts_with("claude-haiku-4-")
            || model.starts_with("claude-opus-4-"))
    {
        add_tokens(&mut selection, 2)?;
        add_tokens(&mut selection, counter.text_tokens(name)?)?;
    }
    Ok((automatic, selection))
}

// Bound the extra indentation before allocating a pretty-printed schema.
// At most 4,096 values and 32 levels add less than 550 KiB over compact
// JSON, even for arrays of tiny entries nested inside a long prefix.
fn within_pretty_limits(value: &Value, levels: u8, remaining: &mut usize) -> bool {
    if levels == 0 || *remaining == 0 {
        return false;
    }
    *remaining -= 1;
    match value {
        Value::Object(map) => map
            .values()
            .all(|v| within_pretty_limits(v, levels - 1, remaining)),
        Value::Array(list) => list
            .iter()
            .all(|v| within_pretty_limits(v, levels - 1, remaining)),
        _ => true,
    }
}

// Only the standard two-field wrapper with an object schema has receipts.
// Keep extensions in the ordinary compact count instead of discarding them.
pub(super) fn measured_schema(format: &Value) -> Option<&Value> {
    if format.as_object()?.len() != 2 || format.get("type")?.as_str()? != "json_schema" {
        return None;
    }
    let schema = format.get("schema")?;
    let mut remaining = 4096;
    (schema.get("type")?.as_str()? == "object" && within_pretty_limits(schema, 32, &mut remaining))
        .then_some(schema)
}

pub(super) fn count_response_format(
    counter: &Counter,
    format: Option<&Value>,
    warnings: &mut Vec<String>,
) -> Result<u64, Error> {
    let Some(format) = format else {
        return Ok(0);
    };
    if format.get("type").and_then(Value::as_str) != Some("json_schema")
        || !format.get("schema").is_some_and(Value::is_object)
    {
        warnings.push("anthropic_structured_output_instructions_not_counted".into());
        return crate::request::memoized_schema_tokens(counter, format);
    }
    warnings.push("anthropic_structured_output_instructions_estimated".into());
    // The visible schema and a private instruction prompt are charged once.
    // See docs/studies/claude-tool-history.md for the measured profiles.
    let overhead = match counter.model().id.as_str() {
        m if super::is_claude_45_or_46(m) => Some(81),
        "claude-opus-5" | "claude-opus-5-5" | "claude-sonnet-5-5" => Some(120),
        _ => None,
    };
    if let Some(frame) = overhead
        && let Some(schema) = measured_schema(format)
    {
        let mut tokens = crate::request::memoized_count_serde(
            counter,
            "anthropic_pretty_schema",
            schema,
            || {
                let text = serde_json::to_string_pretty(schema)
                    .map_err(|e| Error::Invalid(e.to_string()))?;
                counter.text_tokens(&text)
            },
        )?;
        add_tokens(&mut tokens, frame)?;
        return Ok(tokens);
    }
    let mut tokens = crate::request::memoized_schema_tokens(counter, format)?;
    add_tokens(&mut tokens, 140)?;
    Ok(tokens)
}
