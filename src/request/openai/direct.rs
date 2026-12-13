//! Narrow estimates for recorded direct requests. See docs/studies/openai-requests.md.
//! Inspect wire fields before accepting a shape. Canonicalization loses file types,
//! template options and the distinction between a call result and ordinary text.
use super::*;
use std::collections::BTreeSet;

#[derive(Default)]
pub(super) struct Frame {
    pub tool: Option<ToolFrame>,
    pub schema: Option<(String, String)>,
}

pub(super) enum ToolFrame {
    Function {
        declaration: Option<String>,
        chat: bool,
    },
    Computer,
}

pub(super) fn target<'a>(counter: &'a Counter, wire: Option<&str>) -> Option<&'a str> {
    let id = counter.requested_id();
    (counter.model.provider == "openai" && id == counter.model.id && wire.is_none_or(|s| s == id))
        .then_some(id)
}

fn fields(value: &Value, allowed: &[&str]) -> bool {
    value
        .as_object()
        .is_some_and(|map| map.keys().all(|k| allowed.contains(&k.as_str())))
}

fn reasoning(v: &Value, efforts: &[&str]) -> bool {
    fields(v, &["effort", "context"])
        && v.get("context").is_none_or(|s| s == "all_turns")
        && v.get("effort")
            .is_none_or(|s| s.as_str().is_some_and(|e| efforts.contains(&e)))
}

// A compaction threshold configures a future pass. It does not carry the
// contents of a prior turn. Never infer how many tokens a pass would remove.
fn compaction(v: &Value) -> bool {
    matches!(v.as_array().map(Vec::as_slice), Some([item])
        if fields(item, &["type", "compact_threshold"]) && item["type"] == "compaction"
            && item.get("compact_threshold").is_none_or(|x| x.as_u64().is_some_and(|n| n > 0)))
}

fn text_item(item: &ResponsesItem) -> bool {
    match item {
        ResponsesItem::Message { role, content } => match content {
            ResponsesContent::Text(s) => !s.is_empty(),
            ResponsesContent::Parts(parts) => {
                !parts.is_empty()
                    && parts.iter().all(|part| match part {
                        ResponsesPart::InputText { text } => {
                            role != "assistant" && !text.is_empty()
                        }
                        ResponsesPart::OutputText { text } => {
                            role == "assistant" && !text.is_empty()
                        }
                        _ => false,
                    })
            }
        },
        ResponsesItem::FunctionCall { .. } => true,
        ResponsesItem::FunctionCallOutput { output, kind, .. } => {
            kind == "function_call_output" && matches!(output, ResponsesToolOutput::Text(_))
        }
    }
}

pub(super) fn responses(
    counter: &Counter,
    wire: &ResponsesRequest,
    req: &Request,
) -> Option<Frame> {
    let id = target(counter, wire.model.as_deref())?;
    // The measured PDF estimates use the same two-token response
    // primer as a direct single user text. Preserve the ordinary fallback
    // for other request shapes.
    if super::pdf::patch_model(id)
        && wire.instructions.is_none()
        && wire.tools.is_empty()
        && wire.text.is_none()
        && wire.template_options.is_empty()
        && let [message] = req.messages.as_slice()
        && message.role == Role::User
        && message
            .content
            .iter()
            .any(|p| matches!(p, ContentPart::PdfBytes { .. }))
        && message
            .content
            .iter()
            .all(|p| matches!(p, ContentPart::PdfBytes { .. } | ContentPart::Text { .. }))
    {
        return Some(Frame::default());
    }
    if wire.instructions.as_ref().is_some_and(String::is_empty)
        || !req.messages.iter().any(|m| m.role == Role::User)
        || match &wire.input {
            ResponsesInput::Text(text) => text.is_empty(),
            ResponsesInput::Items(items) => !items.iter().all(text_item),
        }
    {
        return None;
    }
    let one = req.messages.len() == 1 && req.messages[0].content.len() == 1;
    let opts = &wire.template_options;
    // Keep the separately measured single-user rule, including requests
    // with generation controls outside the multi-turn study. A context
    // management setting alone supplies no earlier turns. See route-framing.md.
    if one
        && wire.instructions.is_none()
        && wire.tools.is_empty()
        && wire.text.is_none()
        && matches!(
            id,
            "gpt-5" | "gpt-5-mini" | "gpt-5-nano" | "gpt-5.4" | "gpt-5.6-luna" | "o3" | "o3-pro"
        )
        && opts.iter().all(|(key, value)| match key.as_str() {
            "reasoning" => matches!(
                value.get("effort").and_then(Value::as_str),
                Some("none" | "low")
            ),
            "context_management" => compaction(value),
            _ => false,
        })
    {
        return Some(Frame::default());
    }
    let generation = id.strip_prefix("gpt-")?.split(['.', '-']).next()?;
    if !matches!(generation, "5" | "6")
        || id.contains("-codex")
        || !matches!(
            counter.model.backend,
            Backend::O200kBase | Backend::MeasuredO200k
        )
    {
        return None;
    }
    match (wire.tools.as_slice(), &wire.text) {
        ([], None) => {
            let plain = req.messages.iter().all(|m| {
                matches!(m.role, Role::User | Role::Assistant | Role::System)
                    && m.tool_calls.is_empty()
            });
            let supported = opts
                .iter()
                .all(|(k, v)| k == "reasoning" && reasoning(v, &["none", "low", "medium"]));
            (plain && supported).then(Frame::default)
        }
        ([], Some(config))
            if one && opts.is_empty() && matches!(id, "gpt-5.6-luna" | "gpt-5.4-nano") =>
        {
            Some(Frame {
                schema: Some(schema(config.format.as_ref()?)?),
                ..Frame::default()
            })
        }
        ([tool], config) if req.messages[0].role == Role::User && tool["type"] == "function" => {
            if !matches!(
                id,
                "gpt-5"
                    | "gpt-5.4"
                    | "gpt-5.4-nano"
                    | "gpt-5.6"
                    | "gpt-5.6-luna"
                    | "gpt-6-luna"
                    | "gpt-6.1-sol"
            ) || !regular_function(tool)
                || !opts.iter().all(|(k, v)| match k.as_str() {
                    "reasoning" => reasoning(v, &["none"]),
                    "tool_choice" => {
                        v == "required"
                            || v == "none"
                            || (fields(v, &["type", "name"])
                                && v["type"] == "function"
                                && v["name"] == tool["name"])
                    }
                    _ => false,
                })
            {
                return None;
            }
            let mut frame = function(req, Some(tool))?;
            if let Some(config) = config {
                // Two independent declarations can share a single prompt
                // frame. Only the initial instructed turn has controls for
                // the combination, with one non-strict client function.
                if !one
                    || id != "gpt-5.6-luna"
                    || !opts.is_empty()
                    || wire.instructions.is_none()
                    || tool["strict"] != false
                    || !matches!(&wire.input, ResponsesInput::Items(items)
                    if matches!(items.as_slice(), [ResponsesItem::Message {
                        content: ResponsesContent::Text(_), ..
                    }]))
                {
                    return None;
                }
                frame.schema = Some(schema(config.format.as_ref()?)?);
            }
            Some(frame)
        }
        (_, None) if one && matches!(id, "gpt-5.4-mini" | "gpt-5.5") => initial_computer(wire)
            .then_some(Frame {
                tool: Some(ToolFrame::Computer),
                ..Frame::default()
            }),
        _ => None,
    }
}

fn regular_function(tool: &Value) -> bool {
    tool["type"] == "function"
        && fields(
            tool,
            &["type", "name", "description", "parameters", "strict"],
        )
        && tool.get("strict").is_none_or(Value::is_boolean)
}

fn bare_computer(tool: &Value) -> bool {
    tool["type"] == "computer" && fields(tool, &["type"])
}

// In the mixed examples the client functions keep their own declaration cost.
// Exclude discovery, extra built-ins, and action history.
fn initial_computer(wire: &ResponsesRequest) -> bool {
    if let ResponsesInput::Items(items) = &wire.input
        && !matches!(
            items.as_slice(),
            [ResponsesItem::Message {
                content: ResponsesContent::Text(_),
                ..
            }]
        )
    {
        return false;
    }
    let companion = |tool: &Value| {
        let p = &tool["parameters"];
        regular_function(tool)
            && tool["name"] != "computer"
            && fields(
                p,
                &["type", "properties", "required", "additionalProperties"],
            )
            && p["type"] == "object"
            && p["additionalProperties"] == false
            && p["properties"].as_object().is_some_and(|props| {
                props.values().all(|v| {
                    fields(v, &["type", "description"])
                        && matches!(
                            v["type"].as_str(),
                            Some("number" | "integer" | "boolean" | "string")
                        )
                })
            })
    };
    wire.tools.len() <= 3
        && wire.tools.iter().filter(|t| bare_computer(t)).count() == 1
        && wire.tools.iter().all(|t| bare_computer(t) || companion(t))
        && wire.template_options.iter().all(|(k, v)| match k.as_str() {
            "tool_choice" => {
                v == "required"
                    || bare_computer(v)
                    || (fields(v, &["type", "mode", "tools"])
                        && v["type"] == "allowed_tools"
                        && v["mode"] == "required"
                        && v["tools"]
                            .as_array()
                            .is_some_and(|list| list.iter().any(bare_computer)))
            }
            "reasoning" => reasoning(v, &["none"]),
            "context_management" => compaction(v),
            _ => false,
        })
}

// A client may follow an adjacent matched call/result with a user turn
// carrying an image. Count the image separately from its neighboring text.
fn result_image(parts: &[ChatPart]) -> bool {
    matches!(parts, [ChatPart::Text { text }, ChatPart::ImageUrl { image_url }, tail @ ..]
        if !text.is_empty() && image_url.detail == Detail::Auto
            && (tail.is_empty() || matches!(tail, [ChatPart::Text { text }] if !text.is_empty())))
}

fn chat_message(m: &ChatMessage, allow_image: bool) -> bool {
    m.name.is_none()
        && m.role != "function"
        && m.function_call.is_none()
        && m.reasoning_content.is_none()
        && m.tool_calls
            .iter()
            .all(|t| t.kind.as_deref() == Some("function"))
        && match &m.content {
            Some(ChatContent::Parts(parts)) => {
                m.role != "tool"
                    && !parts.is_empty()
                    && ((allow_image && result_image(parts))
                        || parts
                            .iter()
                            .all(|part| matches!(part, ChatPart::Text{text} if !text.is_empty())))
            }
            Some(ChatContent::Text(s)) => !s.is_empty() || !m.tool_calls.is_empty(),
            None => !m.tool_calls.is_empty(),
        }
}

pub(super) fn chat(counter: &Counter, wire: &ChatRequest, req: &Request) -> Option<Frame> {
    let id = target(counter, wire.model.as_deref())?;
    let (last, prior) = wire.messages.split_last()?;
    let allow_image = matches!(id, "gpt-5-mini" | "gpt-6.1-terra")
        && !wire.tools.is_empty()
        && last.role == "user"
        && matches!(prior, [_, _, result] if result.role == "tool");
    if !wire.functions.is_empty()
        || wire.response_format.is_some()
        || req.messages.first()?.role != Role::User
        || !prior.iter().all(|m| chat_message(m, false))
        || !chat_message(last, allow_image)
        || !wire.template_options.iter().all(|(k, v)| match k.as_str() {
            "reasoning_effort" => v == "none",
            "tool_choice" => !wire.tools.is_empty() && v == "required",
            _ => false,
        })
    {
        return None;
    }
    if !req.tools.is_empty() {
        return match id {
            "gpt-5-mini" | "gpt-5.4" | "gpt-5.4-nano" | "gpt-6.1-terra" => function(req, None),
            _ => None,
        };
    }
    let plain = req.messages.iter().all(|m| {
        matches!(m.role, Role::User | Role::Assistant)
            && m.tool_calls.is_empty()
            && m.tool_call_id.is_none()
    });
    let supported = match id {
        "gpt-5.6-luna" => req.messages.iter().any(|m| m.role == Role::Assistant),
        "gpt-5.4-nano" => req.messages.len() == 1 && req.messages[0].content.len() == 1,
        "gpt-6.1-terra" => req.messages.len() == 1 && req.messages[0].content.len() > 1,
        _ => false,
    };
    (supported && plain).then(Frame::default)
}

// Keep the required array's ordering. JSON maps in the adapter may have been
// sorted, and the order of closing delimiters can change the BPE token count.
fn schema(format: &Value) -> Option<(String, String)> {
    if !fields(format, &["type", "name", "schema", "strict"])
        || format["type"] != "json_schema"
        || format["strict"] != true
        || format["schema"]["type"] != "object"
    {
        return None;
    }
    let name = format["name"].as_str()?.to_owned();
    if !valid_name(&name) {
        return None;
    }
    let mut body = String::new();
    emit_schema(&format["schema"], &mut body, 0)?;
    Some((name, body))
}

fn emit_schema(v: &Value, out: &mut String, depth: usize) -> Option<()> {
    let kind = v["type"].as_str()?;
    out.push_str(r#"{"type":"#);
    out.push_str(&v["type"].to_string());
    match kind {
        "object"
            if depth <= 1
                && fields(
                    v,
                    &["type", "properties", "additionalProperties", "required"],
                )
                && v["additionalProperties"] == false =>
        {
            let props = v["properties"].as_object()?;
            let keys = v["required"].as_array()?;
            if props.is_empty() || props.len() != keys.len() {
                return None;
            }
            let mut visited = BTreeSet::new();
            out.push_str(r#","properties":{"#);
            for (i, key) in keys.iter().enumerate() {
                let name = key.as_str()?;
                if !visited.insert(name) {
                    return None;
                }
                if i != 0 {
                    out.push(',');
                }
                out.push_str(&key.to_string());
                out.push(':');
                emit_schema(props.get(name)?, out, depth + 1)?;
            }
            out.push('}');
        }
        "string" if fields(v, &["type", "enum"]) => {
            if let Some(values) = v.get("enum") {
                let items = values.as_array()?;
                if items.is_empty() || !items.iter().all(Value::is_string) {
                    return None;
                }
                out.push_str(r#","enum":"#);
                out.push_str(&values.to_string());
            }
        }
        "integer" | "number" | "boolean" if fields(v, &["type"]) => {}
        _ => return None,
    }
    out.push('}');
    Some(())
}

fn valid_name(s: &str) -> bool {
    (1..=64).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

fn comment(out: &mut String, desc: &str) -> Option<()> {
    if desc.trim().is_empty() || desc.contains(['\r', '\n']) {
        return None;
    }
    out.push_str("// ");
    out.push_str(desc);
    out.push('\n');
    Some(())
}

// Count the namespace in one pass. Punctuation next to the comments and
// type declarations may merge, so adding up isolated field counts is lossy.
fn function(req: &Request, responses_tool: Option<&Value>) -> Option<Frame> {
    use std::fmt::Write;
    let chat = responses_tool.is_none();
    let [tool] = req.tools.as_slice() else {
        return None;
    };
    if !valid_name(&tool.name) || !serial_history(&req.messages, &tool.name) {
        return None;
    }
    let p = tool.parameters.as_ref()?;
    if !fields(
        p,
        &[
            "type",
            "properties",
            "required",
            "additionalProperties",
            "strict",
        ],
    ) || p["type"] != "object"
        || p["additionalProperties"] != false
        || p.get("strict").is_some_and(|v| v != true)
    {
        return None;
    }
    let props = p["properties"].as_object()?;
    let mut required = BTreeSet::new();
    if let Some(keys) = p.get("required") {
        for key in keys.as_array()? {
            let key = key.as_str()?;
            if !props.contains_key(key) || !required.insert(key) {
                return None;
            }
        }
    }
    if responses_tool.is_some_and(|t| t["strict"] == true) && required.len() != props.len() {
        return None;
    }
    let mut described = true;
    let mut declaration = String::from("namespace functions {\n\n");
    if let Some(desc) = tool.description.as_deref().filter(|d| !d.is_empty()) {
        comment(&mut declaration, desc)?;
    } else if !chat {
        return None;
    }
    write!(declaration, "type {} = (", tool.name).ok()?;
    if !props.is_empty() {
        declaration.push_str("_: {\n");
        for (name, prop) in props {
            if !valid_name(name) || !fields(prop, &["type", "description", "items"]) {
                return None;
            }
            if let Some(desc) = prop.get("description") {
                comment(&mut declaration, desc.as_str()?)?;
            } else {
                described = false;
            }
            let ty = match (prop["type"].as_str()?, prop.get("items")) {
                ("integer" | "number", None) => "number",
                (t @ ("string" | "boolean"), None) => t,
                ("array", Some(items))
                    if !chat && fields(items, &["type"]) && items["type"] == "string" =>
                {
                    "string[]"
                }
                _ => return None,
            };
            let mark = if required.contains(name.as_str()) {
                ""
            } else {
                "?"
            };
            writeln!(declaration, "{name}{mark}: {ty},").ok()?;
        }
        declaration.push('}');
    }
    declaration.push_str(") => any;\n\n} // namespace functions");
    // Only closed, strict Responses tools have evidence for retaining the
    // old declaration charge when parameter descriptions are absent.
    if !described && responses_tool.is_some_and(|t| t["strict"] != true) {
        return None;
    }
    let declaration = (chat || described).then_some(declaration);
    Some(Frame {
        tool: Some(ToolFrame::Function { declaration, chat }),
        ..Frame::default()
    })
}

// A call ID links adjacent records. Treating it as prompt text on either
// side can move the estimate by dozens of tokens for the same conversation.
fn serial_history(messages: &[Message], name: &str) -> bool {
    let mut seen = BTreeSet::new();
    let mut iter = messages.iter();
    let mut assistant_text = false;
    while let Some(m) = iter.next() {
        if m.tool_call_id.is_some() {
            return false;
        }
        if m.tool_calls.is_empty() {
            if !matches!(m.role, Role::User | Role::System | Role::Assistant) {
                return false;
            }
            assistant_text = m.role == Role::Assistant;
            continue;
        }
        let [call] = m.tool_calls.as_slice() else {
            return false;
        };
        let Some(id) = call.id.as_deref() else {
            return false;
        };
        let Some(result) = iter.next() else {
            return false;
        };
        if assistant_text
            || m.role != Role::Assistant
            || !m
                .content
                .iter()
                .all(|part| matches!(part, ContentPart::Text{text} if text.is_empty()))
            || call.name != name
            || id.trim().is_empty()
            || !seen.insert(id)
            || result.role != Role::Tool
            || result.tool_call_id.as_deref() != Some(id)
            || !result.tool_calls.is_empty()
            || !matches!(result.content.as_slice(), [ContentPart::Text { .. }])
        {
            return false;
        }
    }
    messages.len() == 1 || !seen.is_empty()
}
