//! Direct hosted estimates. Keep the template, declarations, call links and
//! output format independent. Measurements and limits are in
//! docs/studies/openai-requests.md.
use super::*;
use std::collections::{BTreeSet, HashMap, HashSet};

#[derive(Clone, Copy)]
pub(super) enum Frame<'a> {
    Chat,
    Responses {
        wire: &'a ResponsesRequest,
        computer: bool,
    },
}

pub(super) fn target<'a>(counter: &'a Counter, wire: Option<&str>) -> Option<&'a str> {
    let id = counter.requested_id();
    (counter.model.provider == "openai" && id == counter.model.id && wire.is_none_or(|s| s == id))
        .then_some(id)
}

// Both adapters estimate the default template. Sending overrides adds the
// same options warning as the canonical path, even if the option is familiar.
fn standard(counter: &Counter, id: &str) -> bool {
    matches!(
        id.strip_prefix("gpt-")
            .and_then(|s| s.split(['.', '-']).next()),
        Some("5" | "6")
    ) && !id.contains("-codex")
        && matches!(
            counter.model.backend,
            Backend::O200kBase | Backend::MeasuredO200k
        )
}

pub(super) fn chat(counter: &Counter, wire: &ChatRequest) -> Option<Frame<'static>> {
    let id = target(counter, wire.model.as_deref())?;
    (standard(counter, id)
        && wire.functions.is_empty()
        && wire
            .messages
            .iter()
            .all(|m| m.role != "function" && m.function_call.is_none()))
    .then_some(Frame::Chat)
}

pub(super) fn responses<'a>(
    counter: &Counter,
    id: &str,
    wire: &'a ResponsesRequest,
    single_user: bool,
) -> Option<Frame<'a>> {
    // o3 has evidence only for plain user input.
    let o3 = matches!(id, "o3" | "o3-pro")
        && single_user
        && wire.template_options.iter().all(|(key, value)| {
            key == "reasoning" && matches!(value["effort"].as_str(), Some("low" | "none"))
        });
    if !o3 && !standard(counter, id) {
        return None;
    }
    let mut computers = wire.tools.iter().filter(|t| t["type"] == "computer");
    let computer = matches!(id, "gpt-5.4-mini" | "gpt-5.5")
        && computers.next().is_some_and(|t| fields(t, &["type"]))
        && computers.next().is_none();
    Some(Frame::Responses { wire, computer })
}

impl Frame<'_> {
    pub(super) fn computer(self) -> bool {
        matches!(self, Self::Responses { computer: true, .. })
    }

    pub(super) fn schema(self) -> Option<(String, String)> {
        let Self::Responses { wire, .. } = self else {
            return None;
        };
        schema(wire.text.as_ref()?.format.as_ref()?)
    }

    fn functions(self, tools: &[ToolDefinition]) -> &[ToolDefinition] {
        // Only the internal profile adapter appends a computer section.
        if self.computer()
            && let Some((_, functions)) = tools.split_last()
        {
            return functions;
        }
        tools
    }

    pub(super) fn tools(
        self,
        counter: &Counter,
        tools: &[ToolDefinition],
    ) -> Result<(u64, Vec<u64>), Error> {
        use crate::request::memoized_count_with_weights;
        let functions = self.functions(tools);
        match self {
            Self::Chat => memoized_count_with_weights(counter, "direct_chat", functions, || {
                self.count_tools(counter, functions, &[])
            }),
            Self::Responses { wire, computer } => {
                // Include strictness and the family-specific built-in decision.
                // Canonical declarations alone lose both.
                memoized_count_with_weights(
                    counter,
                    "direct_responses",
                    &(computer, &wire.tools),
                    || self.count_tools(counter, functions, &wire.tools),
                )
            }
        }
    }

    fn count_tools(
        self,
        counter: &Counter,
        functions: &[ToolDefinition],
        raw: &[Value],
    ) -> Result<(u64, Vec<u64>), Error> {
        let mut raw = raw.iter().filter(|t| t["type"] == "function");
        let mut weights = Vec::with_capacity(functions.len() + usize::from(self.computer()));
        let mut total = 0;
        if !functions.is_empty() {
            // Render one function at a time, subtracting the common namespace
            // from the marginal weight. This keeps declaration order irrelevant
            // and permits a complex sibling to use its own schema estimate.
            let namespace =
                counter.text_tokens("namespace functions {\n\n} // namespace functions")?;
            let mut rendered = false;
            for tool in functions {
                let weight = if let Some(body) = declaration(tool, raw.next()) {
                    rendered = true;
                    counter.text_tokens(&body)?.saturating_sub(namespace)
                } else {
                    count_single_tool_body(counter, tool)?
                };
                add_tokens(&mut total, weight)?;
                weights.push(weight);
            }
            let shared = match self {
                Self::Chat => 91 + namespace,
                Self::Responses { .. } if rendered => 9 + namespace,
                Self::Responses { .. } => 12,
            };
            add_tokens(&mut total, shared)?;
        }
        if self.computer() {
            add_tokens(&mut total, 811)?;
            weights.push(811);
        }
        Ok((total, weights))
    }

    // Only matched IDs are routing information. Keep ordinary serialized
    // accounting on both ends of an orphan, duplicate or undeclared call.
    pub(super) fn linked_messages(self, request: &Request) -> Vec<bool> {
        if request.tools.is_empty() || request.messages.iter().all(|m| m.tool_calls.is_empty()) {
            return Vec::new();
        }
        let names: HashSet<_> = self
            .functions(&request.tools)
            .iter()
            .map(|t| t.name.as_str())
            .collect();
        // An adjacent call and result supply the two occurrences. Any other
        // occurrence makes the link ambiguous.
        let mut occurrences = HashMap::new();
        for msg in &request.messages {
            for id in msg
                .tool_calls
                .iter()
                .filter_map(|c| c.id.as_deref())
                .chain(msg.tool_call_id.as_deref())
            {
                *occurrences.entry(id).or_insert(0usize) += 1;
            }
        }
        let mut linked = vec![false; request.messages.len()];
        for (i, pair) in request.messages.windows(2).enumerate() {
            let (msg, result) = (&pair[0], &pair[1]);
            if msg.role == Role::Assistant
                && msg.tool_call_id.is_none()
                && let [call] = msg.tool_calls.as_slice()
                && let Some(id) = call.id.as_deref()
                && !id.trim().is_empty()
                && occurrences.get(id) == Some(&2)
                && names.contains(call.name.as_str())
                && result.role == Role::Tool
                && result.tool_calls.is_empty()
                && result.tool_call_id.as_deref() == Some(id)
            {
                linked[i] = true;
                linked[i + 1] = true;
            }
        }
        linked
    }
}

fn fields(value: &Value, allowed: &[&str]) -> bool {
    value
        .as_object()
        .is_some_and(|map| map.keys().all(|k| allowed.contains(&k.as_str())))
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

fn regular_function(tool: &Value) -> bool {
    tool["type"] == "function"
        && fields(
            tool,
            &["type", "name", "description", "parameters", "strict"],
        )
        && tool.get("strict").is_none_or(Value::is_boolean)
}

fn declaration(tool: &ToolDefinition, responses_tool: Option<&Value>) -> Option<String> {
    use std::fmt::Write;
    let chat = responses_tool.is_none();
    if !valid_name(&tool.name) || responses_tool.is_some_and(|wire| !regular_function(wire)) {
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
    (chat || described).then_some(declaration)
}
