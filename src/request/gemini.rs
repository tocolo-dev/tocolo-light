//! Google Gen AI SDK `generateContent` request accounting (text, tools, schemas, inline media).
use crate::request::{
    ContentPart, CountBreakdown, Message, Request, RequestCount, Role, ToolCall, ToolDefinition,
    add_tokens, count_part, de_null_default, decode_base64_relaxed, strip_mime_params,
};
use crate::{Backend, Count, Counter, Detail, Error, Quality};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// Google Gemini `generateContent` JSON request payload.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiRequest {
    contents: Vec<Content>,
    #[serde(default, alias = "system_instruction")]
    system_instruction: Option<Content>,
    #[serde(default, deserialize_with = "de_null_default")]
    tools: Vec<Tool>,
    #[serde(default, alias = "generation_config")]
    generation_config: Option<Generation>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Content {
    role: Option<String>,
    parts: Vec<Part>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Part {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    function_call: Option<Call>,
    #[serde(default)]
    function_response: Option<Response>,
    #[serde(default)]
    inline_data: Option<Blob>,
    #[serde(default)]
    file_data: Option<Value>,
    #[serde(default)]
    #[allow(dead_code)]
    thought: Option<bool>,
    #[serde(default)]
    #[allow(dead_code)]
    thought_signature: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    video_metadata: Option<Value>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Blob {
    mime_type: String,
    data: String,
}

#[derive(Debug, Deserialize)]
struct Call {
    name: String,
    #[serde(default, deserialize_with = "de_null_default")]
    args: BTreeMap<String, Value>,
}

#[derive(Debug, Deserialize)]
struct Response {
    name: String,
    #[serde(default, deserialize_with = "de_null_default")]
    response: BTreeMap<String, Value>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Tool {
    #[serde(
        default,
        alias = "function_declarations",
        deserialize_with = "de_null_default"
    )]
    function_declarations: Vec<Declaration>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Declaration {
    name: String,
    description: Option<String>,
    parameters: Option<Schema>,
    #[serde(default, alias = "parameters_json_schema")]
    parameters_json_schema: Option<Value>,
    response: Option<Schema>,
    #[serde(default, alias = "response_json_schema")]
    response_json_schema: Option<Value>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Generation {
    #[serde(default, alias = "response_schema")]
    response_schema: Option<Schema>,
    #[serde(default, alias = "response_json_schema")]
    response_json_schema: Option<Value>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct Schema {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    description: Option<String>,
    #[serde(
        rename = "enum",
        default,
        deserialize_with = "de_null_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    values: Vec<Value>,
    #[serde(
        default,
        deserialize_with = "de_null_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    required: Vec<String>,
    #[serde(
        default,
        alias = "property_ordering",
        deserialize_with = "de_null_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    property_ordering: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    items: Option<Box<Schema>>,
    #[serde(
        default,
        deserialize_with = "de_null_default",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    properties: BTreeMap<String, Schema>,
    #[serde(
        default,
        alias = "any_of",
        deserialize_with = "de_null_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    any_of: Vec<Schema>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    example: Option<Value>,
}

// Every collected string is encoded independently in the upstream SDK.
fn object_strings<'a>(
    items: impl Iterator<Item = (&'a String, &'a Value)>,
    out: &mut Vec<&'a str>,
) {
    for (k, v) in items {
        out.push(k);
        value_strings(v, out);
    }
}

fn value_strings<'a>(v: &'a Value, out: &mut Vec<&'a str>) {
    match v {
        Value::String(s) => out.push(s),
        Value::Object(o) => object_strings(o.iter(), out),
        Value::Array(items) => {
            for v in items {
                value_strings(v, out);
            }
        }
        _ => {}
    }
}

impl Schema {
    fn strings<'a>(&'a self, out: &mut Vec<&'a str>) {
        out.extend(self.title.as_deref());
        out.extend(self.format.as_deref());
        out.extend(self.description.as_deref());
        for v in &self.values {
            value_strings(v, out);
        }
        out.extend(self.required.iter().map(String::as_str));
        out.extend(self.property_ordering.iter().map(String::as_str));
        if let Some(s) = &self.items {
            s.strings(out);
        }
        for (k, s) in &self.properties {
            out.push(k);
            s.strings(out);
        }
        for sub in &self.any_of {
            sub.strings(out);
        }
        if let Some(ex) = &self.example {
            value_strings(ex, out);
        }
    }
}

pub(crate) fn json_schema_strings<'a>(schema: &'a Value, out: &mut Vec<&'a str>) {
    let Some(obj) = schema.as_object() else {
        return;
    };
    for key in ["title", "format", "description"] {
        if let Some(s) = obj.get(key).and_then(Value::as_str) {
            out.push(s);
        }
    }
    if let Some(arr) = obj.get("enum").and_then(Value::as_array) {
        for v in arr {
            value_strings(v, out);
        }
    }
    for key in ["required", "propertyOrdering", "property_ordering"] {
        if let Some(arr) = obj.get(key).and_then(Value::as_array) {
            for s in arr.iter().filter_map(Value::as_str) {
                out.push(s);
            }
        }
    }
    if let Some(items) = obj.get("items") {
        json_schema_strings(items, out);
    }
    if let Some(props) = obj.get("properties").and_then(Value::as_object) {
        for (k, v) in props {
            out.push(k);
            json_schema_strings(v, out);
        }
    }
    for key in ["anyOf", "any_of", "oneOf", "allOf"] {
        if let Some(arr) = obj.get(key).and_then(Value::as_array) {
            for sub in arr {
                json_schema_strings(sub, out);
            }
        }
    }
    for defs_key in ["$defs", "definitions"] {
        if let Some(defs) = obj.get(defs_key).and_then(Value::as_object) {
            for (k, v) in defs {
                out.push(k);
                json_schema_strings(v, out);
            }
        }
    }
    if let Some(ex) = obj.get("example") {
        value_strings(ex, out);
    }
}

fn decode_inline_blob(blob: &Blob) -> Result<ContentPart, Error> {
    let bytes = decode_base64_relaxed(&blob.data)?;
    let mime = strip_mime_params(&blob.mime_type);
    if mime.starts_with("image/") {
        Ok(ContentPart::ImageBytes {
            data: bytes,
            detail: Detail::Auto,
        })
    } else if mime == "application/pdf" {
        Ok(ContentPart::PdfBytes { data: bytes })
    } else if matches!(
        mime.as_str(),
        "audio/wav"
            | "audio/x-wav"
            | "audio/mp3"
            | "audio/mpeg"
            | "audio/flac"
            | "audio/ogg"
            | "audio/opus"
    ) {
        Ok(ContentPart::AudioBytes { data: bytes })
    } else if mime.starts_with("text/") {
        let text = String::from_utf8(bytes)
            .map_err(|e| Error::Invalid(format!("non-UTF-8 text inlineData: {e}")))?;
        Ok(ContentPart::Text { text })
    } else {
        Err(Error::Unsupported(format!(
            "unsupported Gemini inlineData mimeType {}",
            blob.mime_type
        )))
    }
}

impl GeminiRequest {
    /// Convert this Google Gemini `generateContent` payload into a canonical [`Request`].
    pub fn to_canonical(&self) -> Result<Request, Error> {
        if self.contents.is_empty() {
            return Err(Error::Invalid("empty contents".into()));
        }
        let convert_content =
            |content: &Content| -> Result<(Vec<ContentPart>, Vec<ToolCall>), Error> {
                if content
                    .role
                    .as_deref()
                    .is_some_and(|r| !matches!(r, "user" | "model" | "system" | "function"))
                {
                    return Err(Error::Invalid("unknown Gemini role".into()));
                }
                let mut parts = Vec::new();
                let mut calls = Vec::new();
                for part in &content.parts {
                    let mut recognized = false;
                    if let Some(s) = part.text.as_deref() {
                        parts.push(ContentPart::Text { text: s.to_owned() });
                        recognized = true;
                    }
                    if let Some(c) = &part.function_call {
                        calls.push(ToolCall {
                            id: None,
                            name: c.name.clone(),
                            arguments: serde_json::to_string(&c.args).unwrap_or_default(),
                        });
                        recognized = true;
                    }
                    if let Some(r) = &part.function_response {
                        let mut strs = vec![r.name.as_str()];
                        object_strings(r.response.iter(), &mut strs);
                        for s in strs {
                            parts.push(ContentPart::Text { text: s.to_owned() });
                        }
                        recognized = true;
                    }
                    if let Some(blob) = &part.inline_data {
                        parts.push(decode_inline_blob(blob)?);
                        recognized = true;
                    }
                    if part.file_data.is_some() {
                        return Err(Error::Unsupported(
                            "Gemini fileData URIs cannot be fetched offline; pass inlineData bytes"
                                .into(),
                        ));
                    }
                    if part.thought_signature.is_some() {
                        recognized = true;
                    }
                    if !recognized {
                        return Err(Error::Invalid(
                        "Gemini part must contain text, functionCall, functionResponse, or inlineData"
                            .into(),
                    ));
                    }
                }
                Ok((parts, calls))
            };

        let system = match &self.system_instruction {
            Some(sys) => {
                let (mut parts, calls) = convert_content(sys)?;
                for call in calls {
                    parts.push(ContentPart::Text { text: call.name });
                    parts.push(ContentPart::Text {
                        text: call.arguments,
                    });
                }
                Some(parts)
            }
            None => None,
        };
        let mut messages = Vec::with_capacity(self.contents.len());
        for content in &self.contents {
            let role = match content.role.as_deref() {
                Some("model") => Role::Assistant,
                Some("system") => Role::System,
                Some("function") => Role::Tool,
                Some("user") | None => Role::User,
                Some(_) => return Err(Error::Invalid("unknown Gemini role".into())),
            };
            let (parts, calls) = convert_content(content)?;
            messages.push(Message {
                role,
                name: None,
                content: parts,
                tool_calls: calls,
                tool_call_id: None,
                reasoning_content: None,
            });
        }
        let mut tools = Vec::new();
        for f in self.tools.iter().flat_map(|t| &t.function_declarations) {
            let mut param_schemas: Vec<Value> = Vec::new();
            if let Some(s) = &f.parameters
                && let Ok(v) = serde_json::to_value(s)
            {
                param_schemas.push(v);
            }
            if let Some(v) = &f.parameters_json_schema {
                param_schemas.push(v.clone());
            }
            if let Some(s) = &f.response
                && let Ok(v) = serde_json::to_value(s)
            {
                param_schemas.push(v);
            }
            if let Some(v) = &f.response_json_schema {
                param_schemas.push(v.clone());
            }
            let parameters = match param_schemas.len() {
                0 => None,
                1 => param_schemas.into_iter().next(),
                _ => Some(serde_json::json!({ "allOf": param_schemas })),
            };
            tools.push(ToolDefinition {
                name: f.name.clone(),
                description: f.description.clone(),
                parameters,
            });
        }
        let response_format = self.generation_config.as_ref().and_then(|g| {
            g.response_json_schema.clone().or_else(|| {
                g.response_schema
                    .as_ref()
                    .and_then(|s| serde_json::to_value(s).ok())
            })
        });
        Ok(Request {
            system,
            messages,
            tools,
            response_format,
        })
    }
}

pub(crate) fn count_tool_call_tokens(
    counter: &Counter,
    call: &crate::request::ToolCall,
) -> Result<u64, Error> {
    let mut n = counter.text_tokens(&call.name)?;
    if let Ok(val) = serde_json::from_str::<Value>(&call.arguments) {
        let mut strs = Vec::new();
        value_strings(&val, &mut strs);
        for s in strs {
            n = n.saturating_add(counter.text_tokens(s)?);
        }
    } else {
        n = n.saturating_add(counter.text_tokens(&call.arguments)?);
    }
    Ok(n)
}

pub(crate) fn count_canonical(counter: &Counter, request: &Request) -> Result<RequestCount, Error> {
    if request.messages.is_empty() && request.system.is_none() {
        return Err(Error::Invalid("empty contents".into()));
    }
    let mut breakdown = CountBreakdown::default();
    let mut warnings = Vec::new();
    if let Some(system) = &request.system {
        for part in system {
            count_part(counter, part, &mut breakdown, &mut warnings)?;
        }
    }
    for msg in &request.messages {
        for part in &msg.content {
            count_part(counter, part, &mut breakdown, &mut warnings)?;
        }
        for call in &msg.tool_calls {
            breakdown.tools = breakdown
                .tools
                .checked_add(count_tool_call_tokens(counter, call)?)
                .ok_or_else(|| Error::Invalid("request token count exceeds u64".into()))?;
        }
        if let Some(reasoning) = &msg.reasoning_content {
            breakdown.text = breakdown
                .text
                .checked_add(counter.text_tokens(reasoning)?)
                .ok_or_else(|| Error::Invalid("request token count exceeds u64".into()))?;
        }
    }
    if !request.tools.is_empty() {
        let key_bytes = serde_json::to_vec(&request.tools).unwrap_or_default();
        add_tokens(
            &mut breakdown.tools,
            crate::request::memoized_count(counter, "gemini_tools", &key_bytes, || {
                let mut total = 0u64;
                for tool in &request.tools {
                    let mut strs = vec![tool.name.as_str()];
                    if let Some(desc) = tool.description.as_deref() {
                        strs.push(desc);
                    }
                    if let Some(params) = &tool.parameters {
                        json_schema_strings(params, &mut strs);
                    }
                    for s in strs {
                        add_tokens(&mut total, counter.text_tokens(s)?)?;
                    }
                }
                Ok(total)
            })?,
        )?;
    }
    if let Some(schema) = &request.response_format {
        let effective = schema
            .as_object()
            .filter(|o| o.get("type").and_then(Value::as_str) == Some("json_schema"))
            .and_then(|o| o.get("json_schema"))
            .and_then(|js| js.get("schema").or(Some(js)))
            .unwrap_or(schema);
        let mut strs = Vec::new();
        json_schema_strings(effective, &mut strs);
        for s in strs {
            add_tokens(&mut breakdown.response_format, counter.text_tokens(s)?)?;
        }
    }
    Ok(RequestCount {
        total: breakdown.checked_total()?,
        quality: Quality::Estimate,
        method: format!(
            "google_genai/local_count_d4c3c9ef/{}",
            counter.text_method()
        ),
        breakdown,
        cached_input_tokens: None,
        warnings,
    })
}

impl Counter {
    /// Count a Google Gen AI `generateContent` request with itemized breakdown.
    pub fn gemini_request_detailed(&self, request: &GeminiRequest) -> Result<RequestCount, Error> {
        if self.model.provider != "google" {
            return Err(Error::Unsupported(format!(
                "Google SDK request profile for {}",
                self.model.id
            )));
        }
        if self.model.backend == Backend::Reference
            && self.model.artifact.is_some()
            && matches!(self.engine.as_ref(), crate::Engine::Bpe(_))
        {
            return Err(Error::Artifact(
                "install the pinned Gemini SDK tokenizer".into(),
            ));
        }
        if request.contents.is_empty() {
            return Err(Error::Invalid("empty contents".into()));
        }
        let mut breakdown = CountBreakdown::default();
        let mut warnings = Vec::new();
        let mut text_items = Vec::new();
        let mut tool_items = Vec::new();
        let mut schema_items = Vec::new();

        for content in request
            .contents
            .iter()
            .chain(request.system_instruction.iter())
        {
            if content
                .role
                .as_deref()
                .is_some_and(|r| !matches!(r, "user" | "model" | "system" | "function"))
            {
                return Err(Error::Invalid("unknown Gemini role".into()));
            }
            for part in &content.parts {
                let mut recognized = false;
                if let Some(s) = part.text.as_deref() {
                    text_items.push(s);
                    recognized = true;
                }
                if let Some(c) = &part.function_call {
                    tool_items.push(c.name.as_str());
                    object_strings(c.args.iter(), &mut tool_items);
                    recognized = true;
                }
                if let Some(r) = &part.function_response {
                    tool_items.push(r.name.as_str());
                    object_strings(r.response.iter(), &mut tool_items);
                    recognized = true;
                }
                if let Some(blob) = &part.inline_data {
                    let cp = decode_inline_blob(blob)?;
                    count_part(self, &cp, &mut breakdown, &mut warnings)?;
                    recognized = true;
                }
                if part.file_data.is_some() {
                    return Err(Error::Unsupported(
                        "Gemini fileData URIs cannot be fetched offline; pass inlineData bytes"
                            .into(),
                    ));
                }
                if part.thought_signature.is_some() {
                    recognized = true;
                }
                if !recognized {
                    return Err(Error::Invalid(
                        "Gemini part must contain text, functionCall, functionResponse, or inlineData"
                            .into(),
                    ));
                }
            }
        }
        for f in request.tools.iter().flat_map(|t| &t.function_declarations) {
            tool_items.push(&f.name);
            tool_items.extend(f.description.as_deref());
            for schema in f.parameters.iter().chain(&f.response) {
                schema.strings(&mut tool_items);
            }
            for json_schema in f
                .parameters_json_schema
                .iter()
                .chain(&f.response_json_schema)
            {
                json_schema_strings(json_schema, &mut tool_items);
            }
        }
        if let Some(gen_cfg) = request.generation_config.as_ref() {
            if let Some(schema) = gen_cfg.response_schema.as_ref() {
                schema.strings(&mut schema_items);
            }
            if let Some(json_schema) = gen_cfg.response_json_schema.as_ref() {
                json_schema_strings(json_schema, &mut schema_items);
            }
        }
        for t in text_items {
            add_tokens(&mut breakdown.text, self.text_tokens(t)?)?;
        }
        for t in tool_items {
            add_tokens(&mut breakdown.tools, self.text_tokens(t)?)?;
        }
        for t in schema_items {
            add_tokens(&mut breakdown.response_format, self.text_tokens(t)?)?;
        }
        Ok(RequestCount {
            total: breakdown.checked_total()?,
            quality: Quality::Estimate,
            method: format!("google_genai/local_count_d4c3c9ef/{}", self.text_method()),
            breakdown,
            cached_input_tokens: None,
            warnings,
        })
    }

    /// Count a Google Gen AI `generateContent` request.
    pub fn gemini_request(&self, request: &GeminiRequest) -> Result<Count, Error> {
        Ok(self.gemini_request_detailed(request)?.to_count())
    }
}
