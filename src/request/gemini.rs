//! Google Gen AI SDK `generateContent` request accounting (text, tools, schemas, inline media).
use crate::request::{
    ContentPart, CountBreakdown, Request, RequestCount, count_part, decode_base64_relaxed,
};
use crate::{Backend, Count, Counter, Detail, Error, Quality};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;

fn de_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: serde::Deserializer<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

/// Google Gemini `generateContent` JSON request payload.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiRequest {
    contents: Vec<Content>,
    system_instruction: Option<Content>,
    #[serde(default)]
    tools: Vec<Tool>,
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
    #[serde(default)]
    function_declarations: Vec<Declaration>,
}

#[derive(Debug, Deserialize)]
struct Declaration {
    name: String,
    description: Option<String>,
    parameters: Option<Schema>,
    response: Option<Schema>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Generation {
    response_schema: Option<Schema>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Schema {
    format: Option<String>,
    description: Option<String>,
    #[serde(rename = "enum", default)]
    values: Vec<String>,
    #[serde(default)]
    required: Vec<String>,
    items: Option<Box<Schema>>,
    #[serde(default)]
    properties: BTreeMap<String, Schema>,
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
        out.extend(self.format.as_deref());
        out.extend(self.description.as_deref());
        out.extend(self.values.iter().chain(&self.required).map(String::as_str));
        if let Some(s) = &self.items {
            s.strings(out);
        }
        for (k, s) in &self.properties {
            out.push(k);
            s.strings(out);
        }
        if let Some(ex) = &self.example {
            value_strings(ex, out);
        }
    }
}

fn json_schema_strings<'a>(schema: &'a Value, out: &mut Vec<&'a str>) {
    let Some(obj) = schema.as_object() else {
        return;
    };
    for key in ["format", "description"] {
        if let Some(s) = obj.get(key).and_then(Value::as_str) {
            out.push(s);
        }
    }
    for key in ["enum", "required"] {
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
    if let Some(ex) = obj.get("example") {
        value_strings(ex, out);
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
        breakdown.tools +=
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
                        total += counter.text_tokens(s)?;
                    }
                }
                Ok(total)
            })?;
    }
    if let Some(schema) = &request.response_format {
        let mut strs = Vec::new();
        json_schema_strings(schema, &mut strs);
        for s in strs {
            breakdown.response_format += counter.text_tokens(s)?;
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
        let base_method = self
            .text_method()
            .strip_prefix("snapshot_alias:")
            .unwrap_or(self.text_method());
        if self.model.backend == Backend::Reference
            && self.model.artifact.as_deref() == Some("google/gemma_pytorch")
            && !base_method.starts_with("sentencepiece:")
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
                    let bytes = decode_base64_relaxed(&blob.data)?;
                    let mime = blob.mime_type.trim().to_ascii_lowercase();
                    let cp = if mime.starts_with("image/") {
                        ContentPart::ImageBytes {
                            data: bytes,
                            detail: Detail::Auto,
                        }
                    } else if mime == "application/pdf" {
                        ContentPart::PdfBytes { data: bytes }
                    } else if mime == "audio/wav" || mime == "audio/x-wav" {
                        ContentPart::WavBytes { data: bytes }
                    } else if matches!(
                        mime.as_str(),
                        "audio/mp3" | "audio/mpeg" | "audio/flac" | "audio/ogg" | "audio/opus"
                    ) {
                        ContentPart::AudioBytes { data: bytes }
                    } else if mime.starts_with("text/") {
                        let text = String::from_utf8(bytes).map_err(|e| {
                            Error::Invalid(format!("non-UTF-8 text inlineData: {e}"))
                        })?;
                        ContentPart::Text { text }
                    } else {
                        return Err(Error::Unsupported(format!(
                            "unsupported Gemini inlineData mimeType {}",
                            blob.mime_type
                        )));
                    };
                    count_part(self, &cp, &mut breakdown, &mut warnings)?;
                    recognized = true;
                }
                if part.file_data.is_some() {
                    return Err(Error::Unsupported(
                        "Gemini fileData URIs cannot be fetched offline; pass inlineData bytes"
                            .into(),
                    ));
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
        }
        if let Some(schema) = request
            .generation_config
            .as_ref()
            .and_then(|g| g.response_schema.as_ref())
        {
            schema.strings(&mut schema_items);
        }
        for t in text_items {
            breakdown.text += self.text_tokens(t)?;
        }
        for t in tool_items {
            breakdown.tools += self.text_tokens(t)?;
        }
        for t in schema_items {
            breakdown.response_format += self.text_tokens(t)?;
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
