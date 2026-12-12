//! Google Gen AI request accounting for generation and single-input embeddings.
use crate::request::{
    ContentPart, CountBreakdown, Message, Request, RequestCount, Role, SectionCapture, ToolCall,
    ToolDefinition, add_breakdown, add_tokens, count_part, de_null_default, decode_base64_relaxed,
    strip_mime_params,
};
use crate::{Backend, Count, Counter, Detail, Error, Quality};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// Gemini `generateContent` (`contents`) or `embedContent` (`content`) JSON.
/// The embedding adapter accepts inline text, image and audio parts. It
/// rejects task-dependent options, remote context and generation settings.
/// For Google Cloud video and PDF defaults use a canonical [`Request`].
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiRequest {
    contents: Option<Vec<Content>>,
    content: Option<EmbeddingContent>,
    model: Option<String>,
    #[serde(default, alias = "output_dimensionality")]
    output_dimensionality: Option<u32>,
    // Generation has many transport settings unrelated to tokenization.
    // For embeddings, reject unknown options rather than ignoring a title,
    // task instruction or processor override.
    #[serde(flatten, deserialize_with = "has_extra_fields")]
    has_extra_fields: bool,
    #[serde(default, alias = "system_instruction")]
    system_instruction: Option<Content>,
    #[serde(default, deserialize_with = "de_null_default")]
    tools: Vec<Tool>,
    #[serde(default, alias = "tool_config")]
    tool_config: Option<ToolConfig>,
    #[serde(default, alias = "generation_config")]
    generation_config: Option<Generation>,
    #[serde(default, alias = "cached_content")]
    cached_content: Option<String>,
}

fn has_extra_fields<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<bool, D::Error> {
    BTreeMap::<String, serde::de::IgnoredAny>::deserialize(deserializer).map(|map| !map.is_empty())
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
struct EmbeddingContent {
    role: Option<String>,
    parts: Vec<EmbeddingPart>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
enum EmbeddingPart {
    Text(String),
    #[serde(alias = "inline_data")]
    InlineData(Blob),
    #[serde(alias = "file_data")]
    FileData(Value),
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Content {
    role: Option<String>,
    parts: Vec<Part>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Part {
    #[serde(default)]
    text: Option<String>,
    #[serde(default, alias = "function_call")]
    function_call: Option<Call>,
    #[serde(default, alias = "function_response")]
    function_response: Option<Response>,
    #[serde(default, alias = "inline_data")]
    inline_data: Option<Blob>,
    #[serde(default, alias = "file_data")]
    file_data: Option<Value>,
    #[serde(default)]
    thought: Option<bool>,
    #[serde(default, alias = "thought_signature")]
    thought_signature: Option<String>,
    #[serde(default, alias = "video_metadata")]
    video_metadata: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Blob {
    #[serde(alias = "mime_type")]
    mime_type: String,
    data: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
struct Call {
    name: String,
    #[serde(default, deserialize_with = "de_null_default")]
    args: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
struct Response {
    name: String,
    #[serde(default, deserialize_with = "de_null_default")]
    response: BTreeMap<String, Value>,
    #[serde(default, deserialize_with = "de_null_default")]
    parts: Vec<ResponsePart>,
}

// Gemini tool results can carry media alongside the JSON response.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
enum ResponsePart {
    #[serde(alias = "inline_data")]
    InlineData(Blob),
    #[serde(alias = "file_data")]
    FileData(Value),
}

impl ResponsePart {
    fn decode(&self, warnings: &mut Vec<String>) -> Result<ContentPart, Error> {
        match self {
            Self::InlineData(blob) => decode_inline_blob(blob, None, warnings),
            Self::FileData(_) => Err(Error::Unsupported(
                "Gemini functionResponse fileData cannot be fetched offline; pass inlineData bytes"
                    .into(),
            )),
        }
    }
}

// Keep only the presence of provider settings, including allowed function names.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
struct ToolConfig {}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct Tool {
    #[serde(
        default,
        alias = "function_declarations",
        deserialize_with = "de_null_default"
    )]
    function_declarations: Vec<Declaration>,
    // Presence is enough to warn. Keep private settings out of the schema cache.
    #[serde(flatten, deserialize_with = "has_extra_fields", skip_serializing)]
    unmodeled: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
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

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Generation {
    #[serde(default, alias = "response_schema")]
    response_schema: Option<Schema>,
    #[serde(default, alias = "response_json_schema")]
    response_json_schema: Option<Value>,
    #[serde(
        default,
        alias = "response_format",
        deserialize_with = "text_output_schemas"
    )]
    response_format: Vec<Value>,
}

impl Generation {
    fn json_schemas(&self) -> impl Iterator<Item = &Value> {
        self.response_json_schema
            .iter()
            .chain(&self.response_format)
    }
}

// The Gemini REST reference shows a ResponseFormatConfig object. The Google
// SDK's GenerationConfig also accepts a list of per-modality formats. Keep
// only the text schemas, leaving audio/image/video settings out of profiles.
fn text_output_schemas<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<Value>, D::Error> {
    let mut value = Value::deserialize(d)?;
    let formats = match &mut value {
        Value::Array(formats) => formats.as_mut_slice(),
        single => std::slice::from_mut(single),
    };
    Ok(formats
        .iter_mut()
        .filter_map(|format| {
            let text = format.get_mut("text")?.as_object_mut()?;
            // TextResponseFormat.jsonSchema is serialized under the alias "schema".
            text.remove("schema").or_else(|| text.remove("jsonSchema"))
        })
        .filter(|schema| !schema.is_null())
        .collect())
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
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
    // Matches `google/genai/local_tokenizer.py@d4c3c9ef`: `title` and
    // `property_ordering` are accepted on the schema object for serde
    // compatibility but are NOT added to the SDK's counted string list.
    fn strings<'a>(&'a self, out: &mut Vec<&'a str>) {
        out.extend(self.format.as_deref());
        out.extend(self.description.as_deref());
        for v in &self.values {
            value_strings(v, out);
        }
        out.extend(self.required.iter().map(String::as_str));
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
    for key in ["format", "description"] {
        if let Some(s) = obj.get(key).and_then(Value::as_str) {
            out.push(s);
        }
    }
    if let Some(arr) = obj.get("enum").and_then(Value::as_array) {
        for v in arr {
            value_strings(v, out);
        }
    }
    if let Some(arr) = obj.get("required").and_then(Value::as_array) {
        for s in arr.iter().filter_map(Value::as_str) {
            out.push(s);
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

fn parse_protobuf_duration_ms(v: &Value) -> Result<u64, Error> {
    let raw = v.as_str().ok_or_else(|| {
        Error::Invalid("Gemini videoMetadata offset must be a duration string".into())
    })?;
    let trimmed = raw.trim();
    let secs_str = trimmed
        .strip_suffix('s')
        .ok_or_else(|| Error::Invalid(format!("invalid Gemini duration {raw:?}")))?;
    let secs: f64 = secs_str
        .parse()
        .map_err(|_| Error::Invalid(format!("invalid Gemini duration {raw:?}")))?;
    if !secs.is_finite() || secs < 0.0 {
        return Err(Error::Invalid(format!("invalid Gemini duration {raw:?}")));
    }
    let ms = (secs * 1000.0).round();
    if !ms.is_finite() || ms >= u64::MAX as f64 {
        return Err(Error::Invalid(
            "Gemini videoMetadata duration exceeds u64".into(),
        ));
    }
    Ok(ms as u64)
}

const UNUSED_VIDEO_METADATA: &str =
    "Gemini videoMetadata was provided without video inlineData and was ignored";

fn decode_inline_blob(
    blob: &Blob,
    video_metadata: Option<&Value>,
    warnings: &mut Vec<String>,
) -> Result<ContentPart, Error> {
    let bytes = decode_base64_relaxed(&blob.data)?;
    let mime = strip_mime_params(&blob.mime_type);
    if !mime.starts_with("video/") && video_metadata.is_some_and(|v| !v.is_null()) {
        warnings.push(UNUSED_VIDEO_METADATA.into());
    }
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
    } else if mime.starts_with("video/") {
        if let Some(meta) = video_metadata.and_then(Value::as_object)
            && let Some(end_val) = meta.get("endOffset").or_else(|| meta.get("end_offset"))
        {
            let start_ms = match meta.get("startOffset").or_else(|| meta.get("start_offset")) {
                Some(v) => parse_protobuf_duration_ms(v)?,
                None => 0,
            };
            let end_ms = parse_protobuf_duration_ms(end_val)?;
            let duration_ms = end_ms.checked_sub(start_ms).ok_or_else(|| {
                Error::Invalid("Gemini videoMetadata endOffset must be >= startOffset".into())
            })?;
            let fps = match meta.get("fps") {
                None | Some(Value::Null) => None,
                Some(v) => Some(v.as_f64().ok_or_else(|| {
                    Error::Invalid("Gemini videoMetadata fps must be a number".into())
                })?),
            };
            return Ok(ContentPart::Video {
                duration_ms,
                fps,
                width: None,
                height: None,
                detail: Detail::Auto,
            });
        }
        Err(Error::Unsupported(format!(
            "unsupported Gemini video inlineData {} without videoMetadata endOffset",
            blob.mime_type
        )))
    } else {
        Err(Error::Unsupported(format!(
            "unsupported Gemini inlineData mimeType {}",
            blob.mime_type
        )))
    }
}

impl Content {
    fn role(&self) -> Result<Role, Error> {
        match self.role.as_deref() {
            Some("model") => Ok(Role::Assistant),
            Some("system") => Ok(Role::System),
            Some("function") => Ok(Role::Tool),
            Some("user") | None => Ok(Role::User),
            Some(_) => Err(Error::Invalid("unknown Gemini role".into())),
        }
    }
}

impl GeminiRequest {
    fn reject_remote_context(&self) -> Result<(), Error> {
        if self
            .cached_content
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
        {
            return Err(Error::Unsupported(
                "Gemini cachedContent references server-side cached context that cannot be counted offline"
                    .into(),
            ));
        }
        Ok(())
    }

    fn embedding_request(&self, content: &EmbeddingContent) -> Result<Request, Error> {
        if self.contents.is_some()
            || self.system_instruction.is_some()
            || !self.tools.is_empty()
            || self.tool_config.is_some()
            || self.generation_config.is_some()
            || self.cached_content.is_some()
            || self.has_extra_fields
            || content.role.as_deref().is_some_and(|role| role != "user")
        {
            return Err(Error::Unsupported("embedContent supports one user input without task options, title, tools, cache or generation settings".into()));
        }
        if content.parts.is_empty() {
            return Err(Error::Invalid("empty embedding input".into()));
        }
        let mut parts = Vec::with_capacity(content.parts.len());
        for part in &content.parts {
            parts.push(match part {
                EmbeddingPart::Text(text) => ContentPart::Text { text: text.clone() },
                EmbeddingPart::InlineData(blob) => {
                    let mime = strip_mime_params(&blob.mime_type);
                    if !(mime.starts_with("image/") || mime.starts_with("audio/")) {
                        return Err(Error::Unsupported(
                            "embedContent inlineData requires image or audio bytes".into(),
                        ));
                    }
                    decode_inline_blob(blob, None, &mut Vec::new())?
                }
                EmbeddingPart::FileData(_) => {
                    return Err(Error::Unsupported(
                        "embedContent fileData cannot be fetched offline; pass inlineData bytes"
                            .into(),
                    ));
                }
            });
        }
        Ok(Request {
            messages: vec![Message {
                content: parts,
                ..Default::default()
            }],
            ..Default::default()
        })
    }

    /// Convert this Gemini generation or embedding payload into a canonical [`Request`].
    pub fn to_canonical(&self) -> Result<Request, Error> {
        self.canonical_with_warnings(&mut Vec::new())
    }

    fn warn_unmodeled_tools(&self, warnings: &mut Vec<String>) {
        if self.tool_config.is_some()
            || self
                .tools
                .iter()
                .any(|t| t.unmodeled || t.function_declarations.is_empty())
        {
            warnings.push("Gemini tool settings outside functionDeclarations were omitted from the offline count.".into());
        }
    }

    fn canonical_with_warnings(&self, warnings: &mut Vec<String>) -> Result<Request, Error> {
        if let Some(content) = &self.content {
            return self.embedding_request(content);
        }
        self.reject_remote_context()?;
        let contents = self.contents.as_deref().unwrap_or_default();
        if contents.is_empty() {
            return Err(Error::Invalid("empty contents".into()));
        }
        struct ConvertedContent {
            parts: Vec<ContentPart>,
            calls: Vec<ToolCall>,
            reasoning: Option<String>,
            tool_call_id: Option<String>,
        }
        self.warn_unmodeled_tools(warnings);
        let convert_content = |content: &Content,
                               warnings: &mut Vec<String>|
         -> Result<ConvertedContent, Error> {
            let mut parts = Vec::new();
            let mut calls = Vec::new();
            let mut reasoning: Option<String> = None;
            let mut tool_call_id: Option<String> = None;
            for part in &content.parts {
                let mut recognized = false;
                let is_thought = part.thought == Some(true);
                if let Some(s) = part.text.as_deref() {
                    if is_thought && reasoning.is_none() {
                        reasoning = Some(s.to_owned());
                    } else {
                        // Keep additional thought parts separate so token counts match
                        // `gemini_request_detailed` without synthetic newline joins.
                        parts.push(ContentPart::Text { text: s.to_owned() });
                    }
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
                    if tool_call_id.is_none() {
                        tool_call_id = Some(r.name.clone());
                    }
                    let mut strs = vec![r.name.as_str()];
                    object_strings(r.response.iter(), &mut strs);
                    for s in strs {
                        parts.push(ContentPart::Text { text: s.to_owned() });
                    }
                    for media in &r.parts {
                        parts.push(media.decode(warnings)?);
                    }
                    recognized = true;
                }
                if let Some(blob) = &part.inline_data {
                    parts.push(decode_inline_blob(
                        blob,
                        part.video_metadata.as_ref(),
                        warnings,
                    )?);
                    recognized = true;
                } else if part.video_metadata.is_some() {
                    warnings.push(UNUSED_VIDEO_METADATA.into());
                }
                if part.file_data.as_ref().is_some_and(|v| !v.is_null()) {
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
            Ok(ConvertedContent {
                parts,
                calls,
                reasoning,
                tool_call_id,
            })
        };

        let system = match &self.system_instruction {
            Some(sys) => {
                sys.role()?;
                let ConvertedContent {
                    mut parts,
                    calls,
                    reasoning,
                    ..
                } = convert_content(sys, warnings)?;
                if let Some(r) = reasoning {
                    parts.push(ContentPart::Text { text: r });
                }
                for call in calls {
                    parts.push(ContentPart::Text { text: call.name });
                    if let Ok(val) = serde_json::from_str::<Value>(&call.arguments) {
                        let mut strs = Vec::new();
                        value_strings(&val, &mut strs);
                        for s in strs {
                            parts.push(ContentPart::Text { text: s.to_owned() });
                        }
                    } else {
                        parts.push(ContentPart::Text {
                            text: call.arguments,
                        });
                    }
                }
                Some(parts)
            }
            None => None,
        };
        let mut messages = Vec::with_capacity(contents.len());
        for content in contents {
            let role = content.role()?;
            let ConvertedContent {
                parts,
                calls,
                reasoning,
                tool_call_id,
            } = convert_content(content, warnings)?;
            messages.push(Message {
                role,
                name: None,
                content: parts,
                tool_calls: calls,
                tool_call_id,
                reasoning_content: reasoning,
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
            let mut schemas = Vec::new();
            if let Some(s) = &g.response_schema
                && let Ok(v) = serde_json::to_value(s)
            {
                schemas.push(v);
            }
            schemas.extend(g.json_schemas().cloned());
            match schemas.len() {
                0 => None,
                1 => schemas.into_iter().next(),
                _ => Some(serde_json::json!({ "allOf": schemas })),
            }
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

// The SDK traverses selected strings. A hosted model can add tool framing
// and can account for schemas differently from the local tokenizer.
fn warn_hosted_format(warnings: &mut Vec<String>, tools: u64, schema: bool) {
    if tools > 0 {
        warnings.push("gemini_tool_framing_not_counted".into());
    }
    if schema {
        warnings.push("gemini_response_schema_estimate".into());
    }
}

pub(crate) fn count_canonical(
    counter: &Counter,
    request: &Request,
    mut capture: Option<&mut crate::request::SectionCapture>,
) -> Result<RequestCount, Error> {
    if request.messages.is_empty() && request.system.is_none() {
        return Err(Error::Invalid("empty contents".into()));
    }
    let mut breakdown = CountBreakdown::default();
    let mut warnings = Vec::new();
    if let Some(cap) = capture.as_deref_mut() {
        cap.messages.reserve(request.messages.len());
        cap.message_extra_framing.reserve(request.messages.len());
        cap.additive_messages = true;
    }
    if let Some(system) = &request.system {
        let mut sys_bd = CountBreakdown::default();
        for part in system {
            count_part(counter, part, &mut sys_bd, &mut warnings)?;
        }
        crate::request::add_breakdown(&mut breakdown, &sys_bd)?;
        if let Some(cap) = capture.as_deref_mut() {
            cap.system = Some(sys_bd);
        }
    }
    for msg in &request.messages {
        let is_tool_response = msg.role == Role::Tool || msg.tool_call_id.is_some();
        let mut msg_bd = CountBreakdown::default();
        for part in &msg.content {
            match part {
                ContentPart::Text { text } if is_tool_response => {
                    add_tokens(&mut msg_bd.tools, counter.text_tokens(text)?)?;
                }
                _ => count_part(counter, part, &mut msg_bd, &mut warnings)?,
            }
        }
        for call in &msg.tool_calls {
            msg_bd.tools = msg_bd
                .tools
                .checked_add(count_tool_call_tokens(counter, call)?)
                .ok_or_else(|| Error::Invalid("request token count exceeds u64".into()))?;
        }
        if let Some(reasoning) = &msg.reasoning_content {
            msg_bd.text = msg_bd
                .text
                .checked_add(counter.text_tokens(reasoning)?)
                .ok_or_else(|| Error::Invalid("request token count exceeds u64".into()))?;
        }
        crate::request::add_breakdown(&mut breakdown, &msg_bd)?;
        if let Some(cap) = capture.as_deref_mut() {
            cap.messages.push(msg_bd);
            cap.message_extra_framing.push(0);
        }
    }
    if !request.tools.is_empty() {
        let (tool_tok, weights) = crate::request::memoized_count_with_weights(
            counter,
            "gemini_tools_w",
            &request.tools,
            || {
                let mut total = 0u64;
                let mut weights = Vec::with_capacity(request.tools.len());
                for tool in &request.tools {
                    let mut strs = vec![tool.name.as_str()];
                    if let Some(desc) = tool.description.as_deref() {
                        strs.push(desc);
                    }
                    if let Some(params) = &tool.parameters {
                        json_schema_strings(params, &mut strs);
                    }
                    let mut w = 0u64;
                    for s in strs {
                        add_tokens(&mut w, counter.text_tokens(s)?)?;
                    }
                    add_tokens(&mut total, w)?;
                    weights.push(w);
                }
                Ok((total, weights))
            },
        )?;
        add_tokens(&mut breakdown.tools, tool_tok)?;
        if let Some(cap) = capture {
            cap.tool_weights = Some(weights);
        }
    }
    if let Some(schema) = &request.response_format {
        let effective = schema
            .as_object()
            .filter(|o| o.get("type").and_then(Value::as_str) == Some("json_schema"))
            .and_then(|o| o.get("json_schema"))
            .and_then(|js| js.get("schema").or(Some(js)))
            .unwrap_or(schema);
        add_tokens(
            &mut breakdown.response_format,
            crate::request::memoized_count_serde(counter, "gemini_resp_fmt", effective, || {
                let mut strs = Vec::new();
                json_schema_strings(effective, &mut strs);
                let mut n = 0u64;
                for s in strs {
                    add_tokens(&mut n, counter.text_tokens(s)?)?;
                }
                Ok(n)
            })?,
        )?;
    }
    warn_hosted_format(
        &mut warnings,
        breakdown.tools,
        request.response_format.is_some(),
    );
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

// A canonical Message cannot distinguish ordinary text from a tool result
// in the same turn. Capture each SDK section during counting. Only roles,
// tool names and the presence of system/schema sections are needed as
// labels, so media and prompt content are never copied into a second request.
#[derive(Default)]
struct GeminiProfile {
    labels: Request,
    sections: SectionCapture,
}

impl Counter {
    fn missing_gemini_sdk(&self) -> bool {
        self.model.provider == "google"
            && self.model.backend == Backend::Reference
            && self.model.artifact.is_some()
            && matches!(self.engine.as_ref(), crate::Engine::Bpe(_))
    }

    #[cfg(feature = "cli")]
    #[doc(hidden)]
    pub fn profile_gemini(
        &self,
        request: &GeminiRequest,
        prices: Option<&crate::PriceSheet>,
    ) -> Result<crate::RequestProfile, Error> {
        if self.model.provider == "google" && request.content.is_none() {
            let mut profile = GeminiProfile::default();
            let count = self.gemini_request_detailed_inner(request, None, Some(&mut profile))?;
            return self.profile_from_count(
                &profile.labels,
                prices,
                count,
                profile.sections,
                crate::request::templates::SystemForm::Canonical,
            );
        }
        let mut cap = SectionCapture::default();
        let (canonical, count) = self.gemini_as_canonical(request, Some(&mut cap))?;
        self.profile_from_count(
            &canonical,
            prices,
            count,
            cap,
            crate::request::templates::SystemForm::Canonical,
        )
    }

    // Keep the target model's dispatch for embeddings and simulations.
    #[cfg(feature = "cli")]
    fn gemini_as_canonical(
        &self,
        request: &GeminiRequest,
        capture: Option<&mut SectionCapture>,
    ) -> Result<(Request, RequestCount), Error> {
        let mut warnings = Vec::new();
        let canonical = request.canonical_with_warnings(&mut warnings)?;
        let mut count = self.count_request_with_capture(&canonical, true, capture)?;
        count.include_omissions(warnings);
        Ok((canonical, count))
    }

    #[cfg(feature = "cli")]
    #[doc(hidden)]
    pub fn count_gemini_for_target(&self, request: &GeminiRequest) -> Result<RequestCount, Error> {
        if self.model.provider == "google" {
            return self.gemini_request_detailed(request);
        }
        Ok(self.gemini_as_canonical(request, None)?.1)
    }

    /// Count a Gemini generation or embedding request with itemized breakdown.
    ///
    /// Rejects payloads referencing server-side `cachedContent` offline; use
    /// [`Counter::gemini_request_detailed_with_cached`] when you already know
    /// the cached context token count.
    pub fn gemini_request_detailed(&self, request: &GeminiRequest) -> Result<RequestCount, Error> {
        self.gemini_request_detailed_inner(request, None, None)
    }

    /// Count a Google Gen AI `generateContent` request while adding a caller-supplied
    /// `cached_tokens` count for a server-side `cachedContent` handle.
    pub fn gemini_request_detailed_with_cached(
        &self,
        request: &GeminiRequest,
        cached_tokens: u64,
    ) -> Result<RequestCount, Error> {
        self.gemini_request_detailed_inner(request, Some(cached_tokens), None)
    }

    fn gemini_request_detailed_inner(
        &self,
        request: &GeminiRequest,
        cached_tokens: Option<u64>,
        mut profile: Option<&mut GeminiProfile>,
    ) -> Result<RequestCount, Error> {
        if self.model.provider != "google" {
            return Err(Error::Unsupported(format!(
                "Google SDK request profile for {}",
                self.model.id
            )));
        }
        if let Some(id) = request.model.as_deref() {
            let id = id.strip_prefix("models/").unwrap_or(id);
            if !self.matches_model(id) {
                return Err(Error::Invalid("request model differs from counter".into()));
            }
        }
        if let Some(content) = &request.content {
            if self.model.task != "embedding" || cached_tokens.is_some() {
                return Err(Error::Invalid(
                    "embedContent requires an embedding model without cached tokens".into(),
                ));
            }
            return self.count_request(&request.embedding_request(content)?);
        }
        if self.model.task == "embedding" {
            return Err(Error::Invalid(
                "use singular content for Gemini embedding inputs".into(),
            ));
        }
        if cached_tokens.is_none() {
            request.reject_remote_context()?;
        }
        let mut warnings = Vec::new();
        if self.missing_gemini_sdk() {
            if profile.is_none() {
                return Err(Error::Artifact(
                    "install the pinned Gemini SDK tokenizer".into(),
                ));
            }
            warnings.push(
                "Using a proxy tokenizer because the pinned Gemini SDK tokenizer is missing."
                    .into(),
            );
        }
        let contents = request.contents.as_deref().unwrap_or_default();
        if contents.is_empty() {
            return Err(Error::Invalid("empty contents".into()));
        }
        let mut breakdown = CountBreakdown::default();
        request.warn_unmodeled_tools(&mut warnings);
        let mut tool_items = Vec::new();
        let mut schema_items = Vec::new();

        for (idx, content) in contents
            .iter()
            .chain(request.system_instruction.iter())
            .enumerate()
        {
            let role = content.role()?;
            let mut section = CountBreakdown::default();
            let tally = if profile.is_some() {
                &mut section
            } else {
                &mut breakdown
            };
            for part in &content.parts {
                let mut recognized = false;
                if let Some(s) = part.text.as_deref() {
                    add_tokens(&mut tally.text, self.text_tokens(s)?)?;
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
                    for media in &r.parts {
                        match media.decode(&mut warnings)? {
                            ContentPart::Text { text } => {
                                add_tokens(&mut tally.tools, self.text_tokens(&text)?)?;
                            }
                            part => count_part(self, &part, tally, &mut warnings)?,
                        }
                    }
                    recognized = true;
                }
                if let Some(blob) = &part.inline_data {
                    let cp = decode_inline_blob(blob, part.video_metadata.as_ref(), &mut warnings)?;
                    count_part(self, &cp, tally, &mut warnings)?;
                    recognized = true;
                } else if part.video_metadata.as_ref().is_some_and(|v| !v.is_null()) {
                    warnings.push(UNUSED_VIDEO_METADATA.into());
                }
                if part.file_data.as_ref().is_some_and(|v| !v.is_null()) {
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
            for text in tool_items.drain(..) {
                add_tokens(&mut tally.tools, self.text_tokens(text)?)?;
            }
            if let Some(p) = profile.as_deref_mut() {
                add_breakdown(&mut breakdown, &section)?;
                if idx == contents.len() {
                    p.labels.system = Some(Vec::new());
                    p.sections.system = Some(section);
                } else {
                    p.labels.messages.push(Message {
                        role,
                        ..Default::default()
                    });
                    p.sections.messages.push(section);
                    p.sections.message_extra_framing.push(0);
                    p.sections.additive_messages = true;
                }
            }
        }
        if !request.tools.is_empty() {
            // A direct count needs only the memoized total. Profiles also
            // capture the individual declarations while visiting the tools.
            let tokens = if let Some(p) = profile.as_deref_mut() {
                self.gemini_tool_tokens(&request.tools, Some(p))?
            } else {
                crate::request::memoized_count_serde(
                    self,
                    "gemini_req_tools",
                    &request.tools,
                    || self.gemini_tool_tokens(&request.tools, None),
                )?
            };
            add_tokens(&mut breakdown.tools, tokens)?;
        }
        if let Some(gen_cfg) = request.generation_config.as_ref() {
            if let Some(schema) = gen_cfg.response_schema.as_ref() {
                schema.strings(&mut schema_items);
            }
            for json_schema in gen_cfg.json_schemas() {
                json_schema_strings(json_schema, &mut schema_items);
            }
        }
        for t in schema_items {
            add_tokens(&mut breakdown.response_format, self.text_tokens(t)?)?;
        }
        if let Some(cached) = cached_tokens {
            add_tokens(&mut breakdown.text, cached)?;
        }
        let schema = request.generation_config.as_ref().is_some_and(|cfg| {
            cfg.response_schema.is_some() || cfg.json_schemas().next().is_some()
        });
        if let Some(p) = profile {
            p.labels.response_format = schema.then_some(Value::Null);
        }
        warn_hosted_format(&mut warnings, breakdown.tools, schema);
        Ok(RequestCount {
            total: breakdown.checked_total()?,
            quality: Quality::Estimate,
            method: format!("google_genai/local_count_d4c3c9ef/{}", self.text_method()),
            breakdown,
            cached_input_tokens: cached_tokens.filter(|&n| n > 0),
            warnings,
        })
    }

    fn gemini_tool_tokens(
        &self,
        tools: &[Tool],
        mut profile: Option<&mut GeminiProfile>,
    ) -> Result<u64, Error> {
        let mut items = Vec::new();
        let mut total = 0;
        for f in tools.iter().flat_map(|t| &t.function_declarations) {
            items.push(f.name.as_str());
            items.extend(f.description.as_deref());
            for schema in f.parameters.iter().chain(&f.response) {
                schema.strings(&mut items);
            }
            for schema in f
                .parameters_json_schema
                .iter()
                .chain(&f.response_json_schema)
            {
                json_schema_strings(schema, &mut items);
            }
            let mut tokens = 0;
            for t in items.drain(..) {
                add_tokens(&mut tokens, self.text_tokens(t)?)?;
            }
            add_tokens(&mut total, tokens)?;
            if let Some(p) = profile.as_deref_mut() {
                p.labels.tools.push(ToolDefinition {
                    name: f.name.clone(),
                    ..Default::default()
                });
                p.sections.tool_weights.get_or_insert_default().push(tokens);
            }
        }
        Ok(total)
    }

    /// Count a Gemini generation or embedding request.
    pub fn gemini_request(&self, request: &GeminiRequest) -> Result<Count, Error> {
        Ok(self.gemini_request_detailed(request)?.to_count())
    }
}
