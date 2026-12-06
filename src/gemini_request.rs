//! Google Gen AI SDK local-count semantics for text-based generateContent payloads.
use crate::{Backend, Count, Counter, Error, Quality};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GeminiRequest {
    contents: Vec<Content>,
    system_instruction: Option<Content>,
    #[serde(default)]
    tools: Vec<Tool>,
    generation_config: Option<Generation>,
}
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Content {
    role: Option<String>,
    parts: Vec<Part>,
}
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
enum Part {
    Text(String),
    FunctionCall(Call),
    FunctionResponse(Response),
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Call {
    name: String,
    #[serde(default)]
    args: BTreeMap<String, Value>,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Response {
    name: String,
    response: BTreeMap<String, Value>,
}
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Tool {
    function_declarations: Vec<Declaration>,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Declaration {
    name: String,
    description: Option<String>,
    parameters: Option<Schema>,
    response: Option<Schema>,
}
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Generation {
    response_schema: Option<Schema>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Schema {
    #[serde(rename = "type")]
    _kind: Option<String>,
    #[serde(rename = "title")]
    _title: Option<String>,
    #[serde(rename = "default")]
    _default: Option<Value>,
    #[serde(rename = "propertyOrdering")]
    _ordering: Option<Vec<String>>,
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
impl Counter {
    pub fn gemini_request(&self, request: &GeminiRequest) -> Result<Count, Error> {
        if self.model.backend != Backend::Reference
            || self.model.artifact.as_deref() != Some("google/gemma_pytorch")
        {
            return Err(Error::Unsupported(format!(
                "Google SDK request profile for {}",
                self.model.id
            )));
        }
        if !self.text_method().starts_with("sentencepiece:") {
            return Err(Error::Artifact(
                "install the pinned Gemini SDK tokenizer".into(),
            ));
        }
        if request.contents.is_empty() {
            return Err(Error::Invalid("empty contents".into()));
        }
        let mut texts = Vec::new();
        for content in request
            .contents
            .iter()
            .chain(request.system_instruction.iter())
        {
            if content
                .role
                .as_deref()
                .is_some_and(|r| !matches!(r, "user" | "model" | "system"))
            {
                return Err(Error::Invalid("unknown Gemini role".into()));
            }
            for part in &content.parts {
                match part {
                    Part::Text(s) => texts.push(s.as_str()),
                    Part::FunctionCall(c) => {
                        texts.push(&c.name);
                        object_strings(c.args.iter(), &mut texts);
                    }
                    Part::FunctionResponse(r) => {
                        texts.push(&r.name);
                        object_strings(r.response.iter(), &mut texts);
                    }
                }
            }
        }
        for f in request.tools.iter().flat_map(|t| &t.function_declarations) {
            texts.push(&f.name);
            texts.extend(f.description.as_deref());
            for schema in f.parameters.iter().chain(&f.response) {
                schema.strings(&mut texts);
            }
        }
        if let Some(schema) = request
            .generation_config
            .as_ref()
            .and_then(|g| g.response_schema.as_ref())
        {
            schema.strings(&mut texts);
        }
        let mut tokens = 0;
        for text in texts {
            tokens += self.text_tokens(text)?;
        }
        Ok(Count {
            tokens,
            quality: Quality::Estimate,
            method: format!("google_genai/local_count_d4c3c9ef/{}", self.text_method()),
        })
    }
}
