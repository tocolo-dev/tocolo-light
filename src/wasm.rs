//! Synchronous WebAssembly bindings. The host owns artifact storage.
use crate::{ChatRequest, Counter, Options};
use wasm_bindgen::prelude::*;

fn error(e: impl std::fmt::Display) -> JsError {
    JsError::new(&e.to_string())
}

#[wasm_bindgen(js_name = Counter)]
pub struct WasmCounter(Counter);

#[wasm_bindgen(js_class = Counter)]
impl WasmCounter {
    #[wasm_bindgen(constructor)]
    pub fn new(id: &str, exact: bool) -> Result<WasmCounter, JsError> {
        Counter::new(
            id,
            Options {
                cache: None,
                exact_text: exact,
            },
        )
        .map(Self)
        .map_err(error)
    }
    #[wasm_bindgen(js_name = fromArtifact)]
    pub fn from_artifact(id: &str, bytes: &[u8], exact: bool) -> Result<WasmCounter, JsError> {
        Counter::from_artifact_bytes(id, bytes, exact)
            .map(Self)
            .map_err(error)
    }
    #[wasm_bindgen(js_name = textTokens)]
    pub fn text_tokens(&self, text: &str) -> Result<u64, JsError> {
        self.0.text_tokens(text).map_err(error)
    }
    pub fn quality(&self) -> String {
        match self.0.text_quality() {
            crate::Quality::Exact => "exact",
            crate::Quality::Estimate => "estimate",
            crate::Quality::Formula => "formula",
        }
        .into()
    }
    pub fn method(&self) -> String {
        self.0.text_method().into()
    }
    #[wasm_bindgen(js_name = anthropicMessagesJson)]
    pub fn anthropic_messages_json(&self, json: &str) -> Result<String, JsError> {
        let request = serde_json::from_str(json).map_err(error)?;
        serde_json::to_string(&self.0.anthropic_messages(&request).map_err(error)?).map_err(error)
    }

    #[wasm_bindgen(js_name = geminiRequestJson)]
    pub fn gemini_request_json(&self, json: &str) -> Result<String, JsError> {
        let request = serde_json::from_str(json).map_err(error)?;
        serde_json::to_string(&self.0.gemini_request(&request).map_err(error)?).map_err(error)
    }
    #[wasm_bindgen(js_name = chatJson)]
    pub fn chat_json(&self, json: &str) -> Result<String, JsError> {
        let request: ChatRequest = serde_json::from_str(json).map_err(error)?;
        serde_json::to_string(&self.0.chat(&request).map_err(error)?).map_err(error)
    }
}
