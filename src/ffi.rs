//! Unified versioned C ABI (`tocolo_v2_*`) used by Python, Node/TS, C, C++17, Swift, Ruby, Go, JVM and .NET bindings.
use crate::{AudioDirection, Counter, CustomFormat, Detail, Error, Options, OwnedStreamCounter};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};
use std::{
    ffi::{CStr, CString, c_char},
    mem::MaybeUninit,
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
    ptr,
};

struct U128Input(u128);

impl<'de> Deserialize<'de> for U128Input {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl serde::de::Visitor<'_> for V {
            type Value = U128Input;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a non-negative integer or decimal string")
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(U128Input(u128::from(v)))
            }
            fn visit_u128<E: serde::de::Error>(self, v: u128) -> Result<Self::Value, E> {
                Ok(U128Input(v))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                v.parse::<u128>().map(U128Input).map_err(E::custom)
            }
        }
        deserializer.deserialize_any(V)
    }
}

fn de_u128<'de, D: Deserializer<'de>>(d: D) -> Result<u128, D::Error> {
    Ok(U128Input::deserialize(d)?.0)
}

fn de_u128_vec<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u128>, D::Error> {
    Ok(Vec::<U128Input>::deserialize(d)?
        .into_iter()
        .map(|v| v.0)
        .collect())
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    CheckContext {
        input_tokens: u64,
        #[serde(default)]
        reserved_output: u64,
        limits: Option<crate::ModelLimits>,
    },
    Cost {
        usage: crate::Usage,
        prices: Option<crate::PriceSheet>,
    },
    CurrencyCost {
        usage: crate::Usage,
        pricing: crate::CurrencyPricing,
    },
    PlanBatch {
        tokens: Vec<u64>,
        planner: crate::BatchPlanner,
        #[serde(default)]
        order: crate::BatchOrder,
    },
    PlanBatchWithCosts {
        tokens: Vec<u64>,
        #[serde(deserialize_with = "de_u128_vec")]
        costs_trillionths: Vec<u128>,
        #[serde(deserialize_with = "de_u128")]
        max_cost_trillionths: u128,
        planner: crate::BatchPlanner,
        #[serde(default)]
        order: crate::BatchOrder,
    },
    Fits {
        text: String,
        budget: u64,
    },
    Truncate {
        text: String,
        budget: u64,
    },
    Chunks {
        text: String,
        budget: u64,
    },
    ChunkWith {
        text: String,
        options: crate::ChunkOptions,
    },
    #[serde(rename = "gemini_request")]
    Gemini {
        request: Box<crate::GeminiRequest>,
        #[serde(default)]
        cached_tokens: Option<u64>,
    },
    GeminiRequestDetailed {
        request: Box<crate::GeminiRequest>,
        #[serde(default)]
        cached_tokens: Option<u64>,
    },
    AnthropicMessages {
        request: crate::AnthropicMessages,
    },
    AnthropicMessagesDetailed {
        request: crate::AnthropicMessages,
    },
    Chat {
        request: crate::ChatRequest,
    },
    ChatDetailed {
        request: crate::ChatRequest,
    },
    OpenaiResponses {
        request: crate::ResponsesRequest,
        #[serde(default)]
        prior_tokens: Option<u64>,
    },
    #[serde(rename = "count_request")]
    Structured {
        request: crate::Request,
    },
    #[serde(rename = "profile_request")]
    Profile {
        request: crate::Request,
        prices: Option<crate::PriceSheet>,
    },
    #[serde(rename = "trim_request")]
    Trim {
        request: crate::Request,
        options: crate::TrimOptions,
    },
    CountRequestsBatch {
        requests: Vec<crate::Request>,
    },
    TrimRequestsBatch {
        requests: Vec<crate::Request>,
        options: crate::TrimOptions,
    },
    TokenSpans {
        text: String,
    },
    TextWithSpecial {
        text: String,
        #[serde(default)]
        special: crate::SpecialTokens,
    },
    EstimateSampled {
        text: String,
        #[serde(default)]
        options: crate::SampleOptions,
    },
    EstimateFileSampled {
        path: PathBuf,
        #[serde(default)]
        options: crate::SampleOptions,
    },
    CheckContextSampled {
        text: String,
        #[serde(default)]
        reserved_output: u64,
        limits: Option<crate::ModelLimits>,
        #[serde(default)]
        options: crate::SampleOptions,
        #[serde(default)]
        provisional: bool,
    },
    Recount {
        text: String,
    },
    RerankPair {
        query: String,
        document: String,
    },
    Text {
        text: String,
        calibration: Option<crate::Calibration>,
    },
    #[serde(rename = "speech_request")]
    Speech {
        text: String,
        voice: String,
    },
    UserMessage {
        text: String,
        calibration: Option<crate::Calibration>,
    },
    Image {
        width: u32,
        height: u32,
        #[serde(default)]
        detail: Detail,
    },
    ImageFile {
        path: PathBuf,
        #[serde(default)]
        detail: Detail,
    },
    Audio {
        frames: u64,
        sample_rate: u32,
        direction: AudioDirection,
        #[serde(default)]
        allow_resample: bool,
    },
    AudioFile {
        path: PathBuf,
        direction: AudioDirection,
        #[serde(default)]
        allow_resample: bool,
    },
    Video {
        duration_ms: u64,
        fps: Option<f64>,
        width: Option<u32>,
        height: Option<u32>,
        #[serde(default)]
        detail: Detail,
    },
    WavFile {
        path: PathBuf,
        direction: AudioDirection,
    },
    PdfFile {
        path: PathBuf,
    },
}
fn serialize_json<T: Serialize + ?Sized>(val: &T) -> Result<String, Error> {
    serde_json::to_string(val).map_err(|e| Error::Invalid(e.to_string()))
}

// Private Rust entry points for the CPython wheel. Both requests and direct
// recounts must run on one reader, since each clone has its own revision cache.
impl Counter {
    #[doc(hidden)]
    pub fn ffi_count_json(&self, input: &str) -> Result<String, Error> {
        dispatch_json(self, input)
    }

    #[doc(hidden)]
    pub fn ffi_recount_json(&self, text: &str) -> Result<String, Error> {
        serialize_json(&self.recount(text)?)
    }
}

fn dispatch_json(counter: &Counter, input: &str) -> Result<String, Error> {
    let req: Request = serde_json::from_str(input).map_err(|e| Error::Invalid(e.to_string()))?;
    match req {
        Request::CheckContext {
            input_tokens,
            reserved_output,
            limits,
        } => serialize_json(
            &limits
                .or(counter.model().limits)
                .unwrap_or_default()
                .check(input_tokens, reserved_output)?,
        ),
        Request::Cost { usage, prices } => {
            serialize_json(&counter.estimate_cost(&usage, prices.as_ref())?)
        }
        Request::CurrencyCost { usage, pricing } => {
            serialize_json(&counter.currency_cost(&usage, &pricing)?)
        }
        Request::PlanBatch {
            tokens,
            planner,
            order,
        } => serialize_json(&planner.plan(&tokens, order)?),
        Request::PlanBatchWithCosts {
            tokens,
            costs_trillionths,
            max_cost_trillionths,
            planner,
            order,
        } => serialize_json(&planner.plan_with_costs(
            &tokens,
            &costs_trillionths,
            max_cost_trillionths,
            order,
        )?),
        Request::Fits { text, budget } => serialize_json(&counter.fits(&text, budget)?),
        Request::Truncate { text, budget } => serialize_json(counter.truncate(&text, budget)?),
        Request::Chunks { text, budget } => serialize_json(&counter.chunks(&text, budget)?),
        Request::ChunkWith { text, options } => {
            serialize_json(&counter.chunk_with(&text, options)?)
        }
        Request::Gemini {
            request,
            cached_tokens,
        } => serialize_json(&match cached_tokens {
            Some(cached) => counter
                .gemini_request_detailed_with_cached(&request, cached)?
                .to_count(),
            None => counter.gemini_request(&request)?,
        }),
        Request::GeminiRequestDetailed {
            request,
            cached_tokens,
        } => serialize_json(&match cached_tokens {
            Some(cached) => counter.gemini_request_detailed_with_cached(&request, cached)?,
            None => counter.gemini_request_detailed(&request)?,
        }),
        Request::AnthropicMessages { request } => {
            serialize_json(&counter.anthropic_messages(&request)?)
        }
        Request::AnthropicMessagesDetailed { request } => {
            serialize_json(&counter.anthropic_messages_detailed(&request)?)
        }
        Request::Chat { request } => serialize_json(&counter.chat(&request)?),
        Request::ChatDetailed { request } => serialize_json(&counter.chat_detailed(&request)?),
        Request::OpenaiResponses {
            request,
            prior_tokens,
        } => serialize_json(&match prior_tokens {
            Some(prior) => counter.openai_responses_with_prior(&request, prior)?,
            None => counter.openai_responses(&request)?,
        }),
        Request::Structured { request } => serialize_json(&counter.count_request(&request)?),
        Request::Profile { request, prices } => {
            serialize_json(&counter.profile_request(&request, prices.as_ref())?)
        }
        Request::Trim { request, options } => {
            serialize_json(&counter.trim_request(&request, options)?)
        }
        Request::CountRequestsBatch { requests } => {
            serialize_json(&counter.count_requests_batch(&requests)?)
        }
        Request::TrimRequestsBatch { requests, options } => {
            serialize_json(&counter.trim_requests_batch(&requests, options)?)
        }
        Request::TokenSpans { text } => {
            let spans: Vec<[usize; 2]> = counter
                .token_spans(&text)?
                .into_iter()
                .map(|r| [r.start, r.end])
                .collect();
            serialize_json(&spans)
        }
        Request::TextWithSpecial { text, special } => {
            serialize_json(&counter.text_with_special(&text, special)?)
        }
        Request::EstimateSampled { text, options } => {
            serialize_json(&counter.estimate_sampled(&text, options)?)
        }
        Request::EstimateFileSampled { path, options } => {
            serialize_json(&counter.estimate_file_sampled(&path, options)?)
        }
        Request::CheckContextSampled {
            text,
            reserved_output,
            limits,
            options,
            provisional,
        } => {
            let res = if provisional {
                counter.check_context_sampled_provisional(
                    &text,
                    reserved_output,
                    limits,
                    options,
                )?
            } else {
                counter.check_context_sampled(&text, reserved_output, limits, options)?
            };
            serialize_json(&res)
        }
        Request::Recount { text } => counter.ffi_recount_json(&text),
        Request::Text { text, calibration } => serialize_json(&match calibration {
            Some(profile) => counter.calibrated_text(&text, &profile)?,
            None => counter.text(&text)?,
        }),
        Request::Speech { text, voice } => serialize_json(&counter.speech_request(&text, &voice)?),
        Request::RerankPair { query, document } => {
            serialize_json(&counter.rerank_pair(&query, &document)?)
        }
        Request::UserMessage { text, calibration } => serialize_json(&match calibration {
            Some(profile) => counter.calibrated_user_message(&text, &profile)?,
            None => counter.user_message(&text)?,
        }),
        Request::Image {
            width,
            height,
            detail,
        } => serialize_json(&counter.image(width, height, detail)?),
        Request::ImageFile { path, detail } => serialize_json(&counter.image_file(path, detail)?),
        Request::Audio {
            frames,
            sample_rate,
            direction,
            allow_resample,
        } => serialize_json(&counter.audio_resampled(
            frames,
            sample_rate,
            direction,
            allow_resample,
        )?),
        Request::AudioFile {
            path,
            direction,
            allow_resample,
        } => serialize_json(&counter.audio_file(path, direction, allow_resample)?),
        Request::Video {
            duration_ms,
            fps,
            width,
            height,
            detail,
        } => serialize_json(&counter.video(duration_ms, fps, width, height, detail)?),
        Request::WavFile { path, direction } => serialize_json(&counter.wav_file(path, direction)?),
        Request::PdfFile { path } => serialize_json(&counter.pdf_file(path)?),
    }
}

unsafe fn string<'a>(p: *const c_char) -> Result<&'a str, Error> {
    if p.is_null() {
        return Err(Error::Invalid("null string".into()));
    }
    unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|e| Error::Invalid(e.to_string()))
}
fn output_str(s: String) -> *mut c_char {
    catch_unwind(AssertUnwindSafe(|| {
        CString::new(s)
            .unwrap_or_else(|_| CString::new(r#"{"error":"serialization error"}"#).unwrap())
            .into_raw()
    }))
    .unwrap_or_else(|_| {
        CString::new(r#"{"error":"internal error"}"#)
            .unwrap()
            .into_raw()
    })
}
fn output(v: Value) -> *mut c_char {
    output_str(v.to_string())
}
fn output_error(e: &Error) -> *mut c_char {
    catch_unwind(AssertUnwindSafe(|| {
        let v = json!({"error": e.to_string()});
        CString::new(v.to_string())
            .unwrap_or_else(|_| CString::new(r#"{"error":"serialization error"}"#).unwrap())
            .into_raw()
    }))
    .unwrap_or_else(|_| {
        CString::new(r#"{"error":"internal error"}"#)
            .unwrap()
            .into_raw()
    })
}
fn trap<T>(f: impl FnOnce() -> Result<T, Error>) -> Result<T, Error> {
    catch_unwind(AssertUnwindSafe(f))
        .map_err(|_| Error::Invalid("internal tokenizer failure".into()))?
}

unsafe fn aligned_ref<'a, T>(p: *const T, msg: &str) -> Result<&'a T, Error> {
    if p.is_null() || !p.is_aligned() {
        return Err(Error::Invalid(msg.into()));
    }
    Ok(unsafe { &*p })
}

/// C callers can provide writable storage without initializing it first.
/// Require exclusive access to the slot for the resulting borrow, but never
/// form a reference to the destination value until we have written it.
unsafe fn aligned_out<'a, T: Copy>(p: *mut T, msg: &str) -> Result<&'a mut MaybeUninit<T>, Error> {
    if p.is_null() || !p.is_aligned() {
        return Err(Error::Invalid(msg.into()));
    }
    Ok(unsafe { &mut *p.cast::<MaybeUninit<T>>() })
}

fn json_str_result(f: impl FnOnce() -> Result<String, Error>) -> *mut c_char {
    match trap(f) {
        Ok(s) => output_str(s),
        Err(e) => output_error(&e),
    }
}

fn json_result(f: impl FnOnce() -> Result<Value, Error>) -> *mut c_char {
    match trap(f) {
        Ok(v) => output(v),
        Err(e) => output_error(&e),
    }
}

unsafe fn opt_string<'a>(p: *const c_char) -> Result<Option<&'a str>, Error> {
    if p.is_null() {
        Ok(None)
    } else {
        Ok(Some(unsafe { string(p)? }))
    }
}

unsafe fn parse_custom_format(
    format: *const c_char,
    pattern: *const c_char,
) -> Result<CustomFormat, Error> {
    CustomFormat::parse(unsafe { string(format)? }, unsafe { opt_string(pattern)? })
}

#[unsafe(no_mangle)]
pub extern "C" fn tocolo_v2_abi_version() -> u32 {
    2
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_open(
    id: *const c_char,
    cache: *const c_char,
    strict: u8,
    handle: *mut *mut Counter,
) -> *mut c_char {
    status(trap(|| {
        let dest = unsafe { aligned_out(handle, "missing handle destination")? };
        dest.write(ptr::null_mut());
        let cache = unsafe { opt_string(cache)? }
            .filter(|s| !s.is_empty())
            .map(Path::new);
        let counter = Counter::new(
            unsafe { string(id)? },
            Options {
                cache,
                exact_text: strict != 0,
            },
        )?;
        dest.write(Box::into_raw(Box::new(counter)));
        Ok(())
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_open_artifact(
    id: *const c_char,
    data: *const u8,
    len: usize,
    strict: u8,
    handle: *mut *mut Counter,
) -> *mut c_char {
    status(trap(|| {
        let dest = unsafe { aligned_out(handle, "missing handle destination")? };
        dest.write(ptr::null_mut());
        let bytes = unsafe { buffer(data, len)? };
        let counter = Counter::from_artifact_bytes(unsafe { string(id)? }, bytes, strict != 0)?;
        dest.write(Box::into_raw(Box::new(counter)));
        Ok(())
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_open_tokenizer_bytes(
    name: *const c_char,
    format: *const c_char,
    pattern: *const c_char,
    data: *const u8,
    len: usize,
    handle: *mut *mut Counter,
) -> *mut c_char {
    status(trap(|| {
        let dest = unsafe { aligned_out(handle, "missing handle destination")? };
        dest.write(ptr::null_mut());
        let fmt = unsafe { parse_custom_format(format, pattern)? };
        let bytes = unsafe { buffer(data, len)? };
        let counter = Counter::from_tokenizer_bytes(unsafe { string(name)? }, fmt, bytes)?;
        dest.write(Box::into_raw(Box::new(counter)));
        Ok(())
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_open_tokenizer_file(
    name: *const c_char,
    format: *const c_char,
    pattern: *const c_char,
    path: *const c_char,
    handle: *mut *mut Counter,
) -> *mut c_char {
    status(trap(|| {
        let dest = unsafe { aligned_out(handle, "missing handle destination")? };
        dest.write(ptr::null_mut());
        let fmt = unsafe { parse_custom_format(format, pattern)? };
        let counter = Counter::from_tokenizer_file(
            unsafe { string(name)? },
            fmt,
            Path::new(unsafe { string(path)? }),
        )?;
        dest.write(Box::into_raw(Box::new(counter)));
        Ok(())
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_counter_info(handle: *const Counter) -> *mut c_char {
    json_result(|| {
        let counter = unsafe { aligned_ref(handle, "closed counter")? };
        Ok(json!({
            "model": counter.model().id,
            "quality": counter.text_quality(),
            "unit": crate::CountUnit::Tokens,
            "method": counter.text_method(),
        }))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_pool_new(
    cache: *const c_char,
    out: *mut *mut crate::CounterPool,
) -> *mut c_char {
    status(trap(|| {
        let dest = unsafe { aligned_out(out, "null pool destination")? };
        dest.write(ptr::null_mut());
        let cache_dir = unsafe { string(cache)? };
        if cache_dir.is_empty() {
            return Err(Error::Invalid(
                "pool cache directory must not be empty".into(),
            ));
        }
        dest.write(Box::into_raw(Box::new(crate::CounterPool::new(cache_dir))));
        Ok(())
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_pool_open(
    pool: *const crate::CounterPool,
    id: *const c_char,
    strict: u8,
    out: *mut *mut Counter,
) -> *mut c_char {
    status(trap(|| {
        let dest = unsafe { aligned_out(out, "null counter destination")? };
        dest.write(ptr::null_mut());
        let pool = unsafe { aligned_ref(pool, "closed pool")? };
        dest.write(Box::into_raw(Box::new(
            pool.open(unsafe { string(id)? }, strict != 0)?,
        )));
        Ok(())
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_pool_len(
    pool: *const crate::CounterPool,
    out: *mut usize,
) -> *mut c_char {
    status(trap(|| {
        let pool = unsafe { aligned_ref(pool, "closed pool")? };
        let dest = unsafe { aligned_out(out, "null output")? };
        dest.write(pool.len());
        Ok(())
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_pool_preload(
    pool: *const crate::CounterPool,
    models_json: *const c_char,
    strict: u8,
) -> *mut c_char {
    status(trap(|| {
        let pool = unsafe { aligned_ref(pool, "closed pool")? };
        let models: Vec<String> = serde_json::from_str(unsafe { string(models_json)? })
            .map_err(|e| Error::Invalid(e.to_string()))?;
        pool.preload(&models, strict != 0)?;
        Ok(())
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_pool_evict(
    pool: *const crate::CounterPool,
    id: *const c_char,
    out_evicted: *mut u8,
) -> *mut c_char {
    status(trap(|| {
        let pool = unsafe { aligned_ref(pool, "closed pool")? };
        let evicted = pool.evict(unsafe { string(id)? })?;
        if !out_evicted.is_null() {
            unsafe { *out_evicted = u8::from(evicted) };
        }
        Ok(())
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_pool_clear(pool: *const crate::CounterPool) -> *mut c_char {
    status(trap(|| {
        let pool = unsafe { aligned_ref(pool, "closed pool")? };
        pool.clear();
        Ok(())
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_pool_close(pool: *mut crate::CounterPool) {
    if !pool.is_null() && pool.is_aligned() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(pool) })));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_count(
    handle: *const Counter,
    request: *const c_char,
) -> *mut c_char {
    json_str_result(|| {
        let counter = unsafe { aligned_ref(handle, "closed counter")? };
        counter.ffi_count_json(unsafe { string(request)? })
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_close(handle: *mut Counter) {
    if !handle.is_null() && handle.is_aligned() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(handle) })));
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_free(s: *mut c_char) {
    if !s.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { CString::from_raw(s) })));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_text(
    handle: *const Counter,
    utf8: *const u8,
    len: usize,
) -> *mut c_char {
    json_str_result(|| {
        let counter = unsafe { aligned_ref(handle, "closed counter")? };
        let text = utf8_text(unsafe { buffer(utf8, len)? })?;
        serialize_json(&counter.text(text)?)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_recount(
    handle: *const Counter,
    utf8: *const u8,
    len: usize,
) -> *mut c_char {
    json_str_result(|| {
        let counter = unsafe { aligned_ref(handle, "closed counter")? };
        let text = utf8_text(unsafe { buffer(utf8, len)? })?;
        counter.ffi_recount_json(text)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_rerank_pair(
    handle: *const Counter,
    query: *const u8,
    query_len: usize,
    document: *const u8,
    document_len: usize,
) -> *mut c_char {
    json_str_result(|| {
        let counter = unsafe { aligned_ref(handle, "closed counter")? };
        let query = utf8_text(unsafe { buffer(query, query_len)? })?;
        let document = utf8_text(unsafe { buffer(document, document_len)? })?;
        serialize_json(&counter.rerank_pair(query, document)?)
    })
}

// Long inputs cross the ABI even when budget checks or sampling only
// tokenize a small prefix. Keep the standard error offsets for invalid bytes.
fn utf8_text(bytes: &[u8]) -> Result<&str, Error> {
    simdutf8::compat::from_utf8(bytes).map_err(|e| Error::Invalid(e.to_string()))
}

unsafe fn buffer<'a>(p: *const u8, len: usize) -> Result<&'a [u8], Error> {
    if len == 0 {
        return Ok(&[]);
    }
    if p.is_null() || len > isize::MAX as usize {
        return Err(Error::Invalid("invalid byte buffer".into()));
    }
    Ok(unsafe { std::slice::from_raw_parts(p, len) })
}
fn status(result: Result<(), Error>) -> *mut c_char {
    match result {
        Ok(()) => ptr::null_mut(),
        Err(e) => output_error(&e),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_text_tokens(
    handle: *const Counter,
    data: *const u8,
    len: usize,
    out: *mut u64,
) -> *mut c_char {
    status(trap(|| {
        let counter = unsafe { aligned_ref(handle, "closed counter")? };
        if out.is_null() || !out.is_aligned() {
            return Err(Error::Invalid("null output".into()));
        }
        let tokens = {
            let text = utf8_text(unsafe { buffer(data, len)? })?;
            counter.text_tokens(text)?
        };
        unsafe { out.write(tokens) };
        Ok(())
    }))
}

/// Each end offset is relative to the beginning of the packed UTF-8 buffer.
/// Output is committed only after the entire input succeeds.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_text_batch(
    handle: *const Counter,
    data: *const u8,
    len: usize,
    ends: *const usize,
    n: usize,
    out: *mut u64,
) -> *mut c_char {
    status(trap(|| {
        let counter = unsafe { aligned_ref(handle, "closed counter")? };
        let bytes = unsafe { buffer(data, len)? };
        let text = utf8_text(bytes)?;
        if n == 0 && len == 0 {
            return Ok(());
        }
        if n == 0
            || ends.is_null()
            || !ends.is_aligned()
            || out.is_null()
            || !out.is_aligned()
            || n > isize::MAX as usize / std::mem::size_of::<&str>().max(std::mem::size_of::<u64>())
        {
            return Err(Error::Invalid("invalid batch buffers".into()));
        }
        let ends = unsafe { std::slice::from_raw_parts(ends, n) };
        if ends.last() != Some(&len) {
            return Err(Error::Invalid("incomplete batch offsets".into()));
        }
        let mut slices = Vec::with_capacity(n);
        let mut start = 0;
        for &end in ends {
            let input = text
                .get(start..end)
                .ok_or_else(|| Error::Invalid("invalid UTF-8 batch offsets".into()))?;
            slices.push(input);
            start = end;
        }
        let counts = counter.text_batch(&slices)?;
        unsafe { ptr::copy_nonoverlapping(counts.as_ptr(), out, n) };
        Ok(())
    }))
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct DirectSampleCheckParams {
    limits: Option<crate::ModelLimits>,
    #[serde(default)]
    options: crate::SampleOptions,
}

/// Direct UTF-8 buffer stratified sampling without JSON-serializing the input document.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_estimate_sampled(
    handle: *const Counter,
    data: *const u8,
    len: usize,
    options_json: *const c_char,
) -> *mut c_char {
    json_str_result(|| {
        let counter = unsafe { aligned_ref(handle, "closed counter")? };
        let text = utf8_text(unsafe { buffer(data, len)? })?;
        let options: crate::SampleOptions = match unsafe { opt_string(options_json)? } {
            Some(raw) if !raw.trim().is_empty() => {
                serde_json::from_str(raw).map_err(|e| Error::Invalid(e.to_string()))?
            }
            _ => crate::SampleOptions::default(),
        };
        serialize_json(&counter.estimate_sampled(text, options)?)
    })
}

/// Direct UTF-8 buffer sampled context-window check without JSON-serializing the input document.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_check_context_sampled(
    handle: *const Counter,
    data: *const u8,
    len: usize,
    reserved_output: u64,
    provisional: u8,
    options_json: *const c_char,
) -> *mut c_char {
    json_str_result(|| {
        let counter = unsafe { aligned_ref(handle, "closed counter")? };
        let text = utf8_text(unsafe { buffer(data, len)? })?;
        let params: DirectSampleCheckParams = match unsafe { opt_string(options_json)? } {
            Some(raw) if !raw.trim().is_empty() => {
                serde_json::from_str(raw).map_err(|e| Error::Invalid(e.to_string()))?
            }
            _ => DirectSampleCheckParams::default(),
        };
        let res = if provisional != 0 {
            counter.check_context_sampled_provisional(
                text,
                reserved_output,
                params.limits,
                params.options,
            )?
        } else {
            counter.check_context_sampled(text, reserved_output, params.limits, params.options)?
        };
        serialize_json(&res)
    })
}

/// Allocate a heap-backed `u64` array with an internal 1-element length header at `base[0]`
/// so `tocolo_v2_free_u64_array(ptr)` frees safely without caller-supplied length mismatches.
fn alloc_u64_array(vals: &[u64]) -> Result<*mut u64, Error> {
    if vals.is_empty() {
        return Ok(ptr::null_mut());
    }
    let total = vals
        .len()
        .checked_add(1)
        .ok_or_else(|| Error::Invalid("native output array size overflow".into()))?;
    let layout = std::alloc::Layout::array::<u64>(total)
        .map_err(|_| Error::Invalid("native output array layout overflow".into()))?;
    let base = unsafe { std::alloc::alloc(layout) as *mut u64 };
    if base.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    unsafe {
        base.write(vals.len() as u64);
        ptr::copy_nonoverlapping(vals.as_ptr(), base.add(1), vals.len());
        Ok(base.add(1))
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_free_u64_array(ptr: *mut u64) {
    if ptr.is_null() || !ptr.is_aligned() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        let base = ptr.sub(1);
        let len = usize::try_from(base.read()).unwrap_or(0);
        if let Some(total) = len.checked_add(1)
            && let Ok(layout) = std::alloc::Layout::array::<u64>(total)
        {
            std::alloc::dealloc(base.cast::<u8>(), layout);
        }
    }));
}

fn parse_special_mode(mode: u8) -> Result<crate::SpecialTokens, Error> {
    match mode {
        0 => Ok(crate::SpecialTokens::Default),
        1 => Ok(crate::SpecialTokens::OrdinaryOnly),
        2 => Ok(crate::SpecialTokens::AllowAll),
        other => Err(Error::Invalid(format!(
            "invalid special_mode {other} (expected 0=default, 1=ordinary_only, 2=allow_all)"
        ))),
    }
}

fn parse_chunk_boundary(boundary: u8) -> Result<crate::ChunkBoundary, Error> {
    match boundary {
        0 => Ok(crate::ChunkBoundary::Token),
        1 => Ok(crate::ChunkBoundary::Line),
        2 => Ok(crate::ChunkBoundary::Paragraph),
        3 => Ok(crate::ChunkBoundary::Sentence),
        other => Err(Error::Invalid(format!(
            "invalid chunk boundary {other} (expected 0=token, 1=line, 2=paragraph, 3=sentence)"
        ))),
    }
}

/// Direct UTF-8 buffer budget fit check without JSON serialization.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_fits(
    handle: *const Counter,
    data: *const u8,
    len: usize,
    budget: u64,
    out_fits: *mut u8,
) -> *mut c_char {
    status(trap(|| {
        let counter = unsafe { aligned_ref(handle, "closed counter")? };
        let dest = unsafe { aligned_out(out_fits, "null output")? };
        let text = utf8_text(unsafe { buffer(data, len)? })?;
        dest.write(u8::from(counter.fits(text, budget)?));
        Ok(())
    }))
}

/// Direct UTF-8 buffer prefix truncation returning the exact UTF-8 byte length of the prefix.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_truncate_byte_len(
    handle: *const Counter,
    data: *const u8,
    len: usize,
    budget: u64,
    out_byte_len: *mut usize,
) -> *mut c_char {
    status(trap(|| {
        let counter = unsafe { aligned_ref(handle, "closed counter")? };
        let dest = unsafe { aligned_out(out_byte_len, "null output")? };
        let text = utf8_text(unsafe { buffer(data, len)? })?;
        dest.write(counter.truncate(text, budget)?.len());
        Ok(())
    }))
}

/// Direct UTF-8 buffer token count with explicit special-token mode (`0=default, 1=ordinary_only, 2=allow_all`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_text_tokens_with_special(
    handle: *const Counter,
    data: *const u8,
    len: usize,
    special_mode: u8,
    out_tokens: *mut u64,
) -> *mut c_char {
    status(trap(|| {
        let counter = unsafe { aligned_ref(handle, "closed counter")? };
        let dest = unsafe { aligned_out(out_tokens, "null output")? };
        let mode = parse_special_mode(special_mode)?;
        let text = utf8_text(unsafe { buffer(data, len)? })?;
        dest.write(counter.text_tokens_with_special(text, mode)?);
        Ok(())
    }))
}

/// Direct UTF-8 buffer token spans returning flat `[start0, end0, ...]` (`2 * out_count` `u64`s).
/// Caller owns `*out_pairs` (NULL when `*out_count == 0`) and frees it via `tocolo_v2_free_u64_array`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_token_spans(
    handle: *const Counter,
    data: *const u8,
    len: usize,
    out_pairs: *mut *mut u64,
    out_count: *mut usize,
) -> *mut c_char {
    status(trap(|| {
        let pairs_dest = unsafe { aligned_out(out_pairs, "null pairs output")? };
        let count_dest = unsafe { aligned_out(out_count, "null count output")? };
        pairs_dest.write(ptr::null_mut());
        count_dest.write(0);
        let counter = unsafe { aligned_ref(handle, "closed counter")? };
        let text = utf8_text(unsafe { buffer(data, len)? })?;
        let spans = counter.token_spans(text)?;
        let count = spans.len();
        let mut flat = Vec::with_capacity(count.saturating_mul(2));
        for r in spans {
            flat.push(r.start as u64);
            flat.push(r.end as u64);
        }
        pairs_dest.write(alloc_u64_array(&flat)?);
        count_dest.write(count);
        Ok(())
    }))
}

/// Direct UTF-8 buffer fixed-budget chunking returning cumulative UTF-8 end byte offsets.
/// Caller owns `*out_ends` (NULL when `*out_count == 0`) and frees it via `tocolo_v2_free_u64_array`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_chunks_ends(
    handle: *const Counter,
    data: *const u8,
    len: usize,
    budget: u64,
    out_ends: *mut *mut u64,
    out_count: *mut usize,
) -> *mut c_char {
    status(trap(|| {
        let ends_dest = unsafe { aligned_out(out_ends, "null ends output")? };
        let count_dest = unsafe { aligned_out(out_count, "null count output")? };
        ends_dest.write(ptr::null_mut());
        count_dest.write(0);
        let counter = unsafe { aligned_ref(handle, "closed counter")? };
        let text = utf8_text(unsafe { buffer(data, len)? })?;
        let chunks = counter.chunks(text, budget)?;
        let count = chunks.len();
        let mut ends = Vec::with_capacity(count);
        let mut cur = 0usize;
        for ch in chunks {
            cur += ch.len();
            ends.push(cur as u64);
        }
        ends_dest.write(alloc_u64_array(&ends)?);
        count_dest.write(count);
        Ok(())
    }))
}

/// Direct UTF-8 buffer semantic/overlapping chunking returning flat `[start0, end0, tokens0, ...]`
/// (`3 * out_count` `u64`s). Caller frees `*out_triples` via `tocolo_v2_free_u64_array`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_chunk_with_meta(
    handle: *const Counter,
    data: *const u8,
    len: usize,
    max_tokens: u64,
    overlap_tokens: u64,
    boundary: u8,
    out_triples: *mut *mut u64,
    out_count: *mut usize,
) -> *mut c_char {
    status(trap(|| {
        let triples_dest = unsafe { aligned_out(out_triples, "null triples output")? };
        let count_dest = unsafe { aligned_out(out_count, "null count output")? };
        triples_dest.write(ptr::null_mut());
        count_dest.write(0);
        let counter = unsafe { aligned_ref(handle, "closed counter")? };
        let boundary = parse_chunk_boundary(boundary)?;
        let text = utf8_text(unsafe { buffer(data, len)? })?;
        let chunks = counter.chunk_with(
            text,
            crate::ChunkOptions {
                max_tokens,
                overlap_tokens,
                boundary,
            },
        )?;
        let count = chunks.len();
        let mut triples = Vec::with_capacity(count.saturating_mul(3));
        for ch in chunks {
            triples.push(ch.start_byte as u64);
            triples.push(ch.end_byte as u64);
            triples.push(ch.tokens);
        }
        triples_dest.write(alloc_u64_array(&triples)?);
        count_dest.write(count);
        Ok(())
    }))
}

#[unsafe(no_mangle)]
pub extern "C" fn tocolo_v2_models() -> *mut c_char {
    json_str_result(|| serialize_json(crate::models()))
}

#[unsafe(no_mangle)]
pub extern "C" fn tocolo_v2_artifacts() -> *mut c_char {
    json_str_result(|| serialize_json(crate::artifacts()))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_model_info(id: *const c_char) -> *mut c_char {
    json_result(|| {
        let id = unsafe { string(id)? };
        let (m, capabilities) =
            crate::model_info(id).ok_or_else(|| Error::UnknownModel(id.into()))?;
        let mut val = serde_json::to_value(m).map_err(|e| Error::Invalid(e.to_string()))?;
        if let Some(obj) = val.as_object_mut() {
            obj.insert(
                "capabilities".into(),
                serde_json::to_value(capabilities).map_err(|e| Error::Invalid(e.to_string()))?,
            );
        }
        Ok(val)
    })
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Media {
    Image {
        #[serde(default)]
        detail: Detail,
    },
    Wav {
        direction: AudioDirection,
    },
    Audio {
        direction: AudioDirection,
        #[serde(default)]
        allow_resample: bool,
    },
    Pdf {},
}

/// Borrow the encoded bytes for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_media(
    handle: *const Counter,
    data: *const u8,
    len: usize,
    options: *const c_char,
) -> *mut c_char {
    json_result(|| {
        let counter = unsafe { aligned_ref(handle, "closed counter")? };
        let bytes = unsafe { buffer(data, len)? };
        let media: Media = serde_json::from_str(unsafe { string(options)? })
            .map_err(|e| Error::Invalid(e.to_string()))?;
        Ok(match media {
            Media::Image { detail } => json!(counter.image_bytes(bytes, detail)?),
            Media::Wav { direction } => json!(counter.wav_bytes(bytes, direction)?),
            Media::Audio {
                direction,
                allow_resample,
            } => json!(counter.audio_bytes(bytes, direction, allow_resample)?),
            Media::Pdf {} => json!(counter.pdf_bytes(bytes)?),
        })
    })
}

/// Thread-safe FFI handle wrapping [`OwnedStreamCounter`] so concurrent calls from any host
/// language (Python, Go, Swift, Ruby, C/C++) never form aliasing `&mut` references in Rust.
pub struct FfiStream(std::sync::Mutex<OwnedStreamCounter>);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_stream_new(
    handle: *const Counter,
    out: *mut *mut FfiStream,
) -> *mut c_char {
    status(trap(|| {
        let dest = unsafe { aligned_out(out, "null stream destination")? };
        dest.write(ptr::null_mut());
        let counter = unsafe { aligned_ref(handle, "closed counter")? };
        dest.write(Box::into_raw(Box::new(FfiStream(std::sync::Mutex::new(
            counter.stream_owned(),
        )))));
        Ok(())
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_stream_push(
    stream: *mut FfiStream,
    utf8: *const u8,
    len: usize,
    out: *mut u64,
) -> *mut c_char {
    status(trap(|| {
        let stream = unsafe { aligned_ref(stream, "closed stream")? };
        if out.is_null() || !out.is_aligned() {
            return Err(Error::Invalid("null output".into()));
        }
        let tokens = {
            let delta = utf8_text(unsafe { buffer(utf8, len)? })?;
            let mut guard = stream.0.lock().unwrap_or_else(|e| e.into_inner());
            guard.push(delta)?
        };
        unsafe { out.write(tokens) };
        Ok(())
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_stream_push_bytes(
    stream: *mut FfiStream,
    bytes: *const u8,
    len: usize,
    out: *mut u64,
) -> *mut c_char {
    status(trap(|| {
        let stream = unsafe { aligned_ref(stream, "closed stream")? };
        if out.is_null() || !out.is_aligned() {
            return Err(Error::Invalid("null output".into()));
        }
        let tokens = {
            let raw = unsafe { buffer(bytes, len)? };
            let mut guard = stream.0.lock().unwrap_or_else(|e| e.into_inner());
            guard.push_bytes(raw)?
        };
        unsafe { out.write(tokens) };
        Ok(())
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_stream_feed(
    stream: *mut FfiStream,
    utf8: *const u8,
    len: usize,
) -> *mut c_char {
    status(trap(|| {
        let stream = unsafe { aligned_ref(stream, "closed stream")? };
        let delta = utf8_text(unsafe { buffer(utf8, len)? })?;
        let mut guard = stream.0.lock().unwrap_or_else(|e| e.into_inner());
        guard.feed(delta)
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_stream_feed_bytes(
    stream: *mut FfiStream,
    bytes: *const u8,
    len: usize,
) -> *mut c_char {
    status(trap(|| {
        let stream = unsafe { aligned_ref(stream, "closed stream")? };
        let raw = unsafe { buffer(bytes, len)? };
        let mut guard = stream.0.lock().unwrap_or_else(|e| e.into_inner());
        guard.feed_bytes(raw)
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_stream_reset(stream: *mut FfiStream) -> *mut c_char {
    status(trap(|| {
        let stream = unsafe { aligned_ref(stream, "closed stream")? };
        let mut guard = stream.0.lock().unwrap_or_else(|e| e.into_inner());
        guard.reset();
        Ok(())
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_stream_tokens(
    stream: *const FfiStream,
    out: *mut u64,
) -> *mut c_char {
    status(trap(|| {
        let stream = unsafe { aligned_ref(stream, "closed stream")? };
        let dest = unsafe { aligned_out(out, "null output")? };
        let guard = stream.0.lock().unwrap_or_else(|e| e.into_inner());
        dest.write(guard.tokens()?);
        Ok(())
    }))
}

/// O(1) non-flushing read of streamed `total_bytes` and/or `chunk_count`.
/// Either out pointer may be NULL, but not both.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_stream_counters(
    stream: *const FfiStream,
    out_total_bytes: *mut u64,
    out_chunk_count: *mut u64,
) -> *mut c_char {
    status(trap(|| {
        let stream = unsafe { aligned_ref(stream, "closed stream")? };
        if out_total_bytes.is_null() && out_chunk_count.is_null() {
            return Err(Error::Invalid("null output".into()));
        }
        if (!out_total_bytes.is_null() && !out_total_bytes.is_aligned())
            || (!out_chunk_count.is_null() && !out_chunk_count.is_aligned())
        {
            return Err(Error::Invalid("unaligned output".into()));
        }
        let guard = stream.0.lock().unwrap_or_else(|e| e.into_inner());
        let tb = guard.total_bytes();
        let cc = guard.chunk_count();
        drop(guard);
        if !out_total_bytes.is_null() {
            unsafe { out_total_bytes.write(tb) };
        }
        if !out_chunk_count.is_null() {
            unsafe { out_chunk_count.write(cc) };
        }
        Ok(())
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_stream_stats(stream: *const FfiStream) -> *mut c_char {
    json_result(|| {
        let stream = unsafe { aligned_ref(stream, "closed stream")? };
        let guard = stream.0.lock().unwrap_or_else(|e| e.into_inner());
        let count = guard.snapshot()?;
        Ok(json!({
            "tokens": count.tokens,
            "quality": count.quality,
            "unit": count.unit,
            "method": count.method,
            "total_bytes": guard.total_bytes(),
            "chunk_count": guard.chunk_count(),
        }))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_stream_cost(
    stream: *const FfiStream,
    prices_json: *const c_char,
) -> *mut c_char {
    json_str_result(|| {
        let stream = unsafe { aligned_ref(stream, "closed stream")? };
        let sheet = unsafe { opt_string(prices_json)? }
            .map(crate::PriceSheet::from_json)
            .transpose()?;
        let guard = stream.0.lock().unwrap_or_else(|e| e.into_inner());
        serialize_json(&guard.estimate_output_cost(sheet.as_ref())?)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_stream_cost_with_input(
    stream: *const FfiStream,
    input_tokens: u64,
    prices_json: *const c_char,
) -> *mut c_char {
    json_str_result(|| {
        let stream = unsafe { aligned_ref(stream, "closed stream")? };
        let sheet = unsafe { opt_string(prices_json)? }
            .map(crate::PriceSheet::from_json)
            .transpose()?;
        let guard = stream.0.lock().unwrap_or_else(|e| e.into_inner());
        serialize_json(&guard.estimate_cost_with_input(input_tokens, sheet.as_ref())?)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_stream_finish(stream: *mut FfiStream) -> *mut c_char {
    json_str_result(|| {
        let stream = unsafe { aligned_ref(stream, "closed stream")? };
        let mut guard = stream.0.lock().unwrap_or_else(|e| e.into_inner());
        serialize_json(&guard.finish_in_place()?)
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CompareFfiRequest {
    models: Vec<String>,
    text: Option<String>,
    request: Option<crate::Request>,
    cache: Option<PathBuf>,
    #[serde(default)]
    exact_text: bool,
    #[serde(default)]
    output_tokens: u64,
    #[serde(default)]
    cache_read_tokens: u64,
    #[serde(default)]
    batch_pricing: bool,
    prices: Option<crate::PriceSheet>,
    #[serde(default)]
    only_fitting: bool,
    #[serde(default)]
    sort_by_cost: bool,
}

fn run_compare(
    pool: Option<&crate::CounterPool>,
    req: CompareFfiRequest,
    text_override: Option<&str>,
) -> Result<Vec<crate::ModelComparison>, Error> {
    let opts = crate::CompareOptions {
        output_tokens: req.output_tokens,
        cache_read_tokens: req.cache_read_tokens,
        batch_pricing: req.batch_pricing,
        price_sheet: req.prices.as_ref(),
        only_fitting: req.only_fitting,
        sort_by_cost: req.sort_by_cost,
    };
    let cache_dir = req.cache.as_deref().filter(|p| !p.as_os_str().is_empty());
    let ids: Vec<&str> = req.models.iter().map(String::as_str).collect();
    if let Some(text) = text_override {
        if req.text.is_some() || req.request.is_some() {
            return Err(Error::Invalid(
                "compare_text options_json must omit `text` and `request`".into(),
            ));
        }
        return match pool {
            Some(p) => p.compare_text(&ids, text, req.exact_text, opts),
            None => {
                if let Some(dir) = cache_dir
                    && req.models.len() >= 2
                {
                    let tmp = crate::CounterPool::new(dir);
                    return tmp.compare_text(&ids, text, req.exact_text, opts);
                }
                let counters = req
                    .models
                    .iter()
                    .map(|id| {
                        Counter::new(
                            id,
                            Options {
                                cache: cache_dir,
                                exact_text: req.exact_text,
                            },
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                crate::compare_text(&counters, text, opts)
            }
        };
    }
    match (req.text.as_deref(), req.request.as_ref()) {
        (Some(text), None) => match pool {
            Some(p) => p.compare_text(&ids, text, req.exact_text, opts),
            None => {
                if let Some(dir) = cache_dir
                    && req.models.len() >= 2
                {
                    let tmp = crate::CounterPool::new(dir);
                    return tmp.compare_text(&ids, text, req.exact_text, opts);
                }
                let counters = req
                    .models
                    .iter()
                    .map(|id| {
                        Counter::new(
                            id,
                            Options {
                                cache: cache_dir,
                                exact_text: req.exact_text,
                            },
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                crate::compare_text(&counters, text, opts)
            }
        },
        (None, Some(request)) => match pool {
            Some(p) => p.compare_request(&ids, request, req.exact_text, opts),
            None => {
                if let Some(dir) = cache_dir
                    && req.models.len() >= 2
                {
                    let tmp = crate::CounterPool::new(dir);
                    return tmp.compare_request(&ids, request, req.exact_text, opts);
                }
                let counters = req
                    .models
                    .iter()
                    .map(|id| {
                        Counter::new(
                            id,
                            Options {
                                cache: cache_dir,
                                exact_text: req.exact_text,
                            },
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                crate::compare_request(&counters, request, opts)
            }
        },
        _ => Err(Error::Invalid(
            "compare requires exactly one of `text` or `request`".into(),
        )),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_compare(options_json: *const c_char) -> *mut c_char {
    json_str_result(|| {
        let req: CompareFfiRequest = serde_json::from_str(unsafe { string(options_json)? })
            .map_err(|e| Error::Invalid(e.to_string()))?;
        serialize_json(&run_compare(None, req, None)?)
    })
}

/// Direct UTF-8 buffer multi-model text comparison without JSON-escaping the document.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_compare_text(
    data: *const u8,
    len: usize,
    options_json: *const c_char,
) -> *mut c_char {
    json_str_result(|| {
        let text = utf8_text(unsafe { buffer(data, len)? })?;
        let req: CompareFfiRequest = serde_json::from_str(unsafe { string(options_json)? })
            .map_err(|e| Error::Invalid(e.to_string()))?;
        serialize_json(&run_compare(None, req, Some(text))?)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_pool_compare(
    pool: *const crate::CounterPool,
    options_json: *const c_char,
) -> *mut c_char {
    json_str_result(|| {
        let pool = unsafe { aligned_ref(pool, "closed pool")? };
        let req: CompareFfiRequest = serde_json::from_str(unsafe { string(options_json)? })
            .map_err(|e| Error::Invalid(e.to_string()))?;
        if req.cache.is_some() {
            return Err(Error::Invalid(
                "pool compare uses the pool cache; omit `cache`".into(),
            ));
        }
        serialize_json(&run_compare(Some(pool), req, None)?)
    })
}

/// Direct UTF-8 buffer pooled multi-model text comparison without JSON-escaping the document.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_pool_compare_text(
    pool: *const crate::CounterPool,
    data: *const u8,
    len: usize,
    options_json: *const c_char,
) -> *mut c_char {
    json_str_result(|| {
        let pool = unsafe { aligned_ref(pool, "closed pool")? };
        let text = utf8_text(unsafe { buffer(data, len)? })?;
        let req: CompareFfiRequest = serde_json::from_str(unsafe { string(options_json)? })
            .map_err(|e| Error::Invalid(e.to_string()))?;
        if req.cache.is_some() {
            return Err(Error::Invalid(
                "pool compare uses the pool cache; omit `cache`".into(),
            ));
        }
        serialize_json(&run_compare(Some(pool), req, Some(text))?)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_v2_stream_close(stream: *mut FfiStream) {
    if !stream.is_null() && stream.is_aligned() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(stream) })));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_buffers_match_standard_validation_across_block_boundaries() {
        let tails: &[&[u8]] = &[
            "한글\0🦀".as_bytes(),
            b"\x80",
            b"\xc0\xaf",
            b"\xed\xa0\x80",
            b"\xf4\x90\x80\x80",
            b"\xf0\x9f\x92",
            b"\xe2\x82!",
            b"\xf0\x90\x80!",
        ];
        for prefix in 0..=131 {
            for tail in tails {
                let mut bytes = vec![b'x'; prefix + 1];
                bytes.extend_from_slice(tail);
                for extra in [0, 129] {
                    bytes.resize(bytes.len() + extra, b'y');
                    // Exercise non-aligned buffers, truncated tails, and interior errors.
                    let input = &bytes[1..];
                    match (std::str::from_utf8(input), utf8_text(input)) {
                        (Ok(expected), Ok(text)) => assert_eq!(text, expected),
                        (Err(expected), Err(Error::Invalid(reason))) => {
                            assert_eq!(reason, expected.to_string());
                        }
                        result => panic!("validation mismatch for {input:?}: {result:?}"),
                    }
                }
            }
        }
    }

    #[test]
    fn failed_batch_never_partially_writes_native_outputs() {
        let c = Counter::new("gpt-4o", Options::default()).unwrap();
        let mut counts = [91, 92];
        let bytes = "aé".as_bytes();
        for ends in [[1, 2], [2, 3], [3, 2], [4, 3]] {
            let error = unsafe {
                tocolo_v2_text_batch(
                    &c,
                    bytes.as_ptr(),
                    bytes.len(),
                    ends.as_ptr(),
                    2,
                    counts.as_mut_ptr(),
                )
            };
            assert!(!error.is_null());
            unsafe { tocolo_v2_free(error) };
            assert_eq!(counts, [91, 92]);
        }
        let mut out = 42;
        let error = unsafe { tocolo_v2_text_tokens(&c, [0xff].as_ptr(), 1, &mut out) };
        assert!(!error.is_null());
        unsafe { tocolo_v2_free(error) };
        assert_eq!(out, 42);
        assert_eq!(tocolo_v2_abi_version(), 2);
        let info_ptr = unsafe { tocolo_v2_counter_info(&c) };
        let info: Value =
            serde_json::from_str(unsafe { CStr::from_ptr(info_ptr) }.to_str().unwrap()).unwrap();
        unsafe { tocolo_v2_free(info_ptr) };
        assert_eq!(info["model"], "gpt-4o");
        assert_eq!(info["quality"], "exact");
        assert_eq!(info["method"], "o200k_base");
    }

    #[test]
    fn ffi_null_guards_artifact_validation_pool_and_stream_safety() {
        use std::ffi::CString;

        let take_err = |ptr: *mut c_char| -> String {
            assert!(!ptr.is_null());
            let s = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
            unsafe { tocolo_v2_free(ptr) };
            s
        };
        let take_json = |ptr: *mut c_char| -> Value {
            let s = take_err(ptr);
            serde_json::from_str(&s).unwrap()
        };

        // 1. NULL pointer guards across entry points.
        let mut handle: *mut Counter = ptr::null_mut();
        let gpt = CString::new("gpt-4o").unwrap();
        let err = take_err(unsafe { tocolo_v2_open(ptr::null(), ptr::null(), 0, &mut handle) });
        assert!(err.contains("null"));
        assert!(handle.is_null());
        let err =
            take_err(unsafe { tocolo_v2_open(gpt.as_ptr(), ptr::null(), 0, ptr::null_mut()) });
        assert!(!err.is_empty());

        let mut out_tok = 0u64;
        let err = take_err(unsafe {
            tocolo_v2_text_tokens(ptr::null(), b"hi".as_ptr(), 2, &mut out_tok)
        });
        assert!(err.contains("closed"));
        let res = take_json(unsafe { tocolo_v2_media(ptr::null(), b"x".as_ptr(), 1, ptr::null()) });
        assert!(res["error"].is_string());

        // 2. Corrupt SHA-256 bytes rejected by tocolo_v2_open_artifact.
        let qwen = CString::new("Qwen/Qwen3-8B").unwrap();
        let err = take_err(unsafe {
            tocolo_v2_open_artifact(qwen.as_ptr(), b"corrupt".as_ptr(), 7, 1, &mut handle)
        });
        assert!(!err.is_empty());
        assert!(handle.is_null());

        // 3. Open valid counter, test compare mutual-exclusion, pool_compare cache rejection, and stream lifecycle.
        let ok = unsafe { tocolo_v2_open(gpt.as_ptr(), ptr::null(), 1, &mut handle) };
        assert!(ok.is_null());
        assert!(!handle.is_null());

        let bad_cmp =
            CString::new(r#"{"models":["gpt-4o"],"text":"a","request":{"messages":[]}}"#).unwrap();
        let res = take_json(unsafe { tocolo_v2_compare(bad_cmp.as_ptr()) });
        assert!(res["error"].as_str().unwrap().contains("exactly one"));

        let tmp = tempfile::tempdir().unwrap();
        let cache_c = CString::new(tmp.path().to_str().unwrap()).unwrap();
        let mut pool: *mut crate::CounterPool = ptr::null_mut();
        assert!(unsafe { tocolo_v2_pool_new(cache_c.as_ptr(), &mut pool) }.is_null());
        let bad_pool_cmp =
            CString::new(r#"{"models":["gpt-4o"],"text":"hi","cache":"/tmp"}"#).unwrap();
        let res = take_json(unsafe { tocolo_v2_pool_compare(pool, bad_pool_cmp.as_ptr()) });
        assert!(res["error"].as_str().unwrap().contains("omit `cache`"));
        unsafe { tocolo_v2_pool_close(pool) };

        let mut stream: *mut FfiStream = ptr::null_mut();
        assert!(unsafe { tocolo_v2_stream_new(handle, &mut stream) }.is_null());
        let rocket = "🚀".as_bytes();
        assert!(
            unsafe { tocolo_v2_stream_push_bytes(stream, rocket.as_ptr(), 2, &mut out_tok) }
                .is_null()
        );
        // Pushing str while partial UTF-8 is buffered must fail cleanly.
        let err =
            take_err(unsafe { tocolo_v2_stream_push(stream, b"x".as_ptr(), 1, &mut out_tok) });
        assert!(!err.is_empty());
        // Completing the rocket succeeds, finish succeeds, double finish & post-finish push fail, reset recovers.
        assert!(
            unsafe { tocolo_v2_stream_push_bytes(stream, rocket[2..].as_ptr(), 2, &mut out_tok) }
                .is_null()
        );
        let fin = take_json(unsafe { tocolo_v2_stream_finish(stream) });
        assert!(fin["tokens"].as_u64().unwrap() > 0);
        let fin2 = take_json(unsafe { tocolo_v2_stream_finish(stream) });
        assert!(fin2["error"].as_str().unwrap().contains("finished"));
        let err =
            take_err(unsafe { tocolo_v2_stream_push(stream, b"a".as_ptr(), 1, &mut out_tok) });
        assert!(err.contains("finished"));
        assert!(unsafe { tocolo_v2_stream_reset(stream) }.is_null());
        assert!(
            unsafe { tocolo_v2_stream_push(stream, b"hello world".as_ptr(), 11, &mut out_tok) }
                .is_null()
        );
        assert_eq!(out_tok, 2);
        unsafe {
            tocolo_v2_stream_close(stream);
            tocolo_v2_close(handle);
        }
    }

    #[test]
    fn wave4_binary_ffi_fast_paths_and_guards() {
        use std::ffi::CString;

        let c = Counter::new("gpt-4o", Options::default()).unwrap();
        let text = "Hello world! Café 日本語 🚀\nSecond line here.";
        let raw = text.as_bytes();

        // 1. tocolo_v2_fits & tocolo_v2_truncate_byte_len
        let mut fits_val = 99u8;
        assert!(
            unsafe { tocolo_v2_fits(&c, raw.as_ptr(), raw.len(), 100, &mut fits_val) }.is_null()
        );
        assert_eq!(fits_val, 1);
        assert!(unsafe { tocolo_v2_fits(&c, raw.as_ptr(), raw.len(), 2, &mut fits_val) }.is_null());
        assert_eq!(fits_val, 0);

        let mut byte_len = 0usize;
        assert!(
            unsafe { tocolo_v2_truncate_byte_len(&c, raw.as_ptr(), raw.len(), 3, &mut byte_len) }
                .is_null()
        );
        assert_eq!(&text[..byte_len], c.truncate(text, 3).unwrap());

        // 2. tocolo_v2_text_tokens_with_special
        let sp = "hi <|endoftext|> bye";
        let mut t_def = 0u64;
        let mut t_ord = 0u64;
        let mut t_all = 0u64;
        assert!(
            unsafe { tocolo_v2_text_tokens_with_special(&c, sp.as_ptr(), sp.len(), 0, &mut t_def) }
                .is_null()
        );
        assert!(
            unsafe { tocolo_v2_text_tokens_with_special(&c, sp.as_ptr(), sp.len(), 1, &mut t_ord) }
                .is_null()
        );
        assert!(
            unsafe { tocolo_v2_text_tokens_with_special(&c, sp.as_ptr(), sp.len(), 2, &mut t_all) }
                .is_null()
        );
        assert_eq!(t_def, t_ord);
        assert!(t_all < t_ord);
        let bad_mode =
            unsafe { tocolo_v2_text_tokens_with_special(&c, sp.as_ptr(), sp.len(), 9, &mut t_all) };
        assert!(!bad_mode.is_null());
        unsafe { tocolo_v2_free(bad_mode) };

        // 3. tocolo_v2_token_spans + tocolo_v2_free_u64_array
        let mut pairs: *mut u64 = ptr::null_mut();
        let mut span_cnt = 0usize;
        assert!(
            unsafe {
                tocolo_v2_token_spans(&c, raw.as_ptr(), raw.len(), &mut pairs, &mut span_cnt)
            }
            .is_null()
        );
        let expected_spans = c.token_spans(text).unwrap();
        assert_eq!(span_cnt, expected_spans.len());
        let slice = unsafe { std::slice::from_raw_parts(pairs, span_cnt * 2) };
        for (i, r) in expected_spans.iter().enumerate() {
            assert_eq!(slice[i * 2] as usize, r.start);
            assert_eq!(slice[i * 2 + 1] as usize, r.end);
        }
        unsafe { tocolo_v2_free_u64_array(pairs) };

        // Empty input returns NULL array pointer and 0 count; free(NULL) is a safe no-op.
        assert!(
            unsafe { tocolo_v2_token_spans(&c, ptr::null(), 0, &mut pairs, &mut span_cnt) }
                .is_null()
        );
        assert!(pairs.is_null() && span_cnt == 0);
        unsafe { tocolo_v2_free_u64_array(ptr::null_mut()) };

        // 4. tocolo_v2_chunks_ends & tocolo_v2_chunk_with_meta
        let mut ends: *mut u64 = ptr::null_mut();
        let mut end_cnt = 0usize;
        assert!(
            unsafe {
                tocolo_v2_chunks_ends(&c, raw.as_ptr(), raw.len(), 4, &mut ends, &mut end_cnt)
            }
            .is_null()
        );
        let expected_chunks = c.chunks(text, 4).unwrap();
        assert_eq!(end_cnt, expected_chunks.len());
        let ends_slice = unsafe { std::slice::from_raw_parts(ends, end_cnt) };
        let mut prev = 0usize;
        for (i, &e) in ends_slice.iter().enumerate() {
            assert_eq!(&text[prev..e as usize], expected_chunks[i]);
            prev = e as usize;
        }
        unsafe { tocolo_v2_free_u64_array(ends) };

        let mut triples: *mut u64 = ptr::null_mut();
        let mut meta_cnt = 0usize;
        assert!(
            unsafe {
                tocolo_v2_chunk_with_meta(
                    &c,
                    raw.as_ptr(),
                    raw.len(),
                    6,
                    2,
                    1,
                    &mut triples,
                    &mut meta_cnt,
                )
            }
            .is_null()
        );
        let expected_meta = c
            .chunk_with(
                text,
                crate::ChunkOptions {
                    max_tokens: 6,
                    overlap_tokens: 2,
                    boundary: crate::ChunkBoundary::Line,
                },
            )
            .unwrap();
        assert_eq!(meta_cnt, expected_meta.len());
        let tri_slice = unsafe { std::slice::from_raw_parts(triples, meta_cnt * 3) };
        for (i, ch) in expected_meta.iter().enumerate() {
            assert_eq!(tri_slice[i * 3] as usize, ch.start_byte);
            assert_eq!(tri_slice[i * 3 + 1] as usize, ch.end_byte);
            assert_eq!(tri_slice[i * 3 + 2], ch.tokens);
        }
        unsafe { tocolo_v2_free_u64_array(triples) };

        // 5. tocolo_v2_stream_counters (O(1) non-flushing)
        let mut stream: *mut FfiStream = ptr::null_mut();
        assert!(unsafe { tocolo_v2_stream_new(&c, &mut stream) }.is_null());
        assert!(unsafe { tocolo_v2_stream_feed(stream, b"hello".as_ptr(), 5) }.is_null());
        assert!(unsafe { tocolo_v2_stream_feed(stream, b" world".as_ptr(), 6) }.is_null());
        let mut tb = 0u64;
        let mut cc = 0u64;
        assert!(unsafe { tocolo_v2_stream_counters(stream, &mut tb, &mut cc) }.is_null());
        assert_eq!((tb, cc), (11, 2));
        // Both null rejected cleanly.
        let both_null =
            unsafe { tocolo_v2_stream_counters(stream, ptr::null_mut(), ptr::null_mut()) };
        assert!(!both_null.is_null());
        unsafe { tocolo_v2_free(both_null) };
        unsafe { tocolo_v2_stream_close(stream) };

        // 6. tocolo_v2_compare_text & tocolo_v2_pool_compare_text
        let opts =
            CString::new(r#"{"models":["gpt-4o","claude-opus-5-5"],"sort_by_cost":true}"#).unwrap();
        let res_ptr = unsafe { tocolo_v2_compare_text(raw.as_ptr(), raw.len(), opts.as_ptr()) };
        assert!(!res_ptr.is_null());
        let res_val: Value =
            serde_json::from_str(unsafe { CStr::from_ptr(res_ptr) }.to_str().unwrap()).unwrap();
        unsafe { tocolo_v2_free(res_ptr) };
        assert_eq!(res_val.as_array().unwrap().len(), 2);

        let tmp = tempfile::tempdir().unwrap();
        let cache_c = CString::new(tmp.path().to_str().unwrap()).unwrap();
        let mut pool: *mut crate::CounterPool = ptr::null_mut();
        assert!(unsafe { tocolo_v2_pool_new(cache_c.as_ptr(), &mut pool) }.is_null());
        let pool_ptr =
            unsafe { tocolo_v2_pool_compare_text(pool, raw.as_ptr(), raw.len(), opts.as_ptr()) };
        assert!(!pool_ptr.is_null());
        let pool_val: Value =
            serde_json::from_str(unsafe { CStr::from_ptr(pool_ptr) }.to_str().unwrap()).unwrap();
        unsafe { tocolo_v2_free(pool_ptr) };
        assert_eq!(pool_val, res_val);
        unsafe { tocolo_v2_pool_close(pool) };
    }
}
