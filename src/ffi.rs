//! C ABI used by the native Python and Node packages.
use crate::{AudioDirection, Counter, CustomFormat, Detail, Error, Options, OwnedStreamCounter};
use serde::{Deserialize, Deserializer};
use serde_json::{Value, json};
use std::{
    ffi::{CStr, CString, c_char},
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
    ptr,
};

#[derive(Deserialize)]
#[serde(untagged)]
enum U128Input {
    Num(u128),
    Str(String),
}

impl U128Input {
    fn into_u128(self) -> Result<u128, String> {
        match self {
            Self::Num(n) => Ok(n),
            Self::Str(s) => s.parse::<u128>().map_err(|e| e.to_string()),
        }
    }
}

fn de_u128<'de, D: Deserializer<'de>>(d: D) -> Result<u128, D::Error> {
    U128Input::deserialize(d)?
        .into_u128()
        .map_err(serde::de::Error::custom)
}

fn de_u128_vec<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u128>, D::Error> {
    Vec::<U128Input>::deserialize(d)?
        .into_iter()
        .map(U128Input::into_u128)
        .collect::<Result<Vec<_>, _>>()
        .map_err(serde::de::Error::custom)
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    CheckContext {
        input_tokens: u64,
        reserved_output: u64,
        limits: Option<crate::ModelLimits>,
    },
    Cost {
        usage: crate::Usage,
        prices: Option<crate::PriceSheet>,
    },
    PlanBatch {
        tokens: Vec<u64>,
        planner: crate::BatchPlanner,
        order: crate::BatchOrder,
    },
    PlanBatchWithCosts {
        tokens: Vec<u64>,
        #[serde(deserialize_with = "de_u128_vec")]
        costs_trillionths: Vec<u128>,
        #[serde(deserialize_with = "de_u128")]
        max_cost_trillionths: u128,
        planner: crate::BatchPlanner,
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
    },
    GeminiRequestDetailed {
        request: Box<crate::GeminiRequest>,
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
fn dispatch(counter: &Counter, input: &str) -> Result<Value, Error> {
    let req: Request = serde_json::from_str(input).map_err(|e| Error::Invalid(e.to_string()))?;
    Ok(match req {
        Request::CheckContext {
            input_tokens,
            reserved_output,
            limits,
        } => json!(
            limits
                .or(counter.model().limits)
                .unwrap_or_default()
                .check(input_tokens, reserved_output)?
        ),
        Request::Cost { usage, prices } => json!(
            prices
                .as_ref()
                .unwrap_or_else(|| crate::PriceSheet::bundled())
                .estimate(&counter.model().id, &usage)?
        ),
        Request::PlanBatch {
            tokens,
            planner,
            order,
        } => json!(planner.plan(&tokens, order)?),
        Request::PlanBatchWithCosts {
            tokens,
            costs_trillionths,
            max_cost_trillionths,
            planner,
            order,
        } => json!(planner.plan_with_costs(
            &tokens,
            &costs_trillionths,
            max_cost_trillionths,
            order
        )?),
        Request::Fits { text, budget } => json!(counter.fits(&text, budget)?),
        Request::Truncate { text, budget } => json!(counter.truncate(&text, budget)?),
        Request::Chunks { text, budget } => json!(counter.chunks(&text, budget)?),
        Request::ChunkWith { text, options } => json!(counter.chunk_with(&text, options)?),
        Request::Gemini { request } => json!(counter.gemini_request(&request)?),
        Request::GeminiRequestDetailed { request } => {
            json!(counter.gemini_request_detailed(&request)?)
        }
        Request::AnthropicMessages { request } => json!(counter.anthropic_messages(&request)?),
        Request::AnthropicMessagesDetailed { request } => {
            json!(counter.anthropic_messages_detailed(&request)?)
        }
        Request::Chat { request } => json!(counter.chat(&request)?),
        Request::ChatDetailed { request } => json!(counter.chat_detailed(&request)?),
        Request::OpenaiResponses { request } => json!(counter.openai_responses(&request)?),
        Request::Structured { request } => json!(counter.count_request(&request)?),
        Request::Profile { request, prices } => {
            json!(counter.profile_request(&request, prices.as_ref())?)
        }
        Request::Trim { request, options } => {
            json!(counter.trim_request(&request, options)?)
        }
        Request::CountRequestsBatch { requests } => {
            json!(counter.count_requests_batch(&requests)?)
        }
        Request::TrimRequestsBatch { requests, options } => {
            json!(counter.trim_requests_batch(&requests, options)?)
        }
        Request::TokenSpans { text } => {
            let spans: Vec<[usize; 2]> = counter
                .token_spans(&text)?
                .into_iter()
                .map(|r| [r.start, r.end])
                .collect();
            json!(spans)
        }
        Request::Text { text, calibration } => json!(match calibration {
            Some(profile) => counter.calibrated_text(&text, &profile)?,
            None => counter.text(&text)?,
        }),
        Request::Speech { text, voice } => json!(counter.speech_request(&text, &voice)?),
        Request::UserMessage { text, calibration } => json!(match calibration {
            Some(profile) => counter.calibrated_user_message(&text, &profile)?,
            None => counter.user_message(&text)?,
        }),
        Request::Image {
            width,
            height,
            detail,
        } => json!(counter.image(width, height, detail)?),
        Request::ImageFile { path, detail } => json!(counter.image_file(path, detail)?),
        Request::Audio {
            frames,
            sample_rate,
            direction,
            allow_resample,
        } => json!(counter.audio_resampled(frames, sample_rate, direction, allow_resample)?),
        Request::AudioFile {
            path,
            direction,
            allow_resample,
        } => json!(counter.audio_file(path, direction, allow_resample)?),
        Request::Video {
            duration_ms,
            fps,
            width,
            height,
            detail,
        } => json!(counter.video(duration_ms, fps, width, height, detail)?),
        Request::WavFile { path, direction } => json!(counter.wav_file(path, direction)?),
        Request::PdfFile { path } => json!(counter.pdf_file(path)?),
    })
}

unsafe fn string<'a>(p: *const c_char) -> Result<&'a str, Error> {
    if p.is_null() {
        return Err(Error::Invalid("null string".into()));
    }
    unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|e| Error::Invalid(e.to_string()))
}
fn output(v: Value) -> *mut c_char {
    CString::new(v.to_string())
        .expect("JSON escapes NUL")
        .into_raw()
}
fn trap<T>(f: impl FnOnce() -> Result<T, Error>) -> Result<T, Error> {
    catch_unwind(AssertUnwindSafe(f))
        .map_err(|_| Error::Invalid("internal tokenizer failure".into()))?
}

#[unsafe(no_mangle)]
pub extern "C" fn lexcount_v2_abi_version() -> u32 {
    2
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v2_open(
    id: *const c_char,
    cache: *const c_char,
    strict: u8,
    handle: *mut *mut Counter,
) -> *mut c_char {
    match trap(|| {
        if handle.is_null() {
            return Err(Error::Invalid("missing handle destination".into()));
        }
        unsafe { *handle = ptr::null_mut() };
        let cache = if cache.is_null() {
            None
        } else {
            Some(Path::new(unsafe { string(cache)? }))
        };
        let counter = Counter::new(
            unsafe { string(id)? },
            Options {
                cache,
                exact_text: strict != 0,
            },
        )?;
        unsafe { *handle = Box::into_raw(Box::new(counter)) };
        Ok(())
    }) {
        Ok(()) => ptr::null_mut(),
        Err(e) => output(json!({"error":e.to_string()})),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v2_open_tokenizer_bytes(
    name: *const c_char,
    format: *const c_char,
    pattern: *const c_char,
    data: *const u8,
    len: usize,
    handle: *mut *mut Counter,
) -> *mut c_char {
    status(trap(|| {
        let dest = unsafe { handle.as_mut() }
            .ok_or_else(|| Error::Invalid("missing handle destination".into()))?;
        *dest = ptr::null_mut();
        let pat = if pattern.is_null() {
            None
        } else {
            Some(unsafe { string(pattern)? })
        };
        let fmt = CustomFormat::parse(unsafe { string(format)? }, pat)?;
        let bytes = unsafe { buffer(data, len)? };
        let counter = Counter::from_tokenizer_bytes(unsafe { string(name)? }, fmt, bytes)?;
        *dest = Box::into_raw(Box::new(counter));
        Ok(())
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v2_open_tokenizer_file(
    name: *const c_char,
    format: *const c_char,
    pattern: *const c_char,
    path: *const c_char,
    handle: *mut *mut Counter,
) -> *mut c_char {
    status(trap(|| {
        let dest = unsafe { handle.as_mut() }
            .ok_or_else(|| Error::Invalid("missing handle destination".into()))?;
        *dest = ptr::null_mut();
        let pat = if pattern.is_null() {
            None
        } else {
            Some(unsafe { string(pattern)? })
        };
        let fmt = CustomFormat::parse(unsafe { string(format)? }, pat)?;
        let counter = Counter::from_tokenizer_file(
            unsafe { string(name)? },
            fmt,
            Path::new(unsafe { string(path)? }),
        )?;
        *dest = Box::into_raw(Box::new(counter));
        Ok(())
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v2_counter_info(handle: *const Counter) -> *mut c_char {
    match trap(|| {
        let counter =
            unsafe { handle.as_ref() }.ok_or_else(|| Error::Invalid("closed counter".into()))?;
        Ok(json!({
            "model": counter.model().id,
            "quality": counter.text_quality(),
            "method": counter.text_method(),
        }))
    }) {
        Ok(v) => output(v),
        Err(e) => output(json!({"error":e.to_string()})),
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v2_pool_new(
    cache: *const c_char,
    out: *mut *mut crate::CounterPool,
) -> *mut c_char {
    status(trap(|| {
        let dest = unsafe { out.as_mut() }
            .ok_or_else(|| Error::Invalid("null pool destination".into()))?;
        *dest = ptr::null_mut();
        *dest = Box::into_raw(Box::new(crate::CounterPool::new(unsafe { string(cache)? })));
        Ok(())
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v2_pool_open(
    pool: *const crate::CounterPool,
    id: *const c_char,
    strict: u8,
    out: *mut *mut Counter,
) -> *mut c_char {
    status(trap(|| {
        let dest = unsafe { out.as_mut() }
            .ok_or_else(|| Error::Invalid("null counter destination".into()))?;
        *dest = ptr::null_mut();
        let pool = unsafe { pool.as_ref() }.ok_or_else(|| Error::Invalid("closed pool".into()))?;
        *dest = Box::into_raw(Box::new(pool.open(unsafe { string(id)? }, strict != 0)?));
        Ok(())
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v2_pool_close(pool: *mut crate::CounterPool) {
    if !pool.is_null() {
        drop(unsafe { Box::from_raw(pool) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v2_count(
    handle: *const Counter,
    request: *const c_char,
) -> *mut c_char {
    match trap(|| {
        let counter =
            unsafe { handle.as_ref() }.ok_or_else(|| Error::Invalid("closed counter".into()))?;
        dispatch(counter, unsafe { string(request)? })
    }) {
        Ok(v) => output(v),
        Err(e) => output(json!({"error":e.to_string()})),
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v2_close(handle: *mut Counter) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) })
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v2_free(s: *mut c_char) {
    if !s.is_null() {
        drop(unsafe { CString::from_raw(s) })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v2_text(
    handle: *const Counter,
    utf8: *const u8,
    len: usize,
) -> *mut c_char {
    match trap(|| {
        let counter =
            unsafe { handle.as_ref() }.ok_or_else(|| Error::Invalid("closed counter".into()))?;
        let bytes = if len == 0 {
            &[]
        } else {
            if utf8.is_null() || len > isize::MAX as usize {
                return Err(Error::Invalid("invalid text buffer".into()));
            }
            unsafe { std::slice::from_raw_parts(utf8, len) }
        };
        let text = std::str::from_utf8(bytes).map_err(|e| Error::Invalid(e.to_string()))?;
        Ok(json!(counter.text(text)?))
    }) {
        Ok(v) => output(v),
        Err(e) => output(json!({"error":e.to_string()})),
    }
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
        Err(e) => output(json!({"error":e.to_string()})),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v2_text_tokens(
    handle: *const Counter,
    data: *const u8,
    len: usize,
    out: *mut u64,
) -> *mut c_char {
    status(trap(|| {
        let counter =
            unsafe { handle.as_ref() }.ok_or_else(|| Error::Invalid("closed counter".into()))?;
        let dest = unsafe { out.as_mut() }.ok_or_else(|| Error::Invalid("null output".into()))?;
        let text = std::str::from_utf8(unsafe { buffer(data, len)? })
            .map_err(|e| Error::Invalid(e.to_string()))?;
        *dest = counter.text_tokens(text)?;
        Ok(())
    }))
}

/// Each end offset is relative to the beginning of the packed UTF-8 buffer.
/// Output is committed only after the entire input succeeds.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v2_text_batch(
    handle: *const Counter,
    data: *const u8,
    len: usize,
    ends: *const usize,
    n: usize,
    out: *mut u64,
) -> *mut c_char {
    status(trap(|| {
        let counter =
            unsafe { handle.as_ref() }.ok_or_else(|| Error::Invalid("closed counter".into()))?;
        let bytes = unsafe { buffer(data, len)? };
        let text = std::str::from_utf8(bytes).map_err(|e| Error::Invalid(e.to_string()))?;
        if n == 0 && len == 0 {
            return Ok(());
        }
        if n == 0 || ends.is_null() || out.is_null() || n > isize::MAX as usize / 8 {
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

#[unsafe(no_mangle)]
pub extern "C" fn lexcount_v2_models() -> *mut c_char {
    output(json!(crate::models()))
}

#[unsafe(no_mangle)]
pub extern "C" fn lexcount_v2_artifacts() -> *mut c_char {
    output(json!(crate::artifacts()))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v2_model_info(id: *const c_char) -> *mut c_char {
    match trap(|| {
        let id = unsafe { string(id)? };
        crate::model(id).ok_or_else(|| Error::UnknownModel(id.into()))
    }) {
        Ok(model) => output(json!(model)),
        Err(e) => output(json!({"error":e.to_string()})),
    }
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
pub unsafe extern "C" fn lexcount_v2_media(
    handle: *const Counter,
    data: *const u8,
    len: usize,
    options: *const c_char,
) -> *mut c_char {
    match trap(|| {
        let counter =
            unsafe { handle.as_ref() }.ok_or_else(|| Error::Invalid("closed counter".into()))?;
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
    }) {
        Ok(value) => output(value),
        Err(e) => output(json!({"error":e.to_string()})),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v2_stream_new(
    handle: *const Counter,
    out: *mut *mut OwnedStreamCounter,
) -> *mut c_char {
    status(trap(|| {
        let dest = unsafe { out.as_mut() }
            .ok_or_else(|| Error::Invalid("null stream destination".into()))?;
        *dest = ptr::null_mut();
        let counter =
            unsafe { handle.as_ref() }.ok_or_else(|| Error::Invalid("closed counter".into()))?;
        *dest = Box::into_raw(Box::new(counter.stream_owned()));
        Ok(())
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v2_stream_push(
    stream: *mut OwnedStreamCounter,
    utf8: *const u8,
    len: usize,
    out: *mut u64,
) -> *mut c_char {
    status(trap(|| {
        let stream =
            unsafe { stream.as_mut() }.ok_or_else(|| Error::Invalid("closed stream".into()))?;
        let dest = unsafe { out.as_mut() }.ok_or_else(|| Error::Invalid("null output".into()))?;
        let delta = std::str::from_utf8(unsafe { buffer(utf8, len)? })
            .map_err(|e| Error::Invalid(e.to_string()))?;
        *dest = stream.push(delta)?;
        Ok(())
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v2_stream_tokens(
    stream: *const OwnedStreamCounter,
    out: *mut u64,
) -> *mut c_char {
    status(trap(|| {
        let stream =
            unsafe { stream.as_ref() }.ok_or_else(|| Error::Invalid("closed stream".into()))?;
        let dest = unsafe { out.as_mut() }.ok_or_else(|| Error::Invalid("null output".into()))?;
        *dest = stream.tokens()?;
        Ok(())
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v2_stream_stats(
    stream: *const OwnedStreamCounter,
) -> *mut c_char {
    match trap(|| {
        let stream =
            unsafe { stream.as_ref() }.ok_or_else(|| Error::Invalid("closed stream".into()))?;
        let count = stream.snapshot()?;
        Ok(json!({
            "tokens": count.tokens,
            "quality": count.quality,
            "method": count.method,
            "total_bytes": stream.total_bytes(),
            "chunk_count": stream.chunk_count(),
        }))
    }) {
        Ok(v) => output(v),
        Err(e) => output(json!({"error": e.to_string()})),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v2_stream_cost(
    stream: *const OwnedStreamCounter,
    prices_json: *const c_char,
) -> *mut c_char {
    match trap(|| {
        let stream =
            unsafe { stream.as_ref() }.ok_or_else(|| Error::Invalid("closed stream".into()))?;
        let sheet = if prices_json.is_null() {
            None
        } else {
            Some(crate::PriceSheet::from_json(unsafe {
                string(prices_json)?
            })?)
        };
        Ok(json!(stream.estimate_output_cost(sheet.as_ref())?))
    }) {
        Ok(v) => output(v),
        Err(e) => output(json!({"error": e.to_string()})),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v2_stream_finish(
    stream: *const OwnedStreamCounter,
) -> *mut c_char {
    match trap(|| {
        let stream =
            unsafe { stream.as_ref() }.ok_or_else(|| Error::Invalid("closed stream".into()))?;
        Ok(json!(stream.snapshot()?))
    }) {
        Ok(v) => output(v),
        Err(e) => output(json!({"error": e.to_string()})),
    }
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
) -> Result<Vec<crate::ModelComparison>, Error> {
    let opts = crate::CompareOptions {
        output_tokens: req.output_tokens,
        cache_read_tokens: req.cache_read_tokens,
        batch_pricing: req.batch_pricing,
        price_sheet: req.prices.as_ref(),
        only_fitting: req.only_fitting,
        sort_by_cost: req.sort_by_cost,
    };
    match (req.text.as_deref(), req.request.as_ref()) {
        (Some(text), None) => {
            if let Some(p) = pool {
                let ids: Vec<&str> = req.models.iter().map(String::as_str).collect();
                p.compare_text(&ids, text, req.exact_text, opts)
            } else {
                let counters: Vec<Counter> = req
                    .models
                    .iter()
                    .map(|id| {
                        Counter::new(
                            id,
                            Options {
                                cache: req.cache.as_deref(),
                                exact_text: req.exact_text,
                            },
                        )
                    })
                    .collect::<Result<_, _>>()?;
                crate::compare_text(&counters, text, opts)
            }
        }
        (None, Some(request)) => {
            if let Some(p) = pool {
                let ids: Vec<&str> = req.models.iter().map(String::as_str).collect();
                p.compare_request(&ids, request, req.exact_text, opts)
            } else {
                let counters: Vec<Counter> = req
                    .models
                    .iter()
                    .map(|id| {
                        Counter::new(
                            id,
                            Options {
                                cache: req.cache.as_deref(),
                                exact_text: req.exact_text,
                            },
                        )
                    })
                    .collect::<Result<_, _>>()?;
                crate::compare_request(&counters, request, opts)
            }
        }
        _ => Err(Error::Invalid(
            "compare requires exactly one of `text` or `request`".into(),
        )),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v2_compare(options_json: *const c_char) -> *mut c_char {
    match trap(|| {
        let req: CompareFfiRequest = serde_json::from_str(unsafe { string(options_json)? })
            .map_err(|e| Error::Invalid(e.to_string()))?;
        Ok(json!(run_compare(None, req)?))
    }) {
        Ok(v) => output(v),
        Err(e) => output(json!({"error": e.to_string()})),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v2_pool_compare(
    pool: *const crate::CounterPool,
    options_json: *const c_char,
) -> *mut c_char {
    match trap(|| {
        let pool = unsafe { pool.as_ref() }.ok_or_else(|| Error::Invalid("closed pool".into()))?;
        let req: CompareFfiRequest = serde_json::from_str(unsafe { string(options_json)? })
            .map_err(|e| Error::Invalid(e.to_string()))?;
        Ok(json!(run_compare(Some(pool), req)?))
    }) {
        Ok(v) => output(v),
        Err(e) => output(json!({"error": e.to_string()})),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v2_stream_close(stream: *mut OwnedStreamCounter) {
    if !stream.is_null() {
        drop(unsafe { Box::from_raw(stream) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn failed_batch_never_partially_writes_native_outputs() {
        let c = Counter::new("gpt-4o", Options::default()).unwrap();
        let mut counts = [91, 92];
        let bytes = "aé".as_bytes();
        for ends in [[1, 2], [2, 3], [3, 2], [4, 3]] {
            let error = unsafe {
                lexcount_v2_text_batch(
                    &c,
                    bytes.as_ptr(),
                    bytes.len(),
                    ends.as_ptr(),
                    2,
                    counts.as_mut_ptr(),
                )
            };
            assert!(!error.is_null());
            unsafe { lexcount_v2_free(error) };
            assert_eq!(counts, [91, 92]);
        }
        let mut out = 42;
        let error = unsafe { lexcount_v2_text_tokens(&c, [0xff].as_ptr(), 1, &mut out) };
        assert!(!error.is_null());
        unsafe { lexcount_v2_free(error) };
        assert_eq!(out, 42);
        assert_eq!(lexcount_v2_abi_version(), 2);
        let info_ptr = unsafe { lexcount_v2_counter_info(&c) };
        let info: Value =
            serde_json::from_str(unsafe { CStr::from_ptr(info_ptr) }.to_str().unwrap()).unwrap();
        unsafe { lexcount_v2_free(info_ptr) };
        assert_eq!(info["model"], "gpt-4o");
        assert_eq!(info["quality"], "exact");
        assert_eq!(info["method"], "o200k_base");
    }
}
