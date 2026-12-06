//! C ABI used by the native Python and Node packages.
use crate::{AudioDirection, Counter, Detail, Error, Options};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    ffi::{CStr, CString, c_char},
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
    ptr,
};

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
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
        } => json!(counter.audio(frames, sample_rate, direction)?),
        Request::WavFile { path, direction } => json!(counter.wav_file(path, direction)?),
        Request::PdfFile { path } => json!(counter.pdf(&std::fs::read(path)?)?),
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
pub unsafe extern "C" fn lexcount_v1_open(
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
pub unsafe extern "C" fn lexcount_v1_count(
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
pub unsafe extern "C" fn lexcount_v1_close(handle: *mut Counter) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) })
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v1_free(s: *mut c_char) {
    if !s.is_null() {
        drop(unsafe { CString::from_raw(s) })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lexcount_v1_text(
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
