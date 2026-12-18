//! Small, handle-free C ABI. Buffers and results always belong to the caller.
#![cfg_attr(target_arch = "wasm32", no_std)]
#![deny(unsafe_op_in_unsafe_fn)]
use core::{ffi::c_char, ptr, slice, str};
use light::{Estimator, Family, Mode};

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn trap(_: &core::panic::PanicInfo<'_>) -> ! {
    core::arch::wasm32::unreachable()
}

const BAD_FAMILY: i32 = -1;
const BAD_UTF8: i32 = -2;
const BAD_MODE: i32 = -3;
const BAD_BUFFER: i32 = -4;

/// Two little-endian u64s on Wasm, native endianness on C targets.
#[derive(Debug, Default)]
#[repr(C)]
pub struct ResultV1 {
    pub tokens: u64,
    pub sampled_bytes: u64,
}

#[unsafe(no_mangle)]
pub extern "C" fn tocolo_light_v1_abi_version() -> u32 {
    1
}

static NAMES: [[u8; 32]; Family::NAMES.len()] = {
    let mut names = [[0; 32]; Family::NAMES.len()];
    let mut i = 0;
    while i < names.len() {
        let name = Family::NAMES[i].as_bytes();
        assert!(name.len() < 32);
        let mut j = 0;
        while j < name.len() {
            names[i][j] = name[j];
            j += 1;
        }
        i += 1;
    }
    names
};

#[unsafe(no_mangle)]
pub extern "C" fn tocolo_light_v1_family_name(id: i32) -> *const c_char {
    NAMES
        .get(id as usize)
        .map_or(ptr::null(), |n| n.as_ptr().cast())
}

/// # Safety
/// A nonempty input must be a single readable, immutable allocation for
/// the duration of the call. A null pointer is permitted for zero length.
unsafe fn bytes<'a>(data: *const u8, len: usize) -> Result<&'a [u8], i32> {
    if len == 0 {
        return Ok(&[]);
    }
    if data.is_null() || len > isize::MAX as usize {
        return Err(BAD_BUFFER);
    }
    // SAFETY: caller guarantees a live contiguous buffer with this extent.
    Ok(unsafe { slice::from_raw_parts(data, len) })
}

/// # Safety
/// Pass the UTF-8 identifier in a readable buffer as specified in the C header.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v1_resolve(data: *const u8, len: usize) -> i32 {
    // SAFETY: inherited from the caller.
    let raw = match unsafe { bytes(data, len) } {
        Ok(b) => b,
        Err(code) => return code,
    };
    let Ok(id) = str::from_utf8(raw) else {
        return BAD_UTF8;
    };
    Family::resolve(id).map_or(BAD_FAMILY, |family| i32::from(family.index()))
}

unsafe fn evaluate(
    id: i32,
    mode: i32,
    data: *const u8,
    len: usize,
    out: *mut ResultV1,
    trusted: bool,
) -> i32 {
    if out.is_null() {
        return BAD_BUFFER;
    }
    let Some(family) = u8::try_from(id).ok().and_then(Family::from_index) else {
        return BAD_FAMILY;
    };
    let mode = match mode {
        0 => Mode::Balanced,
        1 => Mode::Fast,
        2 => Mode::Full,
        3 => Mode::Tiny,
        _ => return BAD_MODE,
    };
    // SAFETY: both entry points require a readable input.
    let raw = match unsafe { bytes(data, len) } {
        Ok(b) => b,
        Err(code) => return code,
    };
    let text = if trusted {
        // SAFETY: only the explicitly prevalidated entry point requests this.
        unsafe { str::from_utf8_unchecked(raw) }
    } else {
        let Ok(text) = str::from_utf8(raw) else {
            return BAD_UTF8;
        };
        text
    };
    let result = Estimator::from_family(family)
        .with_mode(mode)
        .estimate(text);
    // SAFETY: out points to caller-owned, writable storage, separate from data.
    unsafe {
        out.write_unaligned(ResultV1 {
            tokens: result.tokens,
            sampled_bytes: result.sampled_bytes as u64,
        })
    };
    0
}

/// Validate the entire input. On failure, output remains untouched.
///
/// # Safety
/// Non-empty input must be readable and immutable. The output must point to
/// writable storage for a ResultV1 separate from the input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v1_estimate(
    id: i32,
    mode: i32,
    data: *const u8,
    len: usize,
    out: *mut ResultV1,
) -> i32 {
    // SAFETY: the caller supplies valid pointers. Bytes will be validated.
    unsafe { evaluate(id, mode, data, len, out, false) }
}

/// Bypass the linear UTF-8 validation pass for trusted language adapters.
///
/// # Safety
/// In addition to the requirements of tocolo_light_v1_estimate, all input
/// bytes must already be valid UTF-8, including bytes outside the sample.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v1_estimate_valid_utf8(
    id: i32,
    mode: i32,
    data: *const u8,
    len: usize,
    out: *mut ResultV1,
) -> i32 {
    // SAFETY: by the stronger UTF-8 precondition above.
    unsafe { evaluate(id, mode, data, len, out, true) }
}

#[cfg(feature = "v3")]
unsafe fn evaluate_v3(
    id: i32,
    mode: i32,
    data: *const u8,
    len: usize,
    out: *mut ResultV1,
    trusted: bool,
) -> i32 {
    use light::v3;
    if out.is_null() {
        return BAD_BUFFER;
    }
    let Some(family) = u8::try_from(id).ok().and_then(Family::from_index) else {
        return BAD_FAMILY;
    };
    let mode = match mode {
        0 => v3::Mode::Balanced,
        1 => v3::Mode::Fast,
        2 => v3::Mode::Full,
        3 => v3::Mode::Tiny,
        4 => v3::Mode::Selective,
        _ => return BAD_MODE,
    };
    // SAFETY: caller guarantees a readable input buffer for the call.
    let raw = match unsafe { bytes(data, len) } {
        Ok(b) => b,
        Err(code) => return code,
    };
    let text = if trusted {
        // SAFETY: only the prevalidated entry point sets trusted = true.
        unsafe { str::from_utf8_unchecked(raw) }
    } else {
        let Ok(text) = str::from_utf8(raw) else {
            return BAD_UTF8;
        };
        text
    };
    let result = v3::Estimator::from_family(family)
        .with_mode(mode)
        .estimate(text);
    // SAFETY: out points to caller-owned writable storage separate from data.
    unsafe {
        out.write_unaligned(ResultV1 {
            tokens: result.tokens,
            sampled_bytes: result.sampled_bytes as u64,
        })
    };
    0
}

/// Validate the entire input and score with the unified all-26 v3 estimator.
///
/// # Safety
/// Non-empty input must be readable and immutable. The output must point to
/// writable storage for a ResultV1 separate from the input.
#[cfg(feature = "v3")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_estimate(
    id: i32,
    mode: i32,
    data: *const u8,
    len: usize,
    out: *mut ResultV1,
) -> i32 {
    // SAFETY: the caller supplies valid pointers. Bytes will be validated.
    unsafe { evaluate_v3(id, mode, data, len, out, false) }
}

/// Bypass linear UTF-8 validation for trusted language adapters using v3.
///
/// # Safety
/// All input bytes must already be valid UTF-8, including bytes outside the sample.
#[cfg(feature = "v3")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_estimate_valid_utf8(
    id: i32,
    mode: i32,
    data: *const u8,
    len: usize,
    out: *mut ResultV1,
) -> i32 {
    // SAFETY: by the stronger UTF-8 precondition above.
    unsafe { evaluate_v3(id, mode, data, len, out, true) }
}

#[cfg(feature = "v3")]
unsafe fn prefix_v3(
    id: i32,
    data: *const u8,
    len: usize,
    max_tokens: u64,
    out_bytes: *mut u64,
    trusted: bool,
) -> i32 {
    use light::v3;
    if out_bytes.is_null() {
        return BAD_BUFFER;
    }
    let Some(family) = u8::try_from(id).ok().and_then(Family::from_index) else {
        return BAD_FAMILY;
    };
    // SAFETY: caller guarantees a readable input buffer for the call.
    let raw = match unsafe { bytes(data, len) } {
        Ok(b) => b,
        Err(code) => return code,
    };
    let text = if trusted {
        // SAFETY: only the prevalidated entry point sets trusted = true.
        unsafe { str::from_utf8_unchecked(raw) }
    } else {
        let Ok(text) = str::from_utf8(raw) else {
            return BAD_UTF8;
        };
        text
    };
    let cut = v3::Estimator::from_family(family).prefix_within_tokens(text, max_tokens);
    // SAFETY: out_bytes points to caller-owned writable storage separate from data.
    unsafe { out_bytes.write_unaligned(cut as u64) };
    0
}

/// Find the UTF-8 byte offset of the longest prefix fitting within `max_tokens`
/// under `v3::Mode::Full` in a single O(result) pass.
///
/// # Safety
/// Non-empty input must be readable and immutable. `out_bytes` must point to
/// writable storage for a `u64` separate from the input.
#[cfg(feature = "v3")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_prefix_within_tokens(
    id: i32,
    data: *const u8,
    len: usize,
    max_tokens: u64,
    out_bytes: *mut u64,
) -> i32 {
    // SAFETY: caller supplies valid pointers; input is validated as UTF-8.
    unsafe { prefix_v3(id, data, len, max_tokens, out_bytes, false) }
}

/// Trusted-UTF-8 variant of `tocolo_light_v3_prefix_within_tokens`.
///
/// # Safety
/// All input bytes must already be valid UTF-8.
#[cfg(feature = "v3")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_prefix_within_tokens_valid_utf8(
    id: i32,
    data: *const u8,
    len: usize,
    max_tokens: u64,
    out_bytes: *mut u64,
) -> i32 {
    // SAFETY: by the stronger UTF-8 precondition above.
    unsafe { prefix_v3(id, data, len, max_tokens, out_bytes, true) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::ffi::CStr;

    #[test]
    fn resolve_roundtrip() {
        for (i, name) in Family::NAMES.iter().enumerate() {
            let id = unsafe { tocolo_light_v1_resolve(name.as_ptr(), name.len()) };
            assert_eq!(id, i as i32);
            let c = unsafe { CStr::from_ptr(tocolo_light_v1_family_name(id)) };
            assert_eq!(c.to_bytes(), name.as_bytes());
        }
        assert!(tocolo_light_v1_family_name(-1).is_null());
        assert!(tocolo_light_v1_family_name(256).is_null());
    }

    #[test]
    fn invalid_buffers_fail_closed() {
        let mut result = ResultV1 {
            tokens: 77,
            sampled_bytes: 91,
        };
        // SAFETY: all intentional invalid inputs are either sentinel nulls,
        // excessive lengths rejected before dereferencing, or invalid bytes
        // passed through the checked API.
        unsafe {
            assert_eq!(tocolo_light_v1_resolve(ptr::null(), 1), BAD_BUFFER);
            assert_eq!(
                tocolo_light_v1_resolve(b"x".as_ptr(), usize::MAX),
                BAD_BUFFER
            );
            assert_eq!(tocolo_light_v1_resolve(b"\xff".as_ptr(), 1), BAD_UTF8);
            assert_eq!(tocolo_light_v1_resolve(ptr::null(), 0), BAD_FAMILY);
            assert_eq!(
                tocolo_light_v1_estimate(-1, 0, ptr::null(), 0, &mut result),
                BAD_FAMILY
            );
            assert_eq!(
                tocolo_light_v1_estimate(256, 0, ptr::null(), 0, &mut result),
                BAD_FAMILY
            );
            assert_eq!(
                tocolo_light_v1_estimate(0, 4, ptr::null(), 0, &mut result),
                BAD_MODE
            );
            assert_eq!(
                tocolo_light_v1_estimate(0, 0, ptr::null(), 1, &mut result),
                BAD_BUFFER
            );
            assert_eq!(
                tocolo_light_v1_estimate(0, 0, ptr::null(), 0, ptr::null_mut()),
                BAD_BUFFER
            );
            let mut b = [0u8; 8192];
            b[5127] = 255;
            assert_eq!(
                tocolo_light_v1_estimate(0, 1, b.as_ptr(), b.len(), &mut result),
                BAD_UTF8
            );
            assert_eq!((result.tokens, result.sampled_bytes), (77, 91));
            assert_eq!(
                tocolo_light_v1_estimate(0, 0, ptr::null(), 0, &mut result),
                0
            );
            assert_eq!((result.tokens, result.sampled_bytes), (0, 0));
        }
    }

    #[cfg(feature = "v3")]
    #[test]
    fn v3_c_abi_validates_and_matches_rust() {
        let mut result = ResultV1 {
            tokens: 99,
            sampled_bytes: 99,
        };
        let sample = b"hello world from v3 C ABI!";
        // SAFETY: valid buffers and intentional error cases checked fail-closed.
        unsafe {
            assert_eq!(
                tocolo_light_v3_estimate(0, 5, sample.as_ptr(), sample.len(), &mut result),
                BAD_MODE
            );
            assert_eq!(
                tocolo_light_v3_estimate(0, 4, b"\xff".as_ptr(), 1, &mut result),
                BAD_UTF8
            );
            assert_eq!((result.tokens, result.sampled_bytes), (99, 99));
            for mode in 0..=4 {
                assert_eq!(
                    tocolo_light_v3_estimate(3, mode, sample.as_ptr(), sample.len(), &mut result),
                    0
                );
                let mut trusted = ResultV1::default();
                assert_eq!(
                    tocolo_light_v3_estimate_valid_utf8(
                        3,
                        mode,
                        sample.as_ptr(),
                        sample.len(),
                        &mut trusted
                    ),
                    0
                );
                assert_eq!(
                    (result.tokens, result.sampled_bytes),
                    (trusted.tokens, trusted.sampled_bytes)
                );
                assert!(result.tokens > 0);
            }
            let mut cut = 123u64;
            assert_eq!(
                tocolo_light_v3_prefix_within_tokens(0, b"\xff".as_ptr(), 1, 5, &mut cut),
                BAD_UTF8
            );
            assert_eq!(cut, 123);
            assert_eq!(
                tocolo_light_v3_prefix_within_tokens(0, sample.as_ptr(), sample.len(), 3, &mut cut),
                0
            );
            let mut cut_trusted = 0u64;
            assert_eq!(
                tocolo_light_v3_prefix_within_tokens_valid_utf8(
                    0,
                    sample.as_ptr(),
                    sample.len(),
                    3,
                    &mut cut_trusted
                ),
                0
            );
            assert_eq!(cut, cut_trusted);
            assert!(cut > 0 && (cut as usize) < sample.len());
        }
    }
}
