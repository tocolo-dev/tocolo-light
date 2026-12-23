//! Small, handle-free C ABI. Buffers and results always belong to the caller.
#![cfg_attr(target_arch = "wasm32", no_std)]
#![deny(unsafe_op_in_unsafe_fn)]
use core::{ffi::c_char, ptr, slice, str};
use light::Family;
#[cfg(not(all(feature = "universal-only", not(feature = "v3"))))]
use light::v1;

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn trap(_: &core::panic::PanicInfo<'_>) -> ! {
    core::arch::wasm32::unreachable()
}

const BAD_FAMILY: i32 = -1;
const BAD_UTF8: i32 = -2;
const BAD_MODE: i32 = -3;
const BAD_BUFFER: i32 = -4;
const MEDIA_UNSUPPORTED: i32 = -5;
const MEDIA_INVALID: i32 = -6;
const MEDIA_OVERFLOW: i32 = -7;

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

#[cfg(not(all(feature = "universal-only", not(feature = "v3"))))]
#[unsafe(no_mangle)]
pub extern "C" fn tocolo_light_v1_family_name(id: i32) -> *const c_char {
    usize::try_from(id)
        .ok()
        .and_then(|i| NAMES.get(i))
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
#[cfg(not(all(feature = "universal-only", not(feature = "v3"))))]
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

#[cfg(not(all(feature = "universal-only", not(feature = "v3"))))]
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
        0 => v1::Mode::Balanced,
        1 => v1::Mode::Fast,
        2 => v1::Mode::Full,
        3 => v1::Mode::Tiny,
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
    let result = v1::Estimator::from_family(family)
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
#[cfg(not(all(feature = "universal-only", not(feature = "v3"))))]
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
#[cfg(not(all(feature = "universal-only", not(feature = "v3"))))]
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

#[cfg(any(feature = "v3", feature = "universal-only"))]
static UNIVERSAL_NAME: [u8; 10] = *b"universal\0";

/// Return the canonical profile name for v3 (`0..26` family names, `26` = `"universal"`),
/// or NULL if `id` is out of range.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[unsafe(no_mangle)]
pub extern "C" fn tocolo_light_v3_profile_name(id: i32) -> *const c_char {
    // Another workspace member may enable v3 on the core dependency even
    // when this adapter only requested Universal. Follow the same profile
    // table as resolve, estimate, streams and fragments.
    use light::v3::Profile;
    match u8::try_from(id).ok().and_then(Profile::from_index) {
        Some(Profile::Universal) => UNIVERSAL_NAME.as_ptr().cast(),
        Some(Profile::Family(family)) => NAMES[usize::from(family.index())].as_ptr().cast(),
        None => ptr::null(),
    }
}

/// Strictly resolve a v3 model ID, family shorthand, `"universal"`, or `"auto"`.
/// Returns `0..25` for a specific family, `26` (`TOCOLO_LIGHT_UNIVERSAL`) for
/// `"universal"`/`"auto"`, or a negative error code.
///
/// # Safety
/// Pass the UTF-8 identifier in a readable buffer as specified in the C header.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_resolve(data: *const u8, len: usize) -> i32 {
    // SAFETY: inherited from the caller.
    let raw = match unsafe { bytes(data, len) } {
        Ok(b) => b,
        Err(code) => return code,
    };
    let Ok(id) = str::from_utf8(raw) else {
        return BAD_UTF8;
    };
    light::v3::Profile::resolve(id).map_or(BAD_FAMILY, |profile| i32::from(profile.index()))
}

/// Flexibly resolve any UTF-8 model string for v3 without failing on unknown names:
/// trims ASCII whitespace, tries exact lookup and provider/family prefix heuristics,
/// and falls back to `TOCOLO_LIGHT_UNIVERSAL` (`26`). Only fails on invalid buffers
/// or invalid UTF-8.
///
/// # Safety
/// Pass the UTF-8 identifier in a readable buffer as specified in the C header.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_resolve_loose(data: *const u8, len: usize) -> i32 {
    // SAFETY: inherited from the caller.
    let raw = match unsafe { bytes(data, len) } {
        Ok(b) => b,
        Err(code) => return code,
    };
    let Ok(id) = str::from_utf8(raw) else {
        return BAD_UTF8;
    };
    i32::from(light::v3::Profile::resolve_loose(id).index())
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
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
    let Some(profile) = u8::try_from(id).ok().and_then(v3::Profile::from_index) else {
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
    let result = v3::Estimator::from_profile(profile)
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
#[cfg(any(feature = "v3", feature = "universal-only"))]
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
#[cfg(any(feature = "v3", feature = "universal-only"))]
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

#[cfg(any(feature = "v3", feature = "universal-only"))]
unsafe fn batch_v3(
    id: i32,
    mode: i32,
    data: *const *const u8,
    lens: *const usize,
    count: usize,
    out: *mut u64,
    trusted: bool,
) -> i32 {
    use light::v3;
    let Some(profile) = u8::try_from(id).ok().and_then(v3::Profile::from_index) else {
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
    if count == 0 {
        return 0;
    }
    if data.is_null()
        || lens.is_null()
        || out.is_null()
        || !data.is_aligned()
        || !lens.is_aligned()
        || count > isize::MAX as usize / core::mem::size_of::<u64>()
    {
        return BAD_BUFFER;
    }
    // SAFETY: caller guarantees readable `data[..count]`, `lens[..count]`, and writable `out[..count]`.
    let ptrs = unsafe { slice::from_raw_parts(data, count) };
    let sizes = unsafe { slice::from_raw_parts(lens, count) };
    // Validate every buffer (and UTF-8 when untrusted) before mutating `out`.
    for i in 0..count {
        let raw = match unsafe { bytes(ptrs[i], sizes[i]) } {
            Ok(b) => b,
            Err(code) => return code,
        };
        if !trusted && str::from_utf8(raw).is_err() {
            return BAD_UTF8;
        }
    }
    let est = v3::Estimator::from_profile(profile).with_mode(mode);
    const TILE: usize = 256;
    let mut text_buf: [&str; TILE] = [""; TILE];
    let mut out_buf = [0u64; TILE];
    let mut off = 0usize;
    while off < count {
        let take = (count - off).min(TILE);
        for (j, slot) in text_buf.iter_mut().enumerate().take(take) {
            let idx = off + j;
            // SAFETY: validated above (either pre-validated UTF-8 or verified by `str::from_utf8`).
            let raw = unsafe { bytes(ptrs[idx], sizes[idx]).unwrap_unchecked() };
            *slot = unsafe { str::from_utf8_unchecked(raw) };
        }
        est.tokens_batch_into(&text_buf[..take], &mut out_buf[..take]);
        for (j, &tok) in out_buf[..take].iter().enumerate() {
            // SAFETY: `out` has `count` writable elements, separate from inputs.
            unsafe { out.add(off + j).write_unaligned(tok) };
        }
        off += take;
    }
    0
}

/// Validate all `count` inputs and estimate tokens using L2-tiled batch scheduling.
/// On failure, `out` remains untouched.
///
/// # Safety
/// For `count > 0`, `data`, `lens`, and `out` must point to readable/writable arrays of `count`
/// elements. The input arrays must be aligned. Each non-empty `data[i]` must point to
/// `lens[i]` readable bytes. Keep inputs immutable and disjoint from `out` until return.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_tokens_batch(
    id: i32,
    mode: i32,
    data: *const *const u8,
    lens: *const usize,
    count: usize,
    out: *mut u64,
) -> i32 {
    // SAFETY: caller supplies valid pointers; every input buffer is validated as UTF-8.
    unsafe { batch_v3(id, mode, data, lens, count, out, false) }
}

/// Trusted L2-tiled batch token counting for prevalidated UTF-8 buffers.
///
/// # Safety
/// In addition to the requirements of `tocolo_light_v3_tokens_batch`, all `count` inputs
/// must already be valid UTF-8.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_tokens_batch_valid_utf8(
    id: i32,
    mode: i32,
    data: *const *const u8,
    lens: *const usize,
    count: usize,
    out: *mut u64,
) -> i32 {
    // SAFETY: by the stronger UTF-8 precondition above.
    unsafe { batch_v3(id, mode, data, lens, count, out, true) }
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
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
    let Some(profile) = u8::try_from(id).ok().and_then(v3::Profile::from_index) else {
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
    let cut = v3::Estimator::from_profile(profile).prefix_within_tokens(text, max_tokens);
    // SAFETY: out_bytes points to caller-owned writable storage separate from data.
    unsafe { out_bytes.write_unaligned(cut as u64) };
    0
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
unsafe fn prefix_at_v3(
    id: i32,
    data: *const u8,
    len: usize,
    max_tokens: u64,
    boundary: i32,
    out_bytes: *mut u64,
    trusted: bool,
) -> i32 {
    use light::v3;
    if out_bytes.is_null() {
        return BAD_BUFFER;
    }
    let Some(profile) = u8::try_from(id).ok().and_then(v3::Profile::from_index) else {
        return BAD_FAMILY;
    };
    let Some(split) = v3::SplitBoundary::from_code(boundary) else {
        return BAD_MODE;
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
    let cut = v3::Estimator::from_profile(profile).prefix_within_tokens_at(text, max_tokens, split);
    // SAFETY: out_bytes points to caller-owned writable storage separate from data.
    unsafe { out_bytes.write_unaligned(cut as u64) };
    0
}

/// Find the UTF-8 byte offset of a prefix fitting within `max_tokens`,
/// snapped backwards to `boundary` (`0=char`, `1=word`, `2=line`, `3=paragraph`).
///
/// # Safety
/// Non-empty input must be readable and immutable; `out_bytes` must be writable.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_prefix_within_tokens_at(
    id: i32,
    data: *const u8,
    len: usize,
    max_tokens: u64,
    boundary: i32,
    out_bytes: *mut u64,
) -> i32 {
    // SAFETY: caller supplies valid pointers; input is validated as UTF-8.
    unsafe { prefix_at_v3(id, data, len, max_tokens, boundary, out_bytes, false) }
}

/// Trusted-UTF-8 variant of `tocolo_light_v3_prefix_within_tokens_at`.
///
/// # Safety
/// All input bytes must already be valid UTF-8.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_prefix_within_tokens_at_valid_utf8(
    id: i32,
    data: *const u8,
    len: usize,
    max_tokens: u64,
    boundary: i32,
    out_bytes: *mut u64,
) -> i32 {
    // SAFETY: by the stronger UTF-8 precondition above.
    unsafe { prefix_at_v3(id, data, len, max_tokens, boundary, out_bytes, true) }
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
unsafe fn overlap_start_v3(
    id: i32,
    data: *const u8,
    len: usize,
    overlap_tokens: u64,
    boundary: i32,
    out_bytes: *mut u64,
    trusted: bool,
) -> i32 {
    use light::v3;
    if out_bytes.is_null() {
        return BAD_BUFFER;
    }
    let Some(profile) = u8::try_from(id).ok().and_then(v3::Profile::from_index) else {
        return BAD_FAMILY;
    };
    let Some(split) = v3::SplitBoundary::from_code(boundary) else {
        return BAD_MODE;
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
    let adv =
        v3::Estimator::from_profile(profile).chunk_overlap_advance(text, overlap_tokens, split);
    // SAFETY: out_bytes points to caller-owned writable storage separate from data.
    unsafe { out_bytes.write_unaligned(adv as u64) };
    0
}

/// Compute the UTF-8 byte advance within a chunk so the trailing suffix fits within
/// `overlap_tokens` (`Mode::Full`), snapping to a word start when `boundary != 0`.
/// Runs in a single O(overlap_bytes) reverse parity-split pass.
///
/// # Safety
/// Non-empty input must be readable and immutable; `out_bytes` must be writable.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_overlap_start(
    id: i32,
    data: *const u8,
    len: usize,
    overlap_tokens: u64,
    boundary: i32,
    out_bytes: *mut u64,
) -> i32 {
    // SAFETY: caller supplies valid pointers; input is validated as UTF-8.
    unsafe { overlap_start_v3(id, data, len, overlap_tokens, boundary, out_bytes, false) }
}

/// Trusted-UTF-8 variant of `tocolo_light_v3_overlap_start`.
///
/// # Safety
/// All input bytes must already be valid UTF-8.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_overlap_start_valid_utf8(
    id: i32,
    data: *const u8,
    len: usize,
    overlap_tokens: u64,
    boundary: i32,
    out_bytes: *mut u64,
) -> i32 {
    // SAFETY: by the stronger UTF-8 precondition above.
    unsafe { overlap_start_v3(id, data, len, overlap_tokens, boundary, out_bytes, true) }
}

/// Find the UTF-8 byte offset of a prefix fitting within `max_tokens`
/// under `v3::Mode::Full` in a single O(result) pass.
///
/// # Safety
/// Non-empty input must be readable and immutable. `out_bytes` must point to
/// writable storage for a `u64` separate from the input.
#[cfg(any(feature = "v3", feature = "universal-only"))]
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
#[cfg(any(feature = "v3", feature = "universal-only"))]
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

/// Caller-owned 40-byte handle-free `v3::Stream` buffer.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[repr(C)]
pub struct StreamV3 {
    pub bytes: [u8; 40],
}

/// Caller-owned 64-byte handle-free `v3::Fragment` buffer.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[repr(C)]
pub struct FragmentV3 {
    pub bytes: [u8; 64],
}

/// Initialize a caller-owned `StreamV3` for family `id`.
///
/// # Safety
/// `stream` must point to writable storage for 40 bytes.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_stream_init(id: i32, stream: *mut StreamV3) -> i32 {
    if stream.is_null() {
        return BAD_BUFFER;
    }
    let Some(profile) = u8::try_from(id)
        .ok()
        .and_then(light::v3::Profile::from_index)
    else {
        return BAD_FAMILY;
    };
    let s = light::v3::Stream::from_profile(profile);
    // SAFETY: stream is non-null and caller-owned.
    unsafe { stream.write_unaligned(StreamV3 { bytes: s.to_raw() }) };
    0
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
unsafe fn stream_resume_v3(
    id: i32,
    prefix: *const u8,
    prefix_len: usize,
    known_tokens: u64,
    out_stream: *mut StreamV3,
    trusted: bool,
) -> i32 {
    if out_stream.is_null() {
        return BAD_BUFFER;
    }
    let Some(profile) = u8::try_from(id)
        .ok()
        .and_then(light::v3::Profile::from_index)
    else {
        return BAD_FAMILY;
    };
    // SAFETY: caller guarantees readable buffer of `prefix_len` bytes.
    let raw = match unsafe { bytes(prefix, prefix_len) } {
        Ok(b) => b,
        Err(code) => return code,
    };
    let text = if trusted {
        // SAFETY: trusted entry point guarantees valid UTF-8.
        unsafe { str::from_utf8_unchecked(raw) }
    } else {
        let Ok(t) = str::from_utf8(raw) else {
            return BAD_UTF8;
        };
        t
    };
    let Some(st) = light::v3::Stream::resume_from_profile(profile, text, known_tokens) else {
        return BAD_BUFFER;
    };
    // SAFETY: out_stream is non-null and caller-owned.
    unsafe { out_stream.write_unaligned(StreamV3 { bytes: st.to_raw() }) };
    0
}

/// Resume a `StreamV3` in O(1) time from an externally known prefix token count
/// (inspecting only `prefix_len` and at most the final three bytes).
///
/// # Safety
/// `prefix..prefix+prefix_len` must be readable and `out_stream` must point to writable 40-byte storage.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_stream_resume(
    id: i32,
    prefix: *const u8,
    prefix_len: usize,
    known_tokens: u64,
    out_stream: *mut StreamV3,
) -> i32 {
    // SAFETY: inherited from caller; UTF-8 validated inside.
    unsafe { stream_resume_v3(id, prefix, prefix_len, known_tokens, out_stream, false) }
}

/// Trusted-UTF-8 variant of `tocolo_light_v3_stream_resume`.
///
/// # Safety
/// Same as `tocolo_light_v3_stream_resume`, plus `prefix..prefix+prefix_len` must be valid UTF-8.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_stream_resume_valid_utf8(
    id: i32,
    prefix: *const u8,
    prefix_len: usize,
    known_tokens: u64,
    out_stream: *mut StreamV3,
) -> i32 {
    // SAFETY: inherited from caller.
    unsafe { stream_resume_v3(id, prefix, prefix_len, known_tokens, out_stream, true) }
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
unsafe fn stream_push_v3(
    stream: *mut StreamV3,
    data: *const u8,
    len: usize,
    out_tokens: *mut u64,
    trusted: bool,
) -> i32 {
    if stream.is_null() {
        return BAD_BUFFER;
    }
    // SAFETY: stream points to a readable/writable 40-byte StreamV3.
    let raw_state = unsafe { stream.read_unaligned() }.bytes;
    let Some(mut st) = light::v3::Stream::from_raw(raw_state) else {
        return BAD_BUFFER;
    };
    // SAFETY: caller guarantees readable buffer of `len` bytes.
    let raw = match unsafe { bytes(data, len) } {
        Ok(b) => b,
        Err(code) => return code,
    };
    let text = if trusted {
        // SAFETY: trusted entry point guarantees valid UTF-8.
        unsafe { str::from_utf8_unchecked(raw) }
    } else {
        let Ok(t) = str::from_utf8(raw) else {
            return BAD_UTF8;
        };
        t
    };
    let Some(tokens) = st.push(text) else {
        return BAD_BUFFER;
    };
    // SAFETY: stream is writable and out_tokens is optional writable storage.
    unsafe {
        stream.write_unaligned(StreamV3 { bytes: st.to_raw() });
        if !out_tokens.is_null() {
            out_tokens.write_unaligned(tokens);
        }
    }
    0
}

/// Append a validated UTF-8 chunk to a caller-owned `StreamV3`.
///
/// # Safety
/// `stream` must point to an initialized `StreamV3`; `data..data+len` must be readable.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_stream_push(
    stream: *mut StreamV3,
    data: *const u8,
    len: usize,
    out_tokens: *mut u64,
) -> i32 {
    // SAFETY: inherited from caller; UTF-8 validated inside.
    unsafe { stream_push_v3(stream, data, len, out_tokens, false) }
}

/// Append a pre-validated UTF-8 chunk to a caller-owned `StreamV3`.
///
/// # Safety
/// Same as `tocolo_light_v3_stream_push`, plus `data..data+len` must be valid UTF-8.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_stream_push_valid_utf8(
    stream: *mut StreamV3,
    data: *const u8,
    len: usize,
    out_tokens: *mut u64,
) -> i32 {
    // SAFETY: inherited from caller.
    unsafe { stream_push_v3(stream, data, len, out_tokens, true) }
}

/// Read the current `Mode::Full`-exact token count from a `StreamV3` in O(1) time.
///
/// # Safety
/// `stream` must point to an initialized `StreamV3` and `out_tokens` to writable `u64` storage.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_stream_tokens(
    stream: *const StreamV3,
    out_tokens: *mut u64,
) -> i32 {
    if stream.is_null() || out_tokens.is_null() {
        return BAD_BUFFER;
    }
    // SAFETY: caller provides valid readable StreamV3 and writable out_tokens.
    let raw_state = unsafe { stream.read_unaligned() }.bytes;
    let Some(st) = light::v3::Stream::from_raw(raw_state) else {
        return BAD_BUFFER;
    };
    unsafe { out_tokens.write_unaligned(st.tokens()) };
    0
}

#[cfg(any(feature = "v3", feature = "universal-only"))]
unsafe fn fragment_prepare_v3(
    id: i32,
    data: *const u8,
    len: usize,
    out: *mut FragmentV3,
    trusted: bool,
) -> i32 {
    if out.is_null() {
        return BAD_BUFFER;
    }
    let Some(profile) = u8::try_from(id)
        .ok()
        .and_then(light::v3::Profile::from_index)
    else {
        return BAD_FAMILY;
    };
    // SAFETY: caller guarantees readable input bytes.
    let raw = match unsafe { bytes(data, len) } {
        Ok(b) => b,
        Err(code) => return code,
    };
    let text = if trusted {
        // SAFETY: trusted entry point guarantees valid UTF-8.
        unsafe { str::from_utf8_unchecked(raw) }
    } else {
        let Ok(t) = str::from_utf8(raw) else {
            return BAD_UTF8;
        };
        t
    };
    let frag = light::v3::Fragment::from_profile(profile, text);
    // SAFETY: out points to caller-owned writable 64-byte storage.
    unsafe {
        out.write_unaligned(FragmentV3 {
            bytes: frag.to_raw(),
        })
    };
    0
}

/// Prepare a reusable O(1) associative `FragmentV3` from validated UTF-8 bytes.
///
/// # Safety
/// `data..data+len` must be readable and `out` must point to writable 64-byte storage.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_fragment_prepare(
    id: i32,
    data: *const u8,
    len: usize,
    out: *mut FragmentV3,
) -> i32 {
    // SAFETY: inherited from caller; UTF-8 validated inside.
    unsafe { fragment_prepare_v3(id, data, len, out, false) }
}

/// Trusted-UTF-8 variant of `tocolo_light_v3_fragment_prepare`.
///
/// # Safety
/// Same as `tocolo_light_v3_fragment_prepare`, plus input must be valid UTF-8.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_fragment_prepare_valid_utf8(
    id: i32,
    data: *const u8,
    len: usize,
    out: *mut FragmentV3,
) -> i32 {
    // SAFETY: inherited from caller.
    unsafe { fragment_prepare_v3(id, data, len, out, true) }
}

/// Combine two `FragmentV3` summaries in O(1) time (may alias `out` with `left` or `right`).
///
/// # Safety
/// `left` and `right` must be initialized `FragmentV3`; `out` must be writable 64-byte storage.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_fragment_join(
    left: *const FragmentV3,
    right: *const FragmentV3,
    out: *mut FragmentV3,
) -> i32 {
    if left.is_null() || right.is_null() || out.is_null() {
        return BAD_BUFFER;
    }
    // SAFETY: caller provides valid readable FragmentV3 inputs and writable out.
    let l_raw = unsafe { left.read_unaligned() }.bytes;
    let r_raw = unsafe { right.read_unaligned() }.bytes;
    let (Some(lf), Some(rf)) = (
        light::v3::Fragment::from_raw(l_raw),
        light::v3::Fragment::from_raw(r_raw),
    ) else {
        return BAD_BUFFER;
    };
    let joined = match lf.join(rf) {
        Ok(j) => j,
        Err(light::v3::JoinError::DifferentFamily) => return BAD_FAMILY,
        Err(light::v3::JoinError::LengthOverflow) => return BAD_BUFFER,
    };
    unsafe {
        out.write_unaligned(FragmentV3 {
            bytes: joined.to_raw(),
        })
    };
    0
}

/// Read the `Mode::Full`-exact token count from a `FragmentV3` in O(1) time.
///
/// # Safety
/// `fragment` must be initialized and `out_tokens` must be writable `u64` storage.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_fragment_tokens(
    fragment: *const FragmentV3,
    out_tokens: *mut u64,
) -> i32 {
    if fragment.is_null() || out_tokens.is_null() {
        return BAD_BUFFER;
    }
    // SAFETY: caller provides valid readable FragmentV3 and writable out_tokens.
    let raw = unsafe { fragment.read_unaligned() }.bytes;
    let Some(frag) = light::v3::Fragment::from_raw(raw) else {
        return BAD_BUFFER;
    };
    unsafe { out_tokens.write_unaligned(frag.tokens()) };
    0
}

/// Read the O(1) alignment-averaged token count from a `FragmentV3` (eliminates
/// odd-byte edit flicker by averaging even and odd byte alignments).
///
/// # Safety
/// `fragment` must be initialized and `out_tokens` must be writable `u64` storage.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_fragment_averaged_tokens(
    fragment: *const FragmentV3,
    out_tokens: *mut u64,
) -> i32 {
    if fragment.is_null() || out_tokens.is_null() {
        return BAD_BUFFER;
    }
    // SAFETY: caller provides valid readable FragmentV3 and writable out_tokens.
    let raw = unsafe { fragment.read_unaligned() }.bytes;
    let Some(frag) = light::v3::Fragment::from_raw(raw) else {
        return BAD_BUFFER;
    };
    unsafe { out_tokens.write_unaligned(frag.averaged_tokens()) };
    0
}

/// Caller-owned cross-model frontier token range (`low <= median <= high`).
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct TokenRangeC {
    pub low: u64,
    pub median: u64,
    pub high: u64,
}

#[cfg(feature = "v3")]
unsafe fn tokens_range_v3(
    mode: i32,
    data: *const u8,
    len: usize,
    out: *mut TokenRangeC,
    trusted: bool,
) -> i32 {
    if out.is_null() {
        return BAD_BUFFER;
    }
    let mode = match mode {
        0 => light::v3::Mode::Balanced,
        1 => light::v3::Mode::Fast,
        2 => light::v3::Mode::Full,
        3 => light::v3::Mode::Tiny,
        4 => light::v3::Mode::Selective,
        _ => return BAD_MODE,
    };
    // SAFETY: caller guarantees readable bytes[..len].
    let raw = match unsafe { bytes(data, len) } {
        Ok(b) => b,
        Err(code) => return code,
    };
    let text = if trusted {
        // SAFETY: trusted entry point guarantees valid UTF-8.
        unsafe { str::from_utf8_unchecked(raw) }
    } else {
        let Ok(t) = str::from_utf8(raw) else {
            return BAD_UTF8;
        };
        t
    };
    let r = light::v3::tokens_range_with_mode(text, mode);
    // SAFETY: out points to caller-owned writable storage.
    unsafe {
        out.write_unaligned(TokenRangeC {
            low: r.low,
            median: r.median,
            high: r.high,
        });
    }
    0
}

/// Estimate the `(low, median, high)` frontier token range across 10 frontier families.
///
/// # Safety
/// `bytes..bytes+len` must be readable and `out` must point to writable `TokenRangeC` storage.
#[cfg(feature = "v3")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_tokens_range(
    mode: i32,
    bytes: *const u8,
    len: usize,
    out: *mut TokenRangeC,
) -> i32 {
    // SAFETY: inherited from caller; UTF-8 validated inside.
    unsafe { tokens_range_v3(mode, bytes, len, out, false) }
}

/// Estimate the `(low, median, high)` frontier token range from pre-validated UTF-8.
///
/// # Safety
/// Same as `tocolo_light_v3_tokens_range`, plus `bytes..bytes+len` must be valid UTF-8.
#[cfg(feature = "v3")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_tokens_range_valid_utf8(
    mode: i32,
    bytes: *const u8,
    len: usize,
    out: *mut TokenRangeC,
) -> i32 {
    // SAFETY: inherited from caller.
    unsafe { tokens_range_v3(mode, bytes, len, out, true) }
}

#[cfg(feature = "v3")]
unsafe fn tokens_range_batch_v3(
    mode: i32,
    data: *const *const u8,
    lens: *const usize,
    count: usize,
    out: *mut TokenRangeC,
    trusted: bool,
) -> i32 {
    let mode = match mode {
        0 => light::v3::Mode::Balanced,
        1 => light::v3::Mode::Fast,
        2 => light::v3::Mode::Full,
        3 => light::v3::Mode::Tiny,
        4 => light::v3::Mode::Selective,
        _ => return BAD_MODE,
    };
    if count == 0 {
        return 0;
    }
    if data.is_null()
        || lens.is_null()
        || out.is_null()
        || !data.is_aligned()
        || !lens.is_aligned()
        || count > isize::MAX as usize / core::mem::size_of::<TokenRangeC>()
    {
        return BAD_BUFFER;
    }
    // SAFETY: caller guarantees readable `data[..count]`, `lens[..count]`, writable `out[..count]`.
    let ptrs = unsafe { slice::from_raw_parts(data, count) };
    let sizes = unsafe { slice::from_raw_parts(lens, count) };
    for i in 0..count {
        let raw = match unsafe { bytes(ptrs[i], sizes[i]) } {
            Ok(b) => b,
            Err(code) => return code,
        };
        if !trusted && str::from_utf8(raw).is_err() {
            return BAD_UTF8;
        }
    }
    const TILE: usize = 256;
    let mut text_buf: [&str; TILE] = [""; TILE];
    let mut out_buf = [light::v3::TokenRange {
        low: 0,
        median: 0,
        high: 0,
    }; TILE];
    let mut off = 0usize;
    while off < count {
        let take = (count - off).min(TILE);
        for (j, slot) in text_buf.iter_mut().enumerate().take(take) {
            let idx = off + j;
            // SAFETY: validated above.
            let raw = unsafe { bytes(ptrs[idx], sizes[idx]).unwrap_unchecked() };
            *slot = unsafe { str::from_utf8_unchecked(raw) };
        }
        light::v3::tokens_range_batch_into(&text_buf[..take], mode, &mut out_buf[..take]);
        for (j, r) in out_buf[..take].iter().enumerate() {
            // SAFETY: `out` has `count` writable elements, separate from inputs.
            unsafe {
                out.add(off + j).write_unaligned(TokenRangeC {
                    low: r.low,
                    median: r.median,
                    high: r.high,
                });
            }
        }
        off += take;
    }
    0
}

/// Validate all `count` inputs and estimate `(low, median, high)` frontier token ranges
/// using L2-tiled batch scheduling. On failure, `out` remains untouched.
///
/// # Safety
/// For `count > 0`, `data`, `lens`, and `out` must point to readable/writable arrays of `count`
/// elements. The input arrays must be aligned. Each non-empty `data[i]` must point to
/// `lens[i]` readable bytes. Keep inputs immutable and disjoint from `out` until return.
#[cfg(feature = "v3")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_tokens_range_batch(
    mode: i32,
    data: *const *const u8,
    lens: *const usize,
    count: usize,
    out: *mut TokenRangeC,
) -> i32 {
    // SAFETY: inherited from caller; UTF-8 validated inside.
    unsafe { tokens_range_batch_v3(mode, data, lens, count, out, false) }
}

/// Trusted L2-tiled batch frontier token range estimation for pre-validated UTF-8 buffers.
///
/// # Safety
/// Same as `tocolo_light_v3_tokens_range_batch`, plus all `count` inputs must be valid UTF-8.
#[cfg(feature = "v3")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_tokens_range_batch_valid_utf8(
    mode: i32,
    data: *const *const u8,
    lens: *const usize,
    count: usize,
    out: *mut TokenRangeC,
) -> i32 {
    // SAFETY: inherited from caller.
    unsafe { tokens_range_batch_v3(mode, data, lens, count, out, true) }
}

/// Caller-owned approximate tool/function declaration framing overhead.
#[derive(Debug, Default)]
#[repr(C)]
pub struct ToolOverheadC {
    pub base: u32,
    pub per_tool: u32,
}

/// Look up approximate tool-declaration framing overhead for profile `id` (`0..=26`).
///
/// # Safety
/// `out` must point to writable storage for a `ToolOverheadC`.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_tool_overhead(id: i32, out: *mut ToolOverheadC) -> i32 {
    if out.is_null() {
        return BAD_BUFFER;
    }
    let Some(oh) = u8::try_from(id)
        .ok()
        .and_then(light::ToolOverhead::for_profile_index)
    else {
        return BAD_FAMILY;
    };
    // SAFETY: out points to caller-owned writable storage.
    unsafe {
        out.write_unaligned(ToolOverheadC {
            base: oh.base,
            per_tool: oh.per_tool,
        });
    }
    0
}

/// Caller-owned chat template framing overhead.
#[derive(Debug, Default)]
#[repr(C)]
pub struct ChatOverheadC {
    pub per_message: u32,
    pub per_name: u32,
    pub reply_primer: u32,
}

/// Look up the approximate chat template framing overhead for profile `id` (`0..=26`).
///
/// # Safety
/// `out` must point to writable storage for a `ChatOverheadC`.
#[cfg(any(feature = "v3", feature = "universal-only"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_v3_chat_overhead(id: i32, out: *mut ChatOverheadC) -> i32 {
    if out.is_null() {
        return BAD_BUFFER;
    }
    let Some(oh) = u8::try_from(id)
        .ok()
        .and_then(light::ChatOverhead::for_profile_index)
    else {
        return BAD_FAMILY;
    };
    // SAFETY: out points to caller-owned writable storage.
    unsafe {
        out.write_unaligned(ChatOverheadC {
            per_message: oh.per_message,
            per_name: oh.per_name,
            reply_primer: oh.reply_primer,
        });
    }
    0
}

/// Caller-owned metadata-only multimodal token counts.
#[derive(Debug, Default)]
#[repr(C)]
pub struct MediaCountsC {
    pub image: u64,
    pub audio: u64,
    pub video: u64,
    pub clipped_audio: u8,
    pub reserved: [u8; 7],
}

static MEDIA_NAMES: [[u8; 24]; light::media::PROFILE_NAMES.len()] = {
    let mut names = [[0; 24]; light::media::PROFILE_NAMES.len()];
    let mut i = 0;
    while i < names.len() {
        let name = light::media::PROFILE_NAMES[i].as_bytes();
        assert!(name.len() < 24);
        let mut j = 0;
        while j < name.len() {
            names[i][j] = name[j];
            j += 1;
        }
        i += 1;
    }
    names
};

fn media_err(err: light::media::Error) -> i32 {
    match err {
        light::media::Error::Unsupported => MEDIA_UNSUPPORTED,
        light::media::Error::Invalid => MEDIA_INVALID,
        light::media::Error::Overflow => MEDIA_OVERFLOW,
    }
}

/// Resolve a multimodal model ID to a stable media profile index (`0..17`), or a
/// negative error code (`MEDIA_UNSUPPORTED`, `BAD_UTF8`, `BAD_BUFFER`).
///
/// # Safety
/// Pass the UTF-8 model identifier in a readable buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_media_resolve(data: *const u8, len: usize) -> i32 {
    // SAFETY: inherited from the caller.
    let raw = match unsafe { bytes(data, len) } {
        Ok(b) => b,
        Err(code) => return code,
    };
    let Ok(id) = str::from_utf8(raw) else {
        return BAD_UTF8;
    };
    light::media::Profile::new(id).map_or_else(media_err, |p| i32::from(p.index()))
}

/// Return the canonical media profile name for `id` (`0..17`), or NULL if invalid.
#[unsafe(no_mangle)]
pub extern "C" fn tocolo_light_media_profile_name(id: i32) -> *const c_char {
    usize::try_from(id)
        .ok()
        .and_then(|i| MEDIA_NAMES.get(i))
        .map_or(ptr::null(), |n| n.as_ptr().cast())
}

unsafe fn write_media(
    profile: light::media::Profile,
    part: light::media::Part,
    out: *mut MediaCountsC,
) -> i32 {
    if out.is_null() {
        return BAD_BUFFER;
    }
    let counts = match profile.count(part) {
        Ok(c) => c,
        Err(err) => return media_err(err),
    };
    // SAFETY: out points to caller-owned writable storage.
    unsafe {
        out.write_unaligned(MediaCountsC {
            image: counts.image,
            audio: counts.audio,
            video: counts.video,
            clipped_audio: u8::from(counts.clipped_audio),
            reserved: [0; 7],
        });
    }
    0
}

/// Count tokens for a still image described purely by pixel dimensions and detail code.
///
/// # Safety
/// `out` must point to writable storage for `MediaCountsC`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_media_image(
    id: i32,
    width: u32,
    height: u32,
    detail: i32,
    out: *mut MediaCountsC,
) -> i32 {
    if out.is_null() {
        return BAD_BUFFER;
    }
    let Some(profile) = u8::try_from(id)
        .ok()
        .and_then(light::media::Profile::from_index)
    else {
        return BAD_FAMILY;
    };
    let Some(detail) = light::media::Detail::from_code(detail) else {
        return BAD_MODE;
    };
    // SAFETY: out validity checked above.
    unsafe {
        write_media(
            profile,
            light::media::Part::Image {
                width,
                height,
                detail,
            },
            out,
        )
    }
}

/// Count tokens for an audio clip described by PCM frame count and sample rate in Hz.
///
/// # Safety
/// `out` must point to writable storage for `MediaCountsC`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_media_audio(
    id: i32,
    frames: u64,
    rate: u32,
    out: *mut MediaCountsC,
) -> i32 {
    if out.is_null() {
        return BAD_BUFFER;
    }
    let Some(profile) = u8::try_from(id)
        .ok()
        .and_then(light::media::Profile::from_index)
    else {
        return BAD_FAMILY;
    };
    // SAFETY: out validity checked above.
    unsafe { write_media(profile, light::media::Part::Audio { frames, rate }, out) }
}

/// Count tokens for a video clip described by dimensions, detail, duration in ms, and soundtrack flag.
///
/// # Safety
/// `out` must point to writable storage for `MediaCountsC`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tocolo_light_media_video(
    id: i32,
    width: u32,
    height: u32,
    detail: i32,
    millis: u64,
    soundtrack: u8,
    out: *mut MediaCountsC,
) -> i32 {
    if out.is_null() {
        return BAD_BUFFER;
    }
    let Some(profile) = u8::try_from(id)
        .ok()
        .and_then(light::media::Profile::from_index)
    else {
        return BAD_FAMILY;
    };
    let Some(detail) = light::media::Detail::from_code(detail) else {
        return BAD_MODE;
    };
    // SAFETY: out validity checked above.
    unsafe {
        write_media(
            profile,
            light::media::Part::Video {
                width,
                height,
                detail,
                millis,
                soundtrack: soundtrack != 0,
            },
            out,
        )
    }
}

#[cfg(all(test, any(feature = "v3", feature = "universal-only")))]
#[test]
fn every_resolved_profile_has_a_name() {
    use core::ffi::CStr;
    for name in Family::NAMES
        .iter()
        .copied()
        .chain(["universal", "auto", "unknown"])
    {
        for resolver in [tocolo_light_v3_resolve, tocolo_light_v3_resolve_loose] {
            // SAFETY: names are static and lengths are in bytes.
            let id = unsafe { resolver(name.as_ptr(), name.len()) };
            let ptr = tocolo_light_v3_profile_name(id);
            if id < 0 {
                assert!(ptr.is_null());
                continue;
            }
            assert!(!ptr.is_null(), "resolved {name} to unnamed profile {id}");
            let expected = light::v3::Profile::from_index(u8::try_from(id).unwrap()).unwrap();
            // SAFETY: profile_name returns a static NUL-terminated string on success.
            assert_eq!(
                unsafe { CStr::from_ptr(ptr) }.to_bytes(),
                expected.name().as_bytes()
            );
        }
    }
    for id in [i32::MIN, -1, 27, 256, i32::MAX] {
        assert!(tocolo_light_v3_profile_name(id).is_null());
    }
}

#[cfg(all(test, not(all(feature = "universal-only", not(feature = "v3")))))]
mod tests {
    use super::*;
    use core::ffi::CStr;

    #[cfg(feature = "v3")]
    #[test]
    fn reject_misaligned_batch_inputs_before_creating_slices() {
        #[repr(align(16))]
        struct Storage([u8; 32]);
        let storage = Storage([0; 32]);
        let unaligned = storage.0.as_ptr().wrapping_add(1);
        let data = [b"ok".as_ptr()];
        let lens = [2usize];
        for (ptrs, sizes) in [
            (unaligned.cast::<*const u8>(), lens.as_ptr()),
            (data.as_ptr(), unaligned.cast::<usize>()),
        ] {
            let mut count = 77;
            let mut range = TokenRangeC {
                low: 7,
                median: 8,
                high: 9,
            };
            // The deliberately misaligned byte storage is never dereferenced.
            unsafe {
                for call in [
                    tocolo_light_v3_tokens_batch,
                    tocolo_light_v3_tokens_batch_valid_utf8,
                ] {
                    assert_eq!(call(0, 4, ptrs, sizes, 1, &mut count), BAD_BUFFER);
                    assert_eq!(count, 77);
                }
                for call in [
                    tocolo_light_v3_tokens_range_batch,
                    tocolo_light_v3_tokens_range_batch_valid_utf8,
                ] {
                    assert_eq!(call(4, ptrs, sizes, 1, &mut range), BAD_BUFFER);
                    assert_eq!((range.low, range.median, range.high), (7, 8, 9));
                }
            }
        }
    }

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

    #[cfg(feature = "v3")]
    #[test]
    fn v3_stream_and_fragment_c_abi() {
        let full =
            "The quick brown fox jumps over 123 lazy dogs! 中文🚀\nfn main() { println!(\"ok\"); }";
        let expected = light::v3::Estimator::from_family(Family::from_index(0).unwrap())
            .with_mode(light::v3::Mode::Full)
            .tokens(full);
        // SAFETY: caller-owned buffers and explicit error checks.
        unsafe {
            assert_eq!(tocolo_light_v3_stream_init(0, ptr::null_mut()), BAD_BUFFER);
            assert_eq!(
                tocolo_light_v3_stream_init(99, &mut StreamV3 { bytes: [0; 40] }),
                BAD_FAMILY
            );
            let mut st = StreamV3 { bytes: [0; 40] };
            assert_eq!(tocolo_light_v3_stream_init(0, &mut st), 0);
            let mut out = 999u64;
            assert_eq!(tocolo_light_v3_stream_tokens(&st, &mut out), 0);
            assert_eq!(out, 0);
            let (a, b) = full.split_at(33);
            assert_eq!(
                tocolo_light_v3_stream_push(&mut st, a.as_ptr(), a.len(), &mut out),
                0
            );
            let copy = StreamV3 { bytes: st.bytes };
            assert_eq!(
                tocolo_light_v3_stream_push_valid_utf8(&mut st, b.as_ptr(), b.len(), &mut out),
                0
            );
            assert_eq!(out, expected);
            assert_eq!(tocolo_light_v3_stream_tokens(&st, &mut out), 0);
            assert_eq!(out, expected);
            let mut st2 = copy;
            assert_eq!(
                tocolo_light_v3_stream_push(&mut st2, b"\xff".as_ptr(), 1, &mut out),
                BAD_UTF8
            );
            // Invalid magic/corrupt state fails closed.
            let bad_st = StreamV3 { bytes: [0x55; 40] };
            assert_eq!(tocolo_light_v3_stream_tokens(&bad_st, &mut out), BAD_BUFFER);

            let (p1, rest) = full.split_at(21);
            let (p2, p3) = rest.split_at(28);
            let mut f1 = FragmentV3 { bytes: [0; 64] };
            let mut f2 = FragmentV3 { bytes: [0; 64] };
            let mut f3 = FragmentV3 { bytes: [0; 64] };
            assert_eq!(
                tocolo_light_v3_fragment_prepare(0, p1.as_ptr(), p1.len(), &mut f1),
                0
            );
            assert_eq!(
                tocolo_light_v3_fragment_prepare_valid_utf8(0, p2.as_ptr(), p2.len(), &mut f2),
                0
            );
            assert_eq!(
                tocolo_light_v3_fragment_prepare(0, p3.as_ptr(), p3.len(), &mut f3),
                0
            );
            let mut f12 = FragmentV3 { bytes: [0; 64] };
            assert_eq!(tocolo_light_v3_fragment_join(&f1, &f2, &mut f12), 0);
            // Aliasing out with left must work cleanly.
            assert_eq!(tocolo_light_v3_fragment_join(&f12, &f3, &mut f12), 0);
            assert_eq!(tocolo_light_v3_fragment_tokens(&f12, &mut out), 0);
            assert_eq!(out, expected);
            // Cross-family join fails closed with BAD_FAMILY.
            let mut other = FragmentV3 { bytes: [0; 64] };
            assert_eq!(
                tocolo_light_v3_fragment_prepare(3, b"hi".as_ptr(), 2, &mut other),
                0
            );
            assert_eq!(
                tocolo_light_v3_fragment_join(&f1, &other, &mut f12),
                BAD_FAMILY
            );
            let bad_frag = FragmentV3 { bytes: [0xAA; 64] };
            assert_eq!(
                tocolo_light_v3_fragment_tokens(&bad_frag, &mut out),
                BAD_BUFFER
            );

            // Universal profile (26) + loose resolver + profile_name checks.
            let univ = i32::from(light::v3::UNIVERSAL_INDEX);
            assert!(tocolo_light_v1_family_name(univ).is_null());
            assert_eq!(
                tocolo_light_v1_estimate(univ, 0, ptr::null(), 0, &mut ResultV1::default()),
                BAD_FAMILY
            );
            assert_eq!(
                CStr::from_ptr(tocolo_light_v3_profile_name(univ)).to_bytes(),
                b"universal"
            );
            assert!(tocolo_light_v3_profile_name(univ + 1).is_null());
            assert_eq!(tocolo_light_v3_resolve(b"universal".as_ptr(), 9), univ);
            assert_eq!(tocolo_light_v3_resolve(b"auto".as_ptr(), 4), univ);
            assert_eq!(tocolo_light_v3_resolve(b"gpt".as_ptr(), 3), 0);
            assert_eq!(tocolo_light_v3_resolve(b"nope".as_ptr(), 4), BAD_FAMILY);
            assert_eq!(
                tocolo_light_v3_resolve_loose(b"gpt-6-mini-2027".as_ptr(), 15),
                0
            );
            assert_eq!(
                tocolo_light_v3_resolve_loose(b"future-model-x".as_ptr(), 14),
                univ
            );
            assert_eq!(tocolo_light_v3_resolve_loose(b"\xff".as_ptr(), 1), BAD_UTF8);
            let mut ures = ResultV1::default();
            assert_eq!(
                tocolo_light_v3_estimate(univ, 4, full.as_ptr(), full.len(), &mut ures),
                0
            );
            assert_eq!(ures.tokens, light::v3::tokens(full));
            let mut ust = StreamV3 { bytes: [0; 40] };
            assert_eq!(tocolo_light_v3_stream_init(univ, &mut ust), 0);
            assert_eq!(
                tocolo_light_v3_stream_push(&mut ust, full.as_ptr(), full.len(), &mut out),
                0
            );
            assert_eq!(
                out,
                light::v3::Estimator::universal()
                    .with_mode(light::v3::Mode::Full)
                    .tokens(full)
            );
            let mut ufr = FragmentV3 { bytes: [0; 64] };
            assert_eq!(
                tocolo_light_v3_fragment_prepare(univ, full.as_ptr(), full.len(), &mut ufr),
                0
            );
            assert_eq!(
                tocolo_light_v3_fragment_join(&f1, &ufr, &mut f12),
                BAD_FAMILY
            );

            // Stream::resume and Fragment::averaged_tokens C ABI checks.
            let mut rst = StreamV3 { bytes: [0; 40] };
            let prefix_tok = light::v3::Estimator::from_family(Family::from_index(0).unwrap())
                .with_mode(light::v3::Mode::Full)
                .tokens(a);
            assert_eq!(
                tocolo_light_v3_stream_resume(0, ptr::null(), 0, 1, &mut rst),
                BAD_BUFFER
            );
            assert_eq!(
                tocolo_light_v3_stream_resume(0, a.as_ptr(), a.len(), 0, &mut rst),
                BAD_BUFFER
            );
            assert_eq!(
                tocolo_light_v3_stream_resume(0, b"\xff".as_ptr(), 1, 1, &mut rst),
                BAD_UTF8
            );
            assert_eq!(
                tocolo_light_v3_stream_resume(0, a.as_ptr(), a.len(), prefix_tok, &mut rst),
                0
            );
            let mut rst_trusted = StreamV3 { bytes: [0; 40] };
            assert_eq!(
                tocolo_light_v3_stream_resume_valid_utf8(
                    0,
                    a.as_ptr(),
                    a.len(),
                    prefix_tok,
                    &mut rst_trusted
                ),
                0
            );
            assert_eq!(rst.bytes, rst_trusted.bytes);
            assert_eq!(
                tocolo_light_v3_stream_push(&mut rst, b.as_ptr(), b.len(), &mut out),
                0
            );
            assert!(out.abs_diff(expected) <= 1);
            let mut avg = 0u64;
            assert_eq!(tocolo_light_v3_fragment_averaged_tokens(&f12, &mut avg), 0);
            assert_eq!(
                avg,
                light::v3::Estimator::from_family(Family::from_index(0).unwrap())
                    .prepare(full)
                    .averaged_tokens()
            );
            assert_eq!(
                tocolo_light_v3_fragment_averaged_tokens(&bad_frag, &mut avg),
                BAD_BUFFER
            );

            // Batch frontier token range C ABI checks (fail-closed + trusted/untrusted parity).
            let batch_strs: [&[u8]; 4] = [
                b"",
                b"hello world",
                "The quick brown fox jumps over 123 lazy dogs! 中文🚀".as_bytes(),
                "fn main() { println!(\"ok\"); }\n".as_bytes(),
            ];
            let ptrs: [*const u8; 4] = [
                ptr::null(),
                batch_strs[1].as_ptr(),
                batch_strs[2].as_ptr(),
                batch_strs[3].as_ptr(),
            ];
            let lens: [usize; 4] = [
                0,
                batch_strs[1].len(),
                batch_strs[2].len(),
                batch_strs[3].len(),
            ];
            let mut r_out = [TokenRangeC {
                low: 77,
                median: 77,
                high: 77,
            }; 4];
            let bad_ptrs: [*const u8; 2] = [batch_strs[1].as_ptr(), b"\xff".as_ptr()];
            let bad_lens: [usize; 2] = [batch_strs[1].len(), 1];
            assert_eq!(
                tocolo_light_v3_tokens_range_batch(
                    4,
                    bad_ptrs.as_ptr(),
                    bad_lens.as_ptr(),
                    2,
                    r_out.as_mut_ptr()
                ),
                BAD_UTF8
            );
            assert_eq!((r_out[0].low, r_out[0].median, r_out[0].high), (77, 77, 77));
            assert_eq!(
                tocolo_light_v3_tokens_range_batch(
                    5,
                    ptrs.as_ptr(),
                    lens.as_ptr(),
                    4,
                    r_out.as_mut_ptr()
                ),
                BAD_MODE
            );
            assert_eq!(
                tocolo_light_v3_tokens_range_batch(4, ptr::null(), ptr::null(), 0, ptr::null_mut()),
                0
            );
            for mode in 0..=4 {
                assert_eq!(
                    tocolo_light_v3_tokens_range_batch(
                        mode,
                        ptrs.as_ptr(),
                        lens.as_ptr(),
                        4,
                        r_out.as_mut_ptr()
                    ),
                    0
                );
                let mut r_trusted = [TokenRangeC::default(); 4];
                assert_eq!(
                    tocolo_light_v3_tokens_range_batch_valid_utf8(
                        mode,
                        ptrs.as_ptr(),
                        lens.as_ptr(),
                        4,
                        r_trusted.as_mut_ptr()
                    ),
                    0
                );
                for i in 0..4 {
                    let mut single = TokenRangeC::default();
                    assert_eq!(
                        tocolo_light_v3_tokens_range(mode, ptrs[i], lens[i], &mut single),
                        0
                    );
                    assert_eq!(
                        (r_out[i].low, r_out[i].median, r_out[i].high),
                        (single.low, single.median, single.high)
                    );
                    assert_eq!(
                        (r_trusted[i].low, r_trusted[i].median, r_trusted[i].high),
                        (single.low, single.median, single.high)
                    );
                }
            }
            // Adversarial crafted FragmentV3 / StreamV3 states with extreme i128 values & length overflow must never panic!
            let mut crafted_frag = FragmentV3 { bytes: [0; 64] };
            crafted_frag.bytes[0..16].copy_from_slice(&i128::MAX.to_le_bytes());
            crafted_frag.bytes[16..32].copy_from_slice(&i128::MAX.to_le_bytes());
            crafted_frag.bytes[32..40].copy_from_slice(&(u64::MAX / 2 + 10).to_le_bytes());
            crafted_frag.bytes[45] = 0; // o200k
            let mut joined_out = FragmentV3 { bytes: [0; 64] };
            assert_eq!(
                tocolo_light_v3_fragment_join(&crafted_frag, &crafted_frag, &mut joined_out),
                BAD_BUFFER
            );
            let mut small_extreme = FragmentV3 { bytes: [0; 64] };
            small_extreme.bytes[0..16].copy_from_slice(&i128::MAX.to_le_bytes());
            small_extreme.bytes[16..32].copy_from_slice(&i128::MAX.to_le_bytes());
            small_extreme.bytes[32..40].copy_from_slice(&10u64.to_le_bytes());
            small_extreme.bytes[45] = 0;
            assert_eq!(
                tocolo_light_v3_fragment_join(&small_extreme, &small_extreme, &mut joined_out),
                0
            );
            let mut extreme_tok = 0u64;
            assert_eq!(
                tocolo_light_v3_fragment_tokens(&joined_out, &mut extreme_tok),
                0
            );
            assert!(extreme_tok <= 20);
            let mut crafted_stream = StreamV3 { bytes: [0; 40] };
            crafted_stream.bytes[0..16].copy_from_slice(&i128::MAX.to_le_bytes());
            crafted_stream.bytes[16..24].copy_from_slice(&10u64.to_le_bytes());
            crafted_stream.bytes[36] = 0;
            assert_eq!(
                tocolo_light_v3_stream_push(
                    &mut crafted_stream,
                    b"hello".as_ptr(),
                    5,
                    &mut extreme_tok
                ),
                0
            );
            assert!(extreme_tok <= 15);
        }
    }
}
