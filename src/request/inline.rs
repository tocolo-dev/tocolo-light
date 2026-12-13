//! Shared decoding for offline media. The wire protocol selects the Base64
//! alphabet and padding policy. Container probes still validate lengths later.
use crate::Error;
use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD, URL_SAFE, URL_SAFE_NO_PAD};

pub(super) fn strip_mime_params(mime: &str) -> String {
    mime.split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
}

pub(super) fn decode_base64_relaxed(raw: &str) -> Result<Vec<u8>, Error> {
    decode(raw, false)
}

// https://protobuf.dev/programming-guides/json/#representation-of-each-type
pub(super) fn decode_proto_bytes(raw: &str) -> Result<Vec<u8>, Error> {
    decode(raw, true)
}

fn decode(raw: &str, proto: bool) -> Result<Vec<u8>, Error> {
    const MAX_BASE64_INPUT_BYTES: usize = 140 * 1024 * 1024;
    if raw.len() > MAX_BASE64_INPUT_BYTES {
        return Err(Error::Invalid(format!(
            "base64 payload exceeds maximum supported size of {} MiB",
            MAX_BASE64_INPUT_BYTES / (1024 * 1024)
        )));
    }
    let bytes = raw.trim().as_bytes();
    let compact;
    // Most providers return unwrapped Base64. Search for the five bytes
    // recognized by u8::is_ascii_whitespace before allocating a copy.
    let bytes = if memchr::memchr3(b' ', b'\n', b'\r', bytes).is_some()
        || memchr::memchr2(b'\t', 0x0c, bytes).is_some()
    {
        compact = bytes
            .iter()
            .copied()
            .filter(|b| !b.is_ascii_whitespace())
            .collect::<Vec<_>>();
        compact.as_slice()
    } else {
        bytes
    };
    // Choose once, including on invalid inputs. A mixed alphabet, partial
    // padding or nonzero trailing bits still fails the selected decoder.
    let engine = if proto {
        match (
            memchr::memchr2(b'-', b'_', bytes).is_some(),
            bytes.ends_with(b"="),
        ) {
            (true, true) => URL_SAFE,
            (true, false) => URL_SAFE_NO_PAD,
            (false, false) => STANDARD_NO_PAD,
            (false, true) => STANDARD,
        }
    } else {
        STANDARD
    };
    engine
        .decode(bytes)
        .map_err(|e| Error::Invalid(format!("invalid base64: {e}")))
}

// These are the common unambiguous signatures accepted as raw file hints.
// The image reader can also recognize formats outside this list.
pub(super) fn image_mime(data: &[u8]) -> Option<&'static str> {
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if data.starts_with(&[0xff, 0xd8, 0xff]) {
        Some("image/jpeg")
    } else if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WEBP") {
        Some("image/webp")
    } else {
        None
    }
}

pub(super) fn check_image(mime: &str, data: &[u8]) -> Result<(), Error> {
    let mime = match mime {
        "image/jpg" | "image/pjpeg" => "image/jpeg",
        "image/x-png" => "image/png",
        other => other,
    };
    if data.is_empty()
        || !mime.starts_with("image/")
        || image_mime(data).is_some_and(|actual| actual != mime)
    {
        return Err(Error::Invalid(
            "inline image media type does not match the data".into(),
        ));
    }
    Ok(())
}

pub(super) fn audio_format(data: &[u8]) -> Option<&'static str> {
    if data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WAVE") {
        Some("wav")
    } else if data.starts_with(b"fLaC") {
        Some("flac")
    } else if data.starts_with(b"OggS") {
        Some("ogg")
    } else if data.starts_with(b"ID3") || crate::audio::is_raw_mp3_bytes(data) {
        Some("mp3")
    } else {
        None
    }
}

pub(super) fn check_audio(format: &str, data: &[u8]) -> Result<(), Error> {
    let expected = match format {
        "wav" | "x-wav" | "wave" | "vnd.wave" => "wav",
        "mpeg" | "mp3" => "mp3",
        "flac" | "x-flac" => "flac",
        "ogg" | "opus" => "ogg",
        _ => return Err(Error::Unsupported("unsupported inline audio format".into())),
    };
    // A generic Ogg container may carry Vorbis on Gemini. An explicit
    // Opus declaration must still match the first packet after the laces.
    if audio_format(data) != Some(expected)
        || format == "opus"
            && !data
                .get(26)
                .and_then(|&n| data.get(27 + usize::from(n)..))
                .is_some_and(|body| body.starts_with(b"OpusHead"))
    {
        return Err(Error::Invalid(
            "inline audio format does not match the data".into(),
        ));
    }
    Ok(())
}

pub(super) fn decode_data_uri(uri: &str) -> Result<Option<(String, Vec<u8>)>, Error> {
    if uri.len() < 5 || !uri.as_bytes()[..5].eq_ignore_ascii_case(b"data:") {
        return Ok(None);
    }
    let rest = &uri[5..];
    let Some((header, payload)) = rest.split_once(',') else {
        return Err(Error::Invalid("malformed data URI".into()));
    };
    if header.len() < 7 || !header.as_bytes()[header.len() - 7..].eq_ignore_ascii_case(b";base64") {
        return Err(Error::Unsupported(
            "only base64-encoded data URIs are supported offline".into(),
        ));
    }
    let mime = strip_mime_params(&header[..header.len() - 7]);
    let bytes = decode_base64_relaxed(payload)?;
    Ok(Some((mime, bytes)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn internal_whitespace_preserves_protocol_and_padding_rules() {
        for separator in [' ', '\n', '\r', '\t', '\x0c'] {
            let raw = format!("Y{separator}Q==");
            assert_eq!(decode_base64_relaxed(&raw).unwrap(), b"a");
            assert_eq!(decode_proto_bytes(&raw).unwrap(), b"a");
            let url = format!("_{separator}w");
            assert_eq!(decode_proto_bytes(&url).unwrap(), [255]);
            assert!(decode_base64_relaxed(&url).is_err());
        }
        for invalid in ["Y\x0bQ==", "Y\u{a0}Q==", "Y Q=", "Y X=="] {
            assert!(decode_proto_bytes(invalid).is_err());
            assert!(decode_base64_relaxed(invalid).is_err());
        }
    }
}
