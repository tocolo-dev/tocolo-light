//! Uncompressed AIFF sample clocks for Gemini generation inputs.
use super::{Error, Read, Seek, SeekFrom, map_eof};

/// AIFF stores a positive normalized 80-bit extended float. Accept only
/// exact integer rates representable by the audio API, without float casts.
fn sample_rate(bytes: &[u8]) -> Result<u32, Error> {
    let exponent = u16::from_be_bytes([bytes[0], bytes[1]]);
    let significand = u64::from_be_bytes(bytes[2..10].try_into().unwrap());
    const BIAS: u16 = 16383;
    if !(BIAS..=BIAS + 31).contains(&exponent) || significand >> 63 == 0 {
        return Err(Error::Invalid("invalid AIFF sample rate".into()));
    }
    let shift = BIAS + 63 - exponent;
    if significand.trailing_zeros() < u32::from(shift) {
        return Err(Error::Unsupported("fractional AIFF sample rate".into()));
    }
    Ok((significand >> shift) as u32)
}

pub(super) fn probe(mut reader: impl Read + Seek, size: u64) -> Result<(u64, u32, u16), Error> {
    let mut form = [0; 12];
    reader
        .read_exact(&mut form)
        .map_err(|e| map_eof(e, "truncated AIFF header"))?;
    if &form[8..] != b"AIFF" {
        return Err(Error::Unsupported("expected uncompressed AIFF".into()));
    }
    if u64::from(u32::from_be_bytes(form[4..8].try_into().unwrap())) + 8 != size {
        return Err(Error::Invalid("AIFF FORM length mismatch".into()));
    }
    let mut common = None;
    let mut sound = None;
    let mut pos = 12;
    // Bound metadata work even on a sparse file filled with empty chunks.
    for _ in 0..4096 {
        if pos == size {
            break;
        }
        reader.seek(SeekFrom::Start(pos))?;
        let mut chunk = [0; 8];
        reader
            .read_exact(&mut chunk)
            .map_err(|e| map_eof(e, "truncated AIFF chunk"))?;
        let len = u64::from(u32::from_be_bytes(chunk[4..].try_into().unwrap()));
        pos += 8 + len + (len & 1);
        if pos > size {
            return Err(Error::Invalid("truncated AIFF chunk".into()));
        }
        match &chunk[..4] {
            b"COMM" => {
                if common.is_some() || len != 18 {
                    return Err(Error::Invalid(
                        "invalid or duplicate AIFF COMM chunk".into(),
                    ));
                }
                let mut data = [0; 18];
                reader
                    .read_exact(&mut data)
                    .map_err(|e| map_eof(e, "truncated AIFF COMM chunk"))?;
                let channels = u16::from_be_bytes([data[0], data[1]]);
                let frames = u64::from(u32::from_be_bytes(data[2..6].try_into().unwrap()));
                let bits = u16::from_be_bytes([data[6], data[7]]);
                if !(1..=32767).contains(&channels) || !(1..=32).contains(&bits) {
                    return Err(Error::Invalid(
                        "invalid AIFF channel count or sample size".into(),
                    ));
                }
                common = Some((frames, sample_rate(&data[8..])?, channels, bits));
            }
            b"SSND" => {
                if sound.is_some() || len < 8 {
                    return Err(Error::Invalid(
                        "invalid or duplicate AIFF SSND chunk".into(),
                    ));
                }
                let mut data = [0; 8];
                reader
                    .read_exact(&mut data)
                    .map_err(|e| map_eof(e, "truncated AIFF SSND chunk"))?;
                if data[4..] != [0; 4] {
                    return Err(Error::Unsupported("blocked AIFF sound data".into()));
                }
                let offset = u64::from(u32::from_be_bytes(data[..4].try_into().unwrap()));
                sound = Some(
                    (len - 8)
                        .checked_sub(offset)
                        .ok_or_else(|| Error::Invalid("invalid AIFF sound offset".into()))?,
                );
            }
            _ => {}
        }
    }
    if pos != size {
        return Err(Error::Unsupported("too many AIFF chunks".into()));
    }
    let (frames, rate, channels, bits) =
        common.ok_or_else(|| Error::Invalid("missing AIFF COMM chunk".into()))?;
    if sound != Some(frames * u64::from(channels) * u64::from(bits.div_ceil(8))) {
        return Err(Error::Invalid(
            "AIFF frame count and sound data disagree".into(),
        ));
    }
    Ok((frames, rate, channels))
}
