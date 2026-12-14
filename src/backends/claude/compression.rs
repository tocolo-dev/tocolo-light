use std::io::Read;

/// Decode a single Zstandard frame embedded in the binary.
pub(super) fn decode(data: &[u8]) -> Vec<u8> {
    decode_with_capacity(data, 0)
}

fn decode_with_capacity(data: &[u8], cap: usize) -> Vec<u8> {
    let mut decoder =
        ruzstd::decoding::StreamingDecoder::new(data).expect("invalid embedded Claude table frame");
    let mut bytes = Vec::with_capacity(cap);
    decoder
        .read_to_end(&mut bytes)
        .expect("invalid embedded Claude table data");
    bytes
}

pub(super) fn decode_array<const N: usize>(data: &[u8]) -> Box<[u8; N]> {
    decode_with_capacity(data, N)
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| panic!("invalid embedded Claude table length"))
}
