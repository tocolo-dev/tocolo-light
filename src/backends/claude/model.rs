use std::sync::{LazyLock, OnceLock};

use super::ClaudeVersion;
use super::compression::{decode, decode_array};

static FLOOR_BITS: LazyLock<Box<[u8; 16_384]>> =
    LazyLock::new(|| decode_array(include_bytes!("data/floor_v4_7.bin.zst")));
// The first bitmap contains one-token BMP scalars; the second contains two-byte UTF-8 prefixes.
const UNIT_BITS: usize = 0;
const PREFIX_BITS: usize = 8_192;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FrameTail {
    Keep,
    StripTwoNewlines,
    StripWhitespace,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct FamilyConfig {
    pub(crate) message_overhead: usize,
    pub(crate) frame_bow: bool,
    pub(crate) frame_tail: FrameTail,
}

impl FamilyConfig {
    pub(crate) const fn for_version(version: ClaudeVersion) -> Self {
        match version {
            ClaudeVersion::V4_7 => Self {
                message_overhead: 11,
                frame_bow: true,
                frame_tail: FrameTail::Keep,
            },
            ClaudeVersion::V4_8 => Self {
                message_overhead: 6,
                frame_bow: false,
                frame_tail: FrameTail::StripTwoNewlines,
            },
            // Opus 5 shares the vocabulary, but absorbs raw trailing ASCII whitespace.
            ClaudeVersion::V5 => Self {
                message_overhead: 6,
                frame_bow: false,
                frame_tail: FrameTail::StripWhitespace,
            },
            ClaudeVersion::FableV5_1 | ClaudeVersion::V5_5 => Self {
                message_overhead: 8,
                frame_bow: false,
                frame_tail: FrameTail::StripWhitespace,
            },
        }
    }
}

pub(crate) struct Vocabulary {
    dfa: Vec<u32>,
    /// Precomputed 1–2 ASCII-letter word costs embedded directly on `Vocabulary` to avoid
    /// `LazyLock` atomic checks in the hot word loop.
    ascii_words: Box<[u8; 128 + 128 * 128]>,
    /// Precomputed transition from `State::ROOT` on `' '` (used when flushing deferred spaces).
    root_space: (State, i8),
    /// Precomputed 1-byte ASCII transitions from `State::ROOT`, indexed by
    /// `((left_bow as usize) << 8) | ((right_eow as usize) << 7) | (b as usize)`.
    ascii_punct_root: Box<[(State, i8); 512]>,
    /// Precomputed `ROOT -> BOW -> b` transition for uncached ASCII words (`b < 128`).
    root_bow_ascii: Box<[(State, i16); 128]>,
    /// Precomputed `ROOT -> SHIFT -> BOW -> b.to_ascii_lowercase()` for shifted TitleCase ASCII words.
    root_shift_bow_ascii: Box<[(State, i16); 128]>,
}

/// Only the root and validated table transitions can construct a row offset.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct State(u32);

impl Default for State {
    #[inline(always)]
    fn default() -> Self {
        Self::ROOT
    }
}

impl State {
    pub(super) const ROOT: Self = Self(0);
}

pub(crate) fn vocabulary() -> &'static Vocabulary {
    static VOCABULARY: OnceLock<Vocabulary> = OnceLock::new();
    VOCABULARY.get_or_init(Vocabulary::load)
}

impl Vocabulary {
    fn load() -> Self {
        // Blocks are deduplicated on disk, then expanded once to keep the hot loop
        // to a single table lookup per byte. All integers are little-endian.
        // Source: ctok pieces_v4_7.json at ad78ea15a1febf983b379475b20f5a2b0d2ebe76.
        let data = decode(include_bytes!("data/count_dfa_v4_7.bin.zst"));
        assert_eq!(&data[..8], b"TOKDFA01");
        let read_u32 = |bytes: &[u8]| u32::from_le_bytes(bytes.try_into().unwrap());
        let states = read_u32(&data[8..12]) as usize;
        assert!(states > 0 && states <= (1 << 24));
        let block_count = read_u32(&data[12..16]) as usize;
        let split = 16 + states * 16 * 2;
        assert_eq!(data.len(), split + block_count * 16 * 4);
        // Validate each distinct block once, then copy whole rows of transitions.
        let blocks: Vec<[u32; 16]> = data[split..]
            .as_chunks::<64>()
            .0
            .iter()
            .map(|block| {
                std::array::from_fn(|index| {
                    let edge = read_u32(&block[index * 4..index * 4 + 4]);
                    assert!(((edge >> 8) as usize) < states);
                    edge
                })
            })
            .collect();
        let indices = data[16..split].as_chunks::<2>().0;
        let mut dfa = vec![0u32; states * 256];
        #[cfg(feature = "parallel")]
        if states >= 1024 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            dfa.par_chunks_mut(16)
                .zip(indices.par_iter())
                .for_each(|(dst, idx)| {
                    let block = u16::from_le_bytes(*idx) as usize;
                    dst.copy_from_slice(&blocks[block]);
                });
        } else {
            for (dst, idx) in dfa.as_chunks_mut::<16>().0.iter_mut().zip(indices.iter()) {
                let block = u16::from_le_bytes(*idx) as usize;
                *dst = blocks[block];
            }
        }
        #[cfg(not(feature = "parallel"))]
        for (dst, idx) in dfa.as_chunks_mut::<16>().0.iter_mut().zip(indices.iter()) {
            let block = u16::from_le_bytes(*idx) as usize;
            *dst = blocks[block];
        }
        let mut vocab = Self {
            dfa,
            ascii_words: decode_array(include_bytes!("data/ascii_words.bin.zst")),
            root_space: (State::ROOT, 0),
            ascii_punct_root: Box::new([(State::ROOT, 0); 512]),
            root_bow_ascii: Box::new([(State::ROOT, 0); 128]),
            root_shift_bow_ascii: Box::new([(State::ROOT, 0); 128]),
        };
        vocab.root_space = vocab.step(State::ROOT, b' ');
        let mut tbl = [(State::ROOT, 0i8); 512];
        for flags in 0usize..4 {
            let left_bow = (flags & 2) != 0;
            let right_eow = (flags & 1) != 0;
            for b in 0u8..128 {
                let mut st = State::ROOT;
                let mut delta = 0i16;
                if left_bow {
                    let (ns, d) = vocab.step(st, super::constants::BOW as u8);
                    st = ns;
                    delta += i16::from(d);
                }
                let (ns, d) = vocab.step(st, b);
                st = ns;
                delta += i16::from(d);
                if right_eow {
                    let (ns, d) = vocab.step(st, super::constants::EOW as u8);
                    st = ns;
                    delta += i16::from(d);
                }
                tbl[(flags << 7) | (b as usize)] = (st, delta as i8);
            }
        }
        *vocab.ascii_punct_root = tbl;
        let (bow_st, bow_d) = vocab.step(State::ROOT, super::constants::BOW as u8);
        let (sh_st, sh_d) = vocab.step(State::ROOT, super::constants::SHIFT as u8);
        let (sh_bow_st, sh_bow_d) = vocab.step(sh_st, super::constants::BOW as u8);
        for b in 0u8..128 {
            let (ns, d) = vocab.step(bow_st, b);
            vocab.root_bow_ascii[b as usize] = (ns, i16::from(bow_d) + i16::from(d));
            let (sns, sd) = vocab.step(sh_bow_st, b.to_ascii_lowercase());
            vocab.root_shift_bow_ascii[b as usize] =
                (sns, i16::from(sh_d) + i16::from(sh_bow_d) + i16::from(sd));
        }
        vocab
    }

    #[inline(always)]
    pub(super) fn short_word_cost(&self, body: &str) -> Option<usize> {
        let key = match *body.as_bytes() {
            [a] if a.is_ascii_alphabetic() => a as usize,
            [a, b] if a.is_ascii_alphabetic() && b.is_ascii_alphabetic() => {
                128 + a as usize * 128 + b as usize
            }
            _ => return None,
        };
        Some(self.ascii_words[key] as usize)
    }

    #[inline(always)]
    pub(super) fn root_bow_ascii(&self, byte: u8) -> (State, i16) {
        self.root_bow_ascii[byte as usize]
    }

    #[inline(always)]
    pub(super) fn root_shift_bow_ascii(&self, byte: u8) -> (State, i16) {
        self.root_shift_bow_ascii[byte as usize]
    }

    #[inline(always)]
    pub(super) fn root_space(&self) -> (State, i8) {
        self.root_space
    }

    #[inline(always)]
    pub(super) fn root_ascii_punct(
        &self,
        byte: u8,
        left_bow: bool,
        right_eow: bool,
    ) -> (State, i8) {
        let idx = ((left_bow as usize) << 8) | ((right_eow as usize) << 7) | (byte as usize);
        self.ascii_punct_root[idx]
    }

    #[inline]
    pub(super) fn step(&self, state: State, byte: u8) -> (State, i8) {
        // SAFETY: load() checks every destination row. Callers begin at row zero and only
        // use a returned edge's upper bits as the next row, so this index is valid.
        let edge = unsafe { *self.dfa.get_unchecked((state.0 as usize) | byte as usize) };
        (
            State(edge & !255),
            i8::from_le_bytes([edge.to_le_bytes()[0]]),
        )
    }

    #[cfg(test)]
    pub(super) fn all_states_reset_to_root_on(&self, byte: u8) -> bool {
        let states = self.dfa.len() / 256;
        (0..states).all(|s| self.step(State((s as u32) << 8), byte).0 == State::ROOT)
    }
}

pub(super) fn scalar_only(ch: char) -> bool {
    static MULTI_SCALAR: LazyLock<Box<[u8; 8192]>> =
        LazyLock::new(|| decode_array(include_bytes!("data/multi_scalar.bin.zst")));
    let cp = ch as usize;
    cp >= 0x10000 || MULTI_SCALAR[cp / 8] & (1 << (cp % 8)) == 0
}

pub(super) fn char_cost(ch: char) -> usize {
    let cp = ch as usize;
    if cp < 0x80 || (cp < 0x10000 && bit_is_set(UNIT_BITS, cp)) {
        return 1;
    }
    if cp < 0x800 {
        return 2;
    }
    // Only the leading bytes influence fallback cost. Derive them directly from
    // the scalar instead of re-encoding UTF-8 into a temporary buffer.
    let (length, prefix) = if cp < 0x10000 {
        (3, ((0xe0 | (cp >> 12)) << 8) | (0x80 | ((cp >> 6) & 63)))
    } else {
        if matches!(cp >> 6, 0x7d1 | 0x7d2 | 0x7d3 | 0x7d8) {
            return 2;
        }
        (4, ((0xf0 | (cp >> 18)) << 8) | (0x80 | ((cp >> 12) & 63)))
    };
    length - usize::from(bit_is_set(PREFIX_BITS, prefix))
}

#[inline]
fn bit_is_set(offset: usize, value: usize) -> bool {
    FLOOR_BITS[offset + value / 8] & (1 << (value % 8)) != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_floor_matches_counter() {
        let vocabulary = vocabulary();
        for cp in 0..=0x0010_ffff {
            if let Some(ch) = char::from_u32(cp) {
                let mut buffer = [0; 4];
                let mut state = State::ROOT;
                let mut expected = 0isize;
                for byte in ch.encode_utf8(&mut buffer).bytes() {
                    let (next, delta) = vocabulary.step(state, byte);
                    state = next;
                    expected += isize::from(delta);
                }
                assert_eq!(char_cost(ch), usize::try_from(expected).unwrap(), "{ch:?}");
            }
        }
    }
}
