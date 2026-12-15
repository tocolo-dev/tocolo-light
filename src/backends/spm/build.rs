//! Build the immutable lookup tables once. Serial and sharded builds share
//! piece validation, metadata collection, collision checks and verification.
use super::{
    ASCII_PAIR_KEYS, EMPTY_SLOT, Error, FxHashSet, LEN_MASK, NO_MERGE_KEY, NON_NORMAL_KEY,
    PieceSet, PieceSlot, PieceTable, PieceType, RawSpmPiece, SP_BYTES, VERIFIED_SINGLE_BIT,
    VERIFIED_SINGLE_MAX_BYTES, hash_bytes, merges_to_single_known_token, pack_inline_u64,
    pack_len_tag, score_to_key,
};
use crate::backends::metaspace::{guard_ascii_pairs, replace_sp_bytes_stack};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[inline(always)]
fn slot_bytes<'a>(slot: PieceSlot, arena: &'a [u8], inline_buf: &'a mut [u8; 8]) -> &'a [u8] {
    let len = (slot.len_tag & LEN_MASK) as usize;
    if len <= 8 {
        *inline_buf = slot.key_or_offset.to_le_bytes();
        &inline_buf[..len]
    } else {
        let start = slot.key_or_offset as usize;
        &arena[start..start + len]
    }
}

struct PieceStats<'a> {
    max_normal_len: usize,
    ascii_known: [bool; 128],
    sp_normal: bool,
    sp_cross_prev: [bool; 256],
    ascii_cross: [u64; 256],
    nl_isolated: bool,
    pair_scores: Vec<(u8, u8, u32)>,
    other_pieces: Vec<&'a str>,
}

impl<'a> PieceStats<'a> {
    fn new() -> Self {
        Self {
            max_normal_len: 0,
            ascii_known: [false; 128],
            sp_normal: false,
            sp_cross_prev: [false; 256],
            ascii_cross: [0; 256],
            nl_isolated: true,
            pair_scores: Vec::new(),
            other_pieces: Vec::new(),
        }
    }

    #[cfg(feature = "parallel")]
    fn combine(&mut self, part: Self) {
        self.max_normal_len = self.max_normal_len.max(part.max_normal_len);
        self.sp_normal |= part.sp_normal;
        self.nl_isolated &= part.nl_isolated;
        for i in 0..128 {
            self.ascii_known[i] |= part.ascii_known[i];
        }
        for i in 0..256 {
            self.sp_cross_prev[i] |= part.sp_cross_prev[i];
            self.ascii_cross[i] |= part.ascii_cross[i];
        }
        self.pair_scores.extend(part.pair_scores);
        self.other_pieces.extend(part.other_pieces);
    }

    /// Collect metadata while hashing each indexed piece exactly once.
    fn collect(
        pieces: &[RawSpmPiece<'a>],
        seed: u64,
        check_global_uniqueness: bool,
        mut insert: impl FnMut(u64, &[u8], u32) -> Result<(), Error>,
    ) -> Result<Self, Error> {
        let mut stats = Self::new();
        for p in pieces {
            if !matches!(p.kind, PieceType::Normal | PieceType::UserDefined) {
                if check_global_uniqueness {
                    stats.other_pieces.push(p.piece);
                }
                continue;
            }
            let bytes = p.piece.as_bytes();
            if bytes.is_empty() || bytes.len() > LEN_MASK as usize {
                return Err(Error::Artifact(
                    "SentencePiece piece length outside 1..=32767 bytes".into(),
                ));
            }
            let score = if p.kind == PieceType::Normal {
                if !p.score.is_finite() {
                    return Err(Error::Artifact(
                        "non-finite SentencePiece piece score".into(),
                    ));
                }
                let score = score_to_key(p.score);
                stats.scan_normal(bytes, score);
                score
            } else {
                NON_NORMAL_KEY
            };
            insert(hash_bytes(bytes, seed), bytes, score)?;
        }
        Ok(stats)
    }

    /// Scan UTF-8 once. Only ASCII and the escaped space marker are
    /// eligible for the direct pair lookup. A literal space stays distinct.
    #[inline]
    fn scan_normal(&mut self, bytes: &[u8], score_key: u32) {
        let len = bytes.len();
        self.max_normal_len = self.max_normal_len.max(len);
        if len == 1 && bytes[0] < 128 {
            self.ascii_known[bytes[0] as usize] = true;
            return;
        }
        if bytes == SP_BYTES {
            self.sp_normal = true;
            return;
        }
        let mut prev_mapped: u8 = 0xFF;
        let mut m0: u8 = 0xFF;
        let mut m1: u8 = 0xFF;
        let mut char_count = 0usize;
        let mut has_nl = false;
        let mut has_non_nl = false;
        let mut pos = 0usize;
        while pos < len {
            let b = bytes[pos];
            let cur = if b < 128 {
                if b == b'\n' {
                    has_nl = true;
                } else {
                    has_non_nl = true;
                }
                pos += 1;
                if b == b' ' { 0xFF } else { b }
            } else if b == SP_BYTES[0]
                && pos + 3 <= len
                && bytes[pos + 1] == SP_BYTES[1]
                && bytes[pos + 2] == SP_BYTES[2]
            {
                has_non_nl = true;
                if pos > 0 && (pos < 3 || &bytes[pos - 3..pos] != SP_BYTES) {
                    self.sp_cross_prev[bytes[pos - 1] as usize] = true;
                }
                pos += 3;
                b' '
            } else {
                has_non_nl = true;
                pos += match b {
                    0x80..=0xdf => 2,
                    0xe0..=0xef => 3,
                    _ => 4,
                };
                0xFF
            };
            if char_count == 0 {
                m0 = cur;
            } else if char_count == 1 {
                m1 = cur;
            }
            char_count += 1;
            if prev_mapped != 0xFF && cur != 0xFF {
                self.ascii_cross[((prev_mapped as usize) << 1) | ((cur as usize) >> 6)] |=
                    1u64 << (cur & 63);
            }
            prev_mapped = cur;
        }
        if self.nl_isolated && has_nl && has_non_nl {
            self.nl_isolated = false;
        }
        if char_count == 2 && m0 != 0xFF && m1 != 0xFF {
            self.pair_scores.push((m0, m1, score_key));
        }
    }
}

const VACANT: PieceSlot = PieceSlot {
    key_or_offset: 0,
    score_key: 0,
    len_tag: EMPTY_SLOT,
};

fn make_slot(
    arena: &mut Vec<u8>,
    hash: u64,
    bytes: &[u8],
    score_key: u32,
) -> Result<PieceSlot, Error> {
    let key_or_offset = if bytes.len() <= 8 {
        pack_inline_u64(bytes)
    } else {
        let offset = u32::try_from(arena.len())
            .map_err(|_| Error::Artifact("SentencePiece vocabulary exceeds 4 GiB".into()))?;
        arena.extend_from_slice(bytes);
        u64::from(offset)
    };
    Ok(PieceSlot {
        key_or_offset,
        score_key,
        len_tag: pack_len_tag(bytes.len(), hash),
    })
}

/// Probe up to the edge of the slice. A shard must defer any wraparound
/// until the other workers have finished filling their slices.
#[inline]
fn try_insert(slots: &mut [PieceSlot], arena: &[u8], entry: PieceSlot) -> Result<bool, Error> {
    for slot in slots {
        if slot.len_tag == EMPTY_SLOT {
            *slot = entry;
            return Ok(true);
        }
        // The single-token flag is only set after all insertions finish.
        if slot.len_tag == entry.len_tag {
            let mut left = [0; 8];
            let mut right = [0; 8];
            let bytes = slot_bytes(entry, arena, &mut right);
            if slot_bytes(*slot, arena, &mut left) == bytes {
                let piece = std::str::from_utf8(bytes).unwrap_or("");
                return Err(Error::Artifact(format!(
                    "duplicate SentencePiece piece {piece:?}"
                )));
            }
        }
    }
    Ok(false)
}

fn insert_wrapping(
    slots: &mut [PieceSlot],
    start: usize,
    arena: &[u8],
    entry: PieceSlot,
) -> Result<(), Error> {
    let (before, after) = slots.split_at_mut(start);
    if try_insert(after, arena, entry)? || try_insert(before, arena, entry)? {
        return Ok(());
    }
    Err(Error::Artifact("SentencePiece table is full".into()))
}

fn populate<'a>(
    pieces: &[RawSpmPiece<'a>],
    slots: &mut [PieceSlot],
    seed: u64,
    check_global_uniqueness: bool,
) -> Result<(Vec<u8>, PieceStats<'a>), Error> {
    #[cfg(feature = "parallel")]
    if pieces.len() >= 16_384 && rayon::current_num_threads() > 1 {
        return populate_shards(pieces, slots, seed, check_global_uniqueness);
    }
    let long_bytes = pieces
        .iter()
        .filter(|p| {
            matches!(p.kind, PieceType::Normal | PieceType::UserDefined) && p.piece.len() > 8
        })
        .fold(0usize, |acc, p| acc.saturating_add(p.piece.len()));
    let mut arena = Vec::with_capacity(long_bytes.min(64 * 1024 * 1024));
    let mask = slots.len() - 1;
    let stats = PieceStats::collect(
        pieces,
        seed,
        check_global_uniqueness,
        |hash, bytes, score| {
            let entry = make_slot(&mut arena, hash, bytes, score)?;
            insert_wrapping(slots, (hash as usize) & mask, &arena, entry)
        },
    )?;
    Ok((arena, stats))
}

#[cfg(feature = "parallel")]
fn populate_shards<'a>(
    pieces: &[RawSpmPiece<'a>],
    slots: &mut [PieceSlot],
    seed: u64,
    check_global_uniqueness: bool,
) -> Result<(Vec<u8>, PieceStats<'a>), Error> {
    const SHARDS: usize = 16;
    struct Shard {
        entries: Vec<(u32, PieceSlot)>,
        bytes: Vec<u8>,
        base: u64,
    }
    let mask = slots.len() - 1;
    let size = slots.len() / SHARDS;
    let shift = size.trailing_zeros();
    let chunk_len = (pieces.len() / (rayon::current_num_threads() * 2)).max(2048);
    let mut chunks = pieces
        .par_chunks(chunk_len)
        .map(|chunk| {
            let per_shard = (chunk.len() / SHARDS).max(64);
            let mut shards: [Shard; SHARDS] = std::array::from_fn(|_| Shard {
                entries: Vec::with_capacity(per_shard),
                bytes: Vec::with_capacity(per_shard * 4),
                base: 0,
            });
            let stats = PieceStats::collect(
                chunk,
                seed,
                check_global_uniqueness,
                |hash, bytes, score| {
                    let idx = (hash as usize) & mask;
                    let shard = &mut shards[idx >> shift];
                    let entry = make_slot(&mut shard.bytes, hash, bytes, score)?;
                    shard.entries.push(((idx & (size - 1)) as u32, entry));
                    Ok(())
                },
            )?;
            Ok((shards, stats))
        })
        .collect::<Result<Vec<_>, Error>>()?;

    // Group long keys by destination shard so collision checks are local.
    let total = chunks
        .iter()
        .flat_map(|(shards, _)| shards)
        .map(|s| s.bytes.len())
        .sum();
    let mut arena = Vec::with_capacity(total);
    for s in 0..SHARDS {
        for (shards, _) in &mut chunks {
            let shard = &mut shards[s];
            shard.base = arena.len() as u64;
            arena.extend_from_slice(&shard.bytes);
        }
    }
    let overflows = slots
        .par_chunks_mut(size)
        .enumerate()
        .map(|(s, dest)| {
            let mut overflow = Vec::new();
            for (shards, _) in &chunks {
                let shard = &shards[s];
                for &(idx, mut entry) in &shard.entries {
                    if entry.len_tag & LEN_MASK > 8 {
                        entry.key_or_offset += shard.base;
                    }
                    if !try_insert(&mut dest[idx as usize..], &arena, entry)? {
                        overflow.push(entry);
                    }
                }
            }
            Ok(overflow)
        })
        .collect::<Result<Vec<_>, Error>>()?;
    for (s, entries) in overflows.into_iter().enumerate() {
        let start = ((s + 1) * size) & mask;
        for entry in entries {
            insert_wrapping(slots, start, &arena, entry)?;
        }
    }
    let mut stats = PieceStats::new();
    for (_, part) in chunks {
        stats.combine(part);
    }
    Ok((arena, stats))
}

impl PieceTable {
    pub(super) fn build_from_raw(
        pieces: &[RawSpmPiece<'_>],
        has_byte_fallback: bool,
        check_global_uniqueness: bool,
    ) -> Result<Self, Error> {
        let cap = pieces
            .len()
            .checked_mul(2)
            .and_then(|n| n.max(16).checked_next_power_of_two())
            .ok_or_else(|| {
                Error::Artifact("SentencePiece vocabulary exceeds table capacity".into())
            })?;
        let mask = cap - 1;
        let seed = crate::backends::bpe::random_hash_seed();
        // All-zero empty slots (`len_tag == EMPTY_SLOT`) allocate via OS zero-pages (`calloc`).
        let mut slots = vec![VACANT; cap];
        let (arena, stats) = populate(pieces, &mut slots, seed, check_global_uniqueness)?;
        let PieceStats {
            max_normal_len,
            ascii_known,
            sp_normal,
            sp_cross_prev,
            mut ascii_cross,
            nl_isolated,
            pair_scores,
            other_pieces,
        } = stats;
        let mut ascii_sp_known = ascii_known;
        ascii_sp_known[b' ' as usize] = sp_normal;
        guard_ascii_pairs(
            &mut ascii_cross,
            &ascii_sp_known,
            nl_isolated && has_byte_fallback,
        );

        let mut ascii_sp_pair_scores: Box<[u32; ASCII_PAIR_KEYS]> =
            vec![NO_MERGE_KEY; ASCII_PAIR_KEYS]
                .into_boxed_slice()
                .try_into()
                .expect("fixed ASCII pair score table length");
        for (left, right, score) in pair_scores {
            if ascii_sp_known[left as usize] && ascii_sp_known[right as usize] {
                ascii_sp_pair_scores[((left as usize) << 7) | (right as usize)] = score;
            }
        }
        let mut table = Self {
            arena,
            slots,
            mask,
            max_normal_len,
            ascii_known,
            ascii_sp_known,
            ascii_sp_pair_scores,
            ascii_cross,
            sp_cross_prev,
            nl_isolated,
            verified_raw_single: None,
            seed,
        };
        if !other_pieces.is_empty() {
            let mut seen_other: FxHashSet<&str> =
                FxHashSet::with_capacity_and_hasher(other_pieces.len(), Default::default());
            for piece in other_pieces {
                if !seen_other.insert(piece) || table.contains(piece.as_bytes()) {
                    return Err(Error::Artifact(format!(
                        "duplicate SentencePiece piece {piece:?}"
                    )));
                }
            }
        }
        table.verify_single_tokens()?;
        Ok(table)
    }

    fn verify_single_tokens(&mut self) -> Result<(), Error> {
        #[cfg(feature = "parallel")]
        let indices = (0..self.slots.len()).into_par_iter();
        #[cfg(not(feature = "parallel"))]
        let indices = 0..self.slots.len();
        let verified: Vec<_> = indices
            .filter_map(|index| {
                let slot = self.slots[index];
                let len = (slot.len_tag & LEN_MASK) as usize;
                if slot.score_key == NON_NORMAL_KEY
                    || !(2..=VERIFIED_SINGLE_MAX_BYTES * 3).contains(&len)
                {
                    return None;
                }
                let mut buf = [0; 8];
                let bytes = slot_bytes(slot, &self.arena, &mut buf);
                (fits_raw_lookup(bytes) && self.merges_to_one(bytes))
                    .then_some((slot.score_key, index))
            })
            .collect();
        if !verified.is_empty() {
            for &(_, slot_idx) in &verified {
                self.slots[slot_idx].len_tag |= VERIFIED_SINGLE_BIT;
            }
            // Normalized `▁` lookups already check `VERIFIED_SINGLE_BIT` in `self.slots`;
            // `verified_raw_single` is only probed on raw pre-escape bytes (`" word"`), so store
            // only raw unescaped forms and skip 1-2 byte known ASCII pairs handled by L2 tables.
            let slots_ref = &self.slots;
            let arena_ref = &self.arena;
            let ascii_sp_known = &self.ascii_sp_known;
            self.verified_raw_single = PieceSet::build_from_slice(
                &verified,
                verified.len(),
                true,
                |&(score_key, slot_idx), push| {
                    let slot = slots_ref[slot_idx];
                    let mut inline_buf = [0u8; 8];
                    let slice = slot_bytes(slot, arena_ref, &mut inline_buf);
                    if !slice.contains(&b' ') {
                        let mut scratch = [0u8; VERIFIED_SINGLE_MAX_BYTES];
                        let raw: &[u8] = match replace_sp_bytes_stack(slice, &mut scratch) {
                            Some(Some(n)) => &scratch[..n],
                            Some(None) if slice.len() <= VERIFIED_SINGLE_MAX_BYTES => slice,
                            _ => return,
                        };
                        let skip_l2_ascii =
                            (raw.len() == 1 && raw[0] < 128 && ascii_sp_known[raw[0] as usize])
                                || (raw.len() == 2
                                    && (raw[0] | raw[1]) < 128
                                    && ascii_sp_known[raw[0] as usize]
                                    && ascii_sp_known[raw[1] as usize]);
                        if !skip_l2_ascii {
                            push(raw, u64::from(score_key));
                        }
                    }
                },
            )?;
        }
        Ok(())
    }

    /// One scalar is already a piece. Two always merge to this known
    /// piece. Three merge exactly when at least one adjacent pair exists.
    fn merges_to_one(&self, slice: &[u8]) -> bool {
        let mut n_chars = 0usize;
        let mut offsets = [0usize; 4];
        let mut mapped = [0xFFu8; 3];
        let mut p = 0usize;
        while p < slice.len() {
            if n_chars == 3 {
                return merges_to_single_known_token(self, slice);
            }
            offsets[n_chars] = p;
            let b = slice[p];
            let step = match b {
                0..=0x7f => 1,
                0x80..=0xdf => 2,
                0xe0..=0xef => 3,
                _ => 4,
            };
            mapped[n_chars] = if step == 1 && b != b' ' && self.ascii_sp_known[b as usize] {
                b
            } else if step == 3
                && p + 3 <= slice.len()
                && &slice[p..p + 3] == SP_BYTES
                && self.ascii_sp_known[b' ' as usize]
            {
                b' '
            } else {
                0xFF
            };
            n_chars += 1;
            p += step;
        }
        if n_chars <= 2 {
            return true;
        }
        // Exactly 3 scalars: check whether either adjacent 2-scalar prefix/suffix is `Normal`.
        let left_ok = if mapped[0] != 0xFF && mapped[1] != 0xFF {
            self.ascii_sp_pair_scores[((mapped[0] as usize) << 7) | (mapped[1] as usize)]
                != NO_MERGE_KEY
        } else {
            self.normal_score_key(&slice[..offsets[2]]).is_some()
        };
        if left_ok {
            return true;
        }
        if mapped[1] != 0xFF && mapped[2] != 0xFF {
            self.ascii_sp_pair_scores[((mapped[1] as usize) << 7) | (mapped[2] as usize)]
                != NO_MERGE_KEY
        } else {
            self.normal_score_key(&slice[offsets[1]..]).is_some()
        }
    }
}

/// The escaped form can take up to three times as many bytes as the raw input.
fn fits_raw_lookup(slice: &[u8]) -> bool {
    let len = slice.len();
    if len <= VERIFIED_SINGLE_MAX_BYTES {
        return true;
    }
    let mut sp_count = 0usize;
    let mut i = 0usize;
    while i + 3 <= len {
        if &slice[i..i + 3] == SP_BYTES {
            sp_count += 1;
            i += 3;
        } else {
            i += 1;
        }
    }
    let raw_len = len - 2 * sp_count;
    (2..=VERIFIED_SINGLE_MAX_BYTES).contains(&raw_len)
}

#[test]
fn colliding_keys_survive_shard_overflow_and_wraparound() {
    // Equal hashes and lengths force actual byte comparison for inline
    // keys (8 bytes) and offset-backed keys (9 bytes).
    for (first, second) in [("abcd0001", "abcd0002"), ("abcde0001", "abcde0002")] {
        let mut slots = [VACANT; 2];
        let mut arena = Vec::new();
        let a = make_slot(&mut arena, 1, first.as_bytes(), 1).unwrap();
        let b = make_slot(&mut arena, 1, second.as_bytes(), 2).unwrap();
        let dup = make_slot(&mut arena, 1, second.as_bytes(), 3).unwrap();
        assert!(try_insert(&mut slots[1..], &arena, a).unwrap());
        assert!(!try_insert(&mut slots[1..], &arena, b).unwrap());
        insert_wrapping(&mut slots, 1, &arena, b).unwrap();
        assert_eq!(slots[0].score_key, 2);
        assert!(matches!(insert_wrapping(&mut slots, 1, &arena, dup),
            Err(Error::Artifact(message)) if message.contains("duplicate")));
    }
}
