//! Count with pinned SentencePiece models. Unigram uses the Rust processor.
//! BPE uses a heap of adjacent merges, with leftmost tie-breaking and frozen
//! user-defined pieces. Normalization runs once before the first merge.
use crate::Error;
use aho_corasick::{AhoCorasick, MatchKind};
use sentencepiece_rs::{ModelType, PieceType, SentencePieceProcessor};
use std::{
    borrow::Cow,
    cmp::{Ordering, Reverse},
    collections::BinaryHeap,
};

pub(crate) struct Processor {
    sp: SentencePieceProcessor,
    user_pieces: Option<AhoCorasick>,
    identity_spaces: bool,
    byte_fallback: bool,
}

struct Symbol {
    start: usize,
    end: usize,
    prev: Option<usize>,
    next: Option<usize>,
    frozen: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Candidate {
    score: Score,
    left: Reverse<usize>,
    right: usize,
    end: usize,
}

#[derive(Clone, Copy, PartialEq)]
struct Score(f32);
impl Eq for Score {}
impl PartialOrd for Score {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Score {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .partial_cmp(&other.0)
            .expect("finite vocabulary score")
    }
}

impl Processor {
    pub(crate) fn load(bytes: &[u8]) -> Result<Self, Error> {
        let sp = SentencePieceProcessor::from_serialized_model(bytes)
            .map_err(|e| Error::Artifact(e.to_string()))?;
        let pieces = sp.model().pieces();
        if pieces
            .iter()
            .any(|p| p.kind == PieceType::Unused || !p.score.is_finite())
        {
            return Err(Error::Artifact(
                "unsupported SentencePiece vocabulary".into(),
            ));
        }
        let users: Vec<_> = pieces
            .iter()
            .filter(|p| p.kind == PieceType::UserDefined)
            .map(|p| p.piece.as_str())
            .collect();
        let user_pieces = if users.is_empty() {
            None
        } else {
            Some(
                AhoCorasick::builder()
                    .match_kind(MatchKind::LeftmostLongest)
                    .build(users)
                    .map_err(|e| Error::Artifact(e.to_string()))?,
            )
        };
        let byte_fallback = pieces.iter().any(|p| p.kind == PieceType::Byte);
        let identity_spaces = has_identity_space_normalizer(bytes)?;
        Ok(Self {
            sp,
            user_pieces,
            identity_spaces,
            byte_fallback,
        })
    }

    pub(crate) fn count(&self, text: &str) -> Result<u64, Error> {
        if self.sp.model().model_type() != ModelType::Bpe {
            return self
                .sp
                .encode_to_ids(text)
                .map(|x| x.len() as u64)
                .map_err(|e| Error::Tokenization(e.to_string()));
        }
        let norm = if self.identity_spaces {
            if text.contains(' ') {
                Cow::Owned(text.replace(' ', "▁"))
            } else {
                Cow::Borrowed(text)
            }
        } else {
            Cow::Owned(
                self.sp
                    .normalize(text)
                    .map_err(|e| Error::Tokenization(e.to_string()))?,
            )
        };
        let mut symbols = Vec::new();
        let add = |symbols: &mut Vec<Symbol>, start, end, frozen| {
            let i = symbols.len();
            symbols.push(Symbol {
                start,
                end,
                prev: i.checked_sub(1),
                next: Some(i + 1),
                frozen,
            });
        };
        let plain = |symbols: &mut Vec<Symbol>, start: usize, end: usize| {
            for (i, ch) in norm[start..end].char_indices() {
                add(symbols, start + i, start + i + ch.len_utf8(), false);
            }
        };
        let mut cursor = 0;
        if let Some(matcher) = &self.user_pieces {
            for m in matcher.find_iter(norm.as_bytes()) {
                plain(&mut symbols, cursor, m.start());
                add(&mut symbols, m.start(), m.end(), true);
                cursor = m.end();
            }
        }
        plain(&mut symbols, cursor, norm.len());
        let Some(last) = symbols.last_mut() else {
            return Ok(0);
        };
        last.next = None;
        let mut queue = BinaryHeap::new();
        let offer = |queue: &mut BinaryHeap<Candidate>, s: &[Symbol], left: usize| {
            let Some(right) = s[left].next else { return };
            if s[left].frozen || s[right].frozen {
                return;
            }
            if let Some(id) = self
                .sp
                .model()
                .try_piece_to_id(&norm[s[left].start..s[right].end])
            {
                let piece = &self.sp.model().pieces()[id];
                if piece.kind == PieceType::Normal {
                    queue.push(Candidate {
                        score: Score(piece.score),
                        left: Reverse(left),
                        right,
                        end: s[right].end,
                    });
                }
            }
        };
        for i in 0..symbols.len() - 1 {
            offer(&mut queue, &symbols, i);
        }
        while let Some(Candidate {
            left: Reverse(left),
            right,
            end,
            ..
        }) = queue.pop()
        {
            // A previous merge can remove an endpoint or extend the right span.
            if symbols[left].next != Some(right) || symbols[right].end != end {
                continue;
            }
            let next = symbols[right].next;
            symbols[left].next = next;
            symbols[left].end = end;
            symbols[right].next = None;
            if let Some(n) = next {
                symbols[n].prev = Some(left);
            }
            if let Some(prev) = symbols[left].prev {
                offer(&mut queue, &symbols, prev);
            }
            offer(&mut queue, &symbols, left);
        }
        let mut i = Some(0);
        let mut count = 0;
        let mut was_unknown = false;
        while let Some(j) = i {
            let s = &symbols[j];
            let piece = &norm[s.start..s.end];
            let unknown = self.sp.model().try_piece_to_id(piece).is_none();
            count += if !unknown {
                1
            } else if self.byte_fallback {
                piece.len() as u64
            } else {
                u64::from(!was_unknown)
            };
            was_unknown = unknown;
            i = s.next;
        }
        Ok(count)
    }
}

/// Inspect ModelProto.normalizer_spec (field 3) directly from protobuf wire bytes.
/// Returns true when the model uses identity normalization with escaped spaces and
/// neither dummy prefix nor whitespace collapsing or a precompiled charsmap.
fn has_identity_space_normalizer(bytes: &[u8]) -> Result<bool, Error> {
    let mut name = "";
    let mut has_charsmap = false;
    let mut add_dummy_prefix = true;
    let mut remove_extra_whitespaces = true;
    let mut escape_whitespaces = true;

    let mut pos = 0;
    while pos < bytes.len() {
        let key = read_varint(bytes, &mut pos)?;
        let field = key >> 3;
        let wire = key & 7;
        if field == 3 && wire == 2 {
            let sub = read_bytes(bytes, &mut pos)?;
            let mut spos = 0;
            while spos < sub.len() {
                let skey = read_varint(sub, &mut spos)?;
                let sfield = skey >> 3;
                let swire = skey & 7;
                match (sfield, swire) {
                    (1, 2) => {
                        let raw = read_bytes(sub, &mut spos)?;
                        name =
                            std::str::from_utf8(raw).map_err(|e| Error::Artifact(e.to_string()))?;
                    }
                    (2, 2) => {
                        has_charsmap = !read_bytes(sub, &mut spos)?.is_empty();
                    }
                    (3, 0) => add_dummy_prefix = read_varint(sub, &mut spos)? != 0,
                    (4, 0) => remove_extra_whitespaces = read_varint(sub, &mut spos)? != 0,
                    (5, 0) => escape_whitespaces = read_varint(sub, &mut spos)? != 0,
                    _ => skip_wire(sub, &mut spos, swire)?,
                }
            }
        } else {
            skip_wire(bytes, &mut pos, wire)?;
        }
    }
    Ok((name == "identity" || name.is_empty())
        && !has_charsmap
        && !add_dummy_prefix
        && !remove_extra_whitespaces
        && escape_whitespaces)
}

fn read_varint(bytes: &[u8], pos: &mut usize) -> Result<u64, Error> {
    let mut value = 0u64;
    let mut shift = 0u32;
    loop {
        let b = *bytes
            .get(*pos)
            .ok_or_else(|| Error::Artifact("truncated SentencePiece protobuf".into()))?;
        *pos += 1;
        if shift >= 64 {
            return Err(Error::Artifact(
                "varint overflow in SentencePiece protobuf".into(),
            ));
        }
        value |= u64::from(b & 0x7f) << shift;
        if b & 0x80 == 0 {
            return Ok(value);
        }
        shift += 7;
    }
}

fn read_bytes<'a>(bytes: &'a [u8], pos: &mut usize) -> Result<&'a [u8], Error> {
    let len = usize::try_from(read_varint(bytes, pos)?)
        .map_err(|_| Error::Artifact("oversized SentencePiece field".into()))?;
    let end = pos
        .checked_add(len)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| Error::Artifact("truncated SentencePiece field".into()))?;
    let out = &bytes[*pos..end];
    *pos = end;
    Ok(out)
}

fn skip_wire(bytes: &[u8], pos: &mut usize, wire: u64) -> Result<(), Error> {
    match wire {
        0 => {
            read_varint(bytes, pos)?;
            Ok(())
        }
        1 => {
            *pos = pos
                .checked_add(8)
                .filter(|&e| e <= bytes.len())
                .ok_or_else(|| Error::Artifact("truncated 64-bit SentencePiece field".into()))?;
            Ok(())
        }
        2 => {
            read_bytes(bytes, pos)?;
            Ok(())
        }
        5 => {
            *pos = pos
                .checked_add(4)
                .filter(|&e| e <= bytes.len())
                .ok_or_else(|| Error::Artifact("truncated 32-bit SentencePiece field".into()))?;
            Ok(())
        }
        _ => Err(Error::Artifact(format!(
            "unsupported protobuf wire type {wire}"
        ))),
    }
}
