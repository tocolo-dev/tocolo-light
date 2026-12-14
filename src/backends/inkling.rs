//! Tinker's H200K ordinary-text encoder. Pair validation and backtracking are
//! adapted from GitHub's rust-gems BPE algorithm (docs/licenses/rust-gems.txt).
use crate::{
    Artifact, Error,
    backends::{
        bpe::{self, MergeCache, RankTable},
        hf_bpe::MergeTable,
    },
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use fancy_regex::Regex;
use std::sync::OnceLock;

type Rank = u32;
type Pair = (Rank, Rank);

pub(crate) struct Encoder {
    ranks: RankTable,
    single_ranks: [Rank; 256],
    lengths: Vec<u16>,
    max_by_first: [usize; 256],
    /// 64 KiB L2 table: max token length starting with `(b0, b1)` (clamped at 255; 0 = no >=2B token).
    max_by_pair: Box<[u8; 65_536]>,
    prefix: Vec<Option<Rank>>,
    splits: Vec<Pair>,
    merges: MergeTable,
    pattern: String,
    pieces: OnceLock<Regex>,
    o200k_fast: bool,
}

impl Encoder {
    #[inline]
    fn pieces_regex(&self) -> &Regex {
        self.pieces.get_or_init(|| {
            bpe::compile_bounded_fancy_regex(&self.pattern).expect("validated pattern")
        })
    }

    pub(crate) fn load(bytes: &[u8], pin: &Artifact) -> Result<Self, Error> {
        let bad = || Error::Artifact("invalid H200K vocabulary".into());
        let size = pin.ordinary_vocab_size.ok_or_else(bad)? as usize;
        let pattern = pin.pattern.as_deref().ok_or_else(bad)?;
        let o200k_fast = pattern == bpe::O200K_BASE_PAT_STR;
        let pieces = OnceLock::new();
        if !o200k_fast {
            let compiled = bpe::compile_bounded_fancy_regex(pattern)?;
            let _ = pieces.set(compiled);
        }

        let data = std::str::from_utf8(bytes).map_err(|_| bad())?;
        // Decode all vocabulary tokens into one contiguous buffer (zero per-token Vec mallocs).
        let mut raw_arena = Vec::with_capacity(size.saturating_mul(6));
        let mut offsets = Vec::with_capacity(size + 1);
        offsets.push(0usize);
        let mut lengths = Vec::with_capacity(size);
        let mut max_by_first = [0usize; 256];
        let mut max_by_pair: Box<[u8; 65_536]> = vec![0u8; 65_536]
            .into_boxed_slice()
            .try_into()
            .expect("fixed pair max table");
        let mut single_ranks = [Rank::MAX; 256];
        // The file appends control tokens after its ordinary vocabulary.
        for (i, line) in data.lines().take(size).enumerate() {
            let (token, id) = line.split_once(' ').ok_or_else(bad)?;
            let rank = id.parse::<Rank>().map_err(|_| bad())?;
            if rank as usize != i {
                return Err(bad());
            }
            let start = raw_arena.len();
            STANDARD
                .decode_vec(token, &mut raw_arena)
                .map_err(|_| bad())?;
            let len = raw_arena.len() - start;
            if len == 0 || len > u16::MAX as usize {
                return Err(bad());
            }
            let first = raw_arena[start] as usize;
            max_by_first[first] = max_by_first[first].max(len);
            if len == 1 {
                single_ranks[first] = rank;
            } else {
                let p = u16::from_le_bytes([raw_arena[start], raw_arena[start + 1]]) as usize;
                let capped = len.min(255) as u8;
                if capped > max_by_pair[p] {
                    max_by_pair[p] = capped;
                }
            }
            lengths.push(len as u16);
            offsets.push(raw_arena.len());
        }
        if lengths.len() != size {
            return Err(bad());
        }
        let ranks = RankTable::from_entries(
            size,
            (0..size).map(|i| (&raw_arena[offsets[i]..offsets[i + 1]], i as Rank)),
        )?;
        if !ranks.all_single_bytes() {
            return Err(bad());
        }

        // Every rank remembers its longest proper prefix and, when reachable
        // through lower-ranked merges, the two tokens that formed it. Populate the
        // final open-addressed `MergeTable` directly without an intermediate FxHashMap.
        let mut prefix = vec![None; size];
        let mut splits: Vec<Pair> = (0..size as Rank).map(|id| (id, id)).collect();
        let mut merges = MergeTable::with_capacity(size)?;
        for id in 0..size as Rank {
            let tok = &raw_arena[offsets[id as usize]..offsets[id as usize + 1]];
            // Duplicate check: RankTable keeps the lowest rank for any duplicate byte sequence.
            if ranks.get(tok) != Some(id) {
                return Err(bad());
            }
            for cut in (1..tok.len()).rev() {
                let Some(left) = ranks.get(&tok[..cut]) else {
                    continue;
                };
                prefix[id as usize].get_or_insert(left);
                let Some(right) = ranks.get(&tok[cut..]) else {
                    continue;
                };
                if left < id && right < id && Self::valid_table(&splits, &merges, left, right) {
                    merges.insert_first(left, right, id, id);
                    splits[id as usize] = (left, right);
                    break;
                }
            }
        }
        Ok(Self {
            ranks,
            single_ranks,
            lengths,
            max_by_first,
            max_by_pair,
            prefix,
            splits,
            merges,
            pattern: pattern.to_owned(),
            pieces,
            o200k_fast,
        })
    }

    // Undo the later merge on either side. If an earlier merge could have
    // crossed this boundary, these two candidates cannot be adjacent.
    #[inline(always)]
    fn valid_table(splits: &[Pair], merges: &MergeTable, mut left: Rank, mut right: Rank) -> bool {
        let mut limit = Rank::MAX;
        loop {
            if merges
                .get(left, right)
                .is_some_and(|(combined, _)| combined < limit)
            {
                return false;
            }
            let inner_left = splits[left as usize].1;
            let inner_right = splits[right as usize].0;
            if inner_left == left && inner_right == right {
                return true;
            }
            if (left > right && inner_left != left) || inner_right == right {
                limit = left;
                left = inner_left;
            } else {
                limit = right + 1;
                right = inner_right;
            }
        }
    }

    #[inline(always)]
    fn valid(&self, left: Rank, right: Rank) -> bool {
        Self::valid_table(&self.splits, &self.merges, left, right)
    }

    #[inline]
    fn longest_bounded(&self, bytes: &[u8], max_cap: usize) -> Option<Rank> {
        let len = bytes.len().min(max_cap);
        if len == 0 {
            return None;
        }
        let b0 = bytes[0];
        if len == 1 {
            return Some(self.single_ranks[b0 as usize]);
        }
        let pmax = self.max_by_pair[u16::from_le_bytes([b0, bytes[1]]) as usize] as usize;
        if pmax == 0 {
            return Some(self.single_ranks[b0 as usize]);
        }
        let max = if pmax < 255 {
            pmax.min(len)
        } else {
            self.max_by_first[b0 as usize].min(len)
        };
        for n in (2..=max).rev() {
            if let Some(r) = self.ranks.get(&bytes[..n]) {
                return Some(r);
            }
        }
        Some(self.single_ranks[b0 as usize])
    }

    #[inline]
    pub(crate) fn is_o200k_fast(&self) -> bool {
        self.o200k_fast
    }

    fn piece_count_uncached(&self, bytes: &[u8]) -> Result<usize, Error> {
        // Caller already verified `bytes` is not a single token, so position 0 skips `len == bytes.len()`.
        let init_cap = bytes.len().saturating_sub(1);
        if bytes.len() <= 64 {
            let mut stack = [0 as Rank; 64];
            let mut slen = 0usize;
            let mut dead = [false; 65];
            let mut pos = 0usize;
            let mut next = self.longest_bounded(bytes, init_cap);
            while pos < bytes.len() {
                if let Some(rank) = next {
                    let end = pos + self.lengths[rank as usize] as usize;
                    if !dead[end] && (slen == 0 || self.valid(stack[slen - 1], rank)) {
                        stack[slen] = rank;
                        slen += 1;
                        pos = end;
                        next = self.longest_bounded(&bytes[pos..], bytes.len() - pos);
                    } else {
                        next = self.prefix[rank as usize];
                    }
                } else {
                    dead[pos] = true;
                    if slen == 0 {
                        return Err(Error::Tokenization("invalid H200K segmentation".into()));
                    }
                    slen -= 1;
                    let last = stack[slen];
                    pos -= self.lengths[last as usize] as usize;
                    next = self.prefix[last as usize];
                }
            }
            return Ok(slen);
        }
        let mut stack = Vec::new();
        let mut dead = vec![false; bytes.len() + 1];
        let mut pos = 0;
        let mut next = self.longest_bounded(bytes, init_cap);
        while pos < bytes.len() {
            if let Some(rank) = next {
                let end = pos + self.lengths[rank as usize] as usize;
                if !dead[end] && stack.last().is_none_or(|&prev| self.valid(prev, rank)) {
                    stack.push(rank);
                    pos = end;
                    next = self.longest_bounded(&bytes[pos..], bytes.len() - pos);
                } else {
                    next = self.prefix[rank as usize];
                }
            } else {
                dead[pos] = true;
                let last = stack
                    .pop()
                    .ok_or_else(|| Error::Tokenization("invalid H200K segmentation".into()))?;
                pos -= self.lengths[last as usize] as usize;
                next = self.prefix[last as usize];
            }
        }
        Ok(stack.len())
    }

    fn piece_spans_uncached(
        &self,
        base: usize,
        bytes: &[u8],
        out: &mut Vec<std::ops::Range<usize>>,
    ) -> Result<(), Error> {
        let init_cap = bytes.len().saturating_sub(1);
        if bytes.len() <= 64 {
            let mut stack = [0 as Rank; 64];
            let mut slen = 0usize;
            let mut dead = [false; 65];
            let mut pos = 0usize;
            let mut next = self.longest_bounded(bytes, init_cap);
            while pos < bytes.len() {
                if let Some(rank) = next {
                    let end = pos + self.lengths[rank as usize] as usize;
                    if !dead[end] && (slen == 0 || self.valid(stack[slen - 1], rank)) {
                        stack[slen] = rank;
                        slen += 1;
                        pos = end;
                        next = self.longest_bounded(&bytes[pos..], bytes.len() - pos);
                    } else {
                        next = self.prefix[rank as usize];
                    }
                } else {
                    dead[pos] = true;
                    if slen == 0 {
                        return Err(Error::Tokenization("invalid H200K segmentation".into()));
                    }
                    slen -= 1;
                    let last = stack[slen];
                    pos -= self.lengths[last as usize] as usize;
                    next = self.prefix[last as usize];
                }
            }
            let mut cur = base;
            for &rank in &stack[..slen] {
                let len = self.lengths[rank as usize] as usize;
                out.push(cur..cur + len);
                cur += len;
            }
            return Ok(());
        }
        let mut stack = Vec::new();
        let mut dead = vec![false; bytes.len() + 1];
        let mut pos = 0;
        let mut next = self.longest_bounded(bytes, init_cap);
        while pos < bytes.len() {
            if let Some(rank) = next {
                let end = pos + self.lengths[rank as usize] as usize;
                if !dead[end] && stack.last().is_none_or(|&prev| self.valid(prev, rank)) {
                    stack.push(rank);
                    pos = end;
                    next = self.longest_bounded(&bytes[pos..], bytes.len() - pos);
                } else {
                    next = self.prefix[rank as usize];
                }
            } else {
                dead[pos] = true;
                let last = stack
                    .pop()
                    .ok_or_else(|| Error::Tokenization("invalid H200K segmentation".into()))?;
                pos -= self.lengths[last as usize] as usize;
                next = self.prefix[last as usize];
            }
        }
        let mut cur = base;
        for rank in stack {
            let len = self.lengths[rank as usize] as usize;
            out.push(cur..cur + len);
            cur += len;
        }
        Ok(())
    }

    pub(crate) fn token_spans_into(
        &self,
        text: &str,
        out: &mut Vec<std::ops::Range<usize>>,
    ) -> Result<(), Error> {
        out.clear();
        if text.is_empty() {
            return Ok(());
        }
        let bytes = text.as_bytes();
        if self.o200k_fast {
            let o200k_mode = bpe::AsciiFastPath::SplitCase {
                contractions: true,
                digits: bpe::DigitMode::UpTo3,
                slash_after_punct: true,
                split_han: false,
            };
            let mut pos = 0;
            while pos < bytes.len() {
                let end = match bpe::o200k_ascii_next_safe(bytes, pos)
                    .or_else(|| bpe::scan_utf8_fast_path(o200k_mode, text, pos))
                {
                    Some(end) => end,
                    None => self
                        .pieces_regex()
                        .find_from_pos(text, pos)
                        .map_err(|e| Error::Tokenization(e.to_string()))?
                        .filter(|m| m.start() == pos)
                        .map_or_else(|| text.ceil_char_boundary(pos + 1), |m| m.end()),
                };
                let piece = &bytes[pos..end];
                if self.ranks.is_single_token_fast(piece) {
                    out.push(pos..end);
                } else {
                    self.piece_spans_uncached(pos, piece, out)?;
                }
                pos = end.max(text.ceil_char_boundary(pos + 1));
            }
            return Ok(());
        }
        for part in self.pieces_regex().find_iter(text) {
            let part = part.map_err(|e| Error::Tokenization(e.to_string()))?;
            let start = part.start();
            let end = part.end();
            let piece = &bytes[start..end];
            if self.ranks.is_single_token_fast(piece) {
                out.push(start..end);
            } else {
                self.piece_spans_uncached(start, piece, out)?;
            }
        }
        Ok(())
    }

    pub(crate) fn count(&self, text: &str) -> Result<u64, Error> {
        #[cfg(feature = "parallel")]
        if self.o200k_fast
            && let Some(_permit) = crate::backends::split_permit(text.len())
        {
            use rayon::prelude::*;
            let splits =
                bpe::find_safe_bpe_splits(text, crate::backends::PARALLEL_MIN_CHUNK_BYTES, true);
            if splits.len() >= 3 {
                return (0..splits.len() - 1)
                    .into_par_iter()
                    .try_fold(
                        || 0u64,
                        |acc, i| Ok(acc + self.count_serial(&text[splits[i]..splits[i + 1]])?),
                    )
                    .try_reduce(|| 0u64, |a, b| Ok(a + b));
            }
        }
        self.count_serial(text)
    }

    fn count_serial(&self, text: &str) -> Result<u64, Error> {
        MergeCache::with_for_len(text.len(), |mut cache| {
            let mut total = 0u64;
            if self.o200k_fast {
                let bytes = text.as_bytes();
                let o200k_mode = bpe::AsciiFastPath::SplitCase {
                    contractions: true,
                    digits: bpe::DigitMode::UpTo3,
                    slash_after_punct: true,
                    split_han: false,
                };
                let mut pos = 0;
                while pos < bytes.len() {
                    let end = match bpe::o200k_ascii_next_safe(bytes, pos)
                        .or_else(|| bpe::scan_utf8_fast_path(o200k_mode, text, pos))
                    {
                        Some(end) => end,
                        None => self
                            .pieces_regex()
                            .find_from_pos(text, pos)
                            .map_err(|e| Error::Tokenization(e.to_string()))?
                            .filter(|m| m.start() == pos)
                            .map_or_else(|| text.ceil_char_boundary(pos + 1), |m| m.end()),
                    };
                    let piece = &bytes[pos..end];
                    total += if self.ranks.is_single_token_fast(piece) {
                        1
                    } else if let Some(cache) = cache.as_deref_mut() {
                        cache.try_count(piece, || self.piece_count_uncached(piece))? as u64
                    } else {
                        self.piece_count_uncached(piece)? as u64
                    };
                    pos = end.max(text.ceil_char_boundary(pos + 1));
                }
                return Ok(total);
            }
            for part in self.pieces_regex().find_iter(text) {
                let part = part.map_err(|e| Error::Tokenization(e.to_string()))?;
                let piece = part.as_str().as_bytes();
                total += if self.ranks.is_single_token_fast(piece) {
                    1
                } else if let Some(cache) = cache.as_deref_mut() {
                    cache.try_count(piece, || self.piece_count_uncached(piece))? as u64
                } else {
                    self.piece_count_uncached(piece)? as u64
                };
            }
            Ok(total)
        })
    }
}
