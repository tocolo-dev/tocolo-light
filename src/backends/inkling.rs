//! Tinker's H200K ordinary-text encoder. Pair validation and backtracking are
//! adapted from GitHub's rust-gems BPE algorithm (docs/licenses/rust-gems.txt).
use crate::{
    Artifact, Error,
    backends::{
        bpe::{self, MergeCache, RankTable, SpanCache},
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
        // Decode all vocabulary tokens into one contiguous buffer (zero per-token Vec mallocs),
        // parallelizing line parsing + base64 decode on large multi-core loads.
        #[cfg(feature = "parallel")]
        let use_par = size >= 16_384 && rayon::current_num_threads() > 1;
        #[cfg(not(feature = "parallel"))]
        let use_par = false;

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

        let ranks = if use_par {
            #[cfg(feature = "parallel")]
            {
                use rayon::prelude::*;
                let lines: Vec<&str> = data.lines().take(size).collect();
                if lines.len() != size {
                    return Err(bad());
                }
                const DEC_CHUNK: usize = 16_384;
                struct DecChunk {
                    arena: Vec<u8>,
                    lengths: Vec<u16>,
                    max_by_first: [usize; 256],
                    pair_lens: Vec<(u16, u8)>,
                    singles: Vec<(u8, Rank)>,
                }
                let dec_chunks: Result<Vec<DecChunk>, Error> = lines
                    .par_chunks(DEC_CHUNK)
                    .enumerate()
                    .map(|(ci, chunk)| {
                        let base_id = ci * DEC_CHUNK;
                        let mut la = Vec::with_capacity(chunk.len() * 6);
                        let mut ll = Vec::with_capacity(chunk.len());
                        let mut lf = [0usize; 256];
                        let mut pl = Vec::with_capacity(chunk.len());
                        let mut sg = Vec::new();
                        for (j, &line) in chunk.iter().enumerate() {
                            let expected = base_id + j;
                            let (token, id) = line.split_once(' ').ok_or_else(bad)?;
                            let rank = id.parse::<Rank>().map_err(|_| bad())?;
                            if rank as usize != expected {
                                return Err(bad());
                            }
                            let start = la.len();
                            STANDARD.decode_vec(token, &mut la).map_err(|_| bad())?;
                            let len = la.len() - start;
                            if len == 0 || len > u16::MAX as usize {
                                return Err(bad());
                            }
                            let first = la[start] as usize;
                            lf[first] = lf[first].max(len);
                            if len == 1 {
                                sg.push((la[start], rank));
                            } else {
                                let p = u16::from_le_bytes([la[start], la[start + 1]]);
                                pl.push((p, len.min(255) as u8));
                            }
                            ll.push(len as u16);
                        }
                        Ok(DecChunk {
                            arena: la,
                            lengths: ll,
                            max_by_first: lf,
                            pair_lens: pl,
                            singles: sg,
                        })
                    })
                    .collect();
                let mut rank_spans: Vec<(u32, u32, Rank)> = Vec::with_capacity(size);
                let mut cur_id = 0u32;
                for ch in dec_chunks? {
                    for (dst, &src) in max_by_first.iter_mut().zip(ch.max_by_first.iter()) {
                        *dst = (*dst).max(src);
                    }
                    for (b, r) in ch.singles {
                        single_ranks[b as usize] = r;
                    }
                    for (p, cap) in ch.pair_lens {
                        let slot = &mut max_by_pair[p as usize];
                        if cap > *slot {
                            *slot = cap;
                        }
                    }
                    let mut pos = raw_arena.len();
                    raw_arena.extend_from_slice(&ch.arena);
                    for len in ch.lengths {
                        let next = pos + len as usize;
                        lengths.push(len);
                        offsets.push(next);
                        rank_spans.push((
                            u32::try_from(pos).map_err(|_| bad())?,
                            u32::try_from(next).map_err(|_| bad())?,
                            cur_id,
                        ));
                        pos = next;
                        cur_id += 1;
                    }
                }
                RankTable::from_arena_spans(&raw_arena, &rank_spans, true).map_err(|_| bad())?
            }
            #[cfg(not(feature = "parallel"))]
            unreachable!()
        } else {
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
            RankTable::from_unique_entries(
                size,
                (0..size).map(|i| (&raw_arena[offsets[i]..offsets[i + 1]], i as Rank)),
            )
            .map_err(|_| bad())?
        };
        if !ranks.all_single_bytes() {
            return Err(bad());
        }

        // Every rank remembers its longest proper prefix and, when reachable
        // through lower-ranked merges, the two tokens that formed it. Populate the
        // final open-addressed `MergeTable` directly without an intermediate FxHashMap.
        let mut prefix = vec![None; size];
        let mut splits: Vec<Pair> = (0..size as Rank).map(|id| (id, id)).collect();
        let mut merges = MergeTable::with_capacity(size)?;
        let lookup_slice = |slice: &[u8]| -> Option<Rank> {
            let len = slice.len();
            if len == 1 {
                return Some(single_ranks[slice[0] as usize]);
            }
            let pmax = max_by_pair[u16::from_le_bytes([slice[0], slice[1]]) as usize] as usize;
            if pmax == 0 || (pmax < 255 && len > pmax) {
                return None;
            }
            ranks.get(slice)
        };
        if use_par {
            #[cfg(feature = "parallel")]
            {
                use rayon::prelude::*;
                const CHUNK: usize = 8_192;
                let num_chunks = size.div_ceil(CHUNK);
                // Phase 1 (parallel): resolve read-only `prefix[id]` and descending candidate
                // `(left, right)` pairs (`left < id && right < id`) into flat per-chunk buffers.
                struct ChunkCands {
                    start: usize,
                    prefixes: Vec<Option<Rank>>,
                    cand_ends: Vec<u32>,
                    cands: Vec<Pair>,
                }
                let chunks: Vec<ChunkCands> = (0..num_chunks)
                    .into_par_iter()
                    .map(|c| {
                        let start = c * CHUNK;
                        let end = (start + CHUNK).min(size);
                        let len = end - start;
                        let mut prefixes = vec![None; len];
                        let mut cand_ends = Vec::with_capacity(len);
                        let mut cands = Vec::with_capacity(len * 2);
                        for id in start..end {
                            let id_r = id as Rank;
                            let tok = &raw_arena[offsets[id]..offsets[id + 1]];
                            if tok.len() == 2 {
                                let left = single_ranks[tok[0] as usize];
                                let right = single_ranks[tok[1] as usize];
                                prefixes[id - start] = Some(left);
                                if left < id_r && right < id_r {
                                    cands.push((left, right));
                                }
                            } else if tok.len() > 2 {
                                let mut pref = None;
                                for cut in (1..tok.len()).rev() {
                                    let Some(left) = lookup_slice(&tok[..cut]) else {
                                        continue;
                                    };
                                    pref.get_or_insert(left);
                                    if left >= id_r {
                                        continue;
                                    }
                                    let Some(right) = lookup_slice(&tok[cut..]) else {
                                        continue;
                                    };
                                    if right < id_r {
                                        cands.push((left, right));
                                    }
                                }
                                prefixes[id - start] = pref;
                            }
                            cand_ends.push(cands.len() as u32);
                        }
                        ChunkCands {
                            start,
                            prefixes,
                            cand_ends,
                            cands,
                        }
                    })
                    .collect();
                // Phase 2 (serial): validate candidates against evolving `splits` / `merges`.
                for ch in chunks {
                    prefix[ch.start..ch.start + ch.prefixes.len()].copy_from_slice(&ch.prefixes);
                    let mut prev_end = 0usize;
                    for (local_i, &end_u32) in ch.cand_ends.iter().enumerate() {
                        let id = ch.start + local_i;
                        let end_i = end_u32 as usize;
                        if end_i > prev_end {
                            let id_r = id as Rank;
                            if offsets[id + 1] - offsets[id] == 2 {
                                let (left, right) = ch.cands[prev_end];
                                merges.insert_first(left, right, id_r, id_r);
                                splits[id] = (left, right);
                            } else {
                                for &(left, right) in &ch.cands[prev_end..end_i] {
                                    if Self::valid_table(&splits, &merges, left, right) {
                                        merges.insert_first(left, right, id_r, id_r);
                                        splits[id] = (left, right);
                                        break;
                                    }
                                }
                            }
                        }
                        prev_end = end_i;
                    }
                }
            }
        } else {
            for id in 0..size as Rank {
                let tok = &raw_arena[offsets[id as usize]..offsets[id as usize + 1]];
                if tok.len() == 2 {
                    let left = single_ranks[tok[0] as usize];
                    let right = single_ranks[tok[1] as usize];
                    prefix[id as usize] = Some(left);
                    if left < id && right < id {
                        merges.insert_first(left, right, id, id);
                        splits[id as usize] = (left, right);
                    }
                    continue;
                }
                for cut in (1..tok.len()).rev() {
                    let Some(left) = lookup_slice(&tok[..cut]) else {
                        continue;
                    };
                    prefix[id as usize].get_or_insert(left);
                    if left >= id {
                        continue;
                    }
                    let Some(right) = lookup_slice(&tok[cut..]) else {
                        continue;
                    };
                    if right < id && Self::valid_table(&splits, &merges, left, right) {
                        merges.insert_first(left, right, id, id);
                        splits[id as usize] = (left, right);
                        break;
                    }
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
        self.token_spans_with_base(text, 0, out)
    }

    pub(crate) fn token_spans_with_base(
        &self,
        text: &str,
        base: usize,
        out: &mut Vec<std::ops::Range<usize>>,
    ) -> Result<(), Error> {
        out.clear();
        if text.is_empty() {
            return Ok(());
        }
        let bytes = text.as_bytes();
        SpanCache::with_for_len(bytes.len(), |mut cache| {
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
                        out.push(base + pos..base + end);
                    } else if let Some(cache) = cache.as_deref_mut() {
                        cache.try_emit(base + pos, piece, out, |b, p, o| {
                            self.piece_spans_uncached(b, p, o)
                        })?;
                    } else {
                        self.piece_spans_uncached(base + pos, piece, out)?;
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
                    out.push(base + start..base + end);
                } else if let Some(cache) = cache.as_deref_mut() {
                    cache.try_emit(base + start, piece, out, |b, p, o| {
                        self.piece_spans_uncached(b, p, o)
                    })?;
                } else {
                    self.piece_spans_uncached(base + start, piece, out)?;
                }
            }
            Ok(())
        })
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Artifact;

    #[test]
    fn token_spans_with_base_uses_span_cache_and_matches_count() {
        // Minimal valid 256-byte + 2-merge H200K tiktoken vocabulary.
        let mut lines = String::new();
        for b in 0u8..=255 {
            lines.push_str(&format!("{} {b}\n", STANDARD.encode([b])));
        }
        lines.push_str(&format!("{} 256\n", STANDARD.encode(b"ab")));
        lines.push_str(&format!("{} 257\n", STANDARD.encode(b"cd")));
        let pin = Artifact {
            format: Some("tml_h200k".into()),
            pattern: Some(bpe::O200K_BASE_PAT_STR.into()),
            chunking: None,
            ordinary_vocab_size: Some(258),
            url: None,
            revision: String::new(),
            sha256: String::new(),
            bytes: 0,
            license: String::new(),
            user_template: None,
            embedding_special_tokens: None,
            speech_voices: None,
        };
        let enc = Encoder::load(lines.as_bytes(), &pin).unwrap();
        let text = "abcdxyz abcdxyz abcdxyz\n".repeat(400);
        let expected_count = enc.count(&text).unwrap() as usize;
        let mut spans0 = Vec::new();
        enc.token_spans_into(&text, &mut spans0).unwrap();
        assert_eq!(spans0.len(), expected_count);
        assert_eq!(spans0.first().unwrap().start, 0);
        assert_eq!(spans0.last().unwrap().end, text.len());
        assert!(spans0.windows(2).all(|w| w[0].end == w[1].start));

        let mut spans_shifted = Vec::new();
        enc.token_spans_with_base(&text, 128, &mut spans_shifted)
            .unwrap();
        assert_eq!(spans_shifted.len(), spans0.len());
        for (a, b) in spans0.iter().zip(spans_shifted.iter()) {
            assert_eq!(a.start + 128..a.end + 128, *b);
        }
    }
}
