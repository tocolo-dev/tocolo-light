//! Tinker's H200K ordinary-text encoder. Pair validation and backtracking are
//! adapted from GitHub's rust-gems BPE algorithm (docs/licenses/rust-gems.txt).
use crate::{Artifact, Error, backends::bpe};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use fancy_regex::Regex;
use rustc_hash::FxHashMap;
use std::sync::OnceLock;

type Rank = u32;
type Pair = (Rank, Rank);

pub(crate) struct Encoder {
    ranks: FxHashMap<Vec<u8>, Rank>,
    lengths: Vec<usize>,
    max_by_first: [usize; 256],
    prefix: Vec<Option<Rank>>,
    splits: Vec<Pair>,
    merges: FxHashMap<Pair, Rank>,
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
        let mut encoder = Self {
            ranks: FxHashMap::default(),
            lengths: Vec::with_capacity(size),
            max_by_first: [0; 256],
            prefix: Vec::with_capacity(size),
            splits: Vec::with_capacity(size),
            merges: FxHashMap::default(),
            pattern: pattern.to_owned(),
            pieces,
            o200k_fast,
        };
        let data = std::str::from_utf8(bytes).map_err(|_| bad())?;
        // The file appends control tokens after its ordinary vocabulary.
        for (i, line) in data.lines().take(size).enumerate() {
            let (token, id) = line.split_once(' ').ok_or_else(bad)?;
            let rank = id.parse::<Rank>().map_err(|_| bad())?;
            let token = STANDARD.decode(token).map_err(|_| bad())?;
            if rank as usize != i || token.is_empty() {
                return Err(bad());
            }
            let first = token[0] as usize;
            encoder.max_by_first[first] = encoder.max_by_first[first].max(token.len());
            encoder.lengths.push(token.len());
            if encoder.ranks.insert(token, rank).is_some() {
                return Err(bad());
            }
        }
        if encoder.ranks.len() != size || !(0..=255u8).all(|b| encoder.ranks.contains_key(&[b][..]))
        {
            return Err(bad());
        }
        // Every rank remembers its longest proper prefix and, when reachable
        // through lower-ranked merges, the two tokens that formed it.
        encoder.prefix.resize(size, None);
        encoder.splits.extend((0..size as Rank).map(|id| (id, id)));
        let mut ordered: Vec<_> = encoder.ranks.iter().collect();
        ordered.sort_unstable_by_key(|(_, id)| **id);
        for (token, &id) in ordered {
            for cut in (1..token.len()).rev() {
                let Some(&left) = encoder.ranks.get(&token[..cut]) else {
                    continue;
                };
                encoder.prefix[id as usize].get_or_insert(left);
                let Some(&right) = encoder.ranks.get(&token[cut..]) else {
                    continue;
                };
                if left < id
                    && right < id
                    && Self::valid(&encoder.splits, &encoder.merges, left, right)
                {
                    encoder.merges.insert((left, right), id);
                    encoder.splits[id as usize] = (left, right);
                    break;
                }
            }
        }
        Ok(encoder)
    }

    // Undo the later merge on either side. If an earlier merge could have
    // crossed this boundary, these two candidates cannot be adjacent.
    fn valid(
        splits: &[Pair],
        merges: &FxHashMap<Pair, Rank>,
        mut left: Rank,
        mut right: Rank,
    ) -> bool {
        let mut limit = Rank::MAX;
        loop {
            if merges
                .get(&(left, right))
                .is_some_and(|&combined| combined < limit)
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

    fn longest(&self, bytes: &[u8]) -> Option<Rank> {
        let max = self.max_by_first[*bytes.first()? as usize].min(bytes.len());
        (1..=max)
            .rev()
            .find_map(|n| self.ranks.get(&bytes[..n]).copied())
    }

    #[inline]
    pub(crate) fn is_o200k_fast(&self) -> bool {
        self.o200k_fast
    }

    fn piece_count(&self, bytes: &[u8]) -> Result<usize, Error> {
        if self.ranks.contains_key(bytes) {
            return Ok(1);
        }
        if bytes.len() <= 64 {
            let mut stack = [0 as Rank; 64];
            let mut slen = 0usize;
            let mut dead = [false; 65];
            let mut pos = 0usize;
            let mut next = self.longest(bytes);
            while pos < bytes.len() {
                if let Some(rank) = next {
                    let end = pos + self.lengths[rank as usize];
                    if !dead[end]
                        && (slen == 0
                            || Self::valid(&self.splits, &self.merges, stack[slen - 1], rank))
                    {
                        stack[slen] = rank;
                        slen += 1;
                        pos = end;
                        next = self.longest(&bytes[pos..]);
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
                    pos -= self.lengths[last as usize];
                    next = self.prefix[last as usize];
                }
            }
            return Ok(slen);
        }
        let mut stack = Vec::new();
        let mut dead = vec![false; bytes.len() + 1];
        let mut pos = 0;
        let mut next = self.longest(bytes);
        while pos < bytes.len() {
            if let Some(rank) = next {
                let end = pos + self.lengths[rank as usize];
                if !dead[end]
                    && stack
                        .last()
                        .is_none_or(|&prev| Self::valid(&self.splits, &self.merges, prev, rank))
                {
                    stack.push(rank);
                    pos = end;
                    next = self.longest(&bytes[pos..]);
                } else {
                    next = self.prefix[rank as usize];
                }
            } else {
                dead[pos] = true;
                let last = stack
                    .pop()
                    .ok_or_else(|| Error::Tokenization("invalid H200K segmentation".into()))?;
                pos -= self.lengths[last as usize];
                next = self.prefix[last as usize];
            }
        }
        Ok(stack.len())
    }

    pub(crate) fn count(&self, text: &str) -> Result<u64, Error> {
        #[cfg(feature = "parallel")]
        if self.o200k_fast && text.len() >= 65_536 {
            use rayon::prelude::*;
            let splits = bpe::find_safe_bpe_splits(text, 32_768, true);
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
        let mut total = 0;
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
                total += self.piece_count(&bytes[pos..end])? as u64;
                pos = end.max(text.ceil_char_boundary(pos + 1));
            }
            return Ok(total);
        }
        for part in self.pieces_regex().find_iter(text) {
            let part = part.map_err(|e| Error::Tokenization(e.to_string()))?;
            total += self.piece_count(part.as_str().as_bytes())? as u64;
        }
        Ok(total)
    }

    #[allow(dead_code)]
    pub(crate) fn approx_memory_bytes(&self) -> usize {
        let map_entries = self.ranks.capacity()
            * (std::mem::size_of::<Vec<u8>>() + std::mem::size_of::<Rank>() + 8);
        let key_heap: usize = self.ranks.keys().map(Vec::capacity).sum();
        let merges_bytes = self.merges.capacity()
            * (std::mem::size_of::<Pair>() + std::mem::size_of::<Rank>() + 8);
        map_entries
            + key_heap
            + merges_bytes
            + self.lengths.capacity() * std::mem::size_of::<usize>()
            + self.prefix.capacity() * std::mem::size_of::<Option<Rank>>()
            + self.splits.capacity() * std::mem::size_of::<Pair>()
    }
}

/// Experimental side-by-side `ByteTrie` implementation of Tinker's H200K encoder
/// (kept alongside `Encoder` for A/B load-time, RAM, and throughput evaluation).
#[allow(dead_code)]
pub(crate) struct TrieEncoder {
    trie: crate::backends::trie::ByteTrie,
    lengths: Vec<u32>,
    prefix: Vec<Option<Rank>>,
    splits: Vec<Pair>,
    merges: FxHashMap<Pair, Rank>,
    pattern: String,
    pieces: OnceLock<Regex>,
    o200k_fast: bool,
}

#[allow(dead_code)]
impl TrieEncoder {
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
        // Decode all vocabulary tokens into one flat arena (1 heap alloc instead of 200k Vecs).
        let mut arena: Vec<u8> = Vec::with_capacity(size.saturating_mul(8));
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(size);
        let mut lengths: Vec<u32> = Vec::with_capacity(size);
        let mut decode_buf = Vec::with_capacity(64);
        for (i, line) in data.lines().take(size).enumerate() {
            let (token, id) = line.split_once(' ').ok_or_else(bad)?;
            let rank = id.parse::<Rank>().map_err(|_| bad())?;
            decode_buf.clear();
            STANDARD
                .decode_vec(token, &mut decode_buf)
                .map_err(|_| bad())?;
            if rank as usize != i || decode_buf.is_empty() {
                return Err(bad());
            }
            let start = arena.len();
            arena.extend_from_slice(&decode_buf);
            spans.push((start, arena.len()));
            lengths.push(decode_buf.len() as u32);
        }
        if spans.len() != size {
            return Err(bad());
        }
        let trie = crate::backends::trie::ByteTrie::build(
            spans
                .iter()
                .enumerate()
                .map(|(i, &(s, e))| (&arena[s..e], i as Rank)),
        )?;
        // Verify uniqueness (every span resolves back to its own rank) and all 256 single bytes.
        for (i, &(s, e)) in spans.iter().enumerate() {
            if trie.exact(&arena[s..e]) != Some(i as Rank) {
                return Err(bad());
            }
        }
        if !(0..=255u8).all(|b| trie.exact(&[b]).is_some()) {
            return Err(bad());
        }
        let mut prefix = vec![None; size];
        let mut splits: Vec<Pair> = (0..size as Rank).map(|id| (id, id)).collect();
        let mut merges: FxHashMap<Pair, Rank> = FxHashMap::default();
        merges.reserve(size);
        for (id_usize, &(s, e)) in spans.iter().enumerate() {
            let id = id_usize as Rank;
            let token = &arena[s..e];
            for cut in (1..token.len()).rev() {
                let Some(left) = trie.exact(&token[..cut]) else {
                    continue;
                };
                prefix[id_usize].get_or_insert(left);
                let Some(right) = trie.exact(&token[cut..]) else {
                    continue;
                };
                if left < id && right < id && Encoder::valid(&splits, &merges, left, right) {
                    merges.insert((left, right), id);
                    splits[id_usize] = (left, right);
                    break;
                }
            }
        }
        Ok(Self {
            trie,
            lengths,
            prefix,
            splits,
            merges,
            pattern: pattern.to_owned(),
            pieces,
            o200k_fast,
        })
    }

    #[inline(always)]
    fn longest(&self, bytes: &[u8]) -> Option<Rank> {
        self.trie.longest_prefix(bytes).map(|(_, rank)| rank)
    }

    fn piece_count(&self, bytes: &[u8]) -> Result<usize, Error> {
        // One forward trie walk answers BOTH whole-piece membership AND initial longest prefix!
        let first_match = self.trie.longest_prefix(bytes);
        if let Some((mlen, _)) = first_match
            && mlen == bytes.len()
        {
            return Ok(1);
        }
        let mut next = first_match.map(|(_, rank)| rank);
        if bytes.len() <= 64 {
            let mut stack = [0 as Rank; 64];
            let mut slen = 0usize;
            let mut dead = [false; 65];
            let mut pos = 0usize;
            while pos < bytes.len() {
                if let Some(rank) = next {
                    let end = pos + self.lengths[rank as usize] as usize;
                    if !dead[end]
                        && (slen == 0
                            || Encoder::valid(&self.splits, &self.merges, stack[slen - 1], rank))
                    {
                        stack[slen] = rank;
                        slen += 1;
                        pos = end;
                        next = self.longest(&bytes[pos..]);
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
        while pos < bytes.len() {
            if let Some(rank) = next {
                let end = pos + self.lengths[rank as usize] as usize;
                if !dead[end]
                    && stack
                        .last()
                        .is_none_or(|&prev| Encoder::valid(&self.splits, &self.merges, prev, rank))
                {
                    stack.push(rank);
                    pos = end;
                    next = self.longest(&bytes[pos..]);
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

    pub(crate) fn count(&self, text: &str) -> Result<u64, Error> {
        #[cfg(feature = "parallel")]
        if self.o200k_fast && text.len() >= 65_536 {
            use rayon::prelude::*;
            let splits = bpe::find_safe_bpe_splits(text, 32_768, true);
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
        let mut total = 0;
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
                total += self.piece_count(&bytes[pos..end])? as u64;
                pos = end.max(text.ceil_char_boundary(pos + 1));
            }
            return Ok(total);
        }
        for part in self.pieces_regex().find_iter(text) {
            let part = part.map_err(|e| Error::Tokenization(e.to_string()))?;
            total += self.piece_count(part.as_str().as_bytes())? as u64;
        }
        Ok(total)
    }

    pub(crate) fn approx_memory_bytes(&self) -> usize {
        let merges_bytes = self.merges.capacity()
            * (std::mem::size_of::<Pair>() + std::mem::size_of::<Rank>() + 8);
        self.trie.memory_bytes()
            + merges_bytes
            + self.lengths.capacity() * std::mem::size_of::<u32>()
            + self.prefix.capacity() * std::mem::size_of::<Option<Rank>>()
            + self.splits.capacity() * std::mem::size_of::<Pair>()
    }
}
