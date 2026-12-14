//! The min-cost tiling, with the marked-stream vocabulary as an Aho-Corasick
//! automaton over UTF-8 bytes.
//!
//! Port of ctok's `engine.py`, count-only: marker atoms are in the vocabulary
//! as cost-1 tokens, so a marker no piece absorbs tiles as itself; the count
//! is the number of tiles. Token materialization (`tokenize()`) is not ported
//! — every consumer here needs the count alone.
//!
//! The vocabulary is matched with one Aho-Corasick transition per stream byte:
//! the state a byte lands in names, through its dictionary-link chain, every
//! piece ending at that byte, so the DP scores exactly the candidate tiles that
//! exist. A trie of reversed pieces answers the same question with a fresh
//! backwards descent per position, re-walking the vocabulary for every byte.
//!
//! Only pieces that end where a tile ends are candidates, and all of them are
//! scored: `best` is *not* monotone, because a long piece can cover a prefix
//! that is expensive to tile, so the longest match is not always the cheapest.
//!
//! Stream and vocabulary are both UTF-8 byte strings, never decoded character
//! sequences: a tile boundary is a byte offset, a transition is one byte, and a
//! character is decoded only where no piece covers it. Byte matching is exact
//! because a substring of valid UTF-8 that is itself valid UTF-8 must start on
//! a character boundary — a continuation byte cannot open a sequence — so no
//! piece can match across a character seam, and no match can be shorter than
//! its final character.

use std::collections::{HashSet, VecDeque};

use super::{constants::is_marker_byte, normalize::FrameParams};

/// Whether `b` continues a multi-byte UTF-8 sequence, so it is not the start of
/// a character and no tile may begin or end there.
#[inline]
const fn is_continuation(b: u8) -> bool {
    b & 0xc0 == 0x80
}

/// The vocabulary as an Aho-Corasick automaton: [`PieceMatcher::advance`] walks
/// the stream one byte at a time and the dictionary-link chain from the state
/// it lands in enumerates every piece ending at that byte, longest first.
pub struct PieceMatcher {
    states: Vec<State>,
    edge_bytes: Vec<u8>,
    edge_targets: Vec<u32>,
    /// Dense transitions out of the root, which is the hottest state by far.
    /// Zero (the root itself) where no piece starts with that byte.
    root_goto: [u32; 256],
    /// State reached from the root on `BOW` (0 if absent), plus its dense
    /// transition table (over half of all `ctok_v3` pieces begin with `BOW`).
    bow_state: u32,
    bow_goto: [u32; 256],
    /// States reached on `[SHIFT, BOW]` and `[CAPS, BOW]` (0 if absent), for
    /// single-token title-case and all-caps word lookups.
    shift_bow_state: u32,
    caps_bow_state: u32,
    /// Byte length of the longest piece: how far back the tiling DP reads.
    max_len: usize,
}

/// One automaton state: goto edges, the fail link, and the piece chain the DP
/// reads. Sixteen bytes, so a transition and the match it reports share a cache
/// line.
struct State {
    edge_start: u32,
    /// Longest proper suffix of this state's path that is also a state.
    fail: u32,
    /// Next state along the fail chain at which a piece ends, 0 for none — the
    /// root can serve as that sentinel because no piece is empty.
    dict: u32,
    edge_count: u16,
    /// Byte length of the piece ending in this state, 0 if none ends here.
    out_len: u16,
}

/// Construction form: the vocabulary arrives sorted by bytes (the blob is
/// front-coded), so the trie grows along one path stack without any hashing,
/// and each parent's edges are created in increasing byte order.
struct Builder {
    terminal: Vec<bool>,
    depth: Vec<u32>,
    edges: Vec<(u32, u8, u32)>,
    /// States along the piece last inserted, indexed by prefix length.
    path: Vec<u32>,
}

impl Builder {
    fn new(piece_count: usize) -> Self {
        Self {
            terminal: vec![false],
            depth: vec![0],
            edges: Vec::with_capacity(piece_count * 2),
            path: vec![0],
        }
    }

    /// Insert the next piece of the sorted list: `shared` leading bytes the
    /// previous piece already walked, then `suffix`.
    fn push_piece(&mut self, shared: usize, suffix: &[u8]) {
        self.path.truncate(shared + 1);
        let mut at = *self.path.last().expect("root state");
        for &b in suffix {
            let child = self.terminal.len() as u32;
            self.terminal.push(false);
            self.depth.push(self.depth[at as usize] + 1);
            self.edges.push((at, b, child));
            self.path.push(child);
            at = child;
        }
        self.terminal[at as usize] = true;
    }

    /// Group the edges by parent and link the automaton.
    fn freeze(self) -> PieceMatcher {
        let count = self.terminal.len();
        // Counting sort by parent; within a parent the creation order is
        // already byte-sorted, so the groups come out sorted.
        let mut offsets = vec![0u32; count + 1];
        for &(parent, ..) in &self.edges {
            offsets[parent as usize + 1] += 1;
        }
        for i in 0..count {
            offsets[i + 1] += offsets[i];
        }
        let mut edge_bytes = vec![0u8; self.edges.len()];
        let mut edge_targets = vec![0u32; self.edges.len()];
        let mut cursor = offsets.clone();
        for &(parent, b, child) in &self.edges {
            let at = cursor[parent as usize] as usize;
            cursor[parent as usize] += 1;
            edge_bytes[at] = b;
            edge_targets[at] = child;
        }

        let states = (0..count)
            .map(|i| State {
                edge_start: offsets[i],
                edge_count: u16::try_from(offsets[i + 1] - offsets[i]).expect("byte fanout"),
                out_len: 0,
                fail: 0,
                dict: 0,
            })
            .collect();
        let mut matcher = PieceMatcher {
            states,
            edge_bytes,
            edge_targets,
            root_goto: [0; 256],
            bow_state: 0,
            bow_goto: [0; 256],
            shift_bow_state: 0,
            caps_bow_state: 0,
            max_len: 0,
        };
        matcher.link(&self.terminal, &self.depth);
        matcher
    }
}

impl PieceMatcher {
    /// Fill the fail links, piece lengths and dictionary links breadth-first: a
    /// state's fail link points at a strictly shallower state, so every lookup
    /// below reads a state this loop has already linked.
    fn link(&mut self, terminal: &[bool], depth: &[u32]) {
        let mut queue: VecDeque<u32> = VecDeque::new();
        let root = &self.states[0];
        let (start, count) = (root.edge_start as usize, usize::from(root.edge_count));
        for i in start..start + count {
            let child = self.edge_targets[i];
            self.root_goto[usize::from(self.edge_bytes[i])] = child;
            queue.push_back(child);
        }
        let bow = self.root_goto[usize::from(super::constants::BOW)];
        self.bow_state = bow;
        if bow != 0 {
            let bst = &self.states[bow as usize];
            let (bstart, bcount) = (bst.edge_start as usize, usize::from(bst.edge_count));
            for i in bstart..bstart + bcount {
                self.bow_goto[usize::from(self.edge_bytes[i])] = self.edge_targets[i];
            }
        }
        let shift = self.root_goto[usize::from(super::constants::SHIFT)];
        if shift != 0 {
            self.shift_bow_state = self.goto(shift, super::constants::BOW).unwrap_or(0);
        }
        let caps = self.root_goto[usize::from(super::constants::CAPS)];
        if caps != 0 {
            self.caps_bow_state = self.goto(caps, super::constants::BOW).unwrap_or(0);
        }
        while let Some(u) = queue.pop_front() {
            let fail = self.states[u as usize].fail;
            self.states[u as usize].out_len = if terminal[u as usize] {
                self.max_len = self.max_len.max(depth[u as usize] as usize);
                u16::try_from(depth[u as usize]).expect("piece length fits u16")
            } else {
                0
            };
            // Shortcut straight to the next shorter piece, so the DP walks
            // matches only, never the whole fail chain.
            self.states[u as usize].dict = if self.states[fail as usize].out_len > 0 {
                fail
            } else {
                self.states[fail as usize].dict
            };
            let st = &self.states[u as usize];
            let (start, count) = (st.edge_start as usize, usize::from(st.edge_count));
            for i in start..start + count {
                let child = self.edge_targets[i];
                // `fail` is shallower than `u`, so this transition only reads
                // linked states and can never land on `child` itself.
                self.states[child as usize].fail = self.advance(fail, self.edge_bytes[i]);
                queue.push_back(child);
            }
        }
    }

    /// Follow one goto edge, or `None` when this state has no piece continuing
    /// with `b`.
    #[inline]
    fn goto(&self, state: u32, b: u8) -> Option<u32> {
        let st = &self.states[state as usize];
        let start = st.edge_start as usize;
        let bytes = &self.edge_bytes[start..start + usize::from(st.edge_count)];
        // Fanout is one or two bytes for most states, where scanning the sorted
        // run beats a binary search's branch chain; the wide states sit near
        // the root, and the root itself never gets here.
        let hit = if bytes.len() <= 8 {
            bytes
                .iter()
                .position(|&e| e >= b)
                .filter(|&i| bytes[i] == b)
        } else {
            bytes.binary_search(&b).ok()
        }?;
        Some(self.edge_targets[start + hit])
    }

    /// Consume one stream byte. Each fail step drops at least one level and a
    /// transition adds at most one, so the whole scan is linear in the stream.
    #[inline]
    fn advance(&self, state: u32, b: u8) -> u32 {
        let mut at = state;
        loop {
            if at == 0 {
                return self.root_goto[usize::from(b)];
            }
            if at == self.bow_state {
                let next = self.bow_goto[usize::from(b)];
                if next != 0 {
                    return next;
                }
                at = self.states[at as usize].fail;
                continue;
            }
            if let Some(next) = self.goto(at, b) {
                return next;
            }
            at = self.states[at as usize].fail;
        }
    }

    /// The pieces ending at the byte this state consumed, longest first: the
    /// state itself when one ends here, then its dictionary chain.
    #[inline]
    const fn matches(&self, state: u32) -> Matches<'_> {
        Matches {
            vocab: self,
            at: state,
        }
    }
}

/// Iterator over the byte lengths of the pieces ending at one stream position,
/// longest first.
struct Matches<'a> {
    vocab: &'a PieceMatcher,
    at: u32,
}

impl Iterator for Matches<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        loop {
            let st = &self.vocab.states[self.at as usize];
            let len = st.out_len;
            self.at = st.dict;
            if len > 0 {
                return Some(usize::from(len));
            }
            // Only the entry state can lack a piece; the chain holds nothing
            // but pieces after that.
            if self.at == 0 {
                return None;
            }
        }
    }
}

/// Incremental min-cost tiling over the cost-1 vocabulary plus a guaranteed
/// one-character floor, fed the marked stream in chunks
/// ([`push`](Self::push)) so the stream is never materialized whole. A
/// character no piece covers is priced by [`VocabCore::uncovered_cost`] (may
/// be > 1: a 4-byte letter with no piece costs its byte tiling).
///
/// Long pieces make `best` non-monotone — covering a longer prefix can cost
/// fewer tokens than covering a shorter one — so every piece ending at a
/// position is scored, not just the longest. The one-character floor is needed
/// only when no piece spells that character alone: any piece ending here covers
/// at least the final character (a piece cannot start mid-character), and the
/// character's own piece costs 1, never more than its floor.
// `ctok_v3` has `max_len == 128`, whose ring mask is `(128 + 1).next_power_of_two() - 1 == 255`,
// so 256 keeps the ring buffer completely stack-allocated with zero heap allocations.
const STACK_RING_CAP: usize = 256;

#[allow(clippy::large_enum_variant)]
enum RingBuf {
    Inline([u64; STACK_RING_CAP]),
    Heap(Vec<u64>),
}

impl RingBuf {
    #[inline]
    fn as_slice(&self) -> &[u64] {
        match self {
            Self::Inline(a) => a,
            Self::Heap(v) => v,
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u64] {
        match self {
            Self::Inline(a) => a,
            Self::Heap(v) => v,
        }
    }
}

pub struct Tiler<'a> {
    core: &'a VocabCore,
    /// `best[end & mask]`: min cost of the stream prefix ending at byte `end`.
    /// It is read only at `end - len` for a piece ending at `end` and at the
    /// start of the final character (≤ 4 bytes back), so a ring over that
    /// reach replaces a stream-length array. Offsets inside a character are
    /// never written or read, so their stale slots are harmless.
    best: RingBuf,
    mask: usize,
    state: u32,
    /// Stream bytes consumed so far.
    end: u64,
    /// The character being consumed: its bytes so far and its full length,
    /// known from the lead byte (the stream is valid UTF-8).
    ch: [u8; 4],
    ch_len: usize,
    ch_need: usize,
}

impl Tiler<'_> {
    /// Consume the next stream bytes.
    pub fn push(&mut self, bytes: &[u8]) {
        // The DP runs on locals, written back once per chunk: kept in `self`
        // across the calls in the loop, they were reloaded and stored per byte.
        let core = self.core;
        let vocab = &core.vocab;
        let mask = self.mask;
        let best = &mut self.best.as_mut_slice()[..=mask];
        let (mut state, mut end) = (self.state, self.end);
        let (mut ch, mut ch_len, mut ch_need) = (self.ch, self.ch_len, self.ch_need);
        for &b in bytes {
            state = vocab.advance(state, b);
            end += 1;
            if b < 0x80 {
                // Valid UTF-8 never has an ASCII byte mid-character, and every
                // single-byte character or marker has a guaranteed 1-token floor.
                ch_len = 0;
                ch_need = 0;
                let mut cost = best[(end.wrapping_sub(1) as usize) & mask] + 1;
                for len in vocab.matches(state) {
                    cost = cost.min(best[(end.wrapping_sub(len as u64) as usize) & mask] + 1);
                }
                best[(end as usize) & mask] = cost;
                continue;
            }
            if !is_continuation(b) {
                ch_len = 0;
                ch_need = match b {
                    0x00..=0x7f => 1,
                    0xc0..=0xdf => 2,
                    0xe0..=0xef => 3,
                    _ => 4,
                };
            }
            ch[ch_len & 3] = b;
            ch_len += 1;
            // Tiles start and end on character boundaries only; interior byte
            // positions of a character are never a DP state.
            if ch_len < ch_need {
                continue;
            }
            let mut cost = u64::MAX;
            let mut spelled = false;
            for len in vocab.matches(state) {
                cost = cost.min(best[(end.wrapping_sub(len as u64) as usize) & mask] + 1);
                spelled |= len == ch_len;
            }
            if !spelled {
                cost = cost.min(
                    best[(end.wrapping_sub(ch_len as u64) as usize) & mask]
                        + u64::from(core.uncovered_cost(&ch[..ch_len])),
                );
            }
            best[(end as usize) & mask] = cost;
        }
        (self.state, self.end) = (state, end);
        (self.ch, self.ch_len, self.ch_need) = (ch, ch_len, ch_need);
    }

    /// Whether no bytes are buffered since construction or the last reset.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.end == 0
    }

    /// Return the token count accumulated since the last reset and reset the DP
    /// to an empty stream at root state in O(1) (only valid at a proven tile boundary).
    #[inline]
    pub fn flush_and_reset(&mut self) -> u64 {
        if self.end == 0 {
            return 0;
        }
        let cost = self.finish();
        self.state = 0;
        self.end = 0;
        self.best.as_mut_slice()[0] = 0;
        self.ch_len = 0;
        self.ch_need = 0;
        cost
    }

    /// Token count of everything pushed (0 for an empty stream).
    pub fn finish(&self) -> u64 {
        self.best.as_slice()[(self.end as usize) & self.mask]
    }
}

/// What a codepoint costs when no piece covers it: a min-cost tiling of its
/// UTF-8 bytes over the partial byte-prefix tokens, every single byte
/// costing 1.
struct ByteFloor {
    /// Sorted sentinel-packed byte strings (≤ 4 bytes): membership is all that
    /// is needed, since every token costs 1.
    tokens: Vec<u64>,
    max_len: usize,
}

#[inline]
fn pack_bytes(bs: &[u8]) -> u64 {
    bs.iter().fold(1u64, |acc, &b| (acc << 8) | u64::from(b))
}

impl ByteFloor {
    fn cost_bytes(&self, bs: &[u8]) -> u32 {
        let n = bs.len();
        let mut best = [u32::MAX; 5];
        best[0] = 0;
        for i in 1..=n {
            for j in i.saturating_sub(self.max_len)..i {
                if best[j] != u32::MAX
                    && (i - j == 1 || self.tokens.binary_search(&pack_bytes(&bs[j..i])).is_ok())
                    && best[j] + 1 < best[i]
                {
                    best[i] = best[j] + 1;
                }
            }
        }
        best[n]
    }

    fn cost_char(&self, c: char) -> u32 {
        let mut buf = [0u8; 4];
        self.cost_bytes(c.encode_utf8(&mut buf).as_bytes())
    }
}

/// The first character of `bytes`, whose length the lead byte gives — valid
/// UTF-8 is guaranteed by both callers (vocabulary pieces and the encoder's own
/// output).
#[inline]
fn decode_char(bytes: &[u8]) -> char {
    #[inline]
    const fn cont(b: u8) -> u32 {
        (b & 0x3f) as u32
    }
    let lead = u32::from(bytes[0]);
    let cp = if lead < 0x80 {
        lead
    } else if lead < 0xe0 {
        (lead & 0x1f) << 6 | cont(bytes[1])
    } else if lead < 0xf0 {
        (lead & 0x0f) << 12 | cont(bytes[1]) << 6 | cont(bytes[2])
    } else {
        (lead & 0x07) << 18 | cont(bytes[1]) << 12 | cont(bytes[2]) << 6 | cont(bytes[3])
    };
    char::from_u32(cp).expect("valid UTF-8")
}

/// Byte cursor over the embedded vocabulary blob. The data is generated and
/// committed alongside the code, so malformed input is a build defect:
/// readers panic with context rather than propagating errors.
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        slice
    }

    fn u8(&mut self) -> u8 {
        self.take(1)[0]
    }

    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.take(2).try_into().expect("two bytes"))
    }

    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().expect("four bytes"))
    }

    fn varint(&mut self) -> usize {
        let mut value = 0usize;
        let mut shift = 0u32;
        loop {
            let byte = self.u8();
            value |= usize::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return value;
            }
            shift += 7;
            assert!(shift < 32, "ctok varint overflow");
        }
    }
}

/// The loaded vocabulary plus the scalars the encoder and tiler read from it.
/// One core serves every family that borrows its vocabulary file (v5 reuses
/// v4.7's with different frame scalars).
pub struct VocabCore {
    /// Measured metadata of the vocabulary file (v5 overrides parts of it).
    pub message_overhead: u32,
    /// See [`FrameParams::fold_quotes`].
    pub fold_quotes: bool,
    /// See [`FrameParams::allcaps_min`].
    pub allcaps_min: Option<usize>,
    vocab: PieceMatcher,
    /// Sorted codepoints of the cost-1 whole-character pieces.
    unit_pieces: Vec<u32>,
    /// Sorted lengths of the pure-newline pieces; coins for the
    /// trailing-newline ladder, where nothing else can match.
    newline_ladder: Vec<u32>,
    /// Precomputed O(1) coin-DP prefix for `ladder_tail_cost`, plus proven periodic
    /// onset `ladder_period_start` where `f(m) == f(m - max_coin) + 1` for all `m >= onset`.
    ladder_dp: Vec<u32>,
    ladder_period_start: usize,
    ladder_max_coin: usize,
    /// True if any piece in the vocabulary contains `'\n'` immediately followed by
    /// a word-opening marker (`BOW`, `SHIFT`, `CAPS`).
    nl_crosses_word: bool,
    /// `nl_after_cross[b]` is true iff some piece contains `'\n'` immediately before byte `b`.
    nl_after_cross: [bool; 256],
    /// True iff no vocabulary piece contains `EOW` before its final byte, so every
    /// `EOW` enforces an exact tile boundary to its right.
    eow_strict_suffix: bool,
    /// True iff `SHIFT`/`CAPS` only ever occur at byte 0 and `BOW` only at byte 0
    /// or byte 1 after `SHIFT`/`CAPS`, so every word-opening marker enforces an exact
    /// tile boundary to its left.
    bow_strict_prefix: bool,
    /// True iff no piece mixes ASCII digits with non-digits and all 1,110 1..=3-digit
    /// ASCII runs exist (and no longer digit pieces), so any ASCII digit run of length
    /// `L` decouples on both sides and costs `L.div_ceil(3)`.
    digits_exact_3: bool,
    /// True iff no piece mixes `' '` with any other byte and pure `' '` pieces exist
    /// for exactly lengths `1..=16`, so unabsorbed `' '` runs cost `L.div_ceil(16)`.
    spaces_exact_16: bool,
    /// True iff no piece mixes `'\t'` with any other byte and pure `'\t'` pieces exist
    /// for exactly lengths `1..=16`, so `'\t'` runs cost `L.div_ceil(16)`.
    tabs_exact_16: bool,
    /// Open-addressed inline-7B hash set (with L1 `hot_short` cache) of every standalone
    /// ASCII `Class::Wordy` run that tiles to a single token under `self.allcaps_min`.
    single_ascii_words: crate::backends::hf_bpe::PieceSet,
    floor: ByteFloor,
}

impl VocabCore {
    /// Parse one front-coded binary vocabulary blob produced by
    /// `crates/pi-natives/tools/gen-ctok-vocab.ts` (format documented there;
    /// pieces arrive in the compact marker alphabet, sorted by those bytes).
    /// Pieces stream straight into the automaton builder; nothing is buffered
    /// beyond the front-coding scratch.
    pub fn parse(blob: &[u8]) -> Self {
        let mut cur = Cursor { data: blob, pos: 0 };
        assert_eq!(cur.take(4), b"CTOK", "bad ctok vocabulary magic");
        assert_eq!(cur.u8(), 2, "unsupported ctok vocabulary version");
        let fold_quotes = cur.u8() & 1 != 0;
        let message_overhead = u32::from(cur.u8());
        let allcaps_min = match cur.u8() {
            0 => None,
            n => Some(usize::from(n)),
        };
        let byte_token_count = usize::from(cur.u16());
        let piece_count = cur.u32();

        let mut tokens = HashSet::with_capacity(byte_token_count + 512);
        let mut max_len = 1usize;
        for _ in 0..byte_token_count {
            let len = usize::from(cur.u8());
            assert!((1..=4).contains(&len), "byte token out of range: {len}");
            max_len = max_len.max(len);
            tokens.insert(pack_bytes(cur.take(len)));
        }

        let mut builder = Builder::new(piece_count as usize);
        let mut unit_pieces = Vec::new();
        let mut newline_ladder = Vec::new();
        let mut nl_crosses_word = false;
        let mut nl_after_cross = [false; 256];
        let mut eow_strict_suffix = true;
        let mut bow_strict_prefix = true;
        let mut digit_mixed = false;
        let mut digit_max_len = 0usize;
        let mut digit_1_3_bits = [0u64; 18];
        let mut space_mixed = false;
        let mut space_max_len = 0usize;
        let mut space_mask = 0u32;
        let mut tab_mixed = false;
        let mut tab_max_len = 0usize;
        let mut tab_mask = 0u32;
        let mut single_words =
            crate::backends::hf_bpe::PieceSetBuilder::with_capacity(24_576, 128 * 1024)
                .expect("ctok single-word set");
        let mut word_buf = [0u8; 128];
        let mut scratch: Vec<u8> = Vec::with_capacity(64);
        for _ in 0..piece_count {
            let shared = cur.varint();
            let suffix_len = cur.varint();
            assert!(
                shared <= scratch.len(),
                "ctok pieces should be front-coded in order"
            );
            scratch.truncate(shared);
            let suffix = cur.take(suffix_len);
            scratch.extend_from_slice(suffix);
            builder.push_piece(shared, suffix);
            assert!(
                std::str::from_utf8(&scratch).is_ok(),
                "ctok piece should be UTF-8"
            );
            if scratch.len() > 1 && scratch[..scratch.len() - 1].contains(&super::constants::EOW) {
                eow_strict_suffix = false;
            }
            for (idx, &b) in scratch.iter().enumerate() {
                let bad_case_marker =
                    (b == super::constants::SHIFT || b == super::constants::CAPS) && idx > 0;
                let bad_bow = b == super::constants::BOW
                    && idx > 0
                    && !(idx == 1
                        && matches!(scratch[0], super::constants::SHIFT | super::constants::CAPS));
                if bad_case_marker || bad_bow {
                    bow_strict_prefix = false;
                }
            }
            if scratch.iter().any(u8::is_ascii_digit) {
                if scratch.iter().all(u8::is_ascii_digit) {
                    digit_max_len = digit_max_len.max(scratch.len());
                    if (1..=3).contains(&scratch.len()) {
                        let slot = match scratch.len() {
                            1 => usize::from(scratch[0] - b'0'),
                            2 => {
                                10 + usize::from(scratch[0] - b'0') * 10
                                    + usize::from(scratch[1] - b'0')
                            }
                            _ => {
                                110 + usize::from(scratch[0] - b'0') * 100
                                    + usize::from(scratch[1] - b'0') * 10
                                    + usize::from(scratch[2] - b'0')
                            }
                        };
                        digit_1_3_bits[slot >> 6] |= 1u64 << (slot & 63);
                    }
                } else {
                    digit_mixed = true;
                }
            }
            if scratch.contains(&b' ') {
                if scratch.iter().all(|&b| b == b' ') {
                    space_max_len = space_max_len.max(scratch.len());
                    if (1..=16).contains(&scratch.len()) {
                        space_mask |= 1u32 << (scratch.len() - 1);
                    }
                } else {
                    space_mixed = true;
                }
            }
            if scratch.contains(&b'\t') {
                if scratch.iter().all(|&b| b == b'\t') {
                    tab_max_len = tab_max_len.max(scratch.len());
                    if (1..=16).contains(&scratch.len()) {
                        tab_mask |= 1u32 << (scratch.len() - 1);
                    }
                } else {
                    tab_mixed = true;
                }
            }
            // Populate O(1) single-token lookup for standalone ASCII words (`Literal`, `Shift`, `Caps`).
            if scratch.len() >= 3 && scratch[scratch.len() - 1] == super::constants::EOW {
                if scratch[0] == super::constants::BOW {
                    let body = &scratch[1..scratch.len() - 1];
                    if !body.is_empty() && body.iter().all(u8::is_ascii_alphabetic) {
                        let first_upper = body[0].is_ascii_uppercase();
                        let any_upper_after_0 = body[1..].iter().any(u8::is_ascii_uppercase);
                        let any_lower =
                            !first_upper || body[1..].iter().any(u8::is_ascii_lowercase);
                        let is_caps =
                            !any_lower && allcaps_min.is_some_and(|min| body.len() >= min);
                        let is_shift = !is_caps && first_upper && !any_upper_after_0;
                        if !is_caps && !is_shift {
                            // Prefer shorter lowercase words in the L1 hot_short cache.
                            let prio = if !first_upper && !any_upper_after_0 {
                                1_000_000u64.saturating_sub(body.len() as u64)
                            } else {
                                1_000u64.saturating_sub(body.len() as u64)
                            };
                            let _ = single_words.insert_with_priority(body, prio);
                        }
                    }
                } else if scratch.len() >= 4
                    && scratch[1] == super::constants::BOW
                    && matches!(scratch[0], super::constants::SHIFT | super::constants::CAPS)
                {
                    let body = &scratch[2..scratch.len() - 1];
                    if !body.is_empty()
                        && body.len() <= word_buf.len()
                        && body.iter().all(u8::is_ascii_lowercase)
                    {
                        if scratch[0] == super::constants::SHIFT
                            && !(body.len() == 1 && allcaps_min == Some(1))
                        {
                            word_buf[..body.len()].copy_from_slice(body);
                            word_buf[0] = body[0].to_ascii_uppercase();
                            let prio = 10_000u64.saturating_sub(body.len() as u64);
                            let _ =
                                single_words.insert_with_priority(&word_buf[..body.len()], prio);
                        } else if scratch[0] == super::constants::CAPS
                            && allcaps_min.is_some_and(|min| body.len() >= min)
                        {
                            for (dst, &b) in word_buf[..body.len()].iter_mut().zip(body) {
                                *dst = b.to_ascii_uppercase();
                            }
                            let prio = 5_000u64.saturating_sub(body.len() as u64);
                            let _ =
                                single_words.insert_with_priority(&word_buf[..body.len()], prio);
                        }
                    }
                }
            }
            for w in scratch.windows(2) {
                if w[0] == b'\n' {
                    nl_after_cross[w[1] as usize] = true;
                    if matches!(
                        w[1],
                        super::constants::BOW | super::constants::SHIFT | super::constants::CAPS
                    ) {
                        nl_crosses_word = true;
                    }
                }
            }
            if scratch.iter().all(|&b| b == b'\n') {
                newline_ladder.push(scratch.len() as u32);
            }
            // Cost-1 whole-character pieces fold into the byte floor's
            // membership set, so an uncovered character still prices at 1.
            // Marker atoms are pieces too, but they spell no character.
            if scratch.len() == 1 && is_marker_byte(scratch[0]) {
                continue;
            }
            let c = decode_char(&scratch);
            if scratch.len() == c.len_utf8() {
                unit_pieces.push(c as u32);
                max_len = max_len.max(scratch.len());
                tokens.insert(pack_bytes(&scratch));
            }
        }
        assert_eq!(cur.pos, blob.len(), "trailing ctok vocabulary bytes");
        newline_ladder.sort_unstable();
        newline_ladder.dedup();
        unit_pieces.sort_unstable();
        let mut tokens: Vec<u64> = tokens.into_iter().collect();
        tokens.sort_unstable();
        let (ladder_dp, ladder_period_start, ladder_max_coin) =
            precompute_ladder_dp(&newline_ladder);
        let digit_1_3_unique: u32 = digit_1_3_bits.iter().map(|w| w.count_ones()).sum();
        let digits_exact_3 = !digit_mixed && digit_max_len == 3 && digit_1_3_unique == 1_110;
        let spaces_exact_16 = !space_mixed && space_max_len == 16 && space_mask == 0xffff;
        let tabs_exact_16 = !tab_mixed && tab_max_len == 16 && tab_mask == 0xffff;

        Self {
            message_overhead,
            fold_quotes,
            allcaps_min,
            vocab: builder.freeze(),
            unit_pieces,
            newline_ladder,
            ladder_dp,
            ladder_period_start,
            ladder_max_coin,
            nl_crosses_word,
            nl_after_cross,
            eow_strict_suffix,
            bow_strict_prefix,
            digits_exact_3,
            spaces_exact_16,
            tabs_exact_16,
            single_ascii_words: single_words.finish(),
            floor: ByteFloor { tokens, max_len },
        }
    }

    /// True when a standalone ASCII `Class::Wordy` run (`!fused && !contraction_seam`)
    /// is guaranteed to tile to exactly 1 token under `self.allcaps_min`.
    #[inline(always)]
    pub fn is_single_ascii_word(&self, word: &[u8]) -> bool {
        self.single_ascii_words.contains(word)
    }

    pub const fn nl_crosses_word(&self) -> bool {
        self.nl_crosses_word
    }

    #[inline(always)]
    pub const fn nl_after_cross(&self, b: u8) -> bool {
        self.nl_after_cross[b as usize]
    }

    /// True when vocabulary-proven isolation holds for inline and absorbed-space seams.
    #[inline(always)]
    pub const fn inline_seams_safe(&self) -> bool {
        self.eow_strict_suffix
            && self.bow_strict_prefix
            && self.digits_exact_3
            && self.spaces_exact_16
            && !self.nl_crosses_word
    }

    /// True when vocabulary-proven isolation holds for the zero-allocation fast counter
    /// (isolated word/punct tiling + O(1) ASCII digits/spaces/tabs).
    #[inline(always)]
    pub const fn word_fast_path_safe(&self) -> bool {
        self.eow_strict_suffix
            && self.bow_strict_prefix
            && self.digits_exact_3
            && self.spaces_exact_16
            && self.tabs_exact_16
    }

    /// Exact min-cost tiling of a short single-byte marked slice (`<= 67` ASCII/marker bytes)
    /// using stack registers alone.
    #[inline(always)]
    fn tile_ascii_marked(&self, marked: &[u8]) -> u32 {
        debug_assert!(marked.len() <= 67);
        let mut best = [0u32; 68];
        let mut state = 0u32;
        for (idx, &b) in marked.iter().enumerate() {
            state = self.vocab.advance(state, b);
            let end = idx + 1;
            let mut cost = best[end - 1] + 1;
            for len in self.vocab.matches(state) {
                cost = cost.min(best[end - len] + 1);
            }
            best[end] = cost;
        }
        best[marked.len()]
    }

    /// Exact token count of a standalone ASCII `Class::Wordy` run (`!fused && !contraction_seam`),
    /// using a pure single-token trie probe before falling back to stack DP (or `Tiler` for >64B).
    #[inline]
    pub fn tile_ascii_word(&self, word: &str, allcaps_min: Option<usize>) -> u64 {
        use super::constants::{BOW, CAPS, EOW, SHIFT};
        let bytes = word.as_bytes();
        let n = bytes.len();
        debug_assert!(n > 0);
        let first_upper = bytes[0].is_ascii_uppercase();
        let mut any_upper_after_0 = false;
        let mut any_lower = !first_upper;
        for &b in &bytes[1..] {
            if b.is_ascii_uppercase() {
                any_upper_after_0 = true;
            } else {
                any_lower = true;
            }
        }
        // Single-token exact trie probe: if `[prefix] + body + EOW` exists as one piece,
        // minimum tiling cost is guaranteed to be 1 without running any DP.
        let is_caps = !any_lower && allcaps_min.is_some_and(|min| n >= min);
        let is_shift = !is_caps && first_upper && !any_upper_after_0;
        if !is_caps && !is_shift {
            if self.vocab.bow_state != 0 {
                let mut st = self.vocab.bow_goto[usize::from(bytes[0])];
                if st != 0 {
                    let mut ok = true;
                    for &b in &bytes[1..] {
                        if let Some(next) = self.vocab.goto(st, b) {
                            st = next;
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok
                        && let Some(end_st) = self.vocab.goto(st, EOW)
                        && usize::from(self.vocab.states[end_st as usize].out_len) == n + 2
                    {
                        return 1;
                    }
                }
            }
            if n <= 64 {
                let mut buf = [0u8; 67];
                buf[0] = BOW;
                buf[1..1 + n].copy_from_slice(bytes);
                buf[1 + n] = EOW;
                return u64::from(self.tile_ascii_marked(&buf[..n + 2]));
            }
            let mut tiler = self.tiler();
            tiler.push(&[BOW]);
            tiler.push(bytes);
            tiler.push(&[EOW]);
            return tiler.finish();
        }
        let start_state = if is_caps {
            self.vocab.caps_bow_state
        } else {
            self.vocab.shift_bow_state
        };
        if start_state != 0 {
            let mut st = start_state;
            let mut ok = true;
            for &b in bytes {
                if let Some(next) = self.vocab.goto(st, b | 0x20) {
                    st = next;
                } else {
                    ok = false;
                    break;
                }
            }
            if ok
                && let Some(end_st) = self.vocab.goto(st, EOW)
                && usize::from(self.vocab.states[end_st as usize].out_len) == n + 3
            {
                return 1;
            }
        }
        let marker = if is_caps { CAPS } else { SHIFT };
        if n <= 64 {
            let mut buf = [0u8; 67];
            buf[0] = marker;
            buf[1] = BOW;
            for (dst, &b) in buf[2..2 + n].iter_mut().zip(bytes) {
                *dst = b | 0x20;
            }
            buf[2 + n] = EOW;
            return u64::from(self.tile_ascii_marked(&buf[..n + 3]));
        }
        let mut tiler = self.tiler();
        tiler.push(&[marker, BOW]);
        let mut chunk = [0u8; 256];
        for part in bytes.chunks(chunk.len()) {
            for (dst, &b) in chunk[..part.len()].iter_mut().zip(part) {
                *dst = b | 0x20;
            }
            tiler.push(&chunk[..part.len()]);
        }
        tiler.push(&[EOW]);
        tiler.finish()
    }

    /// Exact token count of a short (`<= 64`-byte) already-marked ASCII/marker slice
    /// without constructing a 2 KiB `Tiler` ring buffer.
    #[inline]
    pub fn tile_ascii_small(&self, marked: &[u8]) -> u64 {
        let n = marked.len();
        if n <= 1 {
            return n as u64;
        }
        if n == 2 {
            let st = self.vocab.root_goto[usize::from(marked[0])];
            if st != 0
                && let Some(end_st) = self.vocab.goto(st, marked[1])
                && self.vocab.states[end_st as usize].out_len == 2
            {
                return 1;
            }
            return 2;
        }
        // Single-token exact trie probe.
        let mut st = self.vocab.root_goto[usize::from(marked[0])];
        if st != 0 {
            let mut ok = true;
            for &b in &marked[1..] {
                if let Some(next) = self.vocab.goto(st, b) {
                    st = next;
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && usize::from(self.vocab.states[st as usize].out_len) == n {
                return 1;
            }
        }
        u64::from(self.tile_ascii_marked(marked))
    }

    /// Exact token count of an isolated ASCII punctuation run (known not to merge across either edge).
    #[inline]
    pub fn tile_ascii_punct(&self, body: &[u8], takes_bow: bool, takes_eow: bool) -> u64 {
        use super::constants::{BOW, EOW};
        let n = body.len();
        debug_assert!(n > 0);
        let total_len = n + usize::from(takes_bow) + usize::from(takes_eow);
        // Single-token exact trie probe.
        let mut st = if takes_bow {
            if self.vocab.bow_state == 0 {
                0
            } else {
                self.vocab.bow_goto[usize::from(body[0])]
            }
        } else {
            self.vocab.root_goto[usize::from(body[0])]
        };
        if st != 0 {
            let mut ok = true;
            for &b in &body[1..] {
                if let Some(next) = self.vocab.goto(st, b) {
                    st = next;
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && takes_eow {
                if let Some(end_st) = self.vocab.goto(st, EOW) {
                    st = end_st;
                } else {
                    ok = false;
                }
            }
            if ok && usize::from(self.vocab.states[st as usize].out_len) == total_len {
                return 1;
            }
        }
        if n <= 64 {
            let mut buf = [0u8; 67];
            let mut p = 0usize;
            if takes_bow {
                buf[p] = BOW;
                p += 1;
            }
            buf[p..p + n].copy_from_slice(body);
            p += n;
            if takes_eow {
                buf[p] = EOW;
                p += 1;
            }
            return u64::from(self.tile_ascii_marked(&buf[..p]));
        }
        let mut tiler = self.tiler();
        if takes_bow {
            tiler.push(&[BOW]);
        }
        tiler.push(body);
        if takes_eow {
            tiler.push(&[EOW]);
        }
        tiler.finish()
    }

    /// One character standing where the vocabulary covers nothing: markers and
    /// whole-character pieces cost one token, everything else falls to the byte
    /// floor.
    fn uncovered_cost(&self, bytes: &[u8]) -> u32 {
        if bytes.len() == 1 && is_marker_byte(bytes[0]) {
            return 1; // a marker no piece absorbs tiles as itself
        }
        let c = decode_char(bytes);
        if self.unit_pieces.binary_search(&(c as u32)).is_ok() {
            1
        } else {
            self.floor.cost_char(c)
        }
    }

    /// A tiler for one marked stream: minimum token count over the vocabulary,
    /// with markers costing one and uncovered characters falling to the byte
    /// floor.
    pub fn tiler(&self) -> Tiler<'_> {
        let mask = (self.vocab.max_len.max(4) + 1).next_power_of_two() - 1;
        let best = if mask < STACK_RING_CAP {
            RingBuf::Inline([0; STACK_RING_CAP])
        } else {
            RingBuf::Heap(vec![0; mask + 1])
        };
        Tiler {
            core: self,
            best,
            mask,
            state: 0,
            end: 0,
            ch: [0; 4],
            ch_len: 0,
            ch_need: 0,
        }
    }

    /// What a content-final run of `n_tail` frame-absorbed newlines costs
    /// beyond the frame's own trailing token (ladder families only). The
    /// v3/v4.7 frames append ⏎⏎ after the content and one token can span
    /// into them, so the run the tokenizer sees is `n_tail + 2`; the
    /// sonnet/fable-5 frame appends nothing (`appended = 0`). In both cases
    /// the frame already pays for one token of the run.
    pub fn ladder_tail_cost(&self, n_tail: usize, appended: usize) -> u64 {
        if n_tail == 0 {
            return 0;
        }
        let m = n_tail + appended;
        if m < self.ladder_dp.len() {
            return u64::from(self.ladder_dp[m]) - 1;
        }
        if self.ladder_period_start > 0 {
            let max_c = self.ladder_max_coin;
            let k = self.ladder_period_start;
            let steps = (m - k) / max_c;
            let rem = k + (m - k) % max_c;
            return (u64::from(self.ladder_dp[rem]) + steps as u64) - 1;
        }
        // Fallback DP if a synthetic blob had a huge max coin without a small periodic prefix.
        let mask =
            (self.newline_ladder.last().map_or(1, |&l| l as usize) + 1).next_power_of_two() - 1;
        let mut best = vec![0u64; mask + 1];
        for end in 1..=m {
            let mut cost = best[(end - 1) & mask] + 1;
            for &len in &self.newline_ladder {
                let len = len as usize;
                if len > end {
                    break;
                }
                cost = cost.min(best[(end - len) & mask] + 1);
            }
            best[end & mask] = cost;
        }
        best[m & mask] - 1
    }

    /// The frame scalars this vocabulary file measures (v3/v4.7 defaults:
    /// the frame ends in ⟨bow⟩ and pays the trailing-newline ladder).
    pub const fn frame_params(&self) -> FrameParams {
        FrameParams {
            message_overhead: self.message_overhead,
            fold_quotes: self.fold_quotes,
            allcaps_min: self.allcaps_min,
            frame_bow: true,
            ladder: true,
        }
    }
}

/// Precompute exact coin-change DP values for the trailing-newline ladder until
/// `f(k) == f(k - max_coin) + 1` holds across `max_coin` consecutive lengths (which by strong
/// induction guarantees strict periodicity for all larger lengths in O(1) time).
fn precompute_ladder_dp(coins: &[u32]) -> (Vec<u32>, usize, usize) {
    let max_coin = coins.last().copied().unwrap_or(1).max(1) as usize;
    if max_coin == 1 {
        return (vec![0, 1], 1, 1);
    }
    let cap = max_coin
        .saturating_mul(max_coin)
        .saturating_add(max_coin)
        .min(65_536);
    let mut dp = Vec::with_capacity(cap.min(1024) + 1);
    dp.push(0u32);
    let mut streak = 0usize;
    for end in 1..=cap {
        let mut cost = dp[end - 1] + 1;
        for &len in coins {
            let len = len as usize;
            if len > end {
                break;
            }
            cost = cost.min(dp[end - len] + 1);
        }
        dp.push(cost);
        if end >= max_coin && dp[end] == dp[end - max_coin] + 1 {
            streak += 1;
            if streak >= max_coin {
                let period_start = end + 1 - max_coin;
                return (dp, period_start, max_coin);
            }
        } else {
            streak = 0;
        }
    }
    (dp, 0, max_coin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ladder_dp_precomputation_matches_coin_dp_exactly() {
        // Non-contiguous coin sets like Claude v4.7 (jumps 16 -> 24) and tricky Frobenius sets.
        for coins in [
            vec![1u32, 2, 3, 4, 8, 16, 24],
            vec![1u32, 3, 4, 7, 11],
            vec![1u32, 2, 5, 13, 19],
            vec![1u32],
        ] {
            let (dp, period_start, max_coin) = precompute_ladder_dp(&coins);
            assert!(period_start > 0, "expected periodic onset for {coins:?}");
            let mut ref_dp = vec![0u64; 2001];
            for end in 1..=2000 {
                let mut best = ref_dp[end - 1] + 1;
                for &c in &coins {
                    let c = c as usize;
                    if c <= end {
                        best = best.min(ref_dp[end - c] + 1);
                    }
                }
                ref_dp[end] = best;
            }
            for m in 1..=2000 {
                let fast = if m < dp.len() {
                    u64::from(dp[m])
                } else {
                    let steps = (m - period_start) / max_coin;
                    let rem = period_start + (m - period_start) % max_coin;
                    u64::from(dp[rem]) + steps as u64
                };
                assert_eq!(fast, ref_dp[m], "mismatch at m={m} for coins={coins:?}");
            }
        }
    }
}
