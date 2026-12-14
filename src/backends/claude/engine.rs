use std::borrow::Cow;

use super::constants::{BOW, EOW, SHIFT};
use super::model::{FamilyConfig, FrameTail, State, Vocabulary, char_cost, scalar_only};
use super::normalize::normalize_with_ascii;
use super::stream::raw_head_space;
#[cfg(test)]
use super::stream::stream_normalized;
use super::stream::{Output, emit_normalized, mark_word};

fn trim_frame_tail(text: &str, tail: FrameTail) -> &str {
    match tail {
        FrameTail::Keep => text,
        FrameTail::StripTwoNewlines => text.strip_suffix("\n\n").unwrap_or(text),
        FrameTail::StripWhitespace => &text[..super::trailing_whitespace_start(text.as_bytes())],
    }
}

pub(crate) fn count(text: &str, config: FamilyConfig, vocabulary: &Vocabulary) -> u64 {
    #[cfg(feature = "parallel")]
    if let Some(_permit) = crate::backends::split_permit(text.len()) {
        let stripped = trim_frame_tail(text, config.frame_tail);
        let splits = find_safe_claude_splits(stripped, crate::backends::PARALLEL_MIN_CHUNK_BYTES);
        if splits.len() >= 3 {
            use rayon::prelude::*;
            let last_idx = splits.len() - 2;
            let head_space = raw_head_space(text);
            let first_config = FamilyConfig {
                frame_tail: FrameTail::Keep,
                ..config
            };
            return (0..=last_idx)
                .into_par_iter()
                .map(|i| {
                    let chunk = &stripped[splits[i]..splits[i + 1]];
                    if i > 0 && i < last_idx {
                        return count_interior(chunk, config, vocabulary);
                    }
                    let (norm, known_ascii) = normalize_with_ascii(chunk);
                    let trailing_nl = norm.bytes().rev().take_while(|&b| b == b'\n').count();
                    let (cfg, hs) = if i == 0 {
                        (first_config, head_space)
                    } else {
                        (
                            FamilyConfig {
                                frame_bow: false,
                                frame_tail: FrameTail::Keep,
                                ..config
                            },
                            false,
                        )
                    };
                    let dfa_tokens = emit_and_count(&norm, cfg, hs, known_ascii, vocabulary);
                    let tail_cost = if i == last_idx {
                        frame_tail_cost(trailing_nl)
                    } else if trailing_nl > 0 {
                        whitespace_cost(b'\n', trailing_nl)
                    } else {
                        0
                    };
                    dfa_tokens + tail_cost as u64
                })
                .sum();
        }
    }
    let prepared = prepare(text, config);
    let trailing_newlines = prepared.trailing_newlines;
    let dfa_tokens = emit_and_count(
        &prepared.normalized,
        config,
        raw_head_space(text),
        prepared.known_ascii,
        vocabulary,
    );
    dfa_tokens + frame_tail_cost(trailing_newlines) as u64
}

/// Return true when a `<(/?)/?antml:(?:/?antml:)*([^<>])` namespace match could straddle `pos`.
#[inline]
pub(crate) fn may_cross_antml(bytes: &[u8], pos: usize) -> bool {
    let mut p = pos;
    while p > 0 {
        let b = bytes[p - 1];
        if b == b'<' {
            return true;
        }
        if !matches!(b, b'/' | b':' | b'a'..=b'z' | b'A'..=b'Z') {
            return false;
        }
        p -= 1;
    }
    false
}

/// Return true when `pos` sits at a proven zero-crossing boundary where Claude's namespace
/// stripping, NFC/control normalization, `Class::Space` run accounting, BOW/EOW markers, and
/// DFA state decouple cleanly without dropping any byte:
/// - `<printable-ascii>\n[ ]*<printable-ascii>` (newline seam)
/// - `<ascii-alpha> | <ascii-punct except '\'' and '<'>` followed by ASCII
/// - `<ascii-digit-run> | <ascii-alpha or ascii-punct except '\'' and '<'>` followed by ASCII
/// - `<space><space> | <ascii-alpha>` followed by ASCII
#[inline]
pub(crate) fn is_safe_claude_seam(bytes: &[u8], pos: usize) -> bool {
    if pos < 2 || pos >= bytes.len() {
        return false;
    }
    let prev = bytes[pos - 1];
    if prev == b'\n' {
        let before = bytes[pos - 2];
        if !(0x21..=0x7e).contains(&before) || may_cross_antml(bytes, pos) {
            return false;
        }
        let mut p = pos;
        let max_scan = (pos + 64).min(bytes.len());
        while p < max_scan && bytes[p] == b' ' {
            p += 1;
        }
        return p < bytes.len() && (0x21..=0x7e).contains(&bytes[p]);
    }
    if pos + 1 >= bytes.len() || bytes[pos + 1] >= 0x80 {
        return false;
    }
    let cur = bytes[pos];
    if prev.is_ascii_alphabetic() {
        return cur.is_ascii_punctuation()
            && cur != b'\''
            && cur != b'<'
            && !may_cross_antml(bytes, pos);
    }
    if prev.is_ascii_digit() {
        if !(cur.is_ascii_alphabetic()
            || (cur.is_ascii_punctuation() && cur != b'\'' && cur != b'<'))
        {
            return false;
        }
        // Confirm the digit run ending at `pos - 1` is pure ASCII (not prefixed by a non-ASCII digit).
        let mut p = pos - 1;
        while p > 0 && bytes[p - 1].is_ascii_digit() {
            p -= 1;
        }
        return (p == 0 || bytes[p - 1] < 0x80) && !may_cross_antml(bytes, pos);
    }
    prev == b' ' && bytes[pos - 2] == b' ' && cur.is_ascii_alphabetic()
}

/// Return true when `pos` sits at an `<ascii-alpha> | ' ' | <ascii-alpha>` boundary (followed by
/// ASCII at `pos + 2` and clear of `<antml:`). The word ending at `pos` closes with `EOW` and
/// resets the DFA to `State::ROOT`, while the word starting at `pos + 1` opens with `BOW` and
/// absorbs the single space at `pos`, so `count(A + " " + B) == count_first(A) + count_last(B)`.
#[inline]
pub(crate) fn is_claude_absorbed_space_seam(bytes: &[u8], pos: usize) -> bool {
    pos >= 2
        && pos + 2 < bytes.len()
        && bytes[pos] == b' '
        && bytes[pos - 1].is_ascii_alphabetic()
        && bytes[pos + 1].is_ascii_alphabetic()
        && bytes[pos + 2] < 0x80
        && !may_cross_antml(bytes, pos)
}

/// Count an interior chunk (between two safe seams, or inside a larger document) without
/// applying prompt-start `frame_bow` or EOF `frame_tail` stripping.
pub(crate) fn count_interior(text: &str, config: FamilyConfig, vocabulary: &Vocabulary) -> u64 {
    if text.is_empty() {
        return 0;
    }
    let inner_config = FamilyConfig {
        frame_bow: false,
        frame_tail: FrameTail::Keep,
        ..config
    };
    let (norm, known_ascii) = normalize_with_ascii(text);
    let trailing_nl = norm.bytes().rev().take_while(|&b| b == b'\n').count();
    let dfa_tokens = emit_and_count(&norm, inner_config, false, known_ascii, vocabulary);
    let tail_cost = if trailing_nl > 0 {
        whitespace_cost(b'\n', trailing_nl)
    } else {
        0
    };
    dfa_tokens + tail_cost as u64
}

/// Count an interior chunk reusing a caller-owned `ClaudeCache` across multiple sampled windows
/// sharing the same document lifetime `'a`.
pub(crate) fn count_interior_with_cache<'a>(
    text: &'a str,
    config: FamilyConfig,
    vocabulary: &Vocabulary,
    cache: &mut ClaudeCache<'a>,
) -> u64 {
    if text.is_empty() {
        return 0;
    }
    let inner_config = FamilyConfig {
        frame_bow: false,
        frame_tail: FrameTail::Keep,
        ..config
    };
    let (norm, known_ascii) = normalize_with_ascii(text);
    let trailing_nl = norm.bytes().rev().take_while(|&b| b == b'\n').count();
    let dfa_tokens = match norm {
        std::borrow::Cow::Borrowed(s) => {
            let mut counter = Counter::new(vocabulary, RefCache(&mut cache.entries));
            emit_normalized(s, inner_config, false, known_ascii, &mut counter);
            counter.finish()
        }
        std::borrow::Cow::Owned(s) => {
            emit_and_count(&s, inner_config, false, known_ascii, vocabulary)
        }
    };
    let tail_cost = if trailing_nl > 0 {
        whitespace_cost(b'\n', trailing_nl)
    } else {
        0
    };
    dfa_tokens + tail_cost as u64
}

/// Count one segment of a seam-split stream or parallel partition with exact head/tail framing.
pub(crate) fn count_stream_chunk(
    text: &str,
    config: FamilyConfig,
    vocabulary: &Vocabulary,
    is_first: bool,
    is_last: bool,
) -> u64 {
    if text.is_empty() {
        return 0;
    }
    if is_first && is_last {
        return count(text, config, vocabulary);
    }
    if !is_first && !is_last {
        return count_interior(text, config, vocabulary);
    }
    let stripped = if is_last {
        trim_frame_tail(text, config.frame_tail)
    } else {
        text
    };
    let (norm, known_ascii) = normalize_with_ascii(stripped);
    let trailing_nl = norm.bytes().rev().take_while(|&b| b == b'\n').count();
    let (cfg, hs) = if is_first {
        (
            FamilyConfig {
                frame_tail: FrameTail::Keep,
                ..config
            },
            raw_head_space(text),
        )
    } else {
        (
            FamilyConfig {
                frame_bow: false,
                frame_tail: FrameTail::Keep,
                ..config
            },
            false,
        )
    };
    let dfa_tokens = emit_and_count(&norm, cfg, hs, known_ascii, vocabulary);
    let tail_cost = if is_last {
        frame_tail_cost(trailing_nl)
    } else if trailing_nl > 0 {
        whitespace_cost(b'\n', trailing_nl)
    } else {
        0
    };
    dfa_tokens + tail_cost as u64
}

/// Find zero-crossing `<printable-ascii>\n[ ]*<printable-ascii>` seams where Claude's DFA,
/// normalization, and BOW/EOW state reset completely (covering prose, code, and indented JSON).
#[cfg(feature = "parallel")]
fn find_safe_claude_splits(text: &str, min_chunk_bytes: usize) -> Vec<usize> {
    crate::backends::find_parallel_splits(text, min_chunk_bytes, |bytes, start, limit| {
        let lim = limit.min(bytes.len());
        let mut scan = start.max(2) - 1;
        while scan + 1 < lim {
            let Some(rel) = memchr::memchr(b'\n', &bytes[scan..lim - 1]) else {
                break;
            };
            let pos = scan + rel + 1;
            if is_safe_claude_seam(bytes, pos) {
                return Some(pos);
            }
            scan = pos;
        }
        // Fallback for newline-free documents (minified JSON, single-line prose/code).
        (start.max(2)..lim).find(|&pos| is_safe_claude_seam(bytes, pos))
    })
}

// Direct-mapped 1,024-slot root-transition cache (24 KiB on stack, zeroed only for inputs >= 16 KiB).
// Handles Wordy (`tag = 0`, len >= 3), Hard (`tag = 1`, len >= 2), and multi-byte Punct
// (`tag = 4 | (left_bow << 1) | right_eow`, len >= 2, covering JSON `":` / `",` and code `::` / `->`).
const CACHE_SLOTS: usize = 1024;
const CACHE_THRESHOLD_BYTES: usize = 16_384;

#[derive(Clone, Copy)]
struct CacheEntry<'a> {
    key: &'a [u8],
    state: State,
    /// Packed `(delta << 3) | (tag & 7)`; `key.is_empty()` denotes an empty slot.
    delta_tag: i32,
}

impl Default for CacheEntry<'_> {
    #[inline(always)]
    fn default() -> Self {
        Self {
            key: &[],
            state: State::ROOT,
            delta_tag: 0,
        }
    }
}

const _: () = assert!(std::mem::size_of::<CacheEntry<'_>>() <= 24);

#[inline(always)]
fn cache_slot_index(bytes: &[u8], tag: u8) -> usize {
    let len = bytes.len();
    let prefix = u16::from_le_bytes([bytes[0], bytes[1]]) as u32;
    let suffix = u16::from_le_bytes([bytes[len - 2], bytes[len - 1]]) as u32;
    let hash = ((prefix << 16) | suffix)
        .wrapping_add(((len as u32) << 3) | u32::from(tag))
        .wrapping_mul(0x9e37_79b9);
    (hash >> (32 - CACHE_SLOTS.ilog2())) as usize
}

/// Reusable 24 KiB direct-mapped root-transition cache for hoisting across sampled windows
/// sharing one document slice lifetime `'a`.
pub(crate) struct ClaudeCache<'a> {
    entries: [CacheEntry<'a>; CACHE_SLOTS],
}

impl ClaudeCache<'_> {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            entries: [CacheEntry::default(); CACHE_SLOTS],
        }
    }
}

trait CacheStore<'a> {
    const ENABLED: bool;
    fn lookup_or_insert(
        &mut self,
        bytes: &'a [u8],
        tag: u8,
        compute: impl FnOnce() -> (State, i64),
    ) -> (State, i64);
}

struct NoCache;

impl<'a> CacheStore<'a> for NoCache {
    const ENABLED: bool = false;

    #[inline(always)]
    fn lookup_or_insert(
        &mut self,
        _bytes: &'a [u8],
        _tag: u8,
        compute: impl FnOnce() -> (State, i64),
    ) -> (State, i64) {
        compute()
    }
}

struct RefCache<'a, 'c>(&'c mut [CacheEntry<'a>; CACHE_SLOTS]);

impl<'a> CacheStore<'a> for RefCache<'a, '_> {
    const ENABLED: bool = true;

    #[inline(always)]
    fn lookup_or_insert(
        &mut self,
        bytes: &'a [u8],
        tag: u8,
        compute: impl FnOnce() -> (State, i64),
    ) -> (State, i64) {
        if bytes.len() < 2 || bytes.len() > 64 {
            return compute();
        }
        let idx = cache_slot_index(bytes, tag);
        let entry = self.0[idx];
        if (entry.delta_tag & 7) as u8 == tag && entry.key == bytes {
            return (entry.state, i64::from(entry.delta_tag >> 3));
        }
        let (st, delta) = compute();
        if let Ok(d32) = i32::try_from(delta)
            && d32.abs() < (1 << 27)
        {
            self.0[idx] = CacheEntry {
                key: bytes,
                state: st,
                delta_tag: (d32 << 3) | i32::from(tag),
            };
        }
        (st, delta)
    }
}

#[inline(never)]
fn emit_and_count_cached(
    norm: &str,
    config: FamilyConfig,
    raw_head_space: bool,
    known_ascii: bool,
    vocabulary: &Vocabulary,
) -> u64 {
    let mut entries = [CacheEntry::default(); CACHE_SLOTS];
    let mut counter = Counter::new(vocabulary, RefCache(&mut entries));
    emit_normalized(norm, config, raw_head_space, known_ascii, &mut counter);
    counter.finish()
}

#[inline]
fn emit_and_count(
    norm: &str,
    config: FamilyConfig,
    raw_head_space: bool,
    known_ascii: bool,
    vocabulary: &Vocabulary,
) -> u64 {
    if norm.len() >= CACHE_THRESHOLD_BYTES {
        emit_and_count_cached(norm, config, raw_head_space, known_ascii, vocabulary)
    } else {
        let mut counter = Counter::new(vocabulary, NoCache);
        emit_normalized(norm, config, raw_head_space, known_ascii, &mut counter);
        counter.finish()
    }
}

struct Counter<'v, C> {
    dfa: DfaCounter<'v>,
    /// Deferred single space after EOW: absorbed at zero cost if the next emission opens with
    /// BOW, or flushed through `root_space` / `dfa` before any non-BOW emission or EOF.
    pending_space: bool,
    pending_shifts: u32,
    cache: C,
    after_eow: bool,
}

impl<'v, C> Counter<'v, C> {
    #[inline]
    fn new(vocabulary: &'v Vocabulary, cache: C) -> Self {
        Self {
            dfa: DfaCounter::new(vocabulary),
            pending_space: false,
            pending_shifts: 0,
            cache,
            after_eow: false,
        }
    }

    #[inline(always)]
    fn finish(mut self) -> u64 {
        self.flush_pending_space();
        self.dfa.token_count()
    }

    #[inline(always)]
    fn flush_pending_space(&mut self) {
        if self.pending_space {
            self.pending_space = false;
            if self.dfa.state == State::ROOT {
                let (st, d) = self.dfa.vocabulary.root_space();
                self.dfa.state = st;
                self.dfa.total += i64::from(d);
            } else {
                self.dfa.byte(b' ');
            }
            let shifts = self.pending_shifts;
            if shifts > 0 {
                self.pending_shifts = 0;
                for _ in 0..shifts {
                    self.dfa.byte(SHIFT as u8);
                }
            }
        }
    }

    #[inline(always)]
    fn absorb_space(&mut self) {
        if self.pending_space {
            self.pending_space = false;
            let shifts = self.pending_shifts;
            if shifts > 0 {
                self.pending_shifts = 0;
                for _ in 0..shifts {
                    self.dfa.byte(SHIFT as u8);
                }
            }
        }
    }

    fn independent_scalars<'b>(&mut self, body: &'b str) -> &'b str {
        // A scalar absent from all multi-scalar pieces cannot merge with either neighbor.
        // Consume that independent prefix once, then let the DFA handle the rest.
        let mut cost = 0u64;
        let mut remaining = "";
        for (offset, ch) in body.char_indices() {
            if !scalar_only(ch) {
                remaining = &body[offset..];
                break;
            }
            cost += char_cost(ch) as u64;
        }
        if cost > 0 {
            self.dfa.total += cost as i64;
            self.dfa.state = State::ROOT;
            self.after_eow = false;
        }
        remaining
    }
}

impl<'a, C: CacheStore<'a>> Output<'a> for Counter<'_, C> {
    #[inline]
    fn push(&mut self, ch: char) {
        if ch == SHIFT && self.pending_space {
            self.pending_shifts += 1;
            self.after_eow = false;
            return;
        }
        if ch == ' ' && self.after_eow {
            self.pending_space = true;
            self.pending_shifts = 0;
            self.after_eow = false;
            return;
        }
        self.flush_pending_space();
        self.after_eow = ch == EOW;
        self.dfa.push(ch);
    }
    #[inline]
    fn push_str(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        if text == " " && self.after_eow {
            self.pending_space = true;
            self.pending_shifts = 0;
            self.after_eow = false;
            return;
        }
        self.flush_pending_space();
        self.after_eow = text.ends_with(EOW);
        self.dfa.push_str(text);
    }
    #[inline]
    fn bow(&mut self) {
        self.absorb_space();
        self.dfa.byte(BOW as u8);
        self.after_eow = false;
    }
    #[inline]
    fn punct(&mut self, body: &'a str, left_bow: bool, right_eow: bool) {
        if left_bow {
            self.absorb_space();
        } else {
            self.flush_pending_space();
        }
        if self.dfa.state == State::ROOT {
            let bytes = body.as_bytes();
            if bytes.len() == 1 && bytes[0] < 128 {
                let (st, d) = self
                    .dfa
                    .vocabulary
                    .root_ascii_punct(bytes[0], left_bow, right_eow);
                self.dfa.state = st;
                self.dfa.total += i64::from(d);
                self.after_eow = right_eow;
                return;
            }
            if C::ENABLED && bytes.len() >= 2 && bytes.len() <= 64 {
                let tag = 4 | (u8::from(left_bow) << 1) | u8::from(right_eow);
                let vocab = self.dfa.vocabulary;
                let (st, delta) = self.cache.lookup_or_insert(bytes, tag, || {
                    let mut d = DfaCounter::new(vocab);
                    if left_bow {
                        d.byte(BOW as u8);
                    }
                    d.push_str(body);
                    if right_eow {
                        d.byte(EOW as u8);
                    }
                    (d.state, d.total)
                });
                self.dfa.state = st;
                self.dfa.total += delta;
                self.after_eow = right_eow;
                return;
            }
        }
        if left_bow {
            self.dfa.byte(BOW as u8);
        }
        self.dfa.push_str(body);
        if right_eow {
            self.dfa.byte(EOW as u8);
            self.after_eow = true;
        } else {
            self.after_eow = false;
        }
    }
    #[inline]
    fn digits(&mut self, body: &str) {
        self.flush_pending_space();
        // ASCII digits never share a vocabulary piece with another class, and
        // every one-, two- and three-digit sequence is present.
        self.dfa.total += body.len().div_ceil(3) as i64;
        self.dfa.state = State::ROOT;
        self.after_eow = false;
    }
    #[inline]
    fn hard(&mut self, body: &'a str) {
        self.flush_pending_space();
        if C::ENABLED && self.dfa.state == State::ROOT && body.len() >= 2 && body.len() <= 64 {
            let vocab = self.dfa.vocabulary;
            let (st, delta) = self
                .cache
                .lookup_or_insert(body.as_bytes(), 1, || hard_root_cost(body, vocab));
            self.dfa.state = st;
            self.dfa.total += delta;
            self.after_eow = false;
            return;
        }
        // An extra scalar scan costs more than a few DFA transitions on short runs.
        let remaining = if body.len() >= 16 {
            self.independent_scalars(body)
        } else {
            body
        };
        if !remaining.is_empty() {
            self.after_eow = remaining.ends_with(EOW);
            self.dfa.push_str(remaining);
        }
    }
    #[inline]
    fn space(&mut self, body: &str) {
        if body == " " && self.after_eow {
            self.pending_space = true;
            self.pending_shifts = 0;
            self.after_eow = false;
            return;
        }
        self.flush_pending_space();
        if !body.is_ascii() {
            self.after_eow = body.ends_with(EOW);
            self.dfa.push_str(body);
            return;
        }
        let bytes = body.as_bytes();
        let mut offset = 0;
        while offset < bytes.len() {
            let start = offset;
            let byte = bytes[offset];
            while offset < bytes.len() && bytes[offset] == byte {
                offset += 1;
            }
            self.dfa.total += whitespace_cost(byte, offset - start) as i64;
        }
        self.dfa.state = State::ROOT;
        self.after_eow = false;
    }
    #[inline]
    fn word(&mut self, body: &'a str, fused: bool, bow: bool) {
        if !bow {
            mark_word(self, body, fused, bow);
            return;
        }
        debug_assert!(!fused);
        self.absorb_space();
        let vocab = self.dfa.vocabulary;
        if let Some(cost) = vocab.short_word_cost(body) {
            self.dfa.total += cost as i64;
            self.dfa.state = State::ROOT;
            self.after_eow = true;
            return;
        }
        let (_, cost) = self.cache.lookup_or_insert(body.as_bytes(), 0, || {
            (State::ROOT, word_cost(body, vocab) as i64)
        });
        // No vocabulary piece crosses a BOW except its own leading SHIFT, and
        // EOW only occurs at piece ends. Thus this whole marked word is an
        // independent segmentation, even beside punctuation or another word.
        self.dfa.total += cost;
        self.dfa.state = State::ROOT;
        self.after_eow = true;
    }
}

fn hard_root_cost(body: &str, vocabulary: &Vocabulary) -> (State, i64) {
    let mut cost = 0i64;
    let mut remaining = "";
    for (offset, ch) in body.char_indices() {
        if !scalar_only(ch) {
            remaining = &body[offset..];
            break;
        }
        cost += char_cost(ch) as i64;
    }
    if remaining.is_empty() {
        return (State::ROOT, cost);
    }
    let mut d = DfaCounter::new(vocabulary);
    d.push_str(remaining);
    (d.state, cost + d.total)
}

/// A counting cursor also serves as the sink for an independently marked word.
/// Sharing marker emission keeps cached words and streamed contractions identical.
struct DfaCounter<'v> {
    vocabulary: &'v Vocabulary,
    state: State,
    total: i64,
}

impl<'v> DfaCounter<'v> {
    fn new(vocabulary: &'v Vocabulary) -> Self {
        Self {
            vocabulary,
            state: State::ROOT,
            total: 0,
        }
    }

    #[inline]
    fn byte(&mut self, byte: u8) {
        let (state, delta) = self.vocabulary.step(self.state, byte);
        self.state = state;
        self.total += i64::from(delta);
    }

    fn token_count(&self) -> u64 {
        u64::try_from(self.total).expect("DFA token count cannot be negative")
    }
}

impl Output<'_> for DfaCounter<'_> {
    #[inline]
    fn push(&mut self, ch: char) {
        self.push_str(ch.encode_utf8(&mut [0; 4]));
    }
    #[inline]
    fn push_str(&mut self, text: &str) {
        for byte in text.bytes() {
            self.byte(byte);
        }
    }
    #[inline]
    fn bow(&mut self) {
        self.byte(BOW as u8);
    }
}

#[inline]
fn word_cost(body: &str, vocabulary: &Vocabulary) -> u64 {
    let bytes = body.as_bytes();
    if bytes.is_ascii() && !bytes.is_empty() {
        let shifted = super::normalize::ascii_case_marked(body, false);
        let (mut st, delta) = if shifted {
            vocabulary.root_shift_bow_ascii(bytes[0])
        } else {
            vocabulary.root_bow_ascii(bytes[0])
        };
        let mut total = i64::from(delta);
        for &b in &bytes[1..] {
            let (ns, d) = vocabulary.step(st, b);
            st = ns;
            total += i64::from(d);
        }
        let (_, d) = vocabulary.step(st, super::constants::EOW as u8);
        total += i64::from(d);
        return u64::try_from(total).expect("DFA token count cannot be negative");
    }
    let mut counter = DfaCounter::new(vocabulary);
    mark_word(&mut counter, body, false, true);
    counter.token_count()
}

struct PreparedText<'a> {
    normalized: Cow<'a, str>,
    trailing_newlines: usize,
    known_ascii: bool,
}

fn prepare(text: &str, config: FamilyConfig) -> PreparedText<'_> {
    // Apply frame absorption to raw text first. A control/private-use character can hide a
    // newline from this step; after normalization that newline still pays the ordinary ladder.
    // Folded spaces (e.g. NBSP) are likewise never absorbed as raw ASCII whitespace.
    let text = trim_frame_tail(text, config.frame_tail);
    let (normalized, known_ascii) = normalize_with_ascii(text);
    let trailing_newlines = normalized
        .bytes()
        .rev()
        .take_while(|byte| *byte == b'\n')
        .count();
    PreparedText {
        normalized,
        trailing_newlines,
        known_ascii,
    }
}

fn whitespace_cost(byte: u8, length: usize) -> usize {
    // Spaces and tabs have pieces of every length through 16. Newlines add exact 24- and 32-byte
    // pieces; the remainder cases below are the optimal tiling for that coin system.
    if byte != b'\n' {
        return length.div_ceil(16);
    }
    let full = length / 32;
    full + match length % 32 {
        0 => 0,
        1..=16 | 24 => 1,
        _ => 2,
    }
}

fn frame_tail_cost(newlines: usize) -> usize {
    if newlines == 0 {
        return 0;
    }
    // Two frame newlines join the normalized content tail. One tile is already included
    // in the fixed message frame.
    whitespace_cost(b'\n', newlines + 2) - 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backends::claude::ClaudeVersion;
    use crate::backends::claude::model::vocabulary;

    #[test]
    fn short_word_table_matches_counter() {
        for a in (0..128u8).filter(u8::is_ascii_alphabetic) {
            for b in
                std::iter::once(None).chain((0..128u8).filter(u8::is_ascii_alphabetic).map(Some))
            {
                let mut word = String::from(char::from(a));
                if let Some(b) = b {
                    word.push(char::from(b));
                }
                assert_eq!(
                    vocabulary().short_word_cost(&word).map(|c| c as u64),
                    Some(word_cost(&word, vocabulary())),
                    "{word:?}"
                );
            }
        }
    }

    #[test]
    fn run_shortcuts_preserve_boundaries_and_frames() {
        let vocabulary = vocabulary();
        for length in (0..=96).chain([999, 1024]) {
            for run in ["0", "123", " ", "\t", "\n", " \t\n"] {
                for (left, right) in [
                    ("", ""),
                    ("Hello", "World"),
                    ("a'", "s"),
                    ("!", "?"),
                    ("é", "漢"),
                    ("٣", "١"),
                    ("\u{301}", "a"),
                    ("A", "\r"),
                ] {
                    let text = format!("{left}{}{right}", run.repeat(length));
                    for version in [
                        ClaudeVersion::V4_7,
                        ClaudeVersion::V4_8,
                        ClaudeVersion::V5,
                        ClaudeVersion::FableV5_1,
                        ClaudeVersion::V5_5,
                    ] {
                        let config = FamilyConfig::for_version(version);
                        let prepared = prepare(&text, config);
                        let marked =
                            stream_normalized(&prepared.normalized, config, raw_head_space(&text));
                        let mut counter = DfaCounter::new(vocabulary);
                        counter.push_str(&marked);
                        let expected = counter.token_count()
                            + frame_tail_cost(prepared.trailing_newlines) as u64;
                        assert_eq!(
                            count(&text, config, vocabulary),
                            expected,
                            "{version:?}: {text:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn indented_json_and_space_seams_match_unsplit_across_all_versions() {
        let vocabulary = vocabulary();
        let sample = "{\n  \"model\": \"claude-opus-5-5\",\n  \"items\": [\n    \"don't stop\",\n    'quoted',\n    \"日本語 café 🧪\",\n    \"a b c\"\n  ],\n 'single_indent': true,\n  \"ok\": 123\n}\nplain line\n  indented_word\n's contraction\n 's indented\n";
        let bytes = sample.as_bytes();
        let seams: Vec<usize> = (2..bytes.len())
            .filter(|&p| is_safe_claude_seam(bytes, p))
            .collect();
        assert!(
            seams.len() >= 10,
            "expected indented JSON/code seams, got {}",
            seams.len()
        );
        for version in [
            ClaudeVersion::V4_7,
            ClaudeVersion::V4_8,
            ClaudeVersion::V5,
            ClaudeVersion::FableV5_1,
            ClaudeVersion::V5_5,
        ] {
            let config = FamilyConfig::for_version(version);
            let stripped = match config.frame_tail {
                FrameTail::Keep => sample,
                FrameTail::StripTwoNewlines => sample.strip_suffix("\n\n").unwrap_or(sample),
                FrameTail::StripWhitespace => {
                    sample.trim_end_matches([' ', '\t', '\n', '\r', '\u{000c}', '\u{000b}'])
                }
            };
            let expected = count(sample, config, vocabulary);
            // Split at every detected seam simultaneously: interior chunks use count_interior.
            let mut cuts = vec![0usize];
            cuts.extend(seams.iter().copied().filter(|&p| p < stripped.len()));
            cuts.push(stripped.len());
            let last_idx = cuts.len() - 2;
            let head_space = raw_head_space(sample);
            let first_config = FamilyConfig {
                frame_tail: FrameTail::Keep,
                ..config
            };
            let mut split_sum = 0u64;
            for i in 0..=last_idx {
                let chunk = &stripped[cuts[i]..cuts[i + 1]];
                if i > 0 && i < last_idx {
                    split_sum += count_interior(chunk, config, vocabulary);
                } else {
                    let (norm, known_ascii) = normalize_with_ascii(chunk);
                    let trailing_nl = norm.bytes().rev().take_while(|&b| b == b'\n').count();
                    let mut entries = [CacheEntry::default(); CACHE_SLOTS];
                    let mut counter = Counter::new(vocabulary, RefCache(&mut entries));
                    let (cfg, hs) = if i == 0 {
                        (first_config, head_space)
                    } else {
                        (
                            FamilyConfig {
                                frame_bow: false,
                                frame_tail: FrameTail::Keep,
                                ..config
                            },
                            false,
                        )
                    };
                    emit_normalized(&norm, cfg, hs, known_ascii, &mut counter);
                    let tail_cost = if i == last_idx {
                        frame_tail_cost(trailing_nl)
                    } else if trailing_nl > 0 {
                        whitespace_cost(b'\n', trailing_nl)
                    } else {
                        0
                    };
                    split_sum += counter.finish() + tail_cost as u64;
                }
            }
            assert_eq!(
                split_sum, expected,
                "Claude seam split mismatch for {version:?}"
            );
        }
    }

    #[test]
    #[cfg_attr(
        debug_assertions,
        ignore = "exhaustive 39,850-input sweep; run with --release or --include-ignored"
    )]
    fn preserves_normalization_markers_and_counts() {
        // These detect accidental implementation changes; public count replays are documented in docs/claude-messages.md.
        // Fingerprint each stage separately over every Unicode scalar, boundary combinations,
        // deterministic fuzz, and whitespace ladder lengths.
        let mut fingerprints = [[0xcbf2_9ce4_8422_2325_u64; 3]; 2];
        let mut inputs = 0;
        let feed = |hash: &mut u64, bytes: &[u8]| {
            for &byte in bytes {
                *hash = (*hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
        };
        crate::backends::claude::test_cases::visit(|text| {
            for (index, version) in [ClaudeVersion::V4_7, ClaudeVersion::V5]
                .into_iter()
                .enumerate()
            {
                let config = FamilyConfig::for_version(version);
                let prepared = prepare(text, config);
                let stream = stream_normalized(&prepared.normalized, config, raw_head_space(text));
                for (stage, text) in [prepared.normalized.as_ref(), &stream]
                    .into_iter()
                    .enumerate()
                {
                    feed(
                        &mut fingerprints[index][stage],
                        &(text.len() as u64).to_le_bytes(),
                    );
                    feed(&mut fingerprints[index][stage], text.as_bytes());
                }
                let tokens = (config.message_overhead as u64) + count(text, config, vocabulary());
                feed(&mut fingerprints[index][2], &tokens.to_le_bytes());
            }
            inputs += 1;
        });
        // To inspect intentional changes: cargo test preserves_normalization -- --nocapture
        // Review API fixtures and generator checks before copying new values into this assertion.
        eprintln!("stage fingerprints: {fingerprints:#018x?}");
        assert_eq!(inputs, 39_850);
        assert_eq!(
            fingerprints,
            [
                [
                    0x8157_d493_abc3_b1db,
                    0x7b65_c7b6_5d23_ea0f,
                    0x3a3d_edef_64c6_48f8,
                ],
                [
                    0x3b01_6046_1451_0d5a,
                    0x3129_7cd3_23e9_8a7b,
                    0x7bc7_1d18_9615_6056,
                ],
            ]
        );
    }

    #[test]
    fn inline_and_absorbed_space_seams_match_unsplit_across_all_versions() {
        let vocab = vocabulary();
        // Verify that every inline zero-skip seam AND every absorbed-space seam matches
        // whole-document counting across all 5 Claude versions, including contractions,
        // uppercase shifts, <antml: namespaces, combining marks, digits, and trailing whitespace.
        let samples = [
            "the quick brown fox jumps over the lazy dog",
            "The Quick Brown Fox Jumps Over The Lazy Dog!",
            "don't won't can't I'm you're we've they'll it's fine, really.",
            "foo_bar(baz, 12345, \"hello\": [1, 2, 3]);",
            "a b c A B C x's y't z'll w're foo,'s bar's(baz)",
            "{\"key\":\"value\",\"count\":42,\"nested\":{\"arr\":[true,false,null]}}",
            "  leading  double  spaces  and  words  trailing   ",
            " a(bar) 's(baz) 123foo 456,bar 789(qux) \u{0660}123foo",
            "<antml:foo> bar <antml: baz </antml:test> a <antml:antml:x> y",
            "café world e\u{0301} test \u{0301}a world a\u{0301}b (c) \x07foo(bar)\n\n",
            "foo!\n\n  bar   \t\n",
        ];
        for version in [
            ClaudeVersion::V4_7,
            ClaudeVersion::V4_8,
            ClaudeVersion::V5,
            ClaudeVersion::FableV5_1,
            ClaudeVersion::V5_5,
        ] {
            let config = FamilyConfig::for_version(version);
            let tok = super::super::ClaudeTokenizer::new(version);
            for sample in samples {
                let expected = tok.content_count(sample);
                let bytes = sample.as_bytes();
                for pos in 1..bytes.len() {
                    if is_safe_claude_seam(bytes, pos) {
                        let left = tok.stream_chunk_count(&sample[..pos], true, false);
                        let right = tok.stream_chunk_count(&sample[pos..], false, true);
                        assert_eq!(
                            left + right,
                            expected,
                            "zero-skip seam mismatch ({version:?}) at pos={pos} in {sample:?}: left={:?} ({left}) right={:?} ({right}) expected={expected}",
                            &sample[..pos],
                            &sample[pos..],
                        );
                    }
                    if is_claude_absorbed_space_seam(bytes, pos) {
                        let left = tok.stream_chunk_count(&sample[..pos], true, false);
                        let right = tok.stream_chunk_count(&sample[pos + 1..], false, true);
                        assert_eq!(
                            left + right,
                            expected,
                            "absorbed-space seam mismatch ({version:?}) at pos={pos} in {sample:?}: left={:?} ({left}) right={:?} ({right}) expected={expected}",
                            &sample[..pos],
                            &sample[pos + 1..],
                        );
                    }
                }
                // Also verify chunking across every consecutive inline/absorbed seam.
                let mut total = 0u64;
                let mut start = 0usize;
                let mut is_first = true;
                let mut pos = 2usize;
                while pos < bytes.len() {
                    if is_safe_claude_seam(bytes, pos) {
                        total += tok.stream_chunk_count(&sample[start..pos], is_first, false);
                        is_first = false;
                        start = pos;
                        pos += 2;
                    } else if is_claude_absorbed_space_seam(bytes, pos) {
                        total += tok.stream_chunk_count(&sample[start..pos], is_first, false);
                        is_first = false;
                        start = pos + 1;
                        pos = start + 2;
                    } else {
                        pos += 1;
                    }
                }
                total += tok.stream_chunk_count(&sample[start..], is_first, true);
                assert_eq!(
                    total, expected,
                    "multi-seam mismatch ({version:?}) on {sample:?} (cfg={config:?})"
                );
            }
        }
        assert!(
            vocab.all_states_reset_to_root_on(EOW as u8),
            "every DFA state must reset to State::ROOT on EOW"
        );
        // Also verify inline & absorbed-space seams across all 39,850 Claude corpus cases under
        // release builds (checking up to 8 seams per input to keep `--include-ignored` brisk).
        #[cfg(not(debug_assertions))]
        crate::backends::claude::test_cases::visit(|sample| {
            let bytes = sample.as_bytes();
            if bytes.len() < 4 {
                return;
            }
            for version in [ClaudeVersion::V4_7, ClaudeVersion::V5] {
                let tok = super::super::ClaudeTokenizer::new(version);
                let mut expected: Option<u64> = None;
                let mut checked = 0usize;
                for pos in 2..bytes.len() {
                    if is_safe_claude_seam(bytes, pos) {
                        let exp = *expected.get_or_insert_with(|| tok.content_count(sample));
                        let left = tok.stream_chunk_count(&sample[..pos], true, false);
                        let right = tok.stream_chunk_count(&sample[pos..], false, true);
                        assert_eq!(
                            left + right,
                            exp,
                            "corpus zero-skip seam mismatch ({version:?}) at pos={pos} in {sample:?}"
                        );
                        checked += 1;
                    } else if is_claude_absorbed_space_seam(bytes, pos) {
                        let exp = *expected.get_or_insert_with(|| tok.content_count(sample));
                        let left = tok.stream_chunk_count(&sample[..pos], true, false);
                        let right = tok.stream_chunk_count(&sample[pos + 1..], false, true);
                        assert_eq!(
                            left + right,
                            exp,
                            "corpus absorbed-space seam mismatch ({version:?}) at pos={pos} in {sample:?}"
                        );
                        checked += 1;
                    }
                    if checked >= 8 {
                        break;
                    }
                }
            }
        });
    }

    #[test]
    fn tagged_cache_l1_punct_and_deferred_space_match_uncached_dfa() {
        let vocabulary = vocabulary();
        let sample = format!(
            "{}{}{}",
            "{\"id\": \"claude-opus-5-5\", \"items\": [1, 2, 3], \"tag\": \"value\"},\n"
                .repeat(120),
            "fn foo(a: &str) -> Result<usize> { let x = a::b(); x + 1 } // Café 東京 🚀\n"
                .repeat(120),
            "The quick brown fox jumps over the lazy dog. Don't stop!   12345  日本語 한국어\n"
                .repeat(120),
        );
        for version in [
            ClaudeVersion::V4_7,
            ClaudeVersion::V4_8,
            ClaudeVersion::V5,
            ClaudeVersion::V5_5,
        ] {
            let config = FamilyConfig::for_version(version);
            let prepared = prepare(&sample, config);
            let cached = emit_and_count_cached(
                &prepared.normalized,
                config,
                raw_head_space(&sample),
                prepared.known_ascii,
                vocabulary,
            );
            let mut uncached = Counter::new(vocabulary, NoCache);
            emit_normalized(
                &prepared.normalized,
                config,
                raw_head_space(&sample),
                prepared.known_ascii,
                &mut uncached,
            );
            assert_eq!(
                cached,
                uncached.finish(),
                "cached vs uncached mismatch for {version:?}"
            );
            let mut raw_dfa = DfaCounter::new(vocabulary);
            let marked = stream_normalized(&prepared.normalized, config, raw_head_space(&sample));
            raw_dfa.push_str(&marked);
            assert_eq!(
                cached,
                raw_dfa.token_count(),
                "cached vs raw marked DFA mismatch for {version:?}"
            );
        }
    }
}
