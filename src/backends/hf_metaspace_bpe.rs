//! Native high-throughput Metaspace / Replace-space BPE counter for Hugging Face
//! `tokenizer.json` (Gemma 4, Amazon Ergo, Mistral-7B-v0.3, Mixtral-8x7B, Breeze-TTS,
//! Nemotron-3.5-Bolt/Content-Safety, Cohere Transcribe, Parakeet-tdt-0.6b-v3).
//!
//! Also provides the pure-Rust SentencePiece `PrecompiledCharsmap` double-array trie
//! normalizer shared with the native HF-Unigram backend.
use crate::Error;
use crate::backends::hf_bpe::{
    AddedFlags, AddedMatcher, MergeEntry, MergeTable, PieceSet, RawAddedToken, RawMerge,
    deserialize_hf_json, deserialize_merges_vec, deserialize_vocab_map,
};
use crate::backends::metaspace::{PrependScheme, escape_spaces, replace_sp_bytes_stack};
use crate::backends::{
    SP_BYTES,
    bpe::{MergeCache, SpanCache},
};
use base64::Engine as _;
use regex::Regex;
use rustc_hash::FxHashMap;
use serde::Deserialize;
use std::borrow::Cow;
use unicode_segmentation::UnicodeSegmentation;

const NONE: u32 = u32::MAX;
const SMALL_CHUNK_MAX_SYMS: usize = 64;
const MID_CHUNK_MAX_SYMS: usize = 24;
const COMPACT_CHUNK_MAX_SYMS: usize = 16;
const MEDIUM_CHUNK_MAX_SYMS: usize = 254;
const VERIFIED_SINGLE_MAX_BYTES: usize = 32;
const ASCII_PAIR_KEYS: usize = 128 * 128;

/// Pure-Rust decoder & normalizer for SentencePiece binary `precompiled_charsmap`
/// (Darts DoubleArray trie + NUL-terminated UTF-8 replacement pool).
pub(crate) struct PrecompiledCharsmap {
    trie: Vec<u32>,
    normalized: String,
    /// `ascii_identity[b]` is true when `[b]` is unchanged by `first_prefix_match`.
    ascii_identity: [bool; 128],
    /// `ascii_fast_id[b]` is true iff `b < 128 && ascii_identity[b] && (crlf_identity || b != b'\r')`.
    ascii_fast_id: [bool; 256],
    /// Precomputed `(start, len)` span in `normalized` for each non-identity ASCII byte
    /// (`start == u32::MAX` when no replacement exists). Eliminates DoubleArray trie walks on
    /// `\n`, `\t`, `\r`, and ASCII controls in `normalize`.
    ascii_repl: [(u32, u8); 128],
    /// Precomputed `(start, len)` span in `normalized` for `"\r\n"` when matched by `first_prefix_match`.
    crlf_repl: Option<(u32, u8)>,
    /// `spm_ascii_standalone` bitset (`[u64; 2]` for `0..128`): bit `b` is set when NO trie
    /// entry starts with ASCII byte `b` (proving SentencePiece `longest_prefix_match` leaves
    /// `b` untouched regardless of following bytes).
    spm_ascii_standalone: [u64; 2],
    /// Bit `b` (`0..128`) is set when ASCII byte `b` has no 1-byte rule and no ASCII child edge
    /// in the trie, so `b` followed by any ASCII byte (or EOF) is guaranteed identity in
    /// `normalize_spm_raw` without walking the trie (covers 50/52 ASCII letters in `nmt_nfkc`).
    #[cfg(feature = "portable-spm")]
    spm_ascii_no_ascii_child: [u64; 2],
    /// True when NO non-leaf trie slot has edge label `b' '` (`0x20`), proving no charsmap rule
    /// can start with or consume an ASCII space.
    spm_space_free: bool,
    /// Bit `b` (`0..128`) is set when some trie rule ends on ASCII byte `b` (or `b == 0`).
    /// When `spm_space_free` holds and bit `b` is clear, `b` followed by `' '` is guaranteed to
    /// normalize verbatim as `b`, then `' '` verbatim, with zero cross-boundary charsmap rules.
    spm_ascii_rule_end: [u64; 2],
    /// True when `"\r\n"` is unchanged by both grapheme and per-char matching.
    crlf_identity: bool,
    /// Maximum byte length of any single NUL-delimited replacement entry in `normalized`.
    max_entry_len: usize,
}

impl PrecompiledCharsmap {
    pub(crate) fn from_base64(encoded: &str) -> Result<Self, Error> {
        const MAX_PRECOMPILED_B64_BYTES: usize = 6 * 1024 * 1024;
        if encoded.len() > MAX_PRECOMPILED_B64_BYTES {
            return Err(Error::Artifact(
                "precompiled_charsmap base64 exceeds 6 MiB safety limit".into(),
            ));
        }
        let raw = base64::engine::general_purpose::STANDARD
            .decode(encoded)
            .map_err(|e| Error::Artifact(format!("invalid precompiled_charsmap base64: {e}")))?;
        Self::from_bytes(&raw)
    }

    /// Lightweight safety validator used during `validate_hf_json_safety` before the backend
    /// decodes the trie itself: checks size caps, trie bounds, UTF-8 replacement pool, and
    /// per-entry expansion without allocating or scanning `trie: Vec<u32>`.
    pub(crate) fn validate_base64_expansion(encoded: &str) -> Result<usize, Error> {
        const MAX_PRECOMPILED_B64_BYTES: usize = 6 * 1024 * 1024;
        const MAX_PRECOMPILED_RAW_BYTES: usize = 4 * 1024 * 1024;
        const MAX_PRECOMPILED_ENTRY_BYTES: usize = 64;
        if encoded.len() > MAX_PRECOMPILED_B64_BYTES {
            return Err(Error::Artifact(
                "precompiled_charsmap base64 exceeds 6 MiB safety limit".into(),
            ));
        }
        let raw = base64::engine::general_purpose::STANDARD
            .decode(encoded)
            .map_err(|e| Error::Artifact(format!("invalid precompiled_charsmap base64: {e}")))?;
        if raw.len() > MAX_PRECOMPILED_RAW_BYTES {
            return Err(Error::Artifact(
                "precompiled_charsmap exceeds 4 MiB safety limit".into(),
            ));
        }
        if raw.len() < 4 {
            return Err(Error::Artifact("truncated precompiled_charsmap".into()));
        }
        let trie_bytes = u32::from_le_bytes(raw[..4].try_into().unwrap()) as usize;
        if !trie_bytes.is_multiple_of(4) || trie_bytes > raw.len() - 4 {
            return Err(Error::Artifact(
                "malformed precompiled_charsmap trie".into(),
            ));
        }
        let normalized = std::str::from_utf8(&raw[4 + trie_bytes..])
            .map_err(|e| Error::Artifact(format!("invalid UTF-8 in charsmap: {e}")))?;
        let mut max_entry_len = 1usize;
        for entry in normalized.split('\0') {
            if entry.len() > MAX_PRECOMPILED_ENTRY_BYTES {
                return Err(Error::Artifact(format!(
                    "precompiled_charsmap entry exceeds {MAX_PRECOMPILED_ENTRY_BYTES}-byte safety limit"
                )));
            }
            max_entry_len = max_entry_len.max(entry.len());
        }
        Ok(max_entry_len)
    }

    pub(crate) fn from_bytes(raw: &[u8]) -> Result<Self, Error> {
        const MAX_PRECOMPILED_RAW_BYTES: usize = 4 * 1024 * 1024;
        const MAX_PRECOMPILED_ENTRY_BYTES: usize = 64;
        if raw.len() > MAX_PRECOMPILED_RAW_BYTES {
            return Err(Error::Artifact(
                "precompiled_charsmap exceeds 4 MiB safety limit".into(),
            ));
        }
        if raw.len() < 4 {
            return Err(Error::Artifact("truncated precompiled_charsmap".into()));
        }
        let trie_bytes = u32::from_le_bytes(raw[..4].try_into().unwrap()) as usize;
        if !trie_bytes.is_multiple_of(4) || trie_bytes > raw.len() - 4 {
            return Err(Error::Artifact(
                "malformed precompiled_charsmap trie".into(),
            ));
        }
        let count = trie_bytes / 4;
        let mut trie = Vec::with_capacity(count);
        for &chunk in raw[4..4 + trie_bytes].as_chunks::<4>().0 {
            trie.push(u32::from_le_bytes(chunk));
        }
        let normalized = String::from_utf8(raw[4 + trie_bytes..].to_vec())
            .map_err(|e| Error::Artifact(format!("invalid UTF-8 in charsmap: {e}")))?;
        let mut max_entry_len = 1usize;
        for entry in normalized.split('\0') {
            if entry.len() > MAX_PRECOMPILED_ENTRY_BYTES {
                return Err(Error::Artifact(format!(
                    "precompiled_charsmap entry exceeds {MAX_PRECOMPILED_ENTRY_BYTES}-byte safety limit"
                )));
            }
            max_entry_len = max_entry_len.max(entry.len());
        }
        let mut map = Self {
            trie,
            normalized,
            ascii_identity: [true; 128],
            ascii_fast_id: [false; 256],
            ascii_repl: [(u32::MAX, 0); 128],
            crlf_repl: None,
            spm_ascii_standalone: [u64::MAX, u64::MAX],
            #[cfg(feature = "portable-spm")]
            spm_ascii_no_ascii_child: [u64::MAX, u64::MAX],
            spm_space_free: true,
            spm_ascii_rule_end: [1u64, 0u64],
            crlf_identity: true,
            max_entry_len,
        };
        if !map.trie.is_empty() {
            let root_offset = da_offset(map.trie[0] as usize);
            map.spm_ascii_standalone[0] &= !1u64;
            #[cfg(feature = "portable-spm")]
            {
                map.spm_ascii_no_ascii_child[0] &= !1u64;
            }
            for b in 1..128u8 {
                let pos = root_offset ^ (b as usize);
                if let Some(&u) = map.trie.get(pos)
                    && da_label(u as usize) == b as usize
                {
                    map.spm_ascii_standalone[(b >> 6) as usize] &= !(1u64 << (b & 63));
                    #[cfg(feature = "portable-spm")]
                    {
                        let mut blocked = da_has_leaf(u as usize);
                        if !blocked {
                            let child_base = pos ^ da_offset(u as usize);
                            for b1 in 1..128u8 {
                                let cpos = child_base ^ (b1 as usize);
                                if let Some(&cu) = map.trie.get(cpos)
                                    && da_label(cu as usize) == b1 as usize
                                {
                                    blocked = true;
                                    break;
                                }
                            }
                        }
                        if blocked {
                            map.spm_ascii_no_ascii_child[(b >> 6) as usize] &= !(1u64 << (b & 63));
                        }
                    }
                }
            }
            for &u in &map.trie[1..] {
                if (u & (1u32 << 31)) == 0 {
                    let label = (u & 0xFF) as u8;
                    if label == b' ' {
                        map.spm_space_free = false;
                    }
                    if label < 128 && da_has_leaf(u as usize) {
                        map.spm_ascii_rule_end[(label >> 6) as usize] |= 1u64 << (label & 63);
                    }
                }
            }
            map.spm_space_free &= map.is_spm_ascii_standalone(b' ');
        }
        for b in 0..128u8 {
            let single = [b];
            if let Some((start, len)) = map.first_prefix_match_span(&single) {
                let norm = &map.normalized.as_bytes()[start..start + len];
                if norm != single {
                    map.ascii_identity[b as usize] = false;
                }
                if let (Ok(s), Ok(l)) = (u32::try_from(start), u8::try_from(len)) {
                    map.ascii_repl[b as usize] = (s, l);
                }
            }
        }
        if let Some((start, len)) = map.first_prefix_match_span(b"\r\n")
            && let (Ok(s), Ok(l)) = (u32::try_from(start), u8::try_from(len))
        {
            map.crlf_repl = Some((s, l));
        }
        map.crlf_identity = map.ascii_identity[b'\r' as usize]
            && map.ascii_identity[b'\n' as usize]
            && match map.crlf_repl {
                None => true,
                Some((s, l)) => &map.normalized[s as usize..s as usize + l as usize] == "\r\n",
            };
        for b in 0..128usize {
            map.ascii_fast_id[b] =
                map.ascii_identity[b] && (map.crlf_identity || b != b'\r' as usize);
        }
        Ok(map)
    }

    #[inline]
    pub(crate) fn max_expansion_factor(&self) -> usize {
        self.max_entry_len.max(1)
    }

    /// True when every printable ASCII byte (`0x20..=0x7E`) is identity and `\t`, `\n`, `\r`,
    /// and `\r\n` all normalize strictly to ASCII spaces (`" "` or `"  "`), letting Unigram
    /// stream ASCII segments without allocating a normalized copy.
    pub(crate) fn is_ascii_ws_to_space(&self) -> bool {
        let printable_id = (0x20u8..=0x7eu8).all(|b| self.ascii_identity[b as usize]);
        if !printable_id {
            return false;
        }
        let is_space_repl = |b: u8| -> bool {
            let (s, l) = self.ascii_repl[b as usize];
            s != u32::MAX && &self.normalized[s as usize..s as usize + l as usize] == " "
        };
        if !is_space_repl(b'\t') || !is_space_repl(b'\n') || !is_space_repl(b'\r') {
            return false;
        }
        self.crlf_identity
            || self.crlf_repl.is_some_and(|(s, l)| {
                matches!(
                    &self.normalized[s as usize..s as usize + l as usize],
                    " " | "  "
                )
            })
    }

    /// True when ASCII space (`0x20`) is identity and no printable non-space ASCII byte
    /// (`0x21..=0x7E`) normalizes to `""`, whitespace / `'▁'`, or an `lstrip` added-token prefix
    /// (needed to keep isolated-space parallel/stream splits sound).
    pub(crate) fn printable_ascii_space_split_safe(
        &self,
        blocked_lstrip_ascii: &[bool; 128],
        has_non_ascii_lstrip: bool,
    ) -> bool {
        self.ascii_identity[b' ' as usize]
            && (0x21u8..=0x7eu8).all(|b| {
                let single = [b];
                self.first_prefix_match(&single).is_none_or(|norm| {
                    !norm.is_empty()
                        && !norm.contains(' ')
                        && !norm.contains('▁')
                        && !norm.chars().any(char::is_whitespace)
                        && match norm.as_bytes().first().copied() {
                            Some(first) if first < 128 => !blocked_lstrip_ascii[first as usize],
                            Some(_) => !has_non_ascii_lstrip,
                            None => false,
                        }
                })
            })
    }

    /// Returns the first prefix match (`common_prefix_search(key)[0]`) as `(start, len)` in
    /// `self.normalized`, intentionally matching `spm_precompiled::Precompiled::transform`.
    #[inline]
    fn first_prefix_match_span(&self, key: &[u8]) -> Option<(usize, usize)> {
        if self.trie.is_empty() {
            return None;
        }
        let mut node_pos = 0usize;
        let mut unit = self.trie[node_pos] as usize;
        node_pos ^= da_offset(unit);
        for &b in key {
            if b == 0 {
                break;
            }
            node_pos ^= b as usize;
            let &u = self.trie.get(node_pos)?;
            unit = u as usize;
            if da_label(unit) != b as usize {
                return None;
            }
            node_pos ^= da_offset(unit);
            if da_has_leaf(unit) {
                let leaf = *self.trie.get(node_pos)? as usize;
                let start = leaf & ((1usize << 31) - 1);
                let bytes = self.normalized.as_bytes();
                if start >= bytes.len() {
                    return None;
                }
                let mut end = start;
                while end < bytes.len() && bytes[end] != 0 {
                    end += 1;
                }
                self.normalized.get(start..end)?;
                return Some((start, end - start));
            }
        }
        None
    }

    #[inline]
    fn first_prefix_match(&self, key: &[u8]) -> Option<&str> {
        let (start, len) = self.first_prefix_match_span(key)?;
        Some(&self.normalized[start..start + len])
    }

    /// True when no trie rule starts with ASCII byte `b`, so SentencePiece normalization
    /// leaves `b` verbatim regardless of what follows it.
    #[inline(always)]
    pub(crate) fn is_spm_ascii_standalone(&self, b: u8) -> bool {
        b < 128 && ((self.spm_ascii_standalone[(b >> 6) as usize] >> (b & 63)) & 1) != 0
    }

    /// True when no charsmap trie rule starts with or consumes ASCII `' '`.
    #[inline(always)]
    pub(crate) fn can_spm_space_seam(&self) -> bool {
        self.spm_space_free
    }

    /// True when ASCII byte `prev` (`!= ' '`) cannot end any charsmap rule, so `prev | ' '`
    /// (under `can_spm_space_seam()`) emits verbatim `prev` before `' '` with zero crossing rules.
    #[inline(always)]
    pub(crate) fn is_spm_space_seam_prev(&self, prev: u8) -> bool {
        prev < 128
            && prev != b' '
            && ((self.spm_ascii_rule_end[(prev >> 6) as usize] >> (prev & 63)) & 1) == 0
    }

    /// Returns the longest prefix match (`max_by_key(len)` over `common_prefix_search(key)`),
    /// matching `sentencepiece-rs::Normalizer::normalize_prefix` semantics bit-for-bit.
    #[cfg(feature = "portable-spm")]
    #[inline]
    fn longest_prefix_match(&self, key: &[u8]) -> Option<(&str, usize)> {
        if self.trie.is_empty() {
            return None;
        }
        let mut node_pos = da_offset(self.trie[0] as usize);
        let mut best: Option<(usize, usize)> = None;
        for (idx, &b) in key.iter().enumerate() {
            node_pos ^= b as usize;
            let Some(&u) = self.trie.get(node_pos) else {
                break;
            };
            let unit = u as usize;
            if da_label(unit) != b as usize {
                break;
            }
            node_pos ^= da_offset(unit);
            if da_has_leaf(unit)
                && let Some(&leaf_u) = self.trie.get(node_pos)
            {
                let start = (leaf_u as usize) & ((1usize << 31) - 1);
                best = Some((start, idx + 1));
            }
        }
        let (start, matched_len) = best?;
        let bytes = self.normalized.as_bytes();
        if start >= bytes.len() {
            return None;
        }
        let mut end = start;
        while end < bytes.len() && bytes[end] != 0 {
            end += 1;
        }
        self.normalized
            .get(start..end)
            .map(|norm| (norm, matched_len))
    }

    /// Normalize `text` using exact SentencePiece `longest_prefix_match` semantics (without
    /// escaping spaces or prepending dummy `▁`), bulk-skipping standalone ASCII runs and
    /// returning `Cow::Borrowed` whenever no character changes.
    #[cfg(feature = "portable-spm")]
    pub(crate) fn normalize_spm_raw<'a>(&self, text: &'a str) -> Cow<'a, str> {
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut out: Option<String> = None;
        let mut copied = 0usize;
        let mut i = 0usize;
        while i < n {
            let b = bytes[i];
            if b < 128
                && (((self.spm_ascii_standalone[(b >> 6) as usize] >> (b & 63)) & 1) != 0
                    || (((self.spm_ascii_no_ascii_child[(b >> 6) as usize] >> (b & 63)) & 1) != 0
                        && (i + 1 == n || bytes[i + 1] < 128)))
            {
                i += 1;
                continue;
            }
            if let Some((norm, consumed)) = self.longest_prefix_match(&bytes[i..]) {
                if norm.as_bytes() == &bytes[i..i + consumed] {
                    i += consumed;
                    continue;
                }
                let buf = out.get_or_insert_with(|| String::with_capacity(n));
                buf.push_str(&text[copied..i]);
                buf.push_str(norm);
                i += consumed;
                copied = i;
            } else {
                let ch_len = if b < 0x80 {
                    1
                } else {
                    text[i..].chars().next().map_or(1, char::len_utf8)
                };
                i += ch_len;
            }
        }
        match out {
            Some(mut buf) => {
                buf.push_str(&text[copied..]);
                Cow::Owned(buf)
            }
            None => Cow::Borrowed(text),
        }
    }

    /// Full SentencePiece normalization matching `sentencepiece-rs::Normalizer::normalize` when
    /// `remove_extra_whitespaces == false`, `escape_whitespaces == true`, and `user_symbols` is empty.
    #[cfg(all(feature = "portable-spm", test))]
    pub(crate) fn normalize_spm_escaped(&self, text: &str, add_dummy_prefix: bool) -> String {
        if text.is_empty() {
            return String::new();
        }
        let raw = self.normalize_spm_raw(text);
        let escaped = escape_spaces(&raw, '▁');
        if add_dummy_prefix {
            let mut s = String::with_capacity(escaped.len() + 3);
            s.push('▁');
            s.push_str(&escaped);
            s
        } else {
            escaped.into_owned()
        }
    }

    /// Normalize `text` matching `spm_precompiled::Precompiled::normalize_string`.
    /// Single-pass ASCII fast path uses precomputed O(1) `ascii_repl`/`crlf_repl` spans (zero
    /// DoubleArray trie walks on ASCII) and hands off seamlessly to grapheme segmentation on the
    /// first non-ASCII byte, returning `Cow::Borrowed` whenever no character changes.
    pub(crate) fn normalize<'a>(&self, text: &'a str) -> Cow<'a, str> {
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut out: Option<String> = None;
        let mut copied = 0usize;
        let mut i = 0usize;
        while i < n {
            while i < n && self.ascii_fast_id[bytes[i] as usize] {
                i += 1;
            }
            if i == n {
                return match out {
                    Some(mut buf) => {
                        buf.push_str(&text[copied..]);
                        Cow::Owned(buf)
                    }
                    None => Cow::Borrowed(text),
                };
            }
            let b = bytes[i];
            if b >= 0x80 {
                // Step back one non-control ASCII byte so UAX #29 clusters like `e + U+0301`
                // are segmented intact by the Unicode loop below.
                if i > copied && !bytes[i - 1].is_ascii_control() {
                    i -= 1;
                }
                break;
            }
            if b == b'\r'
                && i + 1 < n
                && bytes[i + 1] == b'\n'
                && let Some((s, l)) = self.crlf_repl
            {
                let buf = out.get_or_insert_with(|| String::with_capacity(n));
                buf.push_str(&text[copied..i]);
                buf.push_str(&self.normalized[s as usize..s as usize + l as usize]);
                i += 2;
                copied = i;
                continue;
            }
            // Only replace non-identity ASCII directly when the next byte cannot extend its
            // UAX #29 grapheme cluster (ASCII next, EOF, or ASCII control per GB4/GB5).
            if i + 1 < n && bytes[i + 1] >= 0x80 && !b.is_ascii_control() {
                break;
            }
            if self.ascii_identity[b as usize] {
                i += 1;
                continue;
            }
            let buf = out.get_or_insert_with(|| String::with_capacity(n));
            buf.push_str(&text[copied..i]);
            let (s, l) = self.ascii_repl[b as usize];
            if s != u32::MAX {
                buf.push_str(&self.normalized[s as usize..s as usize + l as usize]);
            } else {
                buf.push(b as char);
            }
            i += 1;
            copied = i;
        }

        // spm_precompiled only probes a whole cluster below six UTF-8 bytes.
        const MAX_GRAPHEME_BYTES: usize = 5;
        while i < n {
            let b = bytes[i];
            if b < 0x80 {
                if b == b'\r' && i + 1 < n && bytes[i + 1] == b'\n' {
                    if self.crlf_identity {
                        i += 2;
                        continue;
                    }
                } else if i + 1 == n || bytes[i + 1] < 0x80 || b.is_ascii_control() {
                    // ASCII pairs other than CR+LF are separate graphemes, as are
                    // controls even next to a non-ASCII scalar (UAX #29 GB4/GB5).
                    if self.ascii_identity[b as usize] {
                        i += 1;
                        continue;
                    }
                    let buf = out.get_or_insert_with(|| String::with_capacity(n));
                    buf.push_str(&text[copied..i]);
                    let (s, l) = self.ascii_repl[b as usize];
                    if s != u32::MAX {
                        buf.push_str(&self.normalized[s as usize..s as usize + l as usize]);
                    } else {
                        buf.push(b as char);
                    }
                    i += 1;
                    copied = i;
                    continue;
                }
            }
            // Track adjacent scalars up to the next guaranteed grapheme
            // boundary. Only a matching prefix with room for two scalars
            // could make a whole-cluster lookup differ from scalar lookups.
            let boundary = |at: usize| {
                let left = bytes[at - 1];
                let right = bytes[at];
                (left.is_ascii() && right.is_ascii()
                    || left.is_ascii_control()
                    || right.is_ascii_control())
                    && !(left == b'\r' && right == b'\n')
            };
            let mut span_end = i;
            let mut previous = i;
            let mut segment = false;
            for ch in text[i..].chars() {
                if span_end > i {
                    if boundary(span_end) {
                        break;
                    }
                    if span_end + ch.len_utf8() - previous <= MAX_GRAPHEME_BYTES {
                        let end = (previous + MAX_GRAPHEME_BYTES).min(n);
                        if self.first_prefix_match(&bytes[previous..end]).is_some() {
                            // Once a candidate requires segmentation, scan
                            // only for the next safe byte boundary.
                            segment = true;
                            span_end += ch.len_utf8();
                            while span_end < n && !boundary(span_end) {
                                span_end += 1;
                            }
                            break;
                        }
                    }
                }
                previous = span_end;
                span_end += ch.len_utf8();
            }
            let span = &text[i..span_end];
            let mut g_off = i;
            let mut normalize_cluster = |grapheme: &str| {
                let g_end = g_off + grapheme.len();
                if grapheme.len() <= MAX_GRAPHEME_BYTES
                    && let Some(norm) = self.first_prefix_match(grapheme.as_bytes())
                {
                    if norm != grapheme {
                        let buf = out.get_or_insert_with(|| String::with_capacity(n));
                        buf.push_str(&text[copied..g_off]);
                        buf.push_str(norm);
                        copied = g_end;
                    }
                    g_off = g_end;
                    return;
                }
                for (idx, ch) in grapheme.char_indices() {
                    let c_start = g_off + idx;
                    let c_end = c_start + ch.len_utf8();
                    let part = &grapheme[idx..idx + ch.len_utf8()];
                    if let Some(norm) = self.first_prefix_match(part.as_bytes())
                        && norm != part
                    {
                        let buf = out.get_or_insert_with(|| String::with_capacity(n));
                        buf.push_str(&text[copied..c_start]);
                        buf.push_str(norm);
                        copied = c_end;
                    }
                }
                g_off = g_end;
            };
            if segment {
                span.graphemes(true).for_each(normalize_cluster);
            } else {
                // No potential match can consume a second scalar.
                normalize_cluster(span);
            }
            i = span_end;
        }
        match out {
            Some(mut buf) => {
                buf.push_str(&text[copied..]);
                Cow::Owned(buf)
            }
            None => Cow::Borrowed(text),
        }
    }
}

#[inline(always)]
fn da_has_leaf(unit: usize) -> bool {
    (unit >> 8) & 1 == 1
}

#[inline(always)]
fn da_label(unit: usize) -> usize {
    unit & ((1usize << 31) | 0xFF)
}

#[inline(always)]
fn da_offset(unit: usize) -> usize {
    (unit >> 10) << ((unit & (1usize << 9)) >> 6)
}

pub(crate) enum NormStep {
    Nfc,
    ReplaceString { from: String, to: String },
    ReplaceRegex { regex: Regex, to: String },
    Prepend(String),
    Strip { left: bool, right: bool },
    Precompiled(Box<PrecompiledCharsmap>),
}

pub(crate) fn apply_norm_steps<'a>(steps: &[NormStep], text: &'a str) -> Cow<'a, str> {
    apply_norm_steps_tracked(steps, text).0
}

pub(crate) fn apply_norm_steps_tracked<'a>(
    steps: &[NormStep],
    text: &'a str,
) -> (Cow<'a, str>, bool) {
    if steps.is_empty() || text.is_empty() {
        return (Cow::Borrowed(text), false);
    }
    let mut cur: Cow<'a, str> = Cow::Borrowed(text);
    let mut stripped_leading = false;
    for step in steps {
        match step {
            NormStep::ReplaceString { from, to } => {
                if from == " " && to == "▁" {
                    if let Cow::Owned(escaped) = escape_spaces(&cur, '▁') {
                        cur = Cow::Owned(escaped);
                    }
                } else if cur.contains(from.as_str()) {
                    cur = Cow::Owned(cur.replace(from.as_str(), to.as_str()));
                }
            }
            NormStep::ReplaceRegex { regex, to } => {
                if regex.as_str() == " {2,}" {
                    if let Some(collapsed) = collapse_multi_spaces(&cur, to) {
                        cur = Cow::Owned(collapsed);
                    }
                } else if regex.as_str() == r"\s{2,}|[\n\r\t]" && to == " " && cur.is_ascii() {
                    if let Some(collapsed) = collapse_deberta_ascii_ws(&cur) {
                        cur = Cow::Owned(collapsed);
                    }
                } else if let Cow::Owned(s) = regex.replace_all(&cur, regex::NoExpand(to.as_str()))
                {
                    cur = Cow::Owned(s);
                }
            }
            NormStep::Prepend(prefix) => {
                if !cur.is_empty() {
                    let mut s = String::with_capacity(prefix.len() + cur.len());
                    s.push_str(prefix);
                    s.push_str(&cur);
                    cur = Cow::Owned(s);
                }
            }
            NormStep::Strip { left, right } => {
                let orig_len = cur.len();
                let (trim_start, trim_end) = {
                    let s = cur.as_ref();
                    let lt = if *left { s.trim_start() } else { s };
                    let start_off = orig_len - lt.len();
                    if start_off > 0 {
                        stripped_leading = true;
                    }
                    let rt = if *right { lt.trim_end() } else { lt };
                    (start_off, start_off + rt.len())
                };
                if trim_start > 0 || trim_end < orig_len {
                    cur = match cur {
                        Cow::Borrowed(s) => Cow::Borrowed(&s[trim_start..trim_end]),
                        Cow::Owned(mut s) => {
                            s.truncate(trim_end);
                            if trim_start > 0 {
                                s.drain(..trim_start);
                            }
                            Cow::Owned(s)
                        }
                    };
                }
            }
            NormStep::Nfc => {
                if let Cow::Owned(s) = super::hf_bpe::normalize_nfc(&cur) {
                    cur = Cow::Owned(s);
                }
            }
            NormStep::Precompiled(map) => {
                if let Cow::Owned(s) = map.normalize(&cur) {
                    cur = Cow::Owned(s);
                }
            }
        }
    }
    (cur, stripped_leading)
}

fn collapse_multi_spaces(text: &str, to: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let finder = memchr::memmem::Finder::new(b"  ");
    let first_run = finder.find(bytes)?;
    let mut out = String::with_capacity(text.len());
    out.push_str(&text[..first_run]);
    let mut pos = first_run;
    loop {
        out.push_str(to);
        pos += 2;
        while pos < bytes.len() && bytes[pos] == b' ' {
            pos += 1;
        }
        let Some(rel) = finder.find(&bytes[pos..]) else {
            out.push_str(&text[pos..]);
            break;
        };
        out.push_str(&text[pos..pos + rel]);
        pos += rel;
    }
    Some(out)
}

/// Fast ASCII equivalent of `Regex::new(r"\s{2,}|[\n\r\t]").replace_all(text, " ")` (DeBERTa-v2/v3).
/// On ASCII, Rust `regex` `\s` matches `b' ' | 0x09..=0x0d`. Single `' '`, `\x0b`, or `\x0c`
/// outside a `\s{2,}` run is preserved verbatim; any `\n`/`\r`/`\t` or `>= 2` `\s` run becomes `" "`.
fn collapse_deberta_ascii_ws(text: &str) -> Option<String> {
    #[inline(always)]
    fn is_ws(b: u8) -> bool {
        matches!(b, b' ' | 0x09..=0x0d)
    }
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut first = None;
    let mut i = 0usize;
    while i < n {
        let b = bytes[i];
        if is_ws(b) && (matches!(b, b'\n' | b'\r' | b'\t') || (i + 1 < n && is_ws(bytes[i + 1]))) {
            first = Some(i);
            break;
        }
        i += 1;
    }
    let start = first?;
    let mut out = String::with_capacity(n);
    out.push_str(&text[..start]);
    let mut copied = start;
    i = start;
    while i < n {
        let b = bytes[i];
        if is_ws(b) {
            let run_start = i;
            let mut j = i + 1;
            while j < n && is_ws(bytes[j]) {
                j += 1;
            }
            if j - run_start >= 2 || matches!(b, b'\n' | b'\r' | b'\t') {
                if run_start > copied {
                    out.push_str(&text[copied..run_start]);
                }
                out.push(' ');
                copied = j;
            }
            i = j;
        } else {
            i += 1;
        }
    }
    if copied < n {
        out.push_str(&text[copied..]);
    }
    Some(out)
}

enum MetaspacePreTok {
    None,
    /// `Split(" ", MergedWithPrevious)` (Gemma 4, Breeze-TTS, Nemotron-3.5, SOV-Transcribe).
    SplitSpaceMergedPrev,
    Metaspace {
        replacement: char,
        prepend: PrependScheme,
        split: bool,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StreamPrepend {
    None,
    /// `[Prepend("▁"), Replace(" ", "▁")]` (Mistral-7B-v0.3 / Mixtral): unconditionally
    /// prepend `'▁'` at the start of every non-empty post-raw segment.
    AlwaysRawSegment,
    /// `Metaspace { replacement: '▁', prepend: First, split: false }` (Nanbeige): prepend `'▁'`
    /// only at document byte 0 when the segment does not already start with `' '` or `'▁'`.
    MetaspaceFirst,
    /// `Metaspace { replacement: '▁', prepend: Always, split: false }`: prepend `'▁'` at the
    /// start of every non-empty post-raw segment unless it already starts with `' '` or `'▁'`.
    MetaspaceAlways,
}

/// Native Metaspace / Replace-space BPE counter for Hugging Face `tokenizer.json`.
pub(crate) struct MetaspaceBpe {
    ascii_ids: [u32; 128],
    /// Copy of `ascii_ids` with `b' '` mapped directly to `sp_id` (`'▁'`) for branchless raw-ASCII lookup.
    ascii_sp_ids: [u32; 128],
    sp_id: u32,
    char_ids: FxHashMap<char, u32>,
    byte_fallback_ids: Option<[u32; 256]>,
    all_utf8_byte_fallback: bool,
    unk_id: Option<u32>,
    fuse_unk: bool,
    /// True when `unk_id` is present, `byte_fallback_ids` is absent, and `unk_id` participates in
    /// zero BPE merges, so maximal runs of missing ASCII bytes decouple surrounding subwords.
    unk_isolated: bool,
    merges: MergeTable,
    /// 128 KiB L2 direct lookup for ASCII pairs `(b0, b1)` -> `(rank, merged_id)` with `b' '` = `'▁'`.
    ascii_sp_pairs: Box<[(u32, u32); ASCII_PAIR_KEYS]>,
    /// 2 KiB L1 bitset: bit `(b0, b1)` is 1 iff some merge output contains `(char(b0), char(b1))`
    /// (with `b' '` representing `'▁'`) or either byte lacks a direct vocab ID.
    /// Any cleared bit is a mathematically proven zero-crossing BPE boundary.
    ascii_cross: [u64; 256],
    verified_single: Option<PieceSet>,
    sp_cross_prev: [bool; 256],
    nl_safe_split: bool,
    simple_replace_space: bool,
    stream_prepend: StreamPrepend,
    added_raw: Option<AddedMatcher>,
    added_normalized: Option<AddedMatcher>,
    /// Space-free normalized added tokens (matched directly on raw text when `simple_replace_space`).
    added_norm_non_space: Option<AddedMatcher>,
    /// Bitmask of pure `▁`-run lengths `2..=63` present as flag-free normalized added tokens.
    added_norm_sp_runs: u64,
    /// Bitmask of pure `\n`-run lengths `1..=63` present as flag-free normalized added tokens.
    added_norm_nl_runs: u64,
    /// True when no remaining raw or normalized Aho-Corasick added token contains `\n`.
    /// Bitmask of pure-space run lengths (`2..=63`) that deterministically collapse to a single
    /// normal BPE token before any `(▁, non-▁)` merge can fire and never merge with neighbors
    /// (`Gemma 4`, `Amazon Ergo`, `Nemotron-3.5-Bolt`, `Harrier`, `Sarvam`, `Granite-311M`, etc.).
    bpe_sp_runs: u64,
    added_no_nl: bool,
    /// No added token crosses the start of an ASCII space run.
    added_space_safe: bool,
    /// No added token literal contains `' '` or mixed `'▁'` (space splits are safe whenever
    /// runtime blocking tokens like `lstrip`/`rstrip` are absent).
    added_space_safe_runtime: bool,
    /// Subset of raw added tokens blocking newline/space parallelism (flags or mixed `\n`),
    /// so models like Granite-311M (`<mask>` `lstrip` + 6,414 safe tokens) still parallelize.
    added_blocking_nl_raw: Option<AddedMatcher>,
    added_blocking_nl_norm: Option<AddedMatcher>,
    /// Max raw byte length of blocking newline/flag added tokens (for streaming tail margin).
    blocking_max_len: usize,
    /// True when any raw added token has `rstrip: true` (disables local raw `\n` fallback under
    /// `AlwaysRawSegment`/`MetaspaceAlways` so long post-token whitespace cannot drop a prepend).
    has_rstrip_raw_added: bool,
    /// True when `norm_steps` is `[Precompiled, Prepend("▁"), Replace(" ", "▁")]` with
    /// `pre_tok == None` and no normalized added tokens (`parakeet-tdt-0.6b-v3`, `cohere-transcribe`).
    precompiled_prepend_replace: bool,
    /// True when `norm_steps` is `[Replace(" " -> "▁")]` followed by `Metaspace('▁', _, split=true)`
    /// with no normalized added tokens (`hs-rerank-1`): `Replace` is redundant before `Metaspace`,
    /// letting raw segments stream zero-copy with full `MergeCache` and ASCII BPE merging.
    metaspace_redundant_replace_space: bool,
    /// True when `norm_steps` is `[Precompiled(delete controls), Strip(right), ReplaceRegex(" {2,}" -> "▁"|" ")]`
    /// followed by `Metaspace('▁', Always, split=true)` with no normalized added tokens (Parakeet,
    /// Canary, Nemotron Speech/ASR), enabling a zero-alloc ASCII word-streaming fast path.
    ascii_asr_metaspace: bool,
    /// True when `Metaspace(replacement='▁', split=true)` can parallel-split at
    /// `printable_ascii | ' ' | printable_ascii` seams (statically, or at runtime when no blocking token matches).
    parallel_metaspace_norm_ok: bool,
    parallel_metaspace_added_static: bool,
    #[cfg(feature = "parallel")]
    parallel_metaspace_blocking_raw: Option<AddedMatcher>,
    added_lstrip_ascii: [bool; 128],
    /// Upper bound on raw UTF-8 source bytes consumed per token when input is byte-bounded and
    /// cannot collapse arbitrary unknown/whitespace runs, enabling O(1) `exceeds_byte_capacity`.
    max_token_bytes: Option<u64>,
    norm_steps: Vec<NormStep>,
    pre_tok: MetaspacePreTok,
}

impl MetaspaceBpe {
    pub(crate) fn try_load(bytes: &[u8]) -> Result<Option<Self>, Error> {
        if let Some(sec) = crate::backends::hf_json::extract_hf_model_sections(bytes)
            && let Some(merges_raw) = sec.merges_raw
            && let Ok(meta) = serde_json::from_slice::<RawTokenizerMeta>(&sec.meta_json)
            && let Some(vocab) = crate::backends::hf_json::parse_fast_vocab(sec.vocab_raw)
            && let Some(chunks) = crate::backends::hf_json::split_merges_chunks(merges_raw)
            && let Some(res) =
                Self::build_from_parts(meta, vocab, MsMergesInput::JsonChunks(chunks))?
        {
            return Ok(res);
        }
        let parsed: RawTokenizer = match deserialize_hf_json(bytes) {
            Ok(p) => p,
            Err(_) => {
                serde_json::from_slice::<serde::de::IgnoredAny>(bytes)
                    .map_err(|e| Error::Artifact(e.to_string()))?;
                return Ok(None);
            }
        };
        let meta = RawTokenizerMeta {
            added_tokens: parsed.added_tokens,
            normalizer: parsed.normalizer,
            pre_tokenizer: parsed.pre_tokenizer,
            model: RawModelMeta {
                kind: parsed.model.kind,
                dropout: parsed.model.dropout,
                unk_token: parsed.model.unk_token,
                continuing_subword_prefix: parsed.model.continuing_subword_prefix,
                end_of_word_suffix: parsed.model.end_of_word_suffix,
                fuse_unk: parsed.model.fuse_unk,
                byte_fallback: parsed.model.byte_fallback,
                ignore_merges: parsed.model.ignore_merges,
            },
        };
        Ok(Self::build_from_parts(
            meta,
            crate::backends::hf_json::FastVocab::from_fx_map(parsed.model.vocab),
            MsMergesInput::Parsed(&parsed.model.merges),
        )?
        .flatten())
    }

    fn build_from_parts<'a>(
        parsed: RawTokenizerMeta,
        vocab: crate::backends::hf_json::FastVocab<'a>,
        merges_input: MsMergesInput<'a>,
    ) -> Result<Option<Option<Self>>, Error> {
        if parsed.model.kind.as_deref().is_some_and(|k| k != "BPE") {
            return Ok(Some(None));
        }
        if parsed.model.ignore_merges.unwrap_or(false)
            || parsed
                .model
                .continuing_subword_prefix
                .as_deref()
                .is_some_and(|s| !s.is_empty())
            || parsed
                .model
                .end_of_word_suffix
                .as_deref()
                .is_some_and(|s| !s.is_empty())
            || parsed.model.dropout.is_some()
        {
            return Ok(Some(None));
        }

        // 1. Parse normalizer steps.
        let mut norm_steps = Vec::new();
        if let Some(ref norm) = parsed.normalizer
            && !parse_norm_steps(norm, &mut norm_steps)?
        {
            return Ok(Some(None));
        }

        // 2. Parse pre-tokenizer (None, Split(" ", MergedWithPrevious), or Metaspace).
        let pre_tok = match parsed.pre_tokenizer {
            None => MetaspacePreTok::None,
            Some(ref pt) => match pt.kind.as_str() {
                "Split" => {
                    // Sarvam exports the same single ASCII space as a regex.
                    let is_space = pt.pattern.as_ref().is_some_and(|p| {
                        matches!(
                            (p.string.as_deref(), p.regex.as_deref()),
                            (Some(" "), None) | (None, Some(" "))
                        )
                    });
                    if is_space
                        && pt.behavior.as_deref() == Some("MergedWithPrevious")
                        && !pt.invert.unwrap_or(false)
                    {
                        MetaspacePreTok::SplitSpaceMergedPrev
                    } else {
                        return Ok(Some(None));
                    }
                }
                "Metaspace" => {
                    let replacement = pt
                        .replacement
                        .as_deref()
                        .and_then(|s| s.chars().next())
                        .unwrap_or('▁');
                    let Some(prepend) =
                        PrependScheme::parse(pt.prepend_scheme.as_deref(), pt.add_prefix_space)
                    else {
                        return Ok(Some(None));
                    };
                    MetaspacePreTok::Metaspace {
                        replacement,
                        prepend,
                        split: pt.split.unwrap_or(true),
                    }
                }
                _ => return Ok(Some(None)),
            },
        };

        // 3. Added tokens.
        let mut raw_entries = Vec::new();
        let mut norm_owned: Vec<(Cow<'_, str>, AddedFlags)> = Vec::new();
        for at in &parsed.added_tokens {
            if at.content.is_empty() {
                return Ok(Some(None));
            }
            let fl = AddedFlags {
                single_word: at.single_word,
                lstrip: at.lstrip,
                rstrip: at.rstrip,
            };
            if at.is_normalized() {
                let normed = apply_norm_steps(&norm_steps, &at.content);
                if normed.is_empty() {
                    return Ok(Some(None));
                }
                norm_owned.push((normed, fl));
            } else {
                raw_entries.push((at.content.as_str(), fl));
            }
        }
        let norm_entries: Vec<(&str, AddedFlags)> =
            norm_owned.iter().map(|(s, fl)| (s.as_ref(), *fl)).collect();
        let added_raw = AddedMatcher::build(&raw_entries)?;
        let added_normalized = AddedMatcher::build(&norm_entries)?;
        // Pure flag-free `\n`-runs and pure `▁`-runs cannot cross `\n | non-\n` or
        // `non-space/non-▁ | ' '` parallel cuts (verified in `find_safe_metaspace_splits` and
        // `find_stream_flush_cut`). This unlocks intra-document parallelism on Gemma-3/Sarvam/
        // Harrier/Breeze-TTS models whose `\n` and `▁` runs are registered with `normalized=false`.
        let is_raw_nl_blocking = |lit: &str, fl: AddedFlags| -> bool {
            fl.lstrip
                || fl.rstrip
                || (lit.contains('\n') && (fl.single_word || !lit.bytes().all(|b| b == b'\n')))
        };
        let raw_has_nl = raw_entries
            .iter()
            .any(|&(lit, fl)| is_raw_nl_blocking(lit, fl));
        let raw_has_sp_lit = raw_entries.iter().any(|(lit, fl)| {
            lit.contains(' ')
                || (lit.contains('▁') && (fl.single_word || !lit.chars().all(|c| c == '▁')))
        });
        let raw_has_sp = raw_has_sp_lit || raw_entries.iter().any(|(_, fl)| fl.lstrip || fl.rstrip);
        let added_blocking_nl_raw = if raw_has_nl {
            let blocking: Vec<(&str, AddedFlags)> = raw_entries
                .iter()
                .copied()
                .filter(|&(lit, fl)| is_raw_nl_blocking(lit, fl))
                .collect();
            AddedMatcher::build(&blocking)?
        } else {
            None
        };
        let is_norm_nl_blocking = |lit: &str, fl: AddedFlags| -> bool {
            fl.lstrip
                || fl.rstrip
                || fl.single_word
                || (lit.contains('\n') && !lit.bytes().all(|b| b == b'\n'))
        };
        let added_blocking_nl_norm = {
            let blocking: Vec<(&str, AddedFlags)> = norm_entries
                .iter()
                .copied()
                .filter(|&(lit, fl)| is_norm_nl_blocking(lit, fl))
                .collect();
            AddedMatcher::build(&blocking)?
        };
        let blocking_max_len = raw_entries
            .iter()
            .filter(|&&(lit, fl)| is_raw_nl_blocking(lit, fl))
            .chain(
                norm_entries
                    .iter()
                    .filter(|&&(lit, fl)| is_norm_nl_blocking(lit, fl)),
            )
            .map(|&(lit, _)| lit.len())
            .max()
            .unwrap_or(0);
        let has_rstrip_raw_added = raw_entries.iter().any(|(_, fl)| fl.rstrip);
        let mut can_stream_norm = true;
        let mut norm_non_space = Vec::new();
        let mut added_norm_sp_runs = 0u64;
        let mut added_norm_nl_runs = 0u64;
        let mut norm_other_has_nl = false;
        for &(lit, fl) in &norm_entries {
            if fl.single_word || fl.lstrip || fl.rstrip {
                can_stream_norm = false;
                break;
            }
            if lit.bytes().all(|b| b == b'\n') && (1..=63).contains(&lit.len()) {
                added_norm_nl_runs |= 1u64 << lit.len();
            } else if !lit.contains(' ') && !lit.contains('▁') {
                if lit.contains('\n') {
                    norm_other_has_nl = true;
                }
                norm_non_space.push((lit, fl));
            } else if lit.chars().all(|c| c == '▁') {
                let count = lit.len() / 3;
                if (2..=63).contains(&count) {
                    added_norm_sp_runs |= 1u64 << count;
                } else {
                    can_stream_norm = false;
                    break;
                }
            } else {
                can_stream_norm = false;
                break;
            }
        }
        // If another non-space added token mixes '\n' with other chars, keep '\n' runs in Aho-Corasick.
        if can_stream_norm && norm_other_has_nl && added_norm_nl_runs != 0 {
            added_norm_nl_runs = 0;
            norm_non_space.clear();
            for &(lit, fl) in &norm_entries {
                if !lit.contains(' ') && !lit.contains('▁') {
                    norm_non_space.push((lit, fl));
                }
            }
        }
        let added_norm_non_space = if can_stream_norm {
            AddedMatcher::build(&norm_non_space)?
        } else {
            None
        };
        let added_no_nl = !raw_has_nl && !norm_other_has_nl;
        // The only normalized tokens containing spaces under can_stream_norm are
        // pure ▁ runs. A cut before the first space preserves each run intact.
        let added_space_safe = !raw_has_sp && can_stream_norm;
        let added_space_safe_runtime = !raw_has_sp_lit && can_stream_norm;

        // 4. Single-char vocab lookup + optional <0xXX> byte fallback table.
        if vocab.iter().any(|(_, id)| id == NONE) {
            return Err(Error::Artifact(
                "tokenizer vocabulary ID u32::MAX is reserved".into(),
            ));
        }
        let mut ascii_ids = [NONE; 128];
        let mut char_ids = FxHashMap::with_capacity_and_hasher(vocab.len() / 8, Default::default());
        for (piece, id) in vocab.iter() {
            let mut chars = piece.chars();
            if let Some(ch) = chars.next()
                && chars.next().is_none()
            {
                if (ch as u32) < 128 {
                    ascii_ids[ch as usize] = id;
                } else {
                    char_ids.insert(ch, id);
                }
            }
        }

        let unk_token_str = parsed.model.unk_token.as_deref().filter(|s| !s.is_empty());
        let unk_id = unk_token_str.and_then(|u| vocab.get(u));
        if unk_token_str.is_some() && unk_id.is_none() {
            return Ok(Some(None));
        }
        let fuse_unk = parsed.model.fuse_unk.unwrap_or(false);

        let byte_fallback_ids = if parsed.model.byte_fallback.unwrap_or(false) {
            let mut ids = [NONE; 256];
            let mut any_present = false;
            let mut all_valid_utf8_present = true;
            for (b, slot) in ids.iter_mut().enumerate() {
                let key = format!("<0x{b:02X}>");
                if let Some(id) = vocab.get(key.as_str()) {
                    *slot = id;
                    any_present = true;
                } else if b != 0xC0 && b != 0xC1 && b < 0xF5 {
                    // Bytes 0xC0, 0xC1, and 0xF5..=0xFF can never appear in valid UTF-8 (`&str`).
                    all_valid_utf8_present = false;
                }
            }
            if !all_valid_utf8_present && unk_id.is_none() {
                return Ok(Some(None));
            }
            any_present.then_some(ids)
        } else {
            None
        };

        // 5. Build MergeTable and compute exact zero-crossing ▁, \n, and ASCII-pair boundary tables.
        let sp_id = char_ids.get(&'▁').copied().unwrap_or(NONE);
        let mut ascii_sp_ids = ascii_ids;
        ascii_sp_ids[b' ' as usize] = sp_id;
        let mut ascii_cross = [0u64; 256];
        for (c, &id) in ascii_sp_ids.iter().enumerate() {
            if id == NONE {
                // Unknown/fallback ASCII byte cannot safely anchor a zero-crossing cut.
                ascii_cross[c << 1] = u64::MAX;
                ascii_cross[(c << 1) | 1] = u64::MAX;
                let hi = c >> 6;
                let bit = 1u64 << (c & 63);
                for prev in 0..128usize {
                    ascii_cross[(prev << 1) | hi] |= bit;
                }
            }
        }
        // Keep `ascii_cross` computed strictly from direct vocab IDs (`ascii_ids` + `sp_id`) so
        // byte-fallback merges (`<0xNN>`) never produce false zero-crossing cuts; then populate
        // single-byte ASCII fallback IDs into `ascii_sp_ids` so `count_ascii_raw_n` and
        // `merge_heap_ascii_sp_u8_count` cover code punctuation on ASR/byte-fallback models too.
        if let Some(ref bf) = byte_fallback_ids {
            for (b, slot) in ascii_sp_ids.iter_mut().enumerate() {
                if b != b' ' as usize && *slot == NONE && bf[b] != NONE {
                    *slot = bf[b];
                }
            }
        }
        let has_nl_fallback = byte_fallback_ids
            .as_ref()
            .is_some_and(|bf| bf[b'\n' as usize] != NONE);
        struct ResolvedSlice {
            raw_count: usize,
            entries: Vec<(u32, u32, u32, u32)>,
            ascii_cross: [u64; 256],
            sp_cross_prev: [bool; 256],
            nl_isolated: bool,
            has_sp2_mixed: bool,
            max_pure_sp_rank: Option<u32>,
            min_mixed_sp_rank: u32,
        }
        let is_pure_sp = |s: &str| -> bool {
            let b = s.as_bytes();
            !b.is_empty()
                && b.len().is_multiple_of(3)
                && b.as_chunks::<3>().0.iter().all(|c| c == SP_BYTES)
        };
        let resolve_one = |rel_rank: usize,
                           left: &str,
                           right: &str,
                           concat: &mut String,
                           local_entries: &mut Vec<(u32, u32, u32, u32)>,
                           local_cross: &mut [u64; 256],
                           local_sp: &mut [bool; 256],
                           local_nl: &mut bool,
                           local_sp2_mixed: &mut bool,
                           local_max_pure_sp: &mut Option<u32>,
                           local_min_mixed_sp: &mut u32| {
            let Some(left_id) = vocab.get(left) else {
                return;
            };
            let Some(right_id) = vocab.get(right) else {
                return;
            };
            let Some(merged_id) = vocab.get_concat(left, right) else {
                return;
            };
            let rank = rel_rank as u32;
            let l_pure = is_pure_sp(left);
            let r_pure = is_pure_sp(right);
            if l_pure && r_pure {
                *local_max_pure_sp = Some(local_max_pure_sp.map_or(rank, |m| m.max(rank)));
            } else if l_pure || r_pure {
                *local_min_mixed_sp = (*local_min_mixed_sp).min(rank);
            }
            // Scan `left` and `right` directly without copying into `concat` unless a rare
            // interior `▁` (in `right`, or after byte 0 in `left`) or `<0x0A>` needs prefix context.
            let lb = left.as_bytes();
            let rb = right.as_bytes();
            let mut prev_mapped: u8 = 0xFF;
            let mut has_nl = false;
            let mut has_non_nl = false;
            let mut has_lt = false;
            let mut need_sp_prefix_check = false;
            for (part_idx, part) in [lb, rb].into_iter().enumerate() {
                let mut pos = 0usize;
                let plen = part.len();
                while pos < plen {
                    let b = part[pos];
                    if b < 128 {
                        if b == b'\n' {
                            has_nl = true;
                        } else {
                            has_non_nl = true;
                            if b == b'<' {
                                has_lt = true;
                            }
                        }
                        let cur = if b != b' ' { b } else { 0xFF };
                        if prev_mapped != 0xFF && cur != 0xFF {
                            local_cross[((prev_mapped as usize) << 1) | ((cur as usize) >> 6)] |=
                                1u64 << (cur & 63);
                        }
                        prev_mapped = cur;
                        pos += 1;
                    } else if b == SP_BYTES[0]
                        && pos + 3 <= plen
                        && part[pos + 1] == SP_BYTES[1]
                        && part[pos + 2] == SP_BYTES[2]
                    {
                        has_non_nl = true;
                        if prev_mapped != 0xFF {
                            local_cross[((prev_mapped as usize) << 1) | ((b' ' as usize) >> 6)] |=
                                1u64 << (b' ' & 63);
                            if prev_mapped == b' ' && !(l_pure && r_pure) {
                                *local_sp2_mixed = true;
                            }
                        }
                        if part_idx > 0 || pos >= 1 {
                            need_sp_prefix_check = true;
                        }
                        prev_mapped = b' ';
                        pos += 3;
                    } else {
                        has_non_nl = true;
                        prev_mapped = 0xFF;
                        pos += match b {
                            0x80..=0xDF => 2,
                            0xE0..=0xEF => 3,
                            _ => 4,
                        };
                    }
                }
            }
            if need_sp_prefix_check || (*local_nl && has_nl_fallback && has_lt) {
                concat.clear();
                concat.push_str(left);
                concat.push_str(right);
                let cbytes = concat.as_bytes();
                let clen = cbytes.len();
                if need_sp_prefix_check {
                    let mut pos = 0usize;
                    while pos < clen {
                        let b = cbytes[pos];
                        if b < 128 {
                            pos += 1;
                        } else if b == SP_BYTES[0]
                            && pos + 3 <= clen
                            && cbytes[pos + 1] == SP_BYTES[1]
                            && cbytes[pos + 2] == SP_BYTES[2]
                        {
                            if pos >= 1 && (pos < 3 || &cbytes[pos - 3..pos] != SP_BYTES) {
                                local_sp[cbytes[pos - 1] as usize] = true;
                                if let Some(ref bf) = byte_fallback_ids
                                    && pos >= 6
                                    && let Some(fb) = decode_byte_fallback(&cbytes[pos - 6..pos])
                                    && bf[fb as usize] != NONE
                                {
                                    local_sp[fb as usize] = true;
                                }
                                if let Some(unk) = unk_token_str
                                    && cbytes[..pos].ends_with(unk.as_bytes())
                                {
                                    *local_sp = [true; 256];
                                }
                            }
                            pos += 3;
                        } else {
                            pos += match b {
                                0x80..=0xDF => 2,
                                0xE0..=0xEF => 3,
                                _ => 4,
                            };
                        }
                    }
                }
                if *local_nl
                    && has_nl_fallback
                    && has_lt
                    && concat.contains("<0x0A>")
                    && !concat.replace("<0x0A>", "").is_empty()
                {
                    *local_nl = false;
                }
            }
            if *local_nl && has_nl && has_non_nl {
                *local_nl = false;
            }
            local_entries.push((left_id, right_id, rank, merged_id));
        };

        let resolved_chunks: Vec<ResolvedSlice> = match merges_input {
            MsMergesInput::JsonChunks(chunks) => {
                let run_chunk =
                    |chunk: &crate::backends::hf_json::MergeChunk<'_>| -> Option<ResolvedSlice> {
                        let mut local_entries = Vec::with_capacity(chunk.estimated_entries());
                        let mut local_cross = [0u64; 256];
                        let mut local_sp = [false; 256];
                        let mut local_nl = true;
                        let mut local_sp2_mixed = false;
                        let mut local_max_pure_sp: Option<u32> = None;
                        let mut local_min_mixed_sp = u32::MAX;
                        let mut concat = String::with_capacity(64);
                        let raw_count = chunk.for_each_pair(|rel_rank, left, right| {
                            resolve_one(
                                rel_rank,
                                left,
                                right,
                                &mut concat,
                                &mut local_entries,
                                &mut local_cross,
                                &mut local_sp,
                                &mut local_nl,
                                &mut local_sp2_mixed,
                                &mut local_max_pure_sp,
                                &mut local_min_mixed_sp,
                            );
                            true
                        })?;
                        Some(ResolvedSlice {
                            raw_count,
                            entries: local_entries,
                            ascii_cross: local_cross,
                            sp_cross_prev: local_sp,
                            nl_isolated: local_nl,
                            has_sp2_mixed: local_sp2_mixed,
                            max_pure_sp_rank: local_max_pure_sp,
                            min_mixed_sp_rank: local_min_mixed_sp,
                        })
                    };
                #[cfg(feature = "parallel")]
                let res: Option<Vec<ResolvedSlice>> = if chunks.len() >= 2 {
                    use rayon::prelude::*;
                    chunks.par_iter().map(run_chunk).collect()
                } else {
                    chunks.iter().map(run_chunk).collect()
                };
                #[cfg(not(feature = "parallel"))]
                let res: Option<Vec<ResolvedSlice>> = chunks.iter().map(run_chunk).collect();
                let Some(res) = res else {
                    return Ok(None);
                };
                res
            }
            MsMergesInput::Parsed(raw_merges) => {
                let mut local_entries = Vec::with_capacity(raw_merges.len());
                let mut local_cross = [0u64; 256];
                let mut local_sp = [false; 256];
                let mut local_nl = true;
                let mut local_sp2_mixed = false;
                let mut local_max_pure_sp: Option<u32> = None;
                let mut local_min_mixed_sp = u32::MAX;
                let mut concat = String::with_capacity(64);
                for (i, entry) in raw_merges.iter().enumerate() {
                    let Some((left, right)) = entry.as_pair() else {
                        return Ok(Some(None));
                    };
                    resolve_one(
                        i,
                        left,
                        right,
                        &mut concat,
                        &mut local_entries,
                        &mut local_cross,
                        &mut local_sp,
                        &mut local_nl,
                        &mut local_sp2_mixed,
                        &mut local_max_pure_sp,
                        &mut local_min_mixed_sp,
                    );
                }
                vec![ResolvedSlice {
                    raw_count: raw_merges.len(),
                    entries: local_entries,
                    ascii_cross: local_cross,
                    sp_cross_prev: local_sp,
                    nl_isolated: local_nl,
                    has_sp2_mixed: local_sp2_mixed,
                    max_pure_sp_rank: local_max_pure_sp,
                    min_mixed_sp_rank: local_min_mixed_sp,
                }]
            }
        };

        let total_raw: usize = resolved_chunks.iter().map(|c| c.raw_count).sum();
        if u32::try_from(total_raw).is_err() {
            return Err(Error::Artifact("BPE merges exceed u32".into()));
        }
        let mut bases = Vec::with_capacity(resolved_chunks.len());
        let mut running_base = 0u32;
        let mut total_resolved = 0usize;
        let mut sp_cross_prev = [false; 256];
        let mut nl_isolated = true;
        let mut has_sp2_mixed = false;
        let mut max_pure_sp: Option<u32> = None;
        let mut min_mixed_sp = u32::MAX;
        let mut unk_in_merge = false;
        for chunk in &resolved_chunks {
            bases.push(running_base);
            total_resolved += chunk.entries.len();
            if let Some(uid) = unk_id
                && !unk_in_merge
                && chunk
                    .entries
                    .iter()
                    .any(|&(l, r, _, m)| l == uid || r == uid || m == uid)
            {
                unk_in_merge = true;
            }
            for (dst, &src) in ascii_cross.iter_mut().zip(chunk.ascii_cross.iter()) {
                *dst |= src;
            }
            for (dst, &src) in sp_cross_prev.iter_mut().zip(chunk.sp_cross_prev.iter()) {
                *dst |= src;
            }
            nl_isolated &= chunk.nl_isolated;
            has_sp2_mixed |= chunk.has_sp2_mixed;
            if let Some(r) = chunk.max_pure_sp_rank {
                let global_r = running_base + r;
                max_pure_sp = Some(max_pure_sp.map_or(global_r, |m| m.max(global_r)));
            }
            if chunk.min_mixed_sp_rank != u32::MAX {
                min_mixed_sp = min_mixed_sp.min(running_base + chunk.min_mixed_sp_rank);
            }
            running_base = running_base.wrapping_add(chunk.raw_count as u32);
        }
        let sp_runs_dominant = !has_sp2_mixed && max_pure_sp.is_some_and(|r| r < min_mixed_sp);
        let chunk_refs: Vec<(&[MergeEntry], u32)> = resolved_chunks
            .iter()
            .zip(bases.iter().copied())
            .map(|(c, base)| (c.entries.as_slice(), base))
            .collect();
        let merges = MergeTable::build_from_chunks(total_resolved, &chunk_refs)?;
        let merge_tree = merges.verify_merge_tree(
            vocab.len(),
            vocab.iter().map(|(_, id)| id),
            ascii_ids
                .iter()
                .copied()
                .filter(|&id| id != NONE)
                .chain(char_ids.values().copied()),
            &chunk_refs,
        );
        // Fallback when `merge_tree` is unavailable (non-dense or duplicate vocab IDs): track
        // which dense vocab IDs appear as any merge output to skip unmerged tokens.
        let has_merge_output: Option<Vec<bool>> = if merge_tree.is_none() {
            let cap = vocab.len().saturating_mul(2).max(4096);
            let mut flags = vec![false; cap];
            for &(entries, _) in &chunk_refs {
                for &(_, _, _, mid) in entries {
                    if let Some(slot) = flags.get_mut(mid as usize) {
                        *slot = true;
                    }
                }
            }
            Some(flags)
        } else {
            None
        };

        // Only safe to split on ▁ when ▁ itself is in vocab (never unknown).
        if sp_id == NONE {
            sp_cross_prev = [true; 256];
        }
        let nl_safe_split = nl_isolated
            && (ascii_ids[b'\n' as usize] != NONE
                || byte_fallback_ids
                    .as_ref()
                    .is_some_and(|bf| bf[b'\n' as usize] != NONE));
        // When `\n` is isolated via `<0x0A>` byte-fallback (`ascii_ids['\n'] == NONE`),
        // preserve zero-crossing splits between `\n` and non-`\n` known ASCII bytes.
        if nl_safe_split && ascii_ids[b'\n' as usize] == NONE {
            let nl = b'\n' as usize;
            let nl_hi = nl >> 6;
            let nl_bit = 1u64 << (nl & 63);
            for (c, &id) in ascii_ids.iter().enumerate() {
                let direct_id = if c == b' ' as usize { sp_id } else { id };
                if c != nl && direct_id != NONE {
                    ascii_cross[(c << 1) | nl_hi] &= !nl_bit;
                    ascii_cross[(nl << 1) | (c >> 6)] &= !(1u64 << (c & 63));
                }
            }
        }
        let plain_replace_space = can_stream_norm
            && matches!(
                pre_tok,
                MetaspacePreTok::None | MetaspacePreTok::SplitSpaceMergedPrev
            )
            && matches!(
                norm_steps.as_slice(),
                [NormStep::ReplaceString { from, to }] if from == " " && to == "▁"
            );
        let prepend_raw_segment = !plain_replace_space
            && added_normalized.is_none()
            && sp_id != NONE
            && matches!(pre_tok, MetaspacePreTok::None)
            && matches!(
                norm_steps.as_slice(),
                [NormStep::Prepend(p), NormStep::ReplaceString { from, to }]
                    if p == "▁" && from == " " && to == "▁"
            );
        let metaspace_unsplit_prepend = if !plain_replace_space
            && !prepend_raw_segment
            && can_stream_norm
            && norm_steps.is_empty()
            && added_norm_sp_runs == 0
            && added_norm_nl_runs == 0
            && sp_id != NONE
            && let MetaspacePreTok::Metaspace {
                replacement: '▁',
                prepend,
                split: false,
            } = pre_tok
        {
            Some(match prepend {
                PrependScheme::Never => StreamPrepend::None,
                PrependScheme::First => StreamPrepend::MetaspaceFirst,
                PrependScheme::Always => StreamPrepend::MetaspaceAlways,
            })
        } else {
            None
        };
        let simple_replace_space =
            plain_replace_space || prepend_raw_segment || metaspace_unsplit_prepend.is_some();
        let precompiled_prepend_replace = !simple_replace_space
            && added_normalized.is_none()
            && sp_id != NONE
            && matches!(pre_tok, MetaspacePreTok::None)
            && matches!(
                norm_steps.as_slice(),
                [
                    NormStep::Precompiled(_),
                    NormStep::Prepend(p),
                    NormStep::ReplaceString { from, to }
                ] if p == "▁" && from == " " && to == "▁"
            );
        let metaspace_redundant_replace_space = !simple_replace_space
            && added_normalized.is_none()
            && sp_id != NONE
            && matches!(
                pre_tok,
                MetaspacePreTok::Metaspace {
                    replacement: '▁',
                    split: true,
                    ..
                }
            )
            && matches!(
                norm_steps.as_slice(),
                [NormStep::ReplaceString { from, to }] if from == " " && to == "▁"
            );
        let ascii_asr_metaspace = !simple_replace_space
            && !metaspace_redundant_replace_space
            && added_normalized.is_none()
            && sp_id != NONE
            && matches!(
                pre_tok,
                MetaspacePreTok::Metaspace {
                    replacement: '▁',
                    prepend: PrependScheme::Always,
                    split: true,
                }
            )
            && matches!(
                norm_steps.as_slice(),
                [
                    NormStep::Precompiled(cm),
                    NormStep::Strip {
                        left: false,
                        right: true,
                    },
                    NormStep::ReplaceRegex { regex, to },
                ] if cm.is_ascii_ws_to_space()
                    && regex.as_str() == " {2,}"
                    && (to == "▁" || to == " ")
            );
        let stream_prepend = if prepend_raw_segment || precompiled_prepend_replace {
            StreamPrepend::AlwaysRawSegment
        } else {
            metaspace_unsplit_prepend.unwrap_or(StreamPrepend::None)
        };
        let index_raw_spaces = simple_replace_space
            || precompiled_prepend_replace
            || (sp_id != NONE
                && matches!(
                    pre_tok,
                    MetaspacePreTok::Metaspace {
                        replacement: '▁',
                        split: true,
                        ..
                    }
                ));
        let is_ms_blocking = |s: &str, fl: AddedFlags| -> bool {
            fl.rstrip
                || fl.single_word
                || s.contains(' ')
                || (s.contains('▁') && !s.chars().all(|c| c == '▁'))
                || (s.contains('\n') && !s.bytes().all(|b| b == b'\n'))
        };
        let (parallel_metaspace_norm_ok, parallel_metaspace_added_static, added_lstrip_ascii) = {
            let mut lstrip_ascii = [false; 128];
            let mut has_non_ascii_lstrip = false;
            for (s, fl) in raw_entries.iter().chain(norm_entries.iter()) {
                if fl.lstrip
                    && let Some(&b) = s.as_bytes().first()
                {
                    if b < 128 {
                        lstrip_ascii[b as usize] = true;
                    } else {
                        has_non_ascii_lstrip = true;
                    }
                }
            }
            let added_static = raw_entries
                .iter()
                .chain(norm_entries.iter())
                .all(|&(s, fl)| !is_ms_blocking(s, fl));
            let norm_ok = sp_id != NONE
                && matches!(
                    pre_tok,
                    MetaspacePreTok::Metaspace {
                        replacement: '▁',
                        split: true,
                        ..
                    }
                )
                && norm_steps.iter().all(|s| match s {
                    NormStep::Prepend(_) => false,
                    NormStep::Nfc => true,
                    NormStep::Strip { left, .. } => !left,
                    NormStep::ReplaceString { from, to } => {
                        (from == " " && to == "▁")
                            || (!from.contains(' ')
                                && !to.is_empty()
                                && !to.contains(' ')
                                && !to.contains('▁')
                                && !to.chars().any(char::is_whitespace))
                    }
                    NormStep::ReplaceRegex { regex, to } => {
                        (matches!(regex.as_str(), " {2,}" | r"\s{2,}|[\n\r\t]") && to == " ")
                            || (regex.as_str() == " {2,}" && to == "▁")
                    }
                    NormStep::Precompiled(map) => {
                        map.printable_ascii_space_split_safe(&lstrip_ascii, has_non_ascii_lstrip)
                    }
                });
            (norm_ok, added_static, lstrip_ascii)
        };
        #[cfg(feature = "parallel")]
        let parallel_metaspace_blocking_raw =
            if !parallel_metaspace_added_static && norm_entries.is_empty() {
                let blocking: Vec<(&str, AddedFlags)> = raw_entries
                    .iter()
                    .copied()
                    .filter(|&(s, fl)| is_ms_blocking(s, fl))
                    .collect();
                AddedMatcher::build(&blocking)?
            } else {
                None
            };
        let all_utf8_byte_fallback = byte_fallback_ids.as_ref().is_some_and(|bf| {
            bf.iter()
                .enumerate()
                .all(|(b, &id)| id != NONE || b == 0xC0 || b == 0xC1 || b >= 0xF5)
        });
        let has_strip_added = raw_entries
            .iter()
            .chain(norm_entries.iter())
            .any(|(_, fl)| fl.lstrip || fl.rstrip);
        let max_token_bytes = if simple_replace_space
            && stream_prepend == StreamPrepend::None
            && sp_id != NONE
            && !has_strip_added
            && (all_utf8_byte_fallback || (unk_id.is_some() && !fuse_unk))
        {
            // Literal `'▁'` is 3 UTF-8 bytes (>= 1-byte `' '`), so `k.len()` upper-bounds raw bytes.
            // Without complete UTF-8 byte fallback, an unfused `<unk>` token can cover any 4-byte scalar.
            let max_vocab = vocab.iter().map(|(k, _)| k.len() as u64).max().unwrap_or(1);
            let max_added = raw_entries
                .iter()
                .chain(norm_entries.iter())
                .map(|(s, _)| s.len() as u64)
                .max()
                .unwrap_or(0);
            let unk_min = if all_utf8_byte_fallback { 1 } else { 4 };
            Some(max_vocab.max(max_added).max(unk_min))
        } else {
            None
        };

        let mut ascii_sp_pairs: Box<[(u32, u32); ASCII_PAIR_KEYS]> =
            vec![(NONE, 0u32); ASCII_PAIR_KEYS]
                .into_boxed_slice()
                .try_into()
                .expect("fixed ASCII pair table length");
        {
            let pairs_ref: &mut [(u32, u32); ASCII_PAIR_KEYS] = &mut ascii_sp_pairs;
            for (b0, &id0) in ascii_sp_ids.iter().enumerate() {
                if id0 == NONE {
                    continue;
                }
                let row = b0 << 7;
                for (b1, &id1) in ascii_sp_ids.iter().enumerate() {
                    if id1 != NONE
                        && let Some(entry) = merges.get(id0, id1)
                    {
                        pairs_ref[row | b1] = entry;
                    }
                }
            }
        }

        let unk_isolated = unk_id.is_some() && byte_fallback_ids.is_none() && !unk_in_merge;
        let mut model = Self {
            ascii_ids,
            ascii_sp_ids,
            sp_id,
            char_ids,
            byte_fallback_ids,
            all_utf8_byte_fallback,
            unk_id,
            fuse_unk,
            unk_isolated,
            merges,
            ascii_sp_pairs,
            ascii_cross,
            verified_single: None,
            sp_cross_prev,
            nl_safe_split,
            simple_replace_space,
            stream_prepend,
            added_raw,
            added_normalized,
            added_norm_non_space,
            added_norm_sp_runs: if can_stream_norm {
                added_norm_sp_runs
            } else {
                0
            },
            added_norm_nl_runs: if can_stream_norm {
                added_norm_nl_runs
            } else {
                0
            },
            bpe_sp_runs: 0,
            added_no_nl,
            added_space_safe,
            added_space_safe_runtime,
            added_blocking_nl_raw,
            added_blocking_nl_norm,
            blocking_max_len,
            has_rstrip_raw_added,
            precompiled_prepend_replace,
            metaspace_redundant_replace_space,
            ascii_asr_metaspace,
            parallel_metaspace_norm_ok,
            parallel_metaspace_added_static,
            #[cfg(feature = "parallel")]
            parallel_metaspace_blocking_raw,
            added_lstrip_ascii,
            max_token_bytes,
            norm_steps,
            pre_tok,
        };
        if sp_runs_dominant
            && simple_replace_space
            && stream_prepend == StreamPrepend::None
            && sp_id != NONE
        {
            let mut sp_buf = String::with_capacity(63 * 3);
            let mut mask = 0u64;
            for k in 1..=63usize {
                sp_buf.push('▁');
                if k >= 2 && model.count_bpe_chunk_uncached(&sp_buf, false, false) == 1 {
                    mask |= 1u64 << k;
                }
            }
            model.bpe_sp_runs = mask;
        }
        // Check raw (space-unescaped) byte length so multi-space indentation tokens such as
        // Gemma 4's `▁`×11..31 (33..93 UTF-8 bytes, 11..31 raw bytes) are indexed in `verified_single`.
        // When `simple_replace_space` is true, every hot lookup probes raw space-unescaped bytes
        // (`count_raw_chunk_ex` / `push_raw_chunk_spans`) and never `count_bpe_chunk`, so we only
        // index raw space-unescaped forms (halving `verified_single` RAM and load inserts).
        let raw_only_verified = simple_replace_space;
        let skip_ascii_pair_verified = raw_only_verified && stream_prepend == StreamPrepend::None;
        let qualifies_verified = |k: &str| -> bool {
            let len = k.len();
            if len < 2 {
                return false;
            }
            if raw_only_verified && k.contains(' ') {
                return false;
            }
            if skip_ascii_pair_verified {
                let b = k.as_bytes();
                if len == 2
                    && (b[0] | b[1]) < 128
                    && model.ascii_ids[b[0] as usize] != NONE
                    && model.ascii_ids[b[1] as usize] != NONE
                {
                    return false;
                }
                if len == 3 && b == SP_BYTES && model.sp_id != NONE {
                    return false;
                }
                if len == 4
                    && &b[..3] == SP_BYTES
                    && b[3] < 128
                    && model.sp_id != NONE
                    && model.ascii_ids[b[3] as usize] != NONE
                {
                    return false;
                }
            }
            if len <= VERIFIED_SINGLE_MAX_BYTES {
                return true;
            }
            if !index_raw_spaces || len > VERIFIED_SINGLE_MAX_BYTES * 3 {
                return false;
            }
            let b = k.as_bytes();
            let mut sp_count = 0usize;
            let mut i = 0usize;
            while i + 3 <= b.len() {
                if &b[i..i + 3] == SP_BYTES {
                    sp_count += 1;
                    i += 3;
                } else {
                    i += 1;
                }
            }
            let raw_len = len - 2 * sp_count;
            (2..=VERIFIED_SINGLE_MAX_BYTES).contains(&raw_len)
        };
        let lookup_char_id = |ch: char| -> u32 {
            if (ch as u32) < 128 {
                model.ascii_ids[ch as usize]
            } else if ch == '▁' {
                model.sp_id
            } else {
                model.char_ids.get(&ch).copied().unwrap_or(NONE)
            }
        };
        let ascii_sp_key = |ch: char| -> Option<usize> {
            if ch == '▁' {
                Some(b' ' as usize)
            } else if (ch as u32) < 128 && ch != ' ' {
                Some(ch as usize)
            } else {
                None
            }
        };
        let is_verified_single = |key: &str| -> bool {
            let mut chars = key.chars();
            let Some(c0) = chars.next() else {
                return false;
            };
            let Some(c1) = chars.next() else {
                // Every single-scalar vocab key is in `ascii_ids` / `char_ids` (including `sp_id`).
                return true;
            };
            let Some(c2) = chars.next() else {
                let id0 = lookup_char_id(c0);
                if id0 != NONE {
                    let id1 = lookup_char_id(c1);
                    if id1 != NONE {
                        return model.merges.get(id0, id1).is_some();
                    }
                }
                return model.count_bpe_chunk_uncached(key, false, false) == 1;
            };
            if chars.next().is_none() {
                let id0 = lookup_char_id(c0);
                if id0 != NONE {
                    let id1 = lookup_char_id(c1);
                    if id1 != NONE {
                        let id2 = lookup_char_id(c2);
                        if id2 != NONE {
                            let m0 = match (ascii_sp_key(c0), ascii_sp_key(c1)) {
                                (Some(a), Some(b)) => {
                                    let e = model.ascii_sp_pairs[(a << 7) | b];
                                    (e.0 != NONE).then_some(e)
                                }
                                _ => model.merges.get(id0, id1),
                            };
                            let m1 = match (ascii_sp_key(c1), ascii_sp_key(c2)) {
                                (Some(a), Some(b)) => {
                                    let e = model.ascii_sp_pairs[(a << 7) | b];
                                    (e.0 != NONE).then_some(e)
                                }
                                _ => model.merges.get(id1, id2),
                            };
                            return match (m0, m1) {
                                (None, None) => false,
                                (Some((_, mid0)), None) => model.merges.get(mid0, id2).is_some(),
                                (None, Some((_, mid1))) => model.merges.get(id0, mid1).is_some(),
                                (Some((r0, mid0)), Some((r1, mid1))) => {
                                    if r0 <= r1 {
                                        model.merges.get(mid0, id2).is_some()
                                    } else {
                                        model.merges.get(id0, mid1).is_some()
                                    }
                                }
                            };
                        }
                    }
                }
            }
            model.count_bpe_chunk_uncached(key, false, false) == 1
        };
        let all_chars_direct = |key: &str| -> bool {
            key.chars().all(|ch| {
                if (ch as u32) < 128 {
                    model.ascii_ids[ch as usize] != NONE
                } else {
                    model.char_ids.contains_key(&ch)
                }
            })
        };
        let dual_entries = index_raw_spaces && !raw_only_verified;
        let verified_with_id: Vec<(u32, &str)> = if let Some(tree) = merge_tree {
            #[cfg(feature = "parallel")]
            let (mut verified_keys, uncertain) = if let Some(slice) = vocab.as_unique_slice()
                && slice.len() >= 16_384
                && rayon::current_num_threads() > 1
            {
                use rayon::prelude::*;
                type VerifiedPartition<'v> = (Vec<(u32, &'v str)>, Vec<(&'v str, u32)>);
                let parts: Vec<VerifiedPartition<'_>> = slice
                    .par_chunks(8_192)
                    .map(|chunk| {
                        let mut vk = Vec::with_capacity(chunk.len());
                        let mut uc = Vec::new();
                        for (k, id) in chunk {
                            let key = k.as_ref();
                            if !qualifies_verified(key) {
                                continue;
                            }
                            if tree.is_verified(*id) {
                                vk.push((*id, key));
                            } else if tree.has_merge_output(*id) || !all_chars_direct(key) {
                                uc.push((key, *id));
                            }
                        }
                        (vk, uc)
                    })
                    .collect();
                let vk_len: usize = parts.iter().map(|(v, _)| v.len()).sum();
                let uc_len: usize = parts.iter().map(|(_, u)| u.len()).sum();
                let mut vk = Vec::with_capacity(vk_len);
                let mut uc = Vec::with_capacity(uc_len);
                for (v, u) in parts {
                    vk.extend_from_slice(&v);
                    uc.extend_from_slice(&u);
                }
                (vk, uc)
            } else {
                let mut vk: Vec<(u32, &str)> = Vec::with_capacity(tree.verified_count());
                let mut uc: Vec<(&str, u32)> = Vec::new();
                for (k, id) in vocab.iter() {
                    if !qualifies_verified(k) {
                        continue;
                    }
                    if tree.is_verified(id) {
                        vk.push((id, k));
                    } else if tree.has_merge_output(id) || !all_chars_direct(k) {
                        uc.push((k, id));
                    }
                }
                (vk, uc)
            };
            #[cfg(not(feature = "parallel"))]
            let (mut verified_keys, uncertain) = {
                let mut vk: Vec<(u32, &str)> = Vec::with_capacity(tree.verified_count());
                let mut uc: Vec<(&str, u32)> = Vec::new();
                for (k, id) in vocab.iter() {
                    if !qualifies_verified(k) {
                        continue;
                    }
                    if tree.is_verified(id) {
                        vk.push((id, k));
                    } else if tree.has_merge_output(id) || !all_chars_direct(k) {
                        uc.push((k, id));
                    }
                }
                (vk, uc)
            };
            if !uncertain.is_empty() {
                #[cfg(feature = "parallel")]
                if uncertain.len() >= 512 && rayon::current_num_threads() > 1 {
                    use rayon::prelude::*;
                    let extra: Vec<(u32, &str)> = uncertain
                        .par_iter()
                        .filter_map(|&(key, id)| is_verified_single(key).then_some((id, key)))
                        .collect();
                    verified_keys.extend(extra);
                } else {
                    for (key, id) in uncertain {
                        if is_verified_single(key) {
                            verified_keys.push((id, key));
                        }
                    }
                }
                #[cfg(not(feature = "parallel"))]
                for (key, id) in uncertain {
                    if is_verified_single(key) {
                        verified_keys.push((id, key));
                    }
                }
            }
            verified_keys
        } else {
            let merge_out = has_merge_output.as_deref();
            let may_be_single = |key: &str, id: u32| -> bool {
                if let Some(flags) = merge_out
                    && let Some(&has_out) = flags.get(id as usize)
                    && !has_out
                    && key.chars().nth(1).is_some()
                    && all_chars_direct(key)
                {
                    return false;
                }
                is_verified_single(key)
            };
            #[cfg(feature = "parallel")]
            {
                use rayon::prelude::*;
                if let Some(slice) = vocab.as_unique_slice() {
                    slice
                        .par_iter()
                        .filter_map(|(k, id)| {
                            let key = k.as_ref();
                            (qualifies_verified(key) && may_be_single(key, *id))
                                .then_some((*id, key))
                        })
                        .collect()
                } else {
                    let keys: Vec<(&str, u32)> = vocab
                        .iter()
                        .filter(|&(k, _)| qualifies_verified(k))
                        .collect();
                    keys.par_iter()
                        .filter_map(|&(key, id)| may_be_single(key, id).then_some((id, key)))
                        .collect()
                }
            }
            #[cfg(not(feature = "parallel"))]
            {
                vocab
                    .iter()
                    .filter_map(|(k, id)| {
                        (qualifies_verified(k) && may_be_single(k, id)).then_some((id, k))
                    })
                    .collect()
            }
        };
        if !verified_with_id.is_empty() {
            let expected = verified_with_id
                .len()
                .saturating_mul(if dual_entries { 2 } else { 1 });
            model.verified_single = PieceSet::build_from_slice(
                &verified_with_id,
                expected,
                raw_only_verified,
                |&(id, key), push| {
                    // When raw text is probed directly (`index_raw_spaces`), exclude pieces
                    // containing literal ASCII `' '` because raw `' '` normalizes to `'▁'`.
                    // Lower vocab IDs carry higher priority so most-frequent pieces win L1 `hot_short`.
                    if !index_raw_spaces || !key.contains(' ') {
                        let prio = u64::from(u32::MAX - id);
                        let mut scratch = [0u8; VERIFIED_SINGLE_MAX_BYTES];
                        if raw_only_verified {
                            match replace_sp_bytes_stack(key.as_bytes(), &mut scratch) {
                                Some(Some(n)) => push(&scratch[..n], prio),
                                Some(None) if key.len() <= VERIFIED_SINGLE_MAX_BYTES => {
                                    push(key.as_bytes(), prio);
                                }
                                _ => {}
                            }
                        } else {
                            if key.len() <= VERIFIED_SINGLE_MAX_BYTES {
                                push(key.as_bytes(), prio);
                            }
                            if index_raw_spaces
                                && let Some(Some(n)) =
                                    replace_sp_bytes_stack(key.as_bytes(), &mut scratch)
                            {
                                push(&scratch[..n], prio);
                            }
                        }
                    }
                },
            )?;
        }

        Ok(Some(Some(model)))
    }

    /// Single-pass prefix hint for `budget` tokens on simple replace-space models (Gemma 4, Ergo).
    pub(crate) fn budget_prefix_hint(&self, text: &str, budget: u64) -> Option<crate::PrefixHint> {
        if !self.simple_replace_space {
            return None;
        }
        if text.is_empty() {
            return Some(crate::PrefixHint::Fits(0));
        }
        if budget == 0 {
            if self.nonempty_produces_at_least_one_token() {
                return Some(crate::PrefixHint::Exceeded {
                    cut: 0,
                    tokens_at_cut: Some(0),
                });
            }
            return None;
        }
        let mut tokens = 0u64;
        let mut cut = text.len();
        let mut outcome = 0u8; // 0 = fits, 1 = exceeded, 2 = aborted
        // Complete UTF-8 byte fallback (e.g. Gemma 4, Ergo, Nemotron 3.5) never emits `<unk>`,
        // so `fuse_unk` can never reduce a boundary count by 1. Even when `<unk>` is reachable,
        // advance past `budget + 1` instead of aborting immediately at `budget + 1`.
        let effective_fuse_unk =
            self.fuse_unk && self.unk_id.is_some() && !self.all_utf8_byte_fallback;
        let stop_budget = if effective_fuse_unk {
            budget.saturating_add(1)
        } else {
            budget
        };
        let mut first_over_cut: Option<usize> = None;
        let step_plain = |seg_start: usize,
                          seg_end: usize,
                          tokens: &mut u64,
                          cut: &mut usize,
                          outcome: &mut u8,
                          first_over_cut: &mut Option<usize>|
         -> bool {
            let mut cont = true;
            visit_special_runs(
                &text[seg_start..seg_end],
                self.added_norm_sp_runs,
                self.added_norm_nl_runs,
                |is_run, rs, re| {
                    if is_run {
                        if *tokens < budget {
                            *tokens += 1;
                            true
                        } else {
                            let c = *first_over_cut.get_or_insert(seg_start + rs);
                            if *tokens < stop_budget {
                                *tokens += 1;
                                true
                            } else {
                                *outcome = 1;
                                cont = false;
                                *cut = c;
                                false
                            }
                        }
                    } else {
                        let base = seg_start + rs;
                        let prepend_seg =
                            self.should_prepend(&text[seg_start..seg_end], seg_start, true);
                        self.for_each_streaming_chunk_ex(
                            &text[base..seg_start + re],
                            |is_single, s, e| {
                                if !is_single {
                                    let rem = stop_budget.saturating_sub(*tokens);
                                    let max_eager = usize::try_from(rem.saturating_mul(16))
                                        .unwrap_or(usize::MAX)
                                        .max(4096);
                                    if e - s > max_eager {
                                        *outcome = 2;
                                        cont = false;
                                        *cut = first_over_cut.unwrap_or(base + s);
                                        return false;
                                    }
                                }
                                let ct = if is_single {
                                    1
                                } else {
                                    self.count_raw_chunk_ex(
                                        &text[base + s..base + e],
                                        prepend_seg && rs == 0 && s == 0,
                                    )
                                };
                                if *tokens + ct <= budget {
                                    *tokens += ct;
                                    true
                                } else {
                                    let c = *first_over_cut.get_or_insert(base + s);
                                    if *tokens + ct <= stop_budget {
                                        *tokens += ct;
                                        true
                                    } else {
                                        *outcome = 1;
                                        cont = false;
                                        *cut = c;
                                        false
                                    }
                                }
                            },
                        );
                        cont
                    }
                },
            );
            cont
        };
        let step_segment = |seg_start: usize,
                            seg_end: usize,
                            tokens: &mut u64,
                            cut: &mut usize,
                            outcome: &mut u8,
                            first_over_cut: &mut Option<usize>|
         -> bool {
            if let Some(norm_non_sp) = &self.added_norm_non_space {
                let mut cont = true;
                norm_non_sp.for_each_part(&text[seg_start..seg_end], |is_added, s, e| {
                    if is_added {
                        if *tokens < budget {
                            *tokens += 1;
                            true
                        } else {
                            let c = *first_over_cut.get_or_insert(seg_start + s);
                            if *tokens < stop_budget {
                                *tokens += 1;
                                true
                            } else {
                                *outcome = 1;
                                cont = false;
                                *cut = c;
                                false
                            }
                        }
                    } else {
                        cont = step_plain(
                            seg_start + s,
                            seg_start + e,
                            tokens,
                            cut,
                            outcome,
                            first_over_cut,
                        );
                        cont
                    }
                });
                cont
            } else {
                step_plain(seg_start, seg_end, tokens, cut, outcome, first_over_cut)
            }
        };
        if let Some(raw) = &self.added_raw {
            raw.for_each_part(text, |is_added, start, end| {
                if is_added {
                    if tokens < budget {
                        tokens += 1;
                        true
                    } else {
                        let c = *first_over_cut.get_or_insert(start);
                        if tokens < stop_budget {
                            tokens += 1;
                            true
                        } else {
                            outcome = 1;
                            cut = c;
                            false
                        }
                    }
                } else {
                    step_segment(
                        start,
                        end,
                        &mut tokens,
                        &mut cut,
                        &mut outcome,
                        &mut first_over_cut,
                    )
                }
            });
        } else {
            step_segment(
                0,
                text.len(),
                &mut tokens,
                &mut cut,
                &mut outcome,
                &mut first_over_cut,
            );
        }
        if outcome == 0
            && let Some(c) = first_over_cut
        {
            // Reached EOF with `budget < tokens <= stop_budget` under active `fuse_unk`.
            outcome = 2;
            cut = c;
        }
        Some(match outcome {
            0 => crate::PrefixHint::Fits(tokens),
            1 => crate::PrefixHint::Exceeded {
                cut,
                tokens_at_cut: None,
            },
            _ => crate::PrefixHint::Aborted {
                cut,
                tokens_at_cut: None,
            },
        })
    }

    #[inline(always)]
    fn should_prepend(&self, seg: &str, seg_start: usize, allow_prepend_at_zero: bool) -> bool {
        match self.stream_prepend {
            StreamPrepend::None => false,
            StreamPrepend::AlwaysRawSegment => allow_prepend_at_zero || seg_start > 0,
            StreamPrepend::MetaspaceFirst => {
                allow_prepend_at_zero
                    && seg_start == 0
                    && !seg.starts_with(' ')
                    && !seg.starts_with('▁')
            }
            StreamPrepend::MetaspaceAlways => {
                (allow_prepend_at_zero || seg_start > 0)
                    && !seg.starts_with(' ')
                    && !seg.starts_with('▁')
            }
        }
    }

    #[inline(always)]
    fn ascii_pair_crosses(&self, prev: u8, cur: u8) -> bool {
        (self.ascii_cross[((prev as usize) << 1) | ((cur as usize) >> 6)] >> (cur & 63)) & 1 != 0
    }

    pub(crate) fn is_nl_safe_split(&self) -> bool {
        self.simple_replace_space
            && self.stream_prepend == StreamPrepend::None
            && self.nl_safe_split
            && self.added_no_nl
    }

    /// True when stream/seam splits (which pass `is_first` via `count` vs `count_interior`)
    /// are statically safe regardless of `stream_prepend`.
    #[inline]
    pub(crate) fn can_stream_split_static(&self) -> bool {
        self.simple_replace_space && self.nl_safe_split && self.added_no_nl
    }

    /// True when `Metaspace(replacement='▁', split=true)` statically supports
    /// `printable_ascii | ' ' | printable_ascii` seams (e.g. `parakeet-tdt-0.6b-v3`).
    #[inline]
    pub(crate) fn can_metaspace_seam_static(&self) -> bool {
        self.parallel_metaspace_norm_ok && self.parallel_metaspace_added_static
    }

    #[inline]
    pub(crate) fn is_metaspace_seam_at(&self, bytes: &[u8], pos: usize) -> bool {
        if !self.parallel_metaspace_norm_ok || pos == 0 || pos + 1 >= bytes.len() {
            return false;
        }
        bytes[pos] == b' '
            && (0x21..=0x7e).contains(&bytes[pos - 1])
            && (0x21..=0x7e).contains(&bytes[pos + 1])
            && !self.added_lstrip_ascii[bytes[pos + 1] as usize]
    }

    /// True when `[Precompiled, Prepend("▁"), Replace(" ", "▁")]` (e.g. `cohere-transcribe`,
    /// `parakeet-tdt-0.6b-v3`) supports static `prev | ' '` ASCII space seams.
    #[inline]
    pub(crate) fn can_precompiled_prepend_seam_static(&self) -> bool {
        self.precompiled_prepend_replace
            && self.added_space_safe
            && self.added_blocking_nl_raw.is_none()
            && matches!(
                self.norm_steps.first(),
                Some(NormStep::Precompiled(cm)) if cm.can_spm_space_seam()
            )
    }

    #[inline]
    pub(crate) fn is_precompiled_prepend_seam_at(&self, bytes: &[u8], pos: usize) -> bool {
        let Some(NormStep::Precompiled(cm)) = self.norm_steps.first() else {
            return false;
        };
        if !self.precompiled_prepend_replace
            || pos == 0
            || pos >= bytes.len()
            || bytes[pos] != b' '
            || !cm.can_spm_space_seam()
        {
            return false;
        }
        let prev = bytes[pos - 1];
        (0x21..=0x7e).contains(&prev)
            && cm.is_spm_space_seam_prev(prev)
            && !self.sp_cross_prev[prev as usize]
            && (self.byte_fallback_ids.is_some() || self.ascii_ids[prev as usize] != NONE)
    }

    /// True when newline/space splits are safe inside `text` (either statically, or
    /// dynamically because no blocking added token matches anywhere in `text`).
    #[inline]
    pub(crate) fn can_nl_split_in(&self, text: &str) -> bool {
        if self.can_metaspace_seam_static() || self.can_precompiled_prepend_seam_static() {
            return true;
        }
        if !self.simple_replace_space || !self.nl_safe_split {
            return false;
        }
        self.added_no_nl
            || (self
                .added_blocking_nl_raw
                .as_ref()
                .is_none_or(|m| !m.has_any_match(text))
                && self
                    .added_blocking_nl_norm
                    .as_ref()
                    .is_none_or(|m| !m.has_any_match(text)))
    }

    /// True when no normalized blocking tokens exist and `window` around a `\n | non-ws` seam
    /// contains no raw blocking token literal.
    #[inline]
    pub(crate) fn can_nl_split_local_raw(&self, window: &str) -> bool {
        self.simple_replace_space
            && self.nl_safe_split
            && self.added_blocking_nl_norm.is_none()
            && self
                .added_blocking_nl_raw
                .as_ref()
                .is_none_or(|m| !m.has_any_match(window))
    }

    #[inline]
    pub(crate) fn blocking_max_len(&self) -> usize {
        self.blocking_max_len
    }

    #[inline]
    pub(crate) fn can_local_raw_nl_fallback(&self) -> bool {
        !(self.has_rstrip_raw_added
            && matches!(
                self.stream_prepend,
                StreamPrepend::AlwaysRawSegment | StreamPrepend::MetaspaceAlways
            ))
    }

    pub(crate) fn is_byte_bounded(&self) -> bool {
        self.simple_replace_space
            && self.stream_prepend == StreamPrepend::None
            && self.sp_id != NONE
    }

    pub(crate) fn nonempty_produces_at_least_one_token(&self) -> bool {
        self.is_byte_bounded() && (self.unk_id.is_some() || self.all_utf8_byte_fallback)
    }

    #[inline]
    pub(crate) fn max_token_bytes(&self) -> Option<u64> {
        self.max_token_bytes
    }

    pub(crate) fn stream_space_cross_prev(&self) -> Option<&[bool; 256]> {
        (self.can_stream_split_static() && self.added_space_safe).then_some(&self.sp_cross_prev)
    }

    pub(crate) fn stream_space_cross_prev_runtime(&self) -> Option<&[bool; 256]> {
        (self.simple_replace_space && self.nl_safe_split && self.added_space_safe_runtime)
            .then_some(&self.sp_cross_prev)
    }

    /// Return exact contiguous UTF-8 source byte spans for each token when the tokenizer
    /// uses identity space-replacement (`simple_replace_space`: Gemma 4, Amazon Ergo,
    /// Nemotron-3.5, Breeze-TTS, SOV-Transcribe).
    pub(crate) fn token_spans(&self, text: &str) -> Option<Vec<std::ops::Range<usize>>> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        self.token_spans_into(text, &mut out).then_some(out)
    }

    pub(crate) fn token_spans_into(
        &self,
        text: &str,
        out: &mut Vec<std::ops::Range<usize>>,
    ) -> bool {
        self.token_spans_with_base(text, 0, out)
    }

    #[inline]
    pub(crate) fn supports_token_spans(&self) -> bool {
        self.simple_replace_space
            && self.stream_prepend == StreamPrepend::None
            && self.sp_id != NONE
    }

    pub(crate) fn token_spans_with_base<'a>(
        &self,
        text: &'a str,
        base_offset: usize,
        out: &mut Vec<std::ops::Range<usize>>,
    ) -> bool {
        out.clear();
        if !self.simple_replace_space
            || self.stream_prepend != StreamPrepend::None
            || self.sp_id == NONE
        {
            return false;
        }
        if text.is_empty() {
            return true;
        }
        SpanCache::with_for_len(text.len(), |mut cache| {
            let mut emit_plain =
                |base: usize, segment: &'a str, out: &mut Vec<std::ops::Range<usize>>| {
                    visit_special_runs(
                        segment,
                        self.added_norm_sp_runs,
                        self.added_norm_nl_runs,
                        |is_run, rs, re| {
                            if is_run {
                                out.push(base + rs..base + re);
                            } else {
                                let sub = &segment[rs..re];
                                let sub_base = base + rs;
                                self.for_each_streaming_chunk_ex(sub, |is_single, s, e| {
                                    if is_single {
                                        out.push(sub_base + s..sub_base + e);
                                    } else {
                                        self.push_raw_chunk_spans_cached(
                                            &sub[s..e],
                                            sub_base + s,
                                            cache.as_deref_mut(),
                                            out,
                                        );
                                    }
                                    true
                                });
                            }
                            true
                        },
                    );
                };
            let mut emit_segment =
                |base: usize, segment: &'a str, out: &mut Vec<std::ops::Range<usize>>| {
                    if segment.is_empty() {
                        return;
                    }
                    if let Some(norm_non_sp) = &self.added_norm_non_space {
                        norm_non_sp.for_each_part(segment, |is_added, s, e| {
                            if is_added {
                                out.push(base + s..base + e);
                            } else {
                                emit_plain(base + s, &segment[s..e], out);
                            }
                            true
                        });
                    } else {
                        emit_plain(base, segment, out);
                    }
                };
            if let Some(raw) = &self.added_raw {
                raw.for_each_part(text, |is_added, start, end| {
                    if is_added {
                        out.push(base_offset + start..base_offset + end);
                    } else {
                        emit_segment(base_offset + start, &text[start..end], out);
                    }
                    true
                });
            } else {
                emit_segment(base_offset, text, out);
            }
        });
        true
    }

    #[inline(always)]
    fn push_raw_chunk_spans_cached<'a>(
        &self,
        raw: &'a str,
        base: usize,
        cache: Option<&mut SpanCache<'a>>,
        out: &mut Vec<std::ops::Range<usize>>,
    ) {
        let bytes = raw.as_bytes();
        let n = bytes.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            let b0 = bytes[0];
            if b0 < 128 && self.ascii_sp_ids[b0 as usize] != NONE {
                out.push(base..base + 1);
                return;
            }
        } else if n == 2 {
            let b0 = bytes[0];
            let b1 = bytes[1];
            if (b0 | b1) < 128
                && self.ascii_sp_ids[b0 as usize] != NONE
                && self.ascii_sp_ids[b1 as usize] != NONE
            {
                if self.ascii_sp_pairs[((b0 as usize) << 7) | (b1 as usize)].0 != NONE {
                    out.push(base..base + 2);
                } else {
                    out.push(base..base + 1);
                    out.push(base + 1..base + 2);
                }
                return;
            }
        } else if n <= VERIFIED_SINGLE_MAX_BYTES
            && let Some(vs) = &self.verified_single
        {
            if vs.contains(bytes) {
                out.push(base..base + n);
                return;
            }
            if n == 3 {
                let b0 = bytes[0];
                let b1 = bytes[1];
                let b2 = bytes[2];
                if (b0 | b1 | b2) < 128
                    && (b0 == b' ' || self.ascii_ids[b0 as usize] != NONE)
                    && (b1 == b' ' || self.ascii_ids[b1 as usize] != NONE)
                    && (b2 == b' ' || self.ascii_ids[b2 as usize] != NONE)
                    && (self.sp_id != NONE || (b0 != b' ' && b1 != b' ' && b2 != b' '))
                {
                    let r0 = self.ascii_sp_pairs[((b0 as usize) << 7) | (b1 as usize)].0;
                    let r1 = self.ascii_sp_pairs[((b1 as usize) << 7) | (b2 as usize)].0;
                    if r0 == NONE && r1 == NONE {
                        out.push(base..base + 1);
                        out.push(base + 1..base + 2);
                        out.push(base + 2..base + 3);
                    } else if r0 <= r1 {
                        out.push(base..base + 2);
                        out.push(base + 2..base + 3);
                    } else {
                        out.push(base..base + 1);
                        out.push(base + 1..base + 3);
                    }
                    return;
                }
            }
        }
        if let Some(cache) = cache {
            cache.emit(base, bytes, out, |b, _, o| {
                self.push_raw_chunk_spans_uncached(raw, b, o);
            });
        } else {
            self.push_raw_chunk_spans_uncached(raw, base, out);
        }
    }

    fn push_raw_chunk_spans_uncached(
        &self,
        raw: &str,
        base: usize,
        out: &mut Vec<std::ops::Range<usize>>,
    ) {
        let bytes = raw.as_bytes();
        let n = bytes.len();

        // Fast ASCII direct-mapped path using `ascii_sp_ids` + L2 `ascii_sp_pairs` and compact
        // `u8` relative spans (covers ~95% of code/English/JSON chunks with zero char decoding).
        if n <= SMALL_CHUNK_MAX_SYMS && n <= u8::MAX as usize {
            if n <= COMPACT_CHUNK_MAX_SYMS {
                if self.try_merge_small_ascii_spans_n::<
                    COMPACT_CHUNK_MAX_SYMS,
                    { COMPACT_CHUNK_MAX_SYMS + 1 },
                >(bytes, base, out)
                {
                    return;
                }
            } else if n <= MID_CHUNK_MAX_SYMS {
                if self.try_merge_small_ascii_spans_n::<
                    MID_CHUNK_MAX_SYMS,
                    { MID_CHUNK_MAX_SYMS + 1 },
                >(bytes, base, out)
                {
                    return;
                }
            } else if self.try_merge_small_ascii_spans_n::<
                SMALL_CHUNK_MAX_SYMS,
                { SMALL_CHUNK_MAX_SYMS + 1 },
            >(bytes, base, out)
            {
                return;
            }
        }

        // General path: build initial symbols with exact raw source byte spans.
        type SpanOverflow = (Vec<u32>, Vec<(usize, usize)>);
        let mut small_ids = [0u32; SMALL_CHUNK_MAX_SYMS];
        let mut small_starts = [0usize; SMALL_CHUNK_MAX_SYMS];
        let mut small_ends = [0usize; SMALL_CHUNK_MAX_SYMS];
        let mut len = 0usize;
        let mut prev_unk = false;
        let mut overflow: Option<SpanOverflow> = None;

        let push = |small_ids: &mut [u32; SMALL_CHUNK_MAX_SYMS],
                    small_starts: &mut [usize; SMALL_CHUNK_MAX_SYMS],
                    small_ends: &mut [usize; SMALL_CHUNK_MAX_SYMS],
                    len: &mut usize,
                    overflow: &mut Option<SpanOverflow>,
                    id: u32,
                    s: usize,
                    e: usize| {
            if let Some((ids, spans)) = overflow.as_mut() {
                ids.push(id);
                spans.push((s, e));
            } else if *len < SMALL_CHUNK_MAX_SYMS {
                small_ids[*len] = id;
                small_starts[*len] = s;
                small_ends[*len] = e;
                *len += 1;
            } else {
                let mut ids = Vec::with_capacity(SMALL_CHUNK_MAX_SYMS * 2);
                let mut spans = Vec::with_capacity(SMALL_CHUNK_MAX_SYMS * 2);
                ids.extend_from_slice(&small_ids[..*len]);
                for i in 0..*len {
                    spans.push((small_starts[i], small_ends[i]));
                }
                ids.push(id);
                spans.push((s, e));
                *overflow = Some((ids, spans));
            }
        };

        for (raw_off, raw_ch) in raw.char_indices() {
            let s = base + raw_off;
            let e = s + raw_ch.len_utf8();
            let norm_ch = if raw_ch == ' ' { '▁' } else { raw_ch };
            let direct = if (norm_ch as u32) < 128 {
                let id = self.ascii_ids[norm_ch as usize];
                (id != NONE).then_some(id)
            } else {
                self.char_ids.get(&norm_ch).copied()
            };
            let mut buf = [0u8; 4];
            if let Some(id) = direct {
                prev_unk = false;
                push(
                    &mut small_ids,
                    &mut small_starts,
                    &mut small_ends,
                    &mut len,
                    &mut overflow,
                    id,
                    s,
                    e,
                );
            } else if let Some((bf, enc)) = self.byte_fallback_ids.as_ref().and_then(|bf| {
                let enc = norm_ch.encode_utf8(&mut buf).as_bytes();
                enc.iter()
                    .all(|&b| bf[b as usize] != NONE)
                    .then_some((bf, enc))
            }) {
                prev_unk = false;
                if enc.len() == e - s {
                    for (bi, &b) in enc.iter().enumerate() {
                        push(
                            &mut small_ids,
                            &mut small_starts,
                            &mut small_ends,
                            &mut len,
                            &mut overflow,
                            bf[b as usize],
                            s + bi,
                            s + bi + 1,
                        );
                    }
                } else {
                    for &b in enc {
                        push(
                            &mut small_ids,
                            &mut small_starts,
                            &mut small_ends,
                            &mut len,
                            &mut overflow,
                            bf[b as usize],
                            s,
                            e,
                        );
                    }
                }
            } else if let Some(unk) = self.unk_id {
                if self.fuse_unk && prev_unk {
                    if let Some((_, spans)) = overflow.as_mut() {
                        if let Some(last) = spans.last_mut() {
                            last.1 = e;
                        }
                    } else if len > 0 {
                        small_ends[len - 1] = e;
                    }
                } else {
                    push(
                        &mut small_ids,
                        &mut small_starts,
                        &mut small_ends,
                        &mut len,
                        &mut overflow,
                        unk,
                        s,
                        e,
                    );
                }
                prev_unk = true;
            }
        }

        if let Some((ids, spans)) = overflow {
            self.merge_large_ids_spans(&ids, &spans, out);
        } else {
            self.merge_small_ids_spans(
                &mut small_ids,
                &mut small_starts,
                &mut small_ends,
                len,
                out,
            );
        }
    }

    fn try_merge_small_ascii_spans_n<const N: usize, const N1: usize>(
        &self,
        bytes: &[u8],
        base: usize,
        out: &mut Vec<std::ops::Range<usize>>,
    ) -> bool {
        let mut len = bytes.len();
        debug_assert!(len <= N && N1 == N + 1);
        if len == 0 {
            return true;
        }
        let mut ids = [0u32; N];
        for (i, &b) in bytes.iter().enumerate() {
            if b >= 128 {
                return false;
            }
            let id = self.ascii_sp_ids[b as usize];
            if id == NONE {
                return false;
            }
            ids[i] = id;
        }
        if len == 1 {
            out.push(base..base + 1);
            return true;
        }
        let mut starts = [0u8; N1];
        let mut ranks = [NONE; N];
        let mut merged_ids = [0u32; N];
        for (i, slot) in starts.iter_mut().enumerate().take(len + 1) {
            *slot = i as u8;
        }
        for i in 0..len - 1 {
            let (rank, mid) =
                self.ascii_sp_pairs[((bytes[i] as usize) << 7) | (bytes[i + 1] as usize)];
            ranks[i] = rank;
            merged_ids[i] = mid;
        }
        while len > 1 {
            let mut best_rank = NONE;
            let mut best_idx = 0usize;
            for (i, &r) in ranks[..len - 1].iter().enumerate() {
                if r < best_rank {
                    best_rank = r;
                    best_idx = i;
                }
            }
            if best_rank == NONE {
                break;
            }
            ids[best_idx] = merged_ids[best_idx];
            if best_idx + 2 < len {
                ids.copy_within(best_idx + 2..len, best_idx + 1);
            }
            starts.copy_within(best_idx + 2..=len, best_idx + 1);
            if best_idx + 2 < len - 1 {
                ranks.copy_within(best_idx + 2..len - 1, best_idx + 1);
                merged_ids.copy_within(best_idx + 2..len - 1, best_idx + 1);
            }
            len -= 1;
            if best_idx > 0 {
                if let Some((rank, mid)) = self.merges.get(ids[best_idx - 1], ids[best_idx]) {
                    ranks[best_idx - 1] = rank;
                    merged_ids[best_idx - 1] = mid;
                } else {
                    ranks[best_idx - 1] = NONE;
                }
            }
            if best_idx + 1 < len {
                if let Some((rank, mid)) = self.merges.get(ids[best_idx], ids[best_idx + 1]) {
                    ranks[best_idx] = rank;
                    merged_ids[best_idx] = mid;
                } else {
                    ranks[best_idx] = NONE;
                }
            }
        }
        for w in starts[..=len].windows(2) {
            out.push(base + usize::from(w[0])..base + usize::from(w[1]));
        }
        true
    }

    fn merge_small_ids_spans(
        &self,
        ids: &mut [u32; SMALL_CHUNK_MAX_SYMS],
        starts: &mut [usize; SMALL_CHUNK_MAX_SYMS],
        ends: &mut [usize; SMALL_CHUNK_MAX_SYMS],
        len: usize,
        out: &mut Vec<std::ops::Range<usize>>,
    ) {
        if len == 0 {
            return;
        }
        if len == 1 {
            out.push(starts[0]..ends[0]);
            return;
        }
        if len <= COMPACT_CHUNK_MAX_SYMS {
            let mut s_ids = [0u32; COMPACT_CHUNK_MAX_SYMS];
            let mut s_starts = [0usize; COMPACT_CHUNK_MAX_SYMS];
            let mut s_ends = [0usize; COMPACT_CHUNK_MAX_SYMS];
            s_ids[..len].copy_from_slice(&ids[..len]);
            s_starts[..len].copy_from_slice(&starts[..len]);
            s_ends[..len].copy_from_slice(&ends[..len]);
            self.finish_small_ids_spans::<COMPACT_CHUNK_MAX_SYMS>(
                &mut s_ids,
                &mut s_starts,
                &mut s_ends,
                len,
                out,
            );
            return;
        }
        if len <= MID_CHUNK_MAX_SYMS {
            let mut m_ids = [0u32; MID_CHUNK_MAX_SYMS];
            let mut m_starts = [0usize; MID_CHUNK_MAX_SYMS];
            let mut m_ends = [0usize; MID_CHUNK_MAX_SYMS];
            m_ids[..len].copy_from_slice(&ids[..len]);
            m_starts[..len].copy_from_slice(&starts[..len]);
            m_ends[..len].copy_from_slice(&ends[..len]);
            self.finish_small_ids_spans::<MID_CHUNK_MAX_SYMS>(
                &mut m_ids,
                &mut m_starts,
                &mut m_ends,
                len,
                out,
            );
            return;
        }
        self.finish_small_ids_spans::<SMALL_CHUNK_MAX_SYMS>(ids, starts, ends, len, out);
    }

    #[inline(always)]
    fn finish_small_ids_spans<const N: usize>(
        &self,
        ids: &mut [u32; N],
        starts: &mut [usize; N],
        ends: &mut [usize; N],
        mut len: usize,
        out: &mut Vec<std::ops::Range<usize>>,
    ) {
        let mut ranks = [NONE; N];
        let mut merged_ids = [0u32; N];
        for i in 0..len - 1 {
            if let Some((rank, mid)) = self.merges.get(ids[i], ids[i + 1]) {
                ranks[i] = rank;
                merged_ids[i] = mid;
            }
        }
        while len > 1 {
            let mut best_rank = NONE;
            let mut best_idx = 0usize;
            for (i, &r) in ranks[..len - 1].iter().enumerate() {
                if r < best_rank {
                    best_rank = r;
                    best_idx = i;
                }
            }
            if best_rank == NONE {
                break;
            }
            ids[best_idx] = merged_ids[best_idx];
            ends[best_idx] = ends[best_idx + 1];
            if best_idx + 2 < len {
                ids.copy_within(best_idx + 2..len, best_idx + 1);
                starts.copy_within(best_idx + 2..len, best_idx + 1);
                ends.copy_within(best_idx + 2..len, best_idx + 1);
            }
            if best_idx + 2 < len - 1 {
                ranks.copy_within(best_idx + 2..len - 1, best_idx + 1);
                merged_ids.copy_within(best_idx + 2..len - 1, best_idx + 1);
            }
            len -= 1;
            if best_idx > 0 {
                if let Some((rank, mid)) = self.merges.get(ids[best_idx - 1], ids[best_idx]) {
                    ranks[best_idx - 1] = rank;
                    merged_ids[best_idx - 1] = mid;
                } else {
                    ranks[best_idx - 1] = NONE;
                }
            }
            if best_idx + 1 < len {
                if let Some((rank, mid)) = self.merges.get(ids[best_idx], ids[best_idx + 1]) {
                    ranks[best_idx] = rank;
                    merged_ids[best_idx] = mid;
                } else {
                    ranks[best_idx] = NONE;
                }
            }
        }
        for i in 0..len {
            out.push(starts[i]..ends[i]);
        }
    }

    fn merge_large_ids_spans(
        &self,
        initial: &[u32],
        initial_spans: &[(usize, usize)],
        out: &mut Vec<std::ops::Range<usize>>,
    ) {
        crate::backends::hf_bpe::merge_large_ids_spans(&self.merges, initial, initial_spans, out);
    }

    pub(crate) fn count(&self, text: &str) -> u64 {
        if text.is_empty() {
            return 0;
        }
        #[cfg(feature = "parallel")]
        if self.simple_replace_space
            && self.nl_safe_split
            && let Some(_permit) = crate::backends::split_permit(text.len())
        {
            // When only a few flagged/mixed-newline added tokens (e.g. Phi-3 `rstrip` on `</s>`,
            // Granite-311M `<mask>` `lstrip`) blocked static parallelism, check only those markers.
            let runtime_no_blocking = !self.added_no_nl
                && self
                    .added_blocking_nl_raw
                    .as_ref()
                    .is_none_or(|m| !m.has_any_match(text))
                && self
                    .added_blocking_nl_norm
                    .as_ref()
                    .is_none_or(|m| !m.has_any_match(text));
            if self.added_no_nl || runtime_no_blocking {
                use rayon::prelude::*;
                let splits = find_safe_metaspace_splits(
                    text,
                    &self.sp_cross_prev,
                    crate::backends::PARALLEL_MIN_CHUNK_BYTES,
                    if self.added_no_nl {
                        self.added_space_safe
                    } else {
                        self.added_space_safe_runtime
                    },
                );
                if splits.len() >= 3 {
                    return (0..splits.len() - 1)
                        .into_par_iter()
                        .map(|i| {
                            self.count_serial_with_prepend(&text[splits[i]..splits[i + 1]], i == 0)
                        })
                        .sum();
                }
            }
        }
        #[cfg(feature = "parallel")]
        if self.precompiled_prepend_replace
            && let Some(_permit) = crate::backends::split_permit(text.len())
            && self
                .added_raw
                .as_ref()
                .is_none_or(|m| !m.has_any_match(text))
        {
            // `[Precompiled, Prepend("▁"), Replace(" ", "▁")]` (cohere-transcribe): split on safe
            // raw space seams first so `map.normalize` itself runs in parallel across all cores,
            // falling back to serial normalize + metaspace splits when space seams are scarce.
            if let Some(NormStep::Precompiled(map)) = self.norm_steps.first() {
                if map.can_spm_space_seam() {
                    let splits = crate::backends::find_parallel_splits(
                        text,
                        crate::backends::PARALLEL_MIN_CHUNK_BYTES,
                        |bytes, start, limit| {
                            let lim = limit.min(bytes.len());
                            let mut scan = start.max(1);
                            while scan < lim {
                                let Some(rel) = memchr::memchr(b' ', &bytes[scan..lim]) else {
                                    break;
                                };
                                let pos = scan + rel;
                                if self.is_precompiled_prepend_seam_at(bytes, pos) {
                                    return Some(pos);
                                }
                                scan = pos + 1;
                            }
                            None
                        },
                    );
                    if splits.len() >= 3 {
                        use rayon::prelude::*;
                        return (0..splits.len() - 1)
                            .into_par_iter()
                            .map(|i| {
                                let pre = map.normalize(&text[splits[i]..splits[i + 1]]);
                                self.count_streaming_plain(&pre, i == 0)
                            })
                            .sum();
                    }
                }
                if self.nl_safe_split {
                    let pre = map.normalize(text);
                    let splits = find_safe_metaspace_splits(
                        &pre,
                        &self.sp_cross_prev,
                        crate::backends::PARALLEL_MIN_CHUNK_BYTES,
                        true,
                    );
                    if splits.len() >= 3 {
                        use rayon::prelude::*;
                        return (0..splits.len() - 1)
                            .into_par_iter()
                            .map(|i| {
                                self.count_streaming_plain(&pre[splits[i]..splits[i + 1]], i == 0)
                            })
                            .sum();
                    }
                    return self.count_streaming_plain(&pre, true);
                }
            }
        }
        #[cfg(feature = "parallel")]
        if self.parallel_metaspace_norm_ok
            && let Some(_permit) = crate::backends::split_permit(text.len())
        {
            let runtime_no_blocking = !self.parallel_metaspace_added_static
                && self.added_normalized.is_none()
                && self
                    .parallel_metaspace_blocking_raw
                    .as_ref()
                    .is_none_or(|m| !m.has_any_match(text));
            if self.parallel_metaspace_added_static || runtime_no_blocking {
                let splits = crate::backends::find_parallel_splits(
                    text,
                    crate::backends::PARALLEL_MIN_CHUNK_BYTES,
                    |bytes, start, limit| {
                        let lim = limit.min(bytes.len().saturating_sub(1));
                        let mut pos = start.max(1);
                        while pos < lim {
                            let Some(rel) = memchr::memchr(b' ', &bytes[pos..lim]) else {
                                break;
                            };
                            let idx = pos + rel;
                            let prev = bytes[idx - 1];
                            let next = bytes[idx + 1];
                            if (0x21..=0x7e).contains(&prev)
                                && (0x21..=0x7e).contains(&next)
                                && !self.added_lstrip_ascii[next as usize]
                            {
                                return Some(idx);
                            }
                            pos = idx + 1;
                        }
                        None
                    },
                );
                if splits.len() >= 3 {
                    use rayon::prelude::*;
                    return (0..splits.len() - 1)
                        .into_par_iter()
                        .map(|i| {
                            let chunk = &text[splits[i]..splits[i + 1]];
                            self.count_metaspace_chunk_cached(chunk, splits[i], i == 0)
                        })
                        .sum();
                }
            }
        }
        self.count_serial_with_prepend(text, true)
    }

    fn count_metaspace_chunk_cached(
        &self,
        chunk: &str,
        base_orig: usize,
        allow_prepend_at_zero: bool,
    ) -> u64 {
        if (self.added_raw.is_some()
            || self.metaspace_redundant_replace_space
            || self.ascii_asr_metaspace)
            && self.added_normalized.is_none()
            && matches!(
                self.pre_tok,
                MetaspacePreTok::Metaspace {
                    replacement: '▁',
                    split: true,
                    ..
                }
            )
            && self.sp_id != NONE
        {
            return MergeCache::with_for_len(chunk.len(), |mut cache| {
                AddedMatcher::count_with(self.added_raw.as_ref(), chunk, |seg, start| {
                    self.count_after_raw_cached(
                        seg,
                        base_orig + start,
                        start,
                        allow_prepend_at_zero,
                        cache.as_deref_mut(),
                    )
                })
            });
        }
        AddedMatcher::count_with(self.added_raw.as_ref(), chunk, |seg, start| {
            self.count_after_raw(seg, base_orig + start, start, allow_prepend_at_zero)
        })
    }

    /// Count an interior segment reusing a caller-owned `MergeCache` across multiple sampled
    /// windows from the same document.
    pub(crate) fn count_interior_with_cache<'a>(
        &self,
        text: &'a str,
        cache: &mut MergeCache<'a, u64>,
    ) -> u64 {
        if text.is_empty() {
            return 0;
        }
        if self.simple_replace_space {
            return AddedMatcher::count_with(self.added_raw.as_ref(), text, |seg, start| {
                if seg.is_empty() {
                    return 0;
                }
                AddedMatcher::count_with(self.added_norm_non_space.as_ref(), seg, |sub, s| {
                    let prepend_sp = self.should_prepend(sub, start + s, false);
                    self.count_streaming_plain_cached(sub, prepend_sp, Some(cache))
                })
            });
        }
        if self.added_normalized.is_none()
            && matches!(
                self.pre_tok,
                MetaspacePreTok::Metaspace {
                    replacement: '▁',
                    split: true,
                    ..
                }
            )
            && self.sp_id != NONE
        {
            return AddedMatcher::count_with(self.added_raw.as_ref(), text, |seg, start| {
                self.count_after_raw_cached(seg, 1 + start, start, false, Some(cache))
            });
        }
        self.count_interior(text)
    }

    fn count_serial_with_prepend(&self, text: &str, allow_prepend_at_zero: bool) -> u64 {
        if self.simple_replace_space {
            // Hoist `MergeCache` above `added_raw` so tokenizers whose raw added tokens split on
            // every newline (Sarvam, Harrier, Granite-311M, Nemotron-Content-Safety, Breeze-TTS-2,
            // hs-rerank-1) still cache repeated multi-token words across lines.
            return MergeCache::with_for_len(text.len(), |mut cache| {
                AddedMatcher::count_with(self.added_raw.as_ref(), text, |seg, start| {
                    if seg.is_empty() {
                        return 0;
                    }
                    AddedMatcher::count_with(self.added_norm_non_space.as_ref(), seg, |sub, s| {
                        let prepend_sp = self.should_prepend(sub, start + s, allow_prepend_at_zero);
                        self.count_streaming_plain_cached(sub, prepend_sp, cache.as_deref_mut())
                    })
                })
            });
        }
        self.count_metaspace_chunk_cached(
            text,
            usize::from(!allow_prepend_at_zero),
            allow_prepend_at_zero,
        )
    }

    /// Zero-alloc ASCII streaming counter for `[Precompiled(ws->space), Strip(right),
    /// ReplaceRegex(" {2,}" -> "▁"|" ")] + Metaspace('▁', Always, split=true)`.
    /// Every maximal printable word (`0x21..=0x7E`) between ASCII whitespace separators
    /// (`' '`, `\t`, `\n`, `\r`) gets a single `'▁'` prefix and hits the hoisted dual `MergeCache`.
    fn count_ascii_asr_metaspace_cached<'a>(
        &self,
        segment: &'a str,
        mut cache: Option<&mut MergeCache<'a, u64>>,
    ) -> u64 {
        let bytes = segment.as_bytes();
        let n = bytes.len();
        let mut i = 0usize;
        let mut total = 0u64;
        while i < n {
            while i < n && bytes[i] <= b' ' {
                i += 1;
            }
            if i == n {
                break;
            }
            let w_start = i;
            while i < n && bytes[i] > b' ' {
                i += 1;
            }
            let word = &segment[w_start..i];
            if let Some(c) = cache.as_deref_mut() {
                if let Some(hit) = c.get_dual(word.as_bytes(), true) {
                    total += hit;
                } else {
                    let cnt = self.count_metaspace_word_ex_dual(word, true, Some(c));
                    c.count_dual(word.as_bytes(), true, || cnt);
                    total += cnt;
                }
            } else {
                total += self.count_metaspace_word_ex(word, true);
            }
        }
        total
    }

    fn count_after_raw_cached<'a>(
        &self,
        segment: &'a str,
        orig_start: usize,
        seg_start: usize,
        allow_prepend_at_zero: bool,
        mut cache: Option<&mut MergeCache<'a, u64>>,
    ) -> u64 {
        if segment.is_empty() {
            return 0;
        }
        if self.metaspace_redundant_replace_space
            && let MetaspacePreTok::Metaspace { prepend, .. } = self.pre_tok
        {
            return prepend.count_raw_cached(segment, orig_start, cache, |word, prefix| {
                self.count_metaspace_word_ex(word, prefix)
            });
        }
        if self.ascii_asr_metaspace {
            #[inline(always)]
            fn is_asr_fast_byte(b: u8) -> bool {
                b.wrapping_sub(0x20) < 0x5f || matches!(b, b'\t' | b'\n' | b'\r')
            }
            #[inline]
            fn all_asr_fast(bytes: &[u8]) -> bool {
                const HI: u64 = 0x8080_8080_8080_8080;
                const LO: u64 = 0x2020_2020_2020_2020;
                const ONE: u64 = 0x0101_0101_0101_0101;
                let (chunks, rem) = bytes.as_chunks::<8>();
                for &chunk in chunks {
                    let w = u64::from_ne_bytes(chunk);
                    if ((w | w.wrapping_sub(LO) | w.wrapping_add(ONE)) & HI) != 0
                        && !chunk.iter().all(|&b| is_asr_fast_byte(b))
                    {
                        return false;
                    }
                }
                rem.iter().all(|&b| is_asr_fast_byte(b))
            }
            let bytes = segment.as_bytes();
            let n = bytes.len();
            if all_asr_fast(bytes) {
                return self.count_ascii_asr_metaspace_cached(segment, cache);
            }
            if self.parallel_metaspace_norm_ok {
                // Partition mixed ASCII/UTF-8 text on proven `printable | ' ' | printable` seams
                // so ASCII spans stay zero-alloc with hoisted `MergeCache` even when a document
                // contains non-ASCII characters (e.g. `—` or `▁` in comments) or rare controls.
                let is_safe_cut = |cut: usize| -> bool {
                    cut > 0
                        && cut + 1 < n
                        && bytes[cut] == b' '
                        && (0x21..=0x7e).contains(&bytes[cut - 1])
                        && (0x21..=0x7e).contains(&bytes[cut + 1])
                };
                let mut total = 0u64;
                let mut pos = 0usize;
                while pos < n {
                    let mut scan = pos;
                    while scan < n && is_asr_fast_byte(bytes[scan]) {
                        scan += 1;
                    }
                    if scan == n {
                        total += self.count_ascii_asr_metaspace_cached(
                            &segment[pos..n],
                            cache.as_deref_mut(),
                        );
                        break;
                    }
                    let mut uni_start = pos;
                    let mut back = scan;
                    while back > pos {
                        if is_safe_cut(back) {
                            uni_start = back;
                            break;
                        }
                        back -= 1;
                    }
                    if uni_start > pos {
                        total += self.count_ascii_asr_metaspace_cached(
                            &segment[pos..uni_start],
                            cache.as_deref_mut(),
                        );
                    }
                    let mut uni_end = scan + 1;
                    while uni_end < n && !is_safe_cut(uni_end) {
                        uni_end += 1;
                    }
                    let slow_seg = &segment[uni_start..uni_end];
                    let (normalized, stripped_leading) =
                        apply_norm_steps_tracked(&self.norm_steps, slow_seg);
                    if !normalized.is_empty() {
                        let base = (orig_start + uni_start).max(usize::from(stripped_leading));
                        total +=
                            PrependScheme::Always.count_raw(&normalized, base, |word, prefix| {
                                self.count_metaspace_word_ex(word, prefix)
                            });
                    }
                    pos = uni_end;
                }
                return total;
            }
        }
        let (normalized, stripped_leading) = apply_norm_steps_tracked(&self.norm_steps, segment);
        if normalized.is_empty() {
            return 0;
        }
        let base = orig_start.max(usize::from(stripped_leading));
        if let MetaspacePreTok::Metaspace {
            replacement: '▁',
            prepend,
            split: true,
        } = self.pre_tok
            && self.added_normalized.is_none()
            && self.sp_id != NONE
        {
            return match normalized {
                Cow::Borrowed(s) => prepend.count_raw_cached(s, base, cache, |word, prefix| {
                    self.count_metaspace_word_ex(word, prefix)
                }),
                Cow::Owned(ref s) => {
                    prepend.count_raw_with_ro_cache(s, base, cache.as_deref(), |word, prefix| {
                        self.count_metaspace_word_ex(word, prefix)
                    })
                }
            };
        }
        let _ = (seg_start, allow_prepend_at_zero);
        AddedMatcher::count_with(self.added_normalized.as_ref(), &normalized, |seg, start| {
            self.count_pretokenized(seg, base + start)
        })
    }

    /// Count an interior slice of a larger document (`orig_start > 0`), suppressing
    /// `PrependScheme::First` and synthetic leading `▁` prefixes at offset 0.
    pub(crate) fn count_interior(&self, text: &str) -> u64 {
        if text.is_empty() {
            return 0;
        }
        AddedMatcher::count_with(self.added_raw.as_ref(), text, |seg, start| {
            self.count_after_raw(seg, 1 + start, start, false)
        })
    }

    /// Count tokens treating all added/special tokens as ordinary literal text.
    pub(crate) fn count_ordinary(&self, text: &str) -> u64 {
        if text.is_empty() {
            return 0;
        }
        if self.simple_replace_space {
            let prepend_first = self.should_prepend(text, 0, true);
            let mut total = 0u64;
            self.for_each_streaming_chunk_ex(text, |is_single, s, e| {
                total += if is_single {
                    1
                } else {
                    self.count_raw_chunk_ex(&text[s..e], prepend_first && s == 0)
                };
                true
            });
            return total;
        }
        if self.metaspace_redundant_replace_space || self.ascii_asr_metaspace {
            return MergeCache::with_for_len(text.len(), |cache| {
                self.count_after_raw_cached(text, 0, 0, true, cache)
            });
        }
        let (normalized, stripped_leading) = apply_norm_steps_tracked(&self.norm_steps, text);
        self.count_pretokenized(&normalized, usize::from(stripped_leading))
    }

    fn count_after_raw(
        &self,
        segment: &str,
        orig_start: usize,
        seg_start: usize,
        allow_prepend_at_zero: bool,
    ) -> u64 {
        if segment.is_empty() {
            return 0;
        }
        if self.metaspace_redundant_replace_space || self.ascii_asr_metaspace {
            return MergeCache::with_for_len(segment.len(), |cache| {
                self.count_after_raw_cached(
                    segment,
                    orig_start,
                    seg_start,
                    allow_prepend_at_zero,
                    cache,
                )
            });
        }
        if self.simple_replace_space {
            return AddedMatcher::count_with(
                self.added_norm_non_space.as_ref(),
                segment,
                |seg, start| {
                    let prepend_sp =
                        self.should_prepend(seg, seg_start + start, allow_prepend_at_zero);
                    self.count_streaming_plain(seg, prepend_sp)
                },
            );
        }
        if self.precompiled_prepend_replace
            && let Some(NormStep::Precompiled(map)) = self.norm_steps.first()
        {
            let pre = map.normalize(segment);
            return self.count_streaming_plain(&pre, allow_prepend_at_zero || seg_start > 0);
        }
        let (normalized, stripped_leading) = apply_norm_steps_tracked(&self.norm_steps, segment);
        if normalized.is_empty() {
            return 0;
        }
        let base = orig_start.max(usize::from(stripped_leading));
        AddedMatcher::count_with(self.added_normalized.as_ref(), &normalized, |seg, start| {
            self.count_pretokenized(seg, base + start)
        })
    }

    fn count_pretokenized(&self, text: &str, orig_start: usize) -> u64 {
        if text.is_empty() {
            return 0;
        }
        match self.pre_tok {
            MetaspacePreTok::None => self.count_safe_split_span(text),
            MetaspacePreTok::SplitSpaceMergedPrev => {
                if !text.contains(' ') {
                    return self.count_safe_split_span(text);
                }
                let mut total = 0u64;
                let mut start = 0usize;
                for (i, b) in text.bytes().enumerate() {
                    if b == b' ' {
                        total += self.count_safe_split_span(&text[start..=i]);
                        start = i + 1;
                    }
                }
                if start < text.len() {
                    total += self.count_safe_split_span(&text[start..]);
                }
                total
            }
            MetaspacePreTok::Metaspace {
                replacement,
                prepend,
                split,
            } => {
                if split && replacement == '▁' && self.sp_id != NONE {
                    prepend.count_raw(text, orig_start, |word, prefix| {
                        self.count_raw_chunk_ex(word, prefix)
                    })
                } else {
                    prepend.count_normalized(text, orig_start, replacement, split, |word| {
                        self.count_safe_split_span(word)
                    })
                }
            }
        }
    }

    /// Split on algebraically proven zero-crossing `▁` and `\n` boundaries so long
    /// normalized documents run in L1 stack arrays instead of a giant global heap.
    fn count_safe_split_span(&self, span: &str) -> u64 {
        let bytes = span.as_bytes();
        let n = bytes.len();
        if n == 0 {
            return 0;
        }
        let mut total = 0u64;
        let mut chunk_start = 0usize;
        let mut i = 1usize;
        while i < n {
            let b = bytes[i];
            let split_sp = b == SP_BYTES[0]
                && i + 3 <= n
                && bytes[i + 1] == SP_BYTES[1]
                && bytes[i + 2] == SP_BYTES[2]
                && !self.sp_cross_prev[bytes[i - 1] as usize]
                && (i < 3 || &bytes[i - 3..i] != SP_BYTES);
            let split_nl = self.nl_safe_split && ((b == b'\n') != (bytes[i - 1] == b'\n'));
            if split_sp || split_nl {
                total += self.count_bpe_chunk(&span[chunk_start..i]);
                chunk_start = i;
                i += if split_sp { 3 } else { 1 };
            } else {
                i += 1;
            }
        }
        if chunk_start < n {
            total += self.count_bpe_chunk(&span[chunk_start..]);
        }
        total
    }

    fn count_streaming_plain(&self, segment: &str, prepend_sp: bool) -> u64 {
        if segment.is_empty() {
            return 0;
        }
        MergeCache::with_for_len(segment.len(), |cache| {
            self.count_streaming_plain_cached(segment, prepend_sp, cache)
        })
    }

    fn count_streaming_plain_cached<'a>(
        &self,
        segment: &'a str,
        prepend_sp: bool,
        mut cache: Option<&mut MergeCache<'a, u64>>,
    ) -> u64 {
        if segment.is_empty() {
            return 0;
        }
        let mut total = 0u64;
        visit_special_runs(
            segment,
            self.added_norm_sp_runs,
            self.added_norm_nl_runs,
            |is_run, rs, re| {
                if is_run {
                    total += 1;
                } else {
                    let sub = &segment[rs..re];
                    self.for_each_streaming_chunk_ex(sub, |is_single, s, e| {
                        if is_single {
                            total += 1;
                            return true;
                        }
                        let raw = &sub[s..e];
                        let prefix = prepend_sp && rs == 0 && s == 0;
                        if !prefix {
                            let rb = raw.as_bytes();
                            let rlen = rb.len();
                            if rlen == 1 {
                                let b0 = rb[0];
                                if b0 < 128 && self.ascii_sp_ids[b0 as usize] != NONE {
                                    total += 1;
                                    return true;
                                }
                            } else if rlen == 2 {
                                let b0 = rb[0];
                                let b1 = rb[1];
                                if (b0 | b1) < 128
                                    && self.ascii_sp_ids[b0 as usize] != NONE
                                    && self.ascii_sp_ids[b1 as usize] != NONE
                                {
                                    total += if self.ascii_sp_pairs
                                        [((b0 as usize) << 7) | (b1 as usize)]
                                        .0
                                        != NONE
                                    {
                                        1
                                    } else {
                                        2
                                    };
                                    return true;
                                }
                            } else if rlen <= VERIFIED_SINGLE_MAX_BYTES
                                && let Some(vs) = &self.verified_single
                            {
                                if vs.contains(rb) {
                                    total += 1;
                                    return true;
                                }
                                if rlen == 3 {
                                    let b0 = rb[0];
                                    let b1 = rb[1];
                                    let b2 = rb[2];
                                    if (b0 | b1 | b2) < 128
                                        && self.ascii_sp_ids[b0 as usize] != NONE
                                        && self.ascii_sp_ids[b1 as usize] != NONE
                                        && self.ascii_sp_ids[b2 as usize] != NONE
                                    {
                                        let r0 = self.ascii_sp_pairs
                                            [((b0 as usize) << 7) | (b1 as usize)]
                                            .0;
                                        let r1 = self.ascii_sp_pairs
                                            [((b1 as usize) << 7) | (b2 as usize)]
                                            .0;
                                        total += if r0 != NONE || r1 != NONE { 2 } else { 3 };
                                        return true;
                                    }
                                }
                            }
                            if let Some(cache) = cache.as_deref_mut() {
                                total += cache
                                    .count(rb, || self.count_bpe_chunk_uncached(raw, true, false));
                                return true;
                            }
                            total += self.count_bpe_chunk_uncached(raw, true, false);
                            return true;
                        }
                        total += self.count_raw_chunk_ex(raw, prefix);
                        true
                    });
                }
                true
            },
        );
        total
    }

    /// Stream raw-text chunks on mathematically proven zero-crossing boundaries (both any
    /// non-crossing ASCII pair via the 2 KiB `ascii_cross` L1 bitset, dominant pure-space
    /// BPE runs via `bpe_sp_runs`, and non-ASCII `▁`/`\n` seams) without allocating a
    /// full-document `escape_spaces` copy.
    ///
    /// Passes `is_known_single = true` when a dominant pure-space run (`2..=63` spaces) is
    /// proven to collapse to exactly one BPE token with zero neighbor merges.
    fn for_each_streaming_chunk_ex(
        &self,
        segment: &str,
        mut f: impl FnMut(bool, usize, usize) -> bool,
    ) {
        let bytes = segment.as_bytes();
        let n = bytes.len();
        if n == 0 {
            return;
        }
        let bpe_sp_runs = self.bpe_sp_runs;
        let level = crate::backends::simd_scan::SimdLevel::detect_if(n >= 128);
        let mut simd_resume = if level.is_active() { 1 } else { usize::MAX };
        let mut chunk_start = 0usize;
        let mut i = 1usize;
        while i < n {
            if i >= simd_resume
                && i + 64 <= n
                && (bytes[i - 1] | bytes[i]) < 128
                && let Some(chunk) = bytes
                    .get(i..i + 64)
                    .and_then(|s| <&[u8; 64]>::try_from(s).ok())
            {
                if let Some((sp_mask, _, _, ascii_len)) =
                    crate::backends::simd_scan::classify_metaspace_ascii_64(level, chunk)
                {
                    let sp2 = if bpe_sp_runs != 0 {
                        (sp_mask & (sp_mask << 1))
                            | u64::from(bytes[i - 1] == b' ' && (sp_mask & 1) != 0)
                    } else {
                        0
                    };
                    let sp2_pos = if sp2 == 0 {
                        64
                    } else {
                        // Stop right at the second space of the first `"  "` pair so scalar
                        // consumes the entire run without re-invoking SIMD on every byte.
                        sp2.trailing_zeros() as usize
                    };
                    let limit = (ascii_len as usize).min(sp2_pos);
                    let mut prev = bytes[i - 1];
                    let base = i;
                    for (off, &b) in chunk[..limit].iter().enumerate() {
                        if !self.ascii_pair_crosses(prev, b) {
                            let cut = base + off;
                            if !f(false, chunk_start, cut) {
                                return;
                            }
                            chunk_start = cut;
                        }
                        prev = b;
                    }
                    i = base + limit;
                    if limit == 64 {
                        continue;
                    }
                    if limit == sp2_pos {
                        // Scalar branch below immediately handles the `"  "` run at `i`.
                        simd_resume = i + 1;
                    }
                } else {
                    // Non-ASCII byte inside `[i+1..i+8]`: skip only those bytes.
                    simd_resume = i + 8;
                }
            }
            let b = bytes[i];
            let prev = bytes[i - 1];
            if (prev | b) < 128 {
                if bpe_sp_runs != 0 && prev == b' ' && b == b' ' {
                    let sp_start = i - 1;
                    let mut sp_end = i + 1;
                    while sp_end < n && bytes[sp_end] == b' ' {
                        sp_end += 1;
                    }
                    let run_len = sp_end - sp_start;
                    if run_len <= 63
                        && ((bpe_sp_runs >> run_len) & 1) != 0
                        && (sp_start < 3 || &bytes[sp_start - 3..sp_start] != SP_BYTES)
                        && (sp_end + 3 > n || &bytes[sp_end..sp_end + 3] != SP_BYTES)
                    {
                        if sp_start > chunk_start && !f(false, chunk_start, sp_start) {
                            return;
                        }
                        if !f(true, sp_start, sp_end) {
                            return;
                        }
                        chunk_start = sp_end;
                        i = sp_end + 1;
                        continue;
                    }
                    i = sp_end;
                    continue;
                }
                if !self.ascii_pair_crosses(prev, b) {
                    if !f(false, chunk_start, i) {
                        return;
                    }
                    chunk_start = i;
                }
                i += 1;
                continue;
            }
            let is_space = b == b' ';
            let is_raw_sp = !is_space
                && b == SP_BYTES[0]
                && i + 3 <= n
                && bytes[i + 1] == SP_BYTES[1]
                && bytes[i + 2] == SP_BYTES[2];
            let split_sp = (is_space || is_raw_sp)
                && prev != b' '
                && !self.sp_cross_prev[prev as usize]
                && (i < 3 || &bytes[i - 3..i] != SP_BYTES);
            let split_nl = self.nl_safe_split && ((b == b'\n') != (prev == b'\n'));
            if split_sp || split_nl {
                if !f(false, chunk_start, i) {
                    return;
                }
                chunk_start = i;
                i += if is_raw_sp { 3 } else { 1 };
            } else {
                i += 1;
            }
        }
        if chunk_start < n {
            f(false, chunk_start, n);
        }
    }

    /// Fast leaf counter for an indivisible raw chunk (does not re-split on `ascii_cross`).
    #[inline(always)]
    fn count_raw_chunk_leaf(&self, raw: &str, prepend_sp: bool) -> u64 {
        let bytes = raw.as_bytes();
        let n = bytes.len();
        if n == 0 {
            return u64::from(prepend_sp && self.sp_id != NONE);
        }
        if !prepend_sp {
            if n == 1 {
                let b = bytes[0];
                if b < 128 && self.ascii_sp_ids[b as usize] != NONE {
                    return 1;
                }
            } else if n == 2 {
                let b0 = bytes[0];
                let b1 = bytes[1];
                if (b0 | b1) < 128
                    && self.ascii_sp_ids[b0 as usize] != NONE
                    && self.ascii_sp_ids[b1 as usize] != NONE
                {
                    return if self.ascii_sp_pairs[((b0 as usize) << 7) | (b1 as usize)].0 != NONE {
                        1
                    } else {
                        2
                    };
                }
            }
            if n <= VERIFIED_SINGLE_MAX_BYTES
                && let Some(vs) = &self.verified_single
            {
                if vs.contains(bytes) {
                    return 1;
                }
                if n == 3 {
                    let b0 = bytes[0];
                    let b1 = bytes[1];
                    let b2 = bytes[2];
                    if (b0 | b1 | b2) < 128
                        && (b0 == b' ' || self.ascii_ids[b0 as usize] != NONE)
                        && (b1 == b' ' || self.ascii_ids[b1 as usize] != NONE)
                        && (b2 == b' ' || self.ascii_ids[b2 as usize] != NONE)
                        && (self.sp_id != NONE || (b0 != b' ' && b1 != b' ' && b2 != b' '))
                    {
                        let r0 = self.ascii_sp_pairs[((b0 as usize) << 7) | (b1 as usize)].0;
                        let r1 = self.ascii_sp_pairs[((b1 as usize) << 7) | (b2 as usize)].0;
                        return if r0 != NONE || r1 != NONE { 2 } else { 3 };
                    }
                }
            }
            return self.count_bpe_chunk_uncached(raw, true, false);
        }
        if n == 1 {
            let b = bytes[0];
            if b < 128 && self.sp_id != NONE && self.ascii_sp_ids[b as usize] != NONE {
                return if self.ascii_sp_pairs[((b' ' as usize) << 7) | (b as usize)].0 != NONE {
                    1
                } else {
                    2
                };
            }
        }
        let raw_len = 1 + n;
        if raw_len <= VERIFIED_SINGLE_MAX_BYTES
            && let Some(vs) = &self.verified_single
        {
            let mut probe = [0u8; VERIFIED_SINGLE_MAX_BYTES];
            probe[0] = b' ';
            probe[1..raw_len].copy_from_slice(bytes);
            if vs.contains(&probe[..raw_len]) {
                return 1;
            }
        }
        self.count_bpe_chunk_uncached(raw, true, true)
    }

    /// Count a raw `Metaspace(split=true)` word (already missed `MergeCache`): checks 1–2B and
    /// `verified_single` first, then splits longer ASCII compound words (e.g. Rust identifiers,
    /// paths, punctuation runs) on proven zero-crossing `ascii_cross` / isolated-`<unk>` seams so
    /// each subword hits `verified_single` instead of running a full-word BPE merge.
    #[inline]
    fn count_metaspace_word_ex(&self, raw: &str, prepend_sp: bool) -> u64 {
        self.count_metaspace_word_ex_dual(raw, prepend_sp, None)
    }

    #[inline]
    fn count_metaspace_word_ex_dual<'a>(
        &self,
        raw: &'a str,
        prepend_sp: bool,
        mut cache: Option<&mut MergeCache<'a, u64>>,
    ) -> u64 {
        let bytes = raw.as_bytes();
        let n = bytes.len();
        if n <= 3 || self.sp_id == NONE || !bytes.is_ascii() {
            return self.count_raw_chunk_leaf(raw, prepend_sp);
        }
        if !prepend_sp {
            if n <= VERIFIED_SINGLE_MAX_BYTES
                && self
                    .verified_single
                    .as_ref()
                    .is_some_and(|vs| vs.contains(bytes))
            {
                return 1;
            }
        } else {
            let raw_len = 1 + n;
            if raw_len <= VERIFIED_SINGLE_MAX_BYTES
                && let Some(vs) = &self.verified_single
            {
                let mut probe = [0u8; VERIFIED_SINGLE_MAX_BYTES];
                probe[0] = b' ';
                probe[1..raw_len].copy_from_slice(bytes);
                if vs.contains(&probe[..raw_len]) {
                    return 1;
                }
            }
        }
        let unk_iso = self.unk_isolated;
        let mut total = 0u64;
        let mut sub_start = 0usize;
        let mut sub_prepend = prepend_sp;
        let mut i = 0usize;
        let mut emit_sub = |sub: &'a str, sub_pre: bool| -> u64 {
            if sub.len() >= 3
                && let Some(c) = cache.as_deref_mut()
            {
                return c.count_dual(sub.as_bytes(), sub_pre, || {
                    self.count_raw_chunk_leaf(sub, sub_pre)
                });
            }
            self.count_raw_chunk_leaf(sub, sub_pre)
        };
        // If the prepended virtual `'▁'` cannot merge with `bytes[0]`, emit it immediately.
        if sub_prepend {
            let b0 = bytes[0];
            if (unk_iso && b0 != b' ' && self.ascii_ids[b0 as usize] == NONE)
                || !self.ascii_pair_crosses(b' ', b0)
            {
                total += 1;
                sub_prepend = false;
            }
        }
        while i < n {
            let b = bytes[i];
            if unk_iso && b != b' ' && self.ascii_ids[b as usize] == NONE {
                if i > sub_start {
                    total += emit_sub(&raw[sub_start..i], sub_prepend);
                }
                let unk_start = i;
                i += 1;
                while i < n && bytes[i] != b' ' && self.ascii_ids[bytes[i] as usize] == NONE {
                    i += 1;
                }
                total += if self.fuse_unk {
                    1
                } else {
                    (i - unk_start) as u64
                };
                sub_start = i;
                sub_prepend = false;
                continue;
            }
            if i > sub_start && !self.ascii_pair_crosses(bytes[i - 1], b) {
                total += emit_sub(&raw[sub_start..i], sub_prepend);
                sub_start = i;
                sub_prepend = false;
            }
            i += 1;
        }
        if sub_start == 0 && sub_prepend == prepend_sp {
            // Whole word stayed intact (already missed `verified_single` above).
            return total + self.count_bpe_chunk_uncached(raw, true, prepend_sp);
        }
        if sub_start < n {
            total += emit_sub(&raw[sub_start..n], sub_prepend);
        }
        total
    }

    #[inline(always)]
    fn count_raw_chunk_ex(&self, raw: &str, prepend_sp: bool) -> u64 {
        self.count_raw_chunk_leaf(raw, prepend_sp)
    }

    #[inline(always)]
    fn count_bpe_chunk(&self, chunk: &str) -> u64 {
        let bytes = chunk.as_bytes();
        if bytes.len() == 1 && bytes[0] < 128 && self.ascii_ids[bytes[0] as usize] != NONE {
            return 1;
        }
        if bytes.len() <= VERIFIED_SINGLE_MAX_BYTES
            && self
                .verified_single
                .as_ref()
                .is_some_and(|vs| vs.contains(bytes))
        {
            return 1;
        }
        self.count_bpe_chunk_uncached(chunk, false, false)
    }

    fn count_bpe_chunk_uncached(&self, chunk: &str, map_spaces: bool, prepend_sp: bool) -> u64 {
        let bytes = chunk.as_bytes();
        // Fast ASCII path (plus leading `▁` + ASCII for normalized load-time verification):
        // bypasses UTF-8 decoding and HashMap lookups, seeding initial pair ranks from L2 `ascii_sp_pairs`.
        if map_spaces {
            let (has_sp, rest) = if !prepend_sp && self.sp_id != NONE && bytes.starts_with(SP_BYTES)
            {
                (true, &bytes[3..])
            } else {
                (prepend_sp && self.sp_id != NONE, bytes)
            };
            let total_len = usize::from(has_sp) + rest.len();
            if total_len <= MEDIUM_CHUNK_MAX_SYMS && rest.is_ascii() {
                if total_len <= COMPACT_CHUNK_MAX_SYMS {
                    if let Some(cnt) =
                        self.count_ascii_raw_n::<COMPACT_CHUNK_MAX_SYMS>(rest, has_sp)
                    {
                        return cnt as u64;
                    }
                } else if total_len <= MID_CHUNK_MAX_SYMS {
                    if let Some(cnt) = self.count_ascii_raw_n::<MID_CHUNK_MAX_SYMS>(rest, has_sp) {
                        return cnt as u64;
                    }
                } else if total_len <= SMALL_CHUNK_MAX_SYMS {
                    if let Some(cnt) = crate::backends::hf_bpe::merge_heap_ascii_sp_u8_count::<
                        SMALL_CHUNK_MAX_SYMS,
                        128,
                    >(
                        &self.ascii_sp_ids,
                        self.sp_id,
                        &self.merges,
                        &self.ascii_sp_pairs,
                        rest,
                        has_sp,
                    ) {
                        return cnt as u64;
                    }
                } else if let Some(cnt) = crate::backends::hf_bpe::merge_heap_ascii_sp_u8_count::<
                    MEDIUM_CHUNK_MAX_SYMS,
                    512,
                >(
                    &self.ascii_sp_ids,
                    self.sp_id,
                    &self.merges,
                    &self.ascii_sp_pairs,
                    rest,
                    has_sp,
                ) {
                    return cnt as u64;
                }
            }
        } else if !prepend_sp && self.sp_id != NONE {
            let (has_sp, rest) = if bytes.starts_with(SP_BYTES) {
                (true, &bytes[3..])
            } else {
                (false, bytes)
            };
            let total_len = usize::from(has_sp) + rest.len();
            if total_len <= MEDIUM_CHUNK_MAX_SYMS && rest.is_ascii() && !rest.contains(&b' ') {
                if total_len <= COMPACT_CHUNK_MAX_SYMS {
                    if let Some(cnt) =
                        self.count_ascii_raw_n::<COMPACT_CHUNK_MAX_SYMS>(rest, has_sp)
                    {
                        return cnt as u64;
                    }
                } else if total_len <= MID_CHUNK_MAX_SYMS {
                    if let Some(cnt) = self.count_ascii_raw_n::<MID_CHUNK_MAX_SYMS>(rest, has_sp) {
                        return cnt as u64;
                    }
                } else if total_len <= SMALL_CHUNK_MAX_SYMS {
                    if let Some(cnt) = crate::backends::hf_bpe::merge_heap_ascii_sp_u8_count::<
                        SMALL_CHUNK_MAX_SYMS,
                        128,
                    >(
                        &self.ascii_sp_ids,
                        self.sp_id,
                        &self.merges,
                        &self.ascii_sp_pairs,
                        rest,
                        has_sp,
                    ) {
                        return cnt as u64;
                    }
                } else if let Some(cnt) = crate::backends::hf_bpe::merge_heap_ascii_sp_u8_count::<
                    MEDIUM_CHUNK_MAX_SYMS,
                    512,
                >(
                    &self.ascii_sp_ids,
                    self.sp_id,
                    &self.merges,
                    &self.ascii_sp_pairs,
                    rest,
                    has_sp,
                ) {
                    return cnt as u64;
                }
            }
        }

        let mut small = [0u32; SMALL_CHUNK_MAX_SYMS];
        let mut len = 0usize;
        let mut prev_unk = false;
        let mut overflow: Option<Vec<u32>> = None;

        if prepend_sp && self.sp_id != NONE {
            small[0] = self.sp_id;
            len = 1;
        }

        for raw_ch in chunk.chars() {
            let direct = if map_spaces && raw_ch == ' ' {
                (self.sp_id != NONE).then_some(self.sp_id)
            } else if (raw_ch as u32) < 128 {
                let id = self.ascii_ids[raw_ch as usize];
                (id != NONE).then_some(id)
            } else if raw_ch == '▁' {
                (self.sp_id != NONE).then_some(self.sp_id)
            } else {
                self.char_ids.get(&raw_ch).copied()
            };
            let mut buf = [0u8; 4];
            if let Some(id) = direct {
                prev_unk = false;
                push_sym(&mut small, &mut len, &mut overflow, id);
            } else {
                let ch = if map_spaces && raw_ch == ' ' {
                    '▁'
                } else {
                    raw_ch
                };
                if let Some((bf, enc)) = self.byte_fallback_ids.as_ref().and_then(|bf| {
                    let enc = ch.encode_utf8(&mut buf).as_bytes();
                    enc.iter()
                        .all(|&b| bf[b as usize] != NONE)
                        .then_some((bf, enc))
                }) {
                    prev_unk = false;
                    for &b in enc {
                        push_sym(&mut small, &mut len, &mut overflow, bf[b as usize]);
                    }
                } else if let Some(unk) = self.unk_id {
                    if !(self.fuse_unk && prev_unk) {
                        push_sym(&mut small, &mut len, &mut overflow, unk);
                    }
                    prev_unk = true;
                }
            }
        }

        if let Some(syms) = overflow {
            self.merge_large_ids(&syms) as u64
        } else {
            self.merge_small_ids(&mut small, len) as u64
        }
    }

    #[inline(always)]
    fn count_ascii_raw_n<const N: usize>(&self, bytes: &[u8], prepend_sp: bool) -> Option<usize> {
        let mut ids = [0u32; N];
        let mut len = 0usize;
        if prepend_sp {
            ids[0] = self.sp_id;
            len = 1;
        }
        for &b in bytes {
            let id = self.ascii_sp_ids[b as usize];
            if id == NONE {
                return None;
            }
            ids[len] = id;
            len += 1;
        }
        if len <= 1 {
            return Some(len);
        }
        if len == 2 {
            let (b0, b1) = if prepend_sp {
                (b' ', bytes[0])
            } else {
                (bytes[0], bytes[1])
            };
            let k = ((b0 as usize) << 7) | (b1 as usize);
            return Some(if self.ascii_sp_pairs[k].0 != NONE {
                1
            } else {
                2
            });
        }
        let mut ranks = [NONE; N];
        let mut merged_ids = [0u32; N];
        if prepend_sp {
            let (rank, mid) = self.ascii_sp_pairs[((b' ' as usize) << 7) | (bytes[0] as usize)];
            ranks[0] = rank;
            merged_ids[0] = mid;
            for i in 0..bytes.len() - 1 {
                let (rank, mid) =
                    self.ascii_sp_pairs[((bytes[i] as usize) << 7) | (bytes[i + 1] as usize)];
                ranks[i + 1] = rank;
                merged_ids[i + 1] = mid;
            }
        } else {
            for i in 0..bytes.len() - 1 {
                let (rank, mid) =
                    self.ascii_sp_pairs[((bytes[i] as usize) << 7) | (bytes[i + 1] as usize)];
                ranks[i] = rank;
                merged_ids[i] = mid;
            }
        }
        Some(self.finish_small_merges(&mut ids, &mut ranks, &mut merged_ids, len))
    }

    #[inline]
    fn merge_small_ids(&self, ids: &mut [u32; SMALL_CHUNK_MAX_SYMS], len: usize) -> usize {
        if len <= 1 {
            return len;
        }
        if len == 2 {
            return if self.merges.get(ids[0], ids[1]).is_some() {
                1
            } else {
                2
            };
        }
        if len <= COMPACT_CHUNK_MAX_SYMS {
            let mut small = [0u32; COMPACT_CHUNK_MAX_SYMS];
            small[..len].copy_from_slice(&ids[..len]);
            let mut ranks = [NONE; COMPACT_CHUNK_MAX_SYMS];
            let mut merged_ids = [0u32; COMPACT_CHUNK_MAX_SYMS];
            for i in 0..len - 1 {
                if let Some((rank, mid)) = self.merges.get(small[i], small[i + 1]) {
                    ranks[i] = rank;
                    merged_ids[i] = mid;
                }
            }
            return self.finish_small_merges(&mut small, &mut ranks, &mut merged_ids, len);
        }
        if len <= MID_CHUNK_MAX_SYMS {
            let mut mid_buf = [0u32; MID_CHUNK_MAX_SYMS];
            mid_buf[..len].copy_from_slice(&ids[..len]);
            let mut ranks = [NONE; MID_CHUNK_MAX_SYMS];
            let mut merged_ids = [0u32; MID_CHUNK_MAX_SYMS];
            for i in 0..len - 1 {
                if let Some((rank, mid)) = self.merges.get(mid_buf[i], mid_buf[i + 1]) {
                    ranks[i] = rank;
                    merged_ids[i] = mid;
                }
            }
            return self.finish_small_merges(&mut mid_buf, &mut ranks, &mut merged_ids, len);
        }
        self.merge_large_ids(&ids[..len])
    }

    #[inline(always)]
    fn finish_small_merges<const N: usize>(
        &self,
        ids: &mut [u32; N],
        ranks: &mut [u32; N],
        merged_ids: &mut [u32; N],
        mut len: usize,
    ) -> usize {
        while len > 1 {
            let mut best_rank = NONE;
            let mut best_idx = 0usize;
            for (i, &r) in ranks[..len - 1].iter().enumerate() {
                if r < best_rank {
                    best_rank = r;
                    best_idx = i;
                }
            }
            if best_rank == NONE {
                break;
            }
            ids[best_idx] = merged_ids[best_idx];
            if best_idx + 2 < len {
                ids.copy_within(best_idx + 2..len, best_idx + 1);
            }
            if best_idx + 2 < len - 1 {
                ranks.copy_within(best_idx + 2..len - 1, best_idx + 1);
                merged_ids.copy_within(best_idx + 2..len - 1, best_idx + 1);
            }
            len -= 1;
            if best_idx > 0 {
                if let Some((rank, mid)) = self.merges.get(ids[best_idx - 1], ids[best_idx]) {
                    ranks[best_idx - 1] = rank;
                    merged_ids[best_idx - 1] = mid;
                } else {
                    ranks[best_idx - 1] = NONE;
                }
            }
            if best_idx + 1 < len {
                if let Some((rank, mid)) = self.merges.get(ids[best_idx], ids[best_idx + 1]) {
                    ranks[best_idx] = rank;
                    merged_ids[best_idx] = mid;
                } else {
                    ranks[best_idx] = NONE;
                }
            }
        }
        len
    }

    fn merge_large_ids(&self, initial: &[u32]) -> usize {
        crate::backends::hf_bpe::merge_large_ids(&self.merges, initial)
    }
}

/// Split `span` on `LeftmostLongest` runs of consecutive `' '` / `'▁'` characters matching
/// any set bit `k` (`2..=63`) in `sp_run_mask`. When `sp_run_mask == 0`, calls `f(false, 0, span.len())`.
pub(crate) fn visit_space_run_splits(
    span: &str,
    sp_run_mask: u64,
    mut f: impl FnMut(bool, usize, usize) -> bool,
) {
    if span.is_empty() {
        return;
    }
    if sp_run_mask == 0 {
        f(false, 0, span.len());
        return;
    }
    let bytes = span.as_bytes();
    let n = bytes.len();
    if memchr::memchr(SP_BYTES[0], bytes).is_none() {
        let mut cursor = 0usize;
        let mut i = 0usize;
        while i + 2 <= n {
            let Some(rel) = memchr::memmem::find(&bytes[i..], b"  ") else {
                break;
            };
            let run_start = i + rel;
            let mut cur = run_start + 2;
            while cur < n && bytes[cur] == b' ' {
                cur += 1;
            }
            let total_units = cur - run_start;
            let max_check = total_units.min(63);
            let avail_mask = sp_run_mask & ((u64::MAX >> (63 - max_check)) & !3u64);
            if avail_mask == 0 {
                i = cur;
                continue;
            }
            if run_start > cursor && !f(false, cursor, run_start) {
                return;
            }
            let mut pos = run_start;
            while cur - pos >= 2 {
                let rem = (cur - pos).min(63);
                let m = sp_run_mask & ((u64::MAX >> (63 - rem)) & !3u64);
                if m == 0 {
                    break;
                }
                let take = 63 - m.leading_zeros() as usize;
                if !f(true, pos, pos + take) {
                    return;
                }
                pos += take;
            }
            cursor = pos;
            i = cur;
        }
        if cursor < n {
            f(false, cursor, n);
        }
        return;
    }
    let mut cursor = 0usize;
    let mut i = 0usize;
    while i < n {
        let b = bytes[i];
        let unit_len = if b == b' ' {
            1
        } else if b == SP_BYTES[0]
            && i + 3 <= n
            && bytes[i + 1] == SP_BYTES[1]
            && bytes[i + 2] == SP_BYTES[2]
        {
            3
        } else {
            i += 1;
            continue;
        };
        let run_start = i;
        let mut cur = i + unit_len;
        // Fast check: single space/metaspace (99.9% of spaces) never matches a `>= 2` run.
        let next_is_sp = cur < n
            && (bytes[cur] == b' '
                || (bytes[cur] == SP_BYTES[0]
                    && cur + 3 <= n
                    && bytes[cur + 1] == SP_BYTES[1]
                    && bytes[cur + 2] == SP_BYTES[2]));
        if !next_is_sp {
            i = cur;
            continue;
        }
        // Collect space/metaspace offsets into an O(1)-memory stack buffer, greedily
        // flushing max-length chunks whenever a run reaches the largest registered pattern.
        let max_k = 63 - (sp_run_mask & !3u64).leading_zeros() as usize;
        let mut starts = [0usize; 64];
        starts[0] = run_start;
        starts[1] = cur;
        let mut slen = 2usize;
        let mut emitted_prefix = false;
        while cur < n {
            if slen - 1 == max_k {
                if !emitted_prefix {
                    if run_start > cursor && !f(false, cursor, run_start) {
                        return;
                    }
                    emitted_prefix = true;
                }
                if !f(true, starts[0], starts[max_k]) {
                    return;
                }
                starts[0] = starts[max_k];
                slen = 1;
            }
            if bytes[cur] == b' ' {
                cur += 1;
                starts[slen] = cur;
                slen += 1;
            } else if bytes[cur] == SP_BYTES[0]
                && cur + 3 <= n
                && bytes[cur + 1] == SP_BYTES[1]
                && bytes[cur + 2] == SP_BYTES[2]
            {
                cur += 3;
                starts[slen] = cur;
                slen += 1;
            } else {
                break;
            }
        }
        let total_units = slen - 1;
        if !emitted_prefix {
            let max_check = total_units.min(63);
            let avail_mask = sp_run_mask & ((u64::MAX >> (63 - max_check)) & !3u64);
            if avail_mask == 0 {
                i = cur;
                continue;
            }
            if run_start > cursor && !f(false, cursor, run_start) {
                return;
            }
        }
        let mut idx = 0usize;
        while total_units - idx >= 2 {
            let rem = (total_units - idx).min(63);
            let m = sp_run_mask & ((u64::MAX >> (63 - rem)) & !3u64);
            if m == 0 {
                break;
            }
            let take = 63 - m.leading_zeros() as usize;
            if !f(true, starts[idx], starts[idx + take]) {
                return;
            }
            idx += take;
        }
        cursor = starts[idx];
        i = cur;
    }
    if cursor < n {
        f(false, cursor, n);
    }
}

/// Split `span` on both `LeftmostLongest` `\n`-runs (`nl_run_mask`, bits `1..=63`) and
/// `' '` / `'▁'`-runs (`sp_run_mask`, bits `2..=63`).
pub(crate) fn visit_special_runs(
    span: &str,
    sp_run_mask: u64,
    nl_run_mask: u64,
    mut f: impl FnMut(bool, usize, usize) -> bool,
) {
    if span.is_empty() {
        return;
    }
    if nl_run_mask == 0 {
        visit_space_run_splits(span, sp_run_mask, f);
        return;
    }
    let bytes = span.as_bytes();
    let n = bytes.len();
    let mut cursor = 0usize;
    let mut search = 0usize;
    while search < n {
        let Some(rel) = memchr::memchr(b'\n', &bytes[search..]) else {
            break;
        };
        let run_start = search + rel;
        let mut run_end = run_start + 1;
        while run_end < n && bytes[run_end] == b'\n' {
            run_end += 1;
        }
        let mut cur = run_start;
        let mut rem = run_end - run_start;
        while rem > 0 {
            let cap = rem.min(63);
            let allowed = nl_run_mask & ((1u64 << cap) | ((1u64 << cap) - 1));
            if allowed == 0 {
                break;
            }
            let take = 63 - allowed.leading_zeros() as usize;
            if cur > cursor {
                let mut cont = true;
                visit_space_run_splits(&span[cursor..cur], sp_run_mask, |is_sp, ss, se| {
                    cont = f(is_sp, cursor + ss, cursor + se);
                    cont
                });
                if !cont {
                    return;
                }
            }
            if !f(true, cur, cur + take) {
                return;
            }
            cur += take;
            cursor = cur;
            rem -= take;
        }
        search = run_end;
    }
    if cursor < n {
        visit_space_run_splits(&span[cursor..n], sp_run_mask, |is_sp, ss, se| {
            f(is_sp, cursor + ss, cursor + se)
        });
    }
}

/// Find safe zero-crossing split boundaries for intra-document Metaspace/SPM parallelism.
/// Adapts dynamically to `rayon::current_num_threads()` (zero overhead when `<= 1`).
/// Prefers `\n` boundaries and optionally falls back to proven `!sp_cross_prev` space boundaries
/// on single-line inputs.
#[cfg(feature = "parallel")]
pub(crate) fn find_safe_metaspace_splits(
    text: &str,
    sp_cross_prev: &[bool; 256],
    min_chunk_bytes: usize,
    allow_space_fallback: bool,
) -> Vec<usize> {
    crate::backends::find_parallel_splits(text, min_chunk_bytes, |bytes, start, limit| {
        let n = bytes.len();
        let lim = limit.min(n);
        let mut scan = start.max(1) - 1;
        while scan + 1 < lim {
            let Some(rel) = memchr::memchr(b'\n', &bytes[scan..lim - 1]) else {
                break;
            };
            let pos = scan + rel + 1;
            let b = bytes[pos];
            if b != b'\n' && b != b'\r' && (b & 0xC0) != 0x80 {
                return Some(pos);
            }
            scan = pos;
        }
        if allow_space_fallback {
            let mut scan = start.max(1);
            while scan < lim {
                let Some(rel) = memchr::memchr(b' ', &bytes[scan..lim]) else {
                    break;
                };
                let pos = scan + rel;
                let prev = bytes[pos - 1];
                if prev != b' '
                    && !sp_cross_prev[prev as usize]
                    && (pos < 3 || &bytes[pos - 3..pos] != SP_BYTES)
                {
                    return Some(pos);
                }
                scan = pos + 1;
            }
        }
        None
    })
}

#[inline]
fn decode_byte_fallback(b: &[u8]) -> Option<u8> {
    if b.len() != 6 || &b[..3] != b"<0x" || b[5] != b'>' {
        return None;
    }
    let hex = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'A'..=b'F' => Some(c - b'A' + 10),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    };
    Some((hex(b[3])? << 4) | hex(b[4])?)
}

#[inline(always)]
fn push_sym(
    small: &mut [u32; SMALL_CHUNK_MAX_SYMS],
    len: &mut usize,
    overflow: &mut Option<Vec<u32>>,
    id: u32,
) {
    if let Some(vec) = overflow.as_mut() {
        vec.push(id);
    } else if *len < SMALL_CHUNK_MAX_SYMS {
        small[*len] = id;
        *len += 1;
    } else {
        let mut vec = Vec::with_capacity(SMALL_CHUNK_MAX_SYMS * 2);
        vec.extend_from_slice(small);
        vec.push(id);
        *overflow = Some(vec);
    }
}

pub(crate) fn parse_norm_steps(norm: &RawNorm, out: &mut Vec<NormStep>) -> Result<bool, Error> {
    const MAX_NORM_STEPS: usize = 32;
    const MAX_NORM_EXPANSION: usize = 256;
    let mut expansion = 1usize;
    parse_norm_steps_bounded(
        norm,
        out,
        0,
        &mut expansion,
        MAX_NORM_STEPS,
        MAX_NORM_EXPANSION,
    )
}

fn parse_norm_steps_bounded(
    norm: &RawNorm,
    out: &mut Vec<NormStep>,
    depth: usize,
    expansion: &mut usize,
    max_steps: usize,
    max_expansion: usize,
) -> Result<bool, Error> {
    if depth > 16 || out.len() >= max_steps {
        return Err(Error::Artifact(
            "normalizer nesting or step count exceeds safety limit".into(),
        ));
    }
    match norm.kind.as_str() {
        "Sequence" => {
            if norm.normalizers.len() > max_steps {
                return Err(Error::Artifact(
                    "normalizer sequence exceeds safety limit".into(),
                ));
            }
            for sub in &norm.normalizers {
                if !parse_norm_steps_bounded(
                    sub,
                    out,
                    depth + 1,
                    expansion,
                    max_steps,
                    max_expansion,
                )? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        "Replace" => {
            let Some(ref pat) = norm.pattern else {
                return Ok(false);
            };
            let to = norm.content.clone().unwrap_or_default();
            if let Some(ref s) = pat.string {
                // Reject empty-string replacement or exponential amplification chains (e.g. 35× "a" -> "aa").
                if s.is_empty() {
                    return Err(Error::Artifact(
                        "empty-string Replace normalizer is not permitted".into(),
                    ));
                }
                if to.len() > s.len() {
                    let factor = to.len().div_ceil(s.len());
                    *expansion = expansion.saturating_mul(factor);
                    if *expansion > max_expansion {
                        return Err(Error::Artifact(
                            "normalizer expansion factor exceeds safety limit".into(),
                        ));
                    }
                }
                out.push(NormStep::ReplaceString {
                    from: s.clone(),
                    to,
                });
                Ok(true)
            } else if let Some(ref r) = pat.regex {
                let regex = Regex::new(r).map_err(|e| Error::Artifact(e.to_string()))?;
                // Reject empty-matching regexes and cap cumulative amplification against OOM bombs.
                if regex.is_match("") || to.len() > 64 {
                    return Err(Error::Artifact(
                        "unsafe regex Replace normalizer exceeds safety limit".into(),
                    ));
                }
                if to.len() > 1 {
                    *expansion = expansion.saturating_mul(to.len());
                    if *expansion > max_expansion {
                        return Err(Error::Artifact(
                            "normalizer expansion factor exceeds safety limit".into(),
                        ));
                    }
                }
                out.push(NormStep::ReplaceRegex { regex, to });
                Ok(true)
            } else {
                Ok(false)
            }
        }
        "Prepend" => {
            let Some(ref p) = norm.prepend else {
                return Ok(false);
            };
            if p.len() > 64 {
                return Err(Error::Artifact(
                    "Prepend normalizer string exceeds 64-byte safety limit".into(),
                ));
            }
            out.push(NormStep::Prepend(p.clone()));
            Ok(true)
        }
        "Strip" => {
            out.push(NormStep::Strip {
                left: norm.strip_left.unwrap_or(true),
                right: norm.strip_right.unwrap_or(true),
            });
            Ok(true)
        }
        "NFC" => {
            // Allow up to four decomposed scalars of four bytes per
            // non-ASCII input character. ASCII is already canonical.
            *expansion = expansion.saturating_mul(8);
            if *expansion > max_expansion {
                return Err(Error::Artifact(
                    "NFC normalizer expansion exceeds safety limit".into(),
                ));
            }
            out.push(NormStep::Nfc);
            Ok(true)
        }
        "Precompiled" => {
            let Some(ref b64) = norm.precompiled_charsmap else {
                return Ok(false);
            };
            let map = PrecompiledCharsmap::from_base64(b64)?;
            *expansion = expansion.saturating_mul(map.max_expansion_factor());
            if *expansion > max_expansion {
                return Err(Error::Artifact(
                    "PrecompiledCharsmap normalizer expansion exceeds safety limit".into(),
                ));
            }
            out.push(NormStep::Precompiled(Box::new(map)));
            Ok(true)
        }
        _ => Ok(false),
    }
}

enum MsMergesInput<'a> {
    JsonChunks(Vec<crate::backends::hf_json::MergeChunk<'a>>),
    Parsed(&'a [RawMerge<'a>]),
}

#[derive(Deserialize)]
struct RawTokenizerMeta {
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
    normalizer: Option<RawNorm>,
    pre_tokenizer: Option<RawPreTok>,
    model: RawModelMeta,
}

#[derive(Deserialize)]
struct RawModelMeta {
    #[serde(rename = "type")]
    kind: Option<String>,
    dropout: Option<f32>,
    unk_token: Option<String>,
    continuing_subword_prefix: Option<String>,
    end_of_word_suffix: Option<String>,
    fuse_unk: Option<bool>,
    byte_fallback: Option<bool>,
    ignore_merges: Option<bool>,
}

#[derive(Deserialize)]
struct RawTokenizer<'a> {
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
    normalizer: Option<RawNorm>,
    pre_tokenizer: Option<RawPreTok>,
    #[serde(borrow)]
    model: RawModel<'a>,
}

#[derive(Deserialize)]
pub(crate) struct RawNorm {
    #[serde(rename = "type")]
    pub(crate) kind: String,
    #[serde(default)]
    pub(crate) normalizers: Vec<RawNorm>,
    pub(crate) pattern: Option<RawPattern>,
    pub(crate) content: Option<String>,
    pub(crate) prepend: Option<String>,
    pub(crate) strip_left: Option<bool>,
    pub(crate) strip_right: Option<bool>,
    pub(crate) precompiled_charsmap: Option<String>,
}

#[derive(Deserialize)]
pub(crate) struct RawPattern {
    #[serde(rename = "String")]
    pub(crate) string: Option<String>,
    #[serde(rename = "Regex")]
    pub(crate) regex: Option<String>,
}

#[derive(Deserialize)]
struct RawPreTok {
    #[serde(rename = "type")]
    kind: String,
    pattern: Option<RawPattern>,
    behavior: Option<String>,
    invert: Option<bool>,
    replacement: Option<String>,
    prepend_scheme: Option<String>,
    add_prefix_space: Option<bool>,
    split: Option<bool>,
}

#[derive(Deserialize)]
struct RawModel<'a> {
    #[serde(rename = "type")]
    kind: Option<String>,
    dropout: Option<f32>,
    unk_token: Option<String>,
    continuing_subword_prefix: Option<String>,
    end_of_word_suffix: Option<String>,
    fuse_unk: Option<bool>,
    byte_fallback: Option<bool>,
    ignore_merges: Option<bool>,
    #[serde(borrow, deserialize_with = "deserialize_vocab_map")]
    vocab: FxHashMap<Cow<'a, str>, u32>,
    #[serde(borrow, deserialize_with = "deserialize_merges_vec")]
    merges: Vec<RawMerge<'a>>,
}

#[cfg(all(test, feature = "hf-tokenizers"))]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires cached HuggingFace tokenizer.json files"]
    fn native_metaspace_bpe_matches_tokenizers_crate_on_all_15_repos() {
        let cache = std::env::var("TOCOLO_TEST_CACHE").unwrap();
        let corpus = [
            "",
            " ",
            "   ",
            "hello world",
            "The quick brown fox jumps over the lazy dog. Café 南山 🧪 fn main() { println!(\"ok\"); }",
            "I'll don't 1234567890 !@#$%^&*()\r\n\n\n   trailing   ",
            "<div>hello</div> </p> >▁</ ▁▁▁  two  spaces   three",
            "<s>hello world</s> <start_of_turn>user\nHi!<end_of_turn>\n",
            "System<ctrl0>Be concise.<ctrl100>\nUser<ctrl0>Hi<ctrl100>\nAssistant<ctrl0><ctrl1>",
            "👨‍👩‍👧‍👦 🇺🇸 日本語 한국어 العربية ﬁ Ⅻ ½",
            &"a".repeat(200),
            &" ".repeat(80),
        ];

        let mut checked = 0usize;
        for (repo, pin) in crate::artifacts() {
            if pin.format.is_some() {
                continue;
            }
            let path = std::path::Path::new(&cache).join(&pin.sha256);
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let Some(native) = MetaspaceBpe::try_load(&bytes).unwrap() else {
                continue;
            };
            let mut hf = tokenizers::Tokenizer::from_bytes(&bytes).unwrap();
            hf.with_padding(None);
            hf.with_truncation(None).unwrap();

            for text in &corpus {
                let expected = hf.encode_fast(*text, false).unwrap().len() as u64;
                let actual = native.count(text);
                assert_eq!(actual, expected, "{repo} mismatch on {text:?}");
            }
            checked += 1;
        }
        assert!(
            checked >= 15,
            "expected at least 15 Metaspace/Replace-space BPE repos, checked {checked}"
        );
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn precompiled_prefixes_preserve_grapheme_and_scalar_boundaries() {
        for (key, input, expected) in [
            ("한", "글한\u{301}", "글_"), // the first prefix consumes a five-byte grapheme
            ("한\u{301}", "a한\u{301}글", "a_글"),
            ("\u{301}", "글한\u{301}", "글한_"), // match inside a cluster
            ("한", "한\u{301}\u{301}", "_\u{301}\u{301}"), // too long for a whole match
            ("ᄀ", "가", "_ᅡ"),
            ("가", "가", "가"),            // six UTF-8 bytes
            ("A한", "글A한가", "글A한가"), // a prefix crossing a grapheme boundary
            ("Ａ", "한Ａ글", "한_글"),
            ("\u{200d}", "👩\u{200d}💻", "👩_💻"),
        ] {
            // Single-key Darts trie with one 256-entry block per byte.
            let mut trie = vec![0u32; (key.len() + 1) * 256];
            for (depth, b) in key.bytes().enumerate() {
                let node = depth * 256 + b as usize;
                let offset = node ^ ((depth + 1) * 256);
                let leaf = u32::from(depth + 1 == key.len());
                trie[node] = u32::from(b) | (leaf << 8) | ((offset as u32) << 10);
            }
            let mut bytes = (4 * trie.len() as u32).to_le_bytes().to_vec();
            bytes.extend(trie.into_iter().flat_map(u32::to_le_bytes));
            bytes.extend_from_slice(b"_\0");
            let map = PrecompiledCharsmap::from_bytes(&bytes).unwrap();
            assert_eq!(map.normalize(input), expected, "key {key:?}");
        }
    }

    #[test]
    fn ascii_normalization_preserves_runs_between_deletions_and_crlf_pairs() {
        // A tiny Darts trie. Tab maps to the empty string and CR LF to "_".
        // CR and LF individually have no entry.
        let mut trie = [0u32; 28];
        trie[9] = 9 | (1 << 8) | (1 << 10); // tab -> leaf 8
        trie[8] = 2;
        trie[13] = 13 | ((13 ^ 16) << 10); // CR -> base 16
        trie[26] = 10 | (1 << 8) | (1 << 10); // 16 ^ LF -> leaf 27
        let mut bytes = (4 * trie.len() as u32).to_le_bytes().to_vec();
        bytes.extend(trie.into_iter().flat_map(u32::to_le_bytes));
        bytes.extend_from_slice(b"_\0\0");
        let map = PrecompiledCharsmap::from_bytes(&bytes).unwrap();
        assert!(matches!(map.normalize("a\rb\nc"), Cow::Borrowed(_)));
        assert_eq!(
            map.normalize("\tfirst\r\nsecond\t\tend\r"),
            "first_secondend\r"
        );
        assert_eq!(map.normalize("a\r\nb\r\n"), "a_b_");
        assert_eq!(map.normalize("한\t글\r\n한\r\n\u{301}"), "한글_한_\u{301}");
        assert_eq!(map.normalize("\u{600}\t가\r나\n글"), "\u{600}가\r나\n글");
    }

    #[test]
    fn merged_space_accepts_only_one_ascii_space_literal() {
        use serde_json::json;
        let mut tokenizer = json!({
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
            "pre_tokenizer": {"type": "Split", "behavior": "MergedWithPrevious", "invert": false},
            "model": {
                "type": "BPE", "unk_token": "<unk>",
                "vocab": {"<unk>": 0, "▁": 1, "x": 2, "▁x": 3},
                "merges": [["▁", "x"]]
            }
        });
        let load = |t: &serde_json::Value| {
            MetaspaceBpe::try_load(&serde_json::to_vec(t).unwrap()).unwrap()
        };
        for key in ["String", "Regex"] {
            tokenizer["pre_tokenizer"]["pattern"] = json!({key: " "});
            let m = load(&tokenizer).unwrap();
            assert_eq!(m.count("x  x x"), 4);
        }
        for pattern in [
            json!({"Regex": r"\s"}),
            json!({"Regex": " +"}),
            json!({"Regex": "  "}),
            json!({"Regex": "\u{3000}"}),
            json!({"Regex": " ", "String": "x"}),
        ] {
            tokenizer["pre_tokenizer"]["pattern"] = pattern;
            assert!(load(&tokenizer).is_none());
        }
        tokenizer["pre_tokenizer"]["pattern"] = json!({"Regex": " "});
        tokenizer["pre_tokenizer"]["invert"] = json!(true);
        assert!(load(&tokenizer).is_none());
        tokenizer["pre_tokenizer"]["invert"] = json!(false);
        tokenizer["pre_tokenizer"]["behavior"] = json!("Isolated");
        assert!(load(&tokenizer).is_none());
    }

    #[test]
    fn collapse_multi_spaces_and_prepend_first_sp_match_reference() {
        let re = Regex::new(" {2,}").unwrap();
        for s in [
            "",
            " ",
            "  ",
            "   ",
            "a b c",
            "a  b   c    ",
            "   leading   and   trailing   ",
            "café  日本語   🚀    end",
        ] {
            for to in [" ", "▁"] {
                let expected = re.replace_all(s, regex::NoExpand(to));
                let actual = match collapse_multi_spaces(s, to) {
                    Some(owned) => Cow::Owned(owned),
                    None => Cow::Borrowed(s),
                };
                assert_eq!(actual, expected, "collapse_multi_spaces({to:?}) on {s:?}");
            }
        }

        // Synthetic Mistral-style `[Prepend("▁"), Replace(" ", "▁")]` MetaspaceBpe.
        let tok_json = serde_json::json!({
            "version": "1.0",
            "normalizer": {
                "type": "Sequence",
                "normalizers": [
                    { "type": "Prepend", "prepend": "▁" },
                    { "type": "Replace", "pattern": { "String": " " }, "content": "▁" }
                ]
            },
            "pre_tokenizer": null,
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "vocab": {
                    "<unk>": 0, "▁": 1, "a": 2, "b": 3, "c": 4, "\n": 5,
                    "▁a": 6, "▁ab": 7, "▁c": 8
                },
                "merges": [["▁", "a"], ["▁a", "b"], ["▁", "c"]]
            }
        })
        .to_string();
        let m = MetaspaceBpe::try_load(tok_json.as_bytes())
            .unwrap()
            .unwrap();
        assert!(m.simple_replace_space && m.stream_prepend == StreamPrepend::AlwaysRawSegment);
        assert!(!m.is_byte_bounded());
        assert!(!m.is_nl_safe_split());
        // "ab c\nab" -> "▁ab▁c\nab" -> ["▁ab", "▁c", "\n", "a", "b"] = 5.
        assert_eq!(m.count("ab c\nab"), 5);
        assert_eq!(m.count_ordinary("ab c\nab"), 5);
        assert_eq!(m.count("ab c"), 2);
        let big = "ab c\n".repeat(20_000);
        // Verify parallel split matches serial count identically!
        assert_eq!(m.count(&big), m.count_serial_with_prepend(&big, true));
    }

    #[test]
    fn metaspace_unsplit_streaming_and_ascii_cross_match_reference() {
        for scheme in ["first", "always", "never"] {
            let tok_json = serde_json::json!({
                "version": "1.0",
                "added_tokens": [
                    { "id": 9, "content": "<bos>", "special": true }
                ],
                "normalizer": null,
                "pre_tokenizer": {
                    "type": "Metaspace",
                    "replacement": "▁",
                    "prepend_scheme": scheme,
                    "split": false
                },
                "model": {
                    "type": "BPE",
                    "unk_token": "<unk>",
                    "vocab": {
                        "<unk>": 0, "▁": 1, "a": 2, "b": 3, "c": 4, ".": 5, "\n": 6,
                        "▁a": 7, "▁ab": 8, "<bos>": 9, "▁c": 10, "ab": 11, "bc": 12
                    },
                    "merges": [["▁", "a"], ["▁a", "b"], ["▁", "c"], ["a", "b"], ["b", "c"]]
                }
            })
            .to_string();
            let m = MetaspaceBpe::try_load(tok_json.as_bytes())
                .unwrap()
                .unwrap();
            assert!(m.simple_replace_space);
            // '.' never appears in any merge -> must be non-crossing with 'a'/'b'/'c'/' '.
            assert!(!m.ascii_pair_crosses(b'a', b'.'));
            assert!(!m.ascii_pair_crosses(b'.', b'a'));
            assert!(m.ascii_pair_crosses(b'a', b'b'));
            assert!(m.ascii_pair_crosses(b' ', b'a'));
            let samples = [
                "",
                "ab",
                " ab",
                "▁ab",
                "ab.bc c\nab.a",
                "<bos>ab c",
                "<bos> ab c",
                "ab<bos>ab.c",
                "a.b.c ab.bc\nab.c ",
            ];
            for s in samples {
                // Compare streaming count against non-streaming Metaspace reference path.
                let mut ref_m = MetaspaceBpe::try_load(tok_json.as_bytes())
                    .unwrap()
                    .unwrap();
                ref_m.simple_replace_space = false;
                assert_eq!(m.count(s), ref_m.count(s), "scheme={scheme} s={s:?}");
                assert_eq!(
                    m.count_interior(s),
                    ref_m.count_interior(s),
                    "interior scheme={scheme} s={s:?}"
                );
                assert_eq!(
                    m.count_ordinary(s),
                    ref_m.count_ordinary(s),
                    "ordinary scheme={scheme} s={s:?}"
                );
            }
            let big = "ab.bc c\nab.a <bos>ab.c\n".repeat(4_000);
            let mut ref_m = MetaspaceBpe::try_load(tok_json.as_bytes())
                .unwrap()
                .unwrap();
            ref_m.simple_replace_space = false;
            assert_eq!(m.count(&big), ref_m.count(&big), "big scheme={scheme}");
        }
    }

    #[test]
    fn collapse_deberta_ascii_ws_matches_regex_exhaustively() {
        let re = Regex::new(r"\s{2,}|[\n\r\t]").unwrap();
        for s in [
            "",
            "a b c",
            "a\x0bb\x0cc",
            "a\x0b b",
            "a\x0c\tb",
            "a\tb\nc\rd",
            "  a   b\n\n c \r\n\t d  ",
            "\n",
            "\t",
            "\x0b",
            "\x0b\x0b",
            " ",
            "  ",
        ] {
            let expected = re.replace_all(s, " ");
            let got = collapse_deberta_ascii_ws(s)
                .map(Cow::Owned)
                .unwrap_or(Cow::Borrowed(s));
            assert_eq!(got, expected, "input={s:?}");
            assert_eq!(
                matches!(got, Cow::Borrowed(_)),
                matches!(expected, Cow::Borrowed(_)),
                "borrow mismatch for {s:?}"
            );
        }
    }

    #[test]
    fn bpe_sp_runs_dominance_matches_exact_bpe() {
        let make = |merges: serde_json::Value, extra_vocab: &[(&str, u32)]| -> MetaspaceBpe {
            let mut vocab = serde_json::json!({
                "<unk>": 0,
                "▁": 1,
                "a": 2,
                "b": 3,
                "\n": 4,
                "▁▁": 5,
                "▁▁▁": 6,
                "▁▁▁▁": 7,
                "▁a": 8,
                "ab": 9,
                "▁ab": 10
            });
            for &(k, id) in extra_vocab {
                vocab[k] = serde_json::json!(id);
            }
            let spec = serde_json::json!({
                "version": "1.0",
                "added_tokens": [],
                "normalizer": { "type": "Replace", "pattern": { "String": " " }, "content": "▁" },
                "pre_tokenizer": null,
                "model": {
                    "type": "BPE",
                    "unk_token": "<unk>",
                    "vocab": vocab,
                    "merges": merges
                }
            });
            MetaspaceBpe::try_load(&serde_json::to_vec(&spec).unwrap())
                .unwrap()
                .unwrap()
        };

        // 1. Dominant pure-space merges (ranks 0..=2 < mixed rank 3): enables bpe_sp_runs (bits 2..=4).
        let dom = make(
            serde_json::json!([
                ["▁", "▁"],
                ["▁▁", "▁"],
                ["▁▁", "▁▁"],
                ["▁", "a"],
                ["a", "b"],
                ["▁a", "b"]
            ]),
            &[],
        );
        assert_eq!(dom.bpe_sp_runs, (1u64 << 2) | (1u64 << 3) | (1u64 << 4));
        let mut ref_dom = make(
            serde_json::json!([
                ["▁", "▁"],
                ["▁▁", "▁"],
                ["▁▁", "▁▁"],
                ["▁", "a"],
                ["a", "b"],
                ["▁a", "b"]
            ]),
            &[],
        );
        ref_dom.bpe_sp_runs = 0;

        let long_indented = "    ab\n   a\n     ab  a\n".repeat(4_000);
        for s in [
            "",
            " ",
            "  ",
            "   ",
            "    ",
            "     ",
            "      ",
            " a",
            "  ab",
            "   ab",
            "    ab",
            "     ab",
            "      ab",
            "a  ab",
            "a    b",
            "  ▁a",
            "▁  a",
            "  \n    ab  ",
            long_indented.as_str(),
        ] {
            assert_eq!(dom.count(s), ref_dom.count(s), "count mismatch on {s:?}");
            assert_eq!(
                dom.count_ordinary(s),
                ref_dom.count_ordinary(s),
                "ordinary mismatch on {s:?}"
            );
            assert_eq!(
                dom.token_spans(s),
                ref_dom.token_spans(s),
                "spans mismatch on {s:?}"
            );
        }

        // 2. Non-dominant (mixed ('▁','a') rank 0 < ('▁','▁') rank 1): must disable bpe_sp_runs.
        let non_dom = make(
            serde_json::json!([["▁", "a"], ["▁", "▁"], ["▁▁", "▁"], ["▁▁", "▁▁"]]),
            &[],
        );
        assert_eq!(non_dom.bpe_sp_runs, 0);

        // 3. Vocab containing mixed `▁▁a`: must disable bpe_sp_runs even if pure ranks come first.
        let mixed_sp2 = make(
            serde_json::json!([["▁", "▁"], ["▁▁", "▁"], ["▁▁", "a"]]),
            &[("▁▁a", 11)],
        );
        assert_eq!(mixed_sp2.bpe_sp_runs, 0);
    }

    #[test]
    fn precompiled_validate_base64_expansion_matches_from_base64() {
        // Valid charsmap blob: 4-byte trie_bytes (4) + 1 u32 trie node + NUL-delimited UTF-8 pool.
        let mut valid_raw = Vec::new();
        valid_raw.extend_from_slice(&4u32.to_le_bytes());
        valid_raw.extend_from_slice(&0u32.to_le_bytes());
        valid_raw.extend_from_slice(b"a\0hello world\0\x00");
        let valid_b64 = base64::engine::general_purpose::STANDARD.encode(&valid_raw);
        let full = PrecompiledCharsmap::from_base64(&valid_b64).unwrap();
        assert_eq!(
            PrecompiledCharsmap::validate_base64_expansion(&valid_b64).unwrap(),
            full.max_expansion_factor()
        );
        assert_eq!(full.max_expansion_factor(), 11);

        // Oversized entry (> 64 bytes) rejected identically.
        let mut big_entry = Vec::new();
        big_entry.extend_from_slice(&0u32.to_le_bytes());
        big_entry.extend_from_slice(&[b'x'; 65]);
        let big_b64 = base64::engine::general_purpose::STANDARD.encode(&big_entry);
        assert!(PrecompiledCharsmap::from_base64(&big_b64).is_err());
        assert!(PrecompiledCharsmap::validate_base64_expansion(&big_b64).is_err());

        // Malformed trie_bytes and invalid UTF-8 rejected identically.
        let bad_trie = base64::engine::general_purpose::STANDARD.encode([3u8, 0, 0, 0, 0, 0, 0]);
        assert!(PrecompiledCharsmap::validate_base64_expansion(&bad_trie).is_err());
        let bad_utf8 = base64::engine::general_purpose::STANDARD.encode([0u8, 0, 0, 0, 0xff]);
        assert!(PrecompiledCharsmap::validate_base64_expansion(&bad_utf8).is_err());
    }

    #[test]
    fn wave11_metaspace_redundant_replace_asr_fast_and_ascii_cross_word_split_match_reference() {
        // 1. Redundant Replace(" " -> "▁") + Metaspace('▁', Always, split=true) (hs-rerank-1 style)
        let rerank_spec = serde_json::json!({
            "version": "1.0",
            "normalizer": {
                "type": "Replace",
                "pattern": {"String": " "},
                "content": "▁"
            },
            "pre_tokenizer": {
                "type": "Metaspace",
                "replacement": "▁",
                "prepend_scheme": "always",
                "split": true
            },
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "fuse_unk": true,
                "vocab": {
                    "<unk>": 0, "▁": 1, "a": 2, "b": 3, "c": 4, ".": 5, "_": 6,
                    "▁a": 7, "▁ab": 8, "ab": 9, "bc": 10
                },
                "merges": [["▁", "a"], ["▁a", "b"], ["a", "b"], ["b", "c"]]
            }
        });
        let rerank = MetaspaceBpe::try_load(&serde_json::to_vec(&rerank_spec).unwrap())
            .unwrap()
            .unwrap();
        assert!(rerank.metaspace_redundant_replace_space);
        assert!(rerank.unk_isolated);

        // 2. ASR `[Precompiled(ws->space), Strip(right), ReplaceRegex(" {2,}" -> "▁")]` + Metaspace
        // Build a minimal Darts trie mapping \t, \n, \r (and \r\n) to " ".
        let mut trie = vec![0u32; 512];
        // Root at 0 -> offset 256 so child `b` lives at `256 ^ b`.
        trie[0] = 256 << 10;
        for b in *b"\t\n\r" {
            let pos = 256 ^ (b as usize);
            let leaf_pos = 384 + (b as usize);
            trie[pos] = u32::from(b) | (1 << 8) | (((pos ^ leaf_pos) as u32) << 10);
            trie[leaf_pos] = 0; // offset 0 in pool = " \0"
        }
        let mut cm_raw = (4 * trie.len() as u32).to_le_bytes().to_vec();
        cm_raw.extend(trie.into_iter().flat_map(u32::to_le_bytes));
        cm_raw.extend_from_slice(b" \0");
        let cm_b64 = base64::engine::general_purpose::STANDARD.encode(&cm_raw);

        let asr_spec = serde_json::json!({
            "version": "1.0",
            "normalizer": {
                "type": "Sequence",
                "normalizers": [
                    {"type": "Precompiled", "precompiled_charsmap": cm_b64},
                    {"type": "Strip", "strip_left": false, "strip_right": true},
                    {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": "▁"}
                ]
            },
            "pre_tokenizer": {
                "type": "Metaspace",
                "replacement": "▁",
                "prepend_scheme": "always",
                "split": true
            },
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "fuse_unk": true,
                "vocab": {
                    "<unk>": 0, "▁": 1, "a": 2, "b": 3, "c": 4, ".": 5,
                    "▁a": 6, "▁ab": 7, "ab": 8, "bc": 9
                },
                "merges": [["▁", "a"], ["▁a", "b"], ["a", "b"], ["b", "c"]]
            }
        });
        let asr = MetaspaceBpe::try_load(&serde_json::to_vec(&asr_spec).unwrap())
            .unwrap()
            .unwrap();
        assert!(asr.ascii_asr_metaspace);
        assert!(asr.unk_isolated);

        let corpus = [
            "",
            " ",
            "   ",
            "ab",
            " ab  bc   ab.bc_ab__bc ",
            "_ab__bc_",
            "ab.bc.ab_bc\n  ab   bc\r\n\tab.bc  ",
            "ab.bc — ▁ab  bc   ab_bc\n  ab\0bc",
            &"ab.bc_ab__bc   ab  bc\n  ab.bc\n".repeat(300),
        ];
        for model in [&rerank, &asr] {
            for text in &corpus {
                let (norm, stripped) = apply_norm_steps_tracked(&model.norm_steps, text);
                let expected = if norm.is_empty() {
                    0
                } else {
                    PrependScheme::Always.count_normalized(
                        &norm,
                        usize::from(stripped),
                        '▁',
                        true,
                        |w| model.count_bpe_chunk_uncached(w, false, false),
                    )
                };
                assert_eq!(model.count(text), expected, "mismatch on {text:?}");
                assert_eq!(
                    model.count_ordinary(text),
                    expected,
                    "ordinary mismatch on {text:?}"
                );
            }
        }
    }

    #[test]
    fn count_interior_with_cache_suppresses_first_prepend_prefix() {
        let spec = serde_json::json!({
            "normalizer": null,
            "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": true},
            "added_tokens": [],
            "model": {
                "type": "BPE",
                "byte_fallback": false,
                "vocab": {
                    "<unk>": 0, "▁": 1, "h": 2, "e": 3, "l": 4, "o": 5, "w": 6,
                    "he": 7, "ll": 8, "hell": 9, "hello": 10, "▁w": 11
                },
                "merges": ["h e", "l l", "he ll", "hell o", "▁ w"]
            }
        });
        let bpe = MetaspaceBpe::try_load(&serde_json::to_vec(&spec).unwrap())
            .unwrap()
            .unwrap();
        assert!(!bpe.simple_replace_space);
        let text = "hello w";
        let interior = bpe.count_interior(text);
        let mut cache = crate::backends::bpe::MergeCache::new();
        assert_eq!(bpe.count_interior_with_cache(text, &mut cache), interior);
        // Full document prepends '▁' before "hello" (adding 1 token since "▁hello" is not merged).
        assert_eq!(bpe.count(text), interior + 1);
    }

    #[test]
    fn precompiled_charsmap_remapped_space_disables_parallel_and_stream_space_splits() {
        let pack_charsmap = |trie: &[u32], pool: &[u8]| -> Vec<u8> {
            let mut raw = Vec::with_capacity(4 + trie.len() * 4 + pool.len());
            raw.extend_from_slice(&((trie.len() * 4) as u32).to_le_bytes());
            for &u in trie {
                raw.extend_from_slice(&u.to_le_bytes());
            }
            raw.extend_from_slice(pool);
            raw
        };

        // 1. Single-byte rule mapping `' '` (0x20) -> `""` (empty string).
        let mut space_del_trie = vec![0u32; 34];
        space_del_trie[0] = 1 << 10; // root offset = 1
        space_del_trie[1 ^ 0x20] = (1 << 10) | (1 << 8) | 0x20; // edge ' ', has_leaf, offset = 1
        space_del_trie[(1 ^ 0x20) ^ 1] = 1u32 << 31; // leaf -> offset 0 ("")
        let space_del_raw = pack_charsmap(&space_del_trie, b"\0");
        let space_del_cm = PrecompiledCharsmap::from_bytes(&space_del_raw).unwrap();
        assert_eq!(space_del_cm.normalize("a b"), "ab");
        assert!(!space_del_cm.printable_ascii_space_split_safe(&[false; 128], false));
        assert!(!space_del_cm.can_spm_space_seam());

        // 2. Multi-byte rule mapping `"a "` -> `"Z"` (no 1-byte rule on 'a' or ' ').
        let mut pair_trie = vec![0u32; 100];
        pair_trie[0] = 1 << 10; // root offset = 1
        pair_trie[1 ^ b'a' as usize] = (2 << 10) | (b'a' as u32); // edge 'a', offset = 2
        let pos_sp = ((1 ^ b'a' as usize) ^ 2) ^ (b' ' as usize);
        pair_trie[pos_sp] = (1 << 10) | (1 << 8) | (b' ' as u32); // edge ' ', has_leaf, offset = 1
        pair_trie[pos_sp ^ 1] = 1u32 << 31; // leaf -> offset 0 ("Z")
        let pair_raw = pack_charsmap(&pair_trie, b"Z\0");
        let pair_cm = PrecompiledCharsmap::from_bytes(&pair_raw).unwrap();
        assert!(!pair_cm.can_spm_space_seam());

        // 3. End-to-end MetaspaceBpe with space-deleting Precompiled normalizer: streaming and
        //    large parallel counts must match exact serial count (1 token for "a b" -> "▁ab").
        let b64 = base64::engine::general_purpose::STANDARD.encode(&space_del_raw);
        let spec = serde_json::json!({
            "normalizer": {"type": "Precompiled", "precompiled_charsmap": b64},
            "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
            "added_tokens": [],
            "model": {
                "type": "BPE",
                "byte_fallback": false,
                "vocab": {"▁": 0, "a": 1, "b": 2, "▁a": 3, "▁b": 4, "▁ab": 5},
                "merges": ["▁ a", "▁a b"]
            }
        });
        let counter = crate::Counter::from_tokenizer_bytes(
            "space-del-precompiled",
            crate::CustomFormat::HuggingFaceJson,
            &serde_json::to_vec(&spec).unwrap(),
        )
        .unwrap();
        assert_eq!(counter.text_tokens("a b").unwrap(), 1);
        let mut sc = counter.stream();
        sc.push("a ").unwrap();
        sc.push("b").unwrap();
        assert_eq!(sc.finish().unwrap().tokens, 1);
    }
}
