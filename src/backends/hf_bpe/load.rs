//! Common Hugging Face BPE input. ByteLevel and Metaspace use the same
//! metadata and ranks, whether the large arrays were sliced or read by Serde.
use super::{
    ASCII_PAIR_KEYS, AddedFlags, AddedMatcher, BorrowedStr, MergeEntry, MergeTable, RawAddedToken,
    deserialize_hf_json, deserialize_vocab_map, json_bytes_hint,
};
use crate::Error;
use crate::backends::hf_json::{self, FastVocab, MergeChunk};
use rustc_hash::FxHashMap;
use serde::Deserialize;
use std::borrow::Cow;

pub(crate) fn validate_ids(vocab: &FastVocab<'_>) -> Result<(), Error> {
    if vocab.iter().any(|(_, id)| id == u32::MAX) {
        return Err(Error::Artifact(
            "tokenizer vocabulary ID u32::MAX is reserved".into(),
        ));
    }
    Ok(())
}

/// Excludes C0, C1 and F5..FF, which cannot occur in UTF-8 input.
pub(crate) fn possible_utf8_byte(b: usize) -> bool {
    !matches!(b, 0xC0 | 0xC1 | 0xF5..)
}

pub(crate) enum Build<T> {
    Ready(T),
    Unsupported,
    /// Unrecognized syntax in a merge chunk. Try the full JSON reader.
    Retry,
}

pub(crate) fn load_bpe<T>(
    bytes: &[u8],
    build: impl Fn(RawTokenizer<'_>, FastVocab<'_>, MergeInput<'_>) -> Result<Build<T>, Error>,
) -> Result<Option<T>, Error> {
    if let Some(sec) = hf_json::extract_hf_model_sections(bytes)
        && let Some(raw) = sec.merges_raw
        && let Ok(meta) = serde_json::from_slice::<RawTokenizer>(&sec.meta_json)
        && let Some(vocab) = hf_json::parse_fast_vocab(sec.vocab_raw)
        && let Some(chunks) = hf_json::split_merges_chunks(raw)
    {
        match build(meta, vocab, MergeInput::JsonChunks(chunks))? {
            Build::Ready(tokenizer) => return Ok(Some(tokenizer)),
            Build::Unsupported => return Ok(None),
            Build::Retry => {}
        }
    }
    let Ok(mut meta) = deserialize_hf_json::<RawTokenizer>(bytes) else {
        // Distinguish malformed JSON from a valid non-BPE tokenizer.
        serde_json::from_slice::<serde::de::IgnoredAny>(bytes)
            .map_err(|e| Error::Artifact(e.to_string()))?;
        return Ok(None);
    };
    // The sliced reader also leaves empty containers in the metadata.
    let vocab = FastVocab::from_fx_map(std::mem::take(&mut meta.model.vocab));
    let merges = MergeInput::Parsed(std::mem::take(&mut meta.model.merges));
    Ok(match build(meta, vocab, merges)? {
        Build::Ready(tokenizer) => Some(tokenizer),
        Build::Unsupported | Build::Retry => None,
    })
}

#[derive(Deserialize)]
pub(crate) struct RawTokenizer<'a> {
    #[serde(default)]
    pub(crate) added_tokens: Vec<RawAddedToken>,
    pub(crate) normalizer: Option<RawNorm>,
    pub(crate) pre_tokenizer: Option<RawPreTokenizer>,
    #[serde(borrow)]
    pub(crate) model: RawModel<'a>,
}

#[derive(Deserialize)]
pub(crate) struct RawModel<'a> {
    #[serde(rename = "type")]
    kind: Option<String>,
    dropout: Option<f32>,
    continuing_subword_prefix: Option<String>,
    end_of_word_suffix: Option<String>,
    pub(crate) unk_token: Option<String>,
    pub(crate) ignore_merges: Option<bool>,
    pub(crate) fuse_unk: Option<bool>,
    pub(crate) byte_fallback: Option<bool>,
    #[serde(borrow, deserialize_with = "deserialize_vocab_map")]
    vocab: FxHashMap<Cow<'a, str>, u32>,
    #[serde(borrow, deserialize_with = "deserialize_merges_vec")]
    merges: Vec<RawMerge<'a>>,
}

impl RawModel<'_> {
    pub(crate) fn is_plain_bpe(&self) -> bool {
        self.kind.as_deref().is_none_or(|k| k == "BPE")
            && self.dropout.is_none()
            && self
                .continuing_subword_prefix
                .as_deref()
                .is_none_or(str::is_empty)
            && self.end_of_word_suffix.as_deref().is_none_or(str::is_empty)
    }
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

impl RawNorm {
    pub(super) fn replaces(&self, input: &str, output: &str) -> bool {
        self.kind == "Replace"
            && self
                .pattern
                .as_ref()
                .is_some_and(|p| p.regex.is_none() && p.string.as_deref() == Some(input))
            && self.content.as_deref() == Some(output)
    }
}

#[derive(Deserialize)]
pub(crate) struct RawPreTokenizer {
    #[serde(rename = "type")]
    pub(crate) kind: String,
    #[serde(default)]
    pub(crate) pretokenizers: Vec<RawPreTokenizer>,
    pub(crate) pattern: Option<RawPattern>,
    pub(crate) behavior: Option<String>,
    pub(crate) invert: Option<bool>,
    pub(crate) add_prefix_space: Option<bool>,
    pub(crate) use_regex: Option<bool>,
    pub(crate) individual_digits: Option<bool>,
    pub(crate) replacement: Option<String>,
    pub(crate) prepend_scheme: Option<String>,
    pub(crate) split: Option<bool>,
}

/// Match raw tokens before normalization, then match normalized tokens on
/// the remaining text. Keep the backing strings in the deserialized input.
pub(crate) struct AddedEntries<'a> {
    pub(crate) raw: Vec<(&'a str, AddedFlags)>,
    pub(crate) normalized: Vec<(&'a str, AddedFlags)>,
}

impl<'a> AddedEntries<'a> {
    pub(crate) fn prepare(
        tokens: &'a mut [RawAddedToken],
        bound_markers: bool,
        normalize: impl Fn(&str) -> Cow<'_, str>,
    ) -> Result<Option<Self>, Error> {
        const MAX_MARKER_BYTES: usize = 1024;
        let too_large = || Error::Artifact("BPE added vocabulary exceeds safety limit".into());
        if bound_markers
            && (tokens.len() > 131_072 || tokens.iter().any(|t| t.content.len() > MAX_MARKER_BYTES))
        {
            return Err(too_large());
        }
        let mut entries = Self {
            raw: Vec::new(),
            normalized: Vec::new(),
        };
        let mut total = 0;
        for token in tokens {
            let original = token.content.len();
            if original == 0 {
                return Ok(None);
            }
            let dest = if token.is_normalized() {
                let text = normalize(&token.content);
                if text.is_empty() {
                    return Ok(None);
                }
                if text != token.content {
                    token.content = text.into_owned();
                }
                &mut entries.normalized
            } else {
                &mut entries.raw
            };
            if bound_markers {
                let size = original.max(token.content.len());
                total += size;
                if size > MAX_MARKER_BYTES || total > 2 * 1024 * 1024 {
                    return Err(too_large());
                }
            }
            dest.push((
                &token.content,
                AddedFlags {
                    single_word: token.single_word,
                    lstrip: token.lstrip,
                    rstrip: token.rstrip,
                },
            ));
        }
        Ok(Some(entries))
    }

    pub(crate) fn matchers(&self) -> Result<(Option<AddedMatcher>, Option<AddedMatcher>), Error> {
        Ok((
            AddedMatcher::build(&self.raw)?,
            AddedMatcher::build(&self.normalized)?,
        ))
    }

    pub(crate) fn may_overlap(&self) -> bool {
        AddedMatcher::may_overlap(&self.raw) || AddedMatcher::may_overlap(&self.normalized)
    }
}

pub(crate) enum MergeInput<'a> {
    JsonChunks(Vec<MergeChunk<'a>>),
    Parsed(Vec<RawMerge<'a>>),
}

/// A missing vocabulary entry skips a rule, but must not renumber later rules.
pub(crate) struct Resolved<S> {
    raw_count: usize,
    entries: Vec<MergeEntry>,
    pub(crate) stats: S,
}

impl<S: Default> Resolved<S> {
    fn new(capacity: usize) -> Self {
        Self {
            raw_count: 0,
            entries: Vec::with_capacity(capacity),
            stats: S::default(),
        }
    }
}

impl MergeInput<'_> {
    /// The Metaspace backend records space and newline boundaries while
    /// the pair is still available. ByteLevel passes an empty observer.
    pub(crate) fn resolve<S: Default + Send>(
        self,
        vocab: &FastVocab<'_>,
        observe: impl Fn(&mut S, u32, &str, &str) + Sync,
    ) -> Option<Vec<Resolved<S>>> {
        let resolve = |part: &mut Resolved<S>, rank: usize, left: &str, right: &str| {
            if let Some(l) = vocab.get(left)
                && let Some(r) = vocab.get(right)
                && let Some(output) = vocab.get_concat(left, right)
            {
                observe(&mut part.stats, rank as u32, left, right);
                part.entries.push((l, r, rank as u32, output));
            }
        };
        match self {
            Self::JsonChunks(chunks) => {
                let run = |chunk: &MergeChunk<'_>| {
                    let mut part = Resolved::new(chunk.estimated_entries());
                    part.raw_count = chunk.for_each_pair(|rank, l, r| {
                        resolve(&mut part, rank, l, r);
                        true
                    })?;
                    Some(part)
                };
                #[cfg(feature = "parallel")]
                if chunks.len() >= 2 {
                    use rayon::prelude::*;
                    return chunks.par_iter().map(run).collect();
                }
                chunks.iter().map(run).collect()
            }
            Self::Parsed(entries) => {
                let mut part = Resolved::new(entries.len());
                for (rank, entry) in entries.iter().enumerate() {
                    let (l, r) = entry.as_pair()?;
                    resolve(&mut part, rank, l, r);
                }
                part.raw_count = entries.len();
                Some(vec![part])
            }
        }
    }
}

pub(crate) fn ranked_chunks<S>(chunks: &[Resolved<S>]) -> Result<Vec<(&[MergeEntry], u32)>, Error> {
    let mut rank = 0u32;
    let mut ranked = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        ranked.push((chunk.entries.as_slice(), rank));
        rank = u32::try_from(chunk.raw_count)
            .ok()
            .and_then(|count| rank.checked_add(count))
            .ok_or_else(|| Error::Artifact("BPE merges exceed u32".into()))?;
    }
    Ok(ranked)
}

impl MergeTable {
    /// Missing IDs (u32::MAX) cannot contribute a direct pair.
    pub(crate) fn ascii_pairs(&self, ids: &[u32]) -> Box<[(u32, u32); ASCII_PAIR_KEYS]> {
        debug_assert_eq!(ids.len(), 128);
        let mut pairs: Box<[(u32, u32); ASCII_PAIR_KEYS]> = vec![(u32::MAX, 0); ASCII_PAIR_KEYS]
            .into_boxed_slice()
            .try_into()
            .expect("fixed ASCII pair table length");
        for (b0, &left) in ids.iter().enumerate() {
            if left == u32::MAX {
                continue;
            }
            for (b1, &right) in ids.iter().enumerate() {
                if right != u32::MAX
                    && let Some(entry) = self.get(left, right)
                {
                    pairs[(b0 << 7) | b1] = entry;
                }
            }
        }
        pairs
    }
}

/// Deserialize a Hugging Face BPE `merges` array with pre-sized capacity from `json_bytes_hint()`.
pub(crate) fn deserialize_merges_vec<'de: 'a, 'a, D>(
    deserializer: D,
) -> Result<Vec<RawMerge<'a>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct MergesVisitor;
    impl<'de> serde::de::Visitor<'de> for MergesVisitor {
        type Value = Vec<RawMerge<'de>>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a sequence of BPE merge rules")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let cap = seq
                .size_hint()
                .unwrap_or_else(|| (json_bytes_hint() / 64).min(524_288));
            let mut out = Vec::with_capacity(cap);
            while let Some(entry) = seq.next_element::<RawMerge<'de>>()? {
                out.push(entry);
            }
            Ok(out)
        }
    }
    deserializer.deserialize_seq(MergesVisitor)
}

/// Zero-copy BPE merge entry parsed directly from either `"a b"` or `["a", "b"]` without
/// `#[serde(untagged)]` intermediate `Content` buffering.
pub(crate) enum RawMerge<'de> {
    Str(Cow<'de, str>),
    Pair(Cow<'de, str>, Cow<'de, str>),
}

impl<'de: 'a, 'a> Deserialize<'de> for RawMerge<'a> {
    #[inline]
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct MergeVisitor;
        impl<'de> serde::de::Visitor<'de> for MergeVisitor {
            type Value = RawMerge<'de>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a merge string or two-element string array")
            }
            #[inline]
            fn visit_borrowed_str<E: serde::de::Error>(
                self,
                v: &'de str,
            ) -> Result<Self::Value, E> {
                Ok(RawMerge::Str(Cow::Borrowed(v)))
            }
            #[inline]
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(RawMerge::Str(Cow::Owned(v.to_owned())))
            }
            #[inline]
            fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(RawMerge::Str(Cow::Owned(v)))
            }
            #[inline]
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let BorrowedStr(a) = seq
                    .next_element::<BorrowedStr<'de>>()?
                    .ok_or_else(|| serde::de::Error::invalid_length(0, &self))?;
                let BorrowedStr(b) = seq
                    .next_element::<BorrowedStr<'de>>()?
                    .ok_or_else(|| serde::de::Error::invalid_length(1, &self))?;
                if seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                    return Err(serde::de::Error::invalid_length(3, &self));
                }
                Ok(RawMerge::Pair(a, b))
            }
        }
        deserializer.deserialize_any(MergeVisitor)
    }
}

impl RawMerge<'_> {
    #[inline]
    pub(crate) fn as_pair(&self) -> Option<(&str, &str)> {
        match self {
            Self::Pair(a, b) => Some((a.as_ref(), b.as_ref())),
            Self::Str(s) => s.split_once(' '),
        }
    }
}

#[test]
fn chunk_ranks_include_skipped_rules_and_reject_overflow() {
    let first = Resolved {
        raw_count: 3,
        entries: vec![(1, 2, 1, 3)],
        stats: (),
    };
    let second = Resolved {
        raw_count: 1,
        entries: vec![(2, 4, 0, 5)],
        stats: (),
    };
    let mut chunks = [first, second];
    let ranked = ranked_chunks(&chunks).unwrap();
    assert_eq!(
        MergeTable::build_from_chunks(2, &ranked).unwrap().get(2, 4),
        Some((3, 5))
    );
    chunks[0].raw_count = u32::MAX as usize;
    assert!(matches!(ranked_chunks(&chunks), Err(Error::Artifact(_))));
}
