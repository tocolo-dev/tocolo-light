//! Pure-Rust Hugging Face Unigram (Viterbi DP) counter for `tokenizer.json`
//! (`BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`, `intfloat/multilingual-e5-large`).
use crate::Error;
use crate::backends::hf_bpe::{AddedFlags, AddedMatcher, RawAddedToken};
use crate::backends::hf_metaspace_bpe::{
    NormStep, PrependScheme, RawNorm, apply_norm_steps, escape_spaces, parse_norm_steps,
};
use serde::Deserialize;
use std::borrow::Cow;

const K_UNK_PENALTY: f64 = 10.0;
const NONE_NODE: u32 = u32::MAX;

/// Compact flat byte trie for zero-allocation common-prefix search in Viterbi DP.
struct ByteTrie {
    /// Flattened `(byte, child_node_idx)` edges sorted by byte per node.
    edges: Vec<(u8, u32)>,
    /// Per-node metadata: `(edge_start, edge_len, optional_vocab_id, score)`.
    nodes: Vec<TrieNode>,
}

#[derive(Clone, Copy)]
struct TrieNode {
    edge_start: u32,
    edge_len: u16,
    id: u32,
    score: f64,
}

impl ByteTrie {
    fn build(vocab: &[(String, f64)]) -> Self {
        // Temporary builder trie using sorted Vec edges (fast & compact for 250k pieces).
        struct BuildNode {
            edges: Vec<(u8, u32)>,
            id: u32,
            score: f64,
        }
        let mut build = vec![BuildNode {
            edges: Vec::new(),
            id: NONE_NODE,
            score: 0.0,
        }];
        for (id, (piece, score)) in vocab.iter().enumerate() {
            if piece.is_empty() {
                continue;
            }
            let mut cur = 0usize;
            for &b in piece.as_bytes() {
                let next = match build[cur].edges.binary_search_by_key(&b, |&(eb, _)| eb) {
                    Ok(pos) => build[cur].edges[pos].1 as usize,
                    Err(pos) => {
                        let new_idx = build.len() as u32;
                        build[cur].edges.insert(pos, (b, new_idx));
                        build.push(BuildNode {
                            edges: Vec::new(),
                            id: NONE_NODE,
                            score: 0.0,
                        });
                        new_idx as usize
                    }
                };
                cur = next;
            }
            // Match `tokenizers`: last entry in vocab for the same string wins in `token_to_ids`.
            build[cur].id = id as u32;
            build[cur].score = *score;
        }
        let total_edges: usize = build.iter().map(|n| n.edges.len()).sum();
        let mut edges = Vec::with_capacity(total_edges);
        let mut nodes = Vec::with_capacity(build.len());
        for bn in build {
            let edge_start = edges.len() as u32;
            let edge_len = bn.edges.len() as u16;
            edges.extend(bn.edges);
            nodes.push(TrieNode {
                edge_start,
                edge_len,
                id: bn.id,
                score: bn.score,
            });
        }
        Self { edges, nodes }
    }

    #[inline]
    fn common_prefix_search(&self, bytes: &[u8], mut f: impl FnMut(usize, u32, f64)) {
        let mut cur = 0usize;
        for (i, &b) in bytes.iter().enumerate() {
            let node = self.nodes[cur];
            let start = node.edge_start as usize;
            let slice = &self.edges[start..start + node.edge_len as usize];
            let found = if slice.len() <= 8 {
                slice.iter().find(|&&(eb, _)| eb == b).map(|&(_, c)| c)
            } else {
                slice
                    .binary_search_by_key(&b, |&(eb, _)| eb)
                    .ok()
                    .map(|pos| slice[pos].1)
            };
            let Some(next) = found else {
                break;
            };
            cur = next as usize;
            let next_node = self.nodes[cur];
            if next_node.id != NONE_NODE {
                f(i + 1, next_node.id, next_node.score);
            }
        }
    }
}

enum UnigramPreTok {
    Metaspace {
        replacement: char,
        prepend: PrependScheme,
        split: bool,
    },
    WhitespaceThenMetaspace {
        replacement: char,
        prepend: PrependScheme,
        split: bool,
    },
}

pub(crate) struct HfUnigram {
    trie: ByteTrie,
    unk_id: u32,
    unk_score: f64,
    added_raw: Option<AddedMatcher>,
    added_normalized: Option<AddedMatcher>,
    norm_steps: Vec<NormStep>,
    pre_tok: UnigramPreTok,
}

impl HfUnigram {
    pub(crate) fn try_load(bytes: &[u8]) -> Result<Option<Self>, Error> {
        let parsed: RawTokenizer = match serde_json::from_slice(bytes) {
            Ok(p) => p,
            Err(_) => {
                serde_json::from_slice::<serde::de::IgnoredAny>(bytes)
                    .map_err(|e| Error::Artifact(e.to_string()))?;
                return Ok(None);
            }
        };
        if parsed.model.kind.as_deref() != Some("Unigram") {
            return Ok(None);
        }
        if parsed.model.byte_fallback.unwrap_or(false) {
            return Ok(None);
        }
        let Some(unk_id) = parsed.model.unk_id else {
            return Ok(None);
        };

        let mut norm_steps = Vec::new();
        if let Some(ref norm) = parsed.normalizer
            && !parse_norm_steps(norm, &mut norm_steps)?
        {
            return Ok(None);
        }

        let Some(ref pt) = parsed.pre_tokenizer else {
            return Ok(None);
        };
        let Some(pre_tok) = parse_unigram_pretok(pt) else {
            return Ok(None);
        };

        let mut raw_entries = Vec::new();
        let mut norm_entries = Vec::new();
        for at in &parsed.added_tokens {
            if at.content.is_empty() {
                return Ok(None);
            }
            let fl = AddedFlags {
                single_word: at.single_word,
                lstrip: at.lstrip,
                rstrip: at.rstrip,
            };
            if at.normalized {
                norm_entries.push((at.content.as_str(), fl));
            } else {
                raw_entries.push((at.content.as_str(), fl));
            }
        }
        let added_raw = AddedMatcher::build(&raw_entries)?;
        let added_normalized = AddedMatcher::build(&norm_entries)?;

        let mut min_score = f64::INFINITY;
        for &(_, s) in &parsed.model.vocab {
            if s < min_score {
                min_score = s;
            }
        }
        let unk_score = min_score - K_UNK_PENALTY;
        let trie = ByteTrie::build(&parsed.model.vocab);

        Ok(Some(Self {
            trie,
            unk_id,
            unk_score,
            added_raw,
            added_normalized,
            norm_steps,
            pre_tok,
        }))
    }

    pub(crate) fn count(&self, text: &str) -> u64 {
        if text.is_empty() {
            return 0;
        }
        let Some(raw) = &self.added_raw else {
            return self.count_after_raw(text, 0);
        };
        let mut total = 0u64;
        raw.for_each_part(text, |is_added, start, end| {
            if is_added {
                total += 1;
            } else {
                total += self.count_after_raw(&text[start..end], start);
            }
            true
        });
        total
    }

    fn count_after_raw(&self, segment: &str, orig_start: usize) -> u64 {
        if segment.is_empty() {
            return 0;
        }
        let normalized = apply_norm_steps(&self.norm_steps, segment);
        if normalized.is_empty() {
            return 0;
        }
        let Some(norm_matcher) = &self.added_normalized else {
            return self.count_pretokenized(&normalized, orig_start);
        };
        let mut total = 0u64;
        norm_matcher.for_each_part(&normalized, |is_added, start, end| {
            if is_added {
                total += 1;
            } else {
                total += self.count_pretokenized(&normalized[start..end], orig_start + start);
            }
            true
        });
        total
    }

    fn count_pretokenized(&self, text: &str, orig_start: usize) -> u64 {
        if text.is_empty() {
            return 0;
        }
        match self.pre_tok {
            UnigramPreTok::Metaspace {
                replacement,
                prepend,
                split,
            } => self.count_metaspace_piece(text, orig_start, replacement, prepend, split),
            UnigramPreTok::WhitespaceThenMetaspace {
                replacement,
                prepend,
                split,
            } => {
                let mut total = 0u64;
                let mut pos = 0usize;
                let mut first = true;
                for part in text.split_whitespace() {
                    let offset = if first {
                        first = false;
                        // Check if whitespace preceded the first token.
                        let lead_ws = text.len() - text.trim_start().len();
                        orig_start + lead_ws
                    } else {
                        pos + 1
                    };
                    total += self.count_metaspace_piece(part, offset, replacement, prepend, split);
                    pos = offset + part.len();
                }
                total
            }
        }
    }

    fn count_metaspace_piece(
        &self,
        text: &str,
        orig_start: usize,
        replacement: char,
        prepend: PrependScheme,
        split: bool,
    ) -> u64 {
        if text.is_empty() {
            return 0;
        }
        let mut rep_buf = [0u8; 4];
        let rep_str = replacement.encode_utf8(&mut rep_buf);
        let mut s: Cow<'_, str> = if text.contains(' ') {
            if replacement == '▁' {
                Cow::Owned(escape_spaces(text))
            } else {
                Cow::Owned(text.replace(' ', rep_str))
            }
        } else {
            Cow::Borrowed(text)
        };
        let should_prepend = match prepend {
            PrependScheme::Always => !s.starts_with(replacement),
            PrependScheme::First => orig_start == 0 && !s.starts_with(replacement),
            PrependScheme::Never => false,
        };
        if should_prepend {
            let mut owned = String::with_capacity(rep_str.len() + s.len());
            owned.push_str(rep_str);
            owned.push_str(&s);
            s = Cow::Owned(owned);
        }
        if !split {
            return self.viterbi_count(&s);
        }
        let mut total = 0u64;
        let mut start = 0usize;
        for (i, ch) in s.char_indices() {
            if i > start && ch == replacement {
                total += self.viterbi_count(&s[start..i]);
                start = i;
            }
        }
        if start < s.len() {
            total += self.viterbi_count(&s[start..]);
        }
        total
    }

    /// Exact Viterbi dynamic programming matching `tokenizers::models::unigram::Unigram::encode_optimized`.
    fn viterbi_count(&self, sentence: &str) -> u64 {
        let size = sentence.len();
        if size == 0 {
            return 0;
        }
        #[derive(Clone, Copy)]
        struct Node {
            id: u32,
            score: f64,
            starts_at: u32,
        }
        let mut best = vec![
            Node {
                id: 0,
                score: 0.0,
                starts_at: NONE_NODE,
            };
            size + 1
        ];
        let bytes = sentence.as_bytes();
        let mut starts_at = 0usize;
        while starts_at < size {
            let base_score = best[starts_at].score;
            let mblen = sentence[starts_at..].chars().next().unwrap().len_utf8();
            let mut has_single = false;
            self.trie
                .common_prefix_search(&bytes[starts_at..], |len, id, score| {
                    let key_pos = starts_at + len;
                    let cand = base_score + score;
                    let target = &mut best[key_pos];
                    if target.starts_at == NONE_NODE || cand > target.score {
                        target.score = cand;
                        target.starts_at = starts_at as u32;
                        target.id = id;
                    }
                    if len == mblen {
                        has_single = true;
                    }
                });
            if !has_single {
                let key_pos = starts_at + mblen;
                let cand = base_score + self.unk_score;
                let target = &mut best[key_pos];
                if target.starts_at == NONE_NODE || cand > target.score {
                    target.score = cand;
                    target.starts_at = starts_at as u32;
                    target.id = self.unk_id;
                }
            }
            starts_at += mblen;
        }

        // Backtrack fusing consecutive `unk_id` nodes into a single token.
        let mut count = 0u64;
        let mut in_unk = false;
        let mut ends_at = size;
        while ends_at > 0 {
            let node = best[ends_at];
            if node.id == self.unk_id {
                if !in_unk {
                    count += 1;
                    in_unk = true;
                }
            } else {
                count += 1;
                in_unk = false;
            }
            ends_at = node.starts_at as usize;
        }
        count
    }
}

fn parse_metaspace_fields(pt: &RawPreTok) -> Option<(char, PrependScheme, bool)> {
    let replacement = pt
        .replacement
        .as_deref()
        .and_then(|s| s.chars().next())
        .unwrap_or('▁');
    let prepend = match pt.prepend_scheme.as_deref() {
        Some("always") => PrependScheme::Always,
        Some("first") => PrependScheme::First,
        Some("never") => PrependScheme::Never,
        None => {
            if pt.add_prefix_space.unwrap_or(true) {
                PrependScheme::Always
            } else {
                PrependScheme::Never
            }
        }
        _ => return None,
    };
    Some((replacement, prepend, pt.split.unwrap_or(true)))
}

fn parse_unigram_pretok(pt: &RawPreTok) -> Option<UnigramPreTok> {
    match pt.kind.as_str() {
        "Metaspace" => {
            let (replacement, prepend, split) = parse_metaspace_fields(pt)?;
            Some(UnigramPreTok::Metaspace {
                replacement,
                prepend,
                split,
            })
        }
        "Sequence" => {
            if pt.pretokenizers.len() == 2
                && pt.pretokenizers[0].kind == "WhitespaceSplit"
                && pt.pretokenizers[1].kind == "Metaspace"
            {
                let (replacement, prepend, split) = parse_metaspace_fields(&pt.pretokenizers[1])?;
                Some(UnigramPreTok::WhitespaceThenMetaspace {
                    replacement,
                    prepend,
                    split,
                })
            } else {
                None
            }
        }
        _ => None,
    }
}

#[derive(Deserialize)]
struct RawTokenizer {
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
    normalizer: Option<RawNorm>,
    pre_tokenizer: Option<RawPreTok>,
    model: RawModel,
}

#[derive(Deserialize)]
struct RawPreTok {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    pretokenizers: Vec<RawPreTok>,
    replacement: Option<String>,
    prepend_scheme: Option<String>,
    add_prefix_space: Option<bool>,
    split: Option<bool>,
}

#[derive(Deserialize)]
struct RawModel {
    #[serde(rename = "type")]
    kind: Option<String>,
    unk_id: Option<u32>,
    byte_fallback: Option<bool>,
    vocab: Vec<(String, f64)>,
}

#[cfg(all(test, feature = "hf-tokenizers"))]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires cached HuggingFace Unigram tokenizer.json files"]
    fn native_unigram_matches_tokenizers_crate_on_all_3_repos() {
        let cache = std::env::var("LEXCOUNT_TEST_CACHE").unwrap();
        let corpus = [
            "",
            " ",
            "   ",
            "hello world",
            "The quick brown fox jumps over the lazy dog. Café 南山 🧪 fn main() { println!(\"ok\"); }",
            "Hey friend!     How are you?!? I'll don't 1234567890 !@#$%^&*()\r\n\n\t",
            "<s>hello world</s> <unk> <pad>",
            "👨‍👩‍👧‍👦 🇺🇸 日本語 한국어 العربية ﬁ Ⅻ ½",
            &"a".repeat(200),
            "   leading and   multiple   spaces   trailing   ",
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
            let Some(native) = HfUnigram::try_load(&bytes).unwrap() else {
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
        assert_eq!(
            checked, 3,
            "expected all 3 HF-Unigram repos, checked {checked}"
        );
    }
}
