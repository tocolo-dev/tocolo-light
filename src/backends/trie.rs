//! Flat Structure-of-Arrays (SoA) byte trie for O(matched_len) prefix search.
//!
//! Used for A/B benchmarking alongside the existing hash-based paths in
//! `inkling.rs` and `wordpiece.rs`.
#![allow(dead_code)]
use crate::Error;

pub(crate) const NONE_NODE: u32 = u32::MAX;
pub(crate) const NONE_VAL: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct TrieNode {
    edge_start: u32,
    value: u32,
    edge_len: u16,
}

/// Compact flat SoA byte trie mapping arbitrary non-empty byte slices to `u32` values (`< u32::MAX`).
pub(crate) struct ByteTrie {
    root_children: [u32; 256],
    edge_bytes: Vec<u8>,
    edge_targets: Vec<u32>,
    nodes: Vec<TrieNode>,
}

impl ByteTrie {
    /// Build from an arbitrary sequence of `(bytes, value)` entries. When duplicate keys appear,
    /// the last entry in iteration order wins.
    pub(crate) fn build<'a>(
        entries: impl IntoIterator<Item = (&'a [u8], u32)>,
    ) -> Result<Self, Error> {
        let mut sorted: Vec<(&'a [u8], usize, u32)> = entries
            .into_iter()
            .enumerate()
            .filter(|(_, (k, _))| !k.is_empty())
            .map(|(ord, (k, v))| (k, ord, v))
            .collect();
        sorted.sort_unstable_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(&b.1)));

        let mut values: Vec<u32> = Vec::with_capacity(sorted.len().saturating_mul(2).max(16));
        values.push(NONE_VAL);
        let mut edges: Vec<(u32, u8, u32)> =
            Vec::with_capacity(sorted.len().saturating_mul(2).max(16));
        let mut path_nodes: Vec<u32> = Vec::with_capacity(64);
        path_nodes.push(0);
        let mut prev_key: &[u8] = &[];

        for (key, _, val) in sorted {
            if val == NONE_VAL {
                return Err(Error::Artifact(
                    "ByteTrie value u32::MAX is reserved".into(),
                ));
            }
            let shared = prev_key
                .iter()
                .zip(key.iter())
                .take_while(|&(a, b)| a == b)
                .count();
            path_nodes.truncate(shared + 1);
            let mut cur = *path_nodes.last().expect("root node");
            for &b in &key[shared..] {
                let child = u32::try_from(values.len())
                    .ok()
                    .filter(|&n| n < NONE_NODE)
                    .ok_or_else(|| Error::Artifact("ByteTrie exceeds 4G node limit".into()))?;
                values.push(NONE_VAL);
                edges.push((cur, b, child));
                path_nodes.push(child);
                cur = child;
            }
            values[cur as usize] = val;
            prev_key = key;
        }

        let node_count = values.len();
        if edges.len() >= NONE_NODE as usize {
            return Err(Error::Artifact("ByteTrie exceeds 4G edge limit".into()));
        }

        // Counting sort edges by parent; within each parent, creation order is already byte-sorted.
        let mut offsets = vec![0u32; node_count + 1];
        for &(parent, _, _) in &edges {
            offsets[parent as usize + 1] += 1;
        }
        for i in 0..node_count {
            offsets[i + 1] += offsets[i];
        }
        let mut edge_bytes = vec![0u8; edges.len()];
        let mut edge_targets = vec![0u32; edges.len()];
        let mut cursor = offsets.clone();
        for &(parent, b, child) in &edges {
            let at = cursor[parent as usize] as usize;
            cursor[parent as usize] += 1;
            edge_bytes[at] = b;
            edge_targets[at] = child;
        }

        let mut root_children = [NONE_NODE; 256];
        let root_start = offsets[0] as usize;
        let root_end = offsets[1] as usize;
        for i in root_start..root_end {
            root_children[edge_bytes[i] as usize] = edge_targets[i];
        }

        let nodes = (0..node_count)
            .map(|i| TrieNode {
                edge_start: offsets[i],
                value: values[i],
                edge_len: (offsets[i + 1] - offsets[i]) as u16,
            })
            .collect();

        Ok(Self {
            root_children,
            edge_bytes,
            edge_targets,
            nodes,
        })
    }

    /// Approximate heap memory footprint of the finalized trie in bytes.
    pub(crate) fn memory_bytes(&self) -> usize {
        self.edge_bytes.capacity()
            + self.edge_targets.capacity() * std::mem::size_of::<u32>()
            + self.nodes.capacity() * std::mem::size_of::<TrieNode>()
            + std::mem::size_of_val(&self.root_children)
    }

    #[inline(always)]
    fn step_byte(&self, node: u32, b: u8) -> Option<u32> {
        if node == 0 {
            let child = self.root_children[b as usize];
            return (child != NONE_NODE).then_some(child);
        }
        let n = self.nodes[node as usize];
        let start = n.edge_start as usize;
        let slice = &self.edge_bytes[start..start + n.edge_len as usize];
        let pos = if slice.len() <= 16 {
            slice
                .iter()
                .position(|&eb| eb >= b)
                .filter(|&p| slice[p] == b)
        } else {
            slice.binary_search(&b).ok()
        }?;
        Some(self.edge_targets[start + pos])
    }

    /// Walk `bytes` starting at `start_node`, returning the destination node if present.
    #[inline]
    pub(crate) fn step_bytes(&self, start_node: u32, bytes: &[u8]) -> Option<u32> {
        let mut cur = start_node;
        for &b in bytes {
            cur = self.step_byte(cur, b)?;
        }
        Some(cur)
    }

    /// Exact membership lookup returning the stored value.
    #[inline(always)]
    pub(crate) fn exact(&self, bytes: &[u8]) -> Option<u32> {
        let node = self.step_bytes(0, bytes)?;
        let val = self.nodes[node as usize].value;
        (val != NONE_VAL).then_some(val)
    }

    /// Longest prefix of `bytes` present in the trie from root, returning `(matched_len, value)`.
    #[inline(always)]
    pub(crate) fn longest_prefix(&self, bytes: &[u8]) -> Option<(usize, u32)> {
        let &b0 = bytes.first()?;
        let first = self.root_children[b0 as usize];
        if first == NONE_NODE {
            return None;
        }
        let mut cur = first;
        let mut best = None;
        let v0 = self.nodes[cur as usize].value;
        if v0 != NONE_VAL {
            best = Some((1, v0));
        }
        for (i, &b) in bytes.iter().enumerate().skip(1) {
            let n = self.nodes[cur as usize];
            let start = n.edge_start as usize;
            let slice = &self.edge_bytes[start..start + n.edge_len as usize];
            let pos = if slice.len() <= 16 {
                slice
                    .iter()
                    .position(|&eb| eb >= b)
                    .filter(|&p| slice[p] == b)
            } else {
                slice.binary_search(&b).ok()
            };
            let Some(pos) = pos else {
                break;
            };
            cur = self.edge_targets[start + pos];
            let v = self.nodes[cur as usize].value;
            if v != NONE_VAL {
                best = Some((i + 1, v));
            }
        }
        best
    }

    /// Longest non-empty prefix of `bytes` reachable from an already-resolved `start_node`
    /// (e.g., the `##` continuing-subword node in WordPiece).
    #[inline(always)]
    pub(crate) fn longest_prefix_from(
        &self,
        start_node: u32,
        bytes: &[u8],
    ) -> Option<(usize, u32)> {
        let mut cur = start_node;
        let mut best = None;
        for (i, &b) in bytes.iter().enumerate() {
            let Some(next) = self.step_byte(cur, b) else {
                break;
            };
            cur = next;
            let v = self.nodes[cur as usize].value;
            if v != NONE_VAL {
                best = Some((i + 1, v));
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use crate::Artifact;
    use crate::backends::bpe::O200K_BASE_PAT_STR;
    use crate::backends::inkling::{Encoder, TrieEncoder};
    use crate::backends::wordpiece::{WordPiece, WordPieceTrie};
    use base64::{Engine as _, engine::general_purpose::STANDARD};

    fn synthetic_inkling_artifact(tokens: &[Vec<u8>]) -> (Vec<u8>, Artifact) {
        let mut out = String::new();
        for (i, tok) in tokens.iter().enumerate() {
            out.push_str(&STANDARD.encode(tok));
            out.push(' ');
            out.push_str(&i.to_string());
            out.push('\n');
        }
        let raw = out.into_bytes();
        let pin = Artifact {
            format: Some("inkling".into()),
            pattern: Some(O200K_BASE_PAT_STR.into()),
            chunking: None,
            ordinary_vocab_size: Some(tokens.len() as u32),
            url: None,
            revision: "rev".into(),
            sha256: "0".repeat(64),
            bytes: raw.len() as u64,
            license: "MIT".into(),
            user_template: None,
            speech_voices: None,
        };
        (raw, pin)
    }

    #[test]
    fn byte_trie_matches_existing_inkling_and_wordpiece_exactly() {
        // 1. Inkling parity (all 256 bytes + multi-byte merged pieces).
        let mut toks: Vec<Vec<u8>> = (0u8..=255).map(|b| vec![b]).collect();
        for extra in [
            b"he".as_slice(),
            b"ll",
            b"lo",
            b"hel",
            b"hell",
            b"hello",
            b" wo",
            b"wor",
            b"worl",
            b"world",
            b" world",
            b"the",
            b" the",
            b"ing",
            b"tion",
            b"ification",
            "日本".as_bytes(),
            "日本語".as_bytes(),
        ] {
            toks.push(extra.to_vec());
        }
        let (raw, pin) = synthetic_inkling_artifact(&toks);
        let enc_map = Encoder::load(&raw, &pin).unwrap();
        let enc_trie = TrieEncoder::load(&raw, &pin).unwrap();
        for s in [
            "",
            "hello world",
            "the hello worldification testing日本語🚀 1234567890",
            "supercalifragilisticexpialidocious_camelCaseIdentifier_v2",
        ] {
            assert_eq!(
                enc_map.count(s).unwrap(),
                enc_trie.count(s).unwrap(),
                "Inkling mismatch on {s:?}"
            );
        }

        // 2. WordPiece parity (ASCII, CJK, accents, long OOV, continuing subwords).
        let wp_json = serde_json::json!({
            "version": "1.0",
            "normalizer": {
                "type": "BertNormalizer",
                "clean_text": true,
                "handle_chinese_chars": true,
                "strip_accents": null,
                "lowercase": true
            },
            "pre_tokenizer": { "type": "BertPreTokenizer" },
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {
                    "[UNK]": 0, "he": 1, "##l": 2, "##lo": 3, "hello": 4,
                    "world": 5, "cafe": 6, "ca": 7, "##fe": 8, "a": 9, "##a": 10,
                    "ver": 11, "##if": 12, "##ication": 13, "the": 14, "##s": 15,
                    "日": 16, "本": 17, "語": 18, "super": 19, "##cal": 20, "##i": 21
                }
            }
        })
        .to_string();
        let wp_set = WordPiece::try_load(wp_json.as_bytes()).unwrap().unwrap();
        let wp_trie = WordPieceTrie::try_load(wp_json.as_bytes())
            .unwrap()
            .unwrap();
        for s in [
            "",
            "Hello World! Café verification hellos",
            "supercaliii unmatchableword 日本語 Café naïve 123!",
            &"a".repeat(120),
        ] {
            let expected = wp_set.count(s);
            assert_eq!(
                wp_trie.count(s, false),
                expected,
                "WordPieceTrie(no-hot) on {s:?}"
            );
            assert_eq!(
                wp_trie.count(s, true),
                expected,
                "WordPieceTrie(hot) on {s:?}"
            );
        }
    }

    #[cfg(feature = "bundled-openai")]
    #[test]
    #[ignore = "A/B release benchmark for ByteTrie vs FxHashMap/PieceSet"]
    fn bench_byte_trie_ab_inkling_and_wordpiece() {
        use std::io::Read;
        use std::time::Instant;

        // Decode bundled 200k o200k_base vocabulary for authentic production-scale A/B testing.
        let mut raw_zst = Vec::new();
        ruzstd::decoding::StreamingDecoder::new(
            include_bytes!("bpe_data/o200k_base.bin.zst").as_slice(),
        )
        .unwrap()
        .read_to_end(&mut raw_zst)
        .unwrap();
        let count = u32::from_le_bytes(raw_zst[0..4].try_into().unwrap()) as usize;
        let mut pos = 4usize;
        let mut o200k_toks: Vec<Vec<u8>> = Vec::with_capacity(count);
        for _ in 0..count {
            let len = u16::from_le_bytes(raw_zst[pos..pos + 2].try_into().unwrap()) as usize;
            pos += 2;
            o200k_toks.push(raw_zst[pos..pos + len].to_vec());
            pos += len;
        }

        // Workloads (~1 MiB each).
        let prose = "The quick brown fox jumps over the lazy dog while reading technical documentation about distributed systems, compilers, and tokenizers in 2026. ".repeat(7_000);
        let code = "pub fn compute_token_budget_window(ctx: &ContextWindowConfig, payload_bytes: &[u8]) -> Result<TokenBudgetSnapshot, AllocationError> { Ok(ctx.evaluate_fast_path(payload_bytes)?) }\n".repeat(5_600);
        let long_oov = "antidisestablishmentarianism_hyperparameterization_microarchitectural_serialization_deserialization_0123456789abcdef_xyzzy ".repeat(8_000);
        let multi =
            "Café naïve résumé 日本語テキスト処理とトークン化性能測定 한국어 테스트 العربية 🚀✨ "
                .repeat(11_000);
        let workloads = [
            ("prose", prose.as_str()),
            ("code", code.as_str()),
            ("long_oov", long_oov.as_str()),
            ("multilingual", multi.as_str()),
        ];

        // --- 1. Inkling H200K (200k vocab) ---
        let (ink_bytes, ink_pin) = synthetic_inkling_artifact(&o200k_toks);
        let t0 = Instant::now();
        let ink_map = Encoder::load(&ink_bytes, &ink_pin).unwrap();
        let ink_map_load = t0.elapsed();
        let t1 = Instant::now();
        let ink_trie = TrieEncoder::load(&ink_bytes, &ink_pin).unwrap();
        let ink_trie_load = t1.elapsed();
        eprintln!(
            "\n=== INKLING 200K A/B (vocab={}) ===\nLoad: FxHashMap={:.1}ms, ByteTrie={:.1}ms\nRAM:  FxHashMap={:.2} MiB, ByteTrie={:.2} MiB",
            o200k_toks.len(),
            ink_map_load.as_secs_f64() * 1000.0,
            ink_trie_load.as_secs_f64() * 1000.0,
            ink_map.approx_memory_bytes() as f64 / (1024.0 * 1024.0),
            ink_trie.approx_memory_bytes() as f64 / (1024.0 * 1024.0),
        );
        for &(name, doc) in &workloads {
            let expected = ink_map.count(doc).unwrap();
            let got = ink_trie.count(doc).unwrap();
            assert_eq!(expected, got, "Inkling parity mismatch on {name}");
            let iters = 5;
            let s0 = Instant::now();
            for _ in 0..iters {
                std::hint::black_box(ink_map.count(doc).unwrap());
            }
            let d_map = s0.elapsed();
            let s1 = Instant::now();
            for _ in 0..iters {
                std::hint::black_box(ink_trie.count(doc).unwrap());
            }
            let d_trie = s1.elapsed();
            let mb = (doc.len() * iters) as f64 / (1024.0 * 1024.0);
            eprintln!(
                "  Inkling {:12}: FxHashMap={:7.1} MB/s | ByteTrie={:7.1} MB/s | ratio={:.2}x",
                name,
                mb / d_map.as_secs_f64(),
                mb / d_trie.as_secs_f64(),
                d_map.as_secs_f64() / d_trie.as_secs_f64(),
            );
        }

        // --- 2. WordPiece (30,522 realistic BERT-sized vocab derived from o200k words + ##subwords) ---
        let mut wp_vocab = serde_json::Map::new();
        let mut next_id = 0u32;
        let add_tok =
            |map: &mut serde_json::Map<String, serde_json::Value>, next_id: &mut u32, s: String| {
                if !map.contains_key(&s) {
                    map.insert(s, serde_json::json!(*next_id));
                    *next_id += 1;
                }
            };
        add_tok(&mut wp_vocab, &mut next_id, "[UNK]".into());
        for c in b'a'..=b'z' {
            add_tok(&mut wp_vocab, &mut next_id, (c as char).to_string());
            add_tok(&mut wp_vocab, &mut next_id, format!("##{}", c as char));
        }
        for d in b'0'..=b'9' {
            add_tok(&mut wp_vocab, &mut next_id, (d as char).to_string());
            add_tok(&mut wp_vocab, &mut next_id, format!("##{}", d as char));
        }
        for tok in &o200k_toks {
            if wp_vocab.len() >= 30_522 {
                break;
            }
            let Ok(s) = std::str::from_utf8(tok) else {
                continue;
            };
            let trimmed = s.trim();
            if trimmed.len() >= 2
                && trimmed.len() <= 24
                && trimmed.bytes().all(|b| b.is_ascii_alphanumeric())
            {
                let low = trimmed.to_ascii_lowercase();
                if s.starts_with(' ') {
                    add_tok(&mut wp_vocab, &mut next_id, low);
                } else {
                    add_tok(&mut wp_vocab, &mut next_id, format!("##{low}"));
                }
            }
        }
        let wp_json = serde_json::json!({
            "version": "1.0",
            "normalizer": {
                "type": "BertNormalizer",
                "clean_text": true,
                "handle_chinese_chars": true,
                "strip_accents": null,
                "lowercase": true
            },
            "pre_tokenizer": { "type": "BertPreTokenizer" },
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": wp_vocab
            }
        })
        .to_string();
        let wp_bytes = wp_json.as_bytes();
        let t0 = Instant::now();
        let wp_set = WordPiece::try_load(wp_bytes).unwrap().unwrap();
        let wp_set_load = t0.elapsed();
        let t1 = Instant::now();
        let wp_trie = WordPieceTrie::try_load(wp_bytes).unwrap().unwrap();
        let wp_trie_load = t1.elapsed();
        eprintln!(
            "\n=== WORDPIECE 30.5K A/B ===\nLoad: PieceSet={:.1}ms, ByteTrie={:.1}ms\nRAM:  PieceSet={:.2} MiB, ByteTrie+hot={:.2} MiB",
            wp_set_load.as_secs_f64() * 1000.0,
            wp_trie_load.as_secs_f64() * 1000.0,
            wp_set.approx_vocab_memory_bytes() as f64 / (1024.0 * 1024.0),
            wp_trie.approx_vocab_memory_bytes() as f64 / (1024.0 * 1024.0),
        );
        for &(name, doc) in &workloads {
            let expected = wp_set.count(doc);
            assert_eq!(
                wp_trie.count(doc, false),
                expected,
                "WP trie(no-hot) parity on {name}"
            );
            assert_eq!(
                wp_trie.count(doc, true),
                expected,
                "WP trie(hot) parity on {name}"
            );
            let iters = 10;
            let s0 = Instant::now();
            for _ in 0..iters {
                std::hint::black_box(wp_set.count(doc));
            }
            let d_set = s0.elapsed();
            let s1 = Instant::now();
            for _ in 0..iters {
                std::hint::black_box(wp_trie.count(doc, false));
            }
            let d_trie = s1.elapsed();
            let s2 = Instant::now();
            for _ in 0..iters {
                std::hint::black_box(wp_trie.count(doc, true));
            }
            let d_hot = s2.elapsed();
            let mb = (doc.len() * iters) as f64 / (1024.0 * 1024.0);
            eprintln!(
                "  WordPiece {:12}: PieceSet={:7.1} MB/s | ByteTrie={:7.1} MB/s ({:.2}x) | ByteTrie+hot={:7.1} MB/s ({:.2}x)",
                name,
                mb / d_set.as_secs_f64(),
                mb / d_trie.as_secs_f64(),
                d_set.as_secs_f64() / d_trie.as_secs_f64(),
                mb / d_hot.as_secs_f64(),
                d_set.as_secs_f64() / d_hot.as_secs_f64(),
            );
        }
    }
}
