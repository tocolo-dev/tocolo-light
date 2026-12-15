//! Compile the byte alphabet, merge index and safe split rules once per
//! tokenizer. The counting paths only consult the completed tables.
use super::load::{self, AddedEntries, Build, MergeInput, RawModel, RawTokenizer};
use super::{
    AddedFlags, AddedMatcher, AddedSafety, ByteLevelBpe, Error, MergeTable, Normalization,
    PieceSet, PreTokStage, RawAddedToken, RawPreTokenizer, SplitBlockers, StageSafety,
    VERIFIED_SINGLE_MAX_BYTES, VerifiedMergeTree, decode_gpt2_bytes_into, decode_gpt2_bytes_stack,
    gpt2_byte_maps, merge_small_count, parse_bytelevel_pretokenizer,
};
use crate::backends::bpe::AsciiFastPath;
use crate::backends::hf_json::FastVocab;

impl ByteLevelBpe {
    /// Attempt to compile `bytes` (`tokenizer.json`) into the native ByteLevel-BPE fast path.
    /// Returns `Ok(None)` when the tokenizer uses features outside this fast path (WordPiece,
    /// Unigram, Metaspace/Replace-space BPE, or exotic normalizers), letting the caller fall back.
    pub(crate) fn try_load(
        bytes: &[u8],
        extra_special: Option<&str>,
    ) -> Result<Option<Self>, Error> {
        Self::try_load_configured(bytes, extra_special, None)
    }

    pub(crate) fn try_load_configured(
        bytes: &[u8],
        extra_special: Option<&str>,
        split_pattern: Option<&str>,
    ) -> Result<Option<Self>, Error> {
        load::load_bpe(bytes, |meta, vocab, merges| {
            Self::build_from_parts(meta, vocab, merges, extra_special, split_pattern)
        })
    }

    fn build_from_parts(
        mut parsed: RawTokenizer<'_>,
        vocab: FastVocab<'_>,
        merges_input: MergeInput<'_>,
        extra_special: Option<&str>,
        split_pattern: Option<&str>,
    ) -> Result<Build<Self>, Error> {
        if !parsed.model.is_plain_bpe() {
            return Ok(Build::Unsupported);
        }
        let Some(normalization) = Normalization::parse(parsed.normalizer.as_ref())? else {
            return Ok(Build::Unsupported);
        };
        let Some(stages) = stages(parsed.pre_tokenizer, split_pattern)? else {
            return Ok(Build::Unsupported);
        };
        let mut marker_lookahead = stages
            .iter()
            .map(|s| match s {
                PreTokStage::Literal { marker, .. } => marker.len(),
                _ => 0,
            })
            .sum::<usize>();
        if normalization == Normalization::RetrievalUnescape
            && parsed.added_tokens.iter().any(RawAddedToken::is_normalized)
        {
            return Ok(Build::Unsupported);
        }
        let bound_markers = normalization == Normalization::Nfkc || marker_lookahead != 0;
        let Some(mut added) =
            AddedEntries::prepare(&mut parsed.added_tokens, bound_markers, |s| {
                normalization.apply(s)
            })?
        else {
            return Ok(Build::Unsupported);
        };
        if let Some(extra) = extra_special {
            added.raw.push((extra, AddedFlags::default()));
        }
        let (added_raw, added_normalized) = added.matchers()?;

        // An added token can change where a subsequent literal split starts.
        // Look past the combined widths of the stages. Stripping flags can
        // absorb unlimited whitespace, so check the entire input in that case.
        if let Some(m) = &added_normalized {
            marker_lookahead = if m.has_any_flags {
                usize::MAX
            } else {
                marker_lookahead.saturating_add(m.max_pattern_len())
            };
        }
        let (b2u, u2b) = gpt2_byte_maps();
        let Some((byte_ids, sparse_bytes)) = alphabet(&vocab, &parsed.model, &b2u)? else {
            return Ok(Build::Unsupported);
        };
        let ignore_merges = parsed.model.ignore_merges.unwrap_or(false);
        let (merges, merge_tree) = {
            let Some(chunks) = merges_input.resolve(&vocab, |_: &mut (), _, _, _| {}) else {
                return Ok(Build::Retry);
            };
            let ranked = load::ranked_chunks(&chunks)?;
            let count = ranked.iter().map(|(entries, _)| entries.len()).sum();
            let merges = MergeTable::build_from_chunks(count, &ranked)?;
            let tree = if ignore_merges {
                None
            } else {
                merges.verify_merge_tree(
                    vocab.len(),
                    vocab.iter().map(|(_, id)| id),
                    byte_ids.iter().copied().filter(|&id| id != u32::MAX),
                    &ranked,
                )
            };
            (merges, tree)
        };
        let ascii_pairs = merges.ascii_pairs(&byte_ids[..128]);
        let stage_safety = StageSafety::analyze(&stages);
        let added_safety = AddedSafety::analyze(&added, normalization, &stage_safety)?;
        let mut model = Self {
            byte_ids,
            sparse_bytes,
            ignore_merges,
            merges,
            ascii_pairs,
            whole_vocab: None,
            added_raw,
            added_normalized,
            overlapping_added_tokens: added.may_overlap(),
            fused: super::Fused::select(&stages),
            stages,
            marker_lookahead,
            normalization,
            stage_safety,
            added_safety,
            max_token_bytes: None,
        };
        model.max_token_bytes = model.byte_bound(&vocab, &added);
        model.whole_vocab = if ignore_merges {
            if vocab.iter().any(|(key, _)| {
                key.len() > u16::MAX as usize && key.chars().count() > u16::MAX as usize
            }) {
                return Ok(Build::Unsupported);
            }
            direct_index(&vocab, &u2b)?
        } else {
            model.verified_index(&vocab, &u2b, merge_tree.as_ref())?
        };
        Ok(Build::Ready(model))
    }

    /// Only count source bytes towards a budget if no stage can delete
    /// an unbounded stretch of the original text.
    fn byte_bound(&self, vocab: &FastVocab<'_>, added: &AddedEntries<'_>) -> Option<u64> {
        if self.can_erase_input()
            || !matches!(
                self.normalization,
                Normalization::Identity | Normalization::Nfc
            )
        {
            return None;
        }
        let mut max_raw = 0;
        let mut max_norm = 0;
        for (group, bound) in [
            (&added.raw, &mut max_raw),
            (&added.normalized, &mut max_norm),
        ] {
            for (s, fl) in group {
                if fl.lstrip || fl.rstrip {
                    return None;
                }
                *bound = (*bound).max(s.len() as u64);
            }
        }
        // Every GPT-2 alphabet scalar represents one byte. NFC can
        // compose up to three input bytes per output byte.
        let multiplier = if self.normalization == Normalization::Nfc {
            3
        } else {
            1
        };
        let longest = vocab
            .iter()
            .map(|(k, _)| k.chars().count() as u64)
            .max()
            .unwrap_or(1);
        Some(
            longest
                .max(max_norm)
                .max(1)
                .saturating_mul(multiplier)
                .max(max_raw),
        )
    }

    /// A tree proof avoids running the merge algorithm. With sparse IDs
    /// or ambiguous origins, verify each remaining candidate by counting it.
    fn verified_index(
        &self,
        vocab: &FastVocab<'_>,
        u2b: &[u16; 324],
        tree: Option<&VerifiedMergeTree>,
    ) -> Result<Option<PieceSet>, Error> {
        let decode = |key: &str, buf: &mut [u8]| {
            let n = decode_gpt2_bytes_stack(key, u2b, buf)?;
            // The direct pair table handles one- and two-byte inputs.
            (n >= 3
                && ((tree.is_some() && !self.sparse_bytes)
                    || buf[..n]
                        .iter()
                        .all(|&b| self.byte_ids[b as usize] != u32::MAX)))
            .then_some(n)
        };
        let verified = vocab.select(|key, id| {
            if let Some(tree) = tree {
                if tree.is_verified(id) {
                    return true;
                }
                if !tree.has_merge_output(id) {
                    return false;
                }
            }
            let mut buf = [0; VERIFIED_SINGLE_MAX_BYTES];
            decode(key, &mut buf).is_some_and(|n| {
                merge_small_count(&self.byte_ids, &self.merges, &self.ascii_pairs, &buf[..n]) == 1
            })
        });
        PieceSet::build_from_slice(&verified, verified.len(), true, |&(id, key), push| {
            let mut buf = [0; VERIFIED_SINGLE_MAX_BYTES];
            if let Some(n) = decode(key, &mut buf) {
                push(&buf[..n], u64::from(u32::MAX - id));
            }
        })
    }
}

/// With ignore_merges, a direct vocabulary hit wins before any BPE step.
fn direct_index(vocab: &FastVocab<'_>, u2b: &[u16; 324]) -> Result<Option<PieceSet>, Error> {
    PieceSet::build_from_slice(vocab.entries(), vocab.len(), true, |(key, id), push| {
        let priority = u64::from(u32::MAX - *id);
        if key.len() <= 64 {
            let mut buf = [0; 64];
            if let Some(n) = decode_gpt2_bytes_stack(key, u2b, &mut buf)
                && n >= 2
            {
                push(&buf[..n], priority);
            }
        } else {
            let mut buf = Vec::with_capacity(key.len());
            if decode_gpt2_bytes_into(key, u2b, &mut buf) && buf.len() >= 2 {
                push(&buf, priority);
            }
        }
    })
}

fn stages(
    pt: Option<RawPreTokenizer>,
    split_pattern: Option<&str>,
) -> Result<Option<Vec<PreTokStage>>, Error> {
    let Some(mut pt) = pt else {
        return Ok(None);
    };
    if let Some(pattern) = split_pattern {
        let [split, byte] = pt.pretokenizers.as_mut_slice() else {
            return Ok(None);
        };
        if pt.kind != "Sequence"
            || split.kind != "Split"
            || split.behavior.as_deref() != Some("Isolated")
            || split.invert.unwrap_or(false)
            || byte.kind != "ByteLevel"
            || byte.use_regex != Some(false)
        {
            return Ok(None);
        }
        let Some(raw) = split
            .pattern
            .as_mut()
            .filter(|p| p.string.is_none())
            .and_then(|p| p.regex.as_mut())
        else {
            return Ok(None);
        };
        pattern.clone_into(raw);
    }
    parse_bytelevel_pretokenizer(&pt)
}

/// Map valid source bytes to GPT-2 vocabulary IDs. Some tokenizers omit
/// control or leading bytes, which disables shortcuts that assume coverage.
fn alphabet(
    vocab: &FastVocab<'_>,
    model: &RawModel<'_>,
    b2u: &[char; 256],
) -> Result<Option<([u32; 256], bool)>, Error> {
    load::validate_ids(vocab)?;
    let mut byte_ids = [0u32; 256];
    let mut sparse_bytes = false;
    let mut char_buf = [0u8; 4];
    for b in 0..256usize {
        let s = b2u[b].encode_utf8(&mut char_buf);
        if let Some(id) = vocab.get(s) {
            byte_ids[b] = id;
        } else if !load::possible_utf8_byte(b) {
            byte_ids[b] = u32::MAX;
        } else if matches!(b, 0..=31 | 0xf0..=0xf4)
            && model.unk_token.is_none()
            && !model.byte_fallback.unwrap_or(false)
        {
            // No unknown-token substitution or fallback. The upstream
            // BPE omits missing symbols inside each pre-tokenized piece.
            sparse_bytes = true;
            byte_ids[b] = u32::MAX;
        } else {
            return Ok(None);
        }
    }
    Ok(Some((byte_ids, sparse_bytes)))
}

impl StageSafety {
    fn analyze(stages: &[PreTokStage]) -> Self {
        let mut has_nl_safe_split = false;
        let mut has_gpt2_split = false;
        let mut has_space_bridged = false;
        let mut has_literal_stage = false;
        let mut has_isolated_nl_literal = false;
        let mut digits_isolated = false;
        let mut removes_input = false;
        let mut custom_regex = false;
        let mut digit_lookahead = false;
        let mut all_stages_nl_or_gpt2 = !stages.is_empty();
        for s in stages {
            match s {
                PreTokStage::Split {
                    fast_ascii,
                    isolated_gaps,
                    ..
                } => {
                    removes_input |= !isolated_gaps;
                    custom_regex |= *fast_ascii == AsciiFastPath::None;
                    if fast_ascii.is_nl_safe() {
                        has_nl_safe_split = true;
                        if !fast_ascii.is_inline_safe() {
                            has_space_bridged = true;
                        }
                    } else if *fast_ascii == AsciiFastPath::Gpt2ByteLevel {
                        has_gpt2_split = true;
                    } else {
                        all_stages_nl_or_gpt2 = false;
                    }
                }
                PreTokStage::Digits { .. } | PreTokStage::DigitsUpTo3 => digits_isolated = true,
                PreTokStage::RightGroupDecimal {
                    require_word_boundary,
                    ..
                } => {
                    digit_lookahead = true;
                    // Cohere leaves digits followed by a word character inside the gap.
                    digits_isolated |= !require_word_boundary;
                }
                PreTokStage::LeadingDecimalMod3 | PreTokStage::LeadingDecimal3 => {
                    digit_lookahead = true;
                    if !digits_isolated {
                        all_stages_nl_or_gpt2 = false;
                    }
                }
                PreTokStage::NonAsciiRun => {}
                // A literal without `\n` (or an isolated `"\n"` literal) never crosses a `\n` seam,
                // though it disables inline space seams (e.g. Nemotron-Parse-2.0 / 3.5-Parse).
                PreTokStage::Literal { marker, removed } => {
                    removes_input |= removed;
                    if marker == "\n" && !*removed {
                        has_isolated_nl_literal = true;
                        has_literal_stage = true;
                    } else if !marker.contains('\n') {
                        has_literal_stage = true;
                    } else {
                        all_stages_nl_or_gpt2 = false;
                    }
                }
            }
        }
        let stages_nl_safe = all_stages_nl_or_gpt2 && has_nl_safe_split && !has_gpt2_split;
        let stages_inline_safe = stages_nl_safe && !has_space_bridged && !has_literal_stage;
        let stages_gpt2_safe = all_stages_nl_or_gpt2 && has_gpt2_split;
        Self {
            newline: stages_nl_safe,
            inline: stages_inline_safe,
            gpt2: stages_gpt2_safe,
            has_literal: has_literal_stage,
            isolates_newline: has_isolated_nl_literal,
            removes_input,
            custom_regex,
            digit_lookahead,
        }
    }
}

impl AddedSafety {
    fn analyze(
        added: &AddedEntries<'_>,
        normalization: Normalization,
        stages: &StageSafety,
    ) -> Result<Self, Error> {
        // Pure flag-free `\n`-runs (`\n`, `\n\n`, ..., e.g. EXAONE-4.5 / K-EXAONE) never cross a
        // `\n | non-\n` cut, so they remain safe for newline-delimited parallelism.
        let is_nl_blocking = |s: &str, fl: AddedFlags| -> bool {
            fl.lstrip
                || fl.rstrip
                || fl.single_word
                || (s.contains('\n') && !s.bytes().all(|b| b == b'\n'))
        };
        let nl_blockers = SplitBlockers::new(
            &added.raw,
            &added.normalized,
            is_nl_blocking,
            is_nl_blocking,
        )?;
        let no_nl_or_flags = nl_blockers.is_empty();
        let nl_safe = normalization.preserves_line_boundaries() && no_nl_or_flags;
        let nfkc_nl_safe = normalization == Normalization::Nfkc && no_nl_or_flags;
        let nl_lstrip_barrier = !nl_safe
            && stages.newline
            && normalization.preserves_line_boundaries()
            && added.normalized.is_empty()
            && added.raw.iter().any(|&(s, _)| s == "\n")
            && added.raw.iter().all(|&(s, fl)| {
                !fl.rstrip
                    && !fl.single_word
                    && (!s.contains('\n') || s.bytes().all(|b| b == b'\n'))
            });
        let blocking_norm_flag_free = nl_blockers.raw.is_none()
            && nl_blockers.normalized.is_some()
            && added
                .normalized
                .iter()
                .filter(|&&(s, fl)| is_nl_blocking(s, fl))
                .all(|&(_, fl)| !fl.lstrip && !fl.rstrip && !fl.single_word);
        // Pure >=2-space runs (`"  "`, ..., `" "*31`) can never overlap an isolated single-space
        // seam (`<non-ws> | ' ' <non-ws>`) or a JSON quote seam (`alpha | '"' [,:\}\]]`), so only
        // quote-bearing or mixed/single-space added tokens block inline seams.
        let is_inline_blocking = |s: &str| -> bool {
            s.contains('"') || (s.contains(' ') && !(s.len() >= 2 && s.bytes().all(|b| b == b' ')))
        };
        let norm_no_space_or_quote = added.normalized.iter().all(|(s, _)| !is_inline_blocking(s));
        let no_space_or_quote =
            norm_no_space_or_quote && added.raw.iter().all(|(s, _)| !is_inline_blocking(s));
        let inline_safe = nl_safe && stages.inline && no_space_or_quote;
        let mut inline_space_cross_prev = [0u64; 2];
        if nl_safe && norm_no_space_or_quote {
            for &(s, _) in &added.raw {
                let b = s.as_bytes();
                for i in 1..b.len() {
                    if b[i] == b' ' {
                        let p = b[i - 1];
                        if p < 128 && p != b' ' {
                            inline_space_cross_prev[(p >> 6) as usize] |= 1u64 << (p & 63);
                        }
                    }
                }
            }
        }
        let any_cross_punct_digit = (0u8..128).any(|p| {
            ((p.is_ascii_punctuation() && p != b'\'') || p.is_ascii_digit())
                && ((inline_space_cross_prev[(p >> 6) as usize] >> (p & 63)) & 1) != 0
        });
        let any_cross_alpha = (b'A'..=b'Z')
            .chain(b'a'..=b'z')
            .any(|p| ((inline_space_cross_prev[(p >> 6) as usize] >> (p & 63)) & 1) != 0);
        let inline_space_static_safe = nl_safe
            && stages.inline
            && norm_no_space_or_quote
            && !any_cross_alpha
            && !any_cross_punct_digit;
        let punct_space_static_safe = nl_safe
            && stages.newline
            && !stages.has_literal
            && norm_no_space_or_quote
            && !any_cross_punct_digit;
        let (blocking_inline_raw, blocking_inline_max_len) = if nl_safe
            && stages.newline
            && !stages.has_literal
            && !no_space_or_quote
            && norm_no_space_or_quote
        {
            let blocking: Vec<(&str, AddedFlags)> = added
                .raw
                .iter()
                .copied()
                .filter(|&(s, _)| is_inline_blocking(s))
                .collect();
            let max_len = blocking.iter().map(|&(s, _)| s.len()).max().unwrap_or(0);
            (AddedMatcher::build(&blocking)?, max_len)
        } else {
            (None, 0)
        };
        let single_space_safe = added
            .raw
            .iter()
            .chain(added.normalized.iter())
            .all(|(s, _)| !s.contains(' ') || (s.len() >= 2 && s.bytes().all(|b| b == b' ')));
        Ok(Self {
            no_nl_or_flags,
            nl_safe,
            nfkc_nl_safe,
            inline_safe,
            no_space_or_quote,
            single_space_safe,
            nl_blockers,
            blocking_inline_raw,
            blocking_inline_max_len,
            inline_space_cross_prev,
            inline_space_static_safe,
            punct_space_static_safe,
            nl_lstrip_barrier,
            blocking_norm_flag_free,
        })
    }
}
