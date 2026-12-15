//! Compile Metaspace's alphabet, input pipeline and safe BPE boundaries.
//! Once a model is loaded, count, bounds and spans consult the same decisions.
use super::{
    AddedMatcher, AddedRuns, Error, FxHashMap, MergeTable, MetaspaceBpe, MetaspacePreTok, NONE,
    NormStep, PrependScheme, SP_BYTES, SpaceMode, SplitBlockers, StreamPrepend, apply_norm_steps,
    decode_byte_fallback, metaspace, parse_norm_steps,
};
use crate::backends::hf_bpe::{
    AddedFlags, MergeEntry,
    load::{
        self, AddedEntries, Build, MergeInput, RawModel, RawPreTokenizer, RawTokenizer, Resolved,
    },
};
use crate::backends::hf_json::FastVocab;

impl MetaspacePreTok {
    fn parse(raw: Option<&RawPreTokenizer>) -> Option<Self> {
        let Some(pt) = raw else {
            return Some(Self::None);
        };
        match pt.kind.as_str() {
            // Sarvam exports the same single ASCII space as a regex.
            "Split"
                if pt.behavior.as_deref() == Some("MergedWithPrevious")
                    && !pt.invert.unwrap_or(false)
                    && pt.pattern.as_ref().is_some_and(|p| {
                        matches!(
                            (p.string.as_deref(), p.regex.as_deref()),
                            (Some(" "), None) | (None, Some(" "))
                        )
                    }) =>
            {
                Some(Self::SplitSpaceMergedPrev)
            }
            "Metaspace" => Some(Self::Metaspace {
                replacement: pt
                    .replacement
                    .as_deref()
                    .and_then(|s| s.chars().next())
                    .unwrap_or('▁'),
                prepend: PrependScheme::parse(pt.prepend_scheme.as_deref(), pt.add_prefix_space)?,
                split: pt.split.unwrap_or(true),
            }),
            _ => None,
        }
    }

    fn splits_on_marker(&self) -> bool {
        matches!(
            self,
            Self::Metaspace {
                replacement: '▁',
                split: true,
                ..
            }
        )
    }
}

impl SpaceMode {
    fn select(
        pre: &MetaspacePreTok,
        steps: &[NormStep],
        has_marker: bool,
        no_normalized: bool,
        runs: Option<&AddedRuns>,
    ) -> Self {
        use MetaspacePreTok as Pre;
        use NormStep::{Precompiled, Prepend, ReplaceRegex, ReplaceString, Strip};
        // Replace alone can also stream an unknown or byte-fallback marker.
        if matches!(pre, Pre::None | Pre::SplitSpaceMergedPrev)
            && matches!(steps, [ReplaceString { from, to }] if from == " " && to == "▁")
            && runs.is_some()
        {
            return Self::Stream(StreamPrepend::None);
        }
        if !has_marker {
            return Self::General;
        }
        if let Pre::Metaspace {
            replacement: '▁',
            prepend,
            split: false,
        } = pre
            && steps.is_empty()
            && runs.is_some_and(|r| r.spaces == 0 && r.newlines == 0)
        {
            return Self::Stream(match prepend {
                PrependScheme::Never => StreamPrepend::None,
                PrependScheme::First => StreamPrepend::MetaspaceFirst,
                PrependScheme::Always => StreamPrepend::MetaspaceAlways,
            });
        }
        // The remaining shortcuts bypass normalized-token matching entirely.
        if !no_normalized {
            return Self::General;
        }
        match steps {
            [Prepend(p), ReplaceString { from, to }]
                if matches!(pre, Pre::None) && p == "▁" && from == " " && to == "▁" =>
            {
                Self::Stream(StreamPrepend::AlwaysRawSegment)
            }
            [Precompiled(_), Prepend(p), ReplaceString { from, to }]
                if matches!(pre, Pre::None) && p == "▁" && from == " " && to == "▁" =>
            {
                Self::PrecompiledPrepend
            }
            [ReplaceString { from, to }] if pre.splits_on_marker() && from == " " && to == "▁" => {
                Self::RedundantReplace
            }
            [
                Precompiled(cm),
                Strip {
                    left: false,
                    right: true,
                },
                ReplaceRegex { regex, to },
            ] if pre.splits_on_marker()
                && matches!(
                    pre,
                    Pre::Metaspace {
                        prepend: PrependScheme::Always,
                        ..
                    }
                )
                && cm.is_ascii_ws_to_space()
                && regex.as_str() == " {2,}"
                && (to == "▁" || to == " ") =>
            {
                Self::Asr
            }
            _ => Self::General,
        }
    }
}

impl AddedRuns {
    fn collect(normalized: &[(&str, AddedFlags)]) -> Result<Option<Self>, Error> {
        let mut spaces = 0;
        let mut newlines = 0;
        let mut other = Vec::new();
        for &(lit, flags) in normalized {
            if flags.single_word || flags.lstrip || flags.rstrip {
                return Ok(None);
            }
            if lit.contains('▁') || lit.contains(' ') {
                let count = lit.len() / SP_BYTES.len();
                if !(2..=63).contains(&count) || !lit.chars().all(|c| c == '▁') {
                    return Ok(None);
                }
                spaces |= 1 << count;
            } else {
                other.push((lit, flags));
            }
        }
        // When a literal contains a newline alongside other text, preserve
        // longest-match priority by keeping all newline runs in the matcher.
        if !other
            .iter()
            .any(|(s, _)| s.contains('\n') && (s.len() > 63 || !s.bytes().all(|b| b == b'\n')))
        {
            other.retain(|(s, _)| {
                if s.contains('\n') {
                    newlines |= 1 << s.len();
                    return false;
                }
                true
            });
        }
        Ok(Some(Self {
            other: AddedMatcher::build(&other)?,
            spaces,
            newlines,
        }))
    }
}

fn ms_blocker(s: &str, fl: AddedFlags) -> bool {
    fl.rstrip
        || fl.single_word
        || s.contains(' ')
        || (s.contains('▁') && !s.chars().all(|c| c == '▁'))
        || (s.contains('\n') && !s.bytes().all(|b| b == b'\n'))
}

impl MetaspaceBpe {
    pub(crate) fn try_load(bytes: &[u8]) -> Result<Option<Self>, Error> {
        load::load_bpe(bytes, Self::build_from_parts)
    }

    fn build_from_parts(
        mut parsed: RawTokenizer<'_>,
        vocab: FastVocab<'_>,
        merges_input: MergeInput<'_>,
    ) -> Result<Build<Self>, Error> {
        if !parsed.model.is_plain_bpe() || parsed.model.ignore_merges.unwrap_or(false) {
            return Ok(Build::Unsupported);
        }
        let mut norm_steps = Vec::new();
        if let Some(ref norm) = parsed.normalizer
            && !parse_norm_steps(norm, &mut norm_steps)?
        {
            return Ok(Build::Unsupported);
        }
        let Some(pre_tok) = MetaspacePreTok::parse(parsed.pre_tokenizer.as_ref()) else {
            return Ok(Build::Unsupported);
        };
        let Some(added) = AddedEntries::prepare(&mut parsed.added_tokens, false, |s| {
            apply_norm_steps(&norm_steps, s)
        })?
        else {
            return Ok(Build::Unsupported);
        };
        let (added_raw, added_normalized) = added.matchers()?;
        let runs = AddedRuns::collect(&added.normalized)?;
        let Some(alphabet) = Alphabet::build(&vocab, &parsed.model)? else {
            return Ok(Build::Unsupported);
        };
        let Alphabet {
            ascii_ids,
            char_ids,
            byte_fallback_ids,
            all_utf8_byte_fallback,
            unk_id,
        } = alphabet;
        let sp_id = char_ids.get(&'▁').copied().unwrap_or(NONE);
        let space = SpaceMode::select(
            &pre_tok,
            &norm_steps,
            sp_id != NONE,
            added_normalized.is_none(),
            runs.as_ref(),
        );
        let split_marker = sp_id != NONE && pre_tok.splits_on_marker();
        let index_raw_spaces =
            space.streams() || space == SpaceMode::PrecompiledPrepend || split_marker;

        let Some(parts) = resolve_merges(
            &vocab,
            merges_input,
            byte_fallback_ids.as_ref(),
            unknown_token(&parsed.model),
        ) else {
            return Ok(Build::Retry);
        };
        let ranked = load::ranked_chunks(&parts)?;
        let total = ranked.iter().map(|(entries, _)| entries.len()).sum();
        let stats = MergeStats::combine(&parts, &ranked);
        let merges = MergeTable::build_from_chunks(total, &ranked)?;
        let merge_tree = merges.verify_merge_tree(
            vocab.len(),
            vocab.iter().map(|(_, id)| id),
            ascii_ids
                .iter()
                .copied()
                .filter(|&id| id != NONE)
                .chain(char_ids.values().copied()),
            &ranked,
        );
        let has_merge_output = merge_tree
            .is_none()
            .then(|| merge_outputs(vocab.len(), &ranked));
        let unk_isolated = byte_fallback_ids.is_none()
            && unk_id.is_some_and(|id| {
                !ranked.iter().any(|(entries, _)| {
                    entries
                        .iter()
                        .any(|&(l, r, _, m)| l == id || r == id || m == id)
                })
            });

        let mut ascii_sp_ids = ascii_ids;
        ascii_sp_ids[b' ' as usize] = sp_id;
        // Only *direct* IDs prove a safe boundary. Fill ASCII fallback IDs
        // after the proof so that <0xNN> merges cannot create false cuts.
        let direct_ascii = ascii_sp_ids.map(|id| id != NONE);
        if let Some(ref bf) = byte_fallback_ids {
            for (b, slot) in ascii_sp_ids.iter_mut().enumerate() {
                if b != b' ' as usize && *slot == NONE {
                    *slot = bf[b];
                }
            }
        }
        let nl_safe_split = stats.nl_isolated && ascii_sp_ids[b'\n' as usize] != NONE;
        let mut ascii_cross = stats.ascii_cross;
        metaspace::guard_ascii_pairs(&mut ascii_cross, &direct_ascii, nl_safe_split);
        let ascii_sp_pairs = merges.ascii_pairs(&ascii_sp_ids);
        let mut sp_cross_prev = stats.sp_cross_prev;
        if sp_id == NONE {
            sp_cross_prev.fill(true);
        } else if space.prepend() == StreamPrepend::AlwaysRawSegment {
            // Interior partitions suppress a required prefix after raw literals.
            for (literal, _) in &added.raw {
                if let Some(&last) = literal.as_bytes().last() {
                    sp_cross_prev[last as usize] = true;
                }
            }
        }

        let nl_blockers = newline_blockers(&added, space.prepend())?;
        let (added_lstrip_ascii, non_ascii_lstrip) =
            metaspace::lstrip_starts(&added.raw, &added.normalized);
        let parallel_metaspace_norm_ok =
            split_marker && space_split_safe(&norm_steps, &added_lstrip_ascii, non_ascii_lstrip);
        let parallel_metaspace_added_static = added
            .raw
            .iter()
            .chain(&added.normalized)
            .all(|&(s, fl)| !ms_blocker(s, fl));
        #[cfg(feature = "parallel")]
        let parallel_metaspace_blocking_raw =
            if !parallel_metaspace_added_static && added.normalized.is_empty() {
                AddedMatcher::filtered(&added.raw, ms_blocker)?
            } else {
                None
            };
        // A cut before the first space keeps each normalized ▁ run intact.
        let added_space_safe_runtime = runs.is_some()
            && !added.raw.iter().any(|(lit, fl)| {
                lit.contains(' ')
                    || (lit.contains('▁') && (fl.single_word || !lit.chars().all(|c| c == '▁')))
            });
        let added_space_safe =
            added_space_safe_runtime && !added.raw.iter().any(|(_, fl)| fl.lstrip || fl.rstrip);
        let mut model = Self {
            ascii_ids,
            ascii_sp_ids,
            sp_id,
            char_ids,
            byte_fallback_ids,
            all_utf8_byte_fallback,
            unk_id,
            fuse_unk: parsed.model.fuse_unk.unwrap_or(false),
            unk_isolated,
            merges,
            ascii_sp_pairs,
            ascii_cross,
            verified_single: None,
            sp_cross_prev,
            nl_safe_split,
            space,
            added_raw,
            added_normalized,
            overlapping_added_tokens: added.may_overlap(),
            added_runs: runs.unwrap_or_default(),
            bpe_sp_runs: 0,
            added_space_safe,
            added_space_safe_runtime,
            nl_blockers,
            has_rstrip_raw_added: added.raw.iter().any(|(_, fl)| fl.rstrip),
            parallel_metaspace_norm_ok,
            parallel_metaspace_added_static,
            #[cfg(feature = "parallel")]
            parallel_metaspace_blocking_raw,
            added_lstrip_ascii,
            max_token_bytes: None,
            norm_steps,
            pre_tok,
        };
        model.max_token_bytes = model.byte_bound(&vocab, &added);
        if model.is_byte_bounded() && stats.dominant_space_runs() {
            let mut buf = String::with_capacity(63 * 3);
            for k in 1..=63usize {
                buf.push('▁');
                if k >= 2 && model.count_bpe_chunk_uncached(&buf, false, false) == 1 {
                    model.bpe_sp_runs |= 1u64 << k;
                }
            }
        }
        model.verified_single = model.build_verified_index(
            &vocab,
            merge_tree.as_ref(),
            has_merge_output.as_deref(),
            index_raw_spaces,
        )?;
        Ok(Build::Ready(model))
    }

    fn byte_bound(&self, vocab: &FastVocab<'_>, added: &AddedEntries<'_>) -> Option<u64> {
        if !self.is_byte_bounded()
            || (!self.all_utf8_byte_fallback && (self.unk_id.is_none() || self.fuse_unk))
        {
            return None;
        }
        // An unfused unknown can cover a four-byte scalar. A literal ▁
        // occupies at least as many bytes as its source space.
        let mut bound = if self.all_utf8_byte_fallback { 1 } else { 4 };
        for (s, fl) in added.raw.iter().chain(&added.normalized) {
            if fl.lstrip || fl.rstrip {
                return None;
            }
            bound = bound.max(s.len());
        }
        Some(vocab.iter().fold(bound, |n, (k, _)| n.max(k.len())) as u64)
    }
}

fn newline_blockers(
    added: &AddedEntries<'_>,
    stream_prepend: StreamPrepend,
) -> Result<SplitBlockers, Error> {
    // A newline run can be cut after its last byte only if the next
    // segment does not gain a new prefix from that raw added token.
    SplitBlockers::new(
        &added.raw,
        &added.normalized,
        |lit, fl| {
            fl.lstrip
                || fl.rstrip
                || (lit.contains('\n')
                    && (fl.single_word
                        || stream_prepend.restarts_after_raw()
                        || !lit.bytes().all(|b| b == b'\n')))
        },
        |lit, fl| {
            fl.lstrip
                || fl.rstrip
                || fl.single_word
                || (lit.contains('\n') && (lit.len() > 63 || !lit.bytes().all(|b| b == b'\n')))
        },
    )
}

fn space_split_safe(
    norm_steps: &[NormStep],
    lstrip_ascii: &[bool; 128],
    has_non_ascii_lstrip: bool,
) -> bool {
    norm_steps.iter().all(|s| match s {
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
            map.printable_ascii_space_split_safe(lstrip_ascii, has_non_ascii_lstrip)
        }
    })
}

struct Alphabet {
    ascii_ids: [u32; 128],
    char_ids: FxHashMap<char, u32>,
    byte_fallback_ids: Option<[u32; 256]>,
    all_utf8_byte_fallback: bool,
    unk_id: Option<u32>,
}

fn unknown_token<'m>(model: &'m RawModel<'_>) -> Option<&'m str> {
    model.unk_token.as_deref().filter(|s| !s.is_empty())
}

impl Alphabet {
    fn build(vocab: &FastVocab<'_>, model: &RawModel<'_>) -> Result<Option<Self>, Error> {
        load::validate_ids(vocab)?;
        let mut ascii_ids = [NONE; 128];
        let mut char_ids = FxHashMap::with_capacity_and_hasher(vocab.len() / 8, Default::default());
        for (piece, id) in vocab.iter() {
            let mut chars = piece.chars();
            if let Some(ch) = chars.next()
                && chars.next().is_none()
            {
                if ch.is_ascii() {
                    ascii_ids[ch as usize] = id;
                } else {
                    char_ids.insert(ch, id);
                }
            }
        }
        let unk = unknown_token(model);
        let unk_id = unk.and_then(|u| vocab.get(u));
        if unk.is_some() && unk_id.is_none() {
            return Ok(None);
        }
        let mut all_utf8_byte_fallback = model.byte_fallback.unwrap_or(false);
        let byte_fallback_ids = if all_utf8_byte_fallback {
            let mut ids = [NONE; 256];
            let mut any = false;
            for (b, slot) in ids.iter_mut().enumerate() {
                if let Some(id) = vocab.get(&format!("<0x{b:02X}>")) {
                    *slot = id;
                    any = true;
                } else if load::possible_utf8_byte(b) {
                    all_utf8_byte_fallback = false;
                }
            }
            if !all_utf8_byte_fallback && unk_id.is_none() {
                return Ok(None);
            }
            any.then_some(ids)
        } else {
            None
        };
        Ok(Some(Self {
            ascii_ids,
            char_ids,
            byte_fallback_ids,
            all_utf8_byte_fallback,
            unk_id,
        }))
    }
}

impl MergeStats {
    fn combine(parts: &[Resolved<Self>], ranked: &[(&[MergeEntry], u32)]) -> Self {
        let mut all = Self::default();
        for (part, &(_, base)) in parts.iter().zip(ranked) {
            let chunk = &part.stats;
            for (dst, &src) in all.ascii_cross.iter_mut().zip(&chunk.ascii_cross) {
                *dst |= src;
            }
            for (dst, &src) in all.sp_cross_prev.iter_mut().zip(&chunk.sp_cross_prev) {
                *dst |= src;
            }
            all.nl_isolated &= chunk.nl_isolated;
            all.has_sp2_mixed |= chunk.has_sp2_mixed;
            if let Some(r) = chunk.max_pure_sp_rank {
                all.max_pure_sp_rank = all.max_pure_sp_rank.max(Some(base + r));
            }
            if chunk.min_mixed_sp_rank != u32::MAX {
                all.min_mixed_sp_rank = all.min_mixed_sp_rank.min(base + chunk.min_mixed_sp_rank);
            }
        }
        all
    }

    fn dominant_space_runs(&self) -> bool {
        !self.has_sp2_mixed
            && self
                .max_pure_sp_rank
                .is_some_and(|r| r < self.min_mixed_sp_rank)
    }
}

/// Sparse or duplicate vocab IDs disable the merge tree. A bounded
/// membership check still lets verification skip unmerged dense entries.
fn merge_outputs(vocab_len: usize, ranked: &[(&[MergeEntry], u32)]) -> Vec<bool> {
    let mut flags = vec![false; vocab_len.saturating_mul(2).max(4096)];
    for &(entries, _) in ranked {
        for &(_, _, _, id) in entries {
            if let Some(slot) = flags.get_mut(id as usize) {
                *slot = true;
            }
        }
    }
    flags
}

struct MergeStats {
    scratch: String,
    ascii_cross: [u64; 256],
    sp_cross_prev: [bool; 256],
    nl_isolated: bool,
    has_sp2_mixed: bool,
    max_pure_sp_rank: Option<u32>,
    min_mixed_sp_rank: u32,
}

impl Default for MergeStats {
    fn default() -> Self {
        Self {
            scratch: String::new(),
            ascii_cross: [0; 256],
            sp_cross_prev: [false; 256],
            nl_isolated: true,
            has_sp2_mixed: false,
            max_pure_sp_rank: None,
            min_mixed_sp_rank: u32::MAX,
        }
    }
}

/// Resolve ranks and collect potential merge boundaries in the same pass
/// for both the sliced JSON reader and fully deserialized fallback.
fn resolve_merges(
    vocab: &FastVocab<'_>,
    merges_input: MergeInput<'_>,
    byte_fallback_ids: Option<&[u32; 256]>,
    unk_token_str: Option<&str>,
) -> Option<Vec<Resolved<MergeStats>>> {
    let has_nl_fallback = byte_fallback_ids
        .as_ref()
        .is_some_and(|bf| bf[b'\n' as usize] != NONE);
    let is_pure_sp = |s: &str| -> bool {
        let b = s.as_bytes();
        !b.is_empty()
            && b.len().is_multiple_of(3)
            && b.as_chunks::<3>().0.iter().all(|c| c == SP_BYTES)
    };
    let resolve_one = |chunk: &mut MergeStats, rank: u32, left: &str, right: &str| {
        let l_pure = is_pure_sp(left);
        let r_pure = is_pure_sp(right);
        if l_pure && r_pure {
            chunk.max_pure_sp_rank = Some(chunk.max_pure_sp_rank.map_or(rank, |m| m.max(rank)));
        } else if l_pure || r_pure {
            chunk.min_mixed_sp_rank = (chunk.min_mixed_sp_rank).min(rank);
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
                        chunk.ascii_cross[((prev_mapped as usize) << 1) | ((cur as usize) >> 6)] |=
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
                        chunk.ascii_cross
                            [((prev_mapped as usize) << 1) | ((b' ' as usize) >> 6)] |=
                            1u64 << (b' ' & 63);
                        if prev_mapped == b' ' && !(l_pure && r_pure) {
                            chunk.has_sp2_mixed = true;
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
        if need_sp_prefix_check || (chunk.nl_isolated && has_nl_fallback && has_lt) {
            let concat = &mut chunk.scratch;
            concat.clear();
            concat.push_str(left);
            concat.push_str(right);
            let cbytes = concat.as_bytes();
            if need_sp_prefix_check {
                for (pos, _) in concat.match_indices('▁') {
                    if pos == 0 || cbytes[..pos].ends_with(SP_BYTES) {
                        continue;
                    }
                    chunk.sp_cross_prev[cbytes[pos - 1] as usize] = true;
                    if let Some(bf) = byte_fallback_ids
                        && pos >= 6
                        && let Some(fb) = decode_byte_fallback(&cbytes[pos - 6..pos])
                        && bf[fb as usize] != NONE
                    {
                        chunk.sp_cross_prev[fb as usize] = true;
                    }
                    if unk_token_str.is_some_and(|unk| cbytes[..pos].ends_with(unk.as_bytes())) {
                        chunk.sp_cross_prev.fill(true);
                    }
                }
            }
            if chunk.nl_isolated
                && has_nl_fallback
                && has_lt
                && concat.contains("<0x0A>")
                && !concat.replace("<0x0A>", "").is_empty()
            {
                chunk.nl_isolated = false;
            }
        }
        if chunk.nl_isolated && has_nl && has_non_nl {
            chunk.nl_isolated = false;
        }
    };

    merges_input.resolve(vocab, resolve_one)
}
