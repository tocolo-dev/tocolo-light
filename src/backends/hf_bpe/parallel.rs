//! Parallel ByteLevel counting. Each input stage has different constraints
//! on where a cut may be made. A worker finishes that stage serially.
use super::{ByteLevelBpe, Normalization};
use crate::backends::{PARALLEL_MIN_CHUNK_BYTES, bpe, find_parallel_splits, split_permit};
use rayon::prelude::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Input {
    /// Match raw and normalized added tokens as well as ordinary text.
    Raw,
    /// Ignore added tokens but still apply the normalizer.
    Ordinary,
    /// Added tokens have been handled and normalization has already run.
    Normalized,
}

impl ByteLevelBpe {
    pub(super) fn try_parallel(&self, text: &str, input: Input) -> Option<u64> {
        if !self.stage_safety.can_split()
            || (input != Input::Normalized && self.normalization == Normalization::LineEndsThenNfc)
        {
            return None;
        }
        let _permit = split_permit(text.len())?;
        let splits = if input == Input::Raw {
            self.raw_splits(text, PARALLEL_MIN_CHUNK_BYTES)
        } else {
            let nfkc = input == Input::Ordinary && self.normalization == Normalization::Nfkc;
            let inline = !nfkc && self.stage_safety.can_split_inline();
            self.stage_splits(text, PARALLEL_MIN_CHUNK_BYTES, inline, nfkc)
        };
        if splits.len() < 3 {
            return None;
        }
        Some(match input {
            Input::Raw => sum_parts(text, &splits, |part| self.count_serial(part, false)),
            Input::Ordinary => sum_parts(text, &splits, |part| {
                self.count_pretokenized_serial(&self.normalization.apply(part))
            }),
            Input::Normalized => {
                sum_parts(text, &splits, |part| self.count_pretokenized_serial(part))
            }
        })
    }

    /// Also used by span extraction after its stricter eligibility check.
    pub(crate) fn raw_splits(&self, text: &str, min: usize) -> Vec<usize> {
        if self.can_nl_lstrip_barrier_split() {
            let splits = newline_splits(text, min, Self::literal_line_boundary);
            if splits.len() >= 3 {
                return splits;
            }
        }
        // Flagged or mixed-newline added tokens can prevent an otherwise
        // safe split. First check the blockers on the complete document.
        if self.added_safety.nl_safe
            || self.added_safety.nfkc_nl_safe
            || self.permits_runtime_split(text)
        {
            let nfkc = self.normalization == Normalization::Nfkc;
            if nfkc && self.stage_safety.isolates_newline {
                return newline_splits(text, min, |bytes, cut| {
                    self.nfkc_line_boundary(bytes, cut, false)
                });
            }
            let inline = !self.stage_safety.has_literal
                && if self.stage_safety.gpt2 {
                    self.added_safety.single_space_safe && (!nfkc || self.added_safety.nfkc_nl_safe)
                } else {
                    !nfkc && self.can_inline_split_in(text)
                };
            return self.stage_splits(text, min, inline, nfkc);
        }
        // A short, flag-free NFKC blocker may occur elsewhere in the
        // document. In this case inspect a bounded window around each cut.
        if !self.is_nfkc_nl_local_safe() {
            return Vec::new();
        }
        let margin = self.blocking_max_len() + 2;
        newline_splits(text, min, |bytes, cut| {
            if !self.nfkc_line_boundary(bytes, cut, false)
                || (!self.stage_safety.isolates_newline && bpe::is_ascii_ws(bytes[cut - 2]))
            {
                return false;
            }
            let lo = text.floor_char_boundary(cut.saturating_sub(margin));
            let hi = text.ceil_char_boundary((cut + margin).min(text.len()));
            self.can_nfkc_nl_split_local(&text[lo..hi])
        })
    }

    fn stage_splits(&self, text: &str, min: usize, inline: bool, nfkc: bool) -> Vec<usize> {
        if self.stage_safety.gpt2 || nfkc {
            bpe::find_constrained_bpe_splits(text, min, inline, self.stage_safety.gpt2, nfkc)
        } else {
            bpe::find_safe_bpe_splits(text, min, inline)
        }
    }
}

fn sum_parts(text: &str, splits: &[usize], count: impl Fn(&str) -> u64 + Sync) -> u64 {
    (0..splits.len() - 1)
        .into_par_iter()
        .map(|i| count(&text[splits[i]..splits[i + 1]]))
        .sum()
}

fn newline_splits(text: &str, min: usize, allowed: impl Fn(&[u8], usize) -> bool) -> Vec<usize> {
    find_parallel_splits(text, min, |bytes, start, limit| {
        memchr::memchr_iter(b'\n', &bytes[start - 1..limit - 1])
            .map(|i| start + i)
            .find(|&cut| allowed(bytes, cut))
    })
}
