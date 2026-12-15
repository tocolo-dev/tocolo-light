//! Compile and run ByteLevel pre-tokenization. Each stage sees one slice
//! of the previous stage. The outer visitor alone translates offsets back
//! to the document. The generic visitor also supports early exit.
use super::{Error, RawPreTokenizer};
use crate::backends::bpe::{
    AsciiFastPath, CoreBPE, DigitMode, GPT2_BYTELEVEL_PAT_STR, GapPattern,
    MAX_REGEX_BACKTRACK_ERRORS, compile_bounded_fancy_regex, deepseek_digits_ascii_next,
    exaone45_ascii_next_safe, gpt2_bytelevel_ascii_next_safe, is_uni_number,
    leading_contraction_ascii_next_safe, motif3_ascii_next_safe, scan_right_group3_cached,
    scan_utf8_fast_path, split_case_ascii_next_safe,
};
use crate::backends::simd_scan::{SimdEmit, SimdLevel, scan_deepseek_ascii_block64};
use fancy_regex::Regex;
use std::sync::OnceLock;

const ERNIE_DIGITS_510_PAT: &str = r"\p{Nd}{1,510}(?=(?>\p{Nd}{510})*(?:\P{Nd}|$))|\G\p{Nd}{510}";
const ERNIE_DIGITS_PREFIX_PAT: &str = r"\A\p{Nd}{1,2}(?=\p{Nd}{3}+\z)";
const ERNIE_DIGITS_3_PAT: &str = r"\A\p{Nd}{3}|\G\p{Nd}{3}";
pub(super) const COHERE_DIGITS_PAT: &str = r"\d{1,3}(?=(?:\d{3})*\b)";
const DIGITS_SINGLE_PAT: &str = r"\p{N}";
pub(super) const DIGITS_UP_TO_3_PAT: &str = r"\p{N}{1,3}";
pub(super) const CJK_KANA_RUN_PAT: &str = "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+";

pub(super) enum PreTokStage {
    // HF "String" patterns are literal even when they look like a regex.
    Literal {
        marker: String,
        removed: bool,
    },
    Split {
        pattern: String,
        regex: OnceLock<Regex>,
        fast_ascii: AsciiFastPath,
        isolated_gaps: bool,
    },
    Digits {
        individual_digits: bool,
    },
    /// Right-aligned decimal-digit (`\p{Nd}`) chunking (replaces Oniguruma `\G` regexes).
    RightGroupDecimal {
        group: usize,
        require_word_boundary: bool,
    },
    /// Matches `\A\p{Nd}{1,2}(?=\p{Nd}{3}+\z)` (splits leading 1–2 digits off a 4+ digit run).
    LeadingDecimalMod3,
    /// Matches `\A\p{Nd}{3}|\G\p{Nd}{3}` (splits consecutive leading 3-digit `\p{Nd}` groups).
    LeadingDecimal3,
    /// Pure-Rust `\p{N}{1,3}` isolated split (DeepSeek / Tencent Hy4 stage 0).
    DigitsUpTo3,
    /// Pure-Rust `[一-龥\u3040-ゟ゠-ヿ]+` isolated split (DeepSeek / Hy4 / ERNIE).
    NonAsciiRun,
}

/// Recognize complete stage sequences once. Keep the original stages for
/// Unicode fallback, prefix hints and comparisons of exact boundaries.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Fused {
    CommandA,
    Cohere,
    Ernie,
    DeepSeek(DigitMode),
}

impl Fused {
    pub(super) fn select(stages: &[PreTokStage]) -> Option<Self> {
        use AsciiFastPath::{Gapped, Gpt2ByteLevel, SplitCase};
        use PreTokStage::*;
        let [
            prefix @ ..,
            Split {
                fast_ascii,
                isolated_gaps: true,
                ..
            },
        ] = stages
        else {
            return None;
        };
        match (prefix, *fast_ascii) {
            (
                [
                    Digits {
                        individual_digits: true,
                    },
                ],
                Gpt2ByteLevel,
            ) => Some(Self::CommandA),
            (
                [
                    RightGroupDecimal {
                        group: 3,
                        require_word_boundary: true,
                    },
                ],
                SplitCase {
                    contractions: true,
                    digits: DigitMode::UpTo3,
                    slash_after_punct: true,
                    split_han: false,
                },
            ) => Some(Self::Cohere),
            ([digits @ .., NonAsciiRun], Gapped(GapPattern::DeepSeek)) => {
                let mode = match digits {
                    [DigitsUpTo3] => DigitMode::UpTo3,
                    [
                        Digits {
                            individual_digits: true,
                        },
                    ] => DigitMode::Single,
                    // ERNIE aligns the leading group to the right. The
                    // preceding decimal block size must be a multiple of 3.
                    [
                        Digits {
                            individual_digits: false,
                        },
                        RightGroupDecimal {
                            group,
                            require_word_boundary: false,
                        },
                        LeadingDecimalMod3,
                        LeadingDecimal3,
                    ] if *group >= 3 && group.is_multiple_of(3) => return Some(Self::Ernie),
                    _ => return None,
                };
                Some(Self::DeepSeek(mode))
            }
            _ => None,
        }
    }
}

/// Counts and token spans consume the same piece boundaries. Each digit
/// in a DigitRun is one token, even when several fit in one scanner event.
pub(super) fn visit_deepseek(
    stages: &[PreTokStage],
    text: &str,
    mode: DigitMode,
    mut emit: impl FnMut(SimdEmit),
) {
    use SimdEmit::Piece;
    let level = SimdLevel::detect_if(text.len() >= 64);
    let mut next_base = 0;
    super::visit_ascii_vs_unicode_spans(text, |seg, ascii| {
        let base = next_base;
        next_base += seg.len();
        if !ascii {
            visit_stages(stages, seg, base, &mut |s, e| {
                emit(Piece(s, e));
                true
            });
            return;
        }
        let bytes = seg.as_bytes();
        scan_deepseek(bytes, level, base, mode == DigitMode::Single, &mut emit);
    });
}

fn scan_deepseek(
    bytes: &[u8],
    level: SimdLevel,
    base: usize,
    single: bool,
    visit: &mut impl FnMut(SimdEmit),
) {
    use SimdEmit::{DigitRun, Piece};
    let mut emit = |ev| {
        visit(match ev {
            Piece(s, e) => Piece(base + s, base + e),
            DigitRun(s, e) => DigitRun(base + s, base + e),
        })
    };
    let mut pos = 0;
    let mut gap = 0;
    while pos < bytes.len() {
        if level.is_active()
            && gap == pos
            && pos + 64 <= bytes.len()
            && let Some(n) = scan_deepseek_ascii_block64(level, bytes, pos, single, &mut emit)
            && n > 0
        {
            pos += n;
        } else if let Some(end) = deepseek_digits_ascii_next(bytes, pos, single) {
            if gap < pos {
                emit(Piece(gap, pos));
            }
            if single && end == pos + 1 && bytes[pos].is_ascii_digit() {
                let start = pos;
                pos = end;
                while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                    pos += 1;
                }
                emit(DigitRun(start, pos));
            } else {
                emit(Piece(pos, end));
                pos = end;
            }
        } else {
            pos += 1;
            continue;
        }
        gap = pos;
    }
    if gap < bytes.len() {
        emit(Piece(gap, bytes.len()));
    }
}

pub(super) fn parse_bytelevel_pretokenizer(
    pt: &RawPreTokenizer,
) -> Result<Option<Vec<PreTokStage>>, Error> {
    let sequence = if pt.kind == "Sequence" {
        if pt.pretokenizers.len() > 16 {
            return Err(Error::Artifact(
                "pre-tokenizer sequence exceeds safety limit".into(),
            ));
        }
        pt.pretokenizers.as_slice()
    } else if pt.kind == "ByteLevel" {
        std::slice::from_ref(pt)
    } else {
        return Ok(None);
    };
    let mut stages = Vec::new();
    let mut splits = 0;
    for (idx, step) in sequence.iter().enumerate() {
        match step.kind.as_str() {
            "Split" => {
                splits += 1;
                if splits > 8 {
                    return Err(Error::Artifact(
                        "Split pre-tokenizer count exceeds safety limit".into(),
                    ));
                }
                let Some(split) = parse_split(step)? else {
                    return Ok(None);
                };
                stages.push(split);
            }
            "Digits" => stages.push(PreTokStage::Digits {
                individual_digits: step.individual_digits.unwrap_or(false),
            }),
            "ByteLevel" if idx + 1 == sequence.len() && !step.add_prefix_space.unwrap_or(false) => {
                if step.use_regex.unwrap_or(true) {
                    stages.push(PreTokStage::Split {
                        pattern: GPT2_BYTELEVEL_PAT_STR.to_owned(),
                        regex: OnceLock::new(),
                        fast_ascii: AsciiFastPath::Gpt2ByteLevel,
                        isolated_gaps: true,
                    });
                }
                return Ok(Some(stages));
            }
            _ => return Ok(None),
        }
    }
    Ok(None)
}

fn parse_split(step: &RawPreTokenizer) -> Result<Option<PreTokStage>, Error> {
    let Some(pattern) = &step.pattern else {
        return Ok(None);
    };
    let invert = step.invert.unwrap_or(false);
    let behavior = step.behavior.as_deref();
    if let Some(marker) = &pattern.string {
        if marker.is_empty() || marker.len() > 8192 {
            return Err(Error::Artifact("Split literal exceeds safety limit".into()));
        }
        if pattern.regex.is_some() || invert || !matches!(behavior, Some("Removed" | "Isolated")) {
            return Ok(None);
        }
        return Ok(Some(PreTokStage::Literal {
            marker: marker.clone(),
            removed: behavior == Some("Removed"),
        }));
    }
    let isolated_gaps = match (behavior, invert) {
        (Some("Isolated"), false) => true,
        (Some("Removed"), true) => false,
        _ => return Ok(None),
    };
    let Some(pat) = pattern.regex.as_deref() else {
        return Ok(None);
    };
    if pat.is_empty() {
        return Err(Error::Artifact(
            "empty regex pattern in Split pre-tokenizer".into(),
        ));
    }
    if isolated_gaps && let Some(stage) = isolated_stage(pat) {
        return Ok(Some(stage));
    }
    let fast_ascii = CoreBPE::detect_fast_path(pat);
    let regex = OnceLock::new();
    if fast_ascii == AsciiFastPath::None {
        let _ = regex.set(compile_bounded_fancy_regex(pat)?);
    }
    Ok(Some(PreTokStage::Split {
        pattern: pat.to_owned(),
        regex,
        fast_ascii,
        isolated_gaps,
    }))
}

fn isolated_stage(pattern: &str) -> Option<PreTokStage> {
    use PreTokStage::*;
    Some(match pattern {
        ERNIE_DIGITS_510_PAT => RightGroupDecimal {
            group: 510,
            require_word_boundary: false,
        },
        COHERE_DIGITS_PAT => RightGroupDecimal {
            group: 3,
            require_word_boundary: true,
        },
        ERNIE_DIGITS_PREFIX_PAT => LeadingDecimalMod3,
        ERNIE_DIGITS_3_PAT => LeadingDecimal3,
        DIGITS_SINGLE_PAT => Digits {
            individual_digits: true,
        },
        DIGITS_UP_TO_3_PAT => DigitsUpTo3,
        CJK_KANA_RUN_PAT => NonAsciiRun,
        _ => return None,
    })
}

pub(super) fn compiled_regex<'a>(pattern: &str, regex: &'a OnceLock<Regex>) -> &'a Regex {
    regex.get_or_init(|| compile_bounded_fancy_regex(pattern).expect("validated split pattern"))
}

/// Zero-allocation recursive stage runner for chained `Split` / `Digits` pre-tokenizers.
pub(super) fn visit_stages(
    stages: &[PreTokStage],
    text: &str,
    base: usize,
    f: &mut impl FnMut(usize, usize) -> bool,
) -> bool {
    if text.is_empty() {
        return true;
    }
    let Some((first, rest)) = stages.split_first() else {
        return f(base, base + text.len());
    };
    let mut emit = |s: usize, e: usize| -> bool {
        if s >= e {
            return true;
        }
        if rest.is_empty() {
            f(base + s, base + e)
        } else {
            visit_stages(rest, &text[s..e], base + s, f)
        }
    };
    match first {
        PreTokStage::Literal { marker, removed } => {
            // Digits can feed thousands of short pieces to a literal stage.
            // Skip substring search when the nonempty marker cannot start.
            if text.len() < marker.len() || !text.as_bytes().contains(&marker.as_bytes()[0]) {
                return emit(0, text.len());
            }
            let mut cursor = 0;
            for (start, _) in text.match_indices(marker.as_str()) {
                let end = start + marker.len();
                if !emit(cursor, start) || (!removed && !emit(start, end)) {
                    return false;
                }
                cursor = end;
            }
            emit(cursor, text.len())
        }
        PreTokStage::DigitsUpTo3 => visit_numbers(text, 3, is_uni_number, emit),
        PreTokStage::Digits { individual_digits } => visit_numbers(
            text,
            if *individual_digits { 1 } else { usize::MAX },
            char::is_numeric,
            emit,
        ),
        PreTokStage::NonAsciiRun => {
            let bytes = text.as_bytes();
            // The CJK split leaves ASCII digit groups intact. Both terminal
            // gapped patterns see the whole group as a single unmatched run.
            if let [
                PreTokStage::Split {
                    fast_ascii: AsciiFastPath::Gapped(_),
                    isolated_gaps,
                    ..
                },
            ] = rest
                && bytes.iter().all(u8::is_ascii_digit)
            {
                return !*isolated_gaps || f(base, base + bytes.len());
            }
            visit_cjk(text, emit)
        }
        PreTokStage::RightGroupDecimal {
            group,
            require_word_boundary,
        } => visit_right_groups(text, *group, *require_word_boundary, emit),
        PreTokStage::LeadingDecimalMod3 => {
            let mut count = 0usize;
            let mut split1 = 0usize;
            let mut split2 = 0usize;
            let mut all_nd = true;
            for (i, c) in text.char_indices() {
                if !is_decimal_digit(c) {
                    all_nd = false;
                    break;
                }
                if count == 1 {
                    split1 = i;
                } else if count == 2 {
                    split2 = i;
                }
                count += 1;
            }
            if all_nd && count >= 4 && !count.is_multiple_of(3) {
                let split = if count % 3 == 1 { split1 } else { split2 };
                if !emit(0, split) {
                    return false;
                }
                emit(split, text.len())
            } else {
                emit(0, text.len())
            }
        }
        PreTokStage::LeadingDecimal3 => {
            let mut pos = 0usize;
            loop {
                let mut cur = pos;
                let mut taken = 0usize;
                while taken < 3 && cur < text.len() {
                    let c = text[cur..].chars().next().unwrap();
                    if !is_decimal_digit(c) {
                        break;
                    }
                    cur += c.len_utf8();
                    taken += 1;
                }
                if taken == 3 {
                    if !emit(pos, cur) {
                        return false;
                    }
                    pos = cur;
                } else {
                    break;
                }
            }
            if pos < text.len() {
                emit(pos, text.len())
            } else {
                true
            }
        }
        PreTokStage::Split {
            pattern,
            regex,
            fast_ascii,
            isolated_gaps,
        } => visit_split(text, pattern, regex, *fast_ascii, *isolated_gaps, emit),
    }
}

fn visit_cjk(text: &str, mut emit: impl FnMut(usize, usize) -> bool) -> bool {
    // Every scalar in `[\u{4E00}-\u{9FA5}\u{3040}-\u{309F}\u{30A0}-\u{30FF}]` encodes
    // as a 3-byte UTF-8 sequence with lead byte in `0xE3..=0xE9`. Because continuation
    // bytes are `0x80..=0xBF`, scanning raw bytes outside `0xE3..=0xE9` is exact.
    #[inline(always)]
    fn is_cjk_kana_3byte(bytes: &[u8], i: usize) -> bool {
        if i + 3 > bytes.len() {
            return false;
        }
        let b0 = bytes[i];
        if !(0xE3..=0xE9).contains(&b0) {
            return false;
        }
        let cp = (u32::from(b0 & 0x0F) << 12)
            | (u32::from(bytes[i + 1] & 0x3F) << 6)
            | u32::from(bytes[i + 2] & 0x3F);
        matches!(cp, 0x4E00..=0x9FA5 | 0x3040..=0x309F | 0x30A0..=0x30FF)
    }
    let bytes = text.as_bytes();
    if bytes.is_ascii() {
        return emit(0, bytes.len());
    }
    let mut pos = 0usize;
    let mut gap_start = 0usize;
    while pos < bytes.len() {
        if is_cjk_kana_3byte(bytes, pos) {
            if pos > gap_start && !emit(gap_start, pos) {
                return false;
            }
            let mut end = pos + 3;
            while is_cjk_kana_3byte(bytes, end) {
                end += 3;
            }
            if !emit(pos, end) {
                return false;
            }
            pos = end;
            gap_start = end;
        } else {
            pos += 1;
        }
    }
    !(gap_start < bytes.len() && !emit(gap_start, bytes.len()))
}

/// Emit each unmatched run unchanged. Split numeric runs into one,
/// three or arbitrarily many scalars, preserving the stage's Unicode
/// predicate. All emitted offsets are relative to this input fragment.
fn visit_numbers(
    text: &str,
    limit: usize,
    is_number: impl Fn(char) -> bool,
    mut emit: impl FnMut(usize, usize) -> bool,
) -> bool {
    let mut start = 0;
    let mut digits = 0;
    for (pos, ch) in text.char_indices() {
        let number = if ch.is_ascii() {
            ch.is_ascii_digit()
        } else {
            is_number(ch)
        };
        if digits == limit || number != (digits != 0) {
            if start < pos && !emit(start, pos) {
                return false;
            }
            start = pos;
            digits = 0;
        }
        digits += usize::from(number);
    }
    start == text.len() || emit(start, text.len())
}

fn visit_right_groups(
    text: &str,
    group: usize,
    require_word_boundary: bool,
    mut emit: impl FnMut(usize, usize) -> bool,
) -> bool {
    // Count each decimal run once, then emit right-aligned chunks. Looking
    // ahead with a regex at every candidate exhausts the backtrack limit
    // even on long *non-digit* gaps and invents extra split points.
    let mut chars = text.char_indices();
    let mut gap_start = 0;
    'runs: while let Some((start, _)) = chars.find(|&(_, c)| is_decimal_digit(c)) {
        // Consume the first non-digit for the boundary check. Its
        // bytes stay in the gap emitted before the next valid run.
        let mut count = 1;
        let end = loop {
            match chars.next() {
                Some((_, c)) if is_decimal_digit(c) => count += 1,
                Some((_, c)) if require_word_boundary && is_onig_word_char(c) => {
                    continue 'runs;
                }
                Some((pos, _)) => break pos,
                None => break text.len(),
            }
        };
        if !emit(gap_start, start) {
            return false;
        }
        // Only ASCII decimal runs have one byte per scalar.
        // For them the group boundaries are already byte offsets.
        let ascii = end - start == count;
        let mut digits = text[start..end].chars();
        let mut chunk_start = start;
        let mut remaining = (count - 1) % group + 1;
        while chunk_start < end {
            let next = if ascii {
                chunk_start + remaining
            } else {
                digits.nth(remaining - 1);
                end - digits.as_str().len()
            };
            if !emit(chunk_start, next) {
                return false;
            }
            chunk_start = next;
            remaining = group;
        }
        gap_start = end;
    }
    emit(gap_start, text.len())
}

#[inline]
fn is_decimal_digit(c: char) -> bool {
    c.is_ascii_digit()
        || (!c.is_ascii()
            && unicode_general_category::get_general_category(c)
                == unicode_general_category::GeneralCategory::DecimalNumber)
}

/// Oniguruma's Unicode word boundary for a Split regex differs from the
/// added-token matcher. Latin-1 uses its own table (e.g. ² is a word
/// character), and the Unicode table excludes join controls.
fn is_onig_word_char(c: char) -> bool {
    use unicode_general_category::{GeneralCategory as C, get_general_category};
    if c <= '\u{ff}' {
        return c.is_alphanumeric() || c == '_';
    }
    match get_general_category(c) {
        C::UppercaseLetter
        | C::LowercaseLetter
        | C::TitlecaseLetter
        | C::ModifierLetter
        | C::OtherLetter
        | C::LetterNumber
        | C::NonspacingMark
        | C::SpacingMark
        | C::EnclosingMark
        | C::DecimalNumber
        | C::ConnectorPunctuation => true,
        C::OtherSymbol => c.is_alphabetic(),
        _ => false,
    }
}

/// Visit one consuming match (and its gap), or the remainder of the input.
/// Empty matches mark boundaries. Only the search cursor advances past
/// them. The next gap still begins at the boundary, even for a UTF-8 scalar.
pub(super) fn regex_step(
    regex: &Regex,
    text: &str,
    pos: &mut usize,
    isolated: bool,
    errors: &mut usize,
    emit: &mut impl FnMut(usize, usize) -> bool,
) -> bool {
    let mut search = *pos;
    loop {
        let start = *pos;
        match regex.find_from_pos(text, search) {
            Ok(Some(m)) => {
                if isolated && start < m.start() && !emit(start, m.start()) {
                    return false;
                }
                *pos = m.end();
                if m.start() != m.end() {
                    return emit(m.start(), m.end());
                }
                if *pos == text.len() {
                    return true;
                }
                search = text.ceil_char_boundary(*pos + 1);
            }
            Ok(None) => {
                *pos = text.len();
                return !isolated || emit(start, *pos);
            }
            Err(_) => {
                // Preserve input on a backtrack failure. The caller bounds
                // the number of retries across the entire stage.
                *errors += 1;
                *pos = text.ceil_char_boundary(start + 1);
                return emit(start, *pos);
            }
        }
    }
}

/// Standalone word rules use the same Oniguruma classes as decimal
/// grouping. A word run and its complement have the same split points.
/// Inverted removal retains only nonempty matches of the requested class.
fn visit_word_parts(
    text: &str,
    pattern: &str,
    isolated: bool,
    mut emit: impl FnMut(usize, usize) -> bool,
) -> bool {
    let mut part = |start, end, word| {
        let keep = isolated || pattern == if word { r"\w+" } else { r"\W+" };
        !keep || emit(start, end)
    };
    let split_on_change = pattern != r"\B";
    let mut start = 0;
    let mut previous = false;
    for (i, ch) in text.char_indices() {
        let word = is_onig_word_char(ch);
        if i != 0 && (word != previous) == split_on_change {
            if !part(start, i, previous) {
                return false;
            }
            start = i;
        }
        previous = word;
    }
    text.is_empty() || part(start, text.len(), previous)
}

/// Generic Split without a built-in scanner. Counts and ranges must visit
/// the same pieces, including after the bounded regex budget is exhausted.
pub(super) fn visit_regex(
    regex: &Regex,
    text: &str,
    isolated: bool,
    mut emit: impl FnMut(usize, usize) -> bool,
) -> bool {
    if let pattern @ (r"\b" | r"\B" | r"\w+" | r"\W+") = regex.as_str() {
        return visit_word_parts(text, pattern, isolated, emit);
    }
    let mut pos = 0;
    let mut errors = 0;
    while pos < text.len() {
        if errors >= MAX_REGEX_BACKTRACK_ERRORS {
            let end = text.floor_char_boundary((pos + 256).min(text.len()));
            if !emit(pos, end) {
                return false;
            }
            pos = end;
        } else if !regex_step(regex, text, &mut pos, isolated, &mut errors, &mut emit) {
            return false;
        }
    }
    true
}

fn visit_split(
    text: &str,
    pattern: &str,
    regex: &OnceLock<Regex>,
    fast_ascii: AsciiFastPath,
    isolated_gaps: bool,
    mut emit: impl FnMut(usize, usize) -> bool,
) -> bool {
    match fast_ascii {
        AsciiFastPath::Gapped(gaps) => return gaps.visit(text, isolated_gaps, emit),
        AsciiFastPath::None => {
            return visit_regex(compiled_regex(pattern, regex), text, isolated_gaps, emit);
        }
        _ => {}
    }
    let bytes = text.as_bytes();
    let mut pos = 0usize;
    let right_group3 = matches!(
        fast_ascii,
        AsciiFastPath::SplitCase {
            digits: DigitMode::RightGroup3,
            ..
        }
    );
    let mut digit_run_end = 0usize;
    let mut backtrack_errors = 0usize;
    let level = crate::backends::simd_scan::SimdLevel::detect();
    let mut simd_resume = 0usize;
    while pos < bytes.len() {
        if level.is_active()
            && pos >= simd_resume
            && pos >= digit_run_end
            && bytes[pos] < 0x80
            && pos + 64 <= bytes.len()
        {
            use crate::backends::simd_scan::{
                BlockOutcome, SimdEmit, scan_gpt2_block64, scan_leading_contraction_block64,
                scan_split_case_block64, skip_non_ascii_run,
            };
            let outcome =
                match fast_ascii {
                    AsciiFastPath::SplitCase {
                        contractions,
                        digits,
                        slash_after_punct,
                        ..
                    } => scan_split_case_block64(
                        level,
                        bytes,
                        pos,
                        contractions,
                        digits,
                        slash_after_punct,
                        &mut emit,
                    ),
                    AsciiFastPath::LeadingContraction { digits, .. } => {
                        scan_leading_contraction_block64(level, bytes, pos, digits, false, |ev| {
                            match ev {
                                SimdEmit::Piece(s, e) => emit(s, e),
                                SimdEmit::DigitRun(s, e) => (s..e).all(|i| emit(i, i + 1)),
                            }
                        })
                    }
                    AsciiFastPath::Gpt2ByteLevel => {
                        scan_gpt2_block64(level, bytes, pos, false, |ev| match ev {
                            SimdEmit::Piece(s, e) => emit(s, e),
                            SimdEmit::DigitRun(s, e) => (s..e).all(|i| emit(i, i + 1)),
                        })
                    }
                    _ => BlockOutcome::TooShort,
                };
            match outcome {
                BlockOutcome::Consumed(n) => {
                    pos += n;
                    continue;
                }
                BlockOutcome::PartialNonAscii {
                    consumed,
                    non_ascii_off,
                } => {
                    simd_resume = skip_non_ascii_run(bytes, pos + non_ascii_off);
                    pos += consumed;
                    continue;
                }
                BlockOutcome::Stopped => return false,
                BlockOutcome::NonAscii(off) => {
                    simd_resume = skip_non_ascii_run(bytes, pos + off);
                }
                BlockOutcome::LongPiece | BlockOutcome::TooShort => {}
            }
        }
        let scanned = if right_group3 {
            scan_right_group3_cached(text, pos, &mut digit_run_end)
        } else {
            None
        }
        .or_else(|| match fast_ascii {
            AsciiFastPath::SplitCase {
                contractions,
                digits,
                slash_after_punct,
                ..
            } => split_case_ascii_next_safe(bytes, pos, contractions, digits, slash_after_punct),
            AsciiFastPath::LeadingContraction {
                digits,
                eof_ws_first,
                ..
            } => leading_contraction_ascii_next_safe(bytes, pos, digits, eof_ws_first),
            AsciiFastPath::Gpt2ByteLevel => gpt2_bytelevel_ascii_next_safe(bytes, pos),
            AsciiFastPath::Exaone45 => exaone45_ascii_next_safe(bytes, pos),
            AsciiFastPath::Motif3 => motif3_ascii_next_safe(bytes, pos),
            AsciiFastPath::None | AsciiFastPath::Gapped(_) => None,
        })
        .or_else(|| scan_utf8_fast_path(fast_ascii, text, pos));
        if let Some(end) = scanned {
            if !emit(pos, end) {
                return false;
            }
            pos = end;
        } else if backtrack_errors >= MAX_REGEX_BACKTRACK_ERRORS {
            let next = text.ceil_char_boundary(pos + 1);
            if !emit(pos, next) {
                return false;
            }
            pos = next;
        } else if !regex_step(
            compiled_regex(pattern, regex),
            text,
            &mut pos,
            isolated_gaps,
            &mut backtrack_errors,
            &mut emit,
        ) {
            return false;
        }
    }
    true
}

#[test]
fn word_rules_treat_latin1_numbers_and_join_controls_like_oniguruma() {
    // The joiner is the only non-word character. Hugging Face tokenizers
    // 0.22.2 uses Oniguruma by default. Its Rust-only regex mode differs.
    let text = "½a\u{200c}한²";
    for (pat, isolated, expected) in [
        (r"\b", true, vec!["½a", "\u{200c}", "한²"]),
        (r"\B", true, vec!["½", "a\u{200c}한", "²"]),
        (r"\w+", true, vec!["½a", "\u{200c}", "한²"]),
        (r"\w+", false, vec!["½a", "한²"]),
        (r"\W+", false, vec!["\u{200c}"]),
        (r"\b", false, vec![]),
    ] {
        let mut pieces = Vec::new();
        let regex = compile_bounded_fancy_regex(pat).unwrap();
        assert!(visit_regex(&regex, text, isolated, |start, end| {
            pieces.push(&text[start..end]);
            true
        }));
        assert_eq!(pieces, expected, "{pat}");
    }
}
