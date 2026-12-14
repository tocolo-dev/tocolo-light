//! Text → the marked stream: everything that happens before the tiling.
//!
//! Port of ctok's `normalize.py`:
//!
//! ```text
//! NFC + quote fold  ->  class split  ->  case marking  ->  boundary markers written in
//! ```
//!
//! [`stream_norm`] is the output: one byte string of UTF-8 text with word
//! boundaries, case and absorbed spaces written in as marker bytes, which
//! `engine.rs` tiles as it arrives. Every rule here is either a designed
//! rewrite of the text or a measured fact about the `count_tokens` oracle. No
//! costs live in this module.
//!
//! Nothing buffers decoded characters: [`nfc`] hands back its input borrowed
//! whenever no rule can fire on it (clean ASCII, the common case), runs are
//! byte ranges into that text produced lazily, a marker costs one byte, and
//! the stream leaves in small chunks rather than as one input-sized buffer.
//! Unicode tables are consulted only for characters that are neither ASCII
//! nor ideographs.

use std::borrow::Cow;

// cortexkit-tokens: Replace nightly-only `xutf` with the stable Unicode 16 adapter in `utok::ucd` (was `use xutf::{...}`).
use super::ucd::{
    GeneralCategory, GeneralCategoryGroup, ToUnicodeNormalized, Ucd, canonical_combining_class,
    is_nfc,
};

use super::constants::{
    BOW, CAPS, EOW, NON_SEPARATOR, SHIFT, fold_quote, in_separator_ranges, is_contraction_suffix,
    is_funny_space, is_punct_sym, is_stripped_control, is_stripped_private, is_symbol_letter,
    is_variation_selector,
};

/// The stream class of one codepoint.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Class {
    /// Letters and marks that take the full word model.
    Wordy,
    /// Isolated-character path: CJK, astral, and everything unlisted.
    Hard,
    /// ASCII and Arabic-Indic decimal digits.
    Digit,
    /// Punctuation and symbols that tile over the punct vocabulary.
    Punct,
    /// Whitespace.
    Space,
    /// A combining mark with no letter in front of it to be its base.
    StrayMark,
}

/// One maximal same-class run, as a byte range into the normalized text.
#[derive(Clone, Copy)]
pub struct Run {
    pub cls: Class,
    pub start: usize,
    pub end: usize,
}

/// Frame scalars a family contributes to the encoder (ctok's `TokenizerModel`
/// metadata; the vocabulary itself lives in [`super::engine::VocabCore`]).
#[derive(Clone, Copy)]
pub struct FrameParams {
    /// Fixed cost of a single user message before its content.
    pub message_overhead: u32,
    /// v3 alone folds curly quotes to their ASCII forms.
    pub fold_quotes: bool,
    /// Minimum span length for the ⟨caps⟩ marker; `None` disables it (v4.7+).
    pub allcaps_min: Option<usize>,
    /// Whether the frame ends in a ⟨bow⟩ that absorbs one leading space.
    pub frame_bow: bool,
    /// `true` for the measured trailing-newline ladder (v3/v4.7); `false` when
    /// the frame absorbs all trailing ASCII whitespace (v5).
    pub ladder: bool,
}

// Python 3.13 ships Unicode 15.1 data; the source models know these Unicode
// 16.0 case pairs. Kept explicit so the port does not depend on the std
// Unicode revision.
const NEW_CASE_PAIRS: [(char, char); 2] = [('\u{1c89}', '\u{1c8a}'), ('\u{a7cb}', '\u{0264}')];

fn new_case_lower(c: char) -> Option<char> {
    NEW_CASE_PAIRS
        .iter()
        .find(|&&(u, _)| u == c)
        .map(|&(_, l)| l)
}

fn is_new_cased(c: char) -> bool {
    NEW_CASE_PAIRS.iter().any(|&(u, l)| u == c || l == c)
}

fn is_upper_x(c: char) -> bool {
    new_case_lower(c).is_some() || c.is_uppercase()
}

fn is_lower_x(c: char) -> bool {
    NEW_CASE_PAIRS.iter().any(|&(_, l)| l == c) || c.is_lowercase()
}

/// Whether the single-character full lowering of `c` is `c` itself.
fn lowers_to_self(c: char) -> bool {
    if new_case_lower(c).is_some() {
        return false;
    }
    let mut it = c.to_lowercase();
    it.next() == Some(c) && it.next().is_none()
}

/// Append one character's UTF-8 bytes.
#[inline]
fn push_char(c: char, out: &mut Vec<u8>) {
    let mut buf = [0u8; 4];
    out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
}

fn push_lower(c: char, out: &mut Vec<u8>) {
    match new_case_lower(c) {
        Some(l) => push_char(l, out),
        None => {
            for l in c.to_lowercase() {
                push_char(l, out);
            }
        }
    }
}

/// Whether [`nfc`] rewrites this ASCII byte: the stripped controls, plus NUL,
/// which folds to a space.
#[inline]
const fn ascii_needs_fold(b: u8) -> bool {
    matches!(b, 0x00..=0x08 | 0x0b..=0x1f | 0x7f)
}

/// Apply the measured text normalization: NFC, control/private-use stripping,
/// NUL and exotic-space folding, Thai SARA AM composition, and (v3) quote
/// folding. Text no rule touches is returned borrowed. Lone surrogates cannot
/// exist in a Rust `str`; the JS boundary has already folded them to U+FFFD
/// exactly as the Python port does.
pub fn nfc(text: &str, fold_quotes: bool) -> Cow<'_, str> {
    let bytes = text.as_bytes();
    if text.is_ascii() {
        // ASCII is closed under every rule here except control stripping, and
        // is always in NFC. OR-reduction auto-vectorizes across clean ASCII.
        let dirty = bytes
            .iter()
            .fold(0u8, |acc, &b| acc | u8::from(ascii_needs_fold(b)));
        if dirty == 0 {
            return Cow::Borrowed(text);
        }
        let mut out = String::with_capacity(text.len());
        for &b in bytes {
            match b {
                0x00 => out.push(' '),
                b if ascii_needs_fold(b) => {}
                b => out.push(char::from(b)),
            }
        }
        return Cow::Owned(out);
    }
    // Fast span check for mostly-ASCII UTF-8: clean ASCII bytes have NFC_QC=Yes,
    // ccc=0, and trigger no fold rules, so only maximal non-ASCII spans (plus 1
    // preceding ASCII starter for combining marks) need NFC/fold inspection.
    let mut i = 0usize;
    let mut all_nfc = true;
    let mut needs_fold = false;
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x80 {
            if ascii_needs_fold(b) {
                needs_fold = true;
            }
            i += 1;
            continue;
        }
        let span_start = if i > 0 && bytes[i - 1] < 0x80 {
            i - 1
        } else {
            i
        };
        while i < bytes.len() && bytes[i] >= 0x80 {
            i += 1;
        }
        let span = &text[span_start..i];
        if !is_nfc(span) {
            all_nfc = false;
            break;
        }
        if !needs_fold && needs_post_nfc_fold(span, fold_quotes) {
            needs_fold = true;
        }
    }
    if all_nfc {
        if !needs_fold {
            return Cow::Borrowed(text);
        }
        return Cow::Owned(fold_str(text, fold_quotes));
    }
    let composed = text.to_nfc();
    Cow::Owned(fold_str(&composed, fold_quotes))
}

/// Bulk-copying post-NFC fold over an already-composed `&str`: copies clean ASCII runs
/// with `push_str` instead of decoding every ASCII byte char-by-char.
fn fold_str(text: &str, fold_quotes: bool) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    let mut prev_was_nikhahit = false;
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x80 && !ascii_needs_fold(b) {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i] < 0x80 && !ascii_needs_fold(bytes[i]) {
                i += 1;
            }
            out.push_str(&text[start..i]);
            prev_was_nikhahit = false;
            continue;
        }
        let c = text[i..].chars().next().expect("valid UTF-8");
        i += c.len_utf8();
        if is_stripped_control(c) {
            prev_was_nikhahit = false;
            continue;
        }
        let c = if c == '\0' { ' ' } else { c };
        if c == '\u{0e32}' && prev_was_nikhahit {
            out.pop();
            out.push('\u{0e33}');
            prev_was_nikhahit = false;
            continue;
        }
        if is_stripped_private(c) {
            prev_was_nikhahit = false;
            continue;
        }
        let c = if fold_quotes { fold_quote(c) } else { c };
        let emitted = if is_funny_space(c) { ' ' } else { c };
        out.push(emitted);
        prev_was_nikhahit = emitted == '\u{0e4d}';
    }
    out
}

fn needs_post_nfc_fold(text: &str, fold_quotes: bool) -> bool {
    let mut prev_was_nikhahit = false;
    for c in text.chars() {
        if c == '\0'
            || is_stripped_control(c)
            || is_stripped_private(c)
            || is_funny_space(c)
            || (fold_quotes && fold_quote(c) != c)
            || (c == '\u{0e32}' && prev_was_nikhahit)
        {
            return true;
        }
        prev_was_nikhahit = c == '\u{0e4d}';
    }
    false
}

/// Whether a codepoint uses the isolated character path for letters.
fn is_hard_cp(o: u32) -> bool {
    o >= 0x10000                  // all astral (CJK ext, astral scripts, emoji)
		|| (0x4e00..=0x9fff).contains(&o)   // CJK Unified
		|| (0x3400..=0x4dbf).contains(&o)   // CJK Ext A
		|| (0xf900..=0xfaff).contains(&o)   // CJK Compatibility
		|| (0xac00..=0xd7a3).contains(&o)   // Hangul syllables
		// The ideographic iteration and closing marks (々 〆) continue the Han
		// run they follow despite being letters by category.
		|| o == 0x3005 || o == 0x3006
		// Quranic annotation signs: measured as unattached marks.
		|| (0x06dd..=0x06e0).contains(&o)
		|| (0x06e9..=0x06ec).contains(&o)
}

/// A mark that terminates the orthographic syllable, and so separates word
/// runs: viramas (ccc 9, minus THAI PHINTHU) plus the measured ranges and
/// enumerated signs in `constants.rs`.
pub fn is_separator(c: char) -> bool {
    // No ASCII codepoint combines, and the measured ranges start at U+0300.
    !c.is_ascii() && is_separator_general(c)
}

fn is_separator_general(c: char) -> bool {
    (canonical_combining_class(c as u32) == 9 && c != NON_SEPARATOR)
        || in_separator_ranges(c as u32)
}

/// Stream class of every ASCII codepoint: the fast path of [`classify`], since
/// no rule below the 0x80 boundary needs a Unicode table. Pinned against the
/// general path by `ascii_class_table_matches_general`.
static ASCII_CLASS: [Class; 128] = {
    let mut table = [Class::Hard; 128];
    let mut i = 0usize;
    while i < 128 {
        table[i] = match i as u8 {
            b'\t' | b'\n' | 0x0b | 0x0c | b'\r' | b' ' => Class::Space,
            b'0'..=b'9' => Class::Digit,
            b'A'..=b'Z' | b'a'..=b'z' => Class::Wordy,
            // Every ASCII printable that is neither alphanumeric nor a space
            // is gc=P* or gc=S*, and both tile over the merged punct
            // vocabulary, so operators (`==`, `=>`, `});`) form one PUNCT run.
            0x21..=0x2f | 0x3a..=0x40 | 0x5b..=0x60 | 0x7b..=0x7e => Class::Punct,
            // C0 controls and DEL: stripped before classification ever sees
            // them, and HARD by the general path in any case.
            _ => Class::Hard,
        };
        i += 1;
    }
    table
};

pub fn classify(c: char) -> Class {
    if c.is_ascii() {
        return ASCII_CLASS[c as usize];
    }
    if is_ideograph(c as u32) {
        return Class::Hard;
    }
    classify_nonascii(c)
}

/// Han ideographs and Hangul syllables, which the isolated-character path
/// claims wholesale: gc=Lo throughout, so they take the HARD class, no border
/// marker and no digit border, with no Unicode lookup needed. Pinned against
/// the general path by `ideograph_shortcut_matches_general`.
const fn is_ideograph(o: u32) -> bool {
    matches!(o, 0x3400..=0x4dbf | 0x4e00..=0x9fff | 0xac00..=0xd7a3)
}

/// The stream class of one codepoint, derived from Unicode data and the
/// measured tables.
fn classify_nonascii(c: char) -> Class {
    if is_separator(c) {
        return Class::Hard; // separates word runs; `marks_like_punct` claims its borders
    }
    if is_new_cased(c) {
        return Class::Wordy;
    }
    let o = c as u32;
    let group = c.general_category_group();
    if group == GeneralCategoryGroup::Separator
        || matches!(c, '\t' | '\n' | '\r' | '\u{0b}' | '\u{0c}')
    {
        return Class::Space;
    }
    if is_symbol_letter(o) {
        return Class::Wordy;
    }
    let cat = c.general_category();
    if cat == GeneralCategory::DecimalNumber
        && (o < 0x80 || (0x0660..=0x0669).contains(&o) || (0x06f0..=0x06f9).contains(&o))
    {
        return Class::Digit;
    }
    if o < 0x80
        && matches!(
            group,
            GeneralCategoryGroup::Punctuation | GeneralCategoryGroup::Symbol
        )
    {
        return Class::Punct;
    }
    if is_punct_sym(c) {
        return Class::Punct;
    }
    if is_variation_selector(c) {
        return Class::Hard; // gc=Mn, but they take no word model at all
    }
    if o == 0x0cf3 {
        // KANNADA SIGN COMBINING ANUSVARA ABOVE RIGHT: measured as plain word
        // material; pinned so older Unicode tables cannot drop it to HARD.
        return Class::Wordy;
    }
    if matches!(
        group,
        GeneralCategoryGroup::Letter | GeneralCategoryGroup::Mark
    ) && !is_hard_cp(o)
    {
        return Class::Wordy;
    }
    Class::Hard
}

/// A Syriac vowel point or superscript alaph that acts as a word-forming
/// letter wherever no base can hold it.
fn is_syriac_vowel(c: char) -> bool {
    let o = c as u32;
    o == 0x0711 || (0x0730..=0x073f).contains(&o)
}

/// A combining mark, asked at a position where nothing before it can be its
/// base. Fires only where a mark's base is not a letter.
fn is_stray_mark(c: char) -> bool {
    !c.is_ascii() && is_stray_mark_general(c) // no ASCII codepoint combines
}

fn is_stray_mark_general(c: char) -> bool {
    if is_syriac_vowel(c) {
        return false; // a baseless Syriac vowel is a word-forming letter instead
    }
    canonical_combining_class(c as u32) != 0 && !is_separator(c)
}

/// Whether a digit receives a border marker: ASCII digits take none, every
/// other BMP decimal or other-number digit does. Astral digits take none.
fn digit_border(c: char) -> bool {
    // ASCII digits take no border, and ASCII holds no gc=No.
    !c.is_ascii() && digit_border_general(c)
}

fn digit_border_general(c: char) -> bool {
    let cat = c.general_category();
    (cat == GeneralCategory::OtherNumber
        || (cat == GeneralCategory::DecimalNumber && !c.is_ascii()))
        && (c as u32) < 0x10000
}

/// A uniform run of decimal digits (Nd) or other numbers (No).
fn is_digit_run(body: &str) -> bool {
    if body.is_ascii() {
        // Nd is the only number category in ASCII, so a uniform run there is a
        // run of ASCII digits.
        return !body.is_empty() && body.bytes().all(|b| b.is_ascii_digit());
    }
    is_digit_run_general(body)
}

fn is_digit_run_general(body: &str) -> bool {
    let mut chars = body.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    let category = first.general_category();
    if !matches!(
        category,
        GeneralCategory::DecimalNumber | GeneralCategory::OtherNumber
    ) {
        return false;
    }
    chars.all(|c| c.general_category() == category)
}

/// Does a digit run write ⟨bow⟩ where it borders a space on the left? The
/// run's first character decides.
fn digit_bow(body: &str) -> bool {
    is_digit_run(body) && body.chars().next().is_some_and(digit_border)
}

/// Does a digit run write ⟨eow⟩ where it borders a single space on the right?
/// The run's last character decides.
fn digit_eow(body: &str) -> bool {
    is_digit_run(body) && body.chars().next_back().is_some_and(digit_border)
}

/// Whether the border-marker branch can claim this character: punctuation,
/// symbols, format characters, unassigned codepoints, and separator marks —
/// excluding ideographic punctuation and everything astral.
fn marks_like_punct(c: char) -> bool {
    if c.is_ascii() {
        // ASCII holds no separator mark, no gc=Cf and no unassigned codepoint,
        // so this is exactly the ASCII half of the PUNCT class.
        return ASCII_CLASS[c as usize] == Class::Punct;
    }
    if is_ideograph(c as u32) {
        return false; // gc=Lo: no border marker of its own
    }
    marks_like_punct_general(c)
}

fn marks_like_punct_general(c: char) -> bool {
    let o = c as u32;
    if o >= 0x10000 || crate::backends::claude::is_ideographic_punctuation(c) {
        return false;
    }
    if is_separator(c) {
        return true;
    }
    // gc=L*, gc=M*, gc=N* and gc=Z* are never gc=Cf or unassigned, so the
    // second category lookup is needed for gc=C* alone.
    match c.general_category_group() {
        GeneralCategoryGroup::Punctuation => true,
        GeneralCategoryGroup::Symbol => true,
        GeneralCategoryGroup::Other => {
            matches!(
                c.general_category(),
                GeneralCategory::Format | GeneralCategory::Unassigned
            )
        }
        _ => false,
    }
}

/// Whether the first character of a hard run takes a left border marker.
fn hard_bow(body: &str) -> bool {
    body.chars()
        .next()
        .is_some_and(|c| is_variation_selector(c) || marks_like_punct(c) || digit_border(c))
}

/// Whether the last character of a hard run takes a right border marker.
fn hard_eow(body: &str) -> bool {
    body.chars()
        .next_back()
        .is_some_and(|c| is_variation_selector(c) || marks_like_punct(c) || digit_border(c))
}

/// Which pretoken alternative a character of a HARD run belongs to. A HARD run
/// is a run of our own class, not a pretoken: each sub-run takes its own
/// border markers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum HardKind {
    Punct,
    Number,
    Letter,
}

fn hard_kind(c: char) -> HardKind {
    if is_ideograph(c as u32) {
        // The common HARD run: every character is a letter, so the sub-run
        // never breaks and no Unicode table is consulted.
        return HardKind::Letter;
    }
    hard_kind_general(c)
}

fn hard_kind_general(c: char) -> HardKind {
    if marks_like_punct_general(c) {
        HardKind::Punct
    } else if digit_border_general(c) {
        HardKind::Number
    } else {
        HardKind::Letter
    }
}

/// End of the first HARD sub-run of `s[start..end]`: where the pretoken kind
/// changes. A variation selector never opens a sub-run — it rides its base's
/// sub-run, or `⚖️` would sever at the selector and lose its ⟨eow⟩.
fn hard_sub_end(s: &str, start: usize, end: usize) -> usize {
    let mut chars = s[start..end].char_indices();
    let kind = chars.next().map(|(_, first)| hard_kind(first));
    chars
        .find(|&(_, ch)| !is_variation_selector(ch) && Some(hard_kind(ch)) != kind)
        .map_or(end, |(off, _)| start + off)
}

/// The text split into maximal same-class runs, with terminal marks as
/// unmarked separators and HARD runs split where the pretoken kind changes.
/// Lazy: [`stream_norm`] looks at most two runs back and one ahead, so the
/// runs are never collected.
struct Runs<'a> {
    s: &'a str,
    pos: usize,
    /// The open run's start and class; `None` once the text is exhausted.
    open: Option<(usize, Class)>,
    /// A closed HARD run's remainder still to split into sub-runs.
    hard: Option<(usize, usize)>,
}

impl<'a> Runs<'a> {
    fn new(s: &'a str) -> Self {
        let bytes = s.as_bytes();
        let (open, pos) = if bytes.is_empty() {
            (None, 0)
        } else if bytes[0] < 0x80 {
            (Some((0, ASCII_CLASS[usize::from(bytes[0])])), 1)
        } else {
            let first = s.chars().next().expect("non-empty str");
            let cls = classify(first);
            // Nothing in front of it, so no letter can be its base.
            let cls = if cls == Class::Wordy && is_stray_mark(first) {
                Class::StrayMark
            } else {
                cls
            };
            (Some((0, cls)), first.len_utf8())
        };
        Self {
            s,
            pos,
            open,
            hard: None,
        }
    }

    /// Emit the closed run `start..end`, splitting a HARD run into sub-runs.
    fn close(&mut self, cls: Class, start: usize, end: usize) -> Run {
        if cls != Class::Hard {
            return Run { cls, start, end };
        }
        let sub_end = hard_sub_end(self.s, start, end);
        self.hard = (sub_end < end).then_some((sub_end, end));
        Run {
            cls,
            start,
            end: sub_end,
        }
    }
}

impl Iterator for Runs<'_> {
    type Item = Run;

    fn next(&mut self) -> Option<Run> {
        if let Some((start, end)) = self.hard {
            return Some(self.close(Class::Hard, start, end));
        }
        let (start, cls) = self.open?;
        let bytes = self.s.as_bytes();
        let n = bytes.len();
        let mut pos = self.pos;
        while pos < n {
            let b = bytes[pos];
            if b < 0x80 {
                let c = ASCII_CLASS[usize::from(b)];
                if c == cls {
                    pos += 1;
                    continue;
                }
                self.pos = pos + 1;
                self.open = Some((pos, c));
                return Some(self.close(cls, start, pos));
            }
            let ch = self.s[pos..].chars().next().expect("valid UTF-8");
            let ch_len = ch.len_utf8();
            let c = classify(ch);
            // Consecutive unattached marks are one regex-style run; an accent
            // riding a separator run opens a stray word like any other.
            if cls == Class::StrayMark && c == Class::Wordy && is_stray_mark(ch) {
                pos += ch_len;
                continue;
            }
            if c == cls {
                pos += ch_len;
                continue;
            }
            let next = if c == Class::Wordy && cls != Class::Wordy && is_stray_mark(ch) {
                Class::StrayMark
            } else {
                c
            };
            self.pos = pos + ch_len;
            self.open = Some((pos, next));
            return Some(self.close(cls, start, pos));
        }
        self.pos = n;
        self.open = None;
        Some(self.close(cls, start, n))
    }
}

/// How a cased span is written into the stream (ctok's `mark_case`).
enum CaseForm {
    /// The span keeps its bytes.
    Literal,
    /// ⟨shift⟩ + fully lowered span.
    Shift,
    /// ⟨shift⟩ + lowercase with dotted İ and capital ẞ preserved.
    ShiftKeepExceptional,
    /// ⟨caps⟩ + fully lowered span.
    Caps,
}

fn span_is_upper(span: &str) -> bool {
    let mut saw_cased = false;
    for c in span.chars() {
        if is_upper_x(c) {
            saw_cased = true;
        } else if is_lower_x(c) {
            return false;
        }
    }
    saw_cased
}

/// Cased span → its marked form. A case marker fires only on a whole span:
/// pure all-caps of length ≥ `allcaps_min` becomes ⟨caps⟩ + lowercase, pure
/// title-case becomes ⟨shift⟩ + lowercase; everything else stays literal
/// (`GaN`/`WiFi`/`QQ` keep their bytes). `head_mark` means an unattached mark
/// opened the word, so neither marker can assert its lowered first letter.
fn case_form(span: &str, allcaps_min: Option<usize>, head_mark: bool) -> CaseForm {
    if head_mark {
        return CaseForm::Literal;
    }
    if span.is_ascii() {
        // A WORDY run of ASCII is letters only: ẞ and İ cannot appear, and
        // every ASCII letter has a distinct lowering, so no character can
        // block a marker. One pass settles both span shapes.
        let bytes = span.as_bytes();
        let mut any_upper = false;
        let mut any_lower = false;
        let mut upper_after_first = false;
        for (i, &b) in bytes.iter().enumerate() {
            if b.is_ascii_uppercase() {
                any_upper = true;
                upper_after_first |= i > 0;
            } else if b.is_ascii_lowercase() {
                any_lower = true;
            }
        }
        if allcaps_min.is_some_and(|min| span.len() >= min && any_upper && !any_lower) {
            return CaseForm::Caps;
        }
        if any_upper && !upper_after_first && bytes[0].is_ascii_uppercase() {
            return CaseForm::Shift;
        }
        return CaseForm::Literal;
    }
    let first = span.chars().next().expect("run bodies are non-empty");
    if span.contains(['İ', 'ẞ']) {
        if is_upper_x(first)
            && !matches!(first, 'İ' | 'ẞ')
            && !span
                .chars()
                .skip(1)
                .any(|c| !matches!(c, 'İ' | 'ẞ') && is_upper_x(c))
        {
            return CaseForm::ShiftKeepExceptional;
        }
        return CaseForm::Literal;
    }
    // A character with no lowered form blocks either marker: a marker in
    // front of an unchanged body over-counts.
    let unlowerable = span.chars().any(|c| {
        (is_new_cased(c)
            || matches!(
                c.general_category_group(),
                GeneralCategoryGroup::Letter | GeneralCategoryGroup::Mark
            ))
            && !is_lower_x(c)
            && (!is_upper_x(c) || lowers_to_self(c))
    });
    if let Some(min) = allcaps_min
        && span.chars().count() >= min
        && span_is_upper(span)
        && !unlowerable
    {
        return CaseForm::Caps;
    }
    if lowers_to_self(first) {
        return CaseForm::Literal;
    }
    if is_upper_x(first) && !span.chars().skip(1).any(is_upper_x) {
        return CaseForm::Shift;
    }
    CaseForm::Literal
}

/// Whether run `r` is a lone `'` that opens the word after it (`a 'b`,
/// `'First`, `x 'REXX`). Only a punct run that is exactly `'` qualifies.
fn opens_word(s: &str, r: &Run, next: Option<&Run>) -> bool {
    r.end - r.start == 1
        && s.as_bytes()[r.start] == b'\''
        && next.is_some_and(|n| matches!(n.cls, Class::Wordy | Class::StrayMark))
}

/// Does this run write a boundary marker of its own on its right edge?
fn takes_right_border(s: &str, run: &Run) -> bool {
    let body = &s[run.start..run.end];
    run.cls == Class::Punct
        || hard_eow(body)
        || (matches!(run.cls, Class::Digit | Class::Hard) && is_digit_run(body) && digit_eow(body))
}

/// Does a lone apostrophe immediately left of wordy run `r` supply that word's
/// ⟨bow⟩? `it's` is one word boundary, not two. Three conditions, all
/// measured: the suffix is a contraction suffix (whole-word, lowercase); the
/// apostrophe is a punct run of its own; and the run on the far side of the
/// apostrophe writes no right-hand border marker of its own.
fn contraction_seam(s: &str, r: &Run, prev: Option<&Run>, prev2: Option<&Run>) -> bool {
    let Some(prev) = prev else {
        return false;
    };
    if !is_contraction_suffix(&s.as_bytes()[r.start..r.end]) {
        return false;
    }
    if prev.cls != Class::Punct || prev.end - prev.start != 1 || s.as_bytes()[prev.start] != b'\'' {
        return false;
    }
    prev2.is_none_or(|p2| !takes_right_border(s, p2))
}

/// Byte offset where the character before `at` starts (`at` is a character
/// boundary with at least one character before it).
#[inline]
const fn prev_char_start(out: &[u8], at: usize) -> usize {
    let mut start = at - 1;
    while out[start] & 0xc0 == 0x80 {
        start -= 1;
    }
    start
}

/// The marked stream under construction, handed to `sink` in chunks so it is
/// never held whole. Only the newest bytes can still be rewritten — the seam
/// law in [`push_bow`](Self::push_bow) reads at most 7 bytes behind the
/// current run — so everything older than [`KEEP`](Self::KEEP) bytes is
/// flushed once the buffer passes [`CHUNK`](Self::CHUNK).
struct Stream<F: FnMut(&[u8])> {
    out: Vec<u8>,
    /// Stream bytes already handed to `sink`.
    flushed: u64,
    /// Stream offset just past the last seam-dropped space's ⟨bow⟩.
    guard: u64,
    sink: F,
}

impl<F: FnMut(&[u8])> Stream<F> {
    /// Large enough that normalization and tiling alternate rarely: at 4 KiB
    /// their tables evicted each other often enough to cost ~2% of a count.
    const CHUNK: usize = 128 * 1024;
    const KEEP: usize = 8;

    /// Write ⟨bow⟩, applying the seam law: in `⟨eow⟩ ' ' [case markers] ⟨bow⟩`
    /// the space is not written as a character. The character before the
    /// ⟨eow⟩ has to start at or after `guard`, which is what keeps the
    /// rewrite non-overlapping and left-to-right, exactly as `re.sub` scans.
    fn push_bow(&mut self) {
        let out = &mut self.out;
        let mut case_at = out.len();
        while case_at >= 1 && matches!(out[case_at - 1], SHIFT | CAPS) {
            case_at -= 1;
        }
        // `case_at` is where this run's case markers begin: a seam needs ⟨eow⟩
        // and a space in front of them, plus a character before the ⟨eow⟩
        // that no earlier seam has consumed. A flush always leaves `KEEP`
        // bytes, so `case_at >= 3` holds here whenever it does stream-wide.
        let seam = case_at >= 3
            && out[case_at - 1] == b' '
            && out[case_at - 2] == EOW
            && self.flushed + prev_char_start(out, case_at - 2) as u64 >= self.guard;
        if seam {
            // Drop the space, sliding this run's case markers down over it.
            out.copy_within(case_at.., case_at - 1);
            out.truncate(out.len() - 1);
        }
        out.push(BOW);
        if seam {
            self.guard = self.flushed + out.len() as u64;
        }
    }

    /// Append run text; a long run streams straight through to `sink`.
    fn text(&mut self, body: &[u8]) {
        if body.len() <= Self::CHUNK {
            self.out.extend_from_slice(body);
            return;
        }
        (self.sink)(&self.out);
        let k = body.len() - Self::KEEP;
        (self.sink)(&body[..k]);
        self.flushed += (self.out.len() + k) as u64;
        self.out.clear();
        self.out.extend_from_slice(&body[k..]);
    }

    /// Append a word body in its case form. A lowered body is written
    /// `CHUNK` source bytes at a time with a flush between, so a long word
    /// never sits whole in `out` any more than a long literal run does.
    fn case_body(&mut self, span: &str, form: &CaseForm) {
        // Exceptional letters only occur after the initial capital in this form,
        // so each chunk can preserve them independently.
        let keep_exceptional = match form {
            CaseForm::Literal => return self.text(span.as_bytes()),
            CaseForm::Shift | CaseForm::Caps => false,
            CaseForm::ShiftKeepExceptional => true,
        };
        let mut rest = span;
        while !rest.is_empty() {
            let (piece, tail) = rest.split_at(rest.floor_char_boundary(Self::CHUNK));
            if piece.is_ascii() {
                self.out
                    .extend(piece.bytes().map(|b| b.to_ascii_lowercase()));
            } else {
                // Per-char lowering never applies Final_Sigma, so Σ lowers to
                // σ everywhere — exactly the oracle's ⟨caps⟩ body spelling.
                for c in piece.chars() {
                    if keep_exceptional && matches!(c, 'İ' | 'ẞ') {
                        push_char(c, &mut self.out);
                    } else {
                        push_lower(c, &mut self.out);
                    }
                }
            }
            self.settle();
            rest = tail;
        }
    }

    /// Flush all but the rewritable tail once the buffer is large.
    fn settle(&mut self) {
        if self.out.len() > Self::CHUNK {
            let k = self.out.len() - Self::KEEP;
            (self.sink)(&self.out[..k]);
            self.out.drain(..k);
            self.flushed += k as u64;
        }
    }
}

/// The marked stream over already-normalized text, in the internal marked
/// form, delivered to `sink` in order as consecutive chunks. A WORDY run is
/// bracketed by ⟨bow⟩/⟨eow⟩ and case-normalized; the ⟨eow⟩⟨bow⟩ seam encodes
/// a single space between two such runs; punct, digit, separator and
/// stray-mark runs receive their measured boundary markers.
pub fn stream_norm(norm: &str, p: &FrameParams, raw_head_space: bool, sink: impl FnMut(&[u8])) {
    let mut s = norm;
    // The frame's tail for a ladder family; a "free" family was stripped on
    // the raw text instead (see `content_token_count`).
    if p.ladder {
        s = s.trim_end_matches('\n');
    }
    // A single leading space is dropped where the frame ends in ⟨bow⟩: that
    // ⟨bow⟩ is the space (' a' = 1). Two or more are a whitespace-run token
    // and stay.
    if p.frame_bow
        && raw_head_space
        && s.as_bytes().first() == Some(&b' ')
        && s.as_bytes().get(1) != Some(&b' ')
    {
        s = &s[1..];
    }

    let mut stream = Stream {
        out: Vec::with_capacity(256),
        flushed: 0,
        guard: 0,
        sink,
    };
    let mut runs = Runs::new(s);
    let Some(first) = runs.next() else {
        // Content that normalizes away entirely still pays for the frame's
        // ⟨bow⟩; with nothing to attach to it, it tiles as itself.
        if p.frame_bow {
            (stream.sink)(&[BOW]);
        }
        return;
    };
    let bytes = s.as_bytes();

    // Whether the neighbor run on side `side` (-1 left, +1 right) supplies a
    // border space; `None` is the message edge.
    let borders_space = |neighbor: Option<&Run>, side: isize| -> bool {
        let Some(r) = neighbor else {
            // Message start counts: the frame ends in ⟨bow⟩, which is a
            // space. Message end does not: the trailing frame is not a space.
            return side < 0 && p.frame_bow;
        };
        if r.cls != Class::Space {
            return false;
        }
        if side < 0 {
            bytes[r.end - 1] == b' '
        } else {
            // Run-kills-marker: a right-hand marker is written for the seam
            // space only, never before a run of two or more spaces.
            bytes[r.start] == b' ' && (r.end - r.start < 2 || bytes[r.start + 1] != b' ')
        }
    };

    // The window of runs every rule reads: two back, the current one, one ahead.
    let (mut prev2, mut prev): (Option<Run>, Option<Run>) = (None, None);
    let mut cur = first;
    let mut next = runs.next();

    let head_quote = opens_word(s, &cur, next.as_ref());
    let first_body = &s[cur.start..cur.end];
    let has_own_bow = !head_quote
        && (matches!(cur.cls, Class::Wordy | Class::Punct | Class::StrayMark)
            || hard_bow(first_body)
            || (matches!(cur.cls, Class::Digit | Class::Hard) && digit_bow(first_body))
            || (cur.cls == Class::Space && bytes[cur.start] == b' '));
    if !has_own_bow && p.frame_bow {
        // The frame ends in ⟨bow⟩, always; a run that supplies none leaves it
        // to be written here, where it tiles as itself. A word-opening `'`
        // receives the frame's space as the character it is.
        stream.out.push(if head_quote { b' ' } else { BOW });
    }

    loop {
        let r = &cur;
        let body = &s[r.start..r.end];
        match r.cls {
            Class::Wordy => {
                // Flanked on both sides, except where a contraction apostrophe
                // is already its opening boundary or an unattached mark run
                // already opened this word.
                let fused = prev.is_some_and(|left| left.cls == Class::StrayMark);
                let form = case_form(body, p.allcaps_min, fused);
                match form {
                    CaseForm::Shift | CaseForm::ShiftKeepExceptional => stream.out.push(SHIFT),
                    CaseForm::Caps => stream.out.push(CAPS),
                    CaseForm::Literal => {}
                }
                if !(fused || contraction_seam(s, r, prev.as_ref(), prev2.as_ref())) {
                    stream.push_bow();
                }
                stream.case_body(body, &form);
                stream.out.push(EOW);
            }
            Class::StrayMark => {
                // A stray-mark pretoken is a word: ⟨bow⟩ on the left always,
                // ⟨eow⟩ on the right against everything except a letter, which
                // is the rest of the same word.
                stream.push_bow();
                stream.text(body.as_bytes());
                if !next.is_some_and(|n| n.cls == Class::Wordy) {
                    stream.out.push(EOW);
                }
            }
            _ if r.cls == Class::Punct || hard_bow(body) || hard_eow(body) => {
                // A punct span is marked only on the side that borders
                // whitespace: `a! b` gets `!⟨eow⟩`, `a!b` a bare `!`.
                let takes_bow = borders_space(prev.as_ref(), -1)
                    && !opens_word(s, r, next.as_ref())
                    && (r.cls == Class::Punct || hard_bow(body));
                if takes_bow {
                    stream.push_bow();
                }
                stream.text(body.as_bytes());
                if borders_space(next.as_ref(), 1) && (r.cls == Class::Punct || hard_eow(body)) {
                    stream.out.push(EOW);
                }
            }
            Class::Digit | Class::Hard if is_digit_run(body) => {
                // Same border markers as punctuation, decided per border
                // character; deliberately no lookback across the space.
                if digit_bow(body) && borders_space(prev.as_ref(), -1) {
                    stream.push_bow();
                }
                stream.text(body.as_bytes());
                if digit_eow(body) && borders_space(next.as_ref(), 1) {
                    stream.out.push(EOW);
                }
            }
            _ => stream.text(body.as_bytes()), // HARD letter scripts and whitespace
        }
        stream.settle();
        let Some(n) = next else {
            break;
        };
        prev2 = prev;
        prev = Some(cur);
        cur = n;
        next = runs.next();
    }
    (stream.sink)(&stream.out);
}

/// Direct zero-allocation min-cost token counter over already-normalized text,
/// using dynamically proven vocabulary isolation (`eow_strict_suffix`,
/// `bow_strict_prefix`, `digits_exact_3`, `spaces_exact_16`, `tabs_exact_16`) to
/// bypass intermediate byte buffering, score standalone ASCII words and punct in
/// stack registers with per-scan caching, and price ASCII digits/spaces/tabs in O(1).
/// Falls back transparently to [`stream_norm`] + [`super::engine::Tiler`] if a
/// vocabulary does not satisfy those invariants.
pub fn count_fast(
    vocab: &super::engine::VocabCore,
    norm: &str,
    p: &FrameParams,
    raw_head_space: bool,
) -> u64 {
    if !vocab.word_fast_path_safe() {
        let mut tiler = vocab.tiler();
        stream_norm(norm, p, raw_head_space, |chunk| tiler.push(chunk));
        return tiler.finish();
    }

    let mut s = norm;
    if p.ladder {
        s = s.trim_end_matches('\n');
    }
    if p.frame_bow
        && raw_head_space
        && s.as_bytes().first() == Some(&b' ')
        && s.as_bytes().get(1) != Some(&b' ')
    {
        s = &s[1..];
    }
    if s.is_empty() {
        return u64::from(p.frame_bow);
    }

    struct FastCounter<'a> {
        vocab: &'a super::engine::VocabCore,
        tiler: Option<super::engine::Tiler<'a>>,
        /// Stack staging buffer for `<= 64`-byte ASCII/marker runs (e.g. `"\n"`, `";\n"`, `"'s"`),
        /// avoiding 2 KiB `Tiler` ring initialization on short streaming chunks and clean ASCII.
        /// Invariant: whenever `small_len > 0`, `tiler` is `None` or empty.
        small_buf: [u8; 64],
        small_len: usize,
        total: u64,
        last_was_eow: bool,
        pending_space: bool,
    }

    impl<'a> FastCounter<'a> {
        #[inline]
        fn new(vocab: &'a super::engine::VocabCore) -> Self {
            Self {
                vocab,
                tiler: None,
                small_buf: [0; 64],
                small_len: 0,
                total: 0,
                last_was_eow: false,
                pending_space: false,
            }
        }

        #[inline]
        fn tiler_is_empty(&self) -> bool {
            self.small_len == 0
                && self
                    .tiler
                    .as_ref()
                    .is_none_or(super::engine::Tiler::is_empty)
        }

        #[inline]
        fn flush_tiler(&mut self) {
            if self.small_len > 0 {
                let n = self.small_len;
                self.small_len = 0;
                self.total += self.vocab.tile_ascii_small(&self.small_buf[..n]);
            } else if let Some(t) = self.tiler.as_mut() {
                self.total += t.flush_and_reset();
            }
        }

        #[inline]
        fn ensure_tiler(&mut self) -> &mut super::engine::Tiler<'a> {
            let tiler = self.tiler.get_or_insert_with(|| self.vocab.tiler());
            if self.small_len > 0 {
                tiler.push(&self.small_buf[..self.small_len]);
                self.small_len = 0;
            }
            tiler
        }

        #[inline]
        fn push_tiler(&mut self, bytes: &[u8]) {
            if self
                .tiler
                .as_ref()
                .is_none_or(super::engine::Tiler::is_empty)
                && self.small_len + bytes.len() <= self.small_buf.len()
                && bytes.is_ascii()
            {
                self.small_buf[self.small_len..self.small_len + bytes.len()].copy_from_slice(bytes);
                self.small_len += bytes.len();
                return;
            }
            self.ensure_tiler().push(bytes);
        }

        #[inline]
        fn flush_pending_space(&mut self) {
            if self.pending_space {
                self.pending_space = false;
                self.flush_tiler();
                self.total += 1;
            }
        }

        #[inline]
        fn push_space_run(&mut self, body: &[u8]) {
            if body == b" " && self.last_was_eow {
                self.pending_space = true;
                self.last_was_eow = false;
                return;
            }
            self.flush_pending_space();
            self.last_was_eow = false;
            let mut i = 0usize;
            while i < body.len() {
                let b = body[i];
                if b == b' ' || b == b'\t' {
                    let start = i;
                    i += 1;
                    while i < body.len() && body[i] == b {
                        i += 1;
                    }
                    self.flush_tiler();
                    self.total += (i - start).div_ceil(16) as u64;
                } else {
                    let start = i;
                    i += 1;
                    while i < body.len() && body[i] != b' ' && body[i] != b'\t' {
                        i += 1;
                    }
                    self.push_tiler(&body[start..i]);
                }
            }
        }

        #[inline]
        fn finish(mut self) -> u64 {
            self.flush_pending_space();
            self.flush_tiler();
            self.total
        }
    }

    fn push_case_body_tiler(tiler: &mut super::engine::Tiler<'_>, span: &str, form: &CaseForm) {
        let keep_exceptional = match form {
            CaseForm::Literal => {
                tiler.push(span.as_bytes());
                return;
            }
            CaseForm::Shift | CaseForm::Caps => false,
            CaseForm::ShiftKeepExceptional => true,
        };
        let mut stack = [0u8; 256];
        let mut len = 0usize;
        let mut push_ch = |c: char, tiler: &mut super::engine::Tiler<'_>| {
            let mut ch_buf = [0u8; 4];
            let enc = c.encode_utf8(&mut ch_buf).as_bytes();
            if len + enc.len() > stack.len() {
                tiler.push(&stack[..len]);
                len = 0;
            }
            stack[len..len + enc.len()].copy_from_slice(enc);
            len += enc.len();
        };
        for c in span.chars() {
            if keep_exceptional && matches!(c, 'İ' | 'ẞ') {
                push_ch(c, tiler);
            } else if let Some(l) = new_case_lower(c) {
                push_ch(l, tiler);
            } else {
                for l in c.to_lowercase() {
                    push_ch(l, tiler);
                }
            }
        }
        if len > 0 {
            tiler.push(&stack[..len]);
        }
    }

    let bytes = s.as_bytes();
    crate::backends::bpe::MergeCache::<u64>::with_for_len(bytes.len(), |mut cache| {
        let mut fc = FastCounter::new(vocab);
        if s.is_ascii() {
            #[inline(always)]
            fn next_ascii_run(bytes: &[u8], start: usize) -> Option<Run> {
                if start >= bytes.len() {
                    return None;
                }
                let cls = ASCII_CLASS[usize::from(bytes[start])];
                let mut end = start + 1;
                while end < bytes.len() && ASCII_CLASS[usize::from(bytes[end])] == cls {
                    end += 1;
                }
                Some(Run { cls, start, end })
            }

            let mut cur = next_ascii_run(bytes, 0).expect("non-empty ascii");
            let mut next = next_ascii_run(bytes, cur.end);
            let mut prev2: Option<Run> = None;
            let mut prev: Option<Run> = None;

            let head_quote = cur.cls == Class::Punct
                && cur.end - cur.start == 1
                && bytes[cur.start] == b'\''
                && next.is_some_and(|n| n.cls == Class::Wordy);
            let has_own_bow = !head_quote
                && (matches!(cur.cls, Class::Wordy | Class::Punct)
                    || (cur.cls == Class::Space && bytes[cur.start] == b' '));
            if !has_own_bow && p.frame_bow {
                if head_quote {
                    fc.total += 1;
                } else {
                    fc.push_tiler(&[BOW]);
                }
            }

            loop {
                let body = &bytes[cur.start..cur.end];
                match cur.cls {
                    Class::Wordy => {
                        let is_contraction = prev.is_some_and(|pr| {
                            pr.cls == Class::Punct
                                && pr.end - pr.start == 1
                                && bytes[pr.start] == b'\''
                        }) && is_contraction_suffix(body)
                            && prev2.is_none_or(|p2| p2.cls != Class::Punct);
                        if !is_contraction {
                            fc.pending_space = false;
                            fc.flush_tiler();
                            if p.allcaps_min == vocab.allcaps_min
                                && vocab.is_single_ascii_word(body)
                            {
                                fc.total += 1;
                            } else {
                                let word_str = &s[cur.start..cur.end];
                                let cost = if let Some(c) = cache.as_deref_mut() {
                                    c.count(body, || vocab.tile_ascii_word(word_str, p.allcaps_min))
                                } else {
                                    vocab.tile_ascii_word(word_str, p.allcaps_min)
                                };
                                fc.total += cost;
                            }
                        } else {
                            fc.flush_pending_space();
                            fc.push_tiler(body);
                            fc.push_tiler(&[EOW]);
                            fc.flush_tiler();
                        }
                        fc.last_was_eow = true;
                    }
                    Class::Digit => {
                        fc.flush_pending_space();
                        fc.flush_tiler();
                        fc.total += (cur.end - cur.start).div_ceil(3) as u64;
                        fc.last_was_eow = false;
                    }
                    Class::Space => {
                        fc.push_space_run(body);
                    }
                    Class::Punct => {
                        let opens = body == b"'" && next.is_some_and(|n| n.cls == Class::Wordy);
                        let borders_left = match prev {
                            None => p.frame_bow,
                            Some(pr) => pr.cls == Class::Space && bytes[pr.end - 1] == b' ',
                        };
                        let takes_bow = borders_left && !opens;
                        let takes_eow = next.is_some_and(|nx| {
                            nx.cls == Class::Space
                                && bytes[nx.start] == b' '
                                && (nx.end - nx.start < 2 || bytes[nx.start + 1] != b' ')
                        });
                        if takes_bow {
                            fc.pending_space = false;
                            fc.flush_tiler();
                        } else {
                            fc.flush_pending_space();
                        }
                        let next_isolates = takes_eow
                            || match next {
                                None => true,
                                Some(nx) => match nx.cls {
                                    Class::Wordy => body != b"'",
                                    Class::Digit => true,
                                    Class::Space => matches!(bytes[nx.start], b' ' | b'\t'),
                                    _ => false,
                                },
                            };
                        if fc.tiler_is_empty() && next_isolates {
                            fc.total += vocab.tile_ascii_punct(body, takes_bow, takes_eow);
                        } else {
                            if takes_bow {
                                fc.push_tiler(&[BOW]);
                            }
                            fc.push_tiler(body);
                            if takes_eow {
                                fc.push_tiler(&[EOW]);
                                fc.flush_tiler();
                            }
                        }
                        fc.last_was_eow = takes_eow;
                    }
                    Class::Hard | Class::StrayMark => {
                        fc.flush_pending_space();
                        fc.push_tiler(body);
                        fc.last_was_eow = false;
                    }
                }
                let Some(n) = next else {
                    break;
                };
                prev2 = prev;
                prev = Some(cur);
                cur = n;
                next = next_ascii_run(bytes, cur.end);
            }
            return fc.finish();
        }

        let mut runs = Runs::new(s);
        let Some(first) = runs.next() else {
            return u64::from(p.frame_bow);
        };
        let borders_space = |neighbor: Option<&Run>, side: isize| -> bool {
            let Some(r) = neighbor else {
                return side < 0 && p.frame_bow;
            };
            if r.cls != Class::Space {
                return false;
            }
            if side < 0 {
                bytes[r.end - 1] == b' '
            } else {
                bytes[r.start] == b' ' && (r.end - r.start < 2 || bytes[r.start + 1] != b' ')
            }
        };

        let (mut prev2, mut prev): (Option<Run>, Option<Run>) = (None, None);
        let mut cur = first;
        let mut next = runs.next();

        let head_quote = opens_word(s, &cur, next.as_ref());
        let first_body = &s[cur.start..cur.end];
        let has_own_bow = !head_quote
            && (matches!(cur.cls, Class::Wordy | Class::Punct | Class::StrayMark)
                || hard_bow(first_body)
                || (matches!(cur.cls, Class::Digit | Class::Hard) && digit_bow(first_body))
                || (cur.cls == Class::Space && bytes[cur.start] == b' '));
        if !has_own_bow && p.frame_bow {
            if head_quote {
                fc.total += 1;
            } else {
                fc.push_tiler(&[BOW]);
            }
        }

        loop {
            let r = &cur;
            let body = &s[r.start..r.end];
            match r.cls {
                Class::Wordy => {
                    let fused = prev.is_some_and(|left| left.cls == Class::StrayMark);
                    let is_contraction =
                        !fused && contraction_seam(s, r, prev.as_ref(), prev2.as_ref());
                    if !fused && !is_contraction {
                        fc.pending_space = false;
                        fc.flush_tiler();
                        if body.is_ascii() {
                            let b = body.as_bytes();
                            if p.allcaps_min == vocab.allcaps_min && vocab.is_single_ascii_word(b) {
                                fc.total += 1;
                            } else {
                                let cost = if let Some(c) = cache.as_deref_mut() {
                                    c.count(b, || vocab.tile_ascii_word(body, p.allcaps_min))
                                } else {
                                    vocab.tile_ascii_word(body, p.allcaps_min)
                                };
                                fc.total += cost;
                            }
                        } else {
                            let form = case_form(body, p.allcaps_min, false);
                            let tiler = fc.ensure_tiler();
                            match form {
                                CaseForm::Shift | CaseForm::ShiftKeepExceptional => {
                                    tiler.push(&[SHIFT, BOW]);
                                }
                                CaseForm::Caps => tiler.push(&[CAPS, BOW]),
                                CaseForm::Literal => tiler.push(&[BOW]),
                            }
                            push_case_body_tiler(tiler, body, &form);
                            tiler.push(&[EOW]);
                            fc.flush_tiler();
                        }
                    } else {
                        fc.flush_pending_space();
                        if body.is_ascii() && is_contraction {
                            fc.push_tiler(body.as_bytes());
                            fc.push_tiler(&[EOW]);
                            fc.flush_tiler();
                        } else {
                            let form = case_form(body, p.allcaps_min, fused);
                            let tiler = fc.ensure_tiler();
                            match form {
                                CaseForm::Shift | CaseForm::ShiftKeepExceptional => {
                                    tiler.push(&[SHIFT]);
                                }
                                CaseForm::Caps => tiler.push(&[CAPS]),
                                CaseForm::Literal => {}
                            }
                            push_case_body_tiler(tiler, body, &form);
                            tiler.push(&[EOW]);
                            fc.flush_tiler();
                        }
                    }
                    fc.last_was_eow = true;
                }
                Class::StrayMark => {
                    fc.pending_space = false;
                    fc.flush_tiler();
                    fc.push_tiler(&[BOW]);
                    fc.push_tiler(body.as_bytes());
                    if !next.is_some_and(|n| n.cls == Class::Wordy) {
                        fc.push_tiler(&[EOW]);
                        fc.flush_tiler();
                        fc.last_was_eow = true;
                    } else {
                        fc.last_was_eow = false;
                    }
                }
                _ if r.cls == Class::Punct || hard_bow(body) || hard_eow(body) => {
                    let takes_bow = borders_space(prev.as_ref(), -1)
                        && !opens_word(s, r, next.as_ref())
                        && (r.cls == Class::Punct || hard_bow(body));
                    let takes_eow = borders_space(next.as_ref(), 1)
                        && (r.cls == Class::Punct || hard_eow(body));
                    if takes_bow {
                        fc.pending_space = false;
                        fc.flush_tiler();
                    } else {
                        fc.flush_pending_space();
                    }
                    let b = body.as_bytes();
                    let next_isolates = r.cls == Class::Punct
                        && body.is_ascii()
                        && (takes_eow
                            || match next {
                                None => true,
                                Some(nx) => match nx.cls {
                                    Class::Wordy => b != b"'",
                                    Class::Digit => s[nx.start..nx.end].is_ascii(),
                                    Class::Space => matches!(bytes[nx.start], b' ' | b'\t'),
                                    _ => false,
                                },
                            });
                    if fc.tiler_is_empty() && next_isolates {
                        fc.total += vocab.tile_ascii_punct(b, takes_bow, takes_eow);
                    } else {
                        if takes_bow {
                            fc.push_tiler(&[BOW]);
                        }
                        fc.push_tiler(b);
                        if takes_eow {
                            fc.push_tiler(&[EOW]);
                            fc.flush_tiler();
                        }
                    }
                    fc.last_was_eow = takes_eow;
                }
                Class::Digit | Class::Hard if is_digit_run(body) => {
                    if r.cls == Class::Digit && body.is_ascii() {
                        fc.flush_pending_space();
                        fc.flush_tiler();
                        fc.total += body.len().div_ceil(3) as u64;
                        fc.last_was_eow = false;
                    } else {
                        let takes_bow = digit_bow(body) && borders_space(prev.as_ref(), -1);
                        let takes_eow = digit_eow(body) && borders_space(next.as_ref(), 1);
                        if takes_bow {
                            fc.pending_space = false;
                            fc.flush_tiler();
                            fc.push_tiler(&[BOW]);
                        } else {
                            fc.flush_pending_space();
                        }
                        fc.push_tiler(body.as_bytes());
                        if takes_eow {
                            fc.push_tiler(&[EOW]);
                            fc.flush_tiler();
                        }
                        fc.last_was_eow = takes_eow;
                    }
                }
                Class::Space => {
                    fc.push_space_run(body.as_bytes());
                }
                _ => {
                    fc.flush_pending_space();
                    fc.push_tiler(body.as_bytes());
                    fc.last_was_eow = false;
                }
            }
            let Some(n) = next else {
                break;
            };
            prev2 = prev;
            prev = Some(cur);
            cur = n;
            next = runs.next();
        }
        fc.finish()
    })
}

#[cfg(test)]
mod tests {
    use super::{
        ASCII_CLASS, Class, classify, classify_nonascii, digit_border, digit_border_general,
        hard_kind, hard_kind_general, is_digit_run, is_digit_run_general, is_separator,
        is_separator_general, is_stray_mark, is_stray_mark_general, marks_like_punct,
        marks_like_punct_general,
    };

    /// Every ASCII shortcut has to answer exactly what the Unicode-table path
    /// answers. These decide run splitting and boundary markers, so one wrong
    /// answer silently changes counts for the most common input there is —
    /// and the shortcuts are justified by claims about Unicode data
    /// (no ASCII codepoint combines, ASCII has no gc=No/gc=Cf, …) that only an
    /// exhaustive comparison can hold to account.
    #[test]
    fn ascii_fast_paths_match_general() {
        for i in 0u8..128 {
            let c = char::from(i);
            let at = format!("ascii {i:#04x}");
            assert_eq!(ASCII_CLASS[i as usize], classify_nonascii(c), "class {at}");
            assert_eq!(is_separator(c), is_separator_general(c), "separator {at}");
            assert_eq!(
                is_stray_mark(c),
                is_stray_mark_general(c),
                "stray mark {at}"
            );
            assert_eq!(
                digit_border(c),
                digit_border_general(c),
                "digit border {at}"
            );
            assert_eq!(
                marks_like_punct(c),
                marks_like_punct_general(c),
                "punct-like {at}"
            );
            let body = c.to_string();
            assert_eq!(
                is_digit_run(&body),
                is_digit_run_general(&body),
                "digit run {at}"
            );
        }
        // The ASCII digit-run shortcut also has to agree on runs, not just on
        // single characters: uniform, mixed, and empty.
        for body in [
            "",
            "0",
            "12",
            "123456789",
            "1a",
            "a1",
            "1 2",
            "٣",
            "1٣",
            "½",
            "12½",
        ] {
            assert_eq!(
                is_digit_run(body),
                is_digit_run_general(body),
                "digit run {body:?}"
            );
        }
    }

    /// PUNCT is the class `marks_like_punct` mirrors on ASCII; if that ever
    /// stops holding, the shortcut above is reading the wrong table.
    #[test]
    fn ascii_punct_class_is_punct_like() {
        for i in 0u8..128 {
            let c = char::from(i);
            assert_eq!(
                ASCII_CLASS[i as usize] == Class::Punct,
                marks_like_punct_general(c),
                "ascii {i:#04x}"
            );
        }
    }

    /// The ideograph shortcut answers for ~38 k codepoints without a Unicode
    /// lookup; if any of them is not gc=Lo in the vendored tables (an
    /// unassigned hole, a future reassignment), the shortcut would silently
    /// mark borders differently, so every codepoint in the ranges is compared.
    #[test]
    fn ideograph_shortcut_matches_general() {
        let ranges = [0x3400u32..=0x4dbf, 0x4e00..=0x9fff, 0xac00..=0xd7a3];
        let mut checked = 0usize;
        for cp in ranges.into_iter().flatten() {
            let c = char::from_u32(cp).expect("ideograph ranges hold no surrogate");
            assert_eq!(classify(c), classify_nonascii(c), "class {cp:#06x}");
            assert_eq!(
                marks_like_punct(c),
                marks_like_punct_general(c),
                "punct-like {cp:#06x}"
            );
            assert_eq!(hard_kind(c), hard_kind_general(c), "hard kind {cp:#06x}");
            checked += 1;
        }
        assert_eq!(
            checked,
            0x4dbf - 0x3400 + 0x9fff - 0x4e00 + 0xd7a3 - 0xac00 + 3
        );
    }
}
