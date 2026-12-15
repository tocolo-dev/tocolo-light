//! Bounded text extraction in content-stream order for a single PDF page.
use super::{AxisAligned, Error, FontEncoding, cmap};

const MAX_TEXT_ARRAY_DEPTH: usize = 32;

// Inline ActualText replaces the marked text once, even for a nested
// sequence or a ligature drawn with several operations (ISO 32000-1, 14.9.4).
#[derive(Default)]
struct Replacement {
    depth: usize,
    text: Option<String>,
}

impl Replacement {
    fn observe(&mut self, op: &str, args: &[lopdf::Object]) {
        match (op, args) {
            ("EMC", _) => {
                self.depth = self.depth.saturating_sub(1);
                if self.depth == 0 {
                    self.text = None;
                }
            }
            _ if self.depth > 0 => self.depth += 1,
            ("BDC", [_, lopdf::Object::Dictionary(dict)]) => {
                // Bound temporary UTF-8 output as well as the final page. Each
                // byte of a PDFDocEncoding string expands to at most three bytes.
                if let Ok(value) = dict.get(b"ActualText")
                    && value
                        .as_str()
                        .is_ok_and(|s| s.len() <= cmap::MAX_PDF_EXTRACTED_BYTES / 3)
                    && let Ok(text) = lopdf::decode_text_string(value)
                {
                    self.text = Some(text);
                    self.depth = 1;
                }
            }
            _ => {}
        }
    }
}

#[derive(Default)]
pub(super) struct TextSpacing {
    adjustment: f64,
    origin: Option<AxisAligned>,
    // An ET newline may be provisional when a font or color changes mid-word.
    ended_at: Option<(AxisAligned, f64)>,
    run_bytes: usize,
    pub(super) missing_text: bool,
    char_spacing: f64,
    font_size: f64,
    replacement: Replacement,
}

impl TextSpacing {
    pub(super) fn observe(
        &mut self,
        op: &str,
        operands: &[lopdf::Object],
        out: &mut String,
        max_len: usize,
    ) -> Result<(), Error> {
        let moved = match (op, operands) {
            ("BDC" | "BMC" | "EMC", _) => {
                self.replacement.observe(op, operands);
                return Ok(());
            }
            ("Tf", [_, size]) => {
                self.font_size = size.as_float_f64().unwrap_or_default();
                return Ok(());
            }
            ("Tc", [spacing]) => {
                self.char_spacing = spacing.as_float_f64().unwrap_or_default();
                return Ok(());
            }
            ("BT", _) => {
                self.origin = Some(AxisAligned {
                    x: 0.0,
                    y: 0.0,
                    sx: 1.0,
                    sy: 1.0,
                });
                false
            }
            ("Tm", _) => {
                let previous = self.origin;
                self.origin = AxisAligned::matrix(operands);
                previous
                    .zip(self.origin)
                    .is_some_and(|(old, new)| (old.y - new.y).abs() > 0.001)
            }
            ("Td" | "TD", [x, y]) => {
                let delta = y.as_float_f64().unwrap_or_default();
                if let Some(origin) = &mut self.origin {
                    origin.y += delta * origin.sy;
                    origin.x += x.as_float_f64().unwrap_or_default() * origin.sx;
                }
                delta != 0.0
            }
            ("cm" | "q" | "Q", _) => {
                if op == "Q" {
                    self.char_spacing = 0.0;
                }
                self.ended_at = None;
                self.origin = None;
                return Ok(());
            }
            ("'" | "\"" | "T*", _) => {
                if let ("\"", [_, spacing, _]) = (op, operands) {
                    self.char_spacing = spacing.as_float_f64().unwrap_or_default();
                }
                self.ended_at = None;
                self.origin = None;
                true
            }
            ("ET", _) => {
                self.ended_at = None;
                true
            }
            _ => return Ok(()),
        };
        self.adjustment = 0.0;
        if moved && !out.is_empty() && !out.ends_with('\n') {
            if out.len() >= max_len {
                return Err(cmap::extracted_limit_error());
            }
            out.push('\n');
            if op == "ET" {
                // Reject jumps into another column. Allow an em per decoded byte
                // plus an em for tracking and glyphs wider than their nominal size.
                self.ended_at = self.origin.take().map(|m| {
                    (
                        m,
                        (self.run_bytes + 1) as f64 * (m.sx * self.font_size).abs(),
                    )
                });
            }
        }
        self.run_bytes = 0;
        Ok(())
    }

    // Negative character spacing (Tc) can offset part of a TJ movement.
    // Express both in thousandths of an em before inferring a word space.
    fn word_gap(&self) -> bool {
        let compensation = if self.font_size > 0.0 {
            1000.0 * self.char_spacing.min(0.0) / self.font_size
        } else {
            0.0
        };
        self.adjustment - compensation < -100.0
    }

    // A TJ array can contain part of a word or several words.
    // Keep the pending adjustment across adjacent TJ/Tj operations (ISO 32000-1,
    // 9.4.3, table 109). Empty strings and array boundaries don't move the pen.
    pub(super) fn collect(
        &mut self,
        out: &mut String,
        encoding: &FontEncoding<'_>,
        operands: &[lopdf::Object],
        max_len: usize,
        depth: usize,
    ) -> Result<(), Error> {
        if depth > MAX_TEXT_ARRAY_DEPTH {
            return Err(Error::Invalid(
                "PDF text array nesting exceeds maximum depth".into(),
            ));
        }
        for operand in operands {
            match operand {
                lopdf::Object::String(bytes, _) => {
                    let start = out.len();
                    if self.replacement.depth != 0 {
                        if let Some(value) = self.replacement.text.take() {
                            if value.len() > max_len.saturating_sub(start) {
                                return Err(cmap::extracted_limit_error());
                            }
                            out.push_str(&value);
                        }
                    } else {
                        self.missing_text |=
                            !bytes.is_empty() && matches!(encoding, FontEncoding::Unmapped);
                        encoding.write_to_string_bounded(bytes, out, max_len)?;
                    }
                    if out.len() == start {
                        continue;
                    }
                    self.run_bytes += out.len() - start;
                    if self
                        .ended_at
                        .take()
                        .zip(self.origin)
                        .is_some_and(|((old, width), new)| {
                            new.x > old.x
                                && new.x - old.x <= width
                                && (new.y - old.y).abs() <= 0.001
                        })
                    {
                        // Only ET can set ended_at, and only when it appended this newline.
                        out.remove(start - 1);
                    } else if self.word_gap()
                        && start != 0
                        && !out[..start].ends_with(char::is_whitespace)
                        && !out[start..].starts_with(char::is_whitespace)
                    {
                        if out.len() >= max_len {
                            return Err(cmap::extracted_limit_error());
                        }
                        out.insert(start, ' ');
                    }
                    self.adjustment = 0.0;
                }
                lopdf::Object::Array(arr) => {
                    self.collect(out, encoding, arr, max_len, depth + 1)?;
                }
                value => {
                    if let Ok(offset) = value.as_float_f64() {
                        self.adjustment += offset;
                    }
                }
            }
        }
        Ok(())
    }
}

// A token-count comparison alone can miss a spurious space.
#[cfg(all(test, feature = "bundled-openai"))]
#[test]
fn pdf_text_runs_follow_positioning_instead_of_array_boundaries() {
    use super::super::{Counter, Detail};
    let counter = Counter::new("gpt-4o", crate::Options::default()).unwrap();
    for (ops, expected) in [
        (
            "-0.0931 Tc /F1 1 Tf [(To) -111 (co) -111 (lo)] TJ",
            "Tocolo\n",
        ),
        ("-0.0931 Tc /F1 1 Tf [(foo) -220 (bar)] TJ", "foo bar\n"),
        (
            "1 0 0 1 12 20 Tm (foo) Tj ET BT 1 0 0 1 300 20 Tm /F1 12 Tf (bar) Tj",
            "foo\nbar\n",
        ),
        (
            "1 0 0 1 2 5 Tm (a) Tj ET BT /F1 12 Tf 1 0 0 1 8 5 Tm (b) Tj ET BT /F1 12 Tf 1 0 0 1 14 5 Tm (c) Tj",
            "abc\n",
        ),
        (
            "1 0 0 1 10 20 Tm (W) Tj ET BT 1 0 0 1 23 20 Tm /F1 12 Tf (ord) Tj",
            "Word\n",
        ),
        // Font and color changes can start a fresh text object mid-word.
        (
            "14 0 0 14 48 710 Tm (Hel) Tj ET 0.2 g BT 14 0 0 14 69 710 Tm /F1 1 Tf [(lo world)] TJ",
            "Hello world\n",
        ),
        (
            "14 0 0 14 48 710 Tm (foo) Tj ET BT 14 0 0 14 48 690 Tm /F1 1 Tf (bar) Tj",
            "foo\nbar\n",
        ),
        (
            "1 0 0 1 1 10 Tm (foo) Tj ET BT 1 0 0 1 1 10 Tm /F1 12 Tf (bar) Tj",
            "foo\nbar\n",
        ),
        (
            "1 0 0 1 1 10 Tm /Span << /ActualText <FEFF0066006F006F000A> >> BDC (X) Tj EMC ET BT 1 0 0 1 20 10 Tm /F1 12 Tf (bar) Tj",
            "foo\nbar\n",
        ),
        (
            "1 0 0 1 1 10 Tm (foo) Tj ET q 1 0 0 1 0 120 cm BT 1 0 0 1 20 10 Tm /F1 12 Tf (bar) Tj",
            "foo\nbar\n",
        ),
        (
            "(of) Tj /Span << /ActualText (fi) >> BDC (X) Tj EMC (ce) Tj",
            "office\n",
        ),
        (
            "/Span << /ActualText <FEFFD55C> >> BDC /Span BMC (a) Tj (b) Tj EMC EMC (ok) Tj",
            "한ok\n",
        ),
        (
            "(a) Tj /Span << /ActualText () >> BDC (b) Tj EMC (c) Tj",
            "ac\n",
        ),
        ("[(Hel)] TJ [(lo world)] TJ", "Hello world\n"),
        ("[(Hel)] TJ [] TJ () Tj (lo) Tj", "Hello\n"),
        ("(Hel) Tj [(lo)] TJ", "Hello\n"),
        ("[(Hel) -12] TJ [(lo) -200] TJ", "Hello\n"),
        ("[(Hello) -220] TJ [] TJ () Tj (world) Tj", "Hello world\n"),
        ("[(Hello)] TJ [-220.5 (world)] TJ", "Hello world\n"),
        ("[(Hello) -220] TJ [( world)] TJ", "Hello world\n"),
        ("[(Hello ) -220] TJ [( world)] TJ", "Hello  world\n"),
        ("[(Hel) -220] TJ [220 (lo)] TJ", "Hello\n"),
        ("[(Hello) -70] TJ [-60 (world)] TJ", "Hello world\n"),
        ("[(Hello) -220] TJ T* [(world)] TJ", "Hello\nworld\n"),
        ("[(Hello)] TJ (world) '", "Hello\nworld\n"),
        ("[(Hello)] TJ 0 0 (world) \"", "Hello\nworld\n"),
        ("[(Hello)] TJ 0 -14 Td [(world)] TJ", "Hello\nworld\n"),
        ("[(Hello)] TJ 0 -14 TD [(world)] TJ", "Hello\nworld\n"),
        (
            "1 0 0 1 24 80 Tm [(foo)] TJ 1 0 0 1 24 66 Tm [(bar)] TJ",
            "foo\nbar\n",
        ),
        (
            "1 0 0 1 24 80 Tm [(Hel)] TJ 1 0 0 1 42 80 Tm [(lo)] TJ",
            "Hello\n",
        ),
        ("24 80 Td [(Hel)] TJ 1 0 0 1 42 80 Tm [(lo)] TJ", "Hello\n"),
        (
            "24 80 Td [(Hello)] TJ 1 0 0 1 24 66 Tm [(world)] TJ",
            "Hello\nworld\n",
        ),
        (
            "[(Hello)] TJ ET BT /F1 12 Tf [(world)] TJ",
            "Hello\nworld\n",
        ),
    ] {
        let mut pdf =
            lopdf::Document::load_mem(include_bytes!("../../../tests/fixtures/two-pages.pdf"))
                .unwrap();
        let stream = format!("BT /F1 12 Tf 14 TL {ops} ET");
        pdf.change_page_content(pdf.get_pages()[&1], stream.into_bytes())
            .unwrap();
        let mut bytes = Vec::new();
        pdf.save_to(&mut bytes).unwrap();
        let mut pages = Vec::new();
        counter
            .inspect_pdf(&bytes, Detail::Auto, false, |page, _| {
                pages.push(page.clone())
            })
            .unwrap();
        assert_eq!(pages[0], expected, "{ops}");
    }
}
