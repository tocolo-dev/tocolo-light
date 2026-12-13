//! Visible bounds for simple Responses documents. We only inspect the page
//! stream and resource dictionaries. Never render a page or expand an image.
use super::{Rect, inherited, points};
use lopdf::{Document, Object, ObjectId, content::Operation};

pub(crate) enum Drawing {
    None,
    FullImage(u64, u64),
    PartialImage(u64, u64),
    MixedPaths(Option<(u64, u64)>),
    Decoration,
    Other,
}

impl Rect {
    fn expand(self, margin: i64) -> Self {
        Self {
            left: self.left - margin,
            bottom: self.bottom - margin,
            right: self.right + margin,
            top: self.top + margin,
        }
    }

    fn include(&mut self, other: Self) {
        self.left = self.left.min(other.left);
        self.bottom = self.bottom.min(other.bottom);
        self.right = self.right.max(other.right);
        self.top = self.top.max(other.top);
    }

    fn clipped(self, page: Self) -> Self {
        Self {
            left: self.left.max(page.left),
            bottom: self.bottom.max(page.bottom),
            right: self.right.min(page.right),
            top: self.top.min(page.top),
        }
    }
}

fn image_resource(doc: &Document, page: ObjectId, args: &[Object]) -> Option<()> {
    let [name] = args else { return None };
    let resources = inherited(doc, page, b"Resources")?.as_dict().ok()?;
    let objects = resources.get_deref(b"XObject", doc).ok()?.as_dict().ok()?;
    let image = objects
        .get_deref(name.as_name().ok()?, doc)
        .ok()?
        .as_stream()
        .ok()?;
    (image.dict.get(b"Subtype").ok()?.as_name().ok()? == b"Image").then_some(())
}

fn matrix(args: &[Object]) -> Option<Rect> {
    let [a, b, c, d, e, f] = args else {
        return None;
    };
    if b.as_float_f64().ok()? != 0. || c.as_float_f64().ok()? != 0. {
        return None;
    }
    let (left, bottom) = (points(e)?, points(f)?);
    let rect = Rect {
        left,
        bottom,
        right: left + points(a)?,
        top: bottom + points(d)?,
    };
    rect.size()?;
    Some(rect)
}

// Only one transform is eligible. A depth marker is enough to restore it
// without allocating a graphics stack for deeply nested save operators.
#[derive(Default)]
pub(super) struct Layout {
    depth: usize,
    transform: Option<(usize, Rect)>,
    transforms: usize,
    image: Option<Rect>,
    other: bool,
    clip: Option<(usize, Option<Rect>)>,
    path: Path,
    fills: usize,
    strokes: usize,
    boxes: Option<Rect>,
    line_width: Option<i64>,
    caption: Caption,
    complex: bool,
}

// Recognize one rectangle per fill and one segment per stroke. Other
// paths fall back instead of supplying misleading figure dimensions.
#[derive(Default)]
enum Path {
    #[default]
    Empty,
    Box(Rect),
    Start(i64, i64),
    Line(Rect),
    Complex,
}

// We can estimate the extent of a single horizontal label. Shaped text,
// multiple lines and general text transforms require a renderer.
#[derive(Default)]
struct Caption {
    position: Option<(i64, i64)>,
    size: Option<i64>,
    shown: usize,
}

impl Caption {
    fn include(&self, bounds: &mut Rect, text: &str) -> Option<()> {
        if self.shown == 0 && text.is_empty() {
            return Some(());
        }
        let (left, y) = self.position?;
        let size = self.size?;
        if self.shown != 1
            || text.is_empty()
            || !text.is_ascii()
            || text.len() > 4096
            || !(1..=1_000_000).contains(&size)
        {
            return None;
        }
        // Approximate a glyph by half an em and an ascender by 0.7 em.
        bounds.include(Rect {
            left,
            bottom: y - size / 4,
            right: left + size * text.len() as i64 / 2,
            top: y + size * 7 / 10,
        });
        Some(())
    }
}

impl Layout {
    pub(super) fn observe(&mut self, doc: &Document, page: ObjectId, op: &Operation) {
        if self.other {
            return;
        }
        let args = op.operands.as_slice();
        match op.operator.as_str() {
            "q" => self.depth += 1,
            "cm" => {
                self.transforms += 1;
                self.transform = matrix(args).map(|r| (self.depth, r));
            }
            "Q" => {
                if self.transform.is_some_and(|(depth, _)| depth == self.depth) {
                    self.transform = None;
                }
                if self.image.is_none() && self.clip.is_some_and(|(depth, _)| depth == self.depth) {
                    self.clip = None;
                }
                self.depth = self.depth.saturating_sub(1);
            }
            "Do" => {
                self.image = if self.image.is_none()
                    && self.transforms == 1
                    && image_resource(doc, page, args).is_some()
                {
                    self.transform.map(|(_, r)| r)
                } else {
                    None
                };
                self.other = self.image.is_none();
            }
            "BI" | "sh" => self.other = true,
            "W" | "W*" => {
                // A later clip cannot affect an already painted image.
                if self.image.is_none() {
                    self.clip = Some(match (&self.path, self.clip) {
                        (Path::Box(rect), None) if self.transforms == 0 => {
                            (self.depth, Some(*rect))
                        }
                        (_, Some((depth, _))) => (depth, None),
                        _ => (self.depth, None),
                    });
                }
            }
            "n" => self.path = Path::Empty,
            "f" | "f*" | "F" => {
                self.fills += 1;
                if let Path::Box(rect) = std::mem::take(&mut self.path) {
                    self.boxes.get_or_insert(rect).include(rect);
                } else {
                    self.complex = true;
                }
            }
            "S" | "s" => {
                self.strokes += 1;
                let width = self.line_width.unwrap_or(1000);
                if let Path::Line(line) = std::mem::take(&mut self.path)
                    && (0..=100_000).contains(&width)
                {
                    // Approximate stroke extent using the width at paint time.
                    let rect = line.expand(width * 2);
                    self.boxes.get_or_insert(rect).include(rect);
                } else {
                    self.complex = true;
                }
            }
            "B" | "B*" | "b" | "b*" => {
                self.fills += 1;
                self.strokes += 1;
                self.path = Path::Empty;
                self.complex = true;
            }
            _ => {
                if !self.complex {
                    if self.bounds(op).is_none() {
                        self.complex = true;
                        self.path = Path::Complex;
                    }
                } else {
                    self.path = Path::Complex;
                }
            }
        }
    }

    fn bounds(&mut self, op: &Operation) -> Option<()> {
        match (op.operator.as_str(), op.operands.as_slice()) {
            ("Tf", [_, s]) if self.caption.shown == 0 => self.caption.size = Some(points(s)?),
            ("Td" | "TD", [x, y]) if self.caption.position.is_none() && self.caption.shown == 0 => {
                self.caption.position = Some((points(x)?, points(y)?));
            }
            ("Tm", args) if self.caption.position.is_none() && self.caption.shown == 0 => {
                let pos = matrix(args)?;
                if pos.size()? != (1000, 1000) {
                    return None;
                }
                self.caption.position = Some((pos.left, pos.bottom));
            }
            ("Tj", [_]) if self.transform.is_none() => self.caption.shown += 1,
            ("w", [w]) if self.line_width.is_none() => self.line_width = Some(points(w)?),
            ("re", [x, y, w, h]) if matches!(self.path, Path::Empty) => {
                let (left, bottom) = (points(x)?, points(y)?);
                let rect = Rect {
                    left,
                    bottom,
                    right: left + points(w)?,
                    top: bottom + points(h)?,
                };
                rect.size()?;
                self.path = Path::Box(rect);
            }
            ("m", [x, y]) if matches!(self.path, Path::Empty) => {
                self.path = Path::Start(points(x)?, points(y)?);
            }
            ("l", [x, y]) => {
                let Path::Start(left, bottom) = self.path else {
                    return None;
                };
                let (x, y) = (points(x)?, points(y)?);
                self.path = Path::Line(Rect {
                    left: left.min(x),
                    bottom: bottom.min(y),
                    right: left.max(x),
                    top: bottom.max(y),
                });
            }
            ("BT" | "ET" | "rg" | "RG" | "g" | "G" | "k" | "K" | "h", _) => {}
            _ => return None,
        }
        Some(())
    }

    fn figure(&self, mut bounds: Rect, page: Rect, text: &str) -> Option<(u64, u64)> {
        if self.complex {
            return None;
        }
        bounds.clipped(page).size()?;
        self.caption.include(&mut bounds, text.trim())?;
        // Counts follow the visible content with about ten points of
        // padding on each side, clipped at the physical page edges.
        bounds.expand(10_000).clipped(page).size()
    }

    pub(super) fn drawing(self, doc: &Document, id: ObjectId, text: &str) -> Drawing {
        if self.other {
            return Drawing::Other;
        }
        if let Some(image) = self.image {
            let Some(page) = Rect::visible(doc, id) else {
                return Drawing::Other;
            };
            let Some((w, h)) = page.size() else {
                return Drawing::Other;
            };
            if let Some((_, clip)) = self.clip
                && clip.and_then(|c| c.clipped(page).size()) != Some((w, h))
            {
                return Drawing::Other;
            }
            if image.clipped(page).size() == Some((w, h)) {
                return Drawing::FullImage(w, h);
            }
            if self.transforms == 1
                && self.strokes == 0
                && self.fills == 0
                && let Some((w, h)) = self.figure(image, page, text)
            {
                return Drawing::PartialImage(w, h);
            }
            return Drawing::Other;
        }
        if self.fills > 0 && self.strokes > 0 {
            // A solitary filled rectangle with a straight line behaved
            // like an unillustrated page. Extra bars changed that result.
            let simple = self.transforms == 0 && !self.complex && self.clip.is_none();
            if simple && self.fills == 1 && self.strokes == 1 && self.caption.shown == 0 {
                return Drawing::Decoration;
            }
            let size = if simple && self.fills >= 2 {
                self.boxes
                    .and_then(|bounds| self.figure(bounds, Rect::visible(doc, id)?, text))
            } else {
                None
            };
            return Drawing::MixedPaths(size);
        }
        Drawing::None
    }
}
