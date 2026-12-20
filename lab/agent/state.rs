//! Private append-only prototype. No run heuristic, thinning or per-delta rounding.
use super::{experimental::Pair128, segmented::SegmentScores};

/// STEP 1 averages both alignments. STEP 2 uses one score per byte pair.
#[derive(Clone, Copy)]
pub struct Rolling<'a, const STEP: usize> {
    table: Pair128<'a>,
    units: i128,
    len: usize,
    tail: [u8; 3],
}

fn suffix(bytes: &[u8], previous: [u8; 3]) -> [u8; 3] {
    match bytes {
        [.., a, b, c] => [*a, *b, *c],
        [a, b] => [previous[2], *a, *b],
        [a] => [previous[1], previous[2], *a],
        [] => previous,
    }
}

impl<'a, const STEP: usize> Rolling<'a, STEP> {
    const SCALE: i128 = if STEP == 1 { 128 } else { 64 };

    /// Start from a count of exactly this raw prefix for the same profile.
    /// Only the length and last three bytes of the prefix are read.
    pub fn resume(table: Pair128<'a>, prefix: &str, tokens: u64) -> Option<Self> {
        const { assert!(STEP == 1 || STEP == 2) };
        if prefix.is_empty() != (tokens == 0) || tokens > prefix.len() as u64 {
            return None;
        }
        Some(Self {
            table,
            units: i128::from(tokens) * Self::SCALE,
            len: prefix.len(),
            tail: suffix(prefix.as_bytes(), [255; 3]),
        })
    }

    pub fn tokens(&self) -> u64 {
        if self.len == 0 {
            return 0;
        }
        ((self.units + Self::SCALE / 2) / Self::SCALE).clamp(1, self.len as i128) as u64
    }

    /// Difference between two unrounded whole-prefix scores. Only centers at
    /// the last two old byte positions can see beyond the old right boundary.
    fn difference(&self, b: &[u8]) -> i128 {
        let point = |w: u32| self.table.point(u64::from(w) << 8) - 64;
        let mut edge = [255; 12];
        edge[..3].copy_from_slice(&self.tail);
        let mut sum = i64::from(STEP == 1 && self.len == 0) * 64;
        let offset = self.len % STEP;
        let first = offset.max(2usize.saturating_sub(self.len));
        // Index i here is relative to the center at self.len - 2. The
        // first window includes the preceding byte, at self.len - 3.
        for i in (first..2).step_by(STEP) {
            sum -= point(u32::from_le_bytes(edge[i..i + 4].try_into().unwrap()));
        }
        let n = b.len().min(7);
        edge[3..3 + n].copy_from_slice(&b[..n]);
        let stop = if b.len() < 8 { n + 2 } else { 4 };
        for i in (first..stop).step_by(STEP) {
            sum += point(u32::from_le_bytes(edge[i..i + 4].try_into().unwrap()));
        }
        if b.len() < 8 {
            return i128::from(sum);
        }

        // The shared loop starts at local center 2. Advance by an even
        // multiple on very large inputs so its i64 subtotal cannot overflow.
        let mut total = i128::from(sum);
        let mut body = &b[offset..];
        const BLOCK: usize = 1 << 28;
        while body.len() >= BLOCK + 7 {
            total += i128::from(self.table.section::<STEP>(&body[..BLOCK + 7]));
            body = &body[BLOCK..];
        }
        total += i128::from(self.table.section::<STEP>(body));
        let covered = body.len().saturating_sub(7).div_ceil(STEP) * STEP;
        let remain = body.len() - covered - 2;
        let end = u64::from_le_bytes(*b.last_chunk::<8>().unwrap());
        for j in (0..remain).step_by(STEP) {
            // Shift in 0xff sentinel bytes beyond the true end.
            let word = !(!end >> ((7 - remain + j) * 8));
            total += i128::from(point(word as u32));
        }
        total
    }

    /// Return the updated estimate. Overflow leaves the state unchanged.
    pub fn push(&mut self, chunk: &str) -> Option<u64> {
        if !chunk.is_empty() {
            let len = self.len.checked_add(chunk.len())?;
            self.units += self.difference(chunk.as_bytes());
            self.tail = suffix(chunk.as_bytes(), self.tail);
            self.len = len;
        }
        Some(self.tokens())
    }
}
