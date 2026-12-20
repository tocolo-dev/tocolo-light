//! Same locations and table scores. Change the arrival order of sparse reads.
use super::segmented::SegmentScores;

type Block = [u8; 38];
const GROUP: usize = 16;

#[inline(always)]
fn word(b: &Block, at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

#[inline(always)]
pub(super) fn scan<'a, const WAY: u8>(
    score: &(impl SegmentScores + ?Sized),
    count: usize,
    chunk: impl Fn(usize) -> &'a [u8],
) -> i64 {
    // For Pair128, word k supplies two scores, each biased by +64.
    let pair = |w| score.point(w) + score.point(w >> 16);
    let block = |i| -> &Block { chunk(i).try_into().unwrap() };
    let mut sum = 0;
    debug_assert!(count.is_multiple_of(GROUP));
    if WAY == 4 {
        // Keep a rolling queue. Consume the oldest block as we read another.
        let mut rows: [Block; GROUP] = core::array::from_fn(|i| *block(i));
        for i in GROUP..count {
            let old = core::mem::replace(&mut rows[i % GROUP], *block(i));
            sum += score.section::<2>(&old);
        }
        for row in &rows {
            sum += score.section::<2>(row);
        }
        return sum;
    }
    for start in (0..count).step_by(GROUP) {
        if WAY == 1 {
            // Stage one group on the stack, then use the original loop.
            let rows: [Block; GROUP] = core::array::from_fn(|j| *block(start + j));
            for row in &rows {
                sum += score.section::<2>(row);
            }
        } else if WAY == 2 {
            // Process the same offset across all blocks before moving on.
            let rows: [&Block; GROUP] = core::array::from_fn(|j| block(start + j));
            for lane in 0..8 {
                for row in rows {
                    sum += pair(word(row, lane * 4));
                }
            }
        } else {
            // Read both ends up front, covering a possible cache-line split.
            let rows: [(&Block, u64, u64); GROUP] = core::array::from_fn(|j| {
                let b = block(start + j);
                (b, word(b, 0), word(b, 28))
            });
            for (row, first, last) in rows {
                sum += pair(first) + pair(last);
                for lane in 1..7 {
                    sum += pair(word(row, lane * 4));
                }
            }
        }
    }
    if WAY == 1 {
        sum
    } else {
        sum - count as i64 * 16 * 64
    }
}
