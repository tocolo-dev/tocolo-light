//! Compare adjacent tags, replicated tags and shorter vector reductions.
//! rows_benchmark.py appends the unchanged edge and sampling code from columns.rs.
use super::{Mode, Run, offset, runs};
use crate::Family;

const TRI: usize = 1 << 24;
const FOUR: usize = 1 << 20;
const SIX: usize = 1 << 21;

/// W bytes per correction row. The first N are signed deltas, followed by
/// one shared tag (or one copy per delta when DUP is selected).
pub struct Rows<'a, const N: usize, const W: usize, const DUP: bool, const NARROW: bool> {
    families: [Family; N],
    tri: &'a [[u8; N]; TRI],
    four: &'a [[u8; N]; FOUR],
    rows: &'a [[u8; W]; SIX],
}

impl<'a, const N: usize, const W: usize, const DUP: bool, const NARROW: bool>
    Rows<'a, N, W, DUP, NARROW>
{
    /// Borrow verified transposed rates and corrections in the same family order.
    pub fn new(families: [Family; N], main: &'a [u8], data: &'a [u8]) -> Self {
        const {
            assert!(N > 0 && N <= 32);
            assert!(W > N && (!DUP || W >= N * 2));
        }
        let (tri, four) = main.split_at(TRI * N);
        assert_eq!(four.len(), FOUR * N);
        assert_eq!(data.len(), SIX * W);
        Self {
            families,
            tri: tri.as_chunks::<N>().0.try_into().unwrap(),
            four: four.as_chunks::<N>().0.try_into().unwrap(),
            rows: data.as_chunks::<W>().0.try_into().unwrap(),
        }
    }

    #[inline(always)]
    fn values(&self, x: u64) -> [i16; N] {
        let center = (x >> 8) as u32;
        let key = center.wrapping_mul(0x9e37_79b9) >> 12;
        let h = (x & 0x0000_ffff_ffff_ffff).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let base = &self.tri[center as usize & (TRI - 1)];
        let delta = &self.four[key as usize];
        let row = &self.rows[(h >> 43) as usize];
        let tag = (h >> 35) as u8;
        core::array::from_fn(|j| {
            let stamp = row[if DUP { N + j } else { N }];
            let mask = -i16::from(stamp == tag);
            i16::from(base[j]) - 64
                + i16::from(delta[j] as i8) * 2
                + (i16::from(row[j] as i8) & mask)
        })
    }

    #[inline(always)]
    fn add<const DEEP: bool>(&self, x: u64, acc: &mut [i32; N]) {
        const { assert!(DEEP) }
        let v = self.values(x);
        for j in 0..N {
            acc[j] += i32::from(v[j]);
        }
    }

    /// A pair value is in [-448, 572]. At most 32 pairs are accumulated
    /// before widening, even for one long unsampled section.
    #[inline(always)]
    fn section<const DEEP: bool, const U: usize>(&self, mut b: &[u8], acc: &mut [i32; N]) {
        const { assert!(DEEP && matches!(U, 1 | 4)) }
        if !NARROW {
            while b.len() >= 2 * U + 6 {
                for j in 0..U {
                    let i = 2 * j;
                    let x = u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
                    self.add::<DEEP>(x, acc);
                }
                b = &b[2 * U..];
            }
            while let Some(raw) = b.first_chunk::<8>() {
                self.add::<DEEP>(u64::from_le_bytes(*raw), acc);
                b = &b[2..];
            }
            return;
        }
        while b.len() >= 8 {
            let size = (b.len() - 6).min(64) & !1;
            let mut part = &b[..size + 6];
            let mut sum = [0i16; N];
            while let Some(raw) = part.first_chunk::<8>() {
                let v = self.values(u64::from_le_bytes(*raw));
                for j in 0..N {
                    sum[j] += v[j];
                }
                part = &part[2..];
            }
            for j in 0..N {
                acc[j] += i32::from(sum[j]);
            }
            b = &b[size..];
        }
    }

    // The assembly script places the original edges and tokens methods here.
}
