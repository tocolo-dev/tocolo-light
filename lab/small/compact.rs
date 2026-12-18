// Each two-byte suffix points at a short row of possible predecessors.
// Rotating FF to zero keeps it next to ASCII and continuation bytes.
#[inline(always)]
fn slot(x: u32) -> usize {
    static ROWS: &[u8; 1 << 18] = include_bytes!("rows.bin");
    let row = ROWS.as_chunks::<4>().0[(x >> 8) as u16 as usize];
    u32::from_le_bytes(row) as usize + (x as u8).wrapping_add(1) as usize
}
