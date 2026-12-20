// A bounded addition is meaningful only for an entire new message.
impl Replay {
    fn capped<const CAP: usize, const WIDTH: usize>(&self, table: Pair128<'_>) {
        use light::v3::append::Rolling;
        self.serve(
            || Rolling::<'_, 2, CAP, WIDTH>::resume(table, "", 0).unwrap(),
            |s, _, chunk, known| {
                if let Some(count) = known {
                    *s = Rolling::resume(table, chunk, count).unwrap();
                    count
                } else {
                    s.push(chunk).unwrap()
                }
            },
        )
    }
}
