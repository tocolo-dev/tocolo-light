// Calls made by the public crate consumer. See linked.py for the replay harness.
impl Replay {
    fn linked(&self, table: Pair128<'_>, mode: &str) {
        self.serve(
            || table.stream(),
            |s, _, chunk, known| {
                if let Some(count) = known
                    && mode != "scan"
                {
                    let seed = if mode == "auto" {
                        table.tokens(chunk)
                    } else {
                        count
                    };
                    *s = table.resume(chunk, seed).unwrap();
                    seed
                } else {
                    s.push(chunk).unwrap()
                }
            },
        )
    }
}

#[test]
fn state_size() {
    use light::v3::experimental::Pair128Stream;
    println!("Pair128 = {} B", size_of::<Pair128<'_>>());
    println!("Pair128Stream = {} B", size_of::<Pair128Stream<'_>>());
}
