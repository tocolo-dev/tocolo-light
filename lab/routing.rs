//! Choose a pre-resolved family. Keep the same work per call for both orders.
use std::cell::Cell;

pub fn selector<'a, M>(
    order: &str,
    requests: usize,
    models: &'a [M],
) -> impl Fn() -> &'a M + use<'a, M> {
    assert!(requests.is_multiple_of(models.len()));
    let ids: Vec<_> = (0..requests)
        .map(|i| match order {
            "grouped" => i / (requests / models.len()),
            "rotating" => i % models.len(),
            _ => panic!("Unknown order"),
        })
        .collect();
    let pos = Cell::new(0usize);
    move || {
        let i = pos.get();
        pos.set(if i + 1 == requests { 0 } else { i + 1 });
        &models[ids[i]]
    }
}
