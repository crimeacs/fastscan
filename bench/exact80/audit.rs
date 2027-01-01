// Audit canonical ID pairs from an existing run. No dependence on join internals.
fn counts(a: &[u8; 256], b: &[u8; 256]) -> bool {
    let (mut common, mut either) = (0u32, 0u32);
    for (&x, &y) in a.iter().zip(b) {
        common += (x & y).count_ones();
        either += (x | y).count_ones();
    }
    common > 0 && 5 * common >= 4 * either
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let raw = std::fs::read(&args[1]).unwrap();
    let (rows, tail) = raw.as_chunks::<256>();
    assert!(tail.is_empty());
    let data = std::fs::read(&args[2]).unwrap();
    let (chunks, tail) = data.as_chunks::<8>();
    assert!(tail.is_empty());
    let pairs: Vec<_> = chunks
        .iter()
        .map(|p| {
            let i = u32::from_le_bytes(p[..4].try_into().unwrap());
            let j = u32::from_le_bytes(p[4..].try_into().unwrap());
            assert!(i < j && counts(&rows[i as usize], &rows[j as usize]));
            (i, j)
        })
        .collect();
    assert!(pairs.windows(2).all(|p| p[0] < p[1]));
    let initial = args
        .get(3)
        .map_or(1738753u64, |s| s.parse().expect("integer audit seed"));
    let mut seed = initial;
    let mut picks = std::collections::BTreeSet::new();
    while picks.len() < 1024.min(rows.len()) {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        picks.insert((seed >> 32) as usize % rows.len());
    }
    let picks: Vec<_> = picks.into_iter().collect();
    let hits = fastscan::par::jobs(
        picks.len(),
        6,
        || (),
        |_, k| {
            let i = picks[k];
            let mut n = 0usize;
            for (j, r) in rows.iter().enumerate() {
                if i != j && counts(&rows[i], r) {
                    assert!(
                        pairs
                            .binary_search(&(i.min(j) as u32, i.max(j) as u32))
                            .is_ok()
                    );
                    n += 1;
                }
            }
            n
        },
    );
    println!(
        "rows={} verified={} queries={} directed_hits={} seed={initial}",
        rows.len(),
        pairs.len(),
        hits.len(),
        hits.iter().sum::<usize>()
    );
}
