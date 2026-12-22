use crate::search::{Params, keys, search_exact};

/// Finds pairs `(i, j, shared)` of rows with `i + near <= j` that share at least `least` set bits.
///
/// `rows` holds rows of 256 bytes. The search is approximate: it may miss a few pairs (at most 1%
/// on the evaluation data), but every pair it returns is correct, exact and listed once.
pub fn join(rows: &[u8], least: u32, near: u32, threads: usize) -> Vec<(u32, u32, u32)> {
    let p = Params { bits: 2048, tables: 200, hashes: 4, votes: 2, near, seed: 117649, threads };
    let found = search_exact(rows, &keys(rows, &p), least, &p);
    let mut pairs = Vec::with_capacity(found.pairs as usize);
    for record in &found.records {
        let mut at = 0;
        while at < record.len() {
            let size = record[at + 1] as usize;
            pairs.extend(record[at + 2..at + 2 + size].chunks_exact(2).map(|pair| (record[at], pair[0], pair[1])));
            at += 2 + size;
        }
    }
    pairs
}
