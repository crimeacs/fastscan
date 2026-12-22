//! All pairs of rows with a high Jaccard similarity, for rows in any order and with any numbers of
//! ones, such as molecules. Unlike `join`, it cannot find pairs through their neighbours, so it uses
//! more tables.

use crate::par;
use crate::seeds::{self, Limits};
use crate::simd::{Fold, shared};

/// Up to this many rows, comparing all pairs is fast enough, and exact.
const FEW: usize = 4096;
/// Tables, if a wanted pair always had equal ranks.
const TABLES: f64 = 24.0;
/// Lanes suit rows with this part of the usual number of ones, because rows with few ones are entered
/// into fewer tables.
const SMALL: f64 = 0.85;
/// Rows with less than this part of the usual number of ones, times the similarity, are searched apart.
const PART: f64 = 0.7;
/// Standard deviations by which the first halves of two folds may differ more than half of the whole.
const SPREAD: f64 = 2.5;
/// Rows `i` per job of the last step.
const SPAN: usize = 1 << 10;

/// Limits that depend on the numbers of ones of both rows.
#[derive(Clone, Copy)]
struct Sized<'a> {
    ones: &'a [u32],
    /// Bits that may differ in a pair, per one in either row.
    part: f64,
    /// The largest number of ones that a partner may have, per one of a row.
    larger: f64,
}

impl Limits for Sized<'_> {
    #[inline(always)]
    fn half(&self, i: usize) -> u32 {
        let most = self.ones[i] as f64 * (1.0 + self.larger) * self.part;
        (most / 2.0 + SPREAD * most.sqrt() / 2.0) as u32
    }

    /// Folding never adds differences, so this drops no pair that is similar enough.
    #[inline(always)]
    fn most(&self, i: usize, j: usize) -> u32 {
        ((self.ones[i] + self.ones[j]) as f64 * self.part + 1e-6) as u32
    }

    #[inline(always)]
    fn equal(&self) -> u32 {
        4
    }
}

/// Finds pairs `(i, j, similarity)` of rows with `i < j` and a Jaccard (Tanimoto) similarity of at
/// least `least`, which is the number of common ones over that of ones in either row.
///
/// `rows` holds rows of 256 bytes. The search is approximate: it misses a few pairs, but every pair it
/// returns is correct, exact and listed once. It suits a `least` of 0.5 or more. Below, it takes long
/// and misses more. Rows without ones have no partners.
pub fn alike(rows: &[u8], least: f64, threads: usize) -> Vec<(u32, u32, f32)> {
    let rows = rows.as_chunks::<256>().0;
    assert!(rows.len() < u32::MAX as usize && least > 0.0 && least <= 1.0);
    let mut ones = vec![0; rows.len()];
    par::rows(&mut ones, 1, threads, |start, out| {
        out.iter_mut().zip(&rows[start..]).for_each(|(out, row)| *out = shared(row, row));
    });
    let mut out = Vec::new();
    find(rows, &ones, 0, least, threads, &mut |i, j, similarity| out.push((i, j, similarity)));
    out
}

/// Gives all pairs of which each row has at least `fewest` ones to `see`.
fn find(rows: &[[u8; 256]], ones: &[u32], fewest: u32, least: f64, threads: usize, see: &mut dyn FnMut(u32, u32, f32)) {
    let check = |i: usize, j: usize| {
        let both = shared(&rows[i], &rows[j]);
        let either = ones[i] + ones[j] - both;
        // Rounding must not drop a pair that is exactly at the limit.
        (both > 0 && ones[i].min(ones[j]) >= fewest && both as f64 >= least * either as f64 - 1e-9).then(|| (i as u32, j as u32, both as f32 / either as f32))
    };
    if rows.len() <= FEW {
        let found = par::jobs(rows.len(), threads, || (), |_, i| (i + 1..rows.len()).filter_map(|j| check(i, j)).collect::<Vec<_>>());
        return found.into_iter().flatten().for_each(|(i, j, similarity)| see(i, j, similarity));
    }

    let filled = ones.iter().filter(|&&ones| ones > 0).count().max(1);
    let typical = (ones.iter().map(|&ones| ones as u64).sum::<u64>() as f64 / filled as f64).max(1.0);
    // Rows with few ones are in too few tables. They and their possible partners are searched again,
    // with lanes that suit them. `PART` makes that group's typical row smaller each time.
    let few = (typical * PART * least).ceil() as u32;
    if few > fewest.max(1) {
        let small: Vec<u32> = (0..rows.len() as u32).filter(|&i| ones[i as usize] > 0 && ones[i as usize] as f64 * least <= few as f64).collect();
        if small.len() < rows.len() {
            let own: Vec<[u8; 256]> = small.iter().map(|&i| rows[i as usize]).collect();
            let sizes: Vec<u32> = small.iter().map(|&i| ones[i as usize]).collect();
            find(&own, &sizes, fewest, least, threads, &mut |i, j, similarity| {
                if sizes[i as usize].min(sizes[j as usize]) < few { see(small[i as usize], small[j as usize], similarity) }
            });
        }
    }
    let fewest = if few > fewest.max(1) { few } else { fewest };
    let check = |i: usize, j: usize| check(i, j).filter(|_| ones[i].min(ones[j]) >= fewest);

    let mut folds = vec![Fold::default(); rows.len()];
    par::rows(&mut folds, 1, threads, |start, out| {
        out.iter_mut().zip(&rows[start..]).for_each(|(out, row)| *out = Fold::new(row));
    });
    let tables = (TABLES / least.powi(seeds::JOINED as i32)).clamp(16.0, seeds::MOST_TABLES as f64) as usize;
    let limits = Sized { ones, part: (1.0 - least) / (1.0 + least), larger: 1.0 / least };
    let mut ranks = seeds::ranks(rows, typical * SMALL, threads);
    ranks.narrow(|i| ones[i] >= fewest, threads);
    let rule = seeds::Rule { bucket: 2, near: 1, limits, span: SPAN };
    let seeds = seeds::seeds(&ranks, &folds, 0..tables, rule, threads);
    drop(ranks);

    // Most pairs come from several tables.
    let found = par::jobs(rows.len().div_ceil(SPAN), threads, Vec::new, |pairs, span| {
        pairs.clear();
        seeds.iter().for_each(|table| pairs.extend_from_slice(table.span(span)));
        pairs.sort_unstable();
        pairs.dedup();
        pairs.iter().filter_map(|&pair| { let (i, j) = seeds::split(pair, SPAN); check(span * SPAN + i, j) }).collect::<Vec<_>>()
    });
    drop(seeds);
    // Frees each part once it is copied, because the result may be large.
    found.into_iter().flatten().for_each(|(i, j, similarity)| see(i, j, similarity));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows with 5 to 150 ones, of which many are changed copies of others, far away.
    fn rows(count: usize) -> Vec<[u8; 256]> {
        let mut state = 9u64;
        let mut random = |below: usize| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize % below
        };
        let mut rows = vec![[0u8; 256]; count];
        for i in 0..count {
            if i > 10 && random(3) == 0 {
                rows[i] = rows[random(i)];
                for _ in 0..random(25) {
                    let bit = random(2048);
                    rows[i][bit / 8] ^= 1 << (bit % 8);
                    // Also clears some.
                    let byte = random(256);
                    rows[i][byte] &= random(256) as u8;
                }
            } else if i % 500 != 0 {
                for _ in 0..5 + random(146) {
                    let bit = random(2048);
                    rows[i][bit / 8] |= 1 << (bit % 8);
                }
            }
        }
        rows
    }

    /// The definition, without any shared code.
    fn slow(rows: &[[u8; 256]], least: f64) -> Vec<(u32, u32, f32)> {
        let mut out = Vec::new();
        for i in 0..rows.len() {
            for j in i + 1..rows.len() {
                let (mut both, mut either) = (0, 0);
                for (a, b) in rows[i].iter().zip(&rows[j]) {
                    both += (a & b).count_ones();
                    either += (a | b).count_ones();
                }
                if both > 0 && both as f64 / either as f64 >= least - 1e-12 { out.push((i as u32, j as u32, both as f32 / either as f32)); }
            }
        }
        out
    }

    #[test]
    fn matches_brute_force() {
        for (count, least, recall) in [(0, 0.8, 1.0), (1, 0.8, 1.0), (900, 0.8, 1.0), (900, 0.1, 1.0), (7000, 0.9, 0.97), (7000, 0.8, 0.97), (7000, 0.6, 0.97), (7000, 1.0, 0.97)] {
            let rows = rows(count);
            let want = slow(&rows, least);
            let mut got = alike(rows.as_flattened(), least, 8);
            assert_eq!(got, alike(rows.as_flattened(), least, 3));
            got.sort_unstable_by_key(|pair| (pair.0, pair.1));
            assert!(got.windows(2).all(|pair| (pair[0].0, pair[0].1) < (pair[1].0, pair[1].1)), "listed twice");
            assert!(got.iter().all(|pair| want.binary_search_by_key(&(pair.0, pair.1), |t| (t.0, t.1)).is_ok_and(|at| want[at] == *pair)), "wrong pair");
            assert!(got.len() as f64 >= recall * want.len() as f64, "{} of {} at {least}", got.len(), want.len());
        }
    }

    #[test]
    fn equal_and_empty_rows() {
        assert_eq!(alike(&vec![0; 5000 * 256], 0.5, 4), []);
        let row: [u8; 256] = std::array::from_fn(|k| (k % 40 == 0) as u8 * 3);
        assert_eq!(alike(&vec![row; 5000].concat(), 1.0, 4).len(), 5000 * 4999 / 2);
    }
}
