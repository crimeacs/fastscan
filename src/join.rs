//! All pairs of similar rows: hashing finds most groups of similar pairs, growing completes them.

use crate::simd::{Fold, shared};
use crate::seeds::{Counts, Tally};
use crate::{grow, par, seeds};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// Up to this many rows, comparing all pairs is fast enough, and exact.
const FEW: usize = 4096;
/// Tables for a large input, if a wanted pair always had equal ranks.
const TABLES: f64 = 4.5;
/// The part of the tables that takes all rows. The others take only those with a seed by then. Most
/// rows have none, and rarely partners, but would be most of the work.
const FIRST: f64 = 0.22;
/// A large input. Smaller ones get more tables, because their rows have fewer partners to lead to a
/// first seed. They can afford them, because their buckets are small.
const LARGE: f64 = 700_000.0;
/// Rows per entry in the smallest bucket worth reading.
const BUCKET: usize = 40_000;
/// Pairs with this part of `least` still lead to their neighbours.
const BRIDGE: f64 = 0.87;
/// Bits in which the folds of a pair may differ beyond the number expected for `BRIDGE`, in seeds and
/// in steps. Set bits come in clumps, so the real number varies, and is larger.
const SEED_SLACK: f64 = 14.0;
const STEP_SLACK: f64 = 20.0;
/// Bits in which half a fold may differ beyond half of that.
const HALF_SLACK: f64 = 2.0;
/// In a long run of nearly equal rows, one in so many is entered into tables. Growing finds the
/// others.
const THIN: usize = 16;
/// Bits in which the folds of nearly equal rows differ at most.
const EQUAL: u32 = 16;

/// The same limits for all rows.
#[derive(Clone, Copy)]
struct Fixed {
    half: u32,
    most: u32,
}

impl seeds::Limits for Fixed {
    #[inline(always)]
    fn half(&self, _: usize) -> u32 {
        self.half
    }

    #[inline(always)]
    fn most(&self, _: usize, _: usize) -> u32 {
        self.most
    }

    #[inline(always)]
    fn equal(&self) -> u32 {
        40
    }
}

/// Finds pairs `(i, j, shared)` of rows with `i + near <= j` that share at least `least` set bits.
///
/// `rows` holds rows of 256 bytes. The search is approximate: it may miss a few pairs (at most 1%
/// on the evaluation data), but every pair it returns is correct, exact and listed once. It is
/// tuned for rows with about equally many ones, of which a wanted pair shares half or more.
pub fn join(rows: &[u8], least: u32, near: u32, threads: usize) -> Vec<(u32, u32, u32)> {
    join_counted(rows, least, near, threads).0
}

/// [`join`], and how many comparisons it made.
pub fn join_counted(rows: &[u8], least: u32, near: u32, threads: usize) -> (Vec<(u32, u32, u32)>, Counts) {
    let tally = Tally::default();
    let rows = rows.as_chunks::<256>().0;
    assert!(rows.len() < u32::MAX as usize);
    let near = near.max(1);
    let found = if rows.len() <= FEW || least == 0 {
        let own = (rows.len() as u64).saturating_sub(near as u64);
        tally.add(0, own * (own + 1) / 2);
        all_pairs(rows, least, near, threads)
    } else {
        most_pairs(rows, least, near, threads, &tally)
    };
    (found, tally.counts())
}

fn all_pairs(rows: &[[u8; 256]], least: u32, near: u32, threads: usize) -> Vec<(u32, u32, u32)> {
    let found = par::jobs(rows.len(), threads, || (), |_, i| {
        let partners = i.saturating_add(near as usize)..rows.len();
        partners.map(|j| (i as u32, j as u32, shared(&rows[i], &rows[j]))).filter(|pair| pair.2 >= least).collect::<Vec<_>>()
    });
    found.concat()
}

fn most_pairs(rows: &[[u8; 256]], least: u32, near: u32, threads: usize, tally: &Tally) -> Vec<(u32, u32, u32)> {
    let mut ones = vec![0u16; rows.len()];
    par::rows(&mut ones, 1, threads, |start, out| {
        out.iter_mut().zip(&rows[start..]).for_each(|(out, row)| *out = shared(row, row) as u16);
    });
    let (count, sum) = ones
        .iter()
        .filter(|&&o| o as u32 >= least)
        .fold((0usize, 0u64), |(count, sum), &o| (count + 1, sum + o as u64));
    if count < 2 {
        return Vec::new();
    }
    let typical = sum as f64 / count as f64;

    let mut folds = vec![Fold::default(); rows.len()];
    par::rows(&mut folds, 1, threads, |start, out| {
        out.iter_mut().zip(&rows[start..]).for_each(|(out, row)| *out = Fold::new(row));
    });

    // Build `entered_ids` directly and drop `ones` immediately before allocating `ranks`!
    let mut run = 0;
    let mut entered_ids = Vec::with_capacity(count);
    for i in 0..rows.len() {
        run = if i > 0 && folds[i].differ(&folds[i - 1]) <= EQUAL { run + 1 } else { 0 };
        if (ones[i] as u32) >= least && (run < 2 * THIN || i % THIN == 0) {
            entered_ids.push(i as u32);
        }
    }
    drop(ones);
    if entered_ids.is_empty() {
        return Vec::new();
    }

    let alike = (least as f64 / (2.0 * typical - least as f64)).max(0.01);
    let extra = (LARGE / rows.len() as f64).sqrt().clamp(1.0, 4.0);
    let tables = (TABLES * extra.cbrt() / alike.powi(seeds::JOINED as i32)).ceil().clamp(16.0, seeds::MOST_TABLES as f64);
    let first = ((tables * FIRST * extra) as usize).min(tables as usize);

    let bridge = least as f64 * BRIDGE;
    let apart = 256.0 * (1.0 - (-4.0 * (typical - bridge).max(0.0) / 512.0).exp());
    let rule = seeds::Rule {
        bucket: rows.len().div_ceil(BUCKET).max(2) as u32,
        near,
        limits: Fixed {
            half: ((apart + SEED_SLACK) / 2.0 + HALF_SLACK) as u32,
            most: (apart + SEED_SLACK) as u32,
        },
        span: grow::span(rows.len()),
    };

    // Transpose and pack 5-bit ranks ONLY for `entered_ids`, keeping global IDs in `Chunk.rows`.
    let mut ranks = seeds::ranks_indexed(rows.len(), Some(&entered_ids), true, false, typical, threads, |i| &rows[i]);
    drop(entered_ids);

    let mut seeds = seeds::seeds_counted(&ranks, &folds, 0..first, rule, false, threads, tally);
    let met: Vec<AtomicBool> = (0..rows.len()).map(|_| AtomicBool::new(false)).collect();
    par::jobs(seeds.len(), threads, || (), |_, few| {
        seeds[few].rows(rule.span, |row| {
            if !met[row].load(Relaxed) {
                met[row].store(true, Relaxed);
            }
        });
    });
    ranks.narrow(|i| met[i].load(Relaxed), threads);
    drop(met);

    seeds.extend(seeds::seeds_counted(&ranks, &folds, first..tables as usize, rule, false, threads, tally));
    drop(ranks);

    let rule = grow::Rule {
        least,
        bridge: bridge as u32,
        near,
        most: (apart + STEP_SLACK) as u32,
    };
    let found = grow::grow_counted(rows, &folds, &seeds, rule, threads, tally);
    drop(seeds);
    drop(folds);
    let mut out = Vec::with_capacity(found.iter().map(Vec::len).sum());
    found.into_iter().for_each(|part| out.extend(part));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(state: &mut u64) -> usize {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*state >> 33) as usize
    }

    fn record(count: usize, ones: impl Fn(usize) -> usize, state: &mut u64) -> Vec<u8> {
        let mut rows = vec![[0u8; 256]; count];
        for i in 0..count {
            let set = |row: &[u8; 256], bit: usize| row[bit / 8] >> (bit % 8) & 1 == 1;
            if i % 100 < 8 && i >= 1000 {
                rows[i] = rows[i % 1000];
                for _ in 0..random(state) % 90 {
                    let bit = random(state) % 2048;
                    rows[i][bit / 8] &= !(1 << (bit % 8));
                }
            }
            let mut left = ones(i).saturating_sub(shared(&rows[i], &rows[i]) as usize);
            while left > 0 {
                let bit = random(state) % 2048;
                left -= !set(&rows[i], bit) as usize;
                rows[i][bit / 8] |= 1 << (bit % 8);
            }
        }
        rows.concat()
    }

    fn slow(rows: &[u8], least: u32, near: usize) -> Vec<(u32, u32, u32)> {
        let words: Vec<[u64; 32]> = rows
            .chunks_exact(256)
            .map(|row| std::array::from_fn(|w| u64::from_le_bytes(row[w * 8..w * 8 + 8].try_into().unwrap())))
            .collect();
        let mut out = Vec::new();
        for i in 0..words.len() {
            for j in i + near..words.len() {
                let bits = words[i].iter().zip(&words[j]).map(|(a, b)| (a & b).count_ones()).sum();
                if bits >= least && i != j {
                    out.push((i as u32, j as u32, bits));
                }
            }
        }
        out
    }

    #[test]
    fn counts_comparisons() {
        let mut state = 4;
        let rows = record(6000, |_| 200, &mut state);
        assert_eq!(join_counted(&rows[..300 * 256], 115, 5, 3).1, Counts { compared: 0, checked: 295 * 296 / 2 });
        let (pairs, counts) = join_counted(&rows, 115, 5, 8);
        assert_eq!((pairs.clone(), counts), join_counted(&rows, 115, 5, 3));
        assert_eq!(pairs, join(&rows, 115, 5, 8));
        assert!(counts.checked >= pairs.len() as u64 && counts.compared > counts.checked, "{counts:?}");
    }

    #[test]
    fn small_inputs_are_exact() {
        let mut state = 1;
        for count in [0, 1, 2, 3, 6, 7, 300, 1300] {
            for ones in [0, 1, 40, 200, 2048] {
                let rows = record(count, |_| ones, &mut state);
                for (least, near) in [(0, 0), (1, 1), (115, 5), (115, 5000), (u32::MAX, u32::MAX)] {
                    if count > 300 && least < 2 {
                        continue;
                    }
                    let mut got = join(&rows, least, near, 3);
                    got.sort_unstable();
                    assert_eq!(got, slow(&rows, least, near as usize), "{count} {ones} {least} {near}");
                }
            }
        }
    }

    #[test]
    fn large_inputs_match_brute_force() {
        let mut state = 2;
        type Ones = fn(usize) -> usize;
        for (ones, least, recall) in [
            ((|_| 200) as Ones, 115, 0.98),
            (|i| [0, 3, 150, 200, 260][i / 100 % 5], 115, 0.9),
            (|_| 1200, 900, 0.98),
            (|_| 30, 18, 0.95),
        ] {
            let rows = record(6000, ones, &mut state);
            let want = slow(&rows, least, 5);
            let got = join(&rows, least, 5, 8);
            assert_eq!(got, join(&rows, least, 5, 3));
            let mut sorted = got;
            sorted.sort_unstable();
            assert!(sorted.windows(2).all(|pair| pair[0] < pair[1]), "listed twice");
            assert!(sorted.iter().all(|pair| want.binary_search(pair).is_ok()), "wrong pair");
            assert!(want.len() > 500 && sorted.len() as f64 >= recall * want.len() as f64, "{} of {}", sorted.len(), want.len());
        }
    }

    #[test]
    fn many_equal_rows() {
        let mut state = 3;
        let mut rows = record(6000, |_| 200, &mut state);
        let (first, second) = (rows[..256].to_vec(), rows[256..512].to_vec());
        for i in 1201..1212 {
            rows.copy_within(1200 * 256..1201 * 256, i * 256);
        }
        for i in (2000..4000).chain((4001..6000).step_by(3)) {
            let row = &mut rows[i * 256..][..256];
            row.copy_from_slice(if i < 4000 { &first } else { &second });
            row[random(&mut state) % 256] &= random(&mut state) as u8;
        }
        let want = slow(&rows, 115, 5);
        let mut got = join(&rows, 115, 5, 4);
        got.sort_unstable();
        assert!(got.windows(2).all(|pair| pair[0] < pair[1]) && got.iter().all(|pair| want.binary_search(pair).is_ok()));
        let short = |pairs: &[(u32, u32, u32)]| pairs.iter().filter(|pair| pair.0 >= 1200 && pair.1 < 1212).count();
        assert_eq!((short(&want), short(&got)), (28, 28));
        assert!(want.len() > 2_000_000 && got.len() as f64 >= 0.99 * want.len() as f64, "{} of {}", got.len(), want.len());
    }

    #[test]
    fn large_odd_inputs() {
        for row in [[0; 256], std::array::from_fn(|k| (k < 14) as u8 * 255)] {
            assert_eq!(join(&vec![row; 5000].concat(), 115, 5, 4), []);
        }
        let full = vec![255; 4200 * 256];
        assert_eq!(join(&full, 2048, 4190, 4).len(), 55);
        assert_eq!(join(&vec![0; 4200 * 256], 0, 4199, 0), [(0, 4199, 0)]);
    }
}
