//! All pairs of rows with a high Jaccard similarity, for rows in any order and with any numbers of
//! ones, such as molecules. Unlike `join`, it cannot find pairs through their neighbours, so it uses
//! more tables.

use crate::par;
use crate::seeds::{self, Counts, Effort, Limits, Seeds, Tally};
use crate::simd::{Fold, shared};
use std::path::Path;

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
/// The same where the largest row sets the limit. That limit has no slack, unlike the one for a partner of any size.
const TIGHT_SPREAD: f64 = 3.5;
/// An early stop accepts that this part of the pairs is missing, by its own estimate.
const MISSING: f64 = 0.001;
/// Similar pairs that this estimate needs.
const ENOUGH: usize = 1000;
/// Tables that each of the two sets gets per round of an early stop.
const ROUND: usize = 12;
/// Tables read first, to judge from them whether comparing all pairs costs less than the other tables.
const TRIAL: usize = 8;
/// Pairs of rows from which the cost of comparing all pairs is judged.
const SAMPLE: usize = 4096;
/// Largest number of rows `i` per job of the last step (`<= 1024`, scaled down above 4.19M rows so `j` fits in 32 bits).
const MAX_SPAN_BITS: u32 = 10;
/// How far folding a wide row may lower the similarity of a pair that is still found.
const FOLD_SLACK: f64 = 0.05;

/// Compact limits backed by `u16` popcounts (`0..=2048`) and an optional active-row index map.
#[derive(Clone, Copy)]
struct Sized<'a, const CROSS: bool> {
    ones: &'a [u16],
    active: Option<&'a [u32]>,
    /// Bits that may differ in a pair, per one in either row.
    part: f64,
    /// The largest number of ones that a partner may have, per one of a row.
    larger: f64,
    /// The most ones of any active row, so no partner has more.
    largest: f64,
    /// With `CROSS`, a search between two sets, the number of active rows of the first set.
    across: u32,
}

impl<const CROSS: bool> Sized<'_, CROSS> {
    #[inline(always)]
    fn ones_at(&self, local_idx: usize) -> u32 {
        let gid = match self.active {
            Some(ids) => ids[local_idx] as usize,
            None => local_idx,
        };
        self.ones[gid] as u32
    }
}

impl<const CROSS: bool> Limits for Sized<'_, CROSS> {
    #[inline(always)]
    fn half(&self, i: usize) -> u32 {
        let own = self.ones_at(i) as f64;
        let limit = |partner: f64, spread: f64| {
            let most = (own + partner) * self.part;
            most / 2.0 + spread * most.sqrt() / 2.0
        };
        limit(own * self.larger, SPREAD).min(limit(self.largest, TIGHT_SPREAD)) as u32
    }

    /// Folding never adds differences, so this drops no pair that is similar enough.
    #[inline(always)]
    fn most(&self, i: usize, j: usize) -> u32 {
        ((self.ones_at(i) + self.ones_at(j)) as f64 * self.part + 1e-6) as u32
    }

    #[inline(always)]
    fn equal(&self) -> u32 {
        4
    }

    #[inline(always)]
    fn across(&self) -> u32 {
        // Known to the compiler, so that a search within one set does not pay for this.
        if CROSS { self.across } else { 0 }
    }
}

/// Finds pairs `(i, j, similarity)` of rows with `i < j` and a Jaccard (Tanimoto) similarity of at
/// least `least`, which is the number of common ones over that of ones in either row.
///
/// `rows` holds rows of 256 bytes. The search is approximate: it misses a few pairs, but every pair it
/// returns is correct, exact and listed once. It suits a `least` of 0.5 or more. Below, it takes long
/// and misses more. Where its first tables show that comparing all pairs costs less, it does that
/// instead, and then misses none. Rows without ones have no partners.
pub fn alike(rows: &[u8], least: f64, threads: usize) -> Vec<(u32, u32, f32)> {
    let mut out = Vec::new();
    alike_into(rows, least, threads, |i, j, sim| out.push((i, j, sim)));
    out
}

/// Streaming callback variant of [`alike`]: avoids materializing a `Vec<(u32, u32, f32)>` when the caller
/// filters, counts, or writes pairs directly to disk.
pub fn alike_into(rows: &[u8], least: f64, threads: usize, see: impl FnMut(u32, u32, f32)) -> Counts {
    search(rows, least, false, threads, see)
}

fn search(rows: &[u8], least: f64, early: bool, threads: usize, mut see: impl FnMut(u32, u32, f32)) -> Counts {
    let rows = rows.as_chunks::<256>().0;
    assert!(rows.len() < u32::MAX as usize && least > 0.0 && least <= 1.0);
    let tally = Tally::default();
    if rows.len() < 2 {
        return tally.counts();
    }
    let mut ones = vec![0u16; rows.len()];
    par::rows(&mut ones, 1, threads, |start, out| {
        out.iter_mut().zip(&rows[start..]).for_each(|(out, row)| *out = shared(row, row) as u16);
    });
    find_indexed(rows, &ones, None, 0, least, early, threads, &tally, &mut see);
    tally.counts()
}

/// `alike` for rows of any width, such as 512-bit or 4,096-bit fingerprints.
///
/// Rows of up to 256 bytes are repeated to fill 256 bytes, which keeps their similarity. Wider rows
/// are folded to find candidates, and every candidate is then checked on the original bits.
pub fn alike_wide(data: &[u8], row_bytes: usize, least: f64, threads: usize) -> Vec<(u32, u32, f32)> {
    alike_wide_counted(data, row_bytes, least, threads).0
}

/// Like [`alike_wide`], with counts up to the final check of rows wider than 256 bytes.
pub fn alike_wide_counted(data: &[u8], row_bytes: usize, least: f64, threads: usize) -> (Vec<(u32, u32, f32)>, Counts) {
    wide(data, row_bytes, least, false, threads)
}

/// [`alike_wide`] that stops when it has found about 99.9% of the pairs, by its own estimate, which takes less than
/// half of the work on some data and nearly all of it on other.
///
/// Most of the missing pairs have a similarity close to `least`. With few pairs, or with a `least` below 0.48, it does
/// not stop early.
pub fn alike_early(data: &[u8], row_bytes: usize, least: f64, threads: usize) -> Vec<(u32, u32, f32)> {
    wide(data, row_bytes, least, true, threads).0
}

pub fn wide(data: &[u8], row_bytes: usize, least: f64, early: bool, threads: usize) -> (Vec<(u32, u32, f32)>, Counts) {
    let narrow = |rows: &[u8], least: f64| {
        let mut out = Vec::new();
        let counts = search(rows, least, early, threads, |i, j, similarity| out.push((i, j, similarity)));
        (out, counts)
    };
    assert!(row_bytes > 0 && data.len().is_multiple_of(row_bytes), "size is not a whole number of rows");
    if row_bytes == 256 {
        return narrow(data, least);
    }
    let mut folded = vec![0u8; data.len() / row_bytes * 256];
    par::rows(&mut folded, 256, threads, |first, out| {
        for (own, row) in out.chunks_exact_mut(256).zip(data[first * row_bytes..].chunks_exact(row_bytes)) {
            own.copy_from_slice(&crate::encode::adapt_sparse_bytes(row));
        }
    });
    if row_bytes < 256 {
        return narrow(&folded, least);
    }
    // Bits that meet in folding change the similarity a little in either direction.
    let (found, counts) = narrow(&folded, (least - FOLD_SLACK).max(least / 2.0));
    let row = |i: u32| &data[i as usize * row_bytes..][..row_bytes];
    let found = par::jobs(found.len().div_ceil(1024), threads, || (), |_, part| {
        let pairs = &found[part * 1024..found.len().min((part + 1) * 1024)];
        let checked = pairs.iter().filter_map(|&(i, j, _)| {
            let (mut both, mut either) = (0, 0);
            for (a, b) in row(i).iter().zip(row(j)) {
                both += (a & b).count_ones();
                either += (a | b).count_ones();
            }
            (both > 0 && both as f64 >= least * either as f64 - 1e-9).then_some((i, j, both as f32 / either as f32))
        });
        checked.collect::<Vec<_>>()
    });
    (found.concat(), counts)
}

/// Gives all pairs of which each row has at least `fewest` ones to `see`, using zero-copy index slices
/// instead of duplicating `256-byte` rows during `small` recursion.
#[allow(clippy::too_many_arguments)]
fn find_indexed(
    rows: &[[u8; 256]],
    all_ones: &[u16],
    sub: Option<&[u32]>,
    fewest: u32,
    least: f64,
    early: bool,
    threads: usize,
    tally: &Tally,
    see: &mut dyn FnMut(u32, u32, f32),
) {
    let n = sub.map_or(rows.len(), |s| s.len());
    if n <= FEW {
        return compare_all(rows, all_ones, sub, fewest, least, threads, tally, see);
    }

    let global_id = |k: usize| -> u32 {
        match sub {
            Some(s) => s[k],
            None => k as u32,
        }
    };

    let mut filled = 0usize;
    let mut sum_ones = 0u64;
    for k in 0..n {
        let o = all_ones[global_id(k) as usize] as u64;
        if o > 0 {
            filled += 1;
            sum_ones += o;
        }
    }
    let typical = (sum_ones as f64 / filled.max(1) as f64).max(1.0);

    // Rows with few ones are in too few tables. Search them and their possible partners recursively
    // via a 4-byte index vector (`small: Vec<u32>`) instead of copying `256-byte` rows.
    let few = (typical * PART * least).ceil() as u32;
    if few > fewest.max(1) {
        let small: Vec<u32> = (0..n)
            .filter_map(|k| {
                let gid = global_id(k);
                let o = all_ones[gid as usize] as u32;
                (o > 0 && o as f64 * least <= few as f64).then_some(gid)
            })
            .collect();
        if small.len() < n {
            find_indexed(rows, all_ones, Some(&small), fewest, least, early, threads, tally, &mut |gi, gj, similarity| {
                if (all_ones[gi as usize].min(all_ones[gj as usize]) as u32) < few {
                    see(gi, gj, similarity);
                }
            });
        }
    }
    let fewest = if few > fewest.max(1) { few } else { fewest };
    let min_req = fewest.max(1);

    // Materialize `folds` and `ranks` ONLY for active rows (`ones >= min_req`), freeing inactive rows up front.
    let active: Vec<u32> = (0..n)
        .filter_map(|k| {
            let gid = global_id(k);
            ((all_ones[gid as usize] as u32) >= min_req).then_some(gid)
        })
        .collect();
    let m = active.len();
    if m < 2 {
        return;
    }

    let three_lanes = least < 0.48;
    let tables = if three_lanes {
        (16.0 / least.powi(3)).clamp(24.0, seeds::MOST_TABLES as f64) as usize
    } else {
        (TABLES / least.powi(seeds::JOINED as i32)).clamp(16.0, seeds::MOST_TABLES as f64) as usize
    };

    let ranks = seeds::ranks_indexed(m, Some(&active), false, three_lanes, typical * SMALL, threads, |gid| &rows[gid]);
    let mut folds = vec![Fold::default(); m];
    par::rows(&mut folds, 1, threads, |start, out| {
        out.iter_mut().enumerate().for_each(|(off, f)| *f = Fold::new(&rows[active[start + off] as usize]));
    });

    let limits = Sized::<false> {
        ones: all_ones,
        active: Some(&active),
        part: (1.0 - least) / (1.0 + least),
        larger: 1.0 / least,
        largest: active.iter().map(|&gid| all_ones[gid as usize]).max().unwrap_or(0) as f64,
        across: 0,
    };
    let span_len = 1usize << m.max(2).ilog2().abs_diff(31).min(MAX_SPAN_BITS);
    let rule = seeds::Rule { bucket: 2, near: 1, limits, span: span_len };
    let all_pairs = cost_of_all(&folds, &active, all_ones, least);
    let dearer = |effort: Effort| cost_of_tables(effort) * (tables as f64 / effort.tables as f64 - 1.0) > all_pairs;
    let seed_batches = if early && !three_lanes {
        let kind = |span: usize, pair: u32| {
            let (i, j) = seeds::split(pair, span_len);
            let (gi, gj) = (active[span * span_len + i] as usize, active[j] as usize);
            let both = shared(&rows[gi], &rows[gj]) as f64;
            let (oi, oj) = (all_ones[gi] as f64, all_ones[gj] as f64);
            let similarity = both / (oi + oj - both).max(1.0);
            let near = ((similarity - least) / (1.0 - least).max(1e-9) * 8.0).clamp(0.0, 3.0) as usize;
            let size = (oi.max(oj) / typical * 3.0 - 1.0).clamp(0.0, 3.0) as usize;
            (both > 0.0 && similarity >= least - 1e-9).then_some(near * 4 + size)
        };
        let effort = std::cell::Cell::new(Effort::default());
        let read = |range| {
            let (found, own) = seeds::seeds_counted::<false, true>(&ranks, &folds, range, rule, Vec::new(), threads);
            let mut sum = effort.get();
            tally.add(own.mates, 0);
            sum.add(own);
            effort.set(sum);
            found
        };
        until_agreed(tables, m.div_ceil(span_len), threads, read, kind, || dearer(effort.get()))
    } else {
        // The last tables, because the first ones report more of the pairs that are nearly equal.
        let first = tables - TRIAL;
        let (found, effort) = if three_lanes {
            seeds::seeds_counted::<true, true>(&ranks, &folds, first..tables, rule, Vec::new(), threads)
        } else {
            seeds::seeds_counted::<false, true>(&ranks, &folds, first..tables, rule, Vec::new(), threads)
        };
        tally.add(effort.mates, 0);
        (!dearer(effort)).then(|| {
            let (batches, rest) = if three_lanes {
                seeds::seeds_counted::<true, false>(&ranks, &folds, 0..first, rule, found, threads)
            } else {
                seeds::seeds_counted::<false, false>(&ranks, &folds, 0..first, rule, found, threads)
            };
            tally.add(rest.mates, 0);
            batches
        })
    };
    // Free BOTH `ranks` and `folds` (`~136 B/active_row`) before verifying pairs or allocating outputs.
    drop(ranks);
    drop(folds);

    let Some(seed_batches) = seed_batches else {
        return compare_all(rows, all_ones, Some(&active), fewest, least, threads, tally, see);
    };
    let Some(merged) = seed_batches.into_iter().next() else {
        return;
    };
    tally.add(0, merged.pairs.len() as u64);
    let num_spans = m.div_ceil(span_len);
    // `merged` is already sorted and deduplicated per span by `seeds`, so no thread-local Vec<u32> copy/sort is needed.
    let found = par::jobs(num_spans, threads, || (), |_, span| {
        let slice = merged.span(span);
        if slice.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for &pair in slice {
            let (i_off, j_loc) = seeds::split(pair, span_len);
            let gi = active[span * span_len + i_off] as usize;
            let gj = active[j_loc] as usize;
            let oi = all_ones[gi] as u32;
            let oj = all_ones[gj] as u32;
            let both = shared(&rows[gi], &rows[gj]);
            let either = oi + oj - both;
            if both > 0 && oi.min(oj) >= fewest && both as f64 >= least * either as f64 - 1e-9 {
                let (lo, hi) = if gi < gj { (gi as u32, gj as u32) } else { (gj as u32, gi as u32) };
                out.push((lo, hi, both as f32 / either as f32));
            }
        }
        out
    });
    drop(merged);
    drop(active);
    found.into_iter().flatten().for_each(|(i, j, similarity)| see(i, j, similarity));
}

/// About how many cycles these tables took, with the later work on their seeds: sorting, merging and the full check.
/// Measured on an Apple M5 Max with web pages, proteins and molecules.
fn cost_of_tables(effort: Effort) -> f64 {
    let Effort { tables, entries, mates, close, seeds } = effort;
    75_000.0 * tables as f64 + 50.0 * entries as f64 + 1.5 * mates as f64 + 11.0 * close as f64 + 330.0 * seeds as f64
}

/// About how many cycles [`compare_all`] takes. `folds` are those of the rows `active`.
fn cost_of_all(folds: &[Fold], active: &[u32], ones: &[u16], least: f64) -> f64 {
    let part = (1.0 - least) / (1.0 + least);
    let mut sorted: Vec<u16> = active.iter().map(|&id| ones[id as usize]).collect();
    sorted.sort_unstable();
    // Pairs in which neither row has too many ones for the other.
    let (mut pairs, mut end) = (0u64, 0);
    for (a, &own) in sorted.iter().enumerate() {
        while end < sorted.len() && sorted[end] as f64 * least <= own as f64 + 1e-9 {
            end += 1;
        }
        pairs += (end - a - 1) as u64;
    }
    let mut state = 117649u64;
    let mut random = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((state >> 32) * folds.len() as u64) >> 32) as usize
    };
    let (mut compared, mut passed) = (0, 0);
    for _ in 0..SAMPLE {
        let (i, j) = (random(), random());
        let (a, b) = (ones[active[i] as usize] as f64, ones[active[j] as usize] as f64);
        if i != j && a.min(b) + 1e-9 >= least * a.max(b) {
            compared += 1;
            passed += (folds[i].differ(&folds[j]) <= ((a + b) * part + 1e-6) as u32) as usize;
        }
    }
    let passed = passed as f64 / compared.max(1) as f64;
    // The last part is for branches that the processor predicts wrongly.
    pairs as f64 * (7.0 + 20.0 * passed + 75.0 * passed * (1.0 - passed))
}

/// Reads the tables in two sets of equal size, and stops when the sets agree. Gives nothing if they do not agree after
/// the first round and the other tables are `dearer` than comparing all pairs.
///
/// Of the similar pairs, `a` are only in the first set, `b` only in the second and `c` in both, so about `a * b / c` are
/// in neither (Lincoln and Petersen). `kind` gives a number below `KINDS` to a similar pair, and nothing to another.
/// Pairs near the limit, or with few ones, meet in fewer tables, so each kind has its own estimate.
fn until_agreed(
    tables: usize,
    spans: usize,
    threads: usize,
    read: impl Fn(std::ops::Range<usize>) -> Vec<Seeds>,
    kind: impl Fn(usize, u32) -> Option<usize> + Sync,
    dearer: impl Fn() -> bool,
) -> Option<Vec<Seeds>> {
    const KINDS: usize = 16;
    let mut sets: [Vec<Seeds>; 2] = Default::default();
    let mut used = 0;
    // A sample of about 256 groups of rows is enough.
    let step = spans.div_ceil(256);
    while used < tables {
        let more = ROUND.min((tables - used) / 2);
        if more == 0 {
            sets[0].extend(read(used..tables));
            break;
        }
        for set in &mut sets {
            set.extend(read(used..used + more));
            used += more;
            if set.len() > 1 {
                *set = vec![seeds::merge_dedup_seeds(set, spans, threads)];
            }
        }
        let [Some(first), Some(second)] = sets.each_ref().map(|set| set.first()) else {
            if used == 2 * more && dearer() {
                return None;
            }
            continue;
        };
        let counts = par::jobs(spans.div_ceil(step), threads, || (), |_, k| {
            let span = k * step;
            let mut counts = [[0usize; 3]; KINDS];
            let (mut x, mut y) = (first.span(span), second.span(span));
            // Both are sorted and list each pair once.
            while let Some(&pair) = x.first().into_iter().chain(y.first()).min() {
                let (in_x, in_y) = (x.first() == Some(&pair), y.first() == Some(&pair));
                x = &x[in_x as usize..];
                y = &y[in_y as usize..];
                if let Some(kind) = kind(span, pair) {
                    counts[kind][if in_x && in_y { 2 } else { in_y as usize }] += 1;
                }
            }
            counts
        });
        let (mut seen, mut missing) = (0, 0.0);
        for kind in 0..KINDS {
            let [a, b, c] = std::array::from_fn(|k| counts.iter().map(|counts| counts[kind][k]).sum::<usize>());
            seen += a + b + c;
            if a + b + c > 0 {
                missing += (a as f64 + 0.5) * (b as f64 + 0.5) / (c as f64 + 0.5);
            }
        }
        if seen >= ENOUGH && missing <= MISSING * seen as f64 {
            break;
        }
        if used == 2 * more && dearer() {
            return None;
        }
    }
    let sets = sets.into_iter().flatten().collect::<Vec<_>>();
    Some(if sets.is_empty() { sets } else { vec![seeds::merge_dedup_seeds(&sets, spans, threads)] })
}

/// Exact Swamidass-Baldi popcount-sorted + lossless 512-bit XOR-fold scan of all pairs (zero row copies), for few rows
/// or where the tables would cost more.
fn compare_all(
    rows: &[[u8; 256]],
    all_ones: &[u16],
    sub: Option<&[u32]>,
    fewest: u32,
    least: f64,
    threads: usize,
    tally: &Tally,
    see: &mut dyn FnMut(u32, u32, f32),
) {
    let min_ones = fewest.max(1);
    let n = sub.map_or(rows.len(), |s| s.len());
    let mut ord: Vec<u32> = (0..n)
        .filter_map(|k| {
            let gid = match sub {
                Some(s) => s[k],
                None => k as u32,
            };
            ((all_ones[gid as usize] as u32) >= min_ones).then_some(gid)
        })
        .collect();
    if ord.len() < 2 {
        return;
    }
    ord.sort_unstable_by_key(|&gid| (all_ones[gid as usize], gid));
    let s_ones: Vec<u32> = ord.iter().map(|&gid| all_ones[gid as usize] as u32).collect();
    let s_folds: Vec<Fold> = ord.iter().map(|&gid| Fold::new(&rows[gid as usize])).collect();
    let part = (1.0 - least) / (1.0 + least);

    let found = par::jobs(ord.len(), threads, || (), |_, a| {
        let oi = s_ones[a];
        let max_oj = (oi as f64 / least + 1e-9).floor() as u32;
        let end = a + 1 + s_ones[a + 1..].partition_point(|&oj| oj <= max_oj);
        let i_orig = ord[a] as usize;
        let fi = &s_folds[a];
        let mut local = Vec::new();
        let mut checked = 0;
        for b in a + 1..end {
            let oj = s_ones[b];
            let max_diff = ((oi + oj) as f64 * part + 1e-6) as u32;
            if fi.differ(&s_folds[b]) <= max_diff {
                checked += 1;
                let j_orig = ord[b] as usize;
                let both = shared(&rows[i_orig], &rows[j_orig]);
                let either = oi + oj - both;
                if both > 0 && both as f64 >= least * either as f64 - 1e-9 {
                    let (lo, hi) = if i_orig < j_orig { (i_orig as u32, j_orig as u32) } else { (j_orig as u32, i_orig as u32) };
                    local.push((lo, hi, both as f32 / either as f32));
                }
            }
        }
        tally.add((end - a - 1) as u64, checked);
        local
    });
    found.into_iter().flatten().for_each(|(i, j, sim)| see(i, j, sim));
}

/// Bipartite `M x N` cross-join: finds all `(query_idx, corpus_idx, similarity)` with Jaccard >= `least`
/// without computing `corpus x corpus` or `queries x queries` pairs, and with zero duplication of inputs.
pub fn cross(queries: &[u8], corpus: &[u8], least: f64, threads: usize) -> Vec<(u32, u32, f32)> {
    let mut out = Vec::new();
    cross_into(queries, corpus, least, threads, |q, c, sim| out.push((q, c, sim)));
    out
}

/// Streaming callback variant of [`cross`] with zero input copying. Returns how many comparisons it made.
pub fn cross_into(queries: &[u8], corpus: &[u8], least: f64, threads: usize, mut see: impl FnMut(u32, u32, f32)) -> Counts {
    let tally = Tally::default();
    let q_rows = queries.as_chunks::<256>().0;
    let c_rows = corpus.as_chunks::<256>().0;
    assert!(q_rows.len() < u32::MAX as usize && c_rows.len() < u32::MAX as usize && least > 0.0 && least <= 1.0);
    if q_rows.is_empty() || c_rows.is_empty() {
        return tally.counts();
    }

    if (q_rows.len() as u64).saturating_mul(c_rows.len() as u64) <= 40_000_000 {
        let mut c_ord: Vec<(u32, u32, Fold)> = (0..c_rows.len() as u32)
            .filter_map(|j| {
                let o = shared(&c_rows[j as usize], &c_rows[j as usize]);
                (o > 0).then(|| (o, j, Fold::new(&c_rows[j as usize])))
            })
            .collect();
        c_ord.sort_unstable_by_key(|t| (t.0, t.1));
        let part = (1.0 - least) / (1.0 + least);

        let found = par::jobs(q_rows.len(), threads, || (), |_, qi| {
            let oq = shared(&q_rows[qi], &q_rows[qi]);
            if oq == 0 {
                return Vec::new();
            }
            let min_oc = ((oq as f64 * least) - 1e-9).ceil().max(1.0) as u32;
            let max_oc = (oq as f64 / least + 1e-9).floor() as u32;
            let start = c_ord.partition_point(|t| t.0 < min_oc);
            let end = start + c_ord[start..].partition_point(|t| t.0 <= max_oc);
            let fq = Fold::new(&q_rows[qi]);
            let mut hits = Vec::new();
            let mut checked = 0;
            for &(oc, cj, ref fc) in &c_ord[start..end] {
                let max_diff = ((oq + oc) as f64 * part + 1e-6) as u32;
                if fq.differ(fc) <= max_diff {
                    checked += 1;
                    let both = shared(&q_rows[qi], &c_rows[cj as usize]);
                    let either = oq + oc - both;
                    if both > 0 && both as f64 >= least * either as f64 - 1e-9 {
                        hits.push((qi as u32, cj, both as f32 / either as f32));
                    }
                }
            }
            tally.add((end - start) as u64, checked);
            hits
        });
        found.into_iter().flatten().for_each(|(q, c, s)| see(q, c, s));
        return tally.counts();
    }

    // Zero-copy virtual concatenation `[q_rows, c_rows]`: saves `256 * (M + N)` bytes of RAM.
    let m = q_rows.len();
    let total = m + c_rows.len();
    assert!(total < u32::MAX as usize);
    let get_row = |idx: usize| -> &[u8; 256] {
        if idx < m { &q_rows[idx] } else { &c_rows[idx - m] }
    };

    let mut ones = vec![0u16; total];
    par::rows(&mut ones, 1, threads, |start, out| {
        for (off, dst) in out.iter_mut().enumerate() {
            let r = get_row(start + off);
            *dst = shared(r, r) as u16;
        }
    });

    cross_find_indexed(q_rows, c_rows, &ones, None, 0, least, threads, &tally, &mut see);
    tally.counts()
}

fn cross_find_indexed(
    q_rows: &[[u8; 256]],
    c_rows: &[[u8; 256]],
    ones: &[u16],
    sub: Option<&[u32]>,
    fewest: u32,
    least: f64,
    threads: usize,
    tally: &Tally,
    see: &mut dyn FnMut(u32, u32, f32),
) {
    let m = q_rows.len();
    let total = m + c_rows.len();
    let n = sub.map_or(total, |s| s.len());
    if n < 2 {
        return;
    }
    let global_id = |k: usize| -> u32 {
        match sub {
            Some(s) => s[k],
            None => k as u32,
        }
    };
    let get_row = |idx: usize| -> &[u8; 256] {
        if idx < m { &q_rows[idx] } else { &c_rows[idx - m] }
    };

    let mut sub_q = 0usize;
    let mut filled = 0usize;
    let mut sum_ones = 0u64;
    for k in 0..n {
        let gid = global_id(k) as usize;
        let o = ones[gid] as u64;
        if o > 0 {
            if gid < m {
                sub_q += 1;
            }
            filled += 1;
            sum_ones += o;
        }
    }
    let sub_c = filled.saturating_sub(sub_q);
    if sub_q == 0 || sub_c == 0 {
        return;
    }
    let min_req = fewest.max(1);
    if (sub_q as u64).saturating_mul(sub_c as u64) <= 16_000_000 {
        let mut q_ids = Vec::with_capacity(sub_q);
        let mut c_ord = Vec::with_capacity(sub_c);
        for k in 0..n {
            let gid = global_id(k) as usize;
            let o = ones[gid] as u32;
            if o >= min_req {
                if gid < m {
                    q_ids.push(gid as u32);
                } else {
                    c_ord.push((o, (gid - m) as u32, Fold::new(&c_rows[gid - m])));
                }
            }
        }
        if q_ids.is_empty() || c_ord.is_empty() {
            return;
        }
        c_ord.sort_unstable_by_key(|t| (t.0, t.1));
        let part = (1.0 - least) / (1.0 + least);
        let found = par::jobs(q_ids.len(), threads, || (), |_, idx| {
            let gi = q_ids[idx] as usize;
            let oq = ones[gi] as u32;
            let min_oc = ((oq as f64 * least) - 1e-9).ceil().max(min_req as f64) as u32;
            let max_oc = (oq as f64 / least + 1e-9).floor() as u32;
            let start = c_ord.partition_point(|t| t.0 < min_oc);
            let end = start + c_ord[start..].partition_point(|t| t.0 <= max_oc);
            let fq = Fold::new(&q_rows[gi]);
            let mut hits = Vec::new();
            let mut checked = 0;
            for &(oc, cj, ref fc) in &c_ord[start..end] {
                let max_diff = ((oq + oc) as f64 * part + 1e-6) as u32;
                if fq.differ(fc) <= max_diff {
                    checked += 1;
                    let both = shared(&q_rows[gi], &c_rows[cj as usize]);
                    let either = oq + oc - both;
                    if both > 0 && both as f64 >= least * either as f64 - 1e-9 {
                        hits.push((gi as u32, cj, both as f32 / either as f32));
                    }
                }
            }
            tally.add((end - start) as u64, checked);
            hits
        });
        found.into_iter().flatten().for_each(|(q, c, s)| see(q, c, s));
        return;
    }

    let typical = (sum_ones as f64 / filled.max(1) as f64).max(1.0);
    let few = (typical * PART * least).ceil() as u32;
    if few > min_req {
        let small: Vec<u32> = (0..n)
            .filter_map(|k| {
                let gid = global_id(k);
                let o = ones[gid as usize] as u32;
                (o > 0 && o as f64 * least <= few as f64).then_some(gid)
            })
            .collect();
        if small.len() < n {
            cross_find_indexed(q_rows, c_rows, ones, Some(&small), fewest, least, threads, tally, &mut |qi, cj, sim| {
                let oq = ones[qi as usize] as u32;
                let oc = ones[m + cj as usize] as u32;
                if oq.min(oc) < few {
                    see(qi, cj, sim);
                }
            });
        }
    }
    let fewest = if few > min_req { few } else { fewest };
    let min_req = fewest.max(1);

    let mut active = Vec::with_capacity(filled);
    let mut active_q = 0usize;
    for k in 0..n {
        let gid = global_id(k) as usize;
        if (ones[gid] as u32) >= min_req {
            if gid < m {
                active_q += 1;
            }
            active.push(gid as u32);
        }
    }
    if active_q == 0 || active_q == active.len() {
        return;
    }
    let act_len = active.len();
    let three_lanes = least < 0.48;
    let tables = if three_lanes {
        (16.0 / least.powi(3)).clamp(24.0, seeds::MOST_TABLES as f64) as usize
    } else {
        (TABLES / least.powi(seeds::JOINED as i32)).clamp(16.0, seeds::MOST_TABLES as f64) as usize
    };

    let ranks = seeds::ranks_indexed(act_len, Some(&active), false, three_lanes, typical * SMALL, threads, get_row);
    let mut folds = vec![Fold::default(); act_len];
    par::rows(&mut folds, 1, threads, |start, out| {
        out.iter_mut().enumerate().for_each(|(off, f)| *f = Fold::new(get_row(active[start + off] as usize)));
    });

    let limits = Sized::<true> {
        ones,
        active: Some(&active),
        part: (1.0 - least) / (1.0 + least),
        larger: 1.0 / least,
        largest: f64::INFINITY,
        // Rows of the queries come first in `active`, so only pairs across that line are wanted.
        across: active_q as u32,
    };
    let span_len = 1usize << act_len.max(2).ilog2().abs_diff(31).min(MAX_SPAN_BITS);
    let rule = seeds::Rule { bucket: 2, near: 1, limits, span: span_len };
    let seed_tables = seeds::tallied(&ranks, &folds, 0..tables, rule, three_lanes, threads, tally);
    drop(ranks);
    drop(folds);

    let Some(merged) = seed_tables.into_iter().next() else {
        return;
    };
    tally.add(0, merged.pairs.len() as u64);
    let active_spans = active_q.div_ceil(span_len);
    let found = par::jobs(active_spans, threads, || (), |_, span| {
        let slice = merged.span(span);
        if slice.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for &pair in slice {
            let (i_off, j_loc) = seeds::split(pair, span_len);
            let i_loc = span * span_len + i_off;
            if i_loc >= active_q || j_loc < active_q {
                continue;
            }
            let gi = active[i_loc] as usize;
            let gj = active[j_loc] as usize;
            let oi = ones[gi] as u32;
            let oj = ones[gj] as u32;
            let rq = &q_rows[gi];
            let rc = &c_rows[gj - m];
            let both = shared(rq, rc);
            let either = oi + oj - both;
            if both > 0 && oi.min(oj) >= fewest && both as f64 >= least * either as f64 - 1e-9 {
                out.push((gi as u32, (gj - m) as u32, both as f32 / either as f32));
            }
        }
        out
    });
    drop(merged);
    drop(active);
    found.into_iter().flatten().for_each(|(q, c, s)| see(q, c, s));
}

#[cfg(unix)]
pub(crate) mod tile_view {
    use std::fs::File;
    use std::io;
    use std::os::fd::AsRawFd;

    const PROT_READ: i32 = 1;
    const MAP_SHARED: i32 = 1;
    const MADV_SEQUENTIAL: i32 = 2;

    unsafe extern "C" {
        fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
        fn munmap(addr: *mut u8, len: usize) -> i32;
        fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
    }

    pub struct TileView {
        ptr: *mut u8,
        len: usize,
    }

    unsafe impl Send for TileView {}
    unsafe impl Sync for TileView {}

    impl TileView {
        pub fn open_range(file: &File, byte_offset: u64, len: usize) -> io::Result<Self> {
            Self::open(file, byte_offset, len, true)
        }

        /// A whole file that is read at any place, by many threads.
        pub fn whole(file: &File, len: usize) -> io::Result<Self> {
            Self::open(file, 0, len, false)
        }

        fn open(file: &File, byte_offset: u64, len: usize, in_order: bool) -> io::Result<Self> {
            if len == 0 {
                return Ok(Self { ptr: std::ptr::NonNull::dangling().as_ptr(), len: 0 });
            }
            assert_eq!(byte_offset % 16384, 0, "mmap tile offset must be 16KB-aligned (multiple of 64 rows)");
            // SAFETY: read-only shared mapping over verified `(byte_offset, len)` window of `file`.
            let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_SHARED, file.as_raw_fd(), byte_offset as i64) };
            if ptr as isize == -1 {
                return Err(io::Error::last_os_error());
            }
            if in_order {
                unsafe { madvise(ptr, len, MADV_SEQUENTIAL) };
            }
            Ok(Self { ptr, len })
        }

        pub fn as_slice(&self) -> &[u8] {
            if self.len == 0 {
                &[]
            } else {
                // SAFETY: valid read-only mapping for `self.len` bytes until `Drop`.
                unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
            }
        }
    }

    impl Drop for TileView {
        fn drop(&mut self) {
            if self.len > 0 {
                unsafe { munmap(self.ptr, self.len) };
            }
        }
    }
}

#[cfg(not(unix))]
pub(crate) mod tile_view {
    use std::fs::File;
    use std::io::{self, Read, Seek, SeekFrom};

    pub struct TileView {
        buf: Vec<u8>,
    }

    impl TileView {
        pub fn open_range(file: &File, byte_offset: u64, len: usize) -> io::Result<Self> {
            let mut buf = vec![0u8; len];
            if len > 0 {
                let mut reader = file.try_clone()?;
                reader.seek(SeekFrom::Start(byte_offset))?;
                reader.read_exact(&mut buf)?;
            }
            Ok(Self { buf })
        }

        pub fn whole(file: &File, len: usize) -> io::Result<Self> {
            Self::open_range(file, 0, len)
        }

        pub fn as_slice(&self) -> &[u8] {
            &self.buf
        }
    }
}

/// Out-of-core, bounded-RAM, `u64`-indexed all-pairs scan directly over a `256 * N`-byte sketch file on disk.
///
/// Scales cleanly past `2.14 billion` (`u32::MAX`) rows by partitioning the file into tiles of `tile_rows`
/// rows (`<= 1B` per tile, rounded to a multiple of 64 rows for 16 KB page alignment), running zero-copy
/// [`alike_into`] on diagonal tiles and zero-copy [`cross_into`] across off-diagonal tile pairs.
pub fn alike_file(
    path: &Path,
    tile_rows: usize,
    least: f64,
    threads: usize,
    see: impl FnMut(u64, u64, f32),
) -> std::io::Result<u64> {
    Ok(alike_file_counted(path, tile_rows, least, threads, see)?.0)
}

/// [`alike_file`], and how many comparisons it made.
pub fn alike_file_counted(
    path: &Path,
    tile_rows: usize,
    least: f64,
    threads: usize,
    mut see: impl FnMut(u64, u64, f32),
) -> std::io::Result<(u64, Counts)> {
    assert!(least > 0.0 && least <= 1.0 && tile_rows >= 64);
    let file = std::fs::File::open(path)?;
    let byte_len = (file.metadata()?.len() / 256) * 256;
    let total_rows = (byte_len / 256) as usize;
    if total_rows < 2 {
        return Ok((0, Counts::default()));
    }
    let tile = if tile_rows >= total_rows {
        total_rows
    } else {
        ((tile_rows.min((1usize << 30) - 64)) / 64).max(1) * 64
    };
    let num_tiles = total_rows.div_ceil(tile);
    let mut emitted = 0u64;
    let tally = Tally::default();
    let add = |counts: Counts| tally.add(counts.compared, counts.checked);

    for a in 0..num_tiles {
        let a_start = a * tile;
        let a_end = ((a + 1) * tile).min(total_rows);
        let map_a = tile_view::TileView::open_range(&file, (a_start as u64) * 256, (a_end - a_start) * 256)?;
        let slice_a = map_a.as_slice();

        add(alike_into(slice_a, least, threads, |i, j, sim| {
            emitted += 1;
            see(a_start as u64 + i as u64, a_start as u64 + j as u64, sim);
        }));

        for b in (a + 1)..num_tiles {
            let b_start = b * tile;
            let b_end = ((b + 1) * tile).min(total_rows);
            let map_b = tile_view::TileView::open_range(&file, (b_start as u64) * 256, (b_end - b_start) * 256)?;
            add(cross_into(slice_a, map_b.as_slice(), least, threads, |qi, cj, sim| {
                emitted += 1;
                see(a_start as u64 + qi as u64, b_start as u64 + cj as u64, sim);
            }));
            drop(map_b);
        }
        drop(map_a);
    }
    Ok((emitted, tally.counts()))
}

/// Stateful incremental & low-latency `1-vs-N` / `M-vs-N` 2,048-bit Jaccard LSH + 512-bit Fold index.
/// Powers `datasketch.MinHashLSH`-compatible `.insert()` + `.query()` workflows in microseconds.
pub struct Index {
    rows: Vec<[u8; 256]>,
    ones: Vec<u16>,
    folds: Vec<Fold>,
    lanes: Vec<Vec<u16>>,
    wide: usize,
    three_lanes: bool,
    num_tables: usize,
    tables: Vec<std::collections::HashMap<u16, Vec<u32>>>,
}

impl Index {
    /// Creates an empty incremental index tuned for queries around `least` Jaccard similarity
    /// and `typical_ones` set bits per row (e.g. `128.0` for `OPH-2048` text sketches, `55.0` for molecules).
    pub fn with_params(least: f64, typical_ones: f64) -> Self {
        let least = least.clamp(0.10, 1.0);
        let wide = (200.0 / (typical_ones * SMALL).max(1.0)).round().clamp(1.0, 32.0) as usize;
        let three_lanes = least < 0.48;
        let num_tables = if three_lanes {
            (16.0 / least.powi(3)).clamp(24.0, 196.0) as usize
        } else {
            (TABLES / least.powi(5)).clamp(16.0, 196.0) as usize
        };
        let lanes = index_lanes(wide);
        let tables = (0..num_tables).map(|_| std::collections::HashMap::new()).collect();
        Self {
            rows: Vec::new(),
            ones: Vec::new(),
            folds: Vec::new(),
            lanes,
            wide,
            three_lanes,
            num_tables,
            tables,
        }
    }

    /// Bulk-builds an index over `corpus` (`256 * N` bytes).
    pub fn build(corpus: &[u8], least: f64, threads: usize) -> Self {
        let c_rows = corpus.as_chunks::<256>().0;
        let mut ones = vec![0u16; c_rows.len()];
        par::rows(&mut ones, 1, threads, |start, out| {
            out.iter_mut().zip(&c_rows[start..]).for_each(|(o, r)| *o = shared(r, r) as u16);
        });
        let filled = ones.iter().filter(|&&o| o > 0).count().max(1);
        let typical = (ones.iter().map(|&o| o as u64).sum::<u64>() as f64 / filled as f64).max(8.0);
        let mut idx = Self::with_params(least, typical);
        idx.rows.extend_from_slice(c_rows);
        idx.ones = ones;
        idx.folds = vec![Fold::default(); c_rows.len()];
        par::rows(&mut idx.folds, 1, threads, |start, out| {
            out.iter_mut().zip(&c_rows[start..]).for_each(|(o, r)| *o = Fold::new(r));
        });

        let row_keys: Vec<Vec<(u16, u16)>> = par::jobs(c_rows.len(), threads, || [0u8; 115], |rk_buf, i| {
            if idx.ones[i] == 0 {
                return Vec::new();
            }
            idx.compute_row_ranks(&idx.rows[i], rk_buf);
            let mut keys = Vec::with_capacity(idx.num_tables);
            for t in 0..idx.num_tables {
                if let Some(bkey) = idx.table_bucket(rk_buf, t) {
                    keys.push((t as u16, bkey));
                }
            }
            keys
        });
        for (row_id, keys) in row_keys.into_iter().enumerate() {
            for (t, bkey) in keys {
                idx.tables[t as usize].entry(bkey).or_default().push(row_id as u32);
            }
        }
        idx
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Inserts one 256-byte row into the index in microseconds and returns its 0-based ID.
    pub fn insert(&mut self, row: &[u8; 256]) -> u32 {
        let id = self.rows.len() as u32;
        let o = shared(row, row) as u16;
        let f = Fold::new(row);
        self.rows.push(*row);
        self.ones.push(o);
        self.folds.push(f);
        if o > 0 {
            let mut rk = [0u8; 115];
            self.compute_row_ranks(row, &mut rk);
            for t in 0..self.num_tables {
                if let Some(bkey) = self.table_bucket(&rk, t) {
                    self.tables[t].entry(bkey).or_default().push(id);
                }
            }
        }
        id
    }

    /// Queries a single 256-byte row for all indexed rows with Jaccard >= `least`.
    pub fn query(&self, row: &[u8; 256], least: f64) -> Vec<(u32, f32)> {
        let mut scratch = Vec::new();
        self.query_into(row, least, &mut scratch)
    }

    fn query_into(&self, row: &[u8; 256], least: f64, cands: &mut Vec<u32>) -> Vec<(u32, f32)> {
        let oq = shared(row, row);
        if oq == 0 || self.rows.is_empty() {
            return Vec::new();
        }
        let mut rk = [0u8; 115];
        self.compute_row_ranks(row, &mut rk);
        cands.clear();
        for t in 0..self.num_tables {
            if let Some(list) = self.table_bucket(&rk, t).and_then(|bucket| self.tables[t].get(&bucket)) {
                cands.extend_from_slice(list);
            }
        }
        cands.sort_unstable();
        cands.dedup();
        let fq = Fold::new(row);
        let part = (1.0 - least) / (1.0 + least);
        let min_oc = ((oq as f64 * least) - 1e-9).ceil().max(1.0) as u32;
        let max_oc = (oq as f64 / least + 1e-9).floor() as u32;

        let mut out = Vec::new();
        for &cid in cands.iter() {
            let idx = cid as usize;
            let oc = self.ones[idx] as u32;
            if oc < min_oc || oc > max_oc {
                continue;
            }
            let max_diff = ((oq + oc) as f64 * part + 1e-6) as u32;
            if fq.differ(&self.folds[idx]) <= max_diff {
                let both = shared(row, &self.rows[idx]);
                let either = oq + oc - both;
                if both > 0 && both as f64 >= least * either as f64 - 1e-9 {
                    out.push((cid, both as f32 / either as f32));
                }
            }
        }
        out
    }

    #[inline]
    fn compute_row_ranks(&self, row: &[u8; 256], out: &mut [u8; 115]) {
        for (lane, dst) in self.lanes.iter().zip(out.iter_mut()) {
            let mut rank = crate::simd::RANKS as u8;
            for (place, bits) in lane.chunks_exact(self.wide).enumerate() {
                if bits.iter().any(|&b| (row[(b as usize) >> 3] >> (b & 7)) & 1 != 0) {
                    rank = place as u8;
                    break;
                }
            }
            *dst = rank;
        }
    }

    #[inline]
    fn table_bucket(&self, rk: &[u8; 115], table: usize) -> Option<u16> {
        const SIDE: usize = 23;
        const MIX: [u16; 2] = [0x9e35, 0x6a4d];
        let (a, b, c, d, e) = if self.three_lanes {
            let a = rk[table % SIDE] as u16;
            let b = rk[SIDE + (table + table / SIDE) % SIDE] as u16;
            let c = rk[2 * SIDE + (table + (table / SIDE) * 2 + table / (SIDE * SIDE)) % SIDE] as u16;
            (a, b, c, 0u16, 0u16)
        } else {
            let a = rk[table % SIDE] as u16;
            let b = rk[SIDE + (table + table / SIDE) % SIDE] as u16;
            let c = rk[2 * SIDE + (table + (table / SIDE) * 2) % SIDE] as u16;
            let d = rk[3 * SIDE + (table + (table / SIDE) * 3) % SIDE] as u16;
            let e = rk[4 * SIDE + (table + (table / SIDE) * 4) % SIDE] as u16;
            (a, b, c, d, e)
        };
        if a + b + c + d + e < crate::simd::RANKS as u16 {
            Some((a | b << 5 | c << 10).wrapping_mul(MIX[0]).wrapping_add((d | e << 5).wrapping_mul(MIX[1])))
        } else {
            None
        }
    }
}

fn index_lanes(wide: usize) -> Vec<Vec<u16>> {
    let mut state = 117649u64;
    let mut order: Vec<u16> = Vec::new();
    let size = crate::simd::RANKS * wide;
    (0..5 * 23)
        .map(|_| {
            if order.len() < size {
                order = (0..2048).collect();
                for last in (1..2048).rev() {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    order.swap(last, (state >> 33) as usize % (last + 1));
                }
            }
            order.split_off(order.len() - size)
        })
        .collect()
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
                if both > 0 && both as f64 / either as f64 >= least - 1e-12 {
                    out.push((i as u32, j as u32, both as f32 / either as f32));
                }
            }
        }
        out
    }

    #[test]
    fn counts_comparisons() {
        let row: [u8; 256] = std::array::from_fn(|k| (k % 9 == 0) as u8 * 17);
        // Few rows: every pair is compared, and as all are equal, also checked.
        let pairs = |count: u64| count * (count - 1) / 2;
        let count = |rows: usize| alike_into(&vec![row; rows].concat(), 0.8, 3, |_, _, _| {});
        assert_eq!(count(1), Counts::default());
        assert_eq!(count(300), Counts { compared: pairs(300), checked: pairs(300) });
        // Many: equal rows meet in all pairs or none, in each table. No pair is checked twice.
        let Counts { compared, checked } = count(5000);
        assert!(compared > 0 && compared.is_multiple_of(pairs(5000)), "{compared}");
        assert_eq!(checked, pairs(5000));
        // Between two sets, small and large.
        for (own, others) in [(200, 300), (5000, 9000)] {
            let (own, others) = (vec![row; own], vec![row; others]);
            let all = (own.len() * others.len()) as u64;
            let counts = cross_into(&own.concat(), &others.concat(), 0.8, 3, |_, _, _| {});
            assert!(counts.compared > 0 && counts.compared.is_multiple_of(all) && counts.checked == all, "{counts:?}");
        }
    }

    #[test]
    fn matches_brute_force() {
        for (count, least, recall) in [
            (0, 0.8, 1.0),
            (1, 0.8, 1.0),
            (900, 0.8, 1.0),
            (900, 0.1, 1.0),
            (7000, 0.9, 0.97),
            (7000, 0.8, 0.97),
            (7000, 0.6, 0.97),
            (7000, 1.0, 0.97),
        ] {
            let rows = rows(count);
            let want = slow(&rows, least);
            let mut got = alike(rows.as_flattened(), least, 8);
            assert_eq!(got, alike(rows.as_flattened(), least, 3));
            got.sort_unstable_by_key(|pair| (pair.0, pair.1));
            assert!(got.windows(2).all(|pair| (pair[0].0, pair[0].1) < (pair[1].0, pair[1].1)), "listed twice");
            assert!(
                got.iter()
                    .all(|pair| want.binary_search_by_key(&(pair.0, pair.1), |t| (t.0, t.1)).is_ok_and(|at| want[at] == *pair)),
                "wrong pair"
            );
            assert!(got.len() as f64 >= recall * want.len() as f64, "{} of {} at {least}", got.len(), want.len());
        }
    }

    /// Enough pairs for the estimate, at a size where the search has more than one round.
    #[test]
    fn early_stop_keeps_nearly_all_pairs() {
        let rows = rows(20_000);
        let mut all = alike(rows.as_flattened(), 0.6, 8);
        let mut got = alike_early(rows.as_flattened(), 256, 0.6, 8);
        assert_eq!(got, alike_early(rows.as_flattened(), 256, 0.6, 3));
        all.sort_unstable_by_key(|pair| (pair.0, pair.1));
        got.sort_unstable_by_key(|pair| (pair.0, pair.1));
        assert!(got.windows(2).all(|pair| (pair[0].0, pair[0].1) < (pair[1].0, pair[1].1)), "listed twice");
        assert!(got.iter().all(|pair| all.binary_search_by_key(&(pair.0, pair.1), |t| (t.0, t.1)).is_ok_and(|at| all[at] == *pair)));
        assert!(got.len() as f64 >= 0.99 * all.len() as f64, "{} of {}", got.len(), all.len());
    }

    /// The tables of the two sets, and the rounds, must cover every table once when the sets never agree.
    #[test]
    fn until_agreed_reads_all_tables_or_stops() {
        for tables in [16, 17, 25, 60] {
            let read = std::cell::RefCell::new(Vec::new());
            let seeds = |range: std::ops::Range<usize>| {
                read.borrow_mut().extend(range);
                vec![Seeds { pairs: (0..2000).collect(), ends: vec![2000] }]
            };
            until_agreed(tables, 1, 2, seeds, |_, _| None, || false);
            assert_eq!(read.take(), (0..tables).collect::<Vec<_>>());
            let found = until_agreed(tables, 1, 2, seeds, |_, _| Some(0), || false).unwrap();
            assert_eq!(read.take().len(), tables.min(2 * ROUND) / 2 * 2);
            assert_eq!(found[0].pairs, (0..2000).collect::<Vec<_>>());
            assert!(until_agreed(tables, 1, 2, seeds, |_, _| None, || true).is_none());
            assert_eq!(read.take().len(), tables.min(2 * ROUND) / 2 * 2);
        }
    }

    /// Rows of one size, where the largest row sets the limit of the first filter.
    #[test]
    fn largest_row_limits_the_first_filter() {
        let ones = [160u16; 3];
        let limits = |largest| Sized::<false> { ones: &ones, active: None, part: 0.6 / 1.4, larger: 2.5, largest, across: 0 };
        assert!(limits(160.0).half(0) < 100 && limits(f64::INFINITY).half(0) > 120);
        assert_eq!(limits(400.0).half(0), limits(f64::INFINITY).half(0));
    }

    #[test]
    fn equal_and_empty_rows() {
        assert_eq!(alike(&vec![0; 5000 * 256], 0.5, 4), []);
        let row: [u8; 256] = std::array::from_fn(|k| (k % 40 == 0) as u8 * 3);
        assert_eq!(alike(&vec![row; 5000].concat(), 1.0, 4).len(), 5000 * 4999 / 2);
    }

    #[test]
    fn cross_and_incremental_index_match_truth() {
        let all = rows(6000);
        let (queries, corpus) = (&all[..300], &all[300..]);
        let mut want = Vec::new();
        for (qi, q) in queries.iter().enumerate() {
            for (ci, c) in corpus.iter().enumerate() {
                let both: u32 = q.iter().zip(c).map(|(a, b)| (a & b).count_ones()).sum();
                let either: u32 = q.iter().zip(c).map(|(a, b)| (a | b).count_ones()).sum();
                if both > 0 && both as f64 / either as f64 >= 0.75 - 1e-12 {
                    want.push((qi as u32, ci as u32));
                }
            }
        }
        want.sort_unstable();

        let mut got_cross: Vec<(u32, u32)> = cross(queries.as_flattened(), corpus.as_flattened(), 0.75, 4)
            .into_iter()
            .map(|(q, c, _)| (q, c))
            .collect();
        got_cross.sort_unstable();
        assert_eq!(got_cross, want);

        let mut idx = Index::with_params(0.75, 65.0);
        for c in corpus {
            idx.insert(c);
        }
        let mut got_idx = Vec::new();
        for (qi, q) in queries.iter().enumerate() {
            for (ci, sim) in idx.query(q, 0.75) {
                assert!(sim >= 0.75 - 1e-6);
                got_idx.push((qi as u32, ci));
            }
        }
        got_idx.sort_unstable();
        assert!(got_idx.iter().all(|p| want.binary_search(p).is_ok()));
        assert!(got_idx.len() as f64 >= 0.96 * want.len() as f64, "{} vs {}", got_idx.len(), want.len());
    }

    /// At a low limit the tables cost more than all pairs, and the search must notice and miss nothing.
    #[test]
    fn low_limits_compare_all_pairs() {
        let data = rows(5200);
        let mut want = slow(&data, 0.15);
        want.sort_unstable_by_key(|pair| (pair.0, pair.1));
        for early in [false, true] {
            let (mut got, counts) = wide(data.as_flattened(), 256, 0.15, early, 4);
            assert!(counts.compared >= (data.len() * (data.len() - 1) / 2) as u64);
            assert!(counts.checked >= want.len() as u64);
            got.sort_unstable_by_key(|pair| (pair.0, pair.1));
            assert_eq!(got, want);
        }
    }

    /// Rows that are all somewhat alike, as signs of embeddings are, meet in most tables, also with five lanes.
    #[test]
    fn crowded_rows_compare_all_pairs() {
        let mut state = 5u64;
        let mut random = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let base: [u8; 256] = std::array::from_fn(|_| random() as u8);
        let data: Vec<[u8; 256]> = (0..5000).map(|_| base.map(|byte| byte ^ (random() & random() & random()) as u8)).collect();
        let mut want = slow(&data, 0.64);
        want.sort_unstable_by_key(|pair| (pair.0, pair.1));
        assert!(want.len() > 1000);
        for early in [false, true] {
            let (mut got, counts) = wide(data.as_flattened(), 256, 0.64, early, 4);
            assert!(counts.compared >= (data.len() * (data.len() - 1) / 2) as u64);
            assert!(counts.checked >= want.len() as u64);
            got.sort_unstable_by_key(|pair| (pair.0, pair.1));
            assert_eq!(got, want);
        }
    }

    #[test]
    fn low_jaccard_3lane_recovers_high_recall() {
        let data = rows(5200);
        let want = slow(&data, 0.22);
        let got = alike(data.as_flattened(), 0.22, 4);
        assert!(got.len() as f64 >= 0.92 * want.len() as f64, "low-J recall: {} of {}", got.len(), want.len());
    }

    /// Above the size that `cross` compares in full, rows with few ones need tables of their own.
    #[test]
    fn large_cross_finds_sparse_rows() {
        let all = rows(14_000);
        for cut in [5_000, 7_000] {
            let (queries, corpus) = all.split_at(cut);
            assert!(queries.len() * corpus.len() > 40_000_000);
            let want: Vec<_> = slow(&all, 0.8).into_iter().filter(|&(i, j, _)| (i as usize) < cut && j as usize >= cut).collect();
            let mut got = cross(queries.as_flattened(), corpus.as_flattened(), 0.8, 4);
            got.sort_unstable_by_key(|pair| (pair.0, pair.1));
            got.iter_mut().for_each(|pair| pair.1 += cut as u32);
            assert!(got.iter().all(|pair| want.contains(pair)), "wrong pair");
            assert!(got.windows(2).all(|pair| (pair[0].0, pair[0].1) < (pair[1].0, pair[1].1)), "listed twice");
            assert!(got.len() as f64 >= 0.97 * want.len() as f64, "{} of {}", got.len(), want.len());
            let few = |pairs: &[(u32, u32, f32)]| pairs.iter().filter(|pair| all[pair.0 as usize].iter().map(|b| b.count_ones()).sum::<u32>() < 60).count();
            assert!(few(&want) > 20 && few(&got) as f64 >= 0.95 * few(&want) as f64, "{} of {} sparse", few(&got), few(&want));
        }
    }

    /// Queries and corpus share one index above the size that `cross` compares in full. Pairs within
    /// either set must not reach the caller.
    #[test]
    fn large_cross_finds_only_cross_pairs() {
        let all = rows(34_168);
        let (queries, corpus) = all.split_at(1_300);
        assert!(queries.len() * corpus.len() > 40_000_000);
        let mut want = Vec::new();
        for (qi, q) in queries.iter().enumerate() {
            for (ci, c) in corpus.iter().enumerate() {
                let both: u32 = q.iter().zip(c).map(|(a, b)| (a & b).count_ones()).sum();
                let either: u32 = q.iter().zip(c).map(|(a, b)| (a | b).count_ones()).sum();
                if both > 0 && both as f64 / either as f64 >= 0.8 - 1e-12 {
                    want.push((qi as u32, ci as u32));
                }
            }
        }
        want.sort_unstable();
        let mut got: Vec<(u32, u32)> = cross(queries.as_flattened(), corpus.as_flattened(), 0.8, 4).into_iter().map(|(q, c, _)| (q, c)).collect();
        got.sort_unstable();
        assert!(got.windows(2).all(|pair| pair[0] < pair[1]), "listed twice");
        assert!(got.iter().all(|pair| want.binary_search(pair).is_ok()), "a pair is not a cross pair or not similar enough");
        assert!(got.len() as f64 >= 0.95 * want.len() as f64, "{} of {}", got.len(), want.len());
    }

    #[test]
    fn wide_rows_are_exact() {
        let (first, second) = (rows(5_000), rows(10_000));
        for bytes in [21, 64, 128, 512] {
            let data: Vec<u8> = first.iter().zip(&second[5_000..]).flat_map(|(a, b)| [*a, *b].concat()[256 - bytes / 2..][..bytes].to_vec()).collect();
            let row = |i: usize| &data[i * bytes..(i + 1) * bytes];
            let mut want = Vec::new();
            for i in 0..5_000 {
                for j in i + 1..5_000 {
                    let (mut both, mut either) = (0, 0);
                    for (a, b) in row(i).iter().zip(row(j)) {
                        both += (a & b).count_ones();
                        either += (a | b).count_ones();
                    }
                    if both > 0 && both as f64 / either as f64 >= 0.7 - 1e-12 {
                        want.push((i as u32, j as u32, both as f32 / either as f32));
                    }
                }
            }
            let mut got = alike_wide(&data, bytes, 0.7, 4);
            got.sort_unstable_by_key(|pair| (pair.0, pair.1));
            assert!(got.iter().all(|pair| want.binary_search_by_key(&(pair.0, pair.1), |t| (t.0, t.1)).is_ok_and(|at| want[at] == *pair)), "wrong pair at {bytes}");
            assert!(got.len() as f64 >= 0.95 * want.len() as f64, "{} of {} at {bytes}", got.len(), want.len());
        }
    }

    #[test]
    fn alike_file_matches_in_memory_across_tiles() {
        let data = rows(640);
        let want: Vec<(u64, u64, f32)> = slow(&data, 0.75)
            .into_iter()
            .map(|(i, j, s)| (i as u64, j as u64, s))
            .collect();
        let path = std::env::temp_dir().join(format!("fastscan-alike-file-{}.fp", std::process::id()));
        std::fs::write(&path, data.as_flattened()).unwrap();
        let mut got = Vec::new();
        let count = alike_file(&path, 192, 0.75, 4, |i, j, s| got.push((i, j, s))).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(count as usize, got.len());
        got.sort_unstable_by_key(|p| (p.0, p.1));
        assert_eq!(got, want);
    }
}
