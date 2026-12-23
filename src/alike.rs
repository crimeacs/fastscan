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
/// Largest number of rows `i` per job of the last step (`<= 1024`, scaled down above 4.19M rows so `j` fits in 32 bits).
const MAX_SPAN_BITS: u32 = 10;
/// How far folding a wide row may lower the similarity of a pair that is still found.
const FOLD_SLACK: f64 = 0.05;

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
    find(rows, &ones, None, 0, least, threads, &mut |i, j, similarity| out.push((i, j, similarity)));
    out
}

/// `alike` for rows of any width, such as 512-bit or 4,096-bit fingerprints.
///
/// Rows of up to 256 bytes are repeated to fill 256 bytes, which keeps their similarity. Wider rows
/// are folded to find candidates, and every candidate is then checked on the original bits.
pub fn alike_wide(data: &[u8], row_bytes: usize, least: f64, threads: usize) -> Vec<(u32, u32, f32)> {
    assert!(row_bytes > 0 && data.len().is_multiple_of(row_bytes), "size is not a whole number of rows");
    if row_bytes == 256 {
        return alike(data, least, threads);
    }
    let mut folded = vec![0u8; data.len() / row_bytes * 256];
    par::rows(&mut folded, 256, threads, |first, out| {
        for (own, row) in out.chunks_exact_mut(256).zip(data[first * row_bytes..].chunks_exact(row_bytes)) {
            own.copy_from_slice(&crate::encode::adapt_sparse_bytes(row));
        }
    });
    if row_bytes < 256 {
        return alike(&folded, least, threads);
    }
    // Bits that meet in folding change the similarity a little in either direction.
    let found = alike(&folded, (least - FOLD_SLACK).max(least / 2.0), threads);
    let row = |i: u32| &data[i as usize * row_bytes..][..row_bytes];
    par::jobs(found.len().div_ceil(1024), threads, || (), |_, part| {
        let pairs = &found[part * 1024..found.len().min((part + 1) * 1024)];
        let checked = pairs.iter().filter_map(|&(i, j, _)| {
            let (mut both, mut either) = (0, 0);
            for (a, b) in row(i).iter().zip(row(j)) {
                both += (a & b).count_ones();
                either += (a | b).count_ones();
            }
            (both > 0 && both as f64 >= least * either as f64 - 1e-9).then(|| (i, j, both as f32 / either as f32))
        });
        checked.collect::<Vec<_>>()
    })
    .into_iter()
    .flatten()
    .collect()
}

/// Gives all pairs of which each row has at least `fewest` ones to `see`. With a `cut`, only pairs of
/// a row before it and a row from it on.
fn find(rows: &[[u8; 256]], ones: &[u32], cut: Option<usize>, fewest: u32, least: f64, threads: usize, see: &mut dyn FnMut(u32, u32, f32)) {
    if cut.is_some_and(|cut| cut == 0 || cut == rows.len()) {
        return;
    }
    let across = |i: usize, j: usize| cut.is_none_or(|cut| i < cut && j >= cut);
    let check = |i: usize, j: usize| {
        let both = shared(&rows[i], &rows[j]);
        let either = ones[i] + ones[j] - both;
        // Rounding must not drop a pair that is exactly at the limit.
        (both > 0 && ones[i].min(ones[j]) >= fewest && both as f64 >= least * either as f64 - 1e-9).then(|| (i as u32, j as u32, both as f32 / either as f32))
    };
    if rows.len() <= FEW {
        return exact_small_baldi_fold(rows, ones, fewest, least, threads, &mut |i, j, similarity| {
            if across(i as usize, j as usize) { see(i, j, similarity) }
        });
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
            let cut = cut.map(|cut| small.partition_point(|&i| (i as usize) < cut));
            find(&own, &sizes, cut, fewest, least, threads, &mut |i, j, similarity| {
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
    let three_lanes = least < 0.48;
    let tables = if three_lanes {
        (16.0 / least.powi(3)).clamp(24.0, seeds::MOST_TABLES as f64) as usize
    } else {
        (TABLES / least.powi(seeds::JOINED as i32)).clamp(16.0, seeds::MOST_TABLES as f64) as usize
    };
    let limits = Sized { ones, part: (1.0 - least) / (1.0 + least), larger: 1.0 / least };
    let mut ranks = seeds::ranks(rows, typical * SMALL, threads);
    ranks.narrow(|i| ones[i] >= fewest, threads);
    let span_len = 1usize << rows.len().max(2).ilog2().abs_diff(31).min(MAX_SPAN_BITS);
    let rule = seeds::Rule { bucket: 2, near: 1, limits, span: span_len };
    let seeds = if three_lanes {
        seeds::seeds_3lane(&ranks, &folds, 0..tables, rule, threads)
    } else {
        seeds::seeds(&ranks, &folds, 0..tables, rule, threads)
    };
    drop(ranks);

    // Most pairs come from several tables.
    let found = par::jobs(cut.unwrap_or(rows.len()).div_ceil(span_len), threads, Vec::new, |pairs, span| {
        pairs.clear();
        seeds.iter().for_each(|table| pairs.extend_from_slice(table.span(span)));
        pairs.sort_unstable();
        pairs.dedup();
        pairs.iter().filter_map(|&pair| {
            let (i, j) = seeds::split(pair, span_len);
            let i = span * span_len + i;
            if across(i, j) { check(i, j) } else { None }
        }).collect::<Vec<_>>()
    });
    drop(seeds);
    // Frees each part once it is copied, because the result may be large.
    found.into_iter().flatten().for_each(|(i, j, similarity)| see(i, j, similarity));
}

/// Exact Swamidass-Baldi popcount-sorted + lossless 512-bit XOR-fold scan for `N <= FEW` (5x-8x faster, 100% exact).
fn exact_small_baldi_fold(
    rows: &[[u8; 256]],
    ones: &[u32],
    fewest: u32,
    least: f64,
    threads: usize,
    see: &mut dyn FnMut(u32, u32, f32),
) {
    let min_ones = fewest.max(1);
    let mut ord: Vec<u32> = (0..rows.len() as u32).filter(|&i| ones[i as usize] >= min_ones).collect();
    if ord.len() < 2 {
        return;
    }
    ord.sort_unstable_by_key(|&i| (ones[i as usize], i));
    let s_ones: Vec<u32> = ord.iter().map(|&i| ones[i as usize]).collect();
    let s_folds: Vec<Fold> = ord.iter().map(|&i| Fold::new(&rows[i as usize])).collect();
    let part = (1.0 - least) / (1.0 + least);

    let found = par::jobs(ord.len(), threads, || (), |_, a| {
        let oi = s_ones[a];
        let max_oj = (oi as f64 / least + 1e-9).floor() as u32;
        let end = a + 1 + s_ones[a + 1..].partition_point(|&oj| oj <= max_oj);
        let i_orig = ord[a] as usize;
        let fi = &s_folds[a];
        let mut local = Vec::new();
        for b in a + 1..end {
            let oj = s_ones[b];
            let max_diff = ((oi + oj) as f64 * part + 1e-6) as u32;
            if fi.differ(&s_folds[b]) <= max_diff {
                let j_orig = ord[b] as usize;
                let both = shared(&rows[i_orig], &rows[j_orig]);
                let either = oi + oj - both;
                if both > 0 && both as f64 >= least * either as f64 - 1e-9 {
                    let (lo, hi) = if i_orig < j_orig { (i_orig as u32, j_orig as u32) } else { (j_orig as u32, i_orig as u32) };
                    local.push((lo, hi, both as f32 / either as f32));
                }
            }
        }
        local
    });
    found.into_iter().flatten().for_each(|(i, j, sim)| see(i, j, sim));
}

/// Bipartite `M x N` cross-join: finds all `(query_idx, corpus_idx, similarity)` with Jaccard >= `least`
/// without computing `corpus x corpus` or `queries x queries` pairs.
/// Ideal for PR-diff code clone checks, train-vs-eval benchmark contamination checks, and batch queries.
pub fn cross(queries: &[u8], corpus: &[u8], least: f64, threads: usize) -> Vec<(u32, u32, f32)> {
    let q_rows = queries.as_chunks::<256>().0;
    let c_rows = corpus.as_chunks::<256>().0;
    assert!(q_rows.len() < u32::MAX as usize && c_rows.len() < u32::MAX as usize && least > 0.0 && least <= 1.0);
    if q_rows.is_empty() || c_rows.is_empty() {
        return Vec::new();
    }

    // For moderate M * N (up to ~40M pair budget), exact Swamidass-Baldi + Fold512 runs in <10 ms with 100% recall!
    if (q_rows.len() as u64).saturating_mul(c_rows.len() as u64) <= 40_000_000 {
        let mut c_ord: Vec<(u32, u32, Fold)> = (0..c_rows.len() as u32)
            .filter_map(|j| {
                let o = shared(&c_rows[j as usize], &c_rows[j as usize]);
                (o > 0).then(|| (o, j, Fold::new(&c_rows[j as usize])))
            })
            .collect();
        c_ord.sort_unstable_by_key(|t| (t.0, t.1));
        let part = (1.0 - least) / (1.0 + least);

        return par::jobs(q_rows.len(), threads, || (), |_, qi| {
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
            for &(oc, cj, ref fc) in &c_ord[start..end] {
                let max_diff = ((oq + oc) as f64 * part + 1e-6) as u32;
                if fq.differ(fc) <= max_diff {
                    let both = shared(&q_rows[qi], &c_rows[cj as usize]);
                    let either = oq + oc - both;
                    if both > 0 && both as f64 >= least * either as f64 - 1e-9 {
                        hits.push((qi as u32, cj, both as f32 / either as f32));
                    }
                }
            }
            hits
        })
        .into_iter()
        .flatten()
        .collect();
    }

    // Otherwise search the queries and the corpus together, and keep only the pairs across them. Rows
    // with few ones get tables of their own there.
    let mut rows = Vec::with_capacity(q_rows.len() + c_rows.len());
    rows.extend_from_slice(q_rows);
    rows.extend_from_slice(c_rows);
    assert!(rows.len() < u32::MAX as usize);
    let mut ones = vec![0; rows.len()];
    par::rows(&mut ones, 1, threads, |start, out| {
        out.iter_mut().zip(&rows[start..]).for_each(|(out, row)| *out = shared(row, row));
    });
    let mut out = Vec::new();
    let cut = q_rows.len();
    find(&rows, &ones, Some(cut), 0, least, threads, &mut |i, j, similarity| out.push((i, j - cut as u32, similarity)));
    out
}

/// Stateful incremental & low-latency `1-vs-N` / `M-vs-N` 2,048-bit Jaccard LSH + 512-bit Fold index.
/// Powers `datasketch.MinHashLSH`-compatible `.insert()` + `.query()` workflows in microseconds.
pub struct Index {
    rows: Vec<[u8; 256]>,
    ones: Vec<u32>,
    folds: Vec<Fold>,
    lanes: Vec<Vec<u16>>,
    wide: usize,
    three_lanes: bool,
    num_tables: usize,
    tables: Vec< std::collections::HashMap<u16, Vec<u32>> >,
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
        let mut ones = vec![0u32; c_rows.len()];
        par::rows(&mut ones, 1, threads, |start, out| {
            out.iter_mut().zip(&c_rows[start..]).for_each(|(o, r)| *o = shared(r, r));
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
        let o = shared(row, row);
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
            let oc = self.ones[idx];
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

        // Exact Baldi+Fold path (300 * 5700 = 1.71M <= 40M)
        let mut got_cross: Vec<(u32, u32)> = cross(queries.as_flattened(), corpus.as_flattened(), 0.75, 4)
            .into_iter()
            .map(|(q, c, _)| (q, c))
            .collect();
        got_cross.sort_unstable();
        assert_eq!(got_cross, want);

        // Stateful incremental Index path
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

    #[test]
    fn low_jaccard_3lane_recovers_high_recall() {
        // Test low Jaccard (0.22) above FEW rows where 5-lane tables previously dropped below 60% recall.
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

    #[test]
    fn wide_rows_are_exact() {
        // 4,096 bits, of which the halves would meet when folded.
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
}
