//! Seeds: pairs of rows that are probably similar.
//!
//! A lane is a short random list of bits, and a row's rank in it is the position of its first set
//! bit. Similar rows often have equal ranks. A table joins five lanes, and holds only rows whose
//! ranks there have a small sum: they agree in it much more often, because few bits had to be
//! clear in both. Rows with equal ranks form a bucket. Small buckets are dropped, because few of
//! their pairs are similar, and the mates in the others are compared by their folds.

use crate::par;
use crate::simd::{self, Columns, Fold, GROUP, Half};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// How many comparisons a search made, to set against the number of all pairs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Comparisons of the summaries of two rows, or only of their first halves. A pair that meets in several
    /// tables counts each time.
    pub compared: u64,
    /// Comparisons of two whole rows.
    pub checked: u64,
}

/// `Counts` that all threads add to.
#[derive(Default)]
pub(crate) struct Tally {
    compared: AtomicU64,
    checked: AtomicU64,
}

impl Tally {
    pub fn add(&self, compared: u64, checked: u64) {
        self.compared.fetch_add(compared, Relaxed);
        self.checked.fetch_add(checked, Relaxed);
    }

    pub fn counts(&self) -> Counts {
        Counts { compared: self.compared.load(Relaxed), checked: self.checked.load(Relaxed) }
    }
}

/// Lanes per table.
pub const JOINED: usize = 5;
/// Lanes per place in a table. A prime, so that two tables share at most one lane.
const SIDE: usize = 23;
pub const MOST_TABLES: usize = SIDE * SIDE;
/// Rows per job.
const CHUNK: usize = 1024;
/// Thousands of equal rows would meet in most tables, and need far more memory for seeds than for
/// the result. In buckets of so many rows, only the first tables report pairs that are nearly equal.
const CROWD: usize = 1000;
const FIRST: usize = 24;
/// Pairs per worker buffer before sorting, deduplicating, and storing in 4 bytes/pair.
/// Kept at 64K (`512 KB`/thread) instead of 4M (`33.5 MB`/thread) to bound multi-thread peak RAM.
const MANY: usize = 1 << 16;
/// Tables per wave before checking cross-table seed volume for compaction.
const WAVE_TABLES: usize = 48;
/// Rows whose folds are fetched ahead of the one at work.
const AHEAD: usize = 24;
/// About how many pairs of one bucket are compared in full at once.
const MATES: usize = 1 << 12;
/// Counts for one thing, used in turn.
const WAYS: usize = 4;
/// Tables per job. More would leave threads idle at the end, fewer would scatter the seeds of a span.
const FEW: usize = 4;

/// Vector-friendly 5-bit packed lane for `CHUNK` (1,024) ranks in `0..=31`:
/// `640 bytes` (`512B` low nibbles + `128B` top bits) instead of `1,024 bytes` (`37.5%` RAM reduction).
#[derive(Clone, Copy)]
#[repr(align(16))]
struct PackedLane {
    lo: [u8; 512],
    hi: [u8; 128],
}

impl PackedLane {
    #[inline(always)]
    fn pack(src: &[u8; CHUNK]) -> Self {
        let mut lo = [0u8; 512];
        let mut hi = [0u8; 128];
        for k in 0..512 {
            lo[k] = (src[k] & 0x0f) | ((src[k + 512] & 0x0f) << 4);
        }
        for k in 0..128 {
            hi[k] = ((src[k] >> 4) & 1)
                | (((src[k + 128] >> 4) & 1) << 1)
                | (((src[k + 256] >> 4) & 1) << 2)
                | (((src[k + 384] >> 4) & 1) << 3)
                | (((src[k + 512] >> 4) & 1) << 4)
                | (((src[k + 640] >> 4) & 1) << 5)
                | (((src[k + 768] >> 4) & 1) << 6)
                | (((src[k + 896] >> 4) & 1) << 7);
        }
        Self { lo, hi }
    }

    #[inline(always)]
    fn unpack(&self, dst: &mut [u8; CHUNK]) {
        for k in 0..128 {
            let h = self.hi[k];
            let l0 = self.lo[k];
            let l1 = self.lo[k + 128];
            let l2 = self.lo[k + 256];
            let l3 = self.lo[k + 384];
            dst[k] = (l0 & 0x0f) | ((h << 4) & 0x10);
            dst[k + 128] = (l1 & 0x0f) | ((h << 3) & 0x10);
            dst[k + 256] = (l2 & 0x0f) | ((h << 2) & 0x10);
            dst[k + 384] = (l3 & 0x0f) | ((h << 1) & 0x10);
            dst[k + 512] = (l0 >> 4) | (h & 0x10);
            dst[k + 640] = (l1 >> 4) | ((h >> 1) & 0x10);
            dst[k + 768] = (l2 >> 4) | ((h >> 2) & 0x10);
            dst[k + 896] = (l3 >> 4) | ((h >> 3) & 0x10);
        }
    }
}

/// Ranks of the rows that take part.
pub struct Ranks(Vec<Chunk>);

struct Chunk {
    /// Row numbers, and by lane the 5-bit packed ranks of these rows.
    rows: Vec<u32>,
    ranks: Vec<PackedLane>,
}

impl Chunk {
    /// Unpacks the lanes that a table joins into thread-local L1 cache buffers.
    #[inline(always)]
    fn unpack_lanes(&self, table: usize, three_lanes: bool, buf: &mut [[u8; CHUNK]; JOINED]) {
        if three_lanes {
            self.ranks[table % SIDE].unpack(&mut buf[0]);
            self.ranks[SIDE + (table + table / SIDE) % SIDE].unpack(&mut buf[1]);
            self.ranks[2 * SIDE + (table + (table / SIDE) * 2 + table / (SIDE * SIDE)) % SIDE].unpack(&mut buf[2]);
            // buf[3] and buf[4] remain zeroed when three_lanes == true
        } else {
            for q in 0..JOINED {
                self.ranks[q * SIDE + (table + table / SIDE * q) % SIDE].unpack(&mut buf[q]);
            }
        }
    }
}

impl Ranks {
    /// Leaves out all rows but those to `keep`, and repacks surviving chunks densely to actually free RAM.
    pub fn narrow(&mut self, keep: impl Fn(usize) -> bool + Sync, threads: usize) {
        let num_lanes = self.0.first().map_or(0, |c| c.ranks.len());
        if num_lanes == 0 {
            return;
        }
        // Filter each chunk in parallel first
        par::rows(&mut self.0, 1, threads, |_, chunks| {
            let mut tmp = [0u8; CHUNK];
            let mut out = [0u8; CHUNK];
            for Chunk { rows, ranks } in chunks {
                let places: Vec<u16> = (0..rows.len()).filter(|&place| keep(rows[place] as usize)).map(|place| place as u16).collect();
                if places.len() == rows.len() {
                    continue;
                }
                if places.is_empty() {
                    *rows = Vec::new();
                    *ranks = Vec::new();
                    continue;
                }
                for packed in ranks.iter_mut() {
                    packed.unpack(&mut tmp);
                    out.fill(0);
                    for (to, &from) in places.iter().enumerate() {
                        out[to] = tmp[from as usize % CHUNK];
                    }
                    *packed = PackedLane::pack(&out);
                }
                *rows = places.iter().map(|&place| rows[place as usize]).collect();
            }
        });
        self.0.retain(|c| !c.rows.is_empty());

        // If average chunk occupancy fell below 55%, compact surviving rows into dense 1024-row chunks to release heap!
        let total_rows: usize = self.0.iter().map(|c| c.rows.len()).sum();
        if total_rows == 0 {
            self.0 = Vec::new();
            return;
        }
        let ideal_chunks = total_rows.div_ceil(CHUNK);
        if ideal_chunks * 10 < self.0.len() * 6 {
            let mut flat_rows = Vec::with_capacity(total_rows);
            // Unpack chunk-by-chunk into dense chunks of 1024 rows
            let mut src_chunks = std::mem::take(&mut self.0);
            for c in &src_chunks {
                flat_rows.extend_from_slice(&c.rows);
            }
            let mut new_chunks: Vec<Chunk> = flat_rows
                .chunks(CHUNK)
                .map(|r| Chunk {
                    rows: r.to_vec(),
                    ranks: Vec::with_capacity(num_lanes),
                })
                .collect();
            drop(flat_rows);

            let mut src_tmp = [0u8; CHUNK];
            let mut dst_tmp = [0u8; CHUNK];
            for lane_idx in 0..num_lanes {
                let mut dst_c = 0usize;
                let mut dst_off = 0usize;
                dst_tmp.fill(0);
                for sc in &src_chunks {
                    sc.ranks[lane_idx].unpack(&mut src_tmp);
                    for k in 0..sc.rows.len() {
                        dst_tmp[dst_off] = src_tmp[k];
                        dst_off += 1;
                        if dst_off == CHUNK {
                            new_chunks[dst_c].ranks.push(PackedLane::pack(&dst_tmp));
                            dst_c += 1;
                            dst_off = 0;
                            dst_tmp.fill(0);
                        }
                    }
                }
                if dst_off > 0 {
                    new_chunks[dst_c].ranks.push(PackedLane::pack(&dst_tmp));
                }
            }
            src_chunks.clear();
            drop(src_chunks);
            self.0 = new_chunks;
        }
    }
}

/// Bits in which folds may differ.
pub trait Limits: Copy + Sync {
    /// The first halves of row `i` and any other.
    fn half(&self, i: usize) -> u32;
    /// Whole folds of rows `i` and `j`.
    fn most(&self, i: usize, j: usize) -> u32;
    /// Fewer than this are nearly equal rows.
    fn equal(&self) -> u32;
    /// In a search between two sets of rows, the number of rows of the first set, which come first.
    /// Only pairs with one row from either set are then compared. Zero, the default, compares every
    /// pair, for a search within one set.
    #[inline(always)]
    fn across(&self) -> u32 {
        0
    }
}

/// Which rows and pairs become seeds.
#[derive(Clone, Copy)]
pub struct Rule<L> {
    /// Smallest bucket worth reading.
    pub bucket: u32,
    pub near: u32,
    pub limits: L,
    /// Rows `i` per list of seeds.
    pub span: usize,
}

/// Pairs of bucket mates in these `tables` that `rule` lets through, joining 3 lanes instead of 5
/// for low-Jaccard unordered searches (`least < 0.48`) where 5-lane collision rates fall as `T^5`.
pub fn seeds_3lane(ranks: &Ranks, folds: &[Fold], tables: Range<usize>, rule: Rule<impl Limits>, threads: usize) -> Vec<Seeds> {
    seeds_counted::<true, false>(ranks, folds, tables, rule, Vec::new(), threads).0
}

/// What a search did, to judge what the rest of it will cost.
#[derive(Clone, Copy, Default, Debug)]
pub struct Effort {
    pub tables: u64,
    /// Rows entered into the tables.
    pub entries: u64,
    /// Pairs of bucket mates.
    pub mates: u64,
    /// Those of which the first halves of the folds are close.
    pub close: u64,
    /// Those that became seeds. A pair counts once in every table where it does.
    pub seeds: u64,
}

impl Effort {
    pub fn add(&mut self, other: Effort) {
        self.tables += other.tables;
        self.entries += other.entries;
        self.mates += other.mates;
        self.close += other.close;
        self.seeds += other.seeds;
    }
}

/// Pairs `i < j`, in groups of `span` rows `i`, and where each group ends. A pair is one number: `j`
/// in the low bits, and above them the place of `i` in its group.
pub struct Seeds {
    pub pairs: Vec<u32>,
    pub ends: Vec<u32>,
}

impl Seeds {
    /// Calls `see` with all rows in pairs.
    pub fn rows(&self, span: usize, mut see: impl FnMut(usize)) {
        for part in 0..self.ends.len() {
            for &pair in self.span(part) {
                let (i, j) = split(pair, span);
                see(part * span + i);
                see(j);
            }
        }
    }

    pub fn span(&self, span: usize) -> &[u32] {
        let first = if span == 0 { 0 } else { self.ends[span - 1] };
        &self.pairs[first as usize..self.ends[span] as usize]
    }
}

/// The bits of each lane. `wide` bits share a rank, so that sparse rows have small ranks too.
fn lanes_count(wide: usize, count: usize) -> Vec<Vec<u16>> {
    let mut state = 117649u64;
    let mut order: Vec<u16> = Vec::new();
    let size = simd::RANKS * wide;
    (0..count)
        .map(|_| {
            // Lanes from one shuffle have no common bits.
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

/// Ranks of all rows. Most have about `typical` ones.
pub fn ranks(rows: &[[u8; 256]], typical: f64, threads: usize) -> Ranks {
    ranks_indexed(rows.len(), None, false, false, typical, threads, |i| &rows[i])
}

/// Zero-copy, active-subset, 5-bit packed `Ranks` builder.
/// - When `active` is `Some(ids)`, only those rows are transposed and stored.
/// - When `keep_active_ids` is `true` (used by `join`), `Chunk.rows` keeps global IDs `ids[..]`;
///   when `false` (used by `alike`), `Chunk.rows` uses dense `0..ids.len()` local IDs so `folds` only allocates `ids.len()`.
/// - When `three_lanes` is `true`, only `3 * SIDE = 69` lanes (`44.16 B/row`) are computed and stored instead of `115`.
pub fn ranks_indexed<'a>(
    count: usize,
    active: Option<&[u32]>,
    keep_active_ids: bool,
    three_lanes: bool,
    typical: f64,
    threads: usize,
    get_row: impl Fn(usize) -> &'a [u8; 256] + Sync,
) -> Ranks {
    let wide = (200.0 / typical).round().clamp(1.0, 32.0) as usize;
    let lane_total = if three_lanes { 3 * SIDE } else { JOINED * SIDE };
    let lanes = lanes_count(wide, lane_total);
    let n = active.map_or(count, |a| a.len());
    let state = || (Columns::new(CHUNK / GROUP), Box::new([[0u8; 256]; GROUP]));
    Ranks(par::jobs(n.div_ceil(CHUNK), threads, state, |(columns, gather), chunk| {
        let own = chunk * CHUNK..n.min((chunk + 1) * CHUNK);
        let chunk_len = own.len();
        for g in 0..columns.0.len() {
            let start = g * GROUP;
            if start >= chunk_len {
                columns.0[g].fill(0);
            } else {
                let take = (chunk_len - start).min(GROUP);
                for r in 0..take {
                    let src_idx = match active {
                        Some(ids) => ids[own.start + start + r] as usize,
                        None => own.start + start + r,
                    };
                    gather[r] = *get_row(src_idx);
                }
                for r in take..GROUP {
                    gather[r] = [0u8; 256];
                }
                columns.fill_group(g, gather);
            }
        }
        let mut raw_rank = [0u8; CHUNK];
        let mut packed_lanes = Vec::with_capacity(lanes.len());
        for lane in &lanes {
            for (group, dst) in raw_rank.as_chunks_mut::<GROUP>().0.iter_mut().enumerate() {
                simd::ranks(&columns.0[group], lane, wide, dst);
            }
            packed_lanes.push(PackedLane::pack(&raw_rank));
        }
        let chunk_rows = match (active, keep_active_ids) {
            (Some(ids), true) => ids[own].to_vec(),
            _ => (own.start as u32..own.end as u32).collect(),
        };
        Chunk {
            rows: chunk_rows,
            ranks: packed_lanes,
        }
    }))
}

/// Buffers for one table, sized dynamically to actual occupancy instead of pre-allocating `4 * N` bytes per thread.
struct Work {
    /// Dynamically holds only rows matching `sum(ranks) < 31` (`~1-6%` of `N`), eliminating `72 * N` bytes across 18 threads.
    entries: Vec<u32>,
    chunk_ends: Vec<usize>,
    /// Unpacked L1 cache buffer for 5 lanes of the current 1,024-row chunk (`5 KB`).
    lane_buf: Box<[[u8; CHUNK]; JOINED]>,
    /// Size of each bucket, up to 255. WAYS counts share the work.
    sizes: Vec<u8>,
    /// Number of each bucket among those kept, from 1, or 0.
    numbers: Vec<u16>,
    /// Rows by kept bucket, and where each bucket ends (`kept: Vec<[u32; 2]>` completely eliminated!).
    rows: Vec<u32>,
    ends: Vec<u32>,
    /// Folds of one bucket, by halves.
    halves: [Vec<Half>; 2],
    mates: Vec<[u32; 2]>,
    /// Pairs found but not yet stored are the first `found` (capped at `MANY = 256K` = `2 MB`/thread).
    pairs: Vec<[u32; 2]>,
    found: usize,
    effort: Effort,
}

/// Pairs of bucket mates in these `tables` that `rule` lets through.
pub fn seeds(ranks: &Ranks, folds: &[Fold], tables: Range<usize>, rule: Rule<impl Limits>, threads: usize) -> Vec<Seeds> {
    seeds_counted::<false, false>(ranks, folds, tables, rule, Vec::new(), threads).0
}

pub(crate) fn merge_dedup_seeds(batches: &[Seeds], num_spans: usize, threads: usize) -> Seeds {
    if batches.is_empty() {
        return Seeds { pairs: Vec::new(), ends: vec![0; num_spans] };
    }
    if batches.len() == 1 {
        let b = &batches[0];
        return Seeds { pairs: b.pairs.clone(), ends: b.ends.clone() };
    }
    // Group spans into `<= 4 * threads` coarse chunks so we do ~72 allocations instead of thousands!
    let group_spans = num_spans.div_ceil((threads * 4).max(1)).max(1);
    let num_groups = num_spans.div_ceil(group_spans);
    let parts: Vec<(Vec<u32>, Vec<u32>)> = par::jobs(num_groups, threads, Vec::new, |buf, g| {
        let s_start = g * group_spans;
        let s_end = ((g + 1) * group_spans).min(num_spans);
        let mut g_pairs = Vec::new();
        let mut g_ends = Vec::with_capacity(s_end - s_start);
        for s in s_start..s_end {
            let total: usize = batches.iter().map(|b| b.span(s).len()).sum();
            if total > 0 {
                buf.clear();
                buf.reserve(total);
                for b in batches {
                    buf.extend_from_slice(b.span(s));
                }
                buf.sort_unstable();
                buf.dedup();
                g_pairs.extend_from_slice(buf);
            }
            g_ends.push(g_pairs.len() as u32);
        }
        (g_pairs, g_ends)
    });
    let total_pairs: usize = parts.iter().map(|(p, _)| p.len()).sum();
    let mut pairs = Vec::with_capacity(total_pairs);
    let mut ends = Vec::with_capacity(num_spans);
    for (g_pairs, g_ends) in parts {
        let base = pairs.len() as u32;
        pairs.extend_from_slice(&g_pairs);
        ends.extend(g_ends.into_iter().map(|e| base + e));
    }
    Seeds { pairs, ends }
}

pub(crate) fn tallied(
    ranks: &Ranks,
    folds: &[Fold],
    tables: Range<usize>,
    rule: Rule<impl Limits>,
    three_lanes: bool,
    threads: usize,
    tally: &Tally,
) -> Vec<Seeds> {
    let (found, effort) = if three_lanes {
        seeds_counted::<true, false>(ranks, folds, tables, rule, Vec::new(), threads)
    } else {
        seeds_counted::<false, false>(ranks, folds, tables, rule, Vec::new(), threads)
    };
    tally.add(effort.mates, 0);
    found
}

/// [`seeds`] or [`seeds_3lane`], merged with the seeds of tables that were read before, and what these `tables` took.
/// `THREE` lanes are joined instead of 5, and `COUNT` also counts close pairs and seeds. The compiler
/// knows both, because they are used in the inner loop. Counted batches come back unmerged: the next call, or the caller, merges
/// them with the others. All others come back as one batch at most.
pub fn seeds_counted<const THREE: bool, const COUNT: bool>(
    ranks: &Ranks,
    folds: &[Fold],
    tables: Range<usize>,
    rule: Rule<impl Limits>,
    before: Vec<Seeds>,
    threads: usize,
) -> (Vec<Seeds>, Effort) {
    let mut effort = Effort::default();
    if folds.is_empty() || ranks.0.is_empty() {
        return (before, effort);
    }
    // The few tables of a trial are shared out one by one, so that threads do not wait.
    let few = if COUNT && threads > 1 && tables.len() <= 2 * FEW { 1 } else { FEW };
    let num_spans = folds.len().div_ceil(rule.span);
    let compact_threshold = folds.len().saturating_mul(4).max(1 << 20);
    let mut pending = before;
    let mut wave_start = tables.start;

    while wave_start < tables.end {
        let wave_end = (wave_start + WAVE_TABLES).min(tables.end);
        let sub = wave_start..wave_end;
        let state = || Work {
            entries: Vec::new(),
            chunk_ends: Vec::new(),
            lane_buf: Box::new([[0u8; CHUNK]; JOINED]),
            sizes: vec![0; WAYS * simd::BUCKETS],
            numbers: vec![0; simd::BUCKETS],
            rows: Vec::new(),
            ends: Vec::new(),
            halves: Default::default(),
            mates: Vec::new(),
            pairs: Vec::new(),
            found: 0,
            effort: Effort::default(),
        };
        let wave_batches = par::jobs(sub.len().div_ceil(few), threads, state, |work, job| {
            let mut out = Vec::new();
            work.effort = Effort::default();
            for table in sub.clone().skip(job * few).take(few) {
                work.buckets::<THREE>(ranks, table, rule.bucket);
                work.effort.tables += 1;
                work.effort.entries += work.entries.len() as u64;
                work.table::<COUNT>(folds, rule, table, &mut out);
            }
            work.store(rule.span, folds.len(), &mut out);
            (out, work.effort)
        });
        for (batches, own) in wave_batches {
            pending.extend(batches);
            effort.add(own);
        }
        let buffered_pairs: usize = pending.iter().map(|s| s.pairs.len()).sum();
        if pending.len() > 1 && buffered_pairs >= compact_threshold {
            let merged = merge_dedup_seeds(&pending, num_spans, threads);
            pending.clear();
            pending.push(merged);
        }
        wave_start = wave_end;
    }

    if pending.len() > 1 && !COUNT {
        let merged = merge_dedup_seeds(&pending, num_spans, threads);
        pending.clear();
        pending.push(merged);
    }
    (pending, effort)
}

/// The place of `i` in its group, and `j`.
#[inline(always)]
pub fn split(pair: u32, span: usize) -> (usize, usize) {
    let shift = 32 - span.ilog2();
    ((pair as u64 >> shift) as usize, (pair as u64 & ((1 << shift) - 1)) as usize)
}

/// Counting sort by span + in-place per-span deduplication so duplicate `(i, j)` pairs across the 4 tables
/// of a job are collapsed immediately before leaving worker scratch.
fn by_span(found: &[[u32; 2]], rows: usize, span: usize) -> Seeds {
    let num_spans = rows.div_ceil(span);
    if found.is_empty() {
        return Seeds { pairs: Vec::new(), ends: vec![0; num_spans] };
    }
    let bits = span.ilog2();
    let mut ends = vec![[0; WAYS]; num_spans];
    let found_iter = || found.iter().enumerate().map(|(k, &[i, j])| ((i >> bits) as usize, k % WAYS, i.unbounded_shl(32 - bits) | j));
    found_iter().for_each(|(s, way, _)| ends[s][way] += 1);
    starts(ends.as_flattened_mut());
    let mut pairs = vec![0u32; found.len()];
    found_iter().for_each(|(s, way, pair)| {
        let at = &mut ends[s][way];
        pairs[*at as usize] = pair;
        *at += 1;
    });

    // Sort and deduplicate each span slice in-place, compacting `pairs` so duplicate seeds vanish immediately!
    let mut raw_start = 0usize;
    let mut write_pos = 0usize;
    let mut compact_ends = Vec::with_capacity(num_spans);
    for s in 0..num_spans {
        let raw_end = ends[s][WAYS - 1] as usize;
        if raw_end > raw_start {
            let slice = &mut pairs[raw_start..raw_end];
            slice.sort_unstable();
            let mut prev = slice[0];
            let mut uniq = 1usize;
            for idx in 1..slice.len() {
                let v = slice[idx];
                if v != prev {
                    slice[uniq] = v;
                    uniq += 1;
                    prev = v;
                }
            }
            if write_pos != raw_start {
                pairs.copy_within(raw_start..raw_start + uniq, write_pos);
            }
            write_pos += uniq;
        }
        compact_ends.push(write_pos as u32);
        raw_start = raw_end;
    }
    pairs.truncate(write_pos);
    pairs.shrink_to_fit();
    Seeds { pairs, ends: compact_ends }
}

/// Turns counts into starts.
pub fn starts(counts: &mut [u32]) {
    let mut sum = 0;
    for count in counts {
        (*count, sum) = (sum, sum + *count);
    }
}

impl Work {
    /// Lists the rows of every bucket with at least `least` entries, in order, with zero `kept` buffer.
    fn buckets<const THREE: bool>(&mut self, ranks: &Ranks, table: usize, least: u32) {
        self.sizes.fill(0);
        self.entries.clear();
        self.chunk_ends.clear();
        if self.chunk_ends.capacity() < ranks.0.len() {
            self.chunk_ends.reserve(ranks.0.len() - self.chunk_ends.capacity());
        }
        for chunk in &ranks.0 {
            self.enter::<THREE>(chunk, table);
            self.chunk_ends.push(self.entries.len());
        }
        let count = self.number(least);
        self.scatter_direct(ranks, count);
    }

    /// Numbers the buckets with at least `least` entries, and returns the last number.
    fn number(&mut self, least: u32) -> u32 {
        let (sizes, others) = self.sizes.split_at_mut(simd::BUCKETS);
        for others in others.chunks_exact(simd::BUCKETS) {
            sizes.iter_mut().zip(others).for_each(|(size, &other)| *size = size.saturating_add(other));
        }
        let mut count = 0;
        for (number, &size) in self.numbers.iter_mut().zip(&*sizes) {
            let keep = size as u32 >= least.min(255);
            count += keep as u32;
            *number = if keep { count as u16 } else { 0 };
        }
        count
    }

    /// Scatters kept entries directly from `self.entries` into `self.rows` without any intermediate `kept: Vec<[u32; 2]>`.
    fn scatter_direct(&mut self, ranks: &Ranks, count: u32) {
        self.ends.clear();
        self.ends.resize(count as usize + 1, 0);
        if count == 0 {
            self.rows.clear();
            return;
        }
        let numbers: &[u16; simd::BUCKETS] = self.numbers.as_slice().try_into().unwrap();
        let mut kept_size = 0usize;
        for &entry in &self.entries {
            let num = numbers[(entry >> 16) as usize] as usize;
            if num > 0 {
                self.ends[num] += 1;
                kept_size += 1;
            }
        }
        starts(&mut self.ends);
        self.rows.clear();
        self.rows.resize(kept_size, 0);
        let mut first = 0usize;
        for (chunk, &end) in ranks.0.iter().zip(&self.chunk_ends) {
            let c_rows = &chunk.rows;
            for &entry in &self.entries[first..end] {
                let num = numbers[(entry >> 16) as usize] as usize;
                if num > 0 {
                    let at = &mut self.ends[num];
                    self.rows[*at as usize] = c_rows[(entry & 0xffff) as usize];
                    *at += 1;
                }
            }
            first = end;
        }
    }

    /// Enters the rows of one chunk whose ranks in the table have a small sum.
    fn enter<const THREE: bool>(&mut self, chunk: &Chunk, table: usize) {
        chunk.unpack_lanes(table, THREE, &mut self.lane_buf);
        let ranks: [&[[u8; 64]]; JOINED] = std::array::from_fn(|q| self.lane_buf[q].as_chunks::<64>().0);
        let sizes: &mut [u8; WAYS * simd::BUCKETS] = self.sizes.as_mut_slice().try_into().unwrap();
        for w in 0..chunk.rows.len().div_ceil(64) {
            let open = u64::MAX >> (64 - (chunk.rows.len() - w * 64).min(64));
            let mut buckets = [0; 64];
            let mut chosen = open & simd::buckets(std::array::from_fn(|q| &ranks[q][w]), &mut buckets);
            let count = chosen.count_ones() as usize;
            if count == 0 {
                continue;
            }
            self.entries.reserve(count);
            for _ in 0..count {
                let place = chosen.trailing_zeros() as usize % 64;
                chosen &= chosen.wrapping_sub(1);
                let bucket = buckets[place];
                self.entries.push((bucket as u32) << 16 | (w * 64 + place) as u32);
                let size = &mut sizes[bucket as usize + place % WAYS * simd::BUCKETS];
                *size = size.saturating_add(1);
            }
        }
    }

    /// Adds the pairs of all buckets. A function of its own, so that the inner loop does not share registers with its callers.
    #[inline(never)]
    fn table<const COUNT: bool>(&mut self, folds: &[Fold], rule: Rule<impl Limits>, table: usize, out: &mut Vec<Seeds>) {
        let mut first = 0;
        for bucket in 0..self.ends.len() {
            let end = self.ends[bucket] as usize;
            self.mates::<COUNT>(first..end, folds, rule, table, out);
            first = end;
        }
    }

    /// Adds the pairs of one bucket.
    #[inline(always)]
    fn mates<const COUNT: bool>(&mut self, bucket: Range<usize>, folds: &[Fold], rule: Rule<impl Limits>, table: usize, out: &mut Vec<Seeds>) {
        let size = bucket.len();
        if size < 2 {
            return;
        }
        // The rows of a bucket ascend, so those of the first set come first. Only they look for mates,
        // and only among the others.
        let across = rule.limits.across();
        let first = if across == 0 { size - 1 } else { self.rows[bucket.clone()].partition_point(|&row| row < across) };
        if first == 0 || (across > 0 && first == size) {
            return;
        }
        let others = if across == 0 { 0 } else { first };
        let (all, own) = (size as u64, first as u64);
        self.effort.mates += if across == 0 { all * (all - 1) / 2 } else { own * (all - own) };
        for half in &mut self.halves {
            // Seven spare entries, because folds are compared in groups of eight.
            if half.len() < size + 7 {
                half.resize(size + size / 4 + 8, [0; 4]);
            }
        }
        let unalike = size >= CROWD && table >= FIRST;
        let [firsts, seconds] = &mut self.halves;
        for (k, at) in bucket.clone().enumerate() {
            simd::prefetch(&folds[self.rows[(at + AHEAD).min(self.rows.len() - 1)] as usize]);
            [firsts[k], seconds[k]] = folds[self.rows[at] as usize].halves();
        }
        let (mut close, mut seeds) = (0, 0);
        let mut a = 0;
        while a < first {
            let [firsts, seconds] = &self.halves;
            let mut count = 0;
            while a < first && count < MATES {
                let max_new = size - a + 7;
                if self.mates.len() < count + max_new {
                    self.mates.resize((count + max_new).max(self.mates.len() + self.mates.len() / 2), [0; 2]);
                }
                let half = rule.limits.half(self.rows[bucket.start + a] as usize);
                for at in ((a + 1).max(others)..size).step_by(8) {
                    count += simd::close(&firsts[a], firsts[at..].first_chunk().unwrap(), a as u32, at as u32, size - at, half, self.mates[count..].first_chunk_mut().unwrap());
                }
                a += 1;
            }
            let rows = &self.rows[bucket.clone()];
            let mut end = self.found;
            if self.pairs.len() < end + count {
                let target = (end + count).max(self.pairs.len() + self.pairs.len() / 2).min(MANY + count + 64);
                self.pairs.resize(target.max(end + count), [0; 2]);
            }
            // Slices, so that their lengths stay in registers in the loop.
            let (firsts, seconds) = (&firsts[..size], &seconds[..size]);
            for &[ma, mb] in &self.mates[..count] {
                let (ma, mb) = (ma as usize, mb as usize);
                let apart = simd::differ(&firsts[ma], &firsts[mb]) + simd::differ(&seconds[ma], &seconds[mb]);
                self.pairs[end] = [rows[ma], rows[mb]];
                end += ((apart <= rule.limits.most(rows[ma] as usize, rows[mb] as usize)) & (rows[mb] - rows[ma] >= rule.near) & !(unalike & (apart < rule.limits.equal()))) as usize;
            }
            if COUNT {
                close += count;
                seeds += end - self.found;
            }
            self.found = end;
            if end >= MANY {
                self.store(rule.span, folds.len(), out);
            }
        }
        if COUNT {
            self.effort.close += close as u64;
            self.effort.seeds += seeds as u64;
        }
    }

    /// Moves the pairs found to `out`.
    fn store(&mut self, span: usize, rows: usize, out: &mut Vec<Seeds>) {
        if self.found > 0 {
            out.push(by_span(&self.pairs[..self.found], rows, span));
            self.found = 0;
        }
    }
}
