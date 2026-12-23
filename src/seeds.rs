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
/// Pairs to collect before they are sorted and stored in half the space.
const MANY: usize = 1 << 22;
/// Rows whose folds are fetched ahead of the one at work.
const AHEAD: usize = 24;
/// About how many pairs of one bucket are compared in full at once.
const MATES: usize = 1 << 12;
/// Counts for one thing, used in turn.
const WAYS: usize = 4;
/// Tables per job. More would leave threads idle at the end, fewer would scatter the seeds of a span.
const FEW: usize = 4;

/// Ranks of the rows that take part.
pub struct Ranks(Vec<Chunk>);

struct Chunk {
    /// Row numbers, and by lane the ranks of these rows.
    rows: Vec<u32>,
    ranks: Vec<[u8; CHUNK]>,
}

static ZERO_RANK_CHUNK: [u8; CHUNK] = [0; CHUNK];

impl Chunk {
    /// The ranks that a table joins. Lane `q` is one of SIDE, on a line whose slope depends on the
    /// table.
    fn lanes(&self, table: usize, three_lanes: bool) -> [&[u8; CHUNK]; JOINED] {
        if three_lanes {
            let l0 = &self.ranks[(table) % SIDE];
            let l1 = &self.ranks[SIDE + (table + table / SIDE) % SIDE];
            let l2 = &self.ranks[2 * SIDE + (table + (table / SIDE) * 2 + table / (SIDE * SIDE)) % SIDE];
            [l0, l1, l2, &ZERO_RANK_CHUNK, &ZERO_RANK_CHUNK]
        } else {
            std::array::from_fn(|q| &self.ranks[q * SIDE + (table + table / SIDE * q) % SIDE])
        }
    }
}

impl Ranks {
    /// Leaves out all rows but those to `keep`.
    pub fn narrow(&mut self, keep: impl Fn(usize) -> bool + Sync, threads: usize) {
        par::rows(&mut self.0, 1, threads, |_, chunks| {
            for Chunk { rows, ranks } in chunks {
                let places: Vec<u16> = (0..rows.len()).filter(|&place| keep(rows[place] as usize)).map(|place| place as u16).collect();
                if places.len() == rows.len() {
                    continue;
                }
                for ranks in ranks {
                    places.iter().enumerate().for_each(|(to, &from)| ranks[to] = ranks[from as usize % CHUNK]);
                }
                *rows = places.iter().map(|&place| rows[place as usize]).collect();
            }
        });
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
    seeds_inner(ranks, folds, tables, rule, true, threads)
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
fn lanes(wide: usize) -> Vec<Vec<u16>> {
    let mut state = 117649u64;
    let mut order: Vec<u16> = Vec::new();
    let size = simd::RANKS * wide;
    (0..JOINED * SIDE).map(|_| {
        // Lanes from one shuffle have no common bits.
        if order.len() < size {
            order = (0..2048).collect();
            for last in (1..2048).rev() {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                order.swap(last, (state >> 33) as usize % (last + 1));
            }
        }
        order.split_off(order.len() - size)
    }).collect()
}

/// Ranks of all rows. Most have about `typical` ones.
pub fn ranks(rows: &[[u8; 256]], typical: f64, threads: usize) -> Ranks {
    let wide = (200.0 / typical).round().clamp(1.0, 32.0) as usize;
    let lanes = lanes(wide);
    let state = || Columns::new(CHUNK / GROUP);
    Ranks(par::jobs(rows.len().div_ceil(CHUNK), threads, state, |columns, chunk| {
        let own = chunk * CHUNK..rows.len().min((chunk + 1) * CHUNK);
        columns.fill(&rows[own.clone()]);
        let mut ranks = vec![[0; CHUNK]; lanes.len()];
        for (lane, ranks) in lanes.iter().zip(&mut ranks) {
            for (group, ranks) in ranks.as_chunks_mut::<GROUP>().0.iter_mut().enumerate() {
                simd::ranks(&columns.0[group], lane, wide, ranks);
            }
        }
        Chunk { rows: own.map(|row| row as u32).collect(), ranks }
    }))
}

/// Buffers for one table.
struct Work {
    /// For each row in the table its bucket, and its place in its chunk in the low bits.
    entries: Vec<u32>,
    /// Size of each bucket, up to 255. WAYS counts share the work, because rows that follow each
    /// other often are in the same bucket.
    sizes: Vec<u8>,
    /// Number of each bucket among those kept, from 1, or 0.
    numbers: Vec<u16>,
    /// Bucket numbers and rows of the entries kept.
    kept: Vec<[u32; 2]>,
    /// Rows by kept bucket, and where each bucket ends.
    rows: Vec<u32>,
    ends: Vec<u32>,
    /// Folds of one bucket, by halves.
    halves: [Vec<Half>; 2],
    mates: Vec<[u32; 2]>,
    /// Pairs found but not yet stored are the first `found`.
    pairs: Vec<[u32; 2]>,
    found: usize,
}

/// Pairs of bucket mates in these `tables` that `rule` lets through.
pub fn seeds(ranks: &Ranks, folds: &[Fold], tables: Range<usize>, rule: Rule<impl Limits>, threads: usize) -> Vec<Seeds> {
    seeds_inner(ranks, folds, tables, rule, false, threads)
}

fn seeds_inner(ranks: &Ranks, folds: &[Fold], tables: Range<usize>, rule: Rule<impl Limits>, three_lanes: bool, threads: usize) -> Vec<Seeds> {
    let state = || Work { entries: vec![0; folds.len() + 64], sizes: vec![0; WAYS * simd::BUCKETS], numbers: vec![0; simd::BUCKETS], kept: Vec::new(), rows: Vec::new(), ends: Vec::new(), halves: Default::default(), mates: Vec::new(), pairs: Vec::new(), found: 0 };
    par::jobs(tables.len().div_ceil(FEW), threads, state, |work, job| {
        let mut out = Vec::new();
        for table in tables.clone().skip(job * FEW).take(FEW) {
            work.buckets(ranks, table, rule.bucket, three_lanes);
            let mut first = 0;
            for bucket in 0..work.ends.len() {
                let end = work.ends[bucket] as usize;
                work.mates(first..end, folds, rule, table, &mut out);
                first = end;
            }
        }
        work.store(rule.span, folds.len(), &mut out);
        out
    }).into_iter().flatten().collect()
}

/// The place of `i` in its group, and `j`.
#[inline(always)]
pub fn split(pair: u32, span: usize) -> (usize, usize) {
    let shift = 32 - span.ilog2();
    ((pair as u64 >> shift) as usize, (pair as u64 & ((1 << shift) - 1)) as usize)
}

/// Counting sort by span. Pairs in turn use different counts, because those in a row often have the
/// same span, and a processor is slow to add to a place it has just written.
fn by_span(found: &[[u32; 2]], rows: usize, span: usize) -> Seeds {
    let bits = span.ilog2();
    let mut ends = vec![[0; WAYS]; rows.div_ceil(span)];
    let found = || found.iter().enumerate().map(|(k, &[i, j])| ((i >> bits) as usize, k % WAYS, i.unbounded_shl(32 - bits) | j));
    found().for_each(|(span, way, _)| ends[span][way] += 1);
    starts(ends.as_flattened_mut());
    let mut pairs = vec![0; found().len()];
    found().for_each(|(span, way, pair)| {
        let at = &mut ends[span][way];
        pairs[*at as usize] = pair;
        *at += 1;
    });
    Seeds { pairs, ends: ends.iter().map(|ends| ends[WAYS - 1]).collect() }
}

/// Turns counts into starts.
pub fn starts(counts: &mut [u32]) {
    let mut sum = 0;
    for count in counts {
        (*count, sum) = (sum, sum + *count);
    }
}

impl Work {
    /// Lists the rows of every bucket with at least `least` entries, in order.
    fn buckets(&mut self, ranks: &Ranks, table: usize, least: u32, three_lanes: bool) {
        self.sizes.fill(0);
        let mut size = 0;
        let ends: Vec<usize> = ranks.0.iter().enumerate().map(|(at, chunk)| {
            // The processor guesses reads inside a lane, but not the way to the next chunk.
            if let Some(next) = ranks.0.get(at + 1) {
                next.lanes(table, three_lanes).iter().for_each(|ranks| ranks[..next.rows.len()].chunks(64).for_each(|line| simd::prefetch(&line[0])));
            }
            size += self.enter(chunk, table, size, three_lanes);
            size
        }).collect();
        let count = self.number(least);
        size = 0;
        let mut first = 0;
        for (chunk, end) in ranks.0.iter().zip(ends) {
            size += self.keep(first..end, &chunk.rows, size);
            first = end;
        }
        self.scatter(count, size);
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
            // Wraps to 0 at worst for the last bucket.
            count += keep as u32;
            *number = if keep { count as u16 } else { 0 };
        }
        count
    }

    /// Lists the `size` kept rows by bucket.
    fn scatter(&mut self, count: u32, size: usize) {
        self.ends.clear();
        self.ends.resize(count as usize + 1, 0);
        self.kept[..size].iter().for_each(|entry| self.ends[entry[0] as usize] += 1);
        starts(&mut self.ends);
        self.rows.clear();
        self.rows.resize(size, 0);
        for &[number, row] in &self.kept[..size] {
            let at = &mut self.ends[number as usize];
            self.rows[*at as usize] = row;
            *at += 1;
        }
    }

    /// Enters the rows of one chunk whose ranks in the table have a small sum, and returns their number.
    fn enter(&mut self, chunk: &Chunk, table: usize, start: usize, three_lanes: bool) -> usize {
        let ranks = chunk.lanes(table, three_lanes).map(|ranks| ranks.as_chunks().0);
        let sizes: &mut [u8; WAYS * simd::BUCKETS] = self.sizes.as_mut_slice().try_into().unwrap();
        let mut size = 0;
        for w in 0..chunk.rows.len().div_ceil(64) {
            let open = u64::MAX >> (64 - (chunk.rows.len() - w * 64).min(64));
            let mut buckets = [0; 64];
            let mut chosen = open & simd::buckets(std::array::from_fn(|q| &ranks[q][w]), &mut buckets);
            let count = chosen.count_ones() as usize;
            for entry in &mut self.entries[start + size..][..count] {
                let place = chosen.trailing_zeros() as usize % 64;
                chosen &= chosen.wrapping_sub(1);
                let bucket = buckets[place];
                *entry = (bucket as u32) << 16 | (w * 64 + place) as u32;
                let size = &mut sizes[bucket as usize + place % WAYS * simd::BUCKETS];
                *size = size.saturating_add(1);
            }
            size += count;
        }
        size
    }

    /// Copies the entries in buckets worth reading, and returns their number.
    fn keep(&mut self, entries: Range<usize>, rows: &[u32], first: usize) -> usize {
        let entries = &self.entries[entries];
        if self.kept.len() < first + entries.len() {
            self.kept.resize(2 * (first + entries.len()), [0; 2]);
        }
        let numbers: &[u16; simd::BUCKETS] = self.numbers.as_slice().try_into().unwrap();
        let kept = &mut self.kept[first..][..entries.len()];
        let mut size = 0;
        for &entry in entries {
            let number = numbers[(entry >> 16) as usize] as u32;
            kept[size] = [number, rows[(entry & 0xffff) as usize]];
            size += (number > 0) as usize;
        }
        size
    }

    /// Adds the pairs of one bucket.
    fn mates(&mut self, bucket: Range<usize>, folds: &[Fold], rule: Rule<impl Limits>, table: usize, out: &mut Vec<Seeds>) {
        let size = bucket.len();
        if size < 2 {
            return;
        }
        for half in &mut self.halves {
            // Seven spare entries, because folds are compared in groups of eight.
            if half.len() < size + 7 { half.resize(2 * size + 7, [0; 4]) }
        }
        let unalike = size >= CROWD && table >= FIRST;
        let [firsts, seconds] = &mut self.halves;
        for (k, at) in bucket.clone().enumerate() {
            simd::prefetch(&folds[self.rows[(at + AHEAD).min(self.rows.len() - 1)] as usize]);
            [firsts[k], seconds[k]] = folds[self.rows[at] as usize].halves();
        }
        let mut a = 0;
        while a + 1 < size {
            // First halves decide for many pairs at once, then both for those left.
            let [firsts, seconds] = &self.halves;
            let mut count = 0;
            while a + 1 < size && count < MATES {
                if self.mates.len() < count + size + 7 { self.mates.resize(2 * (count + size) + 7, [0; 2]) }
                let half = rule.limits.half(self.rows[bucket.start + a] as usize);
                for at in (a + 1..size).step_by(8) {
                    count += simd::close(&firsts[a], firsts[at..].first_chunk().unwrap(), a as u32, at as u32, size - at, half, self.mates[count..].first_chunk_mut().unwrap());
                }
                a += 1;
            }
            let rows = &self.rows[bucket.clone()];
            let mut end = self.found;
            if self.pairs.len() < end + count { self.pairs.resize(2 * (end + count), [0; 2]) }
            for &[a, b] in &self.mates[..count] {
                let (a, b) = (a as usize, b as usize);
                let apart = simd::differ(&firsts[a], &firsts[b]) + simd::differ(&seconds[a], &seconds[b]);
                self.pairs[end] = [rows[a], rows[b]];
                end += ((apart <= rule.limits.most(rows[a] as usize, rows[b] as usize)) & (rows[b] - rows[a] >= rule.near) & !(unalike & (apart < rule.limits.equal()))) as usize;
            }
            self.found = end;
            if end > MANY { self.store(rule.span, folds.len(), out) }
        }
    }

    /// Moves the pairs found to `out`.
    fn store(&mut self, span: usize, rows: usize, out: &mut Vec<Seeds>) {
        out.push(by_span(&self.pairs[..self.found], rows, span));
        self.found = 0;
    }
}
