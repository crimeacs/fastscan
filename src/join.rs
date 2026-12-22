//! Finds pairs of rows that share many set bits.
//!
//! 1. Min-max hashing gives each row a key per table. Rows with equal keys share a bucket, and
//!    similar rows share at least one bucket with high probability.
//! 2. One bit of each hash value goes into sketches. Rows with Jaccard similarity J agree in a
//!    sketch bit with probability (1 + J) / 2. The sketches travel with the keys while a table is
//!    sorted, so all pairs of a bucket are compared by reading memory in sequence.
//! 3. Pairs with close sketches are collected by row, listed once, and compared exactly.

use crate::par;
use crate::search::{CHUNK, Hasher, Params, count_ones, spread};
use std::hint::select_unpredictable;
use std::ops::Range;
use std::sync::atomic::AtomicBool;

const WIDTH: usize = 256;

#[derive(Clone, Copy)]
pub struct Tuning {
    pub tables: usize,
    /// Independent half-keys, each of two hash values. Every table's key joins two of them.
    pub halves: usize,
    /// How far a distance may exceed its mean at the weakest wanted similarity, in standard
    /// deviations: for one sketch, then for whole signatures if the pair passes in two tables,
    /// then in one. A pair lost in one table can still pass in another.
    pub sketch: f64,
    pub twice: f64,
    pub once: f64,
    /// Candidates kept, with repeats, before repeats are merged to save memory.
    pub room: usize,
}

const TUNING: Tuning = Tuning { tables: 216, halves: 192, sketch: 2.0, twice: 3.0, once: 2.0, room: 100 << 20 };

/// Up to this many rows, comparing all pairs is fast enough.
const FEW: usize = 2048;
/// Tables between checks of `room`.
const ROUND: usize = 112;

/// Largest distances that pass, in the order of `Tuning`.
#[derive(Clone, Copy)]
struct Limits {
    sketch: u32,
    twice: u32,
    once: u32,
    /// Pairs with whole signatures closer than this are left out: see `known`.
    known: u32,
}

/// Finds pairs `(i, j, shared)` of rows with `i + near <= j` that share at least `least` set bits.
///
/// `rows` holds rows of 256 bytes. The search is approximate: it may miss a few pairs (at most 1%
/// on the evaluation data), but every pair it returns is correct, exact and listed once.
pub fn join(rows: &[u8], least: u32, near: u32, threads: usize) -> Vec<(u32, u32, u32)> {
    if rows.len() / WIDTH <= FEW {
        return all_pairs(rows, least, near, threads);
    }
    tuned(rows, least, near, threads, &TUNING)
}

/// Compares every pair.
fn all_pairs(rows: &[u8], least: u32, near: u32, threads: usize) -> Vec<(u32, u32, u32)> {
    let rows = rows.as_chunks::<WIDTH>().0;
    let near = near.max(1) as usize;
    let found = par::jobs(rows.len().div_ceil(64), threads, || (), |_, part| {
        let mut out = Vec::new();
        for i in part * 64..rows.len().min(part * 64 + 64) {
            for j in i.saturating_add(near)..rows.len() {
                let shared = count_ones(&rows[i], &rows[j], |a, b| a & b);
                if shared >= least {
                    out.push((i as u32, j as u32, shared));
                }
            }
        }
        out
    });
    found.concat()
}

/// The approximate search, for any number of rows.
pub fn tuned(rows: &[u8], least: u32, near: u32, threads: usize, tuning: &Tuning) -> Vec<(u32, u32, u32)> {
    let rows = rows.as_chunks::<WIDTH>().0;
    assert!(rows.len() < 1 << 31);
    let near = near.max(1);
    let p = Params { bits: WIDTH * 8, tables: tuning.halves, hashes: 2, votes: 1, near, seed: 117649, threads };
    let most = par::jobs(rows.len().div_ceil(CHUNK), threads, || (), |_, c| {
        rows[c * CHUNK..].iter().take(CHUNK).map(|row| count_ones(row, row, |a, _| a)).max().unwrap()
    }).into_iter().max().unwrap_or(0);
    if least > most {
        return Vec::new();
    }
    let chunks = hash(rows.as_flattened(), least as usize, &p);
    let whole = |slack| limit(128 * KINDS as u32, least, most, slack);
    let limits = Limits { sketch: limit(128, least, most, tuning.sketch), twice: whole(tuning.twice), once: whole(tuning.once), known: 0 };
    let mut found = Vec::new();
    for first in (0..tuning.tables).step_by(ROUND) {
        found.extend(par::jobs(ROUND.min(tuning.tables - first), threads, Scratch::default, |scratch, t| {
            let limits = Limits { known: known(first + t), ..limits };
            candidates(&chunks, rows.len(), first + t, near, limits, scratch)
        }));
        if found.iter().flatten().map(Vec::len).sum::<usize>() > tuning.room {
            found = vec![par::jobs(rows.len().div_ceil(PART), threads, || (), |_, part| merge(found.iter().map(|lists| &lists[part][..])))];
        }
    }
    drop(chunks);
    let parts = par::jobs(rows.len().div_ceil(PART), threads, || Verify::new(rows.len()), |state, part| {
        state.verify(rows, part, found.iter().map(|lists| &lists[part][..]), least)
    });
    parts.concat()
}

/// Lists each candidate once. A candidate listed twice becomes one for which once is enough.
fn merge<'a>(lists: impl Iterator<Item = &'a [(u32, u32)]>) -> Vec<(u32, u32)> {
    let mut pairs = lists.collect::<Vec<_>>().concat();
    pairs.sort_unstable();
    pairs.dedup_by(|next, kept| {
        let same = (next.0, next.1 / 2) == (kept.0, kept.1 / 2);
        kept.1 |= same as u32;
        same
    });
    pairs.shrink_to_fit();
    pairs
}

/// The largest distance between sketches of `bits` bits that counts as close.
fn limit(bits: u32, least: u32, most: u32, slack: f64) -> u32 {
    let similarity = (least as f64 / (2.0 * most as f64 - least as f64)).clamp(0.0, 1.0);
    let differ = (1.0 - similarity) / 2.0;
    let bits = bits as f64;
    (bits * differ + slack * (bits * differ * (1.0 - differ)).sqrt()) as u32
}

/// Pairs with signature distances below this were almost surely listed by one of the `tables`
/// earlier tables, so listing them again would only cost time and memory.
fn known(tables: usize) -> u32 {
    let bits = 128.0 * KINDS as f64;
    let missed = |distance: u32| {
        let differ = distance as f64 / bits;
        // Two standard deviations on the safe side.
        let similarity = 1.0 - 2.0 * (differ + 2.0 * (differ * (1.0 - differ) / bits).sqrt());
        // A table's key holds four hash values.
        (1.0 - similarity.max(0.0).powi(4)).powi(tables as i32)
    };
    (0..).find(|&distance| missed(distance) > 1e-3).unwrap()
}

type Sketch = [u8; 16];
/// Sketches per row. Tables take turns using them.
const KINDS: usize = 3;
/// All sketches of one row.
type Signature = [Sketch; KINDS];

/// Hash values of up to `CHUNK` rows.
struct Chunk {
    /// The first row.
    start: usize,
    rows: usize,
    /// Ordered by half-key, then by row.
    halves: Vec<u16>,
    signatures: Vec<Signature>,
}

/// Rows with fewer than `least` ones match nothing. They get arbitrary halves, so that they do not
/// fill a bucket.
fn hash(data: &[u8], least: usize, p: &Params) -> Vec<Chunk> {
    let hasher = Hasher::new(data, p);
    let lanes = p.tables * 2;
    assert!(lanes >= 128 * KINDS);
    let new = |start, rows| Chunk { start, rows, halves: vec![0; rows * p.tables], signatures: vec![[[0; 16]; KINDS]; rows] };
    hasher.chunks(&AtomicBool::new(false), new, |batch, out, rows, first| {
        let stride = lanes.div_ceil(batch.ranks[0].len());
        for (signature, row) in out.signatures[first..].iter_mut().zip(batch.ranks.chunks_exact(stride)) {
            for (byte, ranks) in signature.as_flattened_mut().iter_mut().zip(row.as_flattened().as_chunks::<8>().0) {
                // Gathers the lowest bit of each rank into the top byte.
                let odd = u64::from_le_bytes(*ranks) & 0x0101010101010101;
                *byte = (odd.wrapping_mul(0x0102040810204080) >> 56) as u8;
            }
        }
        // One half-key at a time, so that each one's values are written in sequence.
        for (h, halves) in out.halves.chunks_exact_mut(rows).enumerate() {
            for (half, row) in halves[first..].iter_mut().zip(batch.ranks.chunks_exact(stride)) {
                let ranks = row.as_flattened();
                *half = u16::from_le_bytes([ranks[2 * h], ranks[2 * h + 1]]);
            }
        }
        for (r, _) in batch.ends.windows(2).enumerate().filter(|(_, ends)| ends[1] - ends[0] < least) {
            for h in 0..p.tables {
                out.halves[h * rows + first + r] = (spread(spread((out.start + first + r) as u32) ^ h as u32) >> 16) as u16;
            }
        }
    })
}

impl Chunk {
    /// The keys of one table.
    fn keys(&self, table: usize) -> impl Iterator<Item = u32> {
        let halves = self.halves.len() / self.rows;
        let column = |h: usize| &self.halves[h % halves * self.rows..][..self.rows];
        // Neighbours, then halves two apart, and so on, so that no pair of halves repeats.
        let pair = column(table).iter().zip(column(table + 1 + table / halves));
        pair.map(|(&a, &b)| spread((a as u32) << 16 | b as u32))
    }
}

#[derive(Clone, Copy, Default)]
struct Entry {
    key: u32,
    row: u32,
    signature: Signature,
}

/// Buffers that a thread reuses.
#[derive(Default)]
struct Scratch {
    entries: Vec<Entry>,
    sorted: Sorted,
    blocks: Vec<(u32, u32, u64)>,
    passed: Vec<(u32, u32)>,
}

/// One part's entries, sorted by slot. Slots act as buckets: different keys rarely share one, and
/// then only cost comparisons.
#[derive(Default)]
struct Sorted {
    ends: Vec<u32>,
    /// Position in the part. Ascends within a slot, and so do rows.
    places: Vec<u32>,
    /// With `WIDE` spare entries.
    sketches: Vec<Sketch>,
}

/// Rows per part of a table, on average. A part's sketches mostly fit in L1, and
/// its entries in L2.
const SMALL: usize = 1 << 12;
/// Earlier rows `i` per list of candidates.
const PART: usize = 1 << 13;
/// Sketches compared at once.
const WIDE: usize = 8;
/// Blocks of sketches listed before their pairs are checked.
const BLOCKS: usize = 1 << 13;

/// Turns counts into starts.
fn starts(counts: &mut [u32]) {
    let mut sum = 0;
    for count in counts {
        (*count, sum) = (sum, sum + *count);
    }
}

/// Pairs that share a key in one table and have close signatures, by part of their earlier row.
/// The later row is doubled, plus one if once is enough.
fn candidates(chunks: &[Chunk], count: usize, table: usize, near: u32, limits: Limits, scratch: &mut Scratch) -> Vec<Vec<(u32, u32)>> {
    let mut found = vec![Vec::new(); count.div_ceil(PART)];
    let Scratch { entries, sorted, blocks, passed } = scratch;
    let bits = (count / SMALL).next_power_of_two().ilog2().max(1);
    let ends = partition(chunks, count, table, bits, entries);
    let mut start = 0;
    for end in ends {
        let part = &entries[start..end as usize];
        start = end as usize;
        sorted.fill(part, bits, table % KINDS);
        blocks.clear();
        sorted.compare(limits.sketch, blocks, |blocks| {
            let kept = check(part, &sorted.places, blocks, near, limits, passed);
            file(&passed[..kept], &mut found);
            blocks.clear();
        });
    }
    found
}

/// Sorts one table's entries by the top bits of their keys. Returns the parts' ends.
#[inline(never)]
fn partition(chunks: &[Chunk], count: usize, table: usize, bits: u32, entries: &mut Vec<Entry>) -> Vec<u32> {
    let mut ends = vec![0u32; 1 << bits];
    for chunk in chunks {
        chunk.keys(table).for_each(|key| ends[(key >> (32 - bits)) as usize] += 1);
    }
    starts(&mut ends);
    entries.resize(count, Entry::default());
    let mut row = 0;
    for chunk in chunks {
        for (key, &signature) in chunk.keys(table).zip(&chunk.signatures) {
            let at = &mut ends[(key >> (32 - bits)) as usize];
            entries[*at as usize] = Entry { key, row, signature };
            *at += 1;
            row += 1;
        }
    }
    ends
}

impl Sorted {
    /// Sorts a part by the bits of the keys that follow the first `skip`.
    #[inline(never)]
    fn fill(&mut self, part: &[Entry], skip: u32, kind: usize) {
        let bits = (part.len() / 4).next_power_of_two().ilog2().clamp(1, 14);
        let slot = |entry: &Entry| (entry.key << skip >> (32 - bits)) as usize;
        self.ends.clear();
        self.ends.resize(1 << bits, 0);
        part.iter().for_each(|entry| self.ends[slot(entry)] += 1);
        starts(&mut self.ends);
        self.places.resize(part.len(), 0);
        self.sketches.resize(part.len() + WIDE, [0; 16]);
        for (place, entry) in part.iter().enumerate() {
            let at = &mut self.ends[slot(entry)];
            self.places[*at as usize] = place as u32;
            self.sketches[*at as usize] = entry.signature[kind];
            *at += 1;
        }
    }

    /// Compares all pairs of each slot. Lists blocks `(a, b, close)` that hold a close pair:
    /// `a` with `b + k` if bit `8 * k` of `close` is set. Calls `full` when `BLOCKS` or more are
    /// listed, and at the end.
    #[inline(never)]
    fn compare(&self, limit: u32, blocks: &mut Vec<(u32, u32, u64)>, mut full: impl FnMut(&mut Vec<(u32, u32, u64)>)) {
        let mut start = 0;
        for &end in &self.ends {
            let size = (end - start) as usize;
            if size > 1 {
                // Rows compared before looking at the number of blocks: all of them in most slots.
                let step = (BLOCKS / size.div_ceil(WIDE)).max(1);
                for first in (start..end - 1).step_by(step) {
                    self.compare_rows(first..(end - 1).min(first + step as u32), end, limit, blocks);
                    if blocks.len() >= BLOCKS {
                        full(blocks);
                    }
                }
            }
            start = end;
        }
        full(blocks);
    }

    #[inline(always)]
    fn compare_rows(&self, rows: Range<u32>, end: u32, limit: u32, blocks: &mut Vec<(u32, u32, u64)>) {
        // Room for every block, because each is written, and kept only if some pair is close. A
        // branch on that would often be mispredicted.
        let used = blocks.len();
        let most = rows.len() * ((end - rows.start) as usize).div_ceil(WIDE);
        blocks.reserve(most);
        let room = &mut blocks.spare_capacity_mut()[..most];
        let mut kept = 0;
        for a in rows {
            for b in (a + 1..end).step_by(WIDE) {
                let others = self.sketches[b as usize..b as usize + WIDE].try_into().unwrap();
                let inside = u64::MAX >> (64 - 8 * (end - b).min(WIDE as u32));
                let close = close(&self.sketches[a as usize], others, limit) & inside;
                room[kept].write((a, b, close));
                kept += (close != 0) as usize;
            }
        }
        // SAFETY: the first `kept` entries of the room were written.
        unsafe { blocks.set_len(used + kept) };
    }
}

/// Writes the pairs in `blocks` whose whole signatures are close too to the start of `passed`, and
/// returns their number.
#[inline(never)]
fn check(part: &[Entry], places: &[u32], blocks: &mut Vec<(u32, u32, u64)>, near: u32, limits: Limits, passed: &mut Vec<(u32, u32)>) -> usize {
    let pairs = blocks.iter().map(|block| block.2.count_ones() as usize).sum();
    if passed.len() < pairs {
        passed.resize(pairs, (0, 0));
    }
    blocks.push((0, 0, 0));
    let (mut at, mut kept) = (0, 0);
    let mut close = blocks[0].2;
    // One flat loop over pairs, without a branch that depends on the data.
    for _ in 0..pairs {
        let (a, b, _) = blocks[at];
        let own = &part[places[a as usize] as usize];
        let other = &part[places[b as usize + close.trailing_zeros() as usize / 8] as usize];
        let distance = distance(&own.signature, &other.signature);
        passed[kept] = (own.row, other.row * 2 + (distance <= limits.once) as u32);
        kept += ((limits.known..=limits.twice).contains(&distance) && other.row - own.row >= near) as usize;
        close &= close - 1;
        at += (close == 0) as usize;
        close = select_unpredictable(close == 0, blocks[at].2, close);
    }
    kept
}

/// Appends each pair to the list of its part.
#[inline(never)]
fn file(pairs: &[(u32, u32)], found: &mut [Vec<(u32, u32)>]) {
    for &(i, j) in pairs {
        found[i as usize / PART].push((i, j));
    }
}

/// Bits that differ.
#[cfg(target_arch = "aarch64")]
#[inline]
fn distance(a: &Signature, b: &Signature) -> u32 {
    use std::arch::aarch64::*;
    // SAFETY: NEON is part of every aarch64 target, and all loads are within the arrays. Byte lanes
    // reach at most 8 per sketch.
    unsafe {
        let ones = |k: usize| vcntq_u8(veorq_u8(vld1q_u8(a[k].as_ptr()), vld1q_u8(b[k].as_ptr())));
        vaddlvq_u8((1..KINDS).fold(ones(0), |sum, k| vaddq_u8(sum, ones(k)))) as u32
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn distance(a: &Signature, b: &Signature) -> u32 {
    a.iter().zip(b).map(|(a, b)| (u128::from_le_bytes(*a) ^ u128::from_le_bytes(*b)).count_ones()).sum()
}

/// Bit `8 * k` is set if sketch `k` differs from `own` in at most `limit` bits.
#[cfg(target_arch = "aarch64")]
#[inline]
fn close(own: &Sketch, others: &[Sketch; WIDE], limit: u32) -> u64 {
    use std::arch::aarch64::*;
    // SAFETY: NEON is part of every aarch64 target, and all loads are within the arrays.
    unsafe {
        let own = vld1q_u8(own.as_ptr());
        let ones = |k: usize| vcntq_u8(veorq_u8(own, vld1q_u8(others[k].as_ptr())));
        // Pairwise sums end as one byte per sketch, of at most 128.
        let four = |k: usize| vpaddq_u8(vpaddq_u8(ones(k), ones(k + 1)), vpaddq_u8(ones(k + 2), ones(k + 3)));
        let eight = vpaddq_u8(four(0), four(4));
        let sums = vpadd_u8(vget_low_u8(eight), vget_high_u8(eight));
        vget_lane_u64::<0>(vreinterpret_u64_u8(vcle_u8(sums, vdup_n_u8(limit as u8)))) & 0x0101010101010101
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn close(own: &Sketch, others: &[Sketch; WIDE], limit: u32) -> u64 {
    let own = u128::from_le_bytes(*own);
    let near = |k: usize| (own ^ u128::from_le_bytes(others[k])).count_ones() <= limit;
    (0..WIDE).fold(0, |mask, k| mask | (near(k) as u64) << (8 * k))
}

/// A thread's state for exact comparison.
struct Verify {
    /// For the last `i` that listed each row: `2 * i + 1` after one weak listing, and `2 * i + 2`
    /// once the pair is chosen.
    seen: Vec<u32>,
    partners: Vec<u32>,
}

impl Verify {
    fn new(count: usize) -> Self {
        Verify { seen: vec![0; count], partners: Vec::new() }
    }

    /// Compares each chosen pair of one part once.
    #[inline(never)]
    fn verify<'a>(&mut self, rows: &[[u8; WIDTH]], part: usize, lists: impl Iterator<Item = &'a [(u32, u32)]> + Clone, least: u32) -> Vec<(u32, u32, u32)> {
        let base = part * PART;
        let mut ends = vec![0u32; PART.min(rows.len() - base)];
        lists.clone().flatten().for_each(|&(i, _)| ends[i as usize - base] += 1);
        starts(&mut ends);
        self.partners.resize(lists.clone().map(<[_]>::len).sum(), 0);
        for &(i, j) in lists.flatten() {
            let at = &mut ends[i as usize - base];
            self.partners[*at as usize] = j;
            *at += 1;
        }
        let mut out = Vec::new();
        let mut first = 0;
        for (i, &end) in (base..).zip(&ends) {
            let partners = &mut self.partners[first..end as usize];
            first = end as usize;
            let chosen = choose(i as u32, partners, &mut self.seen);
            exact(i, &partners[..chosen], rows, least, &mut out);
        }
        out
    }
}

/// Moves partners listed twice, or once with a very close signature, to the front. Returns their
/// number.
#[inline(never)]
fn choose(i: u32, partners: &mut [u32], seen: &mut [u32]) -> usize {
    let mut kept = 0;
    for k in 0..partners.len() {
        let (j, strong) = (partners[k] / 2, partners[k] % 2);
        let seen = &mut seen[j as usize];
        let before = (*seen).max(2 * i);
        *seen = (before + 1 + strong).min(2 * i + 2);
        partners[kept] = j;
        kept += (*seen == 2 * i + 2 && before != *seen) as usize;
    }
    kept
}

/// Lists the partners that share at least `least` bits.
#[inline(never)]
fn exact(i: usize, partners: &[u32], rows: &[[u8; WIDTH]], least: u32, out: &mut Vec<(u32, u32, u32)>) {
    // So short a loop lets the processor wait for many cache misses at once.
    std::hint::black_box(partners.iter().fold(0, |sum, &j| sum ^ rows[j as usize][0] ^ rows[j as usize][128]));
    for &j in partners {
        let shared = count_ones(&rows[i], &rows[j as usize], |a, b| a & b);
        if shared >= least {
            out.push((i as u32, j, shared));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(seed: u64) -> impl FnMut() -> usize {
        let mut x = seed;
        move || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33) as usize
        }
    }

    fn sorted(mut pairs: Vec<(u32, u32, u32)>) -> Vec<(u32, u32, u32)> {
        pairs.sort_unstable();
        pairs
    }

    /// The definition, bit by bit.
    fn brute(rows: &[u8], least: u32, near: u32) -> Vec<(u32, u32, u32)> {
        let rows: Vec<&[u8]> = rows.chunks_exact(WIDTH).collect();
        let shared = |i: usize, j: usize| rows[i].iter().zip(rows[j]).map(|(a, b)| (a & b).count_ones()).sum();
        let pairs = (0..rows.len()).flat_map(|i| (i + 1..rows.len()).map(move |j| (i, j)));
        pairs.filter(|(i, j)| j - i >= near as usize).map(|(i, j)| (i as u32, j as u32, shared(i, j))).filter(|pair| pair.2 >= least).collect()
    }

    /// Rows with `ones` ones each. Rows of a family of 20 keep each of its ones with 60 to 100%.
    fn families(count: usize, ones: usize, seed: u64) -> Vec<u8> {
        let mut random = random(seed);
        let centers: Vec<Vec<usize>> = (0..count.div_ceil(20)).map(|_| (0..ones).map(|_| random() % 2048).collect()).collect();
        let mut rows = vec![0; count * WIDTH];
        for row in rows.chunks_exact_mut(WIDTH) {
            let center = &centers[random() % centers.len()];
            let kept = 60 + random() % 41;
            for &bit in center.iter().filter(|_| random() % 100 < kept).collect::<Vec<_>>() {
                row[bit / 8] |= 128 >> (bit % 8);
            }
            while count_ones(row, row, |a, _| a) < ones as u32 {
                let bit = random() % 2048;
                row[bit / 8] |= 128 >> (bit % 8);
            }
        }
        rows
    }

    #[test]
    fn few_rows_match_brute_force() {
        for (count, ones) in [(0, 200), (1, 200), (2, 200), (9, 200), (300, 200), (300, 0), (300, 3), (300, 1000), (300, 2048)] {
            let rows = families(count, ones, 3);
            for (least, near, threads) in [(115, 5, 8), (0, 0, 3), (1, 1, 1), (2, 400, 2), (2049, 1, 2), (115, u32::MAX, 2)] {
                assert_eq!(sorted(join(&rows, least, near, threads)), brute(&rows, least, near.max(1)), "{count} {ones} {least} {near}");
            }
        }
    }

    #[test]
    fn search_matches_brute_force() {
        let rows = families(5000, 200, 1);
        let want = brute(&rows, 115, 5);
        let got = sorted(join(&rows, 115, 5, 8));
        assert!(want.len() > 5000);
        assert!(got.windows(2).all(|w| w[0] < w[1]));
        assert!(got.iter().all(|pair| want.binary_search(pair).is_ok()));
        assert!(got.len() as f64 >= 0.99 * want.len() as f64, "{} of {}", got.len(), want.len());
        // Neither threads nor the merging of candidates may change the result.
        assert_eq!(join(&rows, 115, 5, 1), join(&rows, 115, 5, 8));
        assert_eq!(got, sorted(tuned(&rows, 115, 5, 3, &Tuning { room: 0, ..TUNING })));
    }

    /// The search itself must survive any rows, although `join` compares few rows directly.
    #[test]
    fn search_survives_odd_rows() {
        for (count, ones) in [(0, 200), (1, 200), (2, 200), (1025, 0), (300, 1), (300, 1000), (300, 2048)] {
            let rows = families(count, ones, 5);
            for (least, near) in [(0, 0), (1, 1), (115, 5), (2049, 1), (115, u32::MAX)] {
                let want = brute(&rows, least, near.max(1));
                assert!(tuned(&rows, least, near, 4, &TUNING).iter().all(|pair| want.binary_search(pair).is_ok()));
            }
        }
    }

    #[test]
    fn equal_rows_are_all_found() {
        // Empty rows match nothing; the others share one large bucket in every table.
        let mut rows = vec![0; 20_000 * WIDTH];
        rows.extend(families(1, 200, 2).repeat(3000));
        let got = join(&rows, 115, 5, 8);
        assert_eq!(got.len(), (1..=3000 - 5).sum::<usize>());
        assert!(got.iter().all(|&(i, j, shared)| i >= 20_000 && i + 5 <= j && shared == 200));
    }

    #[test]
    fn distances_match_definition() {
        let mut random = random(8);
        for _ in 0..200 {
            let base: Sketch = std::array::from_fn(|_| random() as u8);
            let others: [Sketch; WIDE] = std::array::from_fn(|k| std::array::from_fn(|at| if random() % 8 < k { random() as u8 } else { base[at] ^ (random() % 2 * 255 * (k / 7)) as u8 }));
            let ones = |a: &Sketch, b: &Sketch| a.iter().zip(b).map(|(a, b)| (a ^ b).count_ones()).sum::<u32>();
            for limit in [0, 1, 30, 64, 128] {
                let want = (0..WIDE).filter(|&k| ones(&base, &others[k]) <= limit).map(|k| 1 << (8 * k)).sum::<u64>();
                assert_eq!(close(&base, &others, limit), want);
            }
            let (a, b): (Signature, Signature) = (std::array::from_fn(|k| others[k]), std::array::from_fn(|k| others[k + 3]));
            assert_eq!(distance(&a, &b), (0..KINDS).map(|k| ones(&a[k], &b[k])).sum());
        }
        let (zeros, all) = ([[0; 16]; KINDS], [[255; 16]; KINDS]);
        assert_eq!(distance(&zeros, &all), 128 * KINDS as u32);
        assert_eq!(close(&zeros[0], &[all[0]; WIDE], 127), 0);
    }
}
