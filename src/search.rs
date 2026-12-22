//! Similarity search: min-max hashing, then counting shared buckets.
//!
//! Output is the same set of `(i, j, votes)` as FAST's `simsearch/main` for the same hash seed,
//! apart from accidental 64-bit key collisions (which both versions have).
//!
//! Work is O(n * bits * hashes) + O(n * tables) + O(C), where C is the number of colliding
//! (later member, table) entries. Nothing is hashed or searched for at query time.

use crate::par;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Copy)]
pub struct Params {
    pub bits: usize,
    pub tables: usize,
    pub hashes: usize,
    pub votes: u8,
    pub near: u32,
    pub seed: u32,
    pub threads: usize,
}

/// MurmurHash3_x86_32 of one 4-byte key.
fn murmur(key: u32, seed: u32) -> u32 {
    let k = key.wrapping_mul(0xcc9e2d51).rotate_left(15).wrapping_mul(0x1b873593);
    let mut h = (seed ^ k).rotate_left(13).wrapping_mul(5).wrapping_add(0xe6546b64) ^ 4;
    h ^= h >> 16;
    h = h.wrapping_mul(0x85ebca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2ae35);
    h ^ (h >> 16)
}

const SPREAD: u64 = 0x9e3779b97f4a7c15;

/// One-to-one. Spreads small ranks over the top bits, which choose the slot.
pub(crate) fn spread(x: u32) -> u32 {
    let x = x.wrapping_mul(0x9e3779b1);
    (x ^ (x >> 15)).wrapping_mul(0x85ebca6b)
}

fn mix(key: u64, value: u32) -> u64 {
    let x = (key ^ value as u64).wrapping_mul(SPREAD);
    x ^ (x >> 32)
}

/// Lanes per block: five vectors, so that loading a bit's index costs little next to its lanes.
const LANES: usize = 80;
/// Bits per section of a block's table. One section is 80 KB and stays in L1 for a whole batch.
const SECTION: usize = 1024;
/// Rows hashed against one section before moving to the next.
const BATCH: usize = 128;
/// Rows per job, and per chunk of keys.
pub(crate) const CHUNK: usize = 1024;
/// A rank of 255 or more. About one lane in 10^11 for FAST's fingerprints (10% of bits set).
const FAR: u8 = 255;

/// Keys by chunk of rows, then table, then row, so that reading one table is sequential.
pub struct Keys {
    pub count: usize,
    chunks: Chunks,
}

/// Up to four byte ranks fit in 32 bits. Wide keys are for more hashes, or any rank past 255.
enum Chunks {
    Narrow(Vec<Vec<u32>>),
    Wide(Vec<Vec<u64>>),
}

pub(crate) trait Key: Copy + Ord + Default + Send + Sync {
    /// Drops the top `skip` bits, then returns the next `bits`.
    fn digit(self, skip: u32, bits: u32) -> usize;
}

impl Key for u32 {
    fn digit(self, skip: u32, bits: u32) -> usize {
        ((self << skip) >> (32 - bits)) as usize
    }
}

impl Key for u64 {
    fn digit(self, skip: u32, bits: u32) -> usize {
        ((self << skip) >> (64 - bits)) as usize
    }
}

/// Each lane is one min-hash or max-hash of one table. Only the order of a permutation's hash
/// values matters, so a lane stores each bit's rank from the low (min) or high (max) end, cut off
/// at 255. All lanes then take a minimum of bytes. A lane that ends at 255 is resolved exactly.
struct Lane {
    seed: u32,
    high: bool,
}

pub fn keys(fingerprints: &[u8], p: &Params) -> Keys {
    let hasher = Hasher::new(fingerprints, p);
    let narrow = match p.hashes {
        1 => hasher.narrow::<1>(),
        2 => hasher.narrow::<2>(),
        3 => hasher.narrow::<3>(),
        4 => hasher.narrow::<4>(),
        _ => None,
    };
    let chunks = narrow.map_or_else(|| Chunks::Wide(hasher.wide()), Chunks::Narrow);
    Keys { count: hasher.count, chunks }
}

pub(crate) struct Hasher<'a> {
    fingerprints: &'a [u8],
    width: usize,
    count: usize,
    lanes: Vec<Lane>,
    blocks: Vec<Vec<[u8; LANES]>>,
    p: &'a Params,
}

#[derive(Default)]
pub(crate) struct Batch {
    set: Vec<u16>,
    /// End of each row's part of `set`, after a leading zero.
    pub ends: Vec<usize>,
    /// Every lane of every row.
    pub ranks: Vec<[u8; LANES]>,
}

impl<'a> Hasher<'a> {
    pub fn new(fingerprints: &'a [u8], p: &'a Params) -> Self {
        let width = p.bits / 8;
        let count = fingerprints.len() / width;
        assert!(p.bits <= 1 << 15);
        let half = p.hashes.div_ceil(2);
        let lanes: Vec<Lane> = (0..p.tables * p.hashes)
            .map(|lane| {
                let (table, h) = (lane / p.hashes, lane % p.hashes);
                Lane { seed: p.seed.wrapping_add((table * half + h % half) as u32), high: h >= half }
            })
            .collect();
        let blocks = par::jobs(lanes.len().div_ceil(LANES), p.threads, Vec::new, |order, block| {
            let used = LANES.min(lanes.len() - block * LANES);
            let mut table = vec![std::array::from_fn(|slot| if slot < used { FAR } else { 0 }); p.bits];
            for (slot, lane) in lanes.iter().skip(block * LANES).take(LANES).enumerate() {
                for (rank, bit) in nearest(lane, p.bits, order).enumerate() {
                    table[bit][slot] = rank as u8;
                }
            }
            table
        });
        Hasher { fingerprints, width, count, lanes, blocks, p }
    }

    /// One-to-one keys: equal only if every min and max is. None if some rank is FAR.
    fn narrow<const H: usize>(&self) -> Option<Vec<Vec<u32>>> {
        let failed = AtomicBool::new(false);
        let keys = |_, rows| vec![0; rows * self.p.tables];
        let chunks = self.chunks(&failed, keys, |batch, out, rows, first| {
            if batch.ranks.as_flattened().contains(&FAR) {
                // Unused lanes are never FAR, because their tables hold zeros.
                failed.store(true, Ordering::Relaxed);
                return;
            }
            // Table by table, so that each table's keys are written in sequence.
            for (table, keys) in out.chunks_exact_mut(rows).enumerate() {
                let ranks = batch.ranks.chunks_exact(self.blocks.len());
                for (key, row) in keys[first..].iter_mut().zip(ranks) {
                    let mut four = [0; 4];
                    four[..H].copy_from_slice(&row.as_flattened()[table * H..table * H + H]);
                    *key = spread(u32::from_le_bytes(four));
                }
            }
        });
        (!failed.into_inner()).then_some(chunks)
    }

    fn wide(&self) -> Vec<Vec<u64>> {
        self.chunks(&AtomicBool::new(false), |_, rows| vec![0; rows * self.p.tables], |batch, out, rows, first| {
            for (r, row) in batch.ranks.chunks_exact(self.blocks.len()).enumerate() {
                let set = &batch.set[batch.ends[r]..batch.ends[r + 1]];
                let values = row.as_flattened()[..self.lanes.len()].chunks_exact(self.p.hashes);
                for (table, (values, lanes)) in values.zip(self.lanes.chunks_exact(self.p.hashes)).enumerate() {
                    out[table * rows + first + r] = wide_key(values, lanes, set);
                }
            }
        })
    }

    /// Hashes all rows, in chunks. `new(first row, rows in chunk)` makes a chunk's output, and
    /// `write(batch, output, rows in chunk, batch's first row in chunk)` fills it.
    pub fn chunks<T: Send>(&self, stop: &AtomicBool, new: impl Fn(usize, usize) -> T + Sync, write: impl Fn(&Batch, &mut T, usize, usize) + Sync) -> Vec<T> {
        par::jobs(self.count.div_ceil(CHUNK), self.p.threads, Batch::default, |batch, chunk| {
            let start = chunk * CHUNK;
            let rows = CHUNK.min(self.count - start);
            let mut out = new(start, rows);
            for first in (0..rows).step_by(BATCH) {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                let size = BATCH.min(rows - first);
                self.lowest(&self.fingerprints[(start + first) * self.width..][..size * self.width], batch);
                write(batch, &mut out, rows, first);
            }
            out
        })
    }

    fn lowest(&self, rows: &[u8], batch: &mut Batch) {
        let Batch { set, ends, ranks } = batch;
        set.clear();
        ends.clear();
        ends.push(0);
        for row in rows.chunks_exact(self.width) {
            set_bits(row, set);
            ends.push(set.len());
        }
        ranks.clear();
        ranks.resize((ends.len() - 1) * self.blocks.len(), [FAR; LANES]);
        let mut from = ends[..ends.len() - 1].to_vec();
        for section in 0..self.p.bits.div_ceil(SECTION) {
            let limit = ((section + 1) * SECTION) as u16;
            let to: Vec<usize> = from.iter().zip(&ends[1..]).map(|(&f, &e)| f + set[f..e].partition_point(|&bit| bit < limit)).collect();
            for (b, table) in self.blocks.iter().enumerate() {
                for (r, (&from, &to)) in from.iter().zip(&to).enumerate() {
                    lowest(table, &set[from..to], &mut ranks[r * self.blocks.len() + b]);
                }
            }
            from = to;
        }
    }
}

/// The bits ranked below FAR, in order.
fn nearest<'a>(lane: &Lane, bits: usize, order: &'a mut Vec<u64>) -> impl Iterator<Item = usize> + 'a {
    order.clear();
    order.extend((0..bits as u32).map(|bit| (place(lane, bit) as u64) << 32 | bit as u64));
    let kept = bits.min(FAR as usize);
    if kept < bits {
        order.select_nth_unstable(kept);
    }
    order[..kept].sort_unstable();
    order[..kept].iter().map(|entry| *entry as u32 as usize)
}

fn place(lane: &Lane, bit: u32) -> u32 {
    let hash = murmur(bit, lane.seed);
    if lane.high { !hash } else { hash }
}

/// One-to-one for up to four hashes. With more, distinct values can collide by accident, as in
/// FAST.
fn wide_key(values: &[u8], lanes: &[Lane], set: &[u16]) -> u64 {
    let exact = values.iter().zip(lanes).map(|(&rank, lane)| if rank == FAR { far(lane, set) } else { rank as u32 });
    exact.fold(0, |k, value| if values.len() <= 4 { k << 16 | value as u64 } else { mix(k, value) }).wrapping_mul(SPREAD)
}

/// Stands for the lowest bit itself, and is above every byte rank.
fn far(lane: &Lane, set: &[u16]) -> u32 {
    match set.iter().min_by_key(|&&bit| place(lane, bit as u32)) {
        Some(&bit) => 256 + bit as u32,
        None => 0xffff,
    }
}

/// Appends the positions of the set bits.
#[inline(never)]
pub(crate) fn set_bits(bytes: &[u8], set: &mut Vec<u16>) {
    let mut at = set.len();
    // Spare room, because each word writes eight positions whether or not it has them.
    set.resize(at + bytes.len() * 8 + 8, 0);
    for (w, chunk) in bytes.chunks(8).enumerate() {
        let mut eight = [0; 8];
        eight[..chunk.len()].copy_from_slice(chunk);
        let mut word = u64::from_be_bytes(eight);
        let ones = word.count_ones() as usize;
        let mut take = || {
            let zeros = word.leading_zeros();
            word &= !((1 << 63) >> (zeros & 63));
            (w * 64) as u16 + zeros as u16
        };
        set[at..at + 8].fill_with(&mut take);
        if ones > 8 {
            set[at + 8..at + ones].fill_with(&mut take);
        }
        at += ones;
    }
    set.truncate(at);
}

/// Lowers `low` to the lane-wise minimum over the given bits.
#[inline(never)]
pub(crate) fn lowest(table: &[[u8; LANES]], set: &[u16], low: &mut [u8; LANES]) {
    // Two chains hide the latency of a minimum.
    let (mut even, mut odd) = (*low, *low);
    let mut pairs = set.chunks_exact(2);
    for pair in &mut pairs {
        let (a, b) = (&table[pair[0] as usize], &table[pair[1] as usize]);
        for lane in 0..LANES {
            even[lane] = even[lane].min(a[lane]);
        }
        for lane in 0..LANES {
            odd[lane] = odd[lane].min(b[lane]);
        }
    }
    for &bit in pairs.remainder() {
        for lane in 0..LANES {
            even[lane] = even[lane].min(table[bit as usize][lane]);
        }
    }
    for lane in 0..LANES {
        low[lane] = even[lane].min(odd[lane]);
    }
}

/// One table's buckets. `later[i]` is the start and length, in `members`, of the fingerprints
/// after `i` that share its bucket.
pub struct Buckets {
    later: Vec<(u32, u32)>,
    members: Vec<u32>,
}

/// Entries that `gather` always copies, and spare entries at the end of `members`.
const COPY: usize = 16;
/// Longer runs are counted in place. Copying the others first keeps the mispredicted end of each
/// run away from the counting, which matters when `members` is far larger than the caches.
const LONG: usize = 64;

#[derive(Default)]
pub(crate) struct Scratch<K> {
    coarse: Vec<(K, u32)>,
    fine: Vec<(K, u32)>,
}

/// Slots of the second counting sort. Its counts and entries fit in L1.
const FINE: usize = 1 << 11;

/// Stable counting sort on `digit`. Leaves the end of each slot in `ends`.
fn scatter<K: Key>(from: impl Iterator<Item = (K, u32)> + Clone, to: &mut [(K, u32)], ends: &mut [u32], digit: impl Fn(K) -> usize) {
    ends.fill(0);
    from.clone().for_each(|entry| ends[digit(entry.0)] += 1);
    let mut sum = 0;
    for end in ends.iter_mut() {
        (*end, sum) = (sum, sum + *end);
    }
    from.for_each(|entry| {
        let at = &mut ends[digit(entry.0)];
        to[*at as usize] = entry;
        *at += 1;
    });
}

pub(crate) fn buckets<K: Key>(chunks: &[Vec<K>], count: usize, tables: usize, table: usize, scratch: &mut Scratch<K>) -> Buckets {
    let column = chunks.iter().flat_map(|chunk| {
        let rows = chunk.len() / tables;
        &chunk[table * rows..(table + 1) * rows]
    });
    // Two counting sorts on the key's top bits. They end with about as many slots as keys, so
    // most slots hold one distinct key and need no sorting.
    let coarse_bits = (count / FINE).next_power_of_two().ilog2().clamp(1, 20);
    let Scratch { coarse, fine } = scratch;
    coarse.resize(count, Default::default());
    fine.resize(count, Default::default());
    let mut parts = vec![0u32; 1 << coarse_bits];
    scatter(column.copied().zip(0..), coarse, &mut parts, |key| key.digit(0, coarse_bits));
    let mut later = vec![(0, 0); count];
    let mut members = vec![0; count + COPY];
    let mut ends = [0; FINE];
    // Backwards, a run's length is known at each member, and no branch depends on the data.
    // `members` fills from its end, without the first of each bucket: it is nobody's later partner.
    let mut free = count;
    for (p, &end) in parts.iter().enumerate().rev() {
        let first = if p == 0 { 0 } else { parts[p - 1] };
        let part = &coarse[first as usize..end as usize];
        let fine = &mut fine[..part.len()];
        scatter(part.iter().copied(), fine, &mut ends, |key| key.digit(coarse_bits, FINE.ilog2()));
        finish(fine);
        if fine.is_empty() {
            continue;
        }
        let mut length = 0;
        for pair in fine.windows(2).rev() {
            let (key, row) = pair[1];
            let same = pair[0].0 == key;
            later[row as usize] = (free as u32, length);
            // Written each time, but kept only if the bucket has an earlier member.
            members[free - 1] = row;
            free -= same as usize;
            length = if same { length + 1 } else { 0 };
        }
        later[fine[0].1 as usize] = (free as u32, length);
    }
    Buckets { later, members }
}

/// Sorts entries whose keys' top bits are already in order. Rows with equal keys stay ascending.
fn finish<K: Key>(entries: &mut [(K, u32)]) {
    let mut moves = 0;
    for e in 1..entries.len() {
        let entry = entries[e];
        let mut at = e;
        while at > 0 && entries[at - 1].0 > entry.0 {
            entries[at] = entries[at - 1];
            at -= 1;
        }
        entries[at] = entry;
        moves += e - at;
        // Insertion is only fast if few entries are out of place.
        if moves > 8 * e + 64 {
            entries.sort_unstable();
            return;
        }
    }
}

pub struct Found {
    /// Records of FAST's pair format: `i, 2 * m, (j, votes) * m`, all little-endian u32.
    pub records: Vec<Vec<u32>>,
    pub pairs: u64,
    pub collisions: u64,
}

const QUERIES: usize = 1024;
/// Queries whose bucket lists are collected together.
const GROUP: usize = 64;

pub fn search(keys: &Keys, p: &Params) -> Found {
    tally(&index(keys, p), keys.count, p, None)
}

/// Like `search`, but keeps only pairs that share at least `least` set bits, and stores that
/// number instead of the votes.
pub fn search_exact(fingerprints: &[u8], keys: &Keys, least: u32, p: &Params) -> Found {
    tally(&index(keys, p), keys.count, p, Some(&Check::new(fingerprints, least, p)))
}

/// Exact comparison of candidates, in two steps. The first uses sketches: each row's two halves
/// XORed together. Folding can cancel differences but not add any, so sketches never differ in
/// more bits than their rows do, and rejecting on them is exact.
pub struct Check<'a> {
    rows: &'a [u8],
    width: usize,
    /// `blocks` per row, padded with zeros.
    sketches: Vec<Block>,
    blocks: usize,
    ones: Vec<u32>,
    most: u32,
    least: u32,
}

/// One cache line, so that reading a block misses at most once.
#[derive(Clone, Copy)]
#[repr(align(128))]
struct Block([u8; 128]);

impl<'a> Check<'a> {
    pub fn new(rows: &'a [u8], least: u32, p: &Params) -> Self {
        let width = p.bits / 8;
        assert!(width % 2 == 0);
        let half = width / 2;
        let count = rows.len() / width;
        let blocks = half.div_ceil(128);
        let mut sketches = vec![Block([0; 128]); count * blocks];
        par::rows(&mut sketches, blocks, p.threads, |start, out| {
            for (out, row) in out.chunks_exact_mut(blocks).zip(rows[start * width..].chunks_exact(width)) {
                let (a, b) = row.split_at(half);
                for (out, (a, b)) in out.iter_mut().zip(a.chunks(128).zip(b.chunks(128))) {
                    for ((out, a), b) in out.0.iter_mut().zip(a).zip(b) {
                        *out = a ^ b;
                    }
                }
            }
        });
        let mut ones = vec![0; count];
        par::rows(&mut ones, 1, p.threads, |start, out| {
            for (out, row) in out.iter_mut().zip(rows[start * width..].chunks_exact(width)) {
                *out = count_ones(row, row, |a, b| a & b);
            }
        });
        let most = ones.iter().copied().max().unwrap_or(0);
        Check { rows, width, sketches, blocks, ones, most, least }
    }

    /// Lists the partners that pass, with their shared bits.
    #[inline(never)]
    fn keep(&self, i: usize, partners: &[u32], passed: &mut Vec<(u32, u32)>) {
        let own = &self.sketches[i * self.blocks..][..self.blocks];
        passed.clear();
        passed.resize(partners.len(), (0, 0));
        // Rows with x and y ones that differ in d bits share (x + y - d) / 2. Taking the largest y
        // saves a scattered read, and loses nothing when all rows have equally many ones.
        let limit = self.ones[i] + self.most;
        // Read one byte of each sketch first. So short a loop lets the processor wait for many
        // cache misses at once, which the comparisons below are too long for.
        let touch = partners.iter().fold(0, |sum, &j| sum ^ self.sketches[j as usize * self.blocks].0[0]);
        std::hint::black_box(touch);
        let mut kept = 0;
        for &j in partners {
            let row = &self.sketches[j as usize * self.blocks..][..self.blocks];
            let differ: u32 = own.iter().zip(row).map(|(a, b)| count_ones(&a.0, &b.0, |a, b| a ^ b)).sum();
            passed[kept] = (j, 0);
            kept += (differ + 2 * self.least <= limit) as usize;
        }
        passed.truncate(kept);
        let own = &self.rows[i * self.width..][..self.width];
        passed.retain_mut(|(j, shared)| {
            *shared = count_ones(own, &self.rows[*j as usize * self.width..][..self.width], |a, b| a & b);
            *shared >= self.least
        });
    }
}

/// Ones in `op` of two equally long rows.
#[inline]
pub(crate) fn count_ones(a: &[u8], b: &[u8], op: impl Fn(u8, u8) -> u8) -> u32 {
    let (a, a_end) = a.as_chunks::<128>();
    let (b, b_end) = b.as_chunks::<128>();
    let mut sum = 0;
    for (a, b) in a.iter().zip(b) {
        // Byte lanes reach at most 64 in 128 bytes, so one wide sum at the end is enough.
        let ones: [u8; 128] = std::array::from_fn(|k| op(a[k], b[k]).count_ones() as u8);
        let mut lanes = [0u8; 16];
        for row in ones.as_chunks::<16>().0 {
            for lane in 0..16 {
                lanes[lane] += row[lane];
            }
        }
        sum += lanes.iter().map(|&lane| lane as u32).sum::<u32>();
    }
    sum + a_end.iter().zip(b_end).map(|(&a, &b)| op(a, b).count_ones()).sum::<u32>()
}

/// Every table's buckets.
pub fn index(keys: &Keys, p: &Params) -> Vec<Buckets> {
    assert!(keys.count < u32::MAX as usize);
    fn all<K: Key>(chunks: &[Vec<K>], count: usize, p: &Params) -> Vec<Buckets> {
        par::jobs(p.tables, p.threads, Scratch::default, |scratch, t| buckets(chunks, count, p.tables, t, scratch))
    }
    match &keys.chunks {
        Chunks::Narrow(chunks) => all(chunks, keys.count, p),
        Chunks::Wide(chunks) => all(chunks, keys.count, p),
    }
}

/// A vote counter. Bytes keep the counters of 75,000 fingerprints in L1.
pub(crate) trait Counter: Copy + Ord + Default + Send {
    const MAX: usize;
    fn new(value: u32) -> Self;
    fn value(self) -> u32;
}

macro_rules! counter {
    ($type:ty) => {
        impl Counter for $type {
            const MAX: usize = <$type>::MAX as usize;
            fn new(value: u32) -> Self {
                value as $type
            }
            fn value(self) -> u32 {
                self as u32
            }
        }
    };
}
counter!(u8);
counter!(u16);

struct Work<C> {
    /// `base + votes` for fingerprints seen by the current query. Earlier queries left at most
    /// `base`, which counts as zero, so the counters are rarely cleared.
    tally: Vec<C>,
    base: usize,
    runs: Vec<(u32, u32, u32)>,
    partners: Vec<u32>,
    long: Vec<(u32, u32, u32)>,
    chosen: Vec<u32>,
    near: Vec<u32>,
    passed: Vec<(u32, u32)>,
}

/// Counts shared buckets for every pair, and keeps pairs with enough votes.
pub fn tally(tables: &[Buckets], count: usize, p: &Params, check: Option<&Check>) -> Found {
    // Bytes must leave room above the largest count for `base` to grow.
    if tables.len() <= 200 { count_votes::<u8>(tables, count, p, check) } else { count_votes::<u16>(tables, count, p, check) }
}

fn count_votes<C: Counter>(tables: &[Buckets], count: usize, p: &Params, check: Option<&Check>) -> Found {
    assert!(tables.len() < 1 << 15 && p.votes > 0);
    let state = || Work {
        tally: vec![C::default(); count],
        base: 0,
        runs: vec![(0, 0, 0); GROUP * (tables.len() + 1)],
        partners: vec![0; LONG * (tables.len() + 1)],
        long: vec![(0, 0, 0); tables.len() + 1],
        chosen: Vec::new(),
        near: Vec::new(),
        passed: Vec::new(),
    };
    let parts = par::jobs(count.div_ceil(QUERIES), p.threads, state, |work, part| {
        let range = part * QUERIES..((part + 1) * QUERIES).min(count);
        scan(tables, range, p, check, work)
    });
    let mut found = Found { records: Vec::new(), pairs: 0, collisions: 0 };
    for (records, pairs, collisions) in parts {
        found.records.push(records);
        found.pairs += pairs;
        found.collisions += collisions;
    }
    found
}

#[inline(never)]
fn scan<C: Counter>(tables: &[Buckets], range: std::ops::Range<usize>, p: &Params, check: Option<&Check>, work: &mut Work<C>) -> (Vec<u32>, u64, u64) {
    let mut out = Vec::new();
    let (mut pairs, mut collisions) = (0, 0);
    let stride = tables.len() + 1;
    for first in range.clone().step_by(GROUP) {
        let size = GROUP.min(range.end - first);
        let mut ends = [0; GROUP];
        for (t, table) in tables.iter().enumerate() {
            for (q, &(start, length)) in table.later[first..first + size].iter().enumerate() {
                // Always write, and only keep the slot if there are partners.
                work.runs[q * stride + ends[q]] = (t as u32, start, length);
                ends[q] += (length != 0) as usize;
            }
        }
        for q in 0..size {
            let i = (first + q) as u32;
            let runs = &work.runs[q * stride..q * stride + ends[q]];
            let seen = runs.iter().map(|run| run.2 as usize).sum::<usize>();
            let (short, long) = gather(tables, runs, &mut work.partners, &mut work.long);
            collisions += seen as u64;
            if work.base + tables.len() > C::MAX {
                work.tally.fill(C::default());
                work.base = 0;
            }
            // One spare slot, because `vote` always writes.
            if work.chosen.len() <= seen {
                work.chosen.resize(seen + 1, 0);
            }
            let goal = work.base + p.votes as usize;
            let chosen = if p.votes as usize > tables.len() { 0 } else { vote_all(tables, &work.partners[..short], &work.long[..long], (&mut work.tally, work.base, goal), &mut work.chosen) };
            let header = out.len();
            out.extend([i, 0]);
            if let Some(check) = check {
                work.near.clear();
                for &j in &work.chosen[..chosen] {
                    work.tally[j as usize] = C::default();
                    if j - i >= p.near {
                        work.near.push(j);
                    }
                }
                check.keep(i as usize, &work.near, &mut work.passed);
                out.extend(work.passed.iter().flat_map(|pair| [pair.0, pair.1]));
            } else {
                for &j in &work.chosen[..chosen] {
                    let counter = &mut work.tally[j as usize];
                    if j - i >= p.near {
                        out.extend([j, counter.value() - work.base as u32]);
                    }
                    *counter = C::default();
                }
            }
            // Every counter left has fewer than `votes` votes.
            work.base = goal - 1;
            let size = out.len() - header - 2;
            if size == 0 {
                out.truncate(header);
            } else {
                out[header + 1] = size as u32;
                pairs += size as u64 / 2;
            }
        }
    }
    (out, pairs, collisions)
}

/// Copies the short runs of partners into one list. A fixed-size copy avoids a mispredicted
/// branch for each. Lists the long runs, which are counted in place, and returns both counts.
#[inline(never)]
fn gather(tables: &[Buckets], runs: &[(u32, u32, u32)], partners: &mut [u32], long: &mut [(u32, u32, u32)]) -> (usize, usize) {
    let (mut at, mut longs) = (0, 0);
    for &run in runs {
        let (table, start, length) = (run.0 as usize, run.1 as usize, run.2 as usize);
        partners[at..at + COPY].copy_from_slice(&tables[table].members[start..start + COPY]);
        if length > COPY && length <= LONG {
            partners[at + COPY..at + length].copy_from_slice(&tables[table].members[start + COPY..start + length]);
        }
        long[longs] = run;
        at += if length <= LONG { length } else { 0 };
        longs += (length > LONG) as usize;
    }
    (at, longs)
}

/// Adds one vote per partner. Lists each partner that reaches `goal`, once, from `chosen[kept]`.
#[inline]
pub(crate) fn vote<C: Counter>(partners: &[u32], tally: &mut [C], base: usize, goal: usize, chosen: &mut [u32], mut kept: usize) -> usize {
    let (base, goal) = (base as u32, goal as u32);
    for &j in partners {
        let counter = &mut tally[j as usize];
        let votes = counter.value().max(base) + 1;
        *counter = C::new(votes);
        chosen[kept] = j;
        kept += (votes == goal) as usize;
    }
    kept
}

/// Votes for the short runs' partners, then for each long run.
#[inline(never)]
fn vote_all<C: Counter>(tables: &[Buckets], partners: &[u32], long: &[(u32, u32, u32)], work: (&mut [C], usize, usize), chosen: &mut [u32]) -> usize {
    let (tally, base, goal) = work;
    let mut kept = vote(partners, tally, base, goal, chosen, 0);
    for &(table, start, length) in long {
        let run = &tables[table as usize].members[start as usize..][..length as usize];
        kept = vote(run, tally, base, goal, chosen, kept);
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Keys agree exactly when every 32-bit min and max does, including sparse and empty
    /// fingerprints, whose ranks pass 255.
    #[test]
    fn keys_match_definition() {
        for (hashes, dense) in [(1, false), (3, false), (4, false), (6, false), (1, true), (2, true), (3, true), (4, true), (6, true)] {
            let p = Params { bits: 1024, tables: 5, hashes, votes: 1, near: 1, seed: 7, threads: 3 };
            let mut x = 9u64;
            let mut data = vec![0u8; 1100 * 128];
            for (row, bytes) in data.chunks_mut(128).enumerate() {
                for _ in 0..if dense { 300 } else { [0, 1, 2, 5, 60][row % 5] } {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let bit = (x >> 33) as usize % if row % 5 < 3 && !dense { 12 } else { 1024 };
                    bytes[bit / 8] |= 128 >> (bit % 8);
                }
            }
            let half = p.hashes.div_ceil(2);
            let slow: Vec<Vec<u32>> = data.chunks(128).flat_map(|bytes| {
                let set: Vec<u32> = (0..1024).filter(|b| bytes[b / 8] & (128 >> (b % 8)) != 0).map(|b| b as u32).collect();
                (0..5).map(|t| (0..hashes).map(|h| {
                    let values = set.iter().map(|&b| murmur(b, 7 + (t * half + h % half) as u32));
                    if h < half { values.min().unwrap_or(u32::MAX) } else { values.max().unwrap_or(0) }
                }).collect()).collect::<Vec<_>>()
            }).collect();
            let fast = keys(&data, &p);
            let at = |i: usize, t: usize| match &fast.chunks {
                Chunks::Narrow(c) => c[i / CHUNK][t * (c[i / CHUNK].len() / 5) + i % CHUNK] as u64,
                Chunks::Wide(c) => c[i / CHUNK][t * (c[i / CHUNK].len() / 5) + i % CHUNK],
            };
            assert_eq!(matches!(fast.chunks, Chunks::Narrow(_)), dense && hashes <= 4);
            for t in 0..5 {
                for i in 0..1100 {
                    for j in 0..i {
                        assert_eq!(at(i, t) == at(j, t), slow[i * 5 + t] == slow[j * 5 + t], "{i} {j} {t}");
                    }
                }
            }
        }
    }

    #[test]
    fn murmur_matches_reference() {
        // Published MurmurHash3_x86_32 vectors for 4 zero bytes and 0x87654321.
        assert_eq!(murmur(0, 0), 0x2362f9de);
        assert_eq!(murmur(0x87654321, 0), 0xf55b516b);
        assert_eq!(murmur(0x87654321, 0x5082edee), 0x2362f9de);
    }

    /// The sketch filter must not lose pairs, for any widths and numbers of ones.
    #[test]
    fn check_matches_definition() {
        let mut x = 5u64;
        let mut random = || { x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (x >> 33) as usize };
        for width in [2, 40, 128, 256, 300] {
            let base: Vec<u8> = (0..width).map(|_| random() as u8).collect();
            let rows: Vec<u8> = (0..90 * width).map(|k| if random() % 90 < k / width { random() as u8 } else { base[k % width] }).collect();
            let row = |i: usize| &rows[i * width..(i + 1) * width];
            let p = Params { bits: width * 8, tables: 1, hashes: 1, votes: 1, near: 1, seed: 0, threads: 2 };
            for least in [0, width as u32 * 2, width as u32 * 3, width as u32 * 4] {
                let check = Check::new(&rows, least, &p);
                for i in 0..90 {
                    let all: Vec<u32> = (0..90).collect();
                    let mut got = Vec::new();
                    check.keep(i, &all, &mut got);
                    let want: Vec<(u32, u32)> = all.iter().map(|&j| (j, row(i).iter().zip(row(j as usize)).map(|(a, b)| (a & b).count_ones()).sum()))
                        .filter(|pair| pair.1 >= least).collect();
                    assert_eq!(got, want);
                }
            }
        }
    }

    /// Against the definition: compare every pair's keys.
    #[test]
    fn matches_brute_force() {
        let mut x = 1u64;
        let mut random = || { x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); x >> 33 };
        for (count, range, near, votes, threads) in [(1, 3, 1, 1, 1), (2, 1, 1, 1, 3), (700, 9, 5, 2, 4), (1500, 40, 1, 3, 8), (1025, 2, 7, 2, 2)] {
            let p = Params { bits: 0, tables: 11, hashes: 4, votes, near, seed: 0, threads };
            let keys: Vec<u64> = (0..count * 11).map(|_| mix(0, (random() % range) as u32)).collect();
            let mut want = Vec::new();
            for i in 0..count {
                for j in i + 1..count {
                    let v = (0..11).filter(|t| keys[i * 11 + t] == keys[j * 11 + t]).count() as u32;
                    if v >= votes as u32 && (j - i) as u32 >= near { want.push((i as u32, j as u32, v)); }
                }
            }
            let columns = |rows: &[u64]| (0..11).flat_map(|t| rows.iter().skip(t).step_by(11).copied().collect::<Vec<_>>()).collect();
            let stored = Keys { count, chunks: Chunks::Wide(keys.chunks(CHUNK * 11).map(columns).collect()) };
            let mut got = Vec::new();
            for r in search(&stored, &p).records {
                let mut at = 0;
                while at < r.len() {
                    for m in 0..r[at + 1] as usize / 2 { got.push((r[at], r[at + 2 + 2 * m], r[at + 3 + 2 * m])); }
                    at += 2 + r[at + 1] as usize;
                }
            }
            got.sort();
            assert_eq!(got, want);
        }
    }
}
