//! Exact all-pairs Jaccard search at 4/5 over packed 2,048-bit rows.
//! The number of pairs can be quadratic. Results are materialized in memory.
use crate::{par, simd::shared};
mod group;

type Row = [u8; 256];
type Pair = (u32, u32);
type Witnesses = Vec<Vec<[u8; 6]>>;
const SHARDS: usize = 512;

/// Sorted, unique zero-based pairs (i, j), i < j. Empty rows never match.
/// Zero threads selects available parallelism. Workers are capped at 64.
/// Returns an error for partial rows or more than 8,388,607 fingerprints.
///
/// ```
/// let mut data = [0u8; 3 * 256];
/// data[0] = 0b11111;
/// data[256] = 0b1111;
/// assert_eq!(fastscan::exact::pairs(&data, 1).unwrap(), [(0, 1)]);
/// ```
pub fn pairs(data: &[u8], threads: usize) -> Result<Vec<(u32, u32)>, &'static str> {
    let (rows, tail) = data.as_chunks::<256>();
    if !tail.is_empty() {
        return Err("each exact fingerprint must contain 256 bytes");
    }
    if rows.len() > MASK as usize {
        return Err("exact search supports at most 8,388,607 rows");
    }
    let threads = par::threads(threads).min(64);
    if rows.len() <= 4096 {
        return Ok(brute(rows, threads));
    }
    Ok(indexed(rows, threads))
}

#[derive(Clone, Copy)]
#[repr(C, packed)]
struct Entry {
    slot: u16,
    low: u32,
}
impl Entry {
    #[inline(always)]
    fn unpack(self) -> u64 {
        ((self.slot as u64) << 39) | self.low as u64
    }
}
const MASK: u64 = (1 << 23) - 1;
fn tokens(row: &Row, v: &mut Vec<u16>) {
    v.clear();
    for (i, chunk) in row.as_chunks::<8>().0.iter().enumerate() {
        let mut word = u64::from_le_bytes(*chunk);
        while word != 0 {
            v.push((64 * i + word.trailing_zeros() as usize) as u16);
            word &= word - 1;
        }
    }
}
fn shape(m: usize) -> (usize, usize) {
    let blocks = 2 * m / 9 + 1;
    ((m / blocks).min(4), blocks)
}
fn exact(a: &Row, b: &Row, total: usize) -> bool {
    total > 0 && 9 * shared(a, b) as usize >= 4 * total
}
fn brute(rows: &[Row], threads: usize) -> Vec<Pair> {
    let sizes: Vec<_> = rows.iter().map(|r| shared(r, r) as usize).collect();
    let mut out: Vec<_> = par::jobs(
        rows.len(),
        threads,
        || (),
        |_, i| {
            let mut v = Vec::new();
            for j in 0..i {
                if exact(&rows[i], &rows[j], sizes[i] + sizes[j]) {
                    v.push((j as u32, i as u32));
                }
            }
            v
        },
    )
    .into_iter()
    .flatten()
    .collect();
    out.sort_unstable();
    out
}
// Keep the last q set positions in the low 11*q bits.
fn hashes(v: &[u16], q: usize) -> impl Iterator<Item = u64> + '_ {
    let mask = (1u64 << (11 * q)) - 1;
    let prefix = (q as u64) << (11 * q);
    let mut key = 0u64;
    v.iter()
        .map(move |&t| {
            key = (key << 11) | u64::from(t);
            (prefix | (key & mask)).wrapping_mul(0x9e3779b97f4a7c15)
        })
        .skip(q - 1)
}

// Reuse the dynamic-programming workspace across a worker's rows.
#[derive(Default)]
struct Selector {
    costs: Vec<u32>,
    dp: Vec<u32>,
    back: Vec<bool>,
}
impl Selector {
    // Minimum estimated posting cost of k non-overlapping q-grams.
    // State (g,s): g groups selected, s positions skipped. One byte per backpointer.
    fn select(&mut self, v: &[u16], q: usize, k: usize, sketch: &[u16], take: &mut [bool]) {
        let slack = v.len() - k * q;

        let Self { costs, dp, back } = self;
        costs.resize(v.len(), 0);
        dp.resize(slack + 1, 0);
        dp.fill(0);
        back.resize(k * (slack + 1), false);
        for (i, hash) in hashes(v, q).enumerate() {
            costs[i] = sketch[(hash >> 44) as usize] as u32;
        }
        for g in 0..k {
            let row = &mut back[g * (slack + 1)..(g + 1) * (slack + 1)];
            let mut best = u32::MAX;
            for ((slot, mark), &cost) in dp.iter_mut().zip(row).zip(&costs[g * q..=g * q + slack]) {
                let take_cost = *slot + cost;
                *mark = best < take_cost;
                best = best.min(take_cost);
                *slot = best;
            }
        }
        let mut s = slack;
        for g in (0..k).rev() {
            while back[g * (slack + 1) + s] {
                s -= 1;
            }
            take[g * q + s] = true;
        }
    }
}
// Stable counting sort. Balance workers by token count rather than row count.
fn ordered_rows(sizes: &[usize], threads: usize) -> (Vec<u32>, Vec<usize>) {
    let mut next = [0; 2049];
    for &size in sizes {
        next[size] += 1;
    }
    let mut total = 0;
    for count in &mut next {
        let start = total;
        total += *count;
        *count = start;
    }
    let mut ids = vec![0; sizes.len()];
    for (id, &size) in sizes.iter().enumerate() {
        ids[next[size]] = id as u32;
        next[size] += 1;
    }

    let mut split = vec![0; threads + 1];
    let work = sizes.iter().sum::<usize>();
    let mut done = 0;
    let mut at = 0;
    for worker in 1..threads {
        while done < worker * work / threads {
            done += sizes[ids[at] as usize];
            at += 1;
        }
        split[worker] = at;
    }
    split[threads] = ids.len();
    (ids, split)
}

fn indexed(rows: &[Row], threads: usize) -> Vec<Pair> {
    let mut sizes = vec![0usize; rows.len()];
    par::rows(&mut sizes, 1, threads, |base, v| {
        for (j, x) in v.iter_mut().enumerate() {
            let r = &rows[base + j];
            *x = shared(r, r) as usize;
        }
    });
    let mut present = [false; 2049];
    for &m in &sizes {
        present[m] = true;
    }
    let mut needed = [[false; 5]; 2049];
    for m in 1..=2048 {
        if present[m] {
            let q = shape(m).0;
            for slot in &mut needed[(4 * m).div_ceil(5)..=m] {
                slot[q] = true;
            }
        }
    }
    let mut meta = vec![(0usize, 0u128); rows.len()];
    par::rows(&mut meta, 1, threads, |start, chunk| {
        for (j, x) in chunk.iter_mut().enumerate() {
            let i = start + j;
            // Every input bit maps to one output bit. Hamming distance cannot increase.
            let mut f = 0u128;
            for w in rows[i].as_chunks::<16>().0 {
                // Refine the previous XOR buckets by the parity of their word index.
                let x = u128::from_le_bytes(*w);
                let even = (f as u64).rotate_left(26) ^ (x as u64).rotate_left(13);
                let odd = ((f >> 64) as u64).rotate_left(26) ^ ((x >> 64) as u64);
                f = (even as u128) | ((odd as u128) << 64);
            }
            *x = (sizes[i], f);
        }
    });

    let sketch = frequencies(rows, &needed, threads);
    let (ids, split) = ordered_rows(&sizes, threads);
    let groups = group::Groups::collect(&ids, &split, rows, &meta, &mut sizes);
    let parts = par::jobs(
        threads,
        threads,
        || (),
        |_, p| {
            let mut lists: Vec<Vec<Entry>> = (0..SHARDS)
                .map(|_| Vec::with_capacity(rows.len() * 54 / threads / SHARDS))
                .collect();

            let mut selector = Selector::default();
            let mut v = Vec::with_capacity(64);
            for &id in &ids[split[p]..split[p + 1]] {
                let i = id as usize;
                let m = sizes[i];
                if m == 0 {
                    continue;
                }
                tokens(&rows[i], &mut v);
                let (width, k) = shape(m);
                let mut take = [false; 2048];
                selector.select(&v, width, k, &sketch, &mut take);
                for q in 1..=4 {
                    if !needed[m][q] {
                        continue;
                    }
                    for (j, hash) in hashes(&v, q).enumerate() {
                        // 9 shard bits + 16 radix bits + 8 tag bits. Seven unused bits above the tag.
                        let probe = width == q && take[j];
                        lists[(hash >> 55) as usize].push(Entry {
                            slot: (hash >> 39) as u16,
                            low: hash as u32 & 0xff000000 | ((probe as u32) << 23) | i as u32,
                        });
                    }
                }
            }
            lists
        },
    );
    // Consume each shard exactly once. Release entries before allocating final pair lists.
    let shards_in: Vec<_> = (0..SHARDS)
        .map(|_| std::sync::Mutex::new(Vec::with_capacity(threads)))
        .collect();
    for part in parts {
        for (dst, v) in shards_in.iter().zip(part) {
            dst.lock().unwrap().push(v);
        }
    }
    let shards = par::jobs(
        SHARDS,
        threads,
        || (),
        |_, b| {
            let parts = std::mem::take(&mut *shards_in[b].lock().unwrap());

            scan_shard(parts, &meta)
        },
    );
    verify(rows, &sizes, &groups, &shards, threads)
}

fn frequencies(rows: &[Row], needed: &[[bool; 5]], threads: usize) -> Vec<u16> {
    let workers = if rows.len() < 200000 { 1 } else { threads };
    let mut tables = par::jobs(
        workers,
        workers,
        || (),
        |_, worker| {
            let mut local = vec![0u16; 1 << 20];
            let mut v = Vec::with_capacity(64);
            for r in rows.iter().skip(worker * 16).step_by(16 * workers) {
                tokens(r, &mut v);
                for q in 1..=4 {
                    if needed[v.len()][q] {
                        for hash in hashes(&v, q) {
                            let x = &mut local[(hash >> 44) as usize];
                            *x = x.saturating_add(1);
                        }
                    }
                }
            }
            local
        },
    );
    let mut total = tables.pop().unwrap();
    for table in tables {
        for (x, y) in total.iter_mut().zip(table) {
            *x = x.saturating_add(y);
        }
    }
    total
}

// Each packed witness stores two 23-bit row IDs. Repeated hits are fine.
fn scan_shard(parts: Vec<Vec<Entry>>, meta: &[(usize, u128)]) -> Witnesses {
    let len = parts.iter().map(Vec::len).sum::<usize>();
    // radix partition by 16 bits below shard
    let mut ends = vec![0usize; 65536];
    let mut tags = vec![0u16; 65536];
    let bin = |x: u64| ((x >> 39) & 65535) as usize;
    for x in parts
        .iter()
        .flat_map(|p| p.iter().copied().map(Entry::unpack))
    {
        ends[bin(x)] += 1;
        tags[bin(x)] |= (((x >> 23) & 1) as u16) << ((x >> 24) & 15);
    }
    let mut sum = 0;
    for x in &mut ends {
        let y = *x;
        *x = sum;
        sum += y;
    }
    let mut order = vec![0u32; len];
    for x in parts
        .iter()
        .flat_map(|p| p.iter().copied().map(Entry::unpack))
    {
        let i = &mut ends[bin(x)];
        order[*i] = x as u32;
        *i += 1;
    }

    let mut found: Vec<Vec<[u8; 6]>> = (0..64).map(|_| Vec::new()).collect();
    let mut tmp = Vec::new();
    let mut prev = 0;
    for (end, tag) in ends.into_iter().zip(tags) {
        let group = &order[prev..end];
        prev = end;
        if group.len() < 2 || tag == 0 {
            continue;
        }
        tmp.clear();
        for &other in group {
            if (tag >> ((other >> 24) & 15)) & 1 == 0 {
                continue;
            }
            let other = other as u64;
            let j = (other & MASK) as usize;
            let (n, g) = meta[j];
            tmp.push(((n as u64) << 32 | other & 0xffffffff, g));
        }
        // Stable scatter preserves (population, original ID) in every list.
        let mut lo = 0;
        for (pos, &(a, f)) in tmp.iter().enumerate() {
            if a & (1 << 23) == 0 {
                continue;
            }
            let i = (a & MASK) as usize;
            let m = (a >> 32) as usize;
            while (tmp[lo].0 >> 32) * 5 < 4 * m as u64 {
                lo += 1;
            }
            let targets = &tmp[lo..pos];
            let check = |&(d, g): &(u64, u128)| {
                let n = (d >> 32) as usize;
                let j = (d & MASK) as usize;
                if ((f ^ g).count_ones() as usize * 9 <= m + n)
                    & (i != j)
                    & ((d ^ a) & 0xff000000 == 0)
                {
                    let x = i.min(j);
                    let y = i.max(j);
                    let bytes = (((x as u64) << 23) | y as u64).to_le_bytes();
                    found[x * 64 / meta.len()].push(bytes[..6].try_into().unwrap());
                }
            };

            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            if tmp.len() > 64 {
                screen(targets, f, m, check);
                continue;
            }
            targets.iter().for_each(check);
        }
    }
    found
}

// The preceding targets have at most m bits. A folded distance above 2m/9
// therefore rules out a match even before looking up their individual sizes.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn screen(targets: &[(u64, u128)], f: u128, m: usize, mut check: impl FnMut(&(u64, u128))) {
    use std::arch::aarch64::*;
    let mut it = targets.chunks_exact(8);
    for group in &mut it {
        // One byte per folded distance. Each sum is at most 128.
        // SAFETY: NEON is available on AArch64. Each group has exactly eight lanes.
        unsafe {
            let count =
                |i: usize| vcntq_u8(std::mem::transmute::<u128, uint8x16_t>(group[i].1 ^ f));
            let four = |i| {
                vpaddq_u8(
                    vpaddq_u8(count(i), count(i + 1)),
                    vpaddq_u8(count(i + 2), count(i + 3)),
                )
            };
            let two = vpaddq_u8(four(0), four(4));
            let dist = vpadd_u8(vget_low_u8(two), vget_high_u8(two));
            let pass = vcle_u8(dist, vdup_n_u8((2 * m / 9).min(128) as u8));
            let mut lanes = vget_lane_u64::<0>(vreinterpret_u64_u8(pass)) & 0x0101010101010101;
            while lanes != 0 {
                check(&group[(lanes.trailing_zeros() / 8) as usize]);
                lanes &= lanes - 1;
            }
        }
    }
    it.remainder().iter().for_each(check);
}

fn verify(
    rows: &[Row],
    sizes: &[usize],
    groups: &group::Groups,
    shards: &[Witnesses],
    threads: usize,
) -> Vec<Pair> {
    // Aggregate witnesses by representative pair before restoring original IDs.
    let unique = par::jobs(
        64,
        threads,
        || (),
        |_, k| {
            let first = (k * rows.len() / 64) >> 9;
            let last = (((k + 1) * rows.len()).div_ceil(64)) >> 9;
            let mut buckets = vec![Vec::<u32>::new(); last - first + 1];
            for s in shards {
                for &[a, b, c, d, e, f] in &s[k] {
                    buckets[u16::from_le_bytes([e, f]) as usize - first]
                        .push(u32::from_le_bytes([a, b, c, d]));
                }
            }
            // Expanded IDs can fall anywhere. Partition by the smaller original ID.
            let mut result = vec![Vec::new(); 64];
            let mut emit = |a: usize, b: usize| {
                let lower = a.min(b);
                let pair = ((lower as u64) << 32) | a.max(b) as u64;
                result[lower * 64 / rows.len()].push(pair);
            };
            for (rank, mut ids) in buckets.into_iter().enumerate() {
                suppress_repeats(&mut ids);
                ids.sort_unstable();
                ids.dedup();
                for key in ids {
                    let p = (((rank + first) as u64) << 32) | key as u64;
                    let i = (p >> 23) as usize;
                    let j = (p & MASK) as usize;

                    let total = sizes[i] + sizes[j];
                    if exact(&rows[i], &rows[j], total) {
                        for left in groups.members(i) {
                            for right in groups.members(j) {
                                emit(left, right);
                            }
                        }
                    }
                }
            }
            // Each node owns every internal pair with one of its successors.
            for left in k * rows.len() / 64..(k + 1) * rows.len() / 64 {
                for right in groups.members(left).skip(1) {
                    emit(left, right);
                }
            }
            result
        },
    );
    let sorted = par::jobs(
        64,
        threads,
        || (),
        |_, k| {
            let mut pairs = Vec::with_capacity(unique.iter().map(|part| part[k].len()).sum());
            for part in &unique {
                pairs.extend_from_slice(&part[k]);
            }
            pairs.sort_unstable();
            pairs
        },
    );
    let mut out = Vec::with_capacity(sorted.iter().map(Vec::len).sum());
    for part in sorted {
        out.extend(part.into_iter().map(|p| ((p >> 32) as u32, p as u32)));
    }

    out
}

// Each bucket fixes the upper bits of the pair. The remaining 32 bits
// include the larger ID, which cannot be zero for a distinct pair.
fn suppress_repeats(ids: &mut Vec<u32>) {
    let mut recent = [0u32; 4096];
    ids.retain(|&key| {
        let slot = key.wrapping_mul(0x9e3779b9) >> 20;
        std::mem::replace(&mut recent[slot as usize], key) != key
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    fn compare(rows: &[Row]) {
        let truth = brute(rows, 2);
        for workers in [1, 3] {
            assert_eq!(indexed(rows, workers), truth);
        }
    }
    #[test]
    fn subsets() {
        let rows: Vec<Row> = (0..2048u16)
            .map(|x| {
                let mut r = [0; 256];
                r[..2].copy_from_slice(&x.to_le_bytes());
                r
            })
            .collect();
        compare(&rows);
    }
    #[test]
    fn boundary() {
        let mut rows = vec![];
        for m in (1..=100).chain([128, 200, 511, 1024, 2047, 2048]) {
            let mut r = [0u8; 256];
            for j in 0..m {
                let k = j * 773 % 2048;
                r[k / 8] |= 1 << (k % 8);
            }
            rows.extend([r, r]);
            for remove in [m / 9, m / 5, m / 5 + 1] {
                let mut x = r;
                for j in 0..remove {
                    let k = j * 773 % 2048;
                    x[k / 8] &= !(1 << (k % 8));
                }
                rows.push(x);
                for j in m..(m + remove).min(2048) {
                    let k = j * 773 % 2048;
                    x[k / 8] |= 1 << (k % 8);
                }
                rows.push(x);
            }
        }
        compare(&rows);
    }
}

#[cfg(test)]
mod skew {
    use super::*;
    #[test]
    fn long_buckets_across_size_boundaries() {
        let mut rows = Vec::new();
        for i in 0..360 {
            let mut r = [0u8; 256];
            let n = 24 + i % 36;
            for bit in 0..n {
                r[bit / 8] |= 1 << (bit % 8);
            }
            // Include repeats and rows with the same prefix and distinct tails.
            if i % 3 == 0 {
                r[10 + i / 8] |= 1 << (i % 8);
            }
            rows.push(r);
        }
        let truth = brute(&rows, 2);
        assert_eq!(indexed(&rows, 3), truth);
        rows.reverse();
        assert_eq!(indexed(&rows, 3), brute(&rows, 2));
    }
}

#[cfg(test)]
#[test]
fn collisions_and_bucket_boundaries() {
    let slot = |x: u32| x.wrapping_mul(0x9e3779b9) >> 20;
    let y = (2..).find(|&x| slot(x) == slot(1)).unwrap();
    for _ in 0..2 {
        let mut ids = vec![1, 1, y, 1, u32::MAX, u32::MAX];
        suppress_repeats(&mut ids);
        assert_eq!(ids, [1, y, 1, u32::MAX]);
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids, [1, y, u32::MAX]);
    }
}
