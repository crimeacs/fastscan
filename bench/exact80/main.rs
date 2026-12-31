//! Exact Jaccard 4/5 self-join experiment. See README.md for the proof and limitations.
use fastscan::{par, simd::shared};
use std::time::Instant;
type Row = [u8; 256];
type Pair = (u32, u32);
const T: usize = if cfg!(serial) { 1 } else { 6 };
const B: usize = 512;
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
fn tokens(row: &Row) -> Vec<u16> {
    let mut v = Vec::with_capacity(64);
    for (i, chunk) in row.as_chunks::<8>().0.iter().enumerate() {
        let mut word = u64::from_le_bytes(*chunk);
        while word != 0 {
            v.push((64 * i + word.trailing_zeros() as usize) as u16);
            word &= word - 1;
        }
    }
    v
}
fn shape(m: usize) -> (usize, usize) {
    let blocks = 2 * m / 9 + 1;
    ((m / blocks).min(4), blocks)
}
fn exact(a: &Row, b: &Row, total: usize) -> bool {
    total > 0 && 9 * shared(a, b) as usize >= 4 * total
}
#[allow(dead_code)]
fn brute(rows: &[Row]) -> Vec<Pair> {
    let sizes: Vec<_> = rows.iter().map(|r| shared(r, r) as usize).collect();
    let mut out: Vec<_> = par::jobs(
        rows.len(),
        T,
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
fn hash(v: &[u16]) -> u64 {
    let mut key = v.len() as u64;
    for &t in v {
        key = (key << 11) | t as u64
    }
    key.wrapping_mul(0x9e3779b97f4a7c15)
}
// Minimum estimated posting cost of k non-overlapping q-grams.
// State (g,s): g groups selected, s positions skipped. One byte per backpointer.
fn select(v: &[u16], q: usize, k: usize, sketch: &[u16], take: &mut [bool]) {
    let slack = v.len() - k * q;
    let mut d = [0u32; 64];
    let mut b = [false; 2048];
    let mut c = [0u32; 256];
    let mut extra = Vec::new();
    let mut more = Vec::new();
    let mut other = Vec::new();
    let dp = if slack < 64 {
        &mut d[..=slack]
    } else {
        extra.resize(slack + 1, 0);
        &mut extra[..]
    };
    let back = if k * (slack + 1) <= 2048 {
        &mut b[..]
    } else {
        more.resize(k * (slack + 1), false);
        &mut more[..]
    };
    let costs = if v.len() <= 256 {
        &mut c[..]
    } else {
        other.resize(v.len(), 0);
        &mut other[..]
    };
    for (i, g) in v.windows(q).enumerate() {
        costs[i] = sketch[(hash(g) >> 44) as usize] as u32;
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
// Stable counting sort. Balance workers by token count rather than row count.
fn ordered_rows(sizes: &[usize]) -> (Vec<u32>, [usize; T + 1]) {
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

    let mut split = [0; T + 1];
    let work = sizes.iter().sum::<usize>();
    let mut done = 0;
    let mut at = 0;
    for worker in 1..T {
        while done < worker * work / T {
            done += sizes[ids[at] as usize];
            at += 1;
        }
        split[worker] = at;
    }
    split[T] = ids.len();
    (ids, split)
}

fn join(rows: &[Row], mode: usize) -> (Vec<Pair>, usize, usize, usize) {
    assert!(rows.len() <= MASK as usize);
    let start = Instant::now();
    let profile = std::env::var_os("PROFILE_JOIN").is_some();
    let mut sizes = vec![0usize; rows.len()];
    par::rows(&mut sizes, 1, T, |base, v| {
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
    par::rows(&mut meta, 1, T, |start, chunk| {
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
    if profile {
        eprintln!("elapsed through metadata {:?}", start.elapsed());
    }
    let sketch = if mode == 1 {
        let workers = if rows.len() < 200000 { 1 } else { T };
        let mut tables = par::jobs(
            workers,
            workers,
            || (),
            |_, worker| {
                let mut local = vec![0u16; 1 << 20];
                for r in rows.iter().skip(worker * 16).step_by(16 * workers) {
                    let v = tokens(r);
                    for q in 1..=4 {
                        if needed[v.len()][q] {
                            for g in v.windows(q) {
                                let x = &mut local[(hash(g) >> 44) as usize];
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
    } else {
        vec![]
    };
    if profile {
        eprintln!("elapsed through sketch {:?}", start.elapsed());
    }
    let (ids, split) = ordered_rows(&sizes);
    let parts = par::jobs(
        T,
        T,
        || (),
        |_, p| {
            let mut lists: Vec<Vec<Entry>> = (0..B)
                .map(|_| Vec::with_capacity(rows.len() * 54 / T / B))
                .collect();
            for &id in &ids[split[p]..split[p + 1]] {
                let i = id as usize;
                let m = sizes[i];
                if m == 0 {
                    continue;
                }
                let v = tokens(&rows[i]);
                let (width, k) = shape(m);
                let mut take = [false; 2048];
                if mode == 1 {
                    select(&v, width, k, &sketch, &mut take);
                } else {
                    for j in 0..k {
                        take[j * width] = true;
                    }
                }
                for q in 1..=4 {
                    if !needed[m][q] {
                        continue;
                    }
                    for (j, g) in v.windows(q).enumerate() {
                        let hash = hash(g);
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
    if profile {
        eprintln!("elapsed through entries {:?}", start.elapsed());
    }
    // Consume each shard exactly once. Release entries before allocating final pair lists.
    let shards_in: Vec<_> = (0..B)
        .map(|_| std::sync::Mutex::new(Vec::with_capacity(T)))
        .collect();
    for part in parts {
        for (dst, v) in shards_in.iter().zip(part) {
            dst.lock().unwrap().push(v);
        }
    }
    let shards = par::jobs(
        B,
        T,
        || (),
        |_, b| {
            let parts = std::mem::take(&mut *shards_in[b].lock().unwrap());
            let len = parts.iter().map(Vec::len).sum::<usize>();
            assert!(
                len <= u32::MAX as usize,
                "too many entries in a radix shard"
            );
            // radix partition by 16 bits below shard
            let mut ends = vec![0u32; 65536];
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
                order[*i as usize] = x as u32;
                *i += 1;
            }
            let (mut visits, mut checks) = (0usize, 0usize);
            let mut found: Vec<Vec<[u8; 6]>> = (0..64).map(|_| Vec::new()).collect();
            let mut tmp = Vec::new();
            let mut prev = 0;
            for (end, tag) in ends.into_iter().zip(tags) {
                let group = &order[prev..end as usize];
                prev = end as usize;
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
                    visits += targets.len();
                    let mut check = |&(d, g): &(u64, u128)| {
                        let n = (d >> 32) as usize;
                        let j = (d & MASK) as usize;
                        if ((f ^ g).count_ones() as usize * 9 <= m + n)
                            & (i != j)
                            & ((d ^ a) & 0xff000000 == 0)
                        {
                            checks += 1;
                            let x = i.min(j);
                            let y = i.max(j);
                            let bytes = (((x as u64) << 23) | y as u64).to_le_bytes();
                            found[x * 64 / rows.len()].push(bytes[..6].try_into().unwrap());
                        }
                    };
                    if tmp.len() <= 64 {
                        targets.iter().for_each(check);
                        continue;
                    }

                    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
                    targets.iter().for_each(check);
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    {
                        use std::arch::aarch64::*;
                        let mut it = targets.chunks_exact(8);
                        for group in &mut it {
                            // One byte per folded distance. Each sum is at most 128.
                            // SAFETY: NEON is enabled at compile time. Each
                            // transmute reinterprets exactly 16 initialized bytes.
                            unsafe {
                                let count = |i: usize| {
                                    vcntq_u8(std::mem::transmute::<u128, uint8x16_t>(
                                        group[i].1 ^ f,
                                    ))
                                };
                                let four = |i| {
                                    vpaddq_u8(
                                        vpaddq_u8(count(i), count(i + 1)),
                                        vpaddq_u8(count(i + 2), count(i + 3)),
                                    )
                                };
                                let two = vpaddq_u8(four(0), four(4));
                                let dist = vpadd_u8(vget_low_u8(two), vget_high_u8(two));
                                let pass = vcle_u8(dist, vdup_n_u8((2 * m / 9).min(128) as u8));
                                let mut lanes = vget_lane_u64::<0>(vreinterpret_u64_u8(pass))
                                    & 0x0101010101010101;
                                while lanes != 0 {
                                    check(&group[(lanes.trailing_zeros() / 8) as usize]);
                                    lanes &= lanes - 1;
                                }
                            }
                        }
                        it.remainder().iter().for_each(check);
                    }
                }
            }
            (found, visits, checks, len)
        },
    );
    if profile {
        eprintln!("elapsed through match {:?}", start.elapsed());
    }
    let (mut v, mut c, mut e) = (0, 0, 0);
    for (_, x, y, z) in &shards {
        v += x;
        c += y;
        e += z
    }
    // Shard by the smaller original ID so concatenation preserves sorted order.
    let unique = par::jobs(
        64,
        T,
        || (),
        |_, k| {
            let first = (k * rows.len() / 64) >> 9;
            let last = (((k + 1) * rows.len()).div_ceil(64)) >> 9;
            let mut buckets = vec![Vec::<u32>::new(); last - first + 1];
            for s in &shards {
                for &[a, b, c, d, e, f] in &s.0[k] {
                    buckets[u16::from_le_bytes([e, f]) as usize - first]
                        .push(u32::from_le_bytes([a, b, c, d]));
                }
            }
            let mut result = Vec::new();
            for (rank, mut ids) in buckets.into_iter().enumerate() {
                ids.sort_unstable();
                let mut at = 0;
                while at < ids.len() {
                    let key = ids[at];
                    let p = (((rank + first) as u64) << 32) | key as u64;
                    let i = (p >> 23) as usize;
                    let j = (p & MASK) as usize;
                    let start = at;
                    at += 1;
                    while at < ids.len() && ids[at] == key {
                        at += 1;
                    }
                    let m = sizes[i].max(sizes[j]);
                    let total = sizes[i] + sizes[j];
                    // k disjoint probes, at most total-2*ceil(4*total/9) destroyed.
                    let damage = total - 2 * (4 * total).div_ceil(9);
                    if at - start + damage >= 2 * m / 9 + 1 && exact(&rows[i], &rows[j], total) {
                        result.push(p);
                    }
                }
            }
            result
        },
    );
    let mut out = Vec::with_capacity(unique.iter().map(Vec::len).sum());
    for ids in unique {
        out.extend(
            ids.into_iter()
                .map(|p| ((p >> 23) as u32, (p & MASK) as u32)),
        );
    }
    (out, v, c, e)
}
fn main() {
    let mut args = std::env::args_os().skip(1);
    let input = args.next().expect("usage: exact80 INPUT.rows [OUTPUT.bin]");
    let output = args.next();
    assert!(args.next().is_none(), "unexpected extra argument");
    let bytes = std::fs::read(input).expect("cannot read fingerprints");
    let (rows, tail) = bytes.as_chunks::<256>();
    assert!(rows.len() <= MASK as usize, "maximum 8,388,607 input rows");
    assert!(tail.is_empty(), "partial fingerprint");
    let now = counters::mark();
    let oracle = std::env::var_os("EXHAUSTIVE").is_some();
    let (out, v, c, e) = if oracle {
        (brute(rows), 0, 0, 0)
    } else {
        dispatch(rows, 1)
    };
    let cost = now.cost();
    eprintln!(
        "cpu {:.0} {:.0} {:.0}",
        cost.cycles, cost.instructions, cost.pcycles
    );
    println!(
        "{},{},{},{}",
        if oracle {
            "exhaustive"
        } else if T == 1 {
            "parallel1"
        } else {
            "parallel6"
        },
        rows.len(),
        cost.secs,
        out.len()
    );
    if std::env::var_os("PROFILE_JOIN").is_some() {
        eprintln!("visits {v} checks {c} entries {e}");
    }
    if let Some(path) = output {
        use std::io::{BufWriter, Write};
        let mut w = BufWriter::new(std::fs::File::create_new(path).expect("use a new output file"));
        for (i, j) in out {
            w.write_all(&i.to_le_bytes()).unwrap();
            w.write_all(&j.to_le_bytes()).unwrap();
        }
        w.flush().unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn compare(rows: &[Row]) {
        let truth = brute(rows);
        for mode in [0, 1] {
            assert_eq!(dispatch(rows, mode).0, truth);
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
        let truth = brute(&rows);
        assert_eq!(dispatch(&rows, 1).0, truth);
        rows.reverse();
        assert_eq!(dispatch(&rows, 1).0, brute(&rows));
    }
}

#[path = "../../eval/src/counters.rs"]
mod counters;
// Exact ID-only variant of src/alike.rs::compare_all, with integer bounds.
fn folded<const HALF: bool>(rows: &[Row]) -> (Vec<Pair>, usize, usize, usize) {
    use fastscan::simd::{Fold, differ};
    let mut sorted: Vec<_> = rows
        .iter()
        .enumerate()
        .filter_map(|(i, r)| {
            let n = shared(r, r);
            (n > 0).then_some((n, i))
        })
        .collect();
    sorted.sort_unstable();
    let mut full = Vec::new();
    let mut small = Vec::new();
    for &(_, i) in &sorted {
        let f = Fold::new(&rows[i]);
        if HALF {
            let [a, b] = f.halves();
            small.push(std::array::from_fn::<_, 4, _>(|k| {
                a[k] ^ b[k].rotate_left(13)
            }));
        } else {
            full.push(f);
        }
    }
    let pieces = par::jobs(
        sorted.len(),
        T,
        || (),
        |_, a| {
            let (m, i) = sorted[a];
            let end = a + 1 + sorted[a + 1..].partition_point(|&(n, _)| 4 * n <= 5 * m);
            let mut found = Vec::new();
            let mut checks = 0;
            for b in a + 1..end {
                let dist = if HALF {
                    differ(&small[a], &small[b])
                } else {
                    full[a].differ(&full[b])
                };
                let (n, j) = sorted[b];
                if dist * 9 <= m + n {
                    checks += 1;
                    if exact(&rows[i], &rows[j], (m + n) as usize) {
                        found.push((i.min(j) as u32, i.max(j) as u32));
                    }
                }
            }
            (found, end - a - 1, checks)
        },
    );
    let (mut out, mut visits, mut checks) = (Vec::new(), 0, 0);
    for (p, v, c) in pieces {
        out.extend(p);
        visits += v;
        checks += c;
    }
    out.sort_unstable();
    (out, visits, checks, 0)
}
// Use a systematic sample of populations to estimate the work of a scan.
// All branches return the same exact ordered pairs.
fn scan_cost_wins(rows: &[Row]) -> bool {
    let n = rows.len();
    if n < 2 {
        return true;
    }
    let sample = n.min(256);
    let mut counts = [0u32; 256];
    let mut total = 0usize;
    for i in 0..sample {
        let r = &rows[(i * n + n / 2) / sample];
        let m = shared(r, r);
        counts[i] = m;
        total += m as usize;
    }
    let mut possible = 0usize;
    counts[..sample].sort_unstable();
    for (i, &m) in counts[..sample].iter().enumerate() {
        if m > 0 {
            possible += counts[i + 1..sample].partition_point(|&x| 4 * x <= 5 * m);
        }
    }
    let pairs = possible as f64 * (n as f64 * (n - 1) as f64) / (sample * (sample - 1)) as f64;
    let bits = total as f64 * n as f64 / sample as f64;
    4.5 * pairs < 100_000_000.0 + 135.0 * bits
}
fn dispatch(rows: &[Row], mode: usize) -> (Vec<Pair>, usize, usize, usize) {
    if !cfg!(force_index) && scan_cost_wins(rows) {
        folded::<true>(rows)
    } else {
        join(rows, mode)
    }
}
