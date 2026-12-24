//! How the cost of finding all similar pairs grows with the number of rows.
mod counters;
use counters::mark;
use fastscan::encode::mix64;
use fastscan::par;
use fastscan::simd::{Fold, shared};
use fastscan::vast::{self, Params};
use std::collections::HashSet;
use std::os::unix::fs::FileExt;
use std::sync::Mutex;

type Row = [u8; 256];
/// Rows per job.
const BLOCK: usize = 1 << 14;

fn random(a: u64, b: u64) -> u64 {
    mix64(mix64(a ^ 0x51_7cc1_b727_220a).wrapping_add(b))
}

/// Made-up collections of any size. The first rows are the real ones of `base`. Of the others, 1 in 100 is a
/// changed copy of any earlier row, 1 in 10 is joined from two real rows, and the rest from three. So bits
/// are as common as in real rows, and there are many pairs that are nearly similar enough.
struct Made<'a>(&'a [Row]);

impl Made<'_> {
    /// The row that `i` is a copy of.
    fn source(&self, i: u64) -> Option<u64> {
        (i >= self.0.len() as u64 && random(i, 0) % 100 == 0).then(|| random(i, 1) % i)
    }

    fn row(&self, i: u64) -> Row {
        if let Some(row) = self.0.get(i as usize) {
            return *row;
        }
        if let Some(source) = self.source(i) {
            let mut row = self.row(source);
            // Changes up to 14% of the ones, for similarities from 0.75.
            let part = random(i, 2) % 140;
            for bit in 0..2048u64 {
                if row[bit as usize / 8] >> (bit % 8) & 1 == 1 && random(i, 3 + bit) % 1000 < part {
                    row[bit as usize / 8] &= !(1 << (bit % 8));
                    let other = random(i, 3000 + bit) as usize % 2048;
                    row[other / 8] |= 1 << (other % 8);
                }
            }
            return row;
        }
        let real = |k| &self.0[random(i, k) as usize % self.0.len()];
        let (mut row, second, third) = (*real(4), real(5), real(6));
        let two = random(i, 7) % 10 == 0;
        let shift = random(i, 8) as usize % 32;
        let (from, to) = if two { (112 + shift, 256) } else { (69 + shift, 154 + shift) };
        row[from..to].copy_from_slice(&second[from..to]);
        row[to..].copy_from_slice(&third[to..]);
        row
    }
}

fn ones(row: &Row) -> u32 {
    shared(row, row)
}

fn similarity(a: &Row, b: &Row) -> f64 {
    let both = shared(a, b);
    both as f64 / (ones(a) + ones(b) - both).max(1) as f64
}

/// Pairs as three numbers of 8 bytes: two rows, and the similarity.
fn write_pairs(path: &str, pairs: &[(u64, u64, f32)]) {
    std::fs::write(path, pairs.iter().flat_map(|t| [t.0, t.1, (t.2 as f64).to_bits()]).flat_map(u64::to_le_bytes).collect::<Vec<u8>>()).unwrap();
}

fn read_pairs(path: &str) -> Vec<(u64, u64, f64)> {
    let word = |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap());
    std::fs::read(path).unwrap().chunks(24).map(|t| (word(&t[..8]), word(&t[8..16]), f64::from_bits(word(&t[16..])))).collect()
}

/// The part of `want` that was found, by similarity.
fn report(want: &[(u64, u64, f64)], found: &HashSet<(u64, u64)>) {
    let mut bands = [[0usize; 2]; 5];
    for t in want {
        let band = &mut bands[(((t.2 - 0.8) * 20.0 + 1e-9) as usize).min(4)];
        band[0] += found.contains(&(t.0, t.1)) as usize;
        band[1] += 1;
    }
    for (k, band) in bands.iter().enumerate().filter(|band| band.1[1] > 0) {
        println!("  from {:.2}: {} of {} = {:.4}", 0.8 + k as f64 * 0.05, band[0], band[1], band[0] as f64 / band[1] as f64);
    }
    let sum = bands.iter().fold([0, 0], |a, b| [a[0] + b[0], a[1] + b[1]]);
    println!("  all: {} of {} = {:.4}", sum[0], sum[1], sum[0] as f64 / sum[1].max(1) as f64);
}

fn load(path: &str, first: usize, rows: usize) -> Vec<u8> {
    let file = std::fs::File::open(path).unwrap();
    let mut data = vec![0u8; rows * 256];
    file.read_exact_at(&mut data, first as u64 * 256).unwrap();
    data
}

/// Rows with ones from random places of a file, `block` neighbours at a time.
fn draw(path: &str, block: usize, rows: usize, threads: usize) -> Vec<Row> {
    let file = std::fs::File::open(path).unwrap();
    let blocks = file.metadata().unwrap().len() / 256 / block as u64;
    let mut order: Vec<(u64, u64)> = (0..blocks).map(|k| (random(k, 79), k)).collect();
    order.sort_unstable();
    // Some rows may be empty, so read more than needed.
    order.truncate((rows / block + 1) * 3 / 2);
    let parts = par::jobs(order.len().div_ceil(1024), threads, || (), |_, part| {
        let own = &order[part * 1024..order.len().min((part + 1) * 1024)];
        let mut out = vec![[0; 256]; own.len() * block];
        for (rows, (_, k)) in out.chunks_mut(block).zip(own) {
            file.read_exact_at(rows.as_flattened_mut(), k * block as u64 * 256).unwrap();
        }
        out.retain(|row| ones(row) > 0);
        out
    });
    let mut out = parts.concat();
    out.truncate(rows);
    out
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n = |i: usize| a[i].parse::<usize>().unwrap();
    match a[1].as_str() {
        // now FILE LEAST THREADS ROWS...: today's `alike`
        "now" => for rows in a[5..].iter().map(|v| v.parse::<usize>().unwrap()) {
            let data = load(&a[2], 0, rows);
            let m = mark();
            let mut pairs = 0u64;
            fastscan::alike::alike_into(&data, a[3].parse().unwrap(), n(4), |_, _, _| pairs += 1);
            let c = m.cost();
            println!("now rows={rows} pairs={pairs} secs={:.2} gcyc={:.1} cyc/row={:.0}", c.secs, c.cycles / 1e9, c.cycles / rows as f64);
        }
        // vast FILE LEAST RECALL THREADS ROWS...: the same rows with keys that grow
        "vast" => for rows in a[6..].iter().map(|v| v.parse::<usize>().unwrap()) {
            let data = load(&a[2], 0, rows);
            let p = fastscan::vast::Params { least: a[3].parse().unwrap(), recall: a[4].parse().unwrap(), threads: n(5), memory: 0 };
            let m = mark();
            let s = fastscan::vast::vast(&data, &p, |_, _, _| {});
            let c = m.cost();
            println!("vast rows={rows} pairs={} secs={:.2} gcyc={:.1} cyc/row={:.0} {s:?}", s.pairs, c.secs, c.cycles / 1e9, c.cycles / rows as f64);
        }
        // make BASE OUT ROWS THREADS [HAVE]: a collection and OUT.truth, the planted pairs from 0.8. Goes on after
        // the first HAVE rows of OUT if given
        "make" => {
            let size = std::fs::metadata(&a[2]).unwrap().len() as usize / 256;
            let base = load(&a[2], 0, size.min(n(4)));
            let made = Made(base.as_chunks().0);
            let have = a.get(6).map_or(0, |v| v.parse::<usize>().unwrap());
            let out = std::fs::File::options().write(true).create(true).truncate(have == 0).open(&a[3]).unwrap();
            let start = have / BLOCK;
            let truth = par::jobs(n(4).div_ceil(BLOCK) - start, n(5), || vec![[0; 256]; BLOCK], |rows, block| {
                let first = (start + block) * BLOCK;
                let own = &mut rows[..BLOCK.min(n(4) - first)];
                let mut truth = Vec::new();
                for (k, row) in own.iter_mut().enumerate() {
                    let i = (first + k) as u64;
                    *row = made.row(i);
                    if let Some(source) = made.source(i) {
                        let similarity = similarity(row, &made.row(source));
                        if similarity >= 0.8 && i >= have as u64 { truth.push((source, i, similarity as f32)) }
                    }
                }
                out.write_all_at(own.as_flattened(), first as u64 * 256).unwrap();
                truth
            }).concat();
            let path = format!("{}.truth", a[3]);
            let mut all = if have > 0 { read_pairs(&path).iter().map(|t| (t.0, t.1, t.2 as f32)).collect() } else { Vec::new() };
            all.extend(&truth);
            write_pairs(&path, &all);
            println!("made {} rows, {} planted pairs", n(4), truth.len());
        }
        // fps IN.fps OUT: molecules as rows
        "fps" => {
            let text = std::fs::read(&a[2]).unwrap();
            let digit = |b: u8| (b as char).to_digit(16).unwrap() as u8;
            let rows: Vec<u8> = text.split(|&b| b == b'\n').filter(|line| line.len() > 512 && line[0] != b'#')
                .flat_map(|line| line[..512].chunks(2).map(|h| digit(h[0]) << 4 | digit(h[1])).collect::<Vec<u8>>()).collect();
            std::fs::write(&a[3], rows).unwrap();
        }
        // dense OUT ROWS: half of the bits set, and 1 row in 100 a copy with up to 14% of all bits changed
        "dense" => {
            let mut rows: Vec<Row> = (0..n(3) as u64).map(|i| {
                let mut words = [0u8; 256];
                words.chunks_mut(8).enumerate().for_each(|(k, w)| w.copy_from_slice(&random(i, k as u64).to_le_bytes()));
                words
            }).collect();
            for i in (100..rows.len()).step_by(100) {
                rows[i] = rows[random(i as u64, 99) as usize % i];
                let part = random(i as u64, 98) % 140;
                for bit in 0..2048 {
                    if random(i as u64, 100 + bit as u64) % 1000 < part { rows[i][bit / 8] ^= 1 << (bit % 8) }
                }
            }
            std::fs::write(&a[2], rows.as_flattened()).unwrap();
        }
        // far BASE OUT FIRST ROWS: a file with holes, real rows at its start and the same rows from FIRST on
        "far" => {
            let data = load(&a[2], 0, n(5));
            let out = std::fs::File::create(&a[3]).unwrap();
            out.write_all_at(&data, 0).unwrap();
            out.write_all_at(&data, n(4) as u64 * 256).unwrap();
        }
        // file FILE SCRATCH LEAST RECALL THREADS MEMORY_GB OUT: search on disk
        "file" => {
            let p = Params { least: a[4].parse().unwrap(), recall: a[5].parse().unwrap(), threads: n(6), memory: (n(7) as u64) << 30 };
            let m = mark();
            let mut pairs = Vec::new();
            let s = vast::vast_file(a[2].as_ref(), a[3].as_ref(), &p, |i, j, s| pairs.push((i, j, s))).unwrap();
            let c = m.cost();
            println!("file secs={:.1} gcyc={:.1} cyc/row={:.0} {s:?}", c.secs, c.cycles / 1e9, c.cycles / s.rows as f64);
            write_pairs(&a[8], &pairs);
        }
        // recall TRUTH FOUND
        "recall" => {
            let found = read_pairs(&a[3]).iter().map(|t| (t.0, t.1)).collect();
            report(&read_pairs(&a[2]), &found);
        }
        // exact FILE QUERIES LEAST THREADS FOUND: some random rows with all others
        "exact" => {
            let file = std::fs::File::open(&a[2]).unwrap();
            let count = file.metadata().unwrap().len() / 256;
            let least: f64 = a[4].parse().unwrap();
            let mut queries: Vec<(u32, u64, Fold, Row)> = (0..n(3) as u64).map(|k| {
                let number = random(k, 77) % count;
                let mut row = [0; 256];
                file.read_exact_at(&mut row, number * 256).unwrap();
                (ones(&row), number, Fold::new(&row), row)
            }).collect();
            queries.sort_unstable_by_key(|q| (q.0, q.1));
            queries.dedup_by_key(|q| q.1);
            let want = Mutex::new(Vec::new());
            let m = mark();
            par::jobs(count.div_ceil(BLOCK as u64) as usize, n(5), || vec![[0; 256]; BLOCK], |rows, block| {
                let first = block as u64 * BLOCK as u64;
                let own = &mut rows[..(count - first).min(BLOCK as u64) as usize];
                file.read_exact_at(own.as_flattened_mut(), first * 256).unwrap();
                for (k, row) in own.iter().enumerate() {
                    let (number, size, fold) = (first + k as u64, ones(row), Fold::new(row));
                    let from = queries.partition_point(|q| (q.0 as f64) < size as f64 * least - 1e-9);
                    for q in queries[from..].iter().take_while(|q| q.0 as f64 * least <= size as f64 + 1e-9) {
                        if fold.differ(&q.2) as f64 <= (size + q.0) as f64 * (1.0 - least) / (1.0 + least) + 1e-6 && q.1 != number {
                            let s = similarity(row, &q.3);
                            if s >= least - 1e-12 { want.lock().unwrap().push((number.min(q.1), number.max(q.1), s)) }
                        }
                    }
                }
            });
            let mut want = want.into_inner().unwrap();
            want.sort_unstable_by_key(|t| (t.0, t.1));
            want.dedup_by_key(|t| (t.0, t.1));
            println!("exact: {} rows with {count}, {:.1} s, {} pairs", queries.len(), m.cost().secs, want.len());
            report(&want, &read_pairs(&a[6]).iter().map(|t| (t.0, t.1)).collect());
        }
        // both FILE ROWS LEAST RECALL THREADS: which pairs each method finds
        "both" => {
            let data = load(&a[2], 0, n(3));
            let least = a[4].parse().unwrap();
            let m = mark();
            let old: Vec<(u64, u64, f64)> = fastscan::alike::alike(&data, least, n(6)).iter().map(|t| (t.0 as u64, t.1 as u64, t.2 as f64)).collect();
            let c = m.cost();
            println!("alike: {} pairs, {:.1} s, {:.1} gcyc", old.len(), c.secs, c.cycles / 1e9);
            let m = mark();
            let mut new = Vec::new();
            let s = vast::vast(&data, &Params { least, recall: a[5].parse().unwrap(), threads: n(6), memory: 0 }, |i, j, s| new.push((i, j, s as f64)));
            let c = m.cost();
            println!("vast: {} pairs, {:.1} s, {:.1} gcyc, {s:?}", new.len(), c.secs, c.cycles / 1e9);
            let set = |v: &[(u64, u64, f64)]| v.iter().map(|t| (t.0, t.1)).collect::<HashSet<_>>();
            println!("vast finds of the pairs of alike:");
            report(&old, &set(&new));
            println!("alike finds of the pairs of vast:");
            report(&new, &set(&old));
        }
        // tiles FILE TILE LEAST THREADS: `alike_file`, with its comparisons. All pairs are those of rows with ones
        "tiles" => {
            let m = mark();
            let (pairs, c) = fastscan::alike::alike_file_counted(a[2].as_ref(), n(3), a[4].parse().unwrap(), n(5), |_, _, _| {}).unwrap();
            let cost = m.cost();
            println!("tiles pairs={pairs} secs={:.1} gcyc={:.1} {c:?}", cost.secs, cost.cycles / 1e9);
        }
        // curve FILE ENGINE BLOCK LEAST THREADS QUERIES ROWS...: which part of all pairs is compared as the rows get
        // more. ENGINE is alike, vast or pairs, for which LEAST is a number of bits. The rows are BLOCK neighbours at a
        // time from random places, without rows that have no ones, and a smaller set is the start of a larger one. Some
        // random rows are compared with all others for the recall
        "curve" => {
            let (block, threads, queries) = (n(4), n(6), n(7));
            let least: f64 = a[5].parse().unwrap();
            let sizes: Vec<usize> = a[8..].iter().map(|v| v.parse().unwrap()).collect();
            let data = draw(&a[2], block, *sizes.iter().max().unwrap(), threads);
            const NEAR: u32 = 5;
            println!("engine\tleast\trows\tpossible\tcompared\tchecked\tpairs\tgcyc\tginstr\tsecs\twanted\tfound");
            for rows in sizes {
                assert!(data.len() >= rows, "only {} rows", data.len());
                let data = &data[..rows];
                let bytes = data.as_flattened();
                let ask: HashSet<u64> = (0..queries as u64).map(|k| random(k, 78) % rows as u64).collect();
                let (mut pairs, mut found) = (0u64, HashSet::new());
                let mut see = |i: u64, j: u64| {
                    pairs += 1;
                    if ask.contains(&i) || ask.contains(&j) { found.insert((i, j)); }
                };
                let m = mark();
                let (compared, checked) = match a[3].as_str() {
                    "alike" => {
                        let c = fastscan::alike::alike_into(bytes, least, threads, |i, j, _| see(i as u64, j as u64));
                        (c.compared, c.checked)
                    }
                    "vast" => {
                        let s = vast::vast(bytes, &Params { least, recall: 0.98, threads, memory: 0 }, |i, j, _| see(i, j));
                        (s.met, s.checked)
                    }
                    "pairs" => {
                        let (all, c) = fastscan::join::join_counted(bytes, least as u32, NEAR, threads);
                        all.iter().for_each(|t| see(t.0 as u64, t.1 as u64));
                        (c.compared, c.checked)
                    }
                    _ => panic!("engine"),
                };
                let c = m.cost();
                let time = a[3] == "pairs";
                let ask: Vec<u64> = ask.into_iter().collect();
                let want: HashSet<(u64, u64)> = par::jobs(ask.len(), threads, || (), |_, k| {
                    let q = ask[k];
                    let own = &data[q as usize];
                    (0..rows as u64).filter(|&i| {
                        let row = &data[i as usize];
                        if time { i.abs_diff(q) >= NEAR as u64 && shared(own, row) as f64 >= least } else { i != q && similarity(own, row) >= least - 1e-12 }
                    }).map(|i| (i.min(q), i.max(q))).collect::<Vec<_>>()
                }).into_iter().flatten().collect();
                assert!(found.is_subset(&want), "a wrong pair");
                let possible = fastscan::cli::all_pairs(rows as u64, if time { NEAR as u64 } else { 1 });
                println!("{}\t{least}\t{rows}\t{possible}\t{compared}\t{checked}\t{pairs}\t{:.3}\t{:.3}\t{:.3}\t{}\t{}", a[3], c.cycles / 1e9, c.instructions / 1e9, c.secs, want.len(), found.len());
            }
        }
        // ones FILE ROWS: how many bits rows have
        "ones" => {
            let data = load(&a[2], 0, n(3));
            let mut ones: Vec<u32> = data.chunks(256).map(|r| r.iter().map(|b| b.count_ones()).sum()).collect();
            ones.sort_unstable();
            println!("ones: {:?}", [0, 1, 5, 25, 50, 75, 95, 99, 100].map(|q| ones[(ones.len() - 1) * q / 100]));
        }
        _ => panic!("mode"),
    }
}
