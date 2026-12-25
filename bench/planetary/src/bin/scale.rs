//! Growth of `vast` on real proteins, 1 to 16 million rows, with bounded memory. See scaling/PLAN.md.
#[path = "../counters.rs"]
mod counters;
#[path = "../edit.rs"]
mod edit;
use counters::mark;
use edit::{Pattern, banded, most};
use fastscan::encode::{mix64, oph_shingles};
use fastscan::{par, vast};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufWriter, Write};
use std::os::fd::AsRawFd;

unsafe extern "C" { fn mmap(a: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, at: i64) -> *mut u8; }
/// A whole file as memory that the system can drop.
fn map(path: &str) -> &'static [u8] {
    let f = File::open(path).unwrap();
    let n = f.metadata().unwrap().len() as usize;
    if n == 0 { return &[] }
    // SAFETY: a private read-only map, never unmapped; nothing changes the file meanwhile.
    unsafe {
        let p = mmap(std::ptr::null_mut(), n, 1, 2, f.as_raw_fd(), 0);
        assert!(p as isize != -1);
        std::slice::from_raw_parts(p, n)
    }
}
fn pairs_of(b: &'static [u8]) -> &'static [[u32; 2]] {
    assert!(b.len() % 8 == 0);
    // SAFETY: maps are page-aligned and any bytes are valid numbers.
    unsafe { std::slice::from_raw_parts(b.as_ptr().cast(), b.len() / 8) }
}

/// Sequences one after the other, and where each ends.
#[derive(Clone, Copy)]
struct Proteins { all: &'static [u8], ends: &'static [u8], n: usize }
impl Proteins {
    fn open(dir: &str, n: usize) -> Self {
        let p = Proteins { all: map(&format!("{dir}/all.seq")), ends: map(&format!("{dir}/all.end")), n };
        assert!(n <= p.ends.len() / 8);
        p
    }
    fn end(&self, i: usize) -> usize { u64::from_le_bytes(self.ends[i * 8..i * 8 + 8].try_into().unwrap()) as usize }
    fn get(&self, i: usize) -> &'static [u8] { &self.all[if i == 0 { 0 } else { self.end(i - 1) }..self.end(i)] }
}

fn alike(p: &Proteins, i: u32, j: u32, state: &mut Vec<(u64, u64)>) -> bool {
    let (a, b) = (p.get(i as usize), p.get(j as usize));
    a == b || Pattern::new(a).distance(b, most(a.len(), b.len(), 0.9), state).is_some()
}

/// A row sets one of 16 bits in each of 128 groups, so 4 bits per group hold all of it.
#[repr(align(64))]
#[derive(Clone, Copy)]
struct Packed([u8; 64]);
fn pack(sequence: &[u8], words: &mut Vec<u64>) -> Packed {
    words.clear();
    words.extend(sequence.windows(3).map(|w| w.iter().fold(0u64, |h, &c| h << 5 | (c & 31) as u64)));
    let row = oph_shingles(words);
    Packed(std::array::from_fn(|b| {
        let of = |g: usize| u16::from_le_bytes([row[2 * g], row[2 * g + 1]]).trailing_zeros() as u8 & 15;
        of(2 * b) | of(2 * b + 1) << 4
    }))
}
/// Groups that agree, of 128.
#[inline(always)]
fn agree(a: &Packed, b: &Packed) -> u32 {
    let mut n = 0u8;
    for k in 0..64 {
        let x = a.0[k] ^ b.0[k];
        n += (x & 15 == 0) as u8 + (x >> 4 == 0) as u8;
    }
    n as u32
}
const TABLES: usize = 64;
const GROUPS: usize = 5;
#[inline(always)]
fn key(row: &Packed, groups: &[usize; GROUPS]) -> usize {
    groups.iter().fold(0, |key, &g| key << 4 | (row.0[g / 2] >> (g % 2 * 4) & 15) as usize)
}
/// Pairs with at least `least` groups in common, each once, and how many met.
fn packed_join(rows: &[Packed], usable: &(dyn Fn(usize) -> bool + Sync), least: u32, threads: usize) -> (Vec<[u32; 2]>, u64) {
    let mut x = 1u64;
    let groups: Vec<[usize; GROUPS]> = (0..TABLES).map(|_| {
        let mut own: Vec<usize> = Vec::new();
        while own.len() < GROUPS { x += 1; let g = mix64(x) as usize % 128; if !own.contains(&g) { own.push(g) } }
        own.try_into().unwrap()
    }).collect();
    let found = par::jobs(TABLES, threads, || (Vec::new(), Vec::new(), Vec::new()), |(keys, ids, near): &mut (Vec<u32>, Vec<u32>, Vec<Packed>), t| {
        let mut at = vec![0u32; (1 << (4 * GROUPS)) + 1];
        keys.clear();
        keys.extend(rows.iter().enumerate().map(|(i, r)| if usable(i) { key(r, &groups[t]) as u32 } else { u32::MAX }));
        for &k in keys.iter().filter(|&&k| k != u32::MAX) { at[k as usize + 1] += 1 }
        for k in 1..at.len() { at[k] += at[k - 1] }
        ids.clear();
        ids.resize(at[at.len() - 1] as usize, 0);
        for (i, &k) in keys.iter().enumerate() { if k != u32::MAX { ids[at[k as usize] as usize] = i as u32; at[k as usize] += 1 } }
        // Now at[k] is the end of bucket k.
        let (mut out, mut met, mut from) = (Vec::new(), 0u64, 0usize);
        for k in 0..at.len() - 1 {
            let own = &ids[from..at[k] as usize];
            from = at[k] as usize;
            for &i in &ids[(from + 32).min(ids.len())..(from + 64).min(ids.len())] { fastscan::simd::prefetch(&rows[i as usize]) }
            if own.len() < 2 { continue }
            near.clear();
            near.extend(own.iter().map(|&i| rows[i as usize]));
            met += (own.len() * (own.len() - 1) / 2) as u64;
            for a in 0..own.len() {
                let row = near[a];
                for b in a + 1..own.len() {
                    if agree(&row, &near[b]) >= least && !groups[..t].iter().any(|g| key(&row, g) == key(&near[b], g)) { out.push([own[a], own[b]]) }
                }
            }
        }
        (out, met)
    });
    let met = found.iter().map(|f| f.1).sum();
    (found.into_iter().flat_map(|f| f.0).collect(), met)
}

/// Greedy clusters of these pairs, the protein with the most neighbours first; written as (head, member).
fn greedy(n: usize, good: &[[u32; 2]], path: &str) {
    let mut start = vec![0u64; n + 1];
    for t in good { start[t[0] as usize + 1] += 1; start[t[1] as usize + 1] += 1 }
    let mut order: Vec<u32> = (0..n as u32).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(start[i as usize + 1]), i));
    for i in 0..n { start[i + 1] += start[i] }
    let (mut at, mut near) = (start.clone(), vec![0u32; 2 * good.len()]);
    for t in good { for (x, y) in [(t[0], t[1]), (t[1], t[0])] { near[at[x as usize] as usize] = y; at[x as usize] += 1 } }
    let mut head = vec![u32::MAX; n];
    for &i in &order {
        if head[i as usize] != u32::MAX { continue }
        head[i as usize] = i;
        for &j in &near[start[i as usize] as usize..start[i as usize + 1] as usize] { if head[j as usize] == u32::MAX { head[j as usize] = i } }
    }
    let mut out = BufWriter::new(File::create(path).unwrap());
    for (i, h) in head.iter().enumerate() { writeln!(out, "{h}\t{i}").unwrap() }
}
fn check_banded(p: &Proteins, list: &[[u32; 2]], threads: usize) -> Vec<[u32; 2]> {
    par::jobs(list.len().div_ceil(8192), threads, Default::default, |room, job| {
        list[job * 8192..list.len().min((job + 1) * 8192)].iter().filter(|t| {
            let (a, b) = (p.get(t[0] as usize), p.get(t[1] as usize));
            a == b || banded(a, b, most(a.len(), b.len(), 0.9), room).is_some()
        }).copied().collect::<Vec<_>>()
    }).concat()
}
fn check(p: &Proteins, list: &[[u32; 2]], threads: usize) -> Vec<[u32; 2]> {
    par::jobs(list.len().div_ceil(8192), threads, Vec::new, |state, job| {
        list[job * 8192..list.len().min((job + 1) * 8192)].iter().filter(|t| alike(p, t[0], t[1], state)).copied().collect::<Vec<_>>()
    }).concat()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = &a[2];
    let n: usize = a.get(3).map_or(0, |v| v.parse().unwrap());
    let threads = 8;
    match a[1].as_str() {
        // extract DIR < TrEMBL.fasta : three groups by hash, about 1, 3 and 12 million, then one after the other
        "extract" => {
            let of = |millions: f64| (millions * 1e6 / 153_646_132.0 * u64::MAX as f64) as u64;
            let cut = [of(1.0), of(4.0), of(16.0)];
            let mut out: Vec<_> = (0..3).map(|g| BufWriter::with_capacity(1 << 20, File::create(format!("{dir}/part{g}")).unwrap())).collect();
            let (mut group, mut records, mut line) = (None::<usize>, 0u64, Vec::new());
            let mut input = std::io::BufReader::with_capacity(1 << 22, std::io::stdin().lock());
            while { line.clear(); input.read_until(b'\n', &mut line).unwrap() > 0 } {
                if line[0] == b'>' {
                    if let Some(g) = group { out[g].write_all(b"\n").unwrap() }
                    records += 1;
                    let id = line[1..].split(|&c| c == b'|').nth(1).unwrap();
                    let h = id.iter().fold(7u64, |h, &c| mix64(h ^ c as u64));
                    group = cut.iter().position(|&c| h < c);
                } else if let Some(g) = group { out[g].write_all(line.trim_ascii_end()).unwrap() }
            }
            if let Some(g) = group { out[g].write_all(b"\n").unwrap() }
            drop(out);
            let make = |name: &str| BufWriter::with_capacity(1 << 20, File::create(format!("{dir}/{name}")).unwrap());
            let (mut seq, mut end, mut fasta) = (make("all.seq"), make("all.end"), make("all.fa"));
            let (mut count, mut at) = (0u64, 0u64);
            for g in 0..3 {
                let part = format!("{dir}/part{g}");
                for l in map(&part).split_inclusive(|&c| c == b'\n') {
                    let s = &l[..l.len() - 1];
                    seq.write_all(s).unwrap();
                    at += s.len() as u64;
                    end.write_all(&at.to_le_bytes()).unwrap();
                    writeln!(fasta, ">{count}").unwrap();
                    fasta.write_all(l).unwrap();
                    count += 1;
                }
                std::fs::remove_file(part).unwrap();
                fasta.flush().unwrap();
                println!("size {count} letters {at} fasta {}", fasta.get_ref().metadata().unwrap().len());
            }
            println!("records {records}");
        }
        // fresh DIR < TrEMBL.fasta : the next range of the hash, about 16 million, as all.* and with its own lines and names in real.fa
        "fresh" => {
            let of = |millions: f64| (millions * 1e6 / 153_646_132.0 * u64::MAX as f64) as u64;
            let make = |name: &str| BufWriter::with_capacity(1 << 20, File::create(format!("{dir}/{name}")).unwrap());
            let (mut seq, mut end, mut fasta, mut real) = (make("all.seq"), make("all.end"), make("all.fa"), make("real.fa"));
            let (mut count, mut at, mut records, mut on, mut line) = (0u64, 0u64, 0u64, false, Vec::new());
            let mut input = std::io::BufReader::with_capacity(1 << 22, std::io::stdin().lock());
            loop {
                line.clear();
                let more = input.read_until(b'\n', &mut line).unwrap() > 0;
                if !more || line[0] == b'>' {
                    if on { end.write_all(&at.to_le_bytes()).unwrap(); fasta.write_all(b"\n").unwrap(); count += 1; }
                    if !more { break }
                    records += 1;
                    let id = line[1..].split(|&c| c == b'|').nth(1).unwrap();
                    let h = id.iter().fold(7u64, |h, &c| mix64(h ^ c as u64));
                    on = h >= of(16.0) && h < of(32.0);
                    if on { writeln!(fasta, ">{count}").unwrap(); real.write_all(&line).unwrap(); }
                } else if on {
                    let s = line.trim_ascii_end();
                    seq.write_all(s).unwrap();
                    fasta.write_all(s).unwrap();
                    real.write_all(&line).unwrap();
                    at += s.len() as u64;
                }
            }
            println!("records {records} chosen {count} letters {at}");
        }
        // truth DIR N QUERIES FIRST : queries from the first FIRST rows, against N rows
        "truth" => {
            let (p, queries, first) = (Proteins::open(dir, n), a[4].parse::<usize>().unwrap(), a[5].parse::<usize>().unwrap());
            let m = mark();
            let mut own: Vec<u32> = Vec::new();
            let mut x = 11u64;
            while own.len() < queries { x += 1; let q = (mix64(x) % first as u64) as u32; if !own.contains(&q) { own.push(q) } }
            own.sort_by_key(|&q| p.get(q as usize).len());
            let known: Vec<(u32, usize, Pattern)> = own.iter().map(|&q| (q, p.get(q as usize).len(), Pattern::new(p.get(q as usize)))).collect();
            let block = 4096;
            let found = par::jobs(n.div_ceil(block), threads, Vec::new, |state, job| {
                let mut out = Vec::new();
                for i in job * block..n.min((job + 1) * block) {
                    let s = p.get(i);
                    let from = known.partition_point(|k| (k.1 as f64) < s.len() as f64 * 0.9 - 1.0);
                    for (q, len, pattern) in known[from..].iter().take_while(|k| k.1 as f64 * 0.9 <= s.len() as f64 + 1.0) {
                        if *q as usize == i { continue }
                        if let Some(d) = pattern.distance(s, most(*len, s.len(), 0.9), state) { out.push((*q, i as u32, 1.0 - d as f64 / (*len).max(s.len()).max(1) as f64)) }
                    }
                }
                out
            }).concat();
            let mut out = BufWriter::new(File::create(format!("{dir}/truth.tsv")).unwrap());
            for t in &found { writeln!(out, "{}\t{}\t{:.6}", t.0, t.1, t.2).unwrap() }
            println!("truth: {} pairs, {:.0} gcyc, {:.0} s", found.len(), m.cost().cycles / 1e9, m.cost().secs);
        }
        // cluster DIR N BITS MOST_PAIRS : every step on files
        "cluster" => {
            let (p, bits, limit) = (Proteins::open(dir, n), a[4].parse::<f64>().unwrap(), a[5].parse::<u64>().unwrap());
            let (rows, cand) = (format!("{dir}/rows.{n}"), format!("{dir}/cand.{n}"));
            let all = mark();
            {
                let mut out = File::create(&rows).unwrap();
                for start in (0..n).step_by(1 << 20) {
                    let size = (n - start).min(1 << 20);
                    let mut own = vec![[0u8; 256]; size];
                    par::rows(&mut own, 1, threads, |from, o| {
                        let mut words = Vec::new();
                        for (i, row) in o.iter_mut().enumerate() {
                            words.clear();
                            words.extend(p.get(start + from + i).windows(3).map(|w| w.iter().fold(0u64, |h, &c| h << 5 | (c & 31) as u64)));
                            *row = oph_shingles(&words);
                        }
                    });
                    out.write_all(own.as_flattened()).unwrap();
                }
            }
            let encoding = all.cost();
            let m = mark();
            let mut out = BufWriter::with_capacity(1 << 20, File::create(&cand).unwrap());
            let mut count = 0u64;
            let s = vast::vast_file(rows.as_ref(), dir.as_ref(), &vast::Params { least: bits, recall: 0.98, threads, memory: 2 << 30 }, |i, j, _| {
                count += 1;
                if count > limit { eprintln!("STOP: over {limit} candidates"); std::process::exit(3) }
                out.write_all(&(i as u32).to_le_bytes()).unwrap();
                out.write_all(&(j as u32).to_le_bytes()).unwrap();
            }).unwrap();
            out.into_inner().unwrap();
            let join = m.cost();
            let m = mark();
            let list = pairs_of(map(&cand));
            let good = check(&p, list, threads);
            let checking = m.cost();
            let m = mark();
            greedy(n, &good, &format!("{dir}/fs.{n}.tsv"));
            let (greedily, sum) = (m.cost(), all.cost());
            let g = |c: &counters::Cost| c.cycles / 1e9;
            println!("n={n} key={} tables={} met={:.3e} alike={:.3e} candidates={} good={} largest={} written_gb={:.1}", s.key, s.tables, s.met as f64, s.alike as f64, list.len(), good.len(), s.largest, s.written as f64 / 1e9);
            println!("  gcyc encode={:.1} join={:.1} check={:.1} greedy={:.1} SUM={:.1} ginstr={:.0} secs={:.0} steps={:?}", g(&encoding), g(&join), g(&checking), g(&greedily), g(&sum), sum.instructions / 1e9, sum.secs, s.secs.map(|x| x.round()));
            std::fs::remove_file(rows).unwrap();
            std::fs::remove_file(cand).unwrap();
        }
        // packed DIR N : the same clusters from packed rows in memory
        // banded DIR N : packed, with the banded check
        mode @ ("packed" | "banded") => {
            let (check, name): (fn(&Proteins, &[[u32; 2]], usize) -> Vec<[u32; 2]>, _) = if mode == "banded" { (check_banded, "bd") } else { (check, "pk") };
            let p = Proteins::open(dir, n);
            let all = mark();
            let rows = par::jobs(n.div_ceil(4096), threads, Vec::new, |w, job| (job * 4096..n.min((job + 1) * 4096)).map(|i| pack(p.get(i), w)).collect::<Vec<_>>()).concat();
            let encoding = all.cost();
            let m = mark();
            let (list, met) = packed_join(&rows, &|i| p.get(i).len() >= 3, 74, threads);
            let join = m.cost();
            drop(rows);
            let m = mark();
            let good = check(&p, &list, threads);
            let checking = m.cost();
            let m = mark();
            greedy(n, &good, &format!("{dir}/{name}.{n}.tsv"));
            let (greedily, sum) = (m.cost(), all.cost());
            let g = |c: &counters::Cost| c.cycles / 1e9;
            println!("n={n} met={:.3e} candidates={} good={}", met as f64, list.len(), good.len());
            println!("  gcyc encode={:.1} join={:.1} check={:.1} greedy={:.1} SUM={:.1} ginstr={:.0} secs={:.1}", g(&encoding), g(&join), g(&checking), g(&greedily), g(&sum), sum.instructions / 1e9, sum.secs);
        }
        // score DIR N FILE
        "score" => {
            let p = Proteins::open(dir, n);
            let mut head = vec![u32::MAX; n];
            for l in std::io::BufReader::new(File::open(&a[4]).unwrap()).lines() {
                let l = l.unwrap();
                let (h, m) = l.split_once('\t').unwrap();
                head[m.parse::<usize>().unwrap()] = h.parse().unwrap();
            }
            assert!(head.iter().all(|&h| h != u32::MAX), "a protein has no cluster");
            let links: Vec<u32> = (0..n as u32).filter(|&i| head[i as usize] != i).collect();
            let some = links.iter().step_by((links.len() / 200_000).max(1)).copied().collect::<Vec<_>>();
            let good: usize = par::jobs(some.len().div_ceil(1024), threads, Vec::new, |state, job| some[job * 1024..some.len().min((job + 1) * 1024)].iter().filter(|&&i| alike(&p, i, head[i as usize], state)).count()).iter().sum();
            let mut line = format!("{} n={n} clusters={} members_at_90={:.4}", a[4].rsplit('/').next().unwrap(), n - links.len(), good as f64 / some.len() as f64);
            let truth: Vec<(u32, u32, f64)> = std::fs::read_to_string(format!("{dir}/truth.tsv")).unwrap().lines().map(|l| { let v: Vec<&str> = l.split('\t').collect(); (v[0].parse().unwrap(), v[1].parse().unwrap(), v[2].parse().unwrap()) }).filter(|t: &(u32, u32, f64)| (t.1 as usize) < n).collect();
            for (from, to) in [(0.9, 0.95), (0.95, 0.98), (0.98, 1.01)] {
                let mut by: HashMap<u32, (f64, f64)> = HashMap::new();
                for t in truth.iter().filter(|t| t.2 >= from - 1e-6 && t.2 < to - 1e-6) { let o = by.entry(t.0).or_default(); o.0 += (head[t.0 as usize] == head[t.1 as usize]) as u8 as f64; o.1 += 1.0 }
                let (hit, sum) = by.values().fold((0.0, 0.0), |s, v| (s.0 + v.0, s.1 + v.1));
                line += &format!(" | {from}: pairs {:.3} ({sum}) proteins {:.3} ({})", hit / sum, by.values().map(|v| v.0 / v.1).sum::<f64>() / by.len() as f64, by.len());
            }
            println!("{line}");
        }
        _ => panic!("mode"),
    }
}
