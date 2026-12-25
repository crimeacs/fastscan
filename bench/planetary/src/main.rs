//! Stage 0 of PLAN.md: which words and which threshold find proteins of 90% or 95% identity, and at what cost.
mod counters;
mod edit;
use counters::mark;
use edit::{Pattern, most};
use fastscan::{encode, par, vast};
use std::collections::{HashMap, HashSet};
use std::io::Write;

/// Sequences are the last column of a table.
struct Proteins { ids: Vec<String>, all: Vec<u8>, ends: Vec<usize> }
impl Proteins {
    fn read(path: &str) -> Self {
        let text = std::fs::read_to_string(path).unwrap();
        let (mut ids, mut all, mut ends) = (Vec::new(), Vec::new(), Vec::new());
        for line in text.lines() {
            ids.push(line.split('\t').next().unwrap().to_string());
            all.extend_from_slice(line.rsplit('\t').next().unwrap().as_bytes());
            ends.push(all.len());
        }
        Proteins { ids, all, ends }
    }
    fn len(&self) -> usize { self.ends.len() }
    fn get(&self, i: usize) -> &[u8] { &self.all[if i == 0 { 0 } else { self.ends[i - 1] }..self.ends[i]] }
}

fn encode(p: &Proteins, k: usize, threads: usize) -> Vec<u8> {
    let mut rows = vec![[0u8; 256]; p.len()];
    par::rows(&mut rows, 1, threads, |start, out| {
        let mut words = Vec::new();
        for (i, row) in out.iter_mut().enumerate() {
            words.clear();
            words.extend(p.get(start + i).windows(k).map(|w| w.iter().fold(0u64, |h, &c| h << 5 | (c & 31) as u64)));
            *row = encode::oph_shingles(&words);
        }
    });
    rows.concat()
}

/// The pairs that are similar enough by edit distance, as (i, j, similarity).
fn check(p: &Proteins, pairs: &[(u64, u64)], least: f64, threads: usize) -> Vec<(u32, u32, f32)> {
    par::jobs(pairs.len().div_ceil(4096), threads, Vec::new, |state, job| {
        let own = &pairs[job * 4096..pairs.len().min((job + 1) * 4096)];
        own.iter().filter_map(|&(i, j)| {
            let (a, b) = (p.get(i as usize), p.get(j as usize));
            let d = if a == b { 0 } else { Pattern::new(a).distance(b, most(a.len(), b.len(), least), state)? };
            Some((i as u32, j as u32, (1.0 - d as f64 / a.len().max(b.len()) as f64) as f32))
        }).collect::<Vec<_>>()
    }).concat()
}

type Truth = Vec<(u32, u32, f32)>;
fn read_truth(path: &str) -> Truth {
    std::fs::read_to_string(path).unwrap().lines().map(|l| {
        let v: Vec<&str> = l.split('\t').collect();
        (v[0].parse().unwrap(), v[1].parse().unwrap(), v[2].parse().unwrap())
    }).collect()
}

/// Found part of the true pairs by similarity: of all pairs, and the mean over query proteins.
fn recall(truth: &Truth, least: f64, found: impl Fn(u32, u32) -> bool) -> String {
    [(0.90, 0.95), (0.95, 0.98), (0.98, 1.01)].iter().filter(|b| b.0 >= least - 1e-9).map(|&(from, to)| {
        let mut by: HashMap<u32, (u32, u32)> = HashMap::new();
        for t in truth.iter().filter(|t| t.2 as f64 >= from - 1e-6 && (t.2 as f64) < to - 1e-6) {
            let own = by.entry(t.0).or_default();
            own.0 += found(t.0, t.1) as u32;
            own.1 += 1;
        }
        let (hit, sum) = by.values().fold((0, 0), |s, v| (s.0 + v.0, s.1 + v.1));
        let mean = by.values().map(|v| v.0 as f64 / v.1 as f64).sum::<f64>() / by.len() as f64;
        format!("{from:.2}+: {:.4} pairs ({sum}), {mean:.4} proteins ({})", hit as f64 / sum as f64, by.len())
    }).collect::<Vec<_>>().join(" | ")
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let real = |i: usize| a[i].parse::<f64>().unwrap();
    let n = |i: usize| a[i].parse::<usize>().unwrap();
    let p = Proteins::read(&a[2]);
    match a[1].as_str() {
        // fasta TSV OUT: sequences named by their number
        "fasta" => {
            let mut out = std::io::BufWriter::new(std::fs::File::create(&a[3]).unwrap());
            for i in 0..p.len() { writeln!(out, ">{i}\n{}", std::str::from_utf8(p.get(i)).unwrap()).unwrap() }
        }
        // truth TSV OUT QUERIES LEAST THREADS: random proteins against all, exactly
        "truth" => {
            let (least, m) = (real(5), mark());
            let queries: Vec<usize> = (0..n(4) as u64).map(|k| (encode::mix64(k + 12345) % p.len() as u64) as usize).collect::<HashSet<_>>().into_iter().collect();
            let found = par::jobs(queries.len(), n(6), Vec::new, |state, q| {
                let q = queries[q];
                let (one, pattern) = (p.get(q), Pattern::new(p.get(q)));
                (0..p.len()).filter(|&i| i != q).filter_map(|i| {
                    let b = p.get(i);
                    let d = pattern.distance(b, most(one.len(), b.len(), least), state)?;
                    Some((q as u32, i as u32, (1.0 - d as f64 / one.len().max(b.len()) as f64) as f32))
                }).collect::<Vec<_>>()
            }).concat();
            let mut out = std::io::BufWriter::new(std::fs::File::create(&a[3]).unwrap());
            for t in &found { writeln!(out, "{}\t{}\t{:.6}", t.0, t.1, t.2).unwrap() }
            let c = m.cost();
            println!("truth: {} proteins, {} pairs, {:.0} s, {:.0} gcyc", queries.len(), found.len(), c.secs, c.cycles / 1e9);
        }
        // run TSV TRUTH LEAST THREADS K:BITS...
        "run" => {
            let (truth, least, threads) = (read_truth(&a[3]), real(4), n(5));
            for setting in &a[6..] {
                let (k, bits) = setting.split_once(':').unwrap();
                let (k, bits): (usize, f64) = (k.parse().unwrap(), bits.parse().unwrap());
                let m = mark();
                let rows = encode(&p, k, threads);
                let encoding = m.cost();
                let m = mark();
                let mut pairs = Vec::new();
                let s = vast::vast(&rows, &vast::Params { least: bits, recall: 0.98, threads, memory: 0 }, |i, j, _| pairs.push((i, j)));
                let join = m.cost();
                let m = mark();
                let good = check(&p, &pairs, least, threads);
                let checking = m.cost();
                let g = |c: &counters::Cost| c.cycles / 1e9;
                println!("k={k} bits={bits:.2} identity={least:.2} key={} tables={} candidates={} good={} gcyc encode={:.1} join={:.1} check={:.1} sum={:.1} ginstr={:.0} secs={:.1}",
                    s.key, s.tables, pairs.len(), good.len(), g(&encoding), g(&join), g(&checking), g(&encoding) + g(&join) + g(&checking),
                    (encoding.instructions + join.instructions + checking.instructions) / 1e9, encoding.secs + join.secs + checking.secs);
                let set: HashSet<(u32, u32)> = good.iter().map(|t| (t.0, t.1)).collect();
                println!("    {}", recall(&truth, least, |a, b| set.contains(&(a.min(b), a.max(b)))));
            }
        }
        // cluster TSV OUT LEAST THREADS K BITS: greedy clusters, the protein with the most neighbours first
        "cluster" => {
            let (least, threads, m) = (real(4), n(5), mark());
            let rows = encode(&p, n(6), threads);
            let mut pairs = Vec::new();
            vast::vast(&rows, &vast::Params { least: real(7), recall: 0.98, threads, memory: 0 }, |i, j, _| pairs.push((i, j)));
            let good = check(&p, &pairs, least, threads);
            let mut near = vec![Vec::new(); p.len()];
            for t in &good { near[t.0 as usize].push(t.1); near[t.1 as usize].push(t.0) }
            let mut order: Vec<u32> = (0..p.len() as u32).collect();
            order.sort_by_key(|&i| (std::cmp::Reverse(near[i as usize].len()), i));
            let mut head = vec![u32::MAX; p.len()];
            for &i in &order {
                if head[i as usize] != u32::MAX { continue }
                head[i as usize] = i;
                for &j in &near[i as usize] { if head[j as usize] == u32::MAX { head[j as usize] = i } }
            }
            let mut out = std::io::BufWriter::new(std::fs::File::create(&a[3]).unwrap());
            for (i, h) in head.iter().enumerate() { writeln!(out, "{h}\t{i}").unwrap() }
            let c = m.cost();
            println!("cluster: {:.1} gcyc, {:.0} ginstr, {:.1} s", c.cycles / 1e9, c.instructions / 1e9, c.secs);
        }
        // score TSV TRUTH LEAST clusters|pairs FILE: clusters as (representative, member), or pairs
        "score" => {
            let (truth, least) = (read_truth(&a[3]), real(4));
            let text = std::fs::read_to_string(&a[6]).unwrap();
            let listed: Vec<(u32, u32)> = text.lines().map(|l| { let mut v = l.split('\t'); (v.next().unwrap().parse().unwrap(), v.next().unwrap().parse().unwrap()) }).collect();
            if a[5] == "pairs" {
                let set: HashSet<(u32, u32)> = listed.iter().filter(|t| t.0 != t.1).map(|t| (t.0.min(t.1), t.0.max(t.1))).collect();
                println!("{}: {} pairs\n    {}", a[6], set.len(), recall(&truth, least, |a, b| set.contains(&(a.min(b), a.max(b)))));
            } else {
                let mut head = vec![u32::MAX; p.len()];
                for t in &listed { head[t.1 as usize] = t.0 }
                assert!(head.iter().all(|&h| h != u32::MAX), "a protein has no cluster");
                let links: Vec<(u64, u64)> = listed.iter().filter(|t| t.0 != t.1).map(|t| (t.0 as u64, t.1 as u64)).collect();
                let good = check(&p, &links, least, 8).len();
                println!("{}: {} clusters, {:.4} of members at edit similarity {least} to their representative\n    {}", a[6], p.len() - links.len(),
                    good as f64 / links.len() as f64, recall(&truth, least, |a, b| head[a as usize] == head[b as usize]));
            }
        }
        _ => panic!("mode"),
    }
}
