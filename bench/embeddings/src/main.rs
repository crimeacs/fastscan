//! Recall against candidates for 1-bit, conjunction and fly codes of real embeddings.
//! Usage: embeddings VECTORS.f32 DIMS LABELS.u32 THREADS > out.jsonl
use fastscan::encode::{adapt_sparse_bytes, fly_f32, from_dense_bits, mix64};
use fastscan::seeds::{self, Limits, Rule};
use fastscan::simd::{Fold, shared};
use fastscan::{alike, par};
use std::fs;

type Row = [u8; 256];
type Pair = (u32, u32);
const BINS: usize = 8192;

/// Lets every pair of bucket mates through, so that tables are measured apart from the fold filter.
#[derive(Clone, Copy)]
struct Open;
impl Limits for Open {
    fn half(&self, _: usize) -> u32 { 256 }
    fn most(&self, _: usize, _: usize) -> u32 { 512 }
    fn equal(&self) -> u32 { 0 }
}

/// A set of pairs `i < j`.
struct Set { n: u64, words: Vec<u64>, count: u64 }
impl Set {
    fn new(n: usize) -> Self { Set { n: n as u64, words: vec![0; n * (n - 1) / 128 + 1], count: 0 } }
    fn at(&self, i: u32, j: u32) -> usize { let (i, j) = (i.min(j) as u64, i.max(j) as u64); (i * (2 * self.n - i - 1) / 2 + j - i - 1) as usize }
    fn add(&mut self, i: u32, j: u32) { let k = self.at(i, j); let bit = 1 << (k % 64); self.count += (self.words[k / 64] & bit == 0) as u64; self.words[k / 64] |= bit; }
    fn recall(&self, pairs: &[Pair]) -> f64 { pairs.iter().filter(|p| { let k = self.at(p.0, p.1); self.words[k / 64] >> (k % 64) & 1 == 1 }).count() as f64 / pairs.len() as f64 }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 32];
    for (a, b) in a.as_chunks::<32>().0.iter().zip(b.as_chunks::<32>().0) { for k in 0..32 { s[k] += a[k] * b[k]; } }
    s.iter().sum()
}
fn unit(v: &mut [f32], d: usize) { for r in v.chunks_mut(d) { let n = dot(r, r).sqrt(); r.iter_mut().for_each(|x| *x /= n); } }
fn centred(v: &[f32], d: usize) -> Vec<f32> {
    let mut m = vec![0f64; d];
    for r in v.chunks(d) { m.iter_mut().zip(r).for_each(|(m, &x)| *m += x as f64); }
    let n = (v.len() / d) as f64;
    let mut out: Vec<f32> = v.iter().enumerate().map(|(k, &x)| x - (m[k % d] / n) as f32).collect();
    unit(&mut out, d); out
}
/// Permutes each dimension over the rows: the same values, but no structure between dimensions.
fn shuffled(v: &[f32], d: usize) -> Vec<f32> {
    let (n, mut out, mut s) = (v.len() / d, v.to_vec(), 99u64);
    for k in 0..d { for last in (1..n).rev() { s = s.wrapping_add(0x9e3779b97f4a7c15); let j = (mix64(s) % (last as u64 + 1)) as usize; out.swap(last * d + k, j * d + k); } }
    out
}
fn signs(v: &[f32]) -> Vec<u8> { v.chunks(8).map(|c| c.iter().enumerate().fold(0, |b, (k, &x)| b | ((x > 0.0) as u8) << k)).collect() }
fn encode(v: &[f32], d: usize, code: &str, threads: usize) -> Vec<Row> {
    let mut out = vec![[0u8; 256]; v.len() / d];
    par::rows(&mut out, 1, threads, |start, out| for (k, o) in out.iter_mut().enumerate() {
        let r = &v[(start + k) * d..][..d];
        *o = match code { "1-bit" => adapt_sparse_bytes(&signs(r)), "conjunctions" => from_dense_bits(&signs(r)), _ => fly_f32(r) };
    });
    out
}

/// Histogram of a score in 0..=1 over all pairs, and the sum of its 3rd and 5th powers.
fn all_pairs(n: usize, threads: usize, score: impl Fn(usize, usize) -> f64 + Sync) -> (Vec<u64>, [f64; 3]) {
    let parts = par::jobs(n, threads, || (), |_, i| {
        let (mut h, mut p) = (vec![0u32; BINS], [0f64; 3]);
        for j in i + 1..n { let s = score(i, j); h[((s * BINS as f64) as usize).min(BINS - 1)] += 1; p[0] += s; p[1] += s.powi(3); p[2] += s.powi(5); }
        (h, p)
    });
    let (mut h, mut p) = (vec![0u64; BINS], [0f64; 3]);
    for (a, b) in parts { h.iter_mut().zip(a).for_each(|(h, a)| *h += a as u64); for k in 0..3 { p[k] += b[k]; } }
    let c = (n * (n - 1) / 2) as f64; (h, p.map(|x| x / c))
}
/// Pairs at least as good as the cut that keeps this part of the wanted pairs.
fn ranked(h: &[u64], wanted: &[f64], recall: f64) -> u64 {
    let mut w = wanted.to_vec(); w.sort_by(|a, b| b.total_cmp(a));
    let cut = w[((w.len() as f64 * recall).ceil() as usize).max(1) - 1];
    h[((cut * BINS as f64) as usize).min(BINS - 1)..].iter().sum()
}
fn auc(yes: &[f64], no: &[f64]) -> f64 {
    let mut no = no.to_vec(); no.sort_by(f64::total_cmp);
    yes.iter().map(|y| (no.partition_point(|x| x < y) + no.partition_point(|x| x <= y)) as f64 / 2.0).sum::<f64>() / (yes.len() * no.len()) as f64
}
fn mean(v: impl Iterator<Item = f64>) -> f64 { let (s, n) = v.fold((0., 0.), |a, x| (a.0 + x, a.1 + 1.)); s / n }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (d, threads): (usize, usize) = (a[2].parse().unwrap(), a[4].parse().unwrap());
    let words = |p: &str| fs::read(p).unwrap().as_chunks::<4>().0.to_vec();
    let mut raw: Vec<f32> = words(&a[1]).into_iter().map(f32::from_le_bytes).collect();
    unit(&mut raw, d);
    let n = raw.len() / d;
    let labels: Vec<u32> = words(&a[3]).into_iter().map(u32::from_le_bytes).collect();
    let pick = |want| -> Vec<Pair> { labels.chunks(3).filter(|l| l[2] == want).map(|l| (l[0], l[1])).collect() };
    let (same, other) = (pick(1), pick(0));
    // Nearest neighbours by the cosine of the untouched vectors.
    let mut near: Vec<Pair> = par::jobs(n, threads, || (), |_, i| {
        let j = (0..n).filter(|&j| j != i).map(|j| (dot(&raw[i * d..][..d], &raw[j * d..][..d]), j)).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap().1;
        (i.min(j) as u32, i.max(j) as u32)
    });
    near.sort(); near.dedup();
    let zero = centred(&raw, d);
    println!(r#"{{"kind":"data","rows":{n},"dims":{d},"same":{},"other":{},"near":{}}}"#, same.len(), other.len(), near.len());

    for (name, v) in [("float", &raw), ("float centred", &zero)] {
        let score = |i: usize, j: usize| (dot(&v[i * d..][..d], &v[j * d..][..d]) as f64).clamp(-1., 1.) / 2. + 0.5;
        let of = |p: &[Pair]| -> Vec<f64> { p.iter().map(|p| score(p.0 as usize, p.1 as usize)).collect() };
        let (h, m) = all_pairs(n, threads, score);
        let (s, o, w) = (of(&same), of(&other), of(&near));
        println!(r#"{{"kind":"rank","code":"{name}","cos_all":{:.4},"cos_same":{:.4},"auc":{:.4},"same50":{},"same90":{},"near50":{},"near90":{}}}"#, m[0] * 2. - 1., mean(s.iter().copied()) * 2. - 1., auc(&s, &o), ranked(&h, &s, 0.5), ranked(&h, &s, 0.9), ranked(&h, &w, 0.5), ranked(&h, &w, 0.9));
    }

    let mixed = [shuffled(&raw, d), shuffled(&zero, d)];
    for (c, v) in [&raw, &zero].into_iter().enumerate() {
        let tag = ["", " centred"][c];
        for code in ["1-bit", "conjunctions", "fly"] {
            let rows = encode(v, d, code, threads);
            let ones: Vec<u32> = rows.iter().map(|r| shared(r, r)).collect();
            let jaccard = |i: usize, j: usize| { let b = shared(&rows[i], &rows[j]); b as f64 / (ones[i] + ones[j] - b).max(1) as f64 };
            let of = |p: &[Pair]| -> Vec<f64> { p.iter().map(|p| jaccard(p.0 as usize, p.1 as usize)).collect() };
            let (h, m) = all_pairs(n, threads, jaccard);
            let (s, o, w) = (of(&same), of(&other), of(&near));
            let mix = encode(&mixed[c], d, code, threads);
            let mix_ones: Vec<u32> = mix.iter().map(|r| shared(r, r)).collect();
            let (_, x) = all_pairs(n, threads, |i, j| { let b = shared(&mix[i], &mix[j]); b as f64 / (mix_ones[i] + mix_ones[j] - b).max(1) as f64 });
            let typical = mean(ones.iter().map(|&o| o as f64));
            let p5 = |v: &[f64], e: i32| mean(v.iter().map(|x| x.powi(e)));
            println!(r#"{{"kind":"rank","code":"{code}{tag}","ones":{typical:.1},"j_all":{:.4},"j_mix":{:.4},"j_same":{:.4},"j_near":{:.4},"hit5_all":{:.4e},"hit5_mix":{:.4e},"hit5_same":{:.4e},"hit5_near":{:.4e},"hit3_all":{:.4e},"hit3_same":{:.4e},"auc":{:.4},"same50":{},"same90":{},"near50":{},"near90":{}}}"#,
                m[0], x[0], mean(s.iter().copied()), mean(w.iter().copied()), m[2], x[2], p5(&s, 5), p5(&w, 5), m[1], p5(&s, 3), auc(&s, &o), ranked(&h, &s, 0.5), ranked(&h, &s, 0.9), ranked(&h, &w, 0.5), ranked(&h, &w, 0.9));

            // The lossless fold filter on random pairs, at fixed limits and at the one that keeps 90% of the duplicates.
            let folds: Vec<Fold> = rows.iter().map(Fold::new).collect();
            let mut sorted = s.clone(); sorted.sort_by(f64::total_cmp);
            for (which, t) in [("keeps 90%", sorted[sorted.len() / 10]), ("fixed", 0.5), ("fixed", 0.6), ("fixed", 0.7), ("fixed", 0.8), ("fixed", 0.9)] {
                let (mut out, mut full, m) = (0, 0, 1_000_000u64);
                for k in 0..m {
                    let (i, j) = ((mix64(2 * k + 1) % n as u64) as usize, (mix64(2 * k + 2) % n as u64) as usize);
                    let sum = ones[i] + ones[j]; let most = (sum as f64 * (1. - t) / (1. + t) + 1e-6) as u32;
                    out += (folds[i].differ(&folds[j]) > most) as u64; full += (sum - 2 * shared(&rows[i], &rows[j]) > most) as u64;
                }
                println!(r#"{{"kind":"fold","code":"{code}{tag}","which":"{which}","least":{t:.3},"fold":{:.4},"full":{:.4}}}"#, out as f64 / m as f64, full as f64 / m as f64);
            }

            let span = 1usize << n.ilog2().abs_diff(31).min(10);
            for three in [false, true] {
                if three && code == "1-bit" { continue; }
                let ranks = seeds::ranks_indexed(n, None, false, three, typical * 0.85, threads, |i| &rows[i]);
                let rule = Rule { bucket: 2, near: 1, limits: Open, span };
                let (mut set, mut from, mut to) = (Set::new(n), 0, 1);
                while from < seeds::MOST_TABLES {
                    let part = if three { seeds::seeds_3lane(&ranks, &folds, from..to, rule, threads) } else { seeds::seeds(&ranks, &folds, from..to, rule, threads) };
                    for b in &part { for at in 0..b.ends.len() { for &p in b.span(at) { let (i, j) = seeds::split(p, span); set.add((at * span + i) as u32, j as u32); } } }
                    println!(r#"{{"kind":"tables","code":"{code}{tag}","lanes":{},"tables":{to},"pairs":{},"same":{:.4},"near":{:.4}}}"#, if three { 3 } else { 5 }, set.count, set.recall(&same), set.recall(&near));
                    if set.count as f64 > 0.4 * (n * (n - 1) / 2) as f64 { break; }
                    (from, to) = (to, (to * 2).min(seeds::MOST_TABLES));
                }
            }
        }
        // Tables keyed by sampled sign bits: the usual index for Hamming distance.
        let bits: Vec<Vec<u8>> = v.chunks(d).map(signs).collect();
        for wide in [8, 12, 16, 20, 24, 28] {
            let (mut set, mut s) = (Set::new(n), 5u64);
            for table in 1..=512usize {
                let mut places: Vec<usize> = Vec::new();
                while places.len() < wide { s = s.wrapping_add(0x9e3779b97f4a7c15); let p = (mix64(s) % d as u64) as usize; if !places.contains(&p) { places.push(p) } }
                let mut keys: Vec<u64> = bits.iter().enumerate().map(|(i, b)| places.iter().fold(0u64, |k, &p| k << 1 | (b[p / 8] >> (p % 8) & 1) as u64) << 32 | i as u64).collect();
                keys.sort_unstable();
                for group in keys.chunk_by(|a, b| a >> 32 == b >> 32) { for (k, &i) in group.iter().enumerate() { for &j in &group[k + 1..] { set.add(i as u32, j as u32); } } }
                if table.is_power_of_two() {
                    println!(r#"{{"kind":"tables","code":"sampled bits{tag}","lanes":{wide},"tables":{table},"pairs":{},"same":{:.4},"near":{:.4}}}"#, set.count, set.recall(&same), set.recall(&near));
                    if set.count as f64 > 0.4 * (n * (n - 1) / 2) as f64 { break; }
                }
            }
        }
    }
    // End to end: fastscan's own search, at the limit that would keep 90% of the duplicates if it missed nothing.
    for (code, v) in [("conjunctions centred", &zero), ("fly centred", &zero), ("1-bit centred", &zero)] {
        let rows = encode(v, d, code.split(' ').next().unwrap(), threads);
        let of = |p: &Pair| { let (a, b) = (&rows[p.0 as usize], &rows[p.1 as usize]); let s = shared(a, b); s as f64 / (shared(a, a) + shared(b, b) - s) as f64 };
        let mut s: Vec<f64> = same.iter().map(of).collect(); s.sort_by(f64::total_cmp);
        let least = s[s.len() / 10];
        let time = std::time::Instant::now();
        let mut set = Set::new(n);
        alike::alike_into(rows.as_flattened(), least, threads, |i, j, _| set.add(i, j));
        println!(r#"{{"kind":"alike","code":"{code}","least":{least:.3},"pairs":{},"same":{:.4},"near":{:.4},"seconds":{:.2}}}"#, set.count, set.recall(&same), set.recall(&near), time.elapsed().as_secs_f64());
    }
}
