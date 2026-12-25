//! What a change to the vectors before encoding does to the search.
//! Usage: centre VECTORS.f32 DIMS THREADS KEEP TRUTHS CHANGES, the last two as comma-separated files.
//! TRUTH.u32: pairs i j that should be found; half of them set the limit that keeps KEEP, the others are scored.
//! CHANGE.f32: an offset and a factor for each dimension, then unit directions to take out. A+B: A for the first half of the rows.
use fastscan::{alike, encode::{adapt_sparse_bytes, mix64}, par, simd::shared};
use std::{collections::HashSet, fs, path::Path};
#[path = "../../../../eval/src/counters.rs"] mod counters;
#[path = "../../../llm/src/turn.rs"] #[allow(dead_code)] mod turn;
use counters::mark;
use turn::Code;
type Row = [u8; 256];
fn floats(p: &str) -> Vec<f32> { fs::read(p).unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect() }
fn name(p: &str) -> String { p.split('+').map(|p| Path::new(p).file_stem().unwrap().to_str().unwrap()).collect::<Vec<_>>().join("+") }
fn change(x: &[f32], by: &[f32], out: &mut [f32]) {
    let d = x.len(); let (m, s) = (&by[..d], &by[d..2 * d]);
    for k in 0..d { out[k] = (x[k] - m[k]) * s[k]; }
    for u in by[2 * d..].chunks(d) { let t: f32 = out.iter().zip(u).map(|(a, b)| a * b).sum(); for (o, u) in out.iter_mut().zip(u) { *o -= t * u; } }
}
fn signs(x: &[f32]) -> Row { let b: Vec<u8> = x.chunks(8).map(|c| c.iter().enumerate().fold(0, |b, (k, &x)| b | ((x > 0.) as u8) << k)).collect(); adapt_sparse_bytes(&b) }
fn main() {
    let a: Vec<String> = std::env::args().collect(); let (d, threads, keep): (usize, usize, f64) = (a[2].parse().unwrap(), a[3].parse().unwrap(), a[4].parse().unwrap());
    let v = floats(&a[1]); let n = v.len() / d;
    let m = mark(); let parts = par::jobs(64, threads, || (), |_, p| { let mut s = vec![0f64; d]; for r in v[p * n / 64 * d..(p + 1) * n / 64 * d].chunks(d) { for k in 0..d { s[k] += r[k] as f64; } } s }); std::hint::black_box(parts);
    println!(r#"{{"kind":"mean","set":"{}","rows":{n},"dims":{d},"gcycles":{:.4}}}"#, name(&a[1]), m.cost().cycles / 1e9);
    for by in a[6].split(',') {
        let bys: Vec<Vec<f32>> = by.split('+').map(floats).collect();
        for code in std::env::var("CODES").unwrap_or("1-bit,fly,turn".into()).split(',') {
            let (table, turned) = (Code::table(d), Code::turn(d, 2)); let c = if code == "turn" { &turned } else { &table };
            let mut rows = vec![[0u8; 256]; n]; let m = mark();
            par::rows(&mut rows, 1, threads, |start, out| { let (mut s, mut y) = (c.scratch(), vec![0f32; d]); for (k, o) in out.iter_mut().enumerate() {
                let i = start + k; change(&v[i * d..][..d], &bys[(i >= n / 2) as usize * (bys.len() - 1)], &mut y);
                *o = if code == "1-bit" { signs(&y) } else { c.row(&y, &mut s) };
            } });
            let encode = m.cost();
            let ones: Vec<u32> = rows.iter().map(|r| shared(r, r)).collect();
            let sim = |i: usize, j: usize| { let b = shared(&rows[i], &rows[j]); b as f64 / (ones[i] + ones[j] - b).max(1) as f64 };
            let mut often = vec![0u32; 2048]; for r in &rows { for k in 0..2048 { often[k] += (r[k / 8] >> (k % 8) & 1) as u32; } }
            let chance: f64 = { let t: f64 = often.iter().map(|&o| (o as f64 / n as f64).powi(2)).sum(); let w = ones.iter().map(|&o| o as f64).sum::<f64>() / n as f64; t / (2. * w - t) };
            let most = *often.iter().max().unwrap() as f64 / n as f64;
            for truth in a[5].split(',') {
                let t: Vec<(u32, u32)> = fs::read(truth).unwrap().as_chunks::<8>().0.iter().map(|b| (u32::from_le_bytes(b[..4].try_into().unwrap()), u32::from_le_bytes(b[4..].try_into().unwrap()))).collect();
                let (set, score): (Vec<(u32, u32)>, Vec<(u32, u32)>) = t.into_iter().partition(|p| mix64((p.0 as u64) << 32 | p.1 as u64) & 1 == 0);
                let mut s: Vec<f64> = set.iter().map(|p| sim(p.0 as usize, p.1 as usize)).collect(); s.sort_by(f64::total_cmp);
                let least = s[((1. - keep) * s.len() as f64) as usize];
                let recall = |f: &dyn Fn(&(u32, u32)) -> bool| score.iter().filter(|p| f(p)).count() as f64 / score.len() as f64;
                let exact: u64 = par::jobs(n, threads, || (), |_, i| (i + 1..n).filter(|&j| sim(i, j) >= least - 1e-12).count() as u64).into_iter().sum();
                let should = recall(&|p| sim(p.0 as usize, p.1 as usize) >= least - 1e-12);
                let (mut join, mut found) = ([0.; 2], -1.);
                if code != "1-bit" && exact < 20_000_000 { let m = mark(); let f = alike::alike(rows.as_flattened(), least, threads); let c = m.cost(); join = [c.cycles / 1e9, c.instructions / 1e9]; let f: HashSet<_> = f.into_iter().map(|x| (x.0, x.1)).collect(); found = recall(&|p| f.contains(p)); }
                println!(r#"{{"kind":"change","set":"{}","change":"{}","code":"{code}","truth":"{}","keep":{keep},"rows":{n},"chance":{chance:.4},"most_used_bit":{most:.3},"least":{least:.3},"pairs":{exact},"found":{should:.4},"alike_found":{found:.4},"encode_gcycles":{:.3},"join_gcycles":{:.3},"join_ginstructions":{:.3}}}"#, name(&a[1]), name(by), name(truth), encode.cycles / 1e9, join[0], join[1]);
            }
        }
    }
}
