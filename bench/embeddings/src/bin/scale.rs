//! fastscan against comparing every pair, on more and more rows. The limit comes from the duplicates among the first
//! 20,000 rows, and only the others are scored. Usage: scale ROWS LABELS.u32 THREADS MOST_ALIKE MOST_EXACT NAME SIZE..
use fastscan::{alike, par, simd::shared};
use std::{collections::HashSet, fs};
#[path = "../../../../eval/src/counters.rs"] mod counters;
use counters::{Cost, mark};
fn main() {
    let a: Vec<String> = std::env::args().collect(); let num = |k: usize| a[k].parse::<usize>().unwrap();
    let data = fs::read(&a[1]).unwrap(); let all = data.as_chunks::<256>().0; let threads = num(3);
    let l: Vec<u32> = fs::read(&a[2]).unwrap().as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    let same: Vec<(u32, u32)> = l.chunks(3).filter(|x| x[2] == 1).map(|x| (x[0], x[1])).collect();
    let sim = |i: usize, j: usize| { let b = shared(&all[i], &all[j]); b as f64 / (shared(&all[i], &all[i]) + shared(&all[j], &all[j]) - b) as f64 };
    let mut s: Vec<f64> = same.iter().filter(|p| p.1 < 20_000).map(|p| sim(p.0 as usize, p.1 as usize)).collect(); s.sort_by(f64::total_cmp);
    let keep: f64 = std::env::var("KEEP").map_or(0.9, |x| x.parse().unwrap()); // part of the calibration duplicates that the limit keeps
    let least = std::env::var("LEAST").map_or(s[((1. - keep) * s.len() as f64) as usize], |x| x.parse().unwrap()); // or a limit given by hand
    let repeat: usize = std::env::var("REPEAT").map_or(1, |x| x.parse().unwrap());
    for size in &a[7..] {
        let n: usize = size.parse().unwrap(); let rows = &all[..n];
        let scored: Vec<_> = same.iter().filter(|p| (p.1 as usize) < n && (p.1 >= 20_000 || n <= 20_000)).collect();
        let print = |what: &str, found: &HashSet<(u32, u32)>, c: Cost, of: f64| println!(r#"{{"kind":"scale","keep":{keep},"code":"{}","how":"{what}","rows":{n},"least":{least:.3},"gcycles":{:.3},"ginstructions":{:.3},"on_fast_cores":{:.3},"wall":{:.3},"pairs":{},"same":{:.4},"scored":{},"of_exact":{of:.4}}}"#, a[6], c.cycles / 1e9, c.instructions / 1e9, c.pcycles / c.cycles, c.secs, found.len(), scored.iter().filter(|p| found.contains(p)).count() as f64 / scored.len() as f64, scored.len());
        let exact = (n <= num(5)).then(|| {
            let m = mark();
            let ones: Vec<u32> = rows.iter().map(|r| shared(r, r)).collect();
            let found: Vec<(u32, u32)> = par::jobs(n, threads, || (), |_, i| { let mut v = vec![]; for j in i + 1..n { let b = shared(&rows[i], &rows[j]); if b as f64 >= least * (ones[i] + ones[j] - b) as f64 - 1e-9 { v.push((i as u32, j as u32)) } } v }).into_iter().flatten().collect();
            let c = m.cost(); let found: HashSet<_> = found.into_iter().collect(); print("every pair", &found, c, 1.0); found
        });
        for _ in 0..if n <= num(4) { repeat } else { 0 } {
            let m = mark();
            let found = alike::alike(rows.as_flattened(), least, threads);
            let c = m.cost(); let found: HashSet<_> = found.into_iter().map(|x| (x.0, x.1)).collect();
            print("fastscan", &found, c, exact.as_ref().map_or(-1., |e| e.intersection(&found).count() as f64 / e.len() as f64));
        }
    }
}
