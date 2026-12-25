//! One new row against an archive of N rows: `alike::Index` beside a full scan of the same codes, and beside a scan of 1-bit sign codes.
//! Usage: live_index VECTORS.f32 DIMS LEAST ROWS...   Cycles are of one thread. The queries are rows outside the archive.
use fastscan::{alike::Index, encode::{Dense, mean}};
#[path = "../../../../eval/src/counters.rs"] #[allow(dead_code)] mod counters;
const Q: usize = 1000;
fn both<const W: usize>(a: &[u64; W], b: &[u64; W]) -> u32 { a.iter().zip(b).map(|(a, b)| (a & b).count_ones()).sum() }
fn apart<const W: usize>(a: &[u64; W], b: &[u64; W]) -> u32 { a.iter().zip(b).map(|(a, b)| (a ^ b).count_ones()).sum() }
fn main() {
    let a: Vec<String> = std::env::args().collect(); let d: usize = a[2].parse().unwrap(); let least: f64 = a[3].parse().unwrap();
    let v: Vec<f32> = std::fs::read(&a[1]).unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let m = mean(&v, d); let codes = Dense::centred(m.clone()).rows(&v, 6); let all = codes.len();
    // The queries are spread over the file; the archive is the other rows, in a fixed shuffled order.
    let mut order: Vec<usize> = (0..all).collect(); let mut s = 7u64;
    for i in (1..all).rev() { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); order.swap(i, (s >> 33) as usize % (i + 1)); }
    let (ask, rest) = order.split_at(Q);
    let words = |r: &[u8; 256]| -> [u64; 32] { std::array::from_fn(|i| u64::from_le_bytes(r[i * 8..i * 8 + 8].try_into().unwrap())) };
    let sign = |i: usize| -> [u64; 16] { let mut o = [0u64; 16]; for j in 0..d.min(1024) { if v[i * d + j] > m[j] { o[j / 64] |= 1 << (j % 64) } } o };
    for n in a[4..].iter().map(|n| n.parse::<usize>().unwrap()) {
        if n > rest.len() { eprintln!("only {} rows", rest.len()); continue }
        let kept = &rest[..n]; let wide: Vec<[u64; 32]> = kept.iter().map(|&i| words(&codes[i])).collect(); let small: Vec<[u64; 16]> = kept.iter().map(|&i| sign(i)).collect();
        let t = counters::mark(); let mut index = Index::with_params(least, 160.0); for &i in kept { index.insert(&codes[i]); } let put = t.cost();
        let t = counters::mark(); let mut found = 0usize; for &q in ask { found += index.query(&codes[q], least).len(); } let get = t.cost();
        let t = counters::mark(); let mut truth = 0usize;
        for &q in ask { let q = words(&codes[q]); truth += wide.iter().filter(|r| { let b = both(&q, r) as f64; b >= least * (320.0 - b) - 1e-9 }).count(); } let scan = t.cost();
        let t = counters::mark(); let mut near = 0usize; for &q in ask { let q = sign(q); near += small.iter().filter(|r| apart(&q, r) < 300).count(); } let scan1 = t.cost();
        let per = |c: f64, k: usize| c / k as f64 / 1e6;
        println!("{n:8} rows, limit {least}: insert {:.4} M cycles {:.4} M instr | query {:.4} M cycles {:.4} M instr, {found} of {truth} pairs ({:.1}%) | scan codes {:.4} M cycles {:.4} M instr | scan signs {:.4} M cycles ({near})",
            per(put.cycles, n), per(put.instructions, n), per(get.cycles, Q), per(get.instructions, Q), 100.0 * found as f64 / truth.max(1) as f64, per(scan.cycles, Q), per(scan.instructions, Q), per(scan1.cycles, Q));
    }
}
