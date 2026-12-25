//! 1,000 windows of new recordings asked one by one against an archive: fastscan's codes in `alike::Index`, a scan of the codes, and an exact scan of the vectors.
//! Usage: archive STEM DIMS ROWS COSINES(,) LIMITS(,)   A hit of the codes is checked with the true cosine, and that cost is counted. Found = share of the pairs at or above the cosine.
use fastscan::{alike::Index, encode::Dense};
#[path = "../../../../eval/src/counters.rs"] #[allow(dead_code)] mod counters;
fn read(p: String) -> Vec<f32> { std::fs::read(p).unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect() }
fn dot(a: &[f32], b: &[f32]) -> f32 { let mut s = [0f32; 32]; for (a, b) in a.as_chunks::<32>().0.iter().zip(b.as_chunks::<32>().0) { for i in 0..32 { s[i] = a[i].mul_add(b[i], s[i]) } } s.iter().sum() }
fn both(a: &[u64; 32], b: &[u64; 32]) -> u32 { a.iter().zip(b).map(|(a, b)| (a & b).count_ones()).sum() }
fn main() {
    let a: Vec<String> = std::env::args().collect(); let d: usize = a[2].parse().unwrap(); let n: usize = a[3].parse().unwrap();
    let list = |s: &str| -> Vec<f64> { s.split(',').map(|x| x.parse().unwrap()).collect() }; let (cos, limits) = (list(&a[4]), list(&a[5]));
    let x = read(format!("{}.a.f32", a[1])); let q = read(format!("{}.q.f32", a[1])); let nq = q.len() / d; let x = &x[..n * d]; let low = cos.iter().cloned().fold(1., f64::min) as f32;
    let per = |c: f64, k: usize| c / k as f64 / 1e6; let e = Dense::new(d);
    let t = counters::mark(); let mut truth: Vec<(u32, u32, f32)> = vec![]; for (i, q) in q.chunks_exact(d).enumerate() { for (j, x) in x.chunks_exact(d).enumerate() { let c = dot(q, x); if c >= low { truth.push((i as u32, j as u32, c)) } } } let c = t.cost();
    println!("{n} rows, {d} numbers. exact scan of the vectors: {:.3} M cycles {:.3} M instr a query | pairs {:?}", per(c.cycles, nq), per(c.instructions, nq), cos.iter().map(|&t| truth.iter().filter(|p| p.2 >= t as f32).count()).collect::<Vec<_>>());
    let t = counters::mark(); let codes: Vec<[u8; 256]> = x.chunks_exact(d).map(|v| e.row(v)).collect(); let c = t.cost(); println!("encode: {:.4} M cycles {:.4} M instr a row", per(c.cycles, n), per(c.instructions, n));
    let words = |r: &[u8; 256]| -> [u64; 32] { std::array::from_fn(|i| u64::from_le_bytes(r[i * 8..i * 8 + 8].try_into().unwrap())) }; let wide: Vec<[u64; 32]> = codes.iter().map(words).collect();
    let show = |name: &str, s: f64, c: counters::Cost, hits: usize, ok: &[(u32, u32, f32)]| { let f: Vec<String> = cos.iter().map(|&t| format!("{:.1}", 100. * ok.iter().filter(|p| p.2 >= t as f32).count() as f64 / truth.iter().filter(|p| p.2 >= t as f32).count().max(1) as f64)).collect();
        println!("{name} code limit {s}: {:.4} M cycles {:.4} M instr a query, {:.0} candidates | found % at each cosine {}", per(c.cycles, nq), per(c.instructions, nq), hits as f64 / nq as f64, f.join(" ")); };
    for &s in &limits {
        let t = counters::mark(); let mut index = Index::with_params(s, 160.0); for r in &codes { index.insert(r); } let c = t.cost(); println!("insert, limit {s}: {:.4} M cycles {:.4} M instr a row", per(c.cycles, n), per(c.instructions, n));
        let t = counters::mark(); let (mut ok, mut hits) = (vec![], 0); for (i, v) in q.chunks_exact(d).enumerate() { for (j, _) in index.query(&e.row(v), s) { hits += 1; let c = dot(v, &x[j as usize * d..][..d]); if c >= low { ok.push((i as u32, j, c)) } } } show("index", s, t.cost(), hits, &ok);
        let t = counters::mark(); let (mut ok, mut hits) = (vec![], 0); for (i, v) in q.chunks_exact(d).enumerate() { let w = words(&e.row(v)); for (j, r) in wide.iter().enumerate() { let b = both(&w, r) as f64; if b >= s * (320.0 - b) - 1e-9 { hits += 1; let c = dot(v, &x[j * d..][..d]); if c >= low { ok.push((i as u32, j as u32, c)) } } } } show("scan ", s, t.cost(), hits, &ok);
    }
}
