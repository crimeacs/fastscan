//! Codes of large sets, centred on the first. Usage: codes DIMS THREADS CORPUS.f16 [MORE.f16 ..]; writes FILE.{onebit,conj,fly}.rows
use fastscan::{encode::{adapt_sparse_bytes, fly_f32, from_dense_bits}, par};
use std::fs;
#[path = "../../../../eval/src/counters.rs"] mod counters;
fn wide(h: u16) -> f32 {
    let (s, e, m) = ((h as u32 >> 15) << 31, h as u32 >> 10 & 31, h as u32 & 1023);
    if e == 0 { let v = m as f32 / 16777216.0; return if s > 0 { -v } else { v }; }
    f32::from_bits(s | (e + 112) << 23 | m << 13)
}
fn main() {
    let a: Vec<String> = std::env::args().collect(); let (d, threads): (usize, usize) = (a[1].parse().unwrap(), a[2].parse().unwrap());
    let mut mean = vec![0f64; d];
    for (k, path) in a[3..].iter().enumerate() {
        let raw = fs::read(path).unwrap(); let raw = raw.as_chunks::<2>().0; let n = raw.len() / d;
        let get = |i: usize| raw[i * d..][..d].iter().map(|b| wide(u16::from_le_bytes(*b)));
        if k == 0 { for i in 0..n { for (m, x) in mean.iter_mut().zip(get(i)) { *m += x as f64 / n as f64; } } }
        for code in ["onebit", "conj", "fly"] {
            let m = counters::mark(); let mut rows = vec![[0u8; 256]; n];
            par::rows(&mut rows, 1, threads, |start, out| for (k, o) in out.iter_mut().enumerate() {
                let v: Vec<f32> = get(start + k).zip(&mean).map(|(x, m)| x - *m as f32).collect();
                let bits = || -> Vec<u8> { v.chunks(8).map(|c| c.iter().enumerate().fold(0, |b, (k, &x)| b | ((x > 0.) as u8) << k)).collect() };
                *o = match code { "onebit" => adapt_sparse_bytes(&bits()), "conj" => from_dense_bits(&bits()), _ => fly_f32(&v) };
            });
            let c = m.cost(); println!(r#"{{"kind":"encode","code":"{code}","rows":{n},"gcycles":{:.3},"ginstructions":{:.3},"wall":{:.3}}}"#, c.cycles / 1e9, c.instructions / 1e9, c.secs);
            fs::write(path.replace(".f16", &format!(".{code}.rows")), rows.as_flattened()).unwrap();
        }
    }
}
