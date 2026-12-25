//! A cheaper encoder: random signs and a fast Hadamard transform, twice, instead of 2,048 sums of 16 scattered values.
//! Every bit then sees every dimension, so no rotation is needed first. The 160 largest of 2,048 outputs are kept.
//! The largest of -X are the smallest of X, so the row and its opposite cost one transform.
use fastscan::encode::mix64;

pub const KEEP: usize = 160;
pub enum Code { Turn { m: usize, rounds: usize, signs: Vec<f32> }, Table { at: Vec<u16> } }
pub struct Scratch { a: Vec<f32>, b: Vec<f32>, first: Vec<f32>, score: Vec<f32>, cand: Vec<u64> }

/// The Hadamard transform, unscaled, outputs in a fixed shuffled order. The result is in `x`; `y` is scratch.
fn hadamard<'a>(mut x: &'a mut [f32], mut y: &'a mut [f32]) -> &'a [f32] {
    let m = x.len(); assert!(m.is_power_of_two() && y.len() == m);
    let mut left = m.trailing_zeros();
    if left % 2 == 1 {
        let (p, q) = y.split_at_mut(m / 2);
        for ((v, p), q) in x.as_chunks::<2>().0.iter().zip(p).zip(q) { (*p, *q) = (v[0] + v[1], v[0] - v[1]); }
        std::mem::swap(&mut x, &mut y); left -= 1;
    }
    while left > 0 {
        let (lo, hi) = y.split_at_mut(m / 2); let ((p, q), (r, s)) = (lo.split_at_mut(m / 4), hi.split_at_mut(m / 4));
        for ((((v, p), q), r), s) in x.as_chunks::<4>().0.iter().zip(p).zip(q).zip(r).zip(s) {
            let (a, b, c, d) = (v[0] + v[1], v[0] - v[1], v[2] + v[3], v[2] - v[3]);
            (*p, *q, *r, *s) = (a + c, b + d, a - c, b - d);
        }
        std::mem::swap(&mut x, &mut y); left -= 2;
    }
    x
}
fn times(x: &[f32], s: &[f32], out: &mut [f32]) { for ((o, x), s) in out.iter_mut().zip(x).zip(s) { *o = x * s; } }

fn key(x: f32, j: usize) -> u64 {
    let b = x.to_bits(); let o = if b >> 31 == 1 { !b } else { b | 1 << 31 };
    (o as u64) << 32 | j as u64
}
/// The 160 largest scores, or the smallest if `flip`. Looks only at those above 1.25 standard deviations, if they suffice.
fn pick(score: &[f32], flip: bool, cand: &mut [u64]) -> [u8; 256] {
    let sign = if flip { -1. } else { 1. };
    let mut e = [0f32; 16]; for c in score.as_chunks::<16>().0 { for k in 0..16 { e[k] += c[k] * c[k]; } }
    let cut = 1.25 * (e.iter().sum::<f32>() / score.len() as f32).sqrt();
    let mut n = 0;
    for (j, &x) in score.iter().enumerate() { let x = x * sign; cand[n] = key(x, j); n += (x > cut) as usize; }
    if n < KEEP { n = score.len(); for (j, &x) in score.iter().enumerate() { cand[j] = key(x * sign, j); } }
    if n > KEEP { cand[..n].select_nth_unstable(n - KEEP); }
    let mut out = [0u8; 256];
    for &c in &cand[n - KEEP..n] { let j = c as u32 as usize; out[j >> 3] |= 1 << (j & 7); }
    out
}

impl Code {
    /// Two rounds. One round is cheaper but leaves a row ruled by one dimension flat, so its bits say little.
    pub fn turn(d: usize, rounds: usize) -> Code {
        let m = d.next_power_of_two().max(64); let blocks = 2048usize.div_ceil(m);
        Code::Turn { m, rounds, signs: (0..m * (blocks + 1)).map(|i| if mix64(i as u64 + 0x7475_726e) >> 63 == 1 { -1. } else { 1. }).collect() }
    }
    /// The bits of `fly_f32`, its dimensions drawn once and not again for each row.
    pub fn table(d: usize) -> Code {
        assert!(d <= 1 << 16); let mut s = 0xf171_5400_9e37_79b9u64 ^ (d as u64);
        Code::Table { at: (0..2048 * 16).map(|_| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (((s >> 33) as usize) % d) as u16 }).collect() }
    }
    pub fn scratch(&self) -> Scratch {
        let m = if let Code::Turn { m, .. } = self { *m } else { 0 };
        Scratch { a: vec![0.; m], b: vec![0.; m], first: vec![0.; m], score: vec![0.; 2048], cand: vec![0; 2049] }
    }
    fn score(&self, x: &[f32], s: &mut Scratch) {
        match self {
            Code::Table { at } => for (o, at) in s.score.iter_mut().zip(at.as_chunks::<16>().0) {
                let mut t = 0f32; for &k in &at[..8] { t += x[k as usize]; } for &k in &at[8..] { t -= x[k as usize]; } *o = t;
            },
            Code::Turn { m, rounds, signs } => {
                let m = *m; s.first.fill(0.); s.first[..x.len()].copy_from_slice(x);
                if *rounds == 2 { times(&s.first, &signs[..m], &mut s.a); let y = hadamard(&mut s.a, &mut s.b); s.first.copy_from_slice(y); }
                for (out, sign) in s.score.chunks_mut(m).zip(signs[m..].chunks(m)) {
                    times(&s.first, sign, &mut s.a); let y = hadamard(&mut s.a, &mut s.b); let w = out.len(); out.copy_from_slice(&y[..w]);
                }
            }
        }
    }
    pub fn row(&self, x: &[f32], s: &mut Scratch) -> [u8; 256] { self.score(x, s); pick(&s.score, false, &mut s.cand) }
    /// The codes of `x` and of `-x`.
    pub fn both(&self, x: &[f32], s: &mut Scratch) -> ([u8; 256], [u8; 256]) { self.score(x, s); (pick(&s.score, false, &mut s.cand), pick(&s.score, true, &mut s.cand)) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fastscan::{encode::fly_f32, simd::shared};
    /// Normal values, from sums of uniform ones.
    fn normal(n: usize, seed: u64) -> Vec<f32> { (0..n).map(|i| (0..12).map(|k| (mix64(seed << 40 | (i * 12 + k) as u64) >> 40) as f32 / (1u64 << 24) as f32).sum::<f32>() - 6.).collect() }

    #[test]
    fn hadamard_is_orthogonal() {
        for m in [64usize, 128, 1024, 2048] {
            let rows: Vec<Vec<f32>> = (0..m).map(|i| { let mut x = vec![0.; m]; x[i] = 1.; let mut y = vec![0.; m]; hadamard(&mut x, &mut y).to_vec() }).collect();
            for i in [0, 1, 5, m - 1] { for j in 0..m {
                let t: f32 = rows[i].iter().zip(&rows[j]).map(|(a, b)| a * b).sum();
                assert_eq!(t, if i == j { m as f32 } else { 0. });
            } }
        }
    }
    #[test]
    fn table_gives_the_bits_of_fly() {
        for d in [384, 1024, 1000] { let c = Code::table(d); let mut s = c.scratch(); for seed in 1..50 {
            let mut x = normal(d, seed); if seed % 3 == 0 { x[7] = 90.; }
            assert_eq!(c.row(&x, &mut s), fly_f32(&x));
            assert_eq!(c.both(&x, &mut s).1, fly_f32(&x.iter().map(|x| -x).collect::<Vec<_>>()));
        } }
    }
    #[test]
    fn always_160_bits_and_the_opposite_agrees() {
        for d in [3, 64, 384, 1000, 1024, 1536, 4096, 16384] { let c = Code::turn(d, 2); let mut s = c.scratch();
            for x in [normal(d, 5), vec![0.; d], (0..d).map(|i| (i == 2) as u8 as f32).collect(), vec![1.; d]] {
                let (p, n) = c.both(&x, &mut s); assert_eq!((shared(&p, &p), shared(&n, &n)), (160, 160));
                assert_eq!(p, c.row(&x, &mut s)); if x[0] != 0. && d > 64 { assert_eq!(n, c.row(&x.iter().map(|x| -x).collect::<Vec<_>>(), &mut s)); }
            }
        }
    }
}
