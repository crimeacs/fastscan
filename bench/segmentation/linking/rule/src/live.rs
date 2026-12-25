//! Live groups without a fixed limit. Each group is the average of its rows; a row joins the closest average if their cosine is `above`
//! deviations over what rows far apart in this very recording have, else it opens a group. Memory per recording: the averages and `KEEP` rows.

const KEEP: usize = 64;
/// Rows closer in time than this say nothing about chance likeness: they hold the same sound.
const APART: usize = 30;
/// After this many rows the recording counts as much as what was known before.
const HOLD: f32 = 60.0;
const LOOKS: usize = 8;

/// What is known before a recording starts, from any unlabelled recordings of the same model: average row, and the mean and deviation of the
/// cosine of rows far apart.
#[derive(Clone)]
pub struct Prior { pub mean: Vec<f32>, pub far: f32, pub spread: f32 }

struct Group { sum: Vec<f32>, norm: f32 }

pub struct Live { above: f32, total: Vec<f32>, far: f32, square: f32, looks: f32, seen: usize, step: usize, kept: Vec<(usize, Vec<f32>)>, groups: Vec<Group>, row: Vec<f32> }

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (a, ra) = a.as_chunks::<16>(); let (b, rb) = b.as_chunks::<16>(); let mut s = [0f32; 16];
    for (a, b) in a.iter().zip(b) { for t in 0..16 { s[t] += a[t] * b[t]; } }
    s.iter().sum::<f32>() + ra.iter().zip(rb).map(|(a, b)| a * b).sum::<f32>()
}

impl Live {
    pub fn new(prior: &Prior, above: f32) -> Self {
        Self { above, total: prior.mean.iter().map(|m| m * HOLD).collect(), far: prior.far * HOLD, square: (prior.spread * prior.spread + prior.far * prior.far) * HOLD, looks: HOLD, seen: 0, step: 1, kept: vec![], groups: vec![], row: vec![0.0; prior.mean.len()] }
    }

    /// The group of the next row, decided for good. A new group gets the next number.
    pub fn push(&mut self, x: &[f32]) -> usize {
        let mut r = std::mem::take(&mut self.row); assert_eq!(x.len(), r.len());
        let n = HOLD + self.seen as f32; for ((r, x), t) in r.iter_mut().zip(x).zip(&mut self.total) { *r = x - *t / n; *t += x; }
        let l = 1.0 / dot(&r, &r).sqrt().max(1e-9); r.iter_mut().for_each(|r| *r *= l);

        let old = self.kept.partition_point(|k| k.0 + APART <= self.seen); let k = LOOKS.min(old);
        if k > 0 {
            let (mut a, mut b) = (0.0, 0.0); for t in 0..k { let c = dot(&r, &self.kept[t * old / k].1); a += c; b += c * c; }
            self.far += a / k as f32; self.square += b / k as f32; self.looks += 1.0;
        }
        let far = self.far / self.looks; let limit = far + self.above * (self.square / self.looks - far * far).max(1e-6).sqrt();

        let best = self.groups.iter().enumerate().map(|(i, g)| (i, dot(&g.sum, &r) * g.norm)).max_by(|a, b| a.1.total_cmp(&b.1));
        let at = match best {
            Some((i, c)) if c >= limit => { let g = &mut self.groups[i]; g.sum.iter_mut().zip(&r).for_each(|(s, r)| *s += r); g.norm = 1.0 / dot(&g.sum, &g.sum).sqrt().max(1e-9); i }
            _ => { self.groups.push(Group { sum: r.clone(), norm: 1.0 }); self.groups.len() - 1 }
        };
        if self.seen % self.step == 0 {
            self.kept.push((self.seen, r.clone()));
            if self.kept.len() == KEEP { self.step *= 2; let s = self.step; self.kept.retain(|k| k.0 % s == 0); }
        }
        self.seen += 1; self.row = r; at
    }

    pub fn groups(&self) -> usize { self.groups.len() }
}

/// # Safety
/// `x` holds `n * d` floats, `mean` `d`, `out` has room for `n`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn by_own_limit(x: *const f32, n: usize, d: usize, mean: *const f32, far: f32, spread: f32, above: f32, out: *mut i32) {
    let (x, mean, out) = unsafe { (std::slice::from_raw_parts(x, n * d), std::slice::from_raw_parts(mean, d), std::slice::from_raw_parts_mut(out, n)) };
    let mut l = Live::new(&Prior { mean: mean.to_vec(), far, spread }, above); for (x, o) in x.chunks_exact(d).zip(out) { *o = l.push(x) as i32; }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Three sounds taking turns, each a direction plus noise.
    fn rows(n: usize, noise: f32) -> Vec<Vec<f32>> {
        let mut s = 1u32; let mut r = move || { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s as f32 / u32::MAX as f32 - 0.5 };
        (0..n).map(|i| (0..48).map(|d| if d % 3 == i / 40 % 3 { 1.0 } else { 0.0 } + noise * r()).collect()).collect()
    }
    fn prior() -> Prior { Prior { mean: vec![1.0 / 3.0; 48], far: 0.0, spread: 0.5 } }

    #[test]
    fn a_returning_sound_gets_its_group_back() {
        let mut l = Live::new(&prior(), 0.5); let g: Vec<usize> = rows(480, 0.5).iter().map(|r| l.push(r)).collect();
        assert_eq!(l.groups(), 3); assert!(g.iter().enumerate().all(|(i, &g)| g == i / 40 % 3));
    }

    #[test]
    fn memory_is_bounded_and_kept_rows_are_even() {
        let mut l = Live::new(&prior(), 0.5); for r in rows(20_000, 0.5) { l.push(&r); assert!(l.kept.len() < KEEP); }
        assert!(l.kept.windows(2).all(|k| k[1].0 - k[0].0 == l.step));
    }

    #[test]
    fn a_silent_row_does_not_break_it() { let mut l = Live::new(&prior(), 0.5); l.push(&prior().mean); l.push(&[0.0; 48]); assert!(l.far.is_finite() && l.square.is_finite()); }
}
