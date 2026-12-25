//! Live grouping by evidence. Each number of a row is its group's centre plus noise of variance 1; centres vary by `between[d]`.
//! A row joins the group that explains it best, or opens a new one if "never heard before" explains it better.

pub mod live;
pub mod study;

struct Group { sum: Vec<f32>, n: f32, last: usize }

pub struct Settings {
    /// Scales the evidence, because the numbers of a row are not independent.
    pub trust: f32,
    /// Added to the evidence for a new group.
    pub fresh: f32,
    /// Added for the group of the row before.
    pub stay: f32,
    /// How much of an independent observation each further row is (rows of one sound resemble each other).
    pub count: f32,
}

pub struct Evidence { between: Vec<f32>, set: Settings, groups: Vec<Group>, rows: usize, before: usize }

impl Evidence {
    pub fn new(between: &[f32], set: Settings) -> Self { Self { between: between.to_vec(), set, groups: vec![], rows: 0, before: usize::MAX } }

    /// log p(x | group) - log p(x | new group).
    fn gain(&self, g: &Group, x: &[f32]) -> f32 {
        let mut fit = 0f32; let mut volume = 1f64; let mut logs = 0f64;
        for ((&x, &s), &b) in x.iter().zip(&g.sum).zip(&self.between) {
            let v = b / (1.0 + g.n * b); let e = x - v * s;
            fit += x * x / (1.0 + b) - e * e / (1.0 + v);
            volume *= ((1.0 + b) / (1.0 + v)) as f64;
            if volume > 1e200 { logs += volume.ln(); volume = 1.0; }
        }
        0.5 * (fit + (logs + volume.ln()) as f32)
    }

    pub fn push(&mut self, x: &[f32]) -> usize {
        let (mut best, mut at) = (self.set.fresh, usize::MAX);
        for (i, g) in self.groups.iter().enumerate() {
            let e = self.set.trust * self.gain(g, x) + if i == self.before { self.set.stay } else { 0.0 };
            if e > best { (best, at) = (e, i); }
        }
        if at == usize::MAX { at = self.groups.len(); self.groups.push(Group { sum: x.to_vec(), n: 1.0, last: self.rows }); }
        else {
            let c = self.set.count; let g = &mut self.groups[at];
            for (s, x) in g.sum.iter_mut().zip(x) { *s += c * x; }
            g.n += c; g.last = self.rows;
        }
        self.rows += 1; self.before = at; at
    }

    pub fn groups(&self) -> usize { self.groups.len() }
}

/// # Safety
/// `x` holds `n * d` floats, `between` `d`, `out` has room for `n`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn by_evidence(x: *const f32, n: usize, d: usize, between: *const f32, trust: f32, fresh: f32, stay: f32, count: f32, out: *mut i32) {
    let (x, b, out) = unsafe { (std::slice::from_raw_parts(x, n * d), std::slice::from_raw_parts(between, d), std::slice::from_raw_parts_mut(out, n)) };
    let mut e = Evidence::new(b, Settings { trust, fresh, stay, count });
    for (x, o) in x.chunks_exact(d).zip(out) { *o = e.push(x) as i32; }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn set() -> Settings { Settings { trust: 1.0, fresh: 0.0, stay: 0.0, count: 1.0 } }

    #[test]
    fn gain_is_the_ratio_of_gaussian_densities() {
        let e = Evidence::new(&[4.0], set()); let g = Group { sum: vec![6.0], n: 2.0, last: 0 };
        let density = |x: f64, m: f64, v: f64| (-(x - m).powi(2) / (2.0 * v)).exp() / (2.0 * std::f64::consts::PI * v).sqrt();
        let v = 4.0 / 9.0; let want = (density(2.5, v * 6.0, 1.0 + v) / density(2.5, 0.0, 5.0)).ln();
        assert!((e.gain(&g, &[2.5]) as f64 - want).abs() < 1e-5);
    }

    #[test]
    fn separate_sounds_get_their_own_group_and_are_recognised_again() {
        let mut e = Evidence::new(&[50.0; 4], set()); let (a, b) = ([9.0, 0.0, 9.0, 0.0], [0.0, -9.0, 0.0, 9.0]);
        assert_eq!([e.push(&a), e.push(&a), e.push(&b), e.push(&b), e.push(&a)], [0, 0, 1, 1, 0]);
        assert_eq!(e.groups(), 2);
    }
}
