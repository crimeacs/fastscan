//! Many rules on one recording, from its table of cosines: `x_i . (sum of a group)` is a sum over the table's row, so a rule costs O(n^2)
//! whatever the number of groups. For choosing a rule; the chosen one is then written for vectors.

/// What the recording itself says about cosines, from earlier rows only: neighbours two rows apart, and rows 30 or more apart.
struct Scale { near: f64, far: f64, square: f64, n: f64, m: f64 }
const HOLD: f64 = 60.0; // rows after which the recording counts as much as the prior

/// rule: 0 averages with a fixed limit; 1 averages, limit = far mean + p0 far deviations; 2 averages, limit grows with the group's size as in
/// Links; 5 as 1, but a row enters the average only p2 deviations above the limit; 6 as 1 with several averages per colour: a new average takes
/// the colour of the closest one if that is above p2; 3 each group's own scale of cosines with non-members; 4 evidence.  p1: bonus for the colour before.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn group(g: *const f32, n: usize, rule: i32, p: *const f64, prior: *const f64, live: bool, out: *mut i32) {
    let (g, p, prior, out) = unsafe { (std::slice::from_raw_parts(g, n * n), std::slice::from_raw_parts(p, 4), std::slice::from_raw_parts(prior, 3), std::slice::from_raw_parts_mut(out, n)) };
    let mut size: Vec<f64> = vec![]; let mut norm2: Vec<f64> = vec![]; let mut other: Vec<(f64, f64, f64)> = vec![]; let mut dot: Vec<f64> = vec![]; let mut colour: Vec<i32> = vec![]; let mut member = vec![usize::MAX; n]; let mut enters = vec![true; n];
    let mut s = Scale { near: prior[0] * HOLD, far: prior[1] * HOLD, square: (prior[2] * prior[2] + prior[1] * prior[1]) * HOLD, n: HOLD, m: HOLD };
    for i in 0..n {
        let row = &g[i * n..][..n];
        if live {
            if i >= 2 { s.near += row[i - 2] as f64; s.n += 1.0; }
            if i >= 30 { let k = 8.min(i - 29); let (mut a, mut b) = (0.0, 0.0); for t in 0..k { let c = row[t * (i - 30) / k.max(1)] as f64; a += c; b += c * c; } s.far += a / k as f64; s.square += b / k as f64; s.m += 1.0; }
        }
        let far = s.far / s.m; let var = (s.square / s.m - far * far).max(1e-6); let near = (s.near / s.n).clamp(0.02, 0.98);
        dot.clear(); dot.resize(size.len(), 0.0); for j in 0..i { if enters[j] { dot[member[j]] += row[j] as f64; } }
        let (mut best, mut at) = (f64::MIN, usize::MAX);
        for c in 0..size.len() {
            let cos = dot[c] / norm2[c].max(1e-12).sqrt(); let same = i > 0 && member[i - 1] == c;
            let v = match rule {
                0 => cos - p[0] + if same { p[1] } else { 0.0 },
                1 | 5 | 6 => (cos - far) / var.sqrt() - p[0] + if same { p[1] } else { 0.0 },
                2 => { let t = p[0]; let k = 1.0 + (size[c] - 1.0) * p[2]; cos - t * t / (t * t + (1.0 - t * t) / k).sqrt() + if same { p[1] } else { 0.0 } }
                3 => { let (m, a, b) = other[c]; let w = p[2]; let mean = (far * w + a) / (w + m); let sq = ((var + far * far) * w + b) / (w + m); (cos - mean) / (sq - mean * mean).max(1e-6).sqrt() - p[0] + if same { p[1] } else { 0.0 } }
                _ => {
                    // centres vary by b and rows about them by w, b + w = 1 over 1 / var independent numbers
                    let (b, w) = (near, 1.0 - near); let k = 1.0 + (size[c] - 1.0) * p[2]; let shrink = k * b / (k * b + w); let v = b * w / (k * b + w);
                    let away = 1.0 - 2.0 * shrink * dot[c] / size[c] + shrink * shrink * norm2[c] / (size[c] * size[c]);
                    p[3] * 0.5 / var * (-(w + v).ln() - away / (w + v) + 1.0) - p[0] + if same { p[1] } else { 0.0 }
                }
            };
            if v > best { (best, at) = (v, c); }
        }
        let new = at == usize::MAX || best < 0.0;
        if new { let c = if rule == 6 && at != usize::MAX && best + p[0] >= p[2] { colour[at] } else { colour.iter().max().map_or(0, |c| c + 1) }; colour.push(c); at = size.len(); size.push(0.0); norm2.push(0.0); dot.push(0.0); other.push((0.0, 0.0, 0.0)); }
        for c in 0..size.len() { if c != at { let v = dot[c] / norm2[c].max(1e-12).sqrt(); other[c].0 += 1.0; other[c].1 += v; other[c].2 += v * v; } }
        enters[i] = new || rule != 5 || best >= p[2]; if enters[i] { norm2[at] += 2.0 * dot[at] + 1.0; size[at] += 1.0; } member[i] = at; out[i] = colour[at];
    }
}

/// Correlation of "same class" and "same colour" over pairs of rows `gap` or more apart; class -1 is left out. NaN with too few pairs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn recognised(class: *const i32, colour: *const i32, n: usize, gap: usize) -> f64 {
    let (c, h) = unsafe { (std::slice::from_raw_parts(class, n), std::slice::from_raw_parts(colour, n)) };
    let at: Vec<usize> = (0..n).filter(|&i| c[i] >= 0).collect(); let mut t = [0f64; 4];
    for (k, &i) in at.iter().enumerate() { for &j in &at[..k] { if i - j >= gap { t[(c[i] == c[j]) as usize * 2 + (h[i] == h[j]) as usize] += 1.0; } } }
    let (a, b, x, y) = (t[0] + t[1], t[2] + t[3], t[0] + t[2], t[1] + t[3]);
    if a < 100.0 || b < 100.0 { f64::NAN } else if x * y == 0.0 { 0.0 } else { (t[3] * t[0] - t[1] * t[2]) / (a * b * x * y).sqrt() }
}
