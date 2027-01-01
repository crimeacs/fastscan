//! Pair local spectral peaks and vote on the recording and time offset.
//! The OSZ2 file format fixes the reference parameters. Query windows
//! overlap in four phases and probe adjacent time and frequency bins.
use super::catalogue::Track;
use realfft::RealFftPlanner;
use std::f32::consts::TAU;
#[derive(Clone, Debug)]
struct Cfg {
    pub rate: usize,
    pub win: usize,
    pub hop: usize, // samples; win <= 1024
    pub fmin: usize,
    pub fmax: usize, // Hz
    pub zmin: f32,   // peaks of the local contrast instead of the loudness
    pub near_t: usize,
    pub near_f: usize,
    pub dens: usize,
    pub dens_q: usize, // peaks per second and band, catalogue and query
    pub bands: usize,
    pub fan: usize,
    pub fan_q: usize,
    pub shifts: usize, // query read at this many positions within one hop
}
impl Cfg {
    fn frames(&self) -> f32 {
        self.rate as f32 / self.hop as f32
    }
}
const CONFIG: Cfg = Cfg {
    rate: 8000,
    win: 1024,
    hop: 256,
    fmin: 24,
    fmax: 4000,
    zmin: 0.5,
    near_t: 3,
    near_f: 8,
    dens: 14,
    dens_q: 28,
    bands: 4,
    fan: 3,
    fan_q: 10,
    shifts: 4,
};
pub fn fingerprint(x: &[f32]) -> Vec<(u32, u32)> {
    keys(&peaks(x, &CONFIG, CONFIG.dens), CONFIG.fan)
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 16];
    let (x, y) = (a.chunks_exact(16), b.chunks_exact(16));
    let tail: f32 = x
        .remainder()
        .iter()
        .zip(y.remainder())
        .map(|(p, q)| p * q)
        .sum();
    for (p, q) in x.zip(y) {
        for i in 0..16 {
            s[i] = p[i].mul_add(q[i], s[i]);
        }
    }
    s.iter().sum::<f32>() + tail
}

/// Windowed-sinc resampling; `zeros` crossings on each side.
pub fn resample(x: &[f32], from: f64, to: f64, zeros: f64) -> Vec<f32> {
    if (from - to).abs() < 1e-9 {
        return x.to_vec();
    }
    const P: usize = 256;
    let step = from / to;
    let cut = (1.0 / step).min(1.0) * 0.95;
    let half = (zeros / cut).ceil() as usize;
    let pi = std::f64::consts::PI;
    let mut h = vec![0f32; (P + 1) * 2 * half];
    for p in 0..=P {
        for k in 0..2 * half {
            let d = k as f64 - half as f64 + 1.0 - p as f64 / P as f64;
            let a = pi * d * cut;
            h[p * 2 * half + k] = ((if a.abs() < 1e-9 { 1.0 } else { a.sin() / a })
                * (0.5 + 0.5 * (pi * (d / half as f64).clamp(-1.0, 1.0)).cos())
                * cut) as f32;
        }
    }
    let mut pad = vec![0f32; half];
    pad.extend_from_slice(x);
    pad.resize(x.len() + 2 * half + 1, 0.0);
    (0..(x.len() as f64 / step) as usize)
        .map(|i| {
            let at = i as f64 * step;
            let n = at as usize;
            let p = ((at - n as f64) * P as f64).round() as usize;
            dot(
                &pad[n + 1..n + 1 + 2 * half],
                &h[p * 2 * half..(p + 1) * 2 * half],
            )
        })
        .collect()
}

/// mean over 2h+1 cells along each row (edges: mean of what is there)
fn box_rows(s: &mut [f32], w: usize, h: usize) {
    let mut c = vec![0f32; w + 1];
    for r in s.chunks_exact_mut(w) {
        for i in 0..w {
            c[i + 1] = c[i] + r[i];
        }
        for i in 0..w {
            let (a, b) = (i.saturating_sub(h), (i + h + 1).min(w));
            r[i] = (c[b] - c[a]) / (b - a) as f32;
        }
    }
}
/// the same along the columns
fn box_cols(s: &mut [f32], w: usize, h: usize) {
    let n = s.len() / w;
    let src = s.to_vec();
    let mut sum = vec![0f32; w];
    for t in 0..h.min(n) {
        for (a, b) in sum.iter_mut().zip(&src[t * w..(t + 1) * w]) {
            *a += b;
        }
    }
    for t in 0..n {
        if t + h < n {
            for (a, b) in sum.iter_mut().zip(&src[(t + h) * w..(t + h + 1) * w]) {
                *a += b;
            }
        }
        if t > h {
            for (a, b) in sum.iter_mut().zip(&src[(t - h - 1) * w..(t - h) * w]) {
                *a -= b;
            }
        }
        let k = 1.0 / ((t + h + 1).min(n) - t.saturating_sub(h)) as f32;
        for (o, a) in s[t * w..(t + 1) * w].iter_mut().zip(&sum) {
            *o = a * k;
        }
    }
}
fn log2(x: f32) -> f32 {
    let b = x.to_bits();
    let e = ((b >> 23) as i32 - 127) as f32;
    let m = f32::from_bits((b & 0x7f_ffff) | 0x3f80_0000);
    e + ((-0.33582878 * m + 2.0) * m - 1.658_710_2)
}

/// Loudest-in-the-neighbourhood points as (frame, bin), in time order, from sound at c.rate.
fn peaks(x: &[f32], c: &Cfg, dens: usize) -> Vec<(u32, u16)> {
    if x.len() < c.win {
        return vec![];
    }
    let hz = |f: usize| f * c.win / c.rate;
    let (lo, hi) = (hz(c.fmin).max(1), hz(c.fmax).min(c.win / 2));
    let w = hi - lo;
    let n = (x.len() - c.win) / c.hop + 1;
    let fft = RealFftPlanner::<f32>::new().plan_fft_forward(c.win);
    let (mut b, mut o, mut sc) = (
        fft.make_input_vec(),
        fft.make_output_vec(),
        fft.make_scratch_vec(),
    );
    let win: Vec<f32> = (0..c.win)
        .map(|i| 0.5 - 0.5 * (TAU * i as f32 / c.win as f32).cos())
        .collect();
    let mut s = vec![0f32; n * w];
    for t in 0..n {
        for ((a, v), g) in b.iter_mut().zip(&x[t * c.hop..]).zip(&win) {
            *a = v * g;
        }
        fft.process_with_scratch(&mut b, &mut o, &mut sc).unwrap();
        for (a, z) in s[t * w..(t + 1) * w].iter_mut().zip(&o[lo..hi]) {
            *a = z.re * z.re + z.im * z.im;
        }
    }
    // Normalize against local background energy before peak selection.
    let floor = {
        let top = s.iter().fold(0f32, |a, &v| a.max(v));
        let eps = top * 1e-8 + 1e-12;
        for v in &mut s {
            *v = log2(*v + eps);
        }
        box_rows(&mut s, w, 1);
        box_cols(&mut s, w, 1);
        let mut bg = s.clone();
        for _ in 0..2 {
            box_rows(&mut bg, w, 9);
            box_cols(&mut bg, w, 18);
        }
        for (v, g) in s.iter_mut().zip(&bg) {
            *v -= g;
        }
        let mut e: Vec<f32> = s.iter().map(|v| v * v).collect();
        for _ in 0..2 {
            box_rows(&mut e, w, 7);
            box_cols(&mut e, w, 14);
        }
        for (v, g) in s.iter_mut().zip(&e) {
            *v /= (*g + 0.06).sqrt();
        }
        c.zmin
    };
    // maximum over 2 near_f + 1 bins, by doubling
    let k = c.near_f;
    let mut m = vec![f32::MIN; n * w];
    let mut r = vec![f32::MIN; w + 4 * k + 2];
    for t in 0..n {
        r.fill(f32::MIN);
        r[k..k + w].copy_from_slice(&s[t * w..(t + 1) * w]);
        let mut len = 1;
        while len < 2 * k + 1 {
            let d = len.min(2 * k + 1 - len);
            let (a, l) = (r.clone(), r.len() - d);
            for (i, v) in r[..l].iter_mut().enumerate() {
                *v = v.max(a[i + d]);
            }
            len += d;
        }
        m[t * w..(t + 1) * w].copy_from_slice(&r[..w]);
    }
    let edge = [520, 1050, 2000].map(hz);
    let mut band: Vec<Vec<(u32, u16, f32)>> = vec![vec![]; c.bands];
    for t in 0..n {
        for f in 0..w {
            let v = s[t * w + f];
            if v < m[t * w + f] || v <= floor {
                continue;
            }
            if (t.saturating_sub(c.near_t)..(t + c.near_t + 1).min(n)).all(|u| m[u * w + f] <= v) {
                let g = f + lo;
                band[edge.iter().filter(|&&e| g >= e).count()].push((t as u32, g as u16, v));
            }
        }
    }
    let r = (c.frames() / 2.0) as u32;
    let mut keep = vec![];
    for b in &band {
        let (mut lo, mut hi) = (0, 0);
        for &(t, f, v) in b {
            while b[lo].0 + r < t {
                lo += 1;
            }
            while hi < b.len() && b[hi].0 <= t + r {
                hi += 1;
            }
            if b[lo..hi].iter().filter(|q| q.2 > v).count() < dens {
                keep.push((t, f));
            }
        }
    }
    keep.sort_unstable();
    keep
}

/// Keys as (key, frame of the first peak). A key holds bin 1, the bin difference and the time difference.
fn keys(pk: &[(u32, u16)], fan: usize) -> Vec<(u32, u32)> {
    let mut out = Vec::with_capacity(pk.len() * fan);
    for (i, &(t, f)) in pk.iter().enumerate() {
        let mut n = 0;
        for &(u, g) in &pk[i + 1..] {
            let (dt, df) = (u - t, g as i32 - f as i32);
            if dt > 63 || n == fan {
                break;
            }
            if dt < 2 || df.abs() > 63 {
                continue;
            }
            out.push(((f as u32) << 13 | ((df + 64) as u32) << 6 | dt, t));
            n += 1;
        }
    }
    out
}

pub struct Songs {
    cfg: Cfg,
    start: Vec<u32>,
    posts: Vec<(u32, u32)>,
    weight: Vec<f32>,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Best {
    pub track: usize,
    pub at: f32,
    pub score: f32,
    pub second: f32,
}

impl Songs {
    pub fn new(all: &[Track]) -> Self {
        let cfg = CONFIG;
        let mut start = vec![0u32; (1 << 22) + 1];
        for t in all {
            for k in &t.keys {
                start[k.0 as usize + 1] += 1;
            }
        }
        for i in 0..1 << 22 {
            start[i + 1] += start[i];
        }
        let (mut fill, mut posts) = (start.clone(), vec![(0, 0); start[1 << 22] as usize]);
        for (i, t) in all.iter().enumerate() {
            for &(k, at) in &t.keys {
                let c = &mut fill[k as usize];
                posts[*c as usize] = (i as u32, at);
                *c += 1;
            }
        }
        let n = all.len();
        // Rare keys carry more evidence than common ones.
        let weight = (0..4096)
            .map(|d| (1.0 + ((n + 1) as f32 / (d + 1) as f32).ln()).max(0.2))
            .collect();
        Songs {
            cfg,
            start,
            posts,
            weight,
        }
    }
    /// x at cfg.rate
    fn find(&self, x: &[f32]) -> Best {
        let c = &self.cfg;
        let mut q: Vec<(u32, u32)> = vec![];
        for s in 0..c.shifts {
            let from = s * c.hop / c.shifts;
            if from < x.len() {
                q.extend(keys(&peaks(&x[from..], c, c.dens_q), c.fan_q));
            }
        }
        // Include keys one time or frequency bin away.
        {
            let base = q.len();
            for i in 0..base {
                let (k, t) = q[i];
                let (df, dt) = (k >> 6 & 127, k & 63);
                if dt > 1 {
                    q.push((k - 1, t));
                }
                if dt < 63 {
                    q.push((k + 1, t));
                }
                if df > 1 {
                    q.push((k - 64, t));
                }
                if df < 127 {
                    q.push((k + 64, t));
                }
            }
        }
        q.sort_unstable();
        q.dedup();
        // Packed vote: 20 bits of track ID, 22 of signed offset and 22 of key.
        const ZERO: u64 = 1 << 20;
        let mut v: Vec<u64> = Vec::with_capacity(q.len() * 8);
        for &(k, t) in &q {
            for &(tr, at) in
                &self.posts[self.start[k as usize] as usize..self.start[k as usize + 1] as usize]
            {
                v.push((tr as u64) << 44 | (ZERO + at as u64 - t as u64) << 22 | k as u64);
            }
        }
        v.sort_unstable();
        v.dedup();
        let mut runs: Vec<(u64, f32)> = vec![];
        for x in v {
            let k = (x & 0x3f_ffff) as usize;
            let w = self.weight[((self.start[k + 1] - self.start[k]) as usize).min(4095)];
            match runs.last_mut() {
                Some(r) if r.0 == x >> 22 => r.1 += w,
                _ => runs.push((x >> 22, w)),
            }
        }
        let mut b = Best {
            track: usize::MAX,
            ..Default::default()
        };
        for i in 0..runs.len() {
            let two = if i + 1 < runs.len() && runs[i + 1].0 == runs[i].0 + 1 {
                runs[i + 1].1
            } else {
                0.0
            };
            let (tr, s) = ((runs[i].0 >> 22) as usize, runs[i].1 + two);
            if s > b.score {
                if tr != b.track {
                    b.second = b.score;
                }
                b.track = tr;
                b.score = s;
                b.at = ((runs[i].0 & 0x3f_ffff) as f32 - ZERO as f32) / c.frames();
            } else if tr != b.track && s > b.second {
                b.second = s;
            }
        }
        b
    }
    pub fn identify(&self, x: &[f32], rate: u32) -> Option<Best> {
        let h = if rate == 8000 {
            self.find(x)
        } else {
            self.find(&resample(x, rate as f64, 8000., 16.))
        };
        // Short queries get a stricter cutoff. Decline near-ties between recordings.
        let floor = if x.len() < rate as usize * 9 {
            150.
        } else {
            125.
        };
        (h.score > floor && h.score > 1.15 * h.second).then_some(h)
    }
}
