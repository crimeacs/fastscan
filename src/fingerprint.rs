//! Fingerprints: spectrogram, resize, 2-D Haar transform, MAD scaling, top-K signs.
//!
//! The original repeats the whole transform for its MAD pass and resizes every overlapping window.
//! Here the transform runs once and each spectrogram column is resized once.

use crate::par;
use crate::starts::Starts;

#[derive(Clone, Copy)]
pub struct Params {
    pub rate: f64,
    pub min_freq: f64,
    pub max_freq: f64,
    pub window: f64,
    pub lag: f64,
    pub length: usize,
    /// Where pieces start, in frames of `lag` seconds.
    pub starts: Starts,
    pub keep: usize,
    pub rows: usize,
    pub threads: usize,
}

/// Power spectra resized to `rows` bands: `out[frame * rows + band]`.
fn bands(x: &[f32], p: &Params) -> Vec<f32> {
    let size = (p.rate * p.window) as usize;
    let hop = size - (p.rate * (p.window - p.lag)) as usize;
    let frames = if x.len() < size { 0 } else { (x.len() - size) / hop + 1 };
    let freqs: Vec<usize> = (0..=size / 2)
        .filter(|&k| { let f = k as f64 * p.rate / size as f64; f >= p.min_freq && f <= p.max_freq })
        .collect();
    let m = freqs.len();
    let turn = std::f64::consts::TAU / size as f64;
    let taper: Vec<f64> = (0..size).map(|n| 0.5 - 0.5 * (turn * n as f64).cos()).collect();
    // Real DFT by its even and odd halves. Sizes are 100 to 600, where this vectorizes well.
    let half = size / 2 + 1;
    let mut cosine = vec![0f64; half * m];
    let mut sine = vec![0f64; half * m];
    for n in 0..half {
        for (c, &k) in freqs.iter().enumerate() {
            let angle = turn * ((n * k) % size) as f64;
            cosine[n * m + c] = angle.cos();
            sine[n * m + c] = angle.sin();
        }
    }
    let resize = triangle(m, p.rows);
    let mut out = vec![0f32; frames * p.rows];
    par::rows(&mut out, p.rows, p.threads, |first, rows| {
        let mut w = vec![0f64; size];
        let (mut re, mut im, mut power) = (vec![0f64; m], vec![0f64; m], vec![0f32; m]);
        for (r, row) in rows.chunks_exact_mut(p.rows).enumerate() {
            let at = (first + r) * hop;
            let frame = &x[at..at + size];
            let mean = frame.iter().map(|&v| v as f64).sum::<f64>() / size as f64;
            for n in 0..size {
                w[n] = (frame[n] as f64 - mean) * taper[n];
            }
            re.fill(0.0);
            im.fill(0.0);
            for n in 0..half {
                let paired = n != 0 && 2 * n != size;
                let (even, odd) = if paired { (w[n] + w[size - n], w[n] - w[size - n]) } else { (w[n], 0.0) };
                let (cs, sn) = (&cosine[n * m..(n + 1) * m], &sine[n * m..(n + 1) * m]);
                for c in 0..m {
                    re[c] += even * cs[c];
                    im[c] += odd * sn[c];
                }
            }
            for c in 0..m {
                let single = freqs[c] == 0 || 2 * freqs[c] == size;
                let both = if single { 1.0 } else { 2.0 };
                power[c] = (both * (re[c] * re[c] + im[c] * im[c])) as f32;
            }
            for (band, (start, weights)) in resize.iter().enumerate() {
                row[band] = weights.iter().zip(&power[*start..]).map(|(a, &b)| a * b as f64).sum::<f64>() as f32;
            }
        }
    });
    out
}

/// Pillow's antialiased bilinear filter, from `from` samples to `to`.
fn triangle(from: usize, to: usize) -> Vec<(usize, Vec<f64>)> {
    if from == to {
        return (0..to).map(|i| (i, vec![1.0])).collect();
    }
    let scale = from as f64 / to as f64;
    let support = scale.max(1.0);
    (0..to)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let start = (center - support + 0.5).max(0.0) as usize;
            let end = ((center + support + 0.5) as usize).min(from);
            let raw: Vec<f64> = (start..end)
                .map(|x| (1.0 - ((x as f64 - center + 0.5) / support).abs()).max(0.0))
                .collect();
            let total: f64 = raw.iter().sum();
            (start, raw.iter().map(|w| w / total).collect())
        })
        .collect()
}

/// In-place 2-D Haar transform with PyWavelets' layout. The scratch has the image's size.
fn haar(image: &mut [f32], scratch: &mut [f32], rows: usize, cols: usize) {
    let (mut h, mut w) = (rows, cols);
    while h > 1 && w > 1 {
        let (hh, hw) = (h / 2, w / 2);
        for r in 0..hh {
            let top = &image[2 * r * cols..2 * r * cols + w];
            let bottom = &image[(2 * r + 1) * cols..(2 * r + 1) * cols + w];
            for c in 0..hw {
                let (a, b, d, e) = (top[2 * c], top[2 * c + 1], bottom[2 * c], bottom[2 * c + 1]);
                let (s, t, u, v) = (a + b, d + e, a - b, d - e);
                scratch[r * w + c] = 0.5 * (s + t);
                scratch[r * w + hw + c] = 0.5 * (u + v);
                scratch[(hh + r) * w + c] = 0.5 * (s - t);
                scratch[(hh + r) * w + hw + c] = 0.5 * (u - v);
            }
        }
        for r in 0..h {
            image[r * cols..r * cols + w].copy_from_slice(&scratch[r * w..(r + 1) * w]);
        }
        (h, w) = (hh, hw);
    }
}

fn median(values: &mut [f32]) -> f64 {
    let mid = values.len() / 2;
    let (below, &mut upper, _) = values.select_nth_unstable_by(mid, f32::total_cmp);
    if below.len() == mid && values.len().is_multiple_of(2) {
        let lower = values[..mid].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        (lower as f64 + upper as f64) / 2.0
    } else {
        upper as f64
    }
}

/// Packed fingerprints (`rows * length / 4` bytes each) of one gap-free trace.
pub fn fingerprints(x: &[f32], p: &Params) -> Vec<u8> {
    assert!(p.rows.is_power_of_two() && p.length.is_power_of_two());
    let bands = bands(x, p);
    let frames = bands.len() / p.rows;
    if frames < p.length {
        return Vec::new();
    }
    let count = p.starts.count(frames, p.length);
    let size = p.rows * p.length;
    let mut images = vec![0f32; count * size];
    par::rows(&mut images, size, p.threads, |first, rows| {
        let mut scratch = vec![0f32; size];
        for (r, image) in rows.chunks_exact_mut(size).enumerate() {
            let start = p.starts.at(first + r);
            for col in 0..p.length {
                let band = &bands[(start + col) * p.rows..(start + col + 1) * p.rows];
                for row in 0..p.rows {
                    image[row * p.length + col] = band[row];
                }
            }
            // Scale first: raw powers of f32 counts can overflow once squared.
            let peak = image.iter().fold(0f32, |a, &b| a.max(b));
            if peak > 0.0 {
                image.iter_mut().for_each(|v| *v /= peak);
            }
            haar(image, &mut scratch, p.rows, p.length);
            let norm = image.iter().map(|&v| v as f64 * v as f64).sum::<f64>().sqrt();
            if norm > 0.0 {
                image.iter_mut().for_each(|v| *v = (*v as f64 / norm) as f32);
            }
        }
    });
    // Gather several columns per pass, since each touches every image.
    const GROUP: usize = 16;
    let stats: Vec<(f64, f64)> = par::jobs(size.div_ceil(GROUP), p.threads, || vec![0f32; GROUP * count], |columns, g| {
        let from = g * GROUP;
        let width = GROUP.min(size - from);
        for i in 0..count {
            for c in 0..width {
                columns[c * count + i] = images[i * size + from + c];
            }
        }
        (0..width)
            .map(|c| {
                let column = &mut columns[c * count..(c + 1) * count];
                let center = median(column);
                column.iter_mut().for_each(|v| *v = (*v as f64 - center).abs() as f32);
                (center, median(column))
            })
            .collect::<Vec<_>>()
    }).into_iter().flatten().collect();
    let bytes = size / 4;
    let mut out = vec![0u8; count * bytes];
    par::rows(&mut out, bytes, p.threads, |first, rows| {
        let mut z = vec![0f32; size];
        let mut order = vec![0u64; size];
        for (r, row) in rows.chunks_exact_mut(bytes).enumerate() {
            let image = &images[(first + r) * size..(first + r + 1) * size];
            for c in 0..size {
                z[c] = ((image[c] as f64 - stats[c].0) / stats[c].1) as f32;
                // Magnitude bits order like the magnitudes. The index rides along below them.
                order[c] = ((z[c].abs().to_bits() as u64) << 32) | c as u64;
            }
            let cut = size - p.keep.min(size);
            if cut > 0 {
                order.select_nth_unstable(cut);
            }
            for &entry in &order[cut..] {
                let c = entry as u32 as usize;
                let bit = if z[c] > 0.0 { c } else if z[c] < 0.0 { c + size } else { continue };
                row[bit / 8] |= 128 >> (bit % 8);
            }
        }
    });
    out
}
