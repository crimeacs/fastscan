//! `encode::Dense` for Python.
use fastscan::encode::{Dense, mean};
/// # Safety
/// `x` holds `n * d` floats and `out` has room for `n * 256` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dense(x: *const f32, n: usize, d: usize, centred: bool, out: *mut u8) {
    let (x, out) = unsafe { (std::slice::from_raw_parts(x, n * d), std::slice::from_raw_parts_mut(out, n * 256)) };
    let code = if centred { Dense::centred(mean(x, d)) } else { Dense::new(d) };
    out.copy_from_slice(code.rows(x, 4).as_flattened());
}

/// Live colours by links: each row takes the colour of its most similar earlier rows, or a new one. `near` holds `k` earlier rows for each
/// row, most similar first, with -1 for none. A vote weighs `sim - least`; the colour of the row before counts `1 + stay` times.
/// # Safety
/// `near`, `sim` hold `n * k` values, `out` has room for `n`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn by_links(near: *const i32, sim: *const f32, n: usize, k: usize, votes: usize, least: f32, stay: f32, out: *mut i32) {
    let (near, sim, out) = unsafe { (std::slice::from_raw_parts(near, n * k), std::slice::from_raw_parts(sim, n * k), std::slice::from_raw_parts_mut(out, n)) };
    let mut colours = 0i32; let mut score: Vec<f32> = vec![];
    for i in 0..n {
        score.clear(); score.resize(colours as usize, 0.0);
        for (&j, &s) in near[i * k..][..votes.min(k)].iter().zip(&sim[i * k..]) { if j >= 0 && s >= least { score[out[j as usize] as usize] += s - least + 1e-4; } }
        if i > 0 { score[out[i - 1] as usize] *= 1.0 + stay; }
        out[i] = match score.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)) { Some((c, &s)) if s > 0.0 => c as i32, _ => { colours += 1; colours - 1 } };
    }
}

/// Live colours by running averages: the closest average within `least`, or a new colour. `rate` 0 is the plain mean of all members, else the
/// weight of the newest. The colour of the row before gets `stay` more similarity.
/// # Safety
/// `x` holds `n * d` floats of unit length per row, `out` has room for `n`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn by_means(x: *const f32, n: usize, d: usize, least: f32, stay: f32, rate: f32, out: *mut i32) {
    let (x, out) = unsafe { (std::slice::from_raw_parts(x, n * d), std::slice::from_raw_parts_mut(out, n)) };
    let mut sums: Vec<Vec<f32>> = vec![]; let mut size: Vec<f32> = vec![];
    for i in 0..n {
        let v = &x[i * d..][..d]; let (mut best, mut at) = (f32::MIN, usize::MAX);
        for (c, s) in sums.iter().enumerate() {
            let mut dot = [0f32; 16]; for (a, b) in s.chunks_exact(16).zip(v.chunks_exact(16)) { for t in 0..16 { dot[t] += a[t] * b[t]; } }
            let rest: f32 = s.chunks_exact(16).remainder().iter().zip(v.chunks_exact(16).remainder()).map(|(a, b)| a * b).sum();
            let sim = (dot.iter().sum::<f32>() + rest) / size[c] + if i > 0 && out[i - 1] as usize == c { stay } else { 0.0 };
            if sim > best { (best, at) = (sim, c); }
        }
        if at == usize::MAX || best < least { at = sums.len(); sums.push(v.to_vec()); size.push(1.0); }
        else { let s = &mut sums[at]; let r = rate; for (a, b) in s.iter_mut().zip(v) { *a = if r == 0.0 { *a + b } else { *a * (1.0 - r) + b * r }; } size[at] = s.iter().map(|a| a * a).sum::<f32>().sqrt().max(1e-9); }
        out[i] = at as i32;
    }
}

/// The `k` most similar earlier rows of each row, by fastscan's live index (`exact` false) or by comparing all, at similarity `least` or more.
/// # Safety
/// `rows` holds `n * 256` bytes, `near` and `sim` have room for `n * k`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn earlier(rows: *const u8, n: usize, k: usize, least: f64, exact: bool, near: *mut i32, sim: *mut f32) {
    let (rows, near, sim) = unsafe { (std::slice::from_raw_parts(rows, n * 256).as_chunks::<256>().0, std::slice::from_raw_parts_mut(near, n * k), std::slice::from_raw_parts_mut(sim, n * k)) };
    let mut index = fastscan::alike::Index::with_params(least, 160.0); near.fill(-1); sim.fill(0.0);
    for (i, r) in rows.iter().enumerate() {
        let mut found: Vec<(u32, f32)> = if exact { rows[..i].iter().enumerate().map(|(j, q)| { let b = fastscan::simd::shared(r, q) as f32; (j as u32, b / (320.0 - b)) }).filter(|x| x.1 as f64 >= least).collect() } else { index.query(r, least) };
        found.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(b.0.cmp(&a.0)));
        for (t, (j, s)) in found.into_iter().take(k).enumerate() { near[i * k + t] = j as i32; sim[i * k + t] = s; }
        if !exact { index.insert(r); }
    }
}
