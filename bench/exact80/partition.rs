// Adaptive exact subset probes. Each level partitions the complete 2048-bit universe.
// The larger row probes k rare cells. Partners need index only the compatible levels.
fn level(m: usize) -> usize {
    let k = 2 * m / 9 + 1;
    let target = (k * factor()).div_ceil(100);
    target.max(k).div_ceil(4) * 4
}
fn factor() -> usize {
    option_env!("PART_FACTOR").unwrap_or("140").parse().unwrap()
}
fn digest(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
fn cells(bits: &[u16], p: usize, values: &mut Vec<u64>) {
    values.clear();
    values.extend((0..p).map(|i| ((p as u64) << 16) | i as u64));
    for &t in bits {
        let j = t as usize * p / 2048;
        values[j] = values[j]
            .wrapping_mul(0x9e3779b97f4a7c15)
            .wrapping_add(t as u64 + 1);
    }
    for x in values {
        *x = digest(*x);
    }
}
fn partition(rows: &[Row], sizes: &[usize]) -> Vec<Vec<Vec<Entry>>> {
    let mut levels = vec![vec![]; 2049];
    let mut active = [false; 2049];
    for &m in sizes {
        active[m] = true;
    }
    for m in 1..=2048 {
        if !active[m] {
            continue;
        }
        let l = level(m);
        for v in &mut levels[(4 * m).div_ceil(5)..=m] {
            if v.last() != Some(&l) {
                v.push(l);
            }
        }
    }
    let mut sketch = vec![0u16; 1 << 21];
    let mut keys = Vec::new();
    for r in rows.iter().step_by(16) {
        let bits = tokens(r);
        for &l in &levels[bits.len()] {
            cells(&bits, l, &mut keys);
            for &h in &keys {
                let c = &mut sketch[(h >> 43) as usize];
                *c = c.saturating_add(1);
            }
        }
    }
    par::jobs(
        T,
        T,
        || (),
        |_, worker| {
            let mut lists: Vec<Vec<Entry>> = (0..B)
                .map(|_| Vec::with_capacity(rows.len() * 28 / T / B))
                .collect();
            let mut keys = Vec::new();
            for i in worker * rows.len() / T..(worker + 1) * rows.len() / T {
                let m = sizes[i];
                if m == 0 {
                    continue;
                }
                let bits = tokens(&rows[i]);
                for &l in &levels[m] {
                    cells(&bits, l, &mut keys);
                    let k = if l == level(m) { 2 * m / 9 + 1 } else { 0 };
                    if k > 0 && k < l {
                        keys.select_nth_unstable_by_key(k, |&h| sketch[(h >> 43) as usize]);
                    }
                    for (j, &h) in keys.iter().enumerate() {
                        lists[(h >> 55) as usize].push(Entry {
                            slot: (h >> 39) as u16,
                            low: h as u32 & 0xff000000 | (((j < k) as u32) << 23) | i as u32,
                        });
                    }
                }
            }
            lists
        },
    )
}
