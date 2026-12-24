//! Exact all-pairs scan and candidate checks. The ground truth, and the exact baseline.

/// Set bits common to two 256-byte fingerprints.
#[inline(always)]
pub fn shared(a: &[u8], b: &[u8]) -> u32 { part(a, b, 0) + part(a, b, 128) }

/// The same for 128 bytes.
#[inline(always)]
pub fn part(a: &[u8], b: &[u8], from: usize) -> u32 {
    let (a, b) = (&a[from..from + 128], &b[from..from + 128]);
    #[cfg(target_arch = "aarch64")]
    return neon(a, b);
    #[cfg(not(target_arch = "aarch64"))]
    portable(a, b)
}

/// On any processor. The compiler uses the instructions that the target has.
#[allow(dead_code)]
#[inline(always)]
fn portable(a: &[u8], b: &[u8]) -> u32 {
    let word = |bytes: &[u8]| u64::from_ne_bytes(bytes.try_into().unwrap());
    a.chunks_exact(8).zip(b.chunks_exact(8)).map(|(a, b)| (word(a) & word(b)).count_ones()).sum()
}

/// Each byte lane sums at most 8 * 8 = 64.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn neon(a: &[u8], b: &[u8]) -> u32 {
    use std::arch::aarch64::*;
    assert!(a.len() == 128 && b.len() == 128);
    // SAFETY: both slices hold 128 bytes, and NEON is always present on aarch64.
    unsafe {
        let one = |k: usize| vcntq_u8(vandq_u8(vld1q_u8(a.as_ptr().add(16 * k)), vld1q_u8(b.as_ptr().add(16 * k))));
        let l = vaddq_u8(vaddq_u8(one(0), one(1)), vaddq_u8(one(2), one(3)));
        let r = vaddq_u8(vaddq_u8(one(4), one(5)), vaddq_u8(one(6), one(7)));
        vaddlvq_u8(vaddq_u8(l, r)) as u32
    }
}

/// Every pair `i + near <= j` sharing at least `least` bits, as `(i, j, shared)`. Stops a pair
/// after half the bits when the rest cannot reach `least`. Tiled so queries stay in L1.
/// Only every `every`-th block of 256 `i`s is scanned, to sample the truth of large sets.
pub fn pairs(data: &[u8], least: u32, near: usize, threads: usize, every: usize) -> (Vec<Vec<(u32, u32, u32)>>, u64) {
    let count = data.len() / 256;
    let row = |i: usize| &data[i * 256..i * 256 + 256];
    let ones: Vec<u32> = (0..count).map(|i| part(row(i), row(i), 128)).collect();
    const SIDE: usize = 256; // 64 KB of queries
    let blocks = count.div_ceil(SIDE);
    let found = crate::par::jobs(blocks, threads, || (), |_, b| {
        let (mut out, mut full) = (Vec::new(), 0u64);
        if b % every != 0 { return (out, full) }
        for c in b..blocks {
            for j in c * SIDE..((c + 1) * SIDE).min(count) {
                for i in b * SIDE..((b + 1) * SIDE).min((j + 1).saturating_sub(near)) {
                    let half = part(row(i), row(j), 0);
                    if half + ones[i].min(ones[j]) >= least {
                        full += 1;
                        let all = half + part(row(i), row(j), 128);
                        if all >= least { out.push((i as u32, j as u32, all)) }
                    }
                }
            }
        }
        (out, full)
    });
    let full = found.iter().map(|f| f.1).sum();
    (found.into_iter().map(|f| f.0).collect(), full)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_kernels_and_a_slow_count_agree() {
        let mut state = 1u64;
        let mut byte = || { state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (state >> 40) as u8 };
        for round in 0..200 {
            let mut row = || -> Vec<u8> { (0..256).map(|_| match round { 0 => 0, 1 => 255, _ => byte() & byte() }).collect() };
            let (a, b) = (row(), row());
            let slow = |from: usize| (from * 8..(from + 128) * 8).filter(|bit| a[bit / 8] & b[bit / 8] & 1 << (bit % 8) != 0).count() as u32;
            for from in [0, 128] {
                assert_eq!(part(&a, &b, from), slow(from));
                assert_eq!(portable(&a[from..from + 128], &b[from..from + 128]), slow(from));
            }
            assert_eq!(shared(&a, &b), slow(0) + slow(128));
        }
    }
}
