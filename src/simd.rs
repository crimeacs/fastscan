//! The few kernels where NEON pays, each with a portable twin that gives the same result.

/// Lanes of a sketch.
pub const LANES: usize = 128;

/// Set bits common to two rows.
#[inline(always)]
pub fn shared(a: &[u8; 256], b: &[u8; 256]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: all 16 loads stay inside the arrays, and NEON is always present on aarch64.
    unsafe {
        use std::arch::aarch64::*;
        let one = |k: usize| vcntq_u8(vandq_u8(vld1q_u8(a.as_ptr().add(16 * k)), vld1q_u8(b.as_ptr().add(16 * k))));
        // Byte lanes reach at most 8 * 8 = 64 per half, so 128 in total.
        let four = |k: usize| vaddq_u8(vaddq_u8(one(k), one(k + 1)), vaddq_u8(one(k + 2), one(k + 3)));
        vaddlvq_u8(vaddq_u8(vaddq_u8(four(0), four(4)), vaddq_u8(four(8), four(12)))) as u32
    }
    #[cfg(not(target_arch = "aarch64"))]
    a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0).map(|(a, b)| (u64::from_ne_bytes(*a) & u64::from_ne_bytes(*b)).count_ones()).sum()
}

/// Bit `BIT` of every lane.
#[inline(always)]
fn plane<const BIT: usize>(lanes: &[u8; LANES]) -> u128 {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: all eight loads stay inside the array, and u128 and uint8x16_t have equal size.
    unsafe {
        use std::arch::aarch64::*;
        let weight = vreinterpretq_u8_u64(vdupq_n_u64(0x8040201008040201));
        let one = |k: usize| vandq_u8(vtstq_u8(vld1q_u8(lanes.as_ptr().add(16 * k)), vdupq_n_u8(1 << BIT)), weight);
        let two = |k: usize| vpaddq_u8(one(k), one(k + 1));
        std::mem::transmute(vpaddq_u8(vpaddq_u8(two(0), two(2)), vpaddq_u8(two(4), two(6))))
    }
    #[cfg(not(target_arch = "aarch64"))]
    lanes.iter().enumerate().fold(0, |bits, (k, lane)| bits | ((lane >> BIT & 1) as u128) << k)
}

/// Two bits for each of 128 lanes, as two planes.
pub type Sketch = [u128; 2];

/// Lanes in which two sketches differ.
#[inline(always)]
pub fn differ(a: &Sketch, b: &Sketch) -> u32 {
    ((a[0] ^ b[0]) | (a[1] ^ b[1])).count_ones()
}

/// Which of eight `others` differ from `own` in at most `most` lanes, as a mask.
#[inline(always)]
pub fn close(own: &Sketch, others: &[Sketch; 8], most: u8) -> u8 {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: every load stays inside its array.
    unsafe {
        use std::arch::aarch64::*;
        let load = |sketch: &Sketch, k: usize| vld1q_u8(sketch.as_ptr().add(k).cast());
        let own = [load(own, 0), load(own, 1)];
        let one = |k: usize| vcntq_u8(vorrq_u8(veorq_u8(own[0], load(&others[k], 0)), veorq_u8(own[1], load(&others[k], 1))));
        let two = |k: usize| vpaddq_u8(one(k), one(k + 1));
        let sums = vpaddq_u8(vpaddq_u8(two(0), two(2)), vpaddq_u8(two(4), two(6)));
        // The last sums reach at most 128.
        let near = vcle_u8(vpadd_u8(vget_low_u8(sums), vget_high_u8(sums)), vdup_n_u8(most));
        vaddv_u8(vand_u8(near, vcreate_u8(0x8040201008040201)))
    }
    #[cfg(not(target_arch = "aarch64"))]
    others.iter().rev().fold(0, |mask, other| mask << 1 | (differ(own, other) <= most as u32) as u8)
}

/// Asks for the cache line of `x` ahead of its use.
#[inline(always)]
pub fn fetch<T>(x: &T) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: a prefetch has no effect but on speed.
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{x}]", x = in(reg) x, options(nostack, preserves_flags, readonly));
    }
    let _ = x;
}

/// The bits of a row.
pub type Words = [u64; 32];

/// One round of a random permutation of the bits: swaps the masked bits of words `k` and `k + 16`,
/// rotates the second word, and interleaves the two halves.
#[inline(always)]
pub fn swap_bits(from: &Words, masks: &[u64; 16], turns: &[u64; 16]) -> Words {
    let mut to = [0; 32];
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `k` reaches 14, so every load and store stays inside its array.
    unsafe {
        use std::arch::aarch64::*;
        for k in (0..16).step_by(2) {
            let (a, b) = (vld1q_u64(from.as_ptr().add(k)), vld1q_u64(from.as_ptr().add(k + 16)));
            let swap = vandq_u64(veorq_u64(a, b), vld1q_u64(masks.as_ptr().add(k)));
            let (a, b) = (veorq_u64(a, swap), veorq_u64(b, swap));
            let turn = vreinterpretq_s64_u64(vld1q_u64(turns.as_ptr().add(k)));
            let b = vorrq_u64(vshlq_u64(b, turn), vshlq_u64(b, vsubq_s64(turn, vdupq_n_s64(64))));
            vst1q_u64(to.as_mut_ptr().add(2 * k), vzip1q_u64(a, b));
            vst1q_u64(to.as_mut_ptr().add(2 * k + 2), vzip2q_u64(a, b));
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for k in 0..16 {
        let swap = (from[k] ^ from[k + 16]) & masks[k];
        to[2 * k] = from[k] ^ swap;
        to[2 * k + 1] = (from[k + 16] ^ swap).rotate_left(turns[k] as u32);
    }
    to
}

/// The place of the highest set bit of every 16-bit lane, modulo 4, as two planes.
#[inline(always)]
pub fn sketch(words: &Words) -> Sketch {
    let mut lanes = [0u8; LANES];
    #[cfg(target_arch = "aarch64")]
    // SAFETY: 16 vectors are loaded and eight stored, which is the size of the arrays.
    unsafe {
        use std::arch::aarch64::*;
        let zeros = |k: usize| vreinterpretq_u8_u16(vclzq_u16(vreinterpretq_u16_u64(vld1q_u64(words.as_ptr().add(2 * k)))));
        for k in 0..8 {
            vst1q_u8(lanes.as_mut_ptr().add(16 * k), vuzp1q_u8(zeros(2 * k), zeros(2 * k + 1)));
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (k, lane) in lanes.iter_mut().enumerate() {
        *lane = ((words[k / 4] >> (16 * (k % 4))) as u16).leading_zeros() as u8;
    }
    [plane::<0>(&lanes), plane::<1>(&lanes)]
}

/// For each 32-bit lane that is not zero, a hash of `salt` and the place of its highest bit. Writes
/// them to the front of `to` and returns their number.
#[inline(always)]
pub fn positions(words: &Words, salt: u32, to: &mut [u32; 64]) -> usize {
    const FIRST: u32 = 0x9e3779b1;
    const SECOND: u32 = 0x85ebca6b;
    let mut size = 0;
    #[cfg(target_arch = "aarch64")]
    // SAFETY: 16 vectors are loaded, the size of `words`. Each stores four numbers of which at most
    // four count, so vector `k` stores below 4 * k + 4. A mask of four bits indexes 16 entries.
    unsafe {
        use std::arch::aarch64::*;
        let weight = vld1q_u32([1, 2, 4, 8].as_ptr());
        let mut place = vaddq_u32(vdupq_n_u32(salt), vld1q_u32([0, 64, 128, 192].as_ptr()));
        for k in 0..16 {
            let lanes = vreinterpretq_u32_u64(vld1q_u64(words.as_ptr().add(2 * k)));
            let x = vmulq_n_u32(vaddq_u32(place, vclzq_u32(lanes)), FIRST);
            let x = vmulq_n_u32(veorq_u32(x, vshrq_n_u32::<15>(x)), SECOND);
            let mask = vaddvq_u32(vandq_u32(vtstq_u32(lanes, lanes), weight));
            let packed = vqtbl1q_u8(vreinterpretq_u8_u32(x), vld1q_u8(PACK[mask as usize].as_ptr()));
            vst1q_u32(to.as_mut_ptr().add(size), vreinterpretq_u32_u8(packed));
            size += (0x4332_3221_3221_2110u64 >> (4 * mask) & 7) as usize;
            place = vaddq_u32(place, vdupq_n_u32(256));
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for k in 0..64 {
        let lane = (words[k / 2] >> (32 * (k % 2))) as u32;
        let x = (salt + 64 * k as u32 + lane.leading_zeros()).wrapping_mul(FIRST);
        to[size] = (x ^ (x >> 15)).wrapping_mul(SECOND);
        size += (lane != 0) as usize;
    }
    size
}

/// For each mask of four, the bytes of the chosen 4-byte lanes, first ones first.
#[cfg(target_arch = "aarch64")]
static PACK: [[u8; 16]; 16] = {
    let mut table = [[0; 16]; 16];
    let mut k = 0;
    while k < 16 * 16 {
        let (mask, byte) = (k / 16, k % 16);
        // Bytes of chosen lanes before this one.
        let before = (mask & ((1 << (byte / 4)) - 1)) as u32;
        if mask >> (byte / 4) & 1 == 1 {
            table[mask][4 * before.count_ones() as usize + byte % 4] = byte as u8;
        }
        k += 1;
    }
    table
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Every kernel against its definition.
    #[test]
    fn kernels_match_definitions() {
        let mut x = 3u64;
        let mut random = || { x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); x >> 33 };
        for round in 0..300 {
            let (a, b): ([u8; 256], [u8; 256]) = (std::array::from_fn(|_| random() as u8 | (round == 0) as u8 * 255), std::array::from_fn(|_| random() as u8 | (round < 2) as u8 * 255));
            assert_eq!(shared(&a, &b), a.iter().zip(&b).map(|(a, b)| (a & b).count_ones()).sum::<u32>());

            // Sparse words, so that some lanes are empty.
            let words: Words = std::array::from_fn(|_| (0..round % 7).fold(!0, |word, _| word & (random() << 32 ^ random())));
            let bit = |words: &Words, at: usize| words[at / 64] >> (at % 64) & 1 == 1;
            let highest = |from: usize, width: usize| (0..width).rev().position(|k| bit(&words, from + k)).unwrap_or(width);

            let lanes = |plane: usize| (0..LANES).fold(0u128, |all, k| all | ((highest(16 * k, 16) >> plane & 1) as u128) << k);
            let own = sketch(&words);
            assert_eq!(own, [lanes(0), lanes(1)]);

            let salt = random() as u32 % 9999;
            let mut found = [0; 64];
            let size = positions(&words, salt, &mut found);
            let want: Vec<u32> = (0..64).filter(|k| highest(32 * k, 32) < 32).map(|k| {
                let x = (salt + (64 * k + highest(32 * k, 32)) as u32).wrapping_mul(0x9e3779b1);
                (x ^ (x >> 15)).wrapping_mul(0x85ebca6b)
            }).collect();
            assert_eq!(found[..size], want);

            let (masks, turns): ([u64; 16], [u64; 16]) = (std::array::from_fn(|_| random() << 32 ^ random()), std::array::from_fn(|k| if k == 0 { 0 } else { random() % 64 }));
            let swapped = swap_bits(&words, &masks, &turns);
            for at in 0..1024 {
                let (k, b) = (at / 64, at % 64);
                let (low, high) = if masks[k] >> b & 1 == 1 { (at + 1024, at) } else { (at, at + 1024) };
                assert_eq!(bit(&swapped, 128 * k + b), bit(&words, low));
                assert_eq!(bit(&swapped, 128 * k + 64 + (b + turns[k] as usize) % 64), bit(&words, high));
            }

            // Others that differ in 0 to 128 lanes.
            let others: [Sketch; 8] = std::array::from_fn(|_| {
                let flip = 1u128.checked_shl(random() as u32 % 129).map_or(!0, |bit| bit - 1);
                match random() % 3 { 0 => [own[0] ^ flip, own[1]], 1 => [own[0], own[1] ^ flip], _ => [own[0] ^ flip, own[1] ^ flip] }
            });
            let slow = |other: &Sketch| (0..LANES).filter(|k| (own[0] ^ other[0]) >> k & 1 == 1 || (own[1] ^ other[1]) >> k & 1 == 1).count() as u32;
            let most = random() as u8 % 129;
            assert!(others.iter().all(|other| differ(&own, other) == slow(other)));
            assert_eq!(close(&own, &others, most), (0..8).fold(0, |mask, k| mask | ((slow(&others[k]) <= most as u32) as u8) << k));
        }
    }
}
