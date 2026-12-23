//! The few kernels where NEON pays, each with a portable twin that gives the same result.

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
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability checked above, and all 8 x 32-byte loads stay inside 256 bytes.
            return unsafe { x86_avx2::shared(a, b) };
        }
        a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0).map(|(a, b)| (u64::from_ne_bytes(*a) & u64::from_ne_bytes(*b)).count_ones()).sum()
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0).map(|(a, b)| (u64::from_ne_bytes(*a) & u64::from_ne_bytes(*b)).count_ones()).sum()
}

/// Hints that `target` will be read soon.
#[inline(always)]
pub fn prefetch<T>(target: &T) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: a prefetch has no effect but on speed, and the address is valid.
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) target, options(nostack, readonly, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = target;
}

/// Half a fold.
pub type Half = [u64; 4];

/// A row folded to 512 bits by exclusive or. It is linear: two folds differ where an odd number of
/// differing bits meet. The four parts are rotated, because set bits come in clumps.
#[derive(Clone, Copy, Default)]
#[repr(align(64))]
pub struct Fold([u64; 8]);

impl Fold {
    #[inline(always)]
    pub fn new(row: &[u8; 256]) -> Self {
        let words = row.as_chunks::<8>().0;
        let part = |part: usize, k: usize, words_on: usize, bits: u32| u64::from_be_bytes(words[8 * part + (k + words_on) % 8]).rotate_left(bits);
        let sum: [u64; 8] = std::array::from_fn(|k| part(0, k, 0, 0) ^ part(1, k, 1, 3) ^ part(2, k, 4, 5) ^ part(3, k, 7, 7));
        // One half gets the even bits, the other the odd ones, so that both see the same clumps.
        const EVEN: u64 = u64::MAX / 3;
        Fold(std::array::from_fn(|k| {
            let (a, b) = (sum[2 * (k % 4)], sum[2 * (k % 4) + 1]);
            if k < 4 { a & EVEN | (b & EVEN) << 1 } else { a >> 1 & EVEN | b & !EVEN }
        }))
    }

    #[inline(always)]
    pub fn halves(&self) -> [Half; 2] {
        let halves = self.0.as_chunks().0;
        [halves[0], halves[1]]
    }

    /// Bits that differ.
    #[inline(always)]
    pub fn differ(&self, other: &Self) -> u32 {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: Fold holds 64 bytes, and NEON is always present on aarch64.
        unsafe {
            use std::arch::aarch64::*;
            let (pa, pb) = (self.0.as_ptr().cast::<u8>(), other.0.as_ptr().cast::<u8>());
            let one = |k: usize| vcntq_u8(veorq_u8(vld1q_u8(pa.add(16 * k)), vld1q_u8(pb.add(16 * k))));
            vaddlvq_u8(vaddq_u8(vaddq_u8(one(0), one(1)), vaddq_u8(one(2), one(3)))) as u32
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let ([a, b], [c, d]) = (self.halves(), other.halves());
            differ(&a, &c) + differ(&b, &d)
        }
    }
}

/// Bits that differ in two halves.
#[inline(always)]
pub fn differ(a: &Half, b: &Half) -> u32 {
    a.iter().zip(b).map(|(a, b)| (a ^ b).count_ones()).sum()
}

/// Finds which of the first `size` of eight `others` differ from `own` in at most `most` bits.
/// Pairs `place` with their places, which count from `first`, at the front of `kept`, and returns
/// their number.
#[inline(always)]
pub fn close(own: &Half, others: &[Half; 8], place: u32, first: u32, size: usize, most: u32, kept: &mut [[u32; 2]; 8]) -> usize {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: every load and store stays inside its array, and a mask indexes 256 entries.
    unsafe {
        use std::arch::aarch64::*;
        let own = vld1q_u8_x2(own.as_ptr().cast());
        // Bytes reach 16 in the first sums, so 128 in the last one before it is widened.
        let one = |k: usize| {
            let other = vld1q_u8_x2(others.as_ptr().add(k).cast());
            vaddq_u8(vcntq_u8(veorq_u8(own.0, other.0)), vcntq_u8(veorq_u8(own.1, other.1)))
        };
        let two = |k: usize| vpaddq_u8(one(k), one(k + 1));
        let sums = vpaddlq_u8(vpaddq_u8(vpaddq_u8(two(0), two(2)), vpaddq_u8(two(4), two(6))));
        let near = vmovn_u16(vcleq_u16(sums, vdupq_n_u16(most as u16)));
        let mask = vaddv_u8(vand_u8(near, vcreate_u8(0x8040201008040201))) & (0xff >> (8 - size.min(8)));
        // Moves the chosen places to the front without a branch.
        let places = vmovl_u8(vcreate_u8(PACK[mask as usize]));
        let (place, first) = (vdupq_n_u32(place), vdupq_n_u32(first));
        vst2q_u32(kept.as_mut_ptr().cast(), uint32x4x2_t(place, vaddw_u16(first, vget_low_u16(places))));
        vst2q_u32(kept.as_mut_ptr().add(4).cast(), uint32x4x2_t(place, vaddw_high_u16(first, places)));
        ONES[mask as usize] as usize
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked above; arrays have valid bounds.
            return unsafe { x86_avx2::close(own, others, place, first, size, most, kept) };
        }
        let mut count = 0;
        for (k, other) in others.iter().enumerate().take(size) {
            if differ(own, other) <= most {
                kept[count] = [place, first + k as u32];
                count += 1;
            }
        }
        count
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let mut count = 0;
        for (k, other) in others.iter().enumerate().take(size) {
            if differ(own, other) <= most {
                kept[count] = [place, first + k as u32];
                count += 1;
            }
        }
        count
    }
}

/// For each mask of eight, the positions of its ones, lowest first, a byte each.
#[cfg(target_arch = "aarch64")]
static PACK: [u64; 256] = {
    let mut table = [0; 256];
    let mut mask = 0;
    while mask < 256 {
        let (mut place, mut at) = (0, 0);
        while place < 8 {
            if mask >> place & 1 == 1 {
                table[mask] |= place << at;
                at += 8;
            }
            place += 1;
        }
        mask += 1;
    }
    table
};

/// The number of ones, which takes a detour through vector registers otherwise.
#[cfg(target_arch = "aarch64")]
static ONES: [u8; 256] = {
    let mut table = [0; 256];
    let mut mask = 0;
    while mask < 256 {
        table[mask] = mask.count_ones() as u8;
        mask += 1;
    }
    table
};

/// Rows per group of columns.
pub const GROUP: usize = 128;
/// Places in a lane. A row without ones there has this rank.
pub const RANKS: usize = 31;

/// The bits of rows, by column: `.0[group][bit]` holds that bit of 128 rows, first row lowest.
/// Bits count from the lowest of each byte.
pub struct Columns(pub Vec<[u128; 2048]>);

impl Columns {
    pub fn new(groups: usize) -> Self {
        Columns(vec![[0; 2048]; groups])
    }

    /// Transposes one pre-gathered 128-row group into `self.0[group]`.
    #[inline(always)]
    pub fn fill_group(&mut self, group: usize, rows: &[[u8; 256]; GROUP]) {
        turn(rows, &mut self.0[group]);
    }

    /// Takes over `rows`. The columns go on with zeros.
    pub fn fill(&mut self, rows: &[[u8; 256]]) {
        for (g, columns) in self.0.iter_mut().enumerate() {
            let rows = &rows[rows.len().min(g * GROUP)..];
            match rows.first_chunk() {
                Some(rows) => turn(rows, columns),
                None if rows.is_empty() => columns.fill(0),
                None => {
                    let mut all = [[0; 256]; GROUP];
                    all[..rows.len()].copy_from_slice(rows);
                    turn(&all, columns);
                }
            }
        }
    }
}

/// Transposes a matrix of bits.
#[inline(never)]
fn turn(rows: &[[u8; 256]; GROUP], columns: &mut [u128; 2048]) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `block` < 16, `set` < 8 and `r` < 16 keep all loads inside `rows`, and stores go to
    // columns below 16 * 128.
    unsafe {
        use std::arch::aarch64::*;
        for block in 0..16 {
            let mut parts = [[vdupq_n_u16(0); 8]; 16];
            for set in 0..8 {
                // Four rounds of interleaving transpose 16 x 16 bytes.
                let mut bytes: [uint8x16_t; 16] = std::array::from_fn(|r| vld1q_u8(rows[set * 16 + r].as_ptr().add(16 * block)));
                for _ in 0..4 {
                    bytes = std::array::from_fn(|k| if k % 2 == 0 { vzip1q_u8(bytes[k / 2], bytes[k / 2 + 8]) } else { vzip2q_u8(bytes[k / 2], bytes[k / 2 + 8]) });
                }
                for (bytes, parts) in bytes.into_iter().zip(&mut parts) {
                    // Three swaps transpose the 8 x 8 bits of each half.
                    let mut x = vreinterpretq_u64_u8(bytes);
                    macro_rules! swap { ($by:literal, $mask:literal) => {
                        let t = vandq_u64(veorq_u64(x, vshrq_n_u64::<$by>(x)), vdupq_n_u64($mask));
                        x = veorq_u64(x, veorq_u64(t, vshlq_n_u64::<$by>(t)));
                    } }
                    swap!(7, 0x00aa00aa00aa00aa);
                    swap!(14, 0x0000cccc0000cccc);
                    swap!(28, 0x00000000f0f0f0f0);
                    let x = vreinterpretq_u8_u64(x);
                    parts[set] = vreinterpretq_u16_u8(vzip1q_u8(x, vextq_u8::<8>(x, x)));
                }
            }
            for (byte, mut x) in parts.into_iter().enumerate() {
                for _ in 0..3 {
                    x = std::array::from_fn(|k| if k % 2 == 0 { vzip1q_u16(x[k / 2], x[k / 2 + 4]) } else { vzip2q_u16(x[k / 2], x[k / 2 + 4]) });
                }
                for (bit, x) in x.into_iter().enumerate() {
                    vst1q_u16(columns.as_mut_ptr().add((16 * block + byte) * 8 + bit).cast(), x);
                }
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked above; 128 x 256B rows transpose into 2048 x u128 columns.
            unsafe { x86_avx2::turn(rows, columns) };
            return;
        }
        for (bit, column) in columns.iter_mut().enumerate() {
            *column = rows.iter().rev().fold(0, |column, row| column << 1 | (row[bit / 8] >> (bit % 8) & 1) as u128);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    for (bit, column) in columns.iter_mut().enumerate() {
        *column = rows.iter().rev().fold(0, |column, row| column << 1 | (row[bit / 8] >> (bit % 8) & 1) as u128);
    }
}

/// For each row of a group, the first place of `lane` with a one, or `RANKS`. Each `wide` bits of
/// the lane share a place.
#[inline(always)]
pub fn ranks(columns: &[u128; 2048], lane: &[u16], wide: usize, ranks: &mut [u8; GROUP]) {
    assert!(lane.len() == RANKS * wide);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: the modulus keeps loads inside `columns`, and the eight stores fill `ranks`.
    unsafe {
        use std::arch::aarch64::*;
        // The place after the last one is always set.
        let mut any = [vdupq_n_u8(255); RANKS + 1];
        let column = |bit: u16| vld1q_u8(columns.as_ptr().add(bit as usize % 2048).cast());
        if wide == 1 {
            for (any, &bit) in any.iter_mut().zip(lane) { *any = column(bit) }
        } else {
            for (any, bits) in any.iter_mut().zip(lane.chunks_exact(wide)) {
                *any = bits.iter().fold(vdupq_n_u8(0), |any, &bit| vorrq_u8(any, column(bit)));
            }
        }
        // A tournament. Each round joins neighbours, of which the first wins if it has a one. That
        // decides one more bit of the rank, and the winner gives the bits below.
        let mut bits = [[vdupq_n_u8(0); 16]; 5];
        for round in 0..5 {
            for k in 0..16 >> round {
                let (first, second) = (any[2 * k], any[2 * k + 1]);
                for bits in &mut bits[..round] {
                    bits[k] = vbslq_u8(first, bits[2 * k], bits[2 * k + 1]);
                }
                bits[round][k] = vmvnq_u8(first);
                any[k] = vorrq_u8(first, second);
            }
        }
        let weight = vreinterpretq_u8_u64(vdupq_n_u64(0x8040201008040201));
        for part in 0..8 {
            let spread = vcombine_u8(vdup_n_u8(2 * part as u8), vdup_n_u8(2 * part as u8 + 1));
            let sum = bits.iter().rev().fold(vdupq_n_u8(0), |sum, bits| {
                vsubq_u8(vaddq_u8(sum, sum), vtstq_u8(vqtbl1q_u8(bits[0], spread), weight))
            });
            vst1q_u8(ranks.as_mut_ptr().add(16 * part), sum);
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked above; modulus keeps column loads < 2048.
            unsafe { x86_avx2::ranks(columns, lane, wide, ranks) };
            return;
        }
        ranks.fill(RANKS as u8);
        for (place, bits) in lane.chunks_exact(wide).enumerate().rev() {
            let any = bits.iter().fold(0, |any, &bit| any | columns[bit as usize % 2048]);
            ranks.iter_mut().enumerate().filter(|(r, _)| any >> r & 1 == 1).for_each(|(_, rank)| *rank = place as u8);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        ranks.fill(RANKS as u8);
        for (place, bits) in lane.chunks_exact(wide).enumerate().rev() {
            let any = bits.iter().fold(0, |any, &bit| any | columns[bit as usize % 2048]);
            ranks.iter_mut().enumerate().filter(|(r, _)| any >> r & 1 == 1).for_each(|(_, rank)| *rank = place as u8);
        }
    }
}

/// Numbers of buckets are below this.
pub const BUCKETS: usize = 1 << 16;
/// Spread the numbers of similar ranks.
const MIX: [u16; 2] = [0x9e35, 0x6a4d];

/// A mask of the places where five ranks sum to less than `RANKS`, and at those places a number
/// that depends on all five.
#[inline(always)]
pub fn buckets(ranks: [&[u8; 64]; 5], buckets: &mut [u16; 64]) -> u64 {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: all loads and stores stay inside the arrays.
    unsafe {
        use std::arch::aarch64::*;
        let weight = vreinterpretq_u8_u64(vdupq_n_u64(0x8040201008040201));
        let mut one = |k: usize| {
            let [a, b, c, d, e] = ranks.map(|ranks| vld1q_u8(ranks.as_ptr().add(16 * k)));
            // Small ranks take five bits. The upper byte gets c in place, and a bit of b.
            let (low, high) = (vsliq_n_u8::<5>(a, b), vsliq_n_u8::<2>(vshrq_n_u8::<3>(b), c));
            let (low2, high2) = (vsliq_n_u8::<5>(d, e), vshrq_n_u8::<3>(e));
            let mix = |x, y| vmlaq_n_u16(vmulq_n_u16(vreinterpretq_u16_u8(x), MIX[0]), vreinterpretq_u16_u8(y), MIX[1]);
            vst1q_u16(buckets.as_mut_ptr().add(16 * k), mix(vzip1q_u8(low, high), vzip1q_u8(low2, high2)));
            vst1q_u16(buckets.as_mut_ptr().add(16 * k + 8), mix(vzip2q_u8(low, high), vzip2q_u8(low2, high2)));
            let sum = vaddq_u8(vaddq_u8(vaddq_u8(a, b), vaddq_u8(c, d)), e);
            vandq_u8(vcltq_u8(sum, vdupq_n_u8(RANKS as u8)), weight)
        };
        let bits = [one(0), one(1), one(2), one(3)];
        let bits = vpaddq_u8(vpaddq_u8(bits[0], bits[1]), vpaddq_u8(bits[2], bits[3]));
        vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(bits, bits)))
    }
    #[cfg(not(target_arch = "aarch64"))]
    (0..64).fold(0, |mask, k| {
        let [a, b, c, d, e] = ranks.map(|ranks| ranks[k] as u16);
        buckets[k] = (a | b << 5 | c << 10).wrapping_mul(MIX[0]).wrapping_add((d | e << 5).wrapping_mul(MIX[1]));
        mask | ((a + b + c + d + e < RANKS as u16) as u64) << k
    })
}

#[cfg(target_arch = "x86_64")]
mod x86_avx2 {
    use super::{GROUP, Half, RANKS};
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn popcnt256(v: __m256i) -> __m256i {
        let lut = _mm256_setr_epi8(
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        );
        let low_mask = _mm256_set1_epi8(0x0f);
        let lo = _mm256_and_si256(v, low_mask);
        let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
        _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum_bytes(v: __m256i) -> u32 {
        let sad = _mm256_sad_epu8(v, _mm256_setzero_si256());
        let lo = _mm256_castsi256_si128(sad);
        let hi = _mm256_extracti128_si256(sad, 1);
        let s = _mm_add_epi64(lo, hi);
        (_mm_cvtsi128_si64(s) + _mm_extract_epi64(s, 1)) as u32
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn shared(a: &[u8; 256], b: &[u8; 256]) -> u32 {
        unsafe {
            let mut acc = _mm256_setzero_si256();
            for k in 0..8 {
                let va = _mm256_loadu_si256(a.as_ptr().add(32 * k).cast());
                let vb = _mm256_loadu_si256(b.as_ptr().add(32 * k).cast());
                acc = _mm256_add_epi8(acc, popcnt256(_mm256_and_si256(va, vb)));
            }
            hsum_bytes(acc)
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn close(own: &Half, others: &[Half; 8], place: u32, first: u32, size: usize, most: u32, kept: &mut [[u32; 2]; 8]) -> usize {
        unsafe {
            let vown = _mm256_loadu_si256(own.as_ptr().cast());
            let mut count = 0;
            for k in 0..size.min(8) {
                let voth = _mm256_loadu_si256(others.as_ptr().add(k).cast());
                let diff = hsum_bytes(popcnt256(_mm256_xor_si256(vown, voth)));
                if diff <= most {
                    kept[count] = [place, first + k as u32];
                    count += 1;
                }
            }
            count
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn turn(rows: &[[u8; 256]; GROUP], columns: &mut [u128; 2048]) {
        unsafe {
            for byte in 0..256 {
                let mut masks = [[0u32; 8]; 4];
                for set in 0..4 {
                    let base = set * 32;
                    let gathered: [u8; 32] = std::array::from_fn(|r| rows[base + r][byte]);
                    let mut v = _mm256_loadu_si256(gathered.as_ptr().cast());
                    // MSB (bit 7) is extracted first by movemask; shifting left by 1 advances 7 -> 0.
                    for bit in (0..8).rev() {
                        masks[set][bit] = _mm256_movemask_epi8(v) as u32;
                        v = _mm256_add_epi8(v, v);
                    }
                }
                for bit in 0..8 {
                    columns[byte * 8 + bit] = (masks[0][bit] as u128)
                        | ((masks[1][bit] as u128) << 32)
                        | ((masks[2][bit] as u128) << 64)
                        | ((masks[3][bit] as u128) << 96);
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn ranks(columns: &[u128; 2048], lane: &[u16], wide: usize, out: &mut [u8; GROUP]) {
        out.fill(RANKS as u8);
        for (place, bits) in lane.chunks_exact(wide).enumerate().rev() {
            let mut any = bits.iter().fold(0u128, |acc, &bit| acc | columns[bit as usize % 2048]);
            while any != 0 {
                let r = any.trailing_zeros() as usize;
                out[r] = place as u8;
                any &= any - 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every kernel against its definition.
    #[test]
    fn kernels_match_definitions() {
        let mut x = 3u64;
        let mut random = || { x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (x >> 33) as usize };
        for round in 0..300 {
            let (a, b): ([u8; 256], [u8; 256]) = (std::array::from_fn(|_| random() as u8 | ((round == 0) as u8 * 255)), std::array::from_fn(|_| random() as u8 | ((round < 2) as u8 * 255)));
            assert_eq!(shared(&a, &b), a.iter().zip(&b).map(|(a, b)| (a & b).count_ones()).sum::<u32>());

            let sum: [u8; 256] = std::array::from_fn(|k| a[k] ^ b[k]);
            assert_eq!(Fold::new(&a).differ(&Fold::new(&b)), Fold::new(&sum).differ(&Fold::default()));

            let mut half = || std::array::from_fn(|_| (random() ^ random() << 32) as u64);
            let (own, others): (Half, [Half; 8]) = (half(), std::array::from_fn(|_| half()));
            let (size, most, mut kept) = (1 + random() % 12, 100 + random() as u32 % 56, [[0; 2]; 8]);
            let count = close(&own, &others, 9, 70, size, most, &mut kept);
            let want: Vec<_> = (0..size.min(8)).filter(|&k| own.iter().zip(&others[k]).map(|(a, b)| (a ^ b).count_ones()).sum::<u32>() <= most).map(|k| [9, 70 + k as u32]).collect();
            assert_eq!(kept[..count], want);

            let ranks: [[u8; 64]; 5] = std::array::from_fn(|_| std::array::from_fn(|_| ((random() % 32) >> (random() % 4)) as u8));
            let mut got = [0; 64];
            let mask = buckets(ranks.each_ref(), &mut got);
            for k in 0..64 {
                let [a, b, c, d, e] = ranks.map(|ranks| ranks[k] as u32);
                assert_eq!(mask >> k & 1 == 1, a + b + c + d + e <= 30);
                assert_eq!(got[k], ((a + 32 * b + 1024 * c) * MIX[0] as u32 + (d + 32 * e) * MIX[1] as u32) as u16);
            }
        }
        for count in [0, 1, 77, 128, 200, 256] {
            let rows: Vec<[u8; 256]> = (0..count).map(|_| std::array::from_fn(|_| (random() & random() & random()) as u8)).collect();
            let mut columns = Columns::new(2);
            columns.0[1][5] = 1;
            columns.fill(&rows);
            let bit = |row: usize, bit: usize| row < count && rows[row][bit / 8] >> (bit % 8) & 1 == 1;
            assert!((0..256 * 2048).all(|k| (columns.0[k / 2048 / 128][k % 2048] >> (k / 2048 % 128) & 1 == 1) == bit(k / 2048, k % 2048)));
            for wide in [1, 3] {
                let lane: Vec<u16> = (0..RANKS * wide).map(|_| random() as u16 % 2048).collect();
                let mut got = [0; GROUP];
                ranks(&columns.0[1], &lane, wide, &mut got);
                for row in 0..GROUP {
                    let first = lane.iter().position(|&b| bit(128 + row, b as usize));
                    assert_eq!(got[row] as usize, first.map_or(RANKS, |at| at / wide));
                }
            }
        }
    }
}
