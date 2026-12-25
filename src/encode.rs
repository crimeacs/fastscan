//! Universal zero-dependency 256-byte (`2,048`-bit) sparse encoders.
//!
//! Maps unstructured text, token/shingle sets, variable-width chemical/binary fingerprints,
//! dense `SimHash`/`ubinary` embeddings, and dense `f32` vector embeddings into `[u8; 256]` rows
//! suited for `fastscan::alike`, `fastscan::alike::cross`, `fastscan::alike::Index`, and `fastscan::join`.

/// Bijective 64-bit SplitMix64 mixer.
#[inline(always)]
pub fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// 1-Pass Densified One-Permutation Hashing (`OPH-2048`) over 64-bit shingle IDs.
///
/// Partitions hashes into `128` buckets and selects `1` of `16` sub-slots per bucket (`128 * 16 = 2,048` bits),
/// yielding a `256`-byte fingerprint with `128` set bits (or `0` for empty input).
/// Two sets with Jaccard similarity `J` share `E[shared] = 8 + 120 * J` set bits (`35 sigma` above random noise).
pub fn oph_shingles(shingles: &[u64]) -> [u8; 256] {
    let mut out = [0u8; 256];
    if shingles.is_empty() {
        return out;
    }
    let mut mins = [u32::MAX; 128];
    for &sh in shingles {
        let h = mix64(sh);
        let b = (h >> 57) as usize;
        let mut rem = h as u32;
        if rem == u32::MAX {
            rem = u32::MAX - 1;
        }
        if rem < mins[b] {
            mins[b] = rem;
        }
    }
    // Optimal Rotational Densification (Shrivastava & Li, ICML 2014) fills empty buckets in O(128).
    for b in 0..128usize {
        let mut v = mins[b];
        if v == u32::MAX {
            for step in 1..128usize {
                let nb = (b + step) & 127;
                if mins[nb] != u32::MAX {
                    v = mix64(((mins[nb] as u64) << 7) | (step as u64)) as u32;
                    break;
                }
            }
            if v == u32::MAX {
                return out;
            }
        }
        let slot = (mix64(((v as u64) << 7) | (b as u64)) & 15) as usize;
        let bit = b * 16 + slot;
        out[bit >> 3] |= 1u8 << (bit & 7);
    }
    out
}

/// Extracts normalized word `ngram`-shingles (case-folded alphanumeric tokens; falls back to byte 5-grams
/// on ultra-short/CJK strings without whitespace) and encodes into an `OPH-2048` 256-byte row.
pub fn oph_text(text: &str, ngram: usize) -> [u8; 256] {
    let shingles = text_shingles(text, ngram);
    oph_shingles(&shingles)
}

/// Produces sorted, deduplicated 64-bit shingle hashes for `text` (also used for `--verify` exact Jaccard).
pub fn text_shingles(text: &str, ngram: usize) -> Vec<u64> {
    let ngram = ngram.clamp(1, 16);
    let bytes = text.as_bytes();
    let mut words: Vec<u64> = Vec::with_capacity(bytes.len() / 5 + 4);
    let mut cur: u64 = 0xcbf2_9ce4_8422_2325;
    let mut in_word = false;

    for &b in bytes {
        let lower = b.to_ascii_lowercase();
        if lower.is_ascii_alphanumeric() || lower >= 0x80 {
            cur = (cur ^ (lower as u64)).wrapping_mul(0x0100_0000_01b3);
            in_word = true;
        } else if in_word {
            words.push(mix64(cur));
            cur = 0xcbf2_9ce4_8422_2325;
            in_word = false;
        }
    }
    if in_word {
        words.push(mix64(cur));
    }

    let mut shingles = Vec::new();
    if words.len() >= ngram {
        shingles.reserve(words.len() - ngram + 1);
        for win in words.windows(ngram) {
            let mut h = 0x9e37_79b9_7f4a_7c15u64;
            for &w in win {
                h = mix64(h ^ w);
            }
            shingles.push(h);
        }
    } else {
        // Short texts, and languages without spaces: groups of four bytes, or the words if there are fewer.
        let solid: Vec<u8> = bytes.iter().filter(|b| !b.is_ascii_whitespace()).map(u8::to_ascii_lowercase).collect();
        shingles.extend(solid.windows(4).map(|four| {
            mix64(four.iter().fold(0xcbf2_9ce4_8422_2325, |h, &c| (h ^ c as u64).wrapping_mul(0x0100_0000_01b3)))
        }));
        if shingles.is_empty() {
            shingles = words;
        }
    }
    shingles.sort_unstable();
    shingles.dedup();
    shingles
}

/// Exact Jaccard similarity of two sorted, deduplicated shingle slices.
pub fn exact_shingle_jaccard(a: &[u64], b: &[u64]) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (mut i, mut j, mut inter) = (0usize, 0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Equal => {
                inter += 1;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    let union = a.len() + b.len() - inter;
    if union == 0 { 0.0 } else { inter as f32 / union as f32 }
}

/// Converts a set Jaccard threshold in `(0, 1]` into the bit Jaccard threshold of `OPH-2048` rows for
/// `alike`. The number of shared bits varies by chance, so this allows for 1.15 standard deviations:
/// it keeps about 7 of 8 pairs that are exactly at the threshold, and nearly all that are well above.
#[inline]
pub fn oph_bit_threshold(target_jaccard: f64) -> f64 {
    oph_bit_threshold_with(target_jaccard, 1.15)
}

/// `oph_bit_threshold` with an allowance of `sigmas` standard deviations. With 2.33 it keeps 99% of the
/// pairs that are exactly at the threshold, and suits a search whose results are checked afterwards.
pub fn oph_bit_threshold_with(target_jaccard: f64, sigmas: f64) -> f64 {
    let j = target_jaccard.clamp(0.10, 1.0);
    if j >= 0.999 {
        return 0.96;
    }
    // Shared bits: 128 buckets that agree with a chance p, of which the mean is 8 + 120 * j.
    let p = (1.0 + 15.0 * j) / 16.0;
    let sigma_bits = (128.0 * p * (1.0 - p)).sqrt();
    let shared_floor = (128.0 * p - sigmas * sigma_bits).clamp(16.0, 127.5);
    (shared_floor / (256.0 - shared_floor)).clamp(0.12, 0.98)
}

/// Converts an observed `OPH-2048` bit-Jaccard `J_bit` back into the unbiased maximum-likelihood
/// set/shingle Jaccard estimate `J_est in [0, 1]`.
#[inline]
pub fn oph_estimated_jaccard(bit_jaccard: f32) -> f32 {
    let jb = bit_jaccard.clamp(0.0, 1.0) as f64;
    // shared = 256 * jb / (1 + jb) = 8 + 120 * J => J = (248 * jb - 8) / (120 * (1 + jb))
    (((248.0 * jb - 8.0) / (120.0 * (1.0 + jb))).clamp(0.0, 1.0)) as f32
}

/// Fits a sparse binary fingerprint of any length into 256 bytes.
///
/// Up to 256 bytes, the row is repeated as often as it fits, which keeps the Tanimoto similarity of any
/// two rows of the same length. Longer rows are folded with OR, which changes it a little: use
/// `alike::alike_wide`, which checks its results on the original bits.
pub fn adapt_sparse_bytes(raw: &[u8]) -> [u8; 256] {
    let mut out = [0u8; 256];
    if raw.is_empty() {
        return out;
    }
    if raw.len() == 256 {
        out.copy_from_slice(raw);
    } else if raw.len() < 256 && 256 % raw.len() == 0 {
        for chunk in out.chunks_exact_mut(raw.len()) {
            chunk.copy_from_slice(raw);
        }
    } else {
        if raw.len() < 256 {
            let reps = 256 / raw.len();
            for r in 0..reps {
                out[r * raw.len()..(r + 1) * raw.len()].copy_from_slice(raw);
            }
        } else {
            for (i, &b) in raw.iter().enumerate() {
                out[i & 255] |= b;
            }
        }
    }
    out
}

/// Adapts a dense `~50%`-ones binary vector (`SimHash`, `ubinary` embeddings, `FAISS IndexBinary`)
/// of any width `>= 64` bits into a sparse `k ~ 128` 256-byte row via 2,048 4-bit conjunction masks.
///
/// Two dense binary vectors with bit-agreement `p = 1 - Hamming(a, b) / bits` share `128 * p^4` bits
/// (`J_2048 = p^4 / (2 - p^4)`). Pair with exact Hamming verification on raw bytes for 100% precision.
pub fn from_dense_bits(dense: &[u8]) -> [u8; 256] {
    let mut out = [0u8; 256];
    let nbits = dense.len() * 8;
    if nbits == 0 {
        return out;
    }
    let mut s = 0x517c_c1b7_2722_0a95u64;
    let mut next_bit = || -> (usize, u8) {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let idx = ((s >> 33) as usize) % nbits;
        let pol = ((s >> 32) & 1) as u8;
        (idx, pol)
    };
    let get = |idx: usize| (dense[idx >> 3] >> (idx & 7)) & 1;
    for m in 0..2048 {
        let (i0, p0) = next_bit();
        let (i1, p1) = next_bit();
        let (i2, p2) = next_bit();
        let (i3, p3) = next_bit();
        if (get(i0) ^ p0) & (get(i1) ^ p1) & (get(i2) ^ p2) & (get(i3) ^ p3) == 1 {
            out[m >> 3] |= 1u8 << (m & 7);
        }
    }
    out
}

/// Projects a dense `f32` vector embedding (e.g. `384..4096` dims from OpenAI, BGE, MiniLM, CLIP)
/// into a sparse 256-byte row via Sparse Ternary Fly-LSH (`16` additions/neuron, Top-`160` Winner-Take-All).
pub fn fly_f32(vec: &[f32]) -> [u8; 256] {
    let mut out = [0u8; 256];
    let d = vec.len();
    if d == 0 {
        return out;
    }
    const KEEP: usize = 160;
    let mut s = 0xf171_5400_9e37_79b9u64 ^ (d as u64);
    let mut next_dim = || -> usize {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 33) as usize) % d
    };
    let mut scores = [0u64; 2048];
    for j in 0..2048 {
        let mut acc = 0.0f32;
        for _ in 0..8 {
            acc += vec[next_dim()];
        }
        for _ in 0..8 {
            acc -= vec[next_dim()];
        }
        let fb = acc.to_bits();
        let ord = if fb & 0x8000_0000 != 0 { !fb } else { fb | 0x8000_0000 };
        scores[j] = ((ord as u64) << 32) | (j as u64);
    }
    let cut = 2048 - KEEP;
    scores.select_nth_unstable(cut);
    for &entry in &scores[cut..] {
        let bit = (entry as u32) as usize;
        out[bit >> 3] |= 1u8 << (bit & 7);
    }
    out
}

/// The fast encoder for dense vectors: random signs and a Hadamard transform, twice, then the 160 largest of 2,048 outputs.
///
/// It finds close matches about as well as [`fly_f32`] for about a tenth of the cycles. For grouping by looser similarity it
/// was sometimes slightly worse (`bench/segmentation/PRETRAINED.md`). Never compare its rows with those of [`fly_f32`].
///
/// Embeddings share a large mean, which turns the same bits on in most rows and makes the search slow. [`Dense::centred`]
/// subtracts it. Encode both sides of a search with the same mean, and choose the least similarity anew: it falls.
/// Centring changes which rows are near, so it is a choice and not the default.
///
/// ```
/// use fastscan::encode::{Dense, mean};
/// let corpus: Vec<f32> = (0..4 * 384).map(|i| 1.0 + (i as f32 * 0.37).sin()).collect();
/// let code = Dense::centred(mean(&corpus, 384));
/// let rows = code.rows(&corpus, 2);
/// assert_eq!(rows[1], code.row(&corpus[384..768])); // a query uses the encoder of its corpus
/// ```
#[derive(Clone, Debug)]
pub struct Dense {
    dims: usize,
    signs: Vec<f32>,
    mean: Option<Vec<f32>>,
}

struct Scratch {
    a: Vec<f32>,
    b: Vec<f32>,
    first: Vec<f32>,
    score: Vec<f32>,
    order: Vec<u64>,
}

impl Dense {
    /// An encoder for vectors of `dims` numbers, taken as they are.
    pub fn new(dims: usize) -> Self {
        assert!(dims > 0, "vectors need at least one dimension");
        let wide = dims.next_power_of_two().max(64);
        let signs = (0..wide * (2048usize.div_ceil(wide) + 1))
            .map(|i| if mix64(i as u64 + 0x7475_726e) >> 63 == 1 { -1.0 } else { 1.0 })
            .collect();
        Self { dims, signs, mean: None }
    }

    /// An encoder that first subtracts `mean`, as [`mean`] gives it. Keep the mean with the corpus.
    pub fn centred(mean: Vec<f32>) -> Self {
        assert!(mean.iter().all(|x| x.is_finite()), "the mean must be finite");
        Self { mean: Some(mean.clone()), ..Self::new(mean.len()) }
    }

    /// The mean that is subtracted, if any.
    pub fn mean(&self) -> Option<&[f32]> {
        self.mean.as_deref()
    }

    /// The code of one vector.
    pub fn row(&self, vec: &[f32]) -> [u8; 256] {
        self.encode(vec, &mut self.scratch())
    }

    /// The codes of many vectors, one after another in `vecs`. The bytes suit `alike` as `rows.as_flattened()`.
    pub fn rows(&self, vecs: &[f32], threads: usize) -> Vec<[u8; 256]> {
        assert!(vecs.len().is_multiple_of(self.dims), "vectors must have {} numbers each", self.dims);
        let mut out = vec![[0u8; 256]; vecs.len() / self.dims];
        crate::par::rows(&mut out, 1, threads, |start, out| {
            let mut s = self.scratch();
            for (row, vec) in out.iter_mut().zip(vecs[start * self.dims..].chunks_exact(self.dims)) {
                *row = self.encode(vec, &mut s);
            }
        });
        out
    }

    fn scratch(&self) -> Scratch {
        let wide = self.dims.next_power_of_two().max(64);
        Scratch { a: vec![0.0; wide], b: vec![0.0; wide], first: vec![0.0; wide], score: vec![0.0; 2048], order: vec![0; 2049] }
    }

    fn encode(&self, vec: &[f32], s: &mut Scratch) -> [u8; 256] {
        assert_eq!(vec.len(), self.dims, "wrong number of dimensions");
        let wide = s.a.len();
        s.first.fill(0.0);
        s.first[..self.dims].copy_from_slice(vec);
        if let Some(mean) = &self.mean {
            s.first.iter_mut().zip(mean).for_each(|(x, m)| *x -= m);
        }
        signed(&s.first, &self.signs[..wide], &mut s.a);
        s.first.copy_from_slice(hadamard(&mut s.a, &mut s.b));
        for (out, signs) in s.score.chunks_mut(wide).zip(self.signs[wide..].chunks(wide)) {
            signed(&s.first, signs, &mut s.a);
            let y = hadamard(&mut s.a, &mut s.b);
            let n = out.len();
            out.copy_from_slice(&y[..n]);
        }
        largest(&s.score, &mut s.order)
    }
}

/// The mean of the vectors of `dims` numbers in `vecs`, from at most 4,096 of them spread evenly. 1,000 are enough
/// wherever this was tested (`bench/embeddings/CENTRE.md`).
pub fn mean(vecs: &[f32], dims: usize) -> Vec<f32> {
    assert!(dims > 0 && !vecs.is_empty() && vecs.len().is_multiple_of(dims), "vectors must have {dims} numbers each");
    let n = vecs.len() / dims;
    let take = n.min(4096);
    let mut sum = vec![0.0f64; dims];
    for k in 0..take {
        let at = (k as u128 * n as u128 / take as u128) as usize * dims;
        sum.iter_mut().zip(&vecs[at..at + dims]).for_each(|(s, &x)| *s += x as f64);
    }
    sum.iter().map(|s| (s / take as f64) as f32).collect()
}

fn signed(x: &[f32], signs: &[f32], out: &mut [f32]) {
    for ((o, x), s) in out.iter_mut().zip(x).zip(signs) {
        *o = x * s;
    }
}

/// The Hadamard transform, unscaled, with its outputs in a fixed shuffled order. `y` is scratch; the result is in either.
fn hadamard<'a>(mut x: &'a mut [f32], mut y: &'a mut [f32]) -> &'a [f32] {
    let n = x.len();
    let mut left = n.trailing_zeros();
    if left % 2 == 1 {
        let (p, q) = y.split_at_mut(n / 2);
        for ((v, p), q) in x.as_chunks::<2>().0.iter().zip(p).zip(q) {
            (*p, *q) = (v[0] + v[1], v[0] - v[1]);
        }
        std::mem::swap(&mut x, &mut y);
        left -= 1;
    }
    while left > 0 {
        let (lo, hi) = y.split_at_mut(n / 2);
        let ((p, q), (r, s)) = (lo.split_at_mut(n / 4), hi.split_at_mut(n / 4));
        for ((((v, p), q), r), s) in x.as_chunks::<4>().0.iter().zip(p).zip(q).zip(r).zip(s) {
            let (a, b, c, d) = (v[0] + v[1], v[0] - v[1], v[2] + v[3], v[2] - v[3]);
            (*p, *q, *r, *s) = (a + c, b + d, a - c, b - d);
        }
        std::mem::swap(&mut x, &mut y);
        left -= 2;
    }
    x
}

/// The bits of the 160 largest scores. Looks only at those above 1.25 standard deviations, if they suffice.
fn largest(score: &[f32], order: &mut [u64]) -> [u8; 256] {
    const KEEP: usize = 160;
    let key = |x: f32, j: usize| {
        let b = x.to_bits();
        ((if b >> 31 == 1 { !b } else { b | 1 << 31 }) as u64) << 32 | j as u64
    };
    let mut squares = [0.0f32; 16];
    for c in score.as_chunks::<16>().0 {
        for k in 0..16 {
            squares[k] += c[k] * c[k];
        }
    }
    let cut = 1.25 * (squares.iter().sum::<f32>() / score.len() as f32).sqrt();
    let mut n = 0;
    for (j, &x) in score.iter().enumerate() {
        order[n] = key(x, j);
        n += (x > cut) as usize;
    }
    if n < KEEP {
        n = score.len();
        score.iter().enumerate().for_each(|(j, &x)| order[j] = key(x, j));
    }
    if n > KEEP {
        order[..n].select_nth_unstable(n - KEEP);
    }
    let mut out = [0u8; 256];
    for &e in &order[n - KEEP..n] {
        let bit = e as u32 as usize;
        out[bit >> 3] |= 1 << (bit & 7);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::shared;

    #[test]
    fn oph_preserves_jaccard_and_handles_short_text() {
        let a = "The quick brown fox jumps over the lazy dog near the quiet river bank today";
        let b = "The quick brown fox jumps over the lazy dog near the quiet river bank tomorrow";
        let c = "Quantum chromodynamics describes strong nuclear interactions between quarks and gluons";
        let (fa, fb, fc) = (oph_text(a, 4), oph_text(b, 4), oph_text(c, 4));
        assert_eq!(shared(&fa, &fa), 128);
        assert_eq!(shared(&fb, &fb), 128);
        let sh_ab = shared(&fa, &fb);
        let sh_ac = shared(&fa, &fc);
        assert!(sh_ab > 95, "near-duplicate shared bits too low: {sh_ab}");
        assert!(sh_ac < 25, "unrelated shared bits too high: {sh_ac}");
        let jb = sh_ab as f32 / (256 - sh_ab) as f32;
        assert!(oph_estimated_jaccard(jb) > 0.70);
    }

    #[test]
    fn sparse_replication_preserves_exact_tanimoto() {
        let a128: [u8; 128] = std::array::from_fn(|i| ((i * 37 + 11) & 0x55) as u8);
        let b128: [u8; 128] = std::array::from_fn(|i| ((i * 37 + 11) & 0x33) as u8);
        let inter_orig: u32 = a128.iter().zip(&b128).map(|(x, y)| (x & y).count_ones()).sum();
        let union_orig: u32 = a128.iter().zip(&b128).map(|(x, y)| (x | y).count_ones()).sum();

        let (fa, fb) = (adapt_sparse_bytes(&a128), adapt_sparse_bytes(&b128));
        let inter_256 = shared(&fa, &fb);
        let union_256 = shared(&fa, &fa) + shared(&fb, &fb) - inter_256;
        assert_eq!(inter_256, 2 * inter_orig);
        assert_eq!(union_256, 2 * union_orig);
    }

    #[test]
    fn fly_lsh_separates_high_cosine_from_orthogonal() {
        let v1: Vec<f32> = (0..384).map(|i| ((i as f32) * 0.17).sin()).collect();
        let v2: Vec<f32> = (0..384).map(|i| ((i as f32) * 0.17).sin() + 0.08 * ((i as f32) * 1.3).cos()).collect();
        let v3: Vec<f32> = (0..384).map(|i| ((i as f32) * 2.91).cos()).collect();
        let (f1, f2, f3) = (fly_f32(&v1), fly_f32(&v2), fly_f32(&v3));
        assert_eq!(shared(&f1, &f1), 160);
        assert!(shared(&f1, &f2) > 110);
        assert!(shared(&f1, &f3) < 40);
    }

    #[test]
    fn short_texts_differ() {
        assert_ne!(text_shingles("a b", 3), text_shingles("a c", 3));
        assert_eq!(text_shingles("a b", 3), text_shingles("A  B", 3));
        assert!(text_shingles("", 3).is_empty());
    }

    /// Normal values, from sums of uniform ones.
    fn normal(n: usize, seed: u64) -> Vec<f32> {
        let u = |k: u64| (mix64(seed << 40 | k) >> 40) as f32 / (1u64 << 24) as f32;
        (0..n as u64).map(|i| (0..12).map(|k| u(i * 12 + k)).sum::<f32>() - 6.0).collect()
    }

    #[test]
    fn dense_keeps_160_bits_for_any_width_and_value() {
        for d in [1, 3, 64, 100, 384, 1000, 1024, 1536, 4096] {
            let code = Dense::new(d);
            for x in [normal(d, 5), vec![0.0; d], vec![1.0; d], vec![f32::NAN; d]] {
                let r = code.row(&x);
                assert_eq!(shared(&r, &r), 160);
            }
        }
    }

    #[test]
    fn dense_ranks_by_cosine_even_with_a_ruling_dimension() {
        let (a, b, other) = (normal(1024, 1), normal(1024, 2), normal(1024, 3));
        let mixed = |w: f32| -> Vec<f32> { a.iter().zip(&b).map(|(a, b)| a * w + b * (1.0 - w * w).sqrt()).collect() };
        let code = Dense::new(1024);
        let near = |x: &[f32]| shared(&code.row(&a), &code.row(x));
        let s = [near(&mixed(0.95)), near(&mixed(0.8)), near(&mixed(0.5)), near(&other)];
        assert!(s[0] > s[1] && s[1] > s[2] && s[2] > s[3] && s[0] > 80 && s[3] < 35, "{s:?}");
        let spiky = |x: &[f32]| { let mut x = x.to_vec(); x[7] = 90.0; code.row(&x) };
        assert!(shared(&spiky(&a), &spiky(&other)) > shared(&code.row(&a), &code.row(&other)) + 40);
    }

    #[test]
    fn centring_removes_a_shared_mean() {
        let base = normal(384, 9);
        let vecs: Vec<f32> = (0..300).flat_map(|i| normal(384, 100 + i).into_iter().zip(&base).map(|(x, m)| x + 2.0 * m).collect::<Vec<_>>()).collect();
        let typical = |rows: &[[u8; 256]]| (0..299).map(|i| shared(&rows[i], &rows[i + 1])).sum::<u32>() as f64 / 299.0;
        let m = mean(&vecs, 384);
        let code = Dense::centred(m.clone());
        assert_eq!(code.mean(), Some(&m[..]));
        let (plain, centred) = (typical(&Dense::new(384).rows(&vecs, 3)), typical(&code.rows(&vecs, 3)));
        assert!(plain > 60.0 && centred < 20.0, "{plain} {centred}"); // chance is 12.5
        let by_hand: Vec<f32> = vecs[..384].iter().zip(&m).map(|(x, m)| x - m).collect();
        assert_eq!(code.row(&vecs[..384]), Dense::new(384).row(&by_hand));
        assert_eq!(code.rows(&vecs, 1), code.rows(&vecs, 7));
    }

    #[test]
    #[should_panic(expected = "wrong number of dimensions")]
    fn dense_refuses_a_vector_of_another_width() {
        Dense::new(384).row(&[0.0; 383]);
    }
}
