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
    text_shingles_with(text, ngram, false)
}

/// [`text_shingles`], where with `numbers_alike` every number counts as the same word: `3.5`, `1,200` and `7`
/// are equal, and so are `page12` and `page3`. Pages that differ only in a date, a price or a count are then
/// equal texts, as in datatrove, with which FineWeb was made.
pub fn text_shingles_with(text: &str, ngram: usize, numbers_alike: bool) -> Vec<u64> {
    // Dispatch once per document so the ordinary byte loop needs no number checks.
    if numbers_alike {
        shingles_impl::<true>(text, ngram)
    } else {
        shingles_impl::<false>(text, ngram)
    }
}

fn shingles_impl<const NUMBERS_ALIKE: bool>(text: &str, ngram: usize) -> Vec<u64> {
    let ngram = ngram.clamp(1, 16);
    let bytes = text.as_bytes();
    let mut words: Vec<u64> = Vec::with_capacity(bytes.len() / 5 + 4);
    let mut cur: u64 = 0xcbf2_9ce4_8422_2325;
    let mut in_word = false;
    let mut at = 0;

    while at < bytes.len() {
        let b = bytes[at];
        at += 1;
        if NUMBERS_ALIKE && b.is_ascii_digit() {
            // The digits, and one point or comma if digits follow it.
            while at < bytes.len() && bytes[at].is_ascii_digit() {
                at += 1;
            }
            if at + 1 < bytes.len() && matches!(bytes[at], b'.' | b',') && bytes[at + 1].is_ascii_digit() {
                at += 1;
                while at < bytes.len() && bytes[at].is_ascii_digit() {
                    at += 1;
                }
            }
            cur = (cur ^ b'0' as u64).wrapping_mul(0x0100_0000_01b3);
            in_word = true;
            continue;
        }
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
}
