//! Exact edit distance of two whole proteins, 64 letters at a time (Myers 1999, Hyyrö 2003).

/// A protein prepared for comparison with many others.
pub struct Pattern { len: usize, blocks: usize, eq: Vec<[u64; 32]> }

impl Pattern {
    pub fn new(p: &[u8]) -> Self {
        let blocks = p.len().div_ceil(64);
        let mut eq = vec![[0u64; 32]; blocks];
        for (i, &c) in p.iter().enumerate() { eq[i / 64][(c & 31) as usize] |= 1 << (i % 64) }
        Pattern { len: p.len(), blocks, eq }
    }

    /// The distance, or `None` if it is over `most`.
    pub fn distance(&self, text: &[u8], most: usize, state: &mut Vec<(u64, u64)>) -> Option<usize> {
        if self.len.abs_diff(text.len()) > most { return None }
        if self.len == 0 { return Some(text.len()) }
        state.clear();
        state.resize(self.blocks, (!0, 0));
        let last = (self.len - 1) % 64;
        let mut score = self.len as i64;
        for (j, &c) in text.iter().enumerate() {
            let c = (c & 31) as usize;
            let mut h = 1i64;
            for (b, (pv, mv)) in state.iter_mut().enumerate() {
                let mut eq = self.eq[b][c];
                let xv = eq | *mv;
                eq |= (h < 0) as u64;
                let xh = ((eq & *pv).wrapping_add(*pv) ^ *pv) | eq;
                let (mut ph, mut mh) = (*mv | !(xh | *pv), *pv & xh);
                let top = if b + 1 == self.blocks { last } else { 63 };
                let out = (ph >> top & 1) as i64 - (mh >> top & 1) as i64;
                ph = ph << 1 | (h > 0) as u64;
                mh = mh << 1 | (h < 0) as u64;
                *pv = mh | !(xv | ph);
                *mv = ph & xv;
                h = out;
            }
            score += h;
            if score - (text.len() - 1 - j) as i64 > most as i64 { return None }
        }
        (score as usize <= most).then_some(score as usize)
    }
}

/// The same answer as `Pattern::distance`, from only the diagonals that a distance of `most` can reach (Ukkonen 1985, Hyyrö 2003).
pub fn banded(a: &[u8], b: &[u8], most: usize, room: &mut (Vec<[u64; 32]>, Vec<(u64, u64)>)) -> Option<usize> {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let apart = long.len() - short.len();
    if apart > most { return None }
    let above = (most - apart) / 2;
    let words = most / 64 + 1;
    let (eq, state) = room;
    // The table starts `pad` words before the first letter, so that a window may start there too.
    let pad = above.div_ceil(64);
    eq.clear();
    eq.resize(pad + long.len().div_ceil(64) + words + 2, [0; 32]);
    for (i, &c) in long.iter().enumerate() { eq[pad + i / 64][(c & 31) as usize] |= 1 << (i % 64) }
    // Bit k is row j + 1 + k - above; rows up to 0 fall by one each, the others rise.
    state.clear();
    state.extend((0..words).map(|w| {
        let falls = above.saturating_sub(w * 64);
        let pv = if falls >= 64 { 0 } else { !0u64 << falls };
        (pv, !pv)
    }));
    let (aim, bit) = ((above + apart) / 64, (above + apart) % 64);
    let mut score = apart;
    for (j, &c) in short.iter().enumerate() {
        let (at, c) = (j + pad * 64 - above, (c & 31) as usize);
        let (first, by) = (at / 64, at % 64);
        let d0_of = |w: usize, (pv, mv): (u64, u64), carry: &mut bool| {
            let own = (((eq[first + w + 1][c] as u128) << 64 | eq[first + w][c] as u128) >> by) as u64;
            let (sum, one) = (own & pv).overflowing_add(pv);
            let (sum, two) = sum.overflowing_add(*carry as u64);
            *carry = one | two;
            (sum ^ pv) | own | mv
        };
        let mut carry = false;
        let mut d0 = d0_of(0, state[0], &mut carry);
        for w in 0..words {
            let next = if w + 1 < words { d0_of(w + 1, state[w + 1], &mut carry) } else { 0 };
            if w == aim { score += (d0 >> bit & 1 == 0) as usize }
            let (pv, mv) = state[w];
            let (ph, mh) = (mv | !(d0 | pv), d0 & pv);
            let down = d0 >> 1 | next << 63;
            state[w] = (mh | !(down | ph), down & ph);
            d0 = next;
        }
        if score > most { return None }
    }
    Some(score)
}

/// Most differences that leave a similarity of `least`: 1 - distance / longer length.
pub fn most(a: usize, b: usize, least: f64) -> usize { ((1.0 - least) * a.max(b) as f64 + 1e-9) as usize }

#[test]
fn as_the_simple_way() {
    let mut x = 7u64;
    let mut random = |n: usize| { x = fastscan::encode::mix64(x + 1); x as usize % n };
    let (mut state, mut table) = (Vec::new(), Default::default());
    for round in 0..3000 {
        let n = [5, 64, 65, 128, 300, 900][round % 6] + random(3);
        let a: Vec<u8> = (0..n).map(|_| b'A' + random(if round % 2 == 0 { 3 } else { 20 }) as u8).collect();
        let mut b = a.clone();
        for _ in 0..random(n) { match (random(3), random(b.len().max(1))) {
            (0, at) if b.len() > 1 => { b.remove(at); }
            (1, at) => b.insert(at.min(b.len()), b'A' + random(20) as u8),
            (_, at) if at < b.len() => b[at] = b'A' + random(20) as u8,
            _ => {}
        } }
        let mut row: Vec<usize> = (0..=b.len()).collect();
        for i in 0..a.len() {
            let mut corner = row[0];
            row[0] = i + 1;
            for j in 0..b.len() {
                let best = (corner + (a[i] != b[j]) as usize).min(row[j] + 1).min(row[j + 1] + 1);
                corner = row[j + 1];
                row[j + 1] = best;
            }
        }
        let want = row[b.len()];
        assert_eq!(Pattern::new(&a).distance(&b, 10_000, &mut state), Some(want));
        assert_eq!(Pattern::new(&a).distance(&b, want, &mut state), Some(want));
        if want > 0 { assert_eq!(Pattern::new(&a).distance(&b, want - 1, &mut state), None) }
        for most in [want.saturating_sub(1), want, want + 1, want + 7, 63, 64, 130, 200] {
            { assert_eq!(banded(&a, &b, most, &mut table), (want <= most).then_some(want), "{} {} {most}", a.len(), b.len()) }
        }
    }
}
