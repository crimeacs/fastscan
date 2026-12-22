//! Seeds: pairs of rows that are probably similar, because the same few bits are set in both.
//!
//! Every row gets keys, and each key stands for a small set of its bits. Two rows of 200 bits that
//! share 115 have a given bit of one in common with chance 0.58, while a min-hash agrees with
//! chance 0.40 only, so far fewer keys find a pair than min-hash tables would need. To list sets
//! cheaply, a row's bits are first permuted at random. Then `row & rotated row` has all pairs of
//! bits at one distance, and each set is extended by bits from a word that depends on the set.
//!
//! Rows with a common key are compared by a sketch, which rejects most accidental mates.

use crate::par;
use crate::simd::{LANES, Sketch, Words, close, differ, positions, sketch, swap_bits};

/// Rows per chunk of keys. An entry keeps a row's place in its chunk in the low bits.
const CHUNK: usize = 1 << 13;
/// Entries of a typical part of the keys. A part and its sketches stay close to the core.
const PART: usize = 4096;
/// Slots for the keys of a part.
const SLOTS: usize = 1 << 13;
/// Parts per job.
const GROUP: usize = 64;
/// Up to so many rows, keys of four bits are best. Beyond, too many rows share them.
const SMALL: usize = 1 << 17;
/// Rounds that permute the bits for the sketch, and again before the first keys.
const MIX: usize = 5;
const REMIX: usize = 2;
const MAX_STARTS: usize = 8;
/// Lanes of sketches in which a pair may differ beyond the expected number, whose standard
/// deviation is five lanes.
const SLACK: f64 = 8.0;

/// Masks and turns for `swap_bits`.
type Round = ([u64; 16], [u64; 16]);

/// How sets of bits are listed.
#[derive(Clone, Copy)]
struct Kind {
    /// Whether sets start with, and end by, pairs of bits at a fixed distance, or single bits.
    pairs: bool,
    /// Whether there is an end, chosen from a whole word.
    end: bool,
    /// Bits of a word that may extend a set in between, or none.
    field: u32,
    /// Common keys that a wanted pair needs, counting only the first way to extend a set.
    meetings: f64,
}

/// From the most to the least selective.
const KINDS: [Kind; 5] = [
    Kind { pairs: true, field: 13, end: true, meetings: 0.65 },
    Kind { pairs: true, field: 0, end: true, meetings: 1.9 },
    Kind { pairs: false, field: 13, end: true, meetings: 1.9 },
    Kind { pairs: false, field: 0, end: true, meetings: 1.9 },
    Kind { pairs: false, field: 0, end: false, meetings: 1.9 },
];

/// Chance that the first bit found among `width` places is the same in two rows, if they have a
/// bit set with chance `own`, and both have it with chance `common`.
fn agree(common: f64, own: f64, width: i32) -> f64 {
    let either = (2.0 * own - common).max(1e-9);
    common / either * (1.0 - (1.0 - either).powi(width))
}

impl Kind {
    /// Common keys per start.
    fn rate(&self, common: f64, own: f64) -> f64 {
        let ends = |width| if self.pairs { agree(common * common, own * own, width) } else { agree(common, own, width) };
        let between = if self.field > 0 { agree(common, own, self.field as i32) } else { 1.0 };
        64.0 * ends(32) * between * if self.end { ends(64) } else { 1.0 }
    }
}

/// What suits rows of which wanted pairs share `least` bits.
struct Plan {
    kind: Kind,
    starts: usize,
    parts: usize,
    /// Lanes in which the sketches of a pair with `least` common bits differ on average.
    lanes: f64,
}

impl Plan {
    fn new(count: usize, least: f64, ones: f64) -> Self {
        let own = (ones / 2048.0).min(1.0);
        let common = (least / 2048.0).min(own);
        let starts = |kind: &Kind| (kind.meetings / kind.rate(common, own).max(1e-9)).ceil() as usize;
        let kinds = &KINDS[(count <= SMALL) as usize..];
        let kind = *kinds.iter().find(|kind| starts(kind) <= MAX_STARTS).unwrap_or(&KINDS[KINDS.len() - 1]);
        let starts = starts(&kind).clamp(1, MAX_STARTS);
        // Second ways to extend a set about double the number of keys.
        let keys = 2.0 * starts as f64 * kind.rate(own, own);
        let parts = (count as f64 * keys / PART as f64) as usize;
        Plan { kind, starts, parts: parts.next_power_of_two().clamp(GROUP, 1 << 16), lanes: apart(common, own) }
    }
}

/// Lanes in which two sketches differ on average. A lane has the first set bit among 16, modulo 4.
fn apart(common: f64, own: f64) -> f64 {
    let either = 2.0 * own - common;
    let mut chance = 0.0;
    for first in 0..16 {
        for second in (first + 1..=16).filter(|second| (second - first) % 4 != 0) {
            let last = if second < 16 { own } else { 1.0 };
            chance += (1.0 - either).powi(first) * (either - common) * (1.0 - own).powi(second - first - 1) * last;
        }
    }
    chance * LANES as f64
}

struct Chunk {
    /// Entries by part, then by row: the key's bits after those that choose the part, then the row.
    entries: Vec<u32>,
    /// The start of each part, and the end of the last.
    starts: Vec<u32>,
}

/// Well mixed top bits.
#[inline(always)]
fn spread(x: u32) -> u32 {
    ((x as u64).wrapping_mul(0x9e3779b97f4a7c15) >> 32) as u32
}

/// Pseudorandom numbers (splitmix64).
fn rounds<const N: usize>() -> [Round; N] {
    let mut state = 0u64;
    let mut random = || {
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        let x = (state ^ (state >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        let x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    };
    std::array::from_fn(|_| (std::array::from_fn(|_| random()), std::array::from_fn(|_| random() % 64)))
}

/// Set where both the bit and the one at a fixed distance are set.
#[inline(always)]
fn pairs(a: &Words, by: usize, turn: u32) -> Words {
    let mut twice = [0; 64];
    twice[..32].copy_from_slice(a);
    twice[32..].copy_from_slice(a);
    let other: &Words = twice[by..].first_chunk().unwrap();
    std::array::from_fn(|k| a[k] & other[k].rotate_left(turn))
}

/// Extends every set by the bits of a word that the set chooses, at most two ways. Writes the new
/// sets to the front of `to` and returns their number.
#[inline(always)]
fn extend(from: &[u32], words: &Words, mask: u64, to: &mut [u32]) -> usize {
    let mut size = 0;
    let to = &mut to[..2 * from.len() + 2];
    for &set in from {
        let field = words[(set >> 27) as usize].rotate_right(set >> 21) & mask;
        let rest = field & field.wrapping_sub(1);
        to[size] = spread(set ^ field.trailing_zeros());
        size += (field != 0) as usize;
        to[size] = spread(set ^ rest.trailing_zeros());
        size += (rest != 0) as usize;
    }
    size
}

/// Room for the keys of a row: 64 first sets per start, each extended twice in two ways.
type Keys = [u32; 256 * MAX_STARTS + 2];

/// Writes the keys of a row, given its permuted bits, to the front of `keys`. Returns their number.
#[inline(never)]
fn list_keys(words: &Words, rounds: &[Round], plan: &Plan, keys: &mut Keys) -> usize {
    let (first, rest) = rounds.split_at(REMIX);
    let mut mixed = first.iter().fold(*words, |words, round| swap_bits(&words, &round.0, &round.1));
    let mut size = 0;
    for (s, round) in rest.iter().enumerate().take(plan.starts) {
        mixed = swap_bits(&mixed, &round.0, &round.1);
        let (mut sets, mut wider) = ([0; 64], [0; 130]);
        let salt = (s * 4096) as u32;
        let (count, last) = if plan.kind.pairs {
            (positions(&pairs(words, 1 + 3 * s, 7 + 11 * s as u32), salt, &mut sets), pairs(&mixed, 5 + 2 * s, 23 + 9 * s as u32))
        } else {
            (positions(words, salt, &mut sets), swap_bits(&mixed, &rounds[0].0, &rounds[0].1))
        };
        size += if plan.kind.field > 0 {
            let count = extend(&sets[..count], &mixed, (1 << plan.kind.field) - 1, &mut wider);
            extend(&wider[..count], &last, !0, &mut keys[size..])
        } else if !plan.kind.end {
            keys[size..][..count].copy_from_slice(&sets[..count]);
            count
        } else {
            extend(&sets[..count], &last, !0, &mut keys[size..])
        };
    }
    size
}

/// Turns counts into starts.
fn starts(counts: &mut [u32]) {
    let mut sum = 0;
    for count in counts {
        (*count, sum) = (sum, sum + *count);
    }
}

/// Turns ends, as left behind by a counting sort whose last count is zero, into starts and the end.
fn ends_to_starts(ends: &mut [u32]) {
    ends.rotate_right(1);
    ends[0] = 0;
}

/// Keys and sketches of a chunk of rows.
fn chunk(rows: &[[u8; 256]], active: &[bool], rounds: &[Round], plan: &Plan) -> (Chunk, Vec<Sketch>) {
    let (first, rest) = rounds.split_at(MIX);
    let mut sketches = Vec::with_capacity(rows.len());
    let mut all = Vec::with_capacity(rows.len() * 40);
    let mut ends = Vec::with_capacity(rows.len());
    let mut keys = [0; 256 * MAX_STARTS + 2];
    for (row, &active) in rows.iter().zip(active) {
        let words = std::array::from_fn(|k| u64::from_le_bytes(row.as_chunks::<8>().0[k]));
        let words = first.iter().fold(words, |words, round| swap_bits(&words, &round.0, &round.1));
        sketches.push(sketch(&words));
        if active {
            let size = list_keys(&words, rest, plan, &mut keys);
            all.extend_from_slice(&keys[..size]);
        }
        ends.push(all.len());
    }
    // Counting sort by part.
    let bits = plan.parts.ilog2();
    let part = |key: u32| (key >> (32 - bits)) as usize;
    let mut at = vec![0u32; plan.parts + 1];
    all.iter().for_each(|&key| at[part(key)] += 1);
    starts(&mut at);
    let mut entries = vec![0; all.len()];
    let mut from = 0;
    for (r, &end) in ends.iter().enumerate() {
        for &key in &all[from..end] {
            let at = &mut at[part(key)];
            entries[*at as usize] = key << bits & !(CHUNK as u32 - 1) | r as u32;
            *at += 1;
        }
        from = end;
    }
    ends_to_starts(&mut at);
    (Chunk { entries, starts: at }, sketches)
}

/// Pairs `[i, j]` by span of `i`, and the start of each span.
pub struct Seeds {
    pairs: Vec<[u32; 2]>,
    starts: Vec<u32>,
}

impl Seeds {
    pub fn of(&self, span: usize) -> &[[u32; 2]] {
        &self.pairs[self.starts[span] as usize..self.starts[span + 1] as usize]
    }
}

/// Finds pairs `i <= j` of `active` rows that probably share `least` bits, where rows have about
/// `ones` bits. A pair may be listed several times. In a run of nearly equal rows, `(i, j)` may be
/// left out if `(i, j - 1)` is there and `i + near < j`.
pub fn seeds(rows: &[[u8; 256]], active: &[bool], least: f64, ones: f64, near: u32, span: usize, threads: usize) -> Vec<Seeds> {
    let plan = Plan::new(rows.len(), least, ones);
    let rounds: [Round; MIX + REMIX + MAX_STARTS] = rounds();
    let count = rows.len().div_ceil(CHUNK);
    let hashed = par::jobs(count, threads, || (), |_, c| {
        let range = c * CHUNK..rows.len().min((c + 1) * CHUNK);
        chunk(&rows[range.clone()], &active[range], &rounds, &plan)
    });
    let mut chunks = Vec::with_capacity(count);
    let mut sketches = Vec::with_capacity(rows.len());
    for (chunk, some) in hashed {
        chunks.push(chunk);
        sketches.extend(some);
    }
    let limits = Limits::new(plan.lanes, near);
    par::jobs(plan.parts / GROUP, threads, || (Part::default(), Vec::new()), |(part, pairs), group| {
        let mut count = 0;
        for p in group * GROUP..(group + 1) * GROUP {
            part.load(&chunks, &sketches, p);
            count = part.mates(&limits, p, pairs, count);
        }
        // Counting sort by span.
        let pairs = &pairs[..count];
        let mut at = vec![0; rows.len().div_ceil(span) + 1];
        pairs.iter().for_each(|pair| at[pair[0] as usize / span] += 1);
        starts(&mut at);
        let mut sorted = vec![[0; 2]; count];
        for pair in pairs {
            let at = &mut at[pair[0] as usize / span];
            sorted[*at as usize] = *pair;
            *at += 1;
        }
        ends_to_starts(&mut at);
        Seeds { pairs: sorted, starts: at }
    })
}

/// Which pairs to report, by the lanes in which their sketches differ.
struct Limits {
    most: u8,
    /// Of every eight parts, how many report such a pair. The more similar two rows are, the more
    /// keys they share, and few reports are enough.
    parts: [u8; LANES + 1],
    /// Rows that differ in fewer lanes are nearly equal.
    alike: usize,
    near: u32,
}

impl Limits {
    fn new(lanes: f64, near: u32) -> Self {
        let parts = std::array::from_fn(|apart| match apart as f64 / lanes {
            ..0.48 => 1,
            ..0.67 => 2,
            ..0.81 => 4,
            _ => 8,
        });
        Limits { most: (lanes + SLACK) as u8, parts, alike: (0.35 * lanes) as usize, near }
    }
}

/// The entries of one part whose slot holds several, ordered by slot, then by row.
#[derive(Default)]
struct Part {
    rows: Vec<u32>,
    sketches: Vec<Sketch>,
    /// The start and end of each slot.
    slots: Vec<(u32, u32)>,
    /// A row's place, that of the first of eight later ones, and which of those are close.
    hits: Vec<(u32, u32, u8)>,
}

impl Part {
    #[inline(never)]
    fn load(&mut self, chunks: &[Chunk], sketches: &[Sketch], part: usize) {
        let slices = || chunks.iter().map(|chunk| &chunk.entries[chunk.starts[part] as usize..chunk.starts[part + 1] as usize]);
        let slot = |entry: u32| (entry >> (32 - SLOTS.ilog2())) as usize;
        let size: usize = slices().map(<[u32]>::len).sum();
        let mut at = [0u32; SLOTS];
        slices().for_each(|slice| slice.iter().for_each(|&entry| at[slot(entry)] += 1));
        self.slots.clear();
        self.slots.resize(size / 2 + 1, (0, 0));
        let (mut sum, mut open) = (0, 0);
        for at in &mut at {
            let count = *at;
            self.slots[open] = (sum, sum + count);
            // Entries that are alone in their slot all go to one spare place at the end.
            let several = count > 1;
            *at = if several { sum } else { u32::MAX };
            open += several as usize;
            sum += if several { count } else { 0 };
        }
        self.slots.truncate(open);
        self.rows.resize(size + 1, 0);
        for (c, slice) in slices().enumerate() {
            for &entry in slice {
                let at = &mut at[slot(entry)];
                self.rows[(*at as usize).min(size)] = (c * CHUNK) as u32 + entry % CHUNK as u32;
                *at = at.saturating_add(1);
            }
        }
        self.sketches.clear();
        self.sketches.extend(self.rows[..sum as usize].iter().map(|&row| sketches[row as usize]));
        // Spare entries, because sketches are compared in groups of eight.
        self.sketches.resize(sum as usize + 8, [0; 2]);
    }

    /// Writes the close pairs to `pairs` from `count` on, and returns the new count.
    #[inline(never)]
    fn mates(&mut self, limits: &Limits, part: usize, pairs: &mut Vec<[u32; 2]>, mut count: usize) -> usize {
        let Part { rows, sketches, slots, hits } = self;
        let mut size = 0;
        for &(start, end) in &*slots {
            for a in start..end - 1 {
                let (own, others) = sketches[a as usize..end as usize + 8].split_first().unwrap();
                let left = (end - a - 1) as usize;
                let others = &others.as_chunks::<8>().0[..left.div_ceil(8)];
                if hits.len() < size + others.len() {
                    hits.resize(2 * size + others.len() + 1024, (0, 0, 0));
                }
                let room = &mut hits[size..][..others.len()];
                let mut used = 0;
                for (k, eight) in others.iter().enumerate() {
                    let valid = 0xff >> (8 - (left - 8 * k).min(8));
                    let hit = close(own, eight, limits.most) & valid;
                    room[used] = (a, a + 1 + 8 * k as u32, hit);
                    used += (hit != 0) as usize;
                }
                size += used;
            }
        }
        for &(a, first, mut hit) in &hits[..size] {
            let i = rows[a as usize];
            while hit != 0 {
                let at = (first + hit.trailing_zeros()) as usize;
                hit &= hit - 1;
                let j = rows[at];
                let apart = differ(&sketches[a as usize], &sketches[at]) as usize;
                let led = apart < limits.alike && j - i > limits.near && rows[at - 1] == j - 1;
                if pairs.len() <= count {
                    pairs.resize(2 * count + 1024, [0; 2]);
                }
                pairs[count] = [i, j];
                count += (part % 8 < limits.parts[apart] as usize && !led) as usize;
            }
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Permuting loses no bits, and the expected numbers of lanes and keys are about right.
    #[test]
    fn plans_match_random_rows() {
        let rounds: [Round; MIX + REMIX + MAX_STARTS] = rounds();
        let mut state = 5u64;
        for (least, ones, count) in [(115, 200, 1 << 20), (115, 200, 5000), (58, 100, 5000), (18, 30, 5000), (2, 3, 5000), (900, 1200, 5000)] {
            let plan = Plan::new(count, least as f64, ones as f64);
            let (mut lanes, mut common) = (0, 0);
            for _ in 0..300 {
                // Two rows: the first `least` bits of a random order, then different ones for each.
                let mut order: Vec<u64> = (0..2048).map(|bit| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    state >> 32 << 32 | bit
                }).collect();
                order.sort_unstable();
                let row = |from: usize| {
                    let mut words = [0u64; 32];
                    order[..least].iter().chain(&order[from..from + ones - least]).for_each(|bit| words[*bit as usize % 2048 / 64] |= 1 << (bit % 64));
                    let mixed = rounds[..MIX].iter().fold(words, |words, round| swap_bits(&words, &round.0, &round.1));
                    assert_eq!(mixed.iter().map(|word| word.count_ones() as usize).sum::<usize>(), ones);
                    let mut keys = [0; 256 * MAX_STARTS + 2];
                    let size = list_keys(&mixed, &rounds[MIX..], &plan, &mut keys);
                    (sketch(&mixed), keys[..size].to_vec())
                };
                let (a, b) = (row(least), row(ones));
                lanes += differ(&a.0, &b.0);
                common += a.1.iter().filter(|key| b.1.contains(key)).count();
            }
            let (lanes, common) = (lanes as f64 / 300.0, common as f64 / 300.0);
            assert!((lanes - plan.lanes).abs() < 2.0, "{lanes} and {} lanes", plan.lanes);
            assert!(common > 0.9 * plan.kind.meetings, "{common} common keys");
        }
    }
}
