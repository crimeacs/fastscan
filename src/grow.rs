//! Grows seeds into complete groups of similar pairs.
//!
//! Rows are overlapping windows of one record, so when rows `i` and `j` are similar, some of the
//! pairs one step away usually are too: `(i±1, j)`, `(i, j±1)`, `(i+1, j+1)` and `(i-1, j-1)`.
//! Testing the steps around every similar pair, also around those a little below the wanted
//! similarity (bridges), finds what the tables missed.

use crate::par;
use crate::seeds::{Seeds, Tally, starts};
use crate::simd::{Fold, prefetch, shared};

/// Pairs to read ahead of the one at work.
const AHEAD: usize = 24;

#[derive(Clone, Copy)]
pub struct Rule {
    /// Shared bits of a wanted pair.
    pub least: u32,
    /// Shared bits of a pair whose steps are tested, at most `least`.
    pub bridge: u32,
    pub near: u32,
    /// Bits in which the folds of a pair worth reading may differ.
    pub most: u32,
}

/// Rows `i` per job. Pairs do not grow across jobs, so this must be long compared to a group. A row
/// in its job, above the partner, fits in 32 bits.
pub fn span(rows: usize) -> usize {
    1 << rows.max(2).ilog2().abs_diff(31).min(7)
}

/// A set of pairs, by tiles of 8 x 8. Neighbours are mostly in one tile, and found together.
struct Tiles {
    /// Numbers of the tiles, all above zero, and their pairs, a bit each. Zeros are free places. The
    /// first `1 << bits` places are in use, and at most half of them are taken.
    places: Vec<(u32, u64)>,
    bits: u32,
    size: usize,
}

impl Tiles {
    /// Empties the set, and makes room for `room` tiles.
    fn clear(&mut self, room: usize) {
        self.size = 0;
        self.bits = (2 * room).next_power_of_two().ilog2().max(10);
        if self.places.len() < 1 << self.bits {
            self.places = vec![(0, 0); 1 << self.bits];
        } else {
            self.places[..1 << self.bits].fill((0, 0));
        }
    }

    /// Makes room for `more` tiles.
    fn reserve(&mut self, more: usize) {
        if 2 * (self.size + more) > 1 << self.bits {
            let old = self.places[..1 << self.bits].to_vec();
            self.clear(self.size + more);
            old.into_iter().filter(|place| place.0 > 0).for_each(|(tile, pairs)| { self.add(tile, pairs); });
        }
    }

    /// Adds pairs of a tile, and returns the new ones. There must be room.
    #[inline(always)]
    fn add(&mut self, tile: u32, pairs: u64) -> u64 {
        let places = &mut self.places[..1 << self.bits];
        let last = places.len() - 1;
        let mut at = (tile.wrapping_mul(0x9e3779b1) >> (32 - self.bits)) as usize;
        while places[at & last].0 != tile && places[at & last].0 != 0 {
            at += 1;
        }
        let place = &mut places[at & last];
        let new = pairs & !place.1;
        self.size += (place.0 == 0) as usize;
        *place = (tile, place.1 | pairs);
        new
    }
}

/// The part of the search that one job does. A pair is one number, a row counted from `start`, above
/// its partner. It is not zero, because the partner is not.
struct Job<'a> {
    rows: &'a [[u8; 256]],
    folds: &'a [Fold],
    rule: Rule,
    start: usize,
    /// Rows, and bits of a partner.
    size: u32,
    shift: u32,
    /// Bits of a tile's place in its row of tiles.
    across: u32,
}

/// Every pair `i + near <= j` with enough shared bits that seeds lead to, once each.
pub fn grow(rows: &[[u8; 256]], folds: &[Fold], seeds: &[Seeds], rule: Rule, threads: usize) -> Vec<Vec<(u32, u32, u32)>> {
    grow_counted(rows, folds, seeds, rule, threads, &Tally::default())
}

/// `grow`, which adds its comparisons to `tally`.
pub(crate) fn grow_counted(rows: &[[u8; 256]], folds: &[Fold], seeds: &[Seeds], rule: Rule, threads: usize, tally: &Tally) -> Vec<Vec<(u32, u32, u32)>> {
    let span = span(rows.len());
    let state = || (Tiles { places: Vec::new(), bits: 0, size: 0 }, Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    par::jobs(rows.len().div_ceil(span), threads, state, |(known, pairs, next, joined, tiles, out), part| {
        let start = part * span;
        let job = Job { rows, folds, rule, start, size: span.min(rows.len() - start) as u32, shift: 32 - span.ilog2(), across: (rows.len() / 8 + 2).next_power_of_two().ilog2() };
        out.clear();
        job.collect(seeds.iter().map(|table| table.span(part)), known, joined, tiles);
        job.list(tiles, next);
        let (mut compared, mut checked) = (0, 0);
        while !next.is_empty() {
            checked += next.len() as u64;
            job.read(next, out);
            job.steps(next, known, joined, tiles);
            job.list(tiles, pairs);
            compared += pairs.len() as u64;
            job.sift(pairs, next);
        }
        tally.add(compared, checked);
        out.to_vec()
    })
}

impl Job<'_> {
    fn split(&self, pair: u32) -> (usize, usize) {
        (self.start + (pair as u64 >> self.shift) as usize, (pair as u64 & ((1 << self.shift) - 1)) as usize)
    }

    /// Lists the pairs in tiles that are inside the job and not too near.
    fn list(&self, tiles: &[(u32, u64)], pairs: &mut Vec<u32>) {
        pairs.clear();
        pairs.resize(tiles.iter().map(|tile| tile.1.count_ones() as usize).sum::<usize>() + 4, 0);
        let (size, count) = (self.size, self.rows.len() as u64);
        let first = self.start as u64 + self.rule.near as u64;
        let mut found = 0;
        for &(tile, mut left) in tiles {
            let (row, column) = (((tile - 1) >> self.across) * 8, ((tile - 1) & ((1 << self.across) - 1)) * 8);
            // Always tries four pairs. Tiles with more are rare.
            while left != 0 {
                for _ in 0..4 {
                    let bit = left.trailing_zeros();
                    let (own, j) = ((row + bit / 8).wrapping_sub(1), column + bit % 8);
                    pairs[found] = ((own as u64) << self.shift) as u32 | j;
                    found += ((left != 0) & (own < size) & ((j as u64) < count) & (first + own as u64 <= j as u64)) as usize;
                    left &= left.wrapping_sub(1);
                }
            }
        }
        pairs.truncate(found);
    }

    /// The tiles of all seeds, ordered roughly by partner, so that reading finds most rows in the
    /// cache. Steps stay near the pairs they start from, so later lists are in good order, too.
    fn collect<'s>(&self, seeds: impl Iterator<Item = &'s [u32]>, known: &mut Tiles, all: &mut Vec<(u32, u64)>, tiles: &mut Vec<(u32, u64)>) {
        let seeds: Vec<_> = seeds.inspect(|own| own.chunks(16).for_each(|line| prefetch(&line[0]))).collect();
        // Most pairs come several times, and share tiles.
        known.clear(seeds.iter().map(|own| own.len()).sum::<usize>() / 4);
        for own in seeds {
            known.reserve(own.len());
            for &pair in own {
                let (tile, bit) = self.locate(pair);
                known.add(tile, bit);
            }
        }
        all.clear();
        all.resize(known.size + 1, (0, 0));
        let mut size = 0;
        for &place in &known.places[..1 << known.bits] {
            all[size] = place;
            size += (place.0 > 0) as usize;
        }
        all.truncate(size);
        const NEAR: u32 = 6;
        let place = |tile: u32| (((tile - 1) & ((1 << self.across) - 1)) >> NEAR) as usize;
        let mut ends = vec![0; (self.rows.len() >> 3 >> NEAR) + 1];
        all.iter().for_each(|&(tile, _)| ends[place(tile)] += 1);
        starts(&mut ends);
        tiles.clear();
        tiles.resize(size, (0, 0));
        for &(tile, pairs) in &*all {
            let at = &mut ends[place(tile)];
            tiles[*at as usize] = (tile, pairs);
            *at += 1;
        }
    }

    /// The tile of a pair, and its bit there. Rows in tiles count from 1, to have one before the first.
    fn locate(&self, pair: u32) -> (u32, u64) {
        let (row, j) = ((pair as u64 >> self.shift) as u32 + 1, (pair as u64 & ((1 << self.shift) - 1)) as u32);
        (((row >> 3) << self.across) + (j >> 3) + 1, 1 << (row % 8 * 8 + j % 8))
    }

    /// Lists untested steps from bridges.
    fn steps(&self, bridges: &[u32], known: &mut Tiles, joined: &mut Vec<(u32, u64)>, tiles: &mut Vec<(u32, u64)>) {
        // Bridges that follow each other are often in one tile. They take their steps together.
        joined.clear();
        joined.resize(bridges.len() + 1, (0, 0));
        let mut last = 0;
        for &pair in bridges {
            let (tile, bit) = self.locate(pair);
            last += (joined[last].0 != tile) as usize;
            joined[last] = (tile, joined[last].1 | bit);
        }
        // Then all steps by tile, and then the new ones. These flat loops have no branches.
        tiles.clear();
        tiles.resize(7 * last, (0, 0));
        let mut size = 0;
        for &(tile, own) in &joined[1..=last] {
            // The pairs in the first column and in the last one step into the tiles beside.
            const FIRST: u64 = 0x0101010101010101;
            let (start, end) = (own & FIRST, own >> 7 & FIRST);
            let (on, back) = ((own ^ end << 7) << 1, (own ^ start) >> 1);
            let (above, below) = (tile.wrapping_sub(1 << self.across), tile + (1 << self.across));
            for (tile, steps) in [
                (tile, own << 8 | own >> 8 | on | back | on << 8 | back >> 8),
                (tile + 1, end | end << 8),
                (tile - 1, start << 7 | start << 7 >> 8),
                (below, own >> 56 | on >> 56),
                (above, own << 56 | back << 56),
                (below + 1, end >> 56),
                (above.wrapping_sub(1), start << 63),
            ] {
                tiles[size] = (tile, steps);
                size += (steps != 0) as usize;
            }
        }
        let mut found = 0;
        for at in 0..size {
            // Few of these tiles are new, so there is no room for all at once.
            if at % 256 == 0 { known.reserve(256) }
            let (tile, steps) = tiles[at];
            let new = known.add(tile, steps);
            tiles[found] = (tile, new);
            found += (new != 0) as usize;
        }
        tiles.truncate(found);
    }

    /// Outputs the wanted ones among `pairs`, and keeps only bridges.
    fn read(&self, pairs: &mut Vec<u32>, out: &mut Vec<(u32, u32, u32)>) {
        let (rows, rule) = (self.rows, self.rule);
        let mut size = 0;
        let first = out.len();
        out.resize(first + pairs.len(), (0, 0, 0));
        let mut found = first;
        for at in 0..pairs.len() {
            // The few rows of the job stay in the cache, their partners do not.
            let ahead = &rows[self.split(pairs[(at + AHEAD).min(pairs.len() - 1)]).1];
            prefetch(&ahead[0]);
            prefetch(&ahead[128]);
            let pair = pairs[at];
            let (i, j) = self.split(pair);
            let bits = shared(&rows[i], &rows[j]);
            pairs[size] = pair;
            size += (bits >= rule.bridge) as usize;
            out[found] = (i as u32, j as u32, bits);
            found += (bits >= rule.least) as usize;
        }
        out.truncate(found);
        pairs.truncate(size);
    }

    /// Copies the pairs worth reading, as far as folds tell.
    fn sift(&self, from: &[u32], pairs: &mut Vec<u32>) {
        pairs.clear();
        pairs.resize(from.len(), 0);
        let mut size = 0;
        for (at, &pair) in from.iter().enumerate() {
            let ahead = self.split(from[(at + AHEAD).min(from.len() - 1)]);
            prefetch(&self.folds[ahead.1]);
            let (i, j) = self.split(pair);
            pairs[size] = pair;
            size += (self.folds[i].differ(&self.folds[j]) <= self.rule.most) as usize;
        }
        pairs.truncate(size);
    }
}
