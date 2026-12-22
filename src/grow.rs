//! Grows seeds into complete groups of similar pairs.
//!
//! Rows are overlapping windows of one record, so when rows `i` and `j` are similar, some of the
//! pairs one step away usually are too: `(i±1, j)`, `(i, j±1)`, `(i+1, j+1)` and `(i-1, j-1)`.
//! Testing the steps around every similar pair, also around those a little below the wanted
//! similarity (bridges), finds what hashing missed.

use crate::par;
use crate::seeds::Seeds;
use crate::simd::{fetch, shared};

/// Rows `i` per job. Pairs do not grow across jobs, so this must be long compared to a group.
pub const SPAN: usize = 2048;

#[derive(Clone, Copy)]
pub struct Rule {
    /// Shared bits of a wanted pair.
    pub least: u32,
    /// Shared bits of a pair whose neighbours are tested, at most `least`.
    pub bridge: u32,
    pub near: u32,
}

/// The sweep keeps the tests of so many rows at hand, to go back to them cheaply.
const OPEN: usize = 4;
/// Partners of so many rows ahead are asked for from memory.
const AHEAD: usize = 2;

#[derive(Default)]
struct Work {
    queue: Vec<u32>,
    /// Buffers that only grow, so that they need not be cleared.
    fresh: Vec<u32>,
    bridges: Vec<u32>,
    found: Vec<(u32, u32, u32)>,
}

/// What is known about one row.
#[derive(Default, Clone)]
struct Row {
    tested: Vec<u32>,
    /// Partners that share at least `bridge` bits, and how many of them the previous and the next
    /// row have already taken over.
    bridges: Vec<u32>,
    taken: [usize; 2],
}

/// Every pair `i + near <= j` with enough shared bits that seeds lead to, once each.
pub fn grow(rows: &[[u8; 256]], seeds: &[Seeds], rule: Rule, threads: usize) -> Vec<Vec<(u32, u32, u32)>> {
    let state = || (Work::default(), vec![vec![0; rows.len().div_ceil(64)]; OPEN]);
    par::jobs(rows.len().div_ceil(SPAN), threads, state, |(work, seen), span| {
        let start = span * SPAN;
        let size = SPAN.min(rows.len() - start);
        let mut out = Vec::new();
        // Counting sort of the seeds by row.
        let mut ends = vec![0; size + 1];
        let own = || seeds.iter().flat_map(|part| part.of(span));
        own().for_each(|seed| ends[seed[0] as usize - start + 1] += 1);
        (0..size).for_each(|r| ends[r + 1] += ends[r]);
        let mut partners = vec![0; ends[size]];
        for &[i, j] in own() {
            let at = &mut ends[i as usize - start];
            partners[*at] = j;
            *at += 1;
        }
        let mut known = vec![Row::default(); size];
        let mut first = 0;
        for r in 0..size {
            work.queue.extend(&partners[first..ends[r]]);
            first = ends[r];
            if r > 0 {
                take(&mut known[r - 1], 1, &mut work.queue);
            }
            if r + AHEAD < size {
                for &j in &partners[ends[r + AHEAD - 1]..ends[r + AHEAD]] {
                    fetch(&rows[j as usize][0]);
                    fetch(&rows[j as usize][128]);
                }
            }
            work.visit(rows, start + r, &mut known[r], &mut seen[r % OPEN], rule, &mut out);
            // Back and forth over the open rows until nothing new turns up.
            let last = (r + 1).saturating_sub(OPEN);
            let mut at = r;
            loop {
                let mut more = false;
                while at > last {
                    take(&mut known[at], 0, &mut work.queue);
                    if work.queue.is_empty() {
                        break;
                    }
                    at -= 1;
                    more |= work.visit(rows, start + at, &mut known[at], &mut seen[at % OPEN], rule, &mut out);
                }
                if !more {
                    break;
                }
                while at < r {
                    take(&mut known[at], 1, &mut work.queue);
                    at += 1;
                    work.visit(rows, start + at, &mut known[at], &mut seen[at % OPEN], rule, &mut out);
                }
            }
            if r + 1 >= OPEN {
                known[last].mark(&mut seen[last % OPEN], false);
            }
        }
        for r in (size + 1).saturating_sub(OPEN)..size {
            known[r].mark(&mut seen[r % OPEN], false);
        }
        // Few rows still have steps beyond the open rows.
        // Sweep up and down until nothing new turns up.
        let seen = &mut seen[0];
        let mut up = true;
        loop {
            let mut more = false;
            for step in 1..size {
                let (r, from) = if up { (size - 1 - step, size - step) } else { (step, step - 1) };
                take(&mut known[from], !up as usize, &mut work.queue);
                if !work.queue.is_empty() {
                    more = true;
                    let row = &mut known[r];
                    row.mark(seen, true);
                    work.visit(rows, start + r, row, seen, rule, &mut out);
                    row.mark(seen, false);
                }
            }
            if !more {
                return out;
            }
            up = !up;
        }
    })
}

impl Row {
    /// Notes in `seen`, or removes from it, what was tested.
    fn mark(&self, seen: &mut [u64], on: bool) {
        for &j in &self.tested {
            let word = &mut seen[j as usize / 64];
            *word = if on { *word | 1 << (j % 64) } else { 0 };
        }
    }
}

/// Queues the steps from a row's new bridges to the row before (0) or after (1) it.
fn take(row: &mut Row, side: usize, queue: &mut Vec<u32>) {
    queue.extend(row.bridges[row.taken[side]..].iter().flat_map(|&j| [j, if side == 1 { j + 1 } else { j - 1 }]));
    row.taken[side] = row.bridges.len();
}

impl Work {
    /// Tests the queued partners of row `i`, and those next to bridges, unless `seen` has them.
    /// Returns whether there are new bridges.
    #[inline(never)]
    fn visit(&mut self, rows: &[[u8; 256]], i: usize, row: &mut Row, seen: &mut [u64], rule: Rule, out: &mut Vec<(u32, u32, u32)>) -> bool {
        let Work { queue, fresh, bridges, found } = self;
        let before = row.bridges.len();
        let low = i + rule.near.max(1) as usize;
        while !queue.is_empty() {
            if fresh.len() < queue.len() {
                fresh.resize(2 * queue.len(), 0);
                bridges.resize(fresh.len(), 0);
                found.resize(fresh.len(), (0, 0, 0));
            }
            let mut size = 0;
            for &j in &*queue {
                if j as usize >= low && (j as usize) < rows.len() {
                    let word = &mut seen[j as usize / 64];
                    fresh[size] = j;
                    size += (*word >> (j % 64) & 1 == 0) as usize;
                    *word |= 1 << (j % 64);
                }
            }
            let fresh = &fresh[..size];
            if row.tested.capacity() == 0 {
                row.tested.reserve(2 * size + 16);
                row.bridges.reserve(size + 8);
            }
            row.tested.extend_from_slice(fresh);
            // So short a loop lets the processor wait for many cache misses at once.
            std::hint::black_box(fresh.iter().fold(0, |sum, &j| sum ^ rows[j as usize][0] ^ rows[j as usize][128]));
            // Without branches, because they would be mispredicted often.
            let (mut bridging, mut wanted, mut steps) = (0, 0, 0);
            queue.resize(2 * size, 0);
            for &j in fresh {
                let bits = shared(&rows[i], &rows[j as usize]);
                let bridge = (bits >= rule.bridge) as usize;
                bridges[bridging] = j;
                bridging += bridge;
                queue[steps] = j - 1;
                queue[steps + 1] = j + 1;
                steps += 2 * bridge;
                found[wanted] = (i as u32, j, bits);
                wanted += (bits >= rule.least) as usize;
            }
            queue.truncate(steps);
            row.bridges.extend_from_slice(&bridges[..bridging]);
            out.extend_from_slice(&found[..wanted]);
        }
        row.bridges.len() > before
    }
}
