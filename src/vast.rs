//! All pairs of rows with a high Jaccard similarity among billions of rows, in little memory.
//!
//! [`crate::alike::alike`] has a fixed number of buckets, so its work grows with the square of the number of rows
//! once the buckets are full. Here the keys get longer as the rows get more, and the work stays nearly
//! proportional to the number of rows:
//!
//! 1. One pass over the rows. The smallest place of a row's ones in a random order is equal in two rows
//!    with a probability that is their similarity. A key joins several such numbers, and each table has
//!    its own. A row leaves 16 bytes per table: its number, a part of the key, and a sketch of 64 bits.
//!    They are sorted into parts by key, on disk if they do not fit in memory.
//! 2. Each part is read once. Rows with equal keys are compared by their sketches alone.
//! 3. The pairs that are left are compared in full, so every pair returned is correct.

use crate::encode::mix64;
use crate::par;
use crate::simd::{prefetch, shared};
use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

type Row = [u8; 256];
/// Bits of a sketch, each from its own random order.
const SKETCH: usize = 64;
/// Longest key, in numbers that must all be equal.
const LONGEST: usize = 12;
/// Most random orders, for keys and sketch together.
const MOST_ORDERS: usize = 1024;
/// Rows per job of the first pass.
const BLOCK: usize = 1 << 14;
/// Entries that a part holds before they are stored, and those that a thread holds before that.
const STORED: usize = 1 << 13;
const HELD: usize = 32;
/// Entries that a part should have.
const PART: usize = 1 << 21;
/// Bits for the number of a row. The rest of the word is a part of the key.
const NUMBER: u32 = 40;
/// Pairs compared in full at once.
const BATCH: usize = 1 << 16;
/// Rows of a file that are read although not needed, if this saves a request.
const GAP: u64 = 64;

/// With more than one possible pair in this many rows, the rows are read in order instead of one by one.
const MANY: u64 = 40;
/// Pairs whose rows are fetched ahead of the one at work.
const AHEAD: usize = 12;
/// Entries for the numbers of a pair and one of its rows.
const PARCEL: usize = 17;
/// Threads that read single rows from a file.
const READERS: usize = 64;

/// What to search for and what it may use.
#[derive(Clone, Copy, Debug)]
pub struct Params {
    /// Smallest Jaccard similarity.
    pub least: f64,
    /// Expected part of the pairs exactly at `least` that is found. More similar pairs are found more often.
    pub recall: f64,
    pub threads: usize,
    /// Up to this many bytes of entries stay in memory. More go to a file.
    pub memory: u64,
}

/// What a search did.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub rows: u64,
    pub key: usize,
    pub tables: usize,
    /// Bytes written to disk.
    pub written: u64,
    /// Pairs of rows with equal keys, over all tables.
    pub met: u64,
    /// Pairs whose sketches are alike, over all tables, and without repeats.
    pub alike: u64,
    pub checked: u64,
    pub pairs: u64,
    /// Most rows with one key.
    pub largest: u64,
    /// Seconds to choose the key, and for each of the three steps.
    pub secs: [f64; 4],
}

/// Rows in memory or in a file.
enum Rows<'a> {
    Memory(&'a [Row]),
    File(File, u64),
}

impl Rows<'_> {
    fn len(&self) -> u64 {
        match self {
            Rows::Memory(rows) => rows.len() as u64,
            Rows::File(_, rows) => *rows,
        }
    }

    fn read(&self, first: u64, out: &mut [Row]) -> io::Result<()> {
        match self {
            Rows::Memory(rows) => out.copy_from_slice(&rows[first as usize..][..out.len()]),
            Rows::File(file, _) => disk::read(file, out.as_flattened_mut(), first * 256)?,
        }
        Ok(())
    }

    /// Reads the rows with these ascending numbers.
    fn gather(&self, numbers: &[u64], buffer: &mut Vec<Row>, out: &mut Vec<Row>) -> io::Result<()> {
        out.clear();
        if let Rows::Memory(rows) = self {
            out.extend(numbers.iter().map(|&number| rows[number as usize]));
            return Ok(());
        }
        let mut rest = numbers;
        while let Some(&first) = rest.first() {
            let mut count = 1;
            while count < rest.len() && rest[count] - rest[count - 1] <= GAP && rest[count] - first < BLOCK as u64 {
                count += 1;
            }
            buffer.resize((rest[count - 1] - first) as usize + 1, [0; 256]);
            self.read(first, buffer)?;
            out.extend(rest[..count].iter().map(|&number| buffer[(number - first) as usize]));
            rest = &rest[count..];
        }
        Ok(())
    }
}

/// Reads and writes at a place, past the cache of the system where possible: the data is larger than memory.
mod disk {
    use std::fs::File;
    use std::io;

    #[cfg(unix)]
    pub fn read(file: &File, out: &mut [u8], at: u64) -> io::Result<()> {
        std::os::unix::fs::FileExt::read_exact_at(file, out, at)
    }
    #[cfg(unix)]
    pub fn write(file: &File, data: &[u8], at: u64) -> io::Result<()> {
        std::os::unix::fs::FileExt::write_all_at(file, data, at)
    }
    #[cfg(windows)]
    pub fn read(file: &File, mut out: &mut [u8], mut at: u64) -> io::Result<()> {
        while !out.is_empty() {
            let count = std::os::windows::fs::FileExt::seek_read(file, out, at)?;
            if count == 0 {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            (out, at) = (&mut out[count..], at + count as u64);
        }
        Ok(())
    }
    #[cfg(windows)]
    pub fn write(file: &File, mut data: &[u8], mut at: u64) -> io::Result<()> {
        while !data.is_empty() {
            let count = std::os::windows::fs::FileExt::seek_write(file, data, at)?;
            (data, at) = (&data[count..], at + count as u64);
        }
        Ok(())
    }

    pub fn uncached(file: &File) {
        #[cfg(target_os = "macos")]
        {
            use std::os::fd::AsRawFd;
            unsafe extern "C" {
                fn fcntl(file: i32, command: i32, ...) -> i32;
            }
            const F_NOCACHE: i32 = 48;
            // SAFETY: the descriptor is open, and the command only takes a flag.
            unsafe { fcntl(file.as_raw_fd(), F_NOCACHE, 1i32) };
        }
        #[cfg(not(target_os = "macos"))]
        let _ = file;
    }
}

/// Two words: a row's number with a part of its key and its sketch, or the numbers of two rows.
type Entry = [u64; 2];

fn bytes(entries: &[Entry]) -> &[u8] {
    // SAFETY: the words have no padding, and any byte is valid.
    unsafe { std::slice::from_raw_parts(entries.as_ptr().cast(), size_of_val(entries)) }
}

fn bytes_mut(entries: &mut [Entry]) -> &mut [u8] {
    // SAFETY: as above, and all bytes are valid words.
    unsafe { std::slice::from_raw_parts_mut(entries.as_mut_ptr().cast(), size_of_val(entries)) }
}

/// Entries in parts that any thread can add to.
struct Store {
    parts: Vec<Mutex<Part>>,
    file: Option<File>,
    end: AtomicU64,
}

#[derive(Default)]
struct Part {
    open: Vec<Entry>,
    /// Full groups in memory, or the places and sizes of those in the file.
    full: Vec<Vec<Entry>>,
    places: Vec<(u64, usize)>,
}

impl Store {
    fn new(parts: usize, file: Option<File>) -> Self {
        Store { parts: (0..parts).map(|_| Default::default()).collect(), file, end: AtomicU64::new(0) }
    }

    fn add(&self, part: usize, entries: &[Entry]) -> io::Result<()> {
        let full = {
            let mut part = self.parts[part].lock().unwrap();
            if part.open.capacity() < STORED && part.open.len() + entries.len() > part.open.capacity() {
                let more = (part.open.capacity() * 4).clamp(HELD, STORED);
                let have = part.open.len();
                part.open.reserve_exact(more - have);
            }
            part.open.extend_from_slice(entries);
            if part.open.len() + HELD <= STORED {
                return Ok(());
            }
            let full = std::mem::take(&mut part.open);
            if self.file.is_none() {
                part.full.push(full);
                return Ok(());
            }
            let place = self.end.fetch_add((STORED * size_of::<Entry>()) as u64, Ordering::Relaxed);
            part.places.push((place, full.len()));
            (place, full)
        };
        // Other threads can go on with this part during the write.
        disk::write(self.file.as_ref().unwrap(), bytes(&full.1), full.0)
    }

    /// Moves all entries of a part to `out`.
    fn take(&self, part: usize, out: &mut Vec<Entry>) -> io::Result<()> {
        let part = std::mem::take(&mut *self.parts[part].lock().unwrap());
        out.clear();
        part.full.iter().for_each(|full| out.extend_from_slice(full));
        out.extend_from_slice(&part.open);
        for (place, count) in part.places {
            let have = out.len();
            out.resize(have + count, [0; 2]);
            disk::read(self.file.as_ref().unwrap(), bytes_mut(&mut out[have..]), place)?;
        }
        Ok(())
    }
}

/// What one thread holds for each part of a store.
struct Hold<'a> {
    store: &'a Store,
    held: Vec<[Entry; HELD]>,
    counts: Vec<u8>,
}

impl<'a> Hold<'a> {
    fn new(store: &'a Store) -> Self {
        Hold { store, held: vec![[[0; 2]; HELD]; store.parts.len()], counts: vec![0; store.parts.len()] }
    }

    #[inline(always)]
    fn add(&mut self, part: usize, entry: Entry) -> io::Result<()> {
        let count = &mut self.counts[part];
        self.held[part][*count as usize] = entry;
        *count += 1;
        if *count as usize == HELD {
            *count = 0;
            self.store.add(part, &self.held[part])?;
        }
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        for part in 0..self.counts.len() {
            let count = std::mem::take(&mut self.counts[part]) as usize;
            if count > 0 {
                self.store.add(part, &self.held[part][..count])?;
            }
        }
        Ok(())
    }
}

/// Orders whose smallest places are found together, so that these stay in registers.
const GROUP: usize = 64;
#[derive(Clone, Copy)]
#[repr(align(128))]
struct Places([u16; GROUP]);

/// Random orders of the 2,048 bits, in groups: by group and bit, the places of that bit.
struct Orders(Vec<Places>);

impl Orders {
    fn new(count: usize) -> Self {
        Self::of(count, |_| true)
    }

    /// Those of the first `count` orders that `keep` names, one after the other.
    fn of(count: usize, keep: impl Fn(usize) -> bool) -> Self {
        let kept = (0..count).filter(|&k| keep(k)).count();
        let mut places = vec![Places([0; GROUP]); 2048 * kept.div_ceil(GROUP)];
        let mut order: Vec<u16> = (0..2048).collect();
        let mut at = 0;
        for k in 0..count {
            for last in (1..2048usize).rev() {
                order.swap(last, (mix64((k * 2048 + last) as u64 ^ 0x5bd1_e995_7b7d_159d) % (last as u64 + 1)) as usize);
            }
            if !keep(k) {
                continue;
            }
            for (bit, &place) in order.iter().enumerate() {
                places[at / GROUP * 2048 + bit].0[at % GROUP] = place;
            }
            at += 1;
        }
        Orders(places)
    }

    /// Room for the smallest place in each order.
    fn room(&self) -> Vec<u16> {
        vec![0; self.0.len() / 2048 * GROUP]
    }

    /// The smallest place of a row's ones in each order. False for a row without ones.
    #[inline]
    fn smallest(&self, row: &Row, bits: &mut [u16; 2048], out: &mut [u16]) -> bool {
        let mut count = 0;
        for (k, word) in row.as_chunks::<8>().0.iter().enumerate() {
            let mut word = u64::from_le_bytes(*word);
            while word != 0 {
                bits[count & 2047] = (k * 64) as u16 + word.trailing_zeros() as u16;
                word &= word - 1;
                count += 1;
            }
        }
        for (places, out) in self.0.as_chunks::<2048>().0.iter().zip(out.as_chunks_mut::<GROUP>().0) {
            let mut low = [u16::MAX; GROUP];
            for &bit in &bits[..count] {
                let places = &places[bit as usize & 2047].0;
                for k in 0..GROUP {
                    low[k] = low[k].min(places[k]);
                }
            }
            *out = low;
        }
        count > 0
    }
}

#[inline(always)]
fn key(smallest: &[u16], table: usize) -> u64 {
    mix64(smallest.iter().fold(table as u64 + 1, |key, &place| (key ^ place as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(23)))
}

/// Tables with keys of this length that find this part of the pairs at `least`.
fn tables(key: usize, p: &Params) -> usize {
    let one = p.least.powi(key as i32);
    if one >= 1.0 - 1e-12 { 1 } else { ((1.0 - p.recall).ln() / (1.0 - one).ln()).ceil().max(1.0) as usize }
}

/// Bits in which the sketches of a pair at `least` differ, but for one pair in a thousand.
fn limit(least: f64) -> u32 {
    let apart = (1.0 - least) / 2.0;
    let mut one = (1.0 - apart).powi(SKETCH as i32);
    let (mut sum, mut most) = (one, 0);
    while sum < 0.999 {
        one *= (SKETCH as f64 - most as f64) / (most as f64 + 1.0) * apart / (1.0 - apart);
        most += 1;
        sum += one;
    }
    most
}

/// The bits of a sketch: whether each smallest place is odd.
#[inline(always)]
fn sketch(smallest: &[u16]) -> u64 {
    smallest[..SKETCH].iter().fold(0, |sketch, &place| sketch << 1 | (place & 1) as u64)
}

/// The cheapest length of a key, from the pairs that meet in a sample of the rows, and those of them with
/// similar sketches.
fn choose(rows: &Rows, p: &Params) -> io::Result<usize> {
    const NEAR: usize = 64;
    /// About how many cycles it takes to compare one pair in full, with all that leads to it.
    const FULL: f64 = 300.0;
    /// Rows of one bucket that are looked at.
    const SOME: usize = 512;
    let count = rows.len();
    let blocks = (count as usize).div_ceil(NEAR).min(1 << 14);
    let orders = Orders::new(LONGEST + SKETCH);
    let sample = par::jobs(blocks, p.threads, || vec![[0; 256]; NEAR], |buffer, block| -> io::Result<Vec<([u64; LONGEST], u64)>> {
        let first = (block as u128 * count as u128 / blocks as u128) as u64;
        let own = &mut buffer[..NEAR.min((count - first) as usize)];
        rows.read(first, own)?;
        let (mut smallest, mut bits) = (orders.room(), [0; 2048]);
        let mut out = Vec::with_capacity(own.len());
        for row in own.iter() {
            if orders.smallest(row, &mut bits, &mut smallest) {
                out.push((std::array::from_fn(|k| key(&smallest[..k + 1], 0)), sketch(&smallest[LONGEST..])));
            }
        }
        Ok(out)
    });
    let sample = sample.into_iter().collect::<io::Result<Vec<_>>>()?.concat();
    let most = limit(p.least);
    let costs = par::jobs(LONGEST, p.threads, Vec::new, |near, k| {
        let mut own: Vec<Entry> = sample.iter().map(|(keys, sketch)| [keys[k], *sketch]).collect();
        own.sort_unstable();
        let (mut met, mut alike) = (0.0, 0.0);
        for run in own.chunk_by(|a, b| a[0] == b[0]).filter(|run| run.len() > 1) {
            let pairs = |size: usize| size as f64 * (size as f64 - 1.0) / 2.0;
            // Sketches are sorted here, so take them from all over the bucket.
            let some = run.len().min(SOME);
            let sketches: Vec<u64> = (0..some).map(|at| run[at * run.len() / some][1]).collect();
            let mut found = 0;
            for a in 0..some {
                close(&sketches, a, most, near);
                found += near.len();
            }
            met += pairs(run.len());
            alike += found as f64 * pairs(run.len()) / pairs(some);
        }
        // At least one, because a sample without a meeting says little.
        let per_row = (met.max(1.0) + FULL * alike) / (sample.len() as f64).max(1.0).powi(2) * count as f64;
        let tables = tables(k + 1, p);
        // An entry costs about as many cycles as this many comparisons of two sketches.
        let cost = tables as f64 * (150.0 + 8.0 * (k + 1) as f64 + per_row);
        if tables * (k + 1) + SKETCH > MOST_ORDERS { f64::INFINITY } else { cost }
    });
    Ok((0..LONGEST).min_by(|&a, &b| costs[a].total_cmp(&costs[b])).unwrap() + 1)
}

/// Finds pairs `(i, j, similarity)` with `i < j` among rows of 256 bytes in a file, and gives them to
/// `see` in any order. Finds nearly all pairs (see [`Params::recall`]), and each pair once. `scratch` is a
/// directory with room for about 200 bytes per row at a similarity of 0.8, freed at the end.
pub fn vast_file(path: &Path, scratch: &Path, p: &Params, see: impl FnMut(u64, u64, f32) + Send) -> io::Result<Stats> {
    let file = File::open(path)?;
    disk::uncached(&file);
    let count = file.metadata()?.len() / 256;
    search(&Rows::File(file, count), Some(scratch), p, None, see)
}

/// Like [`vast_file`], for rows in memory. The entries stay in memory as well.
pub fn vast(rows: &[u8], p: &Params, see: impl FnMut(u64, u64, f32) + Send) -> Stats {
    search(&Rows::Memory(rows.as_chunks().0), None, p, None, see).expect("no files are used")
}

/// Groups of rows that chains of similar pairs link, for many threads at once.
pub struct Links(Vec<std::sync::atomic::AtomicU32>);

impl Links {
    pub fn new(rows: usize) -> Self {
        Self((0..rows as u32).map(std::sync::atomic::AtomicU32::new).collect())
    }

    /// The smallest row of the group of `row`, once no thread links any more.
    pub fn find(&self, mut row: u32) -> u32 {
        loop {
            let above = self.0[row as usize].load(Ordering::Relaxed);
            if above == row {
                return row;
            }
            let next = self.0[above as usize].load(Ordering::Relaxed);
            self.0[row as usize].store(next, Ordering::Relaxed);
            row = next;
        }
    }

    pub fn link(&self, i: u32, j: u32) {
        loop {
            let (a, b) = (self.find(i), self.find(j));
            if a == b || self.0[a.max(b) as usize].compare_exchange(a.max(b), a.min(b), Ordering::Relaxed, Ordering::Relaxed).is_ok() {
                return;
            }
        }
    }
}

/// The groups, and what decides whether a similar pair links its rows.
type Group<'a> = (&'a Links, &'a (dyn Fn(u64, u64, f32) -> bool + Sync));

/// Like [`vast`], for groups instead of pairs: rows that a chain of similar pairs links end up in one group
/// of `links`. A pair whose rows are in one group already is not compared, so a group of thousands of
/// near copies costs far fewer than all its pairs. `judge` sees each similar pair that was compared, from
/// any thread, and says whether it links the two rows.
///
/// The rows stay in memory. With `scratch`, the entries of step 1 go to a file there once they exceed
/// [`Params::memory`]: 16 bytes per row and table.
pub fn vast_groups(rows: &[u8], scratch: Option<&Path>, p: &Params, links: &Links, judge: impl Fn(u64, u64, f32) -> bool + Sync) -> io::Result<Stats> {
    search(&Rows::Memory(rows.as_chunks().0), scratch, p, Some((links, &judge)), |_, _, _| ())
}

fn scratch_file(directory: &Path, name: &str) -> io::Result<(File, std::path::PathBuf)> {
    let path = directory.join(format!("fastscan-{}-{name}.tmp", std::process::id()));
    let file = File::options().read(true).write(true).create_new(true).open(&path)?;
    disk::uncached(&file);
    // Without a name, the system frees it even if the program is killed.
    #[cfg(unix)]
    std::fs::remove_file(&path)?;
    Ok((file, path))
}

/// Removes scratch files where an open file must keep its name.
struct Remove(Vec<std::path::PathBuf>);
impl Drop for Remove {
    fn drop(&mut self) {
        self.0.iter().for_each(|path| drop(std::fs::remove_file(path)));
    }
}

fn search(rows: &Rows, scratch: Option<&Path>, p: &Params, group: Option<Group>, see: impl FnMut(u64, u64, f32) + Send) -> io::Result<Stats> {
    assert!(p.least > 0.0 && p.least <= 1.0 && p.recall > 0.0 && p.recall < 1.0);
    let count = rows.len();
    assert!(count < 1 << NUMBER);
    let mut stats = Stats { rows: count, ..Default::default() };
    if count < 2 {
        return Ok(stats);
    }
    let mut clock = std::time::Instant::now();
    let mut lap = || std::mem::replace(&mut clock, std::time::Instant::now()).elapsed().as_secs_f64();
    let length = choose(rows, p)?;
    let tables = tables(length, p);
    (stats.key, stats.tables, stats.secs[0]) = (length, tables, lap());

    // Step 1: entries by table and key.
    let split = (count as usize / PART).next_power_of_two().min(1 << 12);
    let mut remove = Remove(Vec::new());
    // A search for groups compares in step 2, table by table. So with a scratch directory it takes only
    // as many tables at a time as put four times `memory` of entries there.
    let batch = match (&group, rows, scratch) {
        (Some(_), Rows::Memory(_), Some(_)) => ((p.memory.saturating_mul(4) / (count * size_of::<Entry>() as u64)) as usize).clamp(1, tables),
        _ => tables,
    };
    let sketches: Vec<AtomicU64> = if batch < tables { (0..count).map(|_| AtomicU64::new(0)).collect() } else { Vec::new() };
    let mut open = |name: &str| -> io::Result<Option<File>> {
        match scratch {
            Some(directory) if count * batch as u64 * size_of::<Entry>() as u64 > p.memory => {
                let (file, path) = scratch_file(directory, name)?;
                remove.0.push(path);
                Ok(Some(file))
            }
            _ => Ok(None),
        }
    };
    let shift = (count as usize).next_power_of_two().ilog2().saturating_sub(10);
    let similar = Store::new((count >> shift) as usize + 1, open("pairs")?);
    let most = limit(p.least);
    let (met, largest, alike) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let (checked, found) = (AtomicU64::new(0), AtomicU64::new(0));
    for (round, from) in (0..tables).step_by(batch).enumerate() {
        let here = batch.min(tables - from);
        let entries = Store::new(here * split, open(&format!("entries{round}"))?);
        // The orders of the sketch are needed once: later rounds take the sketches of the first.
        let orders = Orders::of(tables * length + SKETCH, |k| (from * length..(from + here) * length).contains(&k) || (round == 0 && k >= tables * length));
        struct Scan<'a> {
            hold: Hold<'a>,
            rows: Vec<Row>,
            smallest: Vec<u16>,
            bits: [u16; 2048],
        }
        let scan = |state: &mut Scan, block: usize| -> io::Result<()> {
            let first = block as u64 * BLOCK as u64;
            let size = (count - first).min(BLOCK as u64) as usize;
            rows.read(first, &mut state.rows[..size])?;
            for (k, row) in state.rows[..size].iter().enumerate() {
                if !orders.smallest(row, &mut state.bits, &mut state.smallest) {
                    continue;
                }
                let (keys, rest) = state.smallest.split_at(here * length);
                let number = (first + k as u64) as usize;
                let sketch = match (round, sketches.is_empty()) {
                    (0, true) => sketch(rest),
                    (0, false) => {
                        let sketch = sketch(rest);
                        sketches[number].store(sketch, Ordering::Relaxed);
                        sketch
                    }
                    _ => sketches[number].load(Ordering::Relaxed),
                };
                for (table, own) in keys.chunks_exact(length).enumerate() {
                    let key = key(own, from + table);
                    let part = table * split + (key >> 32) as usize % split;
                    state.hold.add(part, [key << NUMBER | (first + k as u64), sketch])?;
                }
            }
            Ok(())
        };
        each(count.div_ceil(BLOCK as u64) as usize, p.threads,
            || Scan { hold: Hold::new(&entries), rows: vec![[0; 256]; BLOCK], smallest: orders.room(), bits: [0; 2048] },
            scan, |state| state.hold.flush())?;
        drop(orders);
        stats.secs[1] += lap();

        // Step 2: pairs with equal keys and similar sketches, by the number of the first row.
        #[derive(Default)]
        struct Meet {
            entries: Vec<Entry>,
            other: Vec<Entry>,
            sketches: Vec<u64>,
            close: Vec<[u32; 2]>,
        }
        let meet = |(own, hold): &mut (Meet, Hold), part: usize| -> io::Result<()> {
            entries.take(part, &mut own.entries)?;
            sort(&mut own.entries, &mut own.other);
            own.sketches.clear();
            own.sketches.extend(own.entries.iter().map(|entry| entry[1]));
            let (mut sum, mut top, mut kept, mut first, mut tried, mut hits) = (0, 0, 0, 0, 0u64, 0u64);
            for run in own.entries.chunk_by(|a, b| a[0] >> NUMBER == b[0] >> NUMBER) {
                let sketches = &own.sketches[first..first + run.len()];
                first += run.len();
                sum += run.len() as u64 * (run.len() as u64 - 1) / 2;
                top = top.max(run.len() as u64);
                for a in 0..run.len() {
                    close(sketches, a, most, &mut own.close);
                    kept += own.close.len() as u64;
                    for &[a, b] in &own.close {
                        let number = |k: u32| run[k as usize][0] & ((1 << NUMBER) - 1);
                        let (i, j) = (number(a).min(number(b)), number(a).max(number(b)));
                        if let (Some((links, judge)), Rows::Memory(all)) = (group, rows) {
                            if links.find(i as u32) != links.find(j as u32) {
                                tried += 1;
                                if let Some(similarity) = compare(&all[i as usize], &all[j as usize], p.least) {
                                    hits += 1;
                                    if judge(i, j, similarity) {
                                        links.link(i as u32, j as u32);
                                    }
                                }
                            }
                            continue;
                        }
                        hold.add((i >> shift) as usize, [i, j])?;
                    }
                }
            }
            met.fetch_add(sum, Ordering::Relaxed);
            alike.fetch_add(kept, Ordering::Relaxed);
            checked.fetch_add(tried, Ordering::Relaxed);
            found.fetch_add(hits, Ordering::Relaxed);
            largest.fetch_max(top, Ordering::Relaxed);
            Ok(())
        };
        each(entries.parts.len(), p.threads, || (Meet::default(), Hold::new(&similar)), meet, |(_, hold)| hold.flush())?;
        stats.written += entries.file.as_ref().map_or(0, |_| entries.end.load(Ordering::Relaxed));
        drop(entries);
        stats.secs[2] += lap();
    }
    (stats.met, stats.alike, stats.largest) = (met.into_inner(), alike.into_inner(), largest.into_inner());

    // Step 3: compare in full.
    let see = Mutex::new(see);
    let tell = |out: &mut Vec<(u64, u64, f32)>| {
        found.fetch_add(out.len() as u64, Ordering::Relaxed);
        let mut see = see.lock().unwrap();
        out.drain(..).for_each(|(i, j, similarity)| see(i, j, similarity));
    };
    let distinct = |part: usize, pairs: &mut Vec<Entry>| -> io::Result<()> {
        similar.take(part, pairs)?;
        pairs.sort_unstable();
        pairs.dedup();
        checked.fetch_add(pairs.len() as u64, Ordering::Relaxed);
        Ok(())
    };
    let on_disk = matches!(rows, Rows::File(..));
    if on_disk && stats.alike > count / MANY {
        // Too many rows to look up one by one. Sort the pairs by their second row, read these rows in
        // order, and send each to the part of its pair's first row.
        let parts = similar.parts.len();
        let wanted = Store::new(parts, open("wanted")?);
        let send = |(pairs, hold): &mut (Vec<Entry>, Hold), part: usize| -> io::Result<()> {
            distinct(part, pairs)?;
            pairs.iter().try_for_each(|&[i, j]| hold.add((j >> shift) as usize, [j, i]))
        };
        each(parts, p.threads, || (Vec::new(), Hold::new(&wanted)), send, |(_, hold)| hold.flush())?;
        let sent = Store::new(parts, open("sent")?);
        let fetch = |own: &mut Check, part: usize| -> io::Result<()> {
            wanted.take(part, &mut own.pairs)?;
            own.pairs.sort_unstable();
            for pairs in own.pairs.chunks(BATCH) {
                own.numbers.clear();
                own.numbers.extend(pairs.iter().map(|pair| pair[0]));
                own.numbers.dedup();
                rows.gather(&own.numbers, &mut own.buffer, &mut own.rows)?;
                let mut at = 0;
                for &[j, i] in pairs {
                    at += (own.numbers[at] != j) as usize;
                    let mut parcel = [[i, j]; PARCEL];
                    bytes_mut(&mut parcel[1..]).copy_from_slice(&own.rows[at]);
                    sent.add((i >> shift) as usize, &parcel)?;
                }
            }
            Ok(())
        };
        each(parts, p.threads, Check::default, fetch, |_| Ok(()))?;
        let check = |own: &mut Check, part: usize| -> io::Result<()> {
            sent.take(part, &mut own.pairs)?;
            let mut parcels: Vec<&[Entry; PARCEL]> = own.pairs.as_chunks().0.iter().collect();
            parcels.sort_unstable_by_key(|parcel| parcel[0]);
            for parcels in parcels.chunks(BATCH) {
                own.numbers.clear();
                own.numbers.extend(parcels.iter().map(|parcel| parcel[0][0]));
                own.numbers.dedup();
                rows.gather(&own.numbers, &mut own.buffer, &mut own.rows)?;
                let mut at = 0;
                for parcel in parcels {
                    let [i, j] = parcel[0];
                    at += (own.numbers[at] != i) as usize;
                    let other: &Row = bytes(&parcel[1..]).try_into().unwrap();
                    own.out.extend(compare(&own.rows[at], other, p.least).map(|similarity| (i, j, similarity)));
                }
                tell(&mut own.out);
            }
            Ok(())
        };
        each(parts, p.threads, Check::default, check, |_| Ok(()))?;
        stats.written += [&wanted, &sent].iter().filter(|store| store.file.is_some()).map(|store| store.end.load(Ordering::Relaxed)).sum::<u64>();
    } else {
        let check = |own: &mut Check, part: usize| -> io::Result<()> {
            distinct(part, &mut own.pairs)?;
            if let Rows::Memory(rows) = rows {
                own.out.extend(own.pairs.iter().enumerate().filter_map(|(k, &[i, j])| {
                    let later = own.pairs[(k + AHEAD).min(own.pairs.len() - 1)][1];
                    rows[later as usize].as_chunks::<64>().0.iter().for_each(prefetch);
                    Some((i, j, compare(&rows[i as usize], &rows[j as usize], p.least)?))
                }));
                tell(&mut own.out);
                return Ok(());
            }
            for pairs in own.pairs.chunks(BATCH) {
                own.numbers.clear();
                own.numbers.extend(pairs.as_flattened());
                own.numbers.sort_unstable();
                own.numbers.dedup();
                rows.gather(&own.numbers, &mut own.buffer, &mut own.rows)?;
                let row = |number: u64| &own.rows[own.numbers.binary_search(&number).unwrap()];
                own.out.extend(pairs.iter().filter_map(|&[i, j]| Some((i, j, compare(row(i), row(j), p.least)?))));
                tell(&mut own.out);
            }
            Ok(())
        };
        // Mostly waits for the disk, which serves many requests at once.
        let threads = if on_disk { p.threads.max(READERS) } else { p.threads };
        each(similar.parts.len(), threads, Check::default, check, |_| Ok(()))?;
    }
    stats.written += similar.file.as_ref().map_or(0, |_| similar.end.load(Ordering::Relaxed));
    (stats.checked, stats.pairs, stats.secs[3]) = (checked.into_inner(), found.into_inner(), lap());
    Ok(stats)
}

/// Buffers of a thread in the last step.
#[derive(Default)]
struct Check {
    pairs: Vec<Entry>,
    numbers: Vec<u64>,
    buffer: Vec<Row>,
    rows: Vec<Row>,
    out: Vec<(u64, u64, f32)>,
}

/// The similarity of two rows, if it is at least `least`.
#[inline(always)]
fn compare(a: &Row, b: &Row, least: f64) -> Option<f32> {
    let both = shared(a, b);
    let either = shared(a, a) + shared(b, b) - both;
    (both > 0 && both as f64 >= least * either as f64 - 1e-9).then_some(both as f32 / either as f32)
}

/// Does `count` jobs on all threads, then lets each thread finish. Stops at the first error.
fn each<S>(
    count: usize,
    threads: usize,
    init: impl Fn() -> S + Sync,
    work: impl Fn(&mut S, usize) -> io::Result<()> + Sync,
    finish: impl Fn(&mut S) -> io::Result<()> + Sync,
) -> io::Result<()> {
    let next = AtomicU64::new(0);
    par::jobs(threads.max(1), threads, || (), |_, _| {
        let mut state = init();
        loop {
            let job = next.fetch_add(1, Ordering::Relaxed) as usize;
            if job >= count {
                return finish(&mut state);
            }
            work(&mut state, job).inspect_err(|_| next.store(count as u64, Ordering::Relaxed))?;
        }
    })
    .into_iter()
    .collect()
}

/// Sorts by the part of the key in the upper 24 bits, in two rounds of 12.
fn sort(entries: &mut Vec<Entry>, other: &mut Vec<Entry>) {
    other.resize(entries.len(), [0; 2]);
    for shift in [NUMBER, NUMBER + 12] {
        let mut starts = [0u32; 1 << 12];
        let digit = |entry: &Entry| (entry[0] >> shift) as usize & 0xfff;
        entries.iter().for_each(|entry| starts[digit(entry)] += 1);
        crate::seeds::starts(&mut starts);
        for entry in entries.iter() {
            let at = &mut starts[digit(entry)];
            other[*at as usize] = *entry;
            *at += 1;
        }
        std::mem::swap(entries, other);
    }
}

/// Lists the later sketches that differ from that at `a` in at most `most` bits.
#[inline(always)]
fn close(sketches: &[u64], a: usize, most: u32, out: &mut Vec<[u32; 2]>) {
    out.clear();
    let own = sketches[a];
    let (groups, rest) = sketches[a + 1..].as_chunks::<8>();
    for (g, group) in groups.iter().enumerate() {
        let near = group.map(|other| ((own ^ other).count_ones() <= most) as u8);
        if u64::from_ne_bytes(near) != 0 {
            out.extend((0..8).filter(|&k| near[k] != 0).map(|k| [a as u32, (a + 1 + g * 8 + k) as u32]));
        }
    }
    let first = a + 1 + groups.len() * 8;
    out.extend((0..rest.len()).filter(|&k| (own ^ rest[k]).count_ones() <= most).map(|k| [a as u32, (first + k) as u32]));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(count: usize) -> Vec<Row> {
        let mut state = 5u64;
        let mut random = move |below: usize| {
            state = mix64(state.wrapping_add(0x9e37_79b9_7f4a_7c15));
            state as usize % below
        };
        let mut rows = vec![[0u8; 256]; count];
        for i in 0..count {
            if i > 10 && random(3) == 0 {
                rows[i] = rows[random(i)];
                for _ in 0..random(25) {
                    let bit = random(2048);
                    rows[i][bit / 8] ^= 1 << (bit % 8);
                }
            } else if i % 500 != 0 {
                for _ in 0..20 + random(131) {
                    let bit = random(2048);
                    rows[i][bit / 8] |= 1 << (bit % 8);
                }
            }
        }
        rows
    }

    #[test]
    fn matches_all_pairs_in_memory_and_on_disk() {
        let rows = rows(6000);
        let directory = std::env::temp_dir().join(format!("fastscan-vast-{}", std::process::id()));
        std::fs::create_dir(&directory).unwrap();
        let path = directory.join("rows");
        std::fs::write(&path, rows.as_flattened()).unwrap();
        for least in [0.6, 0.8, 1.0] {
            let mut want = Vec::new();
            for i in 0..rows.len() {
                for j in i + 1..rows.len() {
                    let count = |f: fn(u8, u8) -> u8| rows[i].iter().zip(&rows[j]).map(|(&a, &b)| f(a, b).count_ones()).sum::<u32>();
                    let (both, either) = (count(|a, b| a & b), count(|a, b| a | b));
                    if both > 0 && both as f64 / either as f64 >= least - 1e-12 {
                        want.push((i as u64, j as u64, both as f32 / either as f32));
                    }
                }
            }
            let p = Params { least, recall: 0.98, threads: 4, memory: 0 };
            let (mut memory, mut disk) = (Vec::new(), Vec::new());
            vast(rows.as_flattened(), &p, |i, j, s| memory.push((i, j, s)));
            let stats = vast_file(&path, &directory, &p, |i, j, s| disk.push((i, j, s))).unwrap();
            memory.sort_unstable_by_key(|t| (t.0, t.1));
            disk.sort_unstable_by_key(|t| (t.0, t.1));
            assert_eq!(memory, disk);
            assert_eq!(stats.pairs as usize, disk.len());
            assert!(disk.windows(2).all(|t| (t[0].0, t[0].1) < (t[1].0, t[1].1)), "listed twice");
            assert!(disk.iter().all(|t| want.binary_search_by_key(&(t.0, t.1), |t| (t.0, t.1)).is_ok_and(|at| want[at] == *t)));
            assert!(disk.len() as f64 >= 0.97 * want.len() as f64, "{} of {} at {least}", disk.len(), want.len());
        }
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&directory).expect("scratch files are removed");
    }

    #[test]
    fn groups_are_those_of_the_pairs() {
        let rows = rows(6000);
        for (least, memory) in [(0.6, 0), (0.7, 72_000), (0.8, 4 << 30)] {
            let p = Params { least, recall: 0.98, threads: 4, memory };
            let by_pairs = Links::new(rows.len());
            let all = vast(rows.as_flattened(), &p, |i, j, _| by_pairs.link(i as u32, j as u32));
            let by_groups = Links::new(rows.len());
            let compared = vast_groups(rows.as_flattened(), Some(&std::env::temp_dir()), &p, &by_groups, |_, _, similarity| {
                assert!(similarity as f64 >= least - 1e-6);
                true
            })
            .unwrap();
            assert!((0..rows.len() as u32).all(|row| by_pairs.find(row) == by_groups.find(row)));
            // A pair in one group already is not compared, and each comparison that holds joins two groups.
            let joined = (0..rows.len() as u32).filter(|&row| by_groups.find(row) != row).count() as u64;
            assert!(compared.pairs >= joined && compared.pairs < all.pairs, "{} links, {} pairs, {joined} rows joined", compared.pairs, all.pairs);
        }
    }

    #[test]
    fn few_or_empty_rows() {
        let p = Params { least: 0.8, recall: 0.98, threads: 2, memory: 0 };
        for count in [0, 1, 3000] {
            assert_eq!(vast(&vec![0; count * 256], &p, |_, _, _| panic!()).pairs, 0);
        }
        let row: Row = std::array::from_fn(|k| (k % 9 == 0) as u8);
        assert_eq!(vast([row; 300].as_flattened(), &p, |_, _, s| assert_eq!(s, 1.0)).pairs, 300 * 299 / 2);
    }
}
