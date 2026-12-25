//! Clusters of similar proteins in memory, measured with up to 16 million of them.
//!
//! A protein becomes 128 numbers from 0 to 15, by one-permutation hashing of its groups of three letters, in 64 bytes.
//! Proteins that agree in five chosen numbers meet in one of 64 tables. Pairs that agree in enough of all 128 are then
//! compared letter by letter, so every member is as similar to its representative as was asked for.

use crate::alike::tile_view::TileView;
use crate::cli::{Args, OrFail, fail};
use crate::dedup::write_to;
use crate::encode::{mix64, oph_shingles};
use crate::par;
use crate::simd::prefetch;
use std::cmp::Reverse;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// The lowest identity for which the search was measured.
pub const LEAST_IDENTITY: f64 = 0.9;
/// Letters in a group.
const LETTERS: usize = 3;
/// Of 128 numbers, how many must agree. Pairs with 90% identity nearly always do.
const AGREE: u32 = 74;
const TABLES: usize = 64;
/// Numbers in a key.
const KEY: usize = 5;
/// Pairs or proteins that a thread takes at once.
const PART: usize = 8192;

/// The proteins of a FASTA file in memory. Only letters count, in either case.
pub struct Proteins<'a> {
    data: &'a [u8],
    /// Where each record begins, and the end of the data.
    starts: Vec<usize>,
}

impl<'a> Proteins<'a> {
    pub fn new(data: &'a [u8], threads: usize) -> Self {
        const CHUNK: usize = 1 << 24;
        let found = par::jobs(data.len().div_ceil(CHUNK), threads, || (), |_, part| {
            let (from, to) = (part * CHUNK, data.len().min((part + 1) * CHUNK));
            let begins = |&at: &usize| data[at] == b'>' && (at == 0 || data[at - 1] == b'\n');
            (from..to).filter(begins).collect::<Vec<usize>>()
        });
        let mut starts = found.concat();
        starts.push(data.len());
        Self { data, starts }
    }

    pub fn len(&self) -> usize {
        self.starts.len() - 1
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The first line of a record, without its `>`, and the lines after it.
    fn record(&self, i: usize) -> (&'a [u8], &'a [u8]) {
        let all = &self.data[self.starts[i] + 1..self.starts[i + 1]];
        let end = all.iter().position(|&c| c == b'\n').unwrap_or(all.len());
        (&all[..end], &all[(end + 1).min(all.len())..])
    }

    /// The first word after `>`.
    pub fn name(&self, i: usize) -> &'a [u8] {
        self.record(i).0.split(u8::is_ascii_whitespace).next().unwrap_or_default()
    }

    /// The letters of a protein, from the file itself if they are in one line, and otherwise in `room`.
    pub fn letters<'b>(&self, i: usize, room: &'b mut Vec<u8>) -> &'b [u8]
    where
        'a: 'b,
    {
        let lines = self.record(i).1;
        let own = lines.strip_suffix(b"\n").unwrap_or(lines);
        // Without an early end, so that many letters are looked at together.
        if own.iter().fold(true, |all, c| all & c.is_ascii_alphabetic()) {
            return own;
        }
        room.clear();
        for line in own.split(|&c| c == b'\n') {
            if line.iter().fold(true, |all, c| all & c.is_ascii_alphabetic()) {
                room.extend_from_slice(line);
            } else {
                room.extend(line.iter().filter(|c| c.is_ascii_alphabetic()));
            }
        }
        room
    }

    /// Whether the first records look like DNA or RNA, in which groups of three letters say nothing.
    pub fn look_like_dna(&self) -> bool {
        let (mut room, mut bases, mut all) = (Vec::new(), 0, 0);
        for i in 0..self.len().min(1000) {
            let letters = self.letters(i, &mut room);
            all += letters.len();
            bases += letters.iter().filter(|c| b"ACGTUN".contains(&c.to_ascii_uppercase())).count();
        }
        all > 0 && bases as f64 > 0.95 * all as f64
    }
}

/// Four bits for each of the 128 numbers, which hold all that the 2,048 bits of the row do.
#[repr(align(64))]
#[derive(Clone, Copy)]
struct Row([u8; 64]);

impl Row {
    fn new(letters: &[u8], groups: &mut Vec<u64>) -> Self {
        groups.clear();
        groups.extend(letters.windows(LETTERS).map(|group| group.iter().fold(0, |key, &c| key << 5 | (c & 31) as u64)));
        let row = oph_shingles(groups);
        let number = |k: usize| u16::from_le_bytes([row[2 * k], row[2 * k + 1]]).trailing_zeros() as u8 & 15;
        Self(std::array::from_fn(|k| number(2 * k) | number(2 * k + 1) << 4))
    }

    /// How many of the 128 numbers agree.
    #[inline(always)]
    fn agree(&self, other: &Self) -> u32 {
        let mut count = 0u8;
        for k in 0..64 {
            let differ = self.0[k] ^ other.0[k];
            count += (differ & 15 == 0) as u8 + (differ >> 4 == 0) as u8;
        }
        count as u32
    }

    #[inline(always)]
    fn key(&self, places: &[usize; KEY]) -> usize {
        places.iter().fold(0, |key, &k| key << 4 | (self.0[k / 2] >> (k % 2 * 4) & 15) as usize)
    }
}

/// More pairs than the caller allowed.
#[derive(Debug, PartialEq)]
pub struct TooMany;

/// Pairs of rows that agree in at least `AGREE` numbers, each once.
fn candidates(rows: &[Row], most: u64, threads: usize) -> Result<Vec<[u32; 2]>, TooMany> {
    let mut seed = 1;
    let tables: Vec<[usize; KEY]> = (0..TABLES)
        .map(|_| {
            let mut places = Vec::new();
            while places.len() < KEY {
                seed += 1;
                let place = mix64(seed) as usize % 128;
                if !places.contains(&place) {
                    places.push(place);
                }
            }
            places.try_into().unwrap()
        })
        .collect();
    let count = AtomicU64::new(0);
    let found = par::jobs(TABLES, threads, || (Vec::new(), Vec::new(), Vec::new()), |(keys, ids, near): &mut (Vec<u32>, Vec<u32>, Vec<Row>), t| {
        // Sorts the rows by key: after this, ends[k] is the end of the rows with key k.
        let mut ends = vec![0u32; (1 << (4 * KEY)) + 1];
        keys.clear();
        keys.extend(rows.iter().map(|row| row.key(&tables[t]) as u32));
        keys.iter().for_each(|&key| ends[key as usize + 1] += 1);
        for k in 1..ends.len() {
            ends[k] += ends[k - 1];
        }
        ids.clear();
        ids.resize(rows.len(), 0);
        for (i, &key) in keys.iter().enumerate() {
            let end = &mut ends[key as usize];
            ids[*end as usize] = i as u32;
            *end += 1;
        }
        let (mut out, mut from) = (Vec::new(), 0);
        for &end in &ends[..ends.len() - 1] {
            let own = &ids[from..end as usize];
            from = end as usize;
            for &i in &ids[(from + 32).min(ids.len())..(from + 64).min(ids.len())] {
                prefetch(&rows[i as usize]);
            }
            if own.len() < 2 || count.load(Ordering::Relaxed) > most {
                continue;
            }
            near.clear();
            near.extend(own.iter().map(|&i| rows[i as usize]));
            for a in 0..own.len() {
                let (row, before) = (near[a], out.len());
                for b in a + 1..own.len() {
                    // Only the first table in which two rows meet reports them.
                    if row.agree(&near[b]) >= AGREE && !tables[..t].iter().any(|places| row.key(places) == near[b].key(places)) {
                        out.push([own[a], own[b]]);
                    }
                }
                if out.len() > before && count.fetch_add((out.len() - before) as u64, Ordering::Relaxed) > most {
                    break;
                }
            }
        }
        out
    });
    if count.into_inner() > most { Err(TooMany) } else { Ok(found.concat()) }
}

/// Memory that `distance` uses again.
#[derive(Default)]
struct Room {
    /// For each 64 letters of the longer protein, where each letter occurs.
    places: Vec<[u64; 32]>,
    /// Where a column of the table rises and where it falls from one row to the next.
    column: Vec<(u64, u64)>,
}

/// The letters to insert, delete or replace to make `a` from `b`, or `None` if there are more than `most`.
/// It follows only the diagonals that `most` changes can reach (Ukkonen 1985), 64 at a time (Myers 1999, Hyyrö 2003).
fn distance(a: &[u8], b: &[u8], most: usize, room: &mut Room) -> Option<usize> {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let apart = long.len() - short.len();
    if apart > most {
        return None;
    }
    let above = (most - apart) / 2;
    let words = most / 64 + 1;
    let Room { places, column } = room;
    // `places` has empty words before the first letter, so that the window of diagonals may start there.
    let pad = above.div_ceil(64);
    places.clear();
    places.resize(pad + long.len().div_ceil(64) + words + 2, [0; 32]);
    for (i, &c) in long.iter().enumerate() {
        places[pad + i / 64][(c & 31) as usize] |= 1 << (i % 64);
    }
    // At column j, bit k is row j + 1 + k - above. At first, rows up to 0 fall by one each and the others rise.
    column.clear();
    column.extend((0..words).map(|w| {
        let falls = above.saturating_sub(w * 64);
        let rise = if falls >= 64 { 0 } else { !0u64 << falls };
        (rise, !rise)
    }));
    let (last_word, last_bit) = ((above + apart) / 64, (above + apart) % 64);
    // The value on the diagonal that ends in the last corner, which never falls.
    let mut score = apart;
    for (j, &c) in short.iter().enumerate() {
        let (at, c) = (j + pad * 64 - above, (c & 31) as usize);
        let (first, shift) = (at / 64, at % 64);
        let same_as_diagonal = |w: usize, (rise, fall): (u64, u64), carry: &mut bool| {
            let equal = (((places[first + w + 1][c] as u128) << 64 | places[first + w][c] as u128) >> shift) as u64;
            let (sum, over) = (equal & rise).overflowing_add(rise);
            let (sum, over_too) = sum.overflowing_add(*carry as u64);
            *carry = over | over_too;
            (sum ^ rise) | equal | fall
        };
        let mut carry = false;
        let mut same = same_as_diagonal(0, column[0], &mut carry);
        for w in 0..words {
            let next = if w + 1 < words { same_as_diagonal(w + 1, column[w + 1], &mut carry) } else { 0 };
            if w == last_word {
                score += (same >> last_bit & 1 == 0) as usize;
            }
            let (rise, fall) = column[w];
            let (right_up, right_down) = (fall | !(same | rise), same & rise);
            let below = same >> 1 | next << 63;
            column[w] = (right_down | !(below | right_up), below & right_up);
            same = next;
        }
        if score > most {
            return None;
        }
    }
    Some(score)
}

/// Whether 1 - changes / length of the longer one is at least `identity`.
fn alike(a: &[u8], b: &[u8], identity: f64, room: &mut Room) -> bool {
    let most = ((1.0 - identity) * a.len().max(b.len()) as f64 + 1e-9) as usize;
    distance(a, b, most, room).is_some()
}

/// The first of each set of equal proteins, and for each protein the place of its first one in that list.
fn distinct(proteins: &Proteins, threads: usize) -> (Vec<u32>, Vec<u32>) {
    let count = proteins.len();
    let mut keyed = par::jobs(count.div_ceil(PART), threads, Vec::new, |room, part| {
        let hash = |i: usize, room: &mut Vec<u8>| {
            let letters = proteins.letters(i, room);
            letters.chunks(8).fold(letters.len() as u64, |hash, eight| {
                mix64(hash.rotate_left(5) ^ eight.iter().fold(1, |word, &c| word << 5 | (c & 31) as u64))
            })
        };
        (part * PART..count.min((part + 1) * PART)).map(|i| (hash(i, room), i as u32)).collect::<Vec<_>>()
    })
    .concat();
    keyed.sort_unstable();
    let mut first: Vec<u32> = (0..count as u32).collect();
    let (mut one, mut two) = (Vec::new(), Vec::new());
    for same in keyed.chunk_by(|a, b| a.0 == b.0).filter(|same| same.len() > 1) {
        let letters = proteins.letters(same[0].1 as usize, &mut one);
        for &(_, i) in &same[1..] {
            // Two different proteins with one hash stay apart.
            if letters.eq_ignore_ascii_case(proteins.letters(i as usize, &mut two)) {
                first[i as usize] = same[0].1;
            }
        }
    }
    let mut firsts = Vec::new();
    for i in 0..count {
        first[i] = if first[i] == i as u32 {
            firsts.push(i as u32);
            firsts.len() as u32 - 1
        } else {
            // An earlier protein, whose place is known by now.
            first[first[i] as usize]
        };
    }
    (firsts, first)
}

/// What `cluster` found.
pub struct Clusters {
    /// For each protein the number of its representative, which is its own if it is one.
    pub of: Vec<u32>,
    pub count: usize,
    /// Pairs of different proteins that are similar enough.
    pub pairs: usize,
}

/// Puts each protein in the cluster of a representative that has at least `identity` with it. The protein with the most
/// similar ones becomes a representative first, and takes all of them that are still free.
///
/// Identity is 1 - changes / length of the longer protein, over the whole length of both. It must be at least
/// `LEAST_IDENTITY`. Some pairs just above 90% are missed, more of them among short proteins. The work and the memory
/// grow with the number of similar pairs, so it ends with `TooMany` if more than `most` pairs have to be checked.
pub fn cluster(proteins: &Proteins, identity: f64, most: u64, threads: usize) -> Result<Clusters, TooMany> {
    assert!((LEAST_IDENTITY..=1.0).contains(&identity) && proteins.len() < u32::MAX as usize);
    let (firsts, place) = distinct(proteins, threads);
    let count = firsts.len();
    let rows = par::jobs(count.div_ceil(PART), threads, || (Vec::new(), Vec::new()), |(room, groups), part| {
        let own = &firsts[part * PART..count.min((part + 1) * PART)];
        own.iter().map(|&i| Row::new(proteins.letters(i as usize, room), groups)).collect::<Vec<_>>()
    })
    .concat();
    let found = candidates(&rows, most, threads)?;
    drop(rows);
    let pairs = par::jobs(found.len().div_ceil(PART), threads, Default::default, |(one, two, room): &mut (Vec<u8>, Vec<u8>, Room), part| {
        let own = &found[part * PART..found.len().min((part + 1) * PART)];
        let similar = |pair: &&[u32; 2]| {
            let [a, b] = pair.map(|k| firsts[k as usize] as usize);
            alike(proteins.letters(a, one), proteins.letters(b, two), identity, room)
        };
        own.iter().filter(similar).copied().collect::<Vec<_>>()
    })
    .concat();
    drop(found);

    // The neighbours of protein k are near[starts[k]..starts[k + 1]].
    let mut starts = vec![0u64; count + 1];
    pairs.iter().flatten().for_each(|&k| starts[k as usize + 1] += 1);
    for k in 0..count {
        starts[k + 1] += starts[k];
    }
    let (mut next, mut near) = (starts.clone(), vec![0u32; 2 * pairs.len()]);
    for &[a, b] in &pairs {
        for (own, other) in [(a, b), (b, a)] {
            near[next[own as usize] as usize] = other;
            next[own as usize] += 1;
        }
    }
    let around = |k: usize| &near[starts[k] as usize..starts[k + 1] as usize];
    // Equal proteins count as neighbours too.
    let mut copies = vec![0u64; count];
    place.iter().for_each(|&k| copies[k as usize] += 1);
    let similar: Vec<u64> = (0..count).map(|k| copies[k] + around(k).iter().map(|&other| copies[other as usize]).sum::<u64>()).collect();
    let mut order: Vec<u32> = (0..count as u32).collect();
    order.sort_unstable_by_key(|&k| (Reverse(similar[k as usize]), k));

    let (mut head, mut clusters) = (vec![u32::MAX; count], 0);
    for &k in &order {
        if head[k as usize] == u32::MAX {
            clusters += 1;
            head[k as usize] = k;
            for &other in around(k as usize) {
                if head[other as usize] == u32::MAX {
                    head[other as usize] = k;
                }
            }
        }
    }
    let of = place.iter().map(|&k| firsts[head[k as usize] as usize]).collect();
    Ok(Clusters { of, count: clusters, pairs: pairs.len() })
}

const USAGE: &str = "\
fastscan proteins puts similar proteins in clusters. It was measured with up to 16 million of them.

  fastscan proteins IN.fasta OUT.tsv [OPTIONS]

Each line of the result has a representative, a tab and a member, by the first word of their names. A representative
is a member of its own cluster. Use - as OUT.tsv for the standard output.

  --identity N            least identity of a member with its representative, from 0.9 to 1 (default 0.9)
                          identity = 1 - changed letters / length of the longer protein, over their whole length
  --representatives OUT   write the records of the representatives to a FASTA file
  --most-pairs N          stop if more pairs than this have to be checked (default 1000000000, about 16 GB)
  --threads N, -j N       (default: all cores)

Some pairs just above 90% identity are missed, more of them among short proteins; from 93% on nearly none are. The work
grows with the square of the size of a family: 10,000 variants of one protein took 99 s.";

/// The command `fastscan proteins`.
pub fn run_cli(args: &[String]) {
    let start = Instant::now();
    let (mut identity, mut most, mut threads, mut representatives, mut rest) = (LEAST_IDENTITY, 1_000_000_000u64, 0, None, Vec::new());
    let mut args = Args::new(args);
    while let Some(arg) = args.take() {
        match arg {
            "--identity" => identity = args.number(arg),
            "--representatives" => representatives = Some(args.value(arg)),
            "--most-pairs" => most = args.number(arg),
            "--threads" | "-j" => threads = args.number(arg),
            "--help" | "-h" => return println!("{USAGE}"),
            flag if flag.starts_with('-') && flag != "-" => fail(format_args!("unknown option {flag}\n\n{USAGE}")),
            value => rest.push(value),
        }
    }
    let [input, output] = rest[..] else { fail(format_args!("needs an input and an output file\n\n{USAGE}")) };
    if !(LEAST_IDENTITY..=1.0).contains(&identity) {
        fail(format_args!("--identity must be from {LEAST_IDENTITY} to 1, not {identity}"));
    }
    let threads = par::threads(threads);
    let file = std::fs::File::open(input).or_fail(format_args!("cannot read {input}"));
    let size = file.metadata().or_fail(format_args!("cannot read {input}")).len();
    let view = TileView::open_range(&file, 0, size as usize).or_fail(format_args!("cannot read {input}"));
    let data = view.as_slice();
    if data.starts_with(&[0x1f, 0x8b]) {
        fail(format_args!("{input} is packed; unpack it first, for example with gunzip"));
    }
    let proteins = Proteins::new(data, threads);
    if proteins.is_empty() {
        fail(format_args!("{input} has no FASTA records, which begin with >"));
    }
    if proteins.look_like_dna() {
        fail(format_args!("{input} looks like DNA or RNA, and this command is for proteins"));
    }
    if proteins.len() >= u32::MAX as usize {
        fail(format_args!("{input} has too many proteins"));
    }
    let found = cluster(&proteins, identity, most, threads).unwrap_or_else(|TooMany| {
        fail(format_args!("more than {most} pairs of proteins look similar; allow more with --most-pairs if there is memory for 16 bytes each"))
    });
    write_to(output, |out| {
        found.of.iter().enumerate().try_for_each(|(i, &head)| {
            out.write_all(proteins.name(head as usize))?;
            out.write_all(b"\t")?;
            out.write_all(proteins.name(i))?;
            out.write_all(b"\n")
        })
    })
    .unwrap_or_else(|message| fail(message));
    if let Some(path) = representatives {
        write_to(path, |out| {
            (0..proteins.len()).filter(|&i| found.of[i] == i as u32).try_for_each(|i| {
                let record = &data[proteins.starts[i]..proteins.starts[i + 1]];
                out.write_all(record)?;
                if record.ends_with(b"\n") { Ok(()) } else { out.write_all(b"\n") }
            })
        })
        .unwrap_or_else(|message| fail(message));
    }
    let line = format!("proteins={} clusters={} pairs={} total={:.3}", proteins.len(), found.count, found.pairs, start.elapsed().as_secs_f64());
    if output == "-" { eprintln!("{line}") } else { println!("{line}") }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Random(u64);

    impl Random {
        fn below(&mut self, most: usize) -> usize {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            mix64(self.0) as usize % most
        }

        fn protein(&mut self, length: usize, kinds: usize) -> Vec<u8> {
            (0..length).map(|_| b"ACDEFGHIKLMNPQRSTVWY"[self.below(kinds)]).collect()
        }

        fn change(&mut self, protein: &[u8], changes: usize) -> Vec<u8> {
            let mut out = protein.to_vec();
            for _ in 0..changes {
                let (at, letter) = (self.below(out.len().max(1)), self.protein(1, 20)[0]);
                match self.below(3) {
                    0 if out.len() > 1 => drop(out.remove(at)),
                    1 => out.insert(at, letter),
                    _ if !out.is_empty() => out[at] = letter,
                    _ => {}
                }
            }
            out
        }
    }

    fn simple_distance(a: &[u8], b: &[u8]) -> usize {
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
        row[b.len()]
    }

    #[test]
    fn distance_is_that_of_the_whole_table() {
        let (mut random, mut room) = (Random(1), Room::default());
        for round in 0..2000 {
            let length = [0, 5, 64, 65, 128, 300, 900][round % 7] + random.below(3);
            let a = random.protein(length, if round % 2 == 0 { 3 } else { 20 });
            let changes = random.below(length + 1);
            let b = random.change(&a, changes);
            let right = simple_distance(&a, &b);
            for most in [right.saturating_sub(1), right, right + 1, right + 7, 63, 64, 130, 200] {
                assert_eq!(distance(&a, &b, most, &mut room), (right <= most).then_some(right), "{} {} {most}", a.len(), b.len());
            }
        }
    }

    #[test]
    fn clusters_are_those_of_all_pairs() {
        let (mut random, mut all) = (Random(2), Vec::new());
        for _ in 0..40 {
            let length = 60 + random.below(500);
            let first = random.protein(length, 20);
            for _ in 0..random.below(8) {
                let changes = random.below(length / 16);
                all.push(random.change(&first, changes));
            }
            all.push(first.clone());
            all.push(first);
        }
        for i in (1..all.len()).rev() {
            let other = random.below(i + 1);
            all.swap(i, other);
        }
        // Names, long lines, short lines, small letters and the ends of lines of Windows.
        let mut fasta = Vec::new();
        for (i, protein) in all.iter().enumerate() {
            fasta.extend(format!(">p{i} some > name\n").bytes());
            match i % 3 {
                0 => fasta.extend(protein),
                1 => protein.chunks(60).for_each(|line| fasta.extend([line, b"\r\n"].concat())),
                _ => fasta.extend([&protein.to_ascii_lowercase()[..], b"*"].concat()),
            }
            fasta.push(b'\n');
        }
        let proteins = Proteins::new(&fasta, 3);
        assert_eq!((proteins.len(), proteins.name(7)), (all.len(), &b"p7"[..]));
        assert!(!proteins.look_like_dna());

        let mut changes = vec![vec![0; all.len()]; all.len()];
        for a in 0..all.len() {
            for b in 0..a {
                changes[a][b] = simple_distance(&all[a], &all[b]);
                changes[b][a] = changes[a][b];
            }
        }
        for identity in [0.9, 0.97] {
            let similar = |a: usize, b: usize| changes[a][b] as f64 <= (1.0 - identity) * all[a].len().max(all[b].len()) as f64 + 1e-9;
            let near: Vec<Vec<usize>> = (0..all.len()).map(|a| (0..all.len()).filter(|&b| similar(a, b)).collect()).collect();
            let mut order: Vec<usize> = (0..all.len()).collect();
            order.sort_by_key(|&a| (Reverse(near[a].len()), a));
            let mut right = vec![u32::MAX; all.len()];
            for a in order {
                if right[a] == u32::MAX {
                    near[a].iter().for_each(|&b| if right[b] == u32::MAX { right[b] = a as u32 });
                }
            }
            let found = cluster(&proteins, identity, 1 << 30, 3).unwrap();
            assert_eq!(found.of, right);
            assert_eq!(found.count, right.iter().enumerate().filter(|&(i, &head)| i as u32 == head).count());
        }
        assert_eq!(cluster(&proteins, 0.9, 10, 3).err(), Some(TooMany));
    }

    #[test]
    fn odd_files() {
        let of = |text: &str| cluster(&Proteins::new(text.as_bytes(), 2), 0.9, 100, 2).unwrap().of;
        assert_eq!(of(""), []);
        assert_eq!(of("no records\n"), []);
        assert_eq!(of(">"), [0]);
        assert_eq!(of(">a\n>b\nMK\n>c\n\n>d\nmk\n>e\nMKV"), [0, 1, 0, 1, 4]);
        assert!(Proteins::new(b">x\nACGTNNACGTACGT\n", 1).look_like_dna());
    }
}
