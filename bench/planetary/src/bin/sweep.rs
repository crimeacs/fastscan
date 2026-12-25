//! Unnamed proteins of TrEMBL against the named ones of Swiss-Prot. Swiss-Prot stays in memory, TrEMBL streams past.
#[path = "../counters.rs"]
mod counters;
#[path = "../edit.rs"]
mod edit;
#[path = "../names.rs"]
mod names;
use edit::{Pattern, most};
use names::{fragment, unnamed};
use fastscan::encode::{mix64, oph_shingles};
use fastscan::par;
use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, mpsc};

/// A row sets one of 16 bits in each of 128 groups, so 4 bits per group hold all of it.
type Packed = [u64; 8];
fn pack(sequence: &[u8], k: usize, words: &mut Vec<u64>) -> Packed {
    words.clear();
    words.extend(sequence.windows(k).map(|w| w.iter().fold(0u64, |h, &c| h << 5 | (c & 31) as u64)));
    let row = oph_shingles(words);
    let mut out = [0; 8];
    for g in 0..128 {
        let group = u16::from_le_bytes([row[2 * g], row[2 * g + 1]]);
        debug_assert!(group.count_ones() == 1);
        out[g / 16] |= (group.trailing_zeros() as u64 & 15) << (g % 16 * 4);
    }
    out
}

/// Groups that agree, of 128. This is the number of common bits of the rows.
#[inline(always)]
fn agree(a: &Packed, b: &Packed) -> u32 {
    128 - (0..8).map(|w| {
        let x = a[w] ^ b[w];
        ((x | x >> 1 | x >> 2 | x >> 3) & 0x1111_1111_1111_1111).count_ones()
    }).sum::<u32>()
}

/// Common bits that a similarity of bits needs.
fn common(bits: f64) -> u32 { (256.0 * bits / (1.0 + bits) - 1e-9).ceil() as u32 }

const TABLES: usize = 64;
const GROUPS: usize = 5;

struct Index { groups: Vec<[usize; GROUPS]>, heads: Vec<Vec<u32>>, ids: Vec<Vec<u32>>, rows: Vec<Packed> }
impl Index {
    fn key(row: &Packed, groups: &[usize; GROUPS]) -> usize {
        groups.iter().fold(0, |key, &g| key << 4 | (row[g / 16] >> (g % 16 * 4) & 15) as usize)
    }
    fn new(rows: Vec<Packed>, threads: usize) -> Self {
        let mut x = 1u64;
        let groups: Vec<[usize; GROUPS]> = (0..TABLES).map(|_| {
            let mut own: Vec<usize> = Vec::new();
            while own.len() < GROUPS { x += 1; let g = mix64(x) as usize % 128; if !own.contains(&g) { own.push(g) } }
            own.try_into().unwrap()
        }).collect();
        let (heads, ids) = par::jobs(TABLES, threads, || (), |_, t| {
            let mut heads = vec![0u32; (1 << (4 * GROUPS)) + 1];
            for row in &rows { heads[Self::key(row, &groups[t]) + 1] += 1 }
            for k in 1..heads.len() { heads[k] += heads[k - 1] }
            let (mut at, mut ids) = (heads.clone(), vec![0u32; rows.len()]);
            for (i, row) in rows.iter().enumerate() {
                let slot = &mut at[Self::key(row, &groups[t])];
                ids[*slot as usize] = i as u32;
                *slot += 1;
            }
            (heads, ids)
        }).into_iter().unzip();
        Index { groups, heads, ids, rows }
    }
    /// Rows with at least `least` common bits, each once.
    fn find(&self, row: &Packed, least: u32, seen: &mut Vec<u32>, stamp: &mut u32, out: &mut Vec<u32>) -> u64 {
        out.clear();
        seen.resize(self.rows.len(), 0);
        *stamp += 1;
        let mut met = 0;
        for t in 0..TABLES {
            let key = Self::key(row, &self.groups[t]);
            for &i in &self.ids[t][self.heads[t][key] as usize..self.heads[t][key + 1] as usize] {
                if seen[i as usize] != *stamp {
                    seen[i as usize] = *stamp;
                    met += 1;
                    if agree(row, &self.rows[i as usize]) >= least { out.push(i) }
                }
            }
        }
        met
    }
}

struct Known { id: String, name: String, organism: String, sequence: Vec<u8> }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let threads: usize = a[3].parse().unwrap();
    let text = std::fs::read_to_string(&a[2]).unwrap();
    let all: Vec<Known> = text.lines().map(|l| {
        let v: Vec<&str> = l.split('\t').collect();
        Known { id: v[0].into(), name: v[1].into(), organism: v[2].into(), sequence: v[4].as_bytes().to_vec() }
    }).collect();
    let (new, old) = (common(0.40), common(0.56));
    match a[1].as_str() {
        // recall SPROT.tsv THREADS TRUTH: the index on Swiss-Prot itself, against exact truth
        "recall" => {
            let index = Index::new(par::jobs(all.len(), threads, Vec::new, |w, i| pack(&all[i].sequence, 3, w)), threads);
            let fours = par::jobs(all.len(), threads, Vec::new, |w, i| pack(&all[i].sequence, 4, w));
            let mut truth: HashMap<u32, Vec<(u32, f64)>> = HashMap::new();
            for l in std::fs::read_to_string(&a[4]).unwrap().lines() {
                let v: Vec<&str> = l.split('\t').collect();
                truth.entry(v[0].parse().unwrap()).or_default().push((v[1].parse().unwrap(), v[2].parse().unwrap()));
            }
            let (mut seen, mut stamp, mut out, mut sums) = (Vec::new(), 0, Vec::new(), [[0u32; 3]; 3]);
            for (&q, pairs) in &truth {
                index.find(&index.rows[q as usize], new, &mut seen, &mut stamp, &mut out);
                let found: HashSet<u32> = out.iter().copied().collect();
                for &(i, s) in pairs {
                    let band = &mut sums[if s < 0.95 - 1e-6 { 0 } else if s < 0.98 - 1e-6 { 1 } else { 2 }];
                    band[0] += 1;
                    band[1] += found.contains(&i) as u32;
                    band[2] += (agree(&fours[q as usize], &fours[i as usize]) >= old) as u32;
                }
            }
            for (name, s) in ["90-95%", "95-98%", "98-100%"].iter().zip(sums) {
                println!("{name}: {} pairs, new {:.4}, old {:.4}", s[0], s[1] as f64 / s[0] as f64, s[2] as f64 / s[0] as f64);
            }
        }
        // stream SPROT.tsv THREADS OUT.tsv [MOST_RECORDS] < TrEMBL.fasta
        "stream" => {
            let start = counters::mark();
            let limit: u64 = a.get(5).map_or(u64::MAX, |v| v.parse().unwrap());
            let known: Vec<Known> = all.into_iter().filter(|p| p.sequence.len() >= 40 && !fragment(&p.name) && !unnamed(&p.name)).collect();
            let index = Index::new(par::jobs(known.len(), threads, Vec::new, |w, i| pack(&known[i].sequence, 3, w)), threads);
            let fours = par::jobs(known.len(), threads, Vec::new, |w, i| pack(&known[i].sequence, 4, w));
            let built = start.cost();
            eprintln!("{} named proteins, index {:.1} gcyc; common bits from {new}, before {old}", known.len(), built.cycles / 1e9);
            let out = Mutex::new(std::io::BufWriter::new(std::fs::File::create(&a[4]).unwrap()));
            writeln!(out.lock().unwrap(), "protein\tname\torganism\ttaxon\tlength\tknown\tknown_name\tknown_organism\tsimilarity\tmatches\tnames\told_setting\told_best").unwrap();
            let names = ["records", "letters", "unnamed", "searched", "met", "candidates", "good"];
            let sums: [AtomicU64; 7] = Default::default();
            // By best similarity: 90-95, 95-100, identical; all, and those the old setting finds.
            let tiers: [[AtomicU64; 2]; 3] = Default::default();
            let (send, receive) = mpsc::sync_channel::<Vec<u8>>(threads * 2);
            let receive = Mutex::new(receive);
            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(|| {
                        let (mut seen, mut stamp, mut found, mut words, mut state, mut sequence) = (Vec::new(), 0, Vec::new(), Vec::new(), Vec::new(), Vec::new());
                        loop {
                            let Ok(block) = receive.lock().unwrap().recv() else { return };
                            let (mut lines, mut own) = (String::new(), [0u64; 7]);
                            // Names may hold a '>' too, so only one at the start of a line begins a record.
                            let mut left: &[u8] = &block;
                            while !left.is_empty() {
                                let cut = left.windows(2).position(|w| w == b"\n>").map_or(left.len(), |at| at + 1);
                                let (record, next) = left.split_at(cut);
                                left = next;
                                let record = record.strip_prefix(b">").expect("a record starts with >");
                                let end = record.iter().position(|&b| b == b'\n').unwrap_or(record.len());
                                let head = String::from_utf8_lossy(&record[..end]);
                                sequence.clear();
                                sequence.extend(record[end..].iter().filter(|b| b.is_ascii_alphabetic()).map(u8::to_ascii_uppercase));
                                own[0] += 1;
                                own[1] += sequence.len() as u64;
                                let (id, rest) = head.split_once(' ').unwrap_or((&head, ""));
                                let (name, tail) = rest.split_once(" OS=").unwrap_or((rest, ""));
                                if !unnamed(name) { continue }
                                own[2] += 1;
                                if fragment(name) || sequence.len() < 40 { continue }
                                own[3] += 1;
                                own[4] += index.find(&pack(&sequence, 3, &mut words), new, &mut seen, &mut stamp, &mut found);
                                own[5] += found.len() as u64;
                                if found.is_empty() { continue }
                                let pattern = Pattern::new(&sequence);
                                let mut good: Vec<(f64, u32)> = found.iter().filter_map(|&i| {
                                    let other = &known[i as usize].sequence;
                                    let d = if *other == sequence { 0 } else { pattern.distance(other, most(sequence.len(), other.len(), 0.9), &mut state)? };
                                    Some((1.0 - d as f64 / sequence.len().max(other.len()) as f64, i))
                                }).collect();
                                if good.is_empty() { continue }
                                own[6] += good.len() as u64;
                                good.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                                let four = pack(&sequence, 4, &mut words);
                                let before = good.iter().find(|g| g.0 >= 1.0 || agree(&four, &fours[g.1 as usize]) >= old).map(|g| g.0);
                                let (best, k) = (good[0].0, &known[good[0].1 as usize]);
                                let tier = &tiers[if best >= 1.0 { 2 } else if best >= 0.95 - 1e-9 { 1 } else { 0 }];
                                tier[0].fetch_add(1, Relaxed);
                                tier[1].fetch_add(before.is_some() as u64, Relaxed);
                                let distinct = good.iter().map(|g| known[g.1 as usize].name.as_str()).collect::<HashSet<_>>().len();
                                let (organism, more) = tail.split_once(" OX=").unwrap_or((tail, ""));
                                lines += &format!("{id}\t{name}\t{organism}\t{}\t{}\t{}\t{}\t{}\t{best:.4}\t{}\t{distinct}\t{}\t{:.4}\n",
                                    more.split(' ').next().unwrap(), sequence.len(), k.id, k.name, k.organism, good.len(), before.is_some() as u8, before.unwrap_or(0.0));
                            }
                            out.lock().unwrap().write_all(lines.as_bytes()).unwrap();
                            sums.iter().zip(own).for_each(|(sum, own)| { sum.fetch_add(own, Relaxed); });
                        }
                    });
                }
                // Blocks end before the start of a record.
                let (mut input, mut rest, mut read) = (std::io::stdin().lock(), Vec::new(), 0u64);
                loop {
                    let had = rest.len();
                    let got = input.by_ref().take(4 << 20).read_to_end(&mut rest).unwrap();
                    if got == 0 { if !rest.is_empty() { send.send(rest).unwrap() } break }
                    let Some(cut) = rest.windows(2).rposition(|w| w == b"\n>").filter(|_| rest.len() > had) else { continue };
                    let next = rest.split_off(cut + 1);
                    read += rest.windows(2).filter(|w| w == b"\n>").count() as u64 + 1;
                    send.send(std::mem::replace(&mut rest, next)).unwrap();
                    if read >= limit { break }
                }
                drop(send);
            });
            let c = start.cost();
            for (name, sum) in names.iter().zip(&sums) { println!("{name}\t{}", sum.load(Relaxed)) }
            for (name, t) in ["90-95%", "95-100%", "identical"].iter().zip(&tiers) { println!("{name}\tnew {}\told {}", t[0].load(Relaxed), t[1].load(Relaxed)) }
            println!("gcyc {:.1} (index {:.1})\tginstr {:.0}\tsecs {:.0}", c.cycles / 1e9, built.cycles / 1e9, c.instructions / 1e9, c.secs);
        }
        _ => panic!("mode"),
    }
}
