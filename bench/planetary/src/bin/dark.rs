//! Unnamed proteins of TrEMBL against each other: pairs that are nearly identical in different genera.
#[path = "../counters.rs"]
mod counters;
#[path = "../edit.rs"]
mod edit;
#[path = "../names.rs"]
mod names;
use edit::{Pattern, most};
use fastscan::encode::oph_shingles;
use fastscan::{par, vast};
use std::collections::HashMap;
use std::fs::File;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{BufWriter, Read, Write};
use std::os::unix::fs::FileExt;
use std::sync::{Mutex, mpsc};

const SHORTEST: usize = 60;

/// Few different letters or many repeated words: such sequences resemble each other without being related.
fn simple(s: &[u8]) -> bool {
    let mut counts = [0f64; 32];
    s.iter().for_each(|&c| counts[(c & 31) as usize] += 1.0);
    let n = s.len() as f64;
    let bits: f64 = counts.iter().filter(|&&c| c > 0.0).map(|c| -(c / n) * (c / n).log2()).sum();
    let mut words: Vec<&[u8]> = s.windows(3).collect();
    let all = words.len() as f64;
    words.sort_unstable();
    words.dedup();
    bits < 3.4 || (words.len() as f64) < all.min(2000.0) * 0.6 || counts[(b'X' & 31) as usize] > 0.02 * n
}

/// The first word of the organism that can be a genus, or nothing.
fn genus(organism: &str) -> String {
    let word = organism.split_whitespace().map(|w| w.trim_matches(|c: char| !c.is_alphabetic()))
        .find(|w| !w.is_empty() && !matches!(*w, "Candidatus" | "uncultured" | "unclassified" | "Uncultured" | "cf" | "aff")).unwrap_or("");
    if word.starts_with(|c: char| c.is_uppercase()) { word.to_string() } else { String::new() }
}

struct Out { count: u64, at: u64, seen: HashMap<u64, u32>, meta: BufWriter<File>, same: BufWriter<File>, letters: BufWriter<File>, rows: BufWriter<File> }

fn extract(dir: &str, threads: usize) {
    let start = counters::mark();
    let make = |name: &str| BufWriter::with_capacity(1 << 20, File::create(format!("{dir}/{name}")).unwrap());
    let out = Mutex::new(Out { count: 0, at: 0, seen: HashMap::new(), meta: make("meta.tsv"), same: make("same.tsv"), letters: make("letters"), rows: make("rows.fp") });
    let sums = Mutex::new([0u64; 4]);
    let (send, receive) = mpsc::sync_channel::<Vec<u8>>(threads * 2);
    let receive = Mutex::new(receive);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut words = Vec::new();
                loop {
                    let Ok(block) = receive.lock().unwrap().recv() else { return };
                    let (mut own, mut kept, mut left) = ([0u64; 4], Vec::new(), &block[..]);
                    while !left.is_empty() {
                        let cut = left.windows(2).position(|w| w == b"\n>").map_or(left.len(), |at| at + 1);
                        let (record, next) = left.split_at(cut);
                        left = next;
                        let record = record.strip_prefix(b">").expect("a record starts with >");
                        let end = record.iter().position(|&b| b == b'\n').unwrap_or(record.len());
                        let head = String::from_utf8_lossy(&record[..end]);
                        own[0] += 1;
                        let (id, rest) = head.split_once(' ').unwrap_or((&head, ""));
                        let (name, tail) = rest.split_once(" OS=").unwrap_or((rest, ""));
                        if !names::unnamed(name) || names::fragment(name) { continue }
                        let sequence: Vec<u8> = record[end..].iter().filter(|b| b.is_ascii_alphabetic()).map(u8::to_ascii_uppercase).collect();
                        if sequence.len() < SHORTEST { continue }
                        own[1] += 1;
                        if simple(&sequence) { own[2] += 1; continue }
                        words.clear();
                        words.extend(sequence.windows(3).map(|w| w.iter().fold(0u64, |h, &c| h << 5 | (c & 31) as u64)));
                        let row = oph_shingles(&words);
                        let mut h = DefaultHasher::new();
                        sequence.hash(&mut h);
                        let (organism, more) = tail.split_once(" OX=").unwrap_or((tail, ""));
                        let accession = id.split('|').nth(1).unwrap_or(id);
                        kept.push((h.finish(), format!("{accession}\t{}\t{}\t{organism}\t{name}\n", more.split(' ').next().unwrap(), sequence.len()), sequence, row));
                    }
                    let mut o = out.lock().unwrap();
                    let o = &mut *o;
                    for (hash, line, sequence, row) in kept {
                        // Copies of a sequence get one row; the others are listed with its number.
                        if let Some(first) = o.seen.get(&hash) { write!(o.same, "{first}\t{line}").unwrap(); own[3] += 1; continue }
                        o.seen.insert(hash, o.count as u32);
                        write!(o.meta, "{}\t{line}", o.at).unwrap();
                        o.letters.write_all(&sequence).unwrap();
                        o.rows.write_all(&row).unwrap();
                        o.at += sequence.len() as u64;
                        o.count += 1;
                    }
                    let mut all = sums.lock().unwrap();
                    (0..4).for_each(|i| all[i] += own[i]);
                }
            });
        }
        let (mut input, mut rest) = (std::io::stdin().lock(), Vec::new());
        loop {
            let got = input.by_ref().take(4 << 20).read_to_end(&mut rest).unwrap();
            if got == 0 { if !rest.is_empty() { send.send(rest).unwrap() } break }
            let Some(cut) = rest.windows(2).rposition(|w| w == b"\n>") else { continue };
            let next = rest.split_off(cut + 1);
            send.send(std::mem::replace(&mut rest, next)).unwrap();
        }
        drop(send);
    });
    let mut o = out.into_inner().unwrap();
    for f in [&mut o.meta, &mut o.same, &mut o.letters, &mut o.rows] { f.flush().unwrap() }
    let (c, n) = (start.cost(), sums.into_inner().unwrap());
    println!("records {}, unnamed and from {SHORTEST} letters {}, too simple {}, copies {}, rows {}", n[0], n[1], n[2], n[3], o.count);
    println!("gcyc {:.1}\tginstr {:.0}\tsecs {:.0}", c.cycles / 1e9, c.instructions / 1e9, c.secs);
}

/// join DIR THREADS BITS LEAST: rows alike from BITS, then edit similarity from LEAST, only between genera
fn join(dir: &str, threads: usize, bits: f64, least: f64) {
    let start = counters::mark();
    let (mut starts, mut kinds, mut number) = (Vec::new(), Vec::new(), HashMap::<String, u32>::new());
    // Number 0 is for organisms without a genus. They pair with every known genus but not among themselves.
    number.insert(String::new(), 0);
    for line in std::io::BufRead::lines(std::io::BufReader::with_capacity(1 << 20, File::open(format!("{dir}/meta.tsv")).unwrap())) {
        let line = line.unwrap();
        let v: Vec<&str> = line.split('\t').collect();
        starts.push((v[0].parse::<u64>().unwrap(), v[3].parse::<u32>().unwrap()));
        let next = number.len() as u32;
        kinds.push(*number.entry(genus(v[4])).or_insert(next));
    }
    let (mut met, mut pairs) = (0u64, Vec::<(u32, u32)>::new());
    let p = vast::Params { least: bits, recall: 0.98, threads, memory: 2 << 30 };
    let s = vast::vast_file(format!("{dir}/rows.fp").as_ref(), dir.as_ref(), &p, |i, j, _| {
        met += 1;
        let (i, j) = (i as usize, j as usize);
        let (a, b) = (starts[i].1 as f64, starts[j].1 as f64);
        if kinds[i] != kinds[j] && a.min(b) >= least * a.max(b) - 1e-9 { pairs.push((i as u32, j as u32)) }
    }).unwrap();
    let joined = start.cost();
    println!("{} rows, {} genera, key {}, tables {}, {:.0} GB written; {met} pairs alike, {} between genera", s.rows, number.len(), s.key, s.tables, s.written as f64 / 1e9, pairs.len());
    pairs.sort_unstable();
    let letters = File::open(format!("{dir}/letters")).unwrap();
    let read = |i: u32| { let (at, n) = starts[i as usize]; let mut v = vec![0; n as usize]; letters.read_exact_at(&mut v, at).unwrap(); v };
    let good = par::jobs(pairs.len().div_ceil(1024), threads, Vec::new, |state, job| {
        let (mut out, mut last) = (Vec::new(), None::<(u32, Vec<u8>, Pattern)>);
        for &(i, j) in &pairs[job * 1024..pairs.len().min((job + 1) * 1024)] {
            if last.as_ref().is_none_or(|l| l.0 != i) { let a = read(i); let p = Pattern::new(&a); last = Some((i, a, p)) }
            let (_, a, pattern) = last.as_ref().unwrap();
            let b = read(j);
            if let Some(d) = pattern.distance(&b, most(a.len(), b.len(), least), state) { out.push((i, j, 1.0 - d as f64 / a.len().max(b.len()) as f64)) }
        }
        out
    }).concat();
    let mut out = BufWriter::new(File::create(format!("{dir}/pairs-{least}.tsv")).unwrap());
    for (i, j, s) in &good { writeln!(out, "{i}\t{j}\t{s:.4}").unwrap() }
    let c = start.cost();
    println!("{} pairs from {least}\tgcyc {:.1} (join {:.1})\tginstr {:.0}\tsecs {:.0}", good.len(), c.cycles / 1e9, joined.cycles / 1e9, c.instructions / 1e9, c.secs);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        // extract DIR THREADS < TrEMBL.fasta
        "extract" => extract(&a[2], a[3].parse().unwrap()),
        "join" => join(&a[2], a[3].parse().unwrap(), a[4].parse().unwrap(), a[5].parse().unwrap()),
        _ => panic!("mode"),
    }
}
