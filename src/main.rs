//! fastscan fingerprint IN.sac OUT.fp RATE MINF MAXF WINDOW LAG LENGTH STEP KEEP ROWS THREADS
//! fastscan pairs IN.fp OUT_PREFIX LEAST NEAR THREADS
//! fastscan search IN.fp OUT_PREFIX BITS TABLES HASHES VOTES NEAR SEED THREADS [LEAST]

use fastscan::fingerprint;
use fastscan::join;
use fastscan::search;

use std::io::Write;
use std::time::Instant;

/// Writes records of FAST's pair format to the file name that its scripts expect.
fn write(prefix: &str, count: usize, records: &[Vec<u32>]) {
    let mut file = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(format!("{prefix}(0,{count})")).expect("output"));
    let mut buffer = Vec::new();
    for record in records {
        buffer.clear();
        buffer.extend(record.iter().flat_map(|v| v.to_le_bytes()));
        file.write_all(&buffer).expect("write");
    }
    file.flush().expect("write");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let real = |i: usize| args[i].parse::<f64>().expect("a number");
    let whole = |i: usize| args[i].parse::<usize>().expect("a whole number");
    let start = Instant::now();
    match (args.get(1).map(String::as_str), args.len()) {
        (Some("fingerprint"), 14) => {
            let bytes = std::fs::read(&args[2]).expect("input");
            // SAC: a 632-byte header whose word 79 is the sample count.
            let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
            let count = word(316) as usize;
            assert!(word(304) == 6 && bytes.len() == 632 + 4 * count, "not a little-endian SAC file");
            let x: Vec<f32> = (0..count).map(|i| f32::from_bits(word(632 + 4 * i))).collect();
            let p = fingerprint::Params {
                rate: real(4), min_freq: real(5), max_freq: real(6), window: real(7), lag: real(8),
                length: whole(9), step: whole(10), keep: whole(11), rows: whole(12), threads: whole(13),
            };
            let out = fingerprint::fingerprints(&x, &p);
            std::fs::write(&args[3], &out).expect("output");
            println!("fingerprints={} secs={:.3}", out.len() * 4 / (p.rows * p.length), start.elapsed().as_secs_f64());
        }
        (Some("pairs"), 7) => {
            let data = std::fs::read(&args[2]).expect("input");
            assert!(data.len().is_multiple_of(256), "size is not a whole number of 2,048-bit fingerprints");
            let count = data.len() / 256;
            let read = start.elapsed().as_secs_f64();
            let mut found = join::join(&data, whole(4) as u32, whole(5) as u32, whole(6));
            let searched = start.elapsed().as_secs_f64();
            // A record is a fingerprint, twice the number of its partners, and for each partner its
            // number and the shared bits.
            found.sort_unstable();
            let records: Vec<Vec<u32>> = found.chunk_by(|a, b| a.0 == b.0).map(|own| {
                [own[0].0, 2 * own.len() as u32].into_iter().chain(own.iter().flat_map(|pair| [pair.1, pair.2])).collect()
            }).collect();
            write(&args[3], count, &records);
            println!("n={count} pairs={} search={:.3} total={:.3}", found.len(), searched - read, start.elapsed().as_secs_f64());
        }
        (Some("search"), 11 | 12) => {
            let data = std::fs::read(&args[2]).expect("input");
            let p = search::Params {
                bits: whole(4), tables: whole(5), hashes: whole(6), votes: whole(7) as u8,
                near: whole(8) as u32, seed: whole(9) as u32, threads: whole(10),
            };
            assert!(p.bits.is_multiple_of(8) && data.len().is_multiple_of(p.bits / 8), "size is not a whole number of fingerprints");
            let count = data.len() / (p.bits / 8);
            let read = start.elapsed().as_secs_f64();
            let keys = search::keys(&data, &p);
            let hashed = start.elapsed().as_secs_f64();
            let found = if args.len() == 12 { search::search_exact(&data, &keys, whole(11) as u32, &p) } else { search::search(&keys, &p) };
            let searched = start.elapsed().as_secs_f64();
            write(&args[3], count, &found.records);
            println!("n={count} pairs={} collisions={} hash={:.3} search={:.3} total={:.3}", found.pairs, found.collisions, hashed - read, searched - hashed, start.elapsed().as_secs_f64());
        }
        _ => {
            eprintln!("usage: fastscan fingerprint IN.sac OUT.fp RATE MINF MAXF WINDOW LAG LENGTH STEP KEEP ROWS THREADS\n       fastscan pairs IN.fp OUT_PREFIX LEAST NEAR THREADS\n       fastscan search IN.fp OUT_PREFIX BITS TABLES HASHES VOTES NEAR SEED THREADS [LEAST]");
            std::process::exit(2);
        }
    }
}
