//! fastscan fingerprint IN.sac OUT.fp RATE MINF MAXF WINDOW LAG LENGTH STEP KEEP ROWS THREADS
//! fastscan search IN.fp OUT_PREFIX BITS TABLES HASHES VOTES NEAR SEED THREADS

use fastscan::fingerprint;
use fastscan::search;

use std::io::Write;
use std::time::Instant;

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
        (Some("search"), 11 | 12) => {
            let data = std::fs::read(&args[2]).expect("input");
            let p = search::Params {
                bits: whole(4), tables: whole(5), hashes: whole(6), votes: whole(7) as u8,
                near: whole(8) as u32, seed: whole(9) as u32, threads: whole(10),
            };
            assert!(p.bits % 8 == 0 && data.len() % (p.bits / 8) == 0, "size is not a whole number of fingerprints");
            let count = data.len() / (p.bits / 8);
            let read = start.elapsed().as_secs_f64();
            let keys = search::keys(&data, &p);
            let hashed = start.elapsed().as_secs_f64();
            let found = if args.len() == 12 { search::search_exact(&data, &keys, whole(11) as u32, &p) } else { search::search(&keys, &p) };
            let searched = start.elapsed().as_secs_f64();
            let mut file = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(format!("{}(0,{})", args[3], count)).expect("output"));
            let mut buffer = Vec::new();
            for record in &found.records {
                buffer.clear();
                buffer.extend(record.iter().flat_map(|v| v.to_le_bytes()));
                file.write_all(&buffer).expect("write");
            }
            file.flush().expect("write");
            println!("n={count} pairs={} collisions={} hash={:.3} search={:.3} total={:.3}", found.pairs, found.collisions, hashed - read, searched - hashed, start.elapsed().as_secs_f64());
        }
        _ => {
            eprintln!("usage: fastscan fingerprint IN.sac OUT.fp RATE MINF MAXF WINDOW LAG LENGTH STEP KEEP ROWS THREADS\n       fastscan search IN.fp OUT_PREFIX BITS TABLES HASHES VOTES NEAR SEED THREADS [LEAST]");
            std::process::exit(2);
        }
    }
}
