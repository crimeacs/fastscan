//! fastscan clones [DIR...] [--min-lines 8] [--min-tokens 50] [--similarity 0.7] [--reporters console,json,sarif,ai]
//! fastscan jscpd [DIR...] [--min-lines 5] [--min-tokens 50] [--threshold MAX_PCT] [--reporters console,json,sarif,ai]
//! fastscan dedup <IN.jsonl|IN.txt> [OUT.jsonl] [--column text] [--threshold 0.8] [--against REF.jsonl] [--verify]
//! fastscan fingerprint IN.sac OUT.fp RATE MINF MAXF WINDOW LAG LENGTH STEP KEEP ROWS THREADS
//! fastscan pairs IN.fp OUT_PREFIX LEAST NEAR THREADS
//! fastscan alike IN.fps OUT.tsv SIMILARITY THREADS
//! fastscan search IN.fp OUT_PREFIX BITS TABLES HASHES VOTES NEAR SEED THREADS [LEAST]

use fastscan::alike;
use fastscan::clones;
use fastscan::dedup;
use fastscan::encode;
use fastscan::fingerprint;
use fastscan::join;
use fastscan::search;

use std::io::Write;
use std::time::Instant;

const USAGE: &str = "\
fastscan — sub-second near-duplicate code clone detector, JSONL deduplicator & binary similarity engine

usage:
  fastscan clones [DIR...] [--min-lines 8] [--min-tokens 50] [--similarity 0.7] [--ignore DIR] [--reporters console,json,sarif,ai]
  fastscan jscpd [DIR...] [--min-lines 5] [--min-tokens 50] [--threshold MAX_PCT] [--ignore DIR] [--reporters console,json,sarif,ai]
  fastscan dedup <IN.jsonl|IN.txt> [OUT.jsonl] [--column text] [--threshold 0.8] [--against REF.jsonl] [--verify]
  fastscan alike IN.fps OUT.tsv SIMILARITY THREADS
  fastscan pairs IN.fp OUT_PREFIX LEAST NEAR THREADS
  fastscan fingerprint IN.sac OUT.fp RATE MINF MAXF WINDOW LAG LENGTH STEP KEEP ROWS THREADS
  fastscan search IN.fp OUT_PREFIX BITS TABLES HASHES VOTES NEAR SEED THREADS [LEAST]";

/// Names and fingerprints of a chemfp FPS file: lines with a hexadecimal number, a tab and a name.
/// Native 2,048-bit (512 hex chars) rows are zero-copy decoded; 512/1024/4096-bit rows are adapted via `adapt_sparse_bytes`.
fn read_fps(path: &str) -> (Vec<String>, Vec<u8>) {
    let text = std::fs::read(path).expect("input");
    assert!(!text.starts_with(&[0x1f, 0x8b]), "unpack the file first, for example with gunzip");
    let (mut names, mut rows) = (Vec::new(), Vec::new());
    for (number, line) in text.split(|&byte| byte == b'\n').enumerate() {
        if line.is_empty() || line[0] == b'#' {
            continue;
        }
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        let mut fields = line.split(|&byte| byte == b'\t');
        let hex = fields.next().unwrap();
        let digit = |byte: u8| {
            (byte as char)
                .to_digit(16)
                .unwrap_or_else(|| panic!("line {}: not a hexadecimal number", number + 1)) as u8
        };
        assert!(
            hex.len() >= 16 && hex.len().is_multiple_of(2),
            "line {}: invalid hexadecimal fingerprint",
            number + 1
        );
        if hex.len() == 512 {
            rows.extend(hex.as_chunks::<2>().0.iter().map(|&[high, low]| digit(high) << 4 | digit(low)));
        } else {
            let raw: Vec<u8> = hex.as_chunks::<2>().0.iter().map(|&[high, low]| digit(high) << 4 | digit(low)).collect();
            rows.extend_from_slice(&encode::adapt_sparse_bytes(&raw));
        }
        names.push(String::from_utf8_lossy(fields.next().unwrap_or_default()).into_owned());
    }
    (names, rows)
}

/// Writes records of FAST's pair format to the file name that its scripts expect.
fn write(prefix: &str, count: usize, records: &[Vec<u32>]) {
    let mut file = std::io::BufWriter::with_capacity(
        1 << 20,
        std::fs::File::create(format!("{prefix}(0,{count})")).expect("output"),
    );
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
        (Some("--help" | "-h" | "help"), _) => {
            println!("{USAGE}");
        }
        (Some("--version" | "-V" | "version"), _) => {
            println!("fastscan {}", env!("CARGO_PKG_VERSION"));
        }
        (Some("fingerprint"), 14) => {
            let bytes = std::fs::read(&args[2]).expect("input");
            // SAC: a 632-byte header whose word 79 is the sample count.
            let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
            let count = word(316) as usize;
            assert!(word(304) == 6 && bytes.len() == 632 + 4 * count, "not a little-endian SAC file");
            let x: Vec<f32> = (0..count).map(|i| f32::from_bits(word(632 + 4 * i))).collect();
            let p = fingerprint::Params {
                rate: real(4),
                min_freq: real(5),
                max_freq: real(6),
                window: real(7),
                lag: real(8),
                length: whole(9),
                step: whole(10),
                keep: whole(11),
                rows: whole(12),
                threads: whole(13),
            };
            let out = fingerprint::fingerprints(&x, &p);
            std::fs::write(&args[3], &out).expect("output");
            println!(
                "fingerprints={} secs={:.3}",
                out.len() * 4 / (p.rows * p.length),
                start.elapsed().as_secs_f64()
            );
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
            let records: Vec<Vec<u32>> = found
                .chunk_by(|a, b| a.0 == b.0)
                .map(|own| {
                    [own[0].0, 2 * own.len() as u32]
                        .into_iter()
                        .chain(own.iter().flat_map(|pair| [pair.1, pair.2]))
                        .collect()
                })
                .collect();
            write(&args[3], count, &records);
            println!(
                "n={count} pairs={} search={:.3} total={:.3}",
                found.len(),
                searched - read,
                start.elapsed().as_secs_f64()
            );
        }
        (Some("alike"), 6) => {
            let (names, rows) = read_fps(&args[2]);
            let read = start.elapsed().as_secs_f64();
            let mut found = alike::alike(&rows, real(4), whole(5));
            let searched = start.elapsed().as_secs_f64();
            found.sort_unstable_by_key(|pair| (pair.0, pair.1));
            let mut file = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&args[3]).expect("output"));
            for (i, j, similarity) in &found {
                writeln!(file, "{}\t{}\t{similarity:.4}", names[*i as usize], names[*j as usize]).expect("write");
            }
            file.flush().expect("write");
            println!(
                "n={} pairs={} search={:.3} total={:.3}",
                names.len(),
                found.len(),
                searched - read,
                start.elapsed().as_secs_f64()
            );
        }
        (Some("search"), 11 | 12) => {
            let data = std::fs::read(&args[2]).expect("input");
            let p = search::Params {
                bits: whole(4),
                tables: whole(5),
                hashes: whole(6),
                votes: whole(7) as u8,
                near: whole(8) as u32,
                seed: whole(9) as u32,
                threads: whole(10),
            };
            assert!(
                p.bits.is_multiple_of(8) && data.len().is_multiple_of(p.bits / 8),
                "size is not a whole number of fingerprints"
            );
            let count = data.len() / (p.bits / 8);
            let read = start.elapsed().as_secs_f64();
            let keys = search::keys(&data, &p);
            let hashed = start.elapsed().as_secs_f64();
            let found = if args.len() == 12 {
                search::search_exact(&data, &keys, whole(11) as u32, &p)
            } else {
                search::search(&keys, &p)
            };
            let searched = start.elapsed().as_secs_f64();
            write(&args[3], count, &found.records);
            println!(
                "n={count} pairs={} collisions={} hash={:.3} search={:.3} total={:.3}",
                found.pairs,
                found.collisions,
                hashed - read,
                searched - hashed,
                start.elapsed().as_secs_f64()
            );
        }
        (Some("clones"), _) => {
            clones::run_cli(&args[2..], false);
        }
        (Some("jscpd"), _) => {
            clones::run_cli(&args[2..], true);
        }
        (Some("dedup"), _) => {
            dedup::run_cli(&args[2..]);
        }
        _ => {
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    }
}
