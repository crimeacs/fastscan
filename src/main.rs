//! Command line of fastscan. `USAGE` lists the commands.

#[cfg(feature = "music")]
mod music;

use fastscan::alike;
use fastscan::cli::{self, OrFail, fail};
use fastscan::clones;
use fastscan::dedup;
use fastscan::discover;
use fastscan::fingerprint;
use fastscan::join;
use fastscan::mars;
use fastscan::par;
use fastscan::pmdm;
use fastscan::proteins;
use fastscan::quant;
use fastscan::search;
use fastscan::starts::Starts;
use fastscan::studio;
use fastscan::vast;

use std::io::Write;
use std::time::Instant;

const USAGE: &str = "\
fastscan finds similar pairs across a collection. Candidate selection can miss matches.

  fastscan clones [PATH...]              repeated code, also with other names and changed lines
  fastscan jscpd [PATH...]               the same with the options of jscpd
  fastscan dedup IN.jsonl [OUT.jsonl]    near-duplicate records in a dataset, or shared with another
  fastscan proteins IN.fasta OUT.tsv     clusters of proteins that are at least 90% identical
  fastscan pmdm-lint IN.xml...           pre-deposit PubMed / JATS XML carried-over abstract linter
  fastscan hook                          for coding agents: checks each edit for repeated code

The first five explain their options with --help. On recordings and other signals:

  fastscan music --help                  identify a clip in your music folder (music feature)
  fastscan discover IN.sac|IN.wav [OUT_DIR] [SIMILARITY] [THREADS]
                                         repeating moments in one recording, and their stacks
  fastscan studio IN.sac|IN.wav [PORT] [THREADS] [ATLAS_DIR]
                                         the same, to look through in a browser
  fastscan mars [CACHE_DIR] [VIZ_DIR] [THREADS]
                                         the whole NASA InSight mission on Mars, 2019-2022
  fastscan mars-density [CACHE_DIR] [TSV] [OUT.json]
                                         how closely those families repeat, for the paper
  fastscan quant [CACHE_DIR] [VIZ_DIR] [THREADS] [--serve PORT]
                                         repeating moments in market prices
  fastscan quant-live [--capital N] [--mode maker|taker] [--neutral]
                                         the same on prices as they arrive, without trading
  fastscan coinbase-paper [--capital N] [--daemon --interval 300] [--status]
                                         the same against Coinbase prices, on paper only

For fingerprints in files:

  fastscan exact IN.fps OUT.tsv [--threads N]  all 2048-bit pairs at Jaccard >= 0.8
  fastscan alike IN.fps OUT.tsv SIMILARITY [THREADS] [--early-stop]
                                         --early-stop: faster, may miss about 0.1% more of the pairs
  fastscan vast IN.fp OUT.tsv SIMILARITY [THREADS] [SCRATCH_DIR]
                                         like alike, for billions of rows of 256 bytes in a file
  fastscan pairs IN.fp OUT_PREFIX LEAST NEAR [THREADS]
  fastscan fingerprint IN.sac OUT.fp RATE MINF MAXF WINDOW LAG LENGTH STEP KEEP ROWS THREADS [--even]
                                         starts are at uneven gaps of STEP frames on average, so that
                                         copies line up; OUT.fp.starts lists them in seconds.
                                         --even: exactly every STEP frames, without that list
  fastscan search IN.fp OUT_PREFIX BITS TABLES HASHES VOTES NEAR SEED THREADS [LEAST]";

/// Where the InSight recordings are kept between runs.
fn mars_cache() -> String {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    format!("{home}/.cache/fastscan/mars_insight")
}

/// Names, fingerprints and bytes per fingerprint of a chemfp FPS file, whose lines have a hexadecimal
/// number, a tab and a name.
fn read_fps(path: &str, strict_ids: bool) -> (Vec<String>, Vec<u8>, usize) {
    let text = cli::read(path);
    if text.starts_with(&[0x1f, 0x8b]) {
        fail(format_args!("{path} is packed; unpack it first, for example with gunzip"));
    }
    let (mut names, mut rows, mut width) = (Vec::new(), Vec::new(), 0);
    for (number, line) in text.split(|&byte| byte == b'\n').enumerate() {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if line.is_empty() || line[0] == b'#' {
            continue;
        }
        let bad = |what: &str| -> ! { fail(format_args!("{path}, line {}: {what}", number + 1)) };
        let mut fields = line.split(|&byte| byte == b'\t');
        let hex = fields.next().unwrap_or_default();
        if width == 0 {
            width = hex.len() / 2;
        }
        if hex.len() < 16 || hex.len() % 2 != 0 {
            bad("a fingerprint needs at least 16 hexadecimal digits, and two for each byte");
        }
        if hex.len() != 2 * width {
            bad("this fingerprint has another length than the first one");
        }
        let digit = |byte: u8| (byte as char).to_digit(16).unwrap_or_else(|| bad("not a hexadecimal number")) as u8;
        rows.extend(hex.as_chunks::<2>().0.iter().map(|&[high, low]| digit(high) << 4 | digit(low)));
        let id = fields.next().unwrap_or_default();
        if strict_ids && (id.is_empty() || std::str::from_utf8(id).is_err() || id.contains(&b'\r')) {
            bad("exact requires a nonempty UTF-8 identifier after the tab");
        }
        names.push(String::from_utf8_lossy(id).into_owned());
    }
    (names, rows, width.max(1))
}

/// Writes records of FAST's pair format to the file name that its scripts expect.
fn write(prefix: &str, count: usize, records: &[Vec<u32>]) {
    let mut file = std::io::BufWriter::with_capacity(
        1 << 20,
        std::fs::File::create(format!("{prefix}(0,{count})")).or_fail(format_args!("cannot write {prefix}(0,{count})")),
    );
    let mut buffer = Vec::new();
    for record in records {
        buffer.clear();
        buffer.extend(record.iter().flat_map(|v| v.to_le_bytes()));
        file.write_all(&buffer).or_fail("cannot write the result");
    }
    file.flush().or_fail("cannot write the result");
}

/// Ends quietly when a reader such as `head` closes the pipe, like other command-line programs.
#[cfg(unix)]
fn stop_on_closed_pipe() {
    unsafe extern "C" {
        fn signal(number: i32, action: usize) -> usize;
    }
    const SIGPIPE: i32 = 13;
    const DEFAULT: usize = 0;
    // SAFETY: this only restores the default action, before any other thread starts.
    unsafe { signal(SIGPIPE, DEFAULT) };
}

#[cfg(not(unix))]
fn stop_on_closed_pipe() {}

fn run_exact(args: &[String]) {
    const HELP: &str = "usage: fastscan exact IN.fps OUT.tsv [--threads N] [--threshold 0.8]
All nonempty 2048-bit fingerprint pairs at Jaccard >= 0.8. The output must be a new file.
Columns without a header: zero-based row i, row j, FPS ID i, FPS ID j. Threads default to available cores.";
    let mut args = cli::Args::new(args);
    let mut files = Vec::new();
    let mut threads = 0;
    while let Some(arg) = args.take() {
        match arg {
            "-h" | "--help" => return println!("{HELP}"),
            "--threads" | "-j" => threads = args.number(arg),
            "--threshold" => {
                if args.number::<f64>(arg) != 0.8 {
                    fail("exact supports only inclusive Jaccard 0.8");
                }
            }
            flag if flag.starts_with('-') => fail(format_args!("unknown option {flag}\n{HELP}")),
            path => files.push(path),
        }
    }
    let &[input, output] = files.as_slice() else { fail(HELP) };
    let (ids, data, width) = read_fps(input, true);
    if !ids.is_empty() && width != 256 {
        fail("exact requires 2048-bit fingerprints (512 hex digits)");
    }
    let pairs = fastscan::exact::pairs(&data, threads).or_fail("exact search");
    let file = std::fs::File::create_new(output).or_fail(format_args!("cannot create {output}"));
    let mut writer = std::io::BufWriter::new(file);
    for &(i, j) in &pairs {
        writeln!(writer, "{i}\t{j}\t{}\t{}", ids[i as usize], ids[j as usize]).or_fail("writing pairs");
    }
    writer.flush().or_fail("writing pairs");
    eprintln!("rows={} pairs={}", ids.len(), pairs.len());
}

fn main() {
    stop_on_closed_pipe();
    let mut args: Vec<String> = std::env::args_os().map(|arg| arg.to_string_lossy().into_owned()).collect();
    let before = args.len();
    if args.get(1).is_some_and(|command| command == "alike") {
        args.retain(|arg| arg != "--early-stop");
    }
    let early = args.len() < before;
    let before = args.len();
    if args.get(1).is_some_and(|command| command == "fingerprint") {
        args.retain(|arg| arg != "--even");
    }
    let even = args.len() < before;
    let real = |i: usize| cli::number::<f64>(&args[i], &format!("argument {}", i - 1));
    let whole = |i: usize| cli::number::<usize>(&args[i], &format!("argument {}", i - 1));
    // The number of threads, which may be left out.
    let threads = |i: usize| par::threads(if i < args.len() { whole(i) } else { 0 });
    let start = Instant::now();
    match (args.get(1).map(String::as_str), args.len()) {
        (Some("--help" | "-h" | "help"), _) => {
            println!("{USAGE}");
        }
        (Some("--version" | "-V" | "version"), _) => {
            println!("fastscan {}", env!("CARGO_PKG_VERSION"));
        }
        (Some("fingerprint"), 14) => {
            let bytes = cli::read(&args[2]);
            // SAC: a 632-byte header whose word 79 is the sample count.
            let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
            if bytes.len() < 632 || word(304) != 6 || bytes.len() != 632 + 4 * word(316) as usize {
                fail(format_args!("{} is not a little-endian SAC file", args[2]));
            }
            let count = word(316) as usize;
            let x: Vec<f32> = (0..count).map(|i| f32::from_bits(word(632 + 4 * i))).collect();
            let p = fingerprint::Params {
                rate: real(4),
                min_freq: real(5),
                max_freq: real(6),
                window: real(7),
                lag: real(8),
                length: whole(9),
                starts: if even { Starts::even(whole(10)) } else { Starts::uneven(whole(10)) },
                keep: whole(11),
                rows: whole(12),
                threads: whole(13),
            };
            let out = fingerprint::fingerprints(&x, &p);
            std::fs::write(&args[3], &out).or_fail(format_args!("cannot write {}", args[3]));
            let pieces = out.len() * 4 / (p.rows * p.length);
            let list = format!("{}.starts", args[3]);
            if even {
                // One from an earlier run would not belong to these fingerprints.
                let _ = std::fs::remove_file(&list);
            } else {
                // The spectrogram moves by a whole number of samples.
                let hop = ((p.rate * p.window) as usize - (p.rate * (p.window - p.lag)) as usize) as f64 / p.rate;
                let lines: String = (0..pieces).map(|piece| format!("{:.3}\n", p.starts.at(piece) as f64 * hop)).collect();
                std::fs::write(&list, lines).or_fail(format_args!("cannot write {list}"));
            }
            println!("fingerprints={pieces} secs={:.3}", start.elapsed().as_secs_f64());
        }
        (Some("pairs"), 6 | 7) => {
            let data = cli::read(&args[2]);
            if !data.len().is_multiple_of(256) {
                fail(format_args!("the size of {} is not a whole number of 2,048-bit fingerprints", args[2]));
            }
            let count = data.len() / 256;
            let read = start.elapsed().as_secs_f64();
            let (mut found, counts) = join::join_counted(&data, whole(4) as u32, whole(5) as u32, threads(6));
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
                "n={count} pairs={} possible={} compared={} checked={} search={:.3} total={:.3}",
                found.len(),
                cli::all_pairs(count as u64, whole(5) as u64),
                counts.compared,
                counts.checked,
                searched - read,
                start.elapsed().as_secs_f64()
            );
        }
        (Some("exact"), _) => run_exact(&args[2..]),
        (Some("alike"), 5 | 6) => {
            let least = real(4);
            cli::check_part(least, "the similarity");
            let (names, rows, width) = read_fps(&args[2], false);
            let read = start.elapsed().as_secs_f64();
            let (mut found, counts) = alike::wide(&rows, width, least, early, threads(5));
            let searched = start.elapsed().as_secs_f64();
            found.sort_unstable_by_key(|pair| (pair.0, pair.1));
            let mut file = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&args[3]).or_fail(format_args!("cannot write {}", args[3])));
            for (i, j, similarity) in &found {
                writeln!(file, "{}\t{}\t{similarity:.4}", names[*i as usize], names[*j as usize]).or_fail("cannot write the result");
            }
            file.flush().or_fail("cannot write the result");
            println!(
                "n={} pairs={} possible={} compared={} checked={} search={:.3} total={:.3}",
                names.len(),
                found.len(),
                cli::all_pairs(names.len() as u64, 1),
                counts.compared,
                counts.checked,
                searched - read,
                start.elapsed().as_secs_f64()
            );
        }
        (Some("vast"), 5..=7) => {
            let least = real(4);
            cli::check_part(least, "the similarity");
            let size = std::fs::metadata(&args[2]).or_fail(format_args!("cannot read {}", args[2])).len();
            if !size.is_multiple_of(256) {
                fail(format_args!("{}: the size is not a whole number of rows of 256 bytes", args[2]));
            }
            // Next to the result by default, because the directory for temporary files may be small.
            let beside = std::path::Path::new(&args[3]).parent().filter(|path| !path.as_os_str().is_empty()).unwrap_or(".".as_ref());
            let scratch = args.get(6).map_or(beside, |path| path.as_ref());
            let p = vast::Params { least, recall: 0.98, threads: threads(5), memory: 4 << 30 };
            let mut file = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&args[3]).or_fail(format_args!("cannot write {}", args[3])));
            let stats = vast::vast_file(args[2].as_ref(), scratch, &p, |i, j, similarity| {
                writeln!(file, "{i}\t{j}\t{similarity:.4}").or_fail("cannot write the result");
            })
            .or_fail("cannot search");
            file.flush().or_fail("cannot write the result");
            println!(
                "n={} pairs={} possible={} compared={} checked={} written={} total={:.3}",
                stats.rows,
                stats.pairs,
                cli::all_pairs(stats.rows, 1),
                stats.met,
                stats.checked,
                stats.written,
                start.elapsed().as_secs_f64()
            );
        }
        (Some("search"), 11 | 12) => {
            let data = cli::read(&args[2]);
            let p = search::Params {
                bits: whole(4),
                tables: whole(5),
                hashes: whole(6),
                votes: whole(7) as u8,
                near: whole(8) as u32,
                seed: whole(9) as u32,
                threads: whole(10),
            };
            if p.bits == 0 || !p.bits.is_multiple_of(8) || !data.len().is_multiple_of(p.bits / 8) {
                fail(format_args!("the size of {} is not a whole number of fingerprints", args[2]));
            }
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
        (Some("music"), _) => {
            #[cfg(feature = "music")]
            music::run(&args[2..]).or_fail("music");
            #[cfg(not(feature = "music"))]
            fail("music support is disabled. Build with cargo build --release --features music");
        }
        (Some("proteins"), _) => {
            proteins::run_cli(&args[2..]);
        }
        (Some("dedup"), _) => {
            dedup::run_cli(&args[2..]);
        }
        (Some("pmdm-lint"), _) => {
            pmdm::run_cli(&args[2..]);
        }
        (Some("discover"), 3..=6) => {
            let out_dir = args.get(3).filter(|path| *path != "-").map(String::as_str);
            let similarity = if args.len() >= 5 { real(4) } else { 0.42 };
            discover::run_cli(&args[2], out_dir, similarity, if args.len() >= 6 { whole(5) } else { 0 });
        }
        (Some("studio"), 3..=6) => {
            let port = if args.len() >= 4 { whole(3) as u16 } else { 7878 };
            let threads = if args.len() >= 5 { whole(4) } else { 0 };
            studio::serve(&args[2], port, threads, args.get(5).map(String::as_str));
        }
        (Some("mars"), 2..=5) => {
            let cache = mars_cache();
            let cache_dir = args.get(2).map(String::as_str).unwrap_or(&cache);
            let viz_dir = args.get(3).map(String::as_str).unwrap_or("viz");
            mars::run_mars_census_cli(cache_dir, viz_dir, if args.len() >= 5 { whole(4) } else { 0 });
        }
        (Some("mars-density"), 2..=5) => {
            let cache = mars_cache();
            let cache_dir = args.get(2).map(String::as_str).unwrap_or(&cache);
            let tsv = args.get(3).map(String::as_str).unwrap_or("paper/family_requests.tsv");
            let out = args.get(4).map(String::as_str).unwrap_or("paper/paper_density_data.json");
            mars::run_mars_paper_density_cli(cache_dir, tsv, out);
        }
        (Some("quant"), _) => {
            quant::run_quant_cli(&args[2..]);
        }
        (Some("quant-live"), _) => {
            quant::live::run_quant_live_cli(&args[2..]);
        }
        (Some("coinbase-paper" | "coinbase-live"), _) => {
            quant::coinbase::run_coinbase_paper_cli(&args[2..]);
        }
        (Some("hook"), 2) => {
            clones::run_hook();
        }
        (Some(command @ ("fingerprint" | "pairs" | "alike" | "vast" | "search" | "discover" | "studio" | "mars" | "mars-density")), _) => {
            fail(format_args!("wrong number of arguments for {command}\n\n{USAGE}"));
        }
        (Some(command), _) => {
            fail(format_args!("unknown command '{command}'\n\n{USAGE}"));
        }
        _ => {
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    }
}
