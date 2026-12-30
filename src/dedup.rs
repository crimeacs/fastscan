//! Finds and removes near-duplicate records in JSON Lines and plain text files, within one file or
//! against another one, such as test questions that are also in the training data.

use crate::alike;
use crate::cli::{self, Args};
use crate::encode::{exact_shingle_jaccard, oph_bit_threshold, oph_bit_threshold_with, oph_estimated_jaccard, oph_text, text_shingles};
use crate::json::{self, Field};
use crate::par;
use crate::seeds::Counts;
use std::borrow::Cow;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::ops::Range;
use std::path::Path;
use std::time::Instant;

/// Standard deviations allowed in the search where results are checked on the texts.
const SEARCH_SIGMAS: f64 = 2.33;
/// How far below the threshold an estimated similarity may be, where results are not checked.
const ESTIMATE_SLACK: f64 = 0.015;
/// Pairs per job of the check.
const PAIRS: usize = 256;

#[derive(Clone, Debug)]
pub struct DedupConfig {
    pub input_path: String,
    /// Where the remaining records go, of which `-` is the standard output.
    pub output_path: Option<String>,
    /// Remove records that resemble one of this file, instead of those that resemble each other.
    pub against_path: Option<String>,
    /// Where to list the pairs, by record number from 0. Blank lines do not count as records.
    pub clusters_path: Option<String>,
    pub column: String,
    /// Column of `against_path`, if it has another name there.
    pub against_column: Option<String>,
    pub threshold: f64,
    pub ngram: usize,
    /// Compare the texts of each pair found, and not only their fingerprints.
    pub verify_exact: bool,
    /// 0 means all cores.
    pub threads: usize,
}

impl Default for DedupConfig {
    fn default() -> Self {
        Self {
            input_path: String::new(),
            output_path: None,
            against_path: None,
            clusters_path: None,
            column: "text".to_string(),
            against_column: None,
            threshold: 0.80,
            ngram: 3,
            verify_exact: true,
            threads: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct DedupSummary {
    pub total_docs: usize,
    pub kept_docs: usize,
    pub removed_docs: usize,
    pub duplicate_pairs: usize,
    /// All pairs that could have been compared.
    pub possible_pairs: u64,
    /// Comparisons of fingerprints. The texts of a pair are compared after that.
    pub counts: Counts,
    /// Records that were kept without a comparison, because they lack the column.
    pub missing_docs: usize,
    /// Records that were kept without a comparison, because they are not valid JSON.
    pub invalid_docs: usize,
    pub encode_ms: f64,
    pub search_ms: f64,
    pub total_ms: f64,
}

/// The value of `field` in a line of a JSON Lines file. `None` if the line lacks it or is not a JSON
/// object. Only keys of the outer object count.
pub fn extract_jsonl_field<'a>(line: &'a str, field: &str) -> Option<Cow<'a, str>> {
    match json::field(line, field) {
        Field::Text(text) => Some(text),
        Field::Missing | Field::Invalid => None,
    }
}

/// How to compare texts.
#[derive(Clone, Copy)]
struct Compare {
    threshold: f64,
    ngram: usize,
    verify: bool,
    threads: usize,
}

impl Compare {
    fn encode<'a>(&self, count: usize, text: impl Fn(usize) -> Cow<'a, str> + Sync) -> Vec<u8> {
        let mut rows = vec![0u8; count * 256];
        par::rows(&mut rows, 256, self.threads, |first, chunk| {
            for (k, row) in chunk.chunks_exact_mut(256).enumerate() {
                row.copy_from_slice(&oph_text(&text(first + k), self.ngram));
            }
        });
        rows
    }

    /// The similarity of fingerprints from which to look at a pair.
    fn least(&self) -> f64 {
        if self.verify { oph_bit_threshold_with(self.threshold, SEARCH_SIGMAS) } else { oph_bit_threshold(self.threshold) }
    }

    /// Replaces the similarity of the fingerprints by that of the texts, and leaves out pairs below the
    /// threshold.
    fn check<'a>(&self, mut found: Vec<(u32, u32, f32)>, a: impl Fn(usize) -> Cow<'a, str> + Sync, b: impl Fn(usize) -> Cow<'a, str> + Sync) -> Vec<(u32, u32, f32)> {
        found.sort_unstable_by_key(|pair| (pair.0, pair.1));
        if !self.verify {
            found.iter_mut().for_each(|pair| pair.2 = oph_estimated_jaccard(pair.2));
            found.retain(|pair| pair.2 as f64 >= self.threshold - ESTIMATE_SLACK);
            return found;
        }
        let parts = par::jobs(found.len().div_ceil(PAIRS), self.threads, || (), |_, part| {
            // Pairs of one record follow each other.
            let mut last = (u32::MAX, Vec::new());
            let pairs = &found[part * PAIRS..found.len().min((part + 1) * PAIRS)];
            let checked = pairs.iter().filter_map(|&(i, j, _)| {
                if last.0 != i {
                    last = (i, text_shingles(&a(i as usize), self.ngram));
                }
                let similarity = exact_shingle_jaccard(&last.1, &text_shingles(&b(j as usize), self.ngram));
                (similarity as f64 >= self.threshold - 1e-6).then_some((i, j, similarity))
            });
            checked.collect::<Vec<_>>()
        });
        parts.into_iter().flatten().collect()
    }
}

/// Marks all but the first record of each group. Records are in one group if a chain of pairs links them.
fn later_ones(count: usize, pairs: &[(u32, u32, f32)]) -> Vec<bool> {
    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            parent[x as usize] = parent[parent[x as usize] as usize];
            x = parent[x as usize];
        }
        x
    }
    let mut parent: Vec<u32> = (0..count as u32).collect();
    for &(a, b, _) in pairs {
        let (a, b) = (find(&mut parent, a), find(&mut parent, b));
        parent[a.max(b) as usize] = a.min(b);
    }
    (0..count as u32).map(|i| parent[i as usize] != i).collect()
}

/// Finds near-duplicate texts, and returns the numbers of the texts to keep, and all pairs with their
/// similarity. Of each group the first text is kept. With `verify_exact` the similarity is that of the
/// texts, and otherwise an estimate.
pub fn dedup_texts(texts: &[&str], threshold: f64, ngram: usize, verify_exact: bool, threads: usize) -> (Vec<usize>, Vec<(u32, u32, f32)>) {
    let compare = Compare { threshold, ngram, verify: verify_exact, threads: par::threads(threads) };
    let text = |i: usize| Cow::Borrowed(texts[i]);
    let rows = compare.encode(texts.len(), text);
    let pairs = compare.check(alike::alike(&rows, compare.least(), compare.threads), text, text);
    let drop = later_ones(texts.len(), &pairs);
    ((0..texts.len()).filter(|&i| !drop[i]).collect(), pairs)
}

/// Finds `queries` that resemble a text of `corpus`, and returns the numbers of the others, and all pairs
/// `(query, text, similarity)`.
pub fn cross_dedup_texts(queries: &[&str], corpus: &[&str], threshold: f64, ngram: usize, verify_exact: bool, threads: usize) -> (Vec<usize>, Vec<(u32, u32, f32)>) {
    let compare = Compare { threshold, ngram, verify: verify_exact, threads: par::threads(threads) };
    let (query, text) = (|i: usize| Cow::Borrowed(queries[i]), |i: usize| Cow::Borrowed(corpus[i]));
    let (own, others) = (compare.encode(queries.len(), query), compare.encode(corpus.len(), text));
    let pairs = compare.check(alike::cross(&own, &others, compare.least(), compare.threads), query, text);
    let mut drop = vec![false; queries.len()];
    pairs.iter().for_each(|pair| drop[pair.0 as usize] = true);
    ((0..queries.len()).filter(|&i| !drop[i]).collect(), pairs)
}

/// The records of a file. They keep their bytes, which need not be valid UTF-8.
struct Records {
    bytes: Vec<u8>,
    lines: Vec<Range<usize>>,
    /// The key of the text in each record, or `None` if each line is a text.
    column: Option<String>,
    missing: usize,
    invalid: usize,
}

impl Records {
    fn read(path: &str, column: &str, threads: usize) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|error| format!("cannot read {path}: {error}"))?;
        for (magic, kind) in [(&[0x1f, 0x8b][..], "gzip"), (&[0x28, 0xb5, 0x2f, 0xfd], "zstd"), (b"PAR1", "Parquet")] {
            if bytes.starts_with(magic) {
                return Err(format!("{path} is a {kind} file; convert it to plain JSON Lines first"));
            }
        }
        let mut lines = Vec::new();
        // Some programs start a file with a mark that is not part of the first record.
        let mut start = if bytes.starts_with(b"\xef\xbb\xbf") { 3 } else { 0 };
        for line in bytes[start..].split(|&byte| byte == b'\n') {
            let end = start + line.len();
            if !line.trim_ascii().is_empty() {
                lines.push(start..end);
            }
            start = end + 1;
        }
        if lines.len() >= u32::MAX as usize {
            return Err(format!("{path} has too many records"));
        }
        let mut own = Self { bytes, lines, column: None, missing: 0, invalid: 0 };
        let extension = Path::new(path).extension().and_then(|e| e.to_str()).unwrap_or_default().to_ascii_lowercase();
        let first = own.lines.first().map(|_| String::from_utf8_lossy(own.line(0)).into_owned()).unwrap_or_default();
        if own.lines.is_empty() || !(matches!(extension.as_str(), "jsonl" | "ndjson" | "json") || json::field(&first, column) != Field::Invalid) {
            return Ok(own);
        }
        own.column = Some(column.to_string());
        let counts = par::jobs(own.lines.len().div_ceil(4096), threads, || (), |_, part| {
            let mut counts = (0, 0);
            for i in part * 4096..own.lines.len().min((part + 1) * 4096) {
                match json::field(&String::from_utf8_lossy(own.line(i)), column) {
                    Field::Text(_) => {}
                    Field::Missing => counts.0 += 1,
                    Field::Invalid => counts.1 += 1,
                }
            }
            counts
        });
        (own.missing, own.invalid) = counts.iter().fold((0, 0), |sum, part| (sum.0 + part.0, sum.1 + part.1));
        if own.invalid == own.lines.len() {
            return Err(format!("{path} has no line with a JSON object; each record must be on its own line"));
        }
        if own.missing + own.invalid == own.lines.len() {
            return Err(format!("no record of {path} has a \"{column}\"; choose another with --column. The first record has: {}", json::keys(&first).join(", ")));
        }
        Ok(own)
    }

    fn line(&self, i: usize) -> &[u8] {
        &self.bytes[self.lines[i].clone()]
    }

    /// The text to compare. Empty if the record has none, and then it resembles no other.
    fn text(&self, i: usize) -> Cow<'_, str> {
        let line = String::from_utf8_lossy(self.line(i));
        let Some(column) = &self.column else { return line };
        match line {
            Cow::Borrowed(line) => extract_jsonl_field(line, column).unwrap_or_default(),
            Cow::Owned(line) => Cow::Owned(extract_jsonl_field(&line, column).unwrap_or_default().into_owned()),
        }
    }
}

/// Reads the input, writes what `cfg` asks for, and returns the counts. Fails with a message for the user.
pub fn run_dedup(cfg: &DedupConfig) -> Result<DedupSummary, String> {
    let start = Instant::now();
    let since = |start: Instant| start.elapsed().as_secs_f64() * 1e3;
    if !(cfg.threshold > 0.0 && cfg.threshold <= 1.0) {
        return Err(format!("the threshold must be above 0 and at most 1, not {}", cfg.threshold));
    }
    let compare = Compare { threshold: cfg.threshold, ngram: cfg.ngram, verify: cfg.verify_exact, threads: par::threads(cfg.threads) };
    let own = Records::read(&cfg.input_path, &cfg.column, compare.threads)?;
    let others = match &cfg.against_path {
        Some(path) => Some(Records::read(path, cfg.against_column.as_ref().unwrap_or(&cfg.column), compare.threads)?),
        None => None,
    };
    let count = own.lines.len();
    let rows = compare.encode(count, |i| own.text(i));
    let other_rows = others.as_ref().map(|others| compare.encode(others.lines.len(), |i| others.text(i)));
    let encode_ms = since(start);

    let searching = Instant::now();
    let counts;
    let (drop, pairs) = if let (Some(others), Some(other_rows)) = (&others, &other_rows) {
        let mut found = Vec::new();
        counts = alike::cross_into(&rows, other_rows, compare.least(), compare.threads, |i, j, similarity| found.push((i, j, similarity)));
        let pairs = compare.check(found, |i| own.text(i), |i| others.text(i));
        let mut drop = vec![false; count];
        pairs.iter().for_each(|pair| drop[pair.0 as usize] = true);
        (drop, pairs)
    } else {
        let mut found = Vec::new();
        counts = alike::alike_into(&rows, compare.least(), compare.threads, |i, j, similarity| found.push((i, j, similarity)));
        let pairs = compare.check(found, |i| own.text(i), |i| own.text(i));
        (later_ones(count, &pairs), pairs)
    };
    let search_ms = since(searching);

    if let Some(path) = &cfg.output_path {
        write_to(path, |out| {
            (0..count).filter(|&i| !drop[i]).try_for_each(|i| {
                out.write_all(own.line(i))?;
                out.write_all(b"\n")
            })
        })?;
    }
    if let Some(path) = &cfg.clusters_path {
        write_to(path, |out| {
            writeln!(out, "doc_a\tdoc_b\tsimilarity")?;
            pairs.iter().try_for_each(|(a, b, similarity)| writeln!(out, "{a}\t{b}\t{similarity:.4}"))
        })?;
    }
    let removed = drop.iter().filter(|&&drop| drop).count();
    Ok(DedupSummary {
        total_docs: count,
        kept_docs: count - removed,
        removed_docs: removed,
        duplicate_pairs: pairs.len(),
        possible_pairs: other_rows.as_ref().map_or(cli::all_pairs(count as u64, 1), |others| (count * (others.len() / 256)) as u64),
        counts,
        missing_docs: own.missing,
        invalid_docs: own.invalid,
        encode_ms,
        search_ms,
        total_ms: since(start),
    })
}

/// Writes a whole file, or the standard output for `-`. An existing file is replaced only once the new
/// one is complete, because it may be the input.
pub(crate) fn write_to(path: &str, fill: impl FnOnce(&mut dyn Write) -> std::io::Result<()>) -> Result<(), String> {
    let write = || -> std::io::Result<()> {
        if path == "-" {
            let mut out = BufWriter::with_capacity(1 << 20, std::io::stdout().lock());
            fill(&mut out)?;
            return out.flush();
        }
        // Follows a link, so that the file it leads to is replaced.
        let last = std::fs::canonicalize(path).unwrap_or_else(|_| path.into());
        let replaces = last.is_file();
        let mut temporary = last.clone().into_os_string();
        temporary.push(format!(".{}.tmp", std::process::id()));
        let target = if replaces { Path::new(&temporary) } else { &last };
        let result = (|| {
            let mut out = BufWriter::with_capacity(1 << 20, File::create(target)?);
            fill(&mut out)?;
            out.flush()?;
            if replaces {
                std::fs::set_permissions(target, std::fs::metadata(&last)?.permissions())?;
                std::fs::rename(target, &last)?;
            }
            Ok(())
        })();
        if replaces && result.is_err() {
            let _ = std::fs::remove_file(target);
        }
        result
    };
    write().map_err(|error| format!("cannot write {path}: {error}"))
}

const USAGE: &str = "\
usage: fastscan dedup IN.jsonl [OUT.jsonl] [options]

Removes records whose text resembles that of an earlier record. A file whose first line is not a JSON
object is read as one text per line.

  -c, --column NAME          key of the text in each record (text)
  -t, --threshold J          Jaccard similarity of word groups from which texts are duplicates (0.8)
      --ngram N              words per group (3)
      --against FILE         remove records that resemble one of FILE instead
      --against-column NAME  key of the text in FILE, if it differs
  -o, --output FILE          where to write the remaining records; - is the standard output
      --clusters FILE        where to list the pairs found
      --estimate             trust the fingerprints and do not compare texts; may remove a few others
  -j, --threads N            threads (all cores)";

/// Runs `fastscan dedup`. Also takes the flags of `text-dedup`, and `IN OUT THRESHOLD THREADS`.
pub fn run_cli(args: &[String]) {
    let mut cfg = DedupConfig::default();
    let mut rest = Vec::new();
    let mut args = Args::new(args);
    while let Some(arg) = args.take() {
        match arg {
            "--path" | "-i" | "--input" => cfg.input_path = args.value(arg).into(),
            "--output" | "-o" => cfg.output_path = Some(args.value(arg).into()),
            "--against" => cfg.against_path = Some(args.value(arg).into()),
            "--against-column" => cfg.against_column = Some(args.value(arg).into()),
            "--clusters" | "--pairs-out" => cfg.clusters_path = Some(args.value(arg).into()),
            "--column" | "--text_column" | "-c" => cfg.column = args.value(arg).into(),
            "--threshold" | "-t" => cfg.threshold = args.number(arg),
            "--ngram" => cfg.ngram = args.number(arg),
            // The default, and once an option.
            "--verify" | "--verify-exact" => cfg.verify_exact = true,
            "--estimate" => cfg.verify_exact = false,
            "--threads" | "-j" => cfg.threads = args.number(arg),
            "--help" | "-h" => return println!("{USAGE}"),
            flag if flag.starts_with('-') && flag != "-" => cli::fail(format_args!("unknown option {flag}\n\n{USAGE}")),
            value => rest.push(value),
        }
    }
    let mut rest = rest.into_iter();
    if cfg.input_path.is_empty() {
        cfg.input_path = rest.next().unwrap_or_else(|| cli::fail(format_args!("no input file\n\n{USAGE}"))).into();
    }
    if cfg.output_path.is_none() {
        cfg.output_path = rest.next().filter(|&path| path != "-").map(String::from);
    }
    if let Some(value) = rest.next() {
        cfg.threshold = cli::number(value, "the threshold");
    }
    if let Some(value) = rest.next() {
        cfg.threads = cli::number(value, "the number of threads");
    }
    if let Some(value) = rest.next() {
        cli::fail(format_args!("unexpected argument '{value}'\n\n{USAGE}"));
    }
    if !(1..=16).contains(&cfg.ngram) {
        cli::fail("--ngram must be from 1 to 16");
    }

    let sum = run_dedup(&cfg).unwrap_or_else(|message| cli::fail(message));
    for (count, what) in [(sum.missing_docs, format!("without a \"{}\"", cfg.column)), (sum.invalid_docs, "that are not valid JSON".into())] {
        if count > 0 {
            eprintln!("fastscan: kept {count} records {what}, which were not compared");
        }
    }
    let line = format!(
        "docs={} kept={} removed={} ({:.2}%) pairs={} possible={} compared={} checked={} encode_ms={:.1} search_ms={:.1} total_ms={:.1}",
        sum.total_docs,
        sum.kept_docs,
        sum.removed_docs,
        100.0 * sum.removed_docs as f64 / sum.total_docs.max(1) as f64,
        sum.duplicate_pairs,
        sum.possible_pairs,
        sum.counts.compared,
        sum.counts.checked,
        sum.encode_ms,
        sum.search_ms,
        sum.total_ms
    );
    if cfg.output_path.as_deref() == Some("-") { eprintln!("{line}") } else { println!("{line}") }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deduplicates_jsonl_and_detects_eval_leakage() {
        let tmp = std::env::temp_dir().join(format!("fastscan_dedup_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let train_p = tmp.join("train.jsonl");
        let out_p = tmp.join("clean.jsonl");
        let eval_p = tmp.join("eval.jsonl");
        let eval_out = tmp.join("eval_clean.jsonl");

        let train_data = concat!(
            "{\"id\":1,\"text\":\"Rust provides memory safety without garbage collection through compile-time ownership and borrowing rules, enabling fearless concurrency and predictable low-latency performance across modern systems programming workloads.\"}\n",
            "{\"id\":2,\"text\":\"Rust provides memory safety without garbage collection through compile-time ownership and borrowing rules, enabling fearless concurrency and predictable low-latency performance across demanding systems programming workloads!\"}\n",
            "{\"id\":3,\"text\":\"Photosynthesis converts light energy into chemical energy inside plant chloroplasts using specialized chlorophyll pigments and carbon dioxide fixation.\"}\n"
        );
        std::fs::write(&train_p, train_data).unwrap();

        let sum = run_dedup(&DedupConfig {
            input_path: train_p.to_string_lossy().into_owned(),
            output_path: Some(out_p.to_string_lossy().into_owned()),
            threshold: 0.75,
            ngram: 3,
            verify_exact: true,
            threads: 2,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(sum.total_docs, 3);
        assert_eq!(sum.kept_docs, 2);
        assert_eq!(sum.removed_docs, 1);

        // Cross-dataset contamination test (`eval` against `train`)
        let eval_data = concat!(
            "{\"id\":101,\"text\":\"Rust provides memory safety without garbage collection through compile-time ownership and borrowing rules, enabling fearless concurrency and predictable low-latency performance across modern systems programming workloads.\"}\n",
            "{\"id\":102,\"text\":\"General relativity models gravity as the geometric curvature of four-dimensional spacetime caused by the presence of mass and energy.\"}\n"
        );
        std::fs::write(&eval_p, eval_data).unwrap();
        let leak_sum = run_dedup(&DedupConfig {
            input_path: eval_p.to_string_lossy().into_owned(),
            output_path: Some(eval_out.to_string_lossy().into_owned()),
            against_path: Some(out_p.to_string_lossy().into_owned()),
            threshold: 0.72,
            ngram: 3,
            verify_exact: true,
            threads: 2,
            ..Default::default()
        })
        .unwrap();
        let _ = std::fs::remove_dir_all(&tmp);
        assert_eq!(leak_sum.total_docs, 2);
        assert_eq!(leak_sum.removed_docs, 1);
        assert_eq!(leak_sum.kept_docs, 1);
    }

    /// Runs on a file with these bytes, and returns the counts and the bytes that remain.
    fn run(name: &str, input: &[u8], cfg: DedupConfig) -> Result<(DedupSummary, Vec<u8>), String> {
        let folder = std::env::temp_dir().join(format!("fastscan_dedup_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join(name).to_string_lossy().into_owned();
        std::fs::write(&path, input).unwrap();
        // In place, which must not lose the input.
        let sum = run_dedup(&DedupConfig { input_path: path.clone(), output_path: Some(path.clone()), threads: 2, ..cfg });
        let left = std::fs::read(&path).unwrap();
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 1, "temporary file left");
        std::fs::remove_dir_all(&folder).unwrap();
        sum.map(|sum| (sum, left))
    }

    #[test]
    fn keeps_every_byte_of_other_records() {
        // A record that is not UTF-8 once ended the file, and a broken one was compared as text.
        let input = b"{\"text\":\"one two three four five\"}\n\n{\"text\":\"caf\xe9 latin one bytes here\"}\r\n{\"text\":\"broken\n{\"id\":7}\n{\"id\":8}\n{\"text\":\"One two, three four five!\"}\n{\"text\":\"six seven eight nine\"}";
        let (sum, left) = run("bytes.jsonl", input, DedupConfig::default()).unwrap();
        assert_eq!((sum.total_docs, sum.removed_docs, sum.missing_docs, sum.invalid_docs), (7, 1, 2, 1));
        assert_eq!(left, b"{\"text\":\"one two three four five\"}\n{\"text\":\"caf\xe9 latin one bytes here\"}\r\n{\"text\":\"broken\n{\"id\":7}\n{\"id\":8}\n{\"text\":\"six seven eight nine\"}\n");
    }

    #[test]
    fn compares_only_the_column() {
        let input = br#"{"meta":{"text":"same words in every one"},"text":"alpha beta gamma delta"}
{"meta":{"text":"same words in every one"},"text":"one two three four"}
"#;
        let (sum, left) = run("nested.jsonl", input, DedupConfig::default()).unwrap();
        assert_eq!((sum.removed_docs, left.as_slice()), (0, &input[..]));
        let error = run("column.jsonl", input, DedupConfig { column: "body".into(), ..Default::default() }).unwrap_err();
        assert!(error.contains("body") && error.contains("meta, text"), "{error}");
        assert!(run("list.json", b"[\n1\n]\n", DedupConfig::default()).unwrap_err().contains("own line"));
        assert!(run("packed.jsonl", &[0x1f, 0x8b, 8, 0], DedupConfig::default()).unwrap_err().contains("gzip"));
        assert_eq!(run("empty.jsonl", b"", DedupConfig::default()).unwrap().0.total_docs, 0);
    }

    #[test]
    fn plain_text_lines() {
        let (sum, left) = run("lines.txt", b"one two three four\n{ not json\nOne two three four\n", DedupConfig::default()).unwrap();
        assert_eq!((sum.removed_docs, sum.invalid_docs), (1, 0));
        assert_eq!(left, b"one two three four\n{ not json\n");
    }

    /// Changes words of texts to get pairs on both sides of the threshold, and compares with all pairs.
    #[test]
    fn finds_nearly_all_pairs_and_no_others() {
        let mut state = 5u64;
        let mut random = |below: usize| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize % below
        };
        let mut texts: Vec<Vec<usize>> = Vec::new();
        for i in 0..6000 {
            let mut text: Vec<usize> = if i % 2 == 1 { texts[i - 1].clone() } else { (0..60 + random(200)).map(|_| random(20_000)).collect() };
            for _ in 0..if i % 2 == 1 { random(8) } else { 0 } {
                let at = random(text.len());
                text[at] = random(20_000);
            }
            texts.push(text);
        }
        let texts: Vec<String> = texts.iter().map(|text| text.iter().map(|word| format!("w{word}")).collect::<Vec<_>>().join(" ")).collect();
        let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
        let shingles: Vec<_> = texts.iter().map(|text| text_shingles(text, 3)).collect();
        let want: Vec<_> = (0..3000).map(|k| (2 * k, 2 * k + 1)).filter(|&(i, j)| exact_shingle_jaccard(&shingles[i], &shingles[j]) >= 0.8).collect();
        assert!(want.len() > 1000 && want.len() < 2900);
        let (kept, pairs) = dedup_texts(&texts, 0.8, 3, true, 4);
        assert!(pairs.iter().all(|&(i, j, _)| want.contains(&(i as usize, j as usize))), "wrong pair");
        assert!(pairs.len() as f64 >= 0.98 * want.len() as f64, "{} of {}", pairs.len(), want.len());
        assert_eq!(kept.len(), texts.len() - pairs.len());
        let (clean, across) = cross_dedup_texts(&texts[..10], &texts[10..], 0.8, 3, true, 4);
        assert!(across.is_empty() && clean.len() == 10);
        assert!(cross_dedup_texts(&texts[..10], &texts, 0.8, 3, true, 4).0.is_empty());
    }
}
