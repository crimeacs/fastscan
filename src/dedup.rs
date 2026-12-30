//! Finds and removes near-duplicate records in JSON Lines and plain text files, within one file or
//! against another one, such as test questions that are also in the training data.

use crate::alike;
use crate::cli::{self, Args};
use crate::encode::{exact_shingle_jaccard, oph_bit_threshold, oph_bit_threshold_with, oph_estimated_jaccard, oph_shingles, text_shingles_with};
use crate::json::{self, Field};
use crate::par;
use crate::vast;
use std::sync::Mutex;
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
/// Pairs in doubt whose texts are compared before the groups are looked at again.
const ROUND: usize = 1 << 17;
/// A file from this size is not read into memory, but mapped.
const MAPPED: u64 = 1 << 30;

#[derive(Clone, Debug)]
pub struct DedupConfig {
    pub input_path: String,
    /// Where the remaining records go, of which `-` is the standard output.
    pub output_path: Option<String>,
    /// Remove records that resemble one of this file, instead of those that resemble each other.
    pub against_path: Option<String>,
    /// Where to list the pairs, by record number from 0. Blank lines do not count as records.
    pub clusters_path: Option<String>,
    /// Where to list each removed record with the first record of its group.
    pub groups_path: Option<String>,
    /// From this many records, groups are searched instead of all pairs, unless `clusters_path` asks for
    /// the pairs: a group of thousands of near copies has millions of pairs.
    pub groups_from: usize,
    pub column: String,
    /// Column of `against_path`, if it has another name there.
    pub against_column: Option<String>,
    pub threshold: f64,
    pub ngram: usize,
    /// Count every number as the same word, so that texts that differ only in numbers are equal.
    pub numbers_alike: bool,
    /// Compare the texts of each pair found, and not only their fingerprints.
    pub verify_exact: bool,
    /// Remove every record that a chain of similar pairs links to an earlier one, as up to 0.6.0. Otherwise
    /// a record is removed only if it resembles a record that stays.
    pub chain: bool,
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
            groups_path: None,
            groups_from: 1_000_000,
            column: "text".to_string(),
            against_column: None,
            threshold: 0.80,
            ngram: 3,
            numbers_alike: false,
            verify_exact: true,
            chain: false,
            threads: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct DedupSummary {
    pub total_docs: usize,
    pub kept_docs: usize,
    pub removed_docs: usize,
    /// Similar pairs found. Where groups were searched, the number of records removed.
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
    numbers_alike: bool,
    verify: bool,
    threads: usize,
}

impl Compare {
    fn shingles(&self, text: &str) -> Vec<u64> {
        text_shingles_with(text, self.ngram, self.numbers_alike)
    }

    fn encode<'a>(&self, count: usize, text: impl Fn(usize) -> Cow<'a, str> + Sync) -> Vec<u8> {
        let mut rows = vec![0u8; count * 256];
        par::rows(&mut rows, 256, self.threads, |first, chunk| {
            for (k, row) in chunk.chunks_exact_mut(256).enumerate() {
                row.copy_from_slice(&oph_shingles(&self.shingles(&text(first + k))));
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
                    last = (i, self.shingles(&a(i as usize)));
                }
                let similarity = exact_shingle_jaccard(&last.1, &self.shingles(&b(j as usize)));
                (similarity as f64 >= self.threshold - 1e-6).then_some((i, j, similarity))
            });
            checked.collect::<Vec<_>>()
        });
        parts.into_iter().flatten().collect()
    }

    /// The first record of the group of each record, for rows of [`Compare::encode`]. Searches for groups
    /// and not for pairs: two records that are in one group already are not compared again, so that
    /// thousands of near copies do not cost millions of comparisons. With `verify`, no two records are
    /// linked before their texts are compared. `scratch` is a directory for temporary files.
    fn groups<'a>(&self, rows: &[u8], scratch: &Path, text: impl Fn(usize) -> Cow<'a, str> + Sync) -> std::io::Result<(Vec<u32>, Counts)> {
        let count = rows.len() / 256;
        let p = vast::Params { least: self.least(), recall: 0.98, threads: self.threads, memory: 4 << 30 };
        // An estimate comes from 128 places that agree with a chance of (1 + 15 J) / 16. From `sure` on,
        // a pair is nearly always similar, so its texts are compared at once and the rows linked.
        let chance = (1.0 + 15.0 * self.threshold) / 16.0;
        let sure = self.threshold + SEARCH_SIGMAS * (128.0 * chance * (1.0 - chance)).sqrt() / 120.0;
        let least = self.threshold - 1e-6;
        let links = vast::Links::new(count);
        let doubt = Mutex::new(Vec::new());
        let stats = vast::vast_groups(rows, Some(scratch), &p, &links, |i, j, bits| {
            let estimate = oph_estimated_jaccard(bits) as f64;
            if !self.verify {
                return estimate >= self.threshold - ESTIMATE_SLACK;
            }
            if estimate >= sure {
                let (a, b) = (self.shingles(&text(i as usize)), self.shingles(&text(j as usize)));
                return exact_shingle_jaccard(&a, &b) as f64 >= least;
            }
            doubt.lock().unwrap().push((i as u32, j as u32));
            false
        })?;
        // The other pairs are many and mostly not similar. A pair can come from several tables.
        let mut doubt = doubt.into_inner().unwrap();
        doubt.sort_unstable();
        doubt.dedup();
        while !doubt.is_empty() {
            doubt.retain(|&(i, j)| links.find(i) != links.find(j));
            let now = doubt.split_off(doubt.len().saturating_sub(ROUND));
            // Each text is read once in a round, however many pairs it is in.
            let mut records: Vec<u32> = now.iter().flat_map(|&(i, j)| [i, j]).collect();
            records.sort_unstable();
            records.dedup();
            let sets = par::jobs(records.len(), self.threads, || (), |_, k| self.shingles(&text(records[k] as usize)));
            let set = |record: u32| &sets[records.binary_search(&record).unwrap()];
            let similar = par::jobs(now.len().div_ceil(PAIRS), self.threads, || (), |_, part| {
                let pairs = &now[part * PAIRS..now.len().min((part + 1) * PAIRS)];
                pairs.iter().copied().filter(|&(i, j)| exact_shingle_jaccard(set(i), set(j)) as f64 >= least).collect::<Vec<_>>()
            });
            similar.into_iter().flatten().for_each(|(i, j)| links.link(i, j));
        }
        Ok(((0..count as u32).map(|record| links.find(record)).collect(), Counts { compared: stats.met, checked: stats.checked }))
    }

    /// Of each group of `first`, which chains of similar pairs made, keeps a record unless it resembles an
    /// earlier record that stays, and returns that record for each record, or the record itself. A chain
    /// can link records that are far apart: of A, B and C, where only A and B, and B and C are similar,
    /// C stays. Only records of one group are compared, since no others can be similar.
    fn fit<'a>(&self, rows: &[u8], first: &[u32], text: impl Fn(usize) -> Cow<'a, str> + Sync) -> Vec<u32> {
        let rows = rows.as_chunks::<256>().0;
        let mut order: Vec<u32> = (0..first.len() as u32).collect();
        order.sort_unstable_by_key(|&record| (first[record as usize], record));
        // Groups of three or more: in a group of two, the pair was compared.
        let groups: Vec<&[u32]> = order.chunk_by(|&a, &b| first[a as usize] == first[b as usize]).filter(|group| group.len() > 2).collect();
        let (least, slack) = (self.least() as f32, self.threshold - ESTIMATE_SLACK);
        let fitted = par::jobs(groups.len(), self.threads, || (), |_, g| {
            let group = groups[g];
            // The records that stay, with their words once these were needed.
            let mut stay: Vec<(u32, Option<Vec<u64>>)> = vec![(group[0], None)];
            let mut moved = Vec::new();
            for &record in &group[1..] {
                let mut own = None;
                let like = stay.iter_mut().position(|(other, words)| {
                    let bits = bit_jaccard(&rows[record as usize], &rows[*other as usize]);
                    if !self.verify {
                        return oph_estimated_jaccard(bits) as f64 >= slack;
                    }
                    // The search does not look at pairs below this either.
                    if bits < least {
                        return false;
                    }
                    let a = own.get_or_insert_with(|| self.shingles(&text(record as usize)));
                    let b = words.get_or_insert_with(|| self.shingles(&text(*other as usize)));
                    exact_shingle_jaccard(a, b) as f64 >= self.threshold - 1e-6
                });
                match like {
                    Some(at) => moved.push((record, stay[at].0)),
                    None => {
                        moved.push((record, record));
                        stay.push((record, own));
                    }
                }
            }
            moved
        });
        let mut first = first.to_vec();
        fitted.into_iter().flatten().for_each(|(record, like)| first[record as usize] = like);
        first
    }
}

/// The share of set bits that two rows have in common.
fn bit_jaccard(a: &[u8; 256], b: &[u8; 256]) -> f32 {
    let (mut both, mut any) = (0, 0);
    for (a, b) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        let (a, b) = (u64::from_le_bytes(*a), u64::from_le_bytes(*b));
        both += (a & b).count_ones();
        any += (a | b).count_ones();
    }
    both as f32 / any.max(1) as f32
}

/// The bytes of a file, in memory or mapped.
enum Bytes {
    Read(Vec<u8>),
    Mapped(alike::tile_view::TileView),
}

impl std::ops::Deref for Bytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Bytes::Read(bytes) => bytes,
            Bytes::Mapped(view) => view.as_slice(),
        }
    }
}

/// The first record of the group of each record. Records are in one group if a chain of pairs links them.
fn firsts(count: usize, pairs: &[(u32, u32, f32)]) -> Vec<u32> {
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
    (0..count as u32).map(|i| find(&mut parent, i)).collect()
}

/// For each record the first earlier record that stays and is in a pair with it, or the record itself, which
/// then stays. The same rule as [`Compare::fit`], for when all similar pairs are known.
fn fitted(count: usize, pairs: &[(u32, u32, f32)]) -> Vec<u32> {
    let mut pairs: Vec<(u32, u32)> = pairs.iter().map(|&(a, b, _)| (a.max(b), a.min(b))).filter(|(later, earlier)| later != earlier).collect();
    pairs.sort_unstable();
    let mut first: Vec<u32> = (0..count as u32).collect();
    for of_one in pairs.chunk_by(|a, b| a.0 == b.0) {
        // Earlier records are decided already.
        if let Some(&(later, earlier)) = of_one.iter().find(|pair| first[pair.1 as usize] == pair.1) {
            first[later as usize] = earlier;
        }
    }
    first
}

/// Finds near-duplicate texts, and returns the numbers of the texts to keep, and all pairs with their
/// similarity. A text is kept unless it resembles an earlier text that is kept. With `verify_exact` the similarity is that of the
/// texts, and otherwise an estimate.
pub fn dedup_texts(texts: &[&str], threshold: f64, ngram: usize, verify_exact: bool, threads: usize) -> (Vec<usize>, Vec<(u32, u32, f32)>) {
    let compare = Compare { threshold, ngram, numbers_alike: false, verify: verify_exact, threads: par::threads(threads) };
    let text = |i: usize| Cow::Borrowed(texts[i]);
    let rows = compare.encode(texts.len(), text);
    let pairs = compare.check(alike::alike(&rows, compare.least(), compare.threads), text, text);
    let first = fitted(texts.len(), &pairs);
    ((0..texts.len()).filter(|&i| first[i] == i as u32).collect(), pairs)
}

/// Finds `queries` that resemble a text of `corpus`, and returns the numbers of the others, and all pairs
/// `(query, text, similarity)`.
pub fn cross_dedup_texts(queries: &[&str], corpus: &[&str], threshold: f64, ngram: usize, verify_exact: bool, threads: usize) -> (Vec<usize>, Vec<(u32, u32, f32)>) {
    let compare = Compare { threshold, ngram, numbers_alike: false, verify: verify_exact, threads: par::threads(threads) };
    let (query, text) = (|i: usize| Cow::Borrowed(queries[i]), |i: usize| Cow::Borrowed(corpus[i]));
    let (own, others) = (compare.encode(queries.len(), query), compare.encode(corpus.len(), text));
    let pairs = compare.check(alike::cross(&own, &others, compare.least(), compare.threads), query, text);
    let mut drop = vec![false; queries.len()];
    pairs.iter().for_each(|pair| drop[pair.0 as usize] = true);
    ((0..queries.len()).filter(|&i| !drop[i]).collect(), pairs)
}

/// The records of a file. They keep their bytes, which need not be valid UTF-8.
struct Records {
    bytes: Bytes,
    lines: Vec<Range<usize>>,
    /// The key of the text in each record, or `None` if each line is a text.
    column: Option<String>,
    missing: usize,
    invalid: usize,
}

impl Records {
    fn read(path: &str, column: &str, threads: usize) -> Result<Self, String> {
        let cannot = |error| format!("cannot read {path}: {error}");
        // A large file would not fit in memory, and is read where it is needed.
        let bytes = match File::open(path).and_then(|file| Ok((file.metadata()?.len(), file))) {
            Ok((size, file)) if size >= MAPPED => Bytes::Mapped(alike::tile_view::TileView::whole(&file, size as usize).map_err(cannot)?),
            _ => Bytes::Read(std::fs::read(path).map_err(cannot)?),
        };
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
    let compare = Compare { threshold: cfg.threshold, ngram: cfg.ngram, numbers_alike: cfg.numbers_alike, verify: cfg.verify_exact, threads: par::threads(cfg.threads) };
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
    if cfg.groups_path.is_some() && others.is_some() {
        return Err("--groups lists groups within one file, and cannot be used with --against".into());
    }
    let mut first = Vec::new();
    let counts;
    let (drop, pairs) = if let (Some(others), Some(other_rows)) = (&others, &other_rows) {
        let mut found = Vec::new();
        counts = alike::cross_into(&rows, other_rows, compare.least(), compare.threads, |i, j, similarity| found.push((i, j, similarity)));
        let pairs = compare.check(found, |i| own.text(i), |i| others.text(i));
        let mut drop = vec![false; count];
        pairs.iter().for_each(|pair| drop[pair.0 as usize] = true);
        (drop, pairs)
    } else if count >= cfg.groups_from && cfg.clusters_path.is_none() {
        // Temporary files go next to the result, because the directory for them may be small.
        let beside = cfg.output_path.as_deref().filter(|&path| path != "-").and_then(|path| Path::new(path).parent()).filter(|path| !path.as_os_str().is_empty());
        let scratch = beside.map_or_else(std::env::temp_dir, Path::to_path_buf);
        (first, counts) = compare.groups(&rows, &scratch, |i| own.text(i)).map_err(|error| format!("cannot search with temporary files in {}: {error}", scratch.display()))?;
        if !cfg.chain {
            first = compare.fit(&rows, &first, |i| own.text(i));
        }
        (first.iter().enumerate().map(|(i, &first)| first != i as u32).collect(), Vec::new())
    } else {
        let mut found = Vec::new();
        counts = alike::alike_into(&rows, compare.least(), compare.threads, |i, j, similarity| found.push((i, j, similarity)));
        let pairs = compare.check(found, |i| own.text(i), |i| own.text(i));
        first = if cfg.chain { firsts(count, &pairs) } else { fitted(count, &pairs) };
        (first.iter().enumerate().map(|(i, &first)| first != i as u32).collect(), pairs)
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
    if let Some(path) = &cfg.groups_path {
        write_to(path, |out| {
            writeln!(out, "doc\tfirst_of_group")?;
            first.iter().enumerate().filter(|&(i, &first)| first != i as u32).try_for_each(|(i, first)| writeln!(out, "{i}\t{first}"))
        })?;
    }
    let removed = drop.iter().filter(|&&drop| drop).count();
    Ok(DedupSummary {
        total_docs: count,
        kept_docs: count - removed,
        removed_docs: removed,
        duplicate_pairs: if pairs.is_empty() { removed } else { pairs.len() },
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

Removes records whose text resembles that of an earlier record that stays. A file whose first line is not a JSON
object is read as one text per line.

  -c, --column NAME          key of the text in each record (text)
  -t, --threshold J          Jaccard similarity of word groups from which texts are duplicates (0.8)
      --ngram N              words per group (3)
      --numbers-alike        count every number as the same word, as FineWeb does
      --against FILE         remove records that resemble one of FILE instead
      --against-column NAME  key of the text in FILE, if it differs
  -o, --output FILE          where to write the remaining records; - is the standard output
      --clusters FILE        where to list the pairs found; a large file can have very many
      --groups FILE          where to list each removed record with the first record of its group
      --estimate             trust the fingerprints and do not compare texts; may remove a few others
      --chain                also remove records that only a chain of similar pairs links to one that stays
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
            "--groups" => cfg.groups_path = Some(args.value(arg).into()),
            "--column" | "--text_column" | "-c" => cfg.column = args.value(arg).into(),
            "--threshold" | "-t" => cfg.threshold = args.number(arg),
            "--ngram" => cfg.ngram = args.number(arg),
            "--numbers-alike" => cfg.numbers_alike = true,
            // The default, and once an option.
            "--verify" | "--verify-exact" => cfg.verify_exact = true,
            "--estimate" => cfg.verify_exact = false,
            "--chain" => cfg.chain = true,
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
    use crate::encode::text_shingles;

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
            numbers_alike: false,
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
            numbers_alike: false,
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

    #[test]
    fn numbers_alike() {
        let input = b"{\"text\":\"Order 4411 of 12 March 2024 costs 3.50 and ships in 7 days to you\"}\n{\"text\":\"Order 90 of 3 March 2021 costs 1,200.75 and ships in 14 days to you\"}\n{\"text\":\"Order one of March costs much and ships in some days to you\"}\n";
        let (sum, _) = run("numbers.jsonl", input, DedupConfig::default()).unwrap();
        assert_eq!(sum.removed_docs, 0);
        let (sum, left) = run("alike.jsonl", input, DedupConfig { numbers_alike: true, ..Default::default() }).unwrap();
        assert_eq!(sum.removed_docs, 1);
        assert!(left.starts_with(b"{\"text\":\"Order 4411") && left.ends_with(b"some days to you\"}\n"));
    }

    /// The search for groups, which large files get: with thousands of copies of one text, on both sides
    /// of the threshold, checked and by estimate.
    #[test]
    fn groups_as_all_pairs_would() {
        let mut state = 9u64;
        let mut random = |below: usize| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize % below
        };
        let mut texts: Vec<Vec<usize>> = Vec::new();
        for i in 0..4000 {
            // Every second text is a changed copy of the one before, and the last 1000 of the first.
            let from = if i >= 3000 { Some(0) } else if i % 2 == 1 { Some(i - 1) } else { None };
            let mut text: Vec<usize> = from.map_or_else(|| (0..60 + random(200)).map(|_| random(20_000)).collect(), |from| texts[from].clone());
            for _ in 0..if from.is_some() { random(8) } else { 0 } {
                let at = random(text.len());
                text[at] = random(20_000);
            }
            texts.push(text);
        }
        let lines: Vec<String> = texts.iter().map(|text| format!("{{\"text\":\"{}\"}}", text.iter().map(|word| format!("w{word}")).collect::<Vec<_>>().join(" "))).collect();
        let folder = std::env::temp_dir().join(format!("fastscan_dedup_groups_{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = |name: &str| folder.join(name).to_string_lossy().into_owned();
        std::fs::write(path("in.jsonl"), lines.join("\n")).unwrap();
        let run = |groups_from: usize, verify_exact: bool| {
            let cfg = DedupConfig { input_path: path("in.jsonl"), output_path: Some(path("out.jsonl")), groups_path: Some(path("groups.tsv")), groups_from, verify_exact, chain: true, threads: 3, ..Default::default() };
            let sum = run_dedup(&cfg).unwrap();
            let groups = std::fs::read_to_string(path("groups.tsv")).unwrap();
            let groups: Vec<(usize, usize)> = groups.lines().skip(1).map(|line| line.split_once('\t').unwrap()).map(|(doc, first)| (doc.parse().unwrap(), first.parse().unwrap())).collect();
            assert_eq!(sum.removed_docs, groups.len());
            assert_eq!(std::fs::read_to_string(path("out.jsonl")).unwrap().lines().count(), sum.kept_docs);
            groups
        };
        let (by_pairs, by_groups) = (run(usize::MAX, true), run(0, true));
        // Each misses a few pairs of its own, and neither links texts that are not similar.
        let shingles: Vec<_> = lines.iter().map(|line| text_shingles(&extract_jsonl_field(line, "text").unwrap(), 3)).collect();
        for groups in [&by_pairs, &by_groups] {
            assert!(groups.iter().all(|&(doc, first)| first < doc && (first == 0 || first == doc - 1)), "wrong group");
            let direct = groups.iter().filter(|&&(doc, first)| exact_shingle_jaccard(&shingles[doc], &shingles[first]) >= 0.8).count();
            assert!(direct as f64 >= 0.9 * groups.len() as f64, "{direct} of {}", groups.len());
        }
        let common = by_groups.iter().filter(|pair| by_pairs.contains(pair)).count();
        assert!(by_pairs.len() > 1500 && common as f64 >= 0.98 * by_pairs.len().max(by_groups.len()) as f64, "{common} of {} and {}", by_pairs.len(), by_groups.len());
        let estimated = run(0, false);
        let common = estimated.iter().filter(|pair| by_groups.contains(pair)).count();
        assert!(common as f64 >= 0.9 * by_groups.len() as f64 && estimated.len() as f64 <= 1.15 * by_groups.len() as f64, "{} and {}", estimated.len(), by_groups.len());
        let against = DedupConfig { input_path: path("in.jsonl"), against_path: Some(path("in.jsonl")), groups_path: Some(path("groups.tsv")), ..Default::default() };
        assert!(run_dedup(&against).unwrap_err().contains("--against"));
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// A, B and C, of which only A and B, and B and C are similar: a chain removes B and C, and by default
    /// C stays, since no text like it is left. Both ways of searching.
    #[test]
    fn keeps_what_only_a_chain_links() {
        let words = |from: usize, to: usize| (from..to).map(|word| format!("w{word}")).collect::<Vec<_>>().join(" ");
        let mut lines = Vec::new();
        for k in 0..50 {
            let at = k * 1000;
            // 100 words each, moved by 9: neighbours share 89 of 107 groups of three words, the ends 80 of 116.
            lines.extend([0, 9, 18].map(|shift| format!("{{\"text\":\"{}\"}}", words(at + shift, at + shift + 100))));
        }
        let folder = std::env::temp_dir().join(format!("fastscan_dedup_fit_{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = |name: &str| folder.join(name).to_string_lossy().into_owned();
        std::fs::write(path("in.jsonl"), lines.join("\n")).unwrap();
        for groups_from in [usize::MAX, 0] {
            for (chain, removed) in [(true, 100), (false, 50)] {
                let cfg = DedupConfig { input_path: path("in.jsonl"), output_path: Some(path("out.jsonl")), groups_path: Some(path("groups.tsv")), groups_from, chain, threads: 2, ..Default::default() };
                // The search for groups may miss a pair in a hundred.
                let found = run_dedup(&cfg).unwrap().removed_docs;
                assert!(found <= removed && found + if groups_from == 0 { 3 } else { 0 } >= removed, "chain {chain}, groups from {groups_from}: {found}");
                let groups = std::fs::read_to_string(path("groups.tsv")).unwrap();
                assert!(groups.lines().skip(1).all(|line| line.split_once('\t').is_some_and(|(doc, first)| chain || doc.parse::<usize>().unwrap() == first.parse::<usize>().unwrap() + 1)));
            }
        }
        let texts: Vec<String> = [0, 9, 18].iter().map(|shift| words(*shift, shift + 100)).collect();
        assert_eq!(dedup_texts(&texts.iter().map(String::as_str).collect::<Vec<_>>(), 0.8, 3, true, 1).0, [0, 2]);
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
