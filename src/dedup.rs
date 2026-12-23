//! Million-document-per-second streaming JSONL & plain-text fuzzy deduplicator
//! and train-vs-eval benchmark contamination auditor (`text-dedup` CLI drop-in).

use crate::alike;
use crate::encode::{exact_shingle_jaccard, oph_bit_threshold, oph_estimated_jaccard, oph_text, text_shingles};
use crate::par;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct DedupConfig {
    pub input_path: String,
    pub output_path: Option<String>,
    pub against_path: Option<String>,
    pub clusters_path: Option<String>,
    pub column: String,
    pub threshold: f64,
    pub ngram: usize,
    pub verify_exact: bool,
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
            threshold: 0.80,
            ngram: 3,
            verify_exact: false,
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
    pub encode_ms: f64,
    pub search_ms: f64,
    pub total_ms: f64,
}

/// Fast zero-dependency JSON string field extractor for single-line JSONL records.
/// Falls back to the raw line when the line does not start with `{`.
pub fn extract_jsonl_field(line: &str, field: &str) -> String {
    let trimmed = line.trim();
    if !trimmed.starts_with('{') {
        return trimmed.to_string();
    }
    let bytes = trimmed.as_bytes();
    let needle = format!("\"{field}\"");
    let nb = needle.as_bytes();
    let mut pos = 0usize;
    while pos + nb.len() < bytes.len() {
        let Some(rel) = trimmed[pos..].find(&needle) else { break };
        let at = pos + rel + nb.len();
        let mut p = at;
        while p < bytes.len() && bytes[p].is_ascii_whitespace() {
            p += 1;
        }
        if p < bytes.len() && bytes[p] == b':' {
            p += 1;
            while p < bytes.len() && bytes[p].is_ascii_whitespace() {
                p += 1;
            }
            if p < bytes.len() && bytes[p] == b'"' {
                return unescape_json_string(&bytes[p + 1..]);
            }
        }
        pos = at;
    }
    trimmed.to_string()
}

fn unescape_json_string(bytes: &[u8]) -> String {
    let mut out = Vec::with_capacity(bytes.len().min(256));
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => break,
            b'\\' if i + 1 < bytes.len() => {
                match bytes[i + 1] {
                    b'"' => out.push(b'"'),
                    b'\\' => out.push(b'\\'),
                    b'/' => out.push(b'/'),
                    b'n' => out.push(b'\n'),
                    b'r' => out.push(b'\r'),
                    b't' => out.push(b'\t'),
                    b'u' if i + 5 < bytes.len() => {
                        if let Ok(hex) = std::str::from_utf8(&bytes[i + 2..i + 6]) {
                            if let Ok(code) = u32::from_str_radix(hex, 16) {
                                if let Some(ch) = char::from_u32(code) {
                                    let mut buf = [0u8; 4];
                                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                                }
                            }
                        }
                        i += 6;
                        continue;
                    }
                    other => out.push(other),
                }
                i += 2;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// In-memory batch fuzzy deduplication of string slices (`N x N` self-dedup), returning
/// `(kept_indices, matching_pairs_with_estimated_jaccard)`.
pub fn dedup_texts(texts: &[&str], threshold: f64, ngram: usize, verify_exact: bool, threads: usize) -> (Vec<usize>, Vec<(u32, u32, f32)>) {
    let threads = if threads == 0 {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8)
    } else {
        threads
    };
    let n = texts.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut fp = vec![0u8; n * 256];
    par::rows(&mut fp, 256, threads, |first, chunk| {
        for (k, row) in chunk.chunks_exact_mut(256).enumerate() {
            row.copy_from_slice(&oph_text(texts[first + k], ngram));
        }
    });

    let bit_thresh = oph_bit_threshold(threshold);
    let raw_pairs = alike::alike(&fp, bit_thresh, threads);

    let pairs: Vec<(u32, u32, f32)> = if verify_exact {
        par::jobs(raw_pairs.len(), threads, || (), |_, idx| {
            let (a, b, _) = raw_pairs[idx];
            let sa = text_shingles(texts[a as usize], ngram);
            let sb = text_shingles(texts[b as usize], ngram);
            let j = exact_shingle_jaccard(&sa, &sb);
            ((j as f64) >= threshold - 1e-6).then_some((a, b, j))
        })
        .into_iter()
        .flatten()
        .collect()
    } else {
        // Filter by unbiased maximum-likelihood Jaccard estimate >= threshold
        raw_pairs
            .into_iter()
            .filter_map(|(a, b, jb)| {
                let jest = oph_estimated_jaccard(jb);
                ((jest as f64) >= threshold - 0.015).then_some((a, b, jest))
            })
            .collect()
    };

    // Union-Find connected components keeping the earliest index in each cluster
    let mut parent: Vec<u32> = (0..n as u32).collect();
    fn find(p: &mut [u32], mut x: u32) -> u32 {
        while p[x as usize] != x {
            let gp = p[p[x as usize] as usize];
            p[x as usize] = gp;
            x = gp;
        }
        x
    }
    for &(a, b, _) in &pairs {
        let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
        if ra != rb {
            parent[ra.max(rb) as usize] = ra.min(rb);
        }
    }
    let kept: Vec<usize> = (0..n).filter(|&i| find(&mut parent, i as u32) == i as u32).collect();
    (kept, pairs)
}

/// Runs streaming JSONL / line-text deduplication (or `--against` contamination filtering).
pub fn run_dedup(cfg: &DedupConfig) -> DedupSummary {
    let t0 = Instant::now();
    let threads = if cfg.threads == 0 {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8)
    } else {
        cfg.threads
    };

    let lines = read_nonempty_lines(&cfg.input_path);
    let n = lines.len();
    let mut fp = vec![0u8; n * 256];
    if n > 0 {
        par::rows(&mut fp, 256, threads, |first, chunk| {
            for (k, row) in chunk.chunks_exact_mut(256).enumerate() {
                let text = extract_jsonl_field(&lines[first + k], &cfg.column);
                row.copy_from_slice(&oph_text(&text, cfg.ngram));
            }
        });
    }
    let encode_ms = t0.elapsed().as_secs_f64() * 1e3;

    let t_search = Instant::now();
    let bit_thresh = oph_bit_threshold(cfg.threshold);
    let mut drop_mask = vec![false; n];
    let mut verified_pairs: Vec<(u32, u32, f32)> = Vec::new();

    if let Some(ref ref_path) = cfg.against_path {
        // Bipartite `M x N` cross-dedup / benchmark contamination removal!
        let ref_lines = read_nonempty_lines(ref_path);
        let mut ref_fp = vec![0u8; ref_lines.len() * 256];
        if !ref_lines.is_empty() {
            par::rows(&mut ref_fp, 256, threads, |first, chunk| {
                for (k, row) in chunk.chunks_exact_mut(256).enumerate() {
                    let text = extract_jsonl_field(&ref_lines[first + k], &cfg.column);
                    row.copy_from_slice(&oph_text(&text, cfg.ngram));
                }
            });
        }
        let cross_hits = alike::cross(&fp, &ref_fp, bit_thresh, threads);
        for (qi, ci, jb) in cross_hits {
            let sim = if cfg.verify_exact {
                let ta = extract_jsonl_field(&lines[qi as usize], &cfg.column);
                let tb = extract_jsonl_field(&ref_lines[ci as usize], &cfg.column);
                exact_shingle_jaccard(&text_shingles(&ta, cfg.ngram), &text_shingles(&tb, cfg.ngram))
            } else {
                oph_estimated_jaccard(jb)
            };
            let floor = if cfg.verify_exact { cfg.threshold - 1e-6 } else { cfg.threshold - 0.015 };
            if (sim as f64) >= floor {
                drop_mask[qi as usize] = true;
                verified_pairs.push((qi, ci, sim));
            }
        }
    } else {
        let raw_pairs = alike::alike(&fp, bit_thresh, threads);
        verified_pairs = if cfg.verify_exact {
            par::jobs(raw_pairs.len(), threads, || (), |_, idx| {
                let (a, b, _) = raw_pairs[idx];
                let ta = extract_jsonl_field(&lines[a as usize], &cfg.column);
                let tb = extract_jsonl_field(&lines[b as usize], &cfg.column);
                let j = exact_shingle_jaccard(&text_shingles(&ta, cfg.ngram), &text_shingles(&tb, cfg.ngram));
                ((j as f64) >= cfg.threshold - 1e-6).then_some((a, b, j))
            })
            .into_iter()
            .flatten()
            .collect()
        } else {
            raw_pairs
                .into_iter()
                .filter_map(|(a, b, jb)| {
                    let jest = oph_estimated_jaccard(jb);
                    ((jest as f64) >= cfg.threshold - 0.015).then_some((a, b, jest))
                })
                .collect()
        };

        let mut parent: Vec<u32> = (0..n as u32).collect();
        fn find(p: &mut [u32], mut x: u32) -> u32 {
            while p[x as usize] != x {
                let gp = p[p[x as usize] as usize];
                p[x as usize] = gp;
                x = gp;
            }
            x
        }
        for &(a, b, _) in &verified_pairs {
            let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
            if ra != rb {
                parent[ra.max(rb) as usize] = ra.min(rb);
            }
        }
        for i in 0..n {
            if find(&mut parent, i as u32) != i as u32 {
                drop_mask[i] = true;
            }
        }
    }
    let search_ms = t_search.elapsed().as_secs_f64() * 1e3;

    if let Some(ref out_path) = cfg.output_path {
        let mut out = BufWriter::with_capacity(1 << 20, File::create(out_path).expect("create dedup output"));
        for (i, line) in lines.iter().enumerate() {
            if !drop_mask[i] {
                writeln!(out, "{line}").expect("write dedup output");
            }
        }
        out.flush().expect("flush dedup output");
    }

    if let Some(ref cl_path) = cfg.clusters_path {
        let mut cf = BufWriter::with_capacity(1 << 20, File::create(cl_path).expect("create clusters tsv"));
        writeln!(cf, "doc_a\tdoc_b\tsimilarity").unwrap();
        for &(a, b, sim) in &verified_pairs {
            writeln!(cf, "{a}\t{b}\t{sim:.4}").unwrap();
        }
        cf.flush().unwrap();
    }

    let removed_docs = drop_mask.iter().filter(|&&d| d).count();
    DedupSummary {
        total_docs: n,
        kept_docs: n - removed_docs,
        removed_docs,
        duplicate_pairs: verified_pairs.len(),
        encode_ms,
        search_ms,
        total_ms: t0.elapsed().as_secs_f64() * 1e3,
    }
}

fn read_nonempty_lines(path: &str) -> Vec<String> {
    let f = File::open(path).unwrap_or_else(|e| panic!("cannot open {path}: {e}"));
    let reader = BufReader::with_capacity(1 << 20, f);
    reader.lines().map_while(Result::ok).filter(|l| !l.trim().is_empty()).collect()
}

/// CLI entry point supporting both positional `fastscan dedup IN.jsonl [OUT.jsonl] [THRESHOLD] [THREADS]`
/// and `text-dedup`-compatible flags (`--path`, `--output`, `--column`, `--threshold`, `--against`, `--verify`).
pub fn run_cli(args: &[String]) {
    let mut cfg = DedupConfig::default();
    let mut pos = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--path" | "-i" | "--input" if i + 1 < args.len() => {
                cfg.input_path = args[i + 1].clone();
                i += 2;
            }
            "--output" | "-o" if i + 1 < args.len() => {
                cfg.output_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--against" if i + 1 < args.len() => {
                cfg.against_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--clusters" | "--pairs-out" if i + 1 < args.len() => {
                cfg.clusters_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--column" | "--text_column" | "-c" if i + 1 < args.len() => {
                cfg.column = args[i + 1].clone();
                i += 2;
            }
            "--threshold" | "-t" if i + 1 < args.len() => {
                cfg.threshold = args[i + 1].parse().expect("--threshold float");
                i += 2;
            }
            "--ngram" if i + 1 < args.len() => {
                cfg.ngram = args[i + 1].parse().expect("--ngram integer");
                i += 2;
            }
            "--verify" | "--verify-exact" => {
                cfg.verify_exact = true;
                i += 1;
            }
            "--threads" | "-j" if i + 1 < args.len() => {
                cfg.threads = args[i + 1].parse().expect("--threads integer");
                i += 2;
            }
            flag if flag.starts_with('-') => {
                i += 1;
            }
            val => {
                pos.push(val.to_string());
                i += 1;
            }
        }
    }
    if cfg.input_path.is_empty() && !pos.is_empty() {
        cfg.input_path = pos[0].clone();
        if cfg.output_path.is_none() && pos.len() >= 2 && pos[1] != "-" {
            cfg.output_path = Some(pos[1].clone());
        }
        if pos.len() >= 3 {
            cfg.threshold = pos[2].parse().expect("threshold float");
        }
        if pos.len() >= 4 {
            cfg.threads = pos[3].parse().expect("threads integer");
        }
    }
    if cfg.input_path.is_empty() {
        eprintln!("usage: fastscan dedup <IN.jsonl|IN.txt> [OUT.jsonl] [--column text] [--threshold 0.8] [--against REF.jsonl] [--verify]");
        std::process::exit(2);
    }

    let sum = run_dedup(&cfg);
    println!(
        "docs={} kept={} removed={} ({:.2}%) pairs={} encode_ms={:.1} search_ms={:.1} total_ms={:.1}",
        sum.total_docs,
        sum.kept_docs,
        sum.removed_docs,
        if sum.total_docs > 0 { 100.0 * sum.removed_docs as f64 / sum.total_docs as f64 } else { 0.0 },
        sum.duplicate_pairs,
        sum.encode_ms,
        sum.search_ms,
        sum.total_ms
    );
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
        });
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
        });
        let _ = std::fs::remove_dir_all(&tmp);
        assert_eq!(leak_sum.total_docs, 2);
        assert_eq!(leak_sum.removed_docs, 1);
        assert_eq!(leak_sum.kept_docs, 1);
    }
}
