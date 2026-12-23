//! `fastscan pmdm-lint`: Pre-deposit XML linter for NLM PubMed Data Management (PMDM)
//! and publisher JATS (`<article>`) / PubMed (`<PubmedArticle>`) XML bundles (`.xml` and `.xml.gz`).
//!
//! Catches three classes of metadata corruption before NLM MTIX or human MEDLINE indexers synthesize
//! poisoned MeSH headings and PublicationTypes:
//! 1. `ERR_ABSTRACT_CARRYOVER_OR_SWAP`: Distinct-title, zero-shared-author articles sharing an `<AbstractText>`
//!    (including sequential issue carry-over cascades on abstract-less comics, letters, or tributes).
//! 2. `ERR_BOILERPLATE_OR_CAPTION_IN_ABSTRACT`: Publisher series mastheads, graphical-abstract figure
//!    captions, or placeholder notices deposited inside `<AbstractText>`.
//! 3. `WARN_UNFLAGGED_DUPLICATE_PUBLICATION`: Cross-journal / dual-DOI duplicate articles missing NLM
//!    `Duplicate Publication` (`UI="D016440"`) or `CommentsCorrections` attribution.

use crate::alike;
use crate::cli::{self, Args, OrFail, fail};
use crate::par;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

const HELP: &str = "\
fastscan pmdm-lint checks PubMed (<PubmedArticle>) and JATS (<article>) XML files for carried-over or
swapped <AbstractText> blocks, series boilerplate in abstracts, and unflagged duplicate publications.

  fastscan pmdm-lint <IN.xml|IN.xml.gz|DIR>... [OPTIONS]

Options:
  --threshold PART       3-gram Jaccard similarity from which abstracts count as shared (default 0.75)
  --corpus SKETCHES.bin  256-byte/row reference corpus to check against as well
  --format KIND          text, json or tsv (default text)
  --strict               exit with 1 on warnings too, not only critical and error findings
  -j, --threads COUNT    worker threads";

#[derive(Clone, Debug)]
pub struct XmlCitation {
    pub pmid: String,
    pub doi: String,
    pub journal: String,
    pub year: String,
    pub title: String,
    pub abstract_text: String,
    pub authors: Vec<String>,
    pub mesh_headings: Vec<String>,
    pub pub_types: Vec<String>,
    pub has_official_notice_flag: bool,
    pub source_file: String,
    pub order_in_file: usize,
    pub sketch: [u8; 256],
    pub set_bits: usize,
    pub shingles: Vec<u64>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Severity {
    Critical,
    Error,
    Warning,
}

impl Severity {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Critical => "CRITICAL",
            Self::Error => "ERROR",
            Self::Warning => "WARNING",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Finding {
    pub severity: Severity,
    pub rule_id: &'static str,
    pub record_a_id: String,
    pub record_b_id: String,
    pub exact_3gram_jaccard: f64,
    pub title_word_jaccard: f64,
    pub summary: String,
    pub remediation: String,
}

#[derive(Clone, Debug)]
pub struct LintReport {
    pub files_scanned: usize,
    pub records_parsed: usize,
    pub records_with_abstract: usize,
    pub elapsed_ms: f64,
    pub findings: Vec<Finding>,
}

#[inline(always)]
fn mix64(mut h: u64) -> u64 {
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58476d1ce4e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d049bb133111eb);
    h ^ (h >> 31)
}

#[inline(always)]
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    mix64(h)
}

/// Computes the exact sorted, deduplicated word-3-gram hash set and the 2,048-bit bottom-200 sketch.
pub fn sketch_abstract(text: &str) -> ([u8; 256], usize, Vec<u64>) {
    let low = text.to_ascii_lowercase();
    let words: Vec<&[u8]> = low
        .as_bytes()
        .split(|b| !b.is_ascii_alphanumeric())
        .filter(|w| w.len() >= 4)
        .collect();
    if words.len() < 12 {
        return ([0u8; 256], 0, Vec::new());
    }
    let mut hashes = Vec::with_capacity(words.len().saturating_sub(2));
    for w3 in words.windows(3) {
        hashes.push(mix64(
            hash_bytes(w3[0]) ^ hash_bytes(w3[1]).rotate_left(21) ^ hash_bytes(w3[2]).rotate_left(42),
        ));
    }
    hashes.sort_unstable();
    hashes.dedup();

    let mut row = [0u8; 256];
    let take = hashes.len().min(200);
    let mut set_bits = 0usize;
    for (rank, &h) in hashes[..take].iter().enumerate() {
        let mut bit = (mix64(h ^ 0x9e3779b97f4a7c15) & 2047) as usize;
        for probe in 0..8usize {
            let b = (bit + probe * 257 + rank * 13) & 2047;
            if (row[b >> 3] >> (b & 7)) & 1 == 0 {
                row[b >> 3] |= 1 << (b & 7);
                set_bits += 1;
                break;
            }
            bit = b;
        }
    }
    (row, set_bits, hashes)
}

fn exact_sorted_jaccard(a: &[u64], b: &[u64]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (mut i, mut j, mut inter) = (0usize, 0usize, 0usize);
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            inter += 1;
            i += 1;
            j += 1;
        } else if a[i] < b[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    let union = a.len() + b.len() - inter;
    inter as f64 / union.max(1) as f64
}

fn title_word_jaccard(a: &str, b: &str) -> f64 {
    let wa: HashSet<String> = a
        .to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| w.len() >= 4)
        .map(str::to_string)
        .collect();
    let wb: HashSet<String> = b
        .to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| w.len() >= 4)
        .map(str::to_string)
        .collect();
    if wa.is_empty() || wb.is_empty() {
        return 0.0;
    }
    let inter = wa.intersection(&wb).count();
    let uni = wa.len() + wb.len() - inter;
    inter as f64 / uni.max(1) as f64
}

fn extract_tag<'a>(s: &'a str, open: &str, close: &str) -> &'a str {
    let Some(i) = s.find(open) else { return "" };
    let after = &s[i + open.len()..];
    let Some(j) = after.find(close) else { return "" };
    &after[..j]
}

fn extract_open_prefix_tag<'a>(s: &'a str, open_prefix: &str, close: &str) -> &'a str {
    let Some(i) = s.find(open_prefix) else { return "" };
    let after = &s[i..];
    let Some(gt) = after.find('>') else { return "" };
    let body = &after[gt + 1..];
    let Some(end) = body.find(close) else { return "" };
    &body[..end]
}

fn strip_tags_compact(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    let mut prev_ws = false;
    for ch in s.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => {
                if ch.is_whitespace() {
                    if !prev_ws && !out.is_empty() {
                        out.push(' ');
                    }
                    prev_ws = true;
                } else {
                    out.push(ch);
                    prev_ws = false;
                }
            }
            _ => {}
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn read_xml_or_gz(path: &Path) -> std::io::Result<String> {
    let mut f = File::open(path)?;
    let mut magic = [0u8; 2];
    let n = f.read(&mut magic)?;
    drop(f);
    if n == 2 && magic == [0x1f, 0x8b] {
        let mut child = Command::new("gzip")
            .arg("-dc")
            .arg(path)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let mut s = String::new();
        if let Some(mut out) = child.stdout.take() {
            out.read_to_string(&mut s)?;
        }
        let st = child.wait()?;
        if !st.success() {
            return Err(std::io::Error::other("gzip -dc failed"));
        }
        Ok(s)
    } else {
        fs::read_to_string(path)
    }
}

/// Parses both NLM `<PubmedArticle>` XML and publisher JATS `<article>` XML.
pub fn parse_xml_str(xml: &str, source_label: &str) -> Vec<XmlCitation> {
    let mut out = Vec::new();
    if xml.contains("<PubmedArticle") {
        let mut idx = 0usize;
        for chunk in xml.split("<PubmedArticle").skip(1) {
            if chunk.starts_with("Set") {
                continue;
            }
            let Some(gt) = chunk.find('>') else { continue };
            let cur_order = idx;
            idx += 1;
            let art = chunk[gt + 1..].split("</PubmedArticle>").next().unwrap_or(&chunk[gt + 1..]);
            let cite_part = art.split("<CommentsCorrectionsList>").next().unwrap_or(art);

            let pmid = strip_tags_compact(extract_open_prefix_tag(cite_part, "<PMID", "</PMID>"));
            let mut doi = strip_tags_compact(extract_tag(art, "EIdType=\"doi\" ValidYN=\"Y\">", "</ELocationID>"));
            if doi.is_empty() {
                doi = strip_tags_compact(extract_tag(art, "<ArticleId IdType=\"doi\">", "</ArticleId>"));
            }
            let title = strip_tags_compact(extract_open_prefix_tag(cite_part, "<ArticleTitle", "</ArticleTitle>"));
            let journal = strip_tags_compact(extract_tag(cite_part, "<Title>", "</Title>"));
            let year = strip_tags_compact(extract_tag(cite_part, "<Year>", "</Year>"));

            let mut abs_parts = Vec::new();
            let mut rest = cite_part;
            while let Some(p) = rest.find("<AbstractText") {
                let after = &rest[p..];
                if let Some(g) = after.find('>') {
                    let body = &after[g + 1..];
                    if let Some(e) = body.find("</AbstractText>") {
                        let cleaned = strip_tags_compact(&body[..e]);
                        if !cleaned.is_empty() {
                            abs_parts.push(cleaned);
                        }
                        rest = &body[e + 15..];
                        continue;
                    }
                }
                break;
            }
            let abstract_text = abs_parts.join(" ");

            let mut authors = Vec::new();
            let mut arest = extract_open_prefix_tag(cite_part, "<AuthorList", "</AuthorList>");
            while let Some(p) = arest.find("<LastName>") {
                let after = &arest[p + 10..];
                if let Some(e) = after.find("</LastName>") {
                    let ln = strip_tags_compact(&after[..e]).to_ascii_lowercase();
                    if !ln.is_empty() {
                        authors.push(ln);
                    }
                    arest = &after[e + 11..];
                    continue;
                }
                break;
            }

            let mut mesh_headings = Vec::new();
            let mut mrest = extract_tag(cite_part, "<MeshHeadingList>", "</MeshHeadingList>");
            while let Some(p) = mrest.find("<DescriptorName") {
                let after = &mrest[p..];
                if let Some(g) = after.find('>') {
                    let body = &after[g + 1..];
                    if let Some(e) = body.find("</DescriptorName>") {
                        let maj = if after[..g].contains("MajorTopicYN=\"Y\"") { "*" } else { "" };
                        mesh_headings.push(format!("{}{maj}", strip_tags_compact(&body[..e])));
                        mrest = &body[e + 17..];
                        continue;
                    }
                }
                break;
            }

            let mut pub_types = Vec::new();
            let mut prest = extract_tag(cite_part, "<PublicationTypeList>", "</PublicationTypeList>");
            while let Some(p) = prest.find("<PublicationType") {
                let after = &prest[p..];
                if let Some(g) = after.find('>') {
                    let body = &after[g + 1..];
                    if let Some(e) = body.find("</PublicationType>") {
                        pub_types.push(strip_tags_compact(&body[..e]));
                        prest = &body[e + 18..];
                        continue;
                    }
                }
                break;
            }

            let has_official_notice_flag = art.contains("RefType=\"RetractionIn\"")
                || art.contains("RefType=\"RetractionOf\"")
                || art.contains("RefType=\"ErratumFor\"")
                || art.contains("RefType=\"DuplicatePublication\"")
                || art.contains("RefType=\"AssociatedPublication\"")
                || art.contains("UI=\"D016440\"")
                || art.contains("UI=\"D016441\"");

            let (sketch, set_bits, shingles) = sketch_abstract(&abstract_text);
            out.push(XmlCitation {
                pmid,
                doi,
                journal,
                year,
                title,
                abstract_text,
                authors,
                mesh_headings,
                pub_types,
                has_official_notice_flag,
                source_file: source_label.to_string(),
                order_in_file: cur_order,
                sketch,
                set_bits,
                shingles,
            });
        }
    } else if xml.contains("<article") {
        let mut idx = 0usize;
        for seg in xml.split("</article>") {
            let mut search = seg;
            let art_opt = loop {
                let Some(pos) = search.find("<article") else { break None };
                let after = &search[pos + 8..];
                if (after.starts_with('>') || after.starts_with(char::is_whitespace))
                    && let Some(gt) = after.find('>')
                {
                    break Some(&after[gt + 1..]);
                }
                search = after;
            };
            let Some(art) = art_opt else { continue };
            let cur_order = idx;
            idx += 1;
            let pmid = strip_tags_compact(extract_tag(art, "pub-id-type=\"pmid\">", "</article-id>"));
            let doi = strip_tags_compact(extract_tag(art, "pub-id-type=\"doi\">", "</article-id>"));
            let title = strip_tags_compact(extract_open_prefix_tag(art, "<article-title", "</article-title>"));
            let journal = strip_tags_compact(extract_open_prefix_tag(art, "<journal-title", "</journal-title>"));
            let year = strip_tags_compact(extract_open_prefix_tag(art, "<year", "</year>"));
            let abstract_text = strip_tags_compact(extract_open_prefix_tag(art, "<abstract", "</abstract>"));

            let mut authors = Vec::new();
            let mut arest = art;
            while let Some(p) = arest.find("<surname>") {
                let after = &arest[p + 9..];
                if let Some(e) = after.find("</surname>") {
                    let ln = strip_tags_compact(&after[..e]).to_ascii_lowercase();
                    if !ln.is_empty() {
                        authors.push(ln);
                    }
                    arest = &after[e + 10..];
                    continue;
                }
                break;
            }

            let has_official_notice_flag = art.contains("related-article-type=\"corrected-article\"")
                || art.contains("related-article-type=\"retracted-article\"")
                || art.contains("related-article-type=\"companion\"");
            let (sketch, set_bits, shingles) = sketch_abstract(&abstract_text);
            out.push(XmlCitation {
                pmid,
                doi,
                journal,
                year,
                title,
                abstract_text,
                authors,
                mesh_headings: Vec::new(),
                pub_types: Vec::new(),
                has_official_notice_flag,
                source_file: source_label.to_string(),
                order_in_file: cur_order,
                sketch,
                set_bits,
                shingles,
            });
        }
    }
    out
}

fn record_label(c: &XmlCitation) -> String {
    if !c.pmid.is_empty() {
        format!("PMID:{}", c.pmid)
    } else if !c.doi.is_empty() {
        format!("DOI:{}", c.doi)
    } else {
        format!("{}#{}", c.source_file, c.order_in_file + 1)
    }
}

fn is_editorial_notice(c: &XmlCitation) -> bool {
    if c.has_official_notice_flag {
        return true;
    }
    let tl = c.title.to_ascii_lowercase();
    let pl = c.pub_types.join(";").to_ascii_lowercase();
    tl.starts_with("erratum")
        || tl.starts_with("corrigendum")
        || tl.starts_with("correction")
        || tl.starts_with("retraction")
        || tl.starts_with("retracted")
        || tl.starts_with("reply")
        || tl.starts_with("response to")
        || tl.contains("published erratum")
        || pl.contains("erratum")
        || pl.contains("retraction")
        || pl.contains("duplicate publication")
        || pl.contains("comment")
}

/// Runs the PMDM linter across parsed XML records (plus optional reference `sketches.bin` corpus).
pub fn lint_citations(
    records: &[XmlCitation],
    carryover_threshold: f64,
    corpus_sketches: Option<&Path>,
    threads: usize,
) -> Vec<Finding> {
    let mut findings = Vec::new();

    for rec in records {
        if rec.abstract_text.is_empty() {
            continue;
        }
        let al = rec.abstract_text.to_ascii_lowercase();
        if al.starts_with("graphical abstract")
            || al.starts_with("no abstract available")
            || al.starts_with("abstract not available")
            || al.contains("author affiliations are listed at the end of this article")
        {
            findings.push(Finding {
                severity: Severity::Error,
                rule_id: "ERR_BOILERPLATE_OR_CAPTION_IN_ABSTRACT",
                record_a_id: record_label(rec),
                record_b_id: "-".to_string(),
                exact_3gram_jaccard: 1.0,
                title_word_jaccard: 1.0,
                summary: format!(
                    "{} (\"{}\") contains non-abstract boilerplate, masthead text, or a graphical-abstract caption inside <AbstractText>.",
                    record_label(rec),
                    rec.title
                ),
                remediation: "Strip masthead/caption boilerplate or omit <Abstract> in PMDM before MTIX indexing.".to_string(),
            });
        }
    }

    let valid_idx: Vec<usize> = (0..records.len())
        .filter(|&i| records[i].set_bits >= 10 && records[i].abstract_text.len() >= 100)
        .collect();
    if valid_idx.len() >= 2 {
        let mut fp = Vec::with_capacity(valid_idx.len() * 256);
        for &i in &valid_idx {
            fp.extend_from_slice(&records[i].sketch);
        }
        let lsh_min = (carryover_threshold - 0.12).clamp(0.50, 0.95);
        let pairs = alike::alike(&fp, lsh_min, threads.max(1));

        let mut exact_hits = Vec::new();
        let mut deg: HashMap<usize, usize> = HashMap::new();
        for (la, lb, _) in pairs {
            let (ia, ib) = (valid_idx[la as usize], valid_idx[lb as usize]);
            let (ra, rb) = (&records[ia], &records[ib]);
            if !ra.pmid.is_empty() && ra.pmid == rb.pmid {
                continue;
            }
            if !ra.doi.is_empty() && ra.doi.eq_ignore_ascii_case(&rb.doi) {
                continue;
            }
            let ej = exact_sorted_jaccard(&ra.shingles, &rb.shingles);
            if ej >= carryover_threshold {
                *deg.entry(ia).or_insert(0) += 1;
                *deg.entry(ib).or_insert(0) += 1;
                exact_hits.push((ia, ib, ej));
            }
        }

        for (ia, ib, ej) in exact_hits {
            let (ra, rb) = (&records[ia], &records[ib]);
            if is_editorial_notice(ra) || is_editorial_notice(rb) {
                continue;
            }
            let tj = title_word_jaccard(&ra.title, &rb.title);
            let auth_a: HashSet<&str> = ra.authors.iter().map(String::as_str).collect();
            let auth_b: HashSet<&str> = rb.authors.iter().map(String::as_str).collect();
            let shared_authors = auth_a.intersection(&auth_b).count();

            if tj < 0.20 && shared_authors == 0 {
                let adjacent = ra.source_file == rb.source_file && ra.order_in_file.abs_diff(rb.order_in_file) <= 3;
                let max_deg = (*deg.get(&ia).unwrap_or(&1)).max(*deg.get(&ib).unwrap_or(&1));
                let mesh_note = if !ra.mesh_headings.is_empty() || !rb.mesh_headings.is_empty() {
                    format!(
                        " LIVE MEDLINE MESH/PT PRESENT (A: MeSH=[{}] PT=[{}] | B: MeSH=[{}] PT=[{}]).",
                        ra.mesh_headings.join(";"),
                        ra.pub_types.join(";"),
                        rb.mesh_headings.join(";"),
                        rb.pub_types.join(";")
                    )
                } else {
                    " High risk of downstream MTIX/Curated MeSH poisoning if ingested.".to_string()
                };

                if max_deg >= 4 && !adjacent && ra.journal.eq_ignore_ascii_case(&rb.journal) {
                    findings.push(Finding {
                        severity: Severity::Error,
                        rule_id: "ERR_RECURRING_SERIES_ABSTRACT_TEMPLATE",
                        record_a_id: record_label(ra),
                        record_b_id: record_label(rb),
                        exact_3gram_jaccard: ej,
                        title_word_jaccard: tj,
                        summary: format!(
                            "Recurring journal/series boilerplate shared across {} unrelated articles ({} <-> {}, exact 3-gram J={ej:.3}).",
                            max_deg + 1,
                            record_label(ra),
                            record_label(rb)
                        ),
                        remediation: "Move recurring column/masthead description out of <AbstractText>.".to_string(),
                    });
                } else {
                    let cause = if adjacent {
                        "Sequential intra-issue XML carry-over/shift detected (check uninitialized <AbstractText> buffer on abstract-less items)"
                    } else {
                        "Cross-article wrong-abstract collision (distinct titles, 0 shared authors)"
                    };
                    findings.push(Finding {
                        severity: Severity::Critical,
                        rule_id: "ERR_ABSTRACT_CARRYOVER_OR_SWAP",
                        record_a_id: record_label(ra),
                        record_b_id: record_label(rb),
                        exact_3gram_jaccard: ej,
                        title_word_jaccard: tj,
                        summary: format!(
                            "{cause}: {} (\"{}\") <-> {} (\"{}\") share <AbstractText> at exact 3-gram J={ej:.3} (title J={tj:.3}).{mesh_note}",
                            record_label(ra),
                            ra.title,
                            record_label(rb),
                            rb.title
                        ),
                        remediation: "Replace or remove the carried-over <AbstractText> in PMDM and request NLM MEDLINE MeSH/PublicationType re-indexing.".to_string(),
                    });
                }
            } else if ej >= 0.85 && tj >= 0.35 {
                findings.push(Finding {
                    severity: Severity::Warning,
                    rule_id: "WARN_UNFLAGGED_DUPLICATE_PUBLICATION",
                    record_a_id: record_label(ra),
                    record_b_id: record_label(rb),
                    exact_3gram_jaccard: ej,
                    title_word_jaccard: tj,
                    summary: format!(
                        "Unflagged duplicate publication ({} in \"{}\" <-> {} in \"{}\", exact 3-gram J={ej:.3}, title J={tj:.3}) lacks NLM Duplicate Publication [D016440] / CommentsCorrections metadata.",
                        record_label(ra),
                        ra.journal,
                        record_label(rb),
                        rb.journal
                    ),
                    remediation: "Add <PublicationType UI=\"D016440\">Duplicate Publication</PublicationType> or <CommentsCorrections> link if authorized co-publication.".to_string(),
                });
            }
        }
    }

    if let Some(cpath) = corpus_sketches
        && !valid_idx.is_empty()
        && let Ok(corpus_bytes) = fs::read(cpath)
    {
        let mut q_fp = Vec::with_capacity(valid_idx.len() * 256);
        for &i in &valid_idx {
            q_fp.extend_from_slice(&records[i].sketch);
        }
        let hits = alike::cross(&q_fp, &corpus_bytes, carryover_threshold.clamp(0.75, 0.99), threads.max(1));
        let mut best_by_q: HashMap<usize, (u32, f32, usize)> = HashMap::new();
        for (qi, cj, sim) in hits {
            let e = best_by_q.entry(qi as usize).or_insert((cj, sim, 0));
            e.2 += 1;
            if sim > e.1 {
                e.0 = cj;
                e.1 = sim;
            }
        }
        for (qi, (best_row, best_sim, hit_cnt)) in best_by_q {
            if hit_cnt >= 2 {
                let rec = &records[valid_idx[qi]];
                if !is_editorial_notice(rec) {
                    findings.push(Finding {
                        severity: Severity::Warning,
                        rule_id: "WARN_CORPUS_DUPLICATE_ABSTRACT_COLLISION",
                        record_a_id: record_label(rec),
                        record_b_id: format!("CORPUS_ROW:{best_row}"),
                        exact_3gram_jaccard: best_sim as f64,
                        title_word_jaccard: 0.0,
                        summary: format!(
                            "{} (\"{}\") matched {hit_cnt} existing corpus abstracts at sketch J>={carryover_threshold:.2} (top match row #{best_row}, J={best_sim:.3}).",
                            record_label(rec),
                            rec.title
                        ),
                        remediation: "Verify that <AbstractText> was not copied from another published citation.".to_string(),
                    });
                }
            }
        }
    }

    findings
}

pub fn lint_paths(
    paths: &[String],
    carryover_threshold: f64,
    corpus_sketches: Option<&Path>,
    threads: usize,
) -> std::io::Result<LintReport> {
    let t0 = Instant::now();
    let mut all_records = Vec::new();
    let mut files_scanned = 0usize;

    for p in paths {
        let path = Path::new(p);
        if path.is_dir() {
            for entry in fs::read_dir(path)?.flatten() {
                let ep = entry.path();
                let name = ep.file_name().unwrap_or_default().to_string_lossy();
                if name.ends_with(".xml") || name.ends_with(".xml.gz") {
                    let xml = read_xml_or_gz(&ep)?;
                    all_records.extend(parse_xml_str(&xml, &name));
                    files_scanned += 1;
                }
            }
        } else {
            let xml = read_xml_or_gz(path)?;
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            all_records.extend(parse_xml_str(&xml, &name));
            files_scanned += 1;
        }
    }

    let records_parsed = all_records.len();
    let records_with_abstract = all_records.iter().filter(|r| !r.abstract_text.is_empty()).count();
    let findings = lint_citations(&all_records, carryover_threshold, corpus_sketches, threads);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    Ok(LintReport {
        files_scanned,
        records_parsed,
        records_with_abstract,
        elapsed_ms,
        findings,
    })
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

pub fn run_cli(raw_args: &[String]) {
    let mut inputs = Vec::new();
    let mut threshold = 0.75f64;
    let mut corpus: Option<String> = None;
    let mut format = "text".to_string();
    let mut strict = false;
    let mut threads = 0usize;

    let mut args = Args::new(raw_args);
    while let Some(arg) = args.take() {
        match arg {
            "--help" | "-h" => {
                println!("{HELP}");
                return;
            }
            "--threshold" => {
                threshold = args.number("--threshold");
                cli::check_part(threshold, "--threshold");
            }
            "--corpus" => {
                let c = args.value("--corpus");
                cli::must_exist(c);
                corpus = Some(c.to_string());
            }
            "--format" => {
                let fmt = args.value("--format");
                if !matches!(fmt, "text" | "json" | "tsv") {
                    fail(format_args!("unknown --format '{fmt}' (expected text, json or tsv)"));
                }
                format = fmt.to_string();
            }
            "--strict" => strict = true,
            "-j" | "--threads" => threads = args.number(arg),
            flag if flag.starts_with('-') => fail(format_args!("unknown option {flag}")),
            path => {
                cli::must_exist(path);
                inputs.push(path.to_string());
            }
        }
    }

    if inputs.is_empty() {
        fail("no input XML file or directory given");
    }

    let report = lint_paths(&inputs, threshold, corpus.as_deref().map(Path::new), par::threads(threads))
        .or_fail("cannot read XML input");
    let crit_cnt = report.findings.iter().filter(|f| f.severity == Severity::Critical).count();
    let err_cnt = report.findings.iter().filter(|f| f.severity == Severity::Error).count();
    let warn_cnt = report.findings.iter().filter(|f| f.severity == Severity::Warning).count();

    let mut stdout = std::io::BufWriter::new(std::io::stdout().lock());
    let write_res: std::io::Result<()> = (|| {
        match format.as_str() {
            "json" => {
                writeln!(stdout, "{{")?;
                writeln!(stdout, "  \"files_scanned\": {},", report.files_scanned)?;
                writeln!(stdout, "  \"records_parsed\": {},", report.records_parsed)?;
                writeln!(stdout, "  \"records_with_abstract\": {},", report.records_with_abstract)?;
                writeln!(stdout, "  \"elapsed_ms\": {:.3},", report.elapsed_ms)?;
                writeln!(stdout, "  \"critical\": {crit_cnt}, \"errors\": {err_cnt}, \"warnings\": {warn_cnt},")?;
                writeln!(stdout, "  \"findings\": [")?;
                for (idx, f) in report.findings.iter().enumerate() {
                    let comma = if idx + 1 < report.findings.len() { "," } else { "" };
                    writeln!(
                        stdout,
                        "    {{\"severity\":\"{}\",\"rule\":\"{}\",\"record_a\":\"{}\",\"record_b\":\"{}\",\"exact_3gram_jaccard\":{:.4},\"title_word_jaccard\":{:.4},\"summary\":\"{}\",\"remediation\":\"{}\"}}{comma}",
                        f.severity.as_str(),
                        f.rule_id,
                        json_escape(&f.record_a_id),
                        json_escape(&f.record_b_id),
                        f.exact_3gram_jaccard,
                        f.title_word_jaccard,
                        json_escape(&f.summary),
                        json_escape(&f.remediation)
                    )?;
                }
                writeln!(stdout, "  ]\n}}")?;
            }
            "tsv" => {
                writeln!(stdout, "severity\trule\trecord_a\trecord_b\texact_3gram_jaccard\ttitle_word_jaccard\tsummary\tremediation")?;
                for f in &report.findings {
                    writeln!(
                        stdout,
                        "{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{}\t{}",
                        f.severity.as_str(),
                        f.rule_id,
                        f.record_a_id,
                        f.record_b_id,
                        f.exact_3gram_jaccard,
                        f.title_word_jaccard,
                        f.summary.replace('\t', " "),
                        f.remediation.replace('\t', " ")
                    )?;
                }
            }
            _ => {
                writeln!(
                    stdout,
                    "fastscan pmdm-lint: scanned {} file(s), {} citation(s) ({} with abstracts) in {:.2} ms -> {} CRITICAL, {} ERROR, {} WARNING",
                    report.files_scanned,
                    report.records_parsed,
                    report.records_with_abstract,
                    report.elapsed_ms,
                    crit_cnt,
                    err_cnt,
                    warn_cnt
                )?;
                for f in &report.findings {
                    writeln!(
                        stdout,
                        "  [{}] {} ({} <-> {}): {}\n    Fix: {}",
                        f.severity.as_str(),
                        f.rule_id,
                        f.record_a_id,
                        f.record_b_id,
                        f.summary,
                        f.remediation
                    )?;
                }
            }
        }
        stdout.flush()
    })();
    write_res.or_fail("cannot write pmdm-lint output");

    if crit_cnt > 0 || err_cnt > 0 || (strict && warn_cnt > 0) {
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catches_pubmed_and_jats_carryover_and_allows_errata() {
        let pubmed_xml = r#"
        <PubmedArticleSet>
          <PubmedArticle>
            <MedlineCitation Status="MEDLINE" IndexingMethod="Curated">
              <PMID Version="1">41576181</PMID>
              <Article>
                <Journal><Title>International braz j urol</Title><JournalIssue><PubDate><Year>2026</Year></PubDate></JournalIssue></Journal>
                <ArticleTitle>Impact of Preoperative Silodosin on Ureteroscopy Outcomes for Ureterolithiasis: A Systematic Review and Meta-Analysis.</ArticleTitle>
                <ELocationID EIdType="doi" ValidYN="Y">10.1590/S1677-5538.IBJU.2025.0510</ELocationID>
                <Abstract><AbstractText>Purpose: To systematically evaluate preoperative alpha-1 adrenergic blockade with silodosin prior to ureteroscopy for distal and proximal ureteral calculi across randomized controlled trials measuring stone-free rate, operative duration, and mucosal injury complications in adult patients.</AbstractText></Abstract>
                <AuthorList><Author><LastName>Silva</LastName></Author><Author><LastName>Costa</LastName></Author></AuthorList>
                <PublicationTypeList><PublicationType UI="D016428">Journal Article</PublicationType><PublicationType UI="D017418">Meta-Analysis</PublicationType></PublicationTypeList>
              </Article>
              <MeshHeadingList><MeshHeading><DescriptorName MajorTopicYN="Y">Ureteroscopy</DescriptorName></MeshHeading></MeshHeadingList>
            </MedlineCitation>
          </PubmedArticle>
          <PubmedArticle>
            <MedlineCitation Status="MEDLINE" IndexingMethod="Curated">
              <PMID Version="1">41576187</PMID>
              <Article>
                <Journal><Title>International braz j urol</Title><JournalIssue><PubDate><Year>2026</Year></PubDate></JournalIssue></Journal>
                <ArticleTitle>Robot-assisted Reduction Pyeloplasty with 3D Image Navigation for Adult Giant Hydronephrosis: Technique and Clinical Outcomes.</ArticleTitle>
                <ELocationID EIdType="doi" ValidYN="Y">10.1590/S1677-5538.IBJU.2025.0525</ELocationID>
                <Abstract><AbstractText>Purpose: To systematically evaluate preoperative alpha-1 adrenergic blockade with silodosin prior to ureteroscopy for distal and proximal ureteral calculi across randomized controlled trials measuring stone-free rate, operative duration, and mucosal injury complications in adult patients.</AbstractText></Abstract>
                <AuthorList><Author><LastName>Dong</LastName></Author><Author><LastName>Zhang</LastName></Author></AuthorList>
                <PublicationTypeList><PublicationType UI="D016428">Journal Article</PublicationType><PublicationType UI="D017418">Meta-Analysis</PublicationType></PublicationTypeList>
              </Article>
              <MeshHeadingList><MeshHeading><DescriptorName MajorTopicYN="Y">Ureteroscopy</DescriptorName></MeshHeading></MeshHeadingList>
            </MedlineCitation>
          </PubmedArticle>
          <PubmedArticle>
            <MedlineCitation Status="PubMed-not-MEDLINE">
              <PMID Version="1">41576999</PMID>
              <Article>
                <Journal><Title>International braz j urol</Title><JournalIssue><PubDate><Year>2026</Year></PubDate></JournalIssue></Journal>
                <ArticleTitle>Erratum: Impact of Preoperative Silodosin on Ureteroscopy Outcomes for Ureterolithiasis.</ArticleTitle>
                <ELocationID EIdType="doi" ValidYN="Y">10.1590/S1677-5538.IBJU.2025.0599</ELocationID>
                <Abstract><AbstractText>Purpose: To systematically evaluate preoperative alpha-1 adrenergic blockade with silodosin prior to ureteroscopy for distal and proximal ureteral calculi across randomized controlled trials measuring stone-free rate, operative duration, and mucosal injury complications in adult patients.</AbstractText></Abstract>
                <AuthorList><Author><LastName>Silva</LastName></Author></AuthorList>
                <PublicationTypeList><PublicationType UI="D016425">Published Erratum</PublicationType></PublicationTypeList>
              </Article>
            </MedlineCitation>
          </PubmedArticle>
        </PubmedArticleSet>
        "#;

        let recs = parse_xml_str(pubmed_xml, "issue_test.xml");
        assert_eq!(recs.len(), 3);
        let findings = lint_citations(&recs, 0.75, None, 2);
        assert_eq!(findings.len(), 1, "{findings:?}");
        assert_eq!(findings[0].severity, Severity::Critical);
        assert_eq!(findings[0].rule_id, "ERR_ABSTRACT_CARRYOVER_OR_SWAP");

        let jats_xml = r#"
        <article-set>
          <article>
            <front>
              <journal-meta><journal-title>AMA Journal of Ethics</journal-title></journal-meta>
              <article-meta>
                <article-id pub-id-type="doi">10.1001/amajethics.2025.101</article-id>
                <title-group><article-title>Lessons for Responsible Geroscience From the History of Longevity</article-title></title-group>
                <contrib-group><contrib><name><surname>olanow</surname></name></contrib></contrib-group>
                <pub-date><year>2025</year></pub-date>
                <abstract><p>Historical longevity clinics in nineteenth and twentieth century medicine illustrate ethical risks when unproven anti-aging interventions are marketed to older adults without rigorous clinical endpoints or equitable public health oversight.</p></abstract>
              </article-meta>
            </front>
          </article>
          <article>
            <front>
              <journal-meta><journal-title>AMA Journal of Ethics</journal-title></journal-meta>
              <article-meta>
                <article-id pub-id-type="doi">10.1001/amajethics.2025.102</article-id>
                <title-group><article-title>Great Lakes Eutrophication and Respiratory Health Harms</article-title></title-group>
                <contrib-group><contrib><name><surname>henderson</surname></name></contrib></contrib-group>
                <pub-date><year>2025</year></pub-date>
                <abstract><p>Historical longevity clinics in nineteenth and twentieth century medicine illustrate ethical risks when unproven anti-aging interventions are marketed to older adults without rigorous clinical endpoints or equitable public health oversight.</p></abstract>
              </article-meta>
            </front>
          </article>
        </article-set>
        "#;
        let jats_recs = parse_xml_str(jats_xml, "ama_jats.xml");
        assert_eq!(jats_recs.len(), 2);
        let jats_findings = lint_citations(&jats_recs, 0.75, None, 2);
        assert_eq!(jats_findings.len(), 1);
        assert_eq!(jats_findings[0].severity, Severity::Critical);
    }
}
