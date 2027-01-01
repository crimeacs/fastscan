use fastscan::{alike, clones, dedup, encode, join, par, pmdm, simd};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use std::borrow::Cow;
use std::path::Path;

fn check_part(value: f64, name: &str) -> PyResult<()> {
    if value > 0.0 && value <= 1.0 { Ok(()) } else { Err(PyValueError::new_err(format!("{name} must be above 0 and at most 1, not {value}"))) }
}

/// A row of an index. Wider rows would be folded, which changes their similarity.
fn index_row(row: &[u8]) -> PyResult<[u8; 256]> {
    if row.is_empty() || row.len() > 256 {
        return Err(PyValueError::new_err(format!("a row must have 1 to 256 bytes, not {}", row.len())));
    }
    Ok(encode::adapt_sparse_bytes(row))
}

/// Takes rows one at a time, and finds the similar ones to a row.
#[pyclass]
pub struct FastIndex {
    inner: alike::Index,
    threshold: f64,
}

#[pymethods]
impl FastIndex {
    #[new]
    #[pyo3(signature = (threshold=0.8, typical_ones=128.0))]
    fn new(threshold: f64, typical_ones: f64) -> PyResult<Self> {
        check_part(threshold, "threshold")?;
        Ok(Self { inner: alike::Index::with_params(threshold, typical_ones), threshold })
    }

    fn insert_bytes(&mut self, row: &[u8]) -> PyResult<u32> {
        Ok(self.inner.insert(&index_row(row)?))
    }

    #[pyo3(signature = (text, ngram=5))]
    fn insert_text(&mut self, text: &str, ngram: usize) -> u32 {
        let row = encode::oph_text(text, ngram);
        self.inner.insert(&row)
    }

    #[pyo3(signature = (row, threshold=None))]
    fn query_bytes(&self, row: &[u8], threshold: Option<f64>) -> PyResult<Vec<(u32, f32)>> {
        let threshold = threshold.unwrap_or(self.threshold);
        check_part(threshold, "threshold")?;
        Ok(self.inner.query(&index_row(row)?, threshold))
    }

    #[pyo3(signature = (text, ngram=5, threshold=None))]
    fn query_text(&self, text: &str, ngram: usize, threshold: Option<f64>) -> Vec<(u32, f32)> {
        let row = encode::oph_text(text, ngram);
        let t = encode::oph_bit_threshold(threshold.unwrap_or(self.threshold));
        self.inner
            .query(&row, t)
            .into_iter()
            .map(|(id, jb)| (id, encode::oph_estimated_jaccard(jb)))
            .collect()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }
}

/// Numbers of the texts to keep, and the pairs found with their similarity.
type Kept = (Vec<usize>, Vec<(u32, u32, f32)>);

fn views(texts: &[String]) -> Vec<&str> {
    texts.iter().map(String::as_str).collect()
}

#[pyfunction]
#[pyo3(signature = (texts, threshold=0.8, ngram=5, verify_exact=true, threads=0))]
fn dedup_texts(py: Python<'_>, texts: Vec<String>, threshold: f64, ngram: usize, verify_exact: bool, threads: usize) -> PyResult<Kept> {
    check_part(threshold, "threshold")?;
    Ok(py.allow_threads(|| dedup::dedup_texts(&views(&texts), threshold, ngram, verify_exact, threads)))
}

#[pyfunction]
#[pyo3(signature = (queries, corpus, threshold=0.8, ngram=5, threads=0, verify_exact=true))]
fn cross_dedup_texts(
    py: Python<'_>,
    queries: Vec<String>,
    corpus: Vec<String>,
    threshold: f64,
    ngram: usize,
    threads: usize,
    verify_exact: bool,
) -> PyResult<Kept> {
    check_part(threshold, "threshold")?;
    Ok(py.allow_threads(|| dedup::cross_dedup_texts(&views(&queries), &views(&corpus), threshold, ngram, verify_exact, threads)))
}

// A contiguous array avoids creating two Python integers for every match.
#[pyfunction]
fn _exact_pairs<'py>(py: Python<'py>, data: &[u8], threads: usize) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
    let pairs = py.allow_threads(|| fastscan::exact::pairs(data, threads)).map_err(PyValueError::new_err)?;
    pyo3::types::PyBytes::new_with(py, pairs.len() * 8, |buffer| {
        for (chunk, (i, j)) in buffer.chunks_exact_mut(8).zip(pairs) {
            chunk[..4].copy_from_slice(&i.to_ne_bytes());
            chunk[4..].copy_from_slice(&j.to_ne_bytes());
        }
        Ok(())
    })
}

// RDKit Butina with fixed degrees (reordering=False). Sorted (i, j) pairs
// append lower neighbors first, then higher ones, each in ascending order.
#[pyfunction]
fn _exact_butina<'py>(py: Python<'py>, data: &[u8], threads: usize) -> PyResult<Bound<'py, PyTuple>> {
    let (neighbors, order) = py.allow_threads(|| {
        let pairs = fastscan::exact::pairs(data, threads).map_err(PyValueError::new_err)?;
        let mut neighbors = vec![Vec::new(); data.len() / 256];
        for (i, j) in pairs {
            neighbors[i as usize].push(j);
            neighbors[j as usize].push(i);
        }
        let mut order: Vec<_> = (0..neighbors.len()).collect();
        order.sort_unstable_by_key(|&i| (neighbors[i].len(), i));
        Ok::<_, PyErr>((neighbors, order))
    })?;

    let mut seen = vec![false; neighbors.len()];
    let mut clusters = Vec::new();
    let mut members = Vec::new();
    for i in order.into_iter().rev() {
        if seen[i] {
            continue;
        }
        seen[i] = true;
        members.clear();
        members.push(i as u32);
        for &j in &neighbors[i] {
            if !seen[j as usize] {
                seen[j as usize] = true;
                members.push(j);
            }
        }
        clusters.push(PyTuple::new(py, &members)?);
    }
    PyTuple::new(py, clusters)
}

#[pyfunction]
#[pyo3(signature = (data, row_bytes=256, similarity=0.8, threads=0, early_stop=false))]
fn alike_bytes(
    py: Python<'_>,
    data: &[u8],
    row_bytes: usize,
    similarity: f64,
    threads: usize,
    early_stop: bool,
) -> PyResult<Vec<(u32, u32, f32)>> {
    if row_bytes == 0 || !data.len().is_multiple_of(row_bytes) {
        return Err(PyValueError::new_err("data length must be a multiple of row_bytes"));
    }
    check_part(similarity, "similarity")?;
    let search = if early_stop { alike::alike_early } else { alike::alike_wide };
    Ok(py.allow_threads(|| search(data, row_bytes, similarity, par::threads(threads))))
}

#[pyfunction]
#[pyo3(signature = (queries, corpus, similarity=0.8, threads=0))]
fn cross_bytes(py: Python<'_>, queries: &[u8], corpus: &[u8], similarity: f64, threads: usize) -> PyResult<Vec<(u32, u32, f32)>> {
    if !queries.len().is_multiple_of(256) || !corpus.len().is_multiple_of(256) {
        return Err(PyValueError::new_err("queries and corpus lengths must be multiples of 256 bytes"));
    }
    check_part(similarity, "similarity")?;
    Ok(py.allow_threads(|| alike::cross(queries, corpus, similarity, par::threads(threads))))
}

#[pyfunction]
#[pyo3(signature = (path, tile_rows=524288, similarity=0.8, threads=0))]
fn alike_file(py: Python<'_>, path: &str, tile_rows: usize, similarity: f64, threads: usize) -> PyResult<Vec<(u64, u64, f32)>> {
    if tile_rows < 64 {
        return Err(PyValueError::new_err("tile_rows must be at least 64"));
    }
    check_part(similarity, "similarity")?;
    py.allow_threads(|| {
        let mut out = Vec::new();
        alike::alike_file(Path::new(path), tile_rows, similarity, par::threads(threads), |i, j, s| out.push((i, j, s)))
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(out)
    })
}

#[pyfunction]
#[pyo3(signature = (paths, threshold=0.75, threads=0))]
fn lint_pmdm_xml(
    py: Python<'_>,
    paths: Vec<String>,
    threshold: f64,
    threads: usize,
) -> PyResult<Vec<(String, String, String, String, f64, f64, String, String)>> {
    check_part(threshold, "threshold")?;
    py.allow_threads(|| {
        let rep = pmdm::lint_paths(&paths, threshold, None, par::threads(threads))
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(rep
            .findings
            .into_iter()
            .map(|f| {
                (
                    f.severity.as_str().to_string(),
                    f.rule_id.to_string(),
                    f.record_a_id,
                    f.record_b_id,
                    f.exact_3gram_jaccard,
                    f.title_word_jaccard,
                    f.summary,
                    f.remediation,
                )
            })
            .collect())
    })
}

#[pyfunction]
#[pyo3(signature = (data, least=115, near=5, threads=0))]
fn join_bytes(py: Python<'_>, data: &[u8], least: u32, near: u32, threads: usize) -> PyResult<Vec<(u32, u32, u32)>> {
    if !data.len().is_multiple_of(256) {
        return Err(PyValueError::new_err("data length must be a multiple of 256 bytes"));
    }
    Ok(py.allow_threads(|| join::join(data, least, near, par::threads(threads))))
}

/// The row of a set, of which each item is some bytes.
#[pyfunction]
fn oph_set(items: Vec<Vec<u8>>) -> Cow<'static, [u8]> {
    let hash = |item: &Vec<u8>| encode::mix64(item.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3)));
    Cow::Owned(encode::oph_shingles(&items.iter().map(hash).collect::<Vec<_>>()).to_vec())
}

/// The number of set bits that two rows share.
#[pyfunction]
fn shared_bits(a: &[u8], b: &[u8]) -> PyResult<u32> {
    match (a.try_into(), b.try_into()) {
        (Ok(a), Ok(b)) => Ok(simd::shared(a, b)),
        _ => Err(PyValueError::new_err("both rows must have 256 bytes")),
    }
}

#[pyfunction]
#[pyo3(signature = (text, ngram=5))]
fn oph_sketch(text: &str, ngram: usize) -> Vec<u8> {
    encode::oph_text(text, ngram).to_vec()
}

#[pyfunction]
#[pyo3(signature = (paths, min_lines=8, min_tokens=50, similarity=0.70, threads=0))]
fn scan_code_clones(
    py: Python<'_>,
    paths: Vec<String>,
    min_lines: usize,
    min_tokens: usize,
    similarity: f64,
    threads: usize,
) -> Vec<(String, u32, u32, String, u32, u32, u32, f32)> {
    py.allow_threads(|| {
        let rep = clones::scan_clones(&clones::CloneConfig {
            paths,
            min_lines,
            min_tokens,
            similarity,
            threads,
            ..Default::default()
        });
        rep.clones
            .into_iter()
            .map(|c| (c.file_a, c.start_line_a, c.end_line_a, c.file_b, c.start_line_b, c.end_line_b, c.lines, c.similarity))
            .collect()
    })
}

#[pymodule]
fn _fastscan(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FastIndex>()?;
    m.add_function(wrap_pyfunction!(dedup_texts, m)?)?;
    m.add_function(wrap_pyfunction!(cross_dedup_texts, m)?)?;
    m.add_function(wrap_pyfunction!(_exact_pairs, m)?)?;
    m.add_function(wrap_pyfunction!(_exact_butina, m)?)?;
    m.add_function(wrap_pyfunction!(alike_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(cross_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(alike_file, m)?)?;
    m.add_function(wrap_pyfunction!(lint_pmdm_xml, m)?)?;
    m.add_function(wrap_pyfunction!(join_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(oph_sketch, m)?)?;
    m.add_function(wrap_pyfunction!(oph_set, m)?)?;
    m.add_function(wrap_pyfunction!(shared_bits, m)?)?;
    m.add_function(wrap_pyfunction!(scan_code_clones, m)?)?;
    Ok(())
}
