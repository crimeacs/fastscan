use fastscan::{alike, clones, dedup, encode, join};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyclass]
pub struct FastIndex {
    inner: alike::Index,
    threshold: f64,
}

#[pymethods]
impl FastIndex {
    #[new]
    #[pyo3(signature = (threshold=0.8, typical_ones=128.0))]
    fn new(threshold: f64, typical_ones: f64) -> Self {
        Self {
            inner: alike::Index::with_params(threshold, typical_ones),
            threshold,
        }
    }

    fn insert_bytes(&mut self, row: &[u8]) -> PyResult<u32> {
        let adapted = encode::adapt_sparse_bytes(row);
        Ok(self.inner.insert(&adapted))
    }

    #[pyo3(signature = (text, ngram=5))]
    fn insert_text(&mut self, text: &str, ngram: usize) -> u32 {
        let row = encode::oph_text(text, ngram);
        self.inner.insert(&row)
    }

    #[pyo3(signature = (row, threshold=None))]
    fn query_bytes(&self, row: &[u8], threshold: Option<f64>) -> Vec<(u32, f32)> {
        let adapted = encode::adapt_sparse_bytes(row);
        self.inner.query(&adapted, threshold.unwrap_or(self.threshold))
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

#[pyfunction]
#[pyo3(signature = (texts, threshold=0.8, ngram=5, verify_exact=false, threads=0))]
fn dedup_texts(
    py: Python<'_>,
    texts: Vec<String>,
    threshold: f64,
    ngram: usize,
    verify_exact: bool,
    threads: usize,
) -> (Vec<usize>, Vec<(u32, u32, f32)>) {
    py.allow_threads(|| {
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        dedup::dedup_texts(&refs, threshold, ngram, verify_exact, threads)
    })
}

#[pyfunction]
#[pyo3(signature = (queries, corpus, threshold=0.8, ngram=5, threads=0))]
fn cross_dedup_texts(
    py: Python<'_>,
    queries: Vec<String>,
    corpus: Vec<String>,
    threshold: f64,
    ngram: usize,
    threads: usize,
) -> (Vec<usize>, Vec<(u32, u32, f32)>) {
    py.allow_threads(|| {
        let t = if threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8)
        } else {
            threads
        };
        let mut q_fp = vec![0u8; queries.len() * 256];
        for (i, q) in queries.iter().enumerate() {
            q_fp[i * 256..(i + 1) * 256].copy_from_slice(&encode::oph_text(q, ngram));
        }
        let mut c_fp = vec![0u8; corpus.len() * 256];
        for (i, c) in corpus.iter().enumerate() {
            c_fp[i * 256..(i + 1) * 256].copy_from_slice(&encode::oph_text(c, ngram));
        }
        let bit_t = encode::oph_bit_threshold(threshold);
        let hits: Vec<(u32, u32, f32)> = alike::cross(&q_fp, &c_fp, bit_t, t)
            .into_iter()
            .filter_map(|(qi, ci, jb)| {
                let jest = encode::oph_estimated_jaccard(jb);
                ((jest as f64) >= threshold - 0.015).then_some((qi, ci, jest))
            })
            .collect();
        let mut leaked = vec![false; queries.len()];
        for &(qi, _, _) in &hits {
            leaked[qi as usize] = true;
        }
        let clean: Vec<usize> = (0..queries.len()).filter(|&i| !leaked[i]).collect();
        (clean, hits)
    })
}

#[pyfunction]
#[pyo3(signature = (data, row_bytes=256, similarity=0.8, threads=0))]
fn alike_bytes(
    py: Python<'_>,
    data: &[u8],
    row_bytes: usize,
    similarity: f64,
    threads: usize,
) -> PyResult<Vec<(u32, u32, f32)>> {
    if row_bytes == 0 || !data.len().is_multiple_of(row_bytes) {
        return Err(PyValueError::new_err("data length must be a multiple of row_bytes"));
    }
    let t = if threads == 0 {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8)
    } else {
        threads
    };
    Ok(py.allow_threads(|| {
        if row_bytes == 256 {
            alike::alike(data, similarity, t)
        } else {
            let n = data.len() / row_bytes;
            let mut adapted = vec![0u8; n * 256];
            for i in 0..n {
                adapted[i * 256..(i + 1) * 256]
                    .copy_from_slice(&encode::adapt_sparse_bytes(&data[i * row_bytes..(i + 1) * row_bytes]));
            }
            alike::alike(&adapted, similarity, t)
        }
    }))
}

#[pyfunction]
#[pyo3(signature = (data, least=115, near=5, threads=0))]
fn join_bytes(py: Python<'_>, data: &[u8], least: u32, near: u32, threads: usize) -> PyResult<Vec<(u32, u32, u32)>> {
    if !data.len().is_multiple_of(256) {
        return Err(PyValueError::new_err("data length must be a multiple of 256 bytes"));
    }
    let t = if threads == 0 {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8)
    } else {
        threads
    };
    Ok(py.allow_threads(|| join::join(data, least, near, t)))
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
    m.add_function(wrap_pyfunction!(alike_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(join_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(oph_sketch, m)?)?;
    m.add_function(wrap_pyfunction!(scan_code_clones, m)?)?;
    Ok(())
}
