//! Sub-second monorepo Type-1, Type-2, and Type-3 (AI-mutated) code clone detector
//! with drop-in `jscpd` CLI & SARIF / AI-agent reporter compatibility.

use crate::alike;
use crate::encode::{exact_shingle_jaccard, mix64, oph_bit_threshold, oph_shingles};
use crate::join;
use crate::par;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct CloneConfig {
    pub paths: Vec<String>,
    pub against: Option<String>,
    pub ignore: Vec<String>,
    pub include_generated: bool,
    pub min_lines: usize,
    pub min_tokens: usize,
    pub similarity: f64,
    /// Maximum allowed duplicated line percentage before exiting with code 1 (`None` = never fail).
    pub max_dup_percent: Option<f64>,
    pub reporters: Vec<String>,
    pub out_dir: Option<String>,
    pub threads: usize,
}

impl Default for CloneConfig {
    fn default() -> Self {
        Self {
            paths: vec![".".to_string()],
            against: None,
            ignore: Vec::new(),
            include_generated: false,
            min_lines: 8,
            min_tokens: 50,
            similarity: 0.70,
            max_dup_percent: None,
            reporters: vec!["console".to_string()],
            out_dir: None,
            threads: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct CloneMatch {
    pub file_a: String,
    pub start_line_a: u32,
    pub end_line_a: u32,
    pub file_b: String,
    pub start_line_b: u32,
    pub end_line_b: u32,
    pub lines: u32,
    pub similarity: f32,
}

#[derive(Clone, Debug)]
pub struct CloneReport {
    pub files_scanned: usize,
    pub total_lines: usize,
    pub total_tokens: usize,
    pub windows_indexed: usize,
    pub duplicated_lines: usize,
    pub duplication_percent: f64,
    pub lex_ms: f64,
    pub search_ms: f64,
    pub total_ms: f64,
    pub clones: Vec<CloneMatch>,
}

#[derive(Clone, Copy)]
struct Tok {
    /// Raw symbol hash (`0` if normalizable local identifier).
    raw: u64,
    /// Fixed structural hash for keywords, operators, literals, and call targets.
    fixed: u64,
    line: u32,
}

struct SourceFile {
    rel_path: String,
    total_lines: u32,
    tokens: Vec<Tok>,
}

#[derive(Clone, Copy)]
struct WinMeta {
    file_id: u32,
    tok_start: u32,
    tok_end: u32,
}

const CODE_EXTS: &[&str] = &[
    "rs", "ts", "tsx", "js", "jsx", "mjs", "cjs", "py", "go", "c", "cc", "cpp", "cxx", "h", "hpp",
    "java", "kt", "kts", "swift", "cs", "rb", "php", "zig", "scala", "lua", "sql", "sh", "bash",
];

const SKIP_DIRS: &[&str] = &[
    ".git", "node_modules", "target", "dist", "build", "out", "vendor", ".venv", "venv",
    "__pycache__", "__snapshots__", ".next", ".nuxt", ".turbo", "coverage", ".cache", ".idea", ".vscode",
];

/// Universal control-flow & structural keywords across C/Rust/TS/JS/Python/Go/Java/C#/Ruby/Swift.
fn keyword_id(ident: &[u8]) -> Option<u64> {
    let id: u64 = match ident {
        b"if" => 1, b"else" | b"elif" => 2, b"for" => 3, b"while" => 4, b"loop" => 5,
        b"match" | b"switch" => 6, b"case" => 7, b"default" => 8, b"return" => 9,
        b"break" => 10, b"continue" => 11, b"try" => 12, b"catch" | b"except" => 13,
        b"finally" => 14, b"throw" | b"raise" => 15, b"async" => 16, b"await" => 17,
        b"yield" => 18, b"fn" | b"def" | b"func" | b"function" => 19,
        b"struct" | b"class" | b"interface" | b"trait" => 20, b"enum" => 21,
        b"impl" | b"extends" | b"implements" => 22, b"type" | b"typedef" => 23,
        b"const" | b"final" | b"readonly" => 24, b"let" | b"var" | b"auto" => 25,
        b"static" => 26, b"pub" | b"public" | b"export" => 27, b"private" | b"protected" => 28,
        b"import" | b"use" | b"include" | b"require" => 29, b"from" => 30,
        b"new" => 31, b"delete" | b"drop" => 32, b"self" | b"this" | b"super" => 33,
        b"true" | b"True" => 34, b"false" | b"False" => 35,
        b"null" | b"None" | b"nil" | b"undefined" => 36,
        b"and" => 37, b"or" => 38, b"not" => 39, b"in" => 40, b"as" => 41,
        b"where" => 42, b"select" => 43, b"join" => 44, b"mut" => 45, b"ref" => 46,
        b"unsafe" => 47, b"defer" => 48, b"go" => 49, b"chan" => 50,
        _ => return None,
    };
    Some(0xA000_0000_0000_0000 | id)
}

#[inline]
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h = (h ^ (b as u64)).wrapping_mul(0x0100_0000_01b3);
    }
    h.max(1)
}

/// Grammar-free structural lexer: strips comments/whitespace, normalizes string/number literals,
/// preserves keywords, operators, and function/method call names, and marks local variables for
/// positional De Bruijn normalization.
fn lex_source(src: &[u8], ext: &str) -> (u32, Vec<Tok>) {
    let hash_comment = matches!(ext, "py" | "rb" | "sh" | "bash");
    let dash_comment = matches!(ext, "sql" | "lua");
    let mut toks = Vec::with_capacity(src.len() / 5 + 8);
    let mut line: u32 = 1;
    let mut i = 0usize;
    let n = src.len();
    let mut prev_was_member_access = false;

    while i < n {
        let b = src[i];
        if b == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comments: //, #, --
        if (b == b'/' && i + 1 < n && src[i + 1] == b'/')
            || (hash_comment && b == b'#')
            || (dash_comment && b == b'-' && i + 1 < n && src[i + 1] == b'-')
        {
            i += 1;
            while i < n && src[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comments: /* ... */
        if b == b'/' && i + 1 < n && src[i + 1] == b'*' {
            i += 2;
            while i + 1 < n && !(src[i] == b'*' && src[i + 1] == b'/') {
                if src[i] == b'\n' {
                    line += 1;
                }
                i += 1;
            }
            i = (i + 2).min(n);
            continue;
        }
        // Python triple-quoted docstrings / strings
        if (b == b'"' || b == b'\'') && i + 2 < n && src[i + 1] == b && src[i + 2] == b {
            let q = b;
            let start_line = line;
            i += 3;
            while i + 2 < n && !(src[i] == q && src[i + 1] == q && src[i + 2] == q) {
                if src[i] == b'\n' {
                    line += 1;
                }
                i += 1;
            }
            i = (i + 3).min(n);
            toks.push(Tok { raw: 0, fixed: 0xB000_0000_0000_0001, line: start_line });
            prev_was_member_access = false;
            continue;
        }
        // String / char / template literals
        if b == b'"' || b == b'\'' || b == b'`' {
            // Rust lifetimes ('a) vs char literals ('x')
            if b == b'\'' && ext == "rs" && i + 2 < n && src[i + 1].is_ascii_alphabetic() && src[i + 2] != b'\'' {
                i += 1;
                while i < n && (src[i].is_ascii_alphanumeric() || src[i] == b'_') {
                    i += 1;
                }
                continue;
            }
            let q = b;
            let start_line = line;
            i += 1;
            while i < n && src[i] != q {
                if src[i] == b'\\' && i + 1 < n {
                    if src[i + 1] == b'\n' {
                        line += 1;
                    }
                    i += 2;
                    continue;
                }
                if src[i] == b'\n' {
                    line += 1;
                    if q != b'`' {
                        break;
                    }
                }
                i += 1;
            }
            i = (i + 1).min(n);
            toks.push(Tok { raw: 0, fixed: 0xB000_0000_0000_0001, line: start_line });
            prev_was_member_access = false;
            continue;
        }
        // Numbers
        if b.is_ascii_digit() {
            let start = i;
            i += 1;
            while i < n && (src[i].is_ascii_alphanumeric() || src[i] == b'.' || src[i] == b'_') {
                i += 1;
            }
            let lit = &src[start..i];
            let fixed = if lit == b"0" {
                0xB000_0000_0000_0010
            } else if lit == b"1" {
                0xB000_0000_0000_0011
            } else {
                0xB000_0000_0000_0012
            };
            toks.push(Tok { raw: 0, fixed, line });
            prev_was_member_access = false;
            continue;
        }
        // Identifiers & keywords
        if b.is_ascii_alphabetic() || b == b'_' || b == b'$' {
            let start = i;
            i += 1;
            while i < n && (src[i].is_ascii_alphanumeric() || src[i] == b'_' || src[i] == b'$') {
                i += 1;
            }
            let ident = &src[start..i];
            if let Some(kw) = keyword_id(ident) {
                toks.push(Tok { raw: 0, fixed: kw, line });
                prev_was_member_access = false;
            } else {
                // Look ahead past spaces for `(` or `!(`, indicating a function/macro/method call
                let mut look = i;
                while look < n && (src[look] == b' ' || src[look] == b'\t') {
                    look += 1;
                }
                let is_call = (look < n && src[look] == b'(')
                    || (look + 1 < n && src[look] == b'!' && src[look + 1] == b'(');
                let sym = fnv1a(ident);
                if is_call || prev_was_member_access {
                    // Keep API / function / field name anchored so unrelated logic with same shape stays distinct
                    toks.push(Tok { raw: 0, fixed: 0xC000_0000_0000_0000 | (sym & 0x0FFF_FFFF_FFFF_FFFF), line });
                } else {
                    // Local variable / parameter -> De Bruijn positional normalization within window!
                    toks.push(Tok { raw: sym, fixed: 0, line });
                }
                prev_was_member_access = false;
            }
            continue;
        }
        // Two-char & one-char structural operators
        let two = if i + 1 < n { [b, src[i + 1]] } else { [b, 0] };
        let is_two = matches!(
            &two,
            b"==" | b"!=" | b"<=" | b">=" | b"&&" | b"||" | b"->" | b"=>" | b"::" | b"<<" | b">>"
                | b"+=" | b"-=" | b"*=" | b"/=" | b"??" | b"?." | b".."
        );
        if is_two {
            prev_was_member_access = matches!(&two, b"::" | b"->" | b"?.");
            let op_h = 0xD000_0000_0000_0000 | ((two[0] as u64) << 8) | (two[1] as u64);
            toks.push(Tok { raw: 0, fixed: op_h, line });
            i += 2;
        } else {
            prev_was_member_access = b == b'.';
            let op_h = 0xD000_0000_0000_0000 | (b as u64);
            toks.push(Tok { raw: 0, fixed: op_h, line });
            i += 1;
        }
    }
    (line, toks)
}

/// Converts a slice of `Tok` into sorted, deduplicated structural 2-gram + skip-gram shingles.
/// Uses shift-immune `$ID` canonicalization (plus local same-variable back-reference tags) so
/// Type-3 AI clones that insert new guard clauses in the middle never shift downstream variable IDs!
fn window_shingles(slice: &[Tok], out: &mut Vec<u64>) {
    let mut norm = Vec::with_capacity(slice.len());
    let mut last_vars = [0u64; 2];
    for t in slice {
        if t.fixed != 0 {
            norm.push(t.fixed);
        } else {
            let tag = if t.raw == last_vars[0] {
                0xE000_0000_0000_0001 // repeats immediate previous local variable
            } else if t.raw == last_vars[1] {
                0xE000_0000_0000_0002 // repeats 2-back local variable
            } else {
                0xE000_0000_0000_0000 // generic local variable / parameter
            };
            last_vars[1] = last_vars[0];
            last_vars[0] = t.raw;
            norm.push(tag);
        }
    }
    out.clear();
    out.reserve(norm.len() * 2);
    for (idx, w) in norm.windows(2).enumerate() {
        let g2 = mix64(w[0].wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ w[1]);
        out.push(g2 ^ ((idx as u64 / 24) & 3));
    }
    for w in norm.windows(3) {
        out.push(mix64(w[0].wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ w[2] ^ 0x55));
    }
    out.sort_unstable();
    out.dedup();
}

/// Returns true if a token window has enough structural diversity to represent executable code
/// rather than a repetitive literal/constant lookup table (e.g. hex arrays or Unicode tables).
#[inline]
fn is_informative_window(slice: &[Tok], unique_shingles: usize) -> bool {
    if unique_shingles < (slice.len() / 2).max(14) {
        return false;
    }
    if unique_shingles >= (slice.len() * 4 / 5) {
        return true;
    }
    // Medium-entropy window: keep if it contains non-case control-flow or function declaration keywords
    slice.iter().any(|t| {
        if (t.fixed & 0xF000_0000_0000_0000) != 0xA000_0000_0000_0000 {
            return false;
        }
        let kw = t.fixed & 0xFF;
        kw <= 22 && kw != 7 // exclude pure `case X: case Y:` fallthrough tables
    })
}

/// Detects standard machine-generated file banners (`@generated`, `Code generated ... DO NOT EDIT`,
/// `this file was generated by`, CPython Argument Clinic `[clinic start generated code]`) in the first 1024 bytes.
fn is_generated_header(bytes: &[u8]) -> bool {
    let head = &bytes[..bytes.len().min(1024)];
    let mut low = [0u8; 1024];
    let len = head.len();
    for i in 0..len {
        low[i] = head[i].to_ascii_lowercase();
    }
    let s = &low[..len];
    let contains = |needle: &[u8]| s.windows(needle.len()).any(|w| w == needle);
    contains(b"@generated")
        || contains(b"automatically generated by")
        || contains(b"auto-generated by")
        || contains(b"file was generated by")
        || contains(b"file is generated by")
        || contains(b"with gencodec.py")
        || contains(b"[clinic start generated code]")
        || (contains(b"do not edit") && contains(b"generated"))
}

fn collect_files(roots: &[String], extra_ignore: &[String]) -> Vec<(PathBuf, String)> {
    let mut files = Vec::new();
    let mut seen = HashSet::new();
    let clean_ignores: Vec<String> = extra_ignore
        .iter()
        .map(|p| p.trim().trim_matches('*').trim_matches('/').to_string())
        .filter(|p| !p.is_empty())
        .collect();
    let is_ignored_rel = |rel: &Path, name: &str| -> bool {
        clean_ignores.iter().any(|ig| {
            if ig.contains('/') {
                rel.to_string_lossy().replace('\\', "/").contains(ig.as_str())
            } else {
                name == ig || rel.components().any(|c| c.as_os_str().to_str() == Some(ig.as_str()))
            }
        })
    };

    for root_str in roots {
        let root = Path::new(root_str);
        if root.is_file() {
            if is_code_file(root) {
                let rel = root.to_string_lossy().into_owned();
                let fname = root.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if !is_ignored_rel(root, fname) && seen.insert(rel.clone()) {
                    files.push((root.to_path_buf(), rel));
                }
            }
            continue;
        }
        let mut stack = vec![root.to_path_buf()];
        let (mut any_depth_ignores, root_only_ignores) = load_gitignore_rules(root);
        for &d in SKIP_DIRS {
            any_depth_ignores.insert(d.to_string());
        }
        for ig in &clean_ignores {
            if !ig.contains('/') {
                any_depth_ignores.insert(ig.clone());
            }
        }
        while let Some(dir) = stack.pop() {
            let is_root_dir = dir == root;
            let Ok(entries) = fs::read_dir(&dir) else { continue };
            let mut local_entries: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            local_entries.sort();
            for path in local_entries {
                let Some(name) = path.file_name().and_then(|s| s.to_str()) else { continue };
                if name.starts_with('.') && name != "." && name != ".." {
                    continue;
                }
                if any_depth_ignores.contains(name) || (is_root_dir && root_only_ignores.contains(name)) {
                    continue;
                }
                let rel = path.strip_prefix(root).unwrap_or(&path);
                if is_ignored_rel(rel, name) {
                    continue;
                }
                if path.is_dir() {
                    stack.push(path);
                } else if path.is_file() && is_code_file(&path) {
                    let disp = if roots.len() == 1 && root_str == "." {
                        rel.to_string_lossy().into_owned()
                    } else {
                        path.to_string_lossy().into_owned()
                    };
                    if seen.insert(disp.clone()) {
                        files.push((path, disp));
                    }
                }
            }
        }
    }
    files.sort_by(|a, b| a.1.cmp(&b.1));
    files
}

fn load_gitignore_rules(root: &Path) -> (HashSet<String>, HashSet<String>) {
    let mut any_depth = HashSet::new();
    let mut root_only = HashSet::new();
    let Ok(txt) = fs::read_to_string(root.join(".gitignore")) else {
        return (any_depth, root_only);
    };
    for line in txt.lines() {
        let raw = line.trim();
        if raw.is_empty() || raw.starts_with('#') || raw.starts_with('!') || raw.contains('*') {
            continue;
        }
        let anchored = raw.starts_with('/');
        let t = raw.trim_matches('/');
        if !t.is_empty() && !t.contains('/') {
            if anchored {
                root_only.insert(t.to_string());
            } else {
                any_depth.insert(t.to_string());
            }
        }
    }
    (any_depth, root_only)
}

fn is_code_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else { return false };
    if name.ends_with(".min.js") || name.ends_with(".min.css") || name.ends_with(".d.ts") || name.ends_with(".lock") {
        return false;
    }
    let Some(ext) = path.extension().and_then(|s| s.to_str()) else { return false };
    let lower = ext.to_ascii_lowercase();
    if !CODE_EXTS.contains(&lower.as_str()) {
        return false;
    }
    fs::metadata(path).map_or(false, |m| m.len() > 0 && m.len() <= 4 * 1024 * 1024)
}

/// Scans source files and returns all verified Type-1, Type-2, and Type-3 code clones.
pub fn scan_clones(cfg: &CloneConfig) -> CloneReport {
    let t0 = Instant::now();
    let threads = if cfg.threads == 0 {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8)
    } else {
        cfg.threads
    };
    let win_toks = cfg.min_tokens.clamp(16, 512);
    let step_toks = (win_toks / 4).max(4);
    let min_lines = cfg.min_lines.max(3) as u32;
    let sim_thresh = cfg.similarity.clamp(0.35, 1.0);

    let include_gen = cfg.include_generated;
    let file_list = collect_files(&cfg.paths, &cfg.ignore);
    let parsed: Vec<Option<SourceFile>> = par::jobs(file_list.len(), threads, || (), |_, idx| {
        let (ref path, ref rel) = file_list[idx];
        let bytes = fs::read(path).ok()?;
        if !include_gen && is_generated_header(&bytes) {
            return None;
        }
        let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        let (lines, tokens) = lex_source(&bytes, &ext);
        Some(SourceFile { rel_path: rel.clone(), total_lines: lines, tokens })
    });

    let mut files: Vec<SourceFile> = parsed.into_iter().flatten().collect();
    let primary_file_count = files.len();
    let total_lines: usize = files.iter().map(|f| f.total_lines as usize).sum();
    let total_tokens: usize = files.iter().map(|f| f.tokens.len()).sum();

    // Optional `--against <DIR>` corpus appended after primary files for bipartite PR-diff checks
    if let Some(ref base_dir) = cfg.against {
        let base_list = collect_files(&[base_dir.clone()], &cfg.ignore);
        let primary_paths: HashSet<String> = files.iter().map(|f| f.rel_path.clone()).collect();
        let base_parsed: Vec<Option<SourceFile>> = par::jobs(base_list.len(), threads, || (), |_, idx| {
            let (ref path, ref rel) = base_list[idx];
            if primary_paths.contains(rel) {
                return None;
            }
            let bytes = fs::read(path).ok()?;
            if !include_gen && is_generated_header(&bytes) {
                return None;
            }
            let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
            let (lines, tokens) = lex_source(&bytes, &ext);
            Some(SourceFile { rel_path: rel.clone(), total_lines: lines, tokens })
        });
        files.extend(base_parsed.into_iter().flatten());
    }

    let mut cand_metas: Vec<WinMeta> = Vec::new();
    let mut cand_primary_count = 0usize;
    for (fid, f) in files.iter().enumerate() {
        if f.tokens.len() < win_toks {
            if fid + 1 == primary_file_count {
                cand_primary_count = cand_metas.len();
            }
            continue;
        }
        let mut s = 0usize;
        while s + win_toks <= f.tokens.len() {
            let e = s + win_toks;
            cand_metas.push(WinMeta {
                file_id: fid as u32,
                tok_start: s as u32,
                tok_end: e as u32,
            });
            if e == f.tokens.len() {
                break;
            }
            s = (s + step_toks).min(f.tokens.len() - win_toks);
        }
        if fid + 1 == primary_file_count {
            cand_primary_count = cand_metas.len();
        }
    }
    if primary_file_count == 0 {
        cand_primary_count = 0;
    }

    // Encode informative code windows into 256-byte OPH-2048 rows in parallel, filtering pure data tables
    let encoded: Vec<Option<[u8; 256]>> = par::jobs(
        cand_metas.len(),
        threads,
        || Vec::with_capacity(win_toks * 2),
        |sh, idx| {
            let m = &cand_metas[idx];
            let slice = &files[m.file_id as usize].tokens[m.tok_start as usize..m.tok_end as usize];
            window_shingles(slice, sh);
            if !is_informative_window(slice, sh.len()) {
                return None;
            }
            Some(oph_shingles(sh))
        },
    );

    let mut metas: Vec<WinMeta> = Vec::with_capacity(cand_metas.len());
    let mut fp_bytes: Vec<u8> = Vec::with_capacity(cand_metas.len() * 256);
    let mut primary_win_count = 0usize;
    for (idx, maybe_row) in encoded.into_iter().enumerate() {
        if let Some(row) = maybe_row {
            metas.push(cand_metas[idx]);
            fp_bytes.extend_from_slice(&row);
        }
        if idx + 1 == cand_primary_count {
            primary_win_count = metas.len();
        }
    }
    if cand_primary_count == 0 {
        primary_win_count = 0;
    }
    let lex_ms = t0.elapsed().as_secs_f64() * 1e3;

    // Similarity join (`join` for full self-scan, `alike::cross` for `--against` PR mode)
    let t_search = Instant::now();
    // Window-level threshold is slightly permissive so merged multi-window Type-3 spans aren't fragmented;
    // every coalesced span is then strictly verified against `sim_thresh` on exact structural shingles!
    let win_target_j = (sim_thresh * 0.85).clamp(0.40, 0.96);
    let bit_j = oph_bit_threshold(win_target_j);

    let raw_win_pairs: Vec<(u32, u32)> = if cfg.against.is_some() {
        if primary_win_count == 0 || primary_win_count >= metas.len() {
            Vec::new()
        } else {
            let (q, c) = fp_bytes.split_at(primary_win_count * 256);
            alike::cross(q, c, bit_j, threads)
                .into_iter()
                .map(|(qi, ci, _)| (qi, primary_win_count as u32 + ci))
                .collect()
        }
    } else if metas.len() >= 2 {
        let least_bits = ((256.0 * bit_j) / (1.0 + bit_j)).round().clamp(24.0, 126.0) as u32;
        join::join(&fp_bytes, least_bits, 4, threads)
            .into_iter()
            .map(|(a, b, _)| (a, b))
            .collect()
    } else {
        Vec::new()
    };
    let search_ms = t_search.elapsed().as_secs_f64() * 1e3;

    // Filter massive K-file boilerplate cliques in O(1) using flat L2-resident arrays (zero HashMap/Vec allocs),
    // allowing each target window `wb` to match up to 4 distinct source files while preserving 100% of duplicated lines.
    let mut win_claims = vec![0u8; metas.len()];
    let mut last_src_file = vec![u32::MAX; metas.len()];
    let mut edges: Vec<(u64, u32, u32)> = Vec::with_capacity(raw_win_pairs.len().min(metas.len() * 4));

    for (wa, wb) in raw_win_pairs {
        let (ma, mb) = (&metas[wa as usize], &metas[wb as usize]);
        if ma.file_id == mb.file_id && ma.tok_end + (win_toks as u32 / 2) > mb.tok_start {
            continue;
        }
        let wbu = wb as usize;
        if last_src_file[wbu] != ma.file_id {
            if win_claims[wbu] >= 4 {
                continue;
            }
            win_claims[wbu] += 1;
            last_src_file[wbu] = ma.file_id;
        }
        let pair_key = ((ma.file_id as u64) << 32) | (mb.file_id as u64);
        edges.push((pair_key, wa, wb));
    }
    edges.sort_unstable();

    let region_div = (win_toks as u32 / 2).max(8);
    let mut target_claims: HashMap<(u32, u32), u16> = HashMap::new();
    let mut candidate_spans: Vec<(u32, u32, u32, u32, u32, u32)> = Vec::new(); // (fa, t0a, t1a, fb, t0b, t1b)
    let gap_toks = (step_toks * 2) as u32;
    let mut active: Vec<(u32, u32, u32, u32, u32, u32)> = Vec::with_capacity(24);
    let mut local_spans: Vec<(u32, u32, u32, u32)> = Vec::new();

    for group in edges.chunk_by(|a, b| a.0 == b.0) {
        let pair_key = group[0].0;
        let fa = (pair_key >> 32) as u32;
        let fb = pair_key as u32;
        active.clear();
        local_spans.clear();

        for &(_, wa, wb) in group {
            let (ma, mb) = (&metas[wa as usize], &metas[wb as usize]);
            // Flush active chains that can no longer be extended by monotonic `wa`
            let mut k = 0;
            while k < active.len() {
                if wa > active[k].0 + 4 {
                    let (_, _, t0a, t1a, t0b, t1b) = active.swap_remove(k);
                    local_spans.push((t0a, t1a, t0b, t1b));
                } else {
                    k += 1;
                }
            }
            // Try to extend the best compatible diagonal chain with proportional advance on both sides
            let mut matched = false;
            for ch in &mut active {
                if wa >= ch.0 && wb >= ch.1 {
                    let da = wa - ch.0;
                    let db = wb - ch.1;
                    if da <= 4
                        && db <= 4
                        && (da > 0 || db > 0)
                        && da.abs_diff(db) <= 2
                        && ma.tok_start <= ch.3 + gap_toks
                        && mb.tok_start <= ch.5 + gap_toks
                    {
                        ch.0 = wa;
                        ch.1 = wb;
                        ch.3 = ch.3.max(ma.tok_end);
                        ch.5 = ch.5.max(mb.tok_end);
                        matched = true;
                        break;
                    }
                }
            }
            if !matched && active.len() < 24 {
                active.push((wa, wb, ma.tok_start, ma.tok_end, mb.tok_start, mb.tok_end));
            }
        }
        for &(_, _, t0a, t1a, t0b, t1b) in &active {
            local_spans.push((t0a, t1a, t0b, t1b));
        }
        // Cap pathological repetitive file pairs to top 48 longest spans
        if local_spans.len() > 48 {
            local_spans.sort_unstable_by_key(|&(t0a, t1a, t0b, t1b)| std::cmp::Reverse((t1a - t0a).min(t1b - t0b)));
            local_spans.truncate(48);
        }
        for &(t0a, t1a, t0b, t1b) in &local_spans {
            let bucket_b = t0b / region_div;
            let claims = target_claims.entry((fb, bucket_b)).or_insert(0);
            if *claims < 3 {
                *claims += 1;
                candidate_spans.push((fa, t0a, t1a, fb, t0b, t1b));
            }
        }
    }

    struct RawClone {
        fa: u32,
        fb: u32,
        start_la: u32,
        end_la: u32,
        start_lb: u32,
        end_lb: u32,
        lines: u32,
        sim: f32,
    }

    // Verify exact structural Jaccard across all candidate spans in parallel
    let verified: Vec<Option<RawClone>> = par::jobs(
        candidate_spans.len(),
        threads,
        || (Vec::new(), Vec::new()),
        |(sh_a, sh_b), idx| {
            let (fa, t0a, t1a, fb, t0b, t1b) = candidate_spans[idx];
            if fa == fb && t0a.max(t0b) < t1a.min(t1b) {
                return None;
            }
            let file_a = &files[fa as usize];
            let file_b = &files[fb as usize];
            let start_la = file_a.tokens[t0a as usize].line;
            let end_la = file_a.tokens[(t1a as usize) - 1].line;
            let start_lb = file_b.tokens[t0b as usize].line;
            let end_lb = file_b.tokens[(t1b as usize) - 1].line;
            let lines_a = end_la.saturating_sub(start_la) + 1;
            let lines_b = end_lb.saturating_sub(start_lb) + 1;
            let span_lines = lines_a.min(lines_b);
            if span_lines < min_lines || lines_a > lines_b * 2 + 8 || lines_b > lines_a * 2 + 8 {
                return None;
            }
            window_shingles(&file_a.tokens[t0a as usize..t1a as usize], sh_a);
            window_shingles(&file_b.tokens[t0b as usize..t1b as usize], sh_b);
            let sim = exact_shingle_jaccard(sh_a, sh_b);
            if (sim as f64) >= sim_thresh - 1e-6 {
                Some(RawClone {
                    fa,
                    fb,
                    start_la,
                    end_la,
                    start_lb,
                    end_lb,
                    lines: span_lines,
                    sim,
                })
            } else {
                None
            }
        },
    );

    let mut raw_clones: Vec<RawClone> = verified.into_iter().flatten().collect();

    // Sort longest & strongest clones first, suppressing overlapping sub-spans in O(1) per file-pair
    raw_clones.sort_by(|a, b| {
        b.lines
            .cmp(&a.lines)
            .then_with(|| b.sim.total_cmp(&a.sim))
            .then_with(|| a.fa.cmp(&b.fa))
            .then_with(|| a.start_la.cmp(&b.start_la))
    });

    let mut kept_by_pair: HashMap<(u32, u32), Vec<(u32, u32, u32, u32)>> = HashMap::new();
    let mut intervals_by_file: Vec<Vec<(u32, u32)>> = vec![Vec::new(); primary_file_count];
    let mut clones: Vec<CloneMatch> = Vec::new();

    for cand in raw_clones {
        let entry = kept_by_pair.entry((cand.fa, cand.fb)).or_default();
        let subsumed = entry.iter().any(|&(sa, ea, sb, eb)| {
            let ov_a = overlap_ratio(cand.start_la, cand.end_la, sa, ea);
            let ov_b = overlap_ratio(cand.start_lb, cand.end_lb, sb, eb);
            (ov_a >= 0.55 && ov_b >= 0.55) || ov_a >= 0.80 || ov_b >= 0.80
        });
        if !subsumed {
            entry.push((cand.start_la, cand.end_la, cand.start_lb, cand.end_lb));
            if (cand.fa as usize) < primary_file_count {
                intervals_by_file[cand.fa as usize].push((cand.start_la, cand.end_la));
            }
            if cfg.against.is_none() && (cand.fb as usize) < primary_file_count {
                intervals_by_file[cand.fb as usize].push((cand.start_lb, cand.end_lb));
            }
            clones.push(CloneMatch {
                file_a: files[cand.fa as usize].rel_path.clone(),
                start_line_a: cand.start_la,
                end_line_a: cand.end_la,
                file_b: files[cand.fb as usize].rel_path.clone(),
                start_line_b: cand.start_lb,
                end_line_b: cand.end_lb,
                lines: cand.lines,
                similarity: cand.sim,
            });
        }
    }

    // Count unique duplicated lines via fast per-file interval union
    let mut duplicated_lines = 0usize;
    for ivs in &mut intervals_by_file {
        if ivs.is_empty() {
            continue;
        }
        ivs.sort_unstable();
        let (mut cur_s, mut cur_e) = ivs[0];
        for &(s, e) in &ivs[1..] {
            if s <= cur_e + 1 {
                cur_e = cur_e.max(e);
            } else {
                duplicated_lines += (cur_e - cur_s + 1) as usize;
                cur_s = s;
                cur_e = e;
            }
        }
        duplicated_lines += (cur_e - cur_s + 1) as usize;
    }
    let duplication_percent = if total_lines > 0 {
        100.0 * (duplicated_lines as f64) / (total_lines as f64)
    } else {
        0.0
    };

    CloneReport {
        files_scanned: primary_file_count,
        total_lines,
        total_tokens,
        windows_indexed: metas.len(),
        duplicated_lines,
        duplication_percent,
        lex_ms,
        search_ms,
        total_ms: t0.elapsed().as_secs_f64() * 1e3,
        clones,
    }
}

fn overlap_ratio(a0: u32, a1: u32, b0: u32, b1: u32) -> f64 {
    let lo = a0.max(b0);
    let hi = a1.min(b1);
    if hi < lo {
        0.0
    } else {
        (hi - lo + 1) as f64 / (a1 - a0 + 1).max(1) as f64
    }
}

fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

pub fn format_sarif(rep: &CloneReport) -> String {
    let mut results = String::new();
    for (idx, c) in rep.clones.iter().enumerate() {
        if idx > 0 {
            results.push(',');
        }
        let msg = format!(
            "{:.0}% structural code clone ({} lines) of {}:{}-{}",
            c.similarity * 100.0,
            c.lines,
            json_esc(&c.file_b),
            c.start_line_b,
            c.end_line_b
        );
        results.push_str(&format!(
            "{{\"ruleId\":\"fastscan/code-clone\",\"level\":\"warning\",\"message\":{{\"text\":\"{}\"}},\"locations\":[{{\"physicalLocation\":{{\"artifactLocation\":{{\"uri\":\"{}\"}},\"region\":{{\"startLine\":{},\"endLine\":{}}}}}}}],\"relatedLocations\":[{{\"id\":1,\"physicalLocation\":{{\"artifactLocation\":{{\"uri\":\"{}\"}},\"region\":{{\"startLine\":{},\"endLine\":{}}}}}}}]}}",
            msg,
            json_esc(&c.file_a),
            c.start_line_a,
            c.end_line_a,
            json_esc(&c.file_b),
            c.start_line_b,
            c.end_line_b
        ));
    }
    format!(
        "{{\"version\":\"2.1.0\",\"$schema\":\"https://json.schemastore.org/sarif-2.1.0.json\",\"runs\":[{{\"tool\":{{\"driver\":{{\"name\":\"fastscan\",\"version\":\"{}\",\"informationUri\":\"https://github.com/crimeacs/fastscan\",\"rules\":[{{\"id\":\"fastscan/code-clone\",\"shortDescription\":{{\"text\":\"Near-duplicate or AI-reimplemented code block\"}}}}]}}}},\"results\":[{}]}}]}}\n",
        env!("CARGO_PKG_VERSION"),
        results
    )
}

pub fn format_json(rep: &CloneReport) -> String {
    let mut items = String::new();
    for (idx, c) in rep.clones.iter().enumerate() {
        if idx > 0 {
            items.push(',');
        }
        items.push_str(&format!(
            "{{\"fileA\":\"{}\",\"startLineA\":{},\"endLineA\":{},\"fileB\":\"{}\",\"startLineB\":{},\"endLineB\":{},\"lines\":{},\"similarity\":{:.4}}}",
            json_esc(&c.file_a),
            c.start_line_a,
            c.end_line_a,
            json_esc(&c.file_b),
            c.start_line_b,
            c.end_line_b,
            c.lines,
            c.similarity
        ));
    }
    format!(
        "{{\"statistics\":{{\"files\":{},\"totalLines\":{},\"totalTokens\":{},\"windows\":{},\"clones\":{},\"duplicatedLines\":{},\"percentage\":{:.2},\"lexMs\":{:.2},\"searchMs\":{:.2},\"totalMs\":{:.2}}},\"duplicates\":[{}]}}\n",
        rep.files_scanned,
        rep.total_lines,
        rep.total_tokens,
        rep.windows_indexed,
        rep.clones.len(),
        rep.duplicated_lines,
        rep.duplication_percent,
        rep.lex_ms,
        rep.search_ms,
        rep.total_ms,
        items
    )
}

/// Parses CLI arguments for `fastscan clones ...` or drop-in `fastscan jscpd ...` and runs the scan.
pub fn run_cli(args: &[String], jscpd_mode: bool) {
    let mut cfg = CloneConfig::default();
    if jscpd_mode {
        cfg.min_lines = 5;
        cfg.min_tokens = 50;
    }
    let mut pos_paths = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-l" | "--min-lines" if i + 1 < args.len() => {
                cfg.min_lines = args[i + 1].parse().expect("--min-lines number");
                i += 2;
            }
            "-k" | "--min-tokens" if i + 1 < args.len() => {
                cfg.min_tokens = args[i + 1].parse().expect("--min-tokens number");
                i += 2;
            }
            "-s" | "--similarity" if i + 1 < args.len() => {
                cfg.similarity = args[i + 1].parse().expect("--similarity float in 0..1");
                i += 2;
            }
            "--exact" => {
                cfg.similarity = 0.96;
                i += 1;
            }
            "-t" | "--threshold" if i + 1 < args.len() => {
                cfg.max_dup_percent = Some(args[i + 1].parse().expect("--threshold percent"));
                i += 2;
            }
            "-r" | "--reporters" if i + 1 < args.len() => {
                cfg.reporters = args[i + 1].split(',').map(|s| s.trim().to_ascii_lowercase()).collect();
                i += 2;
            }
            "-o" | "--output" if i + 1 < args.len() => {
                cfg.out_dir = Some(args[i + 1].clone());
                i += 2;
            }
            "--against" if i + 1 < args.len() => {
                cfg.against = Some(args[i + 1].clone());
                i += 2;
            }
            "-i" | "--ignore" if i + 1 < args.len() => {
                cfg.ignore.extend(args[i + 1].split(',').map(|s| s.trim().to_string()));
                i += 2;
            }
            "--include-generated" => {
                cfg.include_generated = true;
                i += 1;
            }
            "-j" | "--threads" if i + 1 < args.len() => {
                cfg.threads = args[i + 1].parse().expect("--threads number");
                i += 2;
            }
            flag if flag.starts_with('-') => {
                // Ignore unknown jscpd compatibility flags gracefully (e.g. --gitignore, --silent)
                if flag == "--silent" {
                    cfg.reporters = vec!["none".to_string()];
                }
                i += 1;
            }
            path => {
                pos_paths.push(path.to_string());
                i += 1;
            }
        }
    }
    if !pos_paths.is_empty() {
        cfg.paths = pos_paths;
    }

    let rep = scan_clones(&cfg);
    if let Some(ref dir) = cfg.out_dir {
        let _ = fs::create_dir_all(dir);
    }

    for r in &cfg.reporters {
        match r.as_str() {
            "none" => {}
            "ai" => {
                for c in &rep.clones {
                    println!(
                        "CLONE {:.0}% {}:{}..{} == {}:{}..{} ({} lines)",
                        c.similarity * 100.0,
                        c.file_a,
                        c.start_line_a,
                        c.end_line_a,
                        c.file_b,
                        c.start_line_b,
                        c.end_line_b,
                        c.lines
                    );
                }
                println!(
                    "SUMMARY files={} lines={} clones={} dup_lines={} ({:.2}%) time_ms={:.1}",
                    rep.files_scanned,
                    rep.total_lines,
                    rep.clones.len(),
                    rep.duplicated_lines,
                    rep.duplication_percent,
                    rep.total_ms
                );
            }
            "json" => {
                let payload = format_json(&rep);
                if let Some(ref dir) = cfg.out_dir {
                    fs::write(format!("{dir}/jscpd-report.json"), payload).expect("write json report");
                } else {
                    print!("{payload}");
                }
            }
            "sarif" => {
                let payload = format_sarif(&rep);
                if let Some(ref dir) = cfg.out_dir {
                    fs::write(format!("{dir}/fastscan-clones.sarif"), payload).expect("write sarif report");
                } else {
                    print!("{payload}");
                }
            }
            _ => {
                for c in rep.clones.iter().take(50) {
                    println!(
                        "  {:>3.0}%  {:>4} lines  {}:{}-{}  <->  {}:{}-{}",
                        c.similarity * 100.0,
                        c.lines,
                        c.file_a,
                        c.start_line_a,
                        c.end_line_a,
                        c.file_b,
                        c.start_line_b,
                        c.end_line_b
                    );
                }
                if rep.clones.len() > 50 {
                    println!("  ... and {} more clone pairs (use --reporters json or ai for full list)", rep.clones.len() - 50);
                }
                let mut out = std::io::stdout();
                let _ = writeln!(
                    out,
                    "Scanned {} files ({} lines, {} tokens, {} windows) in {:.1} ms (lex {:.1} ms, join {:.1} ms): {} clones, {} duplicated lines ({:.2}%)",
                    rep.files_scanned,
                    rep.total_lines,
                    rep.total_tokens,
                    rep.windows_indexed,
                    rep.total_ms,
                    rep.lex_ms,
                    rep.search_ms,
                    rep.clones.len(),
                    rep.duplicated_lines,
                    rep.duplication_percent
                );
            }
        }
    }

    if let Some(limit) = cfg.max_dup_percent {
        if rep.duplication_percent > limit {
            eprintln!(
                "fastscan: duplication {:.2}% exceeds threshold {:.2}%",
                rep.duplication_percent, limit
            );
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_type2_renamed_and_type3_mutated_ai_clones() {
        let tmp = std::env::temp_dir().join(format!("fastscan_clones_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let file_a = r#"
pub fn verify_hmac_signature(secret_key: &[u8], payload: &[u8], expected_hex: &str) -> Result<bool, String> {
    if secret_key.is_empty() || payload.is_empty() {
        return Err("missing key or payload".to_string());
    }
    let mut acc: u64 = 0xcbf29ce484222325;
    for &byte in secret_key {
        acc = (acc ^ (byte as u64)).wrapping_mul(0x100000001b3);
    }
    for &byte in payload {
        acc = (acc ^ (byte as u64)).wrapping_mul(0x100000001b3);
        acc = acc.rotate_left(13) ^ 0x9e3779b97f4a7c15;
    }
    let computed = format!("{:016x}", acc);
    if computed.len() != expected_hex.len() {
        return Ok(false);
    }
    let mut diff = 0u8;
    for (a, b) in computed.bytes().zip(expected_hex.bytes()) {
        diff |= a ^ b;
    }
    Ok(diff == 0)
}
"#;

        // AI-reimplemented Type-3 clone: all variables renamed, extra log/guard inserted in the middle!
        let file_b = r#"
pub fn check_webhook_digest(signing_secret: &[u8], body_bytes: &[u8], header_sig: &str) -> Result<bool, String> {
    if signing_secret.is_empty() || body_bytes.is_empty() {
        return Err("invalid webhook input".to_string());
    }
    let mut state: u64 = 0xcbf29ce484222325;
    for &k in signing_secret {
        state = (state ^ (k as u64)).wrapping_mul(0x100000001b3);
    }
    // Extra AI-added guard in the middle of the function (breaks Rabin-Karp rolling hashes!)
    if header_sig.is_empty() {
        return Ok(false);
    }
    for &b in body_bytes {
        state = (state ^ (b as u64)).wrapping_mul(0x100000001b3);
        state = state.rotate_left(13) ^ 0x9e3779b97f4a7c15;
    }
    let digest = format!("{:016x}", state);
    if digest.len() != header_sig.len() {
        return Ok(false);
    }
    let mut mismatch = 0u8;
    for (x, y) in digest.bytes().zip(header_sig.bytes()) {
        mismatch |= x ^ y;
    }
    Ok(mismatch == 0)
}
"#;

        fs::write(tmp.join("auth.rs"), file_a).unwrap();
        fs::write(tmp.join("webhook.rs"), file_b).unwrap();

        let cfg = CloneConfig {
            paths: vec![tmp.to_string_lossy().into_owned()],
            min_lines: 6,
            min_tokens: 36,
            similarity: 0.55,
            threads: 2,
            ..Default::default()
        };
        let rep = scan_clones(&cfg);
        let _ = fs::remove_dir_all(&tmp);
        assert!(!rep.clones.is_empty(), "expected Type-3 AI clone match, got 0 clones");
        assert!(rep.clones[0].lines >= 15);
    }
}
