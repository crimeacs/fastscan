//! Finds blocks of code that repeat, also with other names (type 2) and with changed lines (type 3).

use crate::alike;
use crate::cli::{self, Args, OrFail};
use crate::encode::{exact_shingle_jaccard, mix64, oph_bit_threshold, oph_shingles};
use crate::ignore::Rules;
use crate::join;
use crate::json::{self, Field, escape as json_esc};
use crate::par;
use crate::simd;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct CloneConfig {
    pub paths: Vec<String>,
    pub against: Option<String>,
    /// Patterns of files and folders to leave out, as in `.gitignore`, at any depth.
    pub ignore: Vec<String>,
    /// Report only clones that involve one of these files, if there are any.
    pub only: Vec<String>,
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
            only: Vec::new(),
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

/// Windows of one file that are at least this far apart are compared.
const NEAR: u32 = 4;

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
    let shell = matches!(ext, "sh" | "bash");
    let hash_comment = matches!(ext, "py" | "rb" | "php") || shell;
    let dash_comment = matches!(ext, "sql" | "lua");
    // Elsewhere, two slashes are a division or part of a path, and `/*` is part of a shell pattern.
    let slash_comment = !(matches!(ext, "py" | "rb") || shell || dash_comment);
    let block_comment = slash_comment || ext == "sql";
    let triple_quotes = matches!(ext, "py" | "java" | "kt" | "kts" | "swift" | "cs" | "scala");
    let long_strings = matches!(ext, "rs" | "php" | "rb") || shell;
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
        let next = src.get(i + 1).copied().unwrap_or(0);
        // `$#` and `${#name}` in a shell, and attributes `#[...]` in PHP, are no comments.
        let hash = hash_comment && b == b'#' && (!shell || i == 0 || matches!(src[i - 1], b' ' | b'\t' | b'\n' | b';' | b'(')) && !(ext == "php" && next == b'[');
        let long_dash = ext == "lua" && src[i..].starts_with(b"--[[");
        if (slash_comment && b == b'/' && next == b'/') || hash || (dash_comment && !long_dash && b == b'-' && next == b'-') {
            i += 1;
            while i < n && src[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comments, which may be nested in Rust, Swift, Kotlin and Scala
        if long_dash || (block_comment && b == b'/' && next == b'*') {
            let (open, close): (&[u8], &[u8]) = if long_dash { (b"--[[", b"]]") } else { (b"/*", b"*/") };
            let nested = matches!(ext, "rs" | "swift" | "kt" | "kts" | "scala");
            let mut depth = 1;
            i += open.len();
            while i < n && depth > 0 {
                if src[i..].starts_with(close) {
                    depth -= 1;
                    i += close.len();
                } else if nested && src[i..].starts_with(open) {
                    depth += 1;
                    i += open.len();
                } else {
                    line += (src[i] == b'\n') as u32;
                    i += 1;
                }
            }
            continue;
        }
        // Raw strings of Rust, in which quotes need no escape
        if ext == "rs" && (b == b'r' || (b == b'b' && next == b'r')) && (i == 0 || !(src[i - 1].is_ascii_alphanumeric() || src[i - 1] == b'_')) {
            let first = i + 1 + (b == b'b') as usize;
            let hashes = src[first..].iter().take_while(|&&b| b == b'#').count();
            if src.get(first + hashes) == Some(&b'"') {
                let start_line = line;
                i = first + hashes + 1;
                while i < n && !(src[i] == b'"' && src[i + 1..].iter().take(hashes).filter(|&&b| b == b'#').count() == hashes) {
                    line += (src[i] == b'\n') as u32;
                    i += 1;
                }
                i = (i + 1 + hashes).min(n);
                toks.push(Tok { raw: 0, fixed: 0xB000_0000_0000_0001, line: start_line });
                prev_was_member_access = false;
                continue;
            }
        }
        // Triple-quoted strings
        if triple_quotes && (b == b'"' || b == b'\'') && i + 2 < n && src[i + 1] == b && src[i + 2] == b {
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
                // Single quotes in a shell and backticks in Go have no escapes.
                let plain = (shell && q == b'\'') || (ext == "go" && q == b'`');
                if src[i] == b'\\' && i + 1 < n && !plain {
                    if src[i + 1] == b'\n' {
                        line += 1;
                    }
                    i += 2;
                    continue;
                }
                if src[i] == b'\n' {
                    line += 1;
                    if q != b'`' && !long_strings {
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
            // C and C++ separate digits by quotes.
            let quotes = matches!(ext, "c" | "cc" | "cpp" | "cxx" | "h" | "hpp");
            while i < n && (src[i].is_ascii_alphanumeric() || src[i] == b'.' || src[i] == b'_' || (quotes && src[i] == b'\'' && src.get(i + 1).is_some_and(u8::is_ascii_alphanumeric))) {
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
    let norm = normalized(slice);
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

/// Tokens with all names of variables made equal, but for whether one repeats one of the last two.
fn normalized(slice: &[Tok]) -> Vec<u64> {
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
    norm
}

/// Earlier places that a window is paired with at most. More pairs of text that is everywhere say little.
const SOURCES: usize = 4;
/// Shared bits, of 128, from which `link_common_windows` takes windows for the same text.
const SAME: u32 = 100;

/// Pairs each window that resembles `SOURCES` earlier ones with those, and clears its row. Otherwise a
/// long table, or a block that is in thousands of files, would give millions of pairs.
fn link_common_windows(rows: &mut [u8], metas: &[WinMeta]) -> Vec<(u32, u32)> {
    const NONE: u32 = u32::MAX;
    // Each table groups rows by 6 of their 128 set bits, which are often equal in similar rows.
    const PLACES: [[usize; 6]; 4] = [[0, 41, 83, 125, 167, 209], [9, 51, 93, 135, 177, 219], [18, 60, 102, 144, 186, 228], [27, 69, 111, 153, 195, 237]];
    let size = metas.len().next_power_of_two();
    let mut tables = vec![[NONE; SOURCES]; PLACES.len() * size];
    let mut pairs = Vec::new();
    let (rows, _) = rows.as_chunks_mut::<256>();
    for at in 0..metas.len() {
        if rows[at].iter().all(|&byte| byte == 0) {
            continue;
        }
        let row = &rows[at];
        let groups: [usize; PLACES.len()] = std::array::from_fn(|t| {
            let key = PLACES[t].iter().fold(t as u64, |key, &place| key << 8 | row[place & !1] as u64 ^ (row[place | 1] as u64).rotate_left(4));
            t * size + (mix64(key.wrapping_mul(0x9e37_79b9_7f4a_7c15)) as usize & (size - 1))
        });
        let mut found = [NONE; SOURCES];
        let mut count = 0;
        for other in groups.iter().flat_map(|&group| tables[group]).filter(|&other| other != NONE) {
            let (own, earlier) = (&metas[at], &metas[other as usize]);
            let overlaps = own.file_id == earlier.file_id && own.tok_start < earlier.tok_end;
            if !overlaps && !found[..count].contains(&other) && simd::shared(row, &rows[other as usize]) >= SAME {
                found[count] = other;
                count += 1;
                if count == SOURCES {
                    break;
                }
            }
        }
        if count == SOURCES {
            pairs.extend(found.map(|other| (other, at as u32)));
            rows[at].fill(0);
        } else {
            for group in groups {
                if let Some(free) = tables[group].iter_mut().find(|other| **other == NONE) {
                    *free = at as u32;
                }
            }
        }
    }
    pairs
}

/// Where windows start: at the tokens whose surroundings have the smallest hash among `2 * step - 1`
/// neighbours, which is about every `step` tokens. The choice depends only on the code around a token, so
/// copies of a block are cut in the same way wherever they are.
fn window_starts(tokens: &[Tok], size: usize, step: usize) -> Vec<u32> {
    if tokens.len() < size {
        return Vec::new();
    }
    let last = tokens.len() - size;
    let hash = |at: usize| {
        let around = tokens[at..].iter().take(4);
        around.fold(0u64, |h, token| mix64(h.wrapping_add(0x9e37_79b9_7f4a_7c15) ^ token.fixed))
    };
    let hashes: Vec<u64> = (0..=last).map(hash).collect();
    let mut starts = Vec::with_capacity(last / step + 3);
    // Places whose hashes increase, of which the first is the smallest in reach.
    let mut open = std::collections::VecDeque::new();
    let reach = 2 * step - 1;
    for at in 0..=last {
        while open.back().is_some_and(|&other: &usize| hashes[other] >= hashes[at]) {
            open.pop_back();
        }
        open.push_back(at);
        if open[0] + reach <= at {
            open.pop_front();
        }
        if at + 1 >= reach && starts.last() != Some(&(open[0] as u32)) {
            starts.push(open[0] as u32);
        }
    }
    // Both ends of the file have too few neighbours to choose from.
    for end in [0, last as u32] {
        if let Err(place) = starts.binary_search(&end) {
            starts.insert(place, end);
        }
    }
    starts
}

/// The part of `own` that repeats in `other`: the run of tokens in which those that are part of a common
/// group of four outweigh the rest most, where one of the rest counts as much as two of them. A group
/// counts only if it is from `ahead.0` to `ahead.1` places further on in `other`, because code nearby
/// often has the same phrases in another order.
fn repeated_part(own: &[u64], other: &[u64], ahead: (i64, i64)) -> (usize, usize) {
    let hash = |four: &[u64]| four.iter().fold(0u64, |h, &token| mix64(h.wrapping_add(0x9e37_79b9_7f4a_7c15) ^ token));
    let mut known: Vec<(u64, i64)> = other.windows(4).enumerate().map(|(at, four)| (hash(four), at as i64)).collect();
    known.sort_unstable();
    let mut common = vec![false; own.len()];
    for (at, four) in own.windows(4).enumerate() {
        let first = (hash(four), at as i64 + ahead.0);
        let next = known.get(known.partition_point(|&entry| entry < first));
        if next.is_some_and(|&(hash, place)| hash == first.0 && place <= at as i64 + ahead.1) {
            common[at..at + 4].fill(true);
        }
    }
    let (mut best, mut part) = (0i64, (0, 0));
    let (mut sum, mut start) = (0i64, 0);
    for (at, &common) in common.iter().enumerate() {
        sum += if common { 1 } else { -2 };
        if sum <= 0 {
            (sum, start) = (0, at + 1);
        } else if sum > best {
            (best, part) = (sum, (start, at + 1));
        }
    }
    part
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

/// The path with slashes, and without `./` at the start.
fn shown(path: &Path) -> String {
    let path = path.to_string_lossy();
    let path = if cfg!(windows) { path.replace('\\', "/") } else { path.into_owned() };
    path.strip_prefix("./").map(String::from).unwrap_or(path)
}

/// The rules of `.gitignore` files that hold for a folder from the folders around it, up to the top of
/// the repository, and the path of the folder from there.
fn outer_rules(folder: &Path) -> (Rules, String) {
    let mut rules = Rules::default();
    let Ok(full) = fs::canonicalize(folder) else { return (rules, String::new()) };
    let Some(top) = full.ancestors().find(|folder| folder.join(".git").exists()) else { return (rules, String::new()) };
    let from_top = |folder: &Path| folder.strip_prefix(top).map(shown).unwrap_or_default();
    let outer: Vec<&Path> = full.ancestors().skip(1).take_while(|folder| folder.starts_with(top)).collect();
    outer.iter().rev().for_each(|folder| rules.add_file(folder, &from_top(folder)));
    (rules, from_top(&full))
}

/// Code files in `roots` and their paths as shown, in order. Leaves out what `.gitignore` files and
/// `ignore` say, hidden files, links, and folders of packages and build results.
fn collect_files(roots: &[String], ignore: &[String]) -> Vec<(PathBuf, String)> {
    let mut files = Vec::new();
    let mut own = Rules::default();
    ignore.iter().for_each(|pattern| own.add_anywhere(pattern));
    // Whether a pattern matches the path or a folder on it.
    let ignored = |path: &str| {
        own.skips(path, false) || path.match_indices('/').any(|(at, _)| own.skips(&path[..at], true))
    };
    for root in roots.iter().map(Path::new) {
        if root.is_file() {
            if is_code_file(root) && !ignored(&shown(root)) {
                files.push((root.to_path_buf(), shown(root)));
            }
            continue;
        }
        let (mut rules, top) = outer_rules(root);
        let below = |folder: &str, name: &str| if folder.is_empty() { name.to_string() } else { format!("{folder}/{name}") };
        // Folders, with their paths from the root and from the top of the repository.
        let mut stack = vec![(root.to_path_buf(), String::new(), top)];
        while let Some((folder, from_root, from_top)) = stack.pop() {
            rules.add_file(&folder, &from_top);
            let Ok(entries) = fs::read_dir(&folder) else { continue };
            for entry in entries.flatten() {
                let (Ok(kind), Ok(name)) = (entry.file_type(), entry.file_name().into_string()) else { continue };
                if name.starts_with('.') || !(kind.is_dir() || kind.is_file()) {
                    continue;
                }
                let (from_root, from_top) = (below(&from_root, &name), below(&from_top, &name));
                if own.skips(&from_root, kind.is_dir()) || rules.skips(&from_top, kind.is_dir()) {
                    continue;
                }
                let path = entry.path();
                if kind.is_dir() {
                    if !SKIP_DIRS.contains(&name.as_str()) {
                        stack.push((path, from_root, from_top));
                    }
                } else if is_code_file(&path) {
                    let shown = shown(&path);
                    files.push((path, shown));
                }
            }
        }
    }
    files.sort_by(|a, b| a.1.cmp(&b.1));
    files.dedup_by(|a, b| a.1 == b.1);
    files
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
    fs::metadata(path).is_ok_and(|m| m.len() > 0 && m.len() <= 4 * 1024 * 1024)
}

/// Scans source files and returns all verified Type-1, Type-2, and Type-3 code clones.
pub fn scan_clones(cfg: &CloneConfig) -> CloneReport {
    let t0 = Instant::now();
    let threads = par::threads(cfg.threads);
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
        let base_list = collect_files(std::slice::from_ref(base_dir), &cfg.ignore);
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

    let starts = par::jobs(files.len(), threads, || (), |_, fid| window_starts(&files[fid].tokens, win_toks, step_toks));
    let mut cand_metas: Vec<WinMeta> = Vec::new();
    let mut cand_primary_count = 0usize;
    for (fid, f) in files.iter().enumerate() {
        if f.tokens.len() < win_toks {
            if fid + 1 == primary_file_count {
                cand_primary_count = cand_metas.len();
            }
            continue;
        }
        cand_metas.extend(starts[fid].iter().map(|&start| WinMeta { file_id: fid as u32, tok_start: start, tok_end: start + win_toks as u32 }));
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
    let mut windows_indexed = 0usize;
    for (idx, maybe_row) in encoded.into_iter().enumerate() {
        if let Some(row) = maybe_row {
            // The join skips rows that are close together, because windows of one file overlap. Empty rows
            // between files keep it from skipping matches of small files that follow each other.
            if metas.last().is_some_and(|last| last.file_id != cand_metas[idx].file_id) {
                metas.extend([cand_metas[idx]; NEAR as usize]);
                fp_bytes.resize(metas.len() * 256, 0);
            }
            windows_indexed += 1;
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
        let mut pairs = link_common_windows(&mut fp_bytes, &metas);
        pairs.extend(join::join(&fp_bytes, least_bits, NEAR, threads).into_iter().map(|(a, b, _)| (a, b)));
        pairs.sort_unstable();
        pairs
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
            if win_claims[wbu] >= SOURCES as u8 {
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

    // Windows of an edited copy may start about a step apart.
    let drift = 2 * step_toks as i64;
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
            // Windows end anywhere in a block, so look a little further, and keep what repeats.
            let more = win_toks as u32;
            let ahead = [t0b as i64 - t0a as i64, t1b as i64 - t1a as i64];
            let (mut t0a, mut t1a) = (t0a.saturating_sub(more), (t1a + more).min(file_a.tokens.len() as u32));
            let (mut t0b, mut t1b) = (t0b.saturating_sub(more), (t1b + more).min(file_b.tokens.len() as u32));
            if fa == fb && t0a.max(t0b) < t1a.min(t1b) {
                let middle = t0a.max(t0b).midpoint(t1a.min(t1b));
                if t0a <= t0b { (t1a, t0b) = (middle, middle) } else { (t1b, t0a) = (middle, middle) }
            }
            let norm_a = normalized(&file_a.tokens[t0a as usize..t1a as usize]);
            let norm_b = normalized(&file_b.tokens[t0b as usize..t1b as usize]);
            // How much further on the same code is in B, within the parts looked at.
            let shift = t0a as i64 - t0b as i64;
            let ahead = (ahead[0].min(ahead[1]) + shift - drift, ahead[0].max(ahead[1]) + shift + drift);
            let part_a = repeated_part(&norm_a, &norm_b, ahead);
            let part_b = repeated_part(&norm_b, &norm_a, (-ahead.1, -ahead.0));
            if (part_a.1 - part_a.0).min(part_b.1 - part_b.0) < win_toks {
                return None;
            }
            (t0a, t1a) = (t0a + part_a.0 as u32, t0a + part_a.1 as u32);
            (t0b, t1b) = (t0b + part_b.0 as u32, t0b + part_b.1 as u32);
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

    if !cfg.only.is_empty() {
        let full = |path: &str| fs::canonicalize(path).unwrap_or_else(|_| path.into());
        let only: HashSet<PathBuf> = cfg.only.iter().map(|path| full(path)).collect();
        clones.retain(|clone| only.contains(&full(&clone.file_a)) || only.contains(&full(&clone.file_b)));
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
        windows_indexed,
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

/// The path as part of a URI.
fn uri(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    for byte in path.bytes() {
        if byte.is_ascii_alphanumeric() || b"/-._~@+,=".contains(&byte) { out.push(byte as char) } else { out.push_str(&format!("%{byte:02X}")) }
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
            uri(&c.file_a),
            c.start_line_a,
            c.end_line_a,
            uri(&c.file_b),
            c.start_line_b,
            c.end_line_b
        ));
    }
    format!(
        "{{\"version\":\"2.1.0\",\"$schema\":\"https://json.schemastore.org/sarif-2.1.0.json\",\"runs\":[{{\"tool\":{{\"driver\":{{\"name\":\"fastscan\",\"version\":\"{}\",\"informationUri\":\"https://github.com/crimeacs/fastscan\",\"rules\":[{{\"id\":\"fastscan/code-clone\",\"shortDescription\":{{\"text\":\"Block of code that resembles another one\"}}}}]}}}},\"results\":[{}]}}]}}\n",
        env!("CARGO_PKG_VERSION"),
        results
    )
}

/// Has the fields of a `jscpd` report that tools read, next to our own shorter ones.
pub fn format_json(rep: &CloneReport) -> String {
    let mut items = String::new();
    for (idx, c) in rep.clones.iter().enumerate() {
        if idx > 0 {
            items.push(',');
        }
        items.push_str(&format!(
            "{{\"fileA\":\"{a}\",\"startLineA\":{a0},\"endLineA\":{a1},\"fileB\":\"{b}\",\"startLineB\":{b0},\"endLineB\":{b1},\"lines\":{},\"similarity\":{:.4},\"firstFile\":{{\"name\":\"{a}\",\"start\":{a0},\"end\":{a1}}},\"secondFile\":{{\"name\":\"{b}\",\"start\":{b0},\"end\":{b1}}}}}",
            c.lines,
            c.similarity,
            a = json_esc(&c.file_a),
            a0 = c.start_line_a,
            a1 = c.end_line_a,
            b = json_esc(&c.file_b),
            b0 = c.start_line_b,
            b1 = c.end_line_b,
        ));
    }
    format!(
        "{{\"statistics\":{{\"files\":{},\"totalLines\":{},\"totalTokens\":{},\"windows\":{},\"clones\":{},\"duplicatedLines\":{},\"percentage\":{:.2},\"lexMs\":{:.2},\"searchMs\":{:.2},\"totalMs\":{:.2},\"total\":{{\"sources\":{files},\"lines\":{lines},\"clones\":{clones},\"duplicatedLines\":{duplicated},\"percentage\":{percent:.2}}}}},\"duplicates\":[{}]}}\n",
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
        items,
        files = rep.files_scanned,
        lines = rep.total_lines,
        clones = rep.clones.len(),
        duplicated = rep.duplicated_lines,
        percent = rep.duplication_percent,
    )
}

const USAGE: &str = "\
usage: fastscan clones [PATH...] [options]
       fastscan jscpd  [PATH...] [options]      takes the options of jscpd; blocks from 5 lines

Lists blocks of code that resemble each other. Leaves out what .gitignore says.

  -l, --min-lines N        shortest block (8)
  -k, --min-tokens N       shortest block in words and signs, from 16 to 512 (50)
  -s, --similarity J       from which blocks count, 0.35 to 1 (0.7)
      --exact              only blocks that are equal but for names: --similarity 0.96
  -t, --threshold PERCENT  exit with code 1 if more of the lines are in such blocks
  -i, --ignore PATTERNS    what else to leave out, with commas between patterns
      --against PATH       compare PATHs with the code in PATH, and not with each other
      --only FILE          list only blocks with a part in FILE; may be repeated
      --include-generated  look into files that say that they are generated
  -r, --reporters LIST     console, ai, json, sarif, none (console)
  -o, --output FOLDER      write json and sarif reports there
  -j, --threads N          threads (all cores)";

/// Options of `jscpd` without a counterpart here, and whether a value follows.
const JSCPD_ONLY: &[(&str, bool)] = &[
    ("--max-lines", true), ("-x", true), ("--max-size", true), ("-z", true), ("--config", true), ("-c", true),
    ("--mode", true), ("-m", true), ("--format", true), ("-f", true), ("--pattern", true), ("-p", true),
    ("--formats-exts", true), ("--ignore-pattern", true), ("--store", true), ("--blame", false), ("-b", false),
    ("--absolute", false), ("-a", false), ("--ignoreCase", false), ("--debug", false), ("-d", false),
    ("--verbose", false), ("-v", false), ("--skipLocal", false),
];
/// Options of `jscpd` that ask for what happens anyway.
const JSCPD_ALWAYS: &[&str] = &["--gitignore", "-g", "--noSymlinks", "-n"];

/// Runs `fastscan clones`, or `fastscan jscpd`, which also takes the options of that program.
pub fn run_cli(args: &[String], jscpd_mode: bool) {
    let mut cfg = CloneConfig::default();
    if jscpd_mode {
        cfg.min_lines = 5;
        cfg.min_tokens = 50;
    }
    let mut paths = Vec::new();
    let mut fail_code = 1;
    let mut args = Args::new(args);
    while let Some(arg) = args.take() {
        match arg {
            "--silent" => cfg.reporters = vec!["none".into()],
            // Also the option for the similarity here, which takes a number.
            "-s" if jscpd_mode && args.peek().is_none_or(|value| value.parse::<f64>().is_err()) => cfg.reporters = vec!["none".into()],
            "-l" | "--min-lines" => cfg.min_lines = args.number(arg),
            "-k" | "--min-tokens" => cfg.min_tokens = args.number(arg),
            "-s" | "--similarity" => cfg.similarity = args.number(arg),
            "--exact" => cfg.similarity = 0.96,
            "-t" | "--threshold" => cfg.max_dup_percent = Some(args.number(arg)),
            "-r" | "--reporters" => cfg.reporters = args.value(arg).split(',').map(|name| name.trim().to_ascii_lowercase()).collect(),
            "-o" | "--output" => cfg.out_dir = Some(args.value(arg).into()),
            "--against" => cfg.against = Some(args.value(arg).into()),
            "--only" => cfg.only.push(args.value(arg).into()),
            "-i" | "--ignore" => cfg.ignore.extend(args.value(arg).split(',').map(String::from)),
            "--include-generated" => cfg.include_generated = true,
            "-j" | "--threads" => cfg.threads = args.number(arg),
            "--help" | "-h" => return println!("{USAGE}"),
            "--exitCode" if jscpd_mode => fail_code = args.number(arg),
            flag if jscpd_mode && JSCPD_ALWAYS.contains(&flag) => {}
            flag if flag.starts_with('-') => match JSCPD_ONLY.iter().find(|(name, _)| jscpd_mode && *name == flag) {
                Some(&(_, value)) => {
                    if value {
                        args.value(flag);
                    }
                    eprintln!("fastscan: {flag} has no effect here");
                }
                None => cli::fail(format_args!("unknown option {flag}\n\n{USAGE}")),
            },
            path => paths.push(path.to_string()),
        }
    }
    cli::check_part(cfg.similarity, "--similarity");
    for name in &mut cfg.reporters {
        match name.as_str() {
            "console" | "ai" | "json" | "sarif" | "none" => {}
            "consolefull" if jscpd_mode => *name = "console".into(),
            other => cli::fail(format_args!("unknown reporter '{other}'; there are console, ai, json, sarif and none")),
        }
    }
    if !paths.is_empty() {
        cfg.paths = paths;
    }
    cfg.paths.iter().chain(&cfg.against).chain(&cfg.only).for_each(|path| cli::must_exist(path));

    let rep = scan_clones(&cfg);
    if rep.files_scanned == 0 {
        eprintln!("fastscan: no code files in {}", cfg.paths.join(", "));
    }
    if let Some(dir) = &cfg.out_dir {
        fs::create_dir_all(dir).or_fail(format_args!("cannot make {dir}"));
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
                    fs::write(format!("{dir}/jscpd-report.json"), payload).or_fail("cannot write the report");
                } else {
                    print!("{payload}");
                }
            }
            "sarif" => {
                let payload = format_sarif(&rep);
                if let Some(ref dir) = cfg.out_dir {
                    fs::write(format!("{dir}/fastscan-clones.sarif"), payload).or_fail("cannot write the report");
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

    if cfg.max_dup_percent.is_some_and(|limit| rep.duplication_percent > limit) {
        eprintln!("fastscan: {:.2}% of the lines are repeated, more than the {}% allowed", rep.duplication_percent, cfg.max_dup_percent.unwrap_or_default());
        std::process::exit(fail_code);
    }
}

/// Runs `fastscan hook`, which coding agents call after each edit. Reads what Claude Code tells its
/// hooks, and if the edit resembles other code, says so and exits with code 2, which shows the message
/// to the agent. Anything unexpected must not get in the way of the agent, and passes.
pub fn run_hook() {
    let mut input = String::new();
    if std::io::Read::read_to_string(&mut std::io::stdin(), &mut input).is_err() {
        return;
    }
    let text = |source: &str, key: &str| match json::field(source, key) {
        Field::Text(text) => Some(text.into_owned()),
        _ => None,
    };
    if let Some(folder) = text(&input, "cwd") {
        let _ = std::env::set_current_dir(folder);
    }
    let Some(edit) = text(&input, "tool_input") else { return };
    let Some(file) = text(&edit, "file_path") else { return };
    let Ok(code) = fs::read_to_string(&file) else { return };
    if !is_code_file(Path::new(&file)) {
        return;
    }
    // Clones that were there before the edit are not the agent's doing.
    let new = text(&edit, "new_string").filter(|new| !new.trim().is_empty());
    let lines = match new.and_then(|new| code.find(&new).map(|at| (at, new))) {
        Some((at, new)) => {
            let first = 1 + code[..at].matches('\n').count() as u32;
            first..=first + new.trim_end().matches('\n').count() as u32
        }
        None => 1..=u32::MAX,
    };
    let rep = scan_clones(&CloneConfig { min_lines: 10, min_tokens: 55, similarity: 0.72, only: vec![file.clone()], ..Default::default() });
    let own = fs::canonicalize(&file).ok();
    let found: Vec<String> = rep.clones.iter().filter_map(|c| {
        let sides = [(&c.file_a, c.start_line_a, c.end_line_a), (&c.file_b, c.start_line_b, c.end_line_b)];
        let at = sides.iter().position(|side| fs::canonicalize(side.0).ok() == own && side.1 <= *lines.end() && side.2 >= *lines.start())?;
        let (mine, other) = (sides[at], sides[1 - at]);
        Some(format!("{}:{}-{} resembles {}:{}-{} ({:.0}%)", mine.0, mine.1, mine.2, other.0, other.1, other.2, c.similarity * 100.0))
    }).collect();
    if found.is_empty() {
        return;
    }
    eprintln!("This edit repeats code that exists elsewhere. Use the existing code, or share it, unless the copy is intended:");
    found.iter().take(5).for_each(|line| eprintln!("  {line}"));
    if found.len() > 5 {
        eprintln!("  and {} more", found.len() - 5);
    }
    std::process::exit(2);
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLOCK: &str = "
def settle(entries, limit):
    total = 0
    for entry in entries:
        if entry.amount > limit:
            total += entry.amount // 2
        elif entry.amount < 0:
            raise ValueError('negative')
        else:
            total -= entry.fee(limit)
    report(total, limit)
    return total
";

    fn folder(name: &str, files: &[(&str, &str)]) -> PathBuf {
        let folder = std::env::temp_dir().join(format!("fastscan_clones_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&folder);
        for (path, text) in files {
            let path = folder.join(path);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        }
        folder
    }

    fn kinds(source: &str, ext: &str) -> (usize, u32) {
        let (lines, tokens) = lex_source(source.as_bytes(), ext);
        (tokens.len(), lines)
    }

    #[test]
    fn lexes_by_language() {
        // The number of tokens shows whether the rest of the line or file was taken for a comment.
        assert_eq!(kinds("a = b // c\nd", "py"), (7, 2));
        assert_eq!(kinds("a = b // c\nd", "js"), (4, 2));
        assert_eq!(kinds("rm build/*\nls", "sh"), (5, 2));
        assert_eq!(kinds("[ $# -gt 1 ] # note\nls", "sh"), (8, 2));
        assert_eq!(kinds("a /* x\n*/ b", "sql"), (2, 2));
        assert_eq!(kinds("a --[[ x\n ]] b -- c", "lua"), (2, 2));
        assert_eq!(kinds("/* a /* b */ c */ d", "rs"), (1, 1));
        assert_eq!(kinds("/* a /* b */ c */ d", "c"), (4, 1));
        assert_eq!(kinds("x = r#\"a \" // b\nc\"#; y", "rs"), (5, 2));
        assert_eq!(kinds("x = \"a\nb // c\"; y", "rs"), (5, 2));
        assert_eq!(kinds("fn f<'a>(x: &'a str) { '\\'' }", "rs"), (13, 1));
        assert_eq!(kinds("`a\\` + b", "go"), (3, 1));
        assert_eq!(kinds("x = 1'000'000; y", "cpp"), (5, 1));
        assert_eq!(kinds("#[A] f # note", "php"), (5, 1));
        assert_eq!(kinds("'''a\n'b' '''\nc", "py"), (2, 3));
    }

    #[test]
    fn finds_what_git_tracks() {
        let folder = folder("files", &[
            (".git/config", ""), (".gitignore", "*.gen.py\n/skipped/\n"), ("a.py", BLOCK), ("b.gen.py", BLOCK), ("skipped/c.py", BLOCK),
            ("deep/skipped/d.py", BLOCK), ("deep/.gitignore", "local.py\n!kept.gen.py\n"), ("deep/local.py", BLOCK), ("deep/kept.gen.py", BLOCK),
            ("node_modules/e.py", BLOCK), (".hidden/f.py", BLOCK), ("notes.txt", BLOCK), ("test/g_test.py", BLOCK),
        ]);
        #[cfg(unix)]
        std::os::unix::fs::symlink(&folder, folder.join("deep/loop")).unwrap();
        let names = |root: &Path, ignore: &[&str]| -> Vec<String> {
            let ignore: Vec<String> = ignore.iter().map(|pattern| pattern.to_string()).collect();
            let files = collect_files(&[root.to_string_lossy().into_owned()], &ignore);
            files.iter().map(|(path, _)| shown(path.strip_prefix(&folder).unwrap())).collect()
        };
        assert_eq!(names(&folder, &[]), ["a.py", "deep/kept.gen.py", "deep/skipped/d.py", "test/g_test.py"]);
        assert_eq!(names(&folder, &["*_test.py", "deep/skipped"]), ["a.py", "deep/kept.gen.py"]);
        // Rules from around the folder hold too.
        assert_eq!(names(&folder.join("deep"), &["**/skipped/**"]), ["deep/kept.gen.py"]);
        fs::remove_dir_all(&folder).unwrap();
    }

    /// Different functions with about 80 tokens each.
    fn functions(count: usize) -> Vec<String> {
        let mut state = 3u64;
        let mut random = |below: usize| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize % below
        };
        (0..count).map(|i| {
            let mut out = format!("def work{i}(first, second):\n    value = 0\n");
            for _ in 0..9 {
                let (call, field, number) = (random(400), random(400), random(3));
                out += &match random(6) {
                    0 => format!("    value += call{call}(first, {number})\n"),
                    1 => format!("    if second.field{field} > value:\n        call{call}(value)\n"),
                    2 => format!("    for item in first.field{field}:\n        value -= item[{number}]\n"),
                    3 => format!("    second = [call{call}(x) for x in first]\n"),
                    4 => format!("    first.field{field} = value * {number}\n"),
                    _ => format!("    while call{call}(second, value):\n        value = value // second\n"),
                };
            }
            out + "    return value\n"
        }).collect()
    }

    /// Copies are found wherever they are in small files, and little else is reported with them.
    #[test]
    fn finds_copies_at_any_place() {
        let all = functions(400);
        let (own, others) = all.split_at(100);
        let renamed = |text: &str| text.replace("value", "amount").replace("first", "left").replace("second", "right");
        let mut files = Vec::new();
        for (i, function) in own.iter().enumerate() {
            let other = &others[i * 3..i * 3 + 3];
            files.push((format!("{i}_a.py"), format!("{}{function}{}", other[0], other[1])));
            files.push((format!("{i}_b.py"), format!("import x\n{}{}", renamed(function), if i % 2 == 0 { other[2].as_str() } else { "" })));
        }
        let files: Vec<(&str, &str)> = files.iter().map(|(name, text)| (name.as_str(), text.as_str())).collect();
        let folder = folder("places", &files);
        let rep = scan_clones(&CloneConfig { paths: vec![folder.to_string_lossy().into_owned()], ..Default::default() });
        fs::remove_dir_all(&folder).unwrap();
        let right = |clone: &CloneMatch| {
            let name = |path: &str| path.rsplit('/').next().unwrap().split('_').next().unwrap().parse::<usize>().unwrap();
            let i = name(&clone.file_a);
            let (first, count) = (1 + others[i * 3].lines().count() as u32, own[i].lines().count() as u32);
            i == name(&clone.file_b) && clone.start_line_a.abs_diff(first) <= 5 && clone.end_line_a.abs_diff(first + count - 1) <= 5
                && clone.start_line_b.abs_diff(2) <= 5 && clone.end_line_b.abs_diff(1 + count) <= 5
        };
        let found = rep.clones.iter().filter(|clone| right(clone)).count();
        assert!(found >= 97, "{found} of 100");
        assert!(rep.clones.len() <= 103, "{} besides", rep.clones.len() - found);
    }

    /// The first `SOURCES` copies stand for the others, and each copy still counts.
    #[test]
    fn counts_every_copy_of_common_text() {
        let function = &functions(1)[0];
        let files: Vec<(String, String)> = (0..300).map(|i| (format!("{i}.py"), format!("{function}x{i} = {i}\n"))).collect();
        let files: Vec<(&str, &str)> = files.iter().map(|(name, text)| (name.as_str(), text.as_str())).collect();
        let folder = folder("common", &files);
        let rep = scan_clones(&CloneConfig { paths: vec![folder.to_string_lossy().into_owned()], ..Default::default() });
        fs::remove_dir_all(&folder).unwrap();
        assert!(rep.duplicated_lines >= 300 * function.lines().count(), "{rep:?}");
        assert!(rep.clones.len() <= 300 * SOURCES);
    }

    #[test]
    fn windows_follow_the_code() {
        let text = functions(30).concat();
        let (_, tokens) = lex_source(text.as_bytes(), "py");
        let starts = window_starts(&tokens, 50, 12);
        assert!(starts.is_sorted_by(|a, b| a < b) && starts.windows(2).all(|pair| pair[1] - pair[0] <= 23));
        assert!((tokens.len() / 15..tokens.len() / 9).contains(&starts.len()), "{} for {}", starts.len(), tokens.len());
        let moved = window_starts(&tokens[7..], 50, 12);
        assert!(starts.iter().filter(|&&start| start > 40).all(|start| moved.contains(&(start - 7))));
        assert!(window_starts(&tokens[..49], 50, 12).is_empty());
        assert_eq!(window_starts(&tokens[..50], 50, 12), [0]);
    }

    #[test]
    fn reports_name_both_places() {
        let folder = folder("reports", &[("one file.py", BLOCK), ("two.py", &BLOCK.replace("total", "sum_").replace("entry", "row"))]);
        let cfg = CloneConfig { paths: vec![folder.to_string_lossy().into_owned()], min_tokens: 30, ..Default::default() };
        let rep = scan_clones(&cfg);
        assert_eq!(rep.clones.len(), 1, "{rep:?}");
        assert!(rep.clones[0].similarity > 0.99 && rep.clones[0].lines >= 9);
        let report = format_json(&rep);
        let Field::Text(list) = json::field(report.trim(), "duplicates") else { panic!("{report}") };
        let Field::Text(first) = json::field(&list[1..list.len() - 1], "firstFile") else { panic!("{report}") };
        assert!(matches!(json::field(&first, "name"), Field::Text(name) if name.ends_with("one file.py")));
        let sarif = format_sarif(&rep);
        assert_eq!(json::keys(sarif.trim()), ["version", "$schema", "runs"]);
        assert!(sarif.contains("one%20file.py"));
        let other = CloneConfig { only: vec![folder.join("two.py").to_string_lossy().into_owned()], ..cfg.clone() };
        assert_eq!(scan_clones(&other).clones.len(), 1);
        assert_eq!(scan_clones(&CloneConfig { only: vec!["src/lib.rs".into()], ..cfg }).clones.len(), 0);
        fs::remove_dir_all(&folder).unwrap();
    }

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
