//! Runs the program as a user would.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("fastscan_cli_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn write(&self, name: &str, text: impl AsRef<[u8]>) {
        std::fs::write(self.0.join(name), text).unwrap();
    }

    fn read(&self, name: &str) -> String {
        std::fs::read_to_string(self.0.join(name)).unwrap()
    }

    fn run(&self, args: &[&str], input: &str) -> (i32, String, String) {
        let mut child = Command::new(env!("CARGO_BIN_EXE_fastscan"))
            .args(args)
            .current_dir(&self.0)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        // A program that ends without reading closes the pipe.
        let _ = child.stdin.take().unwrap().write_all(input.as_bytes());
        let Output { status, stdout, stderr } = child.wait_with_output().unwrap();
        let text = |bytes| String::from_utf8(bytes).unwrap();
        (status.code().expect("ended by a signal"), text(stdout), text(stderr))
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn block(name: &str, sum: &str) -> String {
    format!(
        "def {name}(entries, limit):\n    {sum} = 0\n    for entry in entries:\n        if entry.amount > limit:\n            {sum} += entry.amount // 2\n        elif entry.amount < 0:\n            raise ValueError('negative')\n        else:\n            {sum} -= entry.fee(limit)\n    report({sum}, limit)\n    if {sum} > limit * 2:\n        warn({sum}, entries)\n    return {sum}\n"
    )
}

#[test]
fn mistakes_end_with_a_message() {
    let folder = Folder::new("mistakes");
    folder.write("a.jsonl", "{\"text\":\"one two three\"}\n");
    folder.write("a.fps", "00ff00ff00ff00ff\tx\n00ff\ty\n");
    folder.write("a.fp", "odd");
    for (args, says) in [
        (&["clone"][..], "unknown command 'clone'"),
        (&["dedup"], "no input file"),
        (&["dedup", "missing.jsonl"], "cannot read missing.jsonl"),
        (&["dedup", "a.jsonl", "--treshold", "0.9"], "unknown option --treshold"),
        (&["dedup", "a.jsonl", "--threshold", "high"], "--threshold needs a number, not 'high'"),
        (&["dedup", "a.jsonl", "--threshold"], "--threshold needs a value"),
        (&["dedup", "a.jsonl", "--threshold", "80"], "at most 1"),
        (&["dedup", "a.jsonl", "--column", "body"], "The first record has: text"),
        (&["dedup", "a.jsonl", "no/such/folder/out"], "cannot write"),
        (&["clones", "missing"], "no such file or directory: missing"),
        (&["clones", ".", "--min-line", "3"], "unknown option --min-line"),
        (&["clones", ".", "--reporters", "html"], "unknown reporter 'html'"),
        (&["alike", "a.fps", "out", "0.8"], "line 2"),
        (&["alike", "a.fps"], "wrong number of arguments"),
        (&["vast", "a.fp", "out", "0.8"], "whole number of rows"),
        (&["proteins", "a.fasta"], "needs an input and an output file"),
        (&["proteins", "missing.fasta", "out"], "cannot read missing.fasta"),
        (&["proteins", "a.jsonl", "out"], "no FASTA records"),
        (&["proteins", "a.jsonl", "out", "--identity", "0.5"], "--identity must be from 0.9 to 1"),
        (&["vast", "missing.fp", "out", "0.8"], "cannot read missing.fp"),
        (&["pairs", "a.fp", "out", "115", "5"], "whole number of 2,048-bit"),
        (&["fingerprint", "a.fp", "o", "1", "1", "1", "1", "1", "1", "1", "1", "1", "1"], "not a little-endian SAC file"),
        (&["pmdm-lint"], "no input XML file"),
        (&["pmdm-lint", "missing.xml"], "no such file or directory"),
        (&["pmdm-lint", "a.jsonl", "--format", "yaml"], "unknown --format"),
        (&["pmdm-lint", "a.jsonl", "--unknown"], "unknown option --unknown"),
    ] {
        let (code, out, err) = folder.run(args, "");
        assert_eq!(code, 2, "{args:?}: {err}");
        assert!(out.is_empty() && err.starts_with("fastscan: ") && err.contains(says), "{args:?}: {err}");
    }
}

#[test]
fn dedup_and_leaks() {
    let folder = Folder::new("dedup");
    let text = "the quick brown fox jumps over the lazy dog near the quiet river bank today";
    folder.write("train.jsonl", format!("{{\"text\":\"{text}\"}}\n{{\"text\":\"entirely different words are here for the test\"}}\n{{\"text\":\"{text}!\"}}\n"));
    let (code, out, _) = folder.run(&["dedup", "train.jsonl", "clean.jsonl", "--clusters=pairs.tsv"], "");
    assert!(code == 0 && out.starts_with("docs=3 kept=2 removed=1"), "{out}");
    assert_eq!(folder.read("clean.jsonl").lines().count(), 2);
    assert_eq!(folder.read("pairs.tsv"), "doc_a\tdoc_b\tsimilarity\n0\t2\t1.0000\n");
    folder.write("eval.jsonl", format!("{{\"prompt\":\"{text}\"}}\n{{\"prompt\":\"a new question about something else\"}}\n"));
    let args = ["dedup", "eval.jsonl", "--against", "train.jsonl", "--column", "prompt", "--against-column", "text", "--output", "-"];
    let (code, out, err) = folder.run(&args, "");
    assert_eq!((code, out.as_str()), (0, "{\"prompt\":\"a new question about something else\"}\n"));
    assert!(err.contains("docs=2 kept=1"));
}

#[test]
fn clones_and_limits() {
    let folder = Folder::new("clones");
    folder.write("a.py", block("settle", "total"));
    folder.write("b.py", block("close", "balance"));
    let options = ["--min-tokens", "30", "--threads", "2"];
    let run = |more: &[&str]| folder.run(&[more, &options].concat(), "");
    let (code, out, _) = run(&["clones", ".", "--reporters", "ai"]);
    assert!(code == 0 && out.contains("a.py:1..13 == b.py:1..13"), "{out}");
    assert_eq!(run(&["clones", ".", "--threshold", "5"]).0, 1);
    assert_eq!(run(&["clones", ".", "--threshold", "5", "--ignore", "b.*"]).0, 0);
    // Values of options without a meaning here are not paths.
    let (code, out, err) = run(&["jscpd", ".", "--format", "python", "--gitignore", "-s", "-t", "5", "--exitCode", "7"]);
    assert!(code == 7 && out.is_empty() && err.contains("--format has no effect"), "{out}{err}");
    let (code, _, _) = run(&["clones", ".", "--reporters", "json,sarif", "--output", "reports"]);
    assert!(code == 0 && folder.read("reports/jscpd-report.json").contains("\"firstFile\"") && folder.read("reports/fastscan-clones.sarif").contains("\"a.py\""));
}

#[test]
fn hook_reports_only_the_edit() {
    let folder = Folder::new("hook");
    folder.write("a.py", block("settle", "total"));
    folder.write("b.py", format!("{}\n\nlast = 1\n", block("close", "balance")));
    let cwd = folder.0.to_string_lossy().replace('\\', "\\\\");
    let input = |file: &str, more: &str| format!("{{\"cwd\":\"{cwd}\",\"tool_name\":\"Edit\",\"tool_input\":{{\"file_path\":\"{file}\"{more}}}}}");
    let (code, out, err) = folder.run(&["hook"], &input("b.py", ""));
    assert!(code == 2 && out.is_empty() && err.contains("b.py:1-13 resembles a.py:1-13"), "{code} {out} {err}");
    assert_eq!(folder.run(&["hook"], &input("b.py", ",\"new_string\":\"last = 1\"")).0, 0);
    assert_eq!(folder.run(&["hook"], &input("b.py", ",\"new_string\":\"        if entry.amount > limit:\"")).0, 2);
    for harmless in ["", "{}", "not json", &input("missing.py", "")] {
        assert_eq!(folder.run(&["hook"], harmless), (0, String::new(), String::new()), "{harmless}");
    }
}

#[test]
fn alike_checks_wide_fingerprints() {
    let folder = Folder::new("alike");
    // 4,096 bits. The first two differ only in bits that meet when the row is folded.
    let row = |bits: &[usize]| {
        let mut bytes = [0u8; 512];
        bits.iter().for_each(|bit| bytes[bit / 8] |= 1 << (bit % 8));
        bytes.iter().map(|byte| format!("{byte:02x}")).collect::<String>()
    };
    let rows = [row(&[1, 2, 3, 100]), row(&[1, 2, 3, 2148]), row(&[1, 2, 3, 100, 9])];
    folder.write("in.fps", format!("#FPS1\n{}\ta\n{}\tb\r\n{}\tc\n", rows[0], rows[1], rows[2]));
    let (code, out, err) = folder.run(&["alike", "in.fps", "out.tsv", "0.7", "2"], "");
    assert_eq!((code, folder.read("out.tsv").as_str()), (0, "a\tc\t0.8000\n"), "{err}");
    assert!(out.starts_with("n=3 pairs=1 possible=3 compared="), "{out}");
    let (code, _, err) = folder.run(&["alike", "in.fps", "early.tsv", "0.7", "--early-stop"], "");
    assert_eq!((code, folder.read("early.tsv").as_str()), (0, "a\tc\t0.8000\n"), "{err}");
}

#[test]
fn vast_finds_pairs_and_leaves_no_files() {
    let folder = Folder::new("vast");
    let row = |bits: std::ops::Range<usize>| {
        let mut bytes = [0u8; 256];
        bits.for_each(|bit| bytes[bit * 7 % 2048 / 8] |= 1 << (bit * 7 % 8));
        bytes
    };
    folder.write("in.fp", [row(0..100), row(900..1000), row(0..100), row(0..99)].concat());
    let (code, out, err) = folder.run(&["vast", "in.fp", "out.tsv", "0.95", "2"], "");
    let text = folder.read("out.tsv");
    let mut lines: Vec<&str> = text.lines().collect();
    lines.sort_unstable();
    assert_eq!((code, lines), (0, vec!["0\t2\t1.0000", "0\t3\t0.9900", "2\t3\t0.9900"]), "{err}");
    assert!(out.contains("n=4 pairs=3 possible=6 compared="), "{out}");
    assert_eq!(std::fs::read_dir(&folder.0).unwrap().count(), 2);
}

#[test]
fn proteins_in_clusters() {
    let folder = Folder::new("proteins");
    let long = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALR";
    let near = long.replace("QAPILS", "QAPVLS");
    let other: String = long.chars().rev().collect();
    folder.write("in.fasta", format!(">sp|A one\n{}\n{}\n>B two\n{near}\n>C\n{other}\n>D\n{}\n>E", &long[..60], &long[60..], long.to_lowercase()));
    let (code, out, err) = folder.run(&["proteins", "in.fasta", "out.tsv", "--representatives", "heads.fasta", "-j", "2"], "");
    assert_eq!((code, folder.read("out.tsv").as_str()), (0, "sp|A\tsp|A\nsp|A\tB\nC\tC\nsp|A\tD\nE\tE\n"), "{err}");
    assert!(out.starts_with("proteins=5 clusters=3 pairs=1"), "{out}");
    assert_eq!(folder.read("heads.fasta"), format!(">sp|A one\n{}\n{}\n>C\n{other}\n>E\n", &long[..60], &long[60..]));
    let (code, out, _) = folder.run(&["proteins", "in.fasta", "-", "--identity=1"], "");
    assert_eq!((code, out.as_str()), (0, "sp|A\tsp|A\nB\tB\nC\tC\nsp|A\tD\nE\tE\n"));
    let (code, _, err) = folder.run(&["proteins", "in.fasta", "out.tsv", "--most-pairs", "0"], "");
    assert!(code == 2 && err.contains("more than 0 pairs"), "{err}");
    folder.write("dna.fasta", ">x\nACGTTGCANNACGT\n");
    let (code, _, err) = folder.run(&["proteins", "dna.fasta", "out.tsv"], "");
    assert!(code == 2 && err.contains("looks like DNA"), "{err}");
}

#[test]
fn pmdm_lint_catches_abstract_carryover() {
    let folder = Folder::new("pmdm");
    let shared_abs = "Historical longevity clinics in nineteenth and twentieth century medicine illustrate ethical risks when unproven anti-aging interventions are marketed to older adults without rigorous clinical endpoints or equitable public health oversight.";
    folder.write(
        "bad.xml",
        format!(
            "<article-set>\
            <article><front><article-meta><article-id pub-id-type=\"doi\">10.1/a</article-id>\
            <title-group><article-title>Lessons From the History of Longevity</article-title></title-group>\
            <contrib-group><contrib><name><surname>olanow</surname></name></contrib></contrib-group>\
            <abstract><p>{shared_abs}</p></abstract></article-meta></front></article>\
            <article><front><article-meta><article-id pub-id-type=\"doi\">10.1/b</article-id>\
            <title-group><article-title>Great Lakes Eutrophication and Respiratory Health Harms</article-title></title-group>\
            <contrib-group><contrib><name><surname>henderson</surname></name></contrib></contrib-group>\
            <abstract><p>{shared_abs}</p></abstract></article-meta></front></article>\
            </article-set>"
        ),
    );
    let (code, out, err) = folder.run(&["pmdm-lint", "bad.xml", "--format=json", "--threads", "2"], "");
    assert!(code == 1 && err.is_empty() && out.contains("\"ERR_ABSTRACT_CARRYOVER_OR_SWAP\""), "{code} {out} {err}");

    folder.write(
        "clean.xml",
        format!(
            "<article-set>\
            <article><front><article-meta><article-id pub-id-type=\"doi\">10.1/a</article-id>\
            <title-group><article-title>Lessons From the History of Longevity</article-title></title-group>\
            <abstract><p>{shared_abs}</p></abstract></article-meta></front></article>\
            </article-set>"
        ),
    );
    let (code, out, err) = folder.run(&["pmdm-lint", "clean.xml"], "");
    assert!(code == 0 && err.is_empty() && out.contains("0 CRITICAL, 0 ERROR, 0 WARNING"), "{code} {out} {err}");
}

#[cfg(unix)]
#[test]
fn survives_a_closed_pipe() {
    use std::os::unix::process::ExitStatusExt;
    let folder = Folder::new("pipe");
    let line = |i: usize| format!("{{\"text\":\"{}\"}}\n", (0..40).map(|k| format!("w{}", i * 40 + k)).collect::<Vec<_>>().join(" "));
    folder.write("a.jsonl", (0..5000).map(line).collect::<String>());
    let mut child = Command::new(env!("CARGO_BIN_EXE_fastscan"))
        .args(["dedup", "a.jsonl", "--output", "-"])
        .current_dir(&folder.0)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stdout.take());
    let output = child.wait_with_output().unwrap();
    // SIGPIPE, without the message of a panic.
    assert_eq!((output.status.signal(), output.stderr.len()), (Some(13), 0));
}

#[test]
fn fingerprint_lists_uneven_starts() {
    let folder = Folder::new("fingerprint");
    // SAC: a header of 632 bytes, in which word 76 is the version and word 79 the number of samples.
    let count = 6000u32;
    let mut sac = vec![0u8; 632];
    sac[304..308].copy_from_slice(&6u32.to_le_bytes());
    sac[316..320].copy_from_slice(&count.to_le_bytes());
    sac.extend((0..count).flat_map(|i| ((i * i % 997) as f32).to_le_bytes()));
    folder.write("in.sac", sac);
    let run = |more: &[&str]| folder.run(&[&"fingerprint in.sac out.fp 20 0 10 6 0.2 32 5 200 32 2".split(' ').collect::<Vec<_>>(), more].concat(), "");
    let rows = || std::fs::metadata(folder.0.join("out.fp")).unwrap().len() as usize / 256;

    let (code, _, error) = run(&[]);
    assert_eq!(code, 0, "{error}");
    let starts = folder.read("out.fp.starts");
    assert_eq!(starts.lines().count(), rows());
    assert_eq!(starts.lines().take(8).collect::<Vec<_>>(), ["0.000", "0.200", "0.600", "1.600", "2.400", "3.600", "6.200", "6.400"]);

    // 1,471 frames, so 1,440 places for 32 of them.
    assert_eq!(run(&["--even"]).0, 0);
    assert_eq!(rows(), 288);
    assert!(!folder.0.join("out.fp.starts").exists(), "the list of the earlier run was left");
}

#[test]
fn readme_quickstart() {
    let dir = Folder::new("quickstart");
    let records = include_str!("../examples/records.jsonl");
    dir.write("records.jsonl", records);
    let lines: Vec<_> = records.lines().collect();
    for (threshold, expected) in [("0.8", vec![lines[0], lines[2]]), ("0.95", lines)] {
        let (code, out, err) = dir.run(
            &["dedup", "records.jsonl", "--output", "-", "--threshold", threshold],
            "",
        );
        assert_eq!(code, 0, "{err}");
        assert_eq!(out.lines().collect::<Vec<_>>(), expected);
        assert_eq!(dir.read("records.jsonl"), records);
    }
}

#[test]
fn exact_inclusive_and_original_ids() {
    let dir = Folder::new("exact");
    let row = |x: u8, name: &str| format!("{x:02x}{}\t{name}\n", "00".repeat(255));
    dir.write("in.fps", format!("#FPS1\n{}{}{}{}", row(31, "A"), row(0, "empty"), row(15, "B"), row(31, "A")));
    let args = ["exact", "in.fps", "out.tsv", "--threshold", "0.8", "--threads", "2"];
    let (status, _, err) = dir.run(&args, "");
    assert_eq!(status, 0, "{err}");
    assert_eq!(dir.run(&args, "").0, 2);
    assert_eq!(dir.read("out.tsv"), "0\t2\tA\tB\n0\t3\tA\tA\n2\t3\tB\tA\n");
    assert_eq!(dir.run(&["exact", "in.fps", "bad", "--threshold", "0.7"], "").0, 2);
    dir.write("short.fps", "0123456789abcdef\tX\n");
    assert_eq!(dir.run(&["exact", "short.fps", "bad"], "").0, 2);
    dir.write("missing.fps", row(31, ""));
    assert_eq!(dir.run(&["exact", "missing.fps", "bad"], "").0, 2);
    assert!(!dir.0.join("bad").exists());
}
