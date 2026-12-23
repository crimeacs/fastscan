//! Paths to leave out, by the rules of `.gitignore` files.

use std::path::Path;

/// One line of a `.gitignore` file.
#[derive(Clone, Debug)]
struct Rule {
    pattern: Vec<u8>,
    /// Folder that the pattern is relative to, empty or ending in a slash.
    base: String,
    /// The pattern holds for paths from `base`, and not for a name at any depth.
    anchored: bool,
    folders_only: bool,
    /// The line starts with `!`, and takes paths back in.
    keep: bool,
}

/// Rules, of which later ones overrule earlier ones.
#[derive(Clone, Debug, Default)]
pub struct Rules(Vec<Rule>);

impl Rules {
    /// Adds the rules of the `.gitignore` file in `folder`, if there is one. `base` is that folder's
    /// path as given to `skips`.
    pub fn add_file(&mut self, folder: &Path, base: &str) {
        if let Ok(text) = std::fs::read(folder.join(".gitignore")) {
            String::from_utf8_lossy(&text).lines().for_each(|line| self.add(line, base));
        }
    }

    /// Adds one line of a `.gitignore` file in the folder `base`.
    pub fn add(&mut self, line: &str, base: &str) {
        let line = line.strip_suffix('\r').unwrap_or(line);
        let mut line = if line.ends_with("\\ ") { line } else { line.trim_end_matches(' ') };
        if line.is_empty() || line.starts_with('#') {
            return;
        }
        let keep = line.starts_with('!');
        line = line.strip_prefix('!').unwrap_or(line);
        let folders_only = line.ends_with('/');
        line = line.strip_suffix('/').unwrap_or(line);
        let anchored = line.contains('/');
        line = line.strip_prefix('/').unwrap_or(line);
        if line.is_empty() {
            return;
        }
        let base = if base.is_empty() || base.ends_with('/') { base.to_string() } else { format!("{base}/") };
        self.0.push(Rule { pattern: line.as_bytes().to_vec(), base, anchored, folders_only, keep });
    }

    /// Adds a pattern from the command line, which holds at any depth.
    pub fn add_anywhere(&mut self, pattern: &str) {
        let pattern = pattern.trim().trim_start_matches("./");
        if pattern.trim_matches('/').contains('/') && !pattern.starts_with('/') && !pattern.starts_with("**/") {
            self.add(&format!("**/{pattern}"), "");
        } else {
            self.add(pattern, "");
        }
    }

    /// Whether to leave out `path`, which has slashes and is relative to the same folder as the bases.
    /// The caller must not look into folders that are left out.
    pub fn skips(&self, path: &str, folder: bool) -> bool {
        let last = self.0.iter().rev().find(|rule| {
            if rule.folders_only && !folder {
                return false;
            }
            let Some(own) = path.strip_prefix(rule.base.as_str()) else { return false };
            let own = if rule.anchored { own } else { own.rsplit('/').next().unwrap_or(own) };
            matches(&rule.pattern, own.as_bytes())
        });
        last.is_some_and(|rule| !rule.keep)
    }
}

/// Whether a glob pattern describes all of `text`. Only `**` crosses slashes.
fn matches(pattern: &[u8], text: &[u8]) -> bool {
    match pattern {
        [] => text.is_empty(),
        // Any folders, or none.
        [b'*', b'*', b'/', rest @ ..] => {
            matches(rest, text) || text.iter().enumerate().any(|(at, &byte)| byte == b'/' && matches(rest, &text[at + 1..]))
        }
        [b'/', b'*', b'*'] => text.len() > 1 && text[0] == b'/',
        [b'*', rest @ ..] => {
            let rest = &rest[rest.iter().take_while(|&&byte| byte == b'*').count()..];
            let own = text.iter().position(|&byte| byte == b'/').unwrap_or(text.len());
            (0..=own).any(|at| matches(rest, &text[at..]))
        }
        [b'?', rest @ ..] => text.first().is_some_and(|&byte| byte != b'/') && matches(rest, &text[1..]),
        [b'[', rest @ ..] => {
            let Some((&byte, after)) = text.split_first() else { return false };
            match class(rest, byte) {
                Some((holds, rest)) => byte != b'/' && holds && matches(rest, after),
                None => byte == b'[' && matches(rest, after),
            }
        }
        [b'\\', byte, rest @ ..] | [byte, rest @ ..] => text.first() == Some(byte) && matches(rest, &text[1..]),
    }
}

/// Whether `byte` is in the class whose text after `[` is given, and the pattern after `]`.
fn class(pattern: &[u8], byte: u8) -> Option<(bool, &[u8])> {
    let not = matches!(pattern.first(), Some(b'!' | b'^'));
    let own = &pattern[not as usize..];
    // A bracket right at the start belongs to the class.
    let end = 1 + own.iter().skip(1).position(|&byte| byte == b']')?;
    let (mut at, mut holds) = (0, false);
    while at < end {
        if at + 2 < end && own[at + 1] == b'-' {
            holds |= (own[at]..=own[at + 2]).contains(&byte);
            at += 3;
        } else {
            holds |= own[at] == byte;
            at += 1;
        }
    }
    Some((holds != not, &own[end + 1..]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Expected results are those of `git check-ignore`.
    #[test]
    fn follows_git() {
        for (lines, path, folder, skips) in [
            ("*.gen.ts", "src/a.gen.ts", false, true),
            ("*.gen.ts", "src/a.ts", false, false),
            ("generated", "a/generated", true, true),
            ("generated/", "a/generated", false, false),
            ("/generated", "a/generated", true, false),
            ("/generated", "generated", true, true),
            ("a/b", "a/b", true, true),
            ("a/b", "x/a/b", true, false),
            ("**/b", "x/a/b", true, true),
            ("a/**/b", "a/b", true, true),
            ("a/**/b", "a/x/y/b", true, true),
            ("a/**", "a/x", false, true),
            ("a/*", "a/x", false, true),
            ("a/*/c", "a/x/y/c", false, false),
            ("*.js\n!keep.js", "keep.js", false, false),
            ("!keep.js\n*.js", "keep.js", false, true),
            ("file?.c", "file1.c", false, true),
            ("file[0-9].c", "file7.c", false, true),
            ("file[!0-9].c", "file7.c", false, false),
            ("# note\n\n\\#a.c", "#a.c", false, true),
            ("a.c   ", "a.c", false, true),
        ] {
            let mut rules = Rules::default();
            lines.lines().for_each(|line| rules.add(line, ""));
            assert_eq!(rules.skips(path, folder), skips, "{lines} {path}");
        }
    }

    #[test]
    fn nested_files_and_command_line() {
        let mut rules = Rules::default();
        rules.add("/out.c", "sub");
        rules.add("*.h", "sub");
        assert!(rules.skips("sub/out.c", false) && rules.skips("sub/x/a.h", false));
        assert!(!rules.skips("out.c", false) && !rules.skips("a.h", false) && !rules.skips("subs/a.h", false));
        let mut rules = Rules::default();
        ["**/node_modules/**", "gen/api", "*.test.ts"].iter().for_each(|pattern| rules.add_anywhere(pattern));
        assert!(rules.skips("a/node_modules/x.js", false) && rules.skips("src/gen/api", true) && rules.skips("a/b.test.ts", false));
        assert!(!rules.skips("a/api", true));
    }
}
