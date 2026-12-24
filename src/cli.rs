//! What all commands share: reading arguments, and ending with a message instead of a panic.

use std::fmt::Display;
use std::path::Path;
use std::str::FromStr;

/// Prints `message` and exits with code 2, which means that the command could not run.
pub fn fail(message: impl Display) -> ! {
    eprintln!("fastscan: {message}");
    std::process::exit(2);
}

/// The value, or an end with a message that names `what` went wrong.
pub trait OrFail<T> {
    fn or_fail(self, what: impl Display) -> T;
}

impl<T, E: Display> OrFail<T> for Result<T, E> {
    fn or_fail(self, what: impl Display) -> T {
        self.unwrap_or_else(|error| fail(format_args!("{what}: {error}")))
    }
}

/// Reads the whole file, or ends with a message.
pub fn read(path: &str) -> Vec<u8> {
    std::fs::read(path).or_fail(format_args!("cannot read {path}"))
}

/// Ends with a message if there is nothing at `path`.
pub fn must_exist(path: &str) {
    if !Path::new(path).exists() {
        fail(format_args!("no such file or directory: {path}"));
    }
}

/// Command-line arguments, taken one at a time.
pub struct Args<'a> {
    args: &'a [String],
    next: usize,
    /// Value given as `--flag=value`.
    joined: Option<&'a str>,
}

impl<'a> Args<'a> {
    pub fn new(args: &'a [String]) -> Self {
        Self { args, next: 0, joined: None }
    }

    /// The next flag or positional argument. `--flag=value` counts as a flag with a value.
    pub fn take(&mut self) -> Option<&'a str> {
        if let Some(value) = self.joined {
            fail(format_args!("unexpected value '{value}' for {}", self.args[self.next - 1].split('=').next().unwrap_or_default()));
        }
        let arg = self.args.get(self.next)?;
        self.next += 1;
        if arg.starts_with("--")
            && let Some((flag, value)) = arg.split_once('=')
        {
            self.joined = Some(value);
            return Some(flag);
        }
        Some(arg)
    }

    /// The argument after this one, without taking it.
    pub fn peek(&self) -> Option<&'a str> {
        self.joined.or_else(|| self.args.get(self.next).map(String::as_str))
    }

    /// The value of `flag`, which must be there.
    pub fn value(&mut self, flag: &str) -> &'a str {
        if let Some(value) = self.joined.take() {
            return value;
        }
        let Some(value) = self.args.get(self.next) else { fail(format_args!("{flag} needs a value")) };
        self.next += 1;
        value
    }

    /// The value of `flag` as a number.
    pub fn number<T: FromStr>(&mut self, flag: &str) -> T {
        number(self.value(flag), flag)
    }
}

/// `text` as a number, or an end with a message that names `what` it is for.
pub fn number<T: FromStr>(text: &str, what: &str) -> T {
    text.parse().unwrap_or_else(|_| fail(format_args!("{what} needs a number, not '{text}'")))
}

/// The number of pairs `i + near <= j` among `count` items: what a search without an index would compare.
pub fn all_pairs(count: u64, near: u64) -> u64 {
    let own = count.saturating_sub(near.max(1));
    (own as u128 * (own as u128 + 1) / 2) as u64
}

/// Ends with a message unless `value` is above 0 and at most 1.
pub fn check_part(value: f64, what: &str) {
    if !(value > 0.0 && value <= 1.0) {
        fail(format_args!("{what} must be above 0 and at most 1, not {value}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_all_pairs() {
        for count in 0..12 {
            for near in 0..14 {
                let slow = (0..count).map(|i| (i + 1..count).filter(|j| i + near <= *j).count() as u64).sum::<u64>();
                assert_eq!(all_pairs(count, near), slow, "{count} {near}");
            }
        }
    }

    #[test]
    fn takes_flags_and_values() {
        let args: Vec<String> = ["in", "--threshold", "0.5", "--column=a=b", "-j", "3"].map(String::from).to_vec();
        let mut args = Args::new(&args);
        assert_eq!(args.take(), Some("in"));
        assert_eq!(args.take(), Some("--threshold"));
        assert_eq!(args.number::<f64>("--threshold"), 0.5);
        assert_eq!(args.take(), Some("--column"));
        assert_eq!(args.peek(), Some("a=b"));
        assert_eq!(args.value("--column"), "a=b");
        assert_eq!(args.take(), Some("-j"));
        assert_eq!(args.number::<usize>("-j"), 3);
        assert_eq!(args.take(), None);
    }
}
