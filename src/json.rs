//! Finds one value in a JSON object without building a tree.

use std::borrow::Cow;

/// What a record holds for a key.
#[derive(Clone, Debug, PartialEq)]
pub enum Field<'a> {
    /// The text of a string, or the source of a number, boolean, list or object.
    Text(Cow<'a, str>),
    /// The object lacks the key, or holds null.
    Missing,
    /// Not a complete JSON object.
    Invalid,
}

/// The value of `key` in the object `text`. Keys inside nested objects and strings do not count. Of
/// equal keys the last one counts, as in most parsers.
pub fn field<'a>(text: &'a str, key: &str) -> Field<'a> {
    let mut found = Field::Missing;
    let whole = members(text, |name, value| {
        if name == key {
            found = if value == "null" { Field::Missing } else { Field::Text(plain(value)) };
        }
    });
    if whole { found } else { Field::Invalid }
}

/// The keys of the object `text`.
pub fn keys(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    members(text, |name, _| out.push(name.to_string()));
    out
}

/// Gives each key and the source of its value to `see`. Returns whether `text` is a whole object.
fn members<'a>(text: &'a str, mut see: impl FnMut(&str, &'a str)) -> bool {
    let bytes = text.as_bytes();
    let mut at = space(bytes, 0);
    if bytes.get(at) != Some(&b'{') {
        return false;
    }
    at = space(bytes, at + 1);
    if bytes.get(at) == Some(&b'}') {
        return space(bytes, at + 1) == bytes.len();
    }
    loop {
        let Some(end) = string(bytes, at) else { return false };
        let name = plain(&text[at..end]);
        at = space(bytes, end);
        if bytes.get(at) != Some(&b':') {
            return false;
        }
        at = space(bytes, at + 1);
        let Some(end) = value(bytes, at) else { return false };
        see(&name, &text[at..end]);
        at = space(bytes, end);
        match bytes.get(at) {
            Some(b',') => at = space(bytes, at + 1),
            Some(b'}') => return space(bytes, at + 1) == bytes.len(),
            _ => return false,
        }
    }
}

fn space(bytes: &[u8], mut at: usize) -> usize {
    while matches!(bytes.get(at), Some(b' ' | b'\t' | b'\r' | b'\n')) {
        at += 1;
    }
    at
}

/// The end of the string that starts at `at`.
fn string(bytes: &[u8], at: usize) -> Option<usize> {
    if bytes.get(at) != Some(&b'"') {
        return None;
    }
    let mut at = at + 1;
    loop {
        match bytes.get(at)? {
            b'"' => return Some(at + 1),
            b'\\' => at += 2,
            _ => at += 1,
        }
    }
}

/// The end of the value that starts at `at`. Checks only that brackets match.
fn value(bytes: &[u8], at: usize) -> Option<usize> {
    match bytes.get(at)? {
        b'"' => string(bytes, at),
        b'{' | b'[' => {
            let mut open = Vec::new();
            let mut at = at;
            loop {
                match bytes.get(at)? {
                    b'"' => {
                        at = string(bytes, at)?;
                        continue;
                    }
                    b'{' => open.push(b'}'),
                    b'[' => open.push(b']'),
                    &close @ (b'}' | b']') => {
                        if open.pop() != Some(close) {
                            return None;
                        }
                        if open.is_empty() {
                            return Some(at + 1);
                        }
                    }
                    _ => {}
                }
                at += 1;
            }
        }
        _ => {
            let length = bytes[at..].iter().take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.')).count();
            (length > 0).then_some(at + length)
        }
    }
}

/// The text of a string, or the source of another value.
fn plain(source: &str) -> Cow<'_, str> {
    let Some(inner) = source.strip_prefix('"').and_then(|rest| rest.strip_suffix('"')) else { return Cow::Borrowed(source) };
    if !inner.contains('\\') {
        return Cow::Borrowed(inner);
    }
    let mut out = String::with_capacity(inner.len());
    let mut rest = inner;
    while let Some(at) = rest.find('\\') {
        out.push_str(&rest[..at]);
        let mut after = rest[at + 1..].chars();
        let kind = after.next().unwrap_or('\\');
        rest = after.as_str();
        match kind {
            'n' => out.push('\n'),
            'r' => out.push('\r'),
            't' => out.push('\t'),
            'b' => out.push('\u{8}'),
            'f' => out.push('\u{c}'),
            'u' => match unit(rest) {
                Some(high @ 0xd800..0xdc00) => {
                    rest = &rest[4..];
                    // Characters above U+FFFF are two units.
                    let low = rest.strip_prefix("\\u").and_then(unit).filter(|low| (0xdc00..0xe000).contains(low));
                    if let Some(low) = low {
                        rest = &rest[6..];
                        out.extend(char::from_u32(0x10000 + ((high - 0xd800) << 10) + (low - 0xdc00)));
                    } else {
                        out.push(char::REPLACEMENT_CHARACTER);
                    }
                }
                Some(code) => {
                    rest = &rest[4..];
                    out.push(char::from_u32(code).unwrap_or(char::REPLACEMENT_CHARACTER));
                }
                None => out.push(char::REPLACEMENT_CHARACTER),
            },
            other => out.push(other),
        }
    }
    out.push_str(rest);
    Cow::Owned(out)
}

/// The four hexadecimal digits at the start of `text`.
fn unit(text: &str) -> Option<u32> {
    let digits = text.get(..4).filter(|digits| digits.bytes().all(|b| b.is_ascii_hexdigit()))?;
    u32::from_str_radix(digits, 16).ok()
}

/// Appends `text` to a JSON string, with escapes where needed.
pub fn escape(text: &str) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c < ' ' => write!(out, "\\u{:04x}", c as u32).unwrap(),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(source: &str, key: &str) -> String {
        match field(source, key) {
            Field::Text(text) => text.into_owned(),
            other => panic!("{other:?} in {source}"),
        }
    }

    #[test]
    fn only_own_keys_count() {
        assert_eq!(text(r#"{"meta":{"text":"no"},"text":"yes"}"#, "text"), "yes");
        assert_eq!(text(r#"{"a":"\"text\":\"no\"","list":[{"text":"no"}], "text" : "yes" }"#, "text"), "yes");
        assert_eq!(text(r#"{"te\u0078t":"yes"}"#, "text"), "yes");
        assert_eq!(field(r#"{"meta":{"text":"no"}}"#, "text"), Field::Missing);
        assert_eq!(field(r#"{"text":null}"#, "text"), Field::Missing);
        assert_eq!(field("{}", "text"), Field::Missing);
    }

    #[test]
    fn other_values_keep_their_source() {
        assert_eq!(text(r#"{"n":-1.5e3,"b":true}"#, "n"), "-1.5e3");
        assert_eq!(text(r#"{"l":[1,{"a":"]"}],"b":true}"#, "l"), r#"[1,{"a":"]"}]"#);
        assert_eq!(keys(r#"{"n":-1.5e3,"b":[{"c":1}]}"#), ["n", "b"]);
    }

    #[test]
    fn escapes() {
        assert_eq!(text(r#"{"t":"a\n\t\b\f\/\\\"\u00e9\ud83d\ude00z"}"#, "t"), "a\n\t\u{8}\u{c}/\\\"é😀z");
        assert_eq!(text(r#"{"t":"\ud83dx\u12"}"#, "t"), "\u{fffd}x\u{fffd}12");
        let odd = "a\"\\\n\u{1}é😀";
        assert_eq!(text(&format!("{{\"t\":\"{}\"}}", escape(odd)), "t"), odd);
    }

    #[test]
    fn broken_objects() {
        for source in ["", "text", "{", r#"{"a""#, r#"{"a":"#, r#"{"a":"b"#, r#"{"a":"b\"#, r#"{"a":[1}"#, r#"{"a":1}x"#, r#"{"a":1,}"#, r#"["a"]"#] {
            assert_eq!(field(source, "a"), Field::Invalid, "{source}");
        }
    }
}
