//! Which proteins of TrEMBL count as fragments and as unnamed.
pub fn fragment(name: &str) -> bool { name.contains("(Fragment)") || name.contains("(Fragments)") }

/// The same rule for "unnamed" as in the first sweep.
pub fn unnamed(name: &str) -> bool {
    let n = name.trim().to_ascii_lowercase();
    let starts = ["uncharacterized ", "putative uncharacterized ", "hypothetical protein", "conserved hypothetical", "unnamed protein",
        "predicted protein", "protein of unknown function", "domain of unknown function", "upf0", "protein kiaa"];
    n.is_empty() || n == "protein" || starts.iter().any(|s| n.starts_with(s))
        || n.starts_with("duf") && (n.contains("domain-containing") || n.contains("family protein") || n.len() <= 12)
        || n.strip_prefix("orf").is_some_and(|r| r.is_empty() || matches!(r.as_bytes()[0], b'0'..=b'9' | b' ' | b'_'))
        || n.starts_with("protein c") && n.contains("orf")
}
