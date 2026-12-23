//! Sub-second near-duplicate code clone detector, million-doc JSONL fuzzy deduplicator,
//! and billion-pair binary/Tanimoto similarity search.

pub mod alike;
pub mod clones;
pub mod dedup;
pub mod encode;
pub mod fingerprint;
pub mod grow;
pub mod join;
pub mod par;
pub mod search;
pub mod seeds;
pub mod simd;
