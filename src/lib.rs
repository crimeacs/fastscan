//! Finds similar pairs across a collection. Candidate selection can miss matches.
//!
//! Items are rows of 2,048 bits. [`alike::alike`] and [`alike::alike_into`] take rows in any order,
//! [`alike::alike_file`] scans multi-million-row sketch files out-of-core in bounded RAM,
//! [`alike::cross`] and [`alike::cross_into`] compare two sets without copying inputs, [`alike::Index`]
//! takes rows one at a time, and [`join::join`] is for rows in time order. The functions in [`encode`]
//! turn text, sets, vectors and other fingerprints into rows.
//!
//! ```
//! use fastscan::{alike, encode};
//!
//! let texts = [
//!     "The quick brown fox jumps over the lazy dog near the quiet river bank today",
//!     "Quantum chromodynamics describes the strong interaction between quarks and gluons",
//!     "The quick brown fox jumps over the lazy dog near the quiet river bank again",
//! ];
//! let rows: Vec<u8> = texts.iter().flat_map(|text| encode::oph_text(text, 3)).collect();
//! let pairs = alike::alike(&rows, encode::oph_bit_threshold(0.7), 4);
//! assert_eq!(pairs.len(), 1);
//! assert_eq!((pairs[0].0, pairs[0].1), (0, 2));
//! ```

pub mod alike;
pub mod atlas;
#[doc(hidden)]
pub mod cli;
pub mod clones;
pub mod dedup;
pub mod discover;
pub mod encode;
pub mod exact;
pub mod fingerprint;
pub mod grow;
pub mod ignore;
pub mod join;
pub mod json;
pub mod mars;
pub mod mseed;
pub mod par;
pub mod pmdm;
pub mod proteins;
pub mod quant;
pub mod search;
pub mod seeds;
pub mod simd;
pub mod starts;
pub mod studio;
pub mod vast;
