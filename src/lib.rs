//! Finds all similar pairs among millions of items without comparing them all.
//!
//! Items are rows of 2,048 bits. [`alike::alike`] takes rows in any order, [`alike::cross`] compares two
//! sets, [`alike::Index`] takes rows one at a time, and [`join::join`] is for rows in time order. The
//! functions in [`encode`] turn text, sets, vectors and other fingerprints into rows.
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
#[doc(hidden)]
pub mod cli;
pub mod clones;
pub mod dedup;
pub mod encode;
pub mod fingerprint;
pub mod grow;
pub mod ignore;
pub mod join;
pub mod json;
pub mod par;
pub mod search;
pub mod seeds;
pub mod simd;
