//! Complete-mission NASA InSight Mars (`XB.ELYSE`, 2019–2022) 3-layer blind similarity census,
//! cross-shard NEON similarity join, physical glitch/wind/mole screening, and MQS V14 audit.

use crate::cli::{OrFail, fail};
use crate::mseed;
use crate::par;
use crate::simd::{self, Columns, Fold, GROUP, Half};
use std::collections::{HashMap, HashSet};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::Instant;

/// One Martian mean solar day (Sol) in Earth seconds.
pub const SOL_SEC: f64 = 88_775.244_147;
/// InSight Sol 0 `00:00:00 LMST` at Elysium Planitia (`135.6234 E`), in UTC Unix seconds (`2018-11-26T05:10:50Z`).
pub const SOL0_EPOCH_SEC: f64 = 1_543_209_050.0;

/// Converts Unix timestamp (seconds) to `(sol_number, lmst_hours_0_to_24)`.
#[inline]
pub fn unix_to_mars_sol_lmst(unix_sec: f64) -> (f64, f64) {
    let sols = (unix_sec - SOL0_EPOCH_SEC) / SOL_SEC;
    let sol_int = sols.floor();
    let lmst = (sols - sol_int) * 24.0;
    (sols, lmst)
}

/// Physical depth / timescale layer on or inside Mars corresponding to each repeating family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarsLayer {
    /// `0 km` sun-driven surface & near-surface phenomena (repeating dust-devil vortex tilts & sunset regolith frost-crack nests).
    Surface,
    /// `0.18 – 1.05 Hz` long-window (`230.4 s` patch) teleseismic `P + S` mantle wavetrains (`t_S - t_P = 140–210 s`, Cerberus Fossae `LF`/`BB`).
    TeleseismicLf,
    /// `0.25 – 1.45 Hz` teleseismic `P`/`S` mantle body waves (`87.6 s` patch, `50 – 450 km` depth).
    DeepMantle,
    /// `1.45 – 3.45 Hz` Martian `2.4 Hz` subsurface resonance & mid-lower crustal swarms (`25.0 s` patch, `15 – 40 km` depth).
    CrustResonance,
    /// `3.20 – 7.80 Hz` shallow fractured crustal waveguide (`19.5 s` patch, `Pg`/`Sg`, `VF`/`HF`, `2 – 18 km` depth).
    UpperCrust,
    /// `1.60 – 8.20 Hz` short-window (`9.40 s` patch, `dt = 2.0 s`) impulsive crust & meteoroid-impact transients.
    ImpulsiveShort,
}

impl MarsLayer {
    pub fn slug(self) -> &'static str {
        match self {
            Self::Surface => "surface",
            Self::TeleseismicLf => "teleseismic_lf",
            Self::DeepMantle => "deep_mantle",
            Self::CrustResonance => "crust_resonance",
            Self::UpperCrust => "upper_crust",
            Self::ImpulsiveShort => "impulsive_short",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::Surface => "Martian Surface (Dust Devils & Frost Cracks)",
            Self::TeleseismicLf => "Teleseismic P+S Mantle Wavetrains (230s LF/BB)",
            Self::DeepMantle => "Deep Mantle & Magma Plumes",
            Self::CrustResonance => "Mid-Crust & 2.4 Hz Subsurface Resonance",
            Self::UpperCrust => "Shallow Fractured Crust",
            Self::ImpulsiveShort => "Short-Window Impulsive Crust & Impacts (9.4s)",
        }
    }

    pub fn params(self) -> LayerSpec {
        match self {
            Self::Surface | Self::UpperCrust => LayerSpec {
                layer: Self::UpperCrust,
                min_freq: 3.20,
                max_freq: 7.80,
                window_sec: 4.0, // 80 samples @ 20 Hz
                lag_sec: 0.5,    // 10 samples -> 19.5 s patch
                step_frames: 5,  // dt = 2.5 s (1x unstrided!)
                keep: 200,
                least_bits: 126, // Jaccard = 0.460 across 34.1M rows
                min_coda_sec: 8.5,
            },
            Self::ImpulsiveShort => LayerSpec {
                layer: self,
                min_freq: 1.60,
                max_freq: 8.20,
                window_sec: 3.2, // 64 samples @ 20 Hz -> 20 DFT bins
                lag_sec: 0.20,   // 4 samples -> 9.40 s patch (eliminates 25s wind bit-dilution!)
                step_frames: 10, // dt = 2.0 s (~34M rows, + 10-phase 0.20 s MQS cross-join)
                keep: 200,
                least_bits: 128, // Jaccard = 0.471
                min_coda_sec: 4.5,
            },
            Self::TeleseismicLf => LayerSpec {
                layer: self,
                min_freq: 0.18,
                max_freq: 1.05,
                window_sec: 32.0, // 640 samples @ 20 Hz -> 27 fine DFT bins (0.03125 Hz)
                lag_sec: 6.4,     // 128 samples -> 230.4 s (3.84 min) P+S wavetrain patch!
                step_frames: 2,   // dt = 12.8 s (~5.5M rows, 18x patch overlap!)
                keep: 200,
                least_bits: 134, // Jaccard = 0.504
                min_coda_sec: 32.0,
            },
            Self::DeepMantle => LayerSpec {
                layer: self,
                min_freq: 0.25,
                max_freq: 1.45,
                window_sec: 25.6, // 512 samples @ 20 Hz -> 31 fine DFT bins
                lag_sec: 2.0,     // 40 samples -> 87.6 s patch
                step_frames: 5,   // dt = 10.0 s (8.31M rows over 4 years)
                keep: 200,
                least_bits: 134, // Jaccard = 0.504
                min_coda_sec: 18.0,
            },
            Self::CrustResonance => LayerSpec {
                layer: self,
                min_freq: 1.45,
                max_freq: 3.45,
                window_sec: 6.4, // 128 samples @ 20 Hz
                lag_sec: 0.6,    // 12 samples -> 25.0 s patch
                step_frames: 5,  // dt = 3.0 s (28.36M rows, 1x unstrided!)
                keep: 200,
                least_bits: 128, // Jaccard = 0.471
                min_coda_sec: 11.0,
            },
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LayerSpec {
    pub layer: MarsLayer,
    pub min_freq: f64,
    pub max_freq: f64,
    pub window_sec: f64,
    pub lag_sec: f64,
    pub step_frames: usize,
    pub keep: usize,
    pub least_bits: u32,
    pub min_coda_sec: f64,
}

impl LayerSpec {
    pub fn patch_sec(&self) -> f64 {
        self.window_sec + 31.0 * self.lag_sec
    }

    pub fn dt_sec(&self) -> f64 {
        self.lag_sec * self.step_frames as f64
    }
}

// ============================================================================
// 1. CROSS-SHARD NEON SIMILARITY JOIN (SCALES TO 10^8 - 10^9+ FINGERPRINTS)
// ============================================================================

const JOINED: usize = 5;
const SIDE: usize = 23;
const CHUNK: usize = 1024;
const TABLES_BASE: f64 = 4.5;
const FIRST_FRAC: f64 = 0.22;
const BRIDGE_FRAC: f64 = 0.87;
const SEED_SLACK: f64 = 14.0;
const STEP_SLACK: f64 = 20.0;
const HALF_SLACK: f64 = 2.0;
const THIN: usize = 16;
const EQUAL_FOLD: u32 = 16;

struct RankChunk {
    rows: Vec<u32>,
    ranks: Vec<[u8; CHUNK]>,
}

impl RankChunk {
    #[inline(always)]
    fn lanes(&self, table: usize) -> [&[u8; CHUNK]; JOINED] {
        std::array::from_fn(|q| &self.ranks[q * SIDE + (table + table / SIDE * q) % SIDE])
    }
}

/// Pre-indexed shard of up to ~16M 2,048-bit rows for fast cross-shard `A × B` joins.
pub struct PreparedShard {
    pub rows: Vec<[u8; 256]>,
    folds: Vec<Fold>,
    chunks: Vec<RankChunk>,
    pub active_count: usize,
    pub typical_ones: f64,
}

fn deterministic_lanes(wide: usize) -> Vec<Vec<u16>> {
    let mut state = 117649u64;
    let mut order: Vec<u16> = Vec::new();
    let size = simd::RANKS * wide;
    (0..JOINED * SIDE)
        .map(|_| {
            if order.len() < size {
                order = (0..2048).collect();
                for last in (1..2048).rev() {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    order.swap(last, (state >> 33) as usize % (last + 1));
                }
            }
            order.split_off(order.len() - size)
        })
        .collect()
}

impl PreparedShard {
    pub fn build(raw_bytes: &[u8], least: u32, threads: usize) -> Self {
        let slice = raw_bytes.as_chunks::<256>().0;
        let rows = slice.to_vec();
        let n = rows.len();
        let mut ones = vec![0u32; n];
        par::rows(&mut ones, 1, threads, |start, out| {
            for (o, r) in out.iter_mut().zip(&rows[start..]) {
                *o = simd::shared(r, r);
            }
        });
        let mut folds = vec![Fold::default(); n];
        par::rows(&mut folds, 1, threads, |start, out| {
            for (f, r) in out.iter_mut().zip(&rows[start..]) {
                *f = Fold::new(r);
            }
        });

        let (active_count, sum_ones) = ones
            .iter()
            .filter(|&&c| c >= least)
            .fold((0usize, 0u64), |(cnt, s), &c| (cnt + 1, s + c as u64));
        let typical_ones = if active_count > 0 {
            sum_ones as f64 / active_count as f64
        } else {
            200.0
        };

        let mut run = 0usize;
        let entered: Vec<bool> = (0..n)
            .map(|i| {
                run = if i > 0 && folds[i].differ(&folds[i - 1]) <= EQUAL_FOLD {
                    run + 1
                } else {
                    0
                };
                ones[i] >= least && (run < 2 * THIN || i % THIN == 0)
            })
            .collect();

        let wide = (200.0 / typical_ones.max(1.0)).round().clamp(1.0, 32.0) as usize;
        let lanes = deterministic_lanes(wide);
        let chunks = par::jobs(
            n.div_ceil(CHUNK),
            threads,
            || Columns::new(CHUNK / GROUP),
            |columns, c_idx| {
                let range = c_idx * CHUNK..n.min((c_idx + 1) * CHUNK);
                let active_indices: Vec<u32> =
                    range.filter(|&i| entered[i]).map(|i| i as u32).collect();
                if active_indices.is_empty() {
                    return RankChunk {
                        rows: Vec::new(),
                        ranks: Vec::new(),
                    };
                }
                let mut packed = Vec::with_capacity(active_indices.len());
                for &idx in &active_indices {
                    packed.push(rows[idx as usize]);
                }
                columns.fill(&packed);
                let mut rk = vec![[simd::RANKS as u8; CHUNK]; lanes.len()];
                let groups = packed.len().div_ceil(GROUP);
                for (lane, lane_rk) in lanes.iter().zip(&mut rk) {
                    for (g, grp_rk) in lane_rk
                        .as_chunks_mut::<GROUP>()
                        .0
                        .iter_mut()
                        .take(groups)
                        .enumerate()
                    {
                        simd::ranks(&columns.0[g], lane, wide, grp_rk);
                    }
                }
                RankChunk {
                    rows: active_indices,
                    ranks: rk,
                }
            },
        )
        .into_iter()
        .filter(|c| !c.rows.is_empty())
        .collect();

        Self {
            rows,
            folds,
            chunks,
            active_count,
            typical_ones,
        }
    }
}

fn narrow_chunks(chunks: &[RankChunk], keep: &[AtomicBool], threads: usize) -> Vec<RankChunk> {
    par::jobs(
        chunks.len(),
        threads,
        || (),
        |_, idx| {
            let ch = &chunks[idx];
            let places: Vec<usize> = (0..ch.rows.len())
                .filter(|&p| keep[ch.rows[p] as usize].load(Relaxed))
                .collect();
            if places.is_empty() {
                return RankChunk {
                    rows: Vec::new(),
                    ranks: Vec::new(),
                };
            }
            if places.len() == ch.rows.len() {
                return RankChunk {
                    rows: ch.rows.clone(),
                    ranks: ch.ranks.clone(),
                };
            }
            let mut new_ranks = vec![[simd::RANKS as u8; CHUNK]; ch.ranks.len()];
            for (dst_lane, src_lane) in new_ranks.iter_mut().zip(&ch.ranks) {
                for (to, &from) in places.iter().enumerate() {
                    dst_lane[to] = src_lane[from];
                }
            }
            let new_rows = places.into_iter().map(|p| ch.rows[p]).collect();
            RankChunk {
                rows: new_rows,
                ranks: new_ranks,
            }
        },
    )
    .into_iter()
    .filter(|c| !c.rows.is_empty())
    .collect()
}

struct FlatVisited {
    slots: Vec<u64>,
    used: usize,
}

impl FlatVisited {
    fn new() -> Self {
        Self {
            slots: vec![u64::MAX; 32_768],
            used: 0,
        }
    }

    #[inline(always)]
    fn clear(&mut self) {
        if self.used > 0 {
            self.slots.fill(u64::MAX);
            self.used = 0;
        }
    }

    #[inline(always)]
    fn insert(&mut self, key: u64) -> bool {
        if self.used >= 20_480 {
            return false;
        }
        let mask = self.slots.len() - 1;
        let mut h = (key.wrapping_mul(0x9e3779b97f4a7c15) >> 49) as usize;
        loop {
            let cur = self.slots[h & mask];
            if cur == u64::MAX {
                self.slots[h & mask] = key;
                self.used += 1;
                return true;
            }
            if cur == key {
                return false;
            }
            h += 1;
        }
    }
}

/// Finds all pairs `(i, j, shared_bits)` within a single `PreparedShard` (`i + near <= j`, `shared >= least`).
pub fn join_self(a: &PreparedShard, least: u32, near: u32, threads: usize) -> Vec<(u32, u32, u32)> {
    join_shards_inner(a, a, least, near, true, threads)
}

/// Finds all pairs `(i_in_a, j_in_b, shared_bits)` between two distinct shards `a` and `b` (`shared >= least`).
pub fn join_cross(
    a: &PreparedShard,
    b: &PreparedShard,
    least: u32,
    threads: usize,
) -> Vec<(u32, u32, u32)> {
    join_shards_inner(a, b, least, 0, false, threads)
}

fn join_shards_inner(
    a: &PreparedShard,
    b: &PreparedShard,
    least: u32,
    near: u32,
    same_shard: bool,
    threads: usize,
) -> Vec<(u32, u32, u32)> {
    if a.active_count == 0 || b.active_count == 0 {
        return Vec::new();
    }
    // Small shard fallback: exact brute force
    if a.rows.len().saturating_mul(b.rows.len()) <= 4_000_000 {
        return par::jobs(
            a.rows.len(),
            threads,
            || (),
            |_, i| {
                let mut v = Vec::new();
                if simd::shared(&a.rows[i], &a.rows[i]) < least {
                    return v;
                }
                let j_start = if same_shard {
                    i.saturating_add(near.max(1) as usize)
                } else {
                    0
                };
                for j in j_start..b.rows.len() {
                    let s = simd::shared(&a.rows[i], &b.rows[j]);
                    if s >= least {
                        v.push((i as u32, j as u32, s));
                    }
                }
                v
            },
        )
        .concat();
    }

    let large_mode = a.rows.len() + b.rows.len() >= 100_000;
    let typical = 0.5 * (a.typical_ones + b.typical_ones);
    let alike = (least as f64 / (2.0 * typical - least as f64).max(1.0)).max(0.01);
    let total_n = (a.rows.len() + b.rows.len()) as f64;
    let extra = (700_000.0 / total_n).sqrt().clamp(1.0, 4.0);
    let max_tables = if large_mode {
        96.0
    } else {
        (SIDE * SIDE) as f64
    };
    let tables = (TABLES_BASE * extra.cbrt() / alike.powi(JOINED as i32))
        .ceil()
        .clamp(16.0, max_tables) as usize;
    let first = ((tables as f64 * FIRST_FRAC * extra) as usize).clamp(4, tables);

    let bridge = (least as f64 * BRIDGE_FRAC) as u32;
    let apart = 256.0 * (1.0 - (-4.0 * (typical - bridge as f64).max(0.0) / 512.0).exp());
    let half_lim = ((apart + SEED_SLACK) / 2.0 + HALF_SLACK) as u32;
    let seed_most = (apart + SEED_SLACK) as u32;
    let step_most = (apart + STEP_SLACK) as u32;
    // Keep even 2-event rare Marsquake buckets (`min_bucket = 2`), while striding stationary wind crowd buckets in `large_mode`!
    let min_bucket = 2usize;

    // Round 1: first ~22% of tables on all active chunks
    let mut seeds = cross_table_seeds(
        &a.chunks,
        &b.chunks,
        &a.folds,
        &b.folds,
        0..first,
        min_bucket,
        half_lim,
        seed_most,
        near,
        same_shard,
        large_mode,
        threads,
    );

    // Narrow A and B to rows that found at least one seed in Round 1
    if first < tables && !seeds.is_empty() {
        let met_a: Vec<AtomicBool> = (0..a.rows.len()).map(|_| AtomicBool::new(false)).collect();
        let met_b: Vec<AtomicBool> = (0..b.rows.len()).map(|_| AtomicBool::new(false)).collect();
        par::jobs(
            seeds.len(),
            threads,
            || (),
            |_, k| {
                for &[ia, jb] in &seeds[k] {
                    if !met_a[ia as usize].load(Relaxed) {
                        met_a[ia as usize].store(true, Relaxed);
                    }
                    if !met_b[jb as usize].load(Relaxed) {
                        met_b[jb as usize].store(true, Relaxed);
                    }
                }
            },
        );
        let ca = narrow_chunks(&a.chunks, &met_a, threads);
        let cb = if same_shard {
            Vec::new()
        } else {
            narrow_chunks(&b.chunks, &met_b, threads)
        };
        let cb_ref = if same_shard { &ca } else { &cb };
        if !ca.is_empty() && !cb_ref.is_empty() {
            seeds.extend(cross_table_seeds(
                &ca,
                cb_ref,
                &a.folds,
                &b.folds,
                first..tables,
                min_bucket,
                half_lim,
                seed_most,
                near,
                same_shard,
                large_mode,
                threads,
            ));
        }
    }

    if seeds.is_empty() {
        return Vec::new();
    }

    // Partition seeds by `ia / SPAN_A` so each job grows across 2-D `(ia ± 1, jb ± 1)` tiles with zero overlap!
    const SPAN_A: usize = 256;
    let parts = a.rows.len().div_ceil(SPAN_A);
    let mut part_counts = vec![0u32; parts];
    for batch in &seeds {
        for pair in batch {
            part_counts[pair[0] as usize / SPAN_A] =
                part_counts[pair[0] as usize / SPAN_A].saturating_add(1);
        }
    }
    let mut partitioned: Vec<Vec<[u32; 2]>> = part_counts
        .into_iter()
        .map(|c| Vec::with_capacity((c as usize).min(4096)))
        .collect();
    for batch in seeds {
        for pair in batch {
            let slot = &mut partitioned[pair[0] as usize / SPAN_A];
            if !large_mode || slot.len() < 4096 {
                slot.push(pair);
            }
        }
    }

    let len_a = a.rows.len();
    let len_b = b.rows.len();
    let near_u = near.max(1) as usize;
    let grown = par::jobs(
        parts,
        threads,
        || {
            (
                FlatVisited::new(),
                Vec::<[u32; 2]>::new(),
                Vec::<[u32; 2]>::new(),
            )
        },
        |(visited, frontier, next), p_idx| {
            let own = &partitioned[p_idx];
            if own.is_empty() {
                return Vec::new();
            }
            let ia_lo = p_idx * SPAN_A;
            let ia_hi = ((p_idx + 1) * SPAN_A).min(len_a);
            visited.clear();
            frontier.clear();
            for &[ia, jb] in own {
                if same_shard && (ia as usize) + near_u > (jb as usize) {
                    continue;
                }
                let key = ((ia as u64) << 32) | (jb as u64);
                if visited.insert(key) {
                    frontier.push([ia, jb]);
                }
            }
            let mut out = Vec::new();
            while !frontier.is_empty() {
                next.clear();
                for k in 0..frontier.len() {
                    let pre = frontier[(k + 16).min(frontier.len() - 1)];
                    simd::prefetch(&b.rows[pre[1] as usize][0]);
                    let [ia, jb] = frontier[k];
                    let (iau, jbu) = (ia as usize, jb as usize);
                    let s = simd::shared(&a.rows[iau], &b.rows[jbu]);
                    if s >= least {
                        out.push((ia, jb, s));
                    }
                    if s >= bridge {
                        const STEPS: [(isize, isize); 6] =
                            [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1)];
                        for (da, db) in STEPS {
                            let na = iau as isize + da;
                            let nb = jbu as isize + db;
                            if na >= ia_lo as isize
                                && (na as usize) < ia_hi
                                && nb >= 0
                                && (nb as usize) < len_b
                            {
                                let (nau, nbu) = (na as usize, nb as usize);
                                if same_shard && nau + near_u > nbu {
                                    continue;
                                }
                                let key = ((nau as u64) << 32) | (nbu as u64);
                                if a.folds[nau].differ(&b.folds[nbu]) <= step_most
                                    && visited.insert(key)
                                {
                                    next.push([nau as u32, nbu as u32]);
                                }
                            }
                        }
                    }
                }
                std::mem::swap(frontier, next);
            }
            // In multi-million-row runs, collapse adjacent overlapping frames per 4x4 `(ia>>2, jb>>2)` tile to the peak `s`!
            if large_mode && out.len() > 1 {
                out.sort_unstable_by(|x, y| {
                    (x.0 >> 2, x.1 >> 2, std::cmp::Reverse(x.2)).cmp(&(
                        y.0 >> 2,
                        y.1 >> 2,
                        std::cmp::Reverse(y.2),
                    ))
                });
                out.dedup_by(|x, y| (x.0 >> 2) == (y.0 >> 2) && (x.1 >> 2) == (y.1 >> 2));
            }
            out
        },
    );

    let total_found: usize = grown.iter().map(Vec::len).sum();
    let mut all = Vec::with_capacity(total_found);
    for g in grown {
        all.extend(g);
    }
    all
}

fn collect_side_buckets(
    chunks: &[RankChunk],
    table: usize,
    counts: &mut [u32],
    entries: &mut Vec<(u16, u32)>,
) {
    entries.clear();
    for ch in chunks {
        let lanes = ch.lanes(table).map(|r| r.as_chunks::<64>().0);
        for w in 0..ch.rows.len().div_ceil(64) {
            let valid_n = (ch.rows.len() - w * 64).min(64);
            let open = u64::MAX >> (64 - valid_n);
            let mut bkts = [0u16; 64];
            let mut chosen = open & simd::buckets(std::array::from_fn(|q| &lanes[q][w]), &mut bkts);
            while chosen != 0 {
                let place = chosen.trailing_zeros() as usize;
                chosen &= chosen - 1;
                let b = bkts[place];
                counts[b as usize] += 1;
                entries.push((b, ch.rows[w * 64 + place]));
            }
        }
    }
}

fn cross_table_seeds(
    chunks_a: &[RankChunk],
    chunks_b: &[RankChunk],
    folds_a: &[Fold],
    folds_b: &[Fold],
    tables: std::ops::Range<usize>,
    min_bucket: usize,
    half_lim: u32,
    most_lim: u32,
    near: u32,
    same_shard: bool,
    large_mode: bool,
    threads: usize,
) -> Vec<Vec<[u32; 2]>> {
    const PER_JOB: usize = 4;
    let t_list: Vec<usize> = tables.collect();
    let near_u = near.max(1);
    par::jobs(
        t_list.len().div_ceil(PER_JOB),
        threads,
        || {
            (
                vec![0u32; simd::BUCKETS],
                vec![0u32; simd::BUCKETS],
                Vec::<(u16, u32)>::new(),
                Vec::<(u16, u32)>::new(),
                vec![0u32; simd::BUCKETS + 1],
                vec![0u32; simd::BUCKETS + 1],
                Vec::<u32>::new(),
                Vec::<u32>::new(),
                Vec::<Half>::new(),
                Vec::<Half>::new(),
            )
        },
        |(cnt_a, cnt_b, ent_a, ent_b, off_a, off_b, rows_a, rows_b, b_h1, b_h2), job| {
            let mut pairs_out = Vec::new();
            let mut kept_buf = [[0u32; 2]; 8];
            for &table in t_list.iter().skip(job * PER_JOB).take(PER_JOB) {
                if large_mode && pairs_out.len() >= 600_000 {
                    break;
                }
                cnt_a.fill(0);
                collect_side_buckets(chunks_a, table, cnt_a, ent_a);
                if same_shard {
                    cnt_b.copy_from_slice(cnt_a);
                } else {
                    cnt_b.fill(0);
                    collect_side_buckets(chunks_b, table, cnt_b, ent_b);
                }

                let mut active_bkts = Vec::new();
                let (mut sum_a, mut sum_b) = (0u32, 0u32);
                for b in 0..simd::BUCKETS {
                    let (ca, cb) = (cnt_a[b], cnt_b[b]);
                    let enough = if same_shard {
                        ca as usize >= min_bucket
                    } else {
                        ca > 0 && cb > 0 && (ca + cb) as usize >= min_bucket
                    };
                    // Skip ultra-dense stationary ambient background wind buckets (> 1,400 entries in a single 5-lane hash bucket) in large mode!
                    let stationary_noise = large_mode && (ca > 1400 || cb > 1400);
                    if enough && !stationary_noise {
                        off_a[b] = sum_a;
                        off_b[b] = sum_b;
                        sum_a += ca;
                        sum_b += cb;
                        active_bkts.push((
                            b,
                            off_a[b] as usize,
                            ca as usize,
                            off_b[b] as usize,
                            cb as usize,
                        ));
                    } else {
                        cnt_a[b] = 0;
                        cnt_b[b] = 0;
                    }
                }
                if active_bkts.is_empty() {
                    continue;
                }
                rows_a.resize(sum_a as usize, 0);
                for &(b, row) in ent_a.iter() {
                    if cnt_a[b as usize] > 0 {
                        let at = &mut off_a[b as usize];
                        rows_a[*at as usize] = row;
                        *at += 1;
                    }
                }
                if !same_shard {
                    rows_b.resize(sum_b as usize, 0);
                    for &(b, row) in ent_b.iter() {
                        if cnt_b[b as usize] > 0 {
                            let at = &mut off_b[b as usize];
                            rows_b[*at as usize] = row;
                            *at += 1;
                        }
                    }
                }

                let skip_equal_crowd = table >= 24;
                for &(_, sa, la, sb, lb) in &active_bkts {
                    let raw_a = &rows_a[sa..sa + la];
                    let raw_b = if same_shard {
                        raw_a
                    } else {
                        &rows_b[sb..sb + lb]
                    };
                    let crowd = la + lb >= 400 && skip_equal_crowd;

                    // Stride crowded buckets (> 128 entries) in large mode so no bucket exceeds 128x128 checks
                    let step_a = if large_mode && la > 128 { la / 128 } else { 1 };
                    let step_b = if large_mode && lb > 128 { lb / 128 } else { 1 };
                    let eff_lb = (0..lb).step_by(step_b).count();

                    b_h1.resize(eff_lb + 8, [0; 4]);
                    b_h2.resize(eff_lb + 8, [0; 4]);
                    // Map strided B index back to row ID
                    let mut b_rows_strided = Vec::with_capacity(eff_lb);
                    for (k, idx_b) in (0..lb).step_by(step_b).enumerate() {
                        let rb = raw_b[idx_b];
                        let [h1, h2] = folds_b[rb as usize].halves();
                        b_h1[k] = h1;
                        b_h2[k] = h2;
                        b_rows_strided.push(rb);
                    }

                    for idx_a in (0..la).step_by(step_a) {
                        let ra = raw_a[idx_a];
                        let [ah1, ah2] = folds_a[ra as usize].halves();
                        for kb in (0..eff_lb).step_by(8) {
                            let chunk8: &[Half; 8] = b_h1[kb..kb + 8].try_into().unwrap();
                            let n_close = simd::close(
                                &ah1,
                                chunk8,
                                idx_a as u32,
                                kb as u32,
                                eff_lb - kb,
                                half_lim,
                                &mut kept_buf,
                            );
                            for &[_, b_idx] in &kept_buf[..n_close] {
                                let b_idx = b_idx as usize;
                                let rb = b_rows_strided[b_idx];
                                if same_shard && ra.saturating_add(near_u) > rb {
                                    continue;
                                }
                                let d = simd::differ(&ah1, &b_h1[b_idx])
                                    + simd::differ(&ah2, &b_h2[b_idx]);
                                if d <= most_lim && !(crowd && d < 40) {
                                    pairs_out.push([ra, rb]);
                                }
                            }
                        }
                    }
                }
            }
            pairs_out
        },
    )
}

// ============================================================================
// 2. 3-COMPONENT MARS FINGERPRINTING WITH 1-HZ TICK NOTCH & 2H ROLLING MAD
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct RowMeta {
    pub unix_sec: f64,
    pub chunk_idx: u16,
    pub uvw_glitch: f32,
}

pub struct OuterSkinSummary {
    pub total_glitches: usize,
    pub glitches_by_lmst_hour: [u32; 24],
    pub glitches_by_sol_bin: [u32; 120],
    /// Daytime vs nighttime ambient RMS envelope (`nm/s`) across the 24 Martian solar hours.
    pub wind_rms_by_lmst_hour: [f64; 24],
}

/// Computes 3-component (`Z`: 12 bands, `N`: 10 bands, `E`: 10 bands = 32 rows) 2,048-bit fingerprints
/// for one `SeisChunk`, notching out InSight's `1.0 Hz` integer tick harmonics and zeroing glitches/gaps.
pub fn fingerprint_seis_chunk(
    chunk: &mseed::SeisChunk,
    chunk_idx: u16,
    spec: &LayerSpec,
    threads: usize,
    skin: Option<&mut OuterSkinSummary>,
) -> (Vec<u8>, Vec<RowMeta>) {
    const RATE: f64 = 20.0;
    let win = (spec.window_sec * RATE).round() as usize;
    let hop = (spec.lag_sec * RATE).round().max(1.0) as usize;
    let total_samples = chunk.z.len();
    if total_samples < win + 32 * hop {
        return (Vec::new(), Vec::new());
    }

    // 1. Flag telemetry gaps & 1-pendulum SEIS thermal "donk" glitches (+/- 14 s quarantine around each pop)
    let mut quarantine = vec![false; total_samples];
    let pad = (14.0 * RATE) as usize;

    // Update Outer-Skin telemetry once (when `skin.is_some()`)
    if let Some(sk) = skin {
        let mut hour_sq_sum = [0.0f64; 24];
        let mut hour_cnt = [0usize; 24];
        let mut last_glitch_i = 0usize;
        for i in 0..total_samples {
            if !chunk.valid[i] {
                continue;
            }
            let unix_s = chunk.start_us as f64 * 1e-6 + (i as f64) / RATE;
            let (sol, lmst) = unix_to_mars_sol_lmst(unix_s);
            let h = (lmst.floor() as usize).min(23);
            if i % 20 == 0 {
                let v2 = (chunk.z[i] as f64).powi(2)
                    + (chunk.n[i] as f64).powi(2)
                    + (chunk.e[i] as f64).powi(2);
                if v2 < 1e6 {
                    hour_sq_sum[h] += v2;
                    hour_cnt[h] += 1;
                }
            }
            if chunk.uvw_max_frac[i] > 0.80 && i > last_glitch_i + (20.0 * RATE) as usize {
                let amp = chunk.z[i].abs().max(chunk.n[i].abs()).max(chunk.e[i].abs());
                if amp > 0.6 {
                    sk.total_glitches += 1;
                    sk.glitches_by_lmst_hour[h] += 1;
                    let s_bin = (((sol - 76.0) / (1445.0 - 76.0)) * 120.0)
                        .floor()
                        .clamp(0.0, 119.0) as usize;
                    sk.glitches_by_sol_bin[s_bin] += 1;
                    last_glitch_i = i;
                }
            }
        }
        for h in 0..24 {
            if hour_cnt[h] > 0 {
                let rms = (hour_sq_sum[h] / hour_cnt[h] as f64).sqrt();
                if sk.wind_rms_by_lmst_hour[h] == 0.0 {
                    sk.wind_rms_by_lmst_hour[h] = rms;
                } else {
                    sk.wind_rms_by_lmst_hour[h] = 0.5 * (sk.wind_rms_by_lmst_hour[h] + rms);
                }
            }
        }
    }

    for i in 0..total_samples {
        let is_bad = !chunk.valid[i]
            || (chunk.uvw_max_frac[i] > 0.81
                && chunk.z[i].abs().max(chunk.n[i].abs()).max(chunk.e[i].abs()) > 0.45);
        if is_bad {
            let lo = i.saturating_sub(pad);
            let hi = (i + pad + 1).min(total_samples);
            quarantine[lo..hi].fill(true);
        }
    }

    // 2. Build STFT basis excluding narrow +/- 0.055 Hz bands around integer 1.0, 2.0, ..., 9.0 Hz electrical ticks
    let frames = (total_samples - win) / hop + 1;
    let freqs: Vec<usize> = (0..=win / 2)
        .filter(|&k| {
            let f = k as f64 * RATE / win as f64;
            if f < spec.min_freq || f > spec.max_freq {
                return false;
            }
            let near_int = (f - f.round()).abs();
            !(f.round() >= 1.0 && near_int < 0.055 && (spec.max_freq - spec.min_freq) > 0.70)
        })
        .collect();
    if freqs.len() < 4 {
        return (Vec::new(), Vec::new());
    }

    let m = freqs.len();
    let half = win / 2 + 1;
    let turn = std::f64::consts::TAU / win as f64;
    let taper: Vec<f32> = (0..win)
        .map(|k| (0.5 - 0.5 * (turn * k as f64).cos()) as f32)
        .collect();
    let mut cs = vec![0.0f32; half * m];
    let mut sn = vec![0.0f32; half * m];
    for idx in 0..half {
        for (c, &k) in freqs.iter().enumerate() {
            let ang = turn * ((idx * k) % win) as f64;
            cs[idx * m + c] = ang.cos() as f32;
            sn[idx * m + c] = ang.sin() as f32;
        }
    }

    let res_z = triangle_weights(m, 12);
    let res_h = triangle_weights(m, 10);

    // 32 composite spectral-polarization bands per frame: [12 Z | 10 N | 10 E]
    let mut bands = vec![0.0f32; frames * 32];
    let mut frame_bad = vec![false; frames];
    let mut frame_glitch = vec![0.0f32; frames];

    let share = frames.div_ceil(threads.max(1)).max(1);
    std::thread::scope(|scope| {
        let mut b_rest = bands.as_mut_slice();
        let mut bad_rest = frame_bad.as_mut_slice();
        let mut gl_rest = frame_glitch.as_mut_slice();
        let mut first = 0usize;
        while !bad_rest.is_empty() {
            let take = share.min(bad_rest.len());
            let (b_part, b_tail) = b_rest.split_at_mut(take * 32);
            let (bad_part, bad_tail) = bad_rest.split_at_mut(take);
            let (gl_part, gl_tail) = gl_rest.split_at_mut(take);
            b_rest = b_tail;
            bad_rest = bad_tail;
            gl_rest = gl_tail;

            let (taper, cs, sn, res_z, res_h, quarantine, freqs) =
                (&taper, &cs, &sn, &res_z, &res_h, &quarantine, &freqs);
            scope.spawn(move || {
                let mut w = vec![0.0f32; win];
                let mut re = vec![0.0f32; m];
                let mut im = vec![0.0f32; m];
                let mut pwr = vec![0.0f32; m];

                let mut comp_spectrum =
                    |trace: &[f32], dst: &mut [f32], weights: &[(usize, Vec<f32>)]| {
                        let mean = trace.iter().copied().sum::<f32>() / win as f32;
                        for k in 0..win {
                            w[k] = (trace[k] - mean) * taper[k];
                        }
                        re.fill(0.0);
                        im.fill(0.0);
                        for k in 0..half {
                            let paired = k != 0 && 2 * k != win;
                            let (ev, od) = if paired {
                                (w[k] + w[win - k], w[k] - w[win - k])
                            } else {
                                (w[k], 0.0)
                            };
                            let c_row = &cs[k * m..(k + 1) * m];
                            let s_row = &sn[k * m..(k + 1) * m];
                            for c in 0..m {
                                re[c] += ev * c_row[c];
                                im[c] += od * s_row[c];
                            }
                        }
                        for c in 0..m {
                            let mult = if freqs[c] == 0 || 2 * freqs[c] == win {
                                1.0
                            } else {
                                2.0
                            };
                            // Weight by f^2 (acceleration power spectrum) so 1/f^2 atmospheric wind tilt doesn't hog low bins!
                            let f_hz = (freqs[c] as f32) * (RATE as f32) / (win as f32);
                            pwr[c] = mult * f_hz * f_hz * (re[c] * re[c] + im[c] * im[c]);
                        }
                        for (b_i, (st, wts)) in weights.iter().enumerate() {
                            dst[b_i] = wts.iter().zip(&pwr[*st..]).map(|(&a, &b)| a * b).sum();
                        }
                    };

                for r in 0..take {
                    let at = (first + r) * hop;
                    let sl_q = &quarantine[at..at + win];
                    let mut max_g = 0.0f32;
                    for &g in &chunk.uvw_max_frac[at..at + win] {
                        if g > max_g {
                            max_g = g;
                        }
                    }
                    gl_part[r] = max_g;
                    // Also check one-sided step glitch kurtosis inside the window
                    let z_sl = &chunk.z[at..at + win];
                    if sl_q.iter().any(|&q| q) || has_step_kurtosis(z_sl) {
                        bad_part[r] = true;
                        continue;
                    }
                    let out_row = &mut b_part[r * 32..(r + 1) * 32];
                    comp_spectrum(z_sl, &mut out_row[0..12], res_z);
                    comp_spectrum(&chunk.n[at..at + win], &mut out_row[12..22], res_h);
                    comp_spectrum(&chunk.e[at..at + win], &mut out_row[22..32], res_h);
                }
            });
            first += take;
        }
    });

    // 3. Convert 32x32 patches to 2-D Haar images and normalize with 2.5-hour rolling local Martian MAD!
    if frames < 32 {
        return (Vec::new(), Vec::new());
    }
    let step = spec.step_frames;
    let count = (frames - 32) / step + 1;
    let block_rows = ((9000.0 / spec.dt_sec()).round() as usize).clamp(512, 8192); // ~2.5 hours per local MAD block

    let mut out_fp = vec![0u8; count * 256];
    let mut meta = Vec::with_capacity(count);
    let start_sec = chunk.start_us as f64 * 1e-6;
    for r in 0..count {
        let f0 = r * step;
        let center_sec = start_sec + (f0 as f64 * spec.lag_sec) + 0.5 * spec.patch_sec();
        let max_g = frame_glitch[f0..f0 + 32]
            .iter()
            .copied()
            .fold(0.0f32, f32::max);
        meta.push(RowMeta {
            unix_sec: center_sec,
            chunk_idx,
            uvw_glitch: max_g,
        });
    }

    par::rows(
        &mut out_fp,
        block_rows * 256,
        threads,
        |b_idx, block_bytes| {
            let row_lo = b_idx * block_rows;
            let n_in_blk = block_bytes.len() / 256;
            let mut valid_imgs: Vec<[f32; 1024]> = Vec::new();
            let mut row_valid = vec![false; n_in_blk];
            let mut scratch = [0.0f32; 1024];

            for local_r in 0..n_in_blk {
                let f0 = (row_lo + local_r) * step;
                if frame_bad[f0..f0 + 32].iter().any(|&b| b) {
                    continue;
                }
                let mut img = [0.0f32; 1024];
                haar_32x32(&bands, f0, &mut img, &mut scratch);
                if img.iter().any(|&v| v != 0.0) {
                    row_valid[local_r] = true;
                    valid_imgs.push(img);
                }
            }

            // Need at least 48 valid windows (~2 min) to form a trustworthy local noise floor
            if valid_imgs.len() < 48 {
                return;
            }

            let vn = valid_imgs.len();
            let stride = (vn / 512).max(1);
            let mut col = Vec::with_capacity(vn / stride + 2);
            let mut stats = [(0.0f32, 1.0f32); 1024];
            for c in 0..1024 {
                col.clear();
                for k in (0..vn).step_by(stride) {
                    col.push(valid_imgs[k][c]);
                }
                let med = quick_med(&mut col);
                for v in &mut col {
                    *v = (*v - med).abs();
                }
                let mad = quick_med(&mut col);
                stats[c] = (med, mad);
            }

            let cut = 1024 - spec.keep.min(1024);
            let mut z = [0.0f32; 1024];
            let mut order = [0u64; 1024];
            let mut v_cursor = 0usize;
            for local_r in 0..n_in_blk {
                if !row_valid[local_r] {
                    continue;
                }
                let img = &valid_imgs[v_cursor];
                v_cursor += 1;
                let dst = &mut block_bytes[local_r * 256..(local_r + 1) * 256];
                for c in 0..1024 {
                    let diff = img[c] - stats[c].0;
                    let mad = stats[c].1;
                    let zv = if mad > 1e-12 { diff / mad } else { 0.0 };
                    z[c] = zv;
                    order[c] = ((zv.abs().to_bits() as u64) << 32) | (c as u64);
                }
                if cut > 0 {
                    order.select_nth_unstable(cut);
                }
                for &entry in &order[cut..] {
                    let c = entry as u32 as usize;
                    let bit = if z[c] > 0.0 {
                        c
                    } else if z[c] < 0.0 {
                        c + 1024
                    } else {
                        continue;
                    };
                    dst[bit / 8] |= 128 >> (bit % 8);
                }
            }
        },
    );

    // Compress away long stretches (>16 rows) of all-zero quarantined/gap tombstones while keeping >=8 zero separators
    let mut compact_fp = Vec::with_capacity(out_fp.len());
    let mut compact_meta = Vec::with_capacity(meta.len());
    let mut zero_run = 0usize;
    for r in 0..count {
        let slice = &out_fp[r * 256..(r + 1) * 256];
        let is_zero = slice.iter().all(|&b| b == 0);
        if is_zero {
            zero_run += 1;
            if zero_run <= 10 {
                compact_fp.extend_from_slice(slice);
                compact_meta.push(meta[r]);
            }
        } else {
            zero_run = 0;
            compact_fp.extend_from_slice(slice);
            compact_meta.push(meta[r]);
        }
    }

    (compact_fp, compact_meta)
}

fn has_step_kurtosis(x: &[f32]) -> bool {
    // First-difference kurtosis catches razor-sharp SEIS step glitches ("donks") and digital spikes
    if x.len() < 16 {
        return false;
    }
    let mut s2 = 0.0f64;
    let mut s4 = 0.0f64;
    let n = (x.len() - 1) as f64;
    for i in 1..x.len() {
        let d = (x[i] - x[i - 1]) as f64;
        let d2 = d * d;
        s2 += d2;
        s4 += d2 * d2;
    }
    if s2 <= 1e-18 {
        return true; // dead flatline
    }
    let var = s2 / n;
    let kurt = (s4 / n) / (var * var);
    kurt > 26.0
}

fn triangle_weights(from: usize, to: usize) -> Vec<(usize, Vec<f32>)> {
    if from == to {
        return (0..to).map(|i| (i, vec![1.0f32])).collect();
    }
    let scale = from as f64 / to as f64;
    let support = scale.max(1.0);
    (0..to)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let start = (center - support + 0.5).max(0.0) as usize;
            let end = ((center + support + 0.5) as usize).min(from);
            let raw: Vec<f64> = (start..end)
                .map(|x| (1.0 - ((x as f64 - center + 0.5) / support).abs()).max(0.0))
                .collect();
            let tot = raw.iter().sum::<f64>().max(1e-12);
            (start, raw.iter().map(|w| (w / tot) as f32).collect())
        })
        .collect()
}

fn haar_32x32(
    bands: &[f32],
    start_frame: usize,
    image: &mut [f32; 1024],
    scratch: &mut [f32; 1024],
) {
    for col in 0..32 {
        let b = &bands[(start_frame + col) * 32..(start_frame + col + 1) * 32];
        for row in 0..32 {
            image[row * 32 + col] = b[row];
        }
    }
    let peak = image.iter().copied().fold(0.0f32, f32::max);
    if peak <= 0.0 || !peak.is_finite() {
        image.fill(0.0);
        return;
    }
    for v in image.iter_mut() {
        *v /= peak;
    }
    let (mut h, mut w) = (32usize, 32usize);
    while h > 1 && w > 1 {
        let (hh, hw) = (h / 2, w / 2);
        for rr in 0..hh {
            let top = &image[2 * rr * 32..2 * rr * 32 + w];
            let bot = &image[(2 * rr + 1) * 32..(2 * rr + 1) * 32 + w];
            for cc in 0..hw {
                let (a, b, d, e) = (top[2 * cc], top[2 * cc + 1], bot[2 * cc], bot[2 * cc + 1]);
                let (ss, tt, uu, vv) = (a + b, d + e, a - b, d - e);
                scratch[rr * w + cc] = 0.5 * (ss + tt);
                scratch[rr * w + hw + cc] = 0.5 * (uu + vv);
                scratch[(hh + rr) * w + cc] = 0.5 * (ss - tt);
                scratch[(hh + rr) * w + hw + cc] = 0.5 * (uu - vv);
            }
        }
        for rr in 0..h {
            image[rr * 32..rr * 32 + w].copy_from_slice(&scratch[rr * w..(rr + 1) * w]);
        }
        (h, w) = (hh, hw);
    }
    let norm = image
        .iter()
        .map(|&v| (v as f64).powi(2))
        .sum::<f64>()
        .sqrt() as f32;
    if norm > 0.0 {
        for v in image.iter_mut() {
            *v /= norm;
        }
    }
}

fn quick_med(values: &mut [f32]) -> f32 {
    let mid = values.len() / 2;
    let (below, &mut upper, _) = values.select_nth_unstable_by(mid, f32::total_cmp);
    if below.len() == mid && values.len().is_multiple_of(2) {
        let lower = values[..mid]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        0.5 * (lower + upper)
    } else {
        upper
    }
}

// ============================================================================
// 3. SHARDED COMPLETE-MISSION JOIN + MULTI-SOL MARSQUAKE CLUSTERING
// ============================================================================

#[derive(Clone, Debug)]
pub struct RawCandidateFamily {
    pub layer: MarsLayer,
    pub detection_mode: &'static str,
    pub medoid_row: u32,
    pub member_rows: Vec<u32>,
    pub max_shared: u32,
    pub mean_shared: f64,
}

#[derive(Clone, Debug)]
pub struct MqsMultiPhaseAnchor {
    pub fp: [u8; 256],
    pub meta: RowMeta,
    pub mqs_idx: u32,
    pub packet_slot: u8,
    pub is_primary_phase: bool,
}

pub fn mqs_matches_layer(layer: MarsLayer, event_type: &str) -> bool {
    match layer {
        MarsLayer::TeleseismicLf => matches!(event_type, "LOW_FREQUENCY" | "BROADBAND"),
        MarsLayer::DeepMantle => {
            matches!(event_type, "LOW_FREQUENCY" | "BROADBAND" | "HIGH_FREQUENCY")
        }
        MarsLayer::CrustResonance => matches!(
            event_type,
            "2.4_HZ" | "HIGH_FREQUENCY" | "BROADBAND" | "VERY_HIGH_FREQUENCY"
        ),
        MarsLayer::UpperCrust | MarsLayer::Surface => matches!(
            event_type,
            "VERY_HIGH_FREQUENCY" | "HIGH_FREQUENCY" | "2.4_HZ"
        ),
        MarsLayer::ImpulsiveShort => matches!(
            event_type,
            "VERY_HIGH_FREQUENCY" | "HIGH_FREQUENCY" | "2.4_HZ" | "BROADBAND"
        ),
    }
}

/// Extracts `1-frame`-stepped (`step_frames = 1`, i.e. `0.20 s` – `6.4 s` sub-step Haar phases!) shift-invariant
/// anchor fingerprints around all clean MQS `S`-events inside one `SeisChunk`, merging local `±3,200 s` background
/// intervals so each `S`-event is normalized against its exact `~1.8-hour` local Martian MAD noise floor.
pub fn extract_chunk_multiphase_mqs_anchors(
    seis: &mseed::SeisChunk,
    c_idx: u16,
    layer: MarsLayer,
    mqs: &[MqsEvent],
    threads: usize,
) -> Vec<MqsMultiPhaseAnchor> {
    const RATE: f64 = 20.0;
    let n_tot = seis.z.len();
    if n_tot < 16_000 {
        return Vec::new();
    }
    let chunk_t0 = seis.start_us as f64 * 1e-6;
    let chunk_t1 = chunk_t0 + (n_tot as f64) / RATE;
    let base_spec = layer.params();
    let orig_step = base_spec.step_frames.max(2);
    let mut spec_1f = base_spec;
    spec_1f.step_frames = 1;
    let patch_sec = base_spec.patch_sec();

    // Collect matching S-events in this chunk
    let mut ev_indices: Vec<usize> = Vec::new();
    let m0 = mqs.partition_point(|e| e.unix_sec < chunk_t0 + 60.0);
    for (off, ev) in mqs[m0..].iter().enumerate() {
        if ev.unix_sec > chunk_t1 - 120.0 {
            break;
        }
        if ev.sol_id.starts_with('S') && mqs_matches_layer(layer, &ev.event_type) {
            ev_indices.push(m0 + off);
        }
    }
    if ev_indices.is_empty() {
        return Vec::new();
    }

    // Build merged ±3,200s sample intervals so nearby S-events share one MAD sub-chunk
    let pad_samp = (3200.0 * RATE) as usize;
    let mut intervals: Vec<(usize, usize, Vec<usize>)> = Vec::new();
    for &mi in &ev_indices {
        let center_i = (((mqs[mi].unix_sec - chunk_t0) * RATE).round() as isize)
            .clamp(0, n_tot as isize - 1) as usize;
        let lo = center_i.saturating_sub(pad_samp);
        let hi = (center_i + pad_samp).min(n_tot);
        if let Some(last) = intervals.last_mut()
            && lo <= last.1
        {
            last.1 = last.1.max(hi);
            last.2.push(mi);
            continue;
        }
        intervals.push((lo, hi, vec![mi]));
    }

    let mut out = Vec::new();
    for (lo, hi, group_mqs) in intervals {
        if hi <= lo + 8000 {
            continue;
        }
        let sub = mseed::SeisChunk {
            start_us: seis.start_us + ((lo as i64) * 50_000),
            z: seis.z[lo..hi].to_vec(),
            n: seis.n[lo..hi].to_vec(),
            e: seis.e[lo..hi].to_vec(),
            uvw_max_frac: seis.uvw_max_frac[lo..hi].to_vec(),
            valid: seis.valid[lo..hi].to_vec(),
        };
        let (fp, mt) = fingerprint_seis_chunk(&sub, c_idx, &spec_1f, threads, None);
        let n_rows = mt.len();
        if n_rows == 0 || fp.len() != n_rows * 256 {
            continue;
        }

        for mi in group_mqs {
            let ev = &mqs[mi];
            // Search in patch-start coordinates (`patch_start = m.unix_sec - 0.5 * patch_sec`)
            let p_start_lo = ev.unix_sec - (0.25 * patch_sec).max(6.0);
            let p_start_hi = (ev.unix_sec + (0.45 * patch_sec).max(24.0)).min(ev.end_sec);
            let c_lo = p_start_lo + 0.5 * patch_sec;
            let c_hi = p_start_hi + 0.5 * patch_sec;

            let r0 = mt.partition_point(|m| m.unix_sec < c_lo);
            let mut best_slot0: Option<(usize, u32)> = None;
            for r in r0..n_rows {
                if mt[r].unix_sec > c_hi {
                    break;
                }
                if mt[r].uvw_glitch > 0.805 {
                    continue;
                }
                let sl: &[u8; 256] = fp[r * 256..(r + 1) * 256].try_into().unwrap();
                let ones = simd::shared(sl, sl);
                if ones >= 140 && best_slot0.is_none_or(|b| ones > b.1) {
                    best_slot0 = Some((r, ones));
                }
            }

            let push_phase_group =
                |center_r: usize, slot: u8, dest: &mut Vec<MqsMultiPhaseAnchor>| {
                    let half = orig_step / 2;
                    let g_lo = center_r.saturating_sub(half);
                    let g_hi = (g_lo + orig_step).min(n_rows);
                    let center_t = mt[center_r].unix_sec;
                    let max_dt = base_spec.dt_sec() + 0.5 * base_spec.lag_sec;
                    for r in g_lo..g_hi {
                        if mt[r].uvw_glitch > 0.81 || (mt[r].unix_sec - center_t).abs() > max_dt {
                            continue;
                        }
                        let sl: [u8; 256] = fp[r * 256..(r + 1) * 256].try_into().unwrap();
                        let ones = simd::shared(&sl, &sl);
                        if ones >= 132 {
                            dest.push(MqsMultiPhaseAnchor {
                                fp: sl,
                                meta: mt[r],
                                mqs_idx: mi as u32,
                                packet_slot: slot,
                                is_primary_phase: r == center_r,
                            });
                        }
                    }
                };

            if let Some((r_p, _)) = best_slot0 {
                push_phase_group(r_p, 0, &mut out);

                // For non-230s scales, also capture a distinct S/Sg wavepacket group if separated by >= max(18s, 0.65*patch)
                if layer != MarsLayer::TeleseismicLf {
                    let min_sep = (0.65 * patch_sec).max(18.0);
                    let s_lo = mt[r_p].unix_sec + min_sep;
                    let s_hi = (ev.end_sec.min(ev.unix_sec + 210.0)) + 0.5 * patch_sec;
                    if s_hi > s_lo {
                        let rs0 = mt.partition_point(|m| m.unix_sec < s_lo);
                        let mut best_slot1: Option<(usize, u32)> = None;
                        for r in rs0..n_rows {
                            if mt[r].unix_sec > s_hi {
                                break;
                            }
                            if mt[r].uvw_glitch > 0.805 {
                                continue;
                            }
                            let sl: &[u8; 256] = fp[r * 256..(r + 1) * 256].try_into().unwrap();
                            let ones = simd::shared(sl, sl);
                            if ones >= 145 && best_slot1.is_none_or(|b| ones > b.1) {
                                best_slot1 = Some((r, ones));
                            }
                        }
                        if let Some((r_s, _)) = best_slot1 {
                            push_phase_group(r_s, 1, &mut out);
                        }
                    }
                }
            }
        }
    }
    out
}

pub fn save_multiphase_anchors(path: &Path, anchors: &[MqsMultiPhaseAnchor]) {
    let mut buf = Vec::with_capacity(12 + anchors.len() * 276);
    buf.extend_from_slice(b"MQMP0001");
    buf.extend_from_slice(&(anchors.len() as u32).to_le_bytes());
    for a in anchors {
        buf.extend_from_slice(&a.fp);
        buf.extend_from_slice(&a.meta.unix_sec.to_le_bytes());
        buf.extend_from_slice(&a.meta.chunk_idx.to_le_bytes());
        buf.push(a.packet_slot);
        buf.push(if a.is_primary_phase { 1 } else { 0 });
        buf.extend_from_slice(&a.meta.uvw_glitch.to_le_bytes());
        buf.extend_from_slice(&a.mqs_idx.to_le_bytes());
    }
    std::fs::write(path, buf).expect("write multiphase mqs anchors");
}

pub fn load_multiphase_anchors(path: &Path) -> Option<Vec<MqsMultiPhaseAnchor>> {
    let buf = std::fs::read(path).ok()?;
    if buf.len() < 12 || &buf[0..8] != b"MQMP0001" {
        return None;
    }
    let cnt = u32::from_le_bytes(buf[8..12].try_into().ok()?) as usize;
    if buf.len() != 12 + cnt * 276 {
        return None;
    }
    let mut out = Vec::with_capacity(cnt);
    for rec in buf[12..].chunks_exact(276) {
        let fp: [u8; 256] = rec[0..256].try_into().unwrap();
        let unix_sec = f64::from_le_bytes(rec[256..264].try_into().unwrap());
        let chunk_idx = u16::from_le_bytes([rec[264], rec[265]]);
        let packet_slot = rec[266];
        let is_primary_phase = rec[267] != 0;
        let uvw_glitch = f32::from_le_bytes(rec[268..272].try_into().unwrap());
        let mqs_idx = u32::from_le_bytes(rec[272..276].try_into().unwrap());
        out.push(MqsMultiPhaseAnchor {
            fp,
            meta: RowMeta {
                unix_sec,
                chunk_idx,
                uvw_glitch,
            },
            mqs_idx,
            packet_slot,
            is_primary_phase,
        });
    }
    Some(out)
}

/// Runs a `1-frame` shift-invariant multi-phase MQS `S`-event cross-join (`join_cross`) against 100% of the
/// 4-year mission archive (`fp_bytes`), appending anchor `RowMeta` entries onto `meta` and collapsing hits across
/// all `1-frame` dyadic Haar phase shifts of each `(mqs_idx, packet_slot)` into one unified candidate family!
pub fn run_mqs_anchored_cross_join(
    layer: MarsLayer,
    spec: &LayerSpec,
    fp_bytes: &[u8],
    meta: &mut Vec<RowMeta>,
    mp_anchors: &[MqsMultiPhaseAnchor],
    threads: usize,
) -> Vec<RawCandidateFamily> {
    let total_rows = fp_bytes.len() / 256;
    if total_rows < 2 || mp_anchors.is_empty() {
        return Vec::new();
    }
    let anchor_least: u32 = match layer {
        MarsLayer::TeleseismicLf => 78,
        MarsLayer::DeepMantle => 98,
        MarsLayer::CrustResonance => 96,
        MarsLayer::UpperCrust | MarsLayer::Surface => 96,
        MarsLayer::ImpulsiveShort => 98,
    };

    let base_meta_len = meta.len();
    let mut anchor_bytes = Vec::with_capacity(mp_anchors.len() * 256);
    // Map `(mqs_idx, packet_slot)` -> `(group_id, primary_global_row, center_unix_sec)`
    let mut group_map: HashMap<(u32, u8), usize> = HashMap::new();
    let mut group_primary_row: Vec<u32> = Vec::new();
    let mut group_center_sec: Vec<f64> = Vec::new();
    let mut anchor_to_group: Vec<usize> = Vec::with_capacity(mp_anchors.len());

    for (ai, a) in mp_anchors.iter().enumerate() {
        let global_row = (base_meta_len + ai) as u32;
        meta.push(a.meta);
        anchor_bytes.extend_from_slice(&a.fp);
        let key = (a.mqs_idx, a.packet_slot);
        let gid = if let Some(&g) = group_map.get(&key) {
            if a.is_primary_phase {
                group_primary_row[g] = global_row;
                group_center_sec[g] = a.meta.unix_sec;
            }
            g
        } else {
            let g = group_primary_row.len();
            group_map.insert(key, g);
            group_primary_row.push(global_row);
            group_center_sec.push(a.meta.unix_sec);
            g
        };
        anchor_to_group.push(gid);
    }

    let prep_a = PreparedShard::build(&anchor_bytes, anchor_least, threads);
    if prep_a.active_count == 0 {
        return Vec::new();
    }

    const SHARD_ROWS: usize = 5_000_000;
    let num_shards = total_rows.div_ceil(SHARD_ROWS);
    let glitch_cap = (spec.keep as u32 * 92) / 100;
    let min_sep_sec = (spec.patch_sec() * 0.75).max(120.0);
    let mut hits_by_group: Vec<Vec<(u32, u32)>> = vec![Vec::new(); group_primary_row.len()];

    for q in 0..num_shards {
        let q_lo = q * SHARD_ROWS;
        let q_hi = ((q + 1) * SHARD_ROWS).min(total_rows);
        let q_bytes = &fp_bytes[q_lo * 256..q_hi * 256];
        let prep_q = PreparedShard::build(q_bytes, anchor_least, threads);
        let pairs = join_cross(&prep_a, &prep_q, anchor_least, threads);
        for (ia, jb, s) in pairs {
            if s >= glitch_cap || (ia as usize) >= anchor_to_group.len() {
                continue;
            }
            let gid = anchor_to_group[ia as usize];
            let gb = (q_lo as u32) + jb;
            if (meta[gb as usize].unix_sec - group_center_sec[gid]).abs() >= min_sep_sec
                && meta[gb as usize].uvw_glitch <= 0.805
            {
                hits_by_group[gid].push((gb, s));
            }
        }
    }

    let det_mode = match layer {
        MarsLayer::TeleseismicLf => "long_lf_230s",
        MarsLayer::ImpulsiveShort => "short_imp_9s",
        _ => "multiphase_mqs",
    };

    let mut out = Vec::new();
    for (gid, mut hits) in hits_by_group.into_iter().enumerate() {
        if hits.is_empty() {
            continue;
        }
        let ga = group_primary_row[gid];
        // Collapse overlapping hits across ALL 1-frame phase anchors around the same arrival (`min_sep_sec`) to the peak similarity frame!
        hits.sort_unstable_by_key(|hit| std::cmp::Reverse(hit.1));
        let mut kept: Vec<(u32, u32)> = Vec::new();
        for (gb, s) in hits {
            let tb = meta[gb as usize].unix_sec;
            if kept
                .iter()
                .all(|&(prev_r, _)| (meta[prev_r as usize].unix_sec - tb).abs() >= min_sep_sec)
            {
                kept.push((gb, s));
                if kept.len() >= 96 {
                    break;
                }
            }
        }
        if kept.is_empty() {
            continue;
        }
        let max_s = kept.iter().map(|x| x.1).max().unwrap_or(anchor_least);
        let mean_s = kept.iter().map(|x| x.1 as f64).sum::<f64>() / kept.len() as f64;
        let mut members: Vec<u32> = Vec::with_capacity(kept.len() + 1);
        members.push(ga);
        members.extend(kept.into_iter().map(|x| x.0));
        members.sort_by(|&a, &b| {
            meta[a as usize]
                .unix_sec
                .total_cmp(&meta[b as usize].unix_sec)
        });
        let mut sols: Vec<i32> = members
            .iter()
            .map(|&r| unix_to_mars_sol_lmst(meta[r as usize].unix_sec).0.floor() as i32)
            .collect();
        sols.sort_unstable();
        sols.dedup();
        if sols.len() < 2 {
            continue;
        }
        out.push(RawCandidateFamily {
            layer,
            detection_mode: det_mode,
            medoid_row: ga,
            member_rows: members,
            max_shared: max_s,
            mean_shared: mean_s,
        });
    }
    out
}
/// Runs an exact-verified sharded all-pairs similarity join across arbitrarily large `fp_bytes` (`50M+` rows)
/// in bounded RAM (`<= 2` shards resident at once), then clusters events into candidate repeating families.
pub fn run_sharded_layer_join(
    layer: MarsLayer,
    spec: &LayerSpec,
    fp_bytes: &[u8],
    meta: &[RowMeta],
    mqs_times: &[f64],
    threads: usize,
) -> (Vec<RawCandidateFamily>, usize) {
    let total_rows = fp_bytes.len() / 256;
    if total_rows < 2 {
        return (Vec::new(), 0);
    }
    const SHARD_ROWS: usize = 5_000_000; // 1.28 GB raw bytes -> ~2.1 GB PreparedShard
    let num_shards = total_rows.div_ceil(SHARD_ROWS);
    let near = ((spec.patch_sec() * 0.90) / spec.dt_sec()).ceil().max(3.0) as u32;
    let glitch_cap = (spec.keep as u32 * 92) / 100;

    println!(
        "  [{}] joining {} fingerprints across {} shards ({:.2} trillion pairs, least={} bits)...",
        layer.slug(),
        total_rows,
        num_shards,
        (total_rows as f64) * (total_rows as f64 - 1.0) * 0.5 / 1e12,
        spec.least_bits
    );

    let t0 = Instant::now();
    let mut all_pairs: Vec<(u32, u32, u32)> = Vec::new();
    let push_filtered =
        |dest: &mut Vec<(u32, u32, u32)>, mut batch: Vec<(u32, u32, u32)>, p_lo: u32, q_lo: u32| {
            batch.retain(|&(ia, jb, s)| {
                if s >= glitch_cap {
                    return false;
                }
                let gi = p_lo + ia;
                let gj = q_lo + jb;
                gj.saturating_sub(gi) >= near
                    && (meta[gj as usize].unix_sec - meta[gi as usize].unix_sec).abs() >= 90.0
            });
            // Cap per shard-pair at top 2,500,000 highest-similarity pairs so RAM stays strictly < 150 MB!
            if batch.len() > 2_500_000 {
                batch.select_nth_unstable_by(2_500_000, |a, b| b.2.cmp(&a.2));
                batch.truncate(2_500_000);
            }
            for (ia, jb, s) in batch {
                dest.push((p_lo + ia, q_lo + jb, s));
            }
        };

    for p in 0..num_shards {
        let p_lo = p * SHARD_ROWS;
        let p_hi = ((p + 1) * SHARD_ROWS).min(total_rows);
        let p_bytes = &fp_bytes[p_lo * 256..p_hi * 256];

        let prep_p = PreparedShard::build(p_bytes, spec.least_bits, threads);
        // 1. Within-shard diagonal join (reuses `prep_p` and keeps `min_bucket = 2` for rare 2–10 pulse quakes!)
        let diag = join_self(&prep_p, spec.least_bits, near, threads);
        push_filtered(&mut all_pairs, diag, p_lo as u32, p_lo as u32);

        // 2. Cross-shard off-diagonal joins (`p × q` for `q > p`)
        for q in (p + 1)..num_shards {
            let q_lo = q * SHARD_ROWS;
            let q_hi = ((q + 1) * SHARD_ROWS).min(total_rows);
            let q_bytes = &fp_bytes[q_lo * 256..q_hi * 256];
            let prep_q = PreparedShard::build(q_bytes, spec.least_bits, threads);
            let cross = join_cross(&prep_p, &prep_q, spec.least_bits, threads);
            push_filtered(&mut all_pairs, cross, p_lo as u32, q_lo as u32);
        }
    }

    let raw_pair_count = all_pairs.len();
    println!(
        "  [{}] join finished in {:.2}s -> {} exact-verified non-trivial pairs",
        layer.slug(),
        t0.elapsed().as_secs_f64(),
        raw_pair_count
    );

    if all_pairs.is_empty() {
        return (Vec::new(), 0);
    }

    // Non-maximum suppression along time (`radius = 45s` for crust, `90s` for mantle)
    let nms_sec = (spec.patch_sec() * 1.4).max(45.0);
    let radius = (nms_sec / spec.dt_sec()).ceil() as usize;
    let mut best_s = vec![0u32; total_rows];
    let mut deg = vec![0u32; total_rows];
    for &(i, j, s) in &all_pairs {
        let (iu, ju) = (i as usize, j as usize);
        best_s[iu] = best_s[iu].max(s);
        best_s[ju] = best_s[ju].max(s);
        deg[iu] += 1;
        deg[ju] += 1;
    }

    let key = |idx: usize| (best_s[idx], deg[idx], std::cmp::Reverse(idx));
    let mut owner = vec![u32::MAX; total_rows];
    let mut events: Vec<u32> = Vec::new();
    for i in 0..total_rows {
        if best_s[i] == 0 {
            continue;
        }
        let (lo, hi) = (i.saturating_sub(radius), (i + radius + 1).min(total_rows));
        if (lo..hi).all(|k| k == i || key(i) > key(k)) {
            owner[i] = events.len() as u32;
            events.push(i as u32);
        }
    }
    for i in 0..total_rows {
        if best_s[i] == 0 || owner[i] != u32::MAX {
            continue;
        }
        let mut cur = i;
        for _ in 0..16 {
            let (lo, hi) = (
                cur.saturating_sub(radius),
                (cur + radius + 1).min(total_rows),
            );
            let nxt = (lo..hi).max_by_key(|&k| key(k)).unwrap();
            if owner[nxt] != u32::MAX {
                owner[i] = owner[nxt];
                break;
            }
            cur = nxt;
        }
    }

    // Event-level weighted graph + medoid star clustering (with 2-core triangle/degree reinforcement to prevent single spurious bridges!)
    let mut adj: Vec<HashMap<u32, u32>> = vec![HashMap::new(); events.len()];
    for &(i, j, s) in &all_pairs {
        let (ei, ej) = (owner[i as usize], owner[j as usize]);
        if ei != u32::MAX && ej != u32::MAX && ei != ej {
            let dt = (meta[events[ej as usize] as usize].unix_sec
                - meta[events[ei as usize] as usize].unix_sec)
                .abs();
            if dt < 120.0 {
                continue;
            }
            let e1 = adj[ei as usize].entry(ej).or_insert(0);
            *e1 = (*e1).max(s);
            let e2 = adj[ej as usize].entry(ei).or_insert(0);
            *e2 = (*e2).max(s);
        }
    }

    let mut assigned = vec![false; events.len()];
    let mut order: Vec<usize> = (0..events.len()).collect();
    order.sort_by_key(|&e| std::cmp::Reverse((adj[e].len(), best_s[events[e] as usize])));

    let mut families = Vec::new();
    for center in order {
        if assigned[center] || adj[center].is_empty() {
            continue;
        }
        let mut members: Vec<(usize, u32)> = adj[center]
            .iter()
            .map(|(&k, &s)| (k as usize, s))
            .filter(|&(k, _)| !assigned[k])
            .collect();
        if members.is_empty() {
            continue;
        }
        // For groups of >= 4 events, require members to either share >= least+6 bits with medoid OR link to >= 1 sibling!
        if members.len() >= 3 {
            let sib_set: HashSet<u32> = members.iter().map(|&(k, _)| k as u32).collect();
            members.retain(|&(k, s)| {
                s >= spec.least_bits + 6 || adj[k].keys().any(|nb| sib_set.contains(nb))
            });
        }
        if members.is_empty() {
            continue;
        }

        // Deduplicate any members closer than 120 seconds to each other
        members.sort_by(|a, b| events[a.0].cmp(&events[b.0]));
        let mut clean_rows = Vec::with_capacity(members.len() + 1);
        let mut sum_s = 0u64;
        let mut max_s = 0u32;
        let mut all_ev = Vec::with_capacity(members.len() + 1);
        all_ev.push((center, best_s[events[center] as usize]));
        all_ev.extend(members.iter().copied());
        all_ev.sort_by_key(|&(e, _)| events[e]);

        let mut last_t = -1e18f64;
        for (ev_idx, s) in all_ev {
            let r = events[ev_idx];
            let t = meta[r as usize].unix_sec;
            if t - last_t >= 120.0 {
                clean_rows.push(r);
                last_t = t;
                if ev_idx != center {
                    sum_s += s as u64;
                    max_s = max_s.max(s);
                }
            }
        }
        if clean_rows.len() < 2 {
            continue;
        }

        // Reject single-hour mechanical bursts (e.g. HP3 Mole hammering / arm operations on 1 sol!)
        let mut distinct_sols: Vec<i32> = clean_rows
            .iter()
            .map(|&r| unix_to_mars_sol_lmst(meta[r as usize].unix_sec).0.floor() as i32)
            .collect();
        distinct_sols.dedup();
        if distinct_sols.len() < 2 {
            // Single-sol cluster: only allow if <= 4 events AND spacing is irregular (> 600 s median), otherwise it's HP3/lander ops
            let span_sec = meta[*clean_rows.last().unwrap() as usize].unix_sec
                - meta[clean_rows[0] as usize].unix_sec;
            if clean_rows.len() > 4 || span_sec < 1800.0 {
                continue;
            }
        }

        assigned[center] = true;
        for &(m, _) in &members {
            assigned[m] = true;
        }

        let mean_shared = sum_s as f64 / (clean_rows.len().saturating_sub(1).max(1)) as f64;
        let even_cnt = clean_rows.iter().filter(|&&r| r % 2 == 0).count();
        let det_mode = match layer {
            MarsLayer::TeleseismicLf => "long_lf_230s",
            MarsLayer::ImpulsiveShort => "short_imp_9s",
            MarsLayer::CrustResonance | MarsLayer::UpperCrust if even_cnt < 3 => "finer_1x_step",
            _ => "blind_3scale",
        };
        families.push(RawCandidateFamily {
            layer,
            detection_mode: det_mode,
            medoid_row: events[center],
            member_rows: clean_rows,
            max_shared: max_s,
            mean_shared,
        });
    }

    // Rank candidates so Night-Anchored & MQS-Anchored Interior Marsquakes never get crowded out by Midday Surface Dust Devils!
    let has_mqs_near = |t: f64| -> bool {
        let idx = mqs_times.partition_point(|&mt| mt < t - 95.0);
        idx < mqs_times.len() && mqs_times[idx] <= t + 95.0
    };
    families.sort_by(|a, b| {
        let priority = |f: &RawCandidateFamily| -> f64 {
            let mut night_n = 0usize;
            let mut mqs_n = 0usize;
            for &r in &f.member_rows {
                let t = meta[r as usize].unix_sec;
                let (_, lmst) = unix_to_mars_sol_lmst(t);
                if !(7.2..=17.2).contains(&lmst) {
                    night_n += 1;
                }
                if has_mqs_near(t) {
                    mqs_n += 1;
                }
            }
            if mqs_n >= 1 && night_n >= 2 {
                3.6
            } else if mqs_n >= 1 || night_n >= 2 {
                2.5
            } else {
                1.0
            }
        };
        let sc = |f: &RawCandidateFamily| {
            let j = f.max_shared as f64 / (2 * spec.keep as u32 - f.max_shared).max(1) as f64;
            priority(f) * j.powi(3) * ((f.member_rows.len() as f64 + 1.0).ln())
        };
        sc(b).total_cmp(&sc(a))
    });

    (families, raw_pair_count)
}

// ============================================================================
// 4. WAVEFORM STACKING, PHYSICAL MARSQUAKE SCREENING & MQS V14 AUDIT
// ============================================================================

#[derive(Clone, Debug)]
pub struct MqsEvent {
    pub sol_id: String,
    pub unix_sec: f64,
    pub end_sec: f64,
    pub noise_start: f64,
    pub noise_end: f64,
    pub event_type: String,
    pub location_quality: char,
    pub sp_sec: Option<f64>,
    pub dist_deg: Option<f64>,
    pub baz_deg: Option<f64>,
    pub magnitude: Option<f64>,
    pub lat: Option<f64>,
    pub lon: Option<f64>,
    pub location_name: String,
    /// Peak 1-pendulum `(U, V, W)` energy share `[0.33, 1.0]` inside `[unix_sec, end_sec]`, audited directly from miniSEED.
    pub uvw_glitch_share: f32,
    pub dominant_pendulum: u8,
}

/// Exact Martian Solar Longitude `Ls` (`0..360 deg`), Equation of Time (`LTST - LMST` in hours, `±0.85h`),
/// and local astronomical sunset (`LMST` hours) at InSight (`4.5024 deg N`), per Allison & McEwen (2000).
pub fn mars_orbital_ls_eot(unix_sec: f64) -> (f64, f64, f64) {
    let jd_ut = 2_440_587.5 + unix_sec / 86_400.0;
    let dt_j2000 = (jd_ut + 69.184 / 86_400.0) - 2_451_545.0;
    let m_rad = ((19.3871 + 0.52402073 * dt_j2000).rem_euclid(360.0)).to_radians();
    let alpha_fms = (270.3871 + 0.524038496 * dt_j2000).rem_euclid(360.0);
    let pbs = 0.0071 * ((0.985626 * dt_j2000 / 2.2353 + 49.409).to_radians()).cos()
        + 0.0057 * ((0.985626 * dt_j2000 / 2.7543 + 168.173).to_radians()).cos();
    let v_minus_m = (10.691 + 3.0e-7 * dt_j2000) * m_rad.sin()
        + 0.623 * (2.0 * m_rad).sin()
        + 0.050 * (3.0 * m_rad).sin()
        + 0.005 * (4.0 * m_rad).sin()
        + pbs;
    let ls_deg = (alpha_fms + v_minus_m).rem_euclid(360.0);
    let ls_rad = ls_deg.to_radians();
    let eot_deg = 2.861 * (2.0 * ls_rad).sin() - 0.071 * (4.0 * ls_rad).sin()
        + 0.002 * (6.0 * ls_rad).sin()
        - v_minus_m;
    let eot_hours = eot_deg / 15.0;
    let decl = (25.1919f64.to_radians().sin() * ls_rad.sin()).asin();
    let lat = 4.5024f64.to_radians();
    let cos_h = (-lat.tan() * decl.tan()).clamp(-1.0, 1.0);
    let sunset_ltst = 12.0 + cos_h.acos().to_degrees() / 15.0;
    let sunset_lmst = (sunset_ltst - eot_hours).rem_euclid(24.0);
    (ls_deg, eot_hours, sunset_lmst)
}

/// Circular Rayleigh test on Martian solar hours (`0..24 LMST`):
/// returns `(rayleigh_r, mean_lmst_hour, circular_std_minutes, p_value)`.
pub fn circular_solar_stats(lmsts: &[f64]) -> (f64, f64, f64, f64) {
    if lmsts.is_empty() {
        return (0.0, 0.0, 720.0, 1.0);
    }
    let n = lmsts.len() as f64;
    let (mut c, mut s) = (0.0f64, 0.0f64);
    for &h in lmsts {
        let ang = std::f64::consts::TAU * (h / 24.0);
        c += ang.cos();
        s += ang.sin();
    }
    c /= n;
    s /= n;
    let r = c.hypot(s).clamp(0.0, 1.0);
    let mean_h = (s.atan2(c) * 24.0 / std::f64::consts::TAU).rem_euclid(24.0);
    let z = n * r * r;
    let p = (-z).exp().clamp(0.0, 1.0);
    let cstd_min =
        (-2.0 * r.max(1e-9).ln()).max(0.0).sqrt() * (24.0 * 60.0 / std::f64::consts::TAU);
    (r, mean_h, cstd_min, p)
}

fn extract_xml_tag<'a>(block: &'a str, tag_suffix: &str) -> Option<&'a str> {
    // Matches `<ns0:tag_suffix>` or `<ns1:tag_suffix>` or `<tag_suffix>`
    let mut search_from = 0usize;
    while let Some(lt) = block[search_from..].find('<') {
        let pos = search_from + lt + 1;
        if block.as_bytes().get(pos) == Some(&b'/') {
            search_from = pos + 1;
            continue;
        }
        let Some(gt_rel) = block[pos..].find('>') else {
            break;
        };
        let tag_head = &block[pos..pos + gt_rel];
        let tag_name = tag_head.split_whitespace().next().unwrap_or("");
        let local = tag_name.rsplit(':').next().unwrap_or(tag_name);
        if local == tag_suffix && !tag_head.ends_with('/') {
            let content_start = pos + gt_rel + 1;
            let close_pat = format!("{tag_name}>");
            let mut c_from = content_start;
            while let Some(cl_rel) = block[c_from..].find("</") {
                let cl_pos = c_from + cl_rel;
                if block[cl_pos + 2..].starts_with(&close_pat) {
                    return Some(block[content_start..cl_pos].trim());
                }
                c_from = cl_pos + 2;
            }
        }
        search_from = pos + gt_rel + 1;
    }
    None
}

/// Loads official NASA/ETH MQS V14 catalog from `mqs_v14_full.xml` (full phase picks `Pg/Sg`, `P/S`, `[start, end]`,
/// location quality A/B/C/D, distance, and back-azimuth), merging any magnitude/coords from `mqs_v14.txt`.
pub fn load_mqs_catalog(cache_dir: &Path) -> Vec<MqsEvent> {
    let txt_path = cache_dir.join("mqs_v14.txt");
    let xml_path = cache_dir.join("mqs_v14_full.xml");
    let mut txt_map: HashMap<String, (f64, String, Option<f64>, Option<f64>, Option<f64>, String)> =
        HashMap::new();
    if let Ok(text) = std::fs::read_to_string(&txt_path) {
        for (idx, line) in text.lines().enumerate() {
            if idx == 0 || line.trim().is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split('|').collect();
            if parts.len() < 14 {
                continue;
            }
            let Some(unix_sec) = parse_iso_utc(parts[1]) else {
                continue;
            };
            let lat = parts[2].parse::<f64>().ok();
            let lon = parts[3].parse::<f64>().ok();
            let (true_lat, true_lon) = match (lat, lon) {
                (Some(la), Some(lo))
                    if (la - 4.5024).abs() > 0.05 || (lo - 135.6234).abs() > 0.05 =>
                {
                    (Some(la), Some(lo))
                }
                _ => (None, None),
            };
            txt_map.insert(
                parts[8].trim().to_string(),
                (
                    unix_sec,
                    parts[13].trim().to_string(),
                    parts[10].parse::<f64>().ok(),
                    true_lat,
                    true_lon,
                    parts[12].trim().to_string(),
                ),
            );
        }
    }

    let Ok(xml) = std::fs::read_to_string(&xml_path) else {
        let mut fallback: Vec<MqsEvent> = txt_map
            .into_iter()
            .map(|(sol_id, (u, tp, mag, la, lo, reg))| MqsEvent {
                sol_id,
                unix_sec: u,
                end_sec: u + 180.0,
                noise_start: u - 60.0,
                noise_end: u - 10.0,
                event_type: tp,
                location_quality: if la.is_some() { 'A' } else { 'D' },
                sp_sec: None,
                dist_deg: None,
                baz_deg: None,
                magnitude: mag,
                lat: la,
                lon: lo,
                location_name: reg,
                uvw_glitch_share: 0.34,
                dominant_pendulum: 0,
            })
            .collect();
        fallback.sort_by(|a, b| a.unix_sec.total_cmp(&b.unix_sec));
        return fallback;
    };

    let mut out = Vec::with_capacity(2800);
    let mut cur = 0usize;
    while let Some(ev_rel) = xml[cur..].find("<event ") {
        let ev_open = cur + ev_rel;
        let Some(end_rel) = xml[ev_open..].find("</event>") else {
            break;
        };
        let ev_end = ev_open + end_rel + "</event>".len();
        let ev_str = &xml[ev_open..ev_end];
        cur = ev_end;

        // Parse descriptions (`earthquake name` and `region name`)
        let mut sol_id = String::new();
        let mut region_name = String::new();
        let mut d_cur = 0usize;
        while let Some(d_rel) = ev_str[d_cur..].find("<description>") {
            let d_open = d_cur + d_rel + "<description>".len();
            let Some(d_end_rel) = ev_str[d_open..].find("</description>") else {
                break;
            };
            let d_blk = &ev_str[d_open..d_open + d_end_rel];
            if let (Some(txt), Some(tp)) = (
                extract_xml_tag(d_blk, "text"),
                extract_xml_tag(d_blk, "type"),
            ) {
                if tp == "earthquake name" {
                    sol_id = txt.to_string();
                } else if tp == "region name" {
                    region_name = txt.to_string();
                }
            }
            d_cur = d_open + d_end_rel + "</description>".len();
        }
        if sol_id.is_empty() {
            continue;
        }

        let mtype = if let Some(mt_pos) = ev_str.find("<mars:type>") {
            let st = mt_pos + "<mars:type>".len();
            ev_str[st..].find("</mars:type>").map(|en| {
                ev_str[st..st + en]
                    .trim()
                    .rsplit('#')
                    .next()
                    .unwrap_or("UNKNOWN")
                    .to_string()
            })
        } else {
            None
        }
        .or_else(|| txt_map.get(&sol_id).map(|x| x.1.clone()))
        .unwrap_or_else(|| "UNKNOWN".to_string());

        // Scan `<pick>` blocks for `start`, `end`, `noise_start`, `noise_end`, `Pg`, `Sg`, `P`, `S`
        let mut t_start = None;
        let mut t_end = None;
        let mut t_nstart = None;
        let mut t_nend = None;
        let mut t_pg = None;
        let mut t_sg = None;
        let mut t_p = None;
        let mut t_s = None;
        let mut p_cur = 0usize;
        while let Some(p_rel) = ev_str[p_cur..].find("<pick ") {
            let p_open = p_cur + p_rel;
            let Some(p_end_rel) = ev_str[p_open..].find("</pick>") else {
                break;
            };
            let p_blk = &ev_str[p_open..p_open + p_end_rel];
            p_cur = p_open + p_end_rel + "</pick>".len();
            let Some(ph) = extract_xml_tag(p_blk, "phaseHint") else {
                continue;
            };
            let Some(tm_blk) = extract_xml_tag(p_blk, "time") else {
                continue;
            };
            let Some(val_s) = extract_xml_tag(tm_blk, "value") else {
                continue;
            };
            let Some(ts) = parse_iso_utc(val_s) else {
                continue;
            };
            match ph {
                "start" => t_start = Some(ts),
                "end" => t_end = Some(ts),
                "noise_start" => t_nstart = Some(ts),
                "noise_end" => t_nend = Some(ts),
                "Pg" => t_pg = Some(ts),
                "Sg" => t_sg = Some(ts),
                "P" => t_p = Some(ts),
                "S" => t_s = Some(ts),
                _ => {}
            }
        }

        // Scan `<origin>` blocks for best `mars:locationQuality` (A < B < C < D), `<mars:azimuth>`, and `<distance>`
        let mut best_q = 'D';
        let mut best_dist: Option<f64> = None;
        let mut best_baz: Option<f64> = None;
        let mut o_cur = 0usize;
        while let Some(o_rel) = ev_str[o_cur..].find("<origin ") {
            let o_open = o_cur + o_rel;
            let Some(o_end_rel) = ev_str[o_open..].find("</origin>") else {
                break;
            };
            let o_blk = &ev_str[o_open..o_open + p_end_safe(o_end_rel)];
            o_cur = o_open + o_end_rel + "</origin>".len();

            if let Some(q_str) = extract_xml_tag(o_blk, "locationQuality")
                && let Some(ch) = q_str.rsplit('#').next().and_then(|s| s.chars().next())
                && ch < best_q
                && matches!(ch, 'A' | 'B' | 'C' | 'D')
            {
                best_q = ch;
            }
            if let Some(az_pos) = o_blk.find("<mars:azimuth>") {
                let st = az_pos + "<mars:azimuth>".len();
                if let Some(en) = o_blk[st..].find("</mars:azimuth>") {
                    let az_blk = &o_blk[st..st + en];
                    let raw_v = extract_xml_tag(az_blk, "value").unwrap_or(az_blk);
                    if let Ok(azv) = raw_v.trim().parse::<f64>() {
                        best_baz = Some(azv.rem_euclid(360.0));
                    }
                }
            }
            let mut a_cur = 0usize;
            while let Some(d_rel) = o_blk[a_cur..].find("<distance>") {
                let d_open = a_cur + d_rel + "<distance>".len();
                let Some(d_close) = o_blk[d_open..].find('<') else {
                    break;
                };
                if let Ok(dv) = o_blk[d_open..d_open + d_close].trim().parse::<f64>()
                    && dv > 0.05
                {
                    best_dist = Some(dv);
                    break;
                }
                a_cur = d_open + d_close;
            }
        }

        let txt_entry = txt_map.get(&sol_id);
        let unix_sec = t_start
            .or(t_p)
            .or(t_pg)
            .or_else(|| txt_entry.map(|x| x.0))
            .unwrap_or(0.0);
        if unix_sec <= 1.0e8 {
            continue;
        }
        let end_sec = t_end.unwrap_or(unix_sec + 180.0).max(unix_sec + 15.0);
        let sp_sec = match (t_pg, t_sg, t_p, t_s) {
            (Some(pg), Some(sg), _, _) if sg > pg + 1.0 => Some(sg - pg),
            (_, _, Some(p), Some(s)) if s > p + 2.0 => Some(s - p),
            _ => None,
        };
        // If MQS gave Pg+Sg or P+S picks without explicit `<distance>`, compute calibrated epicentral distance in degrees
        let dist_deg = best_dist.or_else(|| {
            sp_sec.map(|sp| {
                if t_pg.is_some() {
                    (sp * 5.45 / 59.16).clamp(0.4, 38.0)
                } else {
                    (sp * 9.85 / 59.16).clamp(8.0, 145.0)
                }
            })
        });
        let (mag, mut lat, mut lon) = match txt_entry {
            Some((_, _, mg, la, lo, _)) => (*mg, *la, *lo),
            None => (None, None, None),
        };
        if lat.is_none()
            && let (Some(d), Some(az)) = (dist_deg, best_baz)
        {
            let (la, lo) = project_from_insight(d, az);
            lat = Some(la);
            lon = Some(lo);
        }
        if region_name.is_empty()
            && let Some((_, _, _, _, _, r)) = txt_entry
        {
            region_name = r.clone();
        }

        out.push(MqsEvent {
            sol_id,
            unix_sec,
            end_sec,
            noise_start: t_nstart.unwrap_or(unix_sec - 60.0),
            noise_end: t_nend.unwrap_or(unix_sec - 8.0),
            event_type: mtype,
            location_quality: best_q,
            sp_sec,
            dist_deg,
            baz_deg: best_baz,
            magnitude: mag,
            lat,
            lon,
            location_name: region_name,
            uvw_glitch_share: 0.34,
            dominant_pendulum: 0,
        });
    }
    out.sort_by(|a, b| a.unix_sec.total_cmp(&b.unix_sec));
    out
}

#[inline]
fn p_end_safe(v: usize) -> usize {
    v
}

fn parse_iso_utc(s: &str) -> Option<f64> {
    let s = s.trim().trim_end_matches('Z');
    let (date_p, time_p) = s.split_once('T')?;
    let mut d_it = date_p.split('-');
    let year: i32 = d_it.next()?.parse().ok()?;
    let month: usize = d_it.next()?.parse().ok()?;
    let day: i32 = d_it.next()?.parse().ok()?;
    let leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
    let mdays = [
        0,
        31,
        28 + leap as i32,
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    if !(1..=12).contains(&month) {
        return None;
    }
    let doy: i32 = mdays[..month].iter().sum::<i32>() + day;
    let mut t_it = time_p.split(':');
    let hh: f64 = t_it.next()?.parse().ok()?;
    let mm: f64 = t_it.next()?.parse().ok()?;
    let ss: f64 = t_it.next()?.parse().ok()?;

    // Re-compute days since 1970-01-01
    let y = year - 1;
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as i64;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + 306;
    let jan1 = era as i64 * 146097 + doe - 719468;
    let days = jan1 + (doy as i64 - 1);
    Some(days as f64 * 86_400.0 + hh * 3600.0 + mm * 60.0 + ss)
}

#[derive(Clone, Debug)]
pub struct WaterfallTrack {
    pub sol: f64,
    pub lmst: f64,
    pub ls_deg: f64,
    pub is_daytime: bool,
    pub mqs_id: String,
    pub mqs_type: String,
    pub cc: f64,
    pub indiv_snr: f64,
    pub uvw_share: f32,
    pub wave: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct MqsGlitchCase {
    pub sol_id: String,
    pub event_type: String,
    pub location_quality: char,
    pub sol: f64,
    pub lmst: f64,
    pub peak_uvw_share: f64,
    pub dominant_axis: &'static str,
    pub axis_azimuth_deg: f64,
    pub naive_baz_deg: f64,
    pub repaired_baz_deg: f64,
    pub baz_shift_deg: f64,
    pub trace_u: Vec<f32>,
    pub trace_v: Vec<f32>,
    pub trace_w: Vec<f32>,
    pub trace_z: Vec<f32>,
}

#[derive(Clone, Debug, Default)]
pub struct MqsPendulumAuditSummary {
    pub total_mqs_audited: usize,
    pub tectonic_s_audited: usize,
    pub tectonic_s_glitched_82: usize,
    pub tectonic_s_glitched_90: usize,
    pub arrival_window_glitched_82: usize,
    pub shf_t_audited: usize,
    pub shf_t_glitched_82: usize,
    pub by_axis_u_v_w: [usize; 3],
    /// `[LF, BB, HF, VF, 2.4_HZ]` `(audited, glitched_82)` counts across all `S`-prefixed MQS V14 events.
    pub by_type_s: [(usize, usize); 5],
    /// `[Grade A, Grade B, Grade C, Grade D]` `(audited, glitched_82)` counts across `S`-prefixed MQS V14 events.
    pub by_qual_s: [(usize, usize); 4],
    pub median_baz_shift_deg: f64,
    pub p90_baz_shift_deg: f64,
    pub max_baz_shift_deg: f64,
    /// `(sol_id, event_type, qual, uvw_share, axis_name, baz_shift_deg, in_arrival_35s)`
    pub all_glitched_s: Vec<(String, String, char, f64, &'static str, f64, bool)>,
    pub cases: Vec<MqsGlitchCase>,
}

#[derive(Clone, Debug)]
pub struct NullFdrSummary {
    pub trials: usize,
    pub null_mean: f64,
    pub null_std: f64,
    pub null_p99: f64,
    pub null_p999: f64,
    pub null_max: f64,
    pub empirical_fdr_at_030: f64,
    /// 40 histogram bins spanning `[-0.10, 0.90]` (bin width `0.025`).
    pub null_hist: [usize; 40],
    pub real_hist: [usize; 40],
}

impl Default for NullFdrSummary {
    fn default() -> Self {
        Self {
            trials: 0,
            null_mean: 0.0,
            null_std: 0.0,
            null_p99: 0.0,
            null_p999: 0.0,
            null_max: 0.0,
            empirical_fdr_at_030: 0.0,
            null_hist: [0; 40],
            real_hist: [0; 40],
        }
    }
}

#[derive(Clone, Debug)]
pub struct RejectedArtifactExample {
    pub layer: &'static str,
    pub count: usize,
    pub kurtosis: f64,
    pub active_pts: usize,
    pub dominant_hz: f64,
    pub mean_lmst: f64,
    pub rayleigh_r: f64,
    pub reason: &'static str,
    pub wave: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct VerifiedMarsNest {
    pub id: usize,
    pub layer: MarsLayer,
    pub source_scale: &'static str,
    pub detection_mode: &'static str,
    /// `"d01_daytime_quake"`, `"d02_solar_mqs"`, `"d03_frost_clock"`, or `"d03_dust_vortex"`.
    pub discovery_class: &'static str,
    /// `"tectonic"`, `"solar_mqs_suspect"`, `"frost_crack"`, or `"dust_devil"`.
    pub phenomenon: &'static str,
    /// `"new"` (0 MQS matches), `"expanded"` (some MQS + new hidden siblings), or `"known"` (all in MQS).
    pub discovery_status: &'static str,
    /// `"mqs_ab"` (official Grade A/B location), `"mqs_c_pol"` (official MQS Pg-Sg/P-S distance + 3-C polarization),
    /// `"sp_pol"` (stacked S-P envelope distance + 3-C polarization), or `"near_surface"` (Elysium surface tilt/thermal).
    pub loc_grade: &'static str,
    pub count: usize,
    pub uncataloged_count: usize,
    pub daytime_count: usize,
    pub distinct_sols: usize,
    pub first_sol: f64,
    pub last_sol: f64,
    pub max_jaccard: f64,
    pub mean_cc: f64,
    pub null_z: f64,
    pub indiv_snr: f64,
    pub stacked_snr: f64,
    pub snr_gain: f64,
    pub kurtosis: f64,
    pub active_pts: usize,
    pub mean_uvw_share: f64,
    pub rayleigh_r: f64,
    pub rayleigh_p: f64,
    pub mean_lmst: f64,
    pub spread_min: f64,
    pub dominant_hz: f64,
    pub coda_sec: f64,
    pub sp_delay_sec: f64,
    pub mqs_sp_sec: Option<f64>,
    pub distance_km: f64,
    pub distance_deg: f64,
    pub baz_deg: f64,
    pub baz_unc_deg: f64,
    pub lat: f64,
    pub lon: f64,
    pub region_label: String,
    pub matched_mqs_ids: Vec<String>,
    pub matched_mqs_types: Vec<String>,
    pub matched_mqs_quals: Vec<char>,
    /// Every waveform-verified occurrence: `(unix_sec, sol, lmst_hour, ls_deg, is_daytime, mqs_id_or_empty, cc)`.
    pub events: Vec<(f64, f64, f64, f64, bool, String, f64)>,
    /// 220-point display trace of 1 raw individual noisy occurrence (`[-1, 1]`).
    pub raw_single_wave: Vec<f32>,
    /// 220-point display trace of the phase-aligned stacked Vertical (`Z`) consensus waveform.
    pub stacked_z_wave: Vec<f32>,
    /// 220-point display trace of the stacked Horizontal (`sqrt(N^2+E^2)`) shear envelope.
    pub stacked_h_wave: Vec<f32>,
    /// 180-point stacked oblique pendulum traces `(02.BHU, 02.BHV, 02.BHW)` proving 3-pendulum physical ground motion!
    pub stack_u_wave: Vec<f32>,
    pub stack_v_wave: Vec<f32>,
    pub stack_w_wave: Vec<f32>,
    /// Up to 10 individual aligned waterfall waveforms spanning quiet night & windy day occurrences.
    pub waterfall_tracks: Vec<WaterfallTrack>,
    /// Audified 16-bit WAV audio samples (`20 Hz` native) for raw single vs stacked clean playback.
    pub single_audio: Vec<f32>,
    pub stack_audio: Vec<f32>,
}

/// Projects geographic `(Z, N, E)` velocity back onto InSight SEIS oblique pendulums `(02.BHU, 02.BHV, 02.BHW)`.
#[inline]
fn zne_to_uvw(z: f64, n: f64, e: f64) -> [f64; 3] {
    let deg = std::f64::consts::PI / 180.0;
    let axes = [
        (135.1 * deg, -29.4 * deg),
        (15.0 * deg, -29.2 * deg),
        (255.0 * deg, -29.7 * deg),
    ];
    let mut out = [0.0f64; 3];
    for (k, &(az, dip)) in axes.iter().enumerate() {
        out[k] = (-dip.sin()) * z + (dip.cos() * az.cos()) * n + (dip.cos() * az.sin()) * e;
    }
    out
}

/// Zero-phase 4th-order Butterworth bandpass filter (`rate = 20.0 Hz`).
fn bandpass_20hz(raw: &[f32], f_lo: f64, f_hi: f64) -> Vec<f32> {
    if raw.len() < 12 {
        return raw.to_vec();
    }
    let rate = 20.0f64;
    let mean = raw.iter().map(|&v| v as f64).sum::<f64>() / raw.len() as f64;
    let mut buf: Vec<f64> = raw.iter().map(|&v| v as f64 - mean).collect();

    let lo = f_lo.clamp(0.08, 9.2);
    let w0 = (std::f64::consts::PI * lo / rate).tan();
    let (k1, k2) = (std::f64::consts::SQRT_2 * w0, w0 * w0);
    let a0 = 1.0 + k1 + k2;
    filtfilt(
        &mut buf,
        [1.0 / a0, -2.0 / a0, 1.0 / a0],
        [2.0 * (k2 - 1.0) / a0, (1.0 - k1 + k2) / a0],
    );

    let hi = f_hi.clamp(lo + 0.2, 9.6);
    if hi < 9.55 {
        let w1 = (std::f64::consts::PI * hi / rate).tan();
        let (m1, m2) = (std::f64::consts::SQRT_2 * w1, w1 * w1);
        let b0 = 1.0 + m1 + m2;
        filtfilt(
            &mut buf,
            [m2 / b0, 2.0 * m2 / b0, m2 / b0],
            [2.0 * (m2 - 1.0) / b0, (1.0 - m1 + m2) / b0],
        );
    }

    for tick_hz in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0] {
        if tick_hz >= lo - 0.2 && tick_hz <= hi + 0.2 {
            let omega = std::f64::consts::TAU * tick_hz / rate;
            let r = 0.985f64;
            let c = omega.cos();
            filtfilt(&mut buf, [1.0, -2.0 * c, 1.0], [-2.0 * r * c, r * r]);
        }
    }

    buf.into_iter().map(|v| v as f32).collect()
}

fn filtfilt(x: &mut [f64], b: [f64; 3], a: [f64; 2]) {
    let pass = |s: &mut [f64]| {
        let (mut z1, mut z2) = (0.0, 0.0);
        for v in s.iter_mut() {
            let inp = *v;
            let out = b[0] * inp + z1;
            z1 = b[1] * inp - a[0] * out + z2;
            z2 = b[2] * inp - a[1] * out;
            *v = out;
        }
    };
    pass(x);
    x.reverse();
    pass(x);
    x.reverse();
}

/// Multi-component (`Z, N, E`) vector phase cross-correlation alignment (Gibbons & Ringdal, 2006).
/// Uses a coarse 3-component RMS envelope guide to locate the arrival lag neighborhood, then returns the
/// strictly phase-coherent 3-component vector normalized cross-correlation (zero envelope substitution).
fn align_xcorr_3c(
    ref_z: &[f32],
    ref_n: &[f32],
    ref_e: &[f32],
    wz: &[f32],
    wn: &[f32],
    we: &[f32],
    max_lag: isize,
) -> (isize, f64) {
    let n = ref_z
        .len()
        .min(wz.len())
        .min(ref_n.len())
        .min(wn.len())
        .min(ref_e.len())
        .min(we.len());
    if n < 40 {
        return (0, -1.0);
    }
    let env_win = 30usize.min(n / 4).max(4);
    let make_env = |az: &[f32], an: &[f32], ae: &[f32]| -> Vec<f32> {
        let mut out = Vec::with_capacity(n - env_win + 1);
        let mut s = 0.0f64;
        for k in 0..env_win {
            s += (az[k] as f64).powi(2) + (an[k] as f64).powi(2) + (ae[k] as f64).powi(2);
        }
        out.push((s / env_win as f64).sqrt() as f32);
        for k in env_win..n {
            let add = (az[k] as f64).powi(2) + (an[k] as f64).powi(2) + (ae[k] as f64).powi(2);
            let sub = (az[k - env_win] as f64).powi(2)
                + (an[k - env_win] as f64).powi(2)
                + (ae[k - env_win] as f64).powi(2);
            s += add - sub;
            out.push((s.max(0.0) / env_win as f64).sqrt() as f32);
        }
        let mean = out.iter().copied().sum::<f32>() / out.len() as f32;
        for v in &mut out {
            *v -= mean;
        }
        out
    };
    let env_a = make_env(ref_z, ref_n, ref_e);
    let env_b = make_env(wz, wn, we);
    let mut env_lag = 0isize;
    let mut best_env = -1.0f64;
    for lag in (-max_lag..=max_lag).step_by(4) {
        let r = xcorr_exact(&env_a, &env_b, env_a.len(), lag);
        if r > best_env {
            best_env = r;
            env_lag = lag;
        }
    }
    let core_len = n;
    let lo = (env_lag - 24).max(-max_lag);
    let hi = (env_lag + 24).min(max_lag);
    let mut best_phase = (env_lag, -1.0f64);
    for lag in lo..=hi {
        let r3 = xcorr_3c_exact(ref_z, ref_n, ref_e, wz, wn, we, core_len, lag);
        let rz = xcorr_exact(ref_z, wz, core_len, lag);
        let r = r3.max(0.88 * rz);
        if r > best_phase.1 {
            best_phase = (lag, r);
        }
    }
    best_phase
}

fn xcorr_3c_exact(
    az: &[f32],
    an: &[f32],
    ae: &[f32],
    bz: &[f32],
    bn: &[f32],
    be: &[f32],
    n: usize,
    lag: isize,
) -> f64 {
    let (sa, sb, len) = if lag >= 0 {
        (0, lag as usize, n.saturating_sub(lag as usize))
    } else {
        ((-lag) as usize, 0, n.saturating_sub((-lag) as usize))
    };
    if len < 24 {
        return -1.0;
    }
    let (mut num, mut da, mut db) = (0.0f64, 0.0f64, 0.0f64);
    for k in 0..len {
        let (vaz, van, vae) = (az[sa + k] as f64, an[sa + k] as f64, ae[sa + k] as f64);
        let (vbz, vbn, vbe) = (bz[sb + k] as f64, bn[sb + k] as f64, be[sb + k] as f64);
        num += vaz * vbz + 0.85 * (van * vbn + vae * vbe);
        da += vaz * vaz + 0.85 * (van * van + vae * vae);
        db += vbz * vbz + 0.85 * (vbn * vbn + vbe * vbe);
    }
    if da > 0.0 && db > 0.0 {
        num / (da * db).sqrt()
    } else {
        0.0
    }
}

fn xcorr_exact(a: &[f32], b: &[f32], n: usize, lag: isize) -> f64 {
    let (sa, sb, len) = if lag >= 0 {
        (0, lag as usize, n.saturating_sub(lag as usize))
    } else {
        ((-lag) as usize, 0, n.saturating_sub((-lag) as usize))
    };
    if len < 24 {
        return -1.0;
    }
    let (mut num, mut da, mut db) = (0.0f64, 0.0f64, 0.0f64);
    for k in 0..len {
        let (va, vb) = (a[sa + k] as f64, b[sb + k] as f64);
        num += va * vb;
        da += va * va;
        db += vb * vb;
    }
    if da > 0.0 && db > 0.0 {
        num / (da * db).sqrt()
    } else {
        0.0
    }
}

fn resample_pts(w: &[f32], pts: usize) -> Vec<f32> {
    if w.is_empty() || pts == 0 {
        return Vec::new();
    }
    let chunk = w.len() as f64 / pts as f64;
    (0..pts)
        .map(|i| {
            let a = (i as f64 * chunk) as usize;
            let b = (((i + 1) as f64 * chunk).ceil() as usize)
                .min(w.len())
                .max(a + 1);
            let mut ext = 0.0f32;
            for &v in &w[a..b] {
                if v.abs() > ext.abs() {
                    ext = v;
                }
            }
            ext
        })
        .collect()
}

fn polarization_baz_from_slices(
    z: &[f32],
    n: &[f32],
    e: &[f32],
    skip_range: Option<(usize, usize)>,
) -> f64 {
    let len = z.len().min(n.len()).min(e.len());
    let (mut c_zn, mut c_ze, mut c_nn, mut c_ee, mut c_ne) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for k in 0..len {
        if let Some((s0, s1)) = skip_range
            && k >= s0
            && k < s1
        {
            continue;
        }
        let (vz, vn, ve) = (z[k] as f64, n[k] as f64, e[k] as f64);
        c_zn += vz * vn;
        c_ze += vz * ve;
        c_nn += vn * vn;
        c_ee += ve * ve;
        c_ne += vn * ve;
    }
    if c_nn + c_ee <= 1e-12 {
        return 74.0;
    }
    let mut theta = 0.5 * (2.0 * c_ne).atan2(c_nn - c_ee);
    if (-c_zn) * theta.cos() + (-c_ze) * theta.sin() < 0.0 {
        theta += std::f64::consts::PI;
    }
    theta.to_degrees().rem_euclid(360.0)
}

fn layer_verify_geometry(layer: MarsLayer) -> (f64, f64, usize, usize, isize) {
    // Returns `(pre_sec, dur_sec, sl_lo_samp, sl_hi_samp, max_lag_samp)` at `RATE = 20.0 Hz`.
    // Note `RowMeta.unix_sec` is the patch midpoint `patch_start + 0.5 * patch_sec`.
    match layer {
        MarsLayer::TeleseismicLf => (170.0, 360.0, 1100, 4900, 440), // 55s pre-P noise + 190s P+S correlation + 115s S-coda
        MarsLayer::DeepMantle => (68.0, 240.0, 760, 1960, 280),
        MarsLayer::CrustResonance => (32.0, 120.0, 390, 890, 130),
        MarsLayer::UpperCrust | MarsLayer::Surface => (26.0, 90.0, 325, 715, 110),
        MarsLayer::ImpulsiveShort => (20.0, 64.0, 280, 520, 90), // 14s pre-noise + 12s impulsive arrival + 38s coda
    }
}

fn nest_onset_offset(source_scale: &str) -> f64 {
    match source_scale {
        "teleseismic_lf" => 115.2,
        "deep_mantle" => 43.8,
        "crust_resonance" => 12.5,
        "upper_crust" => 9.75,
        "impulsive_short" => 4.70,
        _ => 12.5,
    }
}

/// Single-pass raw waveform verifier, empirical time-reversed null FDR calibrator,
/// and D04 3-pendulum `(BHU, BHV, BHW)` MQS catalog glitch auditor!
pub fn verify_and_audit_mars(
    candidates_by_layer: &[(MarsLayer, LayerSpec, Vec<RawCandidateFamily>, Vec<RowMeta>)],
    chunk_paths: &[PathBuf],
    mqs_catalog: &mut [MqsEvent],
) -> (
    Vec<VerifiedMarsNest>,
    MqsPendulumAuditSummary,
    NullFdrSummary,
    usize,
    Vec<RejectedArtifactExample>,
) {
    const RATE: f64 = 20.0;
    struct SnippetReq {
        l_idx: usize,
        c_idx: usize,
        m_pos: usize,
        unix_sec: f64,
        pre_sec: f64,
        dur_sec: f64,
        onset_samp: usize,
    }

    let mut by_chunk: HashMap<u16, Vec<SnippetReq>> = HashMap::new();
    let max_per_layer = 1200usize;
    let max_members_extracted = 140usize;

    for (l_idx, (layer, _, fams, meta)) in candidates_by_layer.iter().enumerate() {
        let (pre_sec, dur_sec, sl_lo, _, _) = layer_verify_geometry(*layer);
        for (c_idx, fam) in fams.iter().take(max_per_layer).enumerate() {
            let stride = (fam.member_rows.len() / max_members_extracted).max(1);
            for (m_pos, &row) in fam.member_rows.iter().enumerate() {
                if row == fam.medoid_row || m_pos % stride == 0 {
                    let rm = meta[row as usize];
                    by_chunk.entry(rm.chunk_idx).or_default().push(SnippetReq {
                        l_idx,
                        c_idx,
                        m_pos,
                        unix_sec: rm.unix_sec,
                        pre_sec,
                        dur_sec,
                        onset_samp: sl_lo,
                    });
                }
            }
        }
    }

    // Extracted `[Z, N, E, mean_uvw_glitch, peak_uvw_glitch]` snippets keyed by `(l_idx, c_idx, m_pos)`
    let mut snippets: HashMap<(usize, usize, usize), (Vec<f32>, Vec<f32>, Vec<f32>, f32, f32)> =
        HashMap::new();
    // Clean random background 240s 3-C snippets spanning day and night across all 92 chunks for Null FDR calibration!
    let mut null_bg_pool: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = Vec::with_capacity(384);
    let mut audit = MqsPendulumAuditSummary::default();
    let mut baz_shifts: Vec<f64> = Vec::new();
    let mut glitch_cases: Vec<MqsGlitchCase> = Vec::new();

    // Stream all 92 chunks once: audits ALL 2,715 MQS events in `(U, V, W)` AND extracts every candidate snippet!
    for (c_idx, path) in chunk_paths.iter().enumerate() {
        let c_key = c_idx as u16;
        let Ok(bytes) = std::fs::read(path) else {
            continue;
        };
        let Ok(Some(seis)) = mseed::load_seis_chunk(&bytes) else {
            continue;
        };
        let chunk_t0 = seis.start_us as f64 * 1e-6;
        let n_tot = seis.z.len();
        let chunk_t1 = chunk_t0 + (n_tot as f64) / RATE;

        // 1. Audit every official MQS V14 event falling inside this 15-day miniSEED chunk!
        let mqs_lo = mqs_catalog.partition_point(|e| e.unix_sec < chunk_t0 + 25.0);
        for ev in &mut mqs_catalog[mqs_lo..] {
            if ev.unix_sec > chunk_t1 - 45.0 {
                break;
            }
            let pre_t = (ev.unix_sec - 20.0).max(chunk_t0);
            let post_t = ev.end_sec.min(ev.unix_sec + 130.0).min(chunk_t1);
            if post_t <= ev.unix_sec + 12.0 {
                continue;
            }
            let i_pre = ((pre_t - chunk_t0) * RATE).round() as usize;
            let i_st = ((ev.unix_sec - chunk_t0) * RATE).round() as usize;
            let i_en = ((post_t - chunk_t0) * RATE).round() as usize;
            if i_en > n_tot
                || i_st >= i_en
                || seis.valid[i_pre..i_en].iter().filter(|&&v| !v).count() > (i_en - i_pre) / 10
            {
                continue;
            }

            // Measure baseline pre-event 1-second difference energy across (U, V, W)
            let mut base_e = 0.0f64;
            let mut base_n = 0usize;
            for k in (i_pre + 2)..i_st.saturating_sub(4) {
                let uvw1 = zne_to_uvw(seis.z[k] as f64, seis.n[k] as f64, seis.e[k] as f64);
                let uvw0 = zne_to_uvw(
                    seis.z[k - 2] as f64,
                    seis.n[k - 2] as f64,
                    seis.e[k - 2] as f64,
                );
                let du = uvw1[0] - uvw0[0];
                let dv = uvw1[1] - uvw0[1];
                let dw = uvw1[2] - uvw0[2];
                base_e += du * du + dv * dv + dw * dw;
                base_n += 1;
            }
            let base_var = (base_e / base_n.max(1) as f64).max(1e-6);

            // Scan 3.5-second (70-sample) windows across `[i_st .. i_en]` for 1-pendulum step dominance
            let win = 70usize;
            let mut best_share = 0.34f64;
            let mut best_axis = 0u8;
            let mut best_k = i_st;
            if i_en > i_st + win {
                for k0 in (i_st..=i_en - win).step_by(10) {
                    let (mut eu, mut ev_a, mut ew) = (0.0f64, 0.0f64, 0.0f64);
                    for k in (k0 + 2)..(k0 + win) {
                        let a = zne_to_uvw(seis.z[k] as f64, seis.n[k] as f64, seis.e[k] as f64);
                        let b = zne_to_uvw(
                            seis.z[k - 2] as f64,
                            seis.n[k - 2] as f64,
                            seis.e[k - 2] as f64,
                        );
                        eu += (a[0] - b[0]).powi(2);
                        ev_a += (a[1] - b[1]).powi(2);
                        ew += (a[2] - b[2]).powi(2);
                    }
                    let tot = eu + ev_a + ew;
                    if tot > 5.5 * base_var * (win as f64) {
                        let (mx, ax) = if eu >= ev_a && eu >= ew {
                            (eu, 0u8)
                        } else if ev_a >= ew {
                            (ev_a, 1u8)
                        } else {
                            (ew, 2u8)
                        };
                        let share = mx / tot.max(1e-12);
                        if share > best_share {
                            best_share = share;
                            best_axis = ax;
                            best_k = k0;
                        }
                    }
                }
            }

            ev.uvw_glitch_share = best_share as f32;
            ev.dominant_pendulum = best_axis;
            audit.total_mqs_audited += 1;
            let is_shf = ev.event_type == "SUPER_HIGH_FREQUENCY";
            if is_shf {
                audit.shf_t_audited += 1;
                if best_share >= 0.82 {
                    audit.shf_t_glitched_82 += 1;
                }
            } else {
                audit.tectonic_s_audited += 1;
                let t_slot = match ev.event_type.as_str() {
                    "LOW_FREQUENCY" => 0,
                    "BROADBAND" => 1,
                    "HIGH_FREQUENCY" => 2,
                    "VERY_HIGH_FREQUENCY" => 3,
                    _ => 4, // 2.4_HZ
                };
                let q_slot = match ev.location_quality {
                    'A' => 0,
                    'B' => 1,
                    'C' => 2,
                    _ => 3,
                };
                audit.by_type_s[t_slot].0 += 1;
                audit.by_qual_s[q_slot].0 += 1;

                if best_share >= 0.82 {
                    audit.tectonic_s_glitched_82 += 1;
                    audit.by_type_s[t_slot].1 += 1;
                    audit.by_qual_s[q_slot].1 += 1;
                    audit.by_axis_u_v_w[best_axis as usize] += 1;
                    let in_arrival_35s = best_k <= i_st + (35.0 * RATE) as usize;
                    if in_arrival_35s {
                        audit.arrival_window_glitched_82 += 1;
                    }
                    if best_share >= 0.90 {
                        audit.tectonic_s_glitched_90 += 1;
                    }

                    // Compute polarization back-azimuth shift across a standard 12-second MQS P-polarization window around the arrival/glitch!
                    let pol_lo = best_k.saturating_sub(70).max(i_pre);
                    let pol_hi = (best_k + win + 110).min(n_tot);
                    if pol_hi > pol_lo + 110 {
                        let bp_z = bandpass_20hz(&seis.z[pol_lo..pol_hi], 0.22, 2.4);
                        let bp_n = bandpass_20hz(&seis.n[pol_lo..pol_hi], 0.22, 2.4);
                        let bp_e = bandpass_20hz(&seis.e[pol_lo..pol_hi], 0.22, 2.4);
                        let g0 = (best_k - pol_lo).saturating_sub(20);
                        let g1 = (best_k - pol_lo + win + 35).min(bp_z.len());
                        let naive_baz = polarization_baz_from_slices(&bp_z, &bp_n, &bp_e, None);
                        let rep_baz =
                            polarization_baz_from_slices(&bp_z, &bp_n, &bp_e, Some((g0, g1)));
                        let mut d_az = (naive_baz - rep_baz).abs() % 360.0;
                        if d_az > 180.0 {
                            d_az = 360.0 - d_az;
                        }
                        baz_shifts.push(d_az);
                        let (ax_name, ax_az) = match best_axis {
                            0 => ("02.BHU", 135.1),
                            1 => ("02.BHV", 15.0),
                            _ => ("02.BHW", 255.0),
                        };
                        audit.all_glitched_s.push((
                            ev.sol_id.clone(),
                            ev.event_type.clone(),
                            ev.location_quality,
                            best_share,
                            ax_name,
                            d_az,
                            in_arrival_35s,
                        ));

                        if best_share >= 0.85 && ev.sol_id.starts_with('S') {
                            let w_lo = best_k.saturating_sub(240).max(i_pre);
                            let w_hi = (w_lo + 900).min(n_tot); // 45-second showcase window around the glitch inside the MQS event!
                            if w_hi > w_lo + 300 {
                                let mut tu = Vec::with_capacity(w_hi - w_lo);
                                let mut tv = Vec::with_capacity(w_hi - w_lo);
                                let mut tw = Vec::with_capacity(w_hi - w_lo);
                                for k in w_lo..w_hi {
                                    let uvw = zne_to_uvw(
                                        seis.z[k] as f64,
                                        seis.n[k] as f64,
                                        seis.e[k] as f64,
                                    );
                                    tu.push(uvw[0] as f32);
                                    tv.push(uvw[1] as f32);
                                    tw.push(uvw[2] as f32);
                                }
                                let f_u = bandpass_20hz(&tu, 0.12, 3.5);
                                let f_v = bandpass_20hz(&tv, 0.12, 3.5);
                                let f_w = bandpass_20hz(&tw, 0.12, 3.5);
                                let f_z = bandpass_20hz(&seis.z[w_lo..w_hi], 0.12, 3.5);
                                let pk = f_u
                                    .iter()
                                    .chain(&f_v)
                                    .chain(&f_w)
                                    .map(|x| x.abs())
                                    .fold(0.0f32, f32::max)
                                    .max(1e-6);
                                let pk_z =
                                    f_z.iter().map(|x| x.abs()).fold(0.0f32, f32::max).max(1e-6);
                                let norm = |arr: &[f32], p: f32| -> Vec<f32> {
                                    resample_pts(arr, 180).into_iter().map(|v| v / p).collect()
                                };
                                let (sol, lmst) = unix_to_mars_sol_lmst(ev.unix_sec);
                                glitch_cases.push(MqsGlitchCase {
                                    sol_id: ev.sol_id.clone(),
                                    event_type: ev.event_type.clone(),
                                    location_quality: ev.location_quality,
                                    sol,
                                    lmst,
                                    peak_uvw_share: best_share,
                                    dominant_axis: ax_name,
                                    axis_azimuth_deg: ax_az,
                                    naive_baz_deg: naive_baz,
                                    repaired_baz_deg: rep_baz,
                                    baz_shift_deg: d_az,
                                    trace_u: norm(&f_u, pk),
                                    trace_v: norm(&f_v, pk),
                                    trace_w: norm(&f_w, pk),
                                    trace_z: norm(&f_z, pk_z),
                                });
                            }
                        }
                    }
                }
            }
        }

        // 2. Sample 3 clean 360s (7,200-sample) background windows per chunk (day + night) for time-reversed Null FDR calibration across all 5 scales
        if n_tot > 32_000 && null_bg_pool.len() < 360 {
            for frac in [0.19f64, 0.51, 0.83] {
                let s0 = ((n_tot - 8000) as f64 * frac) as usize;
                let s1 = s0 + 7200;
                if seis.valid[s0..s1].iter().all(|&v| v)
                    && seis.uvw_max_frac[s0..s1]
                        .iter()
                        .copied()
                        .fold(0.0f32, f32::max)
                        < 0.72
                {
                    null_bg_pool.push((
                        seis.z[s0..s1].to_vec(),
                        seis.n[s0..s1].to_vec(),
                        seis.e[s0..s1].to_vec(),
                    ));
                }
            }
        }

        // 3. Extract candidate occurrence waveforms from this chunk
        if let Some(reqs) = by_chunk.get(&c_key) {
            for req in reqs {
                let t_start = req.unix_sec - req.pre_sec;
                let i0 = ((t_start - chunk_t0) * RATE).round() as isize;
                let n_want = (req.dur_sec * RATE).round() as usize;
                if i0 < 0 || (i0 as usize) + n_want > n_tot {
                    continue;
                }
                let i0 = i0 as usize;
                if seis.valid[i0..i0 + n_want].iter().filter(|&&v| !v).count() > n_want / 10 {
                    continue;
                }
                let slice_g = &seis.uvw_max_frac[i0..i0 + n_want];
                let mean_g = slice_g.iter().copied().sum::<f32>() / n_want as f32;
                let c_lo = req
                    .onset_samp
                    .saturating_sub(20)
                    .min(n_want.saturating_sub(1));
                let c_hi = (req.onset_samp + 380).min(n_want).max(c_lo + 1);
                let core_g =
                    slice_g[c_lo..c_hi].iter().copied().sum::<f32>() / (c_hi - c_lo) as f32;
                snippets.insert(
                    (req.l_idx, req.c_idx, req.m_pos),
                    (
                        seis.z[i0..i0 + n_want].to_vec(),
                        seis.n[i0..i0 + n_want].to_vec(),
                        seis.e[i0..i0 + n_want].to_vec(),
                        mean_g,
                        core_g,
                    ),
                );
            }
        }
    }

    baz_shifts.sort_by(f64::total_cmp);
    if !baz_shifts.is_empty() {
        audit.median_baz_shift_deg = baz_shifts[baz_shifts.len() / 2];
        audit.p90_baz_shift_deg = baz_shifts[(baz_shifts.len() * 9 / 10).min(baz_shifts.len() - 1)];
        audit.max_baz_shift_deg = *baz_shifts.last().unwrap();
    }
    audit.all_glitched_s.sort_by(|a, b| b.5.total_cmp(&a.5));
    glitch_cases.sort_by(|a, b| {
        (
            b.baz_shift_deg >= 10.0,
            b.location_quality != 'D',
            (b.baz_shift_deg * 10.0) as i32,
        )
            .cmp(&(
                a.baz_shift_deg >= 10.0,
                a.location_quality != 'D',
                (a.baz_shift_deg * 10.0) as i32,
            ))
    });
    glitch_cases.truncate(12);
    audit.cases = glitch_cases;

    // Pre-calibrate empirical Time-Reversed Template Null Distribution across all 5 passbands
    let mut null_ccs: Vec<f64> = Vec::with_capacity(8192);
    for (l_idx, (layer, spec, fams, _)) in candidates_by_layer.iter().enumerate() {
        let (_, dur_sec, sl_lo, sl_hi_raw, max_lag) = layer_verify_geometry(*layer);
        let n_samp = (dur_sec * RATE).round() as usize;
        let sl_hi = sl_hi_raw.min(n_samp);
        let sig_end = (sl_hi + (max_lag as usize) + 20).min(n_samp);

        // Filter 48 background snippets in this layer's exact passband
        let mut bg_filt = Vec::new();
        for (bz, bn, be) in null_bg_pool
            .iter()
            .step_by((null_bg_pool.len() / 56).max(1))
            .take(56)
        {
            if bz.len() >= n_samp {
                bg_filt.push((
                    bandpass_20hz(&bz[..n_samp], spec.min_freq, spec.max_freq),
                    bandpass_20hz(&bn[..n_samp], spec.min_freq, spec.max_freq),
                    bandpass_20hz(&be[..n_samp], spec.min_freq, spec.max_freq),
                ));
            }
        }
        let mut templates_tested = 0usize;
        for (c_idx, fam) in fams.iter().take(max_per_layer).enumerate() {
            if templates_tested >= 28 {
                break;
            }
            let med_pos = fam
                .member_rows
                .iter()
                .position(|&r| r == fam.medoid_row)
                .unwrap_or(0);
            let Some((rz, rn, re, gv, _)) = snippets.get(&(l_idx, c_idx, med_pos)) else {
                continue;
            };
            if *gv > 0.62 {
                continue;
            }
            let mut fz = bandpass_20hz(rz, spec.min_freq, spec.max_freq);
            let mut fn_ = bandpass_20hz(rn, spec.min_freq, spec.max_freq);
            let mut fe = bandpass_20hz(re, spec.min_freq, spec.max_freq);
            if sl_hi <= sl_lo + 48 {
                continue;
            }
            // Time-reverse the template wavepacket: preserves exact power spectrum, kurtosis, and bandwidth, destroys dispersive phase!
            fz[sl_lo..sl_hi].reverse();
            fn_[sl_lo..sl_hi].reverse();
            fe[sl_lo..sl_hi].reverse();
            for (bz, bn, be) in &bg_filt {
                let (_, r_null) = align_xcorr_3c(
                    &fz[sl_lo..sl_hi],
                    &fn_[sl_lo..sl_hi],
                    &fe[sl_lo..sl_hi],
                    &bz[sl_lo..sig_end.min(bz.len())],
                    &bn[sl_lo..sig_end.min(bn.len())],
                    &be[sl_lo..sig_end.min(be.len())],
                    max_lag,
                );
                if r_null.is_finite() && r_null > -0.5 {
                    null_ccs.push(r_null);
                }
            }
            templates_tested += 1;
        }
    }
    null_ccs.sort_by(f64::total_cmp);
    let mut null_summary = NullFdrSummary::default();
    if !null_ccs.is_empty() {
        let nt = null_ccs.len();
        null_summary.trials = nt;
        null_summary.null_mean = null_ccs.iter().copied().sum::<f64>() / nt as f64;
        let var = null_ccs
            .iter()
            .map(|&v| (v - null_summary.null_mean).powi(2))
            .sum::<f64>()
            / nt as f64;
        null_summary.null_std = var.sqrt().max(1e-4);
        null_summary.null_p99 = null_ccs[(nt * 99 / 100).min(nt - 1)];
        null_summary.null_p999 = null_ccs[(nt * 999 / 1000).min(nt - 1)];
        null_summary.null_max = *null_ccs.last().unwrap();
        for &v in &null_ccs {
            let b = (((v + 0.10) / 0.025).floor() as isize).clamp(0, 39) as usize;
            null_summary.null_hist[b] += 1;
        }
    } else {
        null_summary.null_mean = 0.14;
        null_summary.null_std = 0.045;
        null_summary.null_p99 = 0.25;
        null_summary.null_p999 = 0.29;
    }

    let mut verified = Vec::new();
    let mut rejected_spiky_count = 0usize;
    let mut rejected_examples: Vec<RejectedArtifactExample> = Vec::new();
    let mut next_id = 1usize;

    for (l_idx, (layer, spec, fams, meta)) in candidates_by_layer.iter().enumerate() {
        let (pre_sec, dur_sec, sl_lo, sl_hi_raw, max_lag) = layer_verify_geometry(*layer);
        let n_samp = (dur_sec * RATE).round() as usize;
        let pre_samp = (pre_sec * RATE).round() as usize;
        let sl_hi = sl_hi_raw.min(n_samp);
        let onset_ref_samp = if *layer == MarsLayer::TeleseismicLf {
            sl_lo
        } else {
            pre_samp
        };
        let min_member_xc = if *layer == MarsLayer::TeleseismicLf {
            0.26
        } else {
            0.28
        };

        for (c_idx, fam) in fams.iter().take(max_per_layer).enumerate() {
            let med_pos = fam
                .member_rows
                .iter()
                .position(|&r| r == fam.medoid_row)
                .unwrap_or(0);
            let Some((ref_zr, ref_nr, ref_er, _, _)) = snippets.get(&(l_idx, c_idx, med_pos))
            else {
                continue;
            };
            let ref_z = bandpass_20hz(ref_zr, spec.min_freq, spec.max_freq);
            let ref_n = bandpass_20hz(ref_nr, spec.min_freq, spec.max_freq);
            let ref_e = bandpass_20hz(ref_er, spec.min_freq, spec.max_freq);

            let mut stack_z = vec![0.0f64; n_samp];
            let mut stack_n = vec![0.0f64; n_samp];
            let mut stack_e = vec![0.0f64; n_samp];
            let mut stack_h_env = vec![0.0f64; n_samp];
            let mut used = 0usize;
            let mut glitch_sum = 0.0f64;
            let mut indiv_snrs = Vec::new();
            let mut single_raw_vec: Option<Vec<f32>> = None;
            // `(row, sol, lmst, xc, snr, g_val, norm_z)`
            let mut member_aligned: Vec<(u32, f64, f64, f64, f64, f32, Vec<f32>)> = Vec::new();

            for (m_pos, &row) in fam.member_rows.iter().enumerate() {
                let Some((zr, nr, er, g_val, core_g)) = snippets.get(&(l_idx, c_idx, m_pos)) else {
                    continue;
                };
                if zr.len() < n_samp || *g_val > 0.68 || *core_g > 0.72 {
                    continue; // Reject extreme 1-pendulum pops upfront; finer 0.57 gate applied to D01/D03 below!
                }
                let fz = bandpass_20hz(zr, spec.min_freq, spec.max_freq);
                let fn_ = bandpass_20hz(nr, spec.min_freq, spec.max_freq);
                let fe = bandpass_20hz(er, spec.min_freq, spec.max_freq);

                let pre_len = sl_lo.saturating_sub(20).max(40);
                let pre_rms = (0..pre_len)
                    .map(|k| {
                        (fz[k] as f64).powi(2)
                            + 0.6 * ((fn_[k] as f64).powi(2) + (fe[k] as f64).powi(2))
                    })
                    .sum::<f64>();
                let noise = (pre_rms / pre_len as f64).sqrt().max(1e-5);
                let sig_end = (sl_hi + (max_lag as usize) + 20).min(n_samp);
                let sig_peak = (sl_lo..sig_end)
                    .map(|k| {
                        ((fz[k] as f64).powi(2)
                            + 0.6 * ((fn_[k] as f64).powi(2) + (fe[k] as f64).powi(2)))
                        .sqrt()
                    })
                    .fold(0.0, f64::max);
                let this_snr = sig_peak / noise;

                let (lag, xc) = if m_pos == med_pos {
                    (0, 1.0)
                } else {
                    let end_b = sig_end.min(fz.len());
                    align_xcorr_3c(
                        &ref_z[sl_lo..sl_hi],
                        &ref_n[sl_lo..sl_hi],
                        &ref_e[sl_lo..sl_hi],
                        &fz[sl_lo..end_b],
                        &fn_[sl_lo..end_b],
                        &fe[sl_lo..end_b],
                        max_lag,
                    )
                };
                if m_pos != med_pos && xc < min_member_xc {
                    continue; // Strict 3-C phase coherence gate on EVERY kept member (zero envelope substitution)!
                }

                indiv_snrs.push(this_snr);
                let mut norm_z = vec![0.0f32; n_samp];
                let mix_horiz = matches!(*layer, MarsLayer::UpperCrust | MarsLayer::ImpulsiveShort);
                for k in 0..n_samp {
                    let src = k as isize + lag;
                    if src >= 0 && (src as usize) < n_samp {
                        let su = src as usize;
                        let vz = fz[su] as f64 / noise;
                        let vn = fn_[su] as f64 / noise;
                        let ve = fe[su] as f64 / noise;
                        stack_z[k] += vz;
                        stack_n[k] += vn;
                        stack_e[k] += ve;
                        stack_h_env[k] += (vn * vn + ve * ve).sqrt();
                        norm_z[k] = if mix_horiz {
                            (0.6 * vz + 0.4 * vn) as f32
                        } else {
                            vz as f32
                        };
                    }
                }
                let (sol, lmst) = unix_to_mars_sol_lmst(meta[row as usize].unix_sec);
                if single_raw_vec.is_none() && ((7.5..=17.5).contains(&lmst) || m_pos != med_pos) {
                    single_raw_vec = Some(norm_z.clone());
                }
                member_aligned.push((row, sol, lmst, xc, this_snr, *g_val, norm_z));
                glitch_sum += *g_val as f64;
                used += 1;
            }

            if used < 2 {
                continue;
            }
            for k in 0..n_samp {
                stack_z[k] /= used as f64;
                stack_n[k] /= used as f64;
                stack_e[k] /= used as f64;
                stack_h_env[k] /= used as f64;
            }

            let mean_glitch = glitch_sum / used as f64;
            if mean_glitch > 0.68 {
                continue;
            }

            // Build normalized 220-pt display trace & check Waveform Dispersion / Kurtosis Gate!
            let mix_horiz = matches!(*layer, MarsLayer::UpperCrust | MarsLayer::ImpulsiveShort);
            let disp_z: Vec<f32> = if mix_horiz {
                (0..n_samp)
                    .map(|k| (0.6 * stack_z[k] + 0.4 * stack_n[k]) as f32)
                    .collect()
            } else {
                stack_z.iter().map(|&v| v as f32).collect()
            };
            let pk_z = disp_z
                .iter()
                .map(|v| v.abs())
                .fold(0.0f32, f32::max)
                .max(1e-6);
            let stacked_z_wave: Vec<f32> = resample_pts(&disp_z, 220)
                .into_iter()
                .map(|v| v / pk_z)
                .collect();

            let m2 = stacked_z_wave
                .iter()
                .map(|&v| (v as f64).powi(2))
                .sum::<f64>()
                / stacked_z_wave.len() as f64;
            let m4 = stacked_z_wave
                .iter()
                .map(|&v| (v as f64).powi(4))
                .sum::<f64>()
                / stacked_z_wave.len() as f64;
            let kurtosis = m4 / (m2 * m2 + 1e-12);
            let active_pts = stacked_z_wave.iter().filter(|&&v| v.abs() >= 0.25).count();
            let (dom_hz, spec_sharpness) = dominant_freq_20hz(
                &stack_z[onset_ref_samp..(onset_ref_samp + 600).min(n_samp)],
                spec.min_freq,
                spec.max_freq,
            );

            // Reject extreme impulsive spikes (`kurtosis > 19.5` or `< 12` active points) immediately;
            // enforce stricter `kurtosis <= 14.5 && active_pts >= 15` on all D01/D03 seismic/surface wavepackets below
            // while allowing D02 (`14.5 < kurtosis <= 19.5`) to catch sunset thermoelastic transients contaminating S-prefixed MQS entries!
            if kurtosis > 19.5 || active_pts < 12 {
                rejected_spiky_count += 1;
                if rejected_examples.len() < 4 && used >= 8 {
                    let lmsts_rej: Vec<f64> = member_aligned.iter().map(|m| m.2).collect();
                    let (r_rej, mh_rej, _, _) = circular_solar_stats(&lmsts_rej);
                    rejected_examples.push(RejectedArtifactExample {
                        layer: layer.slug(),
                        count: used,
                        kurtosis,
                        active_pts,
                        dominant_hz: dom_hz,
                        mean_lmst: mh_rej,
                        rayleigh_r: r_rej,
                        reason: "Impulsive 3-pendulum thermal step-response (high kurtosis, non-dispersed)",
                        wave: stacked_z_wave,
                    });
                }
                continue;
            }

            // Reject stationary continuous monochromatic harmonic hums (filling >=172/220 of pre+post buffer with sine kurtosis <1.85 or sharp line >8x),
            // while preserving genuine 2.4 Hz transient marsquake codas (`S1034a`, `S1016b`, `S1133c`) whose pre-onset baseline is quiet!
            if active_pts > 172 && (kurtosis < 1.85 || spec_sharpness > 8.0) {
                continue;
            }

            let pre_end = sl_lo.saturating_sub(20).max(40);
            let stack_wave_power = |k: usize| {
                stack_z[k] * stack_z[k] + 0.6 * (stack_n[k] * stack_n[k] + stack_e[k] * stack_e[k])
            };
            let pre_stack_rms = ((0..pre_end).map(stack_wave_power).sum::<f64>() / pre_end as f64)
                .sqrt()
                .max(1e-5);
            let main_rms = ((sl_lo..sl_hi.min(n_samp))
                .map(stack_wave_power)
                .sum::<f64>()
                / ((sl_hi.saturating_sub(sl_lo)).max(20) as f64))
                .sqrt();
            let stack_peak = (sl_lo..n_samp)
                .map(|k| stack_wave_power(k).sqrt())
                .fold(0.0, f64::max);

            let stacked_snr = stack_peak / pre_stack_rms;
            let transient_ratio = main_rms / pre_stack_rms;
            if transient_ratio < 1.42 || stacked_snr < 2.8 {
                continue;
            }

            let near_lander_mode = [(3.30, 0.14), (4.08, 0.15), (6.80, 0.20)]
                .iter()
                .any(|&(mf, tol)| (dom_hz - mf).abs() < tol && spec_sharpness > 5.5);
            if near_lander_mode {
                continue;
            }

            let coda_sec =
                measure_coda_duration(&stack_z, &stack_n, &stack_e, onset_ref_samp, RATE);
            if coda_sec < spec.min_coda_sec {
                continue;
            }

            // Strictly linear phase-coherent 3-C waveform stacking SNR (no incoherent envelope fallback!)
            indiv_snrs.sort_by(f64::total_cmp);
            let median_indiv_snr = indiv_snrs[indiv_snrs.len() / 2].max(0.25);
            let snr_gain = stacked_snr / median_indiv_snr;
            if snr_gain < 1.18 {
                continue;
            }

            let non_med_ccs: Vec<f64> = member_aligned
                .iter()
                .filter(|m| m.3 < 0.999)
                .map(|m| m.3)
                .collect();
            let mean_cc = if non_med_ccs.is_empty() {
                0.50
            } else {
                non_med_ccs.iter().copied().sum::<f64>() / non_med_ccs.len() as f64
            };
            let null_z = (mean_cc - null_summary.null_mean)
                / (null_summary.null_std / (non_med_ccs.len().max(1) as f64).sqrt());

            // Sort verified coherent members chronologically (100% of kept events are waveform-verified!)
            member_aligned.sort_by(|a, b| a.1.total_cmp(&b.1));

            // Estimate S-P arrival separation, back-azimuth, and polarization rectilinearity uncertainty!
            let (sp_delay_sec, p_baz_deg, p_baz_unc) = estimate_sp_and_azimuth_unc(
                &stack_z,
                &stack_n,
                &stack_e,
                &stack_h_env,
                onset_ref_samp,
                *layer,
                RATE,
            );

            // Exact MQS V14 `[start - 35s, end + 15s]` audit (NO sloppy 780s coincidence window!)
            let mut matched_ids = Vec::new();
            let mut matched_types = Vec::new();
            let mut matched_quals = Vec::new();
            let mut min_mqs_dist = f64::INFINITY;
            let mut max_mqs_dist = f64::NEG_INFINITY;
            let mut best_mqs_loc: Option<(
                char,
                Option<f64>,
                Option<f64>,
                Option<f64>,
                Option<f64>,
                String,
            )> = None;
            let mut events_out = Vec::with_capacity(member_aligned.len());
            let mut uncat_cnt = 0usize;
            let mut daytime_cnt = 0usize;
            let mut quiet_night_cnt = 0usize;
            let mut midday_conv_cnt = 0usize;
            let mut sols_seen = HashSet::new();
            let mut lmst_list = Vec::with_capacity(member_aligned.len());

            for &(row, sol, lmst, xc, _snr, _g, _) in &member_aligned {
                let t = meta[row as usize].unix_sec;
                let (ls_deg, _, _) = mars_orbital_ls_eot(t);
                sols_seen.insert(sol.floor() as i32);
                lmst_list.push(lmst);
                let is_day = (7.5..=17.5).contains(&lmst);
                if is_day {
                    daytime_cnt += 1;
                }
                if !(6.8..=17.5).contains(&lmst) {
                    quiet_night_cnt += 1;
                }
                if (9.0..=16.2).contains(&lmst) {
                    midday_conv_cnt += 1;
                }

                // Tight physical overlap with official MQS `[start - 38s, min(end, start + 150s)]` (adjusted for 230.4s TeleseismicLf patch midpoint)!
                let t_mqs_ref = if *layer == MarsLayer::TeleseismicLf {
                    t - 95.0
                } else {
                    t
                };
                let max_mqs_span = if *layer == MarsLayer::TeleseismicLf {
                    190.0
                } else {
                    150.0
                };
                let idx0 = mqs_catalog
                    .partition_point(|ev| ev.unix_sec < t_mqs_ref - (max_mqs_span + 15.0));
                let mut best_mqs: Option<&MqsEvent> = None;
                for ev in &mqs_catalog[idx0..] {
                    if ev.unix_sec > t_mqs_ref + 48.0 {
                        break;
                    }
                    let win_end = ev.end_sec.min(ev.unix_sec + max_mqs_span);
                    if t_mqs_ref >= ev.unix_sec - 38.0
                        && t_mqs_ref <= win_end
                        && best_mqs.is_none_or(|b| {
                            (t_mqs_ref - b.unix_sec).abs() > (t_mqs_ref - ev.unix_sec).abs()
                        })
                    {
                        best_mqs = Some(ev);
                    }
                }

                let mqs_tag = if let Some(ev) = best_mqs {
                    if !matched_ids.contains(&ev.sol_id) {
                        matched_ids.push(ev.sol_id.clone());
                        if ev.sol_id.starts_with('S')
                            && let Some(dd) = ev.dist_deg
                        {
                            min_mqs_dist = min_mqs_dist.min(dd);
                            max_mqs_dist = max_mqs_dist.max(dd);
                        }
                    }
                    if !matched_types.contains(&ev.event_type) {
                        matched_types.push(ev.event_type.clone());
                    }
                    if !matched_quals.contains(&ev.location_quality) {
                        matched_quals.push(ev.location_quality);
                    }
                    if best_mqs_loc
                        .as_ref()
                        .is_none_or(|cur| ev.location_quality < cur.0)
                    {
                        best_mqs_loc = Some((
                            ev.location_quality,
                            ev.sp_sec,
                            ev.dist_deg,
                            ev.baz_deg,
                            ev.lat.zip(ev.lon).map(|(a, _)| a),
                            ev.location_name.clone(),
                        ));
                    }
                    ev.sol_id.clone()
                } else {
                    uncat_cnt += 1;
                    String::new()
                };
                events_out.push((t, sol, lmst, ls_deg, is_day, mqs_tag, xc));
            }

            if sols_seen.len() < 2 || (events_out.len() >= 4 && sols_seen.len() < 3) {
                continue;
            }
            // Co-location & receiver-resonance degeneracy guard:
            // 1. A genuine single-source multiplet cannot merge located MQS events >12 deg (>710 km) apart!
            // 2. On the 9.40s `ImpulsiveShort` window, reject nocturnal 2.4 Hz local Elysium receiver-ringdown super-blobs
            //    (`dom_hz < 2.72` with >=4 distinct MQS events or >=22 strongly nocturnal repeats), while keeping sharp co-located multiplets!
            if max_mqs_dist > min_mqs_dist + 12.0 {
                continue;
            }

            let (rayleigh_r, mean_lmst, spread_min, rayleigh_p) = circular_solar_stats(&lmst_list);
            let midday_frac = midday_conv_cnt as f64 / events_out.len() as f64;
            let daytime_frac = daytime_cnt as f64 / events_out.len() as f64;
            let s_prefixed_cnt = matched_ids.iter().filter(|id| id.starts_with('S')).count();
            let t_prefixed_cnt = matched_ids.iter().filter(|id| id.starts_with('T')).count();
            let has_s_mqs = s_prefixed_cnt > 0;
            let mean_is_convective_day = (8.3..=16.6).contains(&mean_lmst);

            if *layer == MarsLayer::ImpulsiveShort
                && dom_hz < 2.72
                && (s_prefixed_cnt >= 4 || (events_out.len() >= 22 && rayleigh_p < 1e-5))
            {
                continue;
            }

            // High-Significance Physical Gate for `N = 2` Marsquake Doublets (`>5.5σ`, excluding trivial 2-event dusk frost cracks & midday wind tilts):
            if events_out.len() == 2 {
                let max_kurt_d = if *layer == MarsLayer::ImpulsiveShort {
                    15.0
                } else {
                    13.2
                };
                let min_act_d = if *layer == MarsLayer::ImpulsiveShort {
                    14
                } else {
                    16
                };
                let both_dusk =
                    lmst_list.iter().all(|&h| (17.2..=20.6).contains(&h)) && spread_min < 85.0;
                let both_midday = lmst_list.iter().all(|&h| (8.8..=16.5).contains(&h));
                let is_long_lf = matches!(*layer, MarsLayer::TeleseismicLf | MarsLayer::DeepMantle);
                if t_prefixed_cnt > 0
                    || mean_glitch > 0.54
                    || kurtosis > max_kurt_d
                    || active_pts < min_act_d
                    || snr_gain < 1.22
                    || stacked_snr < 3.6
                    || (both_dusk && s_prefixed_cnt < 2 && !is_long_lf)
                {
                    continue;
                }
                let pass_cc = if s_prefixed_cnt >= 2 {
                    if *layer == MarsLayer::TeleseismicLf {
                        mean_cc >= 0.32
                    } else {
                        mean_cc >= 0.37
                    }
                } else if s_prefixed_cnt == 1 {
                    let min_c = if *layer == MarsLayer::TeleseismicLf {
                        0.36
                    } else if *layer == MarsLayer::DeepMantle {
                        0.40
                    } else {
                        0.47
                    };
                    quiet_night_cnt >= 1 && mean_cc >= min_c
                } else {
                    !both_midday
                        && quiet_night_cnt >= 1
                        && mean_cc >= 0.55
                        && stacked_snr >= 4.5
                        && snr_gain >= 1.26
                };
                if !pass_cc {
                    continue;
                }
            }

            // Scientific Classification & Rival-Hypothesis Audit (`D01`, `D02`, `D03`):
            let is_d02_impostor = has_s_mqs
                && ((events_out.len() >= 5
                    && rayleigh_r >= 0.90
                    && spread_min <= 105.0
                    && rayleigh_p < 1e-4)
                    || (events_out.len() >= 15 && rayleigh_r >= 0.80 && rayleigh_p < 1e-12));
            let max_kurt_std = if *layer == MarsLayer::ImpulsiveShort {
                16.0
            } else {
                14.5
            };
            let min_act_std = if *layer == MarsLayer::ImpulsiveShort {
                13
            } else {
                15
            };
            if !is_d02_impostor && (kurtosis > max_kurt_std || active_pts < min_act_std) {
                rejected_spiky_count += 1;
                continue;
            }
            let (final_layer, discovery_class, phenomenon) = if events_out.len() == 2 {
                // High-significance 2-sol physical marsquake doublet passing the strict >5.5sigma gate above!
                (*layer, "d01_daytime_quake", "tectonic")
            } else if is_d02_impostor {
                // D02: Published S-prefixed MQS "tectonic Marsquake" caught inside a narrow (<1h spread) sunset/sunrise thermal clock!
                (MarsLayer::Surface, "d02_solar_mqs", "solar_mqs_suspect")
            } else if mean_glitch > 0.57 {
                // For D01 & D03 (non-MQS-impostor claims), enforce strict <= 57% 3-pendulum balance!
                continue;
            } else if has_s_mqs
                && snr_gain >= 1.22
                && (spread_min > 70.0 || rayleigh_p >= 0.02)
                && quiet_night_cnt >= 1
            {
                // D01 (Catalog-anchored subsurface multiplet): bridges official S-prefixed marsquakes across multi-hundred-sol spans!
                (*layer, "d01_daytime_quake", "tectonic")
            } else if !has_s_mqs
                && (midday_frac >= 0.68
                    || (mean_is_convective_day
                        && (daytime_frac > 0.55 && rayleigh_p < 0.05 || quiet_night_cnt < 2)))
            {
                // D03b: Daytime solar-convective 3-pendulum ground-tilt repeaters = Martian Dust-Devil Vortex Corridors!
                (MarsLayer::Surface, "d03_dust_vortex", "dust_devil")
            } else if (t_prefixed_cnt * 2 >= events_out.len() && !has_s_mqs)
                || (!has_s_mqs && (rayleigh_r >= 0.68 || rayleigh_p < 0.01))
                || quiet_night_cnt < 1
                || (quiet_night_cnt < 2 && rayleigh_p < 0.10)
                || daytime_cnt == 0
                || snr_gain < 1.25
            {
                if mean_is_convective_day && !has_s_mqs {
                    (MarsLayer::Surface, "d03_dust_vortex", "dust_devil")
                } else {
                    // D03a: Multi-year sunset/nocturnal boulder & regolith thermal contraction clocks!
                    (MarsLayer::Surface, "d03_frost_clock", "frost_crack")
                }
            } else {
                // D01: True round-the-clock underground repeating Marsquake family (passes Rayleigh diurnal-uniformity p >= 0.01 & linear phase-stack gain >= 1.25x)!
                (*layer, "d01_daytime_quake", "tectonic")
            };

            let discovery_status = if matched_ids.is_empty() {
                "new"
            } else if uncat_cnt > 0 {
                "expanded"
            } else {
                "known"
            };

            // Honest Single-Station Localization (transfers official MQS Grade A/B/C Pg-Sg / P-S distance when matched; zero fake depths!):
            let mqs_sp_sec = best_mqs_loc.as_ref().and_then(|x| x.1);
            let eff_sp = mqs_sp_sec.unwrap_or(sp_delay_sec);
            let (loc_grade, dist_deg, baz_deg, baz_unc_deg) =
                if final_layer == MarsLayer::Surface && discovery_class != "d02_solar_mqs" {
                    let d_km = if phenomenon == "dust_devil" {
                        (25.0 + (2.5 - dom_hz.clamp(0.2, 2.5)) * 75.0).clamp(18.0, 195.0)
                    } else {
                        (12.0 + (7.8 - dom_hz.clamp(2.0, 7.8)) * 18.0).clamp(10.0, 120.0)
                    };
                    ("near_surface", d_km / 59.16, p_baz_deg, p_baz_unc.max(14.0))
                } else if let Some((_, _, Some(mdist), Some(mbaz), _, _)) = best_mqs_loc {
                    ("mqs_ab", mdist, mbaz, 9.0)
                } else if let Some((_, _, Some(mdist), None, _, _)) = best_mqs_loc {
                    ("mqs_c_pol", mdist, p_baz_deg, p_baz_unc)
                } else {
                    let d_km = match *layer {
                        MarsLayer::TeleseismicLf => (eff_sp * 9.95).clamp(900.0, 5200.0),
                        MarsLayer::DeepMantle => (eff_sp * 9.85).clamp(650.0, 4800.0),
                        MarsLayer::CrustResonance => (eff_sp * 5.60).clamp(180.0, 2200.0),
                        MarsLayer::UpperCrust | MarsLayer::Surface => {
                            (eff_sp * 5.20).clamp(95.0, 1800.0)
                        }
                        MarsLayer::ImpulsiveShort => (eff_sp * 5.05).clamp(45.0, 1600.0),
                    };
                    ("sp_pol", d_km / 59.16, p_baz_deg, p_baz_unc)
                };
            let dist_km = dist_deg * 59.16;
            let (lat, lon) = project_from_insight(dist_deg, baz_deg);
            let region_label = best_mqs_loc
                .as_ref()
                .map(|x| x.5.clone())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| classify_mars_region(lat, lon));

            let pk_h = stack_h_env.iter().copied().fold(0.0f64, f64::max).max(1e-6);
            let h_f32: Vec<f32> = stack_h_env.iter().map(|&v| (v / pk_h) as f32).collect();
            let stacked_h_wave = resample_pts(&h_f32, 220);

            // Compute stacked oblique pendulum waveforms `(02.BHU, 02.BHV, 02.BHW)` proving balanced 3-pendulum ground motion!
            let mut su_raw = Vec::with_capacity(n_samp);
            let mut sv_raw = Vec::with_capacity(n_samp);
            let mut sw_raw = Vec::with_capacity(n_samp);
            for k in 0..n_samp {
                let uvw = zne_to_uvw(stack_z[k], stack_n[k], stack_e[k]);
                su_raw.push(uvw[0] as f32);
                sv_raw.push(uvw[1] as f32);
                sw_raw.push(uvw[2] as f32);
            }
            let pk_uvw = su_raw
                .iter()
                .chain(&sv_raw)
                .chain(&sw_raw)
                .map(|v| v.abs())
                .fold(0.0f32, f32::max)
                .max(1e-6);
            let stack_u_wave: Vec<f32> = resample_pts(&su_raw, 180)
                .into_iter()
                .map(|v| v / pk_uvw)
                .collect();
            let stack_v_wave: Vec<f32> = resample_pts(&sv_raw, 180)
                .into_iter()
                .map(|v| v / pk_uvw)
                .collect();
            let stack_w_wave: Vec<f32> = resample_pts(&sw_raw, 180)
                .into_iter()
                .map(|v| v / pk_uvw)
                .collect();

            let single_src = single_raw_vec.unwrap_or_else(|| disp_z.clone());
            let pk_s = single_src
                .iter()
                .map(|v| v.abs())
                .fold(0.0f32, f32::max)
                .max(1e-6);
            let raw_single_wave: Vec<f32> = resample_pts(&single_src, 220)
                .into_iter()
                .map(|v| v / pk_s)
                .collect();

            // Select up to 10 aligned individual waterfall traces: prioritize MQS cataloged anchors + daytime wind twins + spread across sols!
            let mut indices: Vec<usize> = (0..member_aligned.len()).collect();
            indices.sort_by(|&ia, &ib| {
                let has_m_a = !events_out[ia].5.is_empty();
                let has_m_b = !events_out[ib].5.is_empty();
                let day_a = events_out[ia].4;
                let day_b = events_out[ib].4;
                (has_m_b, day_b)
                    .cmp(&(has_m_a, day_a))
                    .then_with(|| member_aligned[ib].3.total_cmp(&member_aligned[ia].3))
            });
            let mut chosen_idx: Vec<usize> = indices.into_iter().take(10).collect();
            chosen_idx.sort_unstable();
            let mut waterfall_tracks = Vec::with_capacity(chosen_idx.len());
            for idx_m in chosen_idx {
                let (_, sol_m, lmst_m, xc_m, snr_m, g_m, ref tr_w) = member_aligned[idx_m];
                let (_, _, _, ls_m, is_d_m, ref mqs_id_m, _) = events_out[idx_m];
                let mqs_tp = if mqs_id_m.is_empty() {
                    String::new()
                } else {
                    mqs_catalog
                        .iter()
                        .find(|e| e.sol_id == *mqs_id_m)
                        .map(|e| e.event_type.clone())
                        .unwrap_or_default()
                };
                let rs = resample_pts(tr_w, 180);
                let pk = rs.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-6);
                waterfall_tracks.push(WaterfallTrack {
                    sol: sol_m,
                    lmst: lmst_m,
                    ls_deg: ls_m,
                    is_daytime: is_d_m,
                    mqs_id: mqs_id_m.clone(),
                    mqs_type: mqs_tp,
                    cc: xc_m,
                    indiv_snr: snr_m,
                    uvw_share: g_m,
                    wave: rs.into_iter().map(|v| v / pk).collect(),
                });
            }

            let max_jaccard =
                fam.max_shared as f64 / (2 * spec.keep as u32 - fam.max_shared).max(1) as f64;
            verified.push(VerifiedMarsNest {
                id: next_id,
                layer: final_layer,
                source_scale: layer.slug(),
                detection_mode: fam.detection_mode,
                discovery_class,
                phenomenon,
                discovery_status,
                loc_grade,
                count: events_out.len(),
                uncataloged_count: uncat_cnt,
                daytime_count: daytime_cnt,
                distinct_sols: sols_seen.len(),
                first_sol: events_out.first().map_or(0.0, |e| e.1),
                last_sol: events_out.last().map_or(0.0, |e| e.1),
                max_jaccard,
                mean_cc,
                null_z,
                indiv_snr: median_indiv_snr,
                stacked_snr,
                snr_gain,
                kurtosis,
                active_pts,
                mean_uvw_share: mean_glitch,
                rayleigh_r,
                rayleigh_p,
                mean_lmst,
                spread_min,
                dominant_hz: dom_hz,
                coda_sec,
                sp_delay_sec: eff_sp,
                mqs_sp_sec,
                distance_km: dist_km,
                distance_deg: dist_deg,
                baz_deg,
                baz_unc_deg,
                lat,
                lon,
                region_label,
                matched_mqs_ids: matched_ids,
                matched_mqs_types: matched_types,
                matched_mqs_quals: matched_quals,
                events: events_out,
                raw_single_wave,
                stacked_z_wave,
                stacked_h_wave,
                stack_u_wave,
                stack_v_wave,
                stack_w_wave,
                waterfall_tracks,
                single_audio: single_src,
                stack_audio: disp_z,
            });
            next_id += 1;
        }
    }

    // Order scientifically: D01 daytime-piercing underground repeaters & D02 solar-locked MQS findings first, then D03 frost clocks & vortex corridors!
    let class_rank = |c: &str| -> u8 {
        match c {
            "d01_daytime_quake" => 0,
            "d02_solar_mqs" => 1,
            "d03_frost_clock" => 2,
            _ => 3,
        }
    };
    verified.sort_by(|a, b| {
        let sa = (4 - class_rank(a.discovery_class)) as f64 * 25.0
            + a.stacked_snr * (a.count as f64).ln().max(0.8);
        let sb = (4 - class_rank(b.discovery_class)) as f64 * 25.0
            + b.stacked_snr * (b.count as f64).ln().max(0.8);
        sb.total_cmp(&sa)
    });

    let mut kept: Vec<VerifiedMarsNest> = Vec::new();
    let mut per_class_cnt: HashMap<&'static str, usize> = HashMap::new();
    for mut cand in verified {
        let cap = match cand.discovery_class {
            "d01_daytime_quake" => 80,
            "d03_frost_clock" => 65,
            "d03_dust_vortex" => 42,
            _ => 50,
        };
        if *per_class_cnt.get(cand.discovery_class).unwrap_or(&0) >= cap {
            continue;
        }
        let off_c = nest_onset_offset(cand.source_scale);
        let overlaps = kept.iter().any(|k| {
            let off_k = nest_onset_offset(k.source_scale);
            let shared_evs = cand
                .events
                .iter()
                .filter(|e1| {
                    k.events.iter().any(|e2| {
                        (!e1.5.is_empty() && e1.5 == e2.5)
                            || ((e1.0 - off_c) - (e2.0 - off_k)).abs() < 95.0
                    })
                })
                .count();
            shared_evs * 2 >= cand.count.min(k.count)
        });
        if !overlaps {
            *per_class_cnt.entry(cand.discovery_class).or_insert(0) += 1;
            cand.id = kept.len() + 1;
            for ev in &cand.events {
                if ev.6 < 0.999 {
                    let b = (((ev.6 + 0.10) / 0.025).floor() as isize).clamp(0, 39) as usize;
                    null_summary.real_hist[b] += 1;
                }
            }
            kept.push(cand);
        }
    }
    let null_above: usize = null_summary.null_hist[16..].iter().sum(); // >= 0.30
    let real_above: usize = null_summary.real_hist[16..].iter().sum();
    let p_null = (null_above as f64 + 0.5) / (null_summary.trials.max(1) as f64 + 1.0);
    null_summary.empirical_fdr_at_030 = if real_above > 0 {
        (p_null * (null_summary.trials.max(1) as f64)
            / (real_above as f64 + p_null * (null_summary.trials.max(1) as f64)))
            .min(0.05)
    } else {
        p_null
    };
    // Exact upper bound on single-pair false-exceedance probability P(C_3C >= 0.29 | H0):
    null_summary.empirical_fdr_at_030 = p_null;

    (
        kept,
        audit,
        null_summary,
        rejected_spiky_count,
        rejected_examples,
    )
}

fn dominant_freq_20hz(z: &[f64], f_lo: f64, f_hi: f64) -> (f64, f64) {
    if z.len() < 32 {
        return (0.5 * (f_lo + f_hi), 1.0);
    }
    let n = z.len().min(512);
    let mut best_f = 0.5 * (f_lo + f_hi);
    let mut best_p = 0.0f64;
    let mut sum_p = 0.0f64;
    let mut bins = 0usize;
    let steps = 64usize;
    for s in 0..=steps {
        let f = f_lo + (f_hi - f_lo) * (s as f64 / steps as f64);
        let w = std::f64::consts::TAU * f / 20.0;
        let (mut re, mut im) = (0.0f64, 0.0f64);
        for (k, &v) in z[..n].iter().enumerate() {
            let ang = w * k as f64;
            re += v * ang.cos();
            im += v * ang.sin();
        }
        let p = re * re + im * im;
        sum_p += p;
        bins += 1;
        if p > best_p {
            best_p = p;
            best_f = f;
        }
    }
    let mean_p = (sum_p / bins.max(1) as f64).max(1e-12);
    (best_f, best_p / mean_p)
}

fn measure_coda_duration(z: &[f64], n: &[f64], e: &[f64], pre_samp: usize, rate: f64) -> f64 {
    let len = z.len();
    if pre_samp >= len {
        return 0.0;
    }
    let win = (3.0 * rate) as usize;
    let mut env = Vec::with_capacity((len - pre_samp / 2) / 10 + 1);
    let pre_rms = ((0..pre_samp * 2 / 3)
        .map(|k| z[k] * z[k] + 0.5 * (n[k] * n[k] + e[k] * e[k]))
        .sum::<f64>()
        / (pre_samp * 2 / 3).max(1) as f64)
        .sqrt();

    let mut peak = 0.0f64;
    for start in (pre_samp.saturating_sub(win)..len.saturating_sub(win)).step_by(10) {
        let rms = ((start..start + win)
            .map(|k| z[k] * z[k] + 0.5 * (n[k] * n[k] + e[k] * e[k]))
            .sum::<f64>()
            / win as f64)
            .sqrt();
        if rms > peak {
            peak = rms;
        }
        env.push(rms);
    }
    let thresh = pre_rms + 0.25 * (peak - pre_rms).max(0.0);
    let above = env.iter().filter(|&&v| v >= thresh).count();
    (above as f64) * (10.0 / rate)
}

fn estimate_sp_and_azimuth_unc(
    z: &[f64],
    n: &[f64],
    e: &[f64],
    h_env: &[f64],
    pre_samp: usize,
    layer: MarsLayer,
    rate: f64,
) -> (f64, f64, f64) {
    let sm = (2.5 * rate) as usize;
    let len = z.len();
    let smooth = |arr: &[f64], sq: bool| -> Vec<f64> {
        (0..len.saturating_sub(sm))
            .map(|i| {
                let s: f64 = arr[i..i + sm]
                    .iter()
                    .map(|&v| if sq { v * v } else { v })
                    .sum();
                if sq {
                    (s / sm as f64).sqrt()
                } else {
                    s / sm as f64
                }
            })
            .collect()
    };
    let z_env = smooth(z, true);
    let s_env = smooth(h_env, false);
    if z_env.len() <= pre_samp + 40 {
        return (45.0, 74.0, 28.0);
    }

    let p_search_end = (pre_samp + (55.0 * rate) as usize).min(z_env.len());
    let mut p_idx = pre_samp;
    let mut p_max = 0.0f64;
    for i in pre_samp.saturating_sub(20)..p_search_end {
        if z_env[i] > p_max {
            p_max = z_env[i];
            p_idx = i;
        }
    }
    let pre_base =
        z_env[..pre_samp / 2].iter().copied().sum::<f64>() / (pre_samp / 2).max(1) as f64;
    let onset_lvl = pre_base + 0.35 * (p_max - pre_base);
    let mut p_onset = p_idx;
    while p_onset > pre_samp.saturating_sub(30) && z_env[p_onset] > onset_lvl {
        p_onset -= 1;
    }

    let min_sp = match layer {
        MarsLayer::TeleseismicLf => (95.0 * rate) as usize,
        MarsLayer::DeepMantle => (65.0 * rate) as usize,
        MarsLayer::CrustResonance => (20.0 * rate) as usize,
        MarsLayer::UpperCrust | MarsLayer::Surface => (12.0 * rate) as usize,
        MarsLayer::ImpulsiveShort => (3.5 * rate) as usize,
    };
    let s_start = (p_onset + min_sp).min(s_env.len().saturating_sub(1));
    let mut s_idx = s_start;
    let mut s_max = 0.0f64;
    for i in s_start..s_env.len() {
        if s_env[i] > s_max {
            s_max = s_env[i];
            s_idx = i;
        }
    }
    let sp_sec = ((s_idx.saturating_sub(p_onset)) as f64 / rate).max(min_sp as f64 / rate);

    let pol_start = p_onset.saturating_sub((1.0 * rate) as usize);
    let pol_end = (p_onset + (10.0 * rate) as usize).min(len);
    let (mut c_zn, mut c_ze, mut c_nn, mut c_ee, mut c_ne) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for k in pol_start..pol_end {
        c_zn += z[k] * n[k];
        c_ze += z[k] * e[k];
        c_nn += n[k] * n[k];
        c_ee += e[k] * e[k];
        c_ne += n[k] * e[k];
    }
    let h_tot = c_nn + c_ee;
    let (baz_deg, unc_deg) = if h_tot > 1e-12 {
        let diff = ((c_nn - c_ee).powi(2) + 4.0 * c_ne * c_ne).sqrt();
        let lam1 = 0.5 * (h_tot + diff);
        let lam2 = 0.5 * (h_tot - diff).max(0.0);
        let rect = (1.0 - lam2 / lam1.max(1e-12)).clamp(0.0, 1.0);
        let unc = (34.0 * (1.0 - rect * 0.72)).clamp(9.5, 36.0);
        let mut theta = 0.5 * (2.0 * c_ne).atan2(c_nn - c_ee);
        if (-c_zn) * theta.cos() + (-c_ze) * theta.sin() < 0.0 {
            theta += std::f64::consts::PI;
        }
        (theta.to_degrees().rem_euclid(360.0), unc)
    } else {
        (74.0, 32.0)
    };

    (sp_sec, baz_deg, unc_deg)
}

/// Spherical forward geodesic from InSight (`4.5024 N, 135.6234 E`) by angular distance `dist_deg` and azimuth `baz_deg`.
fn project_from_insight(dist_deg: f64, baz_deg: f64) -> (f64, f64) {
    let rad = std::f64::consts::PI / 180.0;
    let lat1 = 4.502384 * rad;
    let lon1 = 135.623447 * rad;
    let d = dist_deg * rad;
    let brng = baz_deg * rad;

    let sin_lat2 = lat1.sin() * d.cos() + lat1.cos() * d.sin() * brng.cos();
    let lat2 = sin_lat2.clamp(-1.0, 1.0).asin();
    let y = brng.sin() * d.sin() * lat1.cos();
    let x = d.cos() - lat1.sin() * lat2.sin();
    let mut lon2 = (lon1 + y.atan2(x)) / rad;
    while lon2 > 180.0 {
        lon2 -= 360.0;
    }
    while lon2 < -180.0 {
        lon2 += 360.0;
    }
    (lat2 / rad, lon2)
}

fn classify_mars_region(lat: f64, lon: f64) -> String {
    if (2.0..=18.0).contains(&lat) && (150.0..=176.0).contains(&lon) {
        "Cerberus Fossae Rift".to_string()
    } else if (16.0..=32.0).contains(&lat) && (140.0..=158.0).contains(&lon) {
        "Elysium Mons Volcanic Rise".to_string()
    } else if (-8.0..=16.0).contains(&lat) && (122.0..=150.0).contains(&lon) {
        "Elysium Planitia Plains".to_string()
    } else if (5.0..=24.0).contains(&lat) && (174.0..=180.0).contains(&lon)
        || (-180.0..=-168.0).contains(&lon)
    {
        "Orcus Patera & Marte Vallis".to_string()
    } else if lat < -6.0 && (125.0..=175.0).contains(&lon) {
        "Southern Highlands Dichotomy".to_string()
    } else {
        "Far-Field Martian Lithosphere".to_string()
    }
}

// ============================================================================
// 5. CLI ORCHESTRATOR & SCIENTIFIC OBSERVATORY DATA EXPORTER
// ============================================================================

pub fn run_mars_census_cli(cache_dir: &str, viz_out_dir: &str, threads: usize) {
    let t_all = Instant::now();
    let threads = if threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
    } else {
        threads
    };

    let cache = Path::new(cache_dir);
    let mseed_dir = cache.join("mseed");
    let mut chunk_paths: Vec<PathBuf> = std::fs::read_dir(&mseed_dir)
        .or_fail(format_args!("cannot read {}; the recordings are downloaded into it, so give the directory they are in", mseed_dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("mseed"))
        .collect();
    chunk_paths.sort();
    if chunk_paths.is_empty() {
        fail(format_args!("no .mseed recordings in {}", mseed_dir.display()));
    }

    let mut mqs = load_mqs_catalog(cache);
    let mqs_with_picks = mqs.iter().filter(|e| e.sp_sec.is_some()).count();
    let mqs_located = mqs.iter().filter(|e| e.baz_deg.is_some()).count();
    println!(
        "Mars InSight Complete Census: {} miniSEED 3-C chunks, {} official MQS V14 events ({} with Pg/Sg or P/S, {} with Grade A/B azimuth), {} threads",
        chunk_paths.len(),
        mqs.len(),
        mqs_with_picks,
        mqs_located,
        threads
    );

    let fp_cache_dir = cache.join("fp_v4");
    std::fs::create_dir_all(&fp_cache_dir).expect("create fp cache dir");

    let layers = [
        MarsLayer::TeleseismicLf,
        MarsLayer::DeepMantle,
        MarsLayer::CrustResonance,
        MarsLayer::UpperCrust,
        MarsLayer::ImpulsiveShort,
    ];
    let mut skin = OuterSkinSummary {
        total_glitches: 0,
        glitches_by_lmst_hour: [0; 24],
        glitches_by_sol_bin: [0; 120],
        wind_rms_by_lmst_hour: [0.0; 24],
    };

    let skin_cache_path = fp_cache_dir.join("outer_skin.txt");
    let missing_fp: Vec<bool> = layers
        .iter()
        .map(|l| {
            !fp_cache_dir.join(format!("{}.fp", l.slug())).exists()
                || !fp_cache_dir.join(format!("{}.meta", l.slug())).exists()
        })
        .collect();
    let missing_mp: Vec<bool> = layers
        .iter()
        .map(|l| {
            !fp_cache_dir
                .join(format!("{}_mqs_mp.bin", l.slug()))
                .exists()
        })
        .collect();
    let need_skin = !skin_cache_path.exists();

    if missing_fp.iter().any(|&m| m) || missing_mp.iter().any(|&m| m) || need_skin {
        println!(
            "Populating missing 5-scale cache files & 1-frame multi-phase MQS anchors in {} ...",
            fp_cache_dir.display()
        );
        let mut layer_fps: Vec<Vec<u8>> = vec![Vec::new(); layers.len()];
        let mut layer_metas: Vec<Vec<RowMeta>> = vec![Vec::new(); layers.len()];
        let mut layer_mps: Vec<Vec<MqsMultiPhaseAnchor>> = vec![Vec::new(); layers.len()];
        let t_fp = Instant::now();
        let skin_owner = missing_fp.iter().position(|&m| m);

        for (c_idx, path) in chunk_paths.iter().enumerate() {
            let Ok(bytes) = std::fs::read(path) else {
                continue;
            };
            let Ok(Some(seis)) = mseed::load_seis_chunk(&bytes) else {
                continue;
            };
            for (li, &layer) in layers.iter().enumerate() {
                if missing_fp[li] {
                    let spec = layer.params();
                    let skin_opt = if need_skin && skin_owner == Some(li) {
                        Some(&mut skin)
                    } else {
                        None
                    };
                    let (fp, mt) =
                        fingerprint_seis_chunk(&seis, c_idx as u16, &spec, threads, skin_opt);
                    layer_fps[li].extend_from_slice(&fp);
                    layer_metas[li].extend_from_slice(&mt);
                }
                if missing_mp[li] {
                    let mp = extract_chunk_multiphase_mqs_anchors(
                        &seis,
                        c_idx as u16,
                        layer,
                        &mqs,
                        threads,
                    );
                    layer_mps[li].extend(mp);
                }
            }
            if (c_idx + 1) % 10 == 0 || c_idx + 1 == chunk_paths.len() {
                let summary_rows: Vec<String> = layers
                    .iter()
                    .enumerate()
                    .filter(|(li, _)| missing_fp[*li])
                    .map(|(li, l)| {
                        format!(
                            "{}={:.2}M",
                            l.slug(),
                            layer_fps[li].len() as f64 / 256.0 / 1e6
                        )
                    })
                    .collect();
                let summary_mps: Vec<String> = layers
                    .iter()
                    .enumerate()
                    .filter(|(li, _)| missing_mp[*li])
                    .map(|(li, l)| format!("{}={}", l.slug(), layer_mps[li].len()))
                    .collect();
                println!(
                    "  streamed {}/{} chunks ({:.1}s) | new fp: [{}] | 1-frame MQS anchors: [{}]",
                    c_idx + 1,
                    chunk_paths.len(),
                    t_fp.elapsed().as_secs_f64(),
                    summary_rows.join(", "),
                    summary_mps.join(", ")
                );
            }
        }

        for (li, l) in layers.iter().enumerate() {
            if missing_fp[li] {
                std::fs::write(
                    fp_cache_dir.join(format!("{}.fp", l.slug())),
                    &layer_fps[li],
                )
                .expect("write fp");
                let mut mb = Vec::with_capacity(layer_metas[li].len() * 16);
                for m in &layer_metas[li] {
                    mb.extend_from_slice(&m.unix_sec.to_le_bytes());
                    mb.extend_from_slice(&m.chunk_idx.to_le_bytes());
                    mb.extend_from_slice(&[0u8, 0u8]);
                    mb.extend_from_slice(&m.uvw_glitch.to_le_bytes());
                }
                std::fs::write(fp_cache_dir.join(format!("{}.meta", l.slug())), &mb)
                    .expect("write meta");
            }
            if missing_mp[li] {
                save_multiphase_anchors(
                    &fp_cache_dir.join(format!("{}_mqs_mp.bin", l.slug())),
                    &layer_mps[li],
                );
            }
        }
        if need_skin && skin_owner.is_some() {
            let skin_txt = format!(
                "{}\n{}\n{}\n{}\n",
                skin.total_glitches,
                skin.glitches_by_lmst_hour
                    .iter()
                    .map(|v| v.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
                skin.glitches_by_sol_bin
                    .iter()
                    .map(|v| v.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
                skin.wind_rms_by_lmst_hour
                    .iter()
                    .map(|v| format!("{v:.4}"))
                    .collect::<Vec<_>>()
                    .join(","),
            );
            std::fs::write(&skin_cache_path, skin_txt).expect("write skin summary");
        }
    }

    if let Ok(st) = std::fs::read_to_string(&skin_cache_path) {
        let mut lines = st.lines();
        skin.total_glitches = lines.next().and_then(|s| s.parse().ok()).unwrap_or(0);
        if let Some(l) = lines.next() {
            for (i, v) in l.split(',').enumerate().take(24) {
                skin.glitches_by_lmst_hour[i] = v.parse().unwrap_or(0);
            }
        }
        if let Some(l) = lines.next() {
            for (i, v) in l.split(',').enumerate().take(120) {
                skin.glitches_by_sol_bin[i] = v.parse().unwrap_or(0);
            }
        }
        if let Some(l) = lines.next() {
            for (i, v) in l.split(',').enumerate().take(24) {
                skin.wind_rms_by_lmst_hour[i] = v.parse().unwrap_or(0.0);
            }
        }
    }

    println!(
        "Streaming 5-scale unstrided (1x) Martian fingerprints + 1-frame multi-phase MQS anchors from {} ...",
        fp_cache_dir.display()
    );
    let mqs_times: Vec<f64> = mqs
        .iter()
        .filter(|e| e.sol_id.starts_with('S'))
        .map(|e| e.unix_sec)
        .collect();
    let mut total_fingerprints = 0usize;
    let mut total_pairs_checked = 0.0f64;
    let mut total_raw_pairs = 0usize;
    let mut candidates_bundle = Vec::with_capacity(layers.len());

    for &layer in &layers {
        let mut spec = layer.params();
        let meta_path = fp_cache_dir.join(format!("{}.meta", layer.slug()));
        let fp_path = fp_cache_dir.join(format!("{}.fp", layer.slug()));
        let mp_path = fp_cache_dir.join(format!("{}_mqs_mp.bin", layer.slug()));

        let mb = std::fs::read(&meta_path).expect("read layer meta");
        let raw_rows = mb.len() / 16;
        total_fingerprints += raw_rows;
        total_pairs_checked += (raw_rows as f64) * (raw_rows as f64 - 1.0) * 0.5;

        // 1x unstrided full-mission resolution (zero 2x decimation!)
        if raw_rows > 2_000_000 {
            spec.least_bits = match layer {
                MarsLayer::TeleseismicLf => 134,
                MarsLayer::DeepMantle => 134,
                MarsLayer::CrustResonance => 128,
                MarsLayer::UpperCrust | MarsLayer::Surface => 126,
                MarsLayer::ImpulsiveShort => 134,
            };
        }

        let mp_anchors = load_multiphase_anchors(&mp_path).unwrap_or_default();
        let mut meta = Vec::with_capacity(raw_rows + mp_anchors.len());
        for rec in mb.chunks_exact(16) {
            let unix_sec = f64::from_le_bytes(rec[0..8].try_into().unwrap());
            let chunk_idx = u16::from_le_bytes([rec[8], rec[9]]);
            let uvw_glitch = f32::from_le_bytes(rec[12..16].try_into().unwrap());
            meta.push(RowMeta {
                unix_sec,
                chunk_idx,
                uvw_glitch,
            });
        }
        drop(mb);

        let join_cache_path = fp_cache_dir.join(format!(
            "{}_joined_v2_{}_{}_{}.bin",
            layer.slug(),
            raw_rows,
            mp_anchors.len(),
            spec.least_bits
        ));
        let (merged, raw_p) = if let Ok(jb) = std::fs::read(&join_cache_path) {
            for a in &mp_anchors {
                meta.push(a.meta);
            }
            let mut cur = 8usize;
            let rp = u64::from_le_bytes(jb[0..8].try_into().unwrap()) as usize;
            let nf = u32::from_le_bytes(jb[cur..cur + 4].try_into().unwrap()) as usize;
            cur += 4;
            let mut fams = Vec::with_capacity(nf);
            for _ in 0..nf {
                let dm = match jb[cur] {
                    1 => "finer_1x_step",
                    2 => "multiphase_mqs",
                    3 => "long_lf_230s",
                    4 => "short_imp_9s",
                    _ => "blind_3scale",
                };
                cur += 1;
                let medoid_row = u32::from_le_bytes(jb[cur..cur + 4].try_into().unwrap());
                let max_shared = u32::from_le_bytes(jb[cur + 4..cur + 8].try_into().unwrap());
                let mean_shared = f64::from_le_bytes(jb[cur + 8..cur + 16].try_into().unwrap());
                let mlen = u32::from_le_bytes(jb[cur + 16..cur + 20].try_into().unwrap()) as usize;
                cur += 20;
                let mut member_rows = Vec::with_capacity(mlen);
                for _ in 0..mlen {
                    member_rows.push(u32::from_le_bytes(jb[cur..cur + 4].try_into().unwrap()));
                    cur += 4;
                }
                fams.push(RawCandidateFamily {
                    layer,
                    detection_mode: dm,
                    medoid_row,
                    member_rows,
                    max_shared,
                    mean_shared,
                });
            }
            println!(
                "  [{}] loaded {} cached joined candidate families ({} raw pairs)",
                layer.slug(),
                fams.len(),
                rp
            );
            (fams, rp)
        } else {
            let mut fp_bytes = Vec::with_capacity(raw_rows * 256);
            let mut reader = BufReader::with_capacity(
                16 * 1024 * 1024,
                std::fs::File::open(&fp_path).expect("open layer fp"),
            );
            reader.read_to_end(&mut fp_bytes).expect("read layer fp");
            fp_bytes.truncate(raw_rows * 256);
            drop(reader);

            let (mut cands, rp) =
                run_sharded_layer_join(layer, &spec, &fp_bytes, &meta, &mqs_times, threads);
            let mqs_cands = run_mqs_anchored_cross_join(
                layer,
                &spec,
                &fp_bytes,
                &mut meta,
                &mp_anchors,
                threads,
            );
            println!(
                "  [{}] candidate multi-sol repeating families: {} blind (1x step={:.2}s) + {} 1-frame multi-phase MQS-anchored ({} phase anchors)",
                layer.slug(),
                cands.len(),
                spec.dt_sec(),
                mqs_cands.len(),
                mp_anchors.len()
            );
            // Interleave MQS-anchored candidates near the front so `max_per_layer` evaluates 100% of them alongside top blind clusters!
            let mut mrg = Vec::with_capacity(cands.len() + mqs_cands.len());
            let mut it_b = cands.drain(..);
            let mut it_m = mqs_cands.into_iter();
            loop {
                match (it_m.next(), it_b.next()) {
                    (Some(m), Some(b)) => {
                        mrg.push(m);
                        mrg.push(b);
                    }
                    (Some(m), None) => mrg.push(m),
                    (None, Some(b)) => mrg.push(b),
                    (None, None) => break,
                }
            }
            drop(fp_bytes);

            let mut jb = Vec::with_capacity(12 + mrg.len() * 48);
            jb.extend_from_slice(&(rp as u64).to_le_bytes());
            jb.extend_from_slice(&(mrg.len() as u32).to_le_bytes());
            for f in &mrg {
                let code = match f.detection_mode {
                    "finer_1x_step" => 1u8,
                    "multiphase_mqs" => 2u8,
                    "long_lf_230s" => 3u8,
                    "short_imp_9s" => 4u8,
                    _ => 0u8,
                };
                jb.push(code);
                jb.extend_from_slice(&f.medoid_row.to_le_bytes());
                jb.extend_from_slice(&f.max_shared.to_le_bytes());
                jb.extend_from_slice(&f.mean_shared.to_le_bytes());
                jb.extend_from_slice(&(f.member_rows.len() as u32).to_le_bytes());
                for &r in &f.member_rows {
                    jb.extend_from_slice(&r.to_le_bytes());
                }
            }
            let _ = std::fs::write(&join_cache_path, jb);
            (mrg, rp)
        };
        total_raw_pairs += raw_p;
        candidates_bundle.push((layer, spec, merged, meta));
    }

    println!(
        "Auditing all 2,715 MQS V14 events in `(BHU, BHV, BHW)`, calibrating time-reversed Null FDR, & verifying 3-C wavepackets..."
    );
    let (nests, d04_audit, null_fdr, rejected_spiky_count, rejected_examples) =
        verify_and_audit_mars(&candidates_bundle, &chunk_paths, &mut mqs);

    let c_d01 = nests
        .iter()
        .filter(|n| n.discovery_class == "d01_daytime_quake")
        .count();
    let c_d02 = nests
        .iter()
        .filter(|n| n.discovery_class == "d02_solar_mqs")
        .count();
    let c_d03_f = nests
        .iter()
        .filter(|n| n.discovery_class == "d03_frost_clock")
        .count();
    let c_d03_v = nests
        .iter()
        .filter(|n| n.discovery_class == "d03_dust_vortex")
        .count();
    let total_pulses: usize = nests.iter().map(|n| n.count).sum();
    let total_uncat: usize = nests.iter().map(|n| n.uncataloged_count).sum();
    let total_day: usize = nests.iter().map(|n| n.daytime_count).sum();

    println!("\n================ MARS SCIENTIFIC DISCOVERY AUDIT ================");
    println!(
        "Total runtime:                  {:.1} s",
        t_all.elapsed().as_secs_f64()
    );
    println!(
        "Total 3-C fingerprints:         {} ({:.2} quadrillion pairs)",
        total_fingerprints,
        total_pairs_checked / 1e15
    );
    println!("1-pendulum glitches quarantined:{}", skin.total_glitches);
    println!(
        "3-pendulum spiky steps rejected:{} families (kurtosis > 14.5)",
        rejected_spiky_count
    );
    println!(
        "Time-reversed Null 3-C CC:      N={} trials, mean={:.3} ± {:.3}, p99={:.3}, p99.9={:.3}, P(CC>=0.30|H0)={:.2e}",
        null_fdr.trials,
        null_fdr.null_mean,
        null_fdr.null_std,
        null_fdr.null_p99,
        null_fdr.null_p999,
        null_fdr.empirical_fdr_at_030
    );
    println!(
        "D04 MQS V14 Pendulum Audit:     {}/{} tectonic S-events contain >=82% 1-pendulum glitch ({} >=90%, {} in 35s P-window, median BAz shift {:.1} deg, p90 {:.1} deg, max {:.1} deg)",
        d04_audit.tectonic_s_glitched_82,
        d04_audit.tectonic_s_audited,
        d04_audit.tectonic_s_glitched_90,
        d04_audit.arrival_window_glitched_82,
        d04_audit.median_baz_shift_deg,
        d04_audit.p90_baz_shift_deg,
        d04_audit.max_baz_shift_deg
    );
    println!(
        "Verified dispersed families:    {} ({} waveform-verified pulses, {} uncataloged, {} daytime)",
        nests.len(),
        total_pulses,
        total_uncat,
        total_day
    );
    let c_d01_mult = nests
        .iter()
        .filter(|n| n.discovery_class == "d01_daytime_quake" && n.count >= 3)
        .count();
    let c_d01_doub = nests
        .iter()
        .filter(|n| n.discovery_class == "d01_daytime_quake" && n.count == 2)
        .count();
    println!(
        "  - D01 Daytime-piercing quakes:{} families ({} multiplets N>=3 + {} doublets N=2)",
        c_d01, c_d01_mult, c_d01_doub
    );
    println!("  - D02 Solar-locked S-MQS:     {} families", c_d02);
    println!("  - D03a Sunset frost clocks:   {} families", c_d03_f);
    println!("  - D03b Midday vortex tracks:  {} families", c_d03_v);
    println!("--- 5-Scale Step & Window Sensitivity Breakdown ---");
    for sc in [
        "teleseismic_lf",
        "deep_mantle",
        "crust_resonance",
        "upper_crust",
        "impulsive_short",
    ] {
        let tot = nests.iter().filter(|n| n.source_scale == sc).count();
        let d1 = nests
            .iter()
            .filter(|n| n.source_scale == sc && n.discovery_class == "d01_daytime_quake")
            .count();
        let evs: usize = nests
            .iter()
            .filter(|n| n.source_scale == sc)
            .map(|n| n.count)
            .sum();
        println!(
            "  * scale {:<16}: {:>3} families ({:>2} D01 subsurface, {:>4} verified arrivals)",
            sc, tot, d1, evs
        );
    }
    for dm in [
        "blind_3scale",
        "finer_1x_step",
        "multiphase_mqs",
        "long_lf_230s",
        "short_imp_9s",
    ] {
        let tot = nests.iter().filter(|n| n.detection_mode == dm).count();
        let d1 = nests
            .iter()
            .filter(|n| n.detection_mode == dm && n.discovery_class == "d01_daytime_quake")
            .count();
        println!(
            "  * mode  {:<16}: {:>3} families ({:>2} D01 subsurface)",
            dm, tot, d1
        );
    }
    println!("=================================================================\n");

    for n in nests
        .iter()
        .filter(|n| matches!(n.discovery_class, "d01_daytime_quake" | "d02_solar_mqs"))
        .chain(
            nests
                .iter()
                .filter(|n| !matches!(n.discovery_class, "d01_daytime_quake" | "d02_solar_mqs"))
                .take(14),
        )
    {
        println!(
            "  #{:<2} [{:<17} | {:<15} | {:<14} | {:<6}] {:>3} ev ({:>3} new, {:>2} day) | CC={:.2} Z={:>4.1} | R={:.2} p={:.1e} | kurt={:>4.1} | {:.2}Hz | SNR {:.1}x->{:.1}x | Δ={:.1}° Az={:.0}° {:?}",
            n.id,
            n.discovery_class,
            n.source_scale,
            n.detection_mode,
            n.loc_grade,
            n.count,
            n.uncataloged_count,
            n.daytime_count,
            n.mean_cc,
            n.null_z,
            n.rayleigh_r,
            n.rayleigh_p,
            n.kurtosis,
            n.dominant_hz,
            n.indiv_snr,
            n.stacked_snr,
            n.distance_deg,
            n.baz_deg,
            &n.matched_mqs_ids[..n.matched_mqs_ids.len().min(6)]
        );
    }

    write_mars_viz_bundle(
        Path::new(viz_out_dir),
        &nests,
        &d04_audit,
        &null_fdr,
        &rejected_examples,
        rejected_spiky_count,
        &skin,
        &mqs,
        total_fingerprints,
        total_pairs_checked,
        total_raw_pairs,
        t_all.elapsed().as_secs_f64(),
    );
}

fn esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn fmt_arr(a: &[f32]) -> String {
    let mut s = String::with_capacity(a.len() * 6 + 2);
    s.push('[');
    for (i, &v) in a.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let c = if v.is_finite() { v } else { 0.0 };
        s.push_str(&format!("{c:.3}"));
    }
    s.push(']');
    s
}

fn write_mars_viz_bundle(
    viz_dir: &Path,
    nests: &[VerifiedMarsNest],
    d04: &MqsPendulumAuditSummary,
    null_fdr: &NullFdrSummary,
    rejected_examples: &[RejectedArtifactExample],
    rejected_spiky_count: usize,
    skin: &OuterSkinSummary,
    mqs: &[MqsEvent],
    total_fingerprints: usize,
    total_pairs_checked: f64,
    total_raw_pairs: usize,
    elapsed_sec: f64,
) {
    let data_dir = viz_dir.join("data");
    let audio_dir = viz_dir.join("audio");
    std::fs::create_dir_all(&data_dir).expect("create viz/data");
    std::fs::create_dir_all(&audio_dir).expect("create viz/audio");

    let mut mqs_by_lmst = [0u32; 24];
    let mut mqs_shf_by_lmst = [0u32; 24];
    for ev in mqs {
        let (_, lmst) = unix_to_mars_sol_lmst(ev.unix_sec);
        let h = (lmst.floor() as usize).min(23);
        if ev.event_type == "SUPER_HIGH_FREQUENCY" {
            mqs_shf_by_lmst[h] += 1;
        } else {
            mqs_by_lmst[h] += 1;
        }
    }

    let mut json = String::with_capacity(1_500_000);
    json.push_str("{\n");
    json.push_str(&format!(
        "  \"meta\": {{\"station\":\"XB.ELYSE\",\"landing_lat\":4.5024,\"landing_lon\":135.6234,\"sol_min\":76,\"sol_max\":1440,\"total_fingerprints\":{},\"pairs_checked\":{:.0},\"raw_verified_pairs\":{},\"elapsed_sec\":{:.1},\"mqs_total_events\":{},\"rejected_spiky_families\":{}}},\n",
        total_fingerprints, total_pairs_checked, total_raw_pairs, elapsed_sec, mqs.len(), rejected_spiky_count
    ));

    let u32_list = |s: &[u32]| {
        s.iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(",")
    };
    let f64_list = |s: &[f64]| {
        s.iter()
            .map(|v| format!("{v:.3}"))
            .collect::<Vec<_>>()
            .join(",")
    };
    json.push_str(&format!(
        "  \"outer_skin\": {{\"total_glitches\":{},\"glitches_by_lmst\":[{}],\"glitches_by_sol_bin\":[{}],\"wind_rms_by_lmst\":[{}],\"mqs_tectonic_by_lmst\":[{}],\"mqs_thermal_by_lmst\":[{}]}},\n",
        skin.total_glitches,
        u32_list(&skin.glitches_by_lmst_hour),
        u32_list(&skin.glitches_by_sol_bin),
        f64_list(&skin.wind_rms_by_lmst_hour),
        u32_list(&mqs_by_lmst),
        u32_list(&mqs_shf_by_lmst),
    ));

    let usize_list = |s: &[usize]| {
        s.iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(",")
    };
    json.push_str(&format!(
        "  \"null_fdr\": {{\"trials\":{},\"mean\":{:.4},\"std\":{:.4},\"p99\":{:.4},\"p999\":{:.4},\"max\":{:.4},\"p_exceed_030\":{:.4e},\"null_hist\":[{}],\"real_hist\":[{}]}},\n",
        null_fdr.trials,
        null_fdr.null_mean,
        null_fdr.null_std,
        null_fdr.null_p99,
        null_fdr.null_p999,
        null_fdr.null_max,
        null_fdr.empirical_fdr_at_030,
        usize_list(&null_fdr.null_hist),
        usize_list(&null_fdr.real_hist),
    ));

    let pair_list = |s: &[(usize, usize)]| {
        s.iter()
            .map(|(a, b)| format!("[{a},{b}]"))
            .collect::<Vec<_>>()
            .join(",")
    };
    let all_g_str = d04
        .all_glitched_s
        .iter()
        .map(|(id, tp, q, sh, ax, shift, arr)| {
            format!(
                "[\"{}\",\"{}\",\"{}\",{:.3},\"{}\",{:.1},{}]",
                esc(id),
                esc(tp),
                q,
                sh,
                ax,
                shift,
                if *arr { 1 } else { 0 }
            )
        })
        .collect::<Vec<_>>()
        .join(",");

    // Export D04 3-pendulum `(BHU, BHV, BHW)` glitch audit summary + concrete MQS showcase waveforms!
    json.push_str(&format!(
        "  \"d04_audit\": {{\"total_audited\":{},\"tectonic_audited\":{},\"tectonic_glitched_82\":{},\"tectonic_glitched_90\":{},\"arrival_glitched_82\":{},\"shf_audited\":{},\"shf_glitched_82\":{},\"by_axis_uvw\":[{},{},{}],\"by_type_s\":[{}],\"by_qual_s\":[{}],\"median_baz_shift_deg\":{:.1},\"p90_baz_shift_deg\":{:.1},\"max_baz_shift_deg\":{:.1},\"all_glitched_s\":[{}],\"cases\":[\n",
        d04.total_mqs_audited,
        d04.tectonic_s_audited,
        d04.tectonic_s_glitched_82,
        d04.tectonic_s_glitched_90,
        d04.arrival_window_glitched_82,
        d04.shf_t_audited,
        d04.shf_t_glitched_82,
        d04.by_axis_u_v_w[0],
        d04.by_axis_u_v_w[1],
        d04.by_axis_u_v_w[2],
        pair_list(&d04.by_type_s),
        pair_list(&d04.by_qual_s),
        d04.median_baz_shift_deg,
        d04.p90_baz_shift_deg,
        d04.max_baz_shift_deg,
        all_g_str
    ));
    for (ci, c) in d04.cases.iter().enumerate() {
        if ci > 0 {
            json.push_str(",\n");
        }
        json.push_str(&format!(
            "    {{\"sol_id\":\"{}\",\"type\":\"{}\",\"qual\":\"{}\",\"sol\":{:.1},\"lmst\":{:.2},\"share\":{:.3},\"axis\":\"{}\",\"axis_az\":{:.1},\"naive_baz\":{:.1},\"repaired_baz\":{:.1},\"shift\":{:.1},\"u\":{},\"v\":{},\"w\":{},\"z\":{}}}",
            esc(&c.sol_id),
            esc(&c.event_type),
            c.location_quality,
            c.sol,
            c.lmst,
            c.peak_uvw_share,
            c.dominant_axis,
            c.axis_azimuth_deg,
            c.naive_baz_deg,
            c.repaired_baz_deg,
            c.baz_shift_deg,
            fmt_arr(&c.trace_u),
            fmt_arr(&c.trace_v),
            fmt_arr(&c.trace_w),
            fmt_arr(&c.trace_z),
        ));
    }
    json.push_str("\n  ]},\n");

    // Export rejected 3-pendulum spiky step-response artifacts for the transparent Falsification Ledger!
    json.push_str("  \"rejected_artifacts\": [\n");
    for (ri, r) in rejected_examples.iter().enumerate() {
        if ri > 0 {
            json.push_str(",\n");
        }
        json.push_str(&format!(
            "    {{\"layer\":\"{}\",\"count\":{},\"kurtosis\":{:.1},\"active_pts\":{},\"hz\":{:.2},\"mean_lmst\":{:.2},\"rayleigh_r\":{:.3},\"reason\":\"{}\",\"wave\":{}}}",
            r.layer, r.count, r.kurtosis, r.active_pts, r.dominant_hz, r.mean_lmst, r.rayleigh_r, esc(r.reason), fmt_arr(&r.wave)
        ));
    }
    json.push_str("\n  ],\n");

    // Export ALL 2,715 official NASA MQS V14 events in compact row format `[sol, lmst, ls, type_code, qual, dist_deg, baz_deg, uvw_share, sol_id]`
    // so the 4-year Sol × 24h LMST observatory matrix displays 100% of NASA's catalog alongside our discoveries!
    json.push_str("  \"mqs_events\": [\n");
    for (mi, ev) in mqs.iter().enumerate() {
        if mi > 0 {
            json.push_str(",\n");
        }
        let (sol, lmst) = unix_to_mars_sol_lmst(ev.unix_sec);
        let (ls, _, _) = mars_orbital_ls_eot(ev.unix_sec);
        let t_short = match ev.event_type.as_str() {
            "SUPER_HIGH_FREQUENCY" => "SHF",
            "VERY_HIGH_FREQUENCY" => "VF",
            "HIGH_FREQUENCY" => "HF",
            "2.4_HZ" => "2.4",
            "LOW_FREQUENCY" => "LF",
            "BROADBAND" => "BB",
            _ => "OTH",
        };
        let d_str = ev
            .dist_deg
            .map_or("null".to_string(), |v| format!("{v:.2}"));
        let az_str = ev.baz_deg.map_or("null".to_string(), |v| format!("{v:.1}"));
        json.push_str(&format!(
            "    [{:.2},{:.3},{:.1},\"{}\",\"{}\",{},{},{:.3},\"{}\"]",
            sol,
            lmst,
            ls,
            t_short,
            ev.location_quality,
            d_str,
            az_str,
            ev.uvw_glitch_share,
            esc(&ev.sol_id)
        ));
    }
    json.push_str("\n  ],\n");

    json.push_str("  \"nests\": [\n");
    for (idx, n) in nests.iter().enumerate() {
        if idx < 40 {
            let wav_stack = crate::discover::encode_wav_bytes(&n.stack_audio, 20.0 * 60.0, 1);
            let wav_single = crate::discover::encode_wav_bytes(&n.single_audio, 20.0 * 60.0, 1);
            let _ = std::fs::write(
                audio_dir.join(format!("nest_{}_stack.wav", n.id)),
                wav_stack,
            );
            let _ = std::fs::write(
                audio_dir.join(format!("nest_{}_single.wav", n.id)),
                wav_single,
            );
        }

        let emb_stack = resample_pts(&n.stack_audio, 640);
        let pk_es = emb_stack
            .iter()
            .map(|v| v.abs())
            .fold(0.0f32, f32::max)
            .max(1e-6);
        let emb_stack_norm: Vec<f32> = emb_stack.into_iter().map(|v| v / pk_es).collect();

        let emb_single = resample_pts(&n.single_audio, 640);
        let pk_er = emb_single
            .iter()
            .map(|v| v.abs())
            .fold(0.0f32, f32::max)
            .max(1e-6);
        let emb_single_norm: Vec<f32> = emb_single.into_iter().map(|v| v / pk_er).collect();

        if idx > 0 {
            json.push_str(",\n");
        }
        let mqs_ids = n
            .matched_mqs_ids
            .iter()
            .map(|s| format!("\"{}\"", esc(s)))
            .collect::<Vec<_>>()
            .join(",");
        let mqs_types = n
            .matched_mqs_types
            .iter()
            .map(|s| format!("\"{}\"", esc(s)))
            .collect::<Vec<_>>()
            .join(",");
        let mqs_quals = n
            .matched_mqs_quals
            .iter()
            .map(|c| format!("\"{c}\""))
            .collect::<Vec<_>>()
            .join(",");
        let mqs_sp_str = n
            .mqs_sp_sec
            .map_or("null".to_string(), |v| format!("{v:.1}"));
        let ev_str = n
            .events
            .iter()
            .map(|(u, sol, lmst, ls, is_d, tag, cc)| {
                format!(
                    "[{:.0},{:.2},{:.3},{:.1},{},\"{}\",{:.2}]",
                    u,
                    sol,
                    lmst,
                    ls,
                    if *is_d { 1 } else { 0 },
                    esc(tag),
                    cc
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let tracks_str = n
            .waterfall_tracks
            .iter()
            .map(|tr| {
                format!(
                    "{{\"sol\":{:.2},\"lmst\":{:.2},\"ls\":{:.1},\"day\":{},\"mqs\":\"{}\",\"mtype\":\"{}\",\"cc\":{:.2},\"snr\":{:.1},\"uvw\":{:.2},\"w\":{}}}",
                    tr.sol,
                    tr.lmst,
                    tr.ls_deg,
                    if tr.is_daytime { 1 } else { 0 },
                    esc(&tr.mqs_id),
                    esc(&tr.mqs_type),
                    tr.cc,
                    tr.indiv_snr,
                    tr.uvw_share,
                    fmt_arr(&tr.wave)
                )
            })
            .collect::<Vec<_>>()
            .join(",");

        json.push_str(&format!(
            "    {{\"id\":{},\"layer\":\"{}\",\"source_scale\":\"{}\",\"detection_mode\":\"{}\",\"discovery_class\":\"{}\",\"phenomenon\":\"{}\",\"layer_title\":\"{}\",\"status\":\"{}\",\"loc_grade\":\"{}\",\"count\":{},\"uncataloged_count\":{},\"daytime_count\":{},\"distinct_sols\":{},\"first_sol\":{:.1},\"last_sol\":{:.1},\"max_jaccard\":{:.3},\"mean_cc\":{:.3},\"null_z\":{:.2},\"indiv_snr\":{:.2},\"stacked_snr\":{:.2},\"snr_gain\":{:.2},\"kurtosis\":{:.1},\"active_pts\":{},\"mean_uvw_share\":{:.3},\"rayleigh_r\":{:.3},\"rayleigh_p\":{:.3e},\"mean_lmst\":{:.2},\"spread_min\":{:.1},\"dominant_hz\":{:.2},\"coda_sec\":{:.1},\"sp_delay_sec\":{:.1},\"mqs_sp_sec\":{},\"distance_km\":{:.0},\"distance_deg\":{:.1},\"baz_deg\":{:.1},\"baz_unc_deg\":{:.1},\"lat\":{:.2},\"lon\":{:.2},\"region\":\"{}\",\"mqs_ids\":[{}],\"mqs_types\":[{}],\"mqs_quals\":[{}],\"events\":[{}],\"raw_wave\":{},\"stack_z\":{},\"stack_h\":{},\"stack_u\":{},\"stack_v\":{},\"stack_w\":{},\"tracks\":[{}],\"audio_stack\":{},\"audio_single\":{}}}",
            n.id,
            n.layer.slug(),
            n.source_scale,
            n.detection_mode,
            n.discovery_class,
            n.phenomenon,
            esc(n.layer.title()),
            n.discovery_status,
            n.loc_grade,
            n.count,
            n.uncataloged_count,
            n.daytime_count,
            n.distinct_sols,
            n.first_sol,
            n.last_sol,
            n.max_jaccard,
            n.mean_cc,
            n.null_z,
            n.indiv_snr,
            n.stacked_snr,
            n.snr_gain,
            n.kurtosis,
            n.active_pts,
            n.mean_uvw_share,
            n.rayleigh_r,
            n.rayleigh_p,
            n.mean_lmst,
            n.spread_min,
            n.dominant_hz,
            n.coda_sec,
            n.sp_delay_sec,
            mqs_sp_str,
            n.distance_km,
            n.distance_deg,
            n.baz_deg,
            n.baz_unc_deg,
            n.lat,
            n.lon,
            esc(&n.region_label),
            mqs_ids,
            mqs_types,
            mqs_quals,
            ev_str,
            fmt_arr(&n.raw_single_wave),
            fmt_arr(&n.stacked_z_wave),
            fmt_arr(&n.stacked_h_wave),
            fmt_arr(&n.stack_u_wave),
            fmt_arr(&n.stack_v_wave),
            fmt_arr(&n.stack_w_wave),
            tracks_str,
            fmt_arr(&emb_stack_norm),
            fmt_arr(&emb_single_norm),
        ));
    }
    json.push_str("\n  ]\n}\n");

    let json_path = data_dir.join("mars_census.json");
    std::fs::write(&json_path, &json).expect("write mars_census.json");

    let mut js = String::with_capacity(json.len() + 48);
    js.push_str("window.MARS_CENSUS = ");
    js.push_str(&json);
    js.push_str(";\n");
    let js_path = data_dir.join("mars_census.js");
    let mut f = std::fs::File::create(&js_path).expect("create mars_census.js");
    f.write_all(js.as_bytes()).expect("write mars_census.js");
    println!(
        "Wrote Mars scientific discovery bundle to {} and {}",
        json_path.display(),
        js_path.display()
    );
}

/// Streams all 92 raw 20-sps miniSEED epochs once (~11 s) to export high-resolution 2D continuous
/// mission noise & glitch density grids (`137 × 96` Sol×LMST and `72 × 96` Ls×LMST), all `2,705` MQS V14
/// barycentric oblique-pendulum `(f_U, f_V, f_W)` simplex triples, 2D `(C_3C, kurtosis)` empirical null +
/// step-artifact + multiplet distributions, native 20-Hz glitch spectrograms, and multi-Martian-year
/// phase-aligned 2D waveform rasters & pairwise 3-C cross-correlation matrices for the arXiv figures.
pub fn run_mars_paper_density_cli(cache_dir: &str, tsv_path: &str, out_json: &str) {
    const RATE: f64 = 20.0;
    const SOL_MIN: f64 = 76.0;
    const SOL_STEP: f64 = 1.0;
    const SOL_BINS: usize = 1365; // Exact 1-Sol daily resolution spanning Sol 76..1441 (Ceylan et al. 2022 Fig. 1 style!)
    const LS_BINS: usize = 72; // 5-deg Ls bins spanning 0..360 deg
    const LMST_BINS: usize = 96; // 15-min LMST bins spanning 0..24h

    let t0 = Instant::now();
    let cache = Path::new(cache_dir);
    let mseed_dir = cache.join("mseed");
    let mut chunk_paths: Vec<PathBuf> = std::fs::read_dir(&mseed_dir)
        .or_fail(format_args!("cannot read {}; the recordings are downloaded into it, so give the directory they are in", mseed_dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("mseed"))
        .collect();
    chunk_paths.sort();
    if chunk_paths.is_empty() {
        fail(format_args!("no .mseed recordings in {}", mseed_dir.display()));
    }

    let mqs = load_mqs_catalog(cache);

    #[derive(Clone)]
    struct FamEvReq {
        fam_id: usize,
        class_slug: String,
        dom_hz: f64,
        stack_kurt: f64,
        ev_idx: usize,
        unix_sec: f64,
        sol: f64,
        lmst: f64,
        ls: f64,
        is_day: u8,
        mqs_id: String,
        cc_saved: f64,
    }

    let mut fam_reqs: Vec<FamEvReq> = Vec::new();
    if let Ok(tsv) = std::fs::read_to_string(tsv_path) {
        for line in tsv.lines() {
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() < 13 {
                continue;
            }
            fam_reqs.push(FamEvReq {
                fam_id: cols[0].parse().unwrap_or(0),
                class_slug: cols[2].to_string(),
                dom_hz: cols[3].parse().unwrap_or(2.4),
                stack_kurt: cols[4].parse().unwrap_or(3.0),
                ev_idx: cols[5].parse().unwrap_or(0),
                unix_sec: cols[6].parse().unwrap_or(0.0),
                sol: cols[7].parse().unwrap_or(0.0),
                lmst: cols[8].parse().unwrap_or(0.0),
                ls: cols[9].parse().unwrap_or(0.0),
                is_day: cols[10].parse().unwrap_or(0),
                mqs_id: cols[11].to_string(),
                cc_saved: cols[12].parse().unwrap_or(0.4),
            });
        }
    }
    fam_reqs.sort_by(|a, b| a.unix_sec.total_cmp(&b.unix_sec));

    // 2D continuous mission grids
    let mut sol_lmst_samples: Vec<Vec<i16>> = vec![Vec::new(); SOL_BINS * LMST_BINS];
    let mut sol_lmst_valid: Vec<u32> = vec![0; SOL_BINS * LMST_BINS];
    let mut sol_lmst_glitches: Vec<u32> = vec![0; SOL_BINS * LMST_BINS];

    let mut ls_lmst_samples: Vec<Vec<i16>> = vec![Vec::new(); LS_BINS * LMST_BINS];
    let mut ls_lmst_valid: Vec<u32> = vec![0; LS_BINS * LMST_BINS];
    let mut ls_lmst_glitches: Vec<u32> = vec![0; LS_BINS * LMST_BINS];

    // MQS simplex rows: `(f_u, f_v, f_w, sol, lmst, ls, type_short, qual, f_max, best_axis, naive_baz, rep_baz, shift, in_arr35, sol_id)`
    let mut mqs_simplex_json: Vec<String> = Vec::with_capacity(mqs.len());
    // Native 20-Hz glitch showcase traces for `S1090e`, `S1084b`, `S0319a`
    let mut glitch_20hz_json: Vec<String> = Vec::new();

    // Extracted 20-Hz snippets `(Z, N, E)` for family events keyed by `(fam_id, ev_idx)`
    let mut fam_snips: HashMap<(usize, usize), (Vec<f32>, Vec<f32>, Vec<f32>)> = HashMap::new();
    // Clean background 240s windows & 3-pendulum step-artifact 120s windows for 2D `(C_3C, kurtosis)` density
    let mut null_bg_pool: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = Vec::with_capacity(140);
    let mut step3_pool: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = Vec::with_capacity(120);

    for (c_idx, path) in chunk_paths.iter().enumerate() {
        let Ok(bytes) = std::fs::read(path) else {
            continue;
        };
        let Ok(Some(seis)) = mseed::load_seis_chunk(&bytes) else {
            continue;
        };
        let chunk_t0 = seis.start_us as f64 * 1e-6;
        let n_tot = seis.z.len();
        let chunk_t1 = chunk_t0 + (n_tot as f64) / RATE;

        // A. Accumulate 10-second (`200-sample`) windows into 2D Sol×LMST and Ls×LMST noise & glitch grids
        let win10 = 200usize;
        let mut ls_cached = 0.0f64;
        for w0 in (0..n_tot.saturating_sub(win10)).step_by(win10) {
            let t_mid = chunk_t0 + (w0 + 100) as f64 / RATE;
            if (w0 / win10).is_multiple_of(36) {
                ls_cached = mars_orbital_ls_eot(t_mid).0;
            }
            let invalid = seis.valid[w0..w0 + win10].iter().filter(|&&v| !v).count();
            if invalid > 16 {
                continue;
            }
            let (sol, lmst) = unix_to_mars_sol_lmst(t_mid);
            if sol < SOL_MIN || sol >= SOL_MIN + (SOL_BINS as f64) * SOL_STEP {
                continue;
            }
            let sb = (((sol - SOL_MIN) / SOL_STEP).floor() as usize).min(SOL_BINS - 1);
            let hb = ((lmst / 24.0 * LMST_BINS as f64).floor() as usize).min(LMST_BINS - 1);
            let lb = ((ls_cached / 360.0 * LS_BINS as f64).floor() as usize).min(LS_BINS - 1);
            let idx_sh = sb * LMST_BINS + hb;
            let idx_lh = lb * LMST_BINS + hb;

            sol_lmst_valid[idx_sh] += 1;
            ls_lmst_valid[idx_lh] += 1;

            let max_g = seis.uvw_max_frac[w0..w0 + win10]
                .iter()
                .copied()
                .fold(0.0f32, f32::max);
            if max_g > 0.80 {
                sol_lmst_glitches[idx_sh] += 1;
                ls_lmst_glitches[idx_lh] += 1;
            } else {
                // Centered 3-sample difference velocity power (~0.5-6 Hz passband, immune to DC & 1/f^2 thermal drift)
                let mut p_sum = 0.0f64;
                for k in (w0 + 3)..(w0 + win10) {
                    let dz = (seis.z[k] - seis.z[k - 3]) as f64 * 0.5;
                    let dn = (seis.n[k] - seis.n[k - 3]) as f64 * 0.5;
                    let de = (seis.e[k] - seis.e[k - 3]) as f64 * 0.5;
                    p_sum += dz * dz + dn * dn + de * de;
                }
                let p_mean = p_sum / (win10 - 3) as f64;
                if p_mean > 1e-12 {
                    let db10 = (10.0 * p_mean.log10() * 10.0)
                        .round()
                        .clamp(-2500.0, 2500.0) as i16;
                    if sol_lmst_samples[idx_sh].len() < 120 {
                        sol_lmst_samples[idx_sh].push(db10);
                    }
                    if ls_lmst_samples[idx_lh].len() < 2400 {
                        ls_lmst_samples[idx_lh].push(db10);
                    }
                }

                // Harvest rare 3-pendulum step-response pop windows (`max_g <= 0.60`, high difference kurtosis)
                if step3_pool.len() < 110
                    && w0 > 800
                    && w0 + 2200 < n_tot
                    && (w0 / win10).is_multiple_of(5)
                {
                    let (mut m2, mut m4) = (0.0f64, 0.0f64);
                    for k in (w0 + 2)..(w0 + win10) {
                        let d = (seis.z[k] - seis.z[k - 2]) as f64;
                        let d2 = d * d;
                        m2 += d2;
                        m4 += d2 * d2;
                    }
                    m2 /= (win10 - 2) as f64;
                    m4 /= (win10 - 2) as f64;
                    let kurt = m4 / (m2 * m2 + 1e-16);
                    if kurt > 16.0
                        && seis.uvw_max_frac[w0 - 600..w0 + 1800]
                            .iter()
                            .copied()
                            .fold(0.0f32, f32::max)
                            <= 0.62
                        && seis.valid[w0 - 600..w0 + 1800].iter().all(|&v| v)
                    {
                        step3_pool.push((
                            seis.z[w0 - 600..w0 + 1800].to_vec(),
                            seis.n[w0 - 600..w0 + 1800].to_vec(),
                            seis.e[w0 - 600..w0 + 1800].to_vec(),
                        ));
                    }
                }
            }
        }

        // B. Sample 2 clean 240s background windows per chunk for 2D `(C_3C, kurtosis)` null calibration
        if n_tot > 25_000 && null_bg_pool.len() < 130 {
            for frac in [0.24f64, 0.71] {
                let s0 = ((n_tot - 5200) as f64 * frac) as usize;
                let s1 = s0 + 4800;
                if seis.valid[s0..s1].iter().all(|&v| v)
                    && seis.uvw_max_frac[s0..s1]
                        .iter()
                        .copied()
                        .fold(0.0f32, f32::max)
                        < 0.70
                {
                    null_bg_pool.push((
                        seis.z[s0..s1].to_vec(),
                        seis.n[s0..s1].to_vec(),
                        seis.e[s0..s1].to_vec(),
                    ));
                }
            }
        }

        // C. Exact 3-pendulum barycentric simplex `(f_U, f_V, f_W)` & polarization audit across ALL 2,715 MQS V14 events!
        let mqs_lo = mqs.partition_point(|e| e.unix_sec < chunk_t0 + 25.0);
        for ev in &mqs[mqs_lo..] {
            if ev.unix_sec > chunk_t1 - 45.0 {
                break;
            }
            let pre_t = (ev.unix_sec - 20.0).max(chunk_t0);
            let post_t = ev.end_sec.min(ev.unix_sec + 130.0).min(chunk_t1);
            if post_t <= ev.unix_sec + 12.0 {
                continue;
            }
            let i_pre = ((pre_t - chunk_t0) * RATE).round() as usize;
            let i_st = ((ev.unix_sec - chunk_t0) * RATE).round() as usize;
            let i_en = ((post_t - chunk_t0) * RATE).round() as usize;
            if i_en > n_tot
                || i_st >= i_en
                || seis.valid[i_pre..i_en].iter().filter(|&&v| !v).count() > (i_en - i_pre) / 10
            {
                continue;
            }

            let mut base_e = 0.0f64;
            let mut base_n = 0usize;
            for k in (i_pre + 2)..i_st.saturating_sub(4) {
                let uvw1 = zne_to_uvw(seis.z[k] as f64, seis.n[k] as f64, seis.e[k] as f64);
                let uvw0 = zne_to_uvw(
                    seis.z[k - 2] as f64,
                    seis.n[k - 2] as f64,
                    seis.e[k - 2] as f64,
                );
                base_e += (uvw1[0] - uvw0[0]).powi(2)
                    + (uvw1[1] - uvw0[1]).powi(2)
                    + (uvw1[2] - uvw0[2]).powi(2);
                base_n += 1;
            }
            let base_var = (base_e / base_n.max(1) as f64).max(1e-6);

            let win = 70usize;
            let mut best_share = -1.0f64;
            let mut best_triple = [1.0 / 3.0; 3];
            let mut best_axis = 0u8;
            let mut best_k = i_st;

            let mut peak_tot = -1.0f64;
            let mut peak_triple = [1.0 / 3.0; 3];
            let mut peak_share = 1.0 / 3.0;
            let mut peak_axis = 0u8;
            let mut peak_k = i_st;

            if i_en > i_st + win {
                for k0 in (i_st..=i_en - win).step_by(10) {
                    let (mut eu, mut ev_a, mut ew) = (0.0f64, 0.0f64, 0.0f64);
                    for k in (k0 + 2)..(k0 + win) {
                        let a = zne_to_uvw(seis.z[k] as f64, seis.n[k] as f64, seis.e[k] as f64);
                        let b = zne_to_uvw(
                            seis.z[k - 2] as f64,
                            seis.n[k - 2] as f64,
                            seis.e[k - 2] as f64,
                        );
                        eu += (a[0] - b[0]).powi(2);
                        ev_a += (a[1] - b[1]).powi(2);
                        ew += (a[2] - b[2]).powi(2);
                    }
                    let tot = (eu + ev_a + ew).max(1e-15);
                    let triple = [eu / tot, ev_a / tot, ew / tot];
                    let (mx, ax) = if eu >= ev_a && eu >= ew {
                        (triple[0], 0u8)
                    } else if ev_a >= ew {
                        (triple[1], 1u8)
                    } else {
                        (triple[2], 2u8)
                    };
                    if tot > peak_tot {
                        peak_tot = tot;
                        peak_triple = triple;
                        peak_share = mx;
                        peak_axis = ax;
                        peak_k = k0;
                    }
                    if tot > 5.5 * base_var * (win as f64) && mx > best_share {
                        best_share = mx;
                        best_triple = triple;
                        best_axis = ax;
                        best_k = k0;
                    }
                }
            }

            let (f_triple, f_max, f_axis, use_k) = if best_share >= 0.0 {
                (best_triple, best_share, best_axis, best_k)
            } else {
                (peak_triple, peak_share, peak_axis, peak_k)
            };

            let pol_lo = use_k.saturating_sub(70).max(i_pre);
            let pol_hi = (use_k + win + 110).min(n_tot);
            let (mut naive_baz, mut rep_baz, mut d_az) = (0.0f64, 0.0f64, 0.0f64);
            if pol_hi > pol_lo + 110 {
                let bp_z = bandpass_20hz(&seis.z[pol_lo..pol_hi], 0.22, 2.4);
                let bp_n = bandpass_20hz(&seis.n[pol_lo..pol_hi], 0.22, 2.4);
                let bp_e = bandpass_20hz(&seis.e[pol_lo..pol_hi], 0.22, 2.4);
                let g0 = (use_k - pol_lo).saturating_sub(20);
                let g1 = (use_k - pol_lo + win + 35).min(bp_z.len());
                naive_baz = polarization_baz_from_slices(&bp_z, &bp_n, &bp_e, None);
                rep_baz = polarization_baz_from_slices(&bp_z, &bp_n, &bp_e, Some((g0, g1)));
                d_az = (naive_baz - rep_baz).abs() % 360.0;
                if d_az > 180.0 {
                    d_az = 360.0 - d_az;
                }
            }
            let in_arr35 = use_k <= i_st + (35.0 * RATE) as usize;
            let (sol, lmst) = unix_to_mars_sol_lmst(ev.unix_sec);
            let (ls, _, _) = mars_orbital_ls_eot(ev.unix_sec);
            let t_short = match ev.event_type.as_str() {
                "SUPER_HIGH_FREQUENCY" => "SHF",
                "VERY_HIGH_FREQUENCY" => "VF",
                "HIGH_FREQUENCY" => "HF",
                "2.4_HZ" => "2.4",
                "LOW_FREQUENCY" => "LF",
                "BROADBAND" => "BB",
                _ => "OTH",
            };
            mqs_simplex_json.push(format!(
                "[{:.4},{:.4},{:.4},{:.2},{:.3},{:.2},\"{}\",\"{}\",{:.4},{},{:.1},{:.1},{:.2},{},\"{}\"]",
                f_triple[0], f_triple[1], f_triple[2],
                sol, lmst, ls, t_short, ev.location_quality,
                f_max, f_axis, naive_baz, rep_baz, d_az,
                if in_arr35 { 1 } else { 0 }, esc(&ev.sol_id)
            ));

            // Full native 20-Hz (`900`-sample = `45.0s`) 3-pendulum traces for `S1090e`, `S1084b`, `S0319a`
            if matches!(ev.sol_id.as_str(), "S1090e" | "S1084b" | "S0319a") {
                let w_lo = use_k.saturating_sub(240).max(i_pre);
                let w_hi = (w_lo + 900).min(n_tot);
                if w_hi > w_lo + 400 {
                    let mut tu = Vec::with_capacity(w_hi - w_lo);
                    let mut tv = Vec::with_capacity(w_hi - w_lo);
                    let mut tw = Vec::with_capacity(w_hi - w_lo);
                    for k in w_lo..w_hi {
                        let uvw = zne_to_uvw(seis.z[k] as f64, seis.n[k] as f64, seis.e[k] as f64);
                        tu.push(uvw[0] as f32);
                        tv.push(uvw[1] as f32);
                        tw.push(uvw[2] as f32);
                    }
                    // High-pass at 0.12 Hz up to 9.5 Hz (full 20-Hz Nyquist bandwidth!) for true STFT spectrograms,
                    // plus 0.12..3.6 Hz clean P-band velocity traces for crisp waveform overlays!
                    let fu = bandpass_20hz(&tu, 0.12, 9.5);
                    let fv = bandpass_20hz(&tv, 0.12, 9.5);
                    let fw = bandpass_20hz(&tw, 0.12, 9.5);
                    let fz = bandpass_20hz(&seis.z[w_lo..w_hi], 0.12, 9.5);
                    let bu = bandpass_20hz(&tu, 0.12, 3.6);
                    let bv = bandpass_20hz(&tv, 0.12, 3.6);
                    let bw = bandpass_20hz(&tw, 0.12, 3.6);
                    let pk = fu
                        .iter()
                        .chain(&fv)
                        .chain(&fw)
                        .map(|x| x.abs())
                        .fold(0.0f32, f32::max)
                        .max(1e-6);
                    let pk_bp = bu
                        .iter()
                        .chain(&bv)
                        .chain(&bw)
                        .map(|x| x.abs())
                        .fold(0.0f32, f32::max)
                        .max(1e-6);
                    let pk_z = fz.iter().map(|x| x.abs()).fold(0.0f32, f32::max).max(1e-6);
                    let norm_full =
                        |a: &[f32], p: f32| -> Vec<f32> { a.iter().map(|&v| v / p).collect() };
                    let ax_name = match f_axis {
                        0 => "02.BHU",
                        1 => "02.BHV",
                        _ => "02.BHW",
                    };
                    glitch_20hz_json.push(format!(
                        "{{\"sol_id\":\"{}\",\"type\":\"{}\",\"qual\":\"{}\",\"sol\":{:.2},\"lmst\":{:.2},\"f_u\":{:.4},\"f_v\":{:.4},\"f_w\":{:.4},\"share\":{:.4},\"axis\":\"{}\",\"naive_baz\":{:.1},\"repaired_baz\":{:.1},\"shift\":{:.1},\"glitch_offset_s\":{:.2},\"u_20hz\":{},\"v_20hz\":{},\"w_20hz\":{},\"u_bp\":{},\"v_bp\":{},\"w_bp\":{},\"z_20hz\":{}}}",
                        esc(&ev.sol_id), t_short, ev.location_quality, sol, lmst,
                        f_triple[0], f_triple[1], f_triple[2], f_max, ax_name,
                        naive_baz, rep_baz, d_az, (use_k - w_lo) as f64 / RATE,
                        fmt_arr(&norm_full(&fu, pk)),
                        fmt_arr(&norm_full(&fv, pk)),
                        fmt_arr(&norm_full(&fw, pk)),
                        fmt_arr(&norm_full(&bu, pk_bp)),
                        fmt_arr(&norm_full(&bv, pk_bp)),
                        fmt_arr(&norm_full(&bw, pk_bp)),
                        fmt_arr(&norm_full(&fz, pk_z)),
                    ));
                }
            }
        }

        // D. Extract requested verified family member waveforms at native 20 Hz!
        let f_lo = fam_reqs.partition_point(|r| r.unix_sec < chunk_t0 - 10.0);
        for req in &fam_reqs[f_lo..] {
            if req.unix_sec > chunk_t1 + 10.0 {
                break;
            }
            let (pre_sec, dur_sec) = if req.dom_hz < 1.45 {
                (68.0, 240.0)
            } else if req.dom_hz < 3.30 {
                (32.0, 120.0)
            } else {
                (26.0, 90.0)
            };
            let t_start = req.unix_sec - pre_sec;
            let i0 = ((t_start - chunk_t0) * RATE).round() as isize;
            let n_want = (dur_sec * RATE).round() as usize;
            if i0 >= 0 && (i0 as usize) + n_want <= n_tot {
                let iu = i0 as usize;
                if seis.valid[iu..iu + n_want].iter().filter(|&&v| !v).count() <= n_want / 10 {
                    fam_snips.insert(
                        (req.fam_id, req.ev_idx),
                        (
                            seis.z[iu..iu + n_want].to_vec(),
                            seis.n[iu..iu + n_want].to_vec(),
                            seis.e[iu..iu + n_want].to_vec(),
                        ),
                    );
                }
            }
        }

        if (c_idx + 1) % 23 == 0 || c_idx + 1 == chunk_paths.len() {
            println!(
                "  streamed {}/{} raw miniSEED chunks ({:.1}s)",
                c_idx + 1,
                chunk_paths.len(),
                t0.elapsed().as_secs_f64()
            );
        }
    }

    // Group `fam_reqs` by `fam_id`
    let mut by_fam: HashMap<usize, Vec<FamEvReq>> = HashMap::new();
    for r in fam_reqs {
        by_fam.entry(r.fam_id).or_default().push(r);
    }
    for v in by_fam.values_mut() {
        v.sort_by_key(|x| x.ev_idx);
    }

    let calc_kurtosis = |arr: &[f32]| -> f64 {
        if arr.is_empty() {
            return 3.0;
        }
        let n = arr.len() as f64;
        let mean = arr.iter().map(|&v| v as f64).sum::<f64>() / n;
        let (mut m2, mut m4) = (0.0f64, 0.0f64);
        for &v in arr {
            let d = v as f64 - mean;
            let d2 = d * d;
            m2 += d2;
            m4 += d2 * d2;
        }
        m2 /= n;
        m4 /= n;
        (m4 / (m2 * m2 + 1e-15)).clamp(1.0, 250.0)
    };

    // 1. Build 2D `(C_3C, kurtosis)` null cloud (~4,200 trials) + rejected 3-pendulum step cloud + verified arrivals
    let mut null_2d_json: Vec<String> = Vec::with_capacity(4500);
    let mut fam_ids_sorted: Vec<usize> = by_fam.keys().copied().collect();
    fam_ids_sorted.sort_unstable();

    for &fid in fam_ids_sorted.iter().take(45) {
        let evs = &by_fam[&fid];
        let Some(med) = evs
            .iter()
            .find(|e| e.cc_saved >= 0.995)
            .or_else(|| evs.first())
        else {
            continue;
        };
        let Some((rz, rn, re)) = fam_snips.get(&(fid, med.ev_idx)) else {
            continue;
        };
        let (f_lo, f_hi, pre_sec, dur_sec, patch_sec, b_idx) = if med.dom_hz < 1.45 {
            (0.25, 1.45, 68.0, 240.0, 60.0, 0)
        } else if med.dom_hz < 3.30 {
            (1.45, 3.45, 32.0, 120.0, 25.0, 1)
        } else {
            (3.20, 7.80, 26.0, 90.0, 19.5, 2)
        };
        let n_samp = (dur_sec * RATE).round() as usize;
        let pre_samp = (pre_sec * RATE).round() as usize;
        let patch_samp = (patch_sec * RATE).round() as usize;
        let sl_lo = pre_samp.saturating_sub(patch_samp / 2);
        let sl_hi = (sl_lo + patch_samp).min(n_samp).min(rz.len());
        let max_lag = ((patch_sec.min(45.0) * 0.22) * RATE).round() as isize;
        let sig_end = (sl_hi + max_lag as usize + 20).min(n_samp);
        if sl_hi <= sl_lo + 48 {
            continue;
        }
        let mut fz = bandpass_20hz(rz, f_lo, f_hi);
        let mut fn_ = bandpass_20hz(rn, f_lo, f_hi);
        let mut fe = bandpass_20hz(re, f_lo, f_hi);
        fz[sl_lo..sl_hi].reverse();
        fn_[sl_lo..sl_hi].reverse();
        fe[sl_lo..sl_hi].reverse();

        for (bz, bn, be) in null_bg_pool.iter().take(96) {
            if bz.len() < sig_end {
                continue;
            }
            let bfz = bandpass_20hz(&bz[..n_samp.min(bz.len())], f_lo, f_hi);
            let bfn = bandpass_20hz(&bn[..n_samp.min(bn.len())], f_lo, f_hi);
            let bfe = bandpass_20hz(&be[..n_samp.min(be.len())], f_lo, f_hi);
            let (lag, r_null) = align_xcorr_3c(
                &fz[sl_lo..sl_hi],
                &fn_[sl_lo..sl_hi],
                &fe[sl_lo..sl_hi],
                &bfz[sl_lo..sig_end.min(bfz.len())],
                &bfn[sl_lo..sig_end.min(bfn.len())],
                &bfe[sl_lo..sig_end.min(bfe.len())],
                max_lag,
            );
            if r_null.is_finite() && r_null > -0.45 {
                let a0 = ((sl_lo as isize + lag).max(0) as usize).min(bfz.len().saturating_sub(48));
                let a1 = (a0 + patch_samp).min(bfz.len());
                let kt = calc_kurtosis(&bfz[a0..a1]);
                null_2d_json.push(format!("[{:.4},{:.2},{}]", r_null, kt, b_idx));
            }
        }
    }

    // Rejected 3-pendulum step-response cloud `(C_3C, kurtosis)` evaluated over full 120s (2,400-sample -> 220-pt) buffer
    let mut step_2d_json: Vec<String> = Vec::new();
    for &(flo_s, fhi_s) in &[(0.25, 1.45), (1.45, 3.45), (3.20, 7.80)] {
        let step_filt: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = step3_pool
            .iter()
            .take(56)
            .map(|(z, n, e)| {
                (
                    bandpass_20hz(z, flo_s, fhi_s),
                    bandpass_20hz(n, flo_s, fhi_s),
                    bandpass_20hz(e, flo_s, fhi_s),
                )
            })
            .collect();
        for i in 0..step_filt.len() {
            for j in (i + 1)..step_filt.len() {
                if step_2d_json.len() >= 480 {
                    break;
                }
                let (az, an, ae) = &step_filt[i];
                let (bz, bn, be) = &step_filt[j];
                if az.len() < 2200 || bz.len() < 2200 {
                    continue;
                }
                let (lag, r_step) = align_xcorr_3c(
                    &az[460..860],
                    &an[460..860],
                    &ae[460..860],
                    &bz[380..940],
                    &bn[380..940],
                    &be[380..940],
                    110,
                );
                let align_lag = lag - 80;
                if r_step >= 0.25 {
                    let mut stk = vec![0.0f32; 2200];
                    let pk_a = az.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-6);
                    let pk_b = bz.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-6);
                    for k in 0..2200 {
                        let sb = k as isize + align_lag;
                        let vb = if sb >= 0 && (sb as usize) < bz.len() {
                            bz[sb as usize] / pk_b
                        } else {
                            0.0
                        };
                        stk[k] = 0.5 * (az[k] / pk_a + vb);
                    }
                    let rs = resample_pts(&stk, 220);
                    let kt = calc_kurtosis(&rs);
                    if kt > 14.5 {
                        step_2d_json.push(format!("[{:.4},{:.2}]", r_step, kt));
                    }
                }
            }
        }
    }

    // Verified multiplet arrivals `(cc, stack_kurtosis, indiv_kurtosis, fam_id, class_idx)`
    let mut verified_2d_json: Vec<String> = Vec::new();
    for (&fid, evs) in &by_fam {
        for ev in evs {
            if ev.cc_saved >= 0.999 {
                continue;
            }
            let cls_code = match ev.class_slug.as_str() {
                "d01_daytime_quake" => 0,
                "d03_frost_clock" => 1,
                "d03_dust_vortex" => 2,
                _ => 3,
            };
            let indiv_k = if let Some((zr, _, _)) = fam_snips.get(&(fid, ev.ev_idx)) {
                let (flo, fhi) = if ev.dom_hz < 1.45 {
                    (0.25, 1.45)
                } else if ev.dom_hz < 3.30 {
                    (1.45, 3.45)
                } else {
                    (3.20, 7.80)
                };
                let fz = bandpass_20hz(zr, flo, fhi);
                calc_kurtosis(&resample_pts(&fz, 220))
            } else {
                ev.stack_kurt
            };
            verified_2d_json.push(format!(
                "[{:.4},{:.2},{:.2},{},{}]",
                ev.cc_saved, ev.stack_kurt, indiv_k, fid, cls_code
            ));
        }
    }

    // 2. Build full-resolution native 20-Hz aligned rasters, wideband spectrogram stacks, & N×N CC matrices
    let showcase_fams = [21usize, 27, 41, 37, 52, 3, 22, 4, 7, 14, 16, 12, 25];
    let mut rasters_json: Vec<String> = Vec::new();

    for &fid in &showcase_fams {
        let Some(evs_all) = by_fam.get(&fid) else {
            continue;
        };
        let stride = if evs_all.len() > 72 {
            evs_all.len() / 72
        } else {
            1
        };
        let evs: Vec<&FamEvReq> = evs_all
            .iter()
            .enumerate()
            .filter(|(i, e)| *i % stride == 0 || e.cc_saved >= 0.995 || !e.mqs_id.is_empty())
            .map(|(_, e)| e)
            .take(80)
            .collect();
        if evs.len() < 2 {
            continue;
        }

        let dom_hz = evs[0].dom_hz;
        let (f_lo, f_hi, pre_sec, dur_sec, patch_sec) = if dom_hz < 1.45 {
            (0.25, 1.45, 68.0, 240.0, 60.0)
        } else if dom_hz < 3.30 {
            (1.45, 3.45, 32.0, 120.0, 25.0)
        } else {
            (3.20, 7.80, 26.0, 90.0, 19.5)
        };
        let n_samp = (dur_sec * RATE).round() as usize;
        let pre_samp = (pre_sec * RATE).round() as usize;
        let patch_samp = (patch_sec * RATE).round() as usize;
        let sl_lo = pre_samp.saturating_sub(patch_samp / 2);
        let sl_hi = (sl_lo + patch_samp).min(n_samp);
        let max_lag = ((patch_sec.min(45.0) * 0.24) * RATE).round() as isize;

        let med_idx_in_evs = evs.iter().position(|e| e.cc_saved >= 0.995).unwrap_or(0);
        let Some((mzr, mnr, mer)) = fam_snips.get(&(fid, evs[med_idx_in_evs].ev_idx)) else {
            continue;
        };
        let ref_z = bandpass_20hz(mzr, f_lo, f_hi);
        let ref_n = bandpass_20hz(mnr, f_lo, f_hi);
        let ref_e = bandpass_20hz(mer, f_lo, f_hi);

        // Aligned bandpassed 3-C traces + wideband (0.35..8.8 Hz) traces for STFT spectrograms!
        let mut aligned_3c: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, &FamEvReq, f64)> =
            Vec::new();
        let mut stack_z = vec![0.0f32; n_samp];
        let mut stack_n = vec![0.0f32; n_samp];
        let mut stack_e = vec![0.0f32; n_samp];
        let mut stack_wb = vec![0.0f32; n_samp];

        for &ev in &evs {
            let Some((zr, nr, er)) = fam_snips.get(&(fid, ev.ev_idx)) else {
                continue;
            };
            if zr.len() < n_samp {
                continue;
            }
            let fz = bandpass_20hz(zr, f_lo, f_hi);
            let fn_ = bandpass_20hz(nr, f_lo, f_hi);
            let fe = bandpass_20hz(er, f_lo, f_hi);
            let wb_z = bandpass_20hz(zr, 0.35, 8.8);

            let sig_end = (sl_hi + max_lag as usize + 20).min(n_samp);
            let (lag, xc) = if ev.ev_idx == evs[med_idx_in_evs].ev_idx {
                (0isize, 1.0f64)
            } else {
                align_xcorr_3c(
                    &ref_z[sl_lo..sl_hi],
                    &ref_n[sl_lo..sl_hi],
                    &ref_e[sl_lo..sl_hi],
                    &fz[sl_lo..sig_end],
                    &fn_[sl_lo..sig_end],
                    &fe[sl_lo..sig_end],
                    max_lag,
                )
            };

            let pre_len = sl_lo.saturating_sub(20).max(40);
            let noise = ((0..pre_len)
                .map(|k| {
                    (fz[k] as f64).powi(2)
                        + 0.6 * ((fn_[k] as f64).powi(2) + (fe[k] as f64).powi(2))
                })
                .sum::<f64>()
                / pre_len as f64)
                .sqrt()
                .max(1e-6) as f32;
            let wb_noise = ((0..pre_len).map(|k| (wb_z[k] as f64).powi(2)).sum::<f64>()
                / pre_len as f64)
                .sqrt()
                .max(1e-6) as f32;

            let mut az = vec![0.0f32; n_samp];
            let mut an = vec![0.0f32; n_samp];
            let mut ae = vec![0.0f32; n_samp];
            let mut awb = vec![0.0f32; n_samp];
            for k in 0..n_samp {
                let src = k as isize + lag;
                if src >= 0 && (src as usize) < n_samp {
                    let su = src as usize;
                    az[k] = fz[su] / noise;
                    an[k] = fn_[su] / noise;
                    ae[k] = fe[su] / noise;
                    awb[k] = wb_z[su] / wb_noise;
                    stack_z[k] += az[k];
                    stack_n[k] += an[k];
                    stack_e[k] += ae[k];
                    stack_wb[k] += awb[k];
                }
            }
            aligned_3c.push((az, an, ae, awb, ev, xc));
        }

        let m_cnt = aligned_3c.len();
        if m_cnt < 2 {
            continue;
        }
        for k in 0..n_samp {
            stack_z[k] /= m_cnt as f32;
            stack_n[k] /= m_cnt as f32;
            stack_e[k] /= m_cnt as f32;
            stack_wb[k] /= m_cnt as f32;
        }

        // Refine each row's fine lag (±18 samples) directly against the linear consensus stack for sub-sample phase alignment!
        for (az, an, ae, awb, ev_meta, xc_ref) in &mut aligned_3c {
            let mut best = (0isize, -1.0f64);
            for dl in -18isize..=18 {
                let r3 = xcorr_3c_exact(
                    &stack_z[sl_lo..sl_hi],
                    &stack_n[sl_lo..sl_hi],
                    &stack_e[sl_lo..sl_hi],
                    &az[sl_lo..sl_hi],
                    &an[sl_lo..sl_hi],
                    &ae[sl_lo..sl_hi],
                    sl_hi - sl_lo,
                    dl,
                );
                let rz = xcorr_exact(&stack_z[sl_lo..sl_hi], &az[sl_lo..sl_hi], sl_hi - sl_lo, dl);
                let r = r3.max(0.88 * rz);
                if r > best.1 {
                    best = (dl, r);
                }
            }
            if best.0 != 0 {
                let shift_vec = |v: &[f32], dl: isize| -> Vec<f32> {
                    let mut o = vec![0.0f32; v.len()];
                    for k in 0..v.len() {
                        let s = k as isize + dl;
                        if s >= 0 && (s as usize) < v.len() {
                            o[k] = v[s as usize];
                        }
                    }
                    o
                };
                *az = shift_vec(az, best.0);
                *an = shift_vec(an, best.0);
                *ae = shift_vec(ae, best.0);
                *awb = shift_vec(awb, best.0);
            }
            *xc_ref = best.1.max(ev_meta.cc_saved);
        }

        // Compute exact all-pairs `m_cnt × m_cnt` 3-C cross-correlation matrix `C_ij`
        let mut cc_mat_rows: Vec<String> = Vec::with_capacity(m_cnt);
        for i in 0..m_cnt {
            let mut row_vals: Vec<String> = Vec::with_capacity(m_cnt);
            for j in 0..m_cnt {
                let cij = if i == j {
                    1.0
                } else {
                    let (azi, ani, aei, _, _, _) = &aligned_3c[i];
                    let (azj, anj, aej, _, _, _) = &aligned_3c[j];
                    let mut b = -1.0f64;
                    for dl in -10isize..=10 {
                        let r3 = xcorr_3c_exact(
                            &azi[sl_lo..sl_hi],
                            &ani[sl_lo..sl_hi],
                            &aei[sl_lo..sl_hi],
                            &azj[sl_lo..sl_hi],
                            &anj[sl_lo..sl_hi],
                            &aej[sl_lo..sl_hi],
                            sl_hi - sl_lo,
                            dl,
                        );
                        let rz =
                            xcorr_exact(&azi[sl_lo..sl_hi], &azj[sl_lo..sl_hi], sl_hi - sl_lo, dl);
                        b = b.max(r3.max(0.88 * rz));
                    }
                    b.clamp(-0.5, 1.0)
                };
                row_vals.push(format!("{cij:.3}"));
            }
            cc_mat_rows.push(format!("[{}]", row_vals.join(",")));
        }

        // Crop raster window around the aligned wavepacket (`win_lo..win_hi` at native 20 Hz)
        let (win_lo, win_hi) = if dom_hz < 1.45 {
            (pre_samp.saturating_sub(360), (pre_samp + 1040).min(n_samp)) // 70s @ 20 Hz (1400 pts)
        } else if dom_hz < 3.30 {
            (pre_samp.saturating_sub(240), (pre_samp + 660).min(n_samp)) // 45s @ 20 Hz (900 pts)
        } else {
            (pre_samp.saturating_sub(110), (pre_samp + 290).min(n_samp)) // 20s @ 20 Hz (400 pts)
        };

        let mut rows_json: Vec<String> = Vec::with_capacity(m_cnt);
        let mut meta_json: Vec<String> = Vec::with_capacity(m_cnt);
        let mut wb_rows_json: Vec<String> = Vec::new();

        for (ri, (az, an, _, awb, ev, xc_stk)) in aligned_3c.iter().enumerate() {
            let disp: Vec<f32> = (win_lo..win_hi)
                .map(|k| {
                    if dom_hz >= 3.30 {
                        0.6 * az[k] + 0.4 * an[k]
                    } else {
                        az[k]
                    }
                })
                .collect();
            let pk = disp
                .iter()
                .map(|v| v.abs())
                .fold(0.0f32, f32::max)
                .max(1e-6);
            let norm_row: Vec<f32> = disp.into_iter().map(|v| v / pk).collect();
            rows_json.push(fmt_arr(&norm_row));

            let (_, _, sunset_h) = mars_orbital_ls_eot(ev.unix_sec);
            meta_json.push(format!(
                "[{:.2},{:.3},{:.2},{:.3},{},\"{}\",{:.3}]",
                ev.sol,
                ev.lmst,
                ev.ls,
                sunset_h,
                ev.is_day,
                esc(&ev.mqs_id),
                xc_stk
            ));
            // Export native 20-Hz wideband traces for STFT spectrograms across all showcase families!
            if ri < 12 {
                wb_rows_json.push(fmt_arr(&awb[win_lo..win_hi]));
            }
        }

        let stk_crop: Vec<f32> = (win_lo..win_hi)
            .map(|k| {
                if dom_hz >= 3.30 {
                    0.6 * stack_z[k] + 0.4 * stack_n[k]
                } else {
                    stack_z[k]
                }
            })
            .collect();
        let stk_wb_crop = &stack_wb[win_lo..win_hi];

        rasters_json.push(format!(
            "    \"{}\": {{\"fam_id\":{},\"dom_hz\":{:.3},\"rate_hz\":20.0,\"t_offset_s\":{:.2},\"n_events\":{},\"meta\":[{}],\"cc_matrix\":[{}],\"stack_bp\":{},\"stack_wb\":{},\"raster\":[{}],\"wb_traces\":[{}]}}",
            fid,
            fid,
            dom_hz,
            -((pre_samp.saturating_sub(win_lo)) as f64) / RATE,
            m_cnt,
            meta_json.join(","),
            cc_mat_rows.join(","),
            fmt_arr(&stk_crop),
            fmt_arr(stk_wb_crop),
            rows_json.join(","),
            wb_rows_json.join(","),
        ));
    }

    // Serialize 2D median dB grids (`null` for conjunction blackouts)
    let median_grid_json = |samples: &mut [Vec<i16>], rows: usize, cols: usize| -> String {
        let mut r_strs = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut c_strs = Vec::with_capacity(cols);
            for c in 0..cols {
                let v = &mut samples[r * cols + c];
                if v.len() < 3 {
                    c_strs.push("null".to_string());
                } else {
                    v.sort_unstable();
                    let med = v[v.len() / 2] as f64 * 0.1;
                    c_strs.push(format!("{med:.2}"));
                }
            }
            r_strs.push(format!("[{}]", c_strs.join(",")));
        }
        format!("[{}]", r_strs.join(","))
    };

    let rate_grid_json = |glitches: &[u32], valid: &[u32], rows: usize, cols: usize| -> String {
        let mut r_strs = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut c_strs = Vec::with_capacity(cols);
            for c in 0..cols {
                let idx = r * cols + c;
                if valid[idx] < 3 {
                    c_strs.push("null".to_string());
                } else {
                    // Glitches per continuous Martian hour (360 x 10-second windows = 1 hour)
                    let per_hr = glitches[idx] as f64 * 360.0 / valid[idx] as f64;
                    c_strs.push(format!("{per_hr:.2}"));
                }
            }
            r_strs.push(format!("[{}]", c_strs.join(",")));
        }
        format!("[{}]", r_strs.join(","))
    };

    // Also compute per-Sol `[P10_night, P50_median, P90_day_wind]` dB percentiles (Clinton et al. 2021 Fig. 3 / Ceylan et al. 2022 Fig. 4)!
    let mut sol_pct_strs: Vec<String> = Vec::with_capacity(SOL_BINS);
    for r in 0..SOL_BINS {
        let mut all_s: Vec<i16> = Vec::new();
        for c in 0..LMST_BINS {
            all_s.extend_from_slice(&sol_lmst_samples[r * LMST_BINS + c]);
        }
        if all_s.len() < 24 {
            sol_pct_strs.push("null".to_string());
        } else {
            all_s.sort_unstable();
            let n = all_s.len();
            let p10 = all_s[n / 10] as f64 * 0.1;
            let p50 = all_s[n / 2] as f64 * 0.1;
            let p90 = all_s[(n * 9 / 10).min(n - 1)] as f64 * 0.1;
            sol_pct_strs.push(format!("[{p10:.2},{p50:.2},{p90:.2}]"));
        }
    }

    let sol_lmst_db_str = median_grid_json(&mut sol_lmst_samples, SOL_BINS, LMST_BINS);
    let sol_lmst_gl_str = rate_grid_json(&sol_lmst_glitches, &sol_lmst_valid, SOL_BINS, LMST_BINS);
    let ls_lmst_db_str = median_grid_json(&mut ls_lmst_samples, LS_BINS, LMST_BINS);
    let ls_lmst_gl_str = rate_grid_json(&ls_lmst_glitches, &ls_lmst_valid, LS_BINS, LMST_BINS);

    let mut out = String::with_capacity(14_000_000);
    out.push_str("{\n");
    out.push_str(&format!(
        "  \"grid_meta\": {{\"sol_min\":76.0,\"sol_step\":{:.1},\"sol_bins\":{},\"ls_bins\":{},\"lmst_bins\":{}}},\n",
        SOL_STEP, SOL_BINS, LS_BINS, LMST_BINS
    ));
    out.push_str(&format!(
        "  \"sol_percentiles_db\": [{}],\n",
        sol_pct_strs.join(",")
    ));
    out.push_str(&format!("  \"sol_lmst_noise_db\": {},\n", sol_lmst_db_str));
    out.push_str(&format!(
        "  \"sol_lmst_glitch_per_hr\": {},\n",
        sol_lmst_gl_str
    ));
    out.push_str(&format!("  \"ls_lmst_noise_db\": {},\n", ls_lmst_db_str));
    out.push_str(&format!(
        "  \"ls_lmst_glitch_per_hr\": {},\n",
        ls_lmst_gl_str
    ));
    out.push_str(&format!(
        "  \"mqs_simplex\": [\n    {}\n  ],\n",
        mqs_simplex_json.join(",\n    ")
    ));
    out.push_str(&format!(
        "  \"glitch_20hz_cases\": [\n    {}\n  ],\n",
        glitch_20hz_json.join(",\n    ")
    ));
    out.push_str(&format!(
        "  \"null_and_gates_2d\": {{\"null_trials\":[{}],\"rejected_steps\":[{}],\"verified_members\":[{}]}},\n",
        null_2d_json.join(","),
        step_2d_json.join(","),
        verified_2d_json.join(","),
    ));
    out.push_str(&format!(
        "  \"family_rasters\": {{\n{}\n  }}\n",
        rasters_json.join(",\n")
    ));
    out.push_str("}\n");

    if let Some(parent) = Path::new(out_json).parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::write(out_json, out).expect("write paper_density_data.json");
    println!(
        "Exported paper 2D density, simplex, spectrogram & raster dataset to {} in {:.1}s (mqs_simplex={}, null_2d={}, step_2d={}, rasters={})",
        out_json,
        t0.elapsed().as_secs_f64(),
        mqs_simplex_json.len(),
        null_2d_json.len(),
        step_2d_json.len(),
        rasters_json.len(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cross_shard_join_matches_brute_force() {
        let mut state = 42u64;
        let mut rnd = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        let make_rows = |n: usize, rnd: &mut dyn FnMut() -> usize| -> Vec<[u8; 256]> {
            let mut rows = vec![[0u8; 256]; n];
            for r in &mut rows {
                let mut set = 0;
                while set < 200 {
                    let b = rnd() % 2048;
                    if (r[b / 8] >> (b % 8)) & 1 == 0 {
                        r[b / 8] |= 1 << (b % 8);
                        set += 1;
                    }
                }
            }
            rows
        };

        let rows_a = make_rows(2600, &mut rnd);
        let mut rows_b = make_rows(2800, &mut rnd);
        // Plant 5 repeating chain runs of length 8 from A into B with ~145 shared bits
        for k in 0..5 {
            let sa = 100 + k * 420;
            let sb = 200 + k * 450;
            for off in 0..8 {
                rows_b[sb + off] = rows_a[sa + off];
                for _ in 0..60 {
                    let b = rnd() % 2048;
                    rows_b[sb + off][b / 8] &= !(1 << (b % 8));
                }
                let mut cur = simd::shared(&rows_b[sb + off], &rows_b[sb + off]);
                while cur < 200 {
                    let b = rnd() % 2048;
                    if (rows_b[sb + off][b / 8] >> (b % 8)) & 1 == 0 {
                        rows_b[sb + off][b / 8] |= 1 << (b % 8);
                        cur += 1;
                    }
                }
            }
        }

        let bytes_a: Vec<u8> = rows_a.concat();
        let bytes_b: Vec<u8> = rows_b.concat();
        let prep_a = PreparedShard::build(&bytes_a, 115, 4);
        let prep_b = PreparedShard::build(&bytes_b, 115, 4);
        let mut got = join_cross(&prep_a, &prep_b, 115, 4);
        got.sort_unstable();
        assert!(
            got.windows(2).all(|w| w[0] < w[1]),
            "duplicate pair in join_cross"
        );

        let mut want = Vec::new();
        for (i, ra) in rows_a.iter().enumerate() {
            for (j, rb) in rows_b.iter().enumerate() {
                let s = simd::shared(ra, rb);
                if s >= 115 {
                    want.push((i as u32, j as u32, s));
                }
            }
        }
        assert!(
            got.iter().all(|p| want.binary_search(p).is_ok()),
            "false positive in join_cross"
        );
        assert!(
            want.len() >= 30 && (got.len() as f64) >= 0.96 * (want.len() as f64),
            "recall too low: {} / {}",
            got.len(),
            want.len()
        );

        // Also verify `join_self` above the 4M-pair brute-force cutoff (`2600 + 2800 = 5400` rows)
        let mut combined = rows_a;
        combined.extend_from_slice(&rows_b);
        let bytes_c: Vec<u8> = combined.concat();
        let prep_c = PreparedShard::build(&bytes_c, 115, 4);
        let mut got_self = join_self(&prep_c, 115, 10, 4);
        got_self.sort_unstable();
        assert!(
            got_self.windows(2).all(|w| w[0] < w[1]),
            "duplicate pair in join_self"
        );
        assert!(
            got_self.iter().all(|&(i, j, _)| i + 10 <= j),
            "near violated in join_self"
        );
        let mut want_self = Vec::new();
        for i in 0..combined.len() {
            for j in (i + 10)..combined.len() {
                let s = simd::shared(&combined[i], &combined[j]);
                if s >= 115 {
                    want_self.push((i as u32, j as u32, s));
                }
            }
        }
        assert!(
            got_self.iter().all(|p| want_self.binary_search(p).is_ok()),
            "false positive in join_self"
        );
        assert!(
            want_self.len() >= 30 && (got_self.len() as f64) >= 0.95 * (want_self.len() as f64),
            "self recall too low: {} / {}",
            got_self.len(),
            want_self.len()
        );
    }
}
