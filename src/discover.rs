//! Blind signal motif discovery, multi-scale tomography, and SNR-boosting waveform stacking.
//!
//! Because `join` searches billions of pairs in milliseconds, `fastscan` can sweep multiple
//! frequency bands and window scales, filter sensor glitches, collapse overlapping frame pairs
//! into discrete repeating event families, and align-and-stack noisy occurrences into clean
//! consensus templates in real time.

use crate::starts::Starts;
use crate::{join, par};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::sync::Mutex;
use std::time::Instant;

/// A continuous gap-free 1-D recording loaded from a `.sac` or `.wav` file.
pub struct Signal {
    pub name: String,
    pub rate: f64,
    pub samples: Vec<f32>,
    /// Precomputed 120-bin RMS envelope for fast timeline overview.
    pub envelope: Vec<f32>,
}

impl Signal {
    pub fn duration_sec(&self) -> f64 {
        self.samples.len() as f64 / self.rate
    }

    pub fn nyquist(&self) -> f64 {
        self.rate * 0.5
    }
}

/// Loads a mono signal from a little-endian `.sac` file or a PCM / IEEE-float `.wav` file.
pub fn read_signal(path: &str) -> Result<Signal, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let name = std::path::Path::new(path)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string());

    let (rate, samples) =
        if bytes.len() >= 44 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
            parse_wav(&bytes)?
        } else if bytes.len() >= 632 {
            parse_sac(&bytes)?
        } else {
            return Err("unsupported file format (expected .sac or .wav)".to_string());
        };

    if samples.is_empty() || !rate.is_finite() || rate <= 0.0 {
        return Err("recording has no valid samples or sample rate".to_string());
    }
    let envelope = compute_envelope(&samples, 120);
    Ok(Signal {
        name,
        rate,
        samples,
        envelope,
    })
}

fn parse_sac(bytes: &[u8]) -> Result<(f64, Vec<f32>), String> {
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let nvhdr = word(304);
    let count = word(316) as usize;
    if nvhdr != 6 || bytes.len() != 632 + 4 * count {
        return Err("not a valid gap-free little-endian SAC file".to_string());
    }
    let delta = f32::from_bits(word(0)) as f64;
    let rate = if delta > 0.0 && delta.is_finite() {
        (1e4 / delta).round() / 1e4
    } else {
        20.0
    };
    let samples: Vec<f32> = (0..count)
        .map(|i| {
            let v = f32::from_bits(word(632 + 4 * i));
            if v.is_finite() { v } else { 0.0 }
        })
        .collect();
    Ok((rate, samples))
}

fn parse_wav(bytes: &[u8]) -> Result<(f64, Vec<f32>), String> {
    let mut pos = 12usize;
    let mut fmt_code = 0u16;
    let mut channels = 0usize;
    let mut rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let tag = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(size).min(bytes.len());
        if tag == b"fmt " && body_end - body_start >= 16 {
            let b = &bytes[body_start..body_end];
            fmt_code = u16::from_le_bytes([b[0], b[1]]);
            channels = u16::from_le_bytes([b[2], b[3]]) as usize;
            rate = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
            bits_per_sample = u16::from_le_bytes([b[14], b[15]]);
            if fmt_code == 0xFFFE && b.len() >= 26 {
                fmt_code = u16::from_le_bytes([b[24], b[25]]);
            }
        } else if tag == b"data" {
            data_slice = Some(&bytes[body_start..body_end]);
            break;
        }
        pos = body_start.saturating_add(size + (size & 1));
    }

    let data = data_slice.ok_or_else(|| "WAV file missing data chunk".to_string())?;
    if channels == 0 || rate == 0 {
        return Err("WAV file has invalid channel count or sample rate".to_string());
    }
    let bps = (bits_per_sample as usize) / 8;
    if bps == 0 {
        return Err("unsupported WAV bit depth".to_string());
    }
    let frame_bytes = bps * channels;
    let frames = data.len() / frame_bytes;
    let mut out = Vec::with_capacity(frames);

    for f in 0..frames {
        let base = f * frame_bytes;
        let mut sum = 0.0f32;
        for c in 0..channels {
            let p = base + c * bps;
            let sample = match (fmt_code, bits_per_sample) {
                (1, 8) => (data[p] as f32 - 128.0) / 128.0,
                (1, 16) => i16::from_le_bytes([data[p], data[p + 1]]) as f32 / 32768.0,
                (1, 24) => {
                    let raw = (data[p] as i32)
                        | ((data[p + 1] as i32) << 8)
                        | (((data[p + 2] as i8) as i32) << 16);
                    raw as f32 / 8_388_608.0
                }
                (1, 32) => {
                    i32::from_le_bytes([data[p], data[p + 1], data[p + 2], data[p + 3]]) as f32
                        / 2_147_483_648.0
                }
                (3, 32) => f32::from_le_bytes([data[p], data[p + 1], data[p + 2], data[p + 3]]),
                (3, 64) => f64::from_le_bytes(data[p..p + 8].try_into().unwrap()) as f32,
                _ => {
                    return Err(format!(
                        "unsupported WAV encoding (format={fmt_code}, bits={bits_per_sample})"
                    ));
                }
            };
            sum += if sample.is_finite() { sample } else { 0.0 };
        }
        out.push(sum / channels as f32);
    }
    Ok((rate as f64, out))
}

/// Encodes mono samples into a browser-compatible 16-bit PCM WAV byte buffer, upsampling if needed.
pub fn encode_wav_bytes(samples: &[f32], effective_rate: f64, repeat: usize) -> Vec<u8> {
    if samples.is_empty() {
        return Vec::new();
    }
    let target_rate = if effective_rate < 16_000.0 {
        16_000u32
    } else {
        effective_rate.round() as u32
    };
    let ratio = target_rate as f64 / effective_rate.max(1.0);
    let out_len = ((samples.len() as f64) * ratio).round().max(1.0) as usize;

    let peak = samples
        .iter()
        .map(|v| v.abs())
        .fold(0.0f32, f32::max)
        .max(1e-9);
    let mut single = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src = (i as f64) / ratio;
        let idx = (src as usize).min(samples.len() - 1);
        let next = (idx + 1).min(samples.len() - 1);
        let frac = (src - idx as f64) as f32;
        // Soft cosine fade at edges to prevent clicks
        let edge = (i.min(out_len - 1 - i) as f32 / (0.015 * target_rate as f32).max(1.0)).min(1.0);
        let val = (samples[idx] * (1.0 - frac) + samples[next] * frac) / peak * 0.88 * edge;
        single.push((val.clamp(-1.0, 1.0) * 32767.0) as i16);
    }

    let gap_samples = if repeat > 1 {
        (target_rate as usize) / 5
    } else {
        0
    };
    let total_samples = single.len() * repeat + gap_samples * repeat.saturating_sub(1);
    let data_bytes = (total_samples * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&target_rate.to_le_bytes());
    wav.extend_from_slice(&(target_rate * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for r in 0..repeat {
        for &s in &single {
            wav.extend_from_slice(&s.to_le_bytes());
        }
        if r + 1 < repeat {
            for _ in 0..gap_samples {
                wav.extend_from_slice(&0i16.to_le_bytes());
            }
        }
    }
    wav
}

fn compute_envelope(samples: &[f32], bins: usize) -> Vec<f32> {
    if samples.is_empty() || bins == 0 {
        return Vec::new();
    }
    let chunk = samples.len().div_ceil(bins).max(1);
    samples
        .chunks(chunk)
        .map(|sl| {
            let mut mean = 0.0f64;
            for &v in sl {
                mean += v as f64;
            }
            mean /= sl.len() as f64;
            let var = sl.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / sl.len() as f64;
            var.sqrt() as f32
        })
        .collect()
}

/// Time-frequency lens configuration for a single scan.
#[derive(Clone, Debug)]
pub struct Lens {
    pub label: String,
    pub min_freq: f64,
    pub max_freq: f64,
    /// STFT short-time window in seconds.
    pub window: f64,
    /// STFT hop in seconds.
    pub lag: f64,
    /// Frames from one 32-frame fingerprint to the next, on average.
    pub step: usize,
    /// Starts exactly every `step` frames. Otherwise the gaps are uneven, and copies line up better.
    pub even: bool,
    /// Active top-K wavelet bits out of 2,048 (typically 200).
    pub keep: usize,
    /// Minimum Jaccard similarity in `[0.25, 0.95]`.
    pub similarity: f64,
    /// Filter digital dropouts, flatlines, and near-exact saturation artifacts.
    pub filter_glitches: bool,
}

impl Lens {
    /// Total duration covered by one 32-frame fingerprint patch, in seconds.
    pub fn patch_sec(&self) -> f64 {
        self.window + 31.0 * self.lag
    }

    /// The frames at which fingerprints start.
    pub fn starts(&self) -> Starts {
        if self.even { Starts::even(self.step) } else { Starts::uneven(self.step) }
    }

    /// The start of a fingerprint, in seconds.
    fn sec(&self, row: u32) -> f64 {
        self.starts().at(row as usize) as f64 * self.lag
    }

    /// Whole steps that cover a part of a patch, at least two, in frames.
    fn frames(&self, part: f64) -> usize {
        ((self.patch_sec() * part) / (self.lag * self.step as f64)).ceil().max(2.0) as usize * self.step
    }

    /// The fingerprints that start at most `frames` frames from a given one.
    fn around(&self, row: usize, frames: usize, rows: usize) -> std::ops::Range<usize> {
        let starts = self.starts();
        let at = starts.at(row);
        starts.before(at.saturating_sub(frames))..starts.before(at + frames + 1).min(rows)
    }

    /// Similar pairs of fingerprints that hardly overlap in time.
    fn join(&self, rows: &[u8], threads: usize) -> Vec<(u32, u32, u32)> {
        let (starts, near) = (self.starts(), self.frames(0.85));
        let mut pairs = join::join(rows, self.least_bits(), starts.numbers(near) as u32, threads);
        pairs.retain(|&(i, j, _)| starts.at(j as usize) - starts.at(i as usize) >= near);
        pairs
    }

    /// Required shared set bits for `self.similarity` and `self.keep`.
    pub fn least_bits(&self) -> u32 {
        let j = self.similarity.clamp(0.15, 0.98);
        ((2.0 * self.keep as f64 * j) / (1.0 + j)).round().max(1.0) as u32
    }
}

/// Builds 5 adaptive multi-scale time-frequency lenses suited to the signal's sample rate.
pub fn default_lenses(rate: f64, duration_sec: f64) -> Vec<Lens> {
    let nyq = rate * 0.5;
    // Choose base STFT window so a recording yields ~30k-120k fingerprints and matches physical scales.
    let base_win = if rate <= 100.0 {
        // Seismic / physiological / low-rate telemetry (e.g. 20 Hz -> 6.0s window, 12.2s patch)
        (120.0 / rate).clamp(1.5, 10.0)
    } else {
        // Audio / bioacoustics / vibration (e.g. 4000 Hz -> 0.064s window, ~0.8s patch)

        if duration_sec > 7200.0 { 0.12 } else { 0.064 }
    };
    let hop_frac = if rate <= 100.0 { 1.0 / 24.0 } else { 0.25 };
    let make = |label: &str, f0: f64, f1: f64, win_mult: f64| {
        let win_samples = ((base_win * win_mult).min(duration_sec * 0.1) * rate)
            .round()
            .max(16.0);
        let window = win_samples / rate;
        let hop_samples = (win_samples * hop_frac).round().max(1.0);
        let lag = hop_samples / rate;
        Lens {
            label: label.to_string(),
            min_freq: (nyq * f0 * 100.0).round() / 100.0,
            max_freq: (nyq * f1 * 100.0).round() / 100.0,
            window,
            lag,
            step: 5,
            even: false,
            keep: 200,
            similarity: 0.42,
            filter_glitches: true,
        }
    };
    vec![
        make("Broadband Baseline", 0.00, 1.00, 1.00),
        make("Low-Band Long Scale", 0.04, 0.25, 1.65),
        make("Mid-Low Core", 0.15, 0.48, 0.85),
        make("Mid-High Micro", 0.35, 0.75, 0.60),
        make("High-Band Impulsive", 0.55, 0.98, 0.42),
    ]
}

/// A discovered family of repeating signal occurrences.
#[derive(Clone, Debug)]
pub struct MotifFamily {
    pub id: usize,
    pub count: usize,
    pub medoid_sec: f64,
    pub first_sec: f64,
    pub last_sec: f64,
    pub max_jaccard: f64,
    pub mean_xcorr: f64,
    pub median_indiv_snr: f64,
    pub stacked_snr: f64,
    pub snr_gain: f64,
    /// Share of occurrences in `[0.0, 1.0]` that were missed by broadband baseline (populated in tomography).
    pub novel_ratio: f64,
    /// Timestamps of all occurrences in seconds.
    pub timestamps: Vec<f64>,
    /// Noise-normalized, phase-aligned consensus stacked waveform (240 display points).
    pub stack_wave: Vec<f32>,
    /// Up to 8 individual noisy member waveforms aligned to the stack (240 display points each).
    pub member_waves: Vec<Vec<f32>>,
    /// Full-rate stacked snippet for WAV export / audio playback.
    pub stack_audio: Vec<f32>,
    /// Full-rate representative single noisy occurrence for WAV comparison playback.
    pub single_audio: Vec<f32>,
}

/// Point in the 2-D self-similarity recurrence plot.
#[derive(Clone, Copy, Debug)]
pub struct RecurrencePoint {
    pub t1: f64,
    pub t2: f64,
    pub jaccard: f32,
    pub family_id: usize,
}

/// Full output and microsecond/millisecond telemetry of a scan.
#[derive(Clone, Debug)]
pub struct ScanReport {
    pub lens: Lens,
    pub cache_hit: &'static str,
    pub stft_ms: f64,
    pub fingerprint_ms: f64,
    pub join_ms: f64,
    pub cluster_ms: f64,
    pub total_ms: f64,
    pub num_fingerprints: usize,
    pub pairs_considered: u64,
    pub raw_pairs: usize,
    pub glitches_removed: usize,
    pub total_families: usize,
    pub total_events: usize,
    pub timeline_bins: Vec<u32>,
    pub recurrence: Vec<RecurrencePoint>,
    pub families: Vec<MotifFamily>,
}

/// Summary of one lens inside a multi-band tomography sweep.
#[derive(Clone, Debug)]
pub struct LensSummary {
    pub lens: Lens,
    pub elapsed_ms: f64,
    pub num_fingerprints: usize,
    pub raw_pairs: usize,
    pub families: usize,
    pub events: usize,
    pub novel_events: usize,
}

/// Output of blind multi-scale & multi-band tomography.
#[derive(Clone, Debug)]
pub struct TomographyReport {
    pub total_ms: f64,
    pub total_novel_windows: usize,
    pub lenses: Vec<LensSummary>,
    /// Top novel families across all specialized bands that broadband missed.
    pub novel_families: Vec<(String, MotifFamily)>,
}

/// Precomputed STFT power frames + flatline mask for one `(window, lag)` scale.
struct SpecCache {
    key_win_us: u64,
    key_lag_us: u64,
    size: usize,
    bins: usize,
    frames: usize,
    power: Vec<f32>,
    /// Fraction of zero-derivative consecutive samples per frame, to spot dead/clipped sensor dropouts.
    flat_frame: Vec<f32>,
}

struct FpCache {
    id: usize,
    key_win_us: u64,
    key_lag_us: u64,
    key_fmin_mhz: u64,
    key_fmax_mhz: u64,
    starts: Starts,
    keep: usize,
    fp: Vec<u8>,
    flat_row: Vec<bool>,
}

struct ClusteredGroup {
    medoid_frame: u32,
    frames: Vec<u32>,
    max_shared: u32,
}

struct JoinCache {
    fp_id: usize,
    active_rows: usize,
    least: u32,
    glitches: bool,
    join_ms: f64,
    cluster_ms: f64,
    raw_pairs: usize,
    glitches_removed: usize,
    total_events: usize,
    timeline_bins: Vec<u32>,
    groups: Vec<ClusteredGroup>,
}

/// Lightweight group summary for 100 FPS interactive UI updates.
#[derive(Clone, Debug)]
pub struct LiveGroupSummary {
    pub id: usize,
    pub count: usize,
    pub medoid_sec: f64,
    pub first_sec: f64,
    pub last_sec: f64,
    pub max_jaccard: f64,
}

/// Detailed aligned waveforms for the single currently inspected group.
#[derive(Clone, Debug)]
pub struct LiveSelectedGroup {
    pub id: usize,
    pub count: usize,
    pub medoid_sec: f64,
    pub first_sec: f64,
    pub last_sec: f64,
    pub max_jaccard: f64,
    pub mean_xcorr: f64,
    pub indiv_snr: f64,
    pub stacked_snr: f64,
    pub snr_gain: f64,
    pub timestamps: Vec<f64>,
    /// Up to 6 individual occurrences: `(1-based occurrence index, timestamp_sec, aligned_waveform_180pts)`.
    pub tracks: Vec<(usize, f64, Vec<f32>)>,
    /// Consensus averaged waveform across all occurrences (`180` points, peak = 1.0).
    pub stack_wave: Vec<f32>,
    pub stack_audio: Vec<f32>,
    pub single_audio: Vec<f32>,
}

/// Compact report returned in ~1-11 ms for 60-120 FPS interactive scrubbing.
#[derive(Clone, Debug)]
pub struct LiveReport {
    pub cache_hit: &'static str,
    pub join_ms: f64,
    pub total_ms: f64,
    pub active_sec: f64,
    pub num_fingerprints: usize,
    pub pairs_considered: u64,
    pub raw_pairs: usize,
    pub glitches_removed: usize,
    pub total_families: usize,
    pub total_events: usize,
    pub timeline_bins: Vec<u32>,
    pub groups: Vec<LiveGroupSummary>,
    pub selected: Option<LiveSelectedGroup>,
}

/// Stateful in-memory engine enabling 60-120 FPS interactive frequency, threshold, and time scrubbing.
pub struct Engine {
    pub signal: Signal,
    pub threads: usize,
    next_fp_id: std::sync::atomic::AtomicUsize,
    specs: Mutex<Vec<std::sync::Arc<SpecCache>>>,
    fps: Mutex<Vec<std::sync::Arc<FpCache>>>,
    last_join: Mutex<Option<std::sync::Arc<JoinCache>>>,
}

impl Engine {
    pub fn new(signal: Signal, threads: usize) -> Self {
        let threads = if threads == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(8)
        } else {
            threads
        };
        Self {
            signal,
            threads,
            next_fp_id: std::sync::atomic::AtomicUsize::new(1),
            specs: Mutex::new(Vec::new()),
            fps: Mutex::new(Vec::new()),
            last_join: Mutex::new(None),
        }
    }

    fn normalize_lens(&self, mut lens: Lens) -> Lens {
        let nyq = self.signal.nyquist();
        lens.min_freq = lens.min_freq.clamp(0.0, nyq * 0.96);
        lens.max_freq = lens.max_freq.clamp(lens.min_freq + nyq * 0.02, nyq);
        let win_samples = (lens.window * self.signal.rate)
            .round()
            .clamp(8.0, (self.signal.samples.len() / 4).max(8) as f64);
        lens.window = win_samples / self.signal.rate;
        let hop_samples = (lens.lag * self.signal.rate)
            .round()
            .clamp(1.0, (win_samples * 0.5).floor().max(1.0));
        lens.lag = hop_samples / self.signal.rate;
        lens.step = lens.step.max(1);
        lens.keep = lens.keep.clamp(32, 512);
        lens.similarity = lens.similarity.clamp(0.20, 0.95);
        lens
    }

    fn get_or_build_fp(&self, lens: &Lens) -> (std::sync::Arc<FpCache>, &'static str, f64, f64) {
        let key_win_us = (lens.window * 1e6).round() as u64;
        let key_lag_us = (lens.lag * 1e6).round() as u64;
        let key_fmin_mhz = (lens.min_freq * 1e3).round() as u64;
        let key_fmax_mhz = (lens.max_freq * 1e3).round() as u64;

        if let Some(hit) = self
            .fps
            .lock()
            .unwrap()
            .iter()
            .find(|c| {
                c.key_win_us == key_win_us
                    && c.key_lag_us == key_lag_us
                    && c.key_fmin_mhz == key_fmin_mhz
                    && c.key_fmax_mhz == key_fmax_mhz
                    && c.starts == lens.starts()
                    && c.keep == lens.keep
            })
            .cloned()
        {
            return (hit, "fp", 0.0, 0.0);
        }

        let mut cache_hit = "stft";
        let mut stft_ms = 0.0;
        let spec_arc = self
            .specs
            .lock()
            .unwrap()
            .iter()
            .find(|s| s.key_win_us == key_win_us && s.key_lag_us == key_lag_us)
            .cloned();
        let spec = if let Some(s) = spec_arc {
            s
        } else {
            cache_hit = "cold";
            let t_stft = Instant::now();
            let built = std::sync::Arc::new(build_spec(
                &self.signal.samples,
                self.signal.rate,
                lens.window,
                lens.lag,
                key_win_us,
                key_lag_us,
                self.threads,
            ));
            stft_ms = t_stft.elapsed().as_secs_f64() * 1e3;
            let mut guard = self.specs.lock().unwrap();
            if guard.len() >= 10 {
                guard.remove(0);
            }
            guard.push(built.clone());
            built
        };

        let t_fp = Instant::now();
        let (fp, flat_row) = slice_fingerprints(
            &spec,
            self.signal.rate,
            lens.min_freq,
            lens.max_freq,
            lens.starts(),
            lens.keep,
            self.threads,
        );
        let fingerprint_ms = t_fp.elapsed().as_secs_f64() * 1e3;
        let id = self
            .next_fp_id
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let bundle = std::sync::Arc::new(FpCache {
            id,
            key_win_us,
            key_lag_us,
            key_fmin_mhz,
            key_fmax_mhz,
            starts: lens.starts(),
            keep: lens.keep,
            fp,
            flat_row,
        });
        let mut fp_guard = self.fps.lock().unwrap();
        if fp_guard.len() >= 16 {
            fp_guard.remove(0);
        }
        fp_guard.push(bundle.clone());
        (bundle, cache_hit, stft_ms, fingerprint_ms)
    }

    /// Ultra-fast interactive scan (~0.3 ms on group switch, ~3-11 ms on live threshold/band/time drag).
    pub fn scan_live(
        &self,
        lens: Lens,
        max_time_sec: Option<f64>,
        anchor_sec: Option<f64>,
    ) -> LiveReport {
        let t_total = Instant::now();
        let lens = self.normalize_lens(lens);
        let (fp_bundle, mut cache_hit, _, _) = self.get_or_build_fp(&lens);

        let full_rows = fp_bundle.fp.len() / 256;
        let dt_sec = lens.lag * lens.step as f64;
        let dur = self.signal.duration_sec();
        let active_sec = max_time_sec.unwrap_or(dur).clamp(dt_sec * 16.0, dur);
        let active_rows = if max_time_sec.is_some() && active_sec < dur - dt_sec {
            lens.starts().before((active_sec / lens.lag).round() as usize).min(full_rows)
        } else {
            full_rows
        };

        let pairs_considered =
            (active_rows as u64).saturating_mul(active_rows.saturating_sub(1) as u64) / 2;
        if active_rows < 2 {
            return LiveReport {
                cache_hit,
                join_ms: 0.0,
                total_ms: t_total.elapsed().as_secs_f64() * 1e3,
                active_sec,
                num_fingerprints: active_rows,
                pairs_considered,
                raw_pairs: 0,
                glitches_removed: 0,
                total_families: 0,
                total_events: 0,
                timeline_bins: vec![0; 120],
                groups: Vec::new(),
                selected: None,
            };
        }

        let least = lens.least_bits();
        let join_arc = {
            let guard = self.last_join.lock().unwrap();
            guard.as_ref().and_then(|jc| {
                (jc.fp_id == fp_bundle.id
                    && jc.active_rows == active_rows
                    && jc.least == least
                    && jc.glitches == lens.filter_glitches)
                    .then(|| jc.clone())
            })
        };

        let jc = if let Some(hit) = join_arc {
            cache_hit = "join";
            hit
        } else {
            let t_join = Instant::now();
            let raw_list = lens.join(&fp_bundle.fp[..active_rows * 256], self.threads);
            let join_ms = t_join.elapsed().as_secs_f64() * 1e3;
            let raw_pairs = raw_list.len();

            let t_cl = Instant::now();
            let glitch_cap = (lens.keep as u32 * 95) / 100;
            let filtered: Vec<(u32, u32, u32)> = if lens.filter_glitches {
                raw_list
                    .into_iter()
                    .filter(|&(i, j, s)| {
                        s < glitch_cap
                            && !fp_bundle.flat_row[i as usize]
                            && !fp_bundle.flat_row[j as usize]
                    })
                    .collect()
            } else {
                raw_list
            };
            let glitches_removed = raw_pairs.saturating_sub(filtered.len());
            let (groups, timeline_bins, total_events) =
                cluster_groups_fast(dur, &lens, active_rows, &filtered);
            let cluster_ms = t_cl.elapsed().as_secs_f64() * 1e3;

            let built = std::sync::Arc::new(JoinCache {
                fp_id: fp_bundle.id,
                active_rows,
                least,
                glitches: lens.filter_glitches,
                join_ms,
                cluster_ms,
                raw_pairs,
                glitches_removed,
                total_events,
                timeline_bins,
                groups,
            });
            *self.last_join.lock().unwrap() = Some(built.clone());
            built
        };

        let summaries: Vec<LiveGroupSummary> = jc
            .groups
            .iter()
            .take(20)
            .enumerate()
            .map(|(idx, g)| LiveGroupSummary {
                id: idx + 1,
                count: g.frames.len(),
                medoid_sec: lens.sec(g.medoid_frame),
                first_sec: lens.sec(g.frames[0]),
                last_sec: lens.sec(*g.frames.last().unwrap()),
                max_jaccard: g.max_shared as f64
                    / (2 * lens.keep as u32 - g.max_shared).max(1) as f64,
            })
            .collect();

        // Lock onto the same physical group across slider drags via anchor timestamp!
        let chosen_idx = if jc.groups.is_empty() {
            None
        } else if let Some(anchor) = anchor_sec.filter(|&a| a > 0.0) {
            let tol = (lens.patch_sec() * 2.2).max(2.0);
            let mut best_match: Option<(usize, f64)> = None;
            for (idx, g) in jc.groups.iter().take(20).enumerate() {
                let d_med = (lens.sec(g.medoid_frame) - anchor).abs();
                let d_any = g
                    .frames
                    .iter()
                    .map(|&f| (lens.sec(f) - anchor).abs())
                    .fold(d_med, f64::min);
                if d_any <= tol && best_match.is_none_or(|(_, bd)| d_any < bd) {
                    best_match = Some((idx, d_any));
                }
            }
            Some(best_match.map_or(0, |(idx, _)| idx))
        } else {
            Some(0)
        };

        let selected = chosen_idx
            .and_then(|idx| stack_single_group(&self.signal, &lens, idx + 1, &jc.groups[idx]));
        let _ = jc.cluster_ms;

        LiveReport {
            cache_hit,
            join_ms: jc.join_ms,
            total_ms: t_total.elapsed().as_secs_f64() * 1e3,
            active_sec,
            num_fingerprints: active_rows,
            pairs_considered,
            raw_pairs: jc.raw_pairs,
            glitches_removed: jc.glitches_removed,
            total_families: jc.groups.len(),
            total_events: jc.total_events,
            timeline_bins: jc.timeline_bins.clone(),
            groups: summaries,
            selected,
        }
    }

    /// Runs a full scan with automatic STFT and fingerprint caching.
    pub fn scan(&self, lens: Lens) -> ScanReport {
        let t_total = Instant::now();
        let lens = self.normalize_lens(lens);
        let (fp_bundle, cache_hit, stft_ms, fingerprint_ms) = self.get_or_build_fp(&lens);

        let n = fp_bundle.fp.len() / 256;
        let pairs_considered = (n as u64).saturating_mul(n.saturating_sub(1) as u64) / 2;
        if n < 2 {
            return ScanReport {
                lens,
                cache_hit,
                stft_ms,
                fingerprint_ms,
                join_ms: 0.0,
                cluster_ms: 0.0,
                total_ms: t_total.elapsed().as_secs_f64() * 1e3,
                num_fingerprints: n,
                pairs_considered,
                raw_pairs: 0,
                glitches_removed: 0,
                total_families: 0,
                total_events: 0,
                timeline_bins: vec![0; 120],
                recurrence: Vec::new(),
                families: Vec::new(),
            };
        }

        // 3. Fast all-pairs binary similarity join
        let t_join = Instant::now();
        let raw_list = lens.join(&fp_bundle.fp, self.threads);
        let join_ms = t_join.elapsed().as_secs_f64() * 1e3;
        let raw_pairs = raw_list.len();

        // 4. Glitch rejection, peak-picking, medoid clustering & aligned waveform SNR stacking
        let t_cl = Instant::now();
        let glitch_cap = (lens.keep as u32 * 95) / 100;
        let filtered: Vec<(u32, u32, u32)> = if lens.filter_glitches {
            raw_list
                .into_iter()
                .filter(|&(i, j, s)| {
                    s < glitch_cap
                        && !fp_bundle.flat_row[i as usize]
                        && !fp_bundle.flat_row[j as usize]
                })
                .collect()
        } else {
            raw_list
        };
        let glitches_removed = raw_pairs.saturating_sub(filtered.len());

        let (families, recurrence, timeline_bins, total_families, total_events) =
            cluster_and_stack(&self.signal, &lens, n, &filtered);
        let cluster_ms = t_cl.elapsed().as_secs_f64() * 1e3;

        ScanReport {
            lens,
            cache_hit,
            stft_ms,
            fingerprint_ms,
            join_ms,
            cluster_ms,
            total_ms: t_total.elapsed().as_secs_f64() * 1e3,
            num_fingerprints: n,
            pairs_considered,
            raw_pairs,
            glitches_removed,
            total_families,
            total_events,
            timeline_bins,
            recurrence,
            families,
        }
    }

    /// Sweeps 5 complementary time-frequency lenses to uncover signals missed by single-band search.
    pub fn tomography(&self, similarity: f64) -> TomographyReport {
        let t0 = Instant::now();
        let mut lenses = default_lenses(self.signal.rate, self.signal.duration_sec());
        for l in &mut lenses {
            l.similarity = similarity.clamp(0.25, 0.90);
        }

        // Bucket resolution = half of baseline patch duration
        let bucket_sec = (lenses[0].patch_sec() * 0.6).max(0.05);
        let mut baseline_buckets = HashSet::new();
        let mut summaries = Vec::with_capacity(lenses.len());
        let mut all_novel_buckets = HashSet::new();
        let mut novel_families: Vec<(String, MotifFamily)> = Vec::new();

        for (idx, lens) in lenses.into_iter().enumerate() {
            let rep = self.scan(lens.clone());
            let mut novel_events = 0usize;

            if idx == 0 {
                for fam in &rep.families {
                    for &ts in &fam.timestamps {
                        let b = (ts / bucket_sec).round() as i64;
                        for d in -1..=1 {
                            baseline_buckets.insert(b + d);
                        }
                    }
                }
            } else {
                for mut fam in rep.families.clone() {
                    let missed = fam
                        .timestamps
                        .iter()
                        .filter(|&&ts| {
                            !baseline_buckets.contains(&((ts / bucket_sec).round() as i64))
                        })
                        .count();
                    novel_events += missed;
                    for &ts in &fam.timestamps {
                        let b = (ts / bucket_sec).round() as i64;
                        if !baseline_buckets.contains(&b) {
                            all_novel_buckets.insert(b);
                        }
                    }
                    fam.novel_ratio = missed as f64 / fam.count.max(1) as f64;
                    if fam.novel_ratio >= 0.5 && fam.count >= 3 {
                        novel_families.push((lens.label.clone(), fam));
                    }
                }
            }

            summaries.push(LensSummary {
                lens,
                elapsed_ms: rep.total_ms,
                num_fingerprints: rep.num_fingerprints,
                raw_pairs: rep.raw_pairs,
                families: rep.total_families,
                events: rep.total_events,
                novel_events,
            });
        }

        novel_families.sort_by(|a, b| {
            let score_a = (a.1.count as f64) * a.1.snr_gain.max(1.0);
            let score_b = (b.1.count as f64) * b.1.snr_gain.max(1.0);
            score_b.total_cmp(&score_a)
        });
        novel_families.truncate(16);

        TomographyReport {
            total_ms: t0.elapsed().as_secs_f64() * 1e3,
            total_novel_windows: all_novel_buckets.len(),
            lenses: summaries,
            novel_families,
        }
    }
}

fn build_spec(
    x: &[f32],
    rate: f64,
    window: f64,
    lag: f64,
    key_win_us: u64,
    key_lag_us: u64,
    threads: usize,
) -> SpecCache {
    let size = ((rate * window).round() as usize).max(8);
    let hop = (size.saturating_sub((rate * (window - lag)).round() as usize)).max(1);
    let frames = if x.len() < size {
        0
    } else {
        (x.len() - size) / hop + 1
    };
    let bins = size / 2 + 1;
    let turn = std::f64::consts::TAU / size as f64;
    let taper: Vec<f32> = (0..size)
        .map(|n| (0.5 - 0.5 * (turn * n as f64).cos()) as f32)
        .collect();

    // Use radix-2 Cooley-Tukey FFT when padded/large (> 512 samples, e.g. high-rate WAV), or direct paired DFT when small!
    let use_fft = size > 512;
    let fft_n = size.next_power_of_two();
    let fft_bins = fft_n / 2 + 1;

    let (cosine, sine) = if !use_fft {
        let mut c = vec![0f32; bins * bins];
        let mut s = vec![0f32; bins * bins];
        for n in 0..bins {
            for k in 0..bins {
                let angle = turn * ((n * k) % size) as f64;
                c[n * bins + k] = angle.cos() as f32;
                s[n * bins + k] = angle.sin() as f32;
            }
        }
        (c, s)
    } else {
        (Vec::new(), Vec::new())
    };

    let out_bins = if use_fft { fft_bins } else { bins };
    let eff_size = if use_fft { fft_n } else { size };
    let mut power = vec![0f32; frames * out_bins];
    let mut flat_frame = vec![0f32; frames];

    if frames > 0 {
        let chunk = frames.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            let mut p_rest = power.as_mut_slice();
            let mut f_rest = flat_frame.as_mut_slice();
            let mut first = 0usize;
            while !f_rest.is_empty() {
                let take = chunk.min(f_rest.len());
                let (p_part, p_tail) = p_rest.split_at_mut(take * out_bins);
                let (f_part, f_tail) = f_rest.split_at_mut(take);
                p_rest = p_tail;
                f_rest = f_tail;
                let taper = &taper;
                let (cosine, sine) = (&cosine, &sine);
                s.spawn(move || {
                    let mut w = vec![0f32; size];
                    let mut re = vec![0f32; if use_fft { fft_n } else { out_bins }];
                    let mut im = vec![0f32; if use_fft { fft_n } else { out_bins }];
                    for (r, (row, flat_out)) in p_part
                        .chunks_exact_mut(out_bins)
                        .zip(f_part.iter_mut())
                        .enumerate()
                    {
                        let at = (first + r) * hop;
                        let frame = &x[at..at + size];
                        let mut zero_diffs = 0usize;
                        let mut sum = 0.0f32;
                        for n in 0..size {
                            sum += frame[n];
                            if n > 0 && (frame[n] - frame[n - 1]).abs() <= 1e-12 {
                                zero_diffs += 1;
                            }
                        }
                        *flat_out = zero_diffs as f32 / (size.saturating_sub(1).max(1)) as f32;
                        let mean = sum / size as f32;

                        if !use_fft {
                            for n in 0..size {
                                w[n] = (frame[n] - mean) * taper[n];
                            }
                            re.fill(0.0);
                            im.fill(0.0);
                            for n in 0..out_bins {
                                let paired = n != 0 && 2 * n != size;
                                let (even, odd) = if paired {
                                    (w[n] + w[size - n], w[n] - w[size - n])
                                } else {
                                    (w[n], 0.0)
                                };
                                let cs = &cosine[n * out_bins..(n + 1) * out_bins];
                                let sn = &sine[n * out_bins..(n + 1) * out_bins];
                                for k in 0..out_bins {
                                    re[k] += even * cs[k];
                                    im[k] += odd * sn[k];
                                }
                            }
                            for k in 0..out_bins {
                                let mult = if k == 0 || 2 * k == size { 1.0 } else { 2.0 };
                                row[k] = mult * (re[k] * re[k] + im[k] * im[k]);
                            }
                        } else {
                            re.fill(0.0);
                            im.fill(0.0);
                            for n in 0..size {
                                re[n] = (frame[n] - mean) * taper[n];
                            }
                            fft_in_place(&mut re, &mut im);
                            for k in 0..out_bins {
                                let mult = if k == 0 || 2 * k == fft_n { 1.0 } else { 2.0 };
                                row[k] = mult * (re[k] * re[k] + im[k] * im[k]);
                            }
                        }
                    }
                });
                first += take;
            }
        });
    }

    SpecCache {
        key_win_us,
        key_lag_us,
        size: eff_size,
        bins: out_bins,
        frames,
        power,
        flat_frame,
    }
}

/// Iterative radix-2 Cooley-Tukey FFT for high-sample-rate audio windows (> 512 samples).
fn fft_in_place(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let ang = -std::f64::consts::TAU / len as f64;
        let (wlen_r, wlen_i) = (ang.cos() as f32, ang.sin() as f32);
        for start in (0..n).step_by(len) {
            let (mut wr, mut wi) = (1.0f32, 0.0f32);
            for k in 0..half {
                let u_r = re[start + k];
                let u_i = im[start + k];
                let v_r = re[start + k + half] * wr - im[start + k + half] * wi;
                let v_i = re[start + k + half] * wi + im[start + k + half] * wr;
                re[start + k] = u_r + v_r;
                im[start + k] = u_i + v_i;
                re[start + k + half] = u_r - v_r;
                im[start + k + half] = u_i - v_i;
                let next_wr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = next_wr;
            }
        }
        len <<= 1;
    }
}

fn haar_patch(bands: &[f32], start: usize, image: &mut [f32; 1024], scratch: &mut [f32; 1024]) {
    const ROWS: usize = 32;
    const LEN: usize = 32;
    for col in 0..LEN {
        let band = &bands[(start + col) * ROWS..(start + col + 1) * ROWS];
        for row in 0..ROWS {
            image[row * LEN + col] = band[row];
        }
    }
    let peak = image.iter().fold(0f32, |a, &b| a.max(b));
    if peak > 0.0 {
        image.iter_mut().for_each(|v| *v /= peak);
    }
    let (mut h, mut w) = (ROWS, LEN);
    while h > 1 && w > 1 {
        let (hh, hw) = (h / 2, w / 2);
        for rr in 0..hh {
            let top = &image[2 * rr * LEN..2 * rr * LEN + w];
            let bot = &image[(2 * rr + 1) * LEN..(2 * rr + 1) * LEN + w];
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
            image[rr * LEN..rr * LEN + w].copy_from_slice(&scratch[rr * w..(rr + 1) * w]);
        }
        (h, w) = (hh, hw);
    }
    let norm = image
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt() as f32;
    if norm > 0.0 {
        image.iter_mut().for_each(|v| *v /= norm);
    }
}

fn slice_fingerprints(
    spec: &SpecCache,
    rate: f64,
    min_freq: f64,
    max_freq: f64,
    starts: Starts,
    keep: usize,
    threads: usize,
) -> (Vec<u8>, Vec<bool>) {
    let rows = 32usize;
    let length = 32usize;
    if spec.frames < length {
        return (Vec::new(), Vec::new());
    }
    let freqs: Vec<usize> = (0..spec.bins)
        .filter(|&k| {
            let f = k as f64 * rate / spec.size as f64;
            f >= min_freq && f <= max_freq
        })
        .collect();
    if freqs.len() < 2 {
        return (Vec::new(), Vec::new());
    }

    let from = freqs.len();
    let scale = from as f64 / rows as f64;
    let support = scale.max(1.0);
    let resize: Vec<(usize, Vec<f32>)> = (0..rows)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let start = (center - support + 0.5).max(0.0) as usize;
            let end = ((center + support + 0.5) as usize).min(from);
            let raw: Vec<f64> = (start..end)
                .map(|x| (1.0 - ((x as f64 - center + 0.5) / support).abs()).max(0.0))
                .collect();
            let total: f64 = raw.iter().sum::<f64>().max(1e-12);
            (
                freqs[0] + start,
                raw.iter().map(|w| (w / total) as f32).collect(),
            )
        })
        .collect();

    let mut bands = vec![0f32; spec.frames * rows];
    par::rows(&mut bands, rows, threads, |first, out_slice| {
        for (r, out_row) in out_slice.chunks_exact_mut(rows).enumerate() {
            let p_row = &spec.power[(first + r) * spec.bins..(first + r + 1) * spec.bins];
            for (band, (start, weights)) in resize.iter().enumerate() {
                out_row[band] = weights
                    .iter()
                    .zip(&p_row[*start..])
                    .map(|(&a, &b)| a * b)
                    .sum();
            }
        }
    });

    // Pass 1: Compute 2-D Haar ONLY on <= 8,192 strided sample patches (~32 MB max) to estimate MAD background
    let count = starts.count(spec.frames, length);
    let img_size = rows * length; // 1,024
    let stride = (count / 8_192).max(1);
    let sampled: Vec<usize> = (0..count).step_by(stride).collect();
    let sn = sampled.len();
    let mut sample_images = vec![0f32; sn * img_size];
    par::rows(&mut sample_images, img_size, threads, |first, out_imgs| {
        let mut img = [0f32; 1024];
        let mut scratch = [0f32; 1024];
        for (r, dst) in out_imgs.chunks_exact_mut(img_size).enumerate() {
            let row_idx = sampled[first + r];
            haar_patch(&bands, starts.at(row_idx), &mut img, &mut scratch);
            dst.copy_from_slice(&img);
        }
    });

    const GROUP: usize = 32;
    let stats: Vec<(f32, f32)> = par::jobs(
        img_size.div_ceil(GROUP),
        threads,
        || vec![0f32; GROUP * sn],
        |cols, g| {
            let from_c = g * GROUP;
            let width = GROUP.min(img_size - from_c);
            for si in 0..sn {
                let src = &sample_images[si * img_size + from_c..si * img_size + from_c + width];
                for c in 0..width {
                    cols[c * sn + si] = src[c];
                }
            }
            (0..width)
                .map(|c| {
                    let col = &mut cols[c * sn..(c + 1) * sn];
                    let med = quick_median(col);
                    for v in col.iter_mut() {
                        *v = (*v - med).abs();
                    }
                    (med, quick_median(col))
                })
                .collect::<Vec<_>>()
        },
    )
    .into_iter()
    .flatten()
    .collect();
    drop(sample_images);

    // Pass 2: Stream all `count` patches in L1-resident 4 KB stack buffers straight into binary fingerprints!
    let mut out = vec![0u8; count * 256];
    par::rows(&mut out, 256, threads, |first, rows_out| {
        let mut img = [0f32; 1024];
        let mut scratch = [0f32; 1024];
        let mut z = [0f32; 1024];
        let mut order = [0u64; 1024];
        let cut = 1024 - keep.min(1024);
        for (r, row) in rows_out.chunks_exact_mut(256).enumerate() {
            haar_patch(&bands, starts.at(first + r), &mut img, &mut scratch);
            for c in 0..1024 {
                let diff = img[c] - stats[c].0;
                let mad = stats[c].1;
                let zv = if mad > 0.0 {
                    diff / mad
                } else if diff == 0.0 {
                    0.0
                } else {
                    diff.signum() * 1e6
                };
                z[c] = zv;
                order[c] = ((zv.abs().to_bits() as u64) << 32) | c as u64;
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
                row[bit / 8] |= 128 >> (bit % 8);
            }
        }
    });

    let flat_row: Vec<bool> = (0..count)
        .map(|r| {
            let start = starts.at(r);
            let flat_frames = spec.flat_frame[start..start + length]
                .iter()
                .filter(|&&f| f > 0.25)
                .count();
            flat_frames * 4 >= length
        })
        .collect();

    (out, flat_row)
}

fn quick_median(values: &mut [f32]) -> f32 {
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

/// Zero-phase 4th-order Butterworth bandpass filter for short event snippets.
fn bandpass_zero_phase(raw: &[f32], rate: f64, min_freq: f64, max_freq: f64) -> Vec<f32> {
    if raw.len() < 8 {
        return raw.to_vec();
    }
    let mean = raw.iter().map(|&v| v as f64).sum::<f64>() / raw.len() as f64;
    let mut buf: Vec<f64> = raw.iter().map(|&v| v as f64 - mean).collect();
    let nyq = rate * 0.5;

    // High-pass stage (remove DC drift and sub-band microseism/rumble)
    let f_lo = min_freq.max(nyq * 0.015);
    if f_lo > 0.0 && f_lo < nyq * 0.94 {
        let w0 = (std::f64::consts::PI * f_lo / rate).tan();
        let (k1, k2) = (std::f64::consts::SQRT_2 * w0, w0 * w0);
        let a0 = 1.0 + k1 + k2;
        let b = [1.0 / a0, -2.0 / a0, 1.0 / a0];
        let a = [2.0 * (k2 - 1.0) / a0, (1.0 - k1 + k2) / a0];
        biquad_filtfilt(&mut buf, b, a);
    }

    // Low-pass stage
    let f_hi = max_freq.min(nyq * 0.96);
    if f_hi > f_lo && f_hi < nyq * 0.95 {
        let w0 = (std::f64::consts::PI * f_hi / rate).tan();
        let (k1, k2) = (std::f64::consts::SQRT_2 * w0, w0 * w0);
        let a0 = 1.0 + k1 + k2;
        let b = [k2 / a0, 2.0 * k2 / a0, k2 / a0];
        let a = [2.0 * (k2 - 1.0) / a0, (1.0 - k1 + k2) / a0];
        biquad_filtfilt(&mut buf, b, a);
    }

    buf.into_iter().map(|v| v as f32).collect()
}

fn biquad_filtfilt(x: &mut [f64], b: [f64; 3], a: [f64; 2]) {
    let pass = |slice: &mut [f64]| {
        let (mut z1, mut z2) = (0.0, 0.0);
        for v in slice.iter_mut() {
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

/// Finds integer lag in `[-max_shift, max_shift]` maximizing normalized cross-correlation.
fn align_lag(ref_w: &[f32], target_w: &[f32], max_shift: isize) -> (isize, f64) {
    let n = ref_w.len().min(target_w.len());
    let mut best = (0isize, -1.0f64);
    // Coarse-to-fine step when window has thousands of audio samples
    let coarse = (max_shift / 40).max(1);
    let mut best_coarse = 0isize;
    for s in (-max_shift..=max_shift).step_by(coarse as usize) {
        let r = xcorr_at(ref_w, target_w, n, s);
        if r > best.1 {
            best = (s, r);
            best_coarse = s;
        }
    }
    if coarse > 1 {
        let lo = (best_coarse - coarse).max(-max_shift);
        let hi = (best_coarse + coarse).min(max_shift);
        for s in lo..=hi {
            let r = xcorr_at(ref_w, target_w, n, s);
            if r > best.1 {
                best = (s, r);
            }
        }
    }
    best
}

fn xcorr_at(ref_w: &[f32], target_w: &[f32], n: usize, s: isize) -> f64 {
    let (sa, sb, len) = if s >= 0 {
        (0, s as usize, n.saturating_sub(s as usize))
    } else {
        ((-s) as usize, 0, n.saturating_sub((-s) as usize))
    };
    if len < 12 {
        return -1.0;
    }
    // Stride inner dot product if snippet is long audio (> 1024 samples)
    let stride = (len / 512).max(1);
    let (mut num, mut da, mut db) = (0.0f64, 0.0f64, 0.0f64);
    for k in (0..len).step_by(stride) {
        let va = ref_w[sa + k] as f64;
        let vb = target_w[sb + k] as f64;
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

fn resample_display(w: &[f32], points: usize) -> Vec<f32> {
    if w.is_empty() || points == 0 {
        return Vec::new();
    }
    if w.len() <= points {
        return (0..points)
            .map(|i| {
                let pos = (i as f64) * ((w.len() - 1) as f64) / ((points - 1).max(1) as f64);
                let idx = pos as usize;
                let next = (idx + 1).min(w.len() - 1);
                let f = (pos - idx as f64) as f32;
                w[idx] * (1.0 - f) + w[next] * f
            })
            .collect();
    }
    // Min/max envelope preserving downsample for high-frequency audio waveforms
    let chunk = w.len() as f64 / points as f64;
    (0..points)
        .map(|i| {
            let a = (i as f64 * chunk) as usize;
            let b = (((i + 1) as f64 * chunk).ceil() as usize)
                .min(w.len())
                .max(a + 1);
            let mut extreme = 0.0f32;
            for &v in &w[a..b] {
                if v.abs() > extreme.abs() {
                    extreme = v;
                }
            }
            extreme
        })
        .collect()
}

fn cluster_groups_fast(
    full_dur: f64,
    lens: &Lens,
    n: usize,
    pairs: &[(u32, u32, u32)],
) -> (Vec<ClusteredGroup>, Vec<u32>, usize) {
    let mut timeline_bins = vec![0u32; 120];
    if pairs.is_empty() {
        return (Vec::new(), timeline_bins, 0);
    }
    let mut best_s = vec![0u32; n];
    let mut deg = vec![0u32; n];
    for &(i, j, s) in pairs {
        let (iu, ju) = (i as usize, j as usize);
        if iu >= n || ju >= n {
            continue;
        }
        if s > best_s[iu] {
            best_s[iu] = s;
        }
        if s > best_s[ju] {
            best_s[ju] = s;
        }
        deg[iu] += 1;
        deg[ju] += 1;
    }

    let radius = lens.frames(0.65);
    let key = |idx: usize| (best_s[idx], deg[idx], std::cmp::Reverse(idx));
    let mut owner = vec![u32::MAX; n];
    let mut events: Vec<u32> = Vec::new();
    for i in 0..n {
        if best_s[i] == 0 {
            continue;
        }
        if lens.around(i, radius, n).all(|k| k == i || key(i) > key(k)) {
            owner[i] = events.len() as u32;
            events.push(i as u32);
        }
    }
    for i in 0..n {
        if best_s[i] == 0 || owner[i] != u32::MAX {
            continue;
        }
        let mut cur = i;
        loop {
            let next = lens.around(cur, radius, n).max_by_key(|&k| key(k)).unwrap();
            if owner[next] != u32::MAX {
                owner[i] = owner[next];
                break;
            }
            cur = next;
        }
    }

    let mut adj: Vec<HashMap<u32, u32>> = vec![HashMap::new(); events.len()];
    for &(i, j, s) in pairs {
        let (iu, ju) = (i as usize, j as usize);
        if iu >= n || ju >= n {
            continue;
        }
        let (ei, ej) = (owner[iu], owner[ju]);
        if ei != u32::MAX && ej != u32::MAX && ei != ej {
            let e1 = adj[ei as usize].entry(ej).or_insert(0);
            *e1 = (*e1).max(s);
            let e2 = adj[ej as usize].entry(ei).or_insert(0);
            *e2 = (*e2).max(s);
        }
    }

    let mut assigned = vec![false; events.len()];
    let mut order: Vec<usize> = (0..events.len()).collect();
    order.sort_by_key(|&e| std::cmp::Reverse((adj[e].len(), best_s[events[e] as usize])));

    let mut groups = Vec::new();
    for center in order {
        if assigned[center] {
            continue;
        }
        let mut members: Vec<usize> = adj[center]
            .keys()
            .map(|&k| k as usize)
            .filter(|&k| !assigned[k])
            .collect();
        if members.is_empty() {
            continue;
        }
        let max_shared = members
            .iter()
            .filter_map(|m| adj[center].get(&(*m as u32)))
            .copied()
            .max()
            .unwrap_or(0);
        members.push(center);
        for &m in &members {
            assigned[m] = true;
        }
        let mut frames: Vec<u32> = members.into_iter().map(|m| events[m]).collect();
        frames.sort_unstable();
        groups.push(ClusteredGroup {
            medoid_frame: events[center],
            frames,
            max_shared,
        });
    }

    // Rank by waveform coherence * log(repeats) so crisp physical swarms sit at #1 ahead of loose background blobs.
    let score = |g: &ClusteredGroup| {
        let sim = g.max_shared as f64 / lens.keep.max(1) as f64;
        sim.powi(4) * ((g.frames.len() as f64 + 1.0).ln())
    };
    groups.sort_by(|a, b| score(b).total_cmp(&score(a)));

    let dur = full_dur.max(1e-6);
    let mut total_events = 0usize;
    for g in &groups {
        total_events += g.frames.len();
        for &f in &g.frames {
            let t = lens.sec(f);
            let bin = ((t / dur) * 120.0).floor().clamp(0.0, 119.0) as usize;
            timeline_bins[bin] += 1;
        }
    }

    (groups, timeline_bins, total_events)
}

fn stack_single_group(
    signal: &Signal,
    lens: &Lens,
    id: usize,
    g: &ClusteredGroup,
) -> Option<LiveSelectedGroup> {
    let patch_samp =
        ((lens.patch_sec() * 1.15 * signal.rate).round() as usize).clamp(48, signal.samples.len());
    let pre_samp = (patch_samp / 3).max(16);
    let pad = 64usize;
    let max_shift = ((lens.patch_sec() * 0.22 * signal.rate).round() as isize).max(4);

    let extract_snippet = |frame_idx: u32| -> Option<(Vec<f32>, f64)> {
        let center_samp = (lens.sec(frame_idx) * signal.rate).round() as usize;
        let win_start = center_samp.saturating_sub(patch_samp / 6);
        if win_start + patch_samp >= signal.samples.len() {
            return None;
        }
        let raw_lo = win_start.saturating_sub(pre_samp + pad);
        let raw_hi = (win_start + patch_samp + pad).min(signal.samples.len());
        let filt = bandpass_zero_phase(
            &signal.samples[raw_lo..raw_hi],
            signal.rate,
            lens.min_freq,
            lens.max_freq,
        );
        let offset = win_start - raw_lo;
        let pre_offset = win_start.saturating_sub(pre_samp) - raw_lo;
        let pre_slice = &filt[pre_offset..offset];
        let noise_rms = if pre_slice.len() >= 8 {
            (pre_slice.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / pre_slice.len() as f64)
                .sqrt()
                .max(1e-7)
        } else {
            1.0
        };
        Some((filt[offset..offset + patch_samp].to_vec(), noise_rms))
    };

    let (ref_wave, ref_noise) = extract_snippet(g.medoid_frame)?;
    let mut stack = vec![0.0f64; patch_samp];
    let mut used = 0usize;
    let mut indiv_snrs = Vec::new();
    let mut xcorrs = Vec::new();
    let mut candidates: Vec<(f64, usize, f64, Vec<f32>)> = Vec::new(); // (xcorr, occ_num, ts_sec, aligned_norm)
    let mut single_audio: Vec<f32> = ref_wave
        .iter()
        .map(|&v| (v as f64 / ref_noise) as f32)
        .collect();

    let stride = (g.frames.len() / 64).max(1);
    for (step_i, (orig_idx, &frame)) in g.frames.iter().enumerate().step_by(stride).enumerate() {
        let Some((w, noise_rms)) = extract_snippet(frame) else {
            continue;
        };
        let peak = w.iter().map(|&v| v.abs() as f64).fold(0.0, f64::max);
        indiv_snrs.push(peak / noise_rms);

        let (lag, xc) = if frame == g.medoid_frame {
            (0, 1.0)
        } else {
            align_lag(&ref_wave, &w, max_shift)
        };
        if frame != g.medoid_frame {
            xcorrs.push(xc.max(0.0));
        }

        let mut aligned = vec![0.0f32; patch_samp];
        for k in 0..patch_samp {
            let src = k as isize + lag;
            if src >= 0 && (src as usize) < patch_samp {
                let v_norm = (w[src as usize] as f64) / noise_rms;
                stack[k] += v_norm;
                aligned[k] = v_norm as f32;
            }
        }
        if step_i == 1 {
            single_audio = aligned.clone();
        }
        candidates.push((xc, orig_idx + 1, lens.sec(frame), aligned));
        used += 1;
    }
    if used == 0 {
        return None;
    }
    for v in &mut stack {
        *v /= used as f64;
    }

    let noise_tail = (patch_samp / 8).max(8);
    let stack_noise = (stack[..noise_tail].iter().map(|v| v * v).sum::<f64>() / noise_tail as f64)
        .sqrt()
        .max(1e-6);
    let stack_peak = stack.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let stacked_snr = stack_peak / stack_noise;

    indiv_snrs.sort_by(f64::total_cmp);
    let median_indiv_snr = indiv_snrs
        .get(indiv_snrs.len() / 2)
        .copied()
        .unwrap_or(1.0)
        .max(0.1);
    let snr_gain = (stacked_snr / median_indiv_snr).max(1.0);
    let mean_xcorr = if xcorrs.is_empty() {
        1.0
    } else {
        xcorrs.iter().sum::<f64>() / xcorrs.len() as f64
    };

    // Pick up to 6 clean representative occurrences spread across time, each peak-normalized so shape comparison is effortless
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let pool_len = candidates.len().min(18).max(candidates.len().min(6));
    let mut pool: Vec<_> = candidates.into_iter().take(pool_len).collect();
    pool.sort_by(|a, b| a.2.total_cmp(&b.2)); // chronological
    let pick_count = pool.len().min(6);
    let mut tracks = Vec::with_capacity(pick_count);
    for p in 0..pick_count {
        let idx = if pick_count <= 1 {
            0
        } else {
            p * (pool.len() - 1) / (pick_count - 1)
        };
        let (_, occ_num, ts, ref w) = pool[idx];
        let disp = resample_display(w, 180);
        let pk = disp
            .iter()
            .map(|v| v.abs())
            .fold(0.0f32, f32::max)
            .max(1e-6);
        let norm_disp: Vec<f32> = disp.into_iter().map(|v| v / pk).collect();
        tracks.push((occ_num, ts, norm_disp));
    }

    let scale = stack_peak.max(1e-6) as f32;
    let stack_f32: Vec<f32> = stack.iter().map(|&v| v as f32).collect();
    let stack_wave: Vec<f32> = resample_display(&stack_f32, 180)
        .into_iter()
        .map(|v| v / scale)
        .collect();
    let timestamps: Vec<f64> = g.frames.iter().map(|&f| lens.sec(f)).collect();
    let max_jaccard = g.max_shared as f64 / (2 * lens.keep as u32 - g.max_shared).max(1) as f64;

    Some(LiveSelectedGroup {
        id,
        count: g.frames.len(),
        medoid_sec: lens.sec(g.medoid_frame),
        first_sec: timestamps[0],
        last_sec: *timestamps.last().unwrap(),
        max_jaccard,
        mean_xcorr,
        indiv_snr: median_indiv_snr,
        stacked_snr,
        snr_gain,
        timestamps,
        tracks,
        stack_wave,
        stack_audio: stack_f32,
        single_audio,
    })
}

fn cluster_and_stack(
    signal: &Signal,
    lens: &Lens,
    n: usize,
    pairs: &[(u32, u32, u32)],
) -> (
    Vec<MotifFamily>,
    Vec<RecurrencePoint>,
    Vec<u32>,
    usize,
    usize,
) {
    let mut timeline_bins = vec![0u32; 120];
    if pairs.is_empty() {
        return (Vec::new(), Vec::new(), timeline_bins, 0, 0);
    }

    let mut best_s = vec![0u32; n];
    let mut deg = vec![0u32; n];
    for &(i, j, s) in pairs {
        let (iu, ju) = (i as usize, j as usize);
        if s > best_s[iu] {
            best_s[iu] = s;
        }
        if s > best_s[ju] {
            best_s[ju] = s;
        }
        deg[iu] += 1;
        deg[ju] += 1;
    }

    // 1. Non-maximum suppression along time to collapse sliding-window ridges into discrete event peaks
    let radius = lens.frames(0.65);
    let key = |idx: usize| (best_s[idx], deg[idx], std::cmp::Reverse(idx));
    let mut owner = vec![u32::MAX; n];
    let mut events: Vec<u32> = Vec::new();
    for i in 0..n {
        if best_s[i] == 0 {
            continue;
        }
        if lens.around(i, radius, n).all(|k| k == i || key(i) > key(k)) {
            owner[i] = events.len() as u32;
            events.push(i as u32);
        }
    }
    for i in 0..n {
        if best_s[i] == 0 || owner[i] != u32::MAX {
            continue;
        }
        let mut cur = i;
        loop {
            let next = lens.around(cur, radius, n).max_by_key(|&k| key(k)).unwrap();
            if owner[next] != u32::MAX {
                owner[i] = owner[next];
                break;
            }
            cur = next;
        }
    }

    // 2. Event-level weighted graph + medoid star clustering (prevents single-linkage drift!)
    let mut adj: Vec<HashMap<u32, u32>> = vec![HashMap::new(); events.len()];
    for &(i, j, s) in pairs {
        let (ei, ej) = (owner[i as usize], owner[j as usize]);
        if ei != u32::MAX && ej != u32::MAX && ei != ej {
            let e1 = adj[ei as usize].entry(ej).or_insert(0);
            *e1 = (*e1).max(s);
            let e2 = adj[ej as usize].entry(ei).or_insert(0);
            *e2 = (*e2).max(s);
        }
    }

    let mut assigned = vec![false; events.len()];
    let mut event_family = vec![usize::MAX; events.len()];
    let mut order: Vec<usize> = (0..events.len()).collect();
    order.sort_by_key(|&e| std::cmp::Reverse((adj[e].len(), best_s[events[e] as usize])));

    struct RawFam {
        medoid_ev: usize,
        member_evs: Vec<usize>,
        max_shared: u32,
    }
    let mut raw_fams = Vec::new();
    for center in order {
        if assigned[center] {
            continue;
        }
        let mut members: Vec<usize> = adj[center]
            .keys()
            .map(|&k| k as usize)
            .filter(|&k| !assigned[k])
            .collect();
        if members.is_empty() {
            continue;
        }
        let max_shared = members
            .iter()
            .filter_map(|m| adj[center].get(&(*m as u32)))
            .copied()
            .max()
            .unwrap_or(0);
        members.push(center);
        for &m in &members {
            assigned[m] = true;
        }
        members.sort_by_key(|&m| events[m]);
        raw_fams.push(RawFam {
            medoid_ev: center,
            member_evs: members,
            max_shared,
        });
    }
    raw_fams.sort_by(|a, b| {
        b.member_evs
            .len()
            .cmp(&a.member_evs.len())
            .then(b.max_shared.cmp(&a.max_shared))
    });

    let dur = signal.duration_sec().max(1e-6);
    let mut total_events = 0usize;
    for (fid, rf) in raw_fams.iter().enumerate() {
        total_events += rf.member_evs.len();
        for &ev in &rf.member_evs {
            event_family[ev] = fid + 1;
            let t = lens.sec(events[ev]);
            let bin = ((t / dur) * 120.0).floor().clamp(0.0, 119.0) as usize;
            timeline_bins[bin] += 1;
        }
    }

    // 3. Downsample recurrence points for 60 FPS canvas rendering (deduplicated at event-pair level)
    let mut seen_ep = HashSet::new();
    let mut all_rec = Vec::new();
    for &(i, j, s) in pairs {
        let (ei, ej) = (owner[i as usize], owner[j as usize]);
        if ei == u32::MAX || ej == u32::MAX || ei == ej {
            continue;
        }
        let (a, b) = (ei.min(ej), ei.max(ej));
        if seen_ep.insert((a, b)) {
            let fam_id = if event_family[a as usize] == event_family[b as usize]
                && event_family[a as usize] != usize::MAX
            {
                event_family[a as usize]
            } else {
                0
            };
            let jac = s as f32 / (2 * lens.keep as u32 - s).max(1) as f32;
            all_rec.push(RecurrencePoint {
                t1: lens.sec(events[a as usize]),
                t2: lens.sec(events[b as usize]),
                jaccard: jac,
                family_id: fam_id,
            });
        }
    }
    let rec_stride = (all_rec.len() / 3500).max(1);
    let recurrence: Vec<RecurrencePoint> = all_rec.into_iter().step_by(rec_stride).collect();

    // 4. Phase-aligned bandpass waveform stacking for top 24 motif families
    let patch_samp =
        ((lens.patch_sec() * 1.15 * signal.rate).round() as usize).clamp(48, signal.samples.len());
    let pre_samp = (patch_samp / 3).max(16);
    let pad = 64usize;
    let max_shift = ((lens.patch_sec() * 0.22 * signal.rate).round() as isize).max(4);

    let extract_snippet = |frame_idx: u32| -> Option<(Vec<f32>, f64)> {
        let center_samp = (lens.sec(frame_idx) * signal.rate).round() as usize;
        let win_start = center_samp.saturating_sub(patch_samp / 6);
        if win_start + patch_samp >= signal.samples.len() {
            return None;
        }
        let raw_lo = win_start.saturating_sub(pre_samp + pad);
        let raw_hi = (win_start + patch_samp + pad).min(signal.samples.len());
        let filt = bandpass_zero_phase(
            &signal.samples[raw_lo..raw_hi],
            signal.rate,
            lens.min_freq,
            lens.max_freq,
        );
        let offset = win_start - raw_lo;
        let pre_offset = win_start.saturating_sub(pre_samp) - raw_lo;
        let pre_slice = &filt[pre_offset..offset];
        let noise_rms = if pre_slice.len() >= 8 {
            (pre_slice.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / pre_slice.len() as f64)
                .sqrt()
                .max(1e-7)
        } else {
            1.0
        };
        let event_slice = filt[offset..offset + patch_samp].to_vec();
        Some((event_slice, noise_rms))
    };

    let mut families = Vec::new();
    for (idx, rf) in raw_fams.iter().take(24).enumerate() {
        let timestamps: Vec<f64> = rf
            .member_evs
            .iter()
            .map(|&e| lens.sec(events[e]))
            .collect();
        let medoid_frame = events[rf.medoid_ev];
        let max_jaccard =
            rf.max_shared as f64 / (2 * lens.keep as u32 - rf.max_shared).max(1) as f64;

        let Some((ref_wave, ref_noise)) = extract_snippet(medoid_frame) else {
            continue;
        };
        let ref_norm: Vec<f32> = ref_wave
            .iter()
            .map(|&v| (v as f64 / ref_noise) as f32)
            .collect();

        let mut stack = vec![0.0f64; patch_samp];
        let mut used = 0usize;
        let mut indiv_snrs = Vec::new();
        let mut xcorrs = Vec::new();
        let mut member_waves = Vec::new();
        let mut single_audio = ref_norm.clone();

        // Cap waveform stacking at 64 evenly spaced occurrences so massive clusters stack in <0.5 ms
        let stack_stride = (rf.member_evs.len() / 64).max(1);
        for (m_i, &ev) in rf.member_evs.iter().step_by(stack_stride).enumerate() {
            let Some((w, noise_rms)) = extract_snippet(events[ev]) else {
                continue;
            };
            let peak = w.iter().map(|&v| v.abs() as f64).fold(0.0, f64::max);
            indiv_snrs.push(peak / noise_rms);

            let (lag, xc) = if events[ev] == medoid_frame {
                (0, 1.0)
            } else {
                align_lag(&ref_wave, &w, max_shift)
            };
            if events[ev] != medoid_frame {
                xcorrs.push(xc.max(0.0));
            }
            let mut aligned = vec![0.0f32; patch_samp];
            for k in 0..patch_samp {
                let src = k as isize + lag;
                if src >= 0 && (src as usize) < patch_samp {
                    let v_norm = (w[src as usize] as f64) / noise_rms;
                    stack[k] += v_norm;
                    aligned[k] = v_norm as f32;
                }
            }
            if m_i == 1 {
                single_audio = aligned.clone();
            }
            if member_waves.len() < 8 {
                member_waves.push(resample_display(&aligned, 240));
            }
            used += 1;
        }

        if used == 0 {
            continue;
        }
        for v in &mut stack {
            *v /= used as f64;
        }
        let noise_tail = (patch_samp / 8).max(8);
        let stack_noise = (stack[..noise_tail].iter().map(|v| v * v).sum::<f64>()
            / noise_tail as f64)
            .sqrt()
            .max(1e-6);
        let stack_peak = stack.iter().map(|v| v.abs()).fold(0.0, f64::max);
        let stacked_snr = stack_peak / stack_noise;

        indiv_snrs.sort_by(f64::total_cmp);
        let median_indiv_snr = indiv_snrs
            .get(indiv_snrs.len() / 2)
            .copied()
            .unwrap_or(1.0)
            .max(0.1);
        let snr_gain = (stacked_snr / median_indiv_snr).max(1.0);
        let mean_xcorr = if xcorrs.is_empty() {
            1.0
        } else {
            xcorrs.iter().sum::<f64>() / xcorrs.len() as f64
        };

        // Normalize visual display scale so stack peak = 1.0 and member traces share the exact same scale
        let scale = stack_peak.max(1e-6) as f32;
        let stack_f32: Vec<f32> = stack.iter().map(|&v| v as f32).collect();
        let stack_wave: Vec<f32> = resample_display(&stack_f32, 240)
            .into_iter()
            .map(|v| v / scale)
            .collect();
        for mw in &mut member_waves {
            for v in mw.iter_mut() {
                *v = (*v / scale).clamp(-2.2, 2.2);
            }
        }

        families.push(MotifFamily {
            id: idx + 1,
            count: rf.member_evs.len(),
            medoid_sec: lens.sec(medoid_frame),
            first_sec: timestamps[0],
            last_sec: *timestamps.last().unwrap(),
            max_jaccard,
            mean_xcorr,
            median_indiv_snr,
            stacked_snr,
            snr_gain,
            novel_ratio: 0.0,
            timestamps,
            stack_wave,
            member_waves,
            stack_audio: stack_f32,
            single_audio,
        });
    }

    (
        families,
        recurrence,
        timeline_bins,
        raw_fams.len(),
        total_events,
    )
}

/// Runs the CLI `fastscan discover <IN.sac|IN.wav> [OUT_DIR] [SIMILARITY] [THREADS]` command.
pub fn run_cli(path: &str, out_dir: Option<&str>, similarity: f64, threads: usize) {
    let signal = read_signal(path).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    });
    println!(
        "Loaded {}: {} samples at {:.1} Hz ({:.2} hours, Nyquist {:.1} Hz)",
        signal.name,
        signal.samples.len(),
        signal.rate,
        signal.duration_sec() / 3600.0,
        signal.nyquist()
    );

    let engine = Engine::new(signal, threads);
    let tomo = engine.tomography(similarity);

    println!(
        "\n5-Lens Multi-Scale Tomography finished in {:.1} ms ({:.0}x real-time):",
        tomo.total_ms,
        (engine.signal.duration_sec() * 1e3) / tomo.total_ms.max(0.01)
    );
    println!(
        "  {:<22} {:>15} {:>8} {:>8} {:>9} {:>8} {:>10} {:>8}",
        "Lens", "Band (Hz)", "Patch", "Rows", "Pairs", "Families", "Events", "New*"
    );
    for (idx, l) in tomo.lenses.iter().enumerate() {
        let new_str = if idx == 0 {
            "-".to_string()
        } else {
            format!("+{}", l.novel_events)
        };
        println!(
            "  {:<22} {:>6.1}..{:<7.1} {:>7.2}s {:>8} {:>9} {:>8} {:>10} {:>8}  ({:.1} ms)",
            l.lens.label,
            l.lens.min_freq,
            l.lens.max_freq,
            l.lens.patch_sec(),
            l.num_fingerprints,
            l.raw_pairs,
            l.families,
            l.events,
            new_str,
            l.elapsed_ms
        );
    }
    println!(
        "  *New = repeating event occurrences missed by Broadband Baseline ({} distinct novel time windows uncovered).",
        tomo.total_novel_windows
    );

    if !tomo.novel_families.is_empty() {
        println!(
            "\nTop Hidden Repeating Signal Families (SNR-boosted by blind waveform stacking):"
        );
        for (band, fam) in tomo.novel_families.iter().take(8) {
            println!(
                "  [{:<19}] {:>4} repeats | {:>6.2}h..{:<6.2}h | indiv SNR {:>4.1}x -> stacked {:>5.1}x ({:>4.1}x gain) | J_max={:.2}",
                band,
                fam.count,
                fam.first_sec / 3600.0,
                fam.last_sec / 3600.0,
                fam.median_indiv_snr,
                fam.stacked_snr,
                fam.snr_gain,
                fam.max_jaccard
            );
        }
    }

    if let Some(dir) = out_dir {
        std::fs::create_dir_all(dir).expect("create output directory");
        let tsv_path = format!("{dir}/families.tsv");
        let mut f = std::fs::File::create(&tsv_path).expect("create families.tsv");
        writeln!(f, "band\tfamily_id\trepeats\tfirst_sec\tlast_sec\tindiv_snr\tstacked_snr\tsnr_gain\tnovel_ratio").unwrap();
        let audify_rate = if engine.signal.rate < 200.0 {
            engine.signal.rate * 60.0
        } else {
            engine.signal.rate
        };
        for (idx, (band, fam)) in tomo.novel_families.iter().enumerate() {
            writeln!(
                f,
                "{}\t{}\t{}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}",
                band,
                fam.id,
                fam.count,
                fam.first_sec,
                fam.last_sec,
                fam.median_indiv_snr,
                fam.stacked_snr,
                fam.snr_gain,
                fam.novel_ratio
            )
            .unwrap();
            if idx < 5 {
                let wav = encode_wav_bytes(&fam.stack_audio, audify_rate, 3);
                std::fs::write(format!("{dir}/family_{}_stack.wav", idx + 1), wav)
                    .expect("write stacked wav");
            }
        }
        println!("\nWrote catalog to {tsv_path} and stacked consensus WAV templates to {dir}/");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_and_stacks_buried_chirps_in_wav() {
        let rate = 1000u32;
        let secs = 60usize;
        let n = rate as usize * secs;
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut samples = Vec::with_capacity(n);
        for _ in 0..n {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((rng >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
            samples.push(u * 0.4);
        }
        // Plant 6 repeating FM chirps (180 -> 360 Hz over 0.35s) at known seconds
        let times = [5.0, 14.0, 23.0, 34.0, 44.0, 53.0];
        let chirp_len = 350usize;
        for &t in &times {
            let start = (t * rate as f64) as usize;
            for k in 0..chirp_len {
                let p = k as f64 / rate as f64;
                let phase = std::f64::consts::TAU * (180.0 * p + 250.0 * p * p);
                let env = (std::f64::consts::PI * k as f64 / chirp_len as f64).sin();
                samples[start + k] += (phase.sin() * env * 0.55) as f32;
            }
        }
        // Round-trip through WAV encoder & parser
        let wav_bytes = encode_wav_bytes(&samples, rate as f64, 1);
        let (parsed_rate, parsed_samples) = parse_wav(&wav_bytes).expect("valid wav");
        assert_eq!(parsed_rate, 16_000.0); // auto-upsampled below 16k
        assert!(!parsed_samples.is_empty());

        let sig = Signal {
            name: "synthetic.wav".to_string(),
            rate: rate as f64,
            envelope: compute_envelope(&samples, 120),
            samples,
        };
        let engine = Engine::new(sig, 4);
        let lens = Lens {
            label: "Chirp Band".to_string(),
            min_freq: 120.0,
            max_freq: 420.0,
            window: 0.064,
            lag: 0.016,
            step: 3,
            even: false,
            keep: 200,
            similarity: 0.38,
            filter_glitches: true,
        };
        // Rows at uneven gaps must still be put at the right times.
        for even in [true, false] {
            let lens = Lens { even, ..lens.clone() };
            let rep = engine.scan(lens.clone());
            let near = |sec: f64| times.iter().any(|&t| sec > t - lens.patch_sec() && sec < t + 0.35);
            assert!(rep.families[0].count >= 5 && rep.families[0].timestamps.iter().all(|&sec| near(sec)), "{:?}", rep.families[0].timestamps);
            let live = engine.scan_live(lens.clone(), Some(40.0), None);
            assert!(live.groups[0].count >= 3 && live.groups[0].last_sec < 40.0);
        }
        let rep = engine.scan(lens);
        assert!(
            !rep.families.is_empty(),
            "expected at least one repeating chirp family"
        );
        assert!(
            rep.families[0].count >= 5,
            "expected >=5 of 6 planted chirps, got {}",
            rep.families[0].count
        );
        assert!(
            rep.families[0].snr_gain > 1.3,
            "stacking must improve SNR, got {}",
            rep.families[0].snr_gain
        );
    }
}
