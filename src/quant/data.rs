//! Multi-asset Zero-Survivorship Derivatives (`FSQUANT2`) & 1-Minute Intrabar (`FSQ1MIN1`) Dataset Loader.
//!
//! `FSQUANT2` (`universe36_5m_derivs.qbin`):
//! - 36 Binance USD-M Perpetuals across 2020-01..2026-11 (`727,488` 5m bars = `26.19M` slots),
//!   including delisted contracts (`XMRUSDT`, `EOSUSDT`, `FTMUSDT`) and `-95%+` collapses.
//! - Columns per asset:
//!   `active (u8)`, `open, high, low, close, volume, quote_vol, trades, taker_buy_vol`,
//!   `premium_close` (5m Perp-vs-Spot Basis), `funding_rate` (realized 8h/4h settlement rate),
//!   `open_interest_usd` (5m USD OI), `top_ls_ratio` (5m Top-Trader Long/Short ratio).
//!
//! `FSQ1MIN1` (`core8_1m_klines.qbin`):
//! - 8 core liquid perpetuals x `2,059,200` 1m bars (`16.47M` 1-minute bars, 2023-01..2026-11)
//!   powering both 1m high-resolution `fastscan` microstructure fingerprints and exact 1m intrabar
//!   passive Maker limit-order fill & adverse-selection simulation.

use std::path::Path;

pub const DEFAULT_SYMBOLS: [&str; 8] = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "AVAXUSDT",
];

#[derive(Clone)]
pub struct AssetSeries {
    pub symbol: String,
    pub first_idx: usize,
    pub last_idx: usize,
    pub active: Vec<u8>,
    pub open: Vec<f32>,
    pub high: Vec<f32>,
    pub low: Vec<f32>,
    pub close: Vec<f32>,
    pub volume: Vec<f32>,
    pub quote_vol: Vec<f32>,
    pub trades: Vec<f32>,
    pub taker_buy_vol: Vec<f32>,
    /// 5m Perp-vs-Spot impact basis `(Perp - Spot) / Spot`.
    pub premium_close: Vec<f32>,
    /// Realized funding rate on settlement bars (`00:00, 08:00, 16:00 UTC`), `0.0` otherwise.
    pub funding_rate: Vec<f32>,
    /// 5m USD Open Interest (`0.0` when unavailable).
    pub open_interest_usd: Vec<f32>,
    /// 5m Top-Trader Long/Short ratio (`0.0` when unavailable).
    pub top_ls_ratio: Vec<f32>,
}

impl AssetSeries {
    #[inline(always)]
    pub fn is_active(&self, t: usize) -> bool {
        t < self.active.len() && self.active[t] != 0
    }

    pub fn is_delisted(&self, total_bars: usize) -> bool {
        self.last_idx + 288 < total_bars
    }
}

#[derive(Clone)]
pub struct OneMinAsset {
    pub symbol: String,
    pub open: Vec<f32>,
    pub high: Vec<f32>,
    pub low: Vec<f32>,
    pub close: Vec<f32>,
    pub quote_vol: Vec<f32>,
    pub taker_ofi: Vec<f32>,
}

#[derive(Clone)]
pub struct OneMinStore {
    pub start_ts_sec: i64,
    pub num_bars: usize,
    pub assets: Vec<OneMinAsset>,
}

impl OneMinStore {
    /// Maps a Unix timestamp (seconds) to its 1-minute bar index if within `[start_ts_sec .. end]`.
    #[inline(always)]
    pub fn idx_of_ts(&self, ts_sec: i64) -> Option<usize> {
        if ts_sec < self.start_ts_sec {
            return None;
        }
        let idx = ((ts_sec - self.start_ts_sec) / 60) as usize;
        (idx < self.num_bars).then_some(idx)
    }

    pub fn read_q1m(path: &Path) -> Result<Self, String> {
        let bytes =
            std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        if bytes.len() < 24 || &bytes[0..8] != b"FSQ1MIN1" {
            return Err(format!("{}: invalid FSQ1MIN1 header", path.display()));
        }
        let num_symbols = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let num_bars = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let start_ts_sec = i64::from_le_bytes(bytes[16..24].try_into().unwrap());
        let col_bytes = num_bars * 4;
        let expected = 24 + num_symbols * 16 + num_symbols * 6 * col_bytes;
        if bytes.len() != expected {
            return Err(format!(
                "{}: size mismatch (got {}, expected {})",
                path.display(),
                bytes.len(),
                expected
            ));
        }

        let mut pos = 24usize;
        let mut symbols = Vec::with_capacity(num_symbols);
        for _ in 0..num_symbols {
            let raw = &bytes[pos..pos + 16];
            let end = raw.iter().position(|&b| b == 0).unwrap_or(16);
            symbols.push(String::from_utf8_lossy(&raw[..end]).into_owned());
            pos += 16;
        }

        let read_f32_vec = |start: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; num_bars];
            let src = &bytes[start..start + col_bytes];
            for (i, chunk) in src.chunks_exact(4).enumerate() {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                out[i] = if v.is_finite() { v } else { 0.0 };
            }
            out
        };

        let mut assets = Vec::with_capacity(num_symbols);
        for sym in symbols {
            let open = read_f32_vec(pos);
            pos += col_bytes;
            let high = read_f32_vec(pos);
            pos += col_bytes;
            let low = read_f32_vec(pos);
            pos += col_bytes;
            let close = read_f32_vec(pos);
            pos += col_bytes;
            let quote_vol = read_f32_vec(pos);
            pos += col_bytes;
            let taker_ofi = read_f32_vec(pos);
            pos += col_bytes;
            assets.push(OneMinAsset {
                symbol: sym,
                open,
                high,
                low,
                close,
                quote_vol,
                taker_ofi,
            });
        }
        Ok(Self {
            start_ts_sec,
            num_bars,
            assets,
        })
    }
}

#[derive(Clone)]
pub struct MarketUniverse {
    pub symbols: Vec<String>,
    pub timestamps_sec: Vec<i64>,
    pub step_sec: u32,
    pub assets: Vec<AssetSeries>,
    pub one_min: Option<std::sync::Arc<OneMinStore>>,
}

impl MarketUniverse {
    pub fn num_assets(&self) -> usize {
        self.assets.len()
    }

    pub fn num_bars(&self) -> usize {
        self.timestamps_sec.len()
    }

    pub fn total_active_5m_bars(&self) -> usize {
        self.assets
            .iter()
            .map(|a| a.active.iter().filter(|&&x| x != 0).count())
            .sum()
    }

    pub fn total_1m_bars(&self) -> usize {
        self.one_min
            .as_ref()
            .map_or(0, |m| m.num_bars * m.assets.len())
    }

    /// Loads `universe36_5m_derivs.qbin` (+ optional `core8_1m_klines.qbin`) from `cache_dir`,
    /// falling back to `crypto_perps_5m.qbin` (`FSQUANT1`) if only v1 cache exists.
    pub fn load_or_fetch(cache_dir: &Path) -> Result<Self, String> {
        if cache_dir.is_file() {
            let head = std::fs::read(cache_dir)
                .map_err(|e| format!("read {}: {e}", cache_dir.display()))?;
            if head.starts_with(b"FSQUANT2") {
                return Self::parse_qbin2(&head, cache_dir.parent());
            } else {
                return Self::parse_qbin1(&head);
            }
        }

        let qbin2 = cache_dir.join("universe36_5m_derivs.qbin");
        if qbin2.exists() {
            let bytes =
                std::fs::read(&qbin2).map_err(|e| format!("read {}: {e}", qbin2.display()))?;
            return Self::parse_qbin2(&bytes, Some(cache_dir));
        }

        let qbin1 = cache_dir.join("crypto_perps_5m.qbin");
        if qbin1.exists() {
            let bytes =
                std::fs::read(&qbin1).map_err(|e| format!("read {}: {e}", qbin1.display()))?;
            return Self::parse_qbin1(&bytes);
        }

        Err(format!(
            "no FSQUANT2/FSQUANT1 binary dataset found in {}",
            cache_dir.display()
        ))
    }

    fn parse_qbin2(bytes: &[u8], dir: Option<&Path>) -> Result<Self, String> {
        if bytes.len() < 24 || &bytes[0..8] != b"FSQUANT2" {
            return Err("invalid FSQUANT2 magic".to_string());
        }
        let u32_at = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        let num_symbols = u32_at(8) as usize;
        let num_bars = u32_at(12) as usize;
        let step_sec = u32_at(16);

        let sym_bytes = num_symbols * 16;
        let idx_bytes = num_symbols * 4;
        let ts_bytes = num_bars * 8;
        let col_bytes = num_bars * 4;
        let per_sym_bytes = num_bars + 12 * col_bytes;
        let expected = 24 + sym_bytes + 2 * idx_bytes + ts_bytes + num_symbols * per_sym_bytes;
        if bytes.len() != expected {
            return Err(format!(
                "FSQUANT2 size mismatch (got {}, expected {})",
                bytes.len(),
                expected
            ));
        }

        let mut pos = 24usize;
        let mut symbols = Vec::with_capacity(num_symbols);
        for _ in 0..num_symbols {
            let raw = &bytes[pos..pos + 16];
            let end = raw.iter().position(|&b| b == 0).unwrap_or(16);
            symbols.push(String::from_utf8_lossy(&raw[..end]).into_owned());
            pos += 16;
        }
        let mut first_indices = Vec::with_capacity(num_symbols);
        for _ in 0..num_symbols {
            first_indices.push(u32_at(pos) as usize);
            pos += 4;
        }
        let mut last_indices = Vec::with_capacity(num_symbols);
        for _ in 0..num_symbols {
            last_indices.push(u32_at(pos) as usize);
            pos += 4;
        }

        let mut timestamps_sec = Vec::with_capacity(num_bars);
        for chunk in bytes[pos..pos + ts_bytes].chunks_exact(8) {
            timestamps_sec.push(i64::from_le_bytes(chunk.try_into().unwrap()));
        }
        pos += ts_bytes;

        let read_f32_vec = |start: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; num_bars];
            for (i, ch) in bytes[start..start + col_bytes].chunks_exact(4).enumerate() {
                let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                out[i] = if v.is_finite() { v } else { 0.0 };
            }
            out
        };

        let mut assets = Vec::with_capacity(num_symbols);
        for s_idx in 0..num_symbols {
            let active = bytes[pos..pos + num_bars].to_vec();
            pos += num_bars;
            let open = read_f32_vec(pos);
            pos += col_bytes;
            let high = read_f32_vec(pos);
            pos += col_bytes;
            let low = read_f32_vec(pos);
            pos += col_bytes;
            let close = read_f32_vec(pos);
            pos += col_bytes;
            let volume = read_f32_vec(pos);
            pos += col_bytes;
            let quote_vol = read_f32_vec(pos);
            pos += col_bytes;
            let trades = read_f32_vec(pos);
            pos += col_bytes;
            let taker_buy_vol = read_f32_vec(pos);
            pos += col_bytes;
            let premium_close = read_f32_vec(pos);
            pos += col_bytes;
            let funding_rate = read_f32_vec(pos);
            pos += col_bytes;
            let open_interest_usd = read_f32_vec(pos);
            pos += col_bytes;
            let top_ls_ratio = read_f32_vec(pos);
            pos += col_bytes;

            assets.push(AssetSeries {
                symbol: symbols[s_idx].clone(),
                first_idx: first_indices[s_idx],
                last_idx: last_indices[s_idx],
                active,
                open,
                high,
                low,
                close,
                volume,
                quote_vol,
                trades,
                taker_buy_vol,
                premium_close,
                funding_rate,
                open_interest_usd,
                top_ls_ratio,
            });
        }

        let one_min = dir
            .map(|d| d.join("core8_1m_klines.qbin"))
            .filter(|p| p.exists())
            .and_then(|p| OneMinStore::read_q1m(&p).ok())
            .map(std::sync::Arc::new);

        Ok(Self {
            symbols,
            timestamps_sec,
            step_sec,
            assets,
            one_min,
        })
    }

    fn parse_qbin1(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 24 || &bytes[0..8] != b"FSQUANT1" {
            return Err("invalid FSQUANT1 header".to_string());
        }
        let u32_at = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        let num_symbols = u32_at(8) as usize;
        let num_bars = u32_at(12) as usize;
        let step_sec = u32_at(16);

        let sym_bytes = num_symbols * 16;
        let ts_bytes = num_bars * 8;
        let col_bytes = num_bars * 4;
        let expected = 24 + sym_bytes + ts_bytes + num_symbols * 8 * col_bytes;
        if bytes.len() != expected {
            return Err("FSQUANT1 size mismatch".to_string());
        }

        let mut pos = 24usize;
        let mut symbols = Vec::with_capacity(num_symbols);
        for _ in 0..num_symbols {
            let raw = &bytes[pos..pos + 16];
            let end = raw.iter().position(|&b| b == 0).unwrap_or(16);
            symbols.push(String::from_utf8_lossy(&raw[..end]).into_owned());
            pos += 16;
        }
        let mut timestamps_sec = Vec::with_capacity(num_bars);
        for chunk in bytes[pos..pos + ts_bytes].chunks_exact(8) {
            timestamps_sec.push(i64::from_le_bytes(chunk.try_into().unwrap()));
        }
        pos += ts_bytes;

        let read_f32_vec = |start: usize| -> Vec<f32> {
            (0..num_bars)
                .map(|i| {
                    let off = start + i * 4;
                    let v = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
                    if v.is_finite() { v } else { 0.0 }
                })
                .collect()
        };

        let mut assets = Vec::with_capacity(num_symbols);
        for sym in &symbols {
            let open = read_f32_vec(pos);
            pos += col_bytes;
            let high = read_f32_vec(pos);
            pos += col_bytes;
            let low = read_f32_vec(pos);
            pos += col_bytes;
            let close = read_f32_vec(pos);
            pos += col_bytes;
            let volume = read_f32_vec(pos);
            pos += col_bytes;
            let quote_vol = read_f32_vec(pos);
            pos += col_bytes;
            let trades = read_f32_vec(pos);
            pos += col_bytes;
            let taker_buy_vol = read_f32_vec(pos);
            pos += col_bytes;
            assets.push(AssetSeries {
                symbol: sym.clone(),
                first_idx: 0,
                last_idx: num_bars.saturating_sub(1),
                active: vec![1u8; num_bars],
                open,
                high,
                low,
                close,
                volume,
                quote_vol,
                trades,
                taker_buy_vol,
                premium_close: vec![0.0f32; num_bars],
                funding_rate: vec![0.0f32; num_bars],
                open_interest_usd: vec![0.0f32; num_bars],
                top_ls_ratio: vec![0.0f32; num_bars],
            });
        }

        Ok(Self {
            symbols,
            timestamps_sec,
            step_sec,
            assets,
            one_min: None,
        })
    }

    /// Generates a deterministic multi-asset synthetic market universe with planted orderflow, basis, funding & OI motifs for unit tests.
    pub fn synthetic(num_assets: usize, num_bars: usize) -> Self {
        let mut s = 0x71a9_5eed_cafe_beefu64;
        let mut next_norm = || -> f32 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u1 = (((s >> 32) as f64 + 1.0) / (u32::MAX as f64 + 2.0)).clamp(1e-7, 1.0 - 1e-7);
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u2 = ((s >> 32) as f64) / (u32::MAX as f64);
            ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
        };

        let symbols: Vec<String> = (0..num_assets)
            .map(|i| {
                DEFAULT_SYMBOLS
                    .get(i)
                    .copied()
                    .unwrap_or("SYNUSDT")
                    .to_string()
            })
            .collect();
        let start_ts = 1_640_995_200i64;
        let timestamps_sec: Vec<i64> = (0..num_bars).map(|i| start_ts + (i as i64) * 300).collect();

        let mut market_factor = vec![0.0f32; num_bars];
        let mut ofi_motif = vec![0.0f32; num_bars];
        for i in 0..num_bars {
            market_factor[i] = 0.0012 * next_norm();
        }
        let mut k = 120usize;
        while k + 40 < num_bars {
            for off in 0..16 {
                ofi_motif[k + off] = 0.42 + 0.02 * (off as f32);
                market_factor[k + off] = 0.0003 * ((off as f32) * 0.4).sin();
            }
            for off in 16..28 {
                market_factor[k + off] += 0.0028;
                ofi_motif[k + off] = 0.25;
            }
            k += 190;
        }

        let mut assets = Vec::with_capacity(num_assets);
        for a in 0..num_assets {
            let mut open = vec![0.0f32; num_bars];
            let mut high = vec![0.0f32; num_bars];
            let mut low = vec![0.0f32; num_bars];
            let mut close = vec![0.0f32; num_bars];
            let mut volume = vec![0.0f32; num_bars];
            let mut quote_vol = vec![0.0f32; num_bars];
            let mut trades = vec![0.0f32; num_bars];
            let mut taker_buy_vol = vec![0.0f32; num_bars];
            let mut premium_close = vec![0.0f32; num_bars];
            let mut funding_rate = vec![0.0f32; num_bars];
            let mut open_interest_usd = vec![0.0f32; num_bars];
            let mut top_ls_ratio = vec![0.0f32; num_bars];

            let mut price = 100.0f32 * (1.0 + a as f32);
            let mut oi = 50_000_000.0f32;
            let beta = 0.8 + 0.15 * (a as f32);

            for t in 0..num_bars {
                let lag_mkt = if a > 0 && t > 2 {
                    0.35 * market_factor[t - 1]
                } else {
                    0.0
                };
                let ret = beta * market_factor[t] + lag_mkt + 0.0010 * next_norm();
                let o = price;
                let c = (o * (1.0 + ret)).max(0.01);
                let wig = o * (0.0015 + 0.0008 * next_norm().abs());
                let h = o.max(c) + wig;
                let l = (o.min(c) - wig).max(0.005);
                let vol = (1000.0 * (1.0 + 0.35 * next_norm().abs() + 2.0 * ofi_motif[t].abs()))
                    .max(10.0);
                let ofi = (ofi_motif[t] + 0.18 * next_norm()).clamp(-0.95, 0.95);
                let tbv = (0.5 * (ofi + 1.0) * vol).clamp(0.0, vol);
                let vwap = 0.5 * (o + c);
                open[t] = o;
                high[t] = h;
                low[t] = l;
                close[t] = c;
                volume[t] = vol;
                quote_vol[t] = vol * vwap;
                trades[t] = (200.0 + 80.0 * next_norm().abs()).max(10.0);
                taker_buy_vol[t] = tbv;
                premium_close[t] = 0.0004 * ofi + 0.0002 * next_norm();
                if timestamps_sec[t].rem_euclid(28_800) == 0 {
                    funding_rate[t] = (0.0001 + 0.0003 * ofi).clamp(-0.005, 0.005);
                }
                oi = (oi * (1.0 + 0.002 * ofi + 0.001 * next_norm())).clamp(5e6, 5e9);
                open_interest_usd[t] = oi;
                top_ls_ratio[t] = (1.15 + 0.25 * ofi + 0.05 * next_norm()).clamp(0.4, 3.5);
                price = c;
            }
            assets.push(AssetSeries {
                symbol: symbols[a].clone(),
                first_idx: 0,
                last_idx: num_bars.saturating_sub(1),
                active: vec![1u8; num_bars],
                open,
                high,
                low,
                close,
                volume,
                quote_vol,
                trades,
                taker_buy_vol,
                premium_close,
                funding_rate,
                open_interest_usd,
                top_ls_ratio,
            });
        }

        Self {
            symbols,
            timestamps_sec,
            step_sec: 300,
            assets,
            one_min: None,
        }
    }
}
