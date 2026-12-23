//! Strictly causal multi-asset OHLCV + Derivatives + 1-Minute feature extraction & 22 distinct 2,048-bit lenses.
//!
//! Zero-lookahead & Zero-survivorship invariants:
//! 1. Every feature at 5m bar `t` uses strictly `0..=t` data; inactive (pre-listing / post-delisting) bars emit `[0u8; 256]`.
//! 2. Precomputes exact 8h realized funding settlements, dynamic volatility/liquidity taker slippage (`6.5..9.5 bps/side`),
//!    and strict-through 1-minute intrabar passive Maker limit-order fills (`core8_1m_klines.qbin` + calibrated 5m envelope).
//! 3. Spans 22 orthogonal 2,048-bit (`[u8; 256]`) sparse representations across `CMAC-2048`, `Haar-2048`, `Fly-LSH-2048`,
//!    `OPH-2048`, `Conj-2048`, Derivatives OI/Basis/Funding Tensors, Beta-Neutral Idiosyncratic Residuals, and 1m Micro-Bursts.

use crate::encode;
use crate::par;
use crate::quant::data::{AssetSeries, MarketUniverse, OneMinAsset};

/// Decision grid stride in 5-minute bars (`12 * 5m = 60m = 1h` rebalance grid, aligned with 8h funding settlements).
pub const GRID_STRIDE: usize = 12;

/// Trailing warmup in 5-minute bars required before emitting valid fingerprints (`960 * 5m = 80 hours`).
pub const FEATURE_WARMUP_5M: usize = 960;

/// Identifiers for the 22 orthogonal 2,048-bit market & derivatives fingerprint spaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LensId {
    CmacPriceMom = 0,
    CmacOrderflowOfi = 1,
    CmacVolWick = 2,
    CmacFullState = 3,
    HaarIntraday2D = 4,
    HaarSwing2D = 5,
    FlyMicrostructure = 6,
    FlyMultiscale = 7,
    OphTapeGrammar = 8,
    OphMultiscaleRegime = 9,
    ConjFactorBits = 10,
    CrossMarketMacro = 11,
    CrossRelValSpread = 12,
    SessionFundingClock = 13,
    DerivBasisCarry = 14,
    DerivOiSqueeze = 15,
    HaarDeriv2D = 16,
    FlyDerivSqueeze = 17,
    OphDerivShingles = 18,
    BetaNeutralResid36 = 19,
    AsyncLagLeader = 20,
    OneMinMicro16M = 21,
}

pub const ALL_LENSES: [LensId; 22] = [
    LensId::CmacPriceMom,
    LensId::CmacOrderflowOfi,
    LensId::CmacVolWick,
    LensId::CmacFullState,
    LensId::HaarIntraday2D,
    LensId::HaarSwing2D,
    LensId::FlyMicrostructure,
    LensId::FlyMultiscale,
    LensId::OphTapeGrammar,
    LensId::OphMultiscaleRegime,
    LensId::ConjFactorBits,
    LensId::CrossMarketMacro,
    LensId::CrossRelValSpread,
    LensId::SessionFundingClock,
    LensId::DerivBasisCarry,
    LensId::DerivOiSqueeze,
    LensId::HaarDeriv2D,
    LensId::FlyDerivSqueeze,
    LensId::OphDerivShingles,
    LensId::BetaNeutralResid36,
    LensId::AsyncLagLeader,
    LensId::OneMinMicro16M,
];

impl LensId {
    pub fn code(self) -> &'static str {
        match self {
            Self::CmacPriceMom => "L01_CMAC_PRICE",
            Self::CmacOrderflowOfi => "L02_CMAC_OFI",
            Self::CmacVolWick => "L03_CMAC_VOL",
            Self::CmacFullState => "L04_CMAC_STATE",
            Self::HaarIntraday2D => "L05_HAAR_MICRO",
            Self::HaarSwing2D => "L06_HAAR_SWING",
            Self::FlyMicrostructure => "L07_FLY_FLOW",
            Self::FlyMultiscale => "L08_FLY_MULTI",
            Self::OphTapeGrammar => "L09_OPH_TAPE",
            Self::OphMultiscaleRegime => "L10_OPH_REGIME",
            Self::ConjFactorBits => "L11_CONJ_BITS",
            Self::CrossMarketMacro => "L12_CROSS_MACRO",
            Self::CrossRelValSpread => "L13_CROSS_SPREAD",
            Self::SessionFundingClock => "L14_SESSION_FUND",
            Self::DerivBasisCarry => "L15_DERIV_BASIS",
            Self::DerivOiSqueeze => "L16_DERIV_OI_SQZ",
            Self::HaarDeriv2D => "L17_HAAR_DERIV2D",
            Self::FlyDerivSqueeze => "L18_FLY_SQUEEZE",
            Self::OphDerivShingles => "L19_OPH_DERIV",
            Self::BetaNeutralResid36 => "L20_BETA_RESID36",
            Self::AsyncLagLeader => "L21_ASYNC_LEADER",
            Self::OneMinMicro16M => "L22_1MIN_MICRO",
        }
    }

    pub fn encoder_kind(self) -> &'static str {
        match self {
            Self::CmacPriceMom
            | Self::CmacOrderflowOfi
            | Self::CmacVolWick
            | Self::CmacFullState
            | Self::CrossMarketMacro
            | Self::CrossRelValSpread
            | Self::SessionFundingClock
            | Self::DerivBasisCarry
            | Self::DerivOiSqueeze
            | Self::BetaNeutralResid36
            | Self::AsyncLagLeader
            | Self::OneMinMicro16M => "CMAC-2048 (Bounded-L1)",
            Self::HaarIntraday2D | Self::HaarSwing2D | Self::HaarDeriv2D => {
                "Haar-2048 (2D Wavelet)"
            }
            Self::FlyMicrostructure | Self::FlyMultiscale | Self::FlyDerivSqueeze => "Fly-LSH-2048",
            Self::OphTapeGrammar | Self::OphMultiscaleRegime | Self::OphDerivShingles => {
                "OPH-2048 (Shingle MinHash)"
            }
            Self::ConjFactorBits => "Conj-2048 (4-Bit AND)",
        }
    }

    pub fn default_jaccard(self) -> f64 {
        match self {
            Self::HaarIntraday2D | Self::HaarSwing2D | Self::HaarDeriv2D => 0.48,
            Self::FlyMicrostructure | Self::FlyMultiscale | Self::FlyDerivSqueeze => 0.48,
            Self::OphTapeGrammar | Self::OphMultiscaleRegime | Self::OphDerivShingles => 0.49,
            Self::ConjFactorBits => 0.48,
            _ => 0.51,
        }
    }

    pub fn is_global_market_lens(self) -> bool {
        matches!(self, Self::CrossMarketMacro)
    }
}

/// Strictly causal precomputed 5-minute primitive streams (including Derivatives Basis, Funding, OI & BTC Beta) for one asset.
pub struct CausalAssetPrimitives {
    pub log_close: Vec<f64>,
    pub log_open: Vec<f64>,
    pub sigma_5m: Vec<f32>,
    pub idio_sigma_5m: Vec<f32>,
    pub beta_btc: Vec<f32>,
    pub gk_5m: Vec<f32>,
    pub ofi_5m: Vec<f32>,
    pub pref_signed_qvol: Vec<f64>,
    pub pref_qvol: Vec<f64>,
    pub pref_vol: Vec<f64>,
    pub pref_trades: Vec<f64>,
    pub pref_gk_var: Vec<f64>,
    pub ewma_qvol: Vec<f32>,
    pub ewma_trade_usd: Vec<f32>,
    pub ewma_tick_gap_bps: Vec<f32>,
    pub wick_asym_5m: Vec<f32>,
    pub pref_wick: Vec<f64>,
    // Derivatives extensions
    pub pref_basis: Vec<f64>,
    pub ewma_basis_abs: Vec<f32>,
    pub pref_funding: Vec<f64>,
    pub last_funding: Vec<f32>,
    pub ewma_fund_abs: Vec<f32>,
    pub log_oi: Vec<f32>,
    pub has_oi: Vec<u8>,
    pub ls_z: Vec<f32>,
}

impl CausalAssetPrimitives {
    pub fn compute(a: &AssetSeries, btc_ret_5m: &[f64]) -> Self {
        let n = a.close.len();
        let mut log_close = vec![0.0f64; n];
        let mut log_open = vec![0.0f64; n];
        let mut sigma_5m = vec![1e-3f32; n];
        let mut idio_sigma_5m = vec![1e-3f32; n];
        let mut beta_btc = vec![1.0f32; n];
        let mut gk_5m = vec![0.0f32; n];
        let mut ofi_5m = vec![0.0f32; n];
        let mut pref_signed_qvol = vec![0.0f64; n + 1];
        let mut pref_qvol = vec![0.0f64; n + 1];
        let mut pref_vol = vec![0.0f64; n + 1];
        let mut pref_trades = vec![0.0f64; n + 1];
        let mut pref_gk_var = vec![0.0f64; n + 1];
        let mut ewma_qvol = vec![1.0f32; n];
        let mut ewma_trade_usd = vec![100.0f32; n];
        let mut ewma_tick_gap_bps = vec![0.8f32; n];
        let mut wick_asym_5m = vec![0.0f32; n];
        let mut pref_wick = vec![0.0f64; n + 1];

        let mut pref_basis = vec![0.0f64; n + 1];
        let mut ewma_basis_abs = vec![5e-4f32; n];
        let mut pref_funding = vec![0.0f64; n + 1];
        let mut last_funding = vec![0.0f32; n];
        let mut ewma_fund_abs = vec![2e-4f32; n];
        let mut log_oi = vec![0.0f32; n];
        let mut has_oi = vec![0u8; n];
        let mut ls_z = vec![0.0f32; n];

        let alpha_vol = 2.0 / (576.0 + 1.0); // 48h causal EWMA variance
        let alpha_24h = 2.0 / (288.0 + 1.0); // 24h causal EWMA liquidity
        let alpha_7d = 2.0 / (2016.0 + 1.0); // 7d causal rolling BTC beta & slow baselines
        let k_gk = 2.0 * std::f64::consts::LN_2 - 1.0;

        let mut var_ewma = (0.0018f64).powi(2);
        let mut idio_var_ewma = (0.0014f64).powi(2);
        let mut cov_btc = (0.0015f64).powi(2);
        let mut var_btc = (0.0015f64).powi(2);
        let mut qv_ewma = 1e4f64;
        let mut tr_usd_ewma = 100.0f64;
        let mut tick_gap_ewma = 0.8f64;
        let mut basis_abs_ewma = 5e-4f64;
        let mut cur_fund = 0.0f32;
        let mut fund_abs_ewma = 2e-4f64;
        let mut ls_mean_ewma = 1.2f64;
        let mut ls_var_ewma = 0.08f64;

        for t in 0..n {
            let active = a.is_active(t);
            let c = (a.close[t] as f64).max(1e-8);
            let o = (a.open[t] as f64).max(1e-8);
            let h = (a.high[t] as f64).max(c.max(o));
            let l = (a.low[t] as f64).min(c.min(o)).max(1e-8);
            log_close[t] = if active {
                c.ln()
            } else if t > 0 {
                log_close[t - 1]
            } else {
                0.0
            };
            log_open[t] = if active { o.ln() } else { log_close[t] };

            let r = if active && t > 0 && a.is_active(t - 1) {
                (log_close[t] - log_close[t - 1]).clamp(-0.30, 0.30)
            } else {
                0.0
            };
            let rb = btc_ret_5m.get(t).copied().unwrap_or(0.0);

            if active {
                var_ewma = (1.0 - alpha_vol) * var_ewma + alpha_vol * (r * r).min(0.04);
                cov_btc = (1.0 - alpha_7d) * cov_btc + alpha_7d * (r * rb);
                var_btc = (1.0 - alpha_7d) * var_btc + alpha_7d * (rb * rb).max(1e-10);
                let b_est = (cov_btc / var_btc.max(1e-10)).clamp(0.15, 2.60);
                beta_btc[t] = b_est as f32;
                let r_idio = r - b_est * rb;
                idio_var_ewma =
                    (1.0 - alpha_vol) * idio_var_ewma + alpha_vol * (r_idio * r_idio).min(0.04);
            } else if t > 0 {
                beta_btc[t] = beta_btc[t - 1];
            }
            sigma_5m[t] = var_ewma.sqrt().max(5e-5) as f32;
            idio_sigma_5m[t] = idio_var_ewma.sqrt().max(5e-5) as f32;

            let gk_var = if active {
                let hl = (h / l).ln();
                let co = (c / o).ln();
                (0.5 * hl * hl - k_gk * co * co).max(0.0)
            } else {
                0.0
            };
            gk_5m[t] = gk_var.sqrt() as f32;

            let vol = if active {
                (a.volume[t] as f64).max(0.0)
            } else {
                0.0
            };
            let qv = if active {
                (a.quote_vol[t] as f64).max(0.0)
            } else {
                0.0
            };
            let tbv = if active {
                (a.taker_buy_vol[t] as f64).clamp(0.0, vol)
            } else {
                0.0
            };
            let ofi = if vol > 1e-9 {
                ((2.0 * tbv - vol) / vol).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            ofi_5m[t] = ofi as f32;

            if qv > 0.0 {
                qv_ewma = (1.0 - alpha_24h) * qv_ewma + alpha_24h * qv;
                let tr = (a.trades[t] as f64).max(1.0);
                tr_usd_ewma = (1.0 - alpha_24h) * tr_usd_ewma + alpha_24h * (qv / tr);
            }
            if active && t > 0 && a.is_active(t - 1) {
                let prev_c = (a.close[t - 1] as f64).max(1e-8);
                // Uncapped inter-bar gap + empirical minimum tick-spread proxy (clamped only at 5% flash discontinuity)
                let gap_bps = (((o - prev_c).abs() / prev_c) * 1e4).clamp(0.0, 500.0);
                tick_gap_ewma = (1.0 - alpha_24h) * tick_gap_ewma + alpha_24h * gap_bps;
            }
            ewma_tick_gap_bps[t] = tick_gap_ewma as f32;
            ewma_qvol[t] = qv_ewma.max(1.0) as f32;
            ewma_trade_usd[t] = tr_usd_ewma.max(1.0) as f32;

            let wa = if active {
                let rng = (h - l).max(1e-8 * c);
                let upper_w = (h - c.max(o)).max(0.0);
                let lower_w = (c.min(o) - l).max(0.0);
                ((lower_w - upper_w) / rng).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            wick_asym_5m[t] = wa as f32;

            let prem = if active {
                (a.premium_close[t] as f64).clamp(-0.05, 0.05)
            } else {
                0.0
            };
            if active && prem.abs() > 1e-9 {
                basis_abs_ewma = (1.0 - alpha_7d) * basis_abs_ewma + alpha_7d * prem.abs();
            }
            ewma_basis_abs[t] = basis_abs_ewma.max(1.5e-4) as f32;

            let fr = if active { a.funding_rate[t] } else { 0.0 };
            if fr.abs() > 1e-9 {
                cur_fund = fr;
                fund_abs_ewma = 0.96 * fund_abs_ewma + 0.04 * (fr.abs() as f64);
            }
            last_funding[t] = cur_fund;
            ewma_fund_abs[t] = fund_abs_ewma.max(5e-5) as f32;

            let oi = if active { a.open_interest_usd[t] } else { 0.0 };
            if oi > 100.0 {
                log_oi[t] = (oi as f64).ln() as f32;
                has_oi[t] = 1;
            } else if t > 0 {
                log_oi[t] = log_oi[t - 1];
            }

            let ls = if active {
                a.top_ls_ratio[t] as f64
            } else {
                0.0
            };
            if ls > 0.05 {
                let llog = ls.ln();
                let diff = llog - ls_mean_ewma;
                ls_mean_ewma = (1.0 - alpha_7d) * ls_mean_ewma + alpha_7d * llog;
                ls_var_ewma = (1.0 - alpha_7d) * ls_var_ewma + alpha_7d * (diff * diff);
                ls_z[t] = (diff / ls_var_ewma.sqrt().max(0.03)).clamp(-3.5, 3.5) as f32;
            }

            let tr_val = if active {
                (a.trades[t] as f64).max(1.0)
            } else {
                0.0
            };
            pref_signed_qvol[t + 1] = pref_signed_qvol[t] + qv * ofi;
            pref_qvol[t + 1] = pref_qvol[t] + qv;
            pref_vol[t + 1] = pref_vol[t] + vol;
            pref_trades[t + 1] = pref_trades[t] + tr_val;
            pref_gk_var[t + 1] = pref_gk_var[t] + gk_var;
            pref_wick[t + 1] = pref_wick[t] + wa;
            pref_basis[t + 1] = pref_basis[t] + prem;
            pref_funding[t + 1] = pref_funding[t] + (fr as f64);
        }

        Self {
            log_close,
            log_open,
            sigma_5m,
            idio_sigma_5m,
            beta_btc,
            gk_5m,
            ofi_5m,
            pref_signed_qvol,
            pref_qvol,
            pref_vol,
            pref_trades,
            pref_gk_var,
            ewma_qvol,
            ewma_trade_usd,
            ewma_tick_gap_bps,
            wick_asym_5m,
            pref_wick,
            pref_basis,
            ewma_basis_abs,
            pref_funding,
            last_funding,
            ewma_fund_abs,
            log_oi,
            has_oi,
            ls_z,
        }
    }

    #[inline(always)]
    pub fn z_ret(&self, t: usize, win: usize) -> f32 {
        let s = t.saturating_sub(win);
        let len = (t - s).max(1) as f64;
        let r = self.log_close[t] - self.log_close[s];
        let denom = (self.sigma_5m[t] as f64) * len.sqrt();
        (r / denom.max(1e-6)).clamp(-4.0, 4.0) as f32
    }

    /// BTC-beta-orthogonalized idiosyncratic return z-score `(r_a - beta_a * r_btc) / (idio_sigma * sqrt(win))`.
    #[inline(always)]
    pub fn z_idio_ret(&self, btc: &CausalAssetPrimitives, t: usize, win: usize) -> f32 {
        let s = t.saturating_sub(win);
        let len = (t - s).max(1) as f64;
        let ra = self.log_close[t] - self.log_close[s];
        let rb = btc.log_close[t] - btc.log_close[s];
        let res = ra - (self.beta_btc[t] as f64) * rb;
        let denom = (self.idio_sigma_5m[t] as f64) * len.sqrt();
        (res / denom.max(1e-6)).clamp(-4.0, 4.0) as f32
    }

    #[inline(always)]
    pub fn z_ofi(&self, t: usize, win: usize) -> f32 {
        let s = (t + 1).saturating_sub(win);
        let sq = self.pref_signed_qvol[t + 1] - self.pref_signed_qvol[s];
        let qv = self.pref_qvol[t + 1] - self.pref_qvol[s];
        if qv <= 1e-6 {
            return 0.0;
        }
        let raw = sq / qv;
        let scale = 0.095 * (win as f64).powf(-0.26).max(0.18);
        (raw / scale).clamp(-4.0, 4.0) as f32
    }

    #[inline(always)]
    pub fn z_gk_ratio(&self, t: usize, win: usize) -> f32 {
        let s = (t + 1).saturating_sub(win);
        let n = (t + 1 - s).max(1) as f64;
        let gk_rms = ((self.pref_gk_var[t + 1] - self.pref_gk_var[s]).max(0.0) / n).sqrt();
        let ratio = (gk_rms / (self.sigma_5m[t] as f64).max(1e-6)).max(0.05);
        (ratio.ln() * 2.1).clamp(-4.0, 4.0) as f32
    }

    #[inline(always)]
    pub fn z_vol_surge(&self, t: usize, win: usize) -> f32 {
        let s = (t + 1).saturating_sub(win);
        let n = (t + 1 - s).max(1) as f64;
        let avg_qv = (self.pref_qvol[t + 1] - self.pref_qvol[s]) / n;
        let ratio = (avg_qv / (self.ewma_qvol[t] as f64).max(1.0)).max(0.05);
        (ratio.ln() * 1.45).clamp(-4.0, 4.0) as f32
    }

    #[inline(always)]
    pub fn z_whale_trade(&self, t: usize, win: usize) -> f32 {
        let s = (t + 1).saturating_sub(win);
        let qv = self.pref_qvol[t + 1] - self.pref_qvol[s];
        let tr = (self.pref_trades[t + 1] - self.pref_trades[s]).max(1.0);
        let ratio = ((qv / tr) / (self.ewma_trade_usd[t] as f64).max(1.0)).max(0.1);
        (ratio.ln() * 2.2).clamp(-4.0, 4.0) as f32
    }

    #[inline(always)]
    pub fn z_vwap_dev(&self, t: usize, close_t: f32, win: usize) -> f32 {
        let s = (t + 1).saturating_sub(win);
        let qv = self.pref_qvol[t + 1] - self.pref_qvol[s];
        let v = self.pref_vol[t + 1] - self.pref_vol[s];
        if v <= 1e-9 || qv <= 1e-9 {
            return 0.0;
        }
        let vwap = qv / v;
        let c = (close_t as f64).max(1e-8);
        let rel = (c - vwap) / c;
        let denom = (self.sigma_5m[t] as f64) * ((win as f64).sqrt() * 0.55).max(1.0);
        (rel / denom.max(1e-6)).clamp(-4.0, 4.0) as f32
    }

    #[inline(always)]
    pub fn z_wick(&self, t: usize, win: usize) -> f32 {
        let s = (t + 1).saturating_sub(win);
        let n = (t + 1 - s).max(1) as f64;
        let mean_w = (self.pref_wick[t + 1] - self.pref_wick[s]) / n;
        (mean_w * 4.5 * (n.powf(0.25)).min(2.4)).clamp(-4.0, 4.0) as f32
    }

    /// Perp-vs-Spot Premium Basis z-score over trailing `win` bars (`positive` = perp rich, `negative` = perp backwardation).
    #[inline(always)]
    pub fn z_basis(&self, t: usize, win: usize) -> f32 {
        let s = (t + 1).saturating_sub(win);
        let n = (t + 1 - s).max(1) as f64;
        let mean_b = (self.pref_basis[t + 1] - self.pref_basis[s]) / n;
        (mean_b / (self.ewma_basis_abs[t] as f64).max(1e-4)).clamp(-4.0, 4.0) as f32
    }

    /// Realized funding rate carry z-score over trailing `win` 5m bars (`96` = 8h, `288` = 24h, `864` = 72h).
    #[inline(always)]
    pub fn z_funding(&self, t: usize, win: usize) -> f32 {
        if win <= 96 {
            return (self.last_funding[t] / self.ewma_fund_abs[t].max(5e-5)).clamp(-4.0, 4.0);
        }
        let s = (t + 1).saturating_sub(win);
        let settlements = ((win as f64) / 96.0).max(1.0);
        let mean_f = (self.pref_funding[t + 1] - self.pref_funding[s]) / settlements;
        (mean_f / (self.ewma_fund_abs[t] as f64).max(5e-5)).clamp(-4.0, 4.0) as f32
    }

    /// Open-Interest log change z-score over trailing `win` bars (`0.0` when OI unavailable).
    #[inline(always)]
    pub fn z_oi_delta(&self, t: usize, win: usize) -> f32 {
        let s = t.saturating_sub(win);
        if self.has_oi[t] == 0 || self.has_oi[s] == 0 {
            return 0.0;
        }
        let doi = (self.log_oi[t] - self.log_oi[s]) as f64;
        let scale = 0.0045 * ((win as f64).sqrt()).max(1.0);
        (doi / scale).clamp(-4.0, 4.0) as f32
    }

    /// Realistic next-bar-open forward simple return `(open[t + 1 + h_5m] - open[t + 1]) / open[t + 1]`,
    /// returning `0.0` if asset is inactive at entry. If asset delists inside `(t+1 .. t+1+h_5m]`, exits at last active close!
    #[inline(always)]
    pub fn forward_open_return(&self, a: &AssetSeries, t: usize, h_5m: usize) -> Option<f32> {
        let entry = t + 1;
        let target_exit = entry + h_5m;
        if target_exit >= a.open.len() {
            return None;
        }
        if !a.is_active(t) || !a.is_active(entry) {
            return Some(0.0);
        }
        let o0 = a.open[entry] as f64;
        if o0 <= 1e-9 {
            return Some(0.0);
        }
        let o1 = if a.is_active(target_exit) {
            a.open[target_exit] as f64
        } else {
            // Contract delisted mid-horizon: exit at last active bar `a.last_idx` close!
            let exit_idx = a.last_idx.clamp(entry, target_exit);
            a.close[exit_idx] as f64
        };
        if o1 <= 1e-9 {
            return Some(0.0);
        }
        Some((((o1 - o0) / o0).clamp(-0.85, 2.50)) as f32)
    }
}

/// Isometric Spherically-Whitened Bounded-L1 Place-Cell Coarse Encoder (`CMAC-2048`, `k = 160` active bits).
#[inline]
pub fn encode_cmac_32(feats: &[f32; 32]) -> [u8; 256] {
    let mut out = [0u8; 256];
    let sum_sq: f32 = feats
        .iter()
        .map(|&v| if v.is_finite() { v * v } else { 0.0 })
        .sum();
    let rms = (sum_sq / 32.0).sqrt();
    if rms < 0.36 {
        return out;
    }
    let scale = 1.30 / rms;
    const MAX_CENTER: f32 = 22.0;
    const Z_CLIP: f32 = 2.75;
    for (f, &val) in feats.iter().enumerate() {
        let z = if val.is_finite() {
            (val * scale).clamp(-Z_CLIP, Z_CLIP)
        } else {
            0.0
        };
        let u = (z + Z_CLIP) / (2.0 * Z_CLIP);
        let offset = (f * 11) % 36;
        let c = (u * MAX_CENTER).round() as usize;
        let base_bit = f * 64 + offset + c;
        for w in 0..5usize {
            let bit = base_bit + w;
            out[bit >> 3] |= 1u8 << (bit & 7);
        }
    }
    out
}

/// Causal 2-D Haar Wavelet (`8 rows x 32 time cols = 256` cells -> `2,048` bits, `k = 160`).
pub fn encode_haar_8x32(patch: &mut [f32; 256]) -> [u8; 256] {
    let energy: f32 = patch
        .iter()
        .map(|&v| if v.is_finite() { v * v } else { 0.0 })
        .sum();
    if (energy / 256.0).sqrt() < 0.25 {
        return [0u8; 256];
    }
    let mut scratch = [0.0f32; 256];
    let (mut h, mut w) = (8usize, 32usize);
    while h > 1 && w > 1 {
        let (hh, hw) = (h / 2, w / 2);
        for r in 0..hh {
            let top_off = 2 * r * 32;
            let bot_off = (2 * r + 1) * 32;
            for c in 0..hw {
                let (a, b) = (patch[top_off + 2 * c], patch[top_off + 2 * c + 1]);
                let (d, e) = (patch[bot_off + 2 * c], patch[bot_off + 2 * c + 1]);
                let (s, t, u, v) = (a + b, d + e, a - b, d - e);
                scratch[r * w + c] = 0.5 * (s + t);
                scratch[r * w + hw + c] = 0.5 * (u + v);
                scratch[(hh + r) * w + c] = 0.5 * (s - t);
                scratch[(hh + r) * w + hw + c] = 0.5 * (u - v);
            }
        }
        for r in 0..h {
            patch[r * 32..r * 32 + w].copy_from_slice(&scratch[r * w..(r + 1) * w]);
        }
        (h, w) = (hh, hw);
    }

    for r in 0..8usize {
        for c in 0..32usize {
            let freq_weight = 1.0 / (1.0 + (c as f32) * 0.22).sqrt();
            patch[r * 32 + c] *= freq_weight;
        }
    }
    let norm = patch
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt()
        .max(1e-6) as f32;
    let mut scores = [0u64; 2048];
    const MULT: [f32; 4] = [1.00, 0.72, 0.50, 0.34];
    for idx in 0..256 {
        let v = patch[idx] / norm;
        let mag = v.abs();
        let sign_base = if v >= 0.0 { 0usize } else { 4usize };
        let opp_base = 4 - sign_base;
        for lvl in 0..4usize {
            let active_bit = idx * 8 + sign_base + lvl;
            let inactive_bit = idx * 8 + opp_base + lvl;
            let sc = (mag * MULT[lvl]).to_bits() | 0x8000_0000;
            scores[active_bit] = ((sc as u64) << 32) | (active_bit as u64);
            scores[inactive_bit] = inactive_bit as u64;
        }
    }
    let cut = 2048 - 160;
    scores.select_nth_unstable(cut);
    let mut out = [0u8; 256];
    for &entry in &scores[cut..] {
        let bit = (entry as u32) as usize;
        out[bit >> 3] |= 1u8 << (bit & 7);
    }
    out
}

/// Precomputed grid of decision timestamps, execution fill/cost/funding tables, and on-demand streaming 22-lens encoder.
pub struct QuantFeatureStore {
    pub grid_t5m: Vec<usize>,
    pub grid_ts_sec: Vec<i64>,
    pub prims: Vec<CausalAssetPrimitives>,
    xs_snaps: Vec<XsSnap>,
    pub grid_active: Vec<Vec<u8>>,
    /// Strictly causal liquidity & tick-spread tradability gate (`>= $12M/24h` USD volume, `tick_gap <= 10 bps`, `px >= $0.01`).
    pub grid_tradable: Vec<Vec<u8>>,
    pub grid_delist_exit: Vec<Vec<u8>>,
    pub grid_ann_vol: Vec<Vec<f32>>,
    pub grid_idio_vol: Vec<Vec<f32>>,
    pub grid_beta_btc: Vec<Vec<f32>>,
    /// Compact causal baseline signals `[asset][g]` = `[z_ret_24h, z_ofi_4h, z_basis_8h, z_oi_8h, z_idio_4h]` for matched ablation baselines!
    pub grid_linear_feats: Vec<Vec<[f32; 5]>>,
    /// Exact non-overlapping 1-step (`1h = GRID_STRIDE * 5m`) forward simple open-to-open return `[asset][g]`.
    pub step_return_1: Vec<Vec<f32>>,
    /// Realized funding rate settled during step `(t .. t + GRID_STRIDE]` (`longs pay positive`).
    pub step_funding: Vec<Vec<f32>>,
    /// Uncapped all-in Taker execution cost (`5.0 bps fee + uncapped tick/vol/24h-liquidity slippage`) per unit turnover in decimal.
    pub step_taker_cost: Vec<Vec<f32>>,
    /// Bitflags for strict-through 1-minute passive Maker limit-order fills (`bit 0 = buy filled`, `bit 1 = sell filled`, `bit 2 = has real 1m coverage`).
    pub step_maker_fill_mask: Vec<Vec<u8>>,
    /// Passive post-only Maker limit offset `delta` from arrival open (`P_buy = open * (1 - delta)`, `P_sell = open * (1 + delta)`).
    pub step_maker_offset: Vec<Vec<f32>>,
    /// Forward simple open-to-open returns `[horizon_idx][asset][g]` across `HORIZON_STEPS`.
    pub fwd_returns: Vec<Vec<Vec<f32>>>,
    /// Forward BTC-beta-hedged idiosyncratic returns `[horizon_idx][asset][g]` (`r_a - beta_a * r_btc`).
    pub fwd_idio_returns: Vec<Vec<Vec<f32>>>,
}

pub const HORIZON_STEPS: [usize; 5] = [4, 8, 16, 24, 48];
pub const HORIZON_LABELS: [&str; 5] = ["4h", "8h", "16h", "24h", "48h"];

impl QuantFeatureStore {
    pub fn build(univ: &MarketUniverse, threads: usize) -> Self {
        let n_assets = univ.num_assets();
        let n_bars = univ.num_bars();
        let max_fwd_5m = HORIZON_STEPS.last().copied().unwrap() * GRID_STRIDE + 2;
        assert!(
            n_bars > FEATURE_WARMUP_5M + max_fwd_5m + GRID_STRIDE * 48,
            "market series too short for walk-forward feature warmup"
        );

        let last_valid_t = n_bars - max_fwd_5m - 1;
        let grid_t5m: Vec<usize> = (FEATURE_WARMUP_5M..=last_valid_t)
            .step_by(GRID_STRIDE)
            .collect();
        let n_grid = grid_t5m.len();
        let grid_ts_sec: Vec<i64> = grid_t5m.iter().map(|&t| univ.timestamps_sec[t]).collect();

        let mut btc_ret_5m = vec![0.0f64; n_bars];
        let btc_s = &univ.assets[0];
        for t in 1..n_bars {
            if btc_s.is_active(t) && btc_s.is_active(t - 1) {
                let c1 = (btc_s.close[t] as f64).max(1e-8);
                let c0 = (btc_s.close[t - 1] as f64).max(1e-8);
                btc_ret_5m[t] = (c1 / c0).ln().clamp(-0.30, 0.30);
            }
        }

        let prims: Vec<CausalAssetPrimitives> = par::jobs(
            n_assets,
            threads,
            || (),
            |_, a| CausalAssetPrimitives::compute(&univ.assets[a], &btc_ret_5m),
        );

        let ann_factor_5m = (365.25f64 * 288.0).sqrt() as f32;
        let enforce_real_liq_gate = n_assets >= 16;
        let mut grid_active = vec![vec![0u8; n_grid]; n_assets];
        let mut grid_tradable = vec![vec![0u8; n_grid]; n_assets];
        let mut grid_delist_exit = vec![vec![0u8; n_grid]; n_assets];
        let mut grid_ann_vol = vec![vec![0.45f32; n_grid]; n_assets];
        let mut grid_idio_vol = vec![vec![0.35f32; n_grid]; n_assets];
        let mut grid_beta_btc = vec![vec![1.0f32; n_grid]; n_assets];
        let mut grid_linear_feats = vec![vec![[0.0f32; 5]; n_grid]; n_assets];
        let mut step_return_1 = vec![vec![0.0f32; n_grid]; n_assets];
        let mut step_funding = vec![vec![0.0f32; n_grid]; n_assets];
        let mut step_taker_cost = vec![vec![0.00075f32; n_grid]; n_assets];
        let mut step_maker_fill_mask = vec![vec![0u8; n_grid]; n_assets];
        let mut step_maker_offset = vec![vec![0.00020f32; n_grid]; n_assets];

        for a in 0..n_assets {
            let ser = &univ.assets[a];
            let pr = &prims[a];
            let btc_pr = &prims[0];
            let one_m_asset = univ.one_min.as_ref().and_then(|om| {
                om.assets
                    .get(a)
                    .filter(|x| x.symbol == ser.symbol)
                    .map(|x| (om.as_ref(), x))
            });
            let tier_spread_bps = if a < 4 {
                1.4f32
            } else if a < 12 {
                2.0f32
            } else {
                2.8f32
            };

            for (g, &t) in grid_t5m.iter().enumerate() {
                let active_now = ser.is_active(t)
                    && ser.is_active(t + 1)
                    && t >= ser.first_idx + FEATURE_WARMUP_5M;
                grid_active[a][g] = u8::from(active_now);
                let delist_now =
                    active_now && !ser.is_active((t + 1 + GRID_STRIDE).min(n_bars - 1));
                if delist_now {
                    grid_delist_exit[a][g] = 1;
                }
                grid_ann_vol[a][g] = (pr.sigma_5m[t] * ann_factor_5m).clamp(0.10, 3.80);
                grid_idio_vol[a][g] = (pr.idio_sigma_5m[t] * ann_factor_5m).clamp(0.08, 3.50);
                grid_beta_btc[a][g] = if a == 0 { 1.0 } else { pr.beta_btc[t] };

                let qv_24h = (pr.ewma_qvol[t] as f64) * 288.0;
                let gap_bps = pr.ewma_tick_gap_bps[t];
                let o_arr = ser.open[t + 1];
                let liq_ok = !enforce_real_liq_gate
                    || (qv_24h >= 12_000_000.0 && gap_bps <= 10.0 && o_arr >= 0.01);
                grid_tradable[a][g] = u8::from(active_now && !delist_now && liq_ok);

                if active_now {
                    grid_linear_feats[a][g] = [
                        pr.z_ret(t, 288),
                        pr.z_ofi(t, 48),
                        pr.z_basis(t, 96),
                        pr.z_oi_delta(t, 96),
                        pr.z_idio_ret(btc_pr, t, 48),
                    ];
                    step_return_1[a][g] =
                        pr.forward_open_return(ser, t, GRID_STRIDE).unwrap_or(0.0);
                }

                let f_sum =
                    pr.pref_funding[(t + 1 + GRID_STRIDE).min(n_bars)] - pr.pref_funding[t + 1];
                step_funding[a][g] = f_sum as f32;

                // Uncapped all-in Taker execution cost (`5.0 bps fee + uncapped tick spread + GK vol shock + 24h liquidity impact`)
                let vol_shock = (pr.gk_5m[t] / pr.sigma_5m[t].max(1e-5)).clamp(0.5, 4.0);
                let tick_slip = 0.85 * gap_bps; // UNCAPPED! Sub-penny wide-tick coins pay their full tick spread!
                let liq_impact_bps = if enforce_real_liq_gate {
                    ((10_000_000.0 / qv_24h.max(250_000.0))
                        .sqrt()
                        .clamp(0.30, 35.0)
                        * 0.80) as f32
                } else {
                    0.35f32
                };
                let total_bps =
                    5.0 + tier_spread_bps.max(tick_slip) + 0.85 * vol_shock + liq_impact_bps;
                step_taker_cost[a][g] = total_bps * 1e-4;

                // Strict 1-minute-only post-only passive Maker fill check (`first 5 minutes`, `>= 1.5 bps` queue-clearing trade-through!)
                let delta = (0.00020f32).max(gap_bps * 0.55 * 1e-4).min(0.00080);
                step_maker_offset[a][g] = delta;
                if active_now && o_arr > 1e-8 {
                    let ts_entry = univ.timestamps_sec[t + 1];
                    if let Some((om_store, om_a)) = one_m_asset
                        && let Some(m0) = om_store.idx_of_ts(ts_entry)
                        && m0 + 5 <= om_store.num_bars
                    {
                        let mut buy_filled = false;
                        let mut sell_filled = false;
                        let queue_through = 0.00015f32; // strict 1.5 bps trade-through past limit price to clear FIFO queue
                        let buy_trig = o_arr * (1.0 - delta - queue_through);
                        let sell_trig = o_arr * (1.0 + delta + queue_through);
                        for mk in m0..(m0 + 5) {
                            if om_a.low[mk] > 0.0 && om_a.low[mk] <= buy_trig {
                                buy_filled = true;
                            }
                            if om_a.high[mk] >= sell_trig {
                                sell_filled = true;
                            }
                        }
                        step_maker_fill_mask[a][g] =
                            u8::from(buy_filled) | (u8::from(sell_filled) << 1) | 4u8;
                    }
                }
            }
        }

        let mut fwd_returns = vec![vec![vec![0.0f32; n_grid]; n_assets]; HORIZON_STEPS.len()];
        let mut fwd_idio_returns = vec![vec![vec![0.0f32; n_grid]; n_assets]; HORIZON_STEPS.len()];
        for (hi, &h_steps) in HORIZON_STEPS.iter().enumerate() {
            let h_5m = h_steps * GRID_STRIDE;
            for g in 0..n_grid {
                let t = grid_t5m[g];
                let r_btc = prims[0]
                    .forward_open_return(&univ.assets[0], t, h_5m)
                    .unwrap_or(0.0);
                for a in 0..n_assets {
                    if grid_active[a][g] != 0 {
                        let ra = prims[a]
                            .forward_open_return(&univ.assets[a], t, h_5m)
                            .unwrap_or(0.0);
                        fwd_returns[hi][a][g] = ra;
                        fwd_idio_returns[hi][a][g] = if a == 0 {
                            0.0
                        } else {
                            (ra - grid_beta_btc[a][g] * r_btc).clamp(-0.85, 2.0)
                        };
                    }
                }
            }
        }

        let xs_snaps: Vec<XsSnap> = par::jobs(
            n_grid,
            threads,
            || (),
            |_, g| {
                let t = grid_t5m[g];
                let mut cnt = 0.0f32;
                let (mut r1, mut r4, mut r16, mut o1, mut o4, mut gk, mut bas, mut fnd, mut oid) = (
                    0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32,
                );
                let (mut pos_r, mut pos_o) = (0.0f32, 0.0f32);
                let mut r1_buf = [0.0f32; 64];
                let mut r4_buf = [0.0f32; 64];
                let mut active_n = 0usize;

                for a in 0..n_assets {
                    if grid_active[a][g] == 0 {
                        continue;
                    }
                    let zr1 = prims[a].z_ret(t, 12);
                    let zr4 = prims[a].z_ret(t, 48);
                    let zr16 = prims[a].z_ret(t, 192);
                    let zo1 = prims[a].z_ofi(t, 12);
                    let zo4 = prims[a].z_ofi(t, 48);
                    r1 += zr1;
                    r4 += zr4;
                    r16 += zr16;
                    o1 += zo1;
                    o4 += zo4;
                    gk += prims[a].z_gk_ratio(t, 24);
                    bas += prims[a].z_basis(t, 12);
                    fnd += prims[a].z_funding(t, 96);
                    oid += prims[a].z_oi_delta(t, 24);
                    if zr1 > 0.0 {
                        pos_r += 1.0;
                    }
                    if zo1 > 0.0 {
                        pos_o += 1.0;
                    }
                    if active_n < 64 {
                        r1_buf[active_n] = zr1;
                        r4_buf[active_n] = zr4;
                        active_n += 1;
                    }
                    cnt += 1.0;
                }
                let na = cnt.max(1.0);
                r1 /= na;
                r4 /= na;
                r16 /= na;
                o1 /= na;
                o4 /= na;
                gk /= na;
                bas /= na;
                fnd /= na;
                oid /= na;
                let d1 = (0..active_n).map(|i| (r1_buf[i] - r1).powi(2)).sum::<f32>() / na;
                let d4 = (0..active_n).map(|i| (r4_buf[i] - r4).powi(2)).sum::<f32>() / na;
                let eth_idx = if n_assets > 1 { 1 } else { 0 };
                XsSnap {
                    mkt_r1h: r1,
                    mkt_r4h: r4,
                    mkt_r16h: r16,
                    mkt_ofi1h: o1,
                    mkt_ofi4h: o4,
                    mkt_gk2h: gk,
                    mkt_basis1h: bas,
                    mkt_funding: fnd,
                    mkt_oi2h: oid,
                    disp_1h: (d1.sqrt() * 2.2 - 1.4).clamp(-3.5, 3.5),
                    disp_4h: (d4.sqrt() * 2.2 - 1.4).clamp(-3.5, 3.5),
                    breadth_r1h: ((pos_r / na - 0.5) * 5.0).clamp(-3.5, 3.5),
                    breadth_ofi1h: ((pos_o / na - 0.5) * 5.0).clamp(-3.5, 3.5),
                    btc_r30m: prims[0].z_ret(t, 6),
                    btc_r2h: prims[0].z_ret(t, 24),
                    eth_btc_4h: (prims[eth_idx].z_ret(t, 48) - prims[0].z_ret(t, 48))
                        .clamp(-3.5, 3.5),
                }
            },
        );

        Self {
            grid_t5m,
            grid_ts_sec,
            prims,
            xs_snaps,
            grid_active,
            grid_tradable,
            grid_delist_exit,
            grid_ann_vol,
            grid_idio_vol,
            grid_beta_btc,
            grid_linear_feats,
            step_return_1,
            step_funding,
            step_taker_cost,
            step_maker_fill_mask,
            step_maker_offset,
            fwd_returns,
            fwd_idio_returns,
        }
    }

    /// Streams & encodes a single 2,048-bit lens across all assets in parallel (`~1.1 GB` transient buffer for 36 coins x 7y, freed right after scan!).
    pub fn encode_lens(&self, univ: &MarketUniverse, lens: LensId, threads: usize) -> Vec<Vec<u8>> {
        let n_grid = self.grid_t5m.len();
        let count = if lens.is_global_market_lens() {
            1
        } else {
            univ.num_assets()
        };
        par::jobs(
            count,
            threads,
            || (),
            |_, a| {
                let mut buf = vec![0u8; n_grid * 256];
                let one_m_pair = univ.one_min.as_ref().and_then(|om| {
                    om.assets
                        .get(a)
                        .filter(|x| x.symbol == univ.assets[a].symbol)
                        .map(|x| (om.as_ref(), x))
                });
                for g in 0..n_grid {
                    if !lens.is_global_market_lens() && self.grid_active[a][g] == 0 {
                        continue;
                    }
                    let t = self.grid_t5m[g];
                    let ts = self.grid_ts_sec[g];
                    let m1_slice = one_m_pair
                        .and_then(|(st, oa)| st.idx_of_ts(ts).map(|m_idx| (oa, m_idx + 4)));
                    let row = encode_single_point(
                        lens,
                        a,
                        t,
                        ts,
                        univ,
                        &self.prims,
                        &self.xs_snaps[g],
                        m1_slice,
                    );
                    buf[g * 256..(g + 1) * 256].copy_from_slice(&row);
                }
                buf
            },
        )
    }

    /// Encodes a single `(asset, grid_idx)` 2,048-bit fingerprint on demand (used for live scanner & showcase dossiers).
    pub fn encode_one_bar(
        &self,
        univ: &MarketUniverse,
        lens: LensId,
        a: usize,
        g: usize,
    ) -> [u8; 256] {
        if !lens.is_global_market_lens() && self.grid_active[a][g] == 0 {
            return [0u8; 256];
        }
        let t = self.grid_t5m[g];
        let ts = self.grid_ts_sec[g];
        let m1_slice = univ.one_min.as_ref().and_then(|om| {
            om.assets
                .get(a)
                .filter(|x| x.symbol == univ.assets[a].symbol)
                .and_then(|oa| om.idx_of_ts(ts).map(|m_idx| (oa, m_idx + 4)))
        });
        encode_single_point(
            lens,
            a,
            t,
            ts,
            univ,
            &self.prims,
            &self.xs_snaps[g],
            m1_slice,
        )
    }

    /// Encodes the live latest 5m tail bar `t_now` for real-time `fastscan quant-live` queries!
    pub fn encode_live_tail_bar(
        &self,
        univ: &MarketUniverse,
        lens: LensId,
        a: usize,
        t_now: usize,
        g_ref: usize,
    ) -> [u8; 256] {
        let t = t_now.min(univ.num_bars().saturating_sub(1));
        if !lens.is_global_market_lens() && !univ.assets[a].is_active(t) {
            return [0u8; 256];
        }
        let ts = univ.timestamps_sec[t];
        let g = g_ref.min(self.xs_snaps.len().saturating_sub(1));
        encode_single_point(lens, a, t, ts, univ, &self.prims, &self.xs_snaps[g], None)
    }

    /// Releases multi-gigabyte 5m prefix arrays once 2,048-bit analog retrieval finishes, freeing RAM for 1,152+ backtests.
    pub fn release_heavy_primitives(&mut self) {
        self.prims = Vec::new();
        self.xs_snaps = Vec::new();
    }
}

#[derive(Clone, Copy, Default)]
struct XsSnap {
    mkt_r1h: f32,
    mkt_r4h: f32,
    mkt_r16h: f32,
    mkt_ofi1h: f32,
    mkt_ofi4h: f32,
    mkt_gk2h: f32,
    mkt_basis1h: f32,
    mkt_funding: f32,
    mkt_oi2h: f32,
    disp_1h: f32,
    disp_4h: f32,
    breadth_r1h: f32,
    breadth_ofi1h: f32,
    btc_r30m: f32,
    btc_r2h: f32,
    eth_btc_4h: f32,
}

const SCALES_10: [usize; 10] = [12, 24, 48, 96, 144, 192, 288, 576, 1008, 2016];

fn encode_single_point(
    lens: LensId,
    a: usize,
    t: usize,
    ts_sec: i64,
    univ: &MarketUniverse,
    prims: &[CausalAssetPrimitives],
    xs: &XsSnap,
    one_min_end: Option<(&OneMinAsset, usize)>,
) -> [u8; 256] {
    let p = &prims[a];
    let btc = &prims[0];
    let c_t = univ.assets[a].close[t];

    match lens {
        LensId::CmacPriceMom => {
            let mut f = [0.0f32; 32];
            for (i, &w) in SCALES_10.iter().enumerate() {
                f[i] = p.z_ret(t, w);
            }
            for i in 0..9 {
                f[10 + i] = (f[i] - 0.65 * f[i + 1]).clamp(-3.5, 3.5);
            }
            for (i, &w) in [24usize, 48, 96, 192, 384, 864].iter().enumerate() {
                f[19 + i] = p.z_vwap_dev(t, c_t, w);
            }
            for (i, &w) in [48usize, 144, 288, 576].iter().enumerate() {
                let net = (p.log_close[t] - p.log_close[t.saturating_sub(w)]).abs();
                let mut gross = 1e-8f64;
                for k in (t + 1).saturating_sub(w)..=t {
                    gross += (p.log_close[k] - p.log_close[k.saturating_sub(1)]).abs();
                }
                let eff = (net / gross) * (w as f64).sqrt();
                f[25 + i] = ((eff - 0.85) * 2.2).clamp(-3.5, 3.5) as f32;
            }
            for (i, &w) in [96usize, 288, 864].iter().enumerate() {
                let s = (t + 1).saturating_sub(w);
                let mut hi = f32::NEG_INFINITY;
                let mut lo = f32::INFINITY;
                for k in s..=t {
                    hi = hi.max(univ.assets[a].high[k]);
                    lo = lo.min(univ.assets[a].low[k]);
                }
                let loc = if hi > lo { (c_t - lo) / (hi - lo) } else { 0.5 };
                f[29 + i] = (loc - 0.5) * 5.0;
            }
            encode_cmac_32(&f)
        }

        LensId::CmacOrderflowOfi => {
            let mut f = [0.0f32; 32];
            let wins = [12usize, 24, 48, 96, 144, 192, 288, 576, 864, 1440];
            for (i, &w) in wins.iter().enumerate() {
                f[i] = p.z_ofi(t, w);
            }
            for (i, &w) in [12usize, 24, 48, 96, 192, 288, 576, 864].iter().enumerate() {
                f[10 + i] = (p.z_ofi(t, w) - p.z_ret(t, w)).clamp(-3.5, 3.5);
            }
            f[18] = f[1] - f[4];
            f[19] = f[2] - f[6];
            f[20] = f[3] - f[8];
            for (i, &w) in [12usize, 48, 144, 288, 576].iter().enumerate() {
                f[21 + i] = p.z_whale_trade(t, w);
            }
            for (i, &w) in [12usize, 48, 144, 288].iter().enumerate() {
                f[26 + i] = p.z_vol_surge(t, w);
            }
            f[30] = (f[2] * (1.0 + 0.35 * f[26].max(0.0))).clamp(-3.5, 3.5);
            f[31] = (f[4] * (1.0 + 0.35 * f[27].max(0.0))).clamp(-3.5, 3.5);
            encode_cmac_32(&f)
        }

        LensId::CmacVolWick => {
            let mut f = [0.0f32; 32];
            for (i, &w) in SCALES_10.iter().enumerate() {
                f[i] = p.z_gk_ratio(t, w);
            }
            f[10] = f[1] - f[5];
            f[11] = f[2] - f[6];
            f[12] = f[3] - f[7];
            f[13] = f[4] - f[8];
            f[14] = f[5] - f[9];
            for (i, &w) in [12usize, 24, 48, 96, 144, 192, 288, 576].iter().enumerate() {
                f[15 + i] = p.z_wick(t, w);
            }
            for (i, &w) in [12usize, 24, 48, 96, 192].iter().enumerate() {
                f[23 + i] = (p.z_wick(t, w) - 0.65 * p.z_ret(t, w)).clamp(-3.5, 3.5);
            }
            f[28] = p.z_vol_surge(t, 24);
            f[29] = p.z_vol_surge(t, 96);
            f[30] = (p.z_ret(t, 24).abs() * (1.0 + 0.3 * f[28].max(0.0)) - 1.2).clamp(-3.5, 3.5);
            f[31] = (p.z_ret(t, 96).abs() * (1.0 + 0.3 * f[29].max(0.0)) - 1.2).clamp(-3.5, 3.5);
            encode_cmac_32(&f)
        }

        LensId::CmacFullState => {
            let mut f = [0.0f32; 32];
            for (i, &w) in [12usize, 24, 48, 96, 192, 288, 576, 1152]
                .iter()
                .enumerate()
            {
                f[i] = p.z_ret(t, w);
            }
            for (i, &w) in [12usize, 48, 192, 576].iter().enumerate() {
                f[8 + i] = p.z_ofi(t, w);
                f[12 + i] = (p.z_ofi(t, w) - p.z_ret(t, w)).clamp(-3.5, 3.5);
            }
            for (i, &w) in [24usize, 96, 288, 864].iter().enumerate() {
                f[16 + i] = p.z_gk_ratio(t, w);
            }
            f[20] = p.z_wick(t, 48);
            f[21] = p.z_basis(t, 48);
            f[22] = p.z_funding(t, 288);
            f[23] = p.z_oi_delta(t, 96);
            f[24] = p.z_vwap_dev(t, c_t, 96);
            f[25] = p.z_vwap_dev(t, c_t, 288);
            f[26] = p.z_vol_surge(t, 48);
            f[27] = p.z_whale_trade(t, 96);
            f[28] = xs.mkt_r4h;
            f[29] = xs.mkt_ofi4h;
            f[30] = xs.disp_4h;
            f[31] = xs.mkt_funding;
            encode_cmac_32(&f)
        }

        LensId::HaarIntraday2D => {
            // 16-hour multi-channel 2-D Haar spectrogram (`32 x 30m` steps)
            let mut patch = [0.0f32; 256];
            for col in 0..32usize {
                let k = t.saturating_sub((31 - col) * 6);
                let ck = univ.assets[a].close[k];
                for (row, value) in [
                    p.z_ret(k, 6),
                    p.z_ret(k, 24),
                    p.z_ofi(k, 6),
                    p.z_ofi(k, 12) - p.z_ret(k, 12),
                    p.z_gk_ratio(k, 6),
                    p.z_vol_surge(k, 6),
                    p.z_vwap_dev(k, ck, 48),
                    p.z_wick(k, 6),
                ]
                .into_iter()
                .enumerate()
                {
                    patch[row * 32 + col] = value;
                }
            }
            encode_haar_8x32(&mut patch)
        }

        LensId::HaarSwing2D => {
            // 64-hour (2.7-day) multi-day swing 2-D Haar spectrogram (`32 x 2h` steps)
            let mut patch = [0.0f32; 256];
            for col in 0..32usize {
                let k = t.saturating_sub((31 - col) * 24);
                let ck = univ.assets[a].close[k];
                for (row, value) in [
                    p.z_ret(k, 24),
                    p.z_ret(k, 96),
                    p.z_ofi(k, 24),
                    p.z_ofi(k, 48) - p.z_ret(k, 48),
                    p.z_gk_ratio(k, 24),
                    p.z_vol_surge(k, 24),
                    p.z_vwap_dev(k, ck, 192),
                    p.z_wick(k, 24),
                ]
                .into_iter()
                .enumerate()
                {
                    patch[row * 32 + col] = value;
                }
            }
            encode_haar_8x32(&mut patch)
        }

        LensId::FlyMicrostructure => {
            let mut v = [0.0f32; 48];
            for lag in 0..12usize {
                let k = t.saturating_sub(lag * 12);
                v[lag] = p.z_ofi(k, 12);
                v[12 + lag] = p.z_ofi(k, 12) - p.z_ret(k, 12);
            }
            for (i, &w) in [24usize, 48, 96, 192, 288, 576, 864, 1440]
                .iter()
                .enumerate()
            {
                v[24 + i] = p.z_ofi(t, w);
                v[32 + i] = p.z_whale_trade(t, w);
            }
            for (i, &w) in [12usize, 48, 192, 576].iter().enumerate() {
                v[40 + i] = p.z_vol_surge(t, w);
                v[44 + i] = p.z_wick(t, w);
            }
            encode::fly_f32(&v)
        }

        LensId::FlyMultiscale => {
            let mut v = [0.0f32; 64];
            for (i, &w) in SCALES_10.iter().enumerate() {
                v[i] = p.z_ret(t, w);
                v[10 + i] = p.z_ofi(t, w);
                v[20 + i] = p.z_gk_ratio(t, w);
            }
            for (i, &w) in [24usize, 48, 96, 192, 288, 576, 1008, 2016]
                .iter()
                .enumerate()
            {
                v[30 + i] = p.z_vwap_dev(t, c_t, w);
                v[38 + i] = p.z_vol_surge(t, w);
                let r = p.z_ret(t, w);
                let o = p.z_ofi(t, w);
                let g = p.z_gk_ratio(t, w);
                v[46 + i] = (r * o * 0.5).clamp(-4.0, 4.0);
                v[54 + i] = (r * g * 0.5).clamp(-4.0, 4.0);
            }
            v[62] = xs.mkt_r16h;
            v[63] = xs.mkt_ofi4h;
            encode::fly_f32(&v)
        }

        LensId::OphTapeGrammar => {
            // 20-hour hourly orderflow & price tape grammar (`20 x 1h` steps)
            let mut sq_e = 0.0f32;
            for idx in 0..20usize {
                let k = t.saturating_sub((19 - idx) * 12);
                let r = p.z_ret(k, 12);
                let o = p.z_ofi(k, 12);
                sq_e += r * r + o * o;
            }
            let rms_e = (sq_e / 40.0).sqrt();
            if rms_e < 0.35 {
                return [0u8; 256];
            }
            let inv_e = 0.75 / rms_e;
            let mut r_b = [0u64; 20];
            let mut o_b = [0u64; 20];
            let mut v_b = [0u64; 20];
            let mut w_b = [0u64; 20];
            for idx in 0..20usize {
                let k = t.saturating_sub((19 - idx) * 12);
                let r = p.z_ret(k, 12) * inv_e;
                let o = p.z_ofi(k, 12) * inv_e;
                let vs = p.z_vol_surge(k, 12);
                let wk = p.z_wick(k, 12);
                r_b[idx] = if r < -0.55 {
                    0
                } else if r <= 0.55 {
                    1
                } else {
                    2
                };
                o_b[idx] = if o < -0.45 {
                    0
                } else if o <= 0.45 {
                    1
                } else {
                    2
                };
                v_b[idx] = if vs > 0.45 { 1 } else { 0 };
                w_b[idx] = if wk < -0.55 {
                    0
                } else if wk <= 0.55 {
                    1
                } else {
                    2
                };
            }
            let mut shingles = Vec::with_capacity(64);
            for idx in 0..20usize {
                let q = (idx / 5) as u64;
                shingles.push(encode::mix64(
                    0x1100_0000 ^ (q << 16) ^ (r_b[idx] << 4) ^ o_b[idx],
                ));
                shingles.push(encode::mix64(
                    0x1200_0000 ^ (q << 16) ^ (o_b[idx] << 4) ^ (v_b[idx] << 2) ^ w_b[idx],
                ));
            }
            for i in 0..19usize {
                let h = (i / 10) as u64;
                shingles.push(encode::mix64(
                    0x2100_0000 ^ (h << 16) ^ (r_b[i] << 4) ^ r_b[i + 1],
                ));
                shingles.push(encode::mix64(
                    0x2200_0000 ^ (h << 16) ^ (o_b[i] << 4) ^ o_b[i + 1],
                ));
            }
            for i in 0..18usize {
                let h = (i / 9) as u64;
                shingles.push(encode::mix64(
                    0x3100_0000 ^ (h << 16) ^ (r_b[i] << 4) ^ r_b[i + 2],
                ));
                shingles.push(encode::mix64(
                    0x3200_0000 ^ (h << 16) ^ (o_b[i] << 4) ^ o_b[i + 2],
                ));
            }
            encode::oph_shingles(&shingles)
        }

        LensId::OphMultiscaleRegime => {
            let octaves = [12usize, 24, 48, 96, 192, 384, 768, 1536];
            let mut r_v = [0.0f32; 8];
            let mut o_v = [0.0f32; 8];
            let mut g_v = [0.0f32; 8];
            let mut sq = 0.0f32;
            for (i, &w) in octaves.iter().enumerate() {
                r_v[i] = p.z_ret(t, w);
                o_v[i] = p.z_ofi(t, w);
                g_v[i] = p.z_gk_ratio(t, w);
                sq += r_v[i] * r_v[i] + o_v[i] * o_v[i];
            }
            let rms = (sq / 16.0).sqrt();
            if rms < 0.35 {
                return [0u8; 256];
            }
            let inv = 1.0 / rms;
            let q5 = |x: f32| -> u64 {
                let z = x * inv;
                if z < -1.1 {
                    0
                } else if z < -0.35 {
                    1
                } else if z <= 0.35 {
                    2
                } else if z <= 1.1 {
                    3
                } else {
                    4
                }
            };
            let mut r_c = [0u64; 8];
            let mut o_c = [0u64; 8];
            let mut shingles = Vec::with_capacity(56);
            for i in 0..8usize {
                r_c[i] = q5(r_v[i]);
                o_c[i] = q5(o_v[i]);
                let gc = if g_v[i] < -0.45 {
                    0u64
                } else if g_v[i] <= 0.45 {
                    1
                } else {
                    2
                };
                let iu = i as u64;
                shingles.push(encode::mix64(0x5100_0000 ^ (iu << 16) ^ (r_c[i] << 4) ^ gc));
                shingles.push(encode::mix64(0x5200_0000 ^ (iu << 16) ^ (o_c[i] << 4) ^ gc));
                shingles.push(encode::mix64(
                    0x5400_0000 ^ (iu << 16) ^ (r_c[i] << 4) ^ o_c[i],
                ));
            }
            for i in 0..7usize {
                for j in (i + 1)..8usize {
                    let pair_id = ((i * 8 + j) as u64) << 16;
                    shingles.push(encode::mix64(
                        0x6100_0000 ^ pair_id ^ (r_c[i] << 4) ^ r_c[j],
                    ));
                    shingles.push(encode::mix64(
                        0x6200_0000 ^ pair_id ^ (o_c[i] << 4) ^ o_c[j],
                    ));
                }
            }
            encode::oph_shingles(&shingles)
        }

        LensId::ConjFactorBits => {
            if p.z_ret(t, 12).abs() + p.z_ofi(t, 12).abs() + p.z_ret(t, 48).abs() < 0.45 {
                return [0u8; 256];
            }
            let mut dense = [0u8; 16];
            let mut bit = 0usize;
            let mut push = |cond: bool| {
                if bit < 128 && cond {
                    dense[bit >> 3] |= 1u8 << (bit & 7);
                }
                bit += 1;
            };
            for &w in &SCALES_10 {
                let zr = p.z_ret(t, w);
                let zo = p.z_ofi(t, w);
                let zg = p.z_gk_ratio(t, w);
                push(zr > 0.0);
                push(zr > 0.65);
                push(zr < -0.65);
                push(zo > 0.0);
                push(zo > 0.55);
                push(zo < -0.55);
                push(zo > zr);
                push(zg > 0.0);
            }
            for &w in &[24usize, 48, 96, 192, 288, 576, 864, 1440] {
                push(p.z_vwap_dev(t, c_t, w) > 0.0);
                push(p.z_vol_surge(t, w) > 0.0);
                push(p.z_basis(t, w) > 0.0);
                push(p.z_wick(t, w) > 0.0);
            }
            push(p.z_funding(t, 96) > 0.0);
            push(p.z_funding(t, 288) > 0.5);
            push(p.z_oi_delta(t, 24) > 0.0);
            push(p.z_oi_delta(t, 96) > 0.0);
            push(xs.mkt_r1h > 0.0);
            push(xs.mkt_r4h > 0.0);
            push(xs.mkt_ofi1h > 0.0);
            push(xs.mkt_basis1h > 0.0);
            push(xs.mkt_funding > 0.0);
            push(xs.disp_1h > 0.0);
            push(xs.breadth_r1h > 0.0);
            push(xs.breadth_ofi1h > 0.0);
            push(xs.btc_r30m > 0.0);
            push(xs.btc_r2h > 0.0);
            let utc_h = ((ts_sec.rem_euclid(86_400)) / 3600) as usize;
            push((13..=21).contains(&utc_h));
            push((ts_sec.rem_euclid(28_800)) >= 21_600);
            encode::from_dense_bits(&dense)
        }

        LensId::CrossMarketMacro => {
            let mut f = [0.0f32; 32];
            let na = univ.num_assets();
            // Sample 7 flagship liquid perps + 11 aggregate 36-coin breadth/basis/funding/OI macro tracks
            for k in 0..7usize {
                let idx = k % na;
                f[k * 3] = prims[idx].z_ret(t, 12);
                f[k * 3 + 1] = prims[idx].z_ret(t, 48);
                f[k * 3 + 2] = prims[idx].z_ofi(t, 12);
            }
            f[21] = xs.mkt_r1h;
            f[22] = xs.mkt_r4h;
            f[23] = xs.mkt_r16h;
            f[24] = xs.mkt_ofi1h;
            f[25] = xs.mkt_ofi4h;
            f[26] = xs.mkt_gk2h;
            f[27] = xs.mkt_basis1h;
            f[28] = xs.mkt_funding;
            f[29] = xs.mkt_oi2h;
            f[30] = xs.disp_1h;
            f[31] = xs.breadth_r1h;
            encode_cmac_32(&f)
        }

        LensId::CrossRelValSpread => {
            let mut f = [0.0f32; 32];
            let wins = [12usize, 24, 48, 96, 192, 384, 768, 1536];
            for (i, &w) in wins.iter().enumerate() {
                f[i] = p.z_idio_ret(btc, t, w);
                f[8 + i] = (p.z_ofi(t, w) - btc.z_ofi(t, w)).clamp(-3.5, 3.5);
            }
            f[16] = (p.z_ret(t, 24) - xs.mkt_r1h).clamp(-3.5, 3.5);
            f[17] = (p.z_ret(t, 48) - xs.mkt_r4h).clamp(-3.5, 3.5);
            f[18] = (p.z_ret(t, 192) - xs.mkt_r16h).clamp(-3.5, 3.5);
            f[19] = (p.z_ofi(t, 48) - xs.mkt_ofi4h).clamp(-3.5, 3.5);
            f[20] = (p.z_basis(t, 48) - xs.mkt_basis1h).clamp(-3.5, 3.5);
            f[21] = (p.z_funding(t, 288) - xs.mkt_funding).clamp(-3.5, 3.5);
            f[22] = xs.btc_r2h;
            f[23] = xs.eth_btc_4h;
            f[24] = xs.mkt_ofi4h;
            f[25] = xs.mkt_r4h;
            f[26] = xs.mkt_r16h;
            f[27] = xs.disp_4h;
            f[28] = xs.mkt_funding;
            f[29] = xs.breadth_r1h;
            f[30] = p.z_vwap_dev(t, c_t, 144);
            f[31] = p.z_vol_surge(t, 48);
            encode_cmac_32(&f)
        }

        LensId::SessionFundingClock => {
            let mut f = [0.0f32; 32];
            let day_phase = (ts_sec.rem_euclid(86_400) as f64 / 86_400.0) * std::f64::consts::TAU;
            let fund_sec = ts_sec.rem_euclid(28_800) as f64;
            let fund_phase = (fund_sec / 28_800.0) * std::f64::consts::TAU;
            let fund_urgency = ((fund_sec / 28_800.0) * 2.2 - 1.1) as f32;

            f[0] = (day_phase.sin() * 0.95) as f32;
            f[1] = (day_phase.cos() * 0.95) as f32;
            f[2] = (fund_phase.sin() * 0.95) as f32;
            f[3] = (fund_phase.cos() * 0.95) as f32;
            f[4] = fund_urgency;
            for (i, &w) in [12usize, 24, 48, 96, 192, 384, 864].iter().enumerate() {
                f[5 + i] = p.z_ret(t, w);
                f[12 + i] = p.z_ofi(t, w);
            }
            f[19] = p.z_funding(t, 96);
            f[20] = p.z_funding(t, 288);
            f[21] = p.z_basis(t, 24);
            f[22] = p.z_basis(t, 96);
            for (i, &w) in [24usize, 96, 192, 576].iter().enumerate() {
                f[23 + i] = p.z_vwap_dev(t, c_t, w);
            }
            f[27] = p.z_gk_ratio(t, 48);
            f[28] = p.z_oi_delta(t, 96);
            f[29] = p.z_vol_surge(t, 48);
            f[30] = p.z_funding(t, 864);
            f[31] = (fund_urgency.max(0.0) * p.z_funding(t, 288) * 0.85).clamp(-3.5, 3.5);
            encode_cmac_32(&f)
        }

        // ================== DERIVATIVES, BETA-NEUTRAL & 1-MINUTE LENSES (L15..L22) ==================
        LensId::DerivBasisCarry => {
            // Perp-vs-Spot Premium Basis Dislocation & Realized Funding Carry Squeeze Tensor (`1h .. 7d`)
            let mut f = [0.0f32; 32];
            for (i, &w) in [12usize, 24, 48, 96, 192, 288, 576, 1152]
                .iter()
                .enumerate()
            {
                f[i] = p.z_basis(t, w);
            }
            // Basis term-structure slope (acute 1h-4h perp discount/premium vs 24h-96h baseline)
            f[8] = f[0] - f[5];
            f[9] = f[1] - f[6];
            f[10] = f[2] - f[7];
            // Realized funding carry term structure (8h, 24h, 72h, 7d)
            f[11] = p.z_funding(t, 96);
            f[12] = p.z_funding(t, 288);
            f[13] = p.z_funding(t, 864);
            f[14] = p.z_funding(t, 2016);
            f[15] = f[11] - f[13]; // funding acceleration
            // Basis-vs-Price & Basis-vs-TakerOFI Squeeze Divergences (`2h .. 48h`)!
            for (i, &w) in [24usize, 48, 96, 192, 576].iter().enumerate() {
                f[16 + i] = (p.z_ret(t, w) - p.z_basis(t, w)).clamp(-3.5, 3.5);
                f[21 + i] = (p.z_ofi(t, w) - p.z_basis(t, w)).clamp(-3.5, 3.5);
            }
            // Cross-sectional basis & funding relative to 36-coin market average
            f[26] = (p.z_basis(t, 24) - xs.mkt_basis1h).clamp(-3.5, 3.5);
            f[27] = (p.z_basis(t, 96) - xs.mkt_basis1h).clamp(-3.5, 3.5);
            f[28] = (p.z_funding(t, 288) - xs.mkt_funding).clamp(-3.5, 3.5);
            f[29] = xs.mkt_basis1h;
            f[30] = xs.mkt_funding;
            f[31] = p.z_vol_surge(t, 48);
            encode_cmac_32(&f)
        }

        LensId::DerivOiSqueeze => {
            // Strictly gate Open-Interest Squeeze fingerprints to bars/coins where real 5m OI metrics exist!
            if p.has_oi[t] == 0 {
                return [0u8; 256];
            }
            // Open-Interest Buildup, Top-Trader Positioning Crowding & Liquidation Flush Tensor (`1h .. 5d`)
            let mut f = [0.0f32; 32];
            for (i, &w) in [12usize, 24, 48, 96, 192, 288, 576, 1440]
                .iter()
                .enumerate()
            {
                f[i] = p.z_oi_delta(t, w);
            }
            for (i, &w) in [24usize, 48, 96, 192, 576].iter().enumerate() {
                let doi = p.z_oi_delta(t, w);
                let zr = p.z_ret(t, w);
                f[8 + i] = (doi * zr * 0.55).clamp(-3.5, 3.5);
                f[13 + i] = (zr - doi).clamp(-3.5, 3.5);
            }
            f[18] = p.ls_z[t];
            f[19] = p.ls_z[t.saturating_sub(96)];
            f[20] = (p.ls_z[t] - p.ls_z[t.saturating_sub(288)]).clamp(-3.5, 3.5);
            f[21] = p.z_basis(t, 24);
            f[22] = p.z_basis(t, 96);
            f[23] = p.z_funding(t, 288);
            f[24] = p.z_ofi(t, 24);
            f[25] = p.z_ofi(t, 96);
            f[26] = p.z_wick(t, 24);
            f[27] = p.z_wick(t, 96);
            f[28] = p.z_vol_surge(t, 24);
            f[29] = p.z_gk_ratio(t, 48);
            f[30] = xs.mkt_oi2h;
            f[31] = (p.z_oi_delta(t, 96) - xs.mkt_oi2h).clamp(-3.5, 3.5);
            encode_cmac_32(&f)
        }

        LensId::HaarDeriv2D => {
            // 2-D Haar Wavelet over `8 Derivatives & Orderflow Channels x 32 1h-steps` (`32h` derivatives spectrogram)
            let mut patch = [0.0f32; 256];
            for col in 0..32usize {
                let k = t.saturating_sub((31 - col) * 12);
                for (row, value) in [
                    p.z_ret(k, 12),
                    p.z_idio_ret(btc, k, 24),
                    p.z_ofi(k, 12),
                    p.z_ofi(k, 24) - p.z_ret(k, 24),
                    p.z_basis(k, 12),
                    p.z_funding(k, 96),
                    p.z_oi_delta(k, 24),
                    p.z_wick(k, 12),
                ]
                .into_iter()
                .enumerate()
                {
                    patch[row * 32 + col] = value;
                }
            }
            encode_haar_8x32(&mut patch)
        }

        LensId::FlyDerivSqueeze => {
            // 64-d Non-Linear Derivatives x Orderflow Interaction Embedding (`1h .. 5d`) -> Sparse Ternary Fly-LSH
            let mut v = [0.0f32; 64];
            let wins = [12usize, 24, 48, 96, 192, 384, 768, 1440];
            for (i, &w) in wins.iter().enumerate() {
                let zr = p.z_ret(t, w);
                let zo = p.z_ofi(t, w);
                let zb = p.z_basis(t, w);
                let zoi = p.z_oi_delta(t, w);
                v[i] = zr;
                v[8 + i] = zo;
                v[16 + i] = zb;
                v[24 + i] = zoi;
                v[32 + i] = (zo - zb).clamp(-4.0, 4.0);
                v[40 + i] = (-zb * zo * 0.5).clamp(-4.0, 4.0); // negative basis + aggressive taker buying = squeeze!
                v[48 + i] = (-zoi * zr * 0.5).clamp(-4.0, 4.0); // OI flush * directional move = cascade exhaustion!
            }
            v[56] = p.z_funding(t, 96);
            v[57] = p.z_funding(t, 288);
            v[58] = p.ls_z[t];
            v[59] = p.z_wick(t, 48);
            v[60] = xs.mkt_basis1h;
            v[61] = xs.mkt_funding;
            v[62] = xs.mkt_oi2h;
            v[63] = xs.disp_4h;
            encode::fly_f32(&v)
        }

        LensId::OphDerivShingles => {
            // Symbolic Derivatives Positioning & Squeeze Shingles across 7 multi-day horizons (`1h .. 5d`) -> `OPH-2048`
            let wins = [12usize, 24, 48, 96, 192, 576, 1440];
            let mut sq = 0.0f32;
            for &w in &wins {
                sq += p.z_ret(t, w).powi(2) + p.z_basis(t, w).powi(2) + p.z_ofi(t, w).powi(2);
            }
            let rms = (sq / 21.0).sqrt();
            if rms < 0.32 {
                return [0u8; 256];
            }
            let q3 = |x: f32, th: f32| -> u64 {
                if x < -th {
                    0
                } else if x <= th {
                    1
                } else {
                    2
                }
            };
            let mut shingles = Vec::with_capacity(56);
            let f_bin = q3(p.z_funding(t, 288), 0.55);
            let ls_bin = q3(p.ls_z[t], 0.55);
            for (i, &w) in wins.iter().enumerate() {
                let iu = i as u64;
                let rb = q3(p.z_ret(t, w), 0.50);
                let ob = q3(p.z_ofi(t, w), 0.45);
                let bb = q3(p.z_basis(t, w), 0.50);
                let oib = q3(p.z_oi_delta(t, w), 0.45);
                shingles.push(encode::mix64(0x7100_0000 ^ (iu << 16) ^ (rb << 4) ^ bb));
                shingles.push(encode::mix64(0x7200_0000 ^ (iu << 16) ^ (ob << 4) ^ bb));
                shingles.push(encode::mix64(0x7300_0000 ^ (iu << 16) ^ (rb << 4) ^ oib));
                shingles.push(encode::mix64(0x7400_0000 ^ (iu << 16) ^ (bb << 4) ^ f_bin));
                shingles.push(encode::mix64(0x7500_0000 ^ (iu << 16) ^ (ob << 4) ^ ls_bin));
            }
            encode::oph_shingles(&shingles)
        }

        LensId::BetaNeutralResid36 => {
            // Pure Market-Neutral / BTC-Beta-Orthogonalized Idiosyncratic State Tensor (`1h .. 5d`) across 36 Perpetuals!
            let mut f = [0.0f32; 32];
            for (i, &w) in [12usize, 24, 48, 96, 192, 384, 768, 1440]
                .iter()
                .enumerate()
            {
                f[i] = p.z_idio_ret(btc, t, w);
                f[8 + i] = (p.z_ofi(t, w) - btc.z_ofi(t, w)).clamp(-3.5, 3.5);
            }
            for i in 0..6usize {
                f[16 + i] = (f[8 + i] - f[i]).clamp(-3.5, 3.5);
            }
            f[22] = (p.z_basis(t, 24) - xs.mkt_basis1h).clamp(-3.5, 3.5);
            f[23] = (p.z_basis(t, 96) - xs.mkt_basis1h).clamp(-3.5, 3.5);
            f[24] = (p.z_basis(t, 288) - xs.mkt_basis1h).clamp(-3.5, 3.5);
            f[25] = (p.z_funding(t, 96) - xs.mkt_funding).clamp(-3.5, 3.5);
            f[26] = (p.z_funding(t, 288) - xs.mkt_funding).clamp(-3.5, 3.5);
            f[27] = if p.has_oi[t] != 0 {
                (p.z_oi_delta(t, 96) - xs.mkt_oi2h).clamp(-3.5, 3.5)
            } else {
                (p.z_vol_surge(t, 96) - btc.z_vol_surge(t, 96)).clamp(-3.5, 3.5)
            };
            f[28] = (p.z_vwap_dev(t, c_t, 96) - btc.z_vwap_dev(t, univ.assets[0].close[t], 96))
                .clamp(-3.5, 3.5);
            f[29] = (p.z_vol_surge(t, 48) - btc.z_vol_surge(t, 48)).clamp(-3.5, 3.5);
            f[30] = (p.z_wick(t, 48) - btc.z_wick(t, 48)).clamp(-3.5, 3.5);
            f[31] = (p.z_ret(t, 192) - xs.mkt_r16h).clamp(-3.5, 3.5);
            encode_cmac_32(&f)
        }

        LensId::AsyncLagLeader => {
            // Asynchronous Leader-Follower Contagion Tensor (`2h .. 32h` BTC/ETH lead vs Altcoin catch-up deficit!)
            let mut f = [0.0f32; 32];
            let eth = &prims[1.min(univ.num_assets() - 1)];
            f[0] = btc.z_ret(t, 24);
            f[1] = btc.z_ret(t.saturating_sub(24), 24);
            f[2] = btc.z_ret(t.saturating_sub(48), 48);
            f[3] = btc.z_ret(t.saturating_sub(96), 96);
            f[4] = btc.z_ofi(t, 24);
            f[5] = btc.z_ofi(t.saturating_sub(24), 24);
            f[6] = eth.z_ret(t, 24);
            f[7] = eth.z_ret(t.saturating_sub(24), 24);
            f[8] = eth.z_ofi(t, 24);
            f[9] = xs.mkt_r4h;
            f[10] = xs.mkt_ofi4h;
            f[11] = xs.breadth_r1h;
            f[12] = xs.breadth_ofi1h;
            f[13] = xs.disp_4h;
            f[14] = (btc.z_ret(t, 24) - p.z_ret(t, 24)).clamp(-3.5, 3.5);
            f[15] = (btc.z_ret(t, 48) - p.z_ret(t, 48)).clamp(-3.5, 3.5);
            f[16] = (btc.z_ret(t, 96) - p.z_ret(t, 96)).clamp(-3.5, 3.5);
            f[17] = (eth.z_ret(t, 48) - p.z_ret(t, 48)).clamp(-3.5, 3.5);
            f[18] = (xs.mkt_r4h - p.z_ret(t, 48)).clamp(-3.5, 3.5);
            f[19] = (xs.mkt_r16h - p.z_ret(t, 192)).clamp(-3.5, 3.5);
            f[20] = p.z_ofi(t, 24);
            f[21] = p.z_ofi(t, 48);
            f[22] = p.z_ofi(t, 24) - p.z_ret(t, 24);
            f[23] = p.z_basis(t, 48);
            f[24] = p.z_funding(t, 288);
            f[25] = p.z_oi_delta(t, 48);
            f[26] = p.z_gk_ratio(t, 24);
            f[27] = p.z_vol_surge(t, 24);
            f[28] = p.z_whale_trade(t, 48);
            f[29] = p.z_wick(t, 24);
            f[30] = btc.z_ret(t, 192) - p.z_ret(t, 192);
            f[31] = xs.eth_btc_4h;
            encode_cmac_32(&f)
        }

        LensId::OneMinMicro16M => {
            // High-Resolution 1-Minute (`16.47M` bars!) Sub-Bar Orderflow Acceleration & Flash-Sweep Fingerprint
            let mut f = [0.0f32; 32];
            if let Some((om, m_end)) = one_min_end
                && m_end >= 60
                && m_end < om.close.len()
            {
                let sig_1m = (p.sigma_5m[t] / (5.0f32).sqrt()).max(3e-5);
                // Last 12 individual 1-minute returns & 1-minute aggressive taker OFIs!
                for k in 0..10usize {
                    let mi = m_end - k;
                    let c1 = om.close[mi].max(1e-8);
                    let c0 = om.close[mi - 1].max(1e-8);
                    f[k] = (((c1 / c0).ln()) / sig_1m).clamp(-3.5, 3.5);
                    f[10 + k] = (om.taker_ofi[mi] * 2.4).clamp(-3.5, 3.5);
                }
                // 1m volume-weighted flow over 5m, 15m, 30m, 60m + sub-bar acceleration + 1m realized bipower roughness
                let win_1m_ofi = |len: usize| -> f32 {
                    let mut sq = 0.0f64;
                    let mut qv = 0.0f64;
                    for mi in (m_end + 1 - len)..=m_end {
                        let q = om.quote_vol[mi] as f64;
                        sq += q * (om.taker_ofi[mi] as f64);
                        qv += q;
                    }
                    if qv > 1e-3 {
                        ((sq / qv) * 4.2).clamp(-3.5, 3.5) as f32
                    } else {
                        0.0
                    }
                };
                f[20] = win_1m_ofi(5);
                f[21] = win_1m_ofi(15);
                f[22] = win_1m_ofi(30);
                f[23] = win_1m_ofi(60);
                f[24] = f[20] - f[22]; // last-5m vs 30m 1m-OFI burst!
                f[25] = f[21] - f[23];
                f[26] = p.z_ret(t, 3);
                f[27] = p.z_ret(t, 12);
                f[28] = f[20] - f[26]; // 1m flow absorption divergence
                f[29] = p.z_basis(t, 6);
                f[30] = p.z_oi_delta(t, 12);
                f[31] = p.z_vol_surge(t, 3);
            } else {
                // High-frequency 5m micro fallback when outside 1m coverage
                for k in 0..8usize {
                    let tk = t.saturating_sub(k);
                    f[k] = p.z_ret(tk, 1);
                    f[8 + k] = (p.ofi_5m[tk] * 2.4).clamp(-3.5, 3.5);
                    f[16 + k] = (p.wick_asym_5m[tk] * 2.2).clamp(-3.5, 3.5);
                }
                f[24] = p.z_ofi(t, 3) - p.z_ofi(t, 12);
                f[25] = p.z_ofi(t, 3) - p.z_ret(t, 3);
                f[26] = p.z_whale_trade(t, 3);
                f[27] = p.z_vol_surge(t, 3);
                f[28] = p.z_basis(t, 3);
                f[29] = p.z_oi_delta(t, 6);
                f[30] = p.z_gk_ratio(t, 3);
                f[31] = xs.btc_r30m;
            }
            encode_cmac_32(&f)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::shared;

    #[test]
    fn cmac_and_haar_preserve_isometric_popcount_and_locality() {
        let a: [f32; 32] = std::array::from_fn(|i| ((i as f32) * 0.31).sin() * 1.8);
        let b: [f32; 32] = std::array::from_fn(|i| ((i as f32) * 0.31).sin() * 1.8 + 0.14);
        let c: [f32; 32] = std::array::from_fn(|i| -((i as f32) * 0.31).sin() * 2.2);
        let (fa, fb, fc) = (encode_cmac_32(&a), encode_cmac_32(&b), encode_cmac_32(&c));
        assert_eq!(shared(&fa, &fa), 160);
        assert_eq!(shared(&fb, &fb), 160);
        assert_eq!(shared(&fc, &fc), 160);
        let j_ab = shared(&fa, &fb) as f32 / (320 - shared(&fa, &fb)) as f32;
        let j_ac = shared(&fa, &fc) as f32 / (320 - shared(&fa, &fc)) as f32;
        assert!(j_ab > 0.55, "close states should have J > 0.55, got {j_ab}");
        assert!(
            j_ac < 0.12,
            "opposite states should have J < 0.12, got {j_ac}"
        );
    }

    #[test]
    fn all_22_lenses_are_strictly_causal() {
        let univ1 = MarketUniverse::synthetic(4, 2400);
        let mut univ2 = univ1.clone();
        let pivot_t = FEATURE_WARMUP_5M + 20 * GRID_STRIDE;
        for a in 0..4 {
            for t in (pivot_t + 1)..2400 {
                univ2.assets[a].open[t] *= 4.5;
                univ2.assets[a].close[t] *= 5.0;
                univ2.assets[a].high[t] *= 6.0;
                univ2.assets[a].low[t] *= 0.2;
                univ2.assets[a].volume[t] *= 50.0;
                univ2.assets[a].quote_vol[t] *= 250.0;
                univ2.assets[a].trades[t] *= 30.0;
                univ2.assets[a].taker_buy_vol[t] = 0.0;
                univ2.assets[a].premium_close[t] = -0.04;
                univ2.assets[a].funding_rate[t] = -0.005;
                univ2.assets[a].open_interest_usd[t] *= 10.0;
                univ2.assets[a].top_ls_ratio[t] = 3.2;
            }
        }
        let s1 = QuantFeatureStore::build(&univ1, 2);
        let s2 = QuantFeatureStore::build(&univ2, 2);
        for &lens in &ALL_LENSES {
            let b1 = s1.encode_lens(&univ1, lens, 2);
            let b2 = s2.encode_lens(&univ2, lens, 2);
            for a in 0..b1.len() {
                let end_byte = 21 * 256;
                assert_eq!(
                    &b1[a][..end_byte],
                    &b2[a][..end_byte],
                    "lookahead leak detected in lens {:?}",
                    lens
                );
            }
        }
    }
}
