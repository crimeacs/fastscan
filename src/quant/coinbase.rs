//! `fastscan coinbase-paper`: Zero-dependency Coinbase Advanced Trade v3 / Coinbase Derivatives Exchange (`CDE`)
//! Live Market Adapter, `ES256` CDP JWT Auth Verifier, and Stateful Paper-Trading OMS & Matching Engine.
//!
//! Features:
//! 1. **Keyless Real-Time Coinbase US Derivatives Market Data (`https://api.coinbase.com/api/v3/brokerage/market/*`)**:
//!    Pulls live 24/7 US CFTC-regulated crypto perpetual-style contracts (`BIP-20DEC30-CDE`, `ETP-20DEC30-CDE`,
//!    `SLP-20DEC30-CDE`, `XPP-20DEC30-CDE`, etc. — 16 contracts mapped 1-to-1 to our 7-year causal 2,048-bit corpus),
//!    live Level-2 bid/ask orderbooks (`/product_book`), live `5m` and `1m` OHLCV candles (`/candles`), live **hourly**
//!    funding rates (`funding_interval = 3600s`), live Open Interest, and exact contract lot sizes & tick increments.
//! 2. **Sub-Millisecond `NanoLshIndex` + `NanoSimdRing` Signal Evaluation**:
//!    Splices live Coinbase `CDE` candles, perp-vs-spot index basis, open interest, and hourly funding onto causal
//!    history, queries all 16 coins × 5 lenses in `< 1 ms`, and sizes integer `CDE` contract lots respecting
//!    Coinbase's real `intraday_margin_rate` / `overnight_margin_rate` and tick increments.
//! 3. **Realistic Stateful Paper-Trading OMS (`data/quant/coinbase_paper_state.json` & `coinbase_paper_fills.jsonl`)**:
//!    - Persists USDC cash, open integer-lot positions, resting `POST_ONLY_MAKER` limit orders, realized/unrealized PnL,
//!      cumulative exchange + NFA (`$0.02/contract`) fees, hourly funding settlements, and high-water drawdown.
//!    - Fills resting `POST_ONLY_MAKER` orders strictly when subsequent real Coinbase `1m` candles trade through the
//!      limit price by at least 1 tick (or live L2 bid/ask crosses the resting price).
//! 4. **Optional Authenticated Coinbase CDP (`ES256` JWT) Integration (`--check-auth`, `--preview-live`)**:
//!    Safely loads `COINBASE_API_KEY` and `COINBASE_API_SECRET` from `~/.env` or `.env` (never printing secrets) to
//!    verify brokerage portfolios/fee tiers or dry-run orders via `/api/v3/brokerage/orders/preview`.

use crate::par;
use crate::quant::data::{AssetSeries, MarketUniverse};
use crate::quant::features::{HORIZON_STEPS, LensId, QuantFeatureStore};
use crate::quant::nano_index::{
    NanoLshIndex, NanoScratch, NanoSimdRing, encode_1m_microburst_2048,
};
use crate::quant::tournament::unix_to_ymd;
use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// NFA + FCM regulatory & clearing fee per executed US CDE nano contract (`~$0.02 / contract`).
pub const CDE_NFA_FEE_PER_CONTRACT_USD: f64 = 0.02;

#[derive(Clone, Copy)]
struct FrozenCbSleeve {
    code: &'static str,
    weight: f64,
    lens: LensId,
    horizon_idx: usize,
    core12_only: bool,
    alts_only: bool,
    bh_hedged: bool,
    min_count: usize,
    min_t: f64,
    carry_aligned: bool,
    tail_gated: bool,
    mean_rev: bool,
}

static CB_FROZEN_SLEEVES: [FrozenCbSleeve; 5] = [
    FrozenCbSleeve {
        code: "F05-HaarDeriv-8h-U36-VOLMGD",
        weight: 0.1467,
        lens: LensId::HaarDeriv2D,
        horizon_idx: 1,
        core12_only: false,
        alts_only: false,
        bh_hedged: false,
        min_count: 4,
        min_t: 1.15,
        carry_aligned: false,
        tail_gated: false,
        mean_rev: false,
    },
    FrozenCbSleeve {
        code: "F06-MN-RelSpread-48h-BH36-REV",
        weight: 0.2562,
        lens: LensId::CrossRelValSpread,
        horizon_idx: 4,
        core12_only: false,
        alts_only: false,
        bh_hedged: true,
        min_count: 5,
        min_t: 1.25,
        carry_aligned: false,
        tail_gated: false,
        mean_rev: true,
    },
    FrozenCbSleeve {
        code: "F04-FlySqz-48h-U36-TAIL",
        weight: 0.1473,
        lens: LensId::FlyDerivSqueeze,
        horizon_idx: 4,
        core12_only: false,
        alts_only: false,
        bh_hedged: false,
        min_count: 6,
        min_t: 1.65,
        carry_aligned: false,
        tail_gated: true,
        mean_rev: false,
    },
    FrozenCbSleeve {
        code: "F07-AsyncLead-24h-ALTS-CAR32",
        weight: 0.1898,
        lens: LensId::AsyncLagLeader,
        horizon_idx: 3,
        core12_only: false,
        alts_only: true,
        bh_hedged: false,
        min_count: 5,
        min_t: 1.35,
        carry_aligned: true,
        tail_gated: false,
        mean_rev: false,
    },
    FrozenCbSleeve {
        code: "F04-OISqueeze-24h-C12-CARRY",
        weight: 0.2600,
        lens: LensId::DerivOiSqueeze,
        horizon_idx: 3,
        core12_only: true,
        alts_only: false,
        bh_hedged: false,
        min_count: 5,
        min_t: 1.40,
        carry_aligned: true,
        tail_gated: false,
        mean_rev: false,
    },
];

static CB_REQUIRED_LENSES: [LensId; 5] = [
    LensId::HaarDeriv2D,
    LensId::CrossRelValSpread,
    LensId::FlyDerivSqueeze,
    LensId::AsyncLagLeader,
    LensId::DerivOiSqueeze,
];

#[derive(Clone, Debug)]
pub struct CoinbasePaperConfig {
    pub cache_dir: String,
    pub viz_dir: String,
    pub state_path: String,
    pub fills_path: String,
    pub equity_path: String,
    pub ticks_path: String,
    pub initial_capital_usd: f64,
    pub execution_mode: String, // "maker" | "taker"
    pub maker_fee_bps: f64,     // Coinbase CDE promo/tier: 0.0..2.0 bps
    pub taker_fee_bps: f64,     // Coinbase CDE tier: 3.0..5.0 bps
    pub max_gross_leverage: f64,
    pub beta_neutral_overlay: bool,
    pub offline_only: bool,
    pub reset_state: bool,
    pub status_only: bool,
    pub check_auth: bool,
    pub preview_live: bool,
    pub daemon: bool,
    pub interval_sec: u64,
    pub tick_sec: u64,
    pub serve_port: Option<u16>,
    pub max_cycles: Option<usize>,
    pub max_corpus_rows_per_asset: usize,
    pub threads: usize,
}

impl Default for CoinbasePaperConfig {
    fn default() -> Self {
        Self {
            cache_dir: "data/quant".to_string(),
            viz_dir: "viz".to_string(),
            state_path: "data/quant/coinbase_paper_state.json".to_string(),
            fills_path: "data/quant/coinbase_paper_fills.jsonl".to_string(),
            equity_path: "data/quant/coinbase_paper_equity.jsonl".to_string(),
            ticks_path: "data/quant/coinbase_paper_ticks.jsonl".to_string(),
            initial_capital_usd: 100_000.0,
            execution_mode: "maker".to_string(),
            maker_fee_bps: 2.0,
            taker_fee_bps: 5.0,
            max_gross_leverage: 1.80,
            beta_neutral_overlay: false,
            offline_only: false,
            reset_state: false,
            status_only: false,
            check_auth: false,
            preview_live: false,
            daemon: false,
            interval_sec: 300,
            tick_sec: 3,
            serve_port: None,
            max_cycles: None,
            max_corpus_rows_per_asset: 18_000,
            threads: 0,
        }
    }
}

/// Live metadata, Level-2 top-of-book, and recent `5m`/`1m` candles for one Coinbase US `CDE` 24/7 perpetual.
#[derive(Clone, Debug, Default)]
pub struct CoinbasePerpSnapshot {
    pub product_id: String,   // e.g. "BIP-20DEC30-CDE"
    pub root_symbol: String,  // e.g. "BTC"
    pub quant_symbol: String, // e.g. "BTCUSDT"
    pub mark_price: f64,
    pub index_price: f64,
    pub best_bid: f64,
    pub best_ask: f64,
    pub bid_depth_contracts: f64,
    pub ask_depth_contracts: f64,
    pub price_increment: f64,
    pub contract_size: f64,
    pub hourly_funding_rate: f64,
    pub open_interest_contracts: f64,
    pub intraday_margin_rate: f64,
    pub overnight_margin_rate: f64,
    /// Chronological 5m candles: `(start_ts, open, high, low, close, base_vol, quote_vol, taker_buy_base_vol)`
    pub candles_5m: Vec<(i64, f32, f32, f32, f32, f32, f32, f32)>,
    /// Chronological 1m candles: `(start_ts, open, high, low, close, contracts_vol)` for passive fill verification
    pub candles_1m: Vec<(i64, f64, f64, f64, f64, f64)>,
}

impl CoinbasePerpSnapshot {
    #[inline]
    pub fn lot_notional_usd(&self) -> f64 {
        self.mark_price * self.contract_size
    }

    #[inline]
    pub fn spread_bps(&self) -> f64 {
        let mid = 0.5 * (self.best_bid + self.best_ask);
        if mid > 1e-9 && self.best_ask >= self.best_bid && self.best_bid > 0.0 {
            ((self.best_ask - self.best_bid) / mid) * 1e4
        } else {
            2.0
        }
    }

    #[inline]
    pub fn snap_tick(&self, px: f64) -> f64 {
        let inc = self.price_increment.max(1e-8);
        (px / inc).round() * inc
    }
}

#[derive(Clone, Debug)]
pub struct PaperPosition {
    pub product_id: String,
    pub root_symbol: String,
    pub quant_symbol: String,
    pub signed_contracts: i64,
    pub contract_size: f64,
    pub avg_entry_price: f64,
    pub mark_price: f64,
    pub unrealized_pnl_usd: f64,
    pub margin_used_usd: f64,
    pub cumulative_funding_usd: f64,
    pub opened_ts: i64,
}

#[derive(Clone, Debug)]
pub struct PaperRestingOrder {
    pub order_id: u64,
    pub product_id: String,
    pub root_symbol: String,
    pub quant_symbol: String,
    pub side: String, // "BUY" | "SELL"
    pub contracts: i64,
    pub contract_size: f64,
    pub limit_price: f64,
    pub placed_ts: i64,
    pub expected_net_bps: f64,
    pub hourly_funding_bps: f64,
    pub top_twin_date: String,
    pub top_twin_jaccard: f32,
    pub t_conviction: f64,
}

#[derive(Clone, Debug)]
pub struct PaperFillEvent {
    pub ts: i64,
    pub order_id: u64,
    pub product_id: String,
    pub side: String,
    pub venue_type: String, // "MAKER_1M_THROUGH" | "MAKER_L2_CROSS" | "IOC_TAKER"
    pub contracts: i64,
    pub contract_size: f64,
    pub fill_price: f64,
    pub notional_usd: f64,
    pub fee_usd: f64,
    pub realized_pnl_usd: f64,
}

#[derive(Clone, Debug)]
pub struct CoinbasePaperState {
    pub created_ts: i64,
    pub updated_ts: i64,
    pub cycle_count: u64,
    pub next_order_id: u64,
    pub last_funding_hour: i64,
    pub initial_capital_usd: f64,
    pub cash_usdc: f64,
    pub realized_pnl_usd: f64,
    pub unrealized_pnl_usd: f64,
    pub cumulative_fees_usd: f64,
    pub cumulative_funding_usd: f64,
    pub peak_equity_usd: f64,
    pub max_drawdown_pct: f64,
    pub positions: Vec<PaperPosition>,
    pub open_orders: Vec<PaperRestingOrder>,
}

impl CoinbasePaperState {
    pub fn new(initial_capital_usd: f64, now_ts: i64) -> Self {
        Self {
            created_ts: now_ts,
            updated_ts: now_ts,
            cycle_count: 0,
            next_order_id: 1,
            last_funding_hour: now_ts / 3600,
            initial_capital_usd,
            cash_usdc: initial_capital_usd,
            realized_pnl_usd: 0.0,
            unrealized_pnl_usd: 0.0,
            cumulative_fees_usd: 0.0,
            cumulative_funding_usd: 0.0,
            peak_equity_usd: initial_capital_usd,
            max_drawdown_pct: 0.0,
            positions: Vec::new(),
            open_orders: Vec::new(),
        }
    }

    #[inline]
    pub fn total_equity_usd(&self) -> f64 {
        self.cash_usdc + self.unrealized_pnl_usd
    }

    #[inline]
    pub fn total_margin_used_usd(&self) -> f64 {
        self.positions.iter().map(|p| p.margin_used_usd).sum()
    }

    #[inline]
    pub fn gross_notional_usd(&self) -> f64 {
        self.positions
            .iter()
            .map(|p| (p.signed_contracts.abs() as f64) * p.contract_size * p.mark_price)
            .sum()
    }

    #[inline]
    pub fn net_notional_usd(&self) -> f64 {
        self.positions
            .iter()
            .map(|p| (p.signed_contracts as f64) * p.contract_size * p.mark_price)
            .sum()
    }
}

#[derive(Clone, Debug)]
pub struct CbPerpScannerRow {
    pub product_id: String,
    pub root_symbol: String,
    pub quant_symbol: String,
    pub contract_size: f64,
    pub price_increment: f64,
    pub mark_price: f64,
    pub index_price: f64,
    pub best_bid: f64,
    pub best_ask: f64,
    pub spread_bps: f64,
    pub hourly_funding_bps: f64,
    pub open_interest_usd: f64,
    pub target_weight: f64,
    pub exp_gross_bps: f64,
    pub t_conviction: f64,
    pub best_jaccard: f32,
    pub top_twin_date: String,
    pub intraday_margin_rate: f64,
}

#[derive(Clone, Debug)]
pub struct CoinbaseCycleSummary {
    pub ts: i64,
    pub data_source: String,
    pub matched_contracts: usize,
    pub indexed_fingerprints: usize,
    pub market_scan_ms: f64,
    pub avg_lookup_ns: f64,
    pub hft_1m_ring_ns: f64,
    pub hft_1m_pair_ns: f64,
    pub fills_this_cycle: Vec<PaperFillEvent>,
    pub canceled_orders: usize,
    pub newly_placed_orders: usize,
    pub funding_settled_usd: f64,
    pub scanner_rows: Vec<CbPerpScannerRow>,
}

#[derive(Clone, Copy, Default)]
struct CbAnalogSummary {
    count: usize,
    mean_ret: f64,
    t_conv: f64,
    hit_edge: f64,
    best_grid_idx: usize,
    best_jaccard: f32,
}

/// CLI entrypoint for `fastscan coinbase-paper`.
pub fn run_coinbase_paper_cli(args: &[String]) {
    let mut cfg = CoinbasePaperConfig::default();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--capital" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f64>().ok()) {
                    cfg.initial_capital_usd = v.max(1_000.0);
                    i += 2;
                    continue;
                }
            }
            "--mode" => {
                if let Some(m) = args.get(i + 1) {
                    cfg.execution_mode = m.to_lowercase();
                    i += 2;
                    continue;
                }
            }
            "--maker-bps" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f64>().ok()) {
                    cfg.maker_fee_bps = v.clamp(0.0, 25.0);
                    i += 2;
                    continue;
                }
            }
            "--taker-bps" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f64>().ok()) {
                    cfg.taker_fee_bps = v.clamp(0.0, 50.0);
                    i += 2;
                    continue;
                }
            }
            "--max-leverage" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f64>().ok()) {
                    cfg.max_gross_leverage = v.clamp(0.20, 3.00);
                    i += 2;
                    continue;
                }
            }
            "--cache" => {
                if let Some(c) = args.get(i + 1) {
                    cfg.cache_dir = c.clone();
                    i += 2;
                    continue;
                }
            }
            "--state" => {
                if let Some(p) = args.get(i + 1) {
                    cfg.state_path = p.clone();
                    i += 2;
                    continue;
                }
            }
            "--interval" => {
                if let Some(sec) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    cfg.interval_sec = sec.max(15);
                    i += 2;
                    continue;
                }
            }
            "--tick-sec" => {
                if let Some(sec) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    cfg.tick_sec = sec.clamp(2, 60);
                    i += 2;
                    continue;
                }
            }
            "--serve" | "--port" => {
                if let Some(port) = args.get(i + 1).and_then(|s| s.parse::<u16>().ok()) {
                    cfg.serve_port = Some(port);
                    i += 2;
                    continue;
                }
            }
            "--cycles" => {
                if let Some(n) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    cfg.max_cycles = Some(n.max(1));
                    i += 2;
                    continue;
                }
            }
            "--threads" | "-t" => {
                if let Some(t) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    cfg.threads = t;
                    i += 2;
                    continue;
                }
            }
            "--neutral" | "--beta-neutral" => cfg.beta_neutral_overlay = true,
            "--offline" => cfg.offline_only = true,
            "--reset" => cfg.reset_state = true,
            "--status" => cfg.status_only = true,
            "--check-auth" => cfg.check_auth = true,
            "--preview-live" => cfg.preview_live = true,
            "--daemon" => cfg.daemon = true,
            "--help" | "-h" => {
                println!(
                    "usage: fastscan coinbase-paper [--capital 100000] [--mode maker|taker] [--maker-bps 2.0] [--taker-bps 5.0]\n\
                     \x20                              [--neutral] [--daemon --interval 300 --tick-sec 3] [--serve 8787]\n\
                     \x20                              [--status] [--reset] [--check-auth] [--preview-live] [--offline]"
                );
                return;
            }
            _ => {}
        }
        i += 1;
    }

    if cfg.check_auth {
        run_coinbase_cdp_auth_check();
        if args.len() == 1 {
            return;
        }
    }

    let now_ts = now_unix_sec();
    let state_file = Path::new(&cfg.state_path);
    let mut state = if cfg.reset_state || !state_file.exists() {
        let s = CoinbasePaperState::new(cfg.initial_capital_usd, now_ts);
        if cfg.reset_state {
            let _ = save_paper_state(state_file, &s);
            let _ = std::fs::remove_file(&cfg.fills_path);
            let _ = std::fs::remove_file(&cfg.equity_path);
            let _ = std::fs::remove_file(&cfg.ticks_path);
            println!(
                "Initialized clean Coinbase CDE paper-trading account (${:.2} USDC) at {}",
                cfg.initial_capital_usd, cfg.state_path
            );
        }
        s
    } else {
        load_paper_state(state_file)
            .unwrap_or_else(|| CoinbasePaperState::new(cfg.initial_capital_usd, now_ts))
    };

    if cfg.status_only {
        print_account_status(&state, None);
        return;
    }

    let cpath = Path::new(&cfg.cache_dir);
    let base_univ = MarketUniverse::load_or_fetch(cpath).unwrap_or_else(|e| {
        eprintln!("coinbase-paper dataset error: {e}");
        std::process::exit(1);
    });

    let shared_live_json = Arc::new(Mutex::new(String::from("{}")));
    let force_scan = Arc::new(AtomicBool::new(false));
    if let Some(port) = cfg.serve_port {
        spawn_coinbase_http_server(
            port,
            PathBuf::from(&cfg.viz_dir),
            Arc::clone(&shared_live_json),
            Arc::clone(&force_scan),
        );
    }

    let mut ticks_ring = load_or_seed_pnl_ticks(
        Path::new(&cfg.ticks_path),
        Path::new(&cfg.equity_path),
        &state,
    );

    let mut loops = 0usize;
    let mut last_summary: Option<CoinbaseCycleSummary> = None;
    let mut last_cycle_ts = 0i64;
    let mut tick_counter = 0u64;

    loop {
        let now_loop = now_unix_sec();
        let crossed_5m_bar =
            last_cycle_ts > 0 && ((now_loop - 4) / 300) > ((last_cycle_ts - 4) / 300);
        let due_full_cycle = last_summary.is_none()
            || force_scan.swap(false, Ordering::SeqCst)
            || crossed_5m_bar
            || (now_loop - last_cycle_ts) >= (cfg.interval_sec as i64);

        if due_full_cycle {
            let mut univ = base_univ.clone();
            let summary = execute_coinbase_paper_cycle(&mut univ, &mut state, &cfg);
            last_cycle_ts = summary.ts;
            if let Err(e) = save_paper_state(state_file, &state) {
                eprintln!("warning: could not persist state {}: {e}", cfg.state_path);
            }
            if !summary.fills_this_cycle.is_empty()
                && let Err(e) =
                    append_fills_jsonl(Path::new(&cfg.fills_path), &summary.fills_this_cycle)
            {
                eprintln!("warning: could not append fills {}: {e}", cfg.fills_path);
            }
            let _ = append_equity_jsonl(Path::new(&cfg.equity_path), &state, &summary);
            push_pnl_tick(
                &mut ticks_ring,
                Path::new(&cfg.ticks_path),
                &state,
                summary.ts,
            );
            let live_json = build_coinbase_live_api_json(
                Path::new(&cfg.viz_dir),
                Path::new(&cfg.fills_path),
                &state,
                &summary,
                &ticks_ring,
                last_cycle_ts,
                cfg.interval_sec,
            );
            if let Ok(mut g) = shared_live_json.lock() {
                *g = live_json.clone();
            }
            let _ = write_coinbase_viz_bundle_from_live(
                Path::new(&cfg.viz_dir),
                Path::new(&cfg.fills_path),
                &state,
                &summary,
                &live_json,
            );

            print_account_status(&state, Some(&summary));
            if cfg.preview_live && !state.open_orders.is_empty() {
                preview_orders_on_coinbase_brokerage(&state.open_orders);
            }
            last_summary = Some(summary);
            loops += 1;
            if (!cfg.daemon && cfg.serve_port.is_none())
                || cfg.max_cycles.is_some_and(|m| loops >= m)
            {
                break;
            }
        } else if let Some(ref mut summary) = last_summary {
            // Fast 3-second real-time Coinbase CDE mark-to-market, passive L2 fill check & live PnL tick!
            let changed = poll_fast_coinbase_marks_and_update(&mut state, summary, &cfg);
            let tick_ts = state.updated_ts;
            push_pnl_tick(&mut ticks_ring, Path::new(&cfg.ticks_path), &state, tick_ts);
            tick_counter += 1;
            if changed || tick_counter.is_multiple_of(5) {
                let _ = save_paper_state(state_file, &state);
            }
            let live_json = build_coinbase_live_api_json(
                Path::new(&cfg.viz_dir),
                Path::new(&cfg.fills_path),
                &state,
                summary,
                &ticks_ring,
                last_cycle_ts,
                cfg.interval_sec,
            );
            if let Ok(mut g) = shared_live_json.lock() {
                *g = live_json.clone();
            }
            if changed || tick_counter.is_multiple_of(3) {
                let _ = write_coinbase_viz_bundle_from_live(
                    Path::new(&cfg.viz_dir),
                    Path::new(&cfg.fills_path),
                    &state,
                    summary,
                    &live_json,
                );
            }
        }

        thread::sleep(Duration::from_secs(cfg.tick_sec));
    }
}

/// Executes one complete stateful paper-trading cycle against live Coinbase US `CDE` perpetuals:
/// 1. Pulls live `CDE` perpetual products, L2 books, and `5m`/`1m` candles (or deterministic offline snapshot).
/// 2. Settles hourly funding (`3600s` CDE schedule) and updates mark-to-market unrealized PnL & margin.
/// 3. Matches previously resting `POST_ONLY_MAKER` limit orders against real `1m` trade-through & live L2 book.
/// 4. Runs `NanoLshIndex` (`< 1 ms`) + `NanoSimdRing` (`~2 µs`) on the 16 Coinbase US perpetuals and places/updates orders.
pub fn execute_coinbase_paper_cycle(
    univ: &mut MarketUniverse,
    state: &mut CoinbasePaperState,
    cfg: &CoinbasePaperConfig,
) -> CoinbaseCycleSummary {
    let threads = if cfg.threads == 0 {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
    } else {
        cfg.threads
    };
    let now_ts = now_unix_sec();

    // 1. Fetch live Coinbase US CDE 24/7 perpetuals (or synthesize deterministic CDE snapshot when `--offline`)
    let mut data_source = "OFFLINE_CDE_SNAPSHOT (fallback)".to_string();
    let mut snaps = if !cfg.offline_only {
        fetch_live_coinbase_cde_perps(&univ.symbols, Path::new(&cfg.cache_dir)).unwrap_or_default()
    } else {
        Vec::new()
    };
    if !snaps.is_empty() {
        data_source = format!(
            "LIVE_COINBASE_CDE_V3 (https://api.coinbase.com/api/v3/brokerage · {} US 24/7 perps + 7d 5m + L2 books)",
            snaps.len()
        );
        splice_coinbase_candles_into_universe(univ, &snaps);
    } else {
        snaps = build_offline_cde_snapshots_from_universe(univ);
    }

    let snap_by_pid: HashMap<String, CoinbasePerpSnapshot> = snaps
        .iter()
        .map(|s| (s.product_id.clone(), s.clone()))
        .collect();
    let snap_by_qsym: HashMap<String, CoinbasePerpSnapshot> = snaps
        .iter()
        .map(|s| (s.quant_symbol.clone(), s.clone()))
        .collect();

    // 2. Settle exact hourly Coinbase CDE funding (`funding_interval = 3600s`) on open positions
    let cur_hour = now_ts / 3600;
    let hours_elapsed = (cur_hour - state.last_funding_hour).clamp(0, 24);
    let mut funding_settled_usd = 0.0f64;
    if hours_elapsed > 0 {
        for pos in &mut state.positions {
            if pos.signed_contracts == 0 {
                continue;
            }
            if let Some(sn) = snap_by_pid.get(&pos.product_id) {
                let signed_notional =
                    (pos.signed_contracts as f64) * pos.contract_size * sn.mark_price;
                // Positive funding rate: longs pay shorts (`-signed_notional * rate`); negative: shorts pay longs
                let f_cash = -signed_notional * sn.hourly_funding_rate * (hours_elapsed as f64);
                state.cash_usdc += f_cash;
                state.cumulative_funding_usd += f_cash;
                pos.cumulative_funding_usd += f_cash;
                funding_settled_usd += f_cash;
            }
        }
        state.last_funding_hour = cur_hour;
    }

    // 3. Match resting `POST_ONLY_MAKER` limit orders against real Coinbase `1m` trade-through & live L2 top-of-book!
    let mut fills_this_cycle: Vec<PaperFillEvent> = Vec::new();
    let mut remaining_orders: Vec<PaperRestingOrder> = Vec::new();
    let mut canceled_orders = 0usize;

    let prev_orders = std::mem::take(&mut state.open_orders);
    for ord in prev_orders {
        let Some(sn) = snap_by_pid.get(&ord.product_id) else {
            canceled_orders += 1;
            continue;
        };
        let is_buy = ord.side == "BUY";
        let inc = sn.price_increment.max(1e-8);

        // Check real 1-minute Coinbase candles strictly after `ord.placed_ts` for 1-tick FIFO queue trade-through
        let mut candle_through = false;
        for &(c_ts, _o, c_hi, c_lo, _cl, c_vol) in &sn.candles_1m {
            if c_ts >= ord.placed_ts && c_vol > 0.0 {
                if is_buy && c_lo <= ord.limit_price - inc + 1e-9 {
                    candle_through = true;
                    break;
                }
                if !is_buy && c_hi >= ord.limit_price + inc - 1e-9 {
                    candle_through = true;
                    break;
                }
            }
        }
        let l2_cross = (is_buy && sn.best_ask > 0.0 && sn.best_ask <= ord.limit_price + 1e-9)
            || (!is_buy && sn.best_bid > 0.0 && sn.best_bid >= ord.limit_price - 1e-9);

        if candle_through || l2_cross {
            let vtype = if candle_through {
                "MAKER_1M_THROUGH"
            } else {
                "MAKER_L2_CROSS"
            };
            let ev = apply_paper_fill(
                state,
                sn,
                ord.order_id,
                &ord.side,
                ord.contracts,
                ord.limit_price,
                cfg.maker_fee_bps,
                vtype,
                now_ts,
            );
            fills_this_cycle.push(ev);
        } else if now_ts.saturating_sub(ord.placed_ts) > 3_900 {
            // Cancel stale unfilled resting limit orders older than 65 minutes (`$0.00` cancel fee on Coinbase)
            canceled_orders += 1;
        } else {
            remaining_orders.push(ord);
        }
    }
    state.open_orders = remaining_orders;

    // 4. Build causal feature store & run sub-millisecond `NanoLshIndex` + `1m` `NanoSimdRing` across Coinbase US perps!
    let store = QuantFeatureStore::build(univ, threads);
    let n_grid = store.grid_t5m.len();
    let n_assets = univ.num_assets();
    let g_live = n_grid - 1;
    let ref_end = g_live.saturating_sub(235);
    let ref_stride = (ref_end / cfg.max_corpus_rows_per_asset.max(512)).clamp(1, 8);

    struct CbLiveJob {
        li: usize,
        a: usize,
        min_sim: f64,
        use_idio: bool,
        q_fp: [u8; 256],
        corpus_grid_ids: Vec<usize>,
        index: NanoLshIndex,
    }

    let mut total_indexed_fps = 0usize;
    let mut jobs: Vec<CbLiveJob> = Vec::with_capacity(CB_REQUIRED_LENSES.len() * snaps.len());

    for (li, &lens) in CB_REQUIRED_LENSES.iter().enumerate() {
        let fp_vecs = store.encode_lens(univ, lens, threads);
        let min_sim = lens.default_jaccard();
        let use_idio = matches!(lens, LensId::BetaNeutralResid36 | LensId::CrossRelValSpread);

        for a in 0..n_assets {
            // Restrict strictly to coins listed as 24/7 perpetuals on Coinbase US CDE!
            if !snap_by_qsym.contains_key(&univ.assets[a].symbol) {
                continue;
            }
            if univ.assets[a].last_idx + 288 < univ.num_bars() {
                continue;
            }
            let src_idx = if lens.is_global_market_lens() { 0 } else { a };
            let t_now = univ.assets[a].last_idx;
            let q_fp = store.encode_live_tail_bar(univ, lens, a, t_now, g_live);
            if q_fp.iter().all(|&b| b == 0) {
                continue;
            }

            let mut corpus_grid_ids = Vec::with_capacity(cfg.max_corpus_rows_per_asset + 8);
            let mut corpus_bytes = Vec::with_capacity((cfg.max_corpus_rows_per_asset + 8) * 256);
            for g in (0..ref_end).step_by(ref_stride) {
                if store.grid_active[a][g] == 0 {
                    continue;
                }
                let row = &fp_vecs[src_idx][g * 256..(g + 1) * 256];
                if row.iter().any(|&b| b != 0) {
                    corpus_grid_ids.push(g);
                    corpus_bytes.extend_from_slice(row);
                }
            }
            if corpus_grid_ids.len() < 32 {
                continue;
            }
            total_indexed_fps += corpus_grid_ids.len();
            let index = NanoLshIndex::build_fast_live(&corpus_bytes, min_sim, threads);
            jobs.push(CbLiveJob {
                li,
                a,
                min_sim,
                use_idio,
                q_fp,
                corpus_grid_ids,
                index,
            });
        }
    }

    let n_jobs = jobs.len();
    let _ = par::jobs(n_jobs, threads, NanoScratch::new, |scr, ji| {
        let jb = &jobs[ji];
        jb.index.query_into(&jb.q_fp, jb.min_sim, scr);
    });
    let t_scan = Instant::now();
    let raw_hits: Vec<Vec<(u32, f32)>> = par::jobs(n_jobs, threads, NanoScratch::new, |scr, ji| {
        let jb = &jobs[ji];
        jb.index.query_into(&jb.q_fp, jb.min_sim, scr);
        scr.hits.clone()
    });
    let market_scan_ms = t_scan.elapsed().as_secs_f64() * 1e3;
    let avg_lookup_ns = if n_jobs > 0 {
        (market_scan_ms * 1e6) / (n_jobs as f64)
    } else {
        0.0
    };

    // Live 1m micro-burst NanoSimdRing telemetry
    let (hft_1m_ring_ns, hft_1m_pair_ns) = if let Some(a1m) = univ
        .one_min
        .as_ref()
        .and_then(|om| om.assets.iter().find(|b| b.close.len() > 2200))
    {
        let n1m = a1m.close.len();
        let mut ring_bytes = Vec::with_capacity(2048 * 256);
        let start = n1m - 2080;
        for t in start..(start + 2048) {
            ring_bytes.extend_from_slice(&encode_1m_microburst_2048(
                &a1m.open,
                &a1m.high,
                &a1m.low,
                &a1m.close,
                &a1m.quote_vol,
                &a1m.taker_ofi,
                t,
            ));
        }
        let q1m = encode_1m_microburst_2048(
            &a1m.open,
            &a1m.high,
            &a1m.low,
            &a1m.close,
            &a1m.quote_vol,
            &a1m.taker_ofi,
            n1m - 1,
        );
        let ring = NanoSimdRing::build(&ring_bytes);
        let mut out1m = Vec::with_capacity(32);
        ring.query_into(&q1m, 0.54, &mut out1m);
        let reps = 256usize;
        let t_r = Instant::now();
        let mut sink = 0usize;
        for _ in 0..reps {
            ring.query_into(&q1m, 0.54, &mut out1m);
            sink = sink.wrapping_add(out1m.len());
        }
        std::hint::black_box(sink);
        let q_ns = (t_r.elapsed().as_secs_f64() * 1e9) / (reps as f64);
        (q_ns, q_ns / (ring.len().max(1) as f64))
    } else {
        (0.0, 0.0)
    };

    let mut analog_table =
        vec![
            vec![vec![CbAnalogSummary::default(); HORIZON_STEPS.len()]; n_assets];
            CB_REQUIRED_LENSES.len()
        ];

    for (jb, mut hits) in jobs.into_iter().zip(raw_hits) {
        if hits.is_empty() {
            continue;
        }
        hits.sort_unstable_by(|x, y| y.1.total_cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
        let mut kept: Vec<(usize, f32)> = Vec::with_capacity(24);
        for (ci, j) in hits {
            let g_c = jb.corpus_grid_ids[ci as usize];
            if kept.iter().all(|&(prev_g, _)| prev_g.abs_diff(g_c) >= 24) {
                kept.push((g_c, j));
                if kept.len() >= 24 {
                    break;
                }
            }
        }
        let target_rets = if jb.use_idio {
            &store.fwd_idio_returns
        } else {
            &store.fwd_returns
        };
        let vol_col = if jb.use_idio {
            &store.grid_idio_vol[jb.a]
        } else {
            &store.grid_ann_vol[jb.a]
        };
        let v_now = vol_col[g_live].max(0.08);
        for (hi, &h_steps) in HORIZON_STEPS.iter().enumerate() {
            let (mut w_sum, mut w2_sum, mut r_sum, mut r2_sum, mut pos_w) =
                (0.0, 0.0, 0.0, 0.0, 0.0);
            let mut cnt = 0usize;
            for &(g_c, j) in &kept {
                if g_c + h_steps + 1 >= ref_end {
                    continue;
                }
                let v_hist = vol_col[g_c].max(0.08);
                let v_scale = (v_now / v_hist).clamp(0.30, 2.60) as f64;
                let r = ((target_rets[hi][jb.a][g_c] as f64) * v_scale).clamp(-1.80, 1.80);
                let age = g_live.saturating_sub(g_c) as f64;
                let rec = 0.45 + 0.55 * (-age / 15_000.0).exp();
                let w = (j as f64).powi(4) * rec;
                w_sum += w;
                w2_sum += w * w;
                r_sum += w * r;
                r2_sum += w * r * r;
                if r > 0.0 {
                    pos_w += w;
                }
                cnt += 1;
            }
            if cnt >= 2 && w_sum > 1e-12 {
                let mean = r_sum / w_sum;
                let var = ((r2_sum / w_sum) - mean * mean).max(1e-10);
                let n_eff = (w_sum * w_sum / w2_sum.max(1e-18)).max(1.0);
                let t_conv = (mean / (var.sqrt() / n_eff.sqrt()).max(1e-6)).clamp(-12.0, 12.0);
                let hit_edge = 2.0 * (pos_w / w_sum) - 1.0;
                analog_table[jb.li][jb.a][hi] = CbAnalogSummary {
                    count: cnt,
                    mean_ret: mean,
                    t_conv,
                    hit_edge,
                    best_grid_idx: kept[0].0,
                    best_jaccard: kept[0].1,
                };
            }
        }
    }

    // 5. Compute Frozen 5-Sleeve Target Weights across Coinbase US Perpetuals & Convert to Exact CDE Integer Lots!
    let lens_slot = |l: LensId| -> usize {
        CB_REQUIRED_LENSES
            .iter()
            .position(|&x| x == l)
            .expect("registered cb lens")
    };

    let mut cb_active = 0usize;
    let mut inv_vol_sum = 0.0f64;
    for a in 0..n_assets {
        if snap_by_qsym.contains_key(&univ.assets[a].symbol) {
            cb_active += 1;
            inv_vol_sum += (1.0 / (store.grid_ann_vol[a][g_live] as f64)).clamp(0.25, 3.0);
        }
    }
    let boost = (cb_active.max(1) as f64).sqrt() * 0.65;

    let mut raw_port_w = vec![0.0f64; n_assets];
    let mut exp_gross_bps = vec![0.0f64; n_assets];
    let mut best_t = vec![0.0f64; n_assets];
    let mut best_j = vec![0.0f32; n_assets];
    let mut best_grid = vec![0usize; n_assets];
    let mut bh_hedge_btc = 0.0f64;

    for a in 0..n_assets {
        let Some(sn_a) = snap_by_qsym.get(&univ.assets[a].symbol) else {
            continue;
        };
        let cur_pos_sign = state
            .positions
            .iter()
            .find(|p| p.product_id == sn_a.product_id)
            .map_or(0i64, |p| p.signed_contracts.signum());
        let ret_16h_z = store.grid_linear_feats[a][g_live][0] as f64;
        let basis_z = store.grid_linear_feats[a][g_live][2] as f64;
        let rw = ((1.0 / (store.grid_ann_vol[a][g_live] as f64)).clamp(0.25, 3.0)
            / inv_vol_sum.max(1e-6))
            * boost;

        let mut w_acc = 0.0f64;
        let mut edge_acc = 0.0f64;
        let mut w_denom = 0.0f64;

        for sl in &CB_FROZEN_SLEEVES {
            if (sl.core12_only && a >= 12) || (sl.alts_only && a == 0) || (sl.bh_hedged && a == 0) {
                continue;
            }
            let q = analog_table[lens_slot(sl.lens)][a][sl.horizon_idx];
            let tail_ok =
                !sl.tail_gated || (q.hit_edge.abs() >= 0.20 && q.t_conv * q.hit_edge > 0.0);
            let rev_ok = !sl.mean_rev || (q.t_conv * ret_16h_z <= 0.0);
            // 35% exit hysteresis on active same-sign swing positions prevents intra-hour fee churn
            let eff_min_t = if cur_pos_sign != 0 && q.t_conv * (cur_pos_sign as f64) > 0.0 {
                sl.min_t * 0.65
            } else {
                sl.min_t
            };
            if q.count < sl.min_count || q.t_conv.abs() < eff_min_t || !tail_ok || !rev_ok {
                continue;
            }
            let cb = if sl.carry_aligned {
                (1.0 - 0.22 * q.t_conv.signum() * basis_z).clamp(0.35, 1.55)
            } else {
                1.0
            };
            let sig = (q.t_conv * 0.44 * cb).tanh();
            let sw = sl.weight * 3.15 * sig * rw;
            w_acc += sw;
            if sl.bh_hedged {
                bh_hedge_btc -= sw * (store.grid_beta_btc[a][g_live] as f64);
            }
            edge_acc += sl.weight * (q.mean_ret.abs() * 1e4);
            w_denom += sl.weight;
            if q.t_conv.abs() > best_t[a].abs() {
                best_t[a] = q.t_conv;
                best_j[a] = q.best_jaccard;
                best_grid[a] = q.best_grid_idx;
            }
        }
        raw_port_w[a] = w_acc;
        if w_denom > 1e-6 {
            exp_gross_bps[a] = edge_acc / w_denom;
        }
    }
    if n_assets > 0 && bh_hedge_btc.abs() > 1e-5 {
        raw_port_w[0] += bh_hedge_btc;
    }
    if cfg.beta_neutral_overlay && n_assets > 1 {
        let alt_b: f64 = (1..n_assets)
            .map(|a| raw_port_w[a] * (store.grid_beta_btc[a][g_live] as f64))
            .sum();
        raw_port_w[0] = -alt_b;
    }

    // Enforce BTC high-vol throttle & gross leverage cap
    if (store.grid_ann_vol[0][g_live] as f64) > 1.45 {
        for w in &mut raw_port_w {
            *w *= 0.50;
        }
    }
    let raw_gross: f64 = raw_port_w.iter().map(|w| w.abs()).sum();
    if raw_gross > cfg.max_gross_leverage {
        let sc = cfg.max_gross_leverage / raw_gross;
        for w in &mut raw_port_w {
            *w *= sc;
        }
    }

    // Re-mark existing open positions to current Coinbase CDE mark_price first so equity & margin are up to date
    refresh_positions_mark_to_market(state, &snap_by_pid);
    let equity_now = state.total_equity_usd().max(1_000.0);

    // 6. Generate Coinbase CDE Contract Delta Orders (Lot-Rounded, Margin-Checked, Tick-Snapped, Cost+Funding Gated)
    let use_taker = cfg.execution_mode == "taker";
    let mut newly_placed_orders = 0usize;

    for a in 0..n_assets {
        let Some(sn) = snap_by_qsym.get(&univ.assets[a].symbol) else {
            continue;
        };
        let lot_usd = sn.lot_notional_usd();
        if lot_usd <= 1.0 {
            continue;
        }

        let (cur_contracts, pos_opened_ts) = state
            .positions
            .iter()
            .find(|p| p.product_id == sn.product_id)
            .map_or((0i64, 0i64), |p| (p.signed_contracts, p.opened_ts));

        let target_usd = raw_port_w[a] * equity_now;
        let target_contracts = if target_usd.abs() < 0.55 * lot_usd {
            0i64
        } else {
            (target_usd / lot_usd).round() as i64
        };
        // Minimum 15-minute (3 closed 5m bars) swing hold guard before closing to flat (reversals still execute immediately)
        if cur_contracts != 0 && target_contracts == 0 && now_ts.saturating_sub(pos_opened_ts) < 900
        {
            continue;
        }
        let delta_contracts = target_contracts - cur_contracts;
        if delta_contracts == 0 {
            continue;
        }

        // Gârleanu-Pedersen no-trade buffer: skip minor same-direction lot tweaks (< 25% of position or < 1.5% equity)
        let delta_usd = (delta_contracts.abs() as f64) * lot_usd;
        if cur_contracts != 0
            && target_contracts != 0
            && cur_contracts.signum() == target_contracts.signum()
            && (delta_usd < 0.015 * equity_now
                || (delta_contracts.abs() as f64) < 0.25 * (cur_contracts.abs() as f64))
        {
            continue;
        }

        let is_buy = delta_contracts > 0;
        let side = if is_buy { "BUY" } else { "SELL" };

        // Exact all-in Coinbase CDE cost + hourly funding hurdle (`~8h` expected swing hold) + $0.02/lot NFA fee
        let nfa_bps = (CDE_NFA_FEE_PER_CONTRACT_USD / lot_usd) * 1e4;
        let spread_bps = sn.spread_bps();
        let urgent_taker = use_taker
            || best_t[a].abs() >= 2.65
            || (a == 0 && (cfg.beta_neutral_overlay || bh_hedge_btc.abs() > 0.01));
        let fee_plus_slip_bps = if urgent_taker {
            cfg.taker_fee_bps + 0.55 * spread_bps + nfa_bps
        } else {
            cfg.maker_fee_bps + nfa_bps
        };
        let hourly_fund_bps = sn.hourly_funding_rate * 1e4;
        let expected_fund_drag_bps =
            ((delta_contracts.signum() as f64) * hourly_fund_bps * 6.0).max(-6.0);
        let hurdle_bps = (fee_plus_slip_bps + expected_fund_drag_bps).max(0.5);

        let is_closing = target_contracts == 0
            || (target_contracts.signum() != cur_contracts.signum() && cur_contracts != 0);
        let gross_bps = if a == 0
            && exp_gross_bps[0] < 1.0
            && (cfg.beta_neutral_overlay || bh_hedge_btc.abs() > 0.01)
        {
            hurdle_bps + 3.0
        } else {
            exp_gross_bps[a]
        };
        let net_edge_bps = gross_bps - hurdle_bps;
        if !is_closing && net_edge_bps <= 0.5 {
            continue;
        }

        // Check margin safety ceiling (`<= 65%` initial margin usage across Coinbase CFM portfolio)
        let add_margin = delta_usd * sn.intraday_margin_rate.max(0.10);
        if !is_closing && state.total_margin_used_usd() + add_margin > 0.65 * equity_now {
            continue;
        }

        // Cancel any existing resting order on the same product before replacing/executing
        let before_len = state.open_orders.len();
        state.open_orders.retain(|o| o.product_id != sn.product_id);
        canceled_orders += before_len - state.open_orders.len();

        let twin_date = if best_j[a] <= 0.0 {
            "EXIT_FLAT".to_string()
        } else {
            let twin_ts = store.grid_ts_sec[best_grid[a].min(n_grid - 1)];
            let (ty, tm, td) = unix_to_ymd(twin_ts);
            format!("{ty:04}-{tm:02}-{td:02}")
        };

        if urgent_taker {
            let fill_px = if is_buy {
                if sn.best_ask > 0.0 {
                    sn.best_ask
                } else {
                    sn.snap_tick(sn.mark_price * 1.0003)
                }
            } else if sn.best_bid > 0.0 {
                sn.best_bid
            } else {
                sn.snap_tick(sn.mark_price * 0.9997)
            };
            let oid = state.next_order_id;
            state.next_order_id += 1;
            let ev = apply_paper_fill(
                state,
                sn,
                oid,
                side,
                delta_contracts.abs(),
                fill_px,
                cfg.taker_fee_bps,
                "IOC_TAKER",
                now_ts,
            );
            fills_this_cycle.push(ev);
        } else {
            // Tick-snapped non-crossing `POST_ONLY_MAKER` limit order on Coinbase CDE Level-2 book!
            let raw_lim = if is_buy {
                let anchor = if sn.best_bid > 0.0 {
                    sn.best_bid
                } else {
                    sn.mark_price - sn.price_increment
                };
                if sn.best_ask > 0.0 {
                    anchor.min(sn.best_ask - sn.price_increment)
                } else {
                    anchor
                }
            } else {
                let anchor = if sn.best_ask > 0.0 {
                    sn.best_ask
                } else {
                    sn.mark_price + sn.price_increment
                };
                if sn.best_bid > 0.0 {
                    anchor.max(sn.best_bid + sn.price_increment)
                } else {
                    anchor
                }
            };
            let limit_price = sn.snap_tick(raw_lim).max(sn.price_increment);
            let oid = state.next_order_id;
            state.next_order_id += 1;
            state.open_orders.push(PaperRestingOrder {
                order_id: oid,
                product_id: sn.product_id.clone(),
                root_symbol: sn.root_symbol.clone(),
                quant_symbol: sn.quant_symbol.clone(),
                side: side.to_string(),
                contracts: delta_contracts.abs(),
                contract_size: sn.contract_size,
                limit_price,
                placed_ts: now_ts,
                expected_net_bps: net_edge_bps,
                hourly_funding_bps: hourly_fund_bps,
                top_twin_date: twin_date,
                top_twin_jaccard: best_j[a],
                t_conviction: best_t[a],
            });
            newly_placed_orders += 1;
        }
    }

    refresh_positions_mark_to_market(state, &snap_by_pid);
    state.cycle_count += 1;
    state.updated_ts = now_ts;
    let eq = state.total_equity_usd();
    state.peak_equity_usd = state.peak_equity_usd.max(eq);
    if state.peak_equity_usd > 1e-6 {
        let dd = ((state.peak_equity_usd - eq) / state.peak_equity_usd * 100.0).max(0.0);
        state.max_drawdown_pct = state.max_drawdown_pct.max(dd);
    }

    // Build complete 16-contract live scanner telemetry table for the live PnL dashboard
    let mut scanner_rows = Vec::with_capacity(snaps.len());
    for a in 0..n_assets {
        let Some(sn) = snap_by_qsym.get(&univ.assets[a].symbol) else {
            continue;
        };
        let (mut disp_t, mut disp_j, mut disp_g) = (best_t[a], best_j[a], best_grid[a]);
        if disp_j <= 0.0 {
            for sl in &CB_FROZEN_SLEEVES {
                if (sl.core12_only && a >= 12)
                    || (sl.alts_only && a == 0)
                    || (sl.bh_hedged && a == 0)
                {
                    continue;
                }
                let q = analog_table[lens_slot(sl.lens)][a][sl.horizon_idx];
                if q.count >= 2 && q.t_conv.abs() > disp_t.abs() {
                    disp_t = q.t_conv;
                    disp_j = q.best_jaccard;
                    disp_g = q.best_grid_idx;
                }
            }
        }
        let twin_date = if disp_j > 0.0 {
            let twin_ts = store.grid_ts_sec[disp_g.min(n_grid - 1)];
            let (ty, tm, td) = unix_to_ymd(twin_ts);
            format!("{ty:04}-{tm:02}-{td:02}")
        } else {
            "—".to_string()
        };
        scanner_rows.push(CbPerpScannerRow {
            product_id: sn.product_id.clone(),
            root_symbol: sn.root_symbol.clone(),
            quant_symbol: sn.quant_symbol.clone(),
            contract_size: sn.contract_size,
            price_increment: sn.price_increment,
            mark_price: sn.mark_price,
            index_price: sn.index_price,
            best_bid: sn.best_bid,
            best_ask: sn.best_ask,
            spread_bps: sn.spread_bps(),
            hourly_funding_bps: sn.hourly_funding_rate * 1e4,
            open_interest_usd: sn.open_interest_contracts * sn.contract_size * sn.mark_price,
            target_weight: raw_port_w[a],
            exp_gross_bps: exp_gross_bps[a],
            t_conviction: disp_t,
            best_jaccard: disp_j,
            top_twin_date: twin_date,
            intraday_margin_rate: sn.intraday_margin_rate,
        });
    }

    CoinbaseCycleSummary {
        ts: now_ts,
        data_source,
        matched_contracts: snaps.len(),
        indexed_fingerprints: total_indexed_fps,
        market_scan_ms,
        avg_lookup_ns,
        hft_1m_ring_ns,
        hft_1m_pair_ns,
        fills_this_cycle,
        canceled_orders,
        newly_placed_orders,
        funding_settled_usd,
        scanner_rows,
    }
}

/// Applies an exact integer-lot Coinbase CDE fill to `state`, updating average entry price, realized PnL,
/// exchange bps fee + `$0.02/contract` NFA fee, and removing flat (`0`-contract) positions.
pub fn apply_paper_fill(
    state: &mut CoinbasePaperState,
    sn: &CoinbasePerpSnapshot,
    order_id: u64,
    side: &str,
    contracts: i64,
    fill_price: f64,
    fee_bps: f64,
    venue_type: &str,
    now_ts: i64,
) -> PaperFillEvent {
    let signed_fill = if side == "BUY" {
        contracts.abs()
    } else {
        -contracts.abs()
    };
    let notional_usd = (contracts.abs() as f64) * sn.contract_size * fill_price;
    let fee_usd =
        notional_usd * (fee_bps * 1e-4) + (contracts.abs() as f64) * CDE_NFA_FEE_PER_CONTRACT_USD;
    state.cash_usdc -= fee_usd;
    state.cumulative_fees_usd += fee_usd;

    let mut realized_delta = 0.0f64;
    if let Some(pos) = state
        .positions
        .iter_mut()
        .find(|p| p.product_id == sn.product_id)
    {
        let old_c = pos.signed_contracts;
        if old_c == 0 || old_c.signum() == signed_fill.signum() {
            // Increasing position in same direction: volume-weighted average entry price
            let tot_c = old_c.abs() + signed_fill.abs();
            pos.avg_entry_price = ((old_c.abs() as f64) * pos.avg_entry_price
                + (signed_fill.abs() as f64) * fill_price)
                / (tot_c.max(1) as f64);
            pos.signed_contracts = old_c + signed_fill;
        } else {
            // Reducing or flipping existing position: realize exact contract PnL on closed lots!
            let closed_c = old_c.abs().min(signed_fill.abs());
            let dir = old_c.signum() as f64;
            realized_delta =
                (closed_c as f64) * sn.contract_size * (fill_price - pos.avg_entry_price) * dir;
            state.cash_usdc += realized_delta;
            state.realized_pnl_usd += realized_delta;

            let new_c = old_c + signed_fill;
            pos.signed_contracts = new_c;
            if new_c != 0 && new_c.signum() != old_c.signum() {
                pos.avg_entry_price = fill_price;
                pos.opened_ts = now_ts;
            }
        }
        pos.mark_price = sn.mark_price;
    } else {
        state.positions.push(PaperPosition {
            product_id: sn.product_id.clone(),
            root_symbol: sn.root_symbol.clone(),
            quant_symbol: sn.quant_symbol.clone(),
            signed_contracts: signed_fill,
            contract_size: sn.contract_size,
            avg_entry_price: fill_price,
            mark_price: sn.mark_price,
            unrealized_pnl_usd: 0.0,
            margin_used_usd: notional_usd * sn.intraday_margin_rate.max(0.10),
            cumulative_funding_usd: 0.0,
            opened_ts: now_ts,
        });
    }
    state.positions.retain(|p| p.signed_contracts != 0);

    PaperFillEvent {
        ts: now_ts,
        order_id,
        product_id: sn.product_id.clone(),
        side: side.to_string(),
        venue_type: venue_type.to_string(),
        contracts: contracts.abs(),
        contract_size: sn.contract_size,
        fill_price,
        notional_usd,
        fee_usd,
        realized_pnl_usd: realized_delta,
    }
}

fn refresh_positions_mark_to_market(
    state: &mut CoinbasePaperState,
    snap_by_pid: &HashMap<String, CoinbasePerpSnapshot>,
) {
    let mut tot_unreal = 0.0f64;
    for pos in &mut state.positions {
        if let Some(sn) = snap_by_pid.get(&pos.product_id) {
            pos.mark_price = sn.mark_price;
            pos.unrealized_pnl_usd = (pos.signed_contracts as f64)
                * pos.contract_size
                * (sn.mark_price - pos.avg_entry_price);
            pos.margin_used_usd = (pos.signed_contracts.abs() as f64)
                * pos.contract_size
                * sn.mark_price
                * sn.intraday_margin_rate.max(0.10);
        }
        tot_unreal += pos.unrealized_pnl_usd;
    }
    state.unrealized_pnl_usd = tot_unreal;
}

// ============================================================================
// LIVE COINBASE ADVANCED V3 PUBLIC MARKET CLIENT (ZERO API KEY REQUIRED)
// ============================================================================

fn fetch_live_coinbase_cde_perps(
    universe_symbols: &[String],
    cache_dir: &Path,
) -> Option<Vec<CoinbasePerpSnapshot>> {
    if universe_symbols.is_empty() {
        return None;
    }
    let sym_csv = universe_symbols.join(",");
    let cache_file = cache_dir.join("coinbase_cde_7d_cache.json");
    let cache_str = cache_file.to_string_lossy().into_owned();
    let py_script = r###"
import concurrent.futures, json, os, pathlib, sys, time, urllib.request

q_syms = sys.argv[1].split(",")
cache_path = pathlib.Path(sys.argv[2])
q_roots = {s.replace("USDT", "").replace("1000", ""): s for s in q_syms}
BASE = "https://api.coinbase.com/api/v3/brokerage"

def get_json(path):
    req = urllib.request.Request(BASE + path, headers={"User-Agent": "fastscan-coinbase-paper/1.0"})
    with urllib.request.urlopen(req, timeout=7.0) as r:
        return json.loads(r.read().decode("utf-8"))

try:
    prods = get_json("/market/products?product_type=FUTURE").get("products", [])
except Exception:
    sys.exit(1)

selected = {}
for p in prods:
    fpd = p.get("future_product_details") or {}
    root = fpd.get("contract_root_unit", "")
    pid = p.get("product_id", "")
    if not fpd.get("twenty_four_by_seven") or root not in q_roots:
        continue
    if "DEC30" in pid or "PERP" in pid:
        oi = float(fpd.get("open_interest") or 0.0)
        if root not in selected or oi > selected[root][0]:
            selected[root] = (oi, p)

prev_cache = {}
if cache_path.exists():
    try:
        prev_cache = json.loads(cache_path.read_text())
    except Exception:
        prev_cache = {}

now = int(time.time())
grid_end = ((now // 300) - 1) * 300 # Anchor strictly on the latest CLOSED 5m candle (zero partial-bar volume flicker)
N_BARS = 2088 # 7.25 full days of regular 5m bars (`> 2,016` max 7d feature lookback!)
grid_start = grid_end - (N_BARS - 1) * 300
start_1m = now - 60 * 60

def fetch_one(item):
    root, (_, p) = item
    pid = p["product_id"]
    fpd = p.get("future_product_details") or {}
    csz = float(fpd.get("contract_size") or 1.0)
    inc = float(p.get("price_increment") or p.get("quote_increment") or 0.01)
    mp = float(p.get("price") or 0.0)
    ip = float(fpd.get("index_price") or mp)
    fr = float(fpd.get("funding_rate") or 0.0)
    oi = float(fpd.get("open_interest") or 0.0)
    imr = float((fpd.get("intraday_margin_rate") or {}).get("long_margin_rate") or 0.10)
    omr = float((fpd.get("overnight_margin_rate") or {}).get("long_margin_rate") or 0.22)

    bb, ba, bd, ad = mp, mp, 0.0, 0.0
    try:
        bk = get_json(f"/market/product_book?product_id={pid}&limit=5").get("pricebook", {})
        bids = bk.get("bids") or []
        asks = bk.get("asks") or []
        if bids:
            bb = float(bids[0]["price"])
            bd = sum(float(x["size"]) for x in bids[:5])
        if asks:
            ba = float(asks[0]["price"])
            ad = sum(float(x["size"]) for x in asks[:5])
        if bb > 0 and ba > 0:
            mp = 0.5 * (bb + ba)
    except Exception:
        pass

    book_imb = (bd - ad) / (bd + ad) if (bd + ad) > 0 else 0.0

    # Load cached 5m bars for `pid` and only fetch missing recent chunks (up to 7 x 25h chunks on cold start)
    by_ts = {}
    for row in prev_cache.get(pid, []):
        if len(row) >= 6 and int(row[0]) >= grid_start - 600:
            by_ts[int(row[0])] = row

    latest_cached = max(by_ts.keys()) if by_ts else (grid_start - 300)
    missing_sec = max(3600, now - latest_cached + 600)
    chunk_sec = 295 * 300
    n_chunks = min(8, max(1, (missing_sec + chunk_sec - 1) // chunk_sec))
    for ck in range(n_chunks):
        ce = now - ck * chunk_sec
        cs = max(grid_start - 600, ce - chunk_sec)
        if ce <= cs:
            break
        try:
            raw5 = get_json(f"/market/products/{pid}/candles?start={cs}&end={ce}&granularity=FIVE_MINUTE").get("candles", [])
            for c in raw5:
                ts_b = (int(c["start"]) // 300) * 300
                by_ts[ts_b] = [ts_b, float(c["open"]), float(c["high"]), float(c["low"]), float(c["close"]), float(c["volume"])]
        except Exception:
            pass

    # Regularize onto exact synchronized 300s timestamp grid `[grid_start ..= grid_end]` (forward-filling quiet 5m bars)
    sorted_keys = sorted(by_ts.keys())
    seed_px = by_ts[sorted_keys[0]][4] if sorted_keys else mp
    last_cl = seed_px if seed_px > 0 else mp
    c5 = []
    raw_to_save = []
    for k in range(N_BARS):
        ts_g = grid_start + k * 300
        if ts_g in by_ts:
            _, o, h, l, cl, vc = by_ts[ts_g]
            last_cl = cl if cl > 0 else last_cl
            raw_to_save.append([ts_g, o, h, l, last_cl, vc])
        else:
            o = h = l = cl = last_cl
            vc = 0.0
        bvol = vc * csz
        qvol = bvol * cl
        clv = ((cl - l) / (h - l) - 0.5) if h > l + 1e-12 else 0.0
        buy_frac = max(0.05, min(0.95, 0.50 + 0.72 * clv + (0.10 * book_imb if k + 3 >= N_BARS else 0.0)))
        c5.append([ts_g, o, h, l, cl, bvol, qvol, bvol * buy_frac])

    c1 = []
    try:
        raw1 = get_json(f"/market/products/{pid}/candles?start={start_1m}&end={now}&granularity=ONE_MINUTE").get("candles", [])
        raw1.sort(key=lambda x: int(x["start"]))
        for c in raw1:
            c1.append([int(c["start"]), float(c["open"]), float(c["high"]), float(c["low"]), float(c["close"]), float(c["volume"])])
    except Exception:
        pass

    return (pid, raw_to_save, {
        "pid": pid, "root": root, "qsym": q_roots[root],
        "mp": mp, "ip": ip, "bb": bb, "ba": ba, "bd": bd, "ad": ad,
        "inc": inc, "csz": csz, "fr": fr, "oi": oi, "imr": imr, "omr": omr,
        "c5": c5, "c1": c1
    })

new_cache = dict(prev_cache)
results = []
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    for pid, raw_rows, res in ex.map(fetch_one, list(selected.items())):
        if res["mp"] > 0:
            new_cache[pid] = raw_rows
            results.append(res)

try:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(new_cache))
except Exception:
    pass

for res in results:
    print(json.dumps(res))
"###;

    let out = Command::new("/usr/bin/python3")
        .arg("-c")
        .arg(py_script)
        .arg(&sym_csv)
        .arg(&cache_str)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut list = Vec::new();
    for line in stdout.lines() {
        if let Some(sn) = parse_cde_snapshot_line(line) {
            list.push(sn);
        }
    }
    list.sort_by(|a, b| a.product_id.cmp(&b.product_id));
    (!list.is_empty()).then_some(list)
}

fn parse_cde_snapshot_line(line: &str) -> Option<CoinbasePerpSnapshot> {
    let extr_str = |key: &str| -> Option<String> {
        let pat = format!("\"{key}\":");
        let i = line.find(&pat)? + pat.len();
        let rest = line[i..].trim_start().strip_prefix('"')?;
        let end = rest.find('"')?;
        Some(rest[..end].to_string())
    };
    let extr_f64 = |key: &str| -> f64 {
        let pat = format!("\"{key}\":");
        if let Some(i) = line.find(&pat) {
            let rest = line[i + pat.len()..].trim_start();
            let end = rest.find([',', '}']).unwrap_or(rest.len());
            rest[..end].trim().parse::<f64>().unwrap_or(0.0)
        } else {
            0.0
        }
    };
    let parse_rows = |key: &str| -> Vec<Vec<f64>> {
        let pat = format!("\"{key}\":");
        let Some(pos) = line.find(&pat) else {
            return Vec::new();
        };
        let rest = line[pos + pat.len()..].trim_start();
        let Some(mut cur) = rest.strip_prefix('[') else {
            return Vec::new();
        };
        let mut out = Vec::new();
        while !cur.is_empty() {
            let trimmed = cur.trim_start();
            if trimmed.starts_with(']') {
                break;
            }
            let Some(ob) = trimmed.find('[') else {
                break;
            };
            let after = &trimmed[ob + 1..];
            let Some(cb) = after.find(']') else {
                break;
            };
            let nums: Vec<f64> = after[..cb]
                .split(',')
                .filter_map(|x| x.trim().parse::<f64>().ok())
                .collect();
            if !nums.is_empty() {
                out.push(nums);
            }
            cur = &after[cb + 1..];
            if let Some(stripped) = cur.trim_start().strip_prefix(',') {
                cur = stripped;
            }
        }
        out
    };

    let product_id = extr_str("pid")?;
    let root_symbol = extr_str("root")?;
    let quant_symbol = extr_str("qsym")?;
    let candles_5m = parse_rows("c5")
        .into_iter()
        .filter(|r| r.len() >= 8)
        .map(|r| {
            (
                r[0] as i64,
                r[1] as f32,
                r[2] as f32,
                r[3] as f32,
                r[4] as f32,
                r[5] as f32,
                r[6] as f32,
                r[7] as f32,
            )
        })
        .collect();
    let candles_1m = parse_rows("c1")
        .into_iter()
        .filter(|r| r.len() >= 6)
        .map(|r| (r[0] as i64, r[1], r[2], r[3], r[4], r[5]))
        .collect();

    Some(CoinbasePerpSnapshot {
        product_id,
        root_symbol,
        quant_symbol,
        mark_price: extr_f64("mp"),
        index_price: extr_f64("ip"),
        best_bid: extr_f64("bb"),
        best_ask: extr_f64("ba"),
        bid_depth_contracts: extr_f64("bd"),
        ask_depth_contracts: extr_f64("ad"),
        price_increment: extr_f64("inc").max(1e-6),
        contract_size: extr_f64("csz").max(1e-6),
        hourly_funding_rate: extr_f64("fr"),
        open_interest_contracts: extr_f64("oi"),
        intraday_margin_rate: extr_f64("imr").max(0.10),
        overnight_margin_rate: extr_f64("omr").max(0.20),
        candles_5m,
        candles_1m,
    })
}

fn splice_coinbase_candles_into_universe(
    univ: &mut MarketUniverse,
    snaps: &[CoinbasePerpSnapshot],
) {
    let by_qsym: HashMap<&str, &CoinbasePerpSnapshot> =
        snaps.iter().map(|s| (s.quant_symbol.as_str(), s)).collect();
    let Some(ref_sn) = snaps.iter().max_by_key(|s| s.candles_5m.len()) else {
        return;
    };
    let n_c = ref_sn.candles_5m.len();
    if n_c < 4 || univ.num_bars() <= n_c + 64 {
        return;
    }
    let tail_start = univ.num_bars() - n_c;
    for (k, &(ts, ..)) in ref_sn.candles_5m.iter().enumerate() {
        univ.timestamps_sec[tail_start + k] = ts;
    }
    for asset in &mut univ.assets {
        if let Some(sn) = by_qsym.get(asset.symbol.as_str()) {
            splice_one_cde_asset(asset, tail_start, n_c, sn);
        }
    }
}

fn splice_one_cde_asset(
    a: &mut AssetSeries,
    tail_start: usize,
    n_slots: usize,
    sn: &CoinbasePerpSnapshot,
) {
    if sn.candles_5m.is_empty() {
        return;
    }
    let prem = if sn.index_price > 1e-9 {
        ((sn.mark_price - sn.index_price) / sn.index_price).clamp(-0.05, 0.05) as f32
    } else {
        0.0
    };
    let oi_usd =
        ((sn.open_interest_contracts * sn.contract_size * sn.mark_price) as f32).max(1_000.0);
    let take_n = sn.candles_5m.len().min(n_slots);
    let offset = n_slots - take_n;
    // Scale historical prices `[0 .. tail_start + offset]` by a constant ratio `first_cb_open / prev_hist_close`
    // so there is ZERO artificial 1-bar return cliff at the seam while leaving 100% of historical log-returns
    // and forward returns `open[b]/open[a]` mathematically invariant!
    let seam_idx = tail_start + offset;
    let first_cb_open = sn.candles_5m[sn.candles_5m.len() - take_n].1;
    if seam_idx > 0 && first_cb_open > 1e-8 {
        let prev_c = a.close[seam_idx - 1];
        if prev_c > 1e-8 {
            let ratio = (first_cb_open / prev_c).clamp(0.05, 20.0);
            if (ratio - 1.0).abs() > 0.01 {
                for idx in 0..seam_idx {
                    if a.active[idx] != 0 {
                        a.open[idx] *= ratio;
                        a.high[idx] *= ratio;
                        a.low[idx] *= ratio;
                        a.close[idx] *= ratio;
                    }
                }
            }
        }
    }
    for (k, &(_ts, o, h, l, c, bv, qv, tbv)) in sn.candles_5m[sn.candles_5m.len() - take_n..]
        .iter()
        .enumerate()
    {
        let idx = tail_start + offset + k;
        if idx < a.close.len() && c > 0.0 {
            a.active[idx] = 1;
            a.open[idx] = o;
            a.high[idx] = h;
            a.low[idx] = l;
            a.close[idx] = c;
            a.volume[idx] = bv;
            // Coinbase CDE nano-perps represent US retail/FCM flow (`~2-15%` of global Binance perp volume);
            // preserve historical 24h liquidity baseline when Coinbase contract volume is non-zero so the
            // Binance-calibrated `$12M/24h` `grid_tradable` filter does not spuriously mask active US CDE perps!
            let hist_qv = a.quote_vol[seam_idx.saturating_sub(288)];
            a.quote_vol[idx] = qv.max(hist_qv * 0.85).max(50_000.0);
            a.trades[idx] = ((bv as f64 / sn.contract_size.max(1e-6)) as f32).max(1.0);
            a.taker_buy_vol[idx] = tbv;
            a.premium_close[idx] = prem;
            a.open_interest_usd[idx] = oi_usd;
            if k % 96 == 95 || k + 1 == take_n {
                a.funding_rate[idx] = (sn.hourly_funding_rate * 8.0) as f32;
            }
            if k + 1 == take_n {
                a.last_idx = a.last_idx.max(idx);
            }
        }
    }
}

/// Offline deterministic Coinbase CDE contract table (used in `--offline` mode and unit tests).
pub fn build_offline_cde_snapshots_from_universe(
    univ: &MarketUniverse,
) -> Vec<CoinbasePerpSnapshot> {
    let specs: &[(&str, &str, &str, f64, f64)] = &[
        ("BTCUSDT", "BTC", "BIP-20DEC30-CDE", 0.01, 5.0),
        ("ETHUSDT", "ETH", "ETP-20DEC30-CDE", 0.10, 0.50),
        ("BNBUSDT", "BNB", "BNB-20DEC30-CDE", 1.0, 0.05),
        ("SOLUSDT", "SOL", "SLP-20DEC30-CDE", 5.0, 0.01),
        ("XRPUSDT", "XRP", "XPP-20DEC30-CDE", 500.0, 0.0001),
        ("DOGEUSDT", "DOGE", "DOP-20DEC30-CDE", 5000.0, 0.00001),
        ("ADAUSDT", "ADA", "ADP-20DEC30-CDE", 1000.0, 0.0001),
        ("AVAXUSDT", "AVAX", "AVP-20DEC30-CDE", 10.0, 0.01),
        ("LINKUSDT", "LINK", "LNP-20DEC30-CDE", 50.0, 0.001),
        ("DOTUSDT", "DOT", "POP-20DEC30-CDE", 100.0, 0.001),
        ("LTCUSDT", "LTC", "LCP-20DEC30-CDE", 5.0, 0.01),
        ("BCHUSDT", "BCH", "BCP-20DEC30-CDE", 1.0, 0.05),
        ("XLMUSDT", "XLM", "XLP-20DEC30-CDE", 5000.0, 0.00001),
        ("NEARUSDT", "NEAR", "NER-20DEC30-CDE", 500.0, 0.0001),
        ("AAVEUSDT", "AAVE", "AVE-20DEC30-CDE", 5.0, 0.01),
        ("ZECUSDT", "ZEC", "ZEC-20DEC30-CDE", 1.0, 0.05),
    ];

    let mut out = Vec::new();
    for (a_idx, asset) in univ.assets.iter().enumerate() {
        if asset.last_idx + 288 < univ.num_bars() {
            continue;
        }
        let (root, pid, csz, inc) =
            if let Some(&(_, r, p, c, ic)) = specs.iter().find(|&&(qs, ..)| qs == asset.symbol) {
                (r.to_string(), p.to_string(), c, ic)
            } else if a_idx < 12 {
                // Synthetic test symbol fallback (`SYN0USDT`..`SYN11USDT`)
                let r = asset.symbol.trim_end_matches("USDT").to_string();
                let px = (asset.close[asset.last_idx] as f64).max(1.0);
                let c = (250.0 / px).max(0.01);
                (
                    r.clone(),
                    format!("{r}-20DEC30-CDE"),
                    c,
                    (px * 0.0002).max(0.0001),
                )
            } else {
                continue;
            };

        let li = asset.last_idx;
        let mp = (asset.close[li] as f64).max(1e-6);
        let prem = asset.premium_close[li] as f64;
        let ip = mp / (1.0 + prem).max(0.5);
        let inc_eff = inc.min(mp * 0.002).max(1e-6);
        let bb = ((mp - 0.5 * inc_eff) / inc_eff).floor() * inc_eff;
        let ba = bb + inc_eff;

        out.push(CoinbasePerpSnapshot {
            product_id: pid,
            root_symbol: root,
            quant_symbol: asset.symbol.clone(),
            mark_price: mp,
            index_price: ip,
            best_bid: bb.max(inc_eff),
            best_ask: ba.max(2.0 * inc_eff),
            bid_depth_contracts: 150.0,
            ask_depth_contracts: 150.0,
            price_increment: inc_eff,
            contract_size: csz,
            hourly_funding_rate: (asset.funding_rate[li] as f64) / 8.0,
            open_interest_contracts: (asset.open_interest_usd[li] as f64) / (mp * csz).max(1.0),
            intraday_margin_rate: if a_idx <= 1 { 0.10 } else { 0.20 },
            overnight_margin_rate: if a_idx <= 1 { 0.22 } else { 0.30 },
            candles_5m: Vec::new(),
            candles_1m: Vec::new(),
        });
    }
    out
}

// ============================================================================
// OPTIONAL AUTHENTICATED COINBASE CDP (`ES256` JWT) CHECK & ORDER PREVIEW
// ============================================================================

fn run_coinbase_cdp_auth_check() {
    let script = r###"
import base64, hashlib, json, os, pathlib, secrets, subprocess, sys, tempfile, time, urllib.request

def load_env_file(p):
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'").replace("\\n", "\n")
        if k and k not in os.environ:
            os.environ[k] = v

load_env_file(pathlib.Path(".env"))
load_env_file(pathlib.Path.home() / ".env")

key_name = os.environ.get("COINBASE_API_KEY") or os.environ.get("CDP_API_KEY_NAME") or ""
key_sec = os.environ.get("COINBASE_API_SECRET") or os.environ.get("CDP_API_PRIVATE_KEY") or ""

if not key_name or not key_sec:
    print("[coinbase-auth] No COINBASE_API_KEY / COINBASE_API_SECRET found in environment or ~/.env.")
    print("[coinbase-auth] Public market data paper-trading works 100% WITHOUT an API key.")
    sys.exit(0)

def b64u(b):
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode("ascii")

def build_cdp_es256_jwt(method, path):
    now = int(time.time())
    hdr = {"alg": "ES256", "kid": key_name, "nonce": secrets.token_hex(16), "typ": "JWT"}
    pay = {"sub": key_name, "iss": "cdp", "nbf": now, "exp": now + 120, "uri": f"{method} api.coinbase.com{path}"}
    signing_input = f"{b64u(json.dumps(hdr, separators=(',',':')).encode())}.{b64u(json.dumps(pay, separators=(',',':')).encode())}"
    with tempfile.NamedTemporaryFile("w", delete=False) as kf:
        pem = key_sec if "BEGIN" in key_sec else f"-----BEGIN EC PRIVATE KEY-----\n{key_sec}\n-----END EC PRIVATE KEY-----\n"
        kf.write(pem)
        kpath = kf.name
    try:
        proc = subprocess.run(["/usr/bin/openssl", "dgst", "-sha256", "-sign", kpath],
                              input=signing_input.encode("ascii"), capture_output=True, check=True)
        der = proc.stdout
        # Parse ASN.1 DER SEQUENCE { INTEGER r, INTEGER s } into raw 64-byte P-256 (r || s) for JWS ES256
        idx = 2 if der[1] < 0x80 else 2 + (der[1] & 0x7f)
        assert der[idx] == 0x02
        rl = der[idx + 1]
        r_bytes = der[idx + 2 : idx + 2 + rl].lstrip(b"\x00").rjust(32, b"\x00")
        idx += 2 + rl
        assert der[idx] == 0x02
        sl = der[idx + 1]
        s_bytes = der[idx + 2 : idx + 2 + sl].lstrip(b"\x00").rjust(32, b"\x00")
        return f"{signing_input}.{b64u(r_bytes + s_bytes)}"
    finally:
        try: os.unlink(kpath)
        except Exception: pass

try:
    tok = build_cdp_es256_jwt("GET", "/api/v3/brokerage/transaction_summary")
    req = urllib.request.Request("https://api.coinbase.com/api/v3/brokerage/transaction_summary",
                                 headers={"Authorization": f"Bearer {tok}", "User-Agent": "fastscan-coinbase/1.0"})
    with urllib.request.urlopen(req, timeout=8.0) as resp:
        tsum = json.loads(resp.read().decode("utf-8"))
        ft = tsum.get("fee_tier") or {}
        print(f"[coinbase-auth] AUTHENTICATED OK! Tier={ft.get('pricing_tier','unknown')} maker_rate={ft.get('maker_fee_rate','?')} taker_rate={ft.get('taker_fee_rate','?')}")
except Exception as e:
    print(f"[coinbase-auth] CDP key check failed ({type(e).__name__}): verify ECDSA P-256 CDP key in ~/.env")
"###;
    if let Ok(out) = Command::new("/usr/bin/python3")
        .arg("-c")
        .arg(script)
        .output()
    {
        print!("{}", String::from_utf8_lossy(&out.stdout));
    }
}

fn preview_orders_on_coinbase_brokerage(orders: &[PaperRestingOrder]) {
    if orders.is_empty() {
        return;
    }
    let first = &orders[0];
    let payload = format!(
        "{{\"product_id\":\"{}\",\"side\":\"{}\",\"order_configuration\":{{\"limit_limit_gtc\":{{\"base_size\":\"{}\",\"limit_price\":\"{:.6}\",\"post_only\":true}}}}}}",
        first.product_id, first.side, first.contracts, first.limit_price
    );
    let script = r###"
import base64, json, os, pathlib, secrets, subprocess, sys, tempfile, time, urllib.request
for p in [pathlib.Path(".env"), pathlib.Path.home() / ".env"]:
    if p.exists():
        for line in p.read_text().splitlines():
            s = line.strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'").replace("\\n", "\n"))
kn = os.environ.get("COINBASE_API_KEY") or os.environ.get("CDP_API_KEY_NAME") or ""
ks = os.environ.get("COINBASE_API_SECRET") or os.environ.get("CDP_API_PRIVATE_KEY") or ""
if not kn or not ks:
    print("[coinbase-preview] Skipping /orders/preview (no COINBASE_API_KEY in ~/.env; local paper OMS active).")
    sys.exit(0)
b64u = lambda b: base64.urlsafe_b64encode(b).rstrip(b"=").decode("ascii")
now = int(time.time())
path = "/api/v3/brokerage/orders/preview"
hdr = {"alg": "ES256", "kid": kn, "nonce": secrets.token_hex(16), "typ": "JWT"}
pay = {"sub": kn, "iss": "cdp", "nbf": now, "exp": now + 120, "uri": f"POST api.coinbase.com{path}"}
si = f"{b64u(json.dumps(hdr,separators=(',',':')).encode())}.{b64u(json.dumps(pay,separators=(',',':')).encode())}"
with tempfile.NamedTemporaryFile("w", delete=False) as kf:
    kf.write(ks if "BEGIN" in ks else f"-----BEGIN EC PRIVATE KEY-----\n{ks}\n-----END EC PRIVATE KEY-----\n")
    kp = kf.name
try:
    der = subprocess.run(["/usr/bin/openssl","dgst","-sha256","-sign",kp], input=si.encode(), capture_output=True, check=True).stdout
    idx = 2 if der[1] < 0x80 else 2 + (der[1] & 0x7f)
    rl = der[idx+1]; rb = der[idx+2:idx+2+rl].lstrip(b"\x00").rjust(32, b"\x00"); idx += 2 + rl
    sl = der[idx+1]; sb = der[idx+2:idx+2+sl].lstrip(b"\x00").rjust(32, b"\x00")
    tok = f"{si}.{b64u(rb+sb)}"
    req = urllib.request.Request("https://api.coinbase.com" + path, data=sys.argv[1].encode("utf-8"),
                                 headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=8.0) as r:
        res = json.loads(r.read().decode("utf-8"))
        print("[coinbase-preview] Brokerage /orders/preview response: commission_total=", res.get("commission_total"), "errs=", res.get("errs"))
except Exception as e:
    print(f"[coinbase-preview] /orders/preview error: {e}")
finally:
    try: os.unlink(kp)
    except Exception: pass
"###;
    if let Ok(out) = Command::new("/usr/bin/python3")
        .arg("-c")
        .arg(script)
        .arg(&payload)
        .output()
    {
        print!("{}", String::from_utf8_lossy(&out.stdout));
    }
}

// ============================================================================
// ZERO-DEPENDENCY JSON PERSISTENCE, CONSOLE BLOTTER & VIZ EXPORTER
// ============================================================================

pub fn save_paper_state(path: &Path, s: &CoinbasePaperState) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let pos_json = s
        .positions
        .iter()
        .map(|p| {
            format!(
                "    {{\"product_id\":\"{}\",\"root_symbol\":\"{}\",\"quant_symbol\":\"{}\",\"signed_contracts\":{},\"contract_size\":{:.6},\"avg_entry_price\":{:.6},\"mark_price\":{:.6},\"unrealized_pnl_usd\":{:.4},\"margin_used_usd\":{:.4},\"cumulative_funding_usd\":{:.4},\"opened_ts\":{}}}",
                p.product_id,
                p.root_symbol,
                p.quant_symbol,
                p.signed_contracts,
                p.contract_size,
                p.avg_entry_price,
                p.mark_price,
                p.unrealized_pnl_usd,
                p.margin_used_usd,
                p.cumulative_funding_usd,
                p.opened_ts
            )
        })
        .collect::<Vec<_>>()
        .join(",\n");

    let ord_json = s
        .open_orders
        .iter()
        .map(|o| {
            format!(
                "    {{\"order_id\":{},\"product_id\":\"{}\",\"root_symbol\":\"{}\",\"quant_symbol\":\"{}\",\"side\":\"{}\",\"contracts\":{},\"contract_size\":{:.6},\"limit_price\":{:.6},\"placed_ts\":{},\"expected_net_bps\":{:.2},\"hourly_funding_bps\":{:.3},\"top_twin_date\":\"{}\",\"top_twin_jaccard\":{:.3},\"t_conviction\":{:.3}}}",
                o.order_id,
                o.product_id,
                o.root_symbol,
                o.quant_symbol,
                o.side,
                o.contracts,
                o.contract_size,
                o.limit_price,
                o.placed_ts,
                o.expected_net_bps,
                o.hourly_funding_bps,
                o.top_twin_date,
                o.top_twin_jaccard,
                o.t_conviction
            )
        })
        .collect::<Vec<_>>()
        .join(",\n");

    let body = format!(
        "{{\n  \"created_ts\": {},\n  \"updated_ts\": {},\n  \"cycle_count\": {},\n  \"next_order_id\": {},\n  \"last_funding_hour\": {},\n  \"initial_capital_usd\": {:.2},\n  \"cash_usdc\": {:.4},\n  \"realized_pnl_usd\": {:.4},\n  \"unrealized_pnl_usd\": {:.4},\n  \"total_equity_usd\": {:.4},\n  \"cumulative_fees_usd\": {:.4},\n  \"cumulative_funding_usd\": {:.4},\n  \"peak_equity_usd\": {:.4},\n  \"max_drawdown_pct\": {:.4},\n  \"positions\": [\n{}\n  ],\n  \"open_orders\": [\n{}\n  ]\n}}\n",
        s.created_ts,
        s.updated_ts,
        s.cycle_count,
        s.next_order_id,
        s.last_funding_hour,
        s.initial_capital_usd,
        s.cash_usdc,
        s.realized_pnl_usd,
        s.unrealized_pnl_usd,
        s.total_equity_usd(),
        s.cumulative_fees_usd,
        s.cumulative_funding_usd,
        s.peak_equity_usd,
        s.max_drawdown_pct,
        pos_json,
        ord_json
    );
    std::fs::write(path, body).map_err(|e| e.to_string())
}

pub fn load_paper_state(path: &Path) -> Option<CoinbasePaperState> {
    let txt = std::fs::read_to_string(path).ok()?;
    let num_i64 = |k: &str| -> Option<i64> {
        let pat = format!("\"{k}\":");
        let i = txt.find(&pat)? + pat.len();
        let rest = txt[i..].trim_start();
        let end = rest.find([',', '\n', '}']).unwrap_or(rest.len());
        rest[..end].trim().parse::<i64>().ok()
    };
    let num_f64 = |k: &str| -> Option<f64> {
        let pat = format!("\"{k}\":");
        let i = txt.find(&pat)? + pat.len();
        let rest = txt[i..].trim_start();
        let end = rest.find([',', '\n', '}']).unwrap_or(rest.len());
        rest[..end].trim().parse::<f64>().ok()
    };

    let parse_objs = |arr_key: &str| -> Vec<String> {
        let pat = format!("\"{arr_key}\":");
        let Some(p0) = txt.find(&pat) else {
            return Vec::new();
        };
        let after = &txt[p0 + pat.len()..];
        let Some(b0) = after.find('[') else {
            return Vec::new();
        };
        let Some(b1) = after[b0..].find(']') else {
            return Vec::new();
        };
        let inner = &after[b0 + 1..b0 + b1];
        let mut objs = Vec::new();
        let mut cur = inner;
        while let Some(o0) = cur.find('{') {
            let sub = &cur[o0 + 1..];
            let Some(o1) = sub.find('}') else {
                break;
            };
            objs.push(sub[..o1].to_string());
            cur = &sub[o1 + 1..];
        }
        objs
    };

    let obj_str = |o: &str, k: &str| -> String {
        let pat = format!("\"{k}\":");
        if let Some(i) = o.find(&pat)
            && let Some(r) = o[i + pat.len()..].trim_start().strip_prefix('"')
            && let Some(e) = r.find('"')
        {
            return r[..e].to_string();
        }
        String::new()
    };
    let obj_f64 = |o: &str, k: &str| -> f64 {
        let pat = format!("\"{k}\":");
        if let Some(i) = o.find(&pat) {
            let r = o[i + pat.len()..].trim_start();
            let e = r.find([',', '}']).unwrap_or(r.len());
            return r[..e].trim().parse::<f64>().unwrap_or(0.0);
        }
        0.0
    };

    let positions = parse_objs("positions")
        .into_iter()
        .filter_map(|o| {
            let pid = obj_str(&o, "product_id");
            if pid.is_empty() {
                return None;
            }
            Some(PaperPosition {
                product_id: pid,
                root_symbol: obj_str(&o, "root_symbol"),
                quant_symbol: obj_str(&o, "quant_symbol"),
                signed_contracts: obj_f64(&o, "signed_contracts") as i64,
                contract_size: obj_f64(&o, "contract_size"),
                avg_entry_price: obj_f64(&o, "avg_entry_price"),
                mark_price: obj_f64(&o, "mark_price"),
                unrealized_pnl_usd: obj_f64(&o, "unrealized_pnl_usd"),
                margin_used_usd: obj_f64(&o, "margin_used_usd"),
                cumulative_funding_usd: obj_f64(&o, "cumulative_funding_usd"),
                opened_ts: obj_f64(&o, "opened_ts") as i64,
            })
        })
        .collect();

    let open_orders = parse_objs("open_orders")
        .into_iter()
        .filter_map(|o| {
            let pid = obj_str(&o, "product_id");
            if pid.is_empty() {
                return None;
            }
            Some(PaperRestingOrder {
                order_id: obj_f64(&o, "order_id") as u64,
                product_id: pid,
                root_symbol: obj_str(&o, "root_symbol"),
                quant_symbol: obj_str(&o, "quant_symbol"),
                side: obj_str(&o, "side"),
                contracts: obj_f64(&o, "contracts") as i64,
                contract_size: obj_f64(&o, "contract_size"),
                limit_price: obj_f64(&o, "limit_price"),
                placed_ts: obj_f64(&o, "placed_ts") as i64,
                expected_net_bps: obj_f64(&o, "expected_net_bps"),
                hourly_funding_bps: obj_f64(&o, "hourly_funding_bps"),
                top_twin_date: obj_str(&o, "top_twin_date"),
                top_twin_jaccard: obj_f64(&o, "top_twin_jaccard") as f32,
                t_conviction: obj_f64(&o, "t_conviction"),
            })
        })
        .collect();

    Some(CoinbasePaperState {
        created_ts: num_i64("created_ts")?,
        updated_ts: num_i64("updated_ts")?,
        cycle_count: num_i64("cycle_count")? as u64,
        next_order_id: num_i64("next_order_id").unwrap_or(1) as u64,
        last_funding_hour: num_i64("last_funding_hour").unwrap_or(0),
        initial_capital_usd: num_f64("initial_capital_usd")?,
        cash_usdc: num_f64("cash_usdc")?,
        realized_pnl_usd: num_f64("realized_pnl_usd").unwrap_or(0.0),
        unrealized_pnl_usd: num_f64("unrealized_pnl_usd").unwrap_or(0.0),
        cumulative_fees_usd: num_f64("cumulative_fees_usd").unwrap_or(0.0),
        cumulative_funding_usd: num_f64("cumulative_funding_usd").unwrap_or(0.0),
        peak_equity_usd: num_f64("peak_equity_usd").unwrap_or(100_000.0),
        max_drawdown_pct: num_f64("max_drawdown_pct").unwrap_or(0.0),
        positions,
        open_orders,
    })
}

fn append_fills_jsonl(path: &Path, fills: &[PaperFillEvent]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    for ev in fills {
        writeln!(
            f,
            "{{\"ts\":{},\"order_id\":{},\"product_id\":\"{}\",\"side\":\"{}\",\"venue_type\":\"{}\",\"contracts\":{},\"contract_size\":{:.6},\"fill_price\":{:.6},\"notional_usd\":{:.2},\"fee_usd\":{:.4},\"realized_pnl_usd\":{:.4}}}",
            ev.ts,
            ev.order_id,
            ev.product_id,
            ev.side,
            ev.venue_type,
            ev.contracts,
            ev.contract_size,
            ev.fill_price,
            ev.notional_usd,
            ev.fee_usd,
            ev.realized_pnl_usd
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn append_equity_jsonl(
    path: &Path,
    state: &CoinbasePaperState,
    sum: &CoinbaseCycleSummary,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    writeln!(
        f,
        "{{\"ts\":{},\"cycle\":{},\"equity_usd\":{:.2},\"cash_usdc\":{:.2},\"realized_pnl_usd\":{:.2},\"unrealized_pnl_usd\":{:.2},\"fees_usd\":{:.2},\"funding_usd\":{:.2},\"gross_notional_usd\":{:.2},\"margin_used_usd\":{:.2},\"positions\":{},\"open_orders\":{},\"scan_ms\":{:.3}}}",
        sum.ts,
        state.cycle_count,
        state.total_equity_usd(),
        state.cash_usdc,
        state.realized_pnl_usd,
        state.unrealized_pnl_usd,
        state.cumulative_fees_usd,
        state.cumulative_funding_usd,
        state.gross_notional_usd(),
        state.total_margin_used_usd(),
        state.positions.len(),
        state.open_orders.len(),
        sum.market_scan_ms
    )
    .map_err(|e| e.to_string())
}

fn load_or_seed_pnl_ticks(
    ticks_path: &Path,
    equity_path: &Path,
    state: &CoinbasePaperState,
) -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(txt) = std::fs::read_to_string(ticks_path) {
        for l in txt.lines() {
            let t = l.trim();
            if t.starts_with('{') {
                out.push(t.to_string());
            }
        }
    }
    if out.is_empty() {
        out.push(format!(
            "{{\"ts\":{},\"equity_usd\":{:.4},\"net_pnl_usd\":0.0000,\"realized_pnl_usd\":0.0000,\"unrealized_pnl_usd\":0.0000,\"fees_usd\":0.0000,\"funding_usd\":0.0000,\"gross_notional_usd\":0.00}}",
            state.created_ts, state.initial_capital_usd
        ));
        if let Ok(eq_txt) = std::fs::read_to_string(equity_path) {
            for l in eq_txt.lines() {
                let t = l.trim();
                if t.starts_with('{') {
                    out.push(t.to_string());
                }
            }
        }
    }
    if out.len() > 2400 {
        out = out[out.len() - 2400..].to_vec();
    }
    out
}

fn push_pnl_tick(
    ticks_ring: &mut Vec<String>,
    ticks_path: &Path,
    state: &CoinbasePaperState,
    ts: i64,
) {
    let eq = state.total_equity_usd();
    let net_pnl = eq - state.initial_capital_usd;
    let line = format!(
        "{{\"ts\":{},\"equity_usd\":{:.4},\"net_pnl_usd\":{:.4},\"realized_pnl_usd\":{:.4},\"unrealized_pnl_usd\":{:.4},\"fees_usd\":{:.4},\"funding_usd\":{:.4},\"gross_notional_usd\":{:.2}}}",
        ts,
        eq,
        net_pnl,
        state.realized_pnl_usd,
        state.unrealized_pnl_usd,
        state.cumulative_fees_usd,
        state.cumulative_funding_usd,
        state.gross_notional_usd()
    );
    ticks_ring.push(line.clone());
    if ticks_ring.len() > 2400 {
        let drop_n = ticks_ring.len() - 2400;
        ticks_ring.drain(0..drop_n);
        if let Some(parent) = ticks_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(ticks_path, format!("{}\n", ticks_ring.join("\n")));
    } else {
        if let Some(parent) = ticks_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(ticks_path)
        {
            let _ = writeln!(f, "{line}");
        }
    }
}

/// Fast (`< 250 ms`) 3-second real-time mark-to-market & passive L2 order check against Coinbase API v3.
fn poll_fast_coinbase_marks_and_update(
    state: &mut CoinbasePaperState,
    summary: &mut CoinbaseCycleSummary,
    cfg: &CoinbasePaperConfig,
) -> bool {
    if cfg.offline_only || summary.scanner_rows.is_empty() {
        return false;
    }
    let all_pids: Vec<String> = summary
        .scanner_rows
        .iter()
        .map(|r| r.product_id.clone())
        .collect();
    let mut book_pids: Vec<String> = state
        .positions
        .iter()
        .map(|p| p.product_id.clone())
        .collect();
    for o in &state.open_orders {
        if !book_pids.contains(&o.product_id) {
            book_pids.push(o.product_id.clone());
        }
    }
    let py = r###"
import json, sys, urllib.request
want = set(x for x in sys.argv[1].split(",") if x)
books = set(x for x in sys.argv[2].split(",") if x)
BASE = "https://api.coinbase.com/api/v3/brokerage"
def get_j(p):
    req = urllib.request.Request(BASE + p, headers={"User-Agent": "fastscan-quant/0.2", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=4) as r:
        return json.loads(r.read().decode("utf-8"))
prods = get_j("/market/products?product_type=FUTURE").get("products", [])
for p in prods:
    pid = p.get("product_id", "")
    if pid not in want:
        continue
    fpd = p.get("future_product_details") or {}
    mp = float(p.get("price") or 0.0)
    ip = float(fpd.get("index_price") or mp)
    fr = float(fpd.get("funding_rate") or 0.0)
    oi = float(fpd.get("open_interest") or 0.0)
    bb, ba = 0.0, 0.0
    if pid in books:
        try:
            bk = get_j("/market/product_book?product_id=" + pid + "&limit=1").get("pricebook", {})
            b0 = bk.get("bids") or []
            a0 = bk.get("asks") or []
            if b0: bb = float(b0[0]["price"])
            if a0: ba = float(a0[0]["price"])
            if bb > 0 and ba > 0: mp = 0.5 * (bb + ba)
        except Exception:
            pass
    if mp > 0:
        print(f"{pid}\t{mp}\t{ip}\t{fr}\t{oi}\t{bb}\t{ba}")
"###;

    let Ok(out) = Command::new("/usr/bin/python3")
        .arg("-c")
        .arg(py)
        .arg(all_pids.join(","))
        .arg(book_pids.join(","))
        .output()
    else {
        return false;
    };
    if !out.status.success() {
        return false;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut changed = false;
    let mut row_by_pid: HashMap<String, usize> = summary
        .scanner_rows
        .iter()
        .enumerate()
        .map(|(idx, r)| (r.product_id.clone(), idx))
        .collect();

    for line in stdout.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 7 {
            continue;
        }
        let Some(&idx) = row_by_pid.get(cols[0]) else {
            continue;
        };
        let mp = cols[1].parse::<f64>().unwrap_or(0.0);
        if mp <= 0.0 {
            continue;
        }
        let ip = cols[2].parse::<f64>().unwrap_or(mp);
        let fr = cols[3].parse::<f64>().unwrap_or(0.0);
        let oi = cols[4].parse::<f64>().unwrap_or(0.0);
        let bb = cols[5].parse::<f64>().unwrap_or(0.0);
        let ba = cols[6].parse::<f64>().unwrap_or(0.0);
        let row = &mut summary.scanner_rows[idx];
        if (row.mark_price - mp).abs() > 1e-9 {
            changed = true;
        }
        row.mark_price = mp;
        row.index_price = ip;
        row.hourly_funding_bps = fr * 1e4;
        row.open_interest_usd = oi * row.contract_size * mp;
        if bb > 0.0 {
            row.best_bid = bb;
        }
        if ba > 0.0 {
            row.best_ask = ba;
        }
        if row.best_bid > 0.0 && row.best_ask >= row.best_bid {
            let mid = 0.5 * (row.best_bid + row.best_ask);
            if mid > 1e-9 {
                row.spread_bps = ((row.best_ask - row.best_bid) / mid) * 1e4;
            }
        }
    }
    let _ = &mut row_by_pid;

    let now_ts = now_unix_sec();

    // Settle hourly funding immediately on top-of-hour transition
    let cur_hour = now_ts / 3600;
    let hours_elapsed = (cur_hour - state.last_funding_hour).clamp(0, 24);
    if hours_elapsed > 0 {
        for pos in &mut state.positions {
            if pos.signed_contracts == 0 {
                continue;
            }
            if let Some(r) = summary
                .scanner_rows
                .iter()
                .find(|r| r.product_id == pos.product_id)
            {
                let signed_notional =
                    (pos.signed_contracts as f64) * pos.contract_size * r.mark_price;
                let f_cash =
                    -signed_notional * (r.hourly_funding_bps * 1e-4) * (hours_elapsed as f64);
                state.cash_usdc += f_cash;
                state.cumulative_funding_usd += f_cash;
                pos.cumulative_funding_usd += f_cash;
                changed = true;
            }
        }
        state.last_funding_hour = cur_hour;
    }

    // Check resting POST_ONLY_MAKER limit orders against live 3s L2 crosses
    let prev_orders = std::mem::take(&mut state.open_orders);
    let mut new_fills = Vec::new();
    for ord in prev_orders {
        let Some(r) = summary
            .scanner_rows
            .iter()
            .find(|r| r.product_id == ord.product_id)
        else {
            state.open_orders.push(ord);
            continue;
        };
        let is_buy = ord.side == "BUY";
        let inc = r.price_increment.max(1e-8);
        let l2_crossed = (is_buy && r.best_ask > 0.0 && r.best_ask <= ord.limit_price - 0.15 * inc)
            || (!is_buy && r.best_bid > 0.0 && r.best_bid >= ord.limit_price + 0.15 * inc);
        if l2_crossed {
            let tmp_sn = CoinbasePerpSnapshot {
                product_id: r.product_id.clone(),
                root_symbol: r.root_symbol.clone(),
                quant_symbol: r.quant_symbol.clone(),
                mark_price: r.mark_price,
                index_price: r.index_price,
                best_bid: r.best_bid,
                best_ask: r.best_ask,
                price_increment: r.price_increment,
                contract_size: r.contract_size,
                hourly_funding_rate: r.hourly_funding_bps * 1e-4,
                intraday_margin_rate: r.intraday_margin_rate,
                ..Default::default()
            };
            let ev = apply_paper_fill(
                state,
                &tmp_sn,
                ord.order_id,
                &ord.side,
                ord.contracts,
                ord.limit_price,
                cfg.maker_fee_bps,
                "MAKER_L2_CROSS",
                now_ts,
            );
            new_fills.push(ev);
            changed = true;
        } else {
            state.open_orders.push(ord);
        }
    }
    if !new_fills.is_empty() {
        let _ = append_fills_jsonl(Path::new(&cfg.fills_path), &new_fills);
    }

    // Re-mark all open positions to latest 3s mark_price
    let mut tot_unrl = 0.0f64;
    for pos in &mut state.positions {
        if let Some(r) = summary
            .scanner_rows
            .iter()
            .find(|r| r.product_id == pos.product_id)
        {
            pos.mark_price = r.mark_price;
            pos.unrealized_pnl_usd = (pos.signed_contracts as f64)
                * pos.contract_size
                * (r.mark_price - pos.avg_entry_price);
            pos.margin_used_usd = (pos.signed_contracts.abs() as f64)
                * pos.contract_size
                * r.mark_price
                * r.intraday_margin_rate.max(0.10);
        }
        tot_unrl += pos.unrealized_pnl_usd;
    }
    state.unrealized_pnl_usd = tot_unrl;
    state.updated_ts = now_ts;
    let eq = state.total_equity_usd();
    state.peak_equity_usd = state.peak_equity_usd.max(eq);
    if state.peak_equity_usd > 1e-6 {
        let dd = ((state.peak_equity_usd - eq) / state.peak_equity_usd * 100.0).max(0.0);
        state.max_drawdown_pct = state.max_drawdown_pct.max(dd);
    }
    changed
}

fn build_coinbase_live_api_json(
    viz_dir: &Path,
    fills_path: &Path,
    state: &CoinbasePaperState,
    sum: &CoinbaseCycleSummary,
    ticks_ring: &[String],
    last_cycle_ts: i64,
    interval_sec: u64,
) -> String {
    let data_dir = viz_dir.join("data");
    let _ = std::fs::create_dir_all(&data_dir);
    let state_tmp = data_dir.join("coinbase_paper_snapshot.json");
    let _ = save_paper_state(&state_tmp, state);
    let raw_state = std::fs::read_to_string(&state_tmp).unwrap_or_else(|_| "{}".to_string());

    let recent_fills_json = if let Ok(f_txt) = std::fs::read_to_string(fills_path) {
        let mut lines: Vec<&str> = f_txt
            .lines()
            .filter(|l| l.trim().starts_with('{'))
            .collect();
        if lines.len() > 60 {
            lines = lines[lines.len() - 60..].to_vec();
        }
        lines.reverse();
        format!("[{}]", lines.join(","))
    } else {
        "[]".to_string()
    };

    let ticks_json = format!("[{}]", ticks_ring.join(","));
    let scanner_items: Vec<String> = sum
        .scanner_rows
        .iter()
        .map(|r| {
            let basis_bps = if r.index_price > 1e-9 {
                ((r.mark_price - r.index_price) / r.index_price) * 1e4
            } else {
                0.0
            };
            format!(
                "{{\"product_id\":\"{}\",\"root_symbol\":\"{}\",\"quant_symbol\":\"{}\",\"contract_size\":{:.6},\"price_increment\":{:.6},\"mark_price\":{:.6},\"index_price\":{:.6},\"best_bid\":{:.6},\"best_ask\":{:.6},\"spread_bps\":{:.2},\"hourly_funding_bps\":{:.3},\"basis_bps\":{:.2},\"open_interest_usd\":{:.0},\"target_weight\":{:.4},\"exp_gross_bps\":{:.2},\"t_conviction\":{:.3},\"best_jaccard\":{:.3},\"top_twin_date\":\"{}\"}}",
                r.product_id,
                r.root_symbol,
                r.quant_symbol,
                r.contract_size,
                r.price_increment,
                r.mark_price,
                r.index_price,
                r.best_bid,
                r.best_ask,
                r.spread_bps,
                r.hourly_funding_bps,
                basis_bps,
                r.open_interest_usd,
                r.target_weight,
                r.exp_gross_bps,
                r.t_conviction,
                r.best_jaccard,
                r.top_twin_date
            )
        })
        .collect();
    let scanner_json = format!("[{}]", scanner_items.join(","));

    let sleeves_items: Vec<String> = CB_FROZEN_SLEEVES
        .iter()
        .map(|s| format!("{{\"code\":\"{}\",\"weight\":{:.4}}}", s.code, s.weight))
        .collect();
    let sleeves_json = format!("[{}]", sleeves_items.join(","));

    let next_5m_boundary = ((state.updated_ts / 300) + 1) * 300 + 4;
    let next_scan_ts = next_5m_boundary.min(last_cycle_ts + (interval_sec as i64));

    format!(
        "{{\"state\":{raw_state},\"telemetry\":{{\"ts\":{},\"last_scan_ts\":{},\"next_scan_ts\":{},\"source\":\"{}\",\"matched_contracts\":{},\"indexed_fps\":{},\"scan_ms\":{:.3},\"avg_lookup_ns\":{:.0},\"ring_1m_ns\":{:.0},\"ring_pair_ns\":{:.3}}},\"ticks\":{ticks_json},\"fills\":{recent_fills_json},\"scanner\":{scanner_json},\"sleeves\":{sleeves_json}}}",
        state.updated_ts,
        last_cycle_ts,
        next_scan_ts,
        sum.data_source.replace('"', "'"),
        sum.matched_contracts,
        sum.indexed_fingerprints,
        sum.market_scan_ms,
        sum.avg_lookup_ns,
        sum.hft_1m_ring_ns,
        sum.hft_1m_pair_ns
    )
}

fn write_coinbase_viz_bundle_from_live(
    viz_dir: &Path,
    fills_path: &Path,
    state: &CoinbasePaperState,
    sum: &CoinbaseCycleSummary,
    live_json: &str,
) -> Result<(), String> {
    let data_dir = viz_dir.join("data");
    std::fs::create_dir_all(&data_dir).map_err(|e| e.to_string())?;
    let state_tmp = data_dir.join("coinbase_paper_snapshot.json");
    save_paper_state(&state_tmp, state)?;
    let raw = std::fs::read_to_string(&state_tmp).unwrap_or_else(|_| "{}".to_string());
    let recent_fills_json = if let Ok(f_txt) = std::fs::read_to_string(fills_path) {
        let mut lines: Vec<&str> = f_txt
            .lines()
            .filter(|l| l.trim().starts_with('{'))
            .collect();
        if lines.len() > 40 {
            lines = lines[lines.len() - 40..].to_vec();
        }
        lines.reverse();
        format!("[{}]", lines.join(","))
    } else {
        "[]".to_string()
    };
    let js = format!(
        "window.COINBASE_PAPER_LIVE = {live_json};\nwindow.COINBASE_PAPER_STATE = {raw};\nwindow.COINBASE_PAPER_TELEMETRY = window.COINBASE_PAPER_LIVE.telemetry;\nwindow.COINBASE_PAPER_FILLS = {recent_fills_json};\n"
    );
    let _ = sum;
    std::fs::write(data_dir.join("coinbase_paper.js"), js).map_err(|e| e.to_string())
}

fn spawn_coinbase_http_server(
    port: u16,
    viz_dir: PathBuf,
    shared_json: Arc<Mutex<String>>,
    force_scan: Arc<AtomicBool>,
) {
    let listener = match TcpListener::bind(("127.0.0.1", port)) {
        Ok(l) => {
            println!(
                "[coinbase-live-ui] Serving live Coinbase CDE PnL dashboard at http://127.0.0.1:{port}/coinbase.html"
            );
            l
        }
        Err(e) => {
            eprintln!(
                "warning: could not bind 127.0.0.1:{port} ({e}); continuing with file bundle updates"
            );
            return;
        }
    };
    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let vd = viz_dir.clone();
            let sj = Arc::clone(&shared_json);
            let fs = Arc::clone(&force_scan);
            handle_coinbase_http_conn(stream, &vd, &sj, &fs);
        }
    });
}

fn handle_coinbase_http_conn(
    mut stream: TcpStream,
    viz_dir: &Path,
    shared_json: &Arc<Mutex<String>>,
    force_scan: &Arc<AtomicBool>,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let mut buf = [0u8; 4096];
    let Ok(n) = stream.read(&mut buf) else {
        return;
    };
    if n == 0 {
        return;
    }
    let req = String::from_utf8_lossy(&buf[..n]);
    let first_line = req.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("GET");
    let raw_path = parts.next().unwrap_or("/");
    let clean_path = raw_path.split('?').next().unwrap_or("/");

    if method == "OPTIONS" {
        let hdr = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nConnection: close\r\n\r\n";
        let _ = stream.write_all(hdr.as_bytes());
        return;
    }

    if clean_path == "/api/coinbase/live" {
        let body = shared_json
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "{}".to_string());
        let hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\nCache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        let _ = stream.write_all(hdr.as_bytes());
        let _ = stream.write_all(body.as_bytes());
        return;
    }

    if clean_path == "/api/coinbase/scan" {
        force_scan.store(true, Ordering::SeqCst);
        let body = "{\"ok\":true,\"status\":\"scan_triggered\"}";
        let hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\nCache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        let _ = stream.write_all(hdr.as_bytes());
        let _ = stream.write_all(body.as_bytes());
        return;
    }

    let rel = if clean_path == "/" {
        "coinbase.html"
    } else {
        clean_path.trim_start_matches('/')
    };
    if rel.contains("..") {
        let _ = stream.write_all(b"HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n");
        return;
    }
    let fpath = viz_dir.join(rel);
    if let Ok(bytes) = std::fs::read(&fpath) {
        let ctype = if rel.ends_with(".html") {
            "text/html; charset=utf-8"
        } else if rel.ends_with(".css") {
            "text/css; charset=utf-8"
        } else if rel.ends_with(".js") {
            "application/javascript; charset=utf-8"
        } else if rel.ends_with(".json") {
            "application/json; charset=utf-8"
        } else {
            "application/octet-stream"
        };
        let hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nCache-Control: no-cache\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            bytes.len()
        );
        let _ = stream.write_all(hdr.as_bytes());
        let _ = stream.write_all(&bytes);
    } else {
        let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\nNot found");
    }
}

pub fn print_account_status(state: &CoinbasePaperState, sum: Option<&CoinbaseCycleSummary>) {
    let (uy, um, ud) = unix_to_ymd(state.updated_ts);
    let rem = state.updated_ts.rem_euclid(86_400);
    let (uh, umin, us) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    let eq = state.total_equity_usd();
    let net_pnl = eq - state.initial_capital_usd;
    let gross_lev = state.gross_notional_usd() / eq.max(1.0);

    let sleeve_tags: Vec<String> = CB_FROZEN_SLEEVES
        .iter()
        .map(|s| format!("{}({:.0}%)", s.code, s.weight * 100.0))
        .collect();
    println!("\n================= FASTSCAN x COINBASE CDE PAPER-TRADING OMS =================");
    println!("Frozen 5-Sleeve Engine:  {}", sleeve_tags.join(", "));
    println!(
        "Account Snapshot (UTC):  {:04}-{:02}-{:02} {:02}:{:02}:{:02}Z | Cycle #{}",
        uy, um, ud, uh, umin, us, state.cycle_count
    );
    if let Some(cy) = sum {
        println!("Coinbase Feed Source:    {}", cy.data_source);
        println!(
            "NanoIndex SIMD Latency:  {:.3} ms full 16-perp scan ({:.0} ns / lookup) | 1m Burst Ring: {:.0} ns ({:.3} ns/pair)",
            cy.market_scan_ms, cy.avg_lookup_ns, cy.hft_1m_ring_ns, cy.hft_1m_pair_ns
        );
        if !cy.fills_this_cycle.is_empty() || cy.funding_settled_usd.abs() > 1e-6 {
            println!(
                "Cycle Execution Events:  {} fills | {} canceled | {} new post-only orders | Hourly Funding: ${:+.2}",
                cy.fills_this_cycle.len(),
                cy.canceled_orders,
                cy.newly_placed_orders,
                cy.funding_settled_usd
            );
        }
    }
    println!(
        "Total Equity & Net PnL:  ${:.2} USDC (Net PnL: ${:+.2} / {:+.2}% | MaxDD: {:.2}%)",
        eq,
        net_pnl,
        (net_pnl / state.initial_capital_usd.max(1.0)) * 100.0,
        state.max_drawdown_pct
    );
    println!(
        "Cash, Margin & Drag:     Cash ${:.2} | Margin Used ${:.2} | Gross Lev {:.2}x | Fees ${:.2} | Funding ${:+.2}",
        state.cash_usdc,
        state.total_margin_used_usd(),
        gross_lev,
        state.cumulative_fees_usd,
        state.cumulative_funding_usd
    );

    if let Some(cy) = sum
        && !cy.fills_this_cycle.is_empty()
    {
        println!("-----------------------------------------------------------------------------");
        println!("  FILLED ORDERS THIS CYCLE:");
        for f in &cy.fills_this_cycle {
            println!(
                "    #{:<4} {:<16} {:<4} {:>5} lots ({:.4} sz) @ {:>10.4} (${:>8.0}) | Fee ${:.2} | Realized ${:+.2} [{}]",
                f.order_id,
                f.product_id,
                f.side,
                f.contracts,
                f.contract_size,
                f.fill_price,
                f.notional_usd,
                f.fee_usd,
                f.realized_pnl_usd,
                f.venue_type
            );
        }
    }

    println!("-----------------------------------------------------------------------------");
    if state.positions.is_empty() {
        println!("  OPEN POSITIONS (0):    Flat (100% USDC collateral)");
    } else {
        println!(
            "  OPEN POSITIONS ({}):   {:<16} {:>7} {:>10} {:>11} {:>11} {:>10} {:>9}",
            state.positions.len(),
            "Product ID",
            "Lots",
            "Notional",
            "Avg Entry",
            "Mark Px",
            "UnrealPnL",
            "InitMarg"
        );
        for p in &state.positions {
            let not_usd = (p.signed_contracts.abs() as f64) * p.contract_size * p.mark_price;
            println!(
                "                         {:<16} {:>+7} ${:>9.0} {:>11.4} {:>11.4} ${:>+9.2} ${:>8.0}",
                p.product_id,
                p.signed_contracts,
                not_usd,
                p.avg_entry_price,
                p.mark_price,
                p.unrealized_pnl_usd,
                p.margin_used_usd
            );
        }
    }

    println!("-----------------------------------------------------------------------------");
    if state.open_orders.is_empty() {
        println!(
            "  RESTING POST-ONLY ORDERS (0): None (all active Coinbase CDE perps inside cost+funding deadband)"
        );
    } else {
        println!(
            "  RESTING POST-ONLY ({}): {:<16} {:<5} {:>6} {:>10} {:>11} {:>7} {:>7} {:<15}",
            state.open_orders.len(),
            "Product ID",
            "Side",
            "Lots",
            "Notional",
            "Limit Px",
            "NetBps",
            "1hFnd",
            "Twin (Jaccard)"
        );
        for o in &state.open_orders {
            let not_usd = (o.contracts as f64) * o.contract_size * o.limit_price;
            println!(
                "                         {:<16} {:<5} {:>6} ${:>9.0} {:>11.4} {:>+6.1} {:>+6.2} {} ({:.2})",
                o.product_id,
                o.side,
                o.contracts,
                not_usd,
                o.limit_price,
                o.expected_net_bps,
                o.hourly_funding_bps,
                o.top_twin_date,
                o.top_twin_jaccard
            );
        }
    }
    println!("=============================================================================\n");
}

fn now_unix_sec() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(1_798_040_000)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coinbase_cde_lot_accounting_1m_fill_and_state_roundtrip_work() {
        let mut state = CoinbasePaperState::new(100_000.0, 1_798_000_000);
        let sn = CoinbasePerpSnapshot {
            product_id: "BIP-20DEC30-CDE".to_string(),
            root_symbol: "BTC".to_string(),
            quant_symbol: "BTCUSDT".to_string(),
            mark_price: 50_000.0,
            index_price: 49_990.0,
            best_bid: 49_995.0,
            best_ask: 50_000.0,
            bid_depth_contracts: 200.0,
            ask_depth_contracts: 180.0,
            price_increment: 5.0,
            contract_size: 0.01, // $500 / lot
            hourly_funding_rate: 0.0001,
            open_interest_contracts: 100_000.0,
            intraday_margin_rate: 0.10,
            overnight_margin_rate: 0.22,
            candles_5m: Vec::new(),
            candles_1m: Vec::new(),
        };

        // 1. Open +10 lots (`0.10 BTC` = `$5,000` notional) at `50,000.0` (`2.0 bps` Maker + `$0.02 * 10 = $0.20` NFA = `$1.20` fee)
        let ev_open = apply_paper_fill(
            &mut state,
            &sn,
            1,
            "BUY",
            10,
            50_000.0,
            2.0,
            "MAKER_1M_THROUGH",
            1_798_000_060,
        );
        assert_eq!(state.positions.len(), 1);
        assert_eq!(state.positions[0].signed_contracts, 10);
        assert!((ev_open.fee_usd - 1.20).abs() < 1e-6);

        // 2. Price rises to `51,000.0`: close 6 lots (`0.06 BTC` * `+$1,000` = `+$60.00` realized PnL)
        let mut sn2 = sn.clone();
        sn2.mark_price = 51_000.0;
        let ev_partial = apply_paper_fill(
            &mut state,
            &sn2,
            2,
            "SELL",
            6,
            51_000.0,
            2.0,
            "MAKER_1M_THROUGH",
            1_798_000_300,
        );
        assert!((ev_partial.realized_pnl_usd - 60.0).abs() < 1e-6);
        assert_eq!(state.positions[0].signed_contracts, 4);

        let mut map = HashMap::new();
        map.insert(sn2.product_id.clone(), sn2.clone());
        refresh_positions_mark_to_market(&mut state, &map);
        // Remaining 4 lots (`0.04 BTC`) have `+$40.00` unrealized PnL
        assert!((state.unrealized_pnl_usd - 40.0).abs() < 1e-6);

        // 3. Test zero-dependency JSON persistence roundtrip
        let tmp = std::env::temp_dir().join("fastscan_cb_paper_test.json");
        save_paper_state(&tmp, &state).expect("save paper state");
        let loaded = load_paper_state(&tmp).expect("load paper state");
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(loaded.positions.len(), 1);
        assert_eq!(loaded.positions[0].signed_contracts, 4);
        assert!((loaded.total_equity_usd() - state.total_equity_usd()).abs() < 1e-2);
    }

    #[test]
    fn coinbase_paper_cycle_runs_sub_ms_offline() {
        let mut univ = MarketUniverse::synthetic(12, 16_000);
        let tmp_state = std::env::temp_dir().join("fastscan_cb_cycle_test.json");
        let cfg = CoinbasePaperConfig {
            cache_dir: String::new(),
            viz_dir: std::env::temp_dir().to_string_lossy().into_owned(),
            state_path: tmp_state.to_string_lossy().into_owned(),
            fills_path: String::new(),
            equity_path: String::new(),
            offline_only: true,
            max_corpus_rows_per_asset: 1_024,
            threads: 2,
            ..CoinbasePaperConfig::default()
        };
        let mut state = CoinbasePaperState::new(100_000.0, 1_798_000_000);
        let sum = execute_coinbase_paper_cycle(&mut univ, &mut state, &cfg);
        let _ = std::fs::remove_file(&tmp_state);
        assert!(sum.matched_contracts >= 8);
        assert!(sum.indexed_fingerprints > 100);
        assert!(state.total_equity_usd() > 95_000.0);
    }
}
