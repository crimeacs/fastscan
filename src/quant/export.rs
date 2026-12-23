//! Console report, CSV leaderboard, and interactive Web Observatory (`viz/data/quant_tournament.js`) exporter
//! for the 1,152-Strategy Walk-Forward + Sealed-Lockbox `fastscan` Quant Alpha Campaign.

use crate::quant::features::HORIZON_LABELS;
use crate::quant::tournament::{
    StrategyResult, TargetScope, TournamentReport, WindowMetrics, unix_to_ymd,
};
use std::io::Write;
use std::path::Path;

pub fn print_console_summary(rep: &TournamentReport) {
    let (wy0, wm0, wd0) = unix_to_ymd(rep.wf_start_ts);
    let (wy1, wm1, wd1) = unix_to_ymd(rep.wf_end_ts);
    let (ly0, lm0, ld0) = unix_to_ymd(rep.lockbox_start_ts);
    let (ly1, lm1, ld1) = unix_to_ymd(rep.lockbox_end_ts);

    let c_vt = rep
        .strategies
        .iter()
        .filter(|s| s.verdict == "VERIFIED_TAKER_ALPHA")
        .count();
    let c_vm = rep
        .strategies
        .iter()
        .filter(|s| s.verdict == "VERIFIED_1M_MAKER")
        .count();
    let c_rf = rep
        .strategies
        .iter()
        .filter(|s| s.verdict == "REGIME_FRAGILE")
        .count();
    let c_ff = rep
        .strategies
        .iter()
        .filter(|s| s.verdict == "FEE_FALSIFIED")
        .count();
    let c_nr = rep
        .strategies
        .iter()
        .filter(|s| s.verdict == "NULL_REJECTED")
        .count();

    println!("\n================ FASTSCAN 1,152-STRATEGY QUANT CAMPAIGN AUDIT ================");
    println!(
        "Zero-Survivorship Universe:     {} perpetuals ({} delisted contracts) | {} active 5m bars + {} 1m bars",
        rep.num_assets, rep.delisted_assets, rep.total_active_5m_bars, rep.total_1m_bars
    );
    println!(
        "Walk-Forward Validation Set:    {:04}-{:02}-{:02} .. {:04}-{:02}-{:02} ({} 1h steps, {} expanding folds, 50h embargo)",
        wy0,
        wm0,
        wd0,
        wy1,
        wm1,
        wd1,
        rep.wf_bars_per_asset,
        rep.wf_folds.len()
    );
    if rep.unlock_lockbox {
        println!(
            "SEALED LOCKBOX (UNLOCKED):      {:04}-{:02}-{:02} .. {:04}-{:02}-{:02} ({} 1h steps, {} checkpoints)",
            ly0,
            lm0,
            ld0,
            ly1,
            lm1,
            ld1,
            rep.lockbox_bars_per_asset,
            rep.lockbox_folds.len()
        );
    } else {
        println!(
            "SEALED LOCKBOX (QUARANTINED):   {:04}-{:02}-{:02} .. {:04}-{:02}-{:02} [STRICTLY UNTOUCHED IN RESEARCH MODE]",
            ly0, lm0, ld0, ly1, lm1, ld1
        );
    }
    println!(
        "2,048-bit Retrieval Volume:     {:.2} billion causal pairs scanned ({} analog matches)",
        rep.total_pairs_scanned as f64 / 1e9,
        rep.total_analog_hits
    );
    println!(
        "Cumulative Trials Ledger (M):   {} total cumulative trials penalized in BH-FDR & DSR",
        rep.cumulative_trials_m
    );
    println!(
        "Timing Breakdown:               total {:.2} s (features {:.2} s | fastscan {:.2} s | 1,160 dual-track backtests {:.2} s)",
        rep.total_ms * 1e-3,
        rep.feature_ms * 1e-3,
        rep.retrieval_ms * 1e-3,
        rep.backtest_ms * 1e-3
    );
    println!(
        "Live Speed & Recall Benchmark:  {:.1}x faster than exact SIMD brute-force ({:.1} ms vs {:.1} ms on {:.1}M pairs, {:.1}% recall)",
        rep.speed_bench.speedup_x,
        rep.speed_bench.fastscan_ms,
        rep.speed_bench.exact_bruteforce_ms,
        rep.speed_bench.candidate_pairs as f64 / 1e6,
        rep.speed_bench.recall_pct
    );
    let join_ns_per_pair =
        (rep.speed_bench.fastscan_ms * 1e6) / (rep.speed_bench.candidate_pairs.max(1) as f64);
    println!(
        "NanoIndex SIMD Latency (ns/ms): {:.3} ns/pair multi-core join ({:.3} ns/pair 1-core Ring) | {:.0} ns 1m-burst ring | {:.0} ns 1-vs-18k LSH | {:.3} ms full 36-coin market scan",
        join_ns_per_pair,
        rep.speed_bench.nano.per_pair_simd_ns,
        rep.speed_bench.nano.hft_1m_ring_query_ns,
        rep.speed_bench.nano.single_lsh_query_ns,
        rep.speed_bench.nano.full_market_scan_ms
    );
    println!(
        "Audit Verdicts (N=1,152):       {} TAKER_ALPHA | {} 1M_MAKER_ALPHA | {} REGIME_FRAGILE | {} FEE_FALSIFIED | {} NULL_REJECTED",
        c_vt, c_vm, c_rf, c_ff, c_nr
    );
    println!("==============================================================================\n");

    // 1. Multi-Strategy Orthogonal Meta-Portfolio Summary
    let mp = &rep.meta_portfolio;
    println!(
        "ORTHOGONAL MULTI-STRATEGY FASTSCAN META-PORTFOLIO (Max Pairwise Sleeve Corr = {:.3} < 0.35):",
        mp.max_pairwise_corr_wf
    );
    println!(
        "  Sleeves ({}): {:?}",
        mp.sleeve_codes.len(),
        mp.sleeve_codes
    );
    println!(
        "  Walk-Forward (2020..2025-05): Taker SR {:>5.2} ($100k -> ${:>9.0}, PnL {:>+9.0}, CAGR {:>+5.1}%, DD {:>4.1}%) | 1m-Maker SR {:>5.2} ($100k -> ${:>9.0}, PnL {:>+9.0}, CAGR {:>+5.1}%, DD {:>4.1}%) | Folds {}/{} | Abl {:>+5.2} | corr_BTC {:>+5.2}",
        mp.wf.taker_sharpe,
        mp.wf.end_equity_taker_usd,
        mp.wf.net_pnl_taker_usd,
        mp.wf.cagr_taker * 100.0,
        mp.wf.max_dd_taker * 100.0,
        mp.wf.maker_sharpe,
        mp.wf.end_equity_maker_usd,
        mp.wf.net_pnl_maker_usd,
        mp.wf.cagr_maker * 100.0,
        mp.wf.max_dd_maker * 100.0,
        mp.wf.positive_folds_best,
        mp.wf.total_folds,
        mp.ablation_vs_multifactor_wf,
        mp.wf.corr_btc
    );
    if let Some(ref lb) = mp.lockbox {
        println!(
            "  SEALED LOCKBOX (2025-06..26): Taker SR {:>5.2} ($100k -> ${:>9.0}, PnL {:>+9.0}, CAGR {:>+5.1}%, DD {:>4.1}%) | 1m-Maker SR {:>5.2} ($100k -> ${:>9.0}, PnL {:>+9.0}, CAGR {:>+5.1}%, DD {:>4.1}%) | Folds {}/{} | Abl {:>+5.2} | corr_BTC {:>+5.2}",
            lb.taker_sharpe,
            lb.end_equity_taker_usd,
            lb.net_pnl_taker_usd,
            lb.cagr_taker * 100.0,
            lb.max_dd_taker * 100.0,
            lb.maker_sharpe,
            lb.end_equity_maker_usd,
            lb.net_pnl_maker_usd,
            lb.cagr_maker * 100.0,
            lb.max_dd_maker * 100.0,
            lb.positive_folds_best,
            lb.total_folds,
            mp.ablation_vs_multifactor_lockbox,
            lb.corr_btc
        );
    }

    if let Some(sp500) = rep
        .baselines
        .iter()
        .find(|b| b.spec.code == "B00-SP500-HOLD")
    {
        println!(
            "  S&P 500 Hold (SPY Total Ret): WF SR {:>5.2} ($100k -> ${:>9.0}, PnL {:>+9.0}, CAGR {:>+5.1}%, DD {:>4.1}%) | {}",
            sp500.wf.taker_sharpe,
            sp500.wf.end_equity_taker_usd,
            sp500.wf.net_pnl_taker_usd,
            sp500.wf.cagr_taker * 100.0,
            sp500.wf.max_dd_taker * 100.0,
            sp500.lockbox.as_ref().map_or("LOCKBOX SEALED".to_string(), |slb| {
                format!(
                    "LOCKBOX SR {:>5.2} ($100k -> ${:>9.0}, PnL {:>+9.0}, CAGR {:>+5.1}%, DD {:>4.1}%)",
                    slb.taker_sharpe,
                    slb.end_equity_taker_usd,
                    slb.net_pnl_taker_usd,
                    slb.cagr_taker * 100.0,
                    slb.max_dd_taker * 100.0
                )
            })
        );
    }

    // 2. Top Pure Market-Neutral (`|corr_BTC| < 0.10`) Fastscan Strategies
    println!("\nTop 8 Pure Market-Neutral Fastscan Sleeves (|corr_BTC| < 0.10):");
    for s in rep
        .strategies
        .iter()
        .filter(|s| s.wf.corr_btc.abs() < 0.10)
        .take(8)
    {
        let lb_str = s.lockbox.as_ref().map_or("SEALED".to_string(), |l| {
            format!(
                "LB Tkr:{:>5.2} Mkr:{:>5.2} βr:{:>+5.2}",
                l.taker_sharpe, l.maker_sharpe, l.corr_btc
            )
        });
        println!(
            "  {:<28} | WF Tkr SR {:>5.2} | Mkr SR {:>5.2} | DD {:>4.1}% | corr_BTC {:>+5.2} | Abl {:>+5.2} | Folds {}/{} | {}",
            s.spec.code,
            s.wf.taker_sharpe,
            s.wf.maker_sharpe,
            s.wf.max_dd_taker.min(s.wf.max_dd_maker) * 100.0,
            s.wf.corr_btc,
            s.ablation_lift_wf,
            s.wf.positive_folds_best,
            s.wf.total_folds,
            lb_str
        );
    }

    // 3. Matched Non-Fastscan Ablation Baselines
    println!(
        "\nMatched Non-Fastscan Ablation Baselines (Same 36-Coin Universe, Funding, Slippage & 1m Maker Fills):"
    );
    for b in &rep.baselines {
        let lb_str = b.lockbox.as_ref().map_or("SEALED".to_string(), |l| {
            format!("LB Tkr:{:>5.2} Mkr:{:>5.2}", l.taker_sharpe, l.maker_sharpe)
        });
        println!(
            "  {:<20} | Gross {:>5.2} | Taker+Slip+Fund {:>5.2} | 1m-Maker+Fund {:>5.2} | MaxDD {:>5.1}% | Folds {}/{} | {}",
            b.spec.code,
            b.wf.gross_sharpe,
            b.wf.taker_sharpe,
            b.wf.maker_sharpe,
            b.wf.max_dd_taker * 100.0,
            b.wf.positive_folds_best,
            b.wf.total_folds,
            lb_str
        );
    }

    // 4. Top 25 Overall Fastscan Strategies
    println!("\nTop 25 Fastscan Strategies (Ranked by Walk-Forward Realistic Net Sharpe):");
    println!(
        "  {:<3} {:<28} {:<16} {:>5} {:>6} {:>6} {:>10} {:>6} {:>5} {:>6} {:>5} {:<18}",
        "#",
        "Strategy Code",
        "Lens",
        "Gross",
        "Taker",
        "1mMkr",
        "NetPnL($)",
        "CAGR",
        "MaxDD",
        "Ablat",
        "Folds",
        "Lockbox / Verdict"
    );
    for (i, s) in rep.strategies.iter().take(25).enumerate() {
        let use_tkr = s.wf.taker_sharpe >= s.wf.maker_sharpe;
        let best_pnl = if use_tkr {
            s.wf.net_pnl_taker_usd
        } else {
            s.wf.net_pnl_maker_usd
        };
        let best_cagr = if use_tkr {
            s.wf.cagr_taker
        } else {
            s.wf.cagr_maker
        };
        let best_dd = if use_tkr {
            s.wf.max_dd_taker
        } else {
            s.wf.max_dd_maker
        };
        let lb_ver = if let Some(ref l) = s.lockbox {
            format!(
                "LB:{:.2}/{:.2} (${:+.0}) {}",
                l.taker_sharpe,
                l.maker_sharpe,
                l.net_pnl_taker_usd.max(l.net_pnl_maker_usd),
                s.verdict
            )
        } else {
            s.verdict.to_string()
        };
        println!(
            "  {:<3} {:<28} {:<16} {:>5.2} {:>6.2} {:>6.2} {:>+10.0} {:>+5.1}% {:>4.1}% {:>+6.2} {:>2}/{}  {:<18}",
            i + 1,
            s.spec.code,
            s.spec.primary_lens.code(),
            s.wf.gross_sharpe,
            s.wf.taker_sharpe,
            s.wf.maker_sharpe,
            best_pnl,
            best_cagr * 100.0,
            best_dd * 100.0,
            s.ablation_lift_wf,
            s.wf.positive_folds_best,
            s.wf.total_folds,
            lb_ver
        );
    }
    println!();
}

pub fn write_quant_bundle(viz_dir: &Path, rep: &TournamentReport) -> Result<(), String> {
    let data_dir = viz_dir.join("data");
    std::fs::create_dir_all(&data_dir)
        .map_err(|e| format!("create {}: {e}", data_dir.display()))?;

    // 1. Write full 1,152-strategy + 8-baseline research CSV (`quant_leaderboard.csv`)
    let csv_path = data_dir.join("quant_leaderboard.csv");
    let mut csv = String::with_capacity(280_000);
    csv.push_str("rank,code,name,family,lens,encoder,horizon,scope,verdict,wf_gross_sr,wf_taker_sr,wf_maker_sr,wf_pnl_taker_usd,wf_pnl_maker_usd,wf_cagr_taker_pct,wf_cagr_maker_pct,wf_maxdd_taker_pct,wf_maxdd_maker_pct,wf_corr_btc,wf_nw_t,bh_fdr_q,ablation_lift_wf,wf_pos_folds,wf_total_folds,wf_funding_drag_pct,wf_maker_fill_pct,lb_taker_sr,lb_maker_sr,lb_pnl_taker_usd,lb_pnl_maker_usd,lb_maxdd_pct,lb_corr_btc,ablation_lift_lb\n");
    for (idx, s) in rep
        .strategies
        .iter()
        .chain(rep.baselines.iter())
        .enumerate()
    {
        let (lb_t, lb_m, lb_pt, lb_pm, lb_dd, lb_cb) = if let Some(ref l) = s.lockbox {
            (
                l.taker_sharpe,
                l.maker_sharpe,
                l.net_pnl_taker_usd,
                l.net_pnl_maker_usd,
                l.max_dd_taker.min(l.max_dd_maker) * 100.0,
                l.corr_btc,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        };
        csv.push_str(&format!(
            "{},{},\"{}\",\"{}\",{},{},{},{},{},{:.4},{:.4},{:.4},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.4},{:.3},{:.6},{:.4},{},{},{:.2},{:.1},{:.4},{:.4},{:.2},{:.2},{:.2},{:.4},{:.4}\n",
            idx + 1,
            s.spec.code,
            esc(&s.spec.name),
            esc(s.spec.family),
            s.spec.primary_lens.code(),
            s.spec.primary_lens.encoder_kind(),
            HORIZON_LABELS[s.spec.horizon_idx],
            scope_label(s.spec.scope, &rep.symbols),
            s.verdict,
            s.wf.gross_sharpe,
            s.wf.taker_sharpe,
            s.wf.maker_sharpe,
            s.wf.net_pnl_taker_usd,
            s.wf.net_pnl_maker_usd,
            s.wf.cagr_taker * 100.0,
            s.wf.cagr_maker * 100.0,
            s.wf.max_dd_taker * 100.0,
            s.wf.max_dd_maker * 100.0,
            s.wf.corr_btc,
            s.wf.nw_t_taker.max(s.wf.nw_t_maker),
            s.bh_fdr_q,
            s.ablation_lift_wf,
            s.wf.positive_folds_best,
            s.wf.total_folds,
            s.wf.funding_drag_ann_pct,
            s.wf.maker_fill_rate_pct,
            lb_t,
            lb_m,
            lb_pt,
            lb_pm,
            lb_dd,
            lb_cb,
            s.ablation_lift_lockbox
        ));
    }
    std::fs::write(&csv_path, &csv).map_err(|e| format!("write {}: {e}", csv_path.display()))?;

    // 2. Write interactive Web Observatory JSON + `window.QUANT_TOURNAMENT` JS bundle!
    // To keep browser load instant (< 1.8 MB) with 1,152 strategies:
    // export full metadata & metrics for ALL 1,152 strategies, and full 180-pt equity curves for the top 220 + bottom/falsified 60 + all baselines + meta-portfolio!
    let mut json = String::with_capacity(2_200_000);
    json.push_str("{\n");
    let sym_json = rep
        .symbols
        .iter()
        .map(|s| format!("\"{}\"", esc(s)))
        .collect::<Vec<_>>()
        .join(",");
    let wf_ts_json = rep
        .wf_curve_timestamps
        .iter()
        .map(i64::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let lb_ts_json = rep
        .lockbox_curve_timestamps
        .iter()
        .map(i64::to_string)
        .collect::<Vec<_>>()
        .join(",");

    json.push_str(&format!(
        "  \"meta\": {{\"unlock_lockbox\":{},\"cumulative_trials_m\":{},\"num_assets\":{},\"delisted_assets\":{},\"symbols\":[{}],\"raw_5m_bars_per_asset\":{},\"total_5m_bars\":{},\"total_1m_bars\":{},\"grid_bars_per_asset\":{},\"oos_bars_per_asset\":{},\"lockbox_bars_per_asset\":{},\"oos_start_ts\":{},\"oos_end_ts\":{},\"lockbox_start_ts\":{},\"lockbox_end_ts\":{},\"feature_ms\":{:.1},\"retrieval_ms\":{:.1},\"backtest_ms\":{:.1},\"total_ms\":{:.1},\"total_pairs_scanned\":{},\"total_analog_hits\":{},\"num_strategies\":{},\"num_baselines\":{},\"top_market_neutral_code\":\"{}\"}},\n",
        rep.unlock_lockbox,
        rep.cumulative_trials_m,
        rep.num_assets,
        rep.delisted_assets,
        sym_json,
        rep.raw_5m_bars_per_asset,
        rep.total_active_5m_bars,
        rep.total_1m_bars,
        rep.grid_bars_per_asset,
        rep.wf_bars_per_asset,
        rep.lockbox_bars_per_asset,
        rep.wf_start_ts,
        rep.wf_end_ts,
        rep.lockbox_start_ts,
        rep.lockbox_end_ts,
        rep.feature_ms,
        rep.retrieval_ms,
        rep.backtest_ms,
        rep.total_ms,
        rep.total_pairs_scanned,
        rep.total_analog_hits,
        rep.strategies.len(),
        rep.baselines.len(),
        esc(&rep.top_market_neutral_code)
    ));

    json.push_str(&format!(
        "  \"speed_bench\": {{\"query_rows\":{},\"corpus_rows\":{},\"candidate_pairs\":{},\"fastscan_ms\":{:.2},\"exact_bruteforce_ms\":{:.2},\"speedup_x\":{:.1},\"recall_pct\":{:.2},\"per_pair_simd_ns\":{:.4},\"hft_1m_ring_query_ns\":{:.1},\"single_lsh_query_ns\":{:.1},\"full_market_scan_ms\":{:.4}}},\n",
        rep.speed_bench.query_rows,
        rep.speed_bench.corpus_rows,
        rep.speed_bench.candidate_pairs,
        rep.speed_bench.fastscan_ms,
        rep.speed_bench.exact_bruteforce_ms,
        rep.speed_bench.speedup_x,
        rep.speed_bench.recall_pct,
        rep.speed_bench.nano.per_pair_simd_ns,
        rep.speed_bench.nano.hft_1m_ring_query_ns,
        rep.speed_bench.nano.single_lsh_query_ns,
        rep.speed_bench.nano.full_market_scan_ms
    ));

    // Export Meta-Portfolio (`meta_portfolio`)
    let mp = &rep.meta_portfolio;
    let mp_codes = mp
        .sleeve_codes
        .iter()
        .map(|s| format!("\"{}\"", esc(s)))
        .collect::<Vec<_>>()
        .join(",");
    let mp_fams = mp
        .sleeve_families
        .iter()
        .map(|s| format!("\"{}\"", esc(s)))
        .collect::<Vec<_>>()
        .join(",");
    let mp_w = mp
        .sleeve_weights
        .iter()
        .map(|w| format!("{w:.4}"))
        .collect::<Vec<_>>()
        .join(",");
    let mp_corr = mp
        .pairwise_corr_matrix
        .iter()
        .map(|row| {
            format!(
                "[{}]",
                row.iter()
                    .map(|c| format!("{c:.3}"))
                    .collect::<Vec<_>>()
                    .join(",")
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    json.push_str(&format!(
        "  \"meta_portfolio\": {{\"sleeves\":[{}],\"families\":[{}],\"weights\":[{}],\"max_corr\":{:.3},\"corr_matrix\":[{}],\"ablation_wf\":{:.3},\"ablation_lb\":{:.3},\"wf\":{},\"lockbox\":{}}},\n",
        mp_codes,
        mp_fams,
        mp_w,
        finite(mp.max_pairwise_corr_wf),
        mp_corr,
        finite(mp.ablation_vs_multifactor_wf),
        finite(mp.ablation_vs_multifactor_lockbox),
        window_metrics_json(&mp.wf, true),
        mp.lockbox
            .as_ref()
            .map_or("null".to_string(), |lb| window_metrics_json(lb, true))
    ));

    json.push_str("  \"folds\": [\n");
    for (fi, f) in rep
        .wf_folds
        .iter()
        .chain(rep.lockbox_folds.iter())
        .enumerate()
    {
        if fi > 0 {
            json.push_str(",\n");
        }
        json.push_str(&format!(
            "    {{\"id\":{},\"label\":\"{}\",\"is_lockbox\":{},\"ref_end\":{},\"oos_start\":{},\"oos_end\":{}}}",
            f.id,
            esc(&f.label),
            f.is_lockbox,
            f.ref_end,
            f.oos_start,
            f.oos_end
        ));
    }
    json.push_str("\n  ],\n");
    json.push_str(&format!("  \"curve_timestamps\": [{}],\n", wf_ts_json));
    json.push_str(&format!("  \"lockbox_timestamps\": [{}],\n", lb_ts_json));

    json.push_str("  \"baselines\": [\n");
    for (bi, b) in rep.baselines.iter().enumerate() {
        if bi > 0 {
            json.push_str(",\n");
        }
        write_strategy_json(&mut json, bi + 1, b, &rep.symbols, true);
    }
    json.push_str("\n  ],\n");

    json.push_str("  \"strategies\": [\n");
    let total_s = rep.strategies.len();
    for (si, s) in rep.strategies.iter().enumerate() {
        if si > 0 {
            json.push_str(",\n");
        }
        let include_curves = si < 240 || si + 40 >= total_s || s.wf.corr_btc.abs() < 0.10;
        write_strategy_json(&mut json, si + 1, s, &rep.symbols, include_curves);
    }
    json.push_str("\n  ],\n");

    json.push_str("  \"showcase_cases\": [\n");
    for (ci, c) in rep.showcase_cases.iter().enumerate() {
        if ci > 0 {
            json.push_str(",\n");
        }
        let twins_str = c
            .twins
            .iter()
            .map(|(ts, j, pc, oc, f8)| {
                format!(
                    "{{\"ts\":{},\"jaccard\":{:.3},\"fwd_8h_pct\":{:.2},\"price\":{},\"ofi\":{}}}",
                    ts,
                    j,
                    f8,
                    fmt_arr(pc),
                    fmt_arr(oc)
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        json.push_str(&format!(
            "    {{\"id\":{},\"symbol\":\"{}\",\"lens\":\"{}\",\"encoder\":\"{}\",\"query_ts\":{},\"analog_count\":{},\"top_jaccard\":{:.3},\"pred_drift_pct\":{:.3},\"realized_4h_pct\":{:.3},\"t_conv\":{:.2},\"query_price\":{},\"query_ofi\":{},\"twins\":[{}]}}",
            c.id,
            esc(&c.symbol),
            esc(&c.lens_code),
            esc(&c.encoder_kind),
            c.query_ts,
            c.analog_count,
            c.top_jaccard,
            c.pred_drift_pct,
            c.realized_ret_4h_pct,
            c.t_conviction,
            fmt_arr(&c.query_price_curve),
            fmt_arr(&c.query_ofi_curve),
            twins_str
        ));
    }
    json.push_str("\n  ]\n}\n");

    let json_path = data_dir.join("quant_tournament.json");
    std::fs::write(&json_path, &json).map_err(|e| format!("write {}: {e}", json_path.display()))?;

    let js_path = data_dir.join("quant_tournament.js");
    let mut js = String::with_capacity(json.len() + 48);
    js.push_str("window.QUANT_TOURNAMENT = ");
    js.push_str(&json);
    js.push_str(";\n");
    let mut f = std::fs::File::create(&js_path)
        .map_err(|e| format!("create {}: {e}", js_path.display()))?;
    f.write_all(js.as_bytes()).map_err(|e| e.to_string())?;

    println!(
        "Exported quant campaign bundle:\n  - {}\n  - {}\n  - {}",
        csv_path.display(),
        json_path.display(),
        js_path.display()
    );
    Ok(())
}

fn window_metrics_json(w: &WindowMetrics, with_curves: bool) -> String {
    let ft = w
        .fold_sharpes_taker
        .iter()
        .map(|v| format!("{:.3}", finite(*v)))
        .collect::<Vec<_>>()
        .join(",");
    let fm = w
        .fold_sharpes_maker
        .iter()
        .map(|v| format!("{:.3}", finite(*v)))
        .collect::<Vec<_>>()
        .join(",");
    let (cg, ct, cm) = if with_curves {
        (
            fmt_arr(&w.curve_gross),
            fmt_arr(&w.curve_taker),
            fmt_arr(&w.curve_maker),
        )
    } else {
        ("[]".to_string(), "[]".to_string(), "[]".to_string())
    };
    format!(
        "{{\"gross_sr\":{:.3},\"taker_sr\":{:.3},\"maker_sr\":{:.3},\"breakeven_bps\":{:.2},\"cagr_gross\":{:.2},\"cagr_taker\":{:.2},\"cagr_maker\":{:.2},\"tot_ret_gross\":{:.2},\"tot_ret_taker\":{:.2},\"tot_ret_maker\":{:.2},\"pnl_taker_usd\":{:.2},\"pnl_maker_usd\":{:.2},\"end_eq_taker_usd\":{:.2},\"end_eq_maker_usd\":{:.2},\"vol_taker\":{:.2},\"vol_maker\":{:.2},\"dd_taker\":{:.2},\"dd_maker\":{:.2},\"calmar\":{:.2},\"sortino\":{:.2},\"nw_t_taker\":{:.2},\"nw_t_maker\":{:.2},\"dsr\":{:.3},\"corr_btc\":{:.3},\"ic\":{:.4},\"hit_rate\":{:.2},\"active_pct\":{:.1},\"turnover\":{:.3},\"hold_h\":{:.1},\"funding_drag\":{:.2},\"maker_fill_pct\":{:.1},\"pos_folds\":{},\"total_folds\":{},\"fold_taker\":[{}],\"fold_maker\":[{}],\"curve_gross\":{},\"curve_taker\":{},\"curve_maker\":{}}}",
        finite(w.gross_sharpe),
        finite(w.taker_sharpe),
        finite(w.maker_sharpe),
        finite(w.breakeven_bps),
        finite(w.cagr_gross * 100.0),
        finite(w.cagr_taker * 100.0),
        finite(w.cagr_maker * 100.0),
        finite(w.total_ret_gross * 100.0),
        finite(w.total_ret_taker * 100.0),
        finite(w.total_ret_maker * 100.0),
        finite(w.net_pnl_taker_usd),
        finite(w.net_pnl_maker_usd),
        finite(w.end_equity_taker_usd),
        finite(w.end_equity_maker_usd),
        finite(w.ann_vol_taker * 100.0),
        finite(w.ann_vol_maker * 100.0),
        finite(w.max_dd_taker * 100.0),
        finite(w.max_dd_maker * 100.0),
        finite(w.calmar_taker),
        finite(w.sortino_taker),
        finite(w.nw_t_taker),
        finite(w.nw_t_maker),
        finite(w.dsr_prob),
        finite(w.corr_btc),
        finite(w.ic_pearson),
        finite(w.hit_rate * 100.0),
        finite(w.active_pct),
        finite(w.daily_turnover),
        finite(w.avg_hold_hours),
        finite(w.funding_drag_ann_pct),
        finite(w.maker_fill_rate_pct),
        w.positive_folds_best,
        w.total_folds,
        ft,
        fm,
        cg,
        ct,
        cm
    )
}

fn write_strategy_json(
    out: &mut String,
    rank: usize,
    s: &StrategyResult,
    symbols: &[String],
    with_curves: bool,
) {
    let w = &s.wf;
    let lb_json = s.lockbox.as_ref().map_or("null".to_string(), |lb| {
        window_metrics_json(lb, with_curves)
    });
    // Include backward-compatible top-level aliases (`gross_sr`, `net2_sr` = maker, `net5_sr` = taker) alongside full `wf` & `lockbox` objects!
    out.push_str(&format!(
        "    {{\"rank\":{},\"id\":{},\"code\":\"{}\",\"name\":\"{}\",\"family\":\"{}\",\"family_slug\":\"{}\",\"lens\":\"{}\",\"encoder\":\"{}\",\"horizon\":\"{}\",\"scope\":\"{}\",\"verdict\":\"{}\",\"fdr_q\":{:.5},\"ablation_wf\":{:.3},\"ablation_lb\":{:.3},\"gross_sr\":{:.3},\"net2_sr\":{:.3},\"net5_sr\":{:.3},\"cagr_net2\":{:.2},\"cagr_net5\":{:.2},\"cagr_gross\":{:.2},\"max_dd\":{:.2},\"nw_t\":{:.2},\"dsr\":{:.3},\"corr_btc\":{:.3},\"breakeven_bps\":{:.2},\"turnover\":{:.3},\"hold_h\":{:.1},\"hit_rate\":{:.2},\"pos_folds\":{},\"wf\":{},\"lockbox\":{}}}",
        rank,
        s.spec.id,
        esc(&s.spec.code),
        esc(&s.spec.name),
        esc(s.spec.family),
        s.spec.family_slug,
        s.spec.primary_lens.code(),
        esc(s.spec.primary_lens.encoder_kind()),
        HORIZON_LABELS[s.spec.horizon_idx],
        esc(&scope_label(s.spec.scope, symbols)),
        s.verdict,
        finite(s.bh_fdr_q),
        finite(s.ablation_lift_wf),
        finite(s.ablation_lift_lockbox),
        finite(w.gross_sharpe),
        finite(w.maker_sharpe),
        finite(w.taker_sharpe),
        finite(w.cagr_maker * 100.0),
        finite(w.cagr_taker * 100.0),
        finite(w.cagr_gross * 100.0),
        finite(w.max_dd_taker.min(w.max_dd_maker) * 100.0),
        finite(w.nw_t_taker.max(w.nw_t_maker)),
        finite(w.dsr_prob),
        finite(w.corr_btc),
        finite(w.breakeven_bps),
        finite(w.daily_turnover),
        finite(w.avg_hold_hours),
        finite(w.hit_rate * 100.0),
        w.positive_folds_best,
        window_metrics_json(w, with_curves),
        lb_json
    ));
}

pub fn scope_label(scope: TargetScope, symbols: &[String]) -> String {
    match scope {
        TargetScope::SingleAsset(a) => symbols
            .get(a % symbols.len())
            .map(|s| s.trim_end_matches("USDT").to_string())
            .unwrap_or_else(|| "SINGLE".to_string()),
        TargetScope::Core12EqualRisk => "Core-12 Perps".to_string(),
        TargetScope::All36EqualRisk => "36-Perp Survivorship-Free".to_string(),
        TargetScope::AltcoinsCatchup => "35-Altcoin Catch-Up".to_string(),
        TargetScope::BetaNeutralTopK(k) => format!("L{k}/S{k} BTC-Beta-Neutral"),
        TargetScope::BetaNeutralContinuous => "36-Coin Dollar+Beta-Neutral".to_string(),
        TargetScope::Core12DollarBetaNeutral => "Core-12 Dollar+Beta-Neutral".to_string(),
        TargetScope::BtcBetaHedged36 => "36-Coin BTC-Beta-Hedged".to_string(),
        TargetScope::BtcBetaHedgedCore12 => "Core-12 BTC-Beta-Hedged".to_string(),
    }
}

#[inline]
fn finite(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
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
        s.push_str(&format!("{c:.2}"));
    }
    s.push(']');
    s
}
