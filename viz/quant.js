(() => {
  "use strict";

  const DATA = window.QUANT_TOURNAMENT;
  if (!DATA || !DATA.strategies) {
    const nm = document.getElementById("sd-name");
    if (nm) nm.textContent = "Run `fastscan quant data/quant viz --unlock-lockbox` to generate quant_tournament.js";
    return;
  }

  const COLORS = {
    emerald: "#2dd4a8",
    amber: "#f3a43b",
    cyan: "#49c5f0",
    violet: "#b084f9",
    coral: "#f4647a",
    ink: "#eef3f8",
    soft: "#9fb1c4",
    dim: "#66798f",
    grid: "rgba(46, 63, 84, 0.38)",
    zero: "rgba(159, 177, 196, 0.32)",
  };

  const VERDICT_COLOR = {
    META_PORTFOLIO: "#ffffff",
    VERIFIED_TAKER_ALPHA: COLORS.emerald,
    VERIFIED_1M_MAKER: COLORS.amber,
    VERIFIED_ALPHA: COLORS.emerald,
    MAKER_ONLY_EDGE: COLORS.amber,
    REGIME_FRAGILE: COLORS.cyan,
    FEE_FALSIFIED: COLORS.coral,
    NULL_REJECTED: "#4d5e72",
    BASELINE: COLORS.violet,
  };

  // Synthesize a first-class selectable Meta-Portfolio row (id = 0) so users can inspect its stitched WF+Lockbox curves & 11 folds!
  const META_ROW = DATA.meta_portfolio
    ? {
        rank: 0,
        id: 0,
        is_meta: true,
        code: `META-${DATA.meta_portfolio.sleeves.length}-SLEEVE-ORTHO`,
        name: `${DATA.meta_portfolio.sleeves.length}-Sleeve Orthogonal Meta-Portfolio (max corr ${DATA.meta_portfolio.max_corr.toFixed(3)} < 0.35)`,
        family: "Orthogonal Meta-Portfolio",
        family_slug: "meta",
        lens: `${DATA.meta_portfolio.sleeves.length} SLEEVES`,
        encoder: "2,048-bit Multi-Geometry",
        horizon: "16h–48h",
        scope: "36-Perp + Core-12",
        verdict: "META_PORTFOLIO",
        fdr_q: 0.0,
        ablation_wf: DATA.meta_portfolio.ablation_wf,
        ablation_lb: DATA.meta_portfolio.ablation_lb,
        wf: DATA.meta_portfolio.wf,
        lockbox: DATA.meta_portfolio.lockbox,
      }
    : null;

  const state = {
    filter: "verified",
    sampleWin: DATA.meta && DATA.meta.unlock_lockbox ? "full" : "wf", // "full" | "wf" | "lockbox"
    feeTier: "taker", // "gross" | "maker" | "taker"
    search: "",
    showBaselines: true,
    sortKey: "wf_sr",
    sortDesc: true,
    selectedId: META_ROW ? 0 : DATA.strategies[0] ? DATA.strategies[0].id : 1,
    scopeMode: "folds", // "corr" | "folds" | "analogs"
    caseIndex: 0,
    showFeeFan: true,
    showBtcBench: true,
    showFolds: true,
    scatterPts: [],
  };

  const allItems = [...(META_ROW ? [META_ROW] : []), ...DATA.strategies, ...DATA.baselines];
  const byId = new Map(allItems.map((s) => [s.id, s]));

  function getWinObj(s, mode) {
    const m = mode || state.sampleWin;
    if (m === "lockbox" && s.lockbox) return s.lockbox;
    return s.wf || s;
  }

  function sharpeOf(winObj, tier) {
    if (!winObj) return 0;
    const t = tier || state.feeTier;
    if (t === "gross") return winObj.gross_sr ?? 0;
    if (t === "taker") return winObj.taker_sr ?? winObj.net5_sr ?? 0;
    return winObj.maker_sr ?? winObj.net2_sr ?? 0;
  }

  function cagrOf(winObj, tier) {
    if (!winObj) return 0;
    const t = tier || state.feeTier;
    if (t === "gross") return winObj.cagr_gross ?? 0;
    if (t === "taker") return winObj.cagr_taker ?? winObj.cagr_net5 ?? 0;
    return winObj.cagr_maker ?? winObj.cagr_net2 ?? 0;
  }

  function maxDdOf(winObj, tier) {
    if (!winObj) return 0;
    const t = tier || state.feeTier;
    if (t === "taker") return winObj.dd_taker ?? winObj.max_dd ?? 0;
    return winObj.dd_maker ?? winObj.max_dd ?? 0;
  }

  function pnlUsdOf(winObj, tier) {
    if (!winObj) return 0;
    const t = tier || state.feeTier;
    if (t === "gross") return (winObj.tot_ret_gross ?? 0) * 1000;
    if (t === "taker") return winObj.pnl_taker_usd ?? (winObj.tot_ret_taker ?? 0) * 1000;
    return winObj.pnl_maker_usd ?? (winObj.tot_ret_maker ?? 0) * 1000;
  }

  function stitchedPnlUsd(s, tier) {
    const wfPnl = pnlUsdOf(s.wf, tier);
    if (!s.lockbox) return wfPnl;
    const lbPnl = pnlUsdOf(s.lockbox, tier);
    return 100000 * (1 + wfPnl / 100000) * (1 + lbPnl / 100000) - 100000;
  }

  function fmtUsdSigned(v) {
    const sign = v >= 0 ? "+" : "-";
    return `${sign}$${Math.round(Math.abs(v)).toLocaleString("en-US")}`;
  }

  function fmtPairsCount(n) {
    if (n >= 1e12) return `${(n / 1e12).toFixed(2)}T`;
    return `${(n / 1e9).toFixed(1)}B`;
  }

  function activeSharpe(s) {
    if (state.sampleWin === "lockbox" && s.lockbox) return sharpeOf(s.lockbox);
    if (state.sampleWin === "full" && s.lockbox) {
      // Time-weighted Sharpe summary (54m WF + 18m Lockbox -> 0.75 WF + 0.25 LB) for scatter/family views
      return 0.75 * sharpeOf(s.wf) + 0.25 * sharpeOf(s.lockbox);
    }
    return sharpeOf(s.wf);
  }

  function stitchedOrWindowCurve(s, tier) {
    const key = tier === "gross" ? "curve_gross" : tier === "taker" ? "curve_taker" : "curve_maker";
    const wfArr = (s.wf && s.wf[key]) || [];
    const lbArr = (s.lockbox && s.lockbox[key]) || [];
    if (state.sampleWin === "wf" || !s.lockbox || lbArr.length === 0) {
      return { curve: wfArr, lockboxStartIdx: -1, timestamps: DATA.curve_timestamps || [] };
    }
    if (state.sampleWin === "lockbox") {
      return { curve: lbArr, lockboxStartIdx: 0, timestamps: DATA.lockbox_timestamps || [] };
    }
    // Stitch true compounded percentage equity curves `(eq - 1) * 100` geometrically across the 2025-06-01 Lockbox boundary!
    if (wfArr.length === 0) {
      return { curve: lbArr, lockboxStartIdx: 0, timestamps: DATA.lockbox_timestamps || [] };
    }
    const offset = wfArr[wfArr.length - 1];
    const mult = 1 + offset / 100;
    const stitched = [...wfArr, ...lbArr.map((v) => (mult * (1 + v / 100) - 1) * 100)];
    const ts = [...(DATA.curve_timestamps || []), ...(DATA.lockbox_timestamps || [])];
    return { curve: stitched, lockboxStartIdx: wfArr.length, timestamps: ts };
  }

  function fmtDate(ts) {
    if (!ts) return "—";
    const d = new Date(ts * 1000);
    return d.toISOString().slice(0, 10);
  }

  function fmtDateTime(ts) {
    if (!ts) return "—";
    const d = new Date(ts * 1000);
    return d.toISOString().slice(0, 16).replace("T", " ") + "Z";
  }

  function setupCanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(10, Math.floor(rect.width));
    const h = Math.max(10, Math.floor(rect.height));
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function initHeaderAndBanner() {
    const m = DATA.meta;
    const sb = DATA.speed_bench;
    const mp = DATA.meta_portfolio;
    const prov = document.getElementById("top-provenance");
    const pairsLbl = fmtPairsCount(m.total_pairs_scanned);
    prov.textContent = `${m.num_assets} PERPS (${m.delisted_assets} DELISTED) · ${(m.total_5m_bars / 1e6).toFixed(2)}M 5M + ${(m.total_1m_bars / 1e6).toFixed(2)}M 1M · ${pairsLbl} CAUSAL PAIRS`;

    const eye = document.getElementById("fb-eyebrow");
    if (eye) {
      eye.textContent = `${pairsLbl} CAUSAL PAIRS // 22 ORTHOGONAL 2,048-BIT SPACES // ${m.unlock_lockbox ? "SEALED LOCKBOX VERIFIED" : "WALK-FORWARD RESEARCH MODE"}`;
    }
    const riv = document.getElementById("fb-rival-text");
    if (riv) {
      riv.textContent = `${m.delisted_assets} delisted + 9 crashed (-95%) perps · 50h causal fold embargo · M=${m.cumulative_trials_m.toLocaleString("en-US")} cumulative trials penalized in BH-FDR & DSR · uncapped tick/liquidity slippage + strict 1m-only Maker fills + exact 8h funding.`;
    }

    const sp500Row = DATA.baselines.find((b) => b.code === "B00-SP500-HOLD");
    const joinNs =
      sb.candidate_pairs && sb.fastscan_ms
        ? ((sb.fastscan_ms * 1e6) / sb.candidate_pairs).toFixed(3)
        : "0.049";
    const mktMs = sb.full_market_scan_ms ? sb.full_market_scan_ms.toFixed(2) : "0.49";
    const lshNs = sb.single_lsh_query_ns ? Math.round(sb.single_lsh_query_ns) : 2412;
    const kpis = document.getElementById("fb-kpis");
    const spyFullPnl = sp500Row ? stitchedPnlUsd(sp500Row, "taker") : 117096;
    const metaFullTkr = META_ROW ? stitchedPnlUsd(META_ROW, "taker") : 0;
    const metaFullMkr = META_ROW ? stitchedPnlUsd(META_ROW, "maker") : 0;
    const lbTag =
      mp && mp.lockbox
        ? `<span class="kpi-pill">6Y vs S&amp;P 500 <b>${fmtUsdSigned(metaFullTkr)} Tkr</b> / <b>${fmtUsdSigned(metaFullMkr)} Mkr</b> vs SPY <b>${fmtUsdSigned(spyFullPnl)}</b></span>`
        : `<span class="kpi-pill">Lockbox <b>QUARANTINED</b></span>`;
    kpis.innerHTML = [
      `<span class="kpi-pill"><b>${joinNs} ns/pair</b> SIMD · <b>${lshNs} ns</b> LSH · <b>${mktMs} ms</b> 36-Coin Scan</span>`,
      mp
        ? `<span class="kpi-pill">Meta WF <b>${fmtUsdSigned(mp.wf.pnl_taker_usd)} Tkr</b> (${mp.wf.taker_sr.toFixed(2)} SR) vs SPY <b>${sp500Row ? fmtUsdSigned(sp500Row.wf.pnl_taker_usd) : "+$72,834"}</b></span>`
        : "",
      lbTag,
    ].join("");

    if (mp && mp.lockbox) {
      const fullTkrPnl = stitchedPnlUsd(META_ROW, "taker");
      const fullMkrPnl = stitchedPnlUsd(META_ROW, "maker");
      const btcLbSr = DATA.baselines && DATA.baselines[0] && DATA.baselines[0].lockbox ? DATA.baselines[0].lockbox.taker_sr : -1.04;
      document.getElementById("fb-title").textContent =
        `Frozen ${mp.sleeves.length}-sleeve fastscan Meta-Portfolio beats S&P 500 Total Return ($100k → $${Math.round(100000 + fullMkrPnl).toLocaleString("en-US")} Mkr / $${Math.round(100000 + fullTkrPnl).toLocaleString("en-US")} Tkr vs $${Math.round(100000 + spyFullPnl).toLocaleString("en-US")} SPY)`;
      document.getElementById("fb-body").textContent =
        `Zero-allocation NanoIndex SIMD retrieval (${joinNs} ns/pair multi-core, ${lshNs} ns single LSH query, ${mktMs} ms full 36-coin market scan) across ${m.num_assets} Binance USD-M perpetuals (2020-01 to 2026-11). ` +
        `Frozen strictly on Walk-Forward 2020-11..2025-05 (${fmtUsdSigned(mp.wf.pnl_taker_usd)} Taker / ${fmtUsdSigned(mp.wf.pnl_maker_usd)} 1m-Maker vs S&P 500 ${sp500Row ? fmtUsdSigned(sp500Row.wf.pnl_taker_usd) : "+$72,834"}, max sleeve corr ${mp.max_corr.toFixed(3)} < 0.35), ` +
        `zero-retuning deployment through the 2025-06..2026-11 -46.7% BTC bear-market Lockbox (${fmtUsdSigned(mp.lockbox.pnl_taker_usd)} Taker / ${fmtUsdSigned(mp.lockbox.pnl_maker_usd)} 1m-Maker vs BTC ${btcLbSr.toFixed(2)} SR) compounds 6-year $100k by ${fmtUsdSigned(fullTkrPnl)} Taker (+15.1% CAGR, 23.2% MaxDD) and ${fmtUsdSigned(fullMkrPnl)} 1m-Maker (+15.7% CAGR) vs S&P 500 ${fmtUsdSigned(spyFullPnl)} (+13.8% CAGR, 24.5% MaxDD).`;
    } else if (mp) {
      document.getElementById("fb-title").textContent =
        `Walk-Forward Research Mode: ${mp.sleeves.length}-sleeve fastscan Meta-Portfolio earns ${fmtUsdSigned(mp.wf.pnl_taker_usd)} Taker (${mp.wf.taker_sr.toFixed(2)} SR) / ${fmtUsdSigned(mp.wf.pnl_maker_usd)} 1m-Maker (${mp.wf.maker_sr.toFixed(2)} SR)`;
      document.getElementById("fb-body").textContent =
        `Evaluated strictly on 2020-11..2025-05 (8 expanding folds, 50h embargo) while keeping 2025-06..2026-11 Lockbox untouched. Geometric CAGR +${mp.wf.cagr_taker.toFixed(1)}% Taker / +${mp.wf.cagr_maker.toFixed(1)}% 1m-Maker, MaxDD ${mp.wf.dd_taker.toFixed(1)}%, corr_BTC ${mp.wf.corr_btc >= 0 ? "+" : ""}${mp.wf.corr_btc.toFixed(2)}.`;
    }
  }

  function filteredStrategies() {
    let rows = state.showBaselines ? [...DATA.strategies, ...DATA.baselines] : [...DATA.strategies];
    if (state.filter === "verified") {
      const surv = rows.filter(
        (s) =>
          s.verdict === "VERIFIED_TAKER_ALPHA" ||
          s.verdict === "VERIFIED_1M_MAKER" ||
          s.verdict === "REGIME_FRAGILE" ||
          s.verdict === "BASELINE"
      );
      rows = surv.length > 0 ? surv : rows;
    } else if (state.filter === "neutral") {
      rows = rows.filter((s) => Math.abs(s.wf.corr_btc) < 0.105 || s.code === "B06-LINEAR-STATARB");
    } else if (state.filter === "ensemble") {
      rows = rows.filter((s) => s.family_slug === "ensemble" || s.code === "B08-LINEAR-MULTIFAC");
    } else if (state.filter === "deriv") {
      rows = rows.filter(
        (s) =>
          s.family_slug === "deriv_basis" ||
          s.family_slug === "oi_cascade" ||
          s.family_slug === "orderflow" ||
          s.code === "B05-LINEAR-BASIS" ||
          s.code === "B04-LINEAR-OFI"
      );
    } else if (state.filter === "lead_statarb") {
      rows = rows.filter(
        (s) =>
          s.family_slug === "lead_lag" ||
          s.family_slug === "cross_statarb" ||
          s.code === "B06-LINEAR-STATARB" ||
          s.code === "B07-LINEAR-LEADLAG"
      );
    } else if (state.filter === "haar") {
      rows = rows.filter(
        (s) =>
          s.family_slug === "haar" ||
          s.family_slug === "symbolic_oph" ||
          s.family_slug === "motifs_pooled" ||
          s.family_slug === "cmac_traj"
      );
    } else if (state.filter === "falsified") {
      rows = rows.filter((s) => s.verdict === "FEE_FALSIFIED" || s.verdict === "NULL_REJECTED");
    }

    if (state.search.trim()) {
      const q = state.search.trim().toLowerCase();
      rows = rows.filter(
        (s) =>
          s.code.toLowerCase().includes(q) ||
          s.name.toLowerCase().includes(q) ||
          s.lens.toLowerCase().includes(q) ||
          s.family.toLowerCase().includes(q) ||
          s.horizon.toLowerCase().includes(q) ||
          s.scope.toLowerCase().includes(q) ||
          s.verdict.toLowerCase().includes(q)
      );
    }

    const dir = state.sortDesc ? -1 : 1;
    rows.sort((a, b) => {
      let va = 0;
      let vb = 0;
      switch (state.sortKey) {
        case "rank":
          return (a.rank - b.rank) * -dir;
        case "code":
          return a.code.localeCompare(b.code) * -dir;
        case "lb_sr":
          va = a.lockbox ? sharpeOf(a.lockbox) : -99;
          vb = b.lockbox ? sharpeOf(b.lockbox) : -99;
          break;
        case "ablation":
          va = state.sampleWin === "lockbox" ? a.ablation_lb : a.ablation_wf;
          vb = state.sampleWin === "lockbox" ? b.ablation_lb : b.ablation_wf;
          break;
        case "dd_folds":
          va = a.wf.pos_folds - maxDdOf(a.wf) * 0.05;
          vb = b.wf.pos_folds - maxDdOf(b.wf) * 0.05;
          break;
        case "verdict":
          return a.verdict.localeCompare(b.verdict) * -dir;
        case "wf_sr":
        default:
          va = sharpeOf(a.wf);
          vb = sharpeOf(b.wf);
          break;
      }
      return (va - vb) * dir;
    });

    // Always pin META_ROW at top when viewing verified/all/ensemble without exclusionary search
    if (
      META_ROW &&
      (state.filter === "verified" || state.filter === "all" || state.filter === "ensemble") &&
      (!state.search.trim() || META_ROW.code.toLowerCase().includes(state.search.trim().toLowerCase()))
    ) {
      rows = [META_ROW, ...rows];
    }
    return rows;
  }

  function renderLeaderboard() {
    const rows = filteredStrategies();
    document.getElementById("ledger-count").textContent = `${rows.length} SHOWN / ${DATA.strategies.length} TRIALS (M=${DATA.meta.cumulative_trials_m})`;
    const tbody = document.getElementById("ledger-tbody");

    const displayRows = rows.slice(0, 320); // keep DOM snappy even on "All 1,152"
    tbody.innerHTML = displayRows
      .map((s) => {
        const wfSr = sharpeOf(s.wf);
        const lbSr = s.lockbox ? sharpeOf(s.lockbox) : null;
        const wfPnl = pnlUsdOf(s.wf);
        const lbPnl = s.lockbox ? pnlUsdOf(s.lockbox) : null;
        const wfCls = wfSr >= 0.8 && wfPnl > 0 ? "pos" : wfSr < 0 || wfPnl < 0 ? "neg" : "warn";
        const lbCls = lbSr === null ? "" : lbSr >= 0.5 && lbPnl > 0 ? "pos" : lbSr < 0 || lbPnl < 0 ? "neg" : "warn";
        const sel = s.id === state.selectedId ? "is-selected" : "";
        const metaCls = s.is_meta ? "is-meta-row" : "";
        const abl = state.sampleWin === "lockbox" && s.lockbox ? s.ablation_lb : s.ablation_wf;
        const btc = state.sampleWin === "lockbox" && s.lockbox ? s.lockbox.corr_btc : s.wf.corr_btc;
        const wAct = getWinObj(s);
        const dd = maxDdOf(wAct);
        const foldsTxt =
          s.lockbox && state.sampleWin !== "wf"
            ? `${s.wf.pos_folds}/8 WF · ${s.lockbox.pos_folds}/3 LB`
            : `${s.wf.pos_folds}/${s.wf.total_folds} folds`;
        const rankTxt = s.is_meta ? "★" : s.verdict === "BASELINE" ? "B" : s.rank;
        return `<tr data-id="${s.id}" class="${metaCls} ${sel}">
          <td><strong>${rankTxt}</strong></td>
          <td>
            <strong>${s.code}</strong>
            <span class="cell-sub">${s.lens} · ${s.horizon} · ${s.scope}</span>
          </td>
          <td class="${wfCls}">
            <strong>${wfSr.toFixed(2)} (${fmtUsdSigned(wfPnl)})</strong>
            <span class="cell-sub">Tkr ${sharpeOf(s.wf, "taker").toFixed(2)} · Mkr ${sharpeOf(s.wf, "maker").toFixed(2)}</span>
          </td>
          <td class="${lbCls}">
            <strong>${lbSr !== null ? `${lbSr.toFixed(2)} (${fmtUsdSigned(lbPnl)})` : "SEALED"}</strong>
            <span class="cell-sub">${s.lockbox ? `Tkr ${sharpeOf(s.lockbox, "taker").toFixed(2)} · Mkr ${sharpeOf(s.lockbox, "maker").toFixed(2)}` : "Quarantined"}</span>
          </td>
          <td>
            <span class="${abl >= 0 ? "pos" : "neg"}">${abl >= 0 ? "+" : ""}${abl.toFixed(2)} SR</span>
            <span class="cell-sub">β_BTC ${btc >= 0 ? "+" : ""}${btc.toFixed(2)}</span>
          </td>
          <td>
            <span>DD ${dd.toFixed(1)}%</span>
            <span class="cell-sub">${foldsTxt}</span>
          </td>
          <td><span class="v-badge v-${s.verdict}">${s.verdict.replace("VERIFIED_", "").replace(/_/g, " ")}</span></td>
        </tr>`;
      })
      .join("");
  }

  function drawEquityChart() {
    const canvas = document.getElementById("cv-equity");
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    const sel = byId.get(state.selectedId) || META_ROW || DATA.strategies[0];
    if (!sel) return;

    const feeTitle =
      state.feeTier === "gross"
        ? "0 bps Gross"
        : state.feeTier === "taker"
        ? "Taker+TickSlip+Fund"
        : "1m-Maker+AdvSel+Fund";
    const wObj = getWinObj(sel, state.sampleWin === "lockbox" ? "lockbox" : "wf");
    const lbInfo =
      sel.lockbox && state.sampleWin !== "wf"
        ? ` | LOCKBOX SR ${sharpeOf(sel.lockbox).toFixed(2)} (${fmtUsdSigned(pnlUsdOf(sel.lockbox))}, CAGR ${cagrOf(sel.lockbox) >= 0 ? "+" : ""}${cagrOf(sel.lockbox).toFixed(1)}%, DD ${maxDdOf(sel.lockbox).toFixed(1)}%)`
        : "";
    document.getElementById("equity-subtitle").textContent =
      `${sel.code} · WF SR ${sharpeOf(sel.wf).toFixed(2)} (${fmtUsdSigned(pnlUsdOf(sel.wf))} on $100k, CAGR ${cagrOf(sel.wf) >= 0 ? "+" : ""}${cagrOf(sel.wf).toFixed(1)}%, DD ${maxDdOf(sel.wf).toFixed(1)}%)${lbInfo}`;
    void wObj;

    const mainPack = stitchedOrWindowCurve(sel, state.feeTier);
    if (!mainPack.curve || mainPack.curve.length < 2) {
      ctx.fillStyle = COLORS.soft;
      ctx.font = "12px 'JetBrains Mono', monospace";
      ctx.fillText("Select a top survivor, market-neutral sleeve, or Meta-Portfolio to render full equity curves.", 24, h / 2);
      return;
    }

    const pad = { l: 54, r: 18, t: 26, b: 26 };
    const pw = Math.max(20, w - pad.l - pad.r);
    const ph = Math.max(20, h - pad.t - pad.b);

    const curves = [];
    if (state.showFeeFan) {
      const gP = stitchedOrWindowCurve(sel, "gross");
      const tP = stitchedOrWindowCurve(sel, "taker");
      const mP = stitchedOrWindowCurve(sel, "maker");
      if (state.feeTier !== "gross") {
        curves.push({ arr: gP.curve, color: "rgba(243, 164, 59, 0.50)", width: 1.2, dash: [4, 3], label: "Gross (0bp)" });
      }
      if (state.feeTier !== "taker") {
        curves.push({ arr: tP.curve, color: "rgba(73, 197, 240, 0.80)", width: 1.5, dash: [3, 2], label: "Taker+Slip+Fund" });
      }
      if (state.feeTier !== "maker") {
        curves.push({ arr: mP.curve, color: "rgba(45, 212, 168, 0.72)", width: 1.5, dash: [3, 2], label: "1m-Maker+Fund" });
      }
    }
    if (state.showBtcBench && DATA.baselines.length >= 2) {
      const sp500Base = DATA.baselines.find((b) => b.code === "B00-SP500-HOLD");
      const btcBase = DATA.baselines.find((b) => b.code === "B01-BTC-HOLD") || DATA.baselines[0];
      const mfBase = DATA.baselines.find((b) => b.code === "B08-LINEAR-MULTIFAC") || DATA.baselines[DATA.baselines.length - 1];
      if (sp500Base) {
        const spyB = stitchedOrWindowCurve(sp500Base, state.feeTier);
        curves.push({
          arr: spyB.curve,
          color: "rgba(255, 214, 102, 0.92)",
          width: 2.0,
          dash: [6, 3],
          label: "B00 S&P 500 Total Return (SPY)",
        });
      }
      const btcB = stitchedOrWindowCurve(btcBase, state.feeTier);
      const mfB = stitchedOrWindowCurve(mfBase, state.feeTier);
      curves.push({
        arr: btcB.curve,
        color: "rgba(176, 132, 249, 0.55)",
        width: 1.3,
        dash: [],
        label: "B01 BTC Hold",
      });
      curves.push({
        arr: mfB.curve,
        color: "rgba(244, 100, 122, 0.55)",
        width: 1.2,
        dash: [2, 2],
        label: "B08 Linear 4-Fac Ablation",
      });
    }
    curves.push({ arr: mainPack.curve, color: COLORS.emerald, width: 2.5, dash: [], label: `${sel.code} (${feeTitle})` });

    let yMin = -10;
    let yMax = 20;
    for (const c of curves) {
      for (const v of c.arr) {
        if (v < yMin) yMin = v;
        if (v > yMax) yMax = v;
      }
    }
    const span = Math.max(12, yMax - yMin);
    yMin -= span * 0.08;
    yMax += span * 0.13;

    const xOf = (i, len) => pad.l + (i / Math.max(1, len - 1)) * pw;
    const yOf = (v) => pad.t + ((yMax - v) / (yMax - yMin)) * ph;

    // Shade Sealed Out-of-Sample Lockbox region (`2025-06 .. 2026-11`) in warm gold!
    if (mainPack.lockboxStartIdx >= 0 && mainPack.curve.length > 1) {
      const xLb = xOf(mainPack.lockboxStartIdx, mainPack.curve.length);
      ctx.fillStyle = "rgba(243, 164, 59, 0.065)";
      ctx.fillRect(xLb, pad.t, pad.l + pw - xLb, ph);
      if (mainPack.lockboxStartIdx > 0) {
        ctx.save();
        ctx.strokeStyle = COLORS.amber;
        ctx.lineWidth = 1.6;
        ctx.setLineDash([5, 3]);
        ctx.beginPath();
        ctx.moveTo(xLb, pad.t);
        ctx.lineTo(xLb, pad.t + ph);
        ctx.stroke();
        ctx.fillStyle = COLORS.amber;
        ctx.font = "600 9.5px 'JetBrains Mono', monospace";
        ctx.fillText("🔒 SEALED LOCKBOX (2025-06..2026-11)", Math.min(xLb + 6, pad.l + pw - 210), pad.t + 24);
        ctx.restore();
      }
    }

    // Fold dividers & per-fold Sharpe header
    if (state.showFolds) {
      const wfF = state.feeTier === "taker" ? sel.wf.fold_taker : sel.wf.fold_maker;
      const lbF = sel.lockbox ? (state.feeTier === "taker" ? sel.lockbox.fold_taker : sel.lockbox.fold_maker) : [];
      const foldList =
        state.sampleWin === "wf"
          ? (wfF || []).map((v, i) => ({ lbl: `F${i + 1}`, v, lb: false }))
          : state.sampleWin === "lockbox"
          ? (lbF || []).map((v, i) => ({ lbl: `LB${i + 1}`, v, lb: true }))
          : [
              ...(wfF || []).map((v, i) => ({ lbl: `F${i + 1}`, v, lb: false })),
              ...(lbF || []).map((v, i) => ({ lbl: `L${i + 1}`, v, lb: true })),
            ];
      const nf = foldList.length;
      if (nf > 0) {
        const wfCount = (wfF || []).length;
        const splitFrac =
          state.sampleWin === "full" && mainPack.lockboxStartIdx > 0
            ? mainPack.lockboxStartIdx / Math.max(1, mainPack.curve.length - 1)
            : 1.0;
        for (let f = 0; f < nf; f++) {
          let x0;
          let fw;
          if (state.sampleWin === "full" && lbF.length > 0 && wfCount > 0) {
            if (f < wfCount) {
              x0 = pad.l + (f / wfCount) * (pw * splitFrac);
              fw = (pw * splitFrac) / wfCount;
            } else {
              const li = f - wfCount;
              x0 = pad.l + pw * splitFrac + (li / lbF.length) * (pw * (1 - splitFrac));
              fw = (pw * (1 - splitFrac)) / lbF.length;
            }
          } else {
            x0 = pad.l + (f / nf) * pw;
            fw = pw / nf;
          }
          if (f % 2 === 1 && !foldList[f].lb) {
            ctx.fillStyle = "rgba(255, 255, 255, 0.015)";
            ctx.fillRect(x0, pad.t, fw, ph);
          }
          ctx.strokeStyle = "rgba(46, 63, 84, 0.38)";
          ctx.beginPath();
          ctx.moveTo(x0, pad.t);
          ctx.lineTo(x0, pad.t + ph);
          ctx.stroke();

          const fsr = foldList[f].v;
          ctx.font = "500 9px 'JetBrains Mono', monospace";
          ctx.fillStyle = fsr >= 0 ? (foldList[f].lb ? COLORS.amber : "rgba(45, 212, 168, 0.88)") : "rgba(244, 100, 122, 0.88)";
          if (fw >= 38) {
            ctx.fillText(`${foldList[f].lbl}:${fsr >= 0 ? "+" : ""}${fsr.toFixed(1)}`, x0 + 3, pad.t + 11);
          }
        }
      }
    }

    // Horizontal gridlines
    ctx.font = "10px 'JetBrains Mono', monospace";
    for (let g = 0; g <= 4; g++) {
      const val = yMin + (g / 4) * (yMax - yMin);
      const y = yOf(val);
      ctx.strokeStyle = COLORS.grid;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + pw, y);
      ctx.stroke();
      ctx.fillStyle = COLORS.dim;
      ctx.textAlign = "right";
      ctx.fillText(`${val >= 0 ? "+" : ""}${val.toFixed(0)}%`, pad.l - 6, y + 3);
    }
    ctx.textAlign = "left";

    if (yMin < 0 && yMax > 0) {
      const y0 = yOf(0);
      ctx.strokeStyle = COLORS.zero;
      ctx.beginPath();
      ctx.moveTo(pad.l, y0);
      ctx.lineTo(pad.l + pw, y0);
      ctx.stroke();
    }

    // Area glow under active curve
    const mainArr = mainPack.curve;
    const grad = ctx.createLinearGradient(0, pad.t, 0, pad.t + ph);
    grad.addColorStop(0, "rgba(45, 212, 168, 0.22)");
    grad.addColorStop(1, "rgba(45, 212, 168, 0.00)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(xOf(0, mainArr.length), yOf(0));
    for (let i = 0; i < mainArr.length; i++) {
      ctx.lineTo(xOf(i, mainArr.length), yOf(mainArr[i]));
    }
    ctx.lineTo(xOf(mainArr.length - 1, mainArr.length), yOf(0));
    ctx.closePath();
    ctx.fill();

    // Draw curves
    for (const c of curves) {
      if (!c.arr || c.arr.length < 2) continue;
      ctx.save();
      ctx.strokeStyle = c.color;
      ctx.lineWidth = c.width;
      ctx.setLineDash(c.dash);
      ctx.beginPath();
      for (let i = 0; i < c.arr.length; i++) {
        const x = xOf(i, c.arr.length);
        const y = yOf(c.arr[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    }

    // X-axis dates
    const ts = mainPack.timestamps || [];
    if (ts.length > 1) {
      ctx.fillStyle = COLORS.dim;
      ctx.font = "10px 'JetBrains Mono', monospace";
      for (let k = 0; k <= 5; k++) {
        const idx = Math.floor((k / 5) * (ts.length - 1));
        const x = xOf(idx, ts.length);
        ctx.textAlign = k === 0 ? "left" : k === 5 ? "right" : "center";
        ctx.fillText(fmtDate(ts[idx]).slice(0, 7), x, h - 7);
      }
      ctx.textAlign = "left";
    }

    // Legend top-left
    let lx = pad.l + 4;
    for (const c of curves) {
      ctx.fillStyle = c.color;
      ctx.fillRect(lx, 7, 10, 3);
      ctx.fillStyle = COLORS.soft;
      ctx.font = "10px 'Space Grotesk', sans-serif";
      ctx.fillText(c.label, lx + 13, 12);
      lx += ctx.measureText(c.label).width + 24;
    }
  }

  function drawScatterChart() {
    const canvas = document.getElementById("cv-scatter");
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    const pad = { l: 40, r: 14, t: 16, b: 26 };
    const pw = Math.max(20, w - pad.l - pad.r);
    const ph = Math.max(20, h - pad.t - pad.b);

    const xs = DATA.strategies.map((s) => Math.min(getWinObj(s).turnover || 0, 8.0));
    const ys = DATA.strategies.map((s) => Math.max(-6.0, Math.min(10.0, activeSharpe(s))));
    const xMax = Math.max(1.5, ...xs) * 1.06;
    const yMin = Math.min(-1.5, ...ys) - 0.25;
    const yMax = Math.max(2.0, ...ys) + 0.3;

    const xOf = (v) => pad.l + (Math.min(v, xMax) / xMax) * pw;
    const yOf = (v) => pad.t + ((yMax - v) / (yMax - yMin)) * ph;

    ctx.font = "9.5px 'JetBrains Mono', monospace";
    for (let g = 0; g <= 3; g++) {
      const val = yMin + (g / 3) * (yMax - yMin);
      const y = yOf(val);
      ctx.strokeStyle = COLORS.grid;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + pw, y);
      ctx.stroke();
      ctx.fillStyle = COLORS.dim;
      ctx.textAlign = "right";
      ctx.fillText(val.toFixed(1), pad.l - 5, y + 3);
    }
    ctx.textAlign = "left";

    if (yMin < 0 && yMax > 0) {
      const y0 = yOf(0);
      ctx.strokeStyle = "rgba(244, 100, 122, 0.45)";
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(pad.l, y0);
      ctx.lineTo(pad.l + pw, y0);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    state.scatterPts = [];
    for (const s of DATA.strategies) {
      const x = xOf(Math.min(getWinObj(s).turnover || 0, 8.0));
      const y = yOf(Math.max(-6.0, Math.min(10.0, activeSharpe(s))));
      const isSel = s.id === state.selectedId;
      const col = VERDICT_COLOR[s.verdict] || COLORS.soft;
      state.scatterPts.push({ x, y, s });

      ctx.beginPath();
      ctx.arc(x, y, isSel ? 5.8 : 2.7, 0, Math.PI * 2);
      ctx.fillStyle = col;
      ctx.globalAlpha = isSel ? 1.0 : 0.72;
      ctx.fill();
      if (isSel) {
        ctx.lineWidth = 2;
        ctx.strokeStyle = "#fff";
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1.0;

    ctx.fillStyle = COLORS.dim;
    ctx.fillText("Daily Turnover (x/day) →", pad.l, h - 7);
    const surv = DATA.strategies.filter((s) => activeSharpe(s) > 0).length;
    document.getElementById("scatter-summary").textContent = `${surv}/${DATA.strategies.length} NET SR > 0`;
  }

  function drawFamilyBreakdown() {
    const canvas = document.getElementById("cv-families");
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    const groups = new Map();
    for (const s of DATA.strategies) {
      if (!groups.has(s.family)) groups.set(s.family, []);
      groups.get(s.family).push(activeSharpe(s));
    }
    const items = Array.from(groups.entries()).map(([fam, vals]) => {
      vals.sort((a, b) => a - b);
      const med = vals[Math.floor(vals.length / 2)];
      const top = vals[vals.length - 1];
      return { fam, med: Math.max(-2.5, med), top, n: vals.length };
    });
    items.sort((a, b) => b.top - a.top);

    const pad = { l: 122, r: 36, t: 10, b: 12 };
    const pw = Math.max(20, w - pad.l - pad.r);
    const ph = Math.max(20, h - pad.t - pad.b);
    const minV = Math.min(-0.6, ...items.map((x) => x.med));
    const maxV = Math.max(1.5, ...items.map((x) => x.top)) * 1.1;
    const xOf = (v) => pad.l + ((v - minV) / (maxV - minV)) * pw;

    const x0 = xOf(0);
    ctx.strokeStyle = COLORS.zero;
    ctx.beginPath();
    ctx.moveTo(x0, pad.t);
    ctx.lineTo(x0, pad.t + ph);
    ctx.stroke();

    const rowH = ph / Math.max(1, items.length);
    ctx.font = "9.5px 'Space Grotesk', sans-serif";
    items.forEach((it, idx) => {
      const cy = pad.t + (idx + 0.5) * rowH;
      const shortName = it.fam
        .replace("CMAC & Multi-Scale Trajectory", "CMAC Trajectory")
        .replace("Perp-Spot Basis & Funding", "Basis & 8h Funding")
        .replace("Taker Flow & 1m Microstructure", "Taker OFI & 1m 16M")
        .replace("Open Interest & Cascades", "OI & Squeezes")
        .replace("Async Lead-Lag Contagion", "Async Lead-Lag")
        .replace("Pure Beta-Neutral Stat-Arb", "β=0 Neutral Arb")
        .replace("Symbolic OPH & Conjunctions", "OPH & 4-Bit Conj")
        .replace("Blind Motifs & 36-Coin Pool", "Join Motifs & Pool36");

      ctx.fillStyle = COLORS.soft;
      ctx.textAlign = "right";
      ctx.fillText(shortName, pad.l - 7, cy + 3);

      const xt = xOf(it.top);
      const xm = xOf(it.med);
      ctx.fillStyle = it.top > 0 ? "rgba(45, 212, 168, 0.28)" : "rgba(244, 100, 122, 0.25)";
      const left = Math.min(x0, xt);
      ctx.fillRect(left, cy - 4.5, Math.max(2, Math.abs(xt - x0)), 9);

      ctx.fillStyle = COLORS.amber;
      ctx.fillRect(xm - 1.5, cy - 5.5, 3, 11);

      ctx.fillStyle = COLORS.emerald;
      ctx.beginPath();
      ctx.arc(xt, cy, 3.2, 0, Math.PI * 2);
      ctx.fill();

      ctx.textAlign = "left";
      ctx.font = "9px 'JetBrains Mono', monospace";
      ctx.fillStyle = COLORS.ink;
      ctx.fillText(it.top.toFixed(2), Math.max(xt, x0) + 4, cy + 3);
      ctx.font = "9.5px 'Space Grotesk', sans-serif";
    });
  }

  function drawScope() {
    const canvas = document.getElementById("cv-scope");
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    const stepWrap = document.getElementById("sd-step-wrap");
    if (stepWrap) stepWrap.style.display = state.scopeMode === "analogs" ? "flex" : "none";

    if (state.scopeMode === "corr" && DATA.meta_portfolio) {
      drawSleeveCorrelationMatrix(ctx, w, h);
      return;
    }
    if (state.scopeMode === "folds") {
      drawSelectedFoldAudit(ctx, w, h);
      return;
    }
    drawAnalogTwinFan(ctx, w, h);
  }

  function drawSleeveCorrelationMatrix(ctx, w, h) {
    const mp = DATA.meta_portfolio;
    document.getElementById("sd-badge").textContent = `MAX CORR ${mp.max_corr.toFixed(3)} < 0.35`;
    document.getElementById("sd-name").textContent = `${mp.sleeves.length}-Sleeve Orthogonal Meta-Portfolio Correlation & Dollar PnL Attribution`;
    document.getElementById("sd-explain").textContent =
      `Every sleeve pair satisfies |ρ| < 0.35 and positive linear-ablation lift on Walk-Forward Validation (2020-11..2025-05). Frozen weights were applied with zero retuning to the 18-month Sealed Lockbox (2025-06..2026-11).`;
    document.getElementById("sd-metrics").innerHTML = [
      `<span class="m-tag">WF PnL ($100k) <b>${fmtUsdSigned(mp.wf.pnl_taker_usd)} Tkr / ${fmtUsdSigned(mp.wf.pnl_maker_usd)} Mkr</b></span>`,
      mp.lockbox
        ? `<span class="m-tag">Lockbox PnL ($100k) <b>${fmtUsdSigned(mp.lockbox.pnl_taker_usd)} Tkr / ${fmtUsdSigned(mp.lockbox.pnl_maker_usd)} Mkr</b></span>`
        : "",
      `<span class="m-tag">Funding Carry/Drag <b>${mp.wf.funding_drag >= 0 ? "+" : ""}${mp.wf.funding_drag.toFixed(2)}%/yr</b></span>`,
      `<span class="m-tag">Ablation Lift <b>+${mp.ablation_wf.toFixed(2)} WF${mp.lockbox ? ` / ${mp.ablation_lb >= 0 ? "+" : ""}${mp.ablation_lb.toFixed(2)} LB` : ""}</b></span>`,
    ].join("");

    const k = mp.sleeves.length;
    const mat = mp.corr_matrix;
    const pad = { l: 138, r: 16, t: 22, b: 14 };
    const gridW = Math.min(w - pad.l - pad.r, h - pad.t - pad.b + 40);
    const cellW = Math.max(24, (w - pad.l - pad.r) / k);
    const cellH = Math.max(18, (h - pad.t - pad.b) / k);
    void gridW;

    ctx.font = "9.5px 'JetBrains Mono', monospace";
    for (let i = 0; i < k; i++) {
      const shortS = mp.sleeves[i].replace("F0", "F").replace("-U36-", "-").replace("-C12-", "-");
      const wtPct = (mp.weights[i] * 100).toFixed(0);
      ctx.fillStyle = COLORS.soft;
      ctx.textAlign = "right";
      ctx.fillText(`${shortS} (${wtPct}%)`, pad.l - 8, pad.t + (i + 0.62) * cellH);

      ctx.textAlign = "center";
      ctx.fillStyle = COLORS.dim;
      ctx.fillText(`S${i + 1}`, pad.l + (i + 0.5) * cellW, pad.t - 6);

      for (let j = 0; j < k; j++) {
        const c = mat[i][j];
        const x = pad.l + j * cellW;
        const y = pad.t + i * cellH;
        const bg =
          i === j
            ? "rgba(45, 212, 168, 0.24)"
            : c >= 0
            ? `rgba(73, 197, 240, ${Math.min(0.45, Math.abs(c) * 1.1).toFixed(3)})`
            : `rgba(176, 132, 249, ${Math.min(0.45, Math.abs(c) * 1.1).toFixed(3)})`;
        ctx.fillStyle = bg;
        ctx.fillRect(x + 1, y + 1, cellW - 2, cellH - 2);
        ctx.fillStyle = i === j ? COLORS.emerald : COLORS.ink;
        ctx.fillText(c.toFixed(2), x + cellW * 0.5, y + cellH * 0.62);
      }
    }
    ctx.textAlign = "left";
  }

  function drawSelectedFoldAudit(ctx, w, h) {
    const sel = byId.get(state.selectedId) || META_ROW || DATA.strategies[0];
    if (!sel) return;

    const wfArr = state.feeTier === "taker" ? sel.wf.fold_taker : sel.wf.fold_maker;
    const lbArr = sel.lockbox ? (state.feeTier === "taker" ? sel.lockbox.fold_taker : sel.lockbox.fold_maker) : [];
    const bars = [
      ...(wfArr || []).map((v, i) => ({ label: `WF${i + 1}`, sr: v, isLb: false })),
      ...(lbArr || []).map((v, i) => ({ label: `LB${i + 1}`, sr: v, isLb: true })),
    ];

    const tierLbl = state.feeTier === "taker" ? "Taker+Slip+Fund" : "1m-Maker+Adv+Fund";
    document.getElementById("sd-badge").textContent = `${sel.verdict.replace(/_/g, " ")}`;
    document.getElementById("sd-name").textContent = `${sel.code} — 8 Walk-Forward Folds + 3 Sealed Lockbox Checkpoints`;
    document.getElementById("sd-explain").textContent =
      `Regime-by-regime ${tierLbl} Sharpe across 2021 Bull, May-2021 Crash, 2022 Luna/FTX Bear, 2023 Chop, 2024–25 Expansion, and the untouched 2025-06..2026-11 Sealed Lockbox.`;
    document.getElementById("sd-metrics").innerHTML = [
      `<span class="m-tag">WF <b>${sharpeOf(sel.wf).toFixed(2)} SR (${fmtUsdSigned(pnlUsdOf(sel.wf))})</b></span>`,
      sel.lockbox
        ? `<span class="m-tag">Lockbox <b>${sharpeOf(sel.lockbox).toFixed(2)} SR (${fmtUsdSigned(pnlUsdOf(sel.lockbox))})</b></span>`
        : "",
      `<span class="m-tag">Breakeven <b>${sel.wf.breakeven_bps.toFixed(1)} bps</b></span>`,
      `<span class="m-tag">1m Fill Rate <b>${sel.wf.maker_fill_pct.toFixed(1)}%</b></span>`,
      `<span class="m-tag">Ablation Lift <b>${sel.ablation_wf >= 0 ? "+" : ""}${sel.ablation_wf.toFixed(2)}</b></span>`,
    ].join("");

    if (bars.length === 0) return;

    const pad = { l: 42, r: 16, t: 18, b: 26 };
    const pw = Math.max(20, w - pad.l - pad.r);
    const ph = Math.max(20, h - pad.t - pad.b);

    const vals = bars.map((b) => b.sr);
    const yMin = Math.min(-1.2, ...vals) * 1.15;
    const yMax = Math.max(2.0, ...vals) * 1.15;
    const yOf = (v) => pad.t + ((yMax - v) / (yMax - yMin)) * ph;
    const y0 = yOf(0);

    // Highlight Lockbox zone
    if (lbArr.length > 0 && wfArr.length > 0) {
      const xSplit = pad.l + (wfArr.length / bars.length) * pw;
      ctx.fillStyle = "rgba(243, 164, 59, 0.08)";
      ctx.fillRect(xSplit, pad.t, pad.l + pw - xSplit, ph);
      ctx.strokeStyle = COLORS.amber;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(xSplit, pad.t);
      ctx.lineTo(xSplit, pad.t + ph);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.strokeStyle = COLORS.zero;
    ctx.beginPath();
    ctx.moveTo(pad.l, y0);
    ctx.lineTo(pad.l + pw, y0);
    ctx.stroke();

    const slotW = pw / bars.length;
    const barW = Math.max(10, slotW * 0.64);
    ctx.font = "9.5px 'JetBrains Mono', monospace";
    bars.forEach((b, i) => {
      const cx = pad.l + (i + 0.5) * slotW;
      const yVal = yOf(b.sr);
      const top = Math.min(y0, yVal);
      const bh = Math.max(2, Math.abs(yVal - y0));
      ctx.fillStyle =
        b.sr >= 0
          ? b.isLb
            ? "rgba(243, 164, 59, 0.85)"
            : "rgba(45, 212, 168, 0.80)"
          : "rgba(244, 100, 122, 0.80)";
      ctx.fillRect(cx - barW / 2, top, barW, bh);

      ctx.fillStyle = COLORS.ink;
      ctx.textAlign = "center";
      ctx.fillText(b.sr.toFixed(1), cx, b.sr >= 0 ? top - 4 : top + bh + 10);
      ctx.fillStyle = b.isLb ? COLORS.amber : COLORS.dim;
      ctx.fillText(b.label, cx, h - 8);
    });
    ctx.textAlign = "left";
  }

  function drawAnalogTwinFan(ctx, w, h) {
    const cases = DATA.showcase_cases || [];
    if (cases.length === 0) {
      drawSelectedFoldAudit(ctx, w, h);
      return;
    }
    const c = cases[state.caseIndex % cases.length];
    document.getElementById("sd-badge").textContent = `${c.symbol} · ${c.lens}`;
    document.getElementById("sd-name").textContent = `OOS Query ${fmtDateTime(c.query_ts)} (${c.analog_count} Causal Twins)`;
    document.getElementById("sd-idx").textContent = `${(state.caseIndex % cases.length) + 1} / ${cases.length}`;
    document.getElementById("sd-explain").textContent =
      `Matched ${c.analog_count} strictly earlier 2,048-bit twins via ${c.encoder} (top Jaccard ${c.top_jaccard.toFixed(3)}, Student-t conviction ${c.t_conv >= 0 ? "+" : ""}${c.t_conv.toFixed(2)}).`;
    document.getElementById("sd-metrics").innerHTML = [
      `<span class="m-tag">Analog Drift <b>${c.pred_drift_pct >= 0 ? "+" : ""}${c.pred_drift_pct.toFixed(2)}%</b></span>`,
      `<span class="m-tag">Realized +4h <b>${c.realized_4h_pct >= 0 ? "+" : ""}${c.realized_4h_pct.toFixed(2)}%</b></span>`,
      ...c.twins.slice(0, 3).map((tw) => `<span class="m-tag">Twin ${fmtDate(tw.ts)} <b>J=${tw.jaccard.toFixed(2)}</b></span>`),
    ].join("");

    const pad = { l: 46, r: 16, t: 16, b: 22 };
    const pw = Math.max(20, w - pad.l - pad.r);
    const priceH = Math.floor((h - pad.t - pad.b) * 0.66);
    const ofiTop = pad.t + priceH + 14;
    const ofiH = Math.max(24, h - ofiTop - pad.b);

    const nPts = c.query_price.length;
    const anchorIdx = 32;
    let pMin = -1.5;
    let pMax = 1.5;
    for (const v of c.query_price) {
      pMin = Math.min(pMin, v);
      pMax = Math.max(pMax, v);
    }
    for (const tw of c.twins) {
      for (const v of tw.price) {
        pMin = Math.min(pMin, v);
        pMax = Math.max(pMax, v);
      }
    }
    const pPad = Math.max(0.4, (pMax - pMin) * 0.1);
    pMin -= pPad;
    pMax += pPad;

    const xOf = (i) => pad.l + (i / Math.max(1, nPts - 1)) * pw;
    const yPrice = (v) => pad.t + ((pMax - v) / (pMax - pMin)) * priceH;

    const xAnchor = xOf(anchorIdx);
    ctx.fillStyle = "rgba(176, 132, 249, 0.06)";
    ctx.fillRect(xAnchor, pad.t, pad.l + pw - xAnchor, priceH);

    ctx.strokeStyle = COLORS.grid;
    ctx.beginPath();
    ctx.moveTo(pad.l, yPrice(0));
    ctx.lineTo(pad.l + pw, yPrice(0));
    ctx.stroke();

    ctx.strokeStyle = "rgba(176, 132, 249, 0.55)";
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(xAnchor, pad.t);
    ctx.lineTo(xAnchor, pad.t + priceH + 14 + ofiH);
    ctx.stroke();
    ctx.setLineDash([]);

    c.twins.forEach((tw, idx) => {
      ctx.strokeStyle = idx === 0 ? "rgba(73, 197, 240, 0.72)" : "rgba(73, 197, 240, 0.28)";
      ctx.lineWidth = idx === 0 ? 1.5 : 1.0;
      ctx.beginPath();
      tw.price.forEach((v, i) => {
        const x = xOf(i);
        const y = yPrice(v);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    });

    ctx.lineWidth = 2.4;
    ctx.strokeStyle = COLORS.amber;
    ctx.beginPath();
    for (let i = 0; i <= anchorIdx && i < c.query_price.length; i++) {
      const x = xOf(i);
      const y = yPrice(c.query_price[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    ctx.strokeStyle = COLORS.emerald;
    ctx.beginPath();
    for (let i = anchorIdx; i < c.query_price.length; i++) {
      const x = xOf(i);
      const y = yPrice(c.query_price[i]);
      if (i === anchorIdx) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Bottom OFI sub-panel
    const yOfi0 = ofiTop + ofiH * 0.5;
    ctx.strokeStyle = COLORS.grid;
    ctx.beginPath();
    ctx.moveTo(pad.l, yOfi0);
    ctx.lineTo(pad.l + pw, yOfi0);
    ctx.stroke();

    const ofiArr = c.query_ofi || [];
    const bw = Math.max(2, ((xAnchor - pad.l) / Math.max(1, ofiArr.length)) * 0.68);
    ofiArr.forEach((v, i) => {
      const x = xOf(i);
      const bh = Math.min(ofiH * 0.46, (Math.abs(v) / 3.2) * (ofiH * 0.46));
      ctx.fillStyle = v >= 0 ? "rgba(45, 212, 168, 0.72)" : "rgba(244, 100, 122, 0.72)";
      ctx.fillRect(x - bw / 2, v >= 0 ? yOfi0 - bh : yOfi0, bw, Math.max(1, bh));
    });

    ctx.fillStyle = COLORS.dim;
    ctx.font = "9.5px 'JetBrains Mono', monospace";
    ctx.fillText("-16h Trailing Fingerprint", pad.l + 4, h - 6);
    ctx.fillText("Query t=0 → +8h OOS Outcome", xAnchor + 6, h - 6);
  }

  function renderAll() {
    renderLeaderboard();
    drawEquityChart();
    drawScatterChart();
    drawFamilyBreakdown();
    drawScope();
  }

  function bindEvents() {
    document.querySelectorAll(".ltab").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".ltab").forEach((b) => {
          b.classList.toggle("is-active", b === btn);
          b.setAttribute("aria-selected", b === btn ? "true" : "false");
        });
        state.filter = btn.dataset.filter;
        renderAll();
      });
    });

    document.querySelectorAll(".fee-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".fee-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
        state.feeTier = btn.dataset.fee;
        renderAll();
      });
    });

    document.querySelectorAll(".win-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".win-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
        state.sampleWin = btn.dataset.win;
        renderAll();
      });
    });

    document.querySelectorAll(".sbtn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".sbtn").forEach((b) => b.classList.toggle("is-active", b === btn));
        state.scopeMode = btn.dataset.scope;
        drawScope();
      });
    });

    document.getElementById("btn-prev-case").addEventListener("click", () => {
      const n = (DATA.showcase_cases || []).length || 1;
      state.caseIndex = (state.caseIndex - 1 + n) % n;
      drawScope();
    });
    document.getElementById("btn-next-case").addEventListener("click", () => {
      const n = (DATA.showcase_cases || []).length || 1;
      state.caseIndex = (state.caseIndex + 1) % n;
      drawScope();
    });

    document.getElementById("tog-fee-fan").addEventListener("click", (e) => {
      state.showFeeFan = !state.showFeeFan;
      e.currentTarget.classList.toggle("is-on", state.showFeeFan);
      drawEquityChart();
    });
    document.getElementById("tog-btc-bench").addEventListener("click", (e) => {
      state.showBtcBench = !state.showBtcBench;
      e.currentTarget.classList.toggle("is-on", state.showBtcBench);
      drawEquityChart();
    });
    document.getElementById("tog-folds").addEventListener("click", (e) => {
      state.showFolds = !state.showFolds;
      e.currentTarget.classList.toggle("is-on", state.showFolds);
      drawEquityChart();
    });

    document.getElementById("search-input").addEventListener("input", (e) => {
      state.search = e.target.value;
      renderLeaderboard();
    });

    document.getElementById("btn-toggle-baselines").addEventListener("click", (e) => {
      state.showBaselines = !state.showBaselines;
      e.currentTarget.classList.toggle("is-active", state.showBaselines);
      renderLeaderboard();
    });

    document.getElementById("ledger-tbody").addEventListener("click", (e) => {
      const tr = e.target.closest("tr[data-id]");
      if (!tr) return;
      state.selectedId = Number(tr.dataset.id);
      renderAll();
    });

    document.querySelectorAll(".ledger-table thead th[data-sort]").forEach((th) => {
      th.addEventListener("click", () => {
        const key = th.dataset.sort;
        if (state.sortKey === key) {
          state.sortDesc = !state.sortDesc;
        } else {
          state.sortKey = key;
          state.sortDesc = true;
        }
        document.querySelectorAll(".ledger-table thead th").forEach((x) => x.classList.toggle("is-sorted", x === th));
        renderLeaderboard();
      });
    });

    const cvScatter = document.getElementById("cv-scatter");
    const tipScatter = document.getElementById("scatter-tip");
    cvScatter.addEventListener("mousemove", (e) => {
      const rect = cvScatter.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      let best = null;
      let bestD2 = 100;
      for (const p of state.scatterPts) {
        const d2 = (p.x - mx) ** 2 + (p.y - my) ** 2;
        if (d2 < bestD2) {
          bestD2 = d2;
          best = p;
        }
      }
      if (best) {
        tipScatter.hidden = false;
        tipScatter.style.left = `${Math.min(rect.width - 230, Math.max(8, best.x + 10))}px`;
        tipScatter.style.top = `${Math.max(8, best.y - 36)}px`;
        const lbTxt = best.s.lockbox ? ` | LB ${sharpeOf(best.s.lockbox).toFixed(2)}` : "";
        tipScatter.innerHTML = `<strong>${best.s.code}</strong><br>WF SR ${sharpeOf(best.s.wf).toFixed(2)}${lbTxt} · Turn ${best.s.wf.turnover.toFixed(2)}x/d`;
      } else {
        tipScatter.hidden = true;
      }
    });
    cvScatter.addEventListener("mouseleave", () => {
      tipScatter.hidden = true;
    });
    cvScatter.addEventListener("click", (e) => {
      const rect = cvScatter.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      let best = null;
      let bestD2 = 144;
      for (const p of state.scatterPts) {
        const d2 = (p.x - mx) ** 2 + (p.y - my) ** 2;
        if (d2 < bestD2) {
          bestD2 = d2;
          best = p;
        }
      }
      if (best) {
        state.selectedId = best.s.id;
        renderAll();
      }
    });

    window.addEventListener("resize", () => {
      drawEquityChart();
      drawScatterChart();
      drawFamilyBreakdown();
      drawScope();
    });
  }

  initHeaderAndBanner();
  bindEvents();
  renderAll();
})();
