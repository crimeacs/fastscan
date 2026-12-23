(() => {
  "use strict";

  const API_ORIGIN = window.location.protocol.startsWith("http")
    ? window.location.origin
    : "http://127.0.0.1:8787";

  const ui = {
    series: "pnl",      // "pnl" | "equity" | "backtest"
    rangeSec: 0,        // 0 = ALL, 900 = 15m, 3600 = 1h, 86400 = 24h
    activeTab: "positions",
    lastEquity: null,
    liveMode: false,
    hoverX: null,
    payload: buildFallbackPayload(),
  };

  function buildFallbackPayload() {
    if (window.COINBASE_PAPER_LIVE && window.COINBASE_PAPER_LIVE.state) {
      return window.COINBASE_PAPER_LIVE;
    }
    const st = window.COINBASE_PAPER_STATE || null;
    const tel = window.COINBASE_PAPER_TELEMETRY || {};
    const fills = window.COINBASE_PAPER_FILLS || [];
    const ticks = st
      ? [
          {
            ts: st.created_ts || st.updated_ts,
            equity_usd: st.initial_capital_usd,
            net_pnl_usd: 0,
            realized_pnl_usd: 0,
            unrealized_pnl_usd: 0,
            fees_usd: 0,
            funding_usd: 0,
          },
          {
            ts: st.updated_ts,
            equity_usd: st.total_equity_usd ?? (st.cash_usdc + st.unrealized_pnl_usd),
            net_pnl_usd:
              (st.total_equity_usd ?? (st.cash_usdc + st.unrealized_pnl_usd)) -
              st.initial_capital_usd,
            realized_pnl_usd: st.realized_pnl_usd || 0,
            unrealized_pnl_usd: st.unrealized_pnl_usd || 0,
            fees_usd: st.cumulative_fees_usd || 0,
            funding_usd: st.cumulative_funding_usd || 0,
          },
        ]
      : [];
    return { state: st, telemetry: tel, ticks, fills, scanner: [], sleeves: [] };
  }

  const fmtUsd = (v, digits = 2) =>
    "$" +
    Number(v || 0).toLocaleString("en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });

  const fmtSignedUsd = (v, digits = 2) => {
    const n = Number(v || 0);
    const sign = n >= 0 ? "+" : "-";
    return (
      sign +
      "$" +
      Math.abs(n).toLocaleString("en-US", {
        minimumFractionDigits: digits,
        maximumFractionDigits: digits,
      })
    );
  };

  const fmtPx = (px, inc = 0.0001) => {
    const n = Number(px || 0);
    if (n >= 1000) return n.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
    if (n >= 10) return n.toFixed(3);
    if (n >= 1 || inc >= 0.001) return n.toFixed(4);
    return n.toFixed(5);
  };

  const fmtUtc = (ts, shortTime = false) => {
    if (!ts) return "—";
    const iso = new Date(ts * 1000).toISOString();
    return shortTime ? iso.slice(11, 19) + "Z" : iso.replace("T", " ").slice(0, 19) + "Z";
  };

  async function pollLiveEndpoint() {
    try {
      const res = await fetch(`${API_ORIGIN}/api/coinbase/live?t=${Date.now()}`, {
        cache: "no-store",
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (data && data.state) {
        ui.payload = data;
        ui.liveMode = true;
        renderAll();
      }
    } catch (_err) {
      ui.liveMode = false;
      renderAll();
    }
  }

  function renderAll() {
    const P = ui.payload;
    const S = P && P.state;
    const T = (P && P.telemetry) || {};
    if (!S) {
      document.getElementById("cb-feed-meta").textContent =
        "No state loaded — run `./target/quant_build/release/fastscan coinbase-paper --serve 8787`";
      return;
    }

    const eq = S.total_equity_usd ?? S.cash_usdc + S.unrealized_pnl_usd;
    const initCap = Math.max(1, S.initial_capital_usd || 100000);
    const netPnl = eq - initCap;
    const netPct = (netPnl / initCap) * 100;

    const led = document.getElementById("cb-led");
    const badge = document.getElementById("cb-conn-badge");
    if (ui.liveMode) {
      led.classList.remove("is-stale");
      badge.textContent = "LIVE 3S MTM";
      badge.className = "v-badge v-VERIFIED_ALPHA";
    } else {
      led.classList.add("is-stale");
      badge.textContent = "SNAPSHOT";
      badge.className = "v-badge v-MAKER_ONLY_EDGE";
    }

    document.getElementById("cb-feed-meta").textContent =
      `COINBASE CDE V3 · ${T.matched_contracts || 16} US 24/7 PERPS · ${fmtUtc(S.updated_ts)}`;

    const nowSec = Math.floor(Date.now() / 1000);
    const nextScan = T.next_scan_ts || (Math.floor(nowSec / 300) + 1) * 300 + 4;
    const remSec = Math.max(0, nextScan - nowSec);
    const mm = String(Math.floor(remSec / 60)).padStart(2, "0");
    const ss = String(remSec % 60).padStart(2, "0");
    document.getElementById("cb-next-scan").textContent = `Next 5m Scan: ${mm}:${ss}`;

    // Hero Equity & Flash on live price tick
    const eqEl = document.getElementById("cb-hero-equity");
    eqEl.textContent = fmtUsd(eq, 2);
    if (ui.lastEquity !== null && Math.abs(eq - ui.lastEquity) >= 0.005) {
      const cls = eq > ui.lastEquity ? "flash-up" : "flash-dn";
      eqEl.classList.remove("flash-up", "flash-dn");
      void eqEl.offsetWidth;
      eqEl.classList.add(cls);
      setTimeout(() => eqEl.classList.remove(cls), 550);
    }
    ui.lastEquity = eq;

    const pnlEl = document.getElementById("cb-hero-pnl");
    pnlEl.textContent = `${fmtSignedUsd(netPnl, 2)} (${netPct >= 0 ? "+" : ""}${netPct.toFixed(2)}%)`;
    pnlEl.className = `cb-pnl-main ${netPnl >= 0 ? "pos" : "neg"}`;

    document.getElementById("cb-hero-sub").textContent =
      `Unrealized MTM: ${fmtSignedUsd(S.unrealized_pnl_usd, 2)} · Realized: ${fmtSignedUsd(S.realized_pnl_usd, 2)} · Fees: -${fmtUsd(S.cumulative_fees_usd, 2)} · 1h Funding: ${fmtSignedUsd(S.cumulative_funding_usd, 2)}`;

    // Right Rail 1: Net PnL Waterfall
    document.getElementById("cb-start-cap").textContent = `Start ${fmtUsd(initCap, 0)}`;
    const unrl = S.unrealized_pnl_usd || 0;
    const real = S.realized_pnl_usd || 0;
    const fund = S.cumulative_funding_usd || 0;
    const fees = -(S.cumulative_fees_usd || 0);
    document.getElementById("cb-pnl-waterfall").innerHTML = [
      kvRow("Unrealized MTM PnL", fmtSignedUsd(unrl), unrl >= 0 ? "pos" : "neg"),
      kvRow("Realized Trade PnL", fmtSignedUsd(real), real >= 0 ? "pos" : "neg"),
      kvRow("Hourly Funding Net", fmtSignedUsd(fund), fund >= 0 ? "pos" : "neg"),
      kvRow("Exchange & NFA Fees", fmtSignedUsd(fees), fees < 0 ? "neg" : ""),
      kvRow(
        "Total Net PnL",
        `${fmtSignedUsd(netPnl)} (${netPct >= 0 ? "+" : ""}${netPct.toFixed(2)}%)`,
        netPnl >= 0 ? "pos" : "neg",
        true
      ),
      kvRow("Peak Equity / MaxDD", `${fmtUsd(S.peak_equity_usd || eq, 0)} / ${(S.max_drawdown_pct || 0).toFixed(2)}%`, ""),
    ].join("");

    // Right Rail 2: Margin & Collateral Health
    const positions = S.positions || [];
    const orders = S.open_orders || [];
    const fills = P.fills || [];
    const scanner = P.scanner || [];

    const marginUsed = positions.reduce((a, p) => a + (p.margin_used_usd || 0), 0);
    const grossNot = positions.reduce(
      (a, p) => a + Math.abs(p.signed_contracts) * p.contract_size * p.mark_price,
      0
    );
    const netNot = positions.reduce(
      (a, p) => a + p.signed_contracts * p.contract_size * p.mark_price,
      0
    );
    const marginCap = 0.65 * eq;
    const freeMargin = Math.max(0, marginCap - marginUsed);
    const utilPct = Math.min(100, (marginUsed / Math.max(1, marginCap)) * 100);
    const mBadge = document.getElementById("cb-margin-badge");
    if (utilPct < 70) {
      mBadge.textContent = "HEALTHY";
      mBadge.className = "v-badge v-VERIFIED_ALPHA";
    } else {
      mBadge.textContent = "ELEVATED";
      mBadge.className = "v-badge v-MAKER_ONLY_EDGE";
    }

    document.getElementById("cb-margin-box").innerHTML = [
      kvRow("USDC Cash Balance", fmtUsd(S.cash_usdc, 2), ""),
      kvRow("Used Initial Margin", `${fmtUsd(marginUsed, 2)} (${((marginUsed / Math.max(1, eq)) * 100).toFixed(1)}%)`, ""),
      `<div class="cb-meter-track"><div class="cb-meter-fill" style="width:${utilPct.toFixed(1)}%;background:${utilPct > 75 ? "var(--amber)" : "var(--emerald)"};"></div></div>`,
      kvRow("Available Margin (65% cap)", fmtUsd(freeMargin, 2), ""),
      kvRow("Gross Notional (Leverage)", `${fmtUsd(grossNot, 0)} (${(grossNot / Math.max(1, eq)).toFixed(2)}×)`, ""),
      kvRow("Net Directional Delta", fmtSignedUsd(netNot, 0), Math.abs(netNot) < 0.05 * eq ? "" : netNot > 0 ? "pos" : "neg"),
      kvRow("CDE Fee Schedule", "2.0 bps Mkr / 5.0 bps Tkr + $0.02", ""),
    ].join("");

    // Right Rail 3: NanoIndex SIMD Engine
    document.getElementById("cb-cycle-tag").textContent = `Cycle #${S.cycle_count || 1}`;
    document.getElementById("cb-engine-box").innerHTML = [
      kvRow("16-Perp 5-Lens Scan", `${Number(T.scan_ms || 0).toFixed(3)} ms`, "pos"),
      kvRow("Single LSH Lookup", `${Number(T.avg_lookup_ns || 0).toLocaleString()} ns`, ""),
      kvRow("1m SIMD Burst Ring", `${Number(T.ring_1m_ns || 0).toLocaleString()} ns (${Number(T.ring_pair_ns || 0).toFixed(3)} ns/pair)`, ""),
      kvRow("Indexed 2,048-bit States", Number(T.indexed_fps || 0).toLocaleString(), ""),
    ].join("");

    const sleeves =
      P.sleeves && P.sleeves.length
        ? P.sleeves
        : [
            { code: "F04-OISqueeze-24h-C12-CARRY", weight: 0.26 },
            { code: "F06-MN-RelSpread-48h-BH36-REV", weight: 0.2562 },
            { code: "F07-AsyncLead-24h-ALTS-CAR32", weight: 0.1898 },
            { code: "F04-FlySqz-48h-U36-TAIL", weight: 0.1473 },
            { code: "F05-HaarDeriv-8h-U36-VOLMGD", weight: 0.1467 },
          ];
    document.getElementById("cb-sleeves-box").innerHTML = sleeves
      .map(
        (s) =>
          `<div class="cb-sleeve-row"><span>${s.code}</span><span style="color:var(--ink);">${(s.weight * 100).toFixed(1)}%</span></div>`
      )
      .join("");

    // Tab counts & blotter table
    document.getElementById("cnt-positions").textContent = positions.length;
    document.getElementById("cnt-orders").textContent = orders.length;
    document.getElementById("cnt-fills").textContent = fills.length;
    document.getElementById("cnt-scanner").textContent = scanner.length || T.matched_contracts || 16;

    renderBlotterTable(S, scanner, fills);
    drawPnlCanvas();
  }

  function kvRow(lbl, val, cls, isTotal = false) {
    return `<div class="cb-kv-row ${isTotal ? "cb-kv-total" : ""}"><span class="cb-kv-lbl">${lbl}</span><span class="cb-kv-val ${cls || ""}">${val}</span></div>`;
  }

  function renderBlotterTable(S, scanner, fills) {
    const wrap = document.getElementById("cb-table-wrap");
    const hint = document.getElementById("cb-blotter-hint");
    const scanMap = new Map((scanner || []).map((r) => [r.product_id, r]));

    if (ui.activeTab === "positions") {
      hint.textContent = "Marked live every 3s against Coinbase CDE perpetual midpoint & hourly funding";
      const pos = S.positions || [];
      if (!pos.length) {
        wrap.innerHTML = `<div class="cb-empty-state">No open perpetual positions — 100% in USDC collateral waiting for resting post-only fills or deadband breakout.</div>`;
        return;
      }
      wrap.innerHTML =
        `<table class="ledger-table mono"><thead><tr>` +
        `<th>Contract</th><th>Side · Lots</th><th>Notional</th><th>Avg Entry</th><th>Live Mark Px</th><th>Unrealized PnL</th><th>1h Funding</th><th>Init Margin</th>` +
        `</tr></thead><tbody>` +
        pos
          .map((p) => {
            const sr = scanMap.get(p.product_id);
            const inc = sr ? sr.price_increment : 0.0001;
            const notUsd = Math.abs(p.signed_contracts) * p.contract_size * p.mark_price;
            const movePct =
              p.avg_entry_price > 0
                ? ((p.mark_price - p.avg_entry_price) / p.avg_entry_price) *
                  100 *
                  Math.sign(p.signed_contracts)
                : 0;
            const hrBps = sr ? sr.hourly_funding_bps : 0;
            const estHrUsd =
              -Math.sign(p.signed_contracts) * notUsd * (hrBps * 1e-4);
            const sideBadge =
              p.signed_contracts >= 0
                ? `<span class="v-badge v-VERIFIED_ALPHA">LONG +${p.signed_contracts}</span>`
                : `<span class="v-badge v-FEE_FALSIFIED">SHORT ${p.signed_contracts}</span>`;
            return (
              `<tr>` +
              `<td><b>${p.product_id}</b><span class="cell-sub">${p.root_symbol} · ${p.contract_size} sz/lot</span></td>` +
              `<td>${sideBadge}</td>` +
              `<td>${fmtUsd(notUsd, 0)}</td>` +
              `<td>${fmtPx(p.avg_entry_price, inc)}</td>` +
              `<td><b>${fmtPx(p.mark_price, inc)}</b></td>` +
              `<td class="${p.unrealized_pnl_usd >= 0 ? "pos" : "neg"}"><b>${fmtSignedUsd(p.unrealized_pnl_usd, 2)}</b><span class="cell-sub">${movePct >= 0 ? "+" : ""}${movePct.toFixed(2)}%</span></td>` +
              `<td class="${estHrUsd >= 0 ? "pos" : "neg"}">${fmtSignedUsd(estHrUsd, 2)}/h<span class="cell-sub">${hrBps >= 0 ? "+" : ""}${hrBps.toFixed(2)} bps</span></td>` +
              `<td>${fmtUsd(p.margin_used_usd, 0)}</td>` +
              `</tr>`
            );
          })
          .join("") +
        `</tbody></table>`;
      return;
    }

    if (ui.activeTab === "orders") {
      hint.textContent = "Tick-snapped non-crossing POST_ONLY_MAKER limit orders matched on 1m trade-through & L2 cross";
      const ords = S.open_orders || [];
      if (!ords.length) {
        wrap.innerHTML = `<div class="cb-empty-state">No resting post-only limit orders — remaining contracts sit inside the fee + hourly funding Gârleanu-Pedersen deadband.</div>`;
        return;
      }
      wrap.innerHTML =
        `<table class="ledger-table mono"><thead><tr>` +
        `<th>Order</th><th>Contract</th><th>Side · Lots</th><th>Notional</th><th>Limit Px</th><th>Live Mark (Dist)</th><th>Expected Edge</th><th>2,048-bit Twin</th>` +
        `</tr></thead><tbody>` +
        ords
          .map((o) => {
            const sr = scanMap.get(o.product_id);
            const inc = sr ? sr.price_increment : 0.0001;
            const mark = sr ? sr.mark_price : o.limit_price;
            const distBps = mark > 0 ? ((o.limit_price - mark) / mark) * 1e4 : 0;
            const notUsd = o.contracts * o.contract_size * o.limit_price;
            const twinTxt =
              o.top_twin_jaccard > 0
                ? `${o.top_twin_date} (J=${Number(o.top_twin_jaccard).toFixed(2)})`
                : o.top_twin_date;
            return (
              `<tr>` +
              `<td>#${o.order_id}</td>` +
              `<td><b>${o.product_id}</b><span class="cell-sub">${o.root_symbol}</span></td>` +
              `<td class="${o.side === "BUY" ? "pos" : "neg"}"><b>${o.side} ${o.contracts}</b></td>` +
              `<td>${fmtUsd(notUsd, 0)}</td>` +
              `<td><b>${fmtPx(o.limit_price, inc)}</b></td>` +
              `<td>${fmtPx(mark, inc)}<span class="cell-sub">${distBps >= 0 ? "+" : ""}${distBps.toFixed(1)} bps</span></td>` +
              `<td class="${o.expected_net_bps >= 0 ? "pos" : "neg"}">${o.expected_net_bps >= 0 ? "+" : ""}${Number(o.expected_net_bps).toFixed(1)} bps</td>` +
              `<td>${twinTxt}</td>` +
              `</tr>`
            );
          })
          .join("") +
        `</tbody></table>`;
      return;
    }

    if (ui.activeTab === "fills") {
      hint.textContent = "Append-only execution ledger including Coinbase exchange bps fee + $0.02/contract NFA regulatory fee";
      if (!fills.length) {
        wrap.innerHTML = `<div class="cb-empty-state">No executed paper fills recorded yet.</div>`;
        return;
      }
      wrap.innerHTML =
        `<table class="ledger-table mono"><thead><tr>` +
        `<th>Time (UTC)</th><th>Order</th><th>Contract</th><th>Side · Lots</th><th>Fill Px</th><th>Notional</th><th>Fee (+NFA)</th><th>Realized PnL</th><th>Execution Venue</th>` +
        `</tr></thead><tbody>` +
        fills
          .map(
            (f) =>
              `<tr>` +
              `<td>${fmtUtc(f.ts)}</td>` +
              `<td>#${f.order_id}</td>` +
              `<td><b>${f.product_id}</b></td>` +
              `<td class="${f.side === "BUY" ? "pos" : "neg"}"><b>${f.side} ${f.contracts}</b></td>` +
              `<td>${fmtPx(f.fill_price)}</td>` +
              `<td>${fmtUsd(f.notional_usd, 0)}</td>` +
              `<td class="neg">-${fmtUsd(f.fee_usd, 2)}</td>` +
              `<td class="${f.realized_pnl_usd >= 0 ? "pos" : "neg"}">${fmtSignedUsd(f.realized_pnl_usd, 2)}</td>` +
              `<td><span class="v-badge ${f.venue_type === "IOC_TAKER" ? "v-REGIME_FRAGILE" : "v-VERIFIED_ALPHA"}">${f.venue_type}</span></td>` +
              `</tr>`
          )
          .join("") +
        `</tbody></table>`;
      return;
    }

    // 16-Perp Live Scanner tab
    hint.textContent = "All 16 US CFTC-regulated 24/7 Coinbase CDE perpetuals ranked by live 2,048-bit analog conviction";
    if (!scanner.length) {
      wrap.innerHTML = `<div class="cb-empty-state">Scanner telemetry populates on the next live NanoIndex cycle.</div>`;
      return;
    }
    const posMap = new Map((S.positions || []).map((p) => [p.product_id, p]));
    const ordMap = new Map((S.open_orders || []).map((o) => [o.product_id, o]));
    const rows = [...scanner].sort(
      (a, b) => Math.abs(b.t_conviction || 0) - Math.abs(a.t_conviction || 0)
    );
    wrap.innerHTML =
      `<table class="ledger-table mono"><thead><tr>` +
      `<th>Contract</th><th>Live Mark Px</th><th>L2 Spread</th><th>1h Funding (APR)</th><th>Perp Basis</th><th>Analog t-Stat</th><th>Top Historical Twin</th><th>OMS Status</th>` +
      `</tr></thead><tbody>` +
      rows
        .map((r) => {
          const p = posMap.get(r.product_id);
          const o = ordMap.get(r.product_id);
          let statusHtml = `<span class="v-badge v-NULL_REJECTED">DEADBAND</span>`;
          if (p) {
            statusHtml =
              p.signed_contracts > 0
                ? `<span class="v-badge v-VERIFIED_ALPHA">LONG +${p.signed_contracts}</span>`
                : `<span class="v-badge v-FEE_FALSIFIED">SHORT ${p.signed_contracts}</span>`;
          } else if (o) {
            statusHtml = `<span class="v-badge v-MAKER_ONLY_EDGE">MAKER ${o.side} ${o.contracts}</span>`;
          }
          const aprPct = (r.hourly_funding_bps || 0) * 1e-4 * 24 * 365 * 100;
          const tVal = Number(r.t_conviction || 0);
          return (
            `<tr>` +
            `<td><b>${r.product_id}</b><span class="cell-sub">${r.root_symbol} · OI ${fmtUsd(r.open_interest_usd || 0, 0)}</span></td>` +
            `<td><b>${fmtPx(r.mark_price, r.price_increment)}</b></td>` +
            `<td>${Number(r.spread_bps || 0).toFixed(1)} bps</td>` +
            `<td class="${r.hourly_funding_bps >= 0 ? "warn" : "pos"}">${r.hourly_funding_bps >= 0 ? "+" : ""}${Number(r.hourly_funding_bps).toFixed(2)} bps<span class="cell-sub">${aprPct >= 0 ? "+" : ""}${aprPct.toFixed(1)}% APR</span></td>` +
            `<td>${r.basis_bps >= 0 ? "+" : ""}${Number(r.basis_bps || 0).toFixed(1)} bps</td>` +
            `<td class="${Math.abs(tVal) >= 1.45 ? (tVal > 0 ? "pos" : "neg") : ""}">${tVal >= 0 ? "+" : ""}${tVal.toFixed(2)}</td>` +
            `<td>${r.best_jaccard > 0 ? `${r.top_twin_date} (J=${Number(r.best_jaccard).toFixed(2)})` : "—"}</td>` +
            `<td>${statusHtml}</td>` +
            `</tr>`
          );
        })
        .join("") +
      `</tbody></table>`;
  }

  function getActiveSeriesPoints() {
    const P = ui.payload;
    const S = P && P.state;
    const initCap = (S && S.initial_capital_usd) || 100000;

    if (ui.series === "backtest" && window.QUANT_TOURNAMENT) {
      const QT = window.QUANT_TOURNAMENT;
      const mp = QT.meta_portfolio;
      const spy = (QT.baselines || []).find((b) => b.code === "B00-SP500-HOLD");
      const wfTs = QT.curve_timestamps || [];
      const lbTs = QT.lockbox_timestamps || [];
      const pts = [];
      const wfM = (mp && mp.wf && mp.wf.curve_maker) || [];
      const lbM = (mp && mp.lockbox && mp.lockbox.curve_maker) || [];
      const wfSpy = (spy && spy.wf && spy.wf.curve_taker) || [];
      const lbSpy = (spy && spy.lockbox && spy.lockbox.curve_taker) || [];

      const wfEndMult = 1 + (wfM[wfM.length - 1] || 0) / 100;
      const spyWfEndMult = 1 + (wfSpy[wfSpy.length - 1] || 0) / 100;

      for (let i = 0; i < Math.min(wfTs.length, wfM.length); i++) {
        const eqUsd = initCap * (1 + wfM[i] / 100);
        const spyUsd = wfSpy.length > i ? initCap * (1 + wfSpy[i] / 100) : null;
        pts.push({
          ts: wfTs[i],
          val: eqUsd - initCap,
          spyVal: spyUsd !== null ? spyUsd - initCap : null,
          eqUsd,
          isLockbox: false,
        });
      }
      for (let i = 1; i < Math.min(lbTs.length, lbM.length); i++) {
        const eqUsd = initCap * wfEndMult * (1 + lbM[i] / 100);
        const spyUsd = lbSpy.length > i ? initCap * spyWfEndMult * (1 + lbSpy[i] / 100) : null;
        pts.push({
          ts: lbTs[i],
          val: eqUsd - initCap,
          spyVal: spyUsd !== null ? spyUsd - initCap : null,
          eqUsd,
          isLockbox: true,
        });
      }
      return { pts, baseline: 0, isBacktest: true, lockboxTs: QT.meta && QT.meta.lockbox_start_ts };
    }

    let raw = (P && P.ticks) || [];
    if (!raw.length && S) {
      const eq = S.total_equity_usd ?? S.cash_usdc + S.unrealized_pnl_usd;
      raw = [
        { ts: S.created_ts || S.updated_ts - 60, equity_usd: initCap, net_pnl_usd: 0, realized_pnl_usd: 0, unrealized_pnl_usd: 0, fees_usd: 0, funding_usd: 0 },
        { ts: S.updated_ts, equity_usd: eq, net_pnl_usd: eq - initCap, realized_pnl_usd: S.realized_pnl_usd || 0, unrealized_pnl_usd: S.unrealized_pnl_usd || 0, fees_usd: S.cumulative_fees_usd || 0, funding_usd: S.cumulative_funding_usd || 0 },
      ];
    }
    const maxTs = raw.length ? raw[raw.length - 1].ts : 0;
    const filtered =
      ui.rangeSec > 0
        ? raw.filter((r) => r.ts >= maxTs - ui.rangeSec)
        : raw;
    const useArr = filtered.length >= 2 ? filtered : raw;

    const baseline = ui.series === "equity" ? initCap : 0;
    const pts = useArr.map((r) => {
      const eqUsd = r.equity_usd ?? initCap + (r.net_pnl_usd || 0);
      const netPnl = r.net_pnl_usd ?? eqUsd - initCap;
      return {
        ts: r.ts,
        val: ui.series === "equity" ? eqUsd : netPnl,
        eqUsd,
        netPnl,
        unrl: r.unrealized_pnl_usd || 0,
        real: r.realized_pnl_usd || 0,
        fees: r.fees_usd || 0,
        fund: r.funding_usd || 0,
      };
    });
    return { pts, baseline, isBacktest: false };
  }

  function drawPnlCanvas() {
    const canvas = document.getElementById("pnl-canvas");
    if (!canvas) return;
    const rect = canvas.parentElement.getBoundingClientRect();
    const w = Math.max(300, Math.floor(rect.width));
    const h = Math.max(180, Math.floor(rect.height));
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const { pts, baseline, isBacktest, lockboxTs } = getActiveSeriesPoints();
    if (!pts.length) return;

    const padL = 16;
    const padR = 86;
    const padT = 18;
    const padB = 26;
    const pw = Math.max(60, w - padL - padR);
    const ph = Math.max(60, h - padT - padB);

    let minV = baseline;
    let maxV = baseline;
    for (const p of pts) {
      if (p.val < minV) minV = p.val;
      if (p.val > maxV) maxV = p.val;
      if (isBacktest && p.spyVal !== null && p.spyVal !== undefined) {
        if (p.spyVal < minV) minV = p.spyVal;
        if (p.spyVal > maxV) maxV = p.spyVal;
      }
    }
    let span = maxV - minV;
    if (span < 10) {
      const half = Math.max(15, span * 0.6 + 10);
      const mid = 0.5 * (maxV + minV);
      minV = mid - half;
      maxV = mid + half;
      span = maxV - minV;
    } else {
      minV -= span * 0.08;
      maxV += span * 0.1;
      span = maxV - minV;
    }

    const t0 = pts[0].ts;
    const t1 = Math.max(t0 + 1, pts[pts.length - 1].ts);
    const xOf = (i) =>
      pts.length <= 1
        ? padL + pw
        : padL + ((pts[i].ts - t0) / (t1 - t0)) * pw;
    const yOf = (v) => padT + (1 - (v - minV) / span) * ph;

    // Horizontal grid & right-edge price scale (Gemini Exchange portfolio pattern)
    ctx.font = '10.5px "JetBrains Mono", monospace';
    ctx.textBaseline = "middle";
    const steps = 4;
    for (let s = 0; s <= steps; s++) {
      const val = minV + (s / steps) * span;
      const y = yOf(val);
      ctx.strokeStyle = "rgba(30, 41, 56, 0.55)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + pw, y);
      ctx.stroke();

      ctx.fillStyle = "#66798f";
      const lbl =
        ui.series === "equity"
          ? fmtUsd(val, Math.abs(span) < 200 ? 2 : 0)
          : fmtSignedUsd(val, Math.abs(span) < 200 ? 2 : 0);
      ctx.fillText(lbl, padL + pw + 8, y);
    }

    // Dashed Initial Capital / $0.00 Net PnL baseline
    const baseY = yOf(baseline);
    if (baseY >= padT && baseY <= padT + ph) {
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = "rgba(159, 177, 196, 0.45)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, baseY);
      ctx.lineTo(padL + pw, baseY);
      ctx.stroke();
      ctx.restore();
    }

    // Sealed Lockbox vertical divider in 6Y Backtest mode
    if (isBacktest && lockboxTs && lockboxTs > t0 && lockboxTs < t1) {
      const lx = padL + ((lockboxTs - t0) / (t1 - t0)) * pw;
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = "rgba(243, 164, 59, 0.6)";
      ctx.beginPath();
      ctx.moveTo(lx, padT);
      ctx.lineTo(lx, padT + ph);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = "#f3a43b";
      ctx.fillText("SEALED LOCKBOX (2025-06)", lx + 6, padT + 10);
    }

    // Optional S&P 500 comparison line in 6Y mode
    if (isBacktest) {
      ctx.strokeStyle = "#49c5f0";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < pts.length; i++) {
        if (pts[i].spyVal === null || pts[i].spyVal === undefined) continue;
        const x = xOf(i);
        const y = yOf(pts[i].spyVal);
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
    }

    // Baseline-clipped area fill: emerald above baseline, coral below baseline
    const buildPath = () => {
      ctx.beginPath();
      for (let i = 0; i < pts.length; i++) {
        const x = xOf(i);
        const y = yOf(pts[i].val);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
    };

    const clampedBaseY = Math.max(padT, Math.min(padT + ph, baseY));
    const fillHalf = (above) => {
      ctx.save();
      ctx.beginPath();
      if (above) {
        ctx.rect(padL, padT, pw, Math.max(0, clampedBaseY - padT));
      } else {
        ctx.rect(padL, clampedBaseY, pw, Math.max(0, padT + ph - clampedBaseY));
      }
      ctx.clip();
      buildPath();
      ctx.lineTo(xOf(pts.length - 1), clampedBaseY);
      ctx.lineTo(xOf(0), clampedBaseY);
      ctx.closePath();
      ctx.fillStyle = above
        ? "rgba(45, 212, 168, 0.15)"
        : "rgba(244, 100, 122, 0.15)";
      ctx.fill();

      buildPath();
      ctx.strokeStyle = above ? "#2dd4a8" : "#f4647a";
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.restore();
    };
    fillHalf(true);
    fillHalf(false);

    // Executed fill markers on live session chart
    if (!isBacktest && ui.payload && ui.payload.fills) {
      for (const f of ui.payload.fills) {
        if (f.ts < t0 || f.ts > t1) continue;
        // Find nearest point
        let bestIdx = 0;
        let bestDist = Infinity;
        for (let i = 0; i < pts.length; i++) {
          const d = Math.abs(pts[i].ts - f.ts);
          if (d < bestDist) {
            bestDist = d;
            bestIdx = i;
          }
        }
        const fx = xOf(bestIdx);
        const fy = yOf(pts[bestIdx].val);
        ctx.fillStyle = f.side === "BUY" ? "#2dd4a8" : "#f3a43b";
        ctx.beginPath();
        ctx.arc(fx, fy, 3.6, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Live pulsing endpoint marker
    const last = pts[pts.length - 1];
    const lx = xOf(pts.length - 1);
    const ly = yOf(last.val);
    const endColor = last.val >= baseline ? "#2dd4a8" : "#f4647a";
    ctx.fillStyle = endColor;
    ctx.beginPath();
    ctx.arc(lx, ly, 4, 0, Math.PI * 2);
    ctx.fill();

    // Bottom X-axis timestamps spaced evenly in time & pixels (zero overlap)
    ctx.fillStyle = "#66798f";
    ctx.textBaseline = "top";
    const xTicks = 4;
    for (let k = 0; k <= xTicks; k++) {
      const frac = k / xTicks;
      const x = padL + frac * pw;
      const ts = Math.round(t0 + frac * (t1 - t0));
      const lbl = isBacktest
        ? new Date(ts * 1000).toISOString().slice(0, 7)
        : fmtUtc(ts, true);
      const alignX = k === 0 ? x : k === xTicks ? x - 56 : x - 28;
      ctx.fillText(lbl, alignX, padT + ph + 7);
    }

    // Interactive Hover Crosshair & Tooltip
    const tip = document.getElementById("pnl-tip");
    if (ui.hoverX !== null && ui.hoverX >= padL && ui.hoverX <= padL + pw) {
      let best = 0;
      let bestDx = Infinity;
      for (let i = 0; i < pts.length; i++) {
        const dx = Math.abs(xOf(i) - ui.hoverX);
        if (dx < bestDx) {
          bestDx = dx;
          best = i;
        }
      }
      const hp = pts[best];
      const hx = xOf(best);
      const hy = yOf(hp.val);
      ctx.strokeStyle = "rgba(238, 243, 248, 0.35)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, padT);
      ctx.lineTo(hx, padT + ph);
      ctx.stroke();

      ctx.fillStyle = "#eef3f8";
      ctx.beginPath();
      ctx.arc(hx, hy, 4.2, 0, Math.PI * 2);
      ctx.fill();

      tip.style.display = "block";
      if (isBacktest) {
        const dStr = new Date(hp.ts * 1000).toISOString().slice(0, 10);
        tip.innerHTML =
          `<div><b>${dStr}</b> ${hp.isLockbox ? "(LOCKBOX)" : "(WALK-FWD)"}</div>` +
          `<div class="pos">Fastscan 5-Sleeve PnL: ${fmtSignedUsd(hp.val, 0)}</div>` +
          (hp.spyVal !== null
            ? `<div style="color:var(--cyan);">S&amp;P 500 Hold PnL: ${fmtSignedUsd(hp.spyVal, 0)}</div>`
            : "");
      } else {
        tip.innerHTML =
          `<div><b>${fmtUtc(hp.ts)}</b></div>` +
          `<div>Equity: <b>${fmtUsd(hp.eqUsd, 2)}</b></div>` +
          `<div class="${hp.netPnl >= 0 ? "pos" : "neg"}">Net PnL: <b>${fmtSignedUsd(hp.netPnl, 2)}</b></div>` +
          `<div>Unreal MTM: ${fmtSignedUsd(hp.unrl, 2)} · Real: ${fmtSignedUsd(hp.real, 2)}</div>` +
          `<div>Fees: -${fmtUsd(hp.fees, 2)} · Fund: ${fmtSignedUsd(hp.fund, 2)}</div>`;
      }
      const leftPx = hx + 14 + 235 > w ? Math.max(8, hx - 235) : hx + 14;
      tip.style.left = `${leftPx}px`;
      tip.style.top = `${Math.max(10, Math.min(h - 95, hy - 36))}px`;
    } else if (tip) {
      tip.style.display = "none";
    }
  }

  // Wire controls
  document.querySelectorAll("[data-series]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-series]").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      ui.series = btn.dataset.series;
      document.getElementById("cb-win-group").style.opacity =
        ui.series === "backtest" ? "0.35" : "1";
      drawPnlCanvas();
    });
  });

  document.querySelectorAll("[data-range]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-range]").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      ui.rangeSec = Number(btn.dataset.range || 0);
      drawPnlCanvas();
    });
  });

  document.querySelectorAll("[data-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-tab]").forEach((b) => {
        b.classList.remove("is-active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("is-active");
      btn.setAttribute("aria-selected", "true");
      ui.activeTab = btn.dataset.tab;
      renderAll();
    });
  });

  const scanBtn = document.getElementById("btn-scan-now");
  if (scanBtn) {
    scanBtn.addEventListener("click", async () => {
      scanBtn.disabled = true;
      scanBtn.textContent = "Scanning…";
      try {
        await fetch(`${API_ORIGIN}/api/coinbase/scan`, { method: "POST" });
        setTimeout(pollLiveEndpoint, 900);
      } catch (_e) {
        // ignore offline fallback
      } finally {
        setTimeout(() => {
          scanBtn.disabled = false;
          scanBtn.textContent = "Scan 5m Now";
        }, 1400);
      }
    });
  }

  const canvas = document.getElementById("pnl-canvas");
  if (canvas) {
    canvas.addEventListener("mousemove", (ev) => {
      const r = canvas.getBoundingClientRect();
      ui.hoverX = ev.clientX - r.left;
      drawPnlCanvas();
    });
    canvas.addEventListener("mouseleave", () => {
      ui.hoverX = null;
      drawPnlCanvas();
    });
  }
  window.addEventListener("resize", drawPnlCanvas);

  // Initial render + 2.5s live polling loop + 1s countdown clock update
  renderAll();
  pollLiveEndpoint();
  setInterval(pollLiveEndpoint, 2500);
  setInterval(() => {
    const T = (ui.payload && ui.payload.telemetry) || {};
    const nowSec = Math.floor(Date.now() / 1000);
    const nextScan = T.next_scan_ts || (Math.floor(nowSec / 300) + 1) * 300 + 4;
    const remSec = Math.max(0, nextScan - nowSec);
    const mm = String(Math.floor(remSec / 60)).padStart(2, "0");
    const ss = String(remSec % 60).padStart(2, "0");
    const el = document.getElementById("cb-next-scan");
    if (el) el.textContent = `Next 5m Scan: ${mm}:${ss}`;
  }, 1000);
})();
