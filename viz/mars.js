/* Four Years Listening to Mars — Visual Science Story & Interactive Observatory */
(() => {
  'use strict';

  const DATA = window.MARS_CENSUS || {
    meta: { total_fingerprints: 70812318, pairs_checked: 1.02e15, mqs_total_events: 2715, rejected_spiky_families: 289 },
    outer_skin: { total_glitches: 344512, mqs_tectonic_by_lmst: new Array(24).fill(1) },
    d04_audit: { tectonic_audited: 1316, tectonic_glitched_82: 66, cases: [] },
    rejected_artifacts: [],
    mqs_events: [],
    nests: []
  };

  const DEG = Math.PI / 180;
  const RAD = 180 / Math.PI;
  const INSIGHT_LAT = 4.502384;
  const INSIGHT_LON = 135.623447;
  const SOL0_UNIX = 1543209050.0;
  const SOL_SEC = 88775.244147;
  const SOL_MIN = 76;
  const SOL_MAX = 1440;

  const PALETTE = {
    gold: '#f5a538',
    violet: '#b68af9',
    cyan: '#4cc8f2',
    coral: '#f4667b',
    warmVortex: '#eb8668',
    emerald: '#30d5a8'
  };

  // Interactive story state
  let activeStory = 'noon_quakes'; // 'noon_quakes' | 'sunset_impostors' | 'dust_blanket'
  let showOurDiscoveries = true;   // Before (false) vs After (true)
  let globeMode = 'quakes';        // 'quakes' | 'surface' | 'glitch'
  let selectedNestId = null;
  let selectedGlitchIdx = 1;       // Default S1090e (cleanest visual 52° spring pull; index 0 is S1084b 92°)

  // 3D Globe camera centered directly on InSight (135.6E, 4.5N), Elysium Mons, and Cerberus Fossae
  let rotY = -(INSIGHT_LON + 8) * DEG;
  let rotX = 9 * DEG;
  let targetCam = null;
  let draggingGlobe = false;
  let lastPtr = [0, 0];

  // Audio synthesis state
  let audioCtx = null;
  let activeAudioSrc = null;

  // Hit targets on the 4-year matrix
  let matrixHits = [];

  const el = id => document.getElementById(id);

  function humanClock(h) {
    const hh = ((h % 24) + 24) % 24;
    let hr = Math.floor(hh);
    const mn = Math.floor((hh - hr) * 60);
    const ampm = hr >= 12 ? 'PM' : 'AM';
    hr = hr % 12;
    if (hr === 0) hr = 12;
    return `${hr}:${String(mn).padStart(2, '0')} ${ampm}`;
  }

  function geodesicFromInsight(distDeg, azDeg) {
    const lat1 = INSIGHT_LAT * DEG;
    const lon1 = INSIGHT_LON * DEG;
    const d = distDeg * DEG;
    const brng = azDeg * DEG;
    const sinLat2 = Math.sin(lat1) * Math.cos(d) + Math.cos(lat1) * Math.sin(d) * Math.cos(brng);
    const lat2 = Math.asin(Math.max(-1, Math.min(1, sinLat2)));
    const y = Math.sin(brng) * Math.sin(d) * Math.cos(lat1);
    const x = Math.cos(d) - Math.sin(lat1) * Math.sin(lat2);
    let lon2 = (lon1 + Math.atan2(y, x)) * RAD;
    if (lon2 > 180) lon2 -= 360;
    if (lon2 < -180) lon2 += 360;
    return [lat2 * RAD, lon2];
  }

  // Martian orbital season & local astronomical sunset curve (Allison & McEwen 2000)
  function marsOrbitForSol(sol) {
    const unixSec = SOL0_UNIX + sol * SOL_SEC;
    const jdUt = 2440587.5 + unixSec / 86400.0;
    const dt = (jdUt + 69.184 / 86400.0) - 2451545.0;
    const M = ((19.3871 + 0.52402073 * dt) % 360 + 360) % 360 * DEG;
    const alpha = ((270.3871 + 0.524038496 * dt) % 360 + 360) % 360;
    const vMinusM = 10.691 * Math.sin(M) + 0.623 * Math.sin(2 * M) + 0.050 * Math.sin(3 * M);
    const ls = ((alpha + vMinusM) % 360 + 360) % 360;
    const lsRad = ls * DEG;
    const eotHours = (2.861 * Math.sin(2 * lsRad) - 0.071 * Math.sin(4 * lsRad) - vMinusM) / 15.0;
    const decl = Math.asin(Math.sin(25.1919 * DEG) * Math.sin(lsRad));
    const cosH = Math.max(-1, Math.min(1, -Math.tan(INSIGHT_LAT * DEG) * Math.tan(decl)));
    const halfDay = Math.acos(cosH) * RAD / 15.0;
    return {
      ls,
      sunrise: ((12.0 - halfDay - eotHours) % 24 + 24) % 24,
      sunset: ((12.0 + halfDay - eotHours) % 24 + 24) % 24
    };
  }

  const ORBIT_PTS = [];
  for (let s = SOL_MIN; s <= SOL_MAX; s += 8) {
    ORBIT_PTS.push({ sol: s, ...marsOrbitForSol(s) });
  }

  const NESTS = (DATA.nests || []).map(n => {
    const [la, lo] = geodesicFromInsight(n.distance_deg || 3.0, n.baz_deg || 75.0);
    return { ...n, epicLat: la, epicLon: lo < 0 ? lo + 360 : lo };
  });

  const GLITCH_CASES = (DATA.d04_audit && DATA.d04_audit.cases) ? DATA.d04_audit.cases : [];
  if (selectedGlitchIdx >= GLITCH_CASES.length) selectedGlitchIdx = 0;

  const QUAKE_FAMILIES = NESTS.filter(n => n.discovery_class === 'd01_daytime_quake');
  const IMPOSTOR_FAMILIES = NESTS.filter(n => n.discovery_class === 'd02_solar_mqs');
  const FROST_FAMILIES = NESTS.filter(n => n.discovery_class === 'd03_frost_clock');
  const VORTEX_FAMILIES = NESTS.filter(n => n.discovery_class === 'd03_dust_vortex');

  // Resolve curated landmark examples dynamically from real data
  const PRESETS = {
    quake_day_night: (QUAKE_FAMILIES.find(n => n.mqs_ids && n.mqs_ids.includes('S1034a')) || QUAKE_FAMILIES[0] || NESTS[0]),
    mantle_broadband: (QUAKE_FAMILIES.find(n => n.layer === 'teleseismic_lf' || n.layer === 'deep_mantle') || QUAKE_FAMILIES[1] || QUAKE_FAMILIES[0] || NESTS[0]),
    boulder_year: (FROST_FAMILIES.find(n => n.mqs_ids && n.mqs_ids.length >= 18) || FROST_FAMILIES[0] || NESTS[0]),
    noon_whirlwind: (VORTEX_FAMILIES.find(n => n.count >= 50) || VORTEX_FAMILIES[0] || NESTS[0])
  };

  if (PRESETS.quake_day_night) {
    selectedNestId = PRESETS.quake_day_night.id;
  }

  // Hydrate headline stats from actual data
  const totalUncatQuakes = QUAKE_FAMILIES.reduce((s, n) => s + (n.uncataloged_count || 0), 0);
  if (el('stat-day-quakes') && QUAKE_FAMILIES.length > 0) {
    el('stat-day-quakes').textContent = `${QUAKE_FAMILIES.length} subsurface multiplets (${totalUncatQuakes} uncataloged repeats)`;
  }
  if (el('stat-rejected-pops') && DATA.meta.rejected_spiky_families) {
    el('stat-rejected-pops').textContent = String(DATA.meta.rejected_spiky_families);
  }
  if (el('drawer-count')) {
    el('drawer-count').textContent = String(NESTS.length);
  }

  function getActiveNest() {
    return NESTS.find(n => n.id === selectedNestId) || NESTS[0] || null;
  }

  function fitCanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(10, canvas.clientWidth);
    const h = Math.max(10, canvas.clientHeight);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return [ctx, w, h];
  }

  function drawCalloutBox(ctx, anchorX, anchorY, boxX, boxY, lines, accentColor) {
    ctx.save();
    ctx.font = '600 12px "Space Grotesk", sans-serif';
    let maxW = 0;
    for (const ln of lines) {
      maxW = Math.max(maxW, ctx.measureText(ln).width);
    }
    const bw = maxW + 22;
    const bh = lines.length * 17 + 12;

    // Leader line from box center-nearest edge to target point
    const cx = boxX + bw * 0.5;
    const cy = boxY + bh * 0.5;
    ctx.strokeStyle = accentColor;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(anchorX, anchorY);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(anchorX, anchorY, 3.5, 0, Math.PI * 2);
    ctx.fillStyle = accentColor;
    ctx.fill();

    // Pill box
    ctx.fillStyle = 'rgba(8, 12, 19, 0.93)';
    ctx.strokeStyle = accentColor;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(boxX, boxY, bw, bh, 8);
    else ctx.rect(boxX, boxY, bw, bh);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = '#f1f5f9';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    lines.forEach((ln, i) => {
      ctx.fillStyle = i === 0 ? '#ffffff' : '#b8c8da';
      ctx.font = i === 0 ? '600 12px "Space Grotesk", sans-serif' : '400 11.5px "Space Grotesk", sans-serif';
      ctx.fillText(ln, boxX + 11, boxY + 7 + i * 17);
    });
    ctx.restore();
  }

  // =========================================================================
  // ACT 1: FULL-WIDTH 4-YEAR MARTIAN DAY-AND-NIGHT PICTURE
  // =========================================================================
  function updateMatrixCaptions() {
    const tEl = el('matrix-caption-title');
    const sEl = el('matrix-caption-sub');
    if (!showOurDiscoveries) {
      tEl.textContent = 'Before our search: NASA’s 2,715 cataloged events leave a 10-hour daytime blind spot every day';
      sEl.textContent = 'Notice the dark empty horizontal band from 7:30 AM to 5:30 PM (where Martian wind drowns out single events) and the two winter gaps at 6:00 PM.';
    } else if (activeStory === 'noon_quakes') {
      tEl.textContent = 'Discovery 1: Phase-coherent daytime wavepackets appear inside the 10-hour Martian wind blind spot';
      sEl.textContent = 'Gold threads connect newly uncovered daytime arrivals directly to their nighttime twin wavepackets (up to 5.3× clearer when phase-stacked).';
    } else if (activeStory === 'spring_trap') {
      tEl.textContent = 'Discovery 3: 66 published NASA Marsquake windows contain an unflagged one-spring cold pop';
      sEl.textContent = '89.4% (59/66) hit the West spring (255°/75°, aligned with Cerberus Fossae), while SE/NE pops swing single-station compass direction by 52°–92°.';
    } else {
      tEl.textContent = 'Discovery 2: Individual surface fractures reawaken 1.00 Martian year (668 days) apart—and shut off 99.3% in winter dust';
      sEl.textContent = 'Clear summer evenings trigger 1,218 dusk thermal cracks; winter dust blankets the sky and silences them to just 7, before the exact same fractures return next summer at 92% waveform identity.';
    }
  }

  function drawMatrix() {
    updateMatrixCaptions();
    const [ctx, w, h] = fitCanvas(el('cv-matrix'));
    const padL = 116, padR = 22, padT = 32, padB = 32;
    const pw = Math.max(40, w - padL - padR);
    const ph = Math.max(40, h - padT - padB);

    const X = sol => padL + ((sol - SOL_MIN) / (SOL_MAX - SOL_MIN)) * pw;
    const Y = hr => padT + (hr / 24.0) * ph;

    // 1. Top Plain-English Martian Season Strip (Clear Summer vs Dust-Storm Winter)
    ctx.fillStyle = '#0c121b';
    ctx.fillRect(padL, 6, pw, 20);
    for (let i = 0; i < ORBIT_PTS.length - 1; i++) {
      const a = ORBIT_PTS[i], b = ORBIT_PTS[i + 1];
      const x0 = X(a.sol), x1 = X(b.sol);
      const isDustWinter = a.ls >= 225 && a.ls <= 360;
      if (isDustWinter) {
        ctx.fillStyle = 'rgba(224, 134, 72, 0.22)';
        ctx.fillRect(x0, 6, Math.max(1, x1 - x0 + 0.6), 20);
        if (activeStory === 'dust_blanket' || !showOurDiscoveries) {
          ctx.fillStyle = 'rgba(224, 134, 72, 0.055)';
          ctx.fillRect(x0, padT, Math.max(1, x1 - x0 + 0.6), ph);
        }
      }
    }
    ctx.strokeStyle = 'rgba(164, 188, 214, 0.16)';
    ctx.strokeRect(padL + 0.5, 6.5, pw - 1, 19);

    ctx.font = '600 10.5px "Space Grotesk", sans-serif';
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'center';
    const seasonLabels = [
      [215, 'Clear Martian Summer 1', '#89b4d8'],
      [485, 'Dust-Storm Winter 1', '#f5a538'],
      [840, 'Clear Martian Summer 2', '#89b4d8'],
      [1155, 'Dust-Storm Winter 2', '#f5a538']
    ];
    for (const [s, txt, col] of seasonLabels) {
      const sx = X(s);
      if (sx > padL + 60 && sx < padL + pw - 60) {
        ctx.fillStyle = col;
        ctx.fillText(txt, sx, 16);
      }
    }

    // 2. Daytime Wind Blind Zone (7:30 AM – 5:30 PM)
    const yWind0 = Y(7.5), yWind1 = Y(17.5);
    ctx.fillStyle = 'rgba(245, 165, 56, 0.045)';
    ctx.fillRect(padL, yWind0, pw, yWind1 - yWind0);

    // Human Time-of-Day Horizontal Gridlines
    const timeTicks = [
      [0, '12 AM Midnight'],
      [6, '6 AM Sunrise'],
      [12, '12 PM Windy Noon'],
      [18, '6 PM Sunset'],
      [24, '12 AM Midnight']
    ];
    ctx.font = '500 11px "Space Grotesk", sans-serif';
    ctx.textAlign = 'right';
    for (const [hr, label] of timeTicks) {
      const y = Math.round(Y(hr)) + 0.5;
      ctx.strokeStyle = hr === 12 ? 'rgba(245, 165, 56, 0.18)' : 'rgba(164, 188, 214, 0.12)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + pw, y);
      ctx.stroke();
      ctx.fillStyle = hr === 12 ? '#d8a25e' : '#7f93aa';
      ctx.fillText(label, padL - 10, y);
    }

    // Earth Year / Martian Day Bottom Axis
    const dayTicks = [
      [100, '2019 · Day 100'],
      [400, 'Day 400'],
      [700, '2020 · Day 700'],
      [1000, '2021 · Day 1,000'],
      [1300, '2022 · Day 1,300']
    ];
    ctx.textAlign = 'center';
    for (const [dSol, dLbl] of dayTicks) {
      const x = Math.round(X(dSol)) + 0.5;
      ctx.strokeStyle = 'rgba(164, 188, 214, 0.08)';
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + ph);
      ctx.stroke();
      ctx.fillStyle = '#7f93aa';
      ctx.fillText(dLbl, x, padT + ph + 16);
    }

    // Gentle Sunset & Sunrise astronomical curves
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = 'rgba(76, 200, 242, 0.35)';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ORBIT_PTS.forEach((p, idx) => {
      const x = X(p.sol), y = Y(p.sunset);
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();

    // 3. Background: All 2,715 Official NASA Catalog Events
    for (const ev of (DATA.mqs_events || [])) {
      const [sol, lmst, _ls, tp] = ev;
      if (sol < SOL_MIN || sol > SOL_MAX) continue;
      const x = X(sol), y = Y(lmst);
      const isThermal = tp === 'SHF';
      if (showOurDiscoveries && activeStory === 'dust_blanket' && isThermal) {
        ctx.fillStyle = 'rgba(76, 200, 242, 0.52)';
        ctx.fillRect(x - 1.3, y - 1.3, 2.6, 2.6);
      } else {
        ctx.fillStyle = isThermal ? 'rgba(116, 194, 225, 0.24)' : 'rgba(112, 174, 232, 0.44)';
        ctx.fillRect(x - 1.2, y - 1.2, 2.4, 2.4);
      }
    }

    matrixHits = [];

    if (!showOurDiscoveries) {
      drawCalloutBox(
        ctx,
        X(560), Y(12.2),
        X(360), Y(10.0),
        [
          'The 10-Hour Daytime Blind Spot',
          'Morning-to-sunset winds drown out 91% of Marsquakes in NASA’s catalog.'
        ],
        PALETTE.gold
      );
      return;
    }

    // 4. Foreground: Our Twin-Wave Repeating Discoveries
    const activeNest = getActiveNest();

    for (const n of NESTS) {
      const cls = n.discovery_class;
      let col = PALETTE.gold;
      let alpha = 0.22;
      let radius = 2.2;

      if (cls === 'd01_daytime_quake') {
        col = PALETTE.gold;
        alpha = activeStory === 'noon_quakes' ? 0.88 : 0.16;
        radius = activeStory === 'noon_quakes' ? 3.1 : 1.8;
      } else if (cls === 'd02_solar_mqs') {
        col = PALETTE.violet;
        alpha = activeStory === 'sunset_impostors' ? 0.95 : 0.24;
        radius = activeStory === 'sunset_impostors' ? 3.8 : 2.0;
      } else if (cls === 'd03_frost_clock') {
        col = PALETTE.cyan;
        alpha = activeStory === 'dust_blanket' ? 0.90 : 0.14;
        radius = activeStory === 'dust_blanket' ? 3.0 : 1.7;
      } else {
        col = PALETTE.warmVortex;
        alpha = activeStory === 'dust_blanket' ? 0.72 : 0.12;
        radius = activeStory === 'dust_blanket' ? 2.4 : 1.6;
      }

      const isSel = activeNest && n.id === activeNest.id;

      // Draw family connecting lines for spotlighted story
      const drawThread = isSel
        || (activeStory === 'sunset_impostors' && cls === 'd02_solar_mqs')
        || (activeStory === 'noon_quakes' && cls === 'd01_daytime_quake' && n.id === 16);

      if (drawThread && n.events.length > 1) {
        ctx.save();
        ctx.strokeStyle = col;
        ctx.globalAlpha = isSel ? 0.72 : 0.55;
        ctx.lineWidth = isSel ? 1.8 : 1.4;
        ctx.beginPath();
        n.events.forEach((ev, idx) => {
          const x = X(ev[1]), y = Y(ev[2]);
          if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.restore();
      }

      ctx.save();
      ctx.globalAlpha = isSel ? 1.0 : alpha;
      for (const ev of n.events) {
        const sol = ev[1], lmst = ev[2], mqsTag = ev[5];
        const x = X(sol), y = Y(lmst);
        ctx.beginPath();
        ctx.arc(x, y, isSel ? 4.8 : radius, 0, Math.PI * 2);
        ctx.fillStyle = (isSel && mqsTag) ? '#ffffff' : col;
        ctx.fill();
        if (isSel) {
          ctx.lineWidth = 1.6;
          ctx.strokeStyle = isSel && mqsTag ? col : '#ffffff';
          ctx.stroke();
        }
        if (alpha > 0.4 || isSel) {
          const kindLabel = cls === 'd01_daytime_quake' ? 'Underground repeating fault'
            : cls === 'd02_solar_mqs' ? '6:00 PM sunset impostor'
            : cls === 'd03_frost_clock' ? 'Sunset cracking boulder'
            : 'Midday dust-devil whirlwind';
          matrixHits.push({
            x, y, r: 8, nestId: n.id,
            title: `${kindLabel} (#${n.id})`,
            detail: `Martian Day ${Math.floor(sol)} at ${humanClock(lmst)}${mqsTag ? ' · In NASA catalog (' + mqsTag + ')' : ' · Newly uncovered twin'}`
          });
        }
      }
      ctx.restore();
    }

    // 5. Direct On-Canvas Plain-English Story Callouts
    if (activeStory === 'noon_quakes') {
      const target = PRESETS.quake_day_night;
      const dayEv = target && target.events.find(e => e[2] >= 10 && e[2] <= 16);
      const ax = dayEv ? X(dayEv[1]) : X(387);
      const ay = dayEv ? Y(dayEv[2]) : Y(14.1);
      drawCalloutBox(
        ctx,
        ax, ay,
        Math.min(padL + pw - 375, ax + 24), Math.max(padT + 20, ay - 52),
        [
          'Caught inside howling afternoon wind (5.3× stack gain)',
          'Matches nighttime NASA event S1034a & multi-year 0.31–2.5 Hz multiplets.'
        ],
        PALETTE.gold
      );
    } else if (activeStory === 'spring_trap') {
      drawCalloutBox(
        ctx,
        X(1085), Y(20.5),
        X(680), Y(10.5),
        [
          '66 Published NASA Windows with a 1-Spring Pop',
          '59/66 hit West Spring (255°/75° Cerberus Fossae degeneracy);',
          'S1084b & S1090e pull single-station compass bearing by 92° & 52°.'
        ],
        PALETTE.violet
      );
    } else if (activeStory === 'dust_blanket') {
      drawCalloutBox(
        ctx,
        X(520), Y(17.8),
        X(365), Y(20.0),
        [
          'Dust-Storm Winter: 99.3% silent (7 vs 1,218 cracks)',
          'Same fractures wake back up 668 days later at 92% identical wave!'
        ],
        PALETTE.cyan
      );
      drawCalloutBox(
        ctx,
        X(830), Y(12.4),
        X(690), Y(6.6),
        [
          '12:30 PM Whirlwind Belt (38 repeating tracks)',
          'Midday sun spawns dust devils that tilt the ground.'
        ],
        PALETTE.warmVortex
      );
    }
  }

  // =========================================================================
  // ACT 2: LINING UP THE DAYS (WAVEFORMS) & THE 24-HOUR WRISTWATCH TEST
  // =========================================================================
  function drawTrace(ctx, arr, x0, yMid, width, amp, color, lineWidth = 1.5) {
    if (!arr || !arr.length) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    for (let i = 0; i < arr.length; i++) {
      const x = x0 + (i / (arr.length - 1)) * width;
      const y = yMid - Math.max(-1.15, Math.min(1.15, arr[i])) * amp;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  function updateProofSection() {
    const n = getActiveNest();
    if (!n) return;

    const badge = el('proof-badge');
    const title = el('proof-title');
    const desc = el('proof-desc');

    if (n.discovery_class === 'd01_daytime_quake') {
      badge.style.background = 'rgba(245, 165, 56, 0.16)';
      badge.style.color = PALETTE.gold;
      badge.textContent = 'UNDERGROUND FAULT · IGNORES THE SUN';
      title.textContent = `${n.count} twin quakes across ${Math.round(n.last_sol - n.first_sol)} Martian days (${n.daytime_count} during daytime wind)`;
      desc.textContent = `Averaging all ${n.count} occurrences cancels random wind and boosts signal clarity from ${n.indiv_snr.toFixed(1)}× to ${n.stacked_snr.toFixed(1)}×. Below: quiet night days (blue) and windy daytime days (gold) ripple in lockstep.`;
    } else if (n.discovery_class === 'd02_solar_mqs') {
      badge.style.background = 'rgba(182, 138, 249, 0.18)';
      badge.style.color = PALETTE.violet;
      badge.textContent = 'SUNSET IMPOSTOR · CAUGHT BY STOPWATCH';
      title.textContent = `78 twin vibrations at ${humanClock(n.mean_lmst)} ± ${n.spread_min.toFixed(0)} min (includes NASA’s S1034c, S1044a, S1049a)`;
      desc.textContent = `Seen once, this rolling wave fooled analysts into cataloging three Marsquakes. Seen 78 times at 6:00 PM sharp (${n.snr_gain.toFixed(1)}× clearer when stacked), it is unmistakably driven by sunset cooling.`;
    } else if (n.discovery_class === 'd03_frost_clock') {
      badge.style.background = 'rgba(76, 200, 242, 0.16)';
      badge.style.color = PALETTE.cyan;
      badge.textContent = 'SURFACE THERMAL CLOCK · CRACKING ROCK';
      title.textContent = `Same surface fracture cracking ${n.count} evenings around ${humanClock(n.mean_lmst)} (±${n.spread_min.toFixed(0)} min)`;
      desc.textContent = `Rapid evening temperature drops make nearby rock snap with the exact same high-pitch ring (${n.dominant_hz.toFixed(1)} cycles/sec) across Martian summers.`;
    } else {
      badge.style.background = 'rgba(235, 134, 104, 0.18)';
      badge.style.color = PALETTE.warmVortex;
      badge.textContent = 'MIDDAY WHIRLWIND CORRIDOR · GROUND TILT';
      title.textContent = `${n.count} midday dust devils tilting the ground around ${humanClock(n.mean_lmst)}`;
      desc.textContent = `Low-pressure whirlwinds sweeping across the plains pull slightly upward on the Martian soil—all ${n.daytime_count} of ${n.count} happen under peak midday sun.`;
    }

    drawWaterfall(n);
    drawWristwatchClock(n);
  }

  function drawWaterfall(n) {
    const [ctx, w, h] = fitCanvas(el('cv-waterfall'));
    const padL = 162, padR = 22;
    const wp = Math.max(50, w - padL - padR);

    // Top comparison box: 1 noisy recording vs Averaged clean signal
    const topBoxH = 122;
    ctx.fillStyle = 'rgba(48, 213, 168, 0.04)';
    ctx.fillRect(0, 0, w, topBoxH);
    ctx.strokeStyle = 'rgba(164, 188, 214, 0.14)';
    ctx.beginPath();
    ctx.moveTo(0, topBoxH + 0.5);
    ctx.lineTo(w, topBoxH + 0.5);
    ctx.stroke();

    // Arrival guide lines across all 5 temporal scales
    const totalDur = n.layer === 'teleseismic_lf' ? 360 : (n.layer === 'deep_mantle' ? 240 : (n.layer === 'crust_resonance' ? 120 : (n.layer === 'impulsive_short' ? 64 : 90)));
    const preSec = n.layer === 'teleseismic_lf' ? 55 : (n.layer === 'deep_mantle' ? 45 : (n.layer === 'crust_resonance' ? 24 : (n.layer === 'impulsive_short' ? 14 : 18)));
    const xArr1 = padL + (preSec / totalDur) * wp;
    const xArr2 = padL + Math.min(0.9, (preSec + Math.min(totalDur * 0.65, n.sp_delay_sec || 20)) / totalDur) * wp;

    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = 'rgba(245, 165, 56, 0.42)';
    ctx.beginPath(); ctx.moveTo(xArr1, 8); ctx.lineTo(xArr1, h - 8); ctx.stroke();
    if (n.discovery_class === 'd01_daytime_quake') {
      ctx.strokeStyle = 'rgba(76, 200, 242, 0.38)';
      ctx.beginPath(); ctx.moveTo(xArr2, 8); ctx.lineTo(xArr2, h - 8); ctx.stroke();
    }
    ctx.restore();

    ctx.font = '600 11px "Space Grotesk", sans-serif';
    ctx.fillStyle = '#8b9eb3';
    ctx.fillText('1 Windy Day Alone', 14, 34);
    ctx.font = '400 10.5px "Space Grotesk", sans-serif';
    ctx.fillStyle = '#62758a';
    ctx.fillText('Drowned in wind static', 14, 49);
    drawTrace(ctx, n.raw_wave, padL, 38, wp, 19, 'rgba(160, 178, 198, 0.62)', 1.2);

    ctx.font = '600 11.5px "Space Grotesk", sans-serif';
    ctx.fillStyle = PALETTE.emerald;
    ctx.fillText(`All ${n.count} Averaged`, 14, 88);
    ctx.font = '500 10.5px "Space Grotesk", sans-serif';
    ctx.fillStyle = '#9fdac9';
    ctx.fillText(`Wind cancels (${n.snr_gain.toFixed(1)}× clearer)`, 14, 103);
    drawTrace(ctx, n.stack_z, padL, 92, wp, 23, PALETTE.emerald, 1.85);

    ctx.font = '600 10.5px "Space Grotesk", sans-serif';
    ctx.fillStyle = PALETTE.gold;
    ctx.fillText('Wave arrives', xArr1 + 5, 16);
    if (n.discovery_class === 'd01_daytime_quake') {
      ctx.fillStyle = PALETTE.cyan;
      ctx.fillText(`2nd wave (+${Math.round(n.sp_delay_sec)}s)`, xArr2 + 5, 16);
    }

    // Bottom section: up to 7 individual Martian days lined up!
    const tracks = (n.tracks || []).slice(0, 7);
    if (!tracks.length) return;
    const remH = h - topBoxH - 10;
    const rowH = remH / tracks.length;

    tracks.forEach((tr, idx) => {
      const ym = topBoxH + 6 + (idx + 0.5) * rowH;
      ctx.strokeStyle = 'rgba(164, 188, 214, 0.06)';
      ctx.beginPath();
      ctx.moveTo(padL, ym);
      ctx.lineTo(padL + wp, ym);
      ctx.stroke();

      const isDay = tr.day === 1;
      const col = isDay ? PALETTE.gold : '#6ec3ec';
      ctx.font = '600 11px "Space Grotesk", sans-serif';
      ctx.fillStyle = '#e2eaf3';
      ctx.fillText(`Day ${Math.floor(tr.sol)} · ${humanClock(tr.lmst)}`, 14, ym - 3);

      ctx.font = '500 10px "Space Grotesk", sans-serif';
      ctx.fillStyle = col;
      const label = tr.mqs ? `NASA ${tr.mqs} (${isDay ? 'Day' : 'Night'})` : (isDay ? 'Windy Daytime Twin' : 'Quiet Night Twin');
      ctx.fillText(label, 14, ym + 11);

      drawTrace(ctx, tr.w, padL, ym, wp, Math.min(18, rowH * 0.40), col, 1.35);
    });
  }

  function drawWristwatchClock(n) {
    const [ctx, w, h] = fitCanvas(el('cv-clock'));
    const cx = w * 0.5;
    const cy = h * 0.52;
    const R = Math.max(45, Math.min(w, h) * 0.34);
    const ang = hr => (hr / 24.0) * Math.PI * 2 - Math.PI / 2;

    // Shaded daytime half (7:30 AM to 5:30 PM)
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, R, ang(7.5), ang(17.5));
    ctx.closePath();
    ctx.fillStyle = 'rgba(245, 165, 56, 0.09)';
    ctx.fill();

    // Faint inner blue petals showing when NASA's catalog hears quakes (almost all at night!)
    const mqsHist = (DATA.outer_skin && DATA.outer_skin.mqs_tectonic_by_lmst) || new Array(24).fill(1);
    const maxM = Math.max(1, ...mqsHist);
    for (let hr = 0; hr < 24; hr++) {
      const a0 = ang(hr) + 0.02, a1 = ang(hr + 1) - 0.02;
      const rB = R * (0.16 + 0.46 * (mqsHist[hr] / maxM));
      ctx.beginPath();
      ctx.arc(cx, cy, rB, a0, a1);
      ctx.arc(cx, cy, R * 0.16, a1, a0, true);
      ctx.closePath();
      ctx.fillStyle = 'rgba(112, 174, 232, 0.18)';
      ctx.fill();
    }

    // Clock rim
    ctx.strokeStyle = 'rgba(164, 188, 214, 0.28)';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, Math.PI * 2);
    ctx.stroke();

    // Human clock labels
    ctx.font = '600 11px "Space Grotesk", sans-serif';
    ctx.fillStyle = '#92a5ba';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('12 AM Midnight', cx, cy - R - 14);
    ctx.fillStyle = '#d9a15b';
    ctx.fillText('12 PM Windy Noon', cx, cy + R + 15);
    ctx.fillStyle = '#92a5ba';
    ctx.textAlign = 'left';
    ctx.fillText('6 AM', cx + R + 8, cy);
    ctx.textAlign = 'right';
    ctx.fillText('6 PM Sunset', cx - R - 8, cy);

    const col = n.discovery_class === 'd01_daytime_quake' ? PALETTE.gold
      : n.discovery_class === 'd02_solar_mqs' ? PALETTE.violet
      : n.discovery_class === 'd03_frost_clock' ? PALETTE.cyan : PALETTE.warmVortex;

    // Plot each occurrence as a pearl on the 24-hour dial
    for (const ev of n.events) {
      const a = ang(ev[2]);
      ctx.beginPath();
      ctx.arc(cx + Math.cos(a) * R, cy + Math.sin(a) * R, 3.8, 0, Math.PI * 2);
      ctx.fillStyle = col;
      ctx.fill();
      ctx.strokeStyle = '#080c12';
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    // Average pull needle from center
    const aMean = ang(n.mean_lmst);
    const nx = cx + Math.cos(aMean) * (R * n.rayleigh_r);
    const ny = cy + Math.sin(aMean) * (R * n.rayleigh_r);
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(nx, ny);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(nx, ny, 4.2, 0, Math.PI * 2);
    ctx.fillStyle = col;
    ctx.fill();

    // Update plain-English verdict box
    const box = el('clock-verdict-box');
    const vh = el('clock-verdict-headline');
    const vd = el('clock-verdict-detail');
    const sunLocked = n.rayleigh_r >= 0.72 && n.rayleigh_p < 1e-3;
    if (!sunLocked) {
      box.style.background = 'rgba(48, 213, 168, 0.09)';
      box.style.borderColor = 'rgba(48, 213, 168, 0.35)';
      vh.textContent = 'Verdict: Ignores the Sun — True Underground Fault';
      vd.textContent = `Events scatter across day and night (solar pull ${(n.rayleigh_r * 100).toFixed(0)}%), proving an underground crack independent of surface heating.`;
    } else {
      box.style.background = 'rgba(182, 138, 249, 0.11)';
      box.style.borderColor = 'rgba(182, 138, 249, 0.38)';
      vh.textContent = `Verdict: Locked to the Sun (${humanClock(n.mean_lmst)} ± ${n.spread_min.toFixed(0)} min)`;
      vd.textContent = `All ${n.count} occurrences cluster tightly at the same Martian hour (solar pull ${(n.rayleigh_r * 100).toFixed(0)}%), proving sunlight or evening cooling triggered it.`;
    }
  }

  // =========================================================================
  // ACT 3: SPACIOUS 3D MARS GLOBE & THREE INTERNAL SENSOR SPRINGS
  // =========================================================================
  let gl = null, glProg = null, glLocs = {};
  const CAM_DIST = 2.55;
  const FOV = 1.34;

  function initGlobeWebGL() {
    const canvas = el('gl-mars');
    gl = canvas.getContext('webgl2', { antialias: true, alpha: true });
    if (!gl) return;

    const vs = `#version 300 es
      in vec2 a_pos;
      out vec2 v_uv;
      void main() { v_uv = a_pos; gl_Position = vec4(a_pos, 0.0, 1.0); }`;

    const fs = `#version 300 es
      precision highp float;
      in vec2 v_uv;
      out vec4 outColor;
      uniform vec2 u_res;
      uniform float u_rotX;
      uniform float u_rotY;

      float hash(vec3 p) {
        p = fract(p * 0.3183099 + 0.1); p *= 17.0;
        return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
      }
      float noise(vec3 x) {
        vec3 i = floor(x), f = fract(x);
        f = f * f * (3.0 - 2.0 * f);
        return mix(
          mix(mix(hash(i), hash(i + vec3(1,0,0)), f.x),
              mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
          mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x),
              mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z);
      }
      float fbm(vec3 p) {
        float v = 0.0, a = 0.5;
        for (int i = 0; i < 5; i++) { v += a * noise(p); p *= 2.05; a *= 0.5; }
        return v;
      }
      vec3 invRot(vec3 v) {
        float cx = cos(u_rotX), sx = sin(u_rotX);
        float y1 = v.y * cx + v.z * sx;
        float z1 = -v.y * sx + v.z * cx;
        float cy = cos(u_rotY), sy = sin(u_rotY);
        return vec3(v.x * cy - z1 * sy, y1, v.x * sy + z1 * cy);
      }
      void main() {
        float aspect = u_res.x / max(1.0, u_res.y);
        vec2 uv = vec2(v_uv.x * aspect, v_uv.y);
        vec3 ro = vec3(0.0, 0.0, ${CAM_DIST.toFixed(2)});
        vec3 rd = normalize(vec3(uv, -${FOV.toFixed(2)}));
        float b = dot(ro, rd), c = dot(ro, ro) - 1.0, h = b * b - c;
        if (h < 0.0) {
          float rim = exp(-max(0.0, -h) * 24.0) * 0.26;
          outColor = vec4(vec3(0.68, 0.38, 0.24) * rim, rim);
          return;
        }
        float t = -b - sqrt(h);
        vec3 posW = ro + t * rd;
        vec3 nW = normalize(posW);
        vec3 pM = normalize(invRot(nW));
        float lat = asin(clamp(pM.y, -1.0, 1.0));
        float lon = atan(pM.x, pM.z);
        if (lon < 0.0) lon += 6.2831853;

        float n1 = fbm(pM * 3.5);
        float n2 = fbm(pM * 11.5);
        float dichotomy = smoothstep(-0.18, 0.22, sin(lat) + 0.16 * cos(lon - 2.4) + 0.14 * n1);
        float elysium = exp(-pow((lat - 0.436) / 0.17, 2.0) - pow((lon - 2.565) / 0.20, 2.0));
        float cerberus = exp(-pow((lat - 0.165) / 0.042, 2.0) - pow((lon - 2.79) / 0.22, 2.0));

        vec3 col = mix(vec3(0.54, 0.28, 0.18), vec3(0.34, 0.21, 0.16), dichotomy);
        col = mix(col, vec3(0.68, 0.40, 0.26), elysium * 0.72);
        col = mix(col, vec3(0.16, 0.11, 0.10), cerberus * 0.58);
        col *= (0.80 + 0.36 * n1 + 0.15 * n2);

        float gLat = abs(fract(lat / 0.261799 + 0.5) - 0.5);
        float gLon = abs(fract(lon / 0.261799 + 0.5) - 0.5);
        float grat = 1.0 - smoothstep(0.0, 0.014, min(gLat, gLon));
        col = mix(col, vec3(0.58, 0.72, 0.88), grat * 0.14);

        vec3 lightDir = normalize(vec3(-0.38, 0.46, 0.80));
        float diff = max(0.18, dot(nW, lightDir));
        float fres = pow(1.0 - max(0.0, dot(nW, -rd)), 3.0);
        vec3 finalCol = col * diff + vec3(0.75, 0.45, 0.30) * fres * 0.26;
        outColor = vec4(pow(max(finalCol, vec3(0.0)), vec3(0.92)), 1.0);
      }`;

    const compile = (tp, src) => {
      const sh = gl.createShader(tp); gl.shaderSource(sh, src); gl.compileShader(sh); return sh;
    };
    glProg = gl.createProgram();
    gl.attachShader(glProg, compile(gl.VERTEX_SHADER, vs));
    gl.attachShader(glProg, compile(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(glProg);

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
    const posLoc = gl.getAttribLocation(glProg, 'a_pos');
    gl.enableVertexAttribArray(posLoc);
    gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);

    glLocs = {
      res: gl.getUniformLocation(glProg, 'u_res'),
      rotX: gl.getUniformLocation(glProg, 'u_rotX'),
      rotY: gl.getUniformLocation(glProg, 'u_rotY')
    };
  }

  function latLonToVec3(latDeg, lonDeg, r = 1.004) {
    const la = latDeg * DEG;
    const lo = ((lonDeg % 360) + 360) % 360 * DEG;
    const cl = Math.cos(la);
    return [r * cl * Math.sin(lo), r * Math.sin(la), r * cl * Math.cos(lo)];
  }

  function projectGlobe(p, w, h) {
    const cy = Math.cos(rotY), sy = Math.sin(rotY);
    const x1 = p[0] * cy + p[2] * sy;
    const z1 = -p[0] * sy + p[2] * cy;
    const cx = Math.cos(rotX), sx = Math.sin(rotX);
    const y2 = p[1] * cx - z1 * sx;
    const z2 = p[1] * sx + z1 * cx;
    const dz = CAM_DIST - z2;
    const aspect = w / Math.max(1, h);
    return {
      x: (((x1 * FOV / dz) / aspect) * 0.5 + 0.5) * w,
      y: (-(y2 * FOV / dz) * 0.5 + 0.5) * h,
      z: z2
    };
  }

  function strokeArcOnMars(ctx, distDeg, az0, az1, step, w, h) {
    ctx.beginPath();
    let pen = false;
    for (let az = az0; az <= az1 + 0.01; az += step) {
      const [la, lo] = geodesicFromInsight(distDeg, az);
      const s = projectGlobe(latLonToVec3(la, lo, 1.006), w, h);
      if (s.z > 0.05) {
        if (!pen) { ctx.moveTo(s.x, s.y); pen = true; } else ctx.lineTo(s.x, s.y);
      } else pen = false;
    }
    ctx.stroke();
  }

  function updateGlobeNarrativeAndSprings() {
    const tag = el('gstory-tag');
    const title = el('gstory-title');
    const body = el('gstory-body');
    const spTitle = el('spring-box-title');
    const spSub = el('spring-box-sub');
    const spNav = el('spring-case-nav');

    const gc = GLITCH_CASES[selectedGlitchIdx] || GLITCH_CASES[0];
    const n = getActiveNest();

    if (globeMode === 'glitch' && gc) {
      tag.style.background = 'rgba(244, 102, 123, 0.16)';
      tag.style.color = PALETTE.coral;
      tag.textContent = 'INSTRUMENT DISCOVERY · 66 PUBLISHED EVENTS';
      title.textContent = `Inside NASA event ${gc.sol_id}: one cold spring swung the compass by ${gc.shift.toFixed(0)}°`;
      body.innerHTML = `Instead of vertical and horizontal pendulums, the Mars sensor uses <strong>three identical tilted springs</strong> pointing Northeast (15°), Southeast (135°), and West (255°). During <strong>${gc.sol_id}</strong>, one spring popped alone with <strong>${(gc.share * 100).toFixed(0)}% of the energy</strong>—yanking the apparent compass direction from <strong>${gc.repaired_baz.toFixed(0)}° (green)</strong> to <strong>${gc.naive_baz.toFixed(0)}° (red)</strong>.`;
      spTitle.textContent = `Raw Sensor Springs During NASA Event ${gc.sol_id}`;
      spSub.textContent = 'Notice how two springs stay quiet while one spring jumps sharply by itself—faking a ground lurch:';
      spNav.hidden = false;
      el('glitch-case-label').textContent = `${gc.sol_id} (${selectedGlitchIdx + 1}/${GLITCH_CASES.length})`;
    } else if (globeMode === 'surface') {
      tag.style.background = 'rgba(76, 200, 242, 0.16)';
      tag.style.color = PALETTE.cyan;
      tag.textContent = 'NEARBY PLAINS · 10 TO 180 KM AROUND LANDER';
      title.textContent = '38 midday whirlwind corridors & 31 sunset boulder clocks around Elysium Planitia';
      body.innerHTML = `Close to the lander, midday dust devils tilt the soil along recurring wind tracks while nearby boulders crack each evening as temperatures plunge. Unlike internal sensor glitches, these surface shakes <strong>move all three sensor springs together</strong>.`;
      spTitle.textContent = 'Three-Spring Check: Balanced Ground Motion';
      spSub.textContent = 'All three internal springs move together, proving the ground outside the lander actually tilted:';
      spNav.hidden = true;
    } else {
      tag.style.background = 'rgba(245, 165, 56, 0.16)';
      tag.style.color = PALETTE.gold;
      tag.textContent = 'SINGLE-STATION TRIANGULATION';
      const distKm = n ? Math.round(n.distance_km) : 164;
      const delayS = n ? Math.round(n.sp_delay_sec) : 32;
      title.textContent = `Selected source ring: ~${distKm} km from lander (${delayS}s gap between waves)`;
      body.innerHTML = `Each dashed circle marks the distance ring around InSight set by the time lag between arrival waves. The bright gold arc marks the <strong>compass bearing (±${n ? Math.round(n.baz_unc_deg) : 20}°)</strong> measured from 3D ground motion.`;
      spTitle.textContent = 'Three-Spring Check: Real Rolling Ground Wave';
      spSub.textContent = 'All three internal sensor springs oscillate in dispersed waves—no single-spring cold pop:';
      spNav.hidden = true;
    }

    drawSpringsCanvas();
  }

  function drawSpringsCanvas() {
    const [ctx, w, h] = fitCanvas(el('cv-springs'));
    const padL = 132, padR = 12;
    const wp = Math.max(40, w - padL - padR);
    const gc = GLITCH_CASES[selectedGlitchIdx] || GLITCH_CASES[0];
    const n = getActiveNest();

    let rows = [];
    if (globeMode === 'glitch' && gc) {
      rows = [
        { name: 'Spring 1 (SE 135°)', status: gc.axis === '02.BHU' ? `${(gc.share * 100).toFixed(0)}% COLD POP` : 'Quiet', arr: gc.u, col: gc.axis === '02.BHU' ? PALETTE.coral : '#6f859d' },
        { name: 'Spring 2 (NE  15°)', status: gc.axis === '02.BHV' ? `${(gc.share * 100).toFixed(0)}% COLD POP` : 'Quiet', arr: gc.v, col: gc.axis === '02.BHV' ? PALETTE.coral : '#6f859d' },
        { name: 'Spring 3 (W  255°)', status: gc.axis === '02.BHW' ? `${(gc.share * 100).toFixed(0)}% COLD POP` : 'Quiet', arr: gc.w, col: gc.axis === '02.BHW' ? PALETTE.coral : '#6f859d' }
      ];
    } else if (n) {
      rows = [
        { name: 'Spring 1 (SE 135°)', status: 'Moving together', arr: n.stack_u, col: PALETTE.emerald },
        { name: 'Spring 2 (NE  15°)', status: 'Moving together', arr: n.stack_v, col: PALETTE.emerald },
        { name: 'Spring 3 (W  255°)', status: 'Moving together', arr: n.stack_w, col: PALETTE.emerald }
      ];
    }

    const rH = h / Math.max(1, rows.length);
    rows.forEach((r, idx) => {
      const ym = (idx + 0.5) * rH;
      ctx.strokeStyle = 'rgba(164, 188, 214, 0.08)';
      ctx.beginPath(); ctx.moveTo(padL, ym); ctx.lineTo(padL + wp, ym); ctx.stroke();

      ctx.font = '600 11px "Space Grotesk", sans-serif';
      ctx.fillStyle = '#e5edf6';
      ctx.fillText(r.name, 6, ym - 4);
      ctx.font = '500 10px "Space Grotesk", sans-serif';
      ctx.fillStyle = r.col;
      ctx.fillText(r.status, 6, ym + 10);

      drawTrace(ctx, r.arr, padL, ym, wp, rH * 0.38, r.col, 1.45);
    });
  }

  function drawGlobeFrame() {
    const glCv = el('gl-mars');
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const gw = Math.max(10, glCv.clientWidth);
    const gh = Math.max(10, glCv.clientHeight);

    if (targetCam && !draggingGlobe) {
      rotY += (targetCam[0] - rotY) * 0.1;
      rotX += (targetCam[1] - rotX) * 0.1;
      if (Math.hypot(targetCam[0] - rotY, targetCam[1] - rotX) < 0.002) targetCam = null;
    }

    if (gl && glProg) {
      if (glCv.width !== Math.round(gw * dpr) || glCv.height !== Math.round(gh * dpr)) {
        glCv.width = Math.round(gw * dpr);
        glCv.height = Math.round(gh * dpr);
      }
      gl.viewport(0, 0, glCv.width, glCv.height);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.useProgram(glProg);
      gl.uniform2f(glLocs.res, glCv.width, glCv.height);
      gl.uniform1f(glLocs.rotX, rotX);
      gl.uniform1f(glLocs.rotY, rotY);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    const [ctx, w, h] = fitCanvas(el('cv-globe-overlay'));
    ctx.font = '600 10.5px "Space Grotesk", sans-serif';

    const landmarks = [
      [25.0, 147.2, 'Elysium Mons Volcano'],
      [9.2, 160.5, 'Cerberus Fossae Rift'],
      [-9.0, 142.0, 'Southern Highlands']
    ];
    for (const [la, lo, lbl] of landmarks) {
      const s = projectGlobe(latLonToVec3(la, lo, 1.006), w, h);
      if (s.z > 0.15) {
        ctx.fillStyle = 'rgba(235, 242, 250, 0.52)';
        ctx.fillText(lbl, s.x + 4, s.y);
      }
    }

    if (globeMode === 'glitch') {
      const gc = GLITCH_CASES[selectedGlitchIdx] || GLITCH_CASES[0];
      const legs = [
        [15.0, 'Spring 2 (NE 15°)'],
        [135.1, 'Spring 1 (SE 135°)'],
        [255.0, 'Spring 3 (W 255°)']
      ];
      ctx.save();
      ctx.setLineDash([4, 4]);
      for (const [az, lbl] of legs) {
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.30)';
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        let pen = false;
        for (let d = 0; d <= 37; d += 3) {
          const [la, lo] = geodesicFromInsight(d, az);
          const s = projectGlobe(latLonToVec3(la, lo, 1.007), w, h);
          if (s.z > 0.05) { if (!pen) { ctx.moveTo(s.x, s.y); pen = true; } else ctx.lineTo(s.x, s.y); }
        }
        ctx.stroke();
        const [ela, elo] = geodesicFromInsight(39, az);
        const es = projectGlobe(latLonToVec3(ela, elo, 1.007), w, h);
        if (es.z > 0.08) {
          ctx.fillStyle = 'rgba(255, 255, 255, 0.65)';
          ctx.textAlign = az > 180 ? 'right' : 'left';
          ctx.fillText(lbl, es.x + (az > 180 ? -5 : 5), es.y - 4);
        }
      }
      ctx.setLineDash([]);

      if (gc) {
        for (const [az, col, lbl, dMax] of [
          [gc.naive_baz, PALETTE.coral, `Fooled Compass (${gc.naive_baz.toFixed(0)}°)`, 28],
          [gc.repaired_baz, PALETTE.emerald, `Repaired Direction (${gc.repaired_baz.toFixed(0)}°)`, 25]
        ]) {
          ctx.strokeStyle = col;
          ctx.lineWidth = 2.8;
          ctx.beginPath();
          let pen = false;
          for (let d = 0; d <= dMax; d += 2) {
            const [la, lo] = geodesicFromInsight(d, az);
            const s = projectGlobe(latLonToVec3(la, lo, 1.009), w, h);
            if (s.z > 0.05) { if (!pen) { ctx.moveTo(s.x, s.y); pen = true; } else ctx.lineTo(s.x, s.y); }
          }
          ctx.stroke();
          const [tla, tlo] = geodesicFromInsight(dMax + 1.5, az);
          const ts = projectGlobe(latLonToVec3(tla, tlo, 1.009), w, h);
          if (ts.z > 0.06) {
            ctx.fillStyle = col;
            ctx.font = '600 11.5px "Space Grotesk", sans-serif';
            ctx.textAlign = az > 180 ? 'right' : 'left';
            ctx.fillText(lbl, ts.x + (az > 180 ? -5 : 5), ts.y + 10);
          }
        }
      }
      ctx.textAlign = 'left';
      ctx.restore();
    } else if (globeMode === 'surface') {
      const pool = [...FROST_FAMILIES.slice(0, 16), ...VORTEX_FAMILIES.slice(0, 22)];
      for (const n of pool) {
        const col = n.discovery_class === 'd03_frost_clock' ? PALETTE.cyan : PALETTE.warmVortex;
        const dDeg = Math.max(1.5, Math.min(14.0, (n.distance_deg || 2.0) * 2.2));
        const [la, lo] = geodesicFromInsight(dDeg, n.baz_deg || 90);
        const s = projectGlobe(latLonToVec3(la, lo, 1.008), w, h);
        if (s.z > 0.06) {
          ctx.beginPath();
          ctx.arc(s.x, s.y, 3.6, 0, Math.PI * 2);
          ctx.fillStyle = col;
          ctx.fill();
        }
      }
    } else {
      const activeNest = getActiveNest();
      for (const n of QUAKE_FAMILIES) {
        const isSel = activeNest && n.id === activeNest.id;
        const dDeg = Math.max(2.6, Math.min(60.0, n.distance_deg || 4.0));
        const unc = n.baz_unc_deg || 18;
        ctx.strokeStyle = PALETTE.gold;
        ctx.globalAlpha = isSel ? 0.95 : 0.28;
        ctx.lineWidth = isSel ? 3.2 : 1.5;
        strokeArcOnMars(ctx, dDeg, n.baz_deg - unc, n.baz_deg + unc, 2, w, h);
      }
      ctx.globalAlpha = 1.0;

      if (activeNest) {
        const dDeg = Math.max(2.6, Math.min(60.0, activeNest.distance_deg || 4.0));
        const col = activeNest.discovery_class === 'd02_solar_mqs' ? PALETTE.violet : PALETTE.gold;
        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = 'rgba(241, 245, 249, 0.40)';
        ctx.lineWidth = 1.2;
        strokeArcOnMars(ctx, dDeg, 0, 360, 4, w, h);
        ctx.setLineDash([]);

        const unc = activeNest.baz_unc_deg || 18;
        ctx.strokeStyle = col;
        ctx.lineWidth = 3.4;
        strokeArcOnMars(ctx, dDeg, activeNest.baz_deg - unc, activeNest.baz_deg + unc, 2, w, h);

        const [cla, clo] = geodesicFromInsight(dDeg, activeNest.baz_deg);
        const cs = projectGlobe(latLonToVec3(cla, clo, 1.009), w, h);
        if (cs.z > 0.05) {
          ctx.beginPath();
          ctx.arc(cs.x, cs.y, 5, 0, Math.PI * 2);
          ctx.fillStyle = '#ffffff';
          ctx.fill();
          ctx.lineWidth = 2.2;
          ctx.strokeStyle = col;
          ctx.stroke();
        }
        ctx.restore();
      }
    }

    // InSight Lander Marker
    const pIn = projectGlobe(latLonToVec3(INSIGHT_LAT, INSIGHT_LON, 1.01), w, h);
    if (pIn.z > 0.05) {
      ctx.fillStyle = PALETTE.emerald;
      ctx.beginPath();
      ctx.moveTo(pIn.x, pIn.y - 6.5);
      ctx.lineTo(pIn.x - 6, pIn.y + 5);
      ctx.lineTo(pIn.x + 6, pIn.y + 5);
      ctx.closePath();
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.font = '700 11px "Space Grotesk", sans-serif';
      ctx.fillText('InSight Lander', pIn.x + 9, pIn.y + 4);
    }
  }

  // =========================================================================
  // ACT 4: MINI SPIKE-VS-WAVE GUARDRAIL VISUAL & RESEARCHER DRAWER
  // =========================================================================
  function drawRejectComparison() {
    const cv = el('cv-reject-compare');
    if (!cv) return;
    const [ctx, w, h] = fitCanvas(cv);
    const padL = 114, padR = 10;
    const wp = Math.max(30, w - padL - padR);

    const realWave = (PRESETS.quake_day_night && PRESETS.quake_day_night.stack_z) || [];
    const spikeWave = (DATA.rejected_artifacts && DATA.rejected_artifacts[0] && DATA.rejected_artifacts[0].wave) || [];

    ctx.font = '600 10.5px "Space Grotesk", sans-serif';
    ctx.fillStyle = PALETTE.emerald;
    ctx.fillText('Kept: Quake wave', 8, h * 0.28 + 3);
    drawTrace(ctx, realWave, padL, h * 0.28, wp, h * 0.19, PALETTE.emerald, 1.5);

    ctx.strokeStyle = 'rgba(164, 188, 214, 0.12)';
    ctx.beginPath(); ctx.moveTo(6, h * 0.52); ctx.lineTo(w - 6, h * 0.52); ctx.stroke();

    ctx.fillStyle = PALETTE.coral;
    ctx.fillText('Thrown out: Pop', 8, h * 0.76 + 3);
    drawTrace(ctx, spikeWave, padL, h * 0.76, wp, h * 0.21, PALETTE.coral, 1.5);
  }

  function populateResearchDrawer() {
    const tbody = el('drawer-tbody');
    if (!tbody) return;
    const active = getActiveNest();
    tbody.innerHTML = NESTS.map(n => {
      const kind = n.discovery_class === 'd01_daytime_quake' ? 'Underground fault (day & night)'
        : n.discovery_class === 'd02_solar_mqs' ? '6:00 PM sunset impostor'
        : n.discovery_class === 'd03_frost_clock' ? 'Sunset cracking rock'
        : 'Midday dust-devil whirlwind';
      const nasa = n.mqs_ids && n.mqs_ids.length ? n.mqs_ids.slice(0, 3).join(', ') : 'Uncataloged';
      return `
        <tr data-id="${n.id}" class="${active && active.id === n.id ? 'is-sel' : ''}">
          <td class="mono">#${n.id}</td>
          <td>${kind}</td>
          <td class="mono">${n.count} (${n.daytime_count} in daytime)</td>
          <td class="mono">${humanClock(n.mean_lmst)}</td>
          <td class="mono">${n.dominant_hz.toFixed(2)} Hz · ${Math.round(n.sp_delay_sec)}s delay</td>
          <td class="mono">${nasa}</td>
          <td class="mono" style="color:#30d5a8">${n.snr_gain.toFixed(1)}× clearer</td>
        </tr>`;
    }).join('');

    tbody.querySelectorAll('tr').forEach(tr => {
      tr.addEventListener('click', () => {
        const id = parseInt(tr.dataset.id, 10);
        selectNest(id, true);
        el('act-proof').scrollIntoView({ behavior: 'smooth', block: 'start' });
      });
    });
  }

  // =========================================================================
  // AUDIO SYNTHESIS (AUDIFIED 60× INTO HUMAN HEARING)
  // =========================================================================
  function playAudio(mode) {
    const n = getActiveNest();
    if (!n) return;
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === 'suspended') audioCtx.resume();
    if (activeAudioSrc) {
      try { activeAudioSrc.stop(); } catch (_) {}
      activeAudioSrc = null;
    }

    const arr = mode === 'raw' ? (n.audio_single || n.raw_wave) : (n.audio_stack || n.stack_z);
    if (!arr || !arr.length) return;

    const sr = 22050, dur = 2.6, total = Math.floor(sr * dur);
    const buf = audioCtx.createBuffer(1, total, sr);
    const ch = buf.getChannelData(0);
    const pitch = 78 + n.dominant_hz * 24;

    for (let i = 0; i < total; i++) {
      const t = i / sr;
      const u = (i / total) * (arr.length - 1);
      const idx = Math.floor(u), f = u - idx;
      const env = arr[idx] * (1 - f) + arr[Math.min(arr.length - 1, idx + 1)] * f;
      const windHiss = mode === 'raw' ? (Math.random() * 2 - 1) * 0.23 : (Math.random() * 2 - 1) * 0.012;
      const fade = Math.min(1, t / 0.06) * Math.min(1, (dur - t) / 0.12);
      ch[i] = Math.max(-0.95, Math.min(0.95, (env * 0.82 * Math.sin(2 * Math.PI * pitch * t) + env * 0.32 + windHiss) * fade));
    }

    const src = audioCtx.createBufferSource();
    src.buffer = buf;
    src.connect(audioCtx.destination);
    const btns = ['btn-play-raw', 'btn-play-stack', 'nav-play-clean'];
    btns.forEach(id => el(id) && el(id).classList.remove('is-playing'));
    const activeBtn = el(mode === 'raw' ? 'btn-play-raw' : 'btn-play-stack');
    if (activeBtn) activeBtn.classList.add('is-playing');
    if (mode !== 'raw' && el('nav-play-clean')) el('nav-play-clean').classList.add('is-playing');
    src.onended = () => btns.forEach(id => el(id) && el(id).classList.remove('is-playing'));
    src.start();
    activeAudioSrc = src;
  }

  function flyGlobeTo(latDeg, lonDeg) {
    const lo = ((lonDeg % 360) + 360) % 360;
    const wantY = -lo * DEG;
    const diff = Math.atan2(Math.sin(wantY - rotY), Math.cos(wantY - rotY));
    targetCam = [rotY + diff, Math.max(-0.85, Math.min(0.85, latDeg * DEG * 0.6))];
  }

  function selectNest(id, fly = true) {
    const n = NESTS.find(x => x.id === id);
    if (!n) return;
    selectedNestId = n.id;
    if (fly) flyGlobeTo(n.epicLat, n.epicLon);
    drawMatrix();
    updateProofSection();
    updateGlobeNarrativeAndSprings();
    populateResearchDrawer();
  }

  // =========================================================================
  // INTERACTION WIRING
  // =========================================================================
  function wireInteractions() {
    // 3 Main Discovery Cards
    document.querySelectorAll('.dcard').forEach(card => {
      card.addEventListener('click', () => {
        activeStory = card.dataset.story;
        showOurDiscoveries = true;
        el('btn-show-nasa-only').classList.remove('is-active');
        el('btn-show-with-ours').classList.add('is-active');
        document.querySelectorAll('.dcard').forEach(c => {
          c.classList.toggle('is-active', c === card);
          c.setAttribute('aria-selected', String(c === card));
        });

        if (activeStory === 'spring_trap') {
          globeMode = 'glitch';
          document.querySelectorAll('.gmode-btn').forEach(b => b.classList.toggle('is-active', b.dataset.gmode === 'glitch'));
          updateGlobeNarrativeAndSprings();
          drawMatrix();
          el('act-globe').scrollIntoView({ behavior: 'smooth', block: 'start' });
          return;
        }
        const presetKey = activeStory === 'noon_quakes' ? 'quake_day_night' : 'boulder_year';
        document.querySelectorAll('.preset-pill').forEach(p => p.classList.toggle('is-active', p.dataset.preset === presetKey));
        if (PRESETS[presetKey]) selectNest(PRESETS[presetKey].id, true);
        else drawMatrix();
      });
    });

    // Before vs After buttons
    el('btn-show-nasa-only').addEventListener('click', () => {
      showOurDiscoveries = false;
      el('btn-show-nasa-only').classList.add('is-active');
      el('btn-show-with-ours').classList.remove('is-active');
      drawMatrix();
    });
    el('btn-show-with-ours').addEventListener('click', () => {
      showOurDiscoveries = true;
      el('btn-show-with-ours').classList.add('is-active');
      el('btn-show-nasa-only').classList.remove('is-active');
      drawMatrix();
    });

    // Act 2 Preset Example Pills
    document.querySelectorAll('.preset-pill').forEach(pill => {
      pill.addEventListener('click', () => {
        document.querySelectorAll('.preset-pill').forEach(p => p.classList.toggle('is-active', p === pill));
        const target = PRESETS[pill.dataset.preset];
        if (target) selectNest(target.id, true);
      });
    });

    // Act 3 Globe Mode Buttons
    document.querySelectorAll('.gmode-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        globeMode = btn.dataset.gmode;
        document.querySelectorAll('.gmode-btn').forEach(b => b.classList.toggle('is-active', b === btn));
        flyGlobeTo(INSIGHT_LAT + 4, INSIGHT_LON + 10);
        updateGlobeNarrativeAndSprings();
      });
    });

    el('btn-prev-glitch').addEventListener('click', () => {
      if (!GLITCH_CASES.length) return;
      selectedGlitchIdx = (selectedGlitchIdx - 1 + GLITCH_CASES.length) % GLITCH_CASES.length;
      updateGlobeNarrativeAndSprings();
    });
    el('btn-next-glitch').addEventListener('click', () => {
      if (!GLITCH_CASES.length) return;
      selectedGlitchIdx = (selectedGlitchIdx + 1) % GLITCH_CASES.length;
      updateGlobeNarrativeAndSprings();
    });

    // Audio buttons
    el('btn-play-raw').addEventListener('click', () => playAudio('raw'));
    el('btn-play-stack').addEventListener('click', () => playAudio('stack'));
    el('nav-play-clean').addEventListener('click', () => playAudio('stack'));

    // Matrix hover & click
    const mCv = el('cv-matrix');
    const tip = el('matrix-tooltip');
    const hitAt = (cx, cy) => {
      const r = mCv.getBoundingClientRect();
      const x = cx - r.left, y = cy - r.top;
      let best = null, bestD = 1e9;
      for (const h of matrixHits) {
        const d = Math.hypot(x - h.x, y - h.y);
        if (d <= h.r && d < bestD) { bestD = d; best = h; }
      }
      return { hit: best, x, y, w: r.width, h: r.height };
    };

    mCv.addEventListener('pointermove', e => {
      const { hit, x, y, w, h } = hitAt(e.clientX, e.clientY);
      if (hit) {
        mCv.style.cursor = 'pointer';
        tip.hidden = false;
        tip.innerHTML = `<strong>${hit.title}</strong><br><span style="color:#a9bcd0">${hit.detail}</span>`;
        tip.style.left = `${Math.min(w - 290, Math.max(10, x + 14))}px`;
        tip.style.top = `${Math.min(h - 62, Math.max(10, y - 18))}px`;
      } else {
        mCv.style.cursor = 'crosshair';
        tip.hidden = true;
      }
    });
    mCv.addEventListener('pointerleave', () => { tip.hidden = true; });
    mCv.addEventListener('click', e => {
      const { hit } = hitAt(e.clientX, e.clientY);
      if (hit && hit.nestId) {
        document.querySelectorAll('.preset-pill').forEach(p => p.classList.remove('is-active'));
        selectNest(hit.nestId, true);
      }
    });

    // 3D Globe drag rotation
    const gStage = el('globe-stage');
    gStage.addEventListener('pointerdown', e => {
      draggingGlobe = true;
      targetCam = null;
      lastPtr = [e.clientX, e.clientY];
      gStage.classList.add('dragging');
      gStage.setPointerCapture(e.pointerId);
    });
    gStage.addEventListener('pointermove', e => {
      if (!draggingGlobe) return;
      const dx = e.clientX - lastPtr[0], dy = e.clientY - lastPtr[1];
      lastPtr = [e.clientX, e.clientY];
      rotY += dx * 0.007;
      rotX = Math.max(-1.2, Math.min(1.2, rotX + dy * 0.007));
    });
    gStage.addEventListener('pointerup', () => {
      draggingGlobe = false;
      gStage.classList.remove('dragging');
    });

    window.addEventListener('resize', () => {
      drawMatrix();
      updateProofSection();
      updateGlobeNarrativeAndSprings();
      drawRejectComparison();
    });
  }

  // Boot Story
  initGlobeWebGL();
  wireInteractions();
  drawMatrix();
  updateProofSection();
  updateGlobeNarrativeAndSprings();
  drawRejectComparison();
  populateResearchDrawer();

  function animate() {
    drawGlobeFrame();
    requestAnimationFrame(animate);
  }
  requestAnimationFrame(animate);
})();
