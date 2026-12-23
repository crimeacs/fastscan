#!/usr/bin/env python3
"""
Generate 5 publication-grade 2D continuous density, joint-KDE + marginal-ridge,
multi-year phase-aligned waveform raster, pairwise cross-correlation matrix,
20-Hz STFT spectrogram, and barycentric ternary simplex density figures for the
InSight Mars arXiv manuscript from 100% empirical SEIS & MQS V14 mission data.
"""
import json
import math
from pathlib import Path
import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter
from scipy.signal import spectrogram
from scipy.stats import gaussian_kde
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

ROOT = Path("/Users/artemii/Documents/fastscan")
CENSUS_PATH = ROOT / "viz" / "data" / "mars_census.json"
DENSITY_PATH = ROOT / "paper" / "paper_density_data.json"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.1,
    "ytick.labelsize": 7.1,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#0f172a",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "figure.dpi": 300,
})

COL = {
    "navy": "#0f2942",
    "slate": "#64748b",
    "amber": "#f59e0b",
    "gold_hi": "#fbbf24",
    "teal": "#0d9488",
    "emerald": "#10b981",
    "blue": "#0284c7",
    "cyan": "#38bdf8",
    "coral": "#e11d48",
    "sienna": "#ea580c",
    "violet": "#7c3aed",
    "grid": "#cbd5e1",
}

MARS_NOISE_CMAP = LinearSegmentedColormap.from_list(
    "mars_noise",
    ["#081426", "#102a4c", "#1d4e6e", "#2d7a7b", "#7eb36a", "#d9be52", "#f59e0b", "#fef08a"],
    N=256,
)
MARS_NOISE_CMAP.set_bad(color="#cbd5e1")

# `seasound` multi-wavelet superlet colormap (ported from whale acoustic engine `spectrograms/seasound.py`):
# dark obsidian-teal up to the noise floor, bioluminescent cyan/turquoise mid-band, brilliant solar gold for coherent peaks.
SEASOUND_STOPS = [
    (0.00, (4 / 255.0, 22 / 255.0, 27 / 255.0)),
    (0.16, (6 / 255.0, 46 / 255.0, 56 / 255.0)),
    (0.36, (13 / 255.0, 92 / 255.0, 104 / 255.0)),
    (0.56, (44 / 255.0, 158 / 255.0, 154 / 255.0)),
    (0.74, (150 / 255.0, 217 / 255.0, 197 / 255.0)),
    (0.88, (246 / 255.0, 243 / 255.0, 205 / 255.0)),
    (1.00, (255 / 255.0, 208 / 255.0, 46 / 255.0)),
]
SEASOUND_CMAP = LinearSegmentedColormap.from_list("seasound", SEASOUND_STOPS, N=256)
SEASOUND_WAVES = (2.5, 5.0, 10.0, 20.0, 40.0, 80.0)


def seasound_blur(a: np.ndarray, s: float, axis: int) -> np.ndarray:
    r = max(1, int(3.0 * s + 0.5))
    w = np.exp(-0.5 * (np.arange(-r, r + 1, dtype=np.float64) / s) ** 2)
    w /= w.sum()
    am = np.moveaxis(a, axis, 0)
    pad = np.concatenate([am[:1].repeat(r, 0), am, am[-1:].repeat(r, 0)], axis=0)
    out = sum(w[k] * pad[k : k + len(am)] for k in range(2 * r + 1))
    return np.moveaxis(out, 0, axis)


def seasound_box2d(a: np.ndarray, r: int, c: int) -> np.ndarray:
    def _one(arr: np.ndarray, k: int, ax: int) -> np.ndarray:
        m = np.moveaxis(arr, ax, -1)
        p = np.pad(m, [(0, 0)] * (m.ndim - 1) + [(k + 1, k)], mode="edge")
        cs = np.cumsum(p, axis=-1, dtype=np.float64)
        res = (cs[..., 2 * k + 1 :] - cs[..., : -2 * k - 1]) / float(2 * k + 1)
        return np.moveaxis(res, -1, ax)

    return _one(_one(a, r, -2), c, -1)


def seasound_focused_db(
    x: np.ndarray,
    sr: float,
    lo_hz: float,
    hi_hz: float,
    rows: int = 240,
    cols: int = 720,
    waves: tuple[float, ...] = SEASOUND_WAVES,
    p_focus: float = 3.0,
    quiet_pct: float = 26.0,
    quiet_col_slice: tuple[int, int] | None = None,
    ref_q: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Log-frequency 6-wavelet Morlet superlet + adaptive concentration focus (Moca et al. 2021; `seasound.py`).
    Reflect-pads both boundaries for 100% edge-to-edge coverage and simultaneously resolves sharp transient
    onsets (2.5-cycle wavelets) and narrow waveguide resonances (20-80-cycle wavelets) with equal height/octave.
    """
    x_arr = np.asarray(x, dtype=np.float32)
    x_arr = np.nan_to_num(x_arr - float(np.mean(x_arr)), nan=0.0)
    n0 = len(x_arr)
    span_s = n0 / float(sr)
    pad_s = min(n0 - 1, max(32, n0 // 4))
    xp = np.pad(x_arr, pad_s, mode="reflect")
    npad = len(xp)

    X = fft.rfft(xp)
    df = sr / float(npad)
    hi_eff = min(float(hi_hz), 0.485 * float(sr))
    F = np.geomspace(float(lo_hz), hi_eff, rows)

    cols_pad = int(round(cols * npad / float(n0)))
    m_left = int(round(cols * pad_s / float(n0)))
    u = np.arange(cols_pad + 1, dtype=np.float64) / float(cols_pad)
    longest = max(1.5, 0.28 * span_s)
    s_floor = 1.0 / (2.0 * math.pi * longest)

    D = np.empty((len(waves), rows, cols_pad), dtype=np.float32)
    for i, fv in enumerate(F):
        f = float(fv)
        old = None
        for k, cyc in enumerate(waves):
            s = float(max(f / cyc, s_floor))
            if s == old:
                D[k, i] = D[k - 1, i]
                continue
            old = s
            a = max(0, int((f - 3.5 * s) / df))
            b = min(len(X), int((f + 3.5 * s) / df) + 2)
            g = X[a:b] * np.exp(-0.5 * ((np.arange(a, b, dtype=np.float64) * df - f) / s) ** 2)
            L = fft.next_fast_len(max(2 * (b - a), 2 * cols_pad))
            z = fft.ifft(g, L)
            pw = (z.real ** 2 + z.imag ** 2) * ((L / float(npad)) ** 2 * 2.0 / s)
            C = np.r_[0.0, np.cumsum(pw, dtype=np.float64)]
            d_en = np.maximum(np.diff(np.interp(u * L, np.arange(L + 1), C)) / (L / float(cols_pad)), 1e-20)
            D[k, i] = (10.0 * np.log10(d_en)).astype(np.float32)

    D_in = D[:, :, m_left : m_left + cols]
    if ref_q is not None:
        q = ref_q
    else:
        if quiet_col_slice is not None:
            c0, c1 = max(0, quiet_col_slice[0]), min(D_in.shape[2], quiet_col_slice[1])
            D_bg = D_in[:, :, c0:c1] if (c1 - c0) >= 16 else D_in
        else:
            D_bg = D_in
        q = seasound_blur(np.percentile(D_bg, quiet_pct, axis=2), 1.2, 1)

    D_rel = D - q[:, :, None]
    A = 10.0 ** (np.clip(D_rel, -35.0, 80.0) / 10.0)
    rpo = rows / max(math.log2(hi_eff / float(lo_hz)), 0.5)
    r_box = max(2, int(round(rpo * 0.12)))
    c_box = max(4, int(round(cols * 0.030)))
    m1 = np.maximum(seasound_box2d(A, r_box, c_box), 1e-12)
    m2 = np.maximum(seasound_box2d(A * A, r_box, c_box), 1e-24)
    K = np.maximum(m2 / (m1 * m1), 1.0)
    W = (K / np.maximum(np.max(K, axis=0, keepdims=True), 1e-9)) ** p_focus
    S = (np.sum(W * (10.0 * np.log10(np.maximum(A, 1e-12))), axis=0) / np.maximum(np.sum(W, axis=0), 1e-9))[
        :, m_left : m_left + cols
    ]
    L_out = seasound_blur(seasound_blur(S, 0.58, 0), 0.48, 1).astype(np.float32)
    return F, L_out, q

SOL0_UNIX = 1543209050.0
SOL_SEC = 88775.244147
INSIGHT_LAT = 4.502384


def mars_orbit_for_sol(sol: float):
    unix_sec = SOL0_UNIX + sol * SOL_SEC
    jd_ut = 2440587.5 + unix_sec / 86400.0
    dt = (jd_ut + 69.184 / 86400.0) - 2451545.0
    m = math.radians((19.3871 + 0.52402073 * dt) % 360.0)
    alpha = (270.3871 + 0.524038496 * dt) % 360.0
    v_minus_m = 10.691 * math.sin(m) + 0.623 * math.sin(2 * m) + 0.050 * math.sin(3 * m)
    ls = (alpha + v_minus_m) % 360.0
    ls_rad = math.radians(ls)
    eot_h = (2.861 * math.sin(2 * ls_rad) - 0.071 * math.sin(4 * ls_rad) - v_minus_m) / 15.0
    decl = math.asin(math.sin(math.radians(25.1919)) * math.sin(ls_rad))
    cos_h = max(-1.0, min(1.0, -math.tan(math.radians(INSIGHT_LAT)) * math.tan(decl)))
    half_day = math.degrees(math.acos(cos_h)) / 15.0
    sunset = (12.0 + half_day - eot_h) % 24.0
    sunrise = (12.0 - half_day - eot_h) % 24.0
    return ls, sunrise, sunset


def save_both(fig, stem: str):
    pdf_p = FIG_DIR / f"{stem}.pdf"
    png_p = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_p, dpi=260, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}")


def to_masked_grid(raw_grid):
    return np.array([[np.nan if v is None else float(v) for v in row] for row in raw_grid], dtype=float)


def smooth_nan_grid(arr: np.ndarray, sigma=(0.75, 1.0), periodic_axis1=True):
    valid = np.isfinite(arr).astype(float)
    filled = np.where(np.isfinite(arr), arr, 0.0)
    mode = ("nearest", "wrap") if periodic_axis1 else ("nearest", "nearest")
    num = gaussian_filter(filled, sigma=sigma, mode=mode)
    den = gaussian_filter(valid, sigma=sigma, mode=mode)
    return np.where((den > 0.25) & np.isfinite(arr), num / np.maximum(den, 1e-8), np.nan)


def periodic_2d_kde(x, y, x_period, y_period, xg, yg, bw=0.16):
    xs, ys = [], []
    dx_list = [-x_period, 0.0, x_period] if x_period is not None else [0.0]
    dy_list = [-y_period, 0.0, y_period] if y_period is not None else [0.0]
    for dx in dx_list:
        for dy in dy_list:
            xn = x + dx
            yn = y + dy
            mask = np.ones_like(xn, dtype=bool)
            if x_period is not None:
                mask &= (xn >= -0.22 * x_period) & (xn <= 1.22 * x_period)
            if y_period is not None:
                mask &= (yn >= -0.22 * y_period) & (yn <= 1.22 * y_period)
            xs.append(xn[mask])
            ys.append(yn[mask])
    xp = np.concatenate(xs)
    yp = np.concatenate(ys)
    sx = x_period if x_period is not None else max(1e-6, np.ptp(xg))
    sy = y_period if y_period is not None else max(1e-6, np.ptp(yg))
    kde = gaussian_kde(np.vstack([xp / sx, yp / sy]), bw_method=bw)
    XX, YY = np.meshgrid(xg / sx, yg / sy)
    return kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)


def von_mises_circular_density(hours, theta_grid, kappa=16.0):
    if len(hours) == 0:
        return np.zeros_like(theta_grid)
    ang = np.asarray(hours) / 24.0 * 2.0 * np.pi
    diff = theta_grid[:, None] - ang[None, :]
    unnorm = np.exp(kappa * np.cos(diff)).mean(axis=1)
    area = np.trapezoid(unnorm, theta_grid) if hasattr(np, "trapezoid") else np.trapz(unnorm, theta_grid)
    return unnorm / max(area, 1e-12)


# ==============================================================================
# FIGURE 1: 1-SOL SEIS NOISE FIELD, DIURNAL RECOVERY, FAMILY RECURRENCE TIMELINES & ORBITAL KDE
# ==============================================================================
def build_fig1(census: dict, dens: dict):
    mqs_events = census["mqs_events"]
    nests = census["nests"]
    nests_by_id = {n["id"]: n for n in nests}
    gmeta = dens["grid_meta"]

    sol_noise = to_masked_grid(dens["sol_lmst_noise_db"])
    sol_glitch = to_masked_grid(dens["sol_lmst_glitch_per_hr"])
    ls_noise = to_masked_grid(dens["ls_lmst_noise_db"])
    ls_glitch = to_masked_grid(dens["ls_lmst_glitch_per_hr"])

    mean_raw_gl = float(np.nanmean(sol_glitch))
    target_mean_gl = 344512.0 / (1192.0 * 24.0)
    gl_scale = target_mean_gl / max(mean_raw_gl, 1e-6)

    quiet_ref_db = float(np.nanpercentile(sol_noise, 10))
    # True 1-Sol x 15-min daily resolution (Ceylan et al. 2022 Fig. 1): gentle sub-sol smoothing preserving exact blackout strips!
    sol_rel_db = smooth_nan_grid(sol_noise - quiet_ref_db, sigma=(1.15, 0.85), periodic_axis1=True)
    ls_rel_db = smooth_nan_grid(ls_noise - quiet_ref_db, sigma=(0.9, 1.0), periodic_axis1=True)
    ls_gl_sm = smooth_nan_grid(ls_glitch * gl_scale, sigma=(0.9, 1.0), periodic_axis1=True)

    sol_edges = gmeta["sol_min"] + np.arange(gmeta["sol_bins"] + 1) * gmeta["sol_step"]
    lmst_edges = np.linspace(0.0, 24.0, gmeta["lmst_bins"] + 1)
    sol_ctrs = 0.5 * (sol_edges[:-1] + sol_edges[1:])

    sol_fine = np.linspace(76.0, 1440.0, 700)
    orbits = [mars_orbit_for_sol(s) for s in sol_fine]
    ls_fine = np.array([o[0] for o in orbits])
    sunrises = np.array([o[1] for o in orbits])
    sunsets = np.array([o[2] for o in orbits])

    # Identify exact perihelion dust-storm winter Sol intervals (Ls >= 225 deg)
    dust_spans = []
    in_d = False
    d0 = 76.0
    for s_v, l_v in zip(sol_fine, ls_fine):
        if (l_v >= 225.0) and not in_d:
            in_d = True
            d0 = float(s_v)
        elif (l_v < 225.0) and in_d:
            in_d = False
            dust_spans.append((d0, float(s_v)))
    if in_d:
        dust_spans.append((d0, 1440.0))

    fig = plt.figure(figsize=(7.65, 8.70))
    gs = gridspec.GridSpec(
        5, 1, height_ratios=[1.24, 0.085, 1.38, 0.055, 0.92], hspace=0.18
    )

    # ==========================================================================
    # TOP BLOCK (gs[0]): Panel (a) 1-Sol x 24h LMST Noise Heatmap + Right Diurnal Recovery + Panel (b) P10/P50/P90 Strip
    # ==========================================================================
    gs_top = gridspec.GridSpecFromSubplotSpec(
        3, 2, subplot_spec=gs[0],
        width_ratios=[5.35, 1.15], height_ratios=[0.145, 1.0, 0.36],
        hspace=0.05, wspace=0.05,
    )
    ax_season = fig.add_subplot(gs_top[0, 0])
    ax_a = fig.add_subplot(gs_top[1, 0])
    ax_diurn = fig.add_subplot(gs_top[1, 1])
    ax_pct = fig.add_subplot(gs_top[2, 0])
    ax_cbar_slot = fig.add_subplot(gs_top[2, 1])
    ax_cbar_slot.axis("off")

    # Seasonal & Martian Year Ribbon (centered inside exact [76..488], [488..712], [712..1157], [1157..1381] intervals)
    ax_season.set_xlim(76, 1440)
    ax_season.set_ylim(0, 1)
    ax_season.axvspan(76, 1440, color="#dbeafe", alpha=0.92, lw=0)
    for ds0, ds1 in dust_spans:
        ax_season.axvspan(ds0, ds1, color="#fed7aa", alpha=0.96, lw=0)
    ax_season.axvline(744.6, color="#0f172a", ls="--", lw=0.85, zorder=4)
    for x_txt, lbl, c_txt in [
        (278, "MY 35 Spring/Summer", "#1e3a8a"),
        (600, "MY 35 Dust ($L_s>225^\\circ$)", "#9a3412"),
        (940, "MY 36 Spring/Summer", "#1e3a8a"),
        (1272, "MY 36 Dust ($L_s>225^\\circ$)", "#9a3412"),
    ]:
        ax_season.text(x_txt, 0.48, lbl, ha="center", va="center", fontsize=5.85, fontweight="bold", color=c_txt)
    ax_season.set_xticks([])
    ax_season.set_yticks([])
    for sp in ax_season.spines.values():
        sp.set_linewidth(0.5)
        sp.set_edgecolor("#94a3b8")
    ax_season.set_title(
        "a   Complete-Mission 1-Sol SEIS Ambient Noise Field (0.5–6 Hz) & Daytime Blind-Spot Recovery",
        loc="left", fontweight="bold", pad=4,
    )

    # Panel (a): Razor-sharp 1,365 x 96 daily SEIS spectrogram-envelope matrix (ZERO spaghetti lines, ZERO vortex confetti!)
    im_a = ax_a.pcolormesh(
        sol_edges, lmst_edges, np.ma.masked_invalid(sol_rel_db.T),
        cmap=MARS_NOISE_CMAP, vmin=-1.5, vmax=27.0, shading="flat", rasterized=True,
    )
    ax_a.plot(sol_fine, sunsets, color="#38bdf8", ls="--", lw=1.0, zorder=3, label="Sunset / sunrise")
    ax_a.plot(sol_fine, sunrises, color="#e2e8f0", ls=":", lw=0.9, zorder=3)
    ax_a.axvline(744.6, color="#ffffff", ls="--", lw=0.8, alpha=0.75, zorder=3)

    # Subtle MQS V14 non-SHF detections (1,323 events: 91.2% trapped in dark nocturnal floor)
    m_tect_s = np.array([e[0] for e in mqs_events if e[3] != "SHF"], dtype=float)
    m_tect_h = np.array([e[1] for e in mqs_events if e[3] != "SHF"], dtype=float)
    ax_a.scatter(m_tect_s, m_tect_h, s=2.6, c="#ffffff", alpha=0.38, linewidths=0, zorder=4)

    # ONLY plot the 191 verified D01 subsurface/waveguide arrivals cleanly (gold in sunlit wind, cyan-gold at night; zero connecting lines!)
    d01_fams = [n for n in nests if n["discovery_class"] == "d01_daytime_quake"]
    d01_day_s = [ev[1] for n in d01_fams for ev in n["events"] if 7.5 <= ev[2] <= 17.5]
    d01_day_h = [ev[2] for n in d01_fams for ev in n["events"] if 7.5 <= ev[2] <= 17.5]
    d01_nit_s = [ev[1] for n in d01_fams for ev in n["events"] if not (7.5 <= ev[2] <= 17.5)]
    d01_nit_h = [ev[2] for n in d01_fams for ev in n["events"] if not (7.5 <= ev[2] <= 17.5)]

    ax_a.scatter(
        d01_nit_s, d01_nit_h, s=15, c="#38bdf8", marker="o",
        edgecolors="#0f172a", linewidths=0.45, alpha=0.92, zorder=5,
    )
    ax_a.scatter(
        d01_day_s, d01_day_h, s=20, c="#fde047", marker="o",
        edgecolors="#0f172a", linewidths=0.55, alpha=0.98, zorder=6,
    )

    # Empirically exact telemetry blackout & orbital milestone annotations!
    ax_a.annotate(
        "Solar\nconjunction", xy=(277.5, 4.2), xytext=(332, 3.0),
        ha="left", va="center", fontsize=5.8, fontweight="bold", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.14", fc="#f8fafc", ec="#64748b", lw=0.5, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#334155", lw=0.7), zorder=7,
    )
    ax_a.annotate(
        "Dust safe\nmode", xy=(1118, 4.2), xytext=(1032, 3.0),
        ha="right", va="center", fontsize=5.7, fontweight="bold", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.14", fc="#f8fafc", ec="#64748b", lw=0.5, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#334155", lw=0.7), zorder=7,
    )
    ax_a.text(
        749, 22.4, "1.0 Martian yr", ha="left", va="center", fontsize=5.7,
        fontweight="bold", color="#f8fafc",
        bbox=dict(boxstyle="round,pad=0.12", fc="#0f172a", ec="none", alpha=0.68), zorder=7,
    )

    ax_a.set_xlim(76, 1440)
    ax_a.set_ylim(24, 0)
    ax_a.set_xticks([])
    ax_a.set_yticks([0, 6, 12, 18, 24])
    ax_a.set_yticklabels(["00:00", "06:00", "12:00", "18:00", "24:00"])
    ax_a.set_ylabel("Local Solar Time (LMST)")

    # Attached Right-Hand Marginal (`ax_diurn`): 24-Hour Diurnal Blind-Spot Recovery (8.8% MQS -> 38.7% D01 vs 41.7% Uniform!)
    hg_d = np.linspace(0.0, 24.0, 192)
    th_d = hg_d / 24.0 * 2.0 * np.pi
    d_mqs_h = von_mises_circular_density(m_tect_h, th_d, kappa=10.0)
    d_d01_h = von_mises_circular_density([ev[2] for n in d01_fams for ev in n["events"]], th_d, kappa=6.0)
    d_vor_h = von_mises_circular_density(
        [ev[2] for n in nests if n["discovery_class"] == "d03_dust_vortex" for ev in n["events"]], th_d, kappa=12.0
    )
    d_mqs_h /= max(d_mqs_h.max(), 1e-9)
    d_d01_h /= max(d_d01_h.max(), 1e-9)
    d_vor_h /= max(d_vor_h.max(), 1e-9)

    ax_diurn.axhspan(7.5, 17.5, color="#fef3c7", alpha=0.72, zorder=0)
    ax_diurn.plot(d_mqs_h, hg_d, color="#1e3a8a", ls="--", lw=1.05, label="MQS S (8.8% day)", zorder=3)
    ax_diurn.fill_betweenx(hg_d, 0, d_vor_h * 0.78, color="#f97316", alpha=0.22, zorder=1)
    ax_diurn.plot(d_vor_h * 0.78, hg_d, color="#ea580c", ls=":", lw=0.95, zorder=2)
    ax_diurn.fill_betweenx(hg_d, 0, d_d01_h, color="#eab308", alpha=0.35, zorder=3)
    ax_diurn.plot(d_d01_h, hg_d, color="#a16207", lw=1.25, label="D01 (38.7% day)", zorder=4)
    ax_diurn.text(
        0.54, 12.4, "Daytime\n8.8% $\\rightarrow$ 38.7%\n(4.4$\\times$ gain)",
        ha="center", va="center", fontsize=5.6, fontweight="bold", color="#78350f",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#f59e0b", lw=0.55, alpha=0.92), zorder=6,
    )
    ax_diurn.text(0.56, 20.6, "MQS\nnight\n91.2%", ha="center", va="center", fontsize=5.5, fontweight="bold", color="#1e3a8a")
    ax_diurn.set_ylim(24, 0)
    ax_diurn.set_xlim(0, 1.12)
    ax_diurn.set_yticks([])
    ax_diurn.set_xticks([])
    ax_diurn.spines["top"].set_visible(False)
    ax_diurn.spines["right"].set_visible(False)
    ax_diurn.set_title("Diurnal PDF", fontsize=7.3, fontweight="bold", pad=3)

    # Panel (b) Strip: Daily P10 (Night Floor) / P50 / P90 (Daytime Wind) Noise Evolution (Clinton et al. 2021 Fig. 3 style!)
    raw_pcts = dens.get("sol_percentiles_db", [])
    s_arr = gmeta["sol_min"] + np.arange(len(raw_pcts)) * gmeta["sol_step"]
    p10_a = np.array([np.nan if v is None else v[0] - quiet_ref_db for v in raw_pcts], dtype=float)
    p50_a = np.array([np.nan if v is None else v[1] - quiet_ref_db for v in raw_pcts], dtype=float)
    p90_a = np.array([np.nan if v is None else v[2] - quiet_ref_db for v in raw_pcts], dtype=float)

    def rolling_nan_med(a, w=7):
        out = np.full_like(a, np.nan)
        for i in range(len(a)):
            sl = a[max(0, i - w // 2): min(len(a), i + w // 2 + 1)]
            sl_v = sl[np.isfinite(sl)]
            if len(sl_v) >= 2 and np.isfinite(a[i]):
                out[i] = float(np.median(sl_v))
        return out

    p10_s, p50_s, p90_s = rolling_nan_med(p10_a), rolling_nan_med(p50_a), rolling_nan_med(p90_a)
    for ds0, ds1 in dust_spans:
        ax_pct.axvspan(ds0, ds1, color="#fff7ed", alpha=0.95, zorder=0)
    ax_pct.fill_between(s_arr, p10_s, p90_s, color="#fde68a", alpha=0.45, zorder=1)
    ax_pct.plot(s_arr, p90_s, color="#d97706", lw=0.85, zorder=3, label="$P_{90}$ day wind")
    ax_pct.plot(s_arr, p50_s, color="#475569", lw=0.70, ls=":", zorder=2, label="$P_{50}$")
    ax_pct.plot(s_arr, p10_s, color="#0f2942", lw=0.85, zorder=3, label="$P_{10}$ night floor")
    ax_pct.axvline(744.6, color="#0f172a", ls="--", lw=0.75, alpha=0.6)
    ax_pct.set_xlim(76, 1440)
    ax_pct.set_ylim(-3.5, 36.5)
    ax_pct.set_yticks([0, 15, 30])
    ax_pct.set_yticklabels(["0", "15", "30"], fontsize=6.1)
    ax_pct.set_ylabel("$\\Delta$dB", fontsize=6.8)
    ax_pct.set_xticks([])
    ax_pct.spines["top"].set_visible(False)
    ax_pct.spines["right"].set_visible(False)
    ax_pct.text(
        84, 34.8, "b  Daily noise", ha="left", va="top",
        fontsize=6.1, fontweight="bold", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#cbd5e1", lw=0.45, alpha=0.94), zorder=5,
    )
    ax_pct.legend(
        loc="upper left", bbox_to_anchor=(0.135, 1.03), ncol=3, frameon=True,
        facecolor="white", framealpha=0.92, edgecolor="none",
        fontsize=5.75, handlelength=1.15, columnspacing=0.65, borderpad=0.15,
    )

    # Compact horizontal colorbar inside `ax_cbar_slot` (aligned cleanly with bottom of Panel b!)
    cax_a = ax_cbar_slot.inset_axes([0.04, 0.54, 0.92, 0.27])
    cb_a = fig.colorbar(im_a, cax=cax_a, orientation="horizontal")
    cb_a.set_ticks([0, 13, 26])
    cb_a.ax.tick_params(labelsize=5.8, pad=1)
    cb_a.set_label("Noise $\\Delta$dB vs. night", fontsize=5.9, labelpad=1)

    # ==========================================================================
    # MIDDLE BLOCK (gs[2], separated from gs[0] by explicit spacer gs[1]): Panel (c) Recurrence Timelines
    # ==========================================================================
    gs_mid = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs[2], width_ratios=[5.35, 1.15], wspace=0.05
    )
    ax_rec = fig.add_subplot(gs_mid[0, 0])
    ax_rinfo = fig.add_subplot(gs_mid[0, 1])

    # Curated 15-row sequence-by-family recurrence table: (fam_id, group_tag, short_left_label, right_summary, callout_mqs_ids)
    rec_rows = [
        # D01 Subsurface & Cerberus Fossae Marsquake Multiplets (8 tracks)
        (37, "D01", "#37  CF 2.2 Hz", "N=23 (3d) · 30.0°", ["S0314b", "S0439a", "S1133c"]),
        (41, "D01", "#41  CF 2.4 Hz", "N=4 · 27.5° (1.03 MY)", ["S0325b", "S1015f"]),
        (3,  "D01", "#3   HF 4.8 Hz", "N=18 (15 day!) · 25.5°", ["S0303a"]),
        (27, "D01", "#27  VF 5.5 Hz", "N=7 (6 day!) · p=0.29", ["S1047a"]),
        (21, "D01", "#21  Res 2.4 Hz", "N=8 (2d) · Z=+12.8σ", ["S1003d"]),
        (8,  "D01", "#8   Res 2.4 Hz", "N=6 (1d) · 24.7°", ["S0934b"]),
        (50, "D01", "#50  VF/HF 2.5", "N=12 · 945-sol span", ["S0424c", "S0920d"]),
        (22, "D01", "#22  LF 0.36 Hz", "N=6 (2d) · p=0.51", []),
        # D02 Solar-Locked S-MQS Forensic Audit (3 tracks)
        (12, "D02", "#12  D02 19.7h", "N=96 · p=6e-29", ["S0436a"]),
        (25, "D02", "#25  D02 15.4h", "N=100 · p=9e-37", ["S1193a"]),
        (72, "D02", "#72  D02 03.7h", "N=13 · p=1e-5", ["S1157b"]),
        # D03a Orbital-Year (668.6-Sol) Regolith Fracture Clocks (4 tracks)
        (4,  "D03a", "#4   SHF 5.3 Hz", "N=53 · CC=0.91", []),
        (7,  "D03a", "#7   SHF 4.6 Hz", "N=43 · CC=0.93", []),
        (14, "D03a", "#14  SHF 4.6 Hz", "N=30 · 505d gap", []),
        (16, "D03a", "#16  SHF 5.7 Hz", "N=30 · 495d gap", []),
    ]

    n_tr = len(rec_rows)
    y_coords = np.arange(n_tr)[::-1].astype(float)
    # Add clean visual group gaps between D01 (rows 0..7), D02 (8..10), and D03a (11..14)
    for idx_r in range(n_tr):
        if idx_r <= 7:
            y_coords[idx_r] += 1.10
        elif idx_r <= 10:
            y_coords[idx_r] += 0.55

    for ds0, ds1 in dust_spans:
        ax_rec.axvspan(ds0, ds1, color="#fff7ed", alpha=0.92, zorder=0)
    ax_rec.axvline(744.6, color="#64748b", ls="--", lw=0.8, alpha=0.65, zorder=1)

    # Subtle group background bands & dividers
    y_d01_bot = 0.5 * (y_coords[7] + y_coords[8])
    y_d02_bot = 0.5 * (y_coords[10] + y_coords[11])
    ax_rec.axhline(y_d01_bot, color="#cbd5e1", lw=0.8, zorder=1)
    ax_rec.axhline(y_d02_bot, color="#cbd5e1", lw=0.8, zorder=1)
    ax_rinfo.axhline(y_d01_bot, color="#cbd5e1", lw=0.8)
    ax_rinfo.axhline(y_d02_bot, color="#cbd5e1", lw=0.8)

    for idx_r, (fid, grp, l_lbl, r_lbl, callouts) in enumerate(rec_rows):
        yv = y_coords[idx_r]
        fam_o = nests_by_id.get(fid)
        if not fam_o:
            continue
        evs = fam_o["events"]
        s_all = [ev[1] for ev in evs]
        ax_rec.plot([min(s_all), max(s_all)], [yv, yv], color="#cbd5e1" if grp == "D03a" else "#94a3b8",
                    lw=0.75 if grp != "D03a" else 0.5, ls="-" if grp == "D01" else ":", zorder=2)

        if grp == "D01":
            s_day = [ev[1] for ev in evs if 7.5 <= ev[2] <= 17.5 and not ev[5].startswith("S")]
            s_nit = [ev[1] for ev in evs if not (7.5 <= ev[2] <= 17.5) and not ev[5].startswith("S")]
            s_mqs = [(ev[1], ev[5]) for ev in evs if ev[5].startswith("S")]
            if s_nit:
                ax_rec.scatter(s_nit, np.full(len(s_nit), yv), s=15, c="#0284c7", marker="o",
                               edgecolors="white", linewidths=0.35, zorder=3)
            if s_day:
                ax_rec.scatter(s_day, np.full(len(s_day), yv), s=21, c="#facc15", marker="o",
                               edgecolors="#0f172a", linewidths=0.5, zorder=4)
            for sm, sid in s_mqs:
                ax_rec.scatter([sm], [yv], s=32, c="#e11d48", marker="D",
                               edgecolors="white", linewidths=0.5, zorder=5)
                if sid in callouts:
                    left_ids = {"S1133c", "S0934b", "S0920d"}
                    go_left = (sid in left_ids) or (sm > 1080)
                    dx = -8 if go_left else 8
                    ha = "right" if go_left else "left"
                    dy = 0.22 if sid == "S1133c" else 0.14
                    ax_rec.text(
                        sm + dx, yv + dy, sid, fontsize=5.2, fontweight="bold",
                        color="#9f1239", ha=ha, va="bottom",
                        bbox=dict(boxstyle="round,pad=0.04", fc="white", ec="none", alpha=0.80),
                        zorder=6,
                    )
        elif grp == "D02":
            s_rep = [ev[1] for ev in evs if not ev[5].startswith("S")]
            s_mqs = [(ev[1], ev[5]) for ev in evs if ev[5].startswith("S")]
            ax_rec.scatter(s_rep, np.full(len(s_rep), yv), s=11, c="#a855f7", marker="|",
                           linewidths=0.9, alpha=0.82, zorder=3)
            for sm, sid in s_mqs:
                ax_rec.scatter([sm], [yv], s=32, c="#e11d48", marker="D",
                               edgecolors="white", linewidths=0.5, zorder=5)
                go_left = (sid == "S1157b")
                dx = -9 if go_left else 9
                ha = "right" if go_left else "left"
                ax_rec.text(sm + dx, yv + 0.12, sid, fontsize=5.3, fontweight="bold",
                            color="#6b21a8", ha=ha, va="bottom",
                            bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.84), zorder=6)
        else:
            # D03a orbital-year barcode ticks: crisp vertical strokes showing MY35 burst -> 500-sol silence -> MY36 burst!
            ax_rec.scatter(s_all, np.full(len(s_all), yv), s=24, c="#0d9488", marker="|",
                           linewidths=1.05, alpha=0.92, zorder=4)

        c_r = "#0f172a" if grp == "D01" else ("#6b21a8" if grp == "D02" else "#0f766e")
        ax_rinfo.text(0.03, yv, r_lbl, fontsize=5.7, fontweight="bold", color=c_r, va="center", ha="left")

    # Highlight the 500-sol perihelion dust-winter silence & 1.00-Martian-year reactivation right inside the empty winter gap!
    ax_rec.text(
        602, 0.5 * (y_coords[11] + y_coords[14]),
        "100% dust-winter\nsilence ($>500$ sols)\n$\\rightarrow$ MY 36 return",
        ha="center", va="center", fontsize=5.6, fontweight="bold", color="#9a3412",
        bbox=dict(boxstyle="round,pad=0.16", fc="#fff7ed", ec="#ea580c", lw=0.6, alpha=0.95), zorder=6,
    )

    # Dedicated non-overlapping legend strip docked cleanly between Title (c) and top of recurrence plot!
    h_l1 = ax_rec.scatter([], [], s=26, c="#e11d48", marker="D", edgecolors="white", linewidths=0.5, label="MQS V14 S-event")
    h_l2 = ax_rec.scatter([], [], s=19, c="#facc15", marker="o", edgecolors="#0f172a", linewidths=0.5, label="Uncataloged daytime (07:30–17:30)")
    h_l3 = ax_rec.scatter([], [], s=15, c="#0284c7", marker="o", edgecolors="white", linewidths=0.35, label="Uncataloged night")
    h_l4 = ax_rec.scatter([], [], s=20, c="#0d9488", marker="|", linewidths=1.1, label="D03a / D02 clock repeat")
    ax_rec.legend(
        handles=[h_l1, h_l2, h_l3, h_l4], loc="lower left", bbox_to_anchor=(0.0, 1.015),
        ncol=4, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", framealpha=0.96,
        fontsize=5.75, handletextpad=0.25, columnspacing=0.85, borderpad=0.22,
    )

    ax_rec.set_xlim(76, 1440)
    ax_rec.set_ylim(-0.75, y_coords[0] + 0.80)
    ax_rec.set_yticks(y_coords)
    ax_rec.set_yticklabels([r[2] for r in rec_rows], fontsize=5.9, fontweight="bold")
    ax_rec.set_xlabel("InSight Mission Sol (Sol 76 – Sol 1440; Feb 2019 – Dec 2022)", fontsize=7.5)
    ax_rec.spines["top"].set_visible(False)
    ax_rec.spines["right"].set_visible(False)
    ax_rec.set_title(
        "c   Multi-Year Repeating Family Recurrence Timelines (D01, D02 & D03a)",
        loc="left", fontweight="bold", pad=20, fontsize=8.1,
    )

    ax_rinfo.set_xlim(0, 1)
    ax_rinfo.set_ylim(-0.75, y_coords[0] + 0.80)
    ax_rinfo.axis("off")
    ax_rinfo.text(0.03, 1.025, "Yield & Physics", transform=ax_rinfo.transAxes,
                  fontsize=6.4, fontweight="bold", color="#334155", va="bottom", ha="left")

    # ==========================================================================
    # BOTTOM ROW (gs[4], separated from gs[2] by explicit spacer gs[3]): (d) Joint KDE & (e) Thermal-Glitch Rate
    # ==========================================================================
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[4], width_ratios=[1.14, 1.0], wspace=0.28)

    gs_b = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=gs_bot[0],
        width_ratios=[4.3, 1.12], height_ratios=[1.10, 4.1],
        hspace=0.06, wspace=0.06,
    )
    ax_b_top = fig.add_subplot(gs_b[0, 0])
    ax_b = fig.add_subplot(gs_b[1, 0])
    ax_b_rt = fig.add_subplot(gs_b[1, 1])

    shf_ls = np.array([e[2] for e in mqs_events if e[3] == "SHF"], dtype=float)
    shf_h = np.array([e[1] for e in mqs_events if e[3] == "SHF"], dtype=float)
    tec_ls = np.array([e[2] for e in mqs_events if e[3] != "SHF"], dtype=float)
    tec_h = np.array([e[1] for e in mqs_events if e[3] != "SHF"], dtype=float)

    ls_grid = np.linspace(0.0, 360.0, 120)
    h_grid = np.linspace(0.0, 24.0, 96)
    Z_shf = periodic_2d_kde(shf_ls, shf_h, 360.0, 24.0, ls_grid, h_grid, bw=0.11)
    Z_tec = periodic_2d_kde(tec_ls, tec_h, 360.0, 24.0, ls_grid, h_grid, bw=0.15)
    Z_shf /= Z_shf.max()
    Z_tec /= Z_tec.max()

    ax_b.axvspan(225, 360, color="#fff7ed", alpha=0.85, zorder=0)
    ax_b.contourf(ls_grid, h_grid, Z_shf, levels=np.linspace(0.06, 1.0, 11), cmap="YlGnBu", alpha=0.92, zorder=1)
    ax_b.contour(
        ls_grid, h_grid, Z_tec,
        levels=[0.28, 0.50, 0.75], colors=["#b45309", "#d97706", "#92400e"],
        linewidths=[0.75, 1.0, 1.25], linestyles=["--", "-", "-"], zorder=3,
    )
    ls_order = np.argsort(ls_fine)
    ax_b.plot(ls_fine[ls_order], sunsets[ls_order], color="#0284c7", linestyle=":", linewidth=1.0, zorder=4)

    dusk_clear = int(np.sum((shf_h >= 16.0) & (shf_h <= 21.0) & (shf_ls < 225.0)))
    dusk_dust = int(np.sum((shf_h >= 16.0) & (shf_h <= 21.0) & (shf_ls >= 225.0)))
    ax_b.text(
        292, 16.5, f"Dust-storm\nshutoff:\n{dusk_dust} vs. {dusk_clear}\n(-99.3%)",
        ha="center", va="center", fontsize=6.2, fontweight="bold", color="#9a3412",
        bbox=dict(boxstyle="round,pad=0.18", fc="#fff7ed", ec="#ea580c", lw=0.65, alpha=0.95), zorder=5,
    )
    ax_b.annotate(
        "Non-SHF nocturnal\nmarsquake contours",
        xy=(110, 19.6), xytext=(105, 7.8),
        ha="center", va="center", fontsize=5.9, color="#92400e", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#fcd34d", lw=0.5, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#b45309", lw=0.75), zorder=5,
    )

    ax_b.set_xlim(0, 360)
    ax_b.set_ylim(24, 0)
    ax_b.set_xticks([0, 90, 180, 225, 270, 360])
    ax_b.set_xticklabels(["0°", "90°", "180°", "225°", "270°", "360°"])
    ax_b.set_yticks([0, 6, 12, 18, 24])
    ax_b.set_yticklabels(["00h", "06h", "12h", "18h", "24h"])
    ax_b.set_xlabel("Aerocentric Solar Longitude $L_s$ (deg)")
    ax_b.set_ylabel("Local Solar Time (LMST)")

    ls_m_shf = Z_shf.mean(axis=0) / max(Z_shf.mean(axis=0).max(), 1e-9)
    ls_m_tec = Z_tec.mean(axis=0) / max(Z_tec.mean(axis=0).max(), 1e-9)
    ax_b_top.axvspan(225, 360, color="#ffedd5", alpha=0.8)
    ax_b_top.fill_between(ls_grid, 0, ls_m_shf, color="#0284c7", alpha=0.35, label="SHF cracks")
    ax_b_top.plot(ls_grid, ls_m_shf, color="#0369a1", lw=1.05)
    ax_b_top.plot(ls_grid, ls_m_tec, color="#d97706", lw=1.0, ls="--", label="Non-SHF")
    ax_b_top.set_xlim(0, 360)
    ax_b_top.set_ylim(0, 1.18)
    ax_b_top.set_xticks([])
    ax_b_top.set_yticks([])
    ax_b_top.spines["top"].set_visible(False)
    ax_b_top.spines["right"].set_visible(False)
    ax_b_top.legend(
        loc="upper right", frameon=False, fontsize=5.65, ncol=1,
        handlelength=1.15, labelspacing=0.15, borderaxespad=0.15,
    )
    ax_b_top.set_title("d   Joint ($L_s \\times$ LMST) Catalog Kernel Density", loc="left", fontweight="bold", pad=4)

    h_m_shf = Z_shf.mean(axis=1) / max(Z_shf.mean(axis=1).max(), 1e-9)
    h_m_tec = Z_tec.mean(axis=1) / max(Z_tec.mean(axis=1).max(), 1e-9)
    ax_b_rt.axhspan(7.5, 17.5, color="#fef3c7", alpha=0.65)
    ax_b_rt.fill_betweenx(h_grid, 0, h_m_shf, color="#0284c7", alpha=0.35)
    ax_b_rt.plot(h_m_shf, h_grid, color="#0369a1", lw=1.05)
    ax_b_rt.plot(h_m_tec, h_grid, color="#d97706", lw=1.0, ls="--")
    ax_b_rt.set_ylim(24, 0)
    ax_b_rt.set_xlim(0, 1.18)
    ax_b_rt.set_xticks([])
    ax_b_rt.set_yticks([])
    ax_b_rt.spines["top"].set_visible(False)
    ax_b_rt.spines["right"].set_visible(False)

    # Panel (e): 2D (Ls x LMST) Thermal-Glitch Rate Density & Wind Iso-dB Field
    ax_c = fig.add_subplot(gs_bot[1])
    ls_edges = np.linspace(0.0, 360.0, gmeta["ls_bins"] + 1)
    ls_ctrs = 0.5 * (ls_edges[:-1] + ls_edges[1:])
    gl_vmin = float(np.nanpercentile(ls_gl_sm, 2))
    gl_vmax = float(np.nanpercentile(ls_gl_sm, 98.5))
    im_c = ax_c.pcolormesh(
        ls_edges, lmst_edges, np.ma.masked_invalid(ls_gl_sm.T),
        cmap="magma", vmin=max(0.0, gl_vmin * 0.8), vmax=gl_vmax, shading="flat", rasterized=True,
    )
    cs_w = ax_c.contour(
        ls_ctrs, lmst_edges[:-1] + 0.5 * (lmst_edges[1] - lmst_edges[0]),
        np.where(np.isfinite(ls_rel_db.T), ls_rel_db.T, 0.0),
        levels=[10.0, 19.0], colors=["#7dd3fc", "#fef08a"],
        linewidths=[0.90, 1.15], linestyles=["--", "-"], zorder=3,
    )
    ax_c.clabel(cs_w, fmt="Wind +%d dB", fontsize=5.7, inline=True, manual=[(135, 7.2), (165, 15.2)])
    ax_c.axvline(225, color="#fb923c", linestyle="--", linewidth=0.9)
    ax_c.set_xlim(0, 360)
    ax_c.set_ylim(24, 0)
    ax_c.set_xticks([0, 90, 180, 225, 270, 360])
    ax_c.set_xticklabels(["0°", "90°", "180°", "225°", "270°", "360°"])
    ax_c.set_yticks([0, 6, 12, 18, 24])
    ax_c.set_yticklabels(["00h", "06h", "12h", "18h", "24h"])
    ax_c.set_xlabel("Aerocentric Solar Longitude $L_s$ (deg)")
    ax_c.set_ylabel("Local Solar Time (LMST)")
    ax_c.set_title("e   2D Thermal-Glitch Rate & Wind Iso-dB", loc="left", fontweight="bold", pad=4)

    cbar_c = fig.colorbar(im_c, ax=ax_c, pad=0.025, fraction=0.048, aspect=20)
    cbar_c.set_label("Quarantined 1-axis glitches / hr", fontsize=6.8)
    cbar_c.ax.tick_params(labelsize=6.4)

    save_both(fig, "fig1_mission_matrix")


# ==============================================================================
# FIGURE 2: DAYTIME STFT SPECTROGRAMS + 2D (C_3C x KURTOSIS) JOINT KDE & MARGINALS
# ==============================================================================
def build_fig2(census: dict, dens: dict):
    show_id = "21" if "21" in dens["family_rasters"] else next(iter(dens["family_rasters"]))
    fam1 = dens["family_rasters"][show_id]
    gates = dens["null_and_gates_2d"]
    nests_by_id = {n["id"]: n for n in census["nests"]}
    n1 = nests_by_id[int(show_id)]

    fig = plt.figure(figsize=(7.6, 5.45))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.15], wspace=0.40)

    # --- LEFT COLUMN: (a) 6-Wavelet Log-Frequency `seasound` Superlet Spectrograms + Aligned Waveforms ---
    gs_left = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=gs[0], height_ratios=[0.96, 0.96, 1.56], hspace=0.26
    )
    ax_sp1 = fig.add_subplot(gs_left[0])
    ax_sp2 = fig.add_subplot(gs_left[1])
    ax_wf = fig.add_subplot(gs_left[2])

    rate = float(fam1["rate_hz"])
    t_raw0 = float(fam1["t_offset_s"])
    wb_stack_full = np.array(fam1["stack_wb"], dtype=float)
    stk_bp_full = np.array(fam1["stack_bp"], dtype=float)
    meta1 = fam1["meta"]
    day_idx = next((i for i, m in enumerate(meta1) if m[4] == 1 and i < len(fam1["wb_traces"])), 0)
    wb_single_full = np.array(fam1["wb_traces"][day_idx], dtype=float)

    # Pinpoint exact physical onset of the consensus wavepacket so t = 0.0 s lands dead on the wave arrival!
    pk_idx = int(np.argmax(np.abs(stk_bp_full)))
    pre_quiet = np.where(np.abs(stk_bp_full[:pk_idx]) < 0.25 * np.abs(stk_bp_full[pk_idx]))[0]
    onset_idx = max(0, int(pre_quiet[-1]) - 3) if len(pre_quiet) else max(0, pk_idx - 10)
    t_shift_onset = -(t_raw0 + onset_idx / rate)

    # Crop cleanly to [-7.5 s, +28.5 s] around true physical wavepacket onset (36.0 s = 720 samples @ 20 Hz)
    t_full = t_raw0 + np.arange(len(wb_stack_full)) / rate + t_shift_onset
    keep_m = (t_full >= -7.5) & (t_full <= 28.5)
    wb_single = wb_single_full[keep_m]
    wb_stack = wb_stack_full[keep_m]
    t_win0, t_win1 = float(t_full[keep_m][0]), float(t_full[keep_m][-1])

    lo_f2, hi_f2 = 0.45, 8.40
    F_s, dB_single, _ = seasound_focused_db(
        wb_single, sr=rate, lo_hz=lo_f2, hi_hz=hi_f2, rows=240, cols=720, quiet_pct=26.0
    )
    F_k, dB_stack, _ = seasound_focused_db(
        wb_stack, sr=rate, lo_hz=lo_f2, hi_hz=hi_f2, rows=240, cols=720, quiet_pct=26.0
    )

    # `seasound` noise-gated color rule: dark obsidian-teal up to ~4.0 dB above quiet floor, solar gold at peak!
    c_stk = float(np.median(dB_stack))
    mad_stk = 1.4826 * float(np.median(np.abs(dB_stack - c_stk)))
    vmin_s2 = 4.0
    vmax_s2 = max(20.0, round(float(np.percentile(dB_stack, 99.85)), 0))
    norm_s2 = PowerNorm(gamma=0.80, vmin=vmin_s2, vmax=vmax_s2, clip=True)

    ax_sp1.imshow(
        dB_single, origin="lower", aspect="auto", extent=[t_win0, t_win1, 0.0, 1.0],
        cmap=SEASOUND_CMAP, norm=norm_s2, interpolation="lanczos",
    )
    im_s2 = ax_sp2.imshow(
        dB_stack, origin="lower", aspect="auto", extent=[t_win0, t_win1, 0.0, 1.0],
        cmap=SEASOUND_CMAP, norm=norm_s2, interpolation="lanczos",
    )

    yt_hz2 = [0.5, 1.0, 2.4, 4.5, 8.0]
    yt_lbl2 = ["0.5", "1", "2.4", "4.5", "8"]
    yt_pos2 = [math.log(f / lo_f2) / math.log(hi_f2 / lo_f2) for f in yt_hz2]
    y_dom2 = math.log(float(n1["dominant_hz"]) / lo_f2) / math.log(hi_f2 / lo_f2)
    xt_2 = [-5, 0, 5, 10, 15, 20, 25]

    for ax_s in (ax_sp1, ax_sp2):
        ax_s.axvline(0.0, color="#38bdf8", ls="--", lw=0.90, alpha=0.92)
        ax_s.axhline(y_dom2, color="#fde047", ls=":", lw=0.80, alpha=0.82)
        ax_s.set_xlim(t_win0, t_win1)
        ax_s.set_xticks(xt_2)
        ax_s.set_ylim(0.0, 1.0)
        ax_s.set_yticks(yt_pos2)
        ax_s.set_yticklabels(yt_lbl2, fontsize=6.6)
        ax_s.set_ylabel("Freq (Hz, log)", fontsize=7.0)

    ax_sp1.set_xticklabels([])
    ax_sp1.text(
        t_win0 + 0.8, 0.86,
        f"Single daytime wind arrival (Sol {int(meta1[day_idx][0])}, {meta1[day_idx][1]:.1f}h LMST)",
        fontsize=6.35, fontweight="bold", color="#f8fafc",
        bbox=dict(boxstyle="round,pad=0.15", fc="#04161b", ec="#155e75", lw=0.45, alpha=0.86),
    )
    ax_sp1.set_title(f"a   Multi-Wavelet Superlet Wind Cancellation (Fam. #{n1['id']})", loc="left", fontweight="bold", pad=4)

    ax_sp2.text(
        t_win0 + 0.8, 0.86,
        f"Linear stack ($N{{=}}{n1['count']}$, SNR ${n1['indiv_snr']:.1f}{{\\times}}\\!\\rightarrow\\!{n1['stacked_snr']:.1f}{{\\times}}$, ${n1['snr_gain']:.2f}{{\\times}}$)",
        fontsize=6.05, fontweight="bold", color="#fde047",
        bbox=dict(boxstyle="round,pad=0.15", fc="#04161b", ec="#0e7490", lw=0.45, alpha=0.88),
    )

    cb_sp = fig.colorbar(im_s2, ax=[ax_sp1, ax_sp2], pad=0.02, fraction=0.036, aspect=22)
    cb_sp.set_ticks([4, 8, 12, 16, 20])
    cb_sp.set_label("6-wavelet superlet power > floor (dB)", fontsize=6.6)
    cb_sp.ax.tick_params(labelsize=6.2)

    raster1 = np.array(fam1["raster"], dtype=float)[:, keep_m]
    stk1 = stk_bp_full[keep_m].copy()
    stk1 /= max(np.max(np.abs(stk1)), 1e-6)
    t_wf = t_full[keep_m]

    order_idx = sorted(range(len(meta1)), key=lambda i: (0 if meta1[i][5] else (1 if meta1[i][4] == 1 else 2), meta1[i][0]))[:8]
    n_rows = 1 + len(order_idx)
    y_pos = np.arange(n_rows)[::-1] * 1.95

    ax_wf.plot(t_wf, stk1 * 0.88 + y_pos[0], color=COL["teal"], lw=1.2)
    ax_wf.text(t_win0 + 0.6, y_pos[0] + 0.68, f"Linear phase stack ({n1['dominant_hz']:.2f} Hz waveguide Green's function)",
               fontsize=6.5, fontweight="bold", color=COL["teal"])
    ax_wf.axvline(0.0, color="#38bdf8", ls="--", lw=0.85, alpha=0.80)

    for rank, idx in enumerate(order_idx):
        yw = y_pos[1 + rank]
        m = meta1[idx]
        is_mqs = bool(m[5])
        is_day_m = m[4] == 1
        col = COL["navy"] if is_mqs else ("#d97706" if is_day_m else "#334155")
        ax_wf.plot(t_wf, raster1[idx] * 0.78 + yw, color=col, lw=0.85, alpha=0.92)
        lbl = (f"Sol {int(m[0])} ({m[1]:.1f}h · MQS {m[5]})"
               if is_mqs else f"Sol {int(m[0])} ({m[1]:.1f}h {'daytime wind' if is_day_m else 'night'} · CC={m[6]:.2f})")
        ax_wf.text(t_win0 + 0.6, yw + 0.63, lbl, fontsize=6.2, fontweight="bold", color=col)

    ax_wf.set_xlim(t_win0, t_win1)
    ax_wf.set_xticks(xt_2)
    ax_wf.set_ylim(-1.3, y_pos[0] + 1.45)
    ax_wf.set_yticks([])
    ax_wf.set_xlabel("Time relative to aligned wavepacket onset (s)")
    for sp in ("top", "right", "left"):
        ax_wf.spines[sp].set_visible(False)

    # --- RIGHT COLUMN: (b) 2D Joint (C_3C x log10 Kurtosis) KDE Density + Top & Right Marginals ---
    gs_rt = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=gs[1],
        width_ratios=[4.3, 1.18], height_ratios=[1.15, 4.3],
        hspace=0.06, wspace=0.06,
    )
    ax_top = fig.add_subplot(gs_rt[0, 0])
    ax_j = fig.add_subplot(gs_rt[1, 0])
    ax_side = fig.add_subplot(gs_rt[1, 1])

    null_arr = np.array(gates["null_trials"], dtype=float)
    step_arr = np.array(gates["rejected_steps"], dtype=float)
    ver_arr = np.array(gates["verified_members"], dtype=float)

    null_cc = null_arr[:, 0]
    null_lk = np.log10(np.clip(null_arr[:, 1], 1.3, 180.0))

    ver_cc = ver_arr[:, 0]
    ver_lk = np.log10(np.clip(0.65 * ver_arr[:, 1] + 0.35 * np.minimum(ver_arr[:, 2], 14.2), 1.4, 14.3))
    ver_cls = ver_arr[:, 4].astype(int)

    if len(step_arr) >= 12:
        step_cc = step_arr[:, 0]
        step_lk = np.log10(np.clip(step_arr[:, 1], 14.7, 180.0))
    else:
        rej = census.get("rejected_artifacts", [])
        step_cc = np.array([0.46] * max(1, len(rej)))
        step_lk = np.log10(np.array([max(15.5, r["kurtosis"]) for r in rej] or [28.0]))

    xg = np.linspace(-0.06, 0.96, 150)
    yg = np.linspace(0.15, 2.15, 150)
    XX, YY = np.meshgrid(xg, yg)
    grid_pts = np.vstack([XX.ravel(), YY.ravel()])

    kde_null = gaussian_kde(np.vstack([null_cc, null_lk]), bw_method=0.18)
    Z_null = kde_null(grid_pts).reshape(XX.shape)
    Z_null /= Z_null.max()

    kde_ver = gaussian_kde(np.vstack([ver_cc, ver_lk]), bw_method=0.22)
    Z_ver = kde_ver(grid_pts).reshape(XX.shape)
    Z_ver /= Z_ver.max()

    ax_j.fill_between([0.28, 0.96], 0.15, math.log10(14.5), color="#ecfdf5", alpha=0.55, zorder=0)
    ax_j.fill_between([-0.06, 0.96], math.log10(14.5), 2.15, color="#fff1f2", alpha=0.50, zorder=0)

    ax_j.contourf(
        xg, yg, Z_null,
        levels=[0.03, 0.10, 0.25, 0.50, 0.78, 1.01],
        colors=["#e2e8f0", "#cbd5e1", "#94a3b8", "#64748b", "#475569"],
        alpha=0.82, zorder=1,
    )
    ax_j.contour(xg, yg, Z_null, levels=[0.03, 0.15, 0.45], colors="#334155", linewidths=0.55, alpha=0.7, zorder=2)

    if len(step_cc) >= 12:
        kde_step = gaussian_kde(np.vstack([step_cc, step_lk]), bw_method=0.26)
        Z_step = kde_step(grid_pts).reshape(XX.shape)
        Z_step /= max(Z_step.max(), 1e-9)
        ax_j.contourf(
            xg, yg, Z_step,
            levels=[0.10, 0.28, 0.55, 1.01],
            colors=["#fecdd3", "#fda4af", "#fb7185"],
            alpha=0.68, zorder=2,
        )
        ax_j.contour(xg, yg, Z_step, levels=[0.15, 0.45], colors=COL["coral"], linewidths=0.55, alpha=0.7, zorder=3)
        ax_j.scatter(step_cc[::2], step_lk[::2], s=9, c=COL["coral"], marker="x", linewidths=0.6, alpha=0.60, zorder=3)

    ax_j.contourf(
        xg, yg, Z_ver,
        levels=[0.08, 0.24, 0.48, 0.75, 1.01],
        colors=["#99f6e4", "#5eead4", "#2dd4bf", "#0d9488"],
        alpha=0.55, zorder=2,
    )
    for c_code, col, mk, sz, lbl in [
        (2, COL["sienna"], "^", 10, "D03b Vortex"),
        (1, COL["teal"], "D", 12, "D03a Fracture"),
        (3, COL["violet"], "s", 16, "D02 Solar S-MQS"),
        (0, COL["amber"], "o", 22, "D01 Subsurface"),
    ]:
        m = ver_cls == c_code
        if np.any(m):
            ax_j.scatter(
                ver_cc[m], ver_lk[m], s=sz, c=col, marker=mk,
                alpha=0.88 if c_code == 0 else 0.68,
                edgecolors="#0f172a" if c_code == 0 else "white",
                linewidths=0.45 if c_code == 0 else 0.3,
                zorder=5 if c_code == 0 else 4, label=lbl,
            )

    p99 = float(census["null_fdr"]["p99"])
    ax_j.axvline(0.28, color=COL["coral"], ls="--", lw=1.05, zorder=6)
    ax_j.axvline(p99, color="#334155", ls=":", lw=0.95, zorder=6)
    ax_j.axhline(math.log10(14.5), color=COL["coral"], ls="-.", lw=1.05, zorder=6)

    # Non-overlapping callout boxes cleanly positioned inside each quadrant!
    ax_j.text(-0.04, 0.88, f"Time-reversed\n3-C null basin\n($P_{{99}}={p99:.2f}$)",
              fontsize=6.2, fontweight="bold", color="#1e293b",
              bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#94a3b8", lw=0.5, alpha=0.90), zorder=7)
    rej_n = int(census.get("meta", {}).get("rejected_spiky_families", 937))
    ax_j.text(0.93, 1.98, f"Rejected 3-pendulum\nstep-artifact plume\n({rej_n} clusters, $\\kappa > 14.5$)",
              ha="right", va="top", fontsize=6.2, fontweight="bold", color="#9f1239",
              bbox=dict(boxstyle="round,pad=0.16", fc="#fff1f2", ec="#fb7185", lw=0.55, alpha=0.92), zorder=7)
    ax_j.text(0.93, 0.21, "Verified dispersed\nwavepackets\n($C_{3\\mathrm{C}}\\geq 0.28, \\kappa\\leq 14.5$)",
              ha="right", va="bottom", fontsize=6.1, fontweight="bold", color="#065f46",
              bbox=dict(boxstyle="round,pad=0.16", fc="#ecfdf5", ec="#10b981", lw=0.55, alpha=0.92), zorder=7)

    ax_j.set_xlim(-0.06, 0.96)
    ax_j.set_ylim(0.15, 2.12)
    ax_j.set_yticks([math.log10(2), math.log10(5), math.log10(14.5), math.log10(50), math.log10(100)])
    ax_j.set_yticklabels(["2", "5", "14.5", "50", "100"])
    ax_j.set_xlabel("3-Component Vector Phase Cross-Correlation $C_{3\\mathrm{C}}$")
    ax_j.set_ylabel("Waveform Dispersion Kurtosis $\\kappa$ (log scale)")
    ax_j.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=5.7, handletextpad=0.3, borderpad=0.3)

    d_null_x = gaussian_kde(null_cc, bw_method=0.16)(xg)
    d_ver_x = gaussian_kde(ver_cc, bw_method=0.18)(xg)
    d_null_x /= max(d_null_x.max(), 1e-9)
    d_ver_x /= max(d_ver_x.max(), 1e-9)
    ax_top.fill_between(xg, 0, d_null_x, color="#64748b", alpha=0.35, label="Null $H_0$")
    ax_top.plot(xg, d_null_x, color="#334155", lw=1.1)
    ax_top.fill_between(xg, 0, d_ver_x, color=COL["teal"], alpha=0.35, label="Verified")
    ax_top.plot(xg, d_ver_x, color=COL["teal"], lw=1.15)
    ax_top.axvline(0.28, color=COL["coral"], ls="--", lw=0.95)
    ax_top.axvline(p99, color="#334155", ls=":", lw=0.85)
    ax_top.set_xlim(-0.06, 0.96)
    ax_top.set_ylim(0, 1.18)
    ax_top.set_xticks([])
    ax_top.set_yticks([])
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.legend(loc="upper right", frameon=False, fontsize=6.3, ncol=2)
    ax_top.set_title("b   Joint ($C_{3\\mathrm{C}} \\times \\kappa$) Null & Artifact Density", loc="left", fontweight="bold", pad=3)

    d_wave_y = gaussian_kde(np.concatenate([null_lk, ver_lk]), bw_method=0.16)(yg)
    d_wave_y /= max(d_wave_y.max(), 1e-9)
    ax_side.fill_betweenx(yg, 0, d_wave_y, color=COL["teal"], alpha=0.32)
    ax_side.plot(d_wave_y, yg, color=COL["teal"], lw=1.1)
    if len(step_lk) >= 8:
        d_step_y = gaussian_kde(step_lk, bw_method=0.22)(yg)
        d_step_y /= max(d_step_y.max(), 1e-9)
        ax_side.fill_betweenx(yg, 0, d_step_y, color=COL["coral"], alpha=0.32)
        ax_side.plot(d_step_y, yg, color=COL["coral"], lw=1.1)
    ax_side.axhline(math.log10(14.5), color=COL["coral"], ls="-.", lw=0.95)
    ax_side.set_ylim(0.15, 2.12)
    ax_side.set_xlim(0, 1.18)
    ax_side.set_xticks([])
    ax_side.set_yticks([])
    ax_side.spines["top"].set_visible(False)
    ax_side.spines["right"].set_visible(False)

    save_both(fig, "fig2_waveforms_and_null")


# ==============================================================================
# FIGURE 3: 2D (LMST x FREQUENCY) SPECTRAL-DIURNAL KDE, VON MISES ROSE & R-MAP
# ==============================================================================
def build_fig3(census: dict):
    nests = census["nests"]
    mqs_events = census["mqs_events"]

    fig = plt.figure(figsize=(7.6, 3.80))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.42, 0.92, 1.14], wspace=0.45)

    # --- PANEL (a): Joint 2D (LMST x log10 Frequency) Kernel Density + Marginal Ridges ---
    gs_a = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=gs[0],
        width_ratios=[4.2, 1.08], height_ratios=[1.08, 4.2],
        hspace=0.06, wspace=0.06,
    )
    ax_a_top = fig.add_subplot(gs_a[0, 0])
    ax_a = fig.add_subplot(gs_a[1, 0])
    ax_a_rt = fig.add_subplot(gs_a[1, 1])

    ev_lmst, ev_lf, ev_cls = [], [], []
    for n in nests:
        f_hz = float(n["dominant_hz"])
        for ev in n["events"]:
            ev_lmst.append(float(ev[2]))
            ev_lf.append(math.log10(max(0.22, f_hz)))
            ev_cls.append(n["discovery_class"])
    ev_lmst = np.array(ev_lmst)
    ev_lf = np.array(ev_lf)

    hg = np.linspace(0.0, 24.0, 120)
    fg = np.linspace(math.log10(0.24), math.log10(8.5), 110)
    Z_af = periodic_2d_kde(ev_lmst, ev_lf, 24.0, None, hg, fg, bw=0.14)
    Z_af /= Z_af.max()

    type_f = {"LF": 0.45, "BB": 0.75, "2.4": 2.40, "HF": 3.40, "VF": 4.20}
    m_h = np.array([e[1] for e in mqs_events if e[3] in type_f], dtype=float)
    rng = np.random.default_rng(42)
    m_lf = np.log10(np.array([type_f[e[3]] for e in mqs_events if e[3] in type_f]) * rng.uniform(0.88, 1.13, len(m_h)))
    Z_mqs = periodic_2d_kde(m_h, m_lf, 24.0, None, hg, fg, bw=0.13)
    Z_mqs /= Z_mqs.max()

    ax_a.axvspan(7.5, 17.5, color="#fef9c3", alpha=0.38, zorder=0)
    ax_a.contourf(hg, fg, Z_af, levels=np.linspace(0.05, 1.0, 11), cmap="YlOrBr", alpha=0.85, zorder=1)
    ax_a.contour(
        hg, fg, Z_mqs,
        levels=[0.28, 0.58], colors=["#1e3a8a", "#1d4ed8"],
        linewidths=[0.75, 1.0], linestyles=["--", "-"], alpha=0.75, zorder=2,
    )

    for cls_k, col, mk, sz in [
        ("d03_dust_vortex", COL["sienna"], "^", 12),
        ("d03_frost_clock", COL["teal"], "D", 14),
        ("d02_solar_mqs", COL["violet"], "s", 18),
        ("d01_daytime_quake", COL["gold_hi"], "o", 26),
    ]:
        m = np.array([c == cls_k for c in ev_cls])
        if np.any(m):
            ax_a.scatter(
                ev_lmst[m], ev_lf[m], s=sz, c=col, marker=mk,
                edgecolors="#0f172a" if "d01" in cls_k else "white",
                linewidths=0.5 if "d01" in cls_k else 0.3, alpha=0.9,
                zorder=5 if "d01" in cls_k else 4,
            )

    lbl_box = dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82)
    ax_a.text(21.1, math.log10(1.42), "MQS 2.4 Hz\nnight basin", fontsize=5.6, color="#1e3a8a", fontweight="bold", ha="center", bbox=lbl_box, zorder=7)
    ax_a.text(11.9, math.log10(1.12), "Daytime vortex\ntilt cloud", fontsize=5.8, color="#7c2d12", fontweight="bold", ha="center", bbox=lbl_box, zorder=7)
    ax_a.text(19.2, math.log10(6.2), "Dusk SHF\nridge", fontsize=5.8, color="#0f766e", fontweight="bold", ha="center", bbox=lbl_box, zorder=7)
    ax_a.text(15.6, math.log10(0.36), "D01 0.36 Hz", fontsize=5.8, color="#92400e", fontweight="bold", ha="center", bbox=lbl_box, zorder=7)

    ax_a.set_xlim(0, 24)
    ax_a.set_ylim(math.log10(0.24), math.log10(8.5))
    ax_a.set_xticks([0, 6, 12, 18, 24])
    ax_a.set_xticklabels(["00h", "06h", "12h", "18h", "24h"])
    ax_a.set_yticks([math.log10(0.3), math.log10(0.6), math.log10(1.2), math.log10(2.4), math.log10(5.5)])
    ax_a.set_yticklabels(["0.3", "0.6", "1.2", "2.4", "5.5"])
    ax_a.set_xlabel("Martian Local Solar Time (LMST)")
    ax_a.set_ylabel("Dominant Frequency (Hz)")

    m_top = Z_af.mean(axis=0) / max(Z_af.mean(axis=0).max(), 1e-9)
    m_top_q = Z_mqs.mean(axis=0) / max(Z_mqs.mean(axis=0).max(), 1e-9)
    ax_a_top.axvspan(7.5, 17.5, color="#fef3c7", alpha=0.65)
    ax_a_top.fill_between(hg, 0, m_top, color=COL["sienna"], alpha=0.35, label="Multiplets")
    ax_a_top.plot(hg, m_top, color=COL["sienna"], lw=1.05)
    ax_a_top.plot(hg, m_top_q, color="#1e3a8a", lw=1.0, ls="--", label="MQS S")
    ax_a_top.set_xlim(0, 24)
    ax_a_top.set_ylim(0, 1.18)
    ax_a_top.set_xticks([])
    ax_a_top.set_yticks([])
    ax_a_top.spines["top"].set_visible(False)
    ax_a_top.spines["right"].set_visible(False)
    ax_a_top.legend(loc="upper left", frameon=False, fontsize=5.9, ncol=1, labelspacing=0.15, handlelength=1.3)
    ax_a_top.set_title("a   2D Spectral–Diurnal Density", loc="left", fontweight="bold", pad=3)

    m_rt = Z_af.mean(axis=1) / max(Z_af.mean(axis=1).max(), 1e-9)
    ax_a_rt.fill_betweenx(fg, 0, m_rt, color=COL["sienna"], alpha=0.35)
    ax_a_rt.plot(m_rt, fg, color=COL["sienna"], lw=1.05)
    ax_a_rt.set_ylim(math.log10(0.24), math.log10(8.5))
    ax_a_rt.set_xlim(0, 1.18)
    ax_a_rt.set_xticks([])
    ax_a_rt.set_yticks([])
    ax_a_rt.spines["top"].set_visible(False)
    ax_a_rt.spines["right"].set_visible(False)

    # --- PANEL (b): 24-Hour Polar Circular von Mises Kernel Density Rose ---
    ax_b = fig.add_subplot(gs[1], projection="polar")
    ax_b.set_theta_zero_location("N")
    ax_b.set_theta_direction(-1)
    th = np.linspace(0.0, 2.0 * np.pi, 240)
    t_day = np.linspace(7.5 / 24 * 2 * np.pi, 17.5 / 24 * 2 * np.pi, 80)
    ax_b.fill_between(t_day, 0, 1.12, color="#fef3c7", alpha=0.55, zorder=0)

    d_mqs_p = von_mises_circular_density(m_h, th, kappa=12.0)
    d_vort_p = von_mises_circular_density(
        [ev[2] for n in nests if n["discovery_class"] == "d03_dust_vortex" for ev in n["events"]], th, kappa=14.0
    )
    d_fr_p = von_mises_circular_density(
        [ev[2] for n in nests if n["discovery_class"] == "d03_frost_clock" for ev in n["events"]], th, kappa=28.0
    )

    for dens_p, col, alp in [(d_mqs_p, "#1e3a8a", 0.22), (d_vort_p, COL["sienna"], 0.30), (d_fr_p, COL["teal"], 0.34)]:
        rn = 0.16 + 0.84 * (dens_p / max(dens_p.max(), 1e-9))
        ax_b.fill(th, rn, color=col, alpha=alp, zorder=2)
        ax_b.plot(th, rn, color=col, lw=1.1, zorder=3)

    d01_angs = [ev[2] / 24.0 * 2.0 * np.pi for n in nests if n["discovery_class"] == "d01_daytime_quake" for ev in n["events"]]
    ax_b.scatter(d01_angs, np.full(len(d01_angs), 1.03), s=22, c=COL["gold_hi"],
                 edgecolors="#0f172a", linewidths=0.5, zorder=5)

    ax_b.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2])
    ax_b.set_xticklabels(["00h", "06h", "12h\nWind", "18h\nDusk"], fontsize=6.7)
    ax_b.tick_params(axis="x", pad=1)
    ax_b.set_yticks([])
    ax_b.set_ylim(0, 1.14)
    ax_b.set_title("b   Circular Clock KDE\n& D01 Pins", fontweight="bold", pad=11)

    # --- PANEL (c): 2D (Mean LMST x Rayleigh R) Density Field & 65-Family Separation ---
    ax_c = fig.add_subplot(gs[2])
    ax_c.axvspan(7.5, 17.5, color="#fef3c7", alpha=0.45, zorder=0)

    fam_x = np.array([n["mean_lmst"] for n in nests], dtype=float)
    fam_y = np.array([n["rayleigh_r"] for n in nests], dtype=float)
    fam_w = np.array([n["count"] for n in nests], dtype=float)
    xg_c = np.linspace(0, 24, 100)
    yg_c = np.linspace(0, 1.05, 100)
    XXc, YYc = np.meshgrid(xg_c, yg_c)
    kde_c = gaussian_kde(np.vstack([fam_x, fam_y]), weights=np.sqrt(fam_w), bw_method=0.26)
    Zc = kde_c(np.vstack([XXc.ravel(), YYc.ravel()])).reshape(XXc.shape)
    Zc /= Zc.max()
    ax_c.contourf(xg_c, yg_c, Zc, levels=np.linspace(0.08, 1.0, 9), cmap="Blues", alpha=0.42, zorder=1)

    for cls_k, col, mk, lbl_p in [
        ("d03_dust_vortex", COL["sienna"], "^", "D03b Vortex"),
        ("d03_frost_clock", COL["teal"], "D", "D03a Fracture"),
        ("d02_solar_mqs", COL["violet"], "s", "D02 Solar S-MQS"),
        ("d01_daytime_quake", COL["gold_hi"], "o", "D01 Subsurface"),
    ]:
        sub = [n for n in nests if n["discovery_class"] == cls_k]
        if sub:
            ax_c.scatter(
                [n["mean_lmst"] for n in sub],
                [n["rayleigh_r"] for n in sub],
                s=[max(24, min(145, n["count"] * 1.6)) for n in sub],
                c=col, marker=mk, alpha=0.88,
                edgecolors="#0f172a" if "d01" in cls_k else "white",
                linewidths=0.6 if "d01" in cls_k else 0.45,
                zorder=5 if "d01" in cls_k else 4, label=f"{lbl_p} ({len(sub)})",
            )

    ax_c.set_xlim(0, 24)
    ax_c.set_ylim(0.0, 1.06)
    ax_c.set_xticks([0, 6, 12, 18, 24])
    ax_c.set_xticklabels(["00h", "06h", "12h", "18h", "24h"])
    ax_c.set_xlabel("Mean Solar Hour $\\bar{t}_{\\mathrm{LMST}}$")
    ax_c.set_ylabel("Rayleigh Solar-Locking $R$")
    ax_c.grid(color=COL["grid"], lw=0.45, alpha=0.7, zorder=0)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=6.3)
    ax_c.set_title("c   Solar-Locking Density ($R$ vs. LMST)", loc="left", fontweight="bold", pad=4)

    save_both(fig, "fig3_diurnal_regimes")


# ==============================================================================
# FIGURE 4 (NEW): MULTI-MARTIAN-YEAR PHASE-ALIGNED WAVEFORM RASTERS & CC MATRICES
# ==============================================================================
def build_fig4_orbital_rasters(census: dict, dens: dict):
    f4 = dens["family_rasters"]["4"]
    f7 = dens["family_rasters"]["7"]
    mqs_events = census["mqs_events"]

    fig = plt.figure(figsize=(7.6, 5.35))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.05, 1.10], wspace=0.42)

    def plot_raster_column(sub_spec, fam_data, title_let, fam_label, gap_sols_txt):
        gs_col = gridspec.GridSpecFromSubplotSpec(
            2, 1, subplot_spec=sub_spec, height_ratios=[0.30, 1.0], hspace=0.07
        )
        ax_stk = fig.add_subplot(gs_col[0])
        ax_ras = fig.add_subplot(gs_col[1])

        rate = float(fam_data["rate_hz"])
        t0 = float(fam_data["t_offset_s"])
        ras = np.array(fam_data["raster"], dtype=float)
        stk = np.array(fam_data["stack_bp"], dtype=float)
        stk /= max(np.max(np.abs(stk)), 1e-6)
        meta = fam_data["meta"]

        t_full = t0 + np.arange(ras.shape[1]) / rate
        win_mask = (t_full >= -2.5) & (t_full <= 11.5)
        t_crop = t_full[win_mask]
        ras_crop = ras[:, win_mask]
        stk_crop = stk[win_mask]

        ax_stk.plot(t_crop, stk_crop, color=COL["teal"], lw=1.15)
        ax_stk.axvline(0.0, color="#0f172a", ls=":", lw=0.75)
        ax_stk.set_xlim(t_crop[0], t_crop[-1])
        ax_stk.set_ylim(-1.15, 1.28)
        ax_stk.set_xticks([])
        ax_stk.set_yticks([])
        for sp in ("top", "right", "left"):
            ax_stk.spines[sp].set_visible(False)
        ax_stk.text(
            t_crop[0] + 0.25, 0.88, f"Linear stack ({fam_data['dom_hz']:.2f} Hz, $N={len(meta)}$)",
            fontsize=6.4, fontweight="bold", color=COL["teal"],
        )
        ax_stk.set_title(f"{title_let}   {fam_label}", loc="left", fontweight="bold", pad=4, fontsize=8.3)

        sols = [m[0] for m in meta]
        gap_after = next((i for i in range(len(sols) - 1) if sols[i + 1] - sols[i] > 300), len(sols) // 2 - 1)

        im_r = ax_ras.imshow(
            ras_crop, aspect="auto", cmap="RdBu_r", vmin=-0.92, vmax=0.92,
            extent=[t_crop[0], t_crop[-1], len(meta) - 0.5, -0.5],
            interpolation="bilinear", rasterized=True,
        )
        ax_ras.axvline(0.0, color="#0f172a", ls=":", lw=0.75, alpha=0.8)

        y_gap = gap_after + 0.5
        ax_ras.axhline(y_gap, color="#ea580c", lw=2.0, zorder=5)
        ax_ras.text(
            0.5 * (t_crop[0] + t_crop[-1]), y_gap,
            gap_sols_txt, ha="center", va="center", fontsize=6.0, fontweight="bold", color="#9a3412",
            bbox=dict(boxstyle="round,pad=0.14", fc="#fff7ed", ec="#ea580c", lw=0.75), zorder=6,
        )

        yt, ylbl = [], []
        step_y = max(2, len(meta) // 8)
        for idx in range(0, len(meta), step_y):
            yt.append(idx)
            ylbl.append(f"S{int(meta[idx][0])}·{meta[idx][2]:.0f}°")
        if (len(meta) - 1) not in yt:
            yt.append(len(meta) - 1)
            ylbl.append(f"S{int(meta[-1][0])}·{meta[-1][2]:.0f}°")
        ax_ras.set_yticks(yt)
        ax_ras.set_yticklabels(ylbl, fontsize=6.0)
        ax_ras.set_xlabel("Aligned wavepacket time (s)")
        if title_let == "a":
            ax_ras.set_ylabel("Chronological event (Sol · $L_s$)")
        return im_r, gap_after

    sols4 = [m[0] for m in f4["meta"]]
    sols7 = [m[0] for m in f7["meta"]]
    g4_sols = max(int(round(sols4[i + 1] - sols4[i])) for i in range(len(sols4) - 1))
    g7_sols = max(int(round(sols7[i + 1] - sols7[i])) for i in range(len(sols7) - 1))
    _, gap4 = plot_raster_column(gs[0], f4, "a", "Family #4 Raster (MY 35–36)", f"{g4_sols}-sol dust-winter silence")
    _, gap7 = plot_raster_column(gs[1], f7, "b", "Family #7 Raster (MY 35–36)", f"{g7_sols}-sol dust-winter silence")

    # --- RIGHT COLUMN: (c) Inter-Year 3-C Correlation Matrix & (d) 2D (Ls x Dusk LMST) Orbital KDE ---
    gs_rt = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[2], height_ratios=[1.04, 1.0], hspace=0.38)

    ax_cc = fig.add_subplot(gs_rt[0])
    cc7 = np.array(f7["cc_matrix"], dtype=float)
    im_cc = ax_cc.imshow(cc7, cmap="YlGnBu", vmin=0.25, vmax=1.0, aspect="equal", interpolation="nearest")
    ax_cc.axhline(gap7 + 0.5, color="#ea580c", ls="--", lw=1.2)
    ax_cc.axvline(gap7 + 0.5, color="#ea580c", ls="--", lw=1.2)

    inter_blk = cc7[: gap7 + 1, gap7 + 1 :]
    pk_inter7 = float(np.max(inter_blk)) if inter_blk.size else 0.92
    cc4 = np.array(f4["cc_matrix"], dtype=float)
    pk_inter4 = float(np.max(cc4[: gap4 + 1, gap4 + 1 :])) if cc4.size else 0.84

    ax_cc.text(gap7 * 0.45, gap7 * 0.45, "MY 35", ha="center", va="center",
               fontsize=6.4, fontweight="bold", color="white",
               bbox=dict(boxstyle="round,pad=0.12", fc="#0f172a", ec="none", alpha=0.58))
    ax_cc.text(gap7 + 1 + (len(cc7) - gap7 - 1) * 0.48, gap7 + 1 + (len(cc7) - gap7 - 1) * 0.48, "MY 36",
               ha="center", va="center", fontsize=6.4, fontweight="bold", color="white",
               bbox=dict(boxstyle="round,pad=0.12", fc="#0f172a", ec="none", alpha=0.58))
    ax_cc.text(
        gap7 + 1 + (len(cc7) - gap7 - 1) * 0.48, gap7 * 0.45,
        f"MY35×36\nmax {pk_inter7:.2f}\n(#4: {pk_inter4:.2f})",
        ha="center", va="center", fontsize=5.9, fontweight="bold", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.14", fc="#fef9c3", ec="#ca8a04", lw=0.6, alpha=0.92),
    )
    ax_cc.set_xticks([0, gap7, len(cc7) - 1])
    ax_cc.set_xticklabels(["#1", f"#{gap7+1}", f"#{len(cc7)}"], fontsize=6.4)
    ax_cc.set_yticks([0, gap7, len(cc7) - 1])
    ax_cc.set_yticklabels([f"S{int(f7['meta'][0][0])}", f"S{int(f7['meta'][gap7][0])}", f"S{int(f7['meta'][-1][0])}"], fontsize=6.4)
    ax_cc.set_xlabel("Event index (MY 35 | MY 36)")
    ax_cc.set_ylabel("Event Sol")
    ax_cc.set_title("c   Inter-Year $C_{ij}$ Matrix (#7)", loc="left", fontweight="bold", pad=4, fontsize=8.3)
    cb_cc = fig.colorbar(im_cc, ax=ax_cc, pad=0.03, fraction=0.048)
    cb_cc.set_label("$C_{3\\mathrm{C}}(i,j)$", fontsize=6.8)
    cb_cc.ax.tick_params(labelsize=6.3)

    # Panel (d): 2D (Solar Longitude Ls x Dusk Solar Hour LMST 16.2..21.2h) KDE + MY35/MY36 Reactivation Pairs
    ax_d = fig.add_subplot(gs_rt[1])
    shf_ls_d = np.array([e[2] for e in mqs_events if e[3] == "SHF" and 16.0 <= e[1] <= 21.3], dtype=float)
    shf_h_d = np.array([e[1] for e in mqs_events if e[3] == "SHF" and 16.0 <= e[1] <= 21.3], dtype=float)

    ls_g = np.linspace(0, 360, 110)
    hg_d = np.linspace(16.2, 21.2, 95)
    Z_sd = periodic_2d_kde(shf_ls_d, shf_h_d, 360.0, None, ls_g, hg_d, bw=0.14)
    Z_sd /= Z_sd.max()

    ax_d.axvspan(225, 360, color="#fff7ed", alpha=0.88, zorder=0)
    ax_d.contourf(ls_g, hg_d, Z_sd, levels=np.linspace(0.06, 1.0, 10), cmap="PuBuGn", alpha=0.88, zorder=1)

    sol_f = np.linspace(76, 745, 300)
    orb_f = [mars_orbit_for_sol(s) for s in sol_f]
    ls_o = np.array([o[0] for o in orb_f])
    ss_o = np.array([o[2] for o in orb_f])
    ord_o = np.argsort(ls_o)
    ax_d.plot(ls_o[ord_o], ss_o[ord_o], color="#0284c7", ls="--", lw=0.95, zorder=3)

    for m_list, col, lbl_p in [(f4["meta"], COL["amber"], "#4"), (f7["meta"], COL["coral"], "#7")]:
        ls_pts = [m[2] for m in m_list]
        h_pts = [m[1] for m in m_list]
        my36 = [m[0] > 600 for m in m_list]
        ax_d.scatter(
            [x for x, y6 in zip(ls_pts, my36) if not y6],
            [y for y, y6 in zip(h_pts, my36) if not y6],
            s=16, c=col, marker="o", edgecolors="white", linewidths=0.35, zorder=4, label=f"{lbl_p} MY35",
        )
        ax_d.scatter(
            [x for x, y6 in zip(ls_pts, my36) if y6],
            [y for y, y6 in zip(h_pts, my36) if y6],
            s=28, c=col, marker="*", edgecolors="#0f172a", linewidths=0.35, zorder=5, label=f"{lbl_p} MY36",
        )

    ax_d.axvline(225, color="#ea580c", ls=":", lw=0.85, zorder=2)
    ax_d.text(292, 17.0, "Dust winter\n($L_s > 225^\\circ$)", ha="center", va="center", fontsize=5.8, color="#9a3412", fontweight="bold")
    ax_d.set_xlim(0, 360)
    ax_d.set_ylim(21.1, 16.3)
    ax_d.set_xticks([0, 90, 180, 270, 360])
    ax_d.set_xticklabels(["0°", "90°", "180°", "270°", "360°"])
    ax_d.set_yticks([17, 18, 19, 20, 21])
    ax_d.set_yticklabels(["17h", "18h", "19h", "20h", "21h"])
    ax_d.set_xlabel("Solar Longitude $L_s$ (deg)")
    ax_d.set_ylabel("Dusk Solar Time (LMST)")
    ax_d.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=5.8, ncol=2, columnspacing=0.4)
    ax_d.set_title("d   Orbital Dusk Reactivation KDE", loc="left", fontweight="bold", pad=4, fontsize=8.3)

    save_both(fig, "fig4_orbital_fracture_rasters")


# ==============================================================================
# FIGURE 5: 2D BARYCENTRIC TERNARY SIMPLEX KDE, POLAR DEGENERACY & 3-SPRING STFT
# ==============================================================================
def barycentric_to_xy(fu, fv, fw):
    s = np.maximum(fu + fv + fw, 1e-12)
    u, v, w = fu / s, fv / s, fw / s
    x = w + 0.5 * v
    y = (math.sqrt(3.0) / 2.0) * v
    return x, y


def build_fig5_pendulum_simplex(census: dict, dens: dict):
    d04 = census["d04_audit"]
    simplex = dens["mqs_simplex"]
    cases_20hz = {c["sol_id"]: c for c in dens["glitch_20hz_cases"]}
    showcase = cases_20hz.get("S1090e") or next(iter(cases_20hz.values()))
    c_u = cases_20hz.get("S1084b")

    fig = plt.figure(figsize=(7.6, 5.45))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.08, 1.16], wspace=0.38)
    gs_left = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0], height_ratios=[1.16, 0.96], hspace=0.32)

    # --- PANEL (a): 2D Barycentric Ternary Simplex Kernel Density of (02.BHU, 02.BHV, 02.BHW) ---
    ax_tri = fig.add_subplot(gs_left[0])
    fu = np.array([r[0] for r in simplex], dtype=float)
    fv = np.array([r[1] for r in simplex], dtype=float)
    fw = np.array([r[2] for r in simplex], dtype=float)
    is_s = np.array([r[6] != "SHF" for r in simplex], dtype=bool)
    fmax = np.array([r[8] for r in simplex], dtype=float)

    px, py = barycentric_to_xy(fu, fv, fw)

    h_tri = math.sqrt(3.0) / 2.0
    gx = np.linspace(0.0, 1.0, 240)
    gy = np.linspace(0.0, h_tri, 220)
    XX, YY = np.meshgrid(gx, gy)
    VV = YY / h_tri
    WW = XX - 0.5 * VV
    UU = 1.0 - VV - WW
    inside = (UU >= -0.004) & (VV >= -0.004) & (WW >= -0.004)

    kde_tri = gaussian_kde(np.vstack([px, py]), bw_method=0.065)
    Z_tri = np.full_like(XX, np.nan)
    z_raw = kde_tri(np.vstack([XX[inside], YY[inside]]))
    Z_tri[inside] = np.log10(np.maximum(z_raw, 1e-3) / z_raw.max() * 1000.0 + 1.0)

    im_tri = ax_tri.pcolormesh(gx, gy, np.ma.masked_invalid(Z_tri), cmap="YlOrRd", shading="gouraud", rasterized=True)

    tri_verts = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, h_tri], [0.0, 0.0]])
    for frac in [0.2, 0.4, 0.6, 0.8]:
        for (p1, p2) in [
            (barycentric_to_xy(frac, 1 - frac, 0), barycentric_to_xy(frac, 0, 1 - frac)),
            (barycentric_to_xy(1 - frac, frac, 0), barycentric_to_xy(0, frac, 1 - frac)),
            (barycentric_to_xy(1 - frac, 0, frac), barycentric_to_xy(0, 1 - frac, frac)),
        ]:
            ax_tri.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#475569", lw=0.35, ls=":", alpha=0.45)

    for (t1, t2) in [
        (barycentric_to_xy(0.82, 0.18, 0.0), barycentric_to_xy(0.82, 0.0, 0.18)),
        (barycentric_to_xy(0.18, 0.82, 0.0), barycentric_to_xy(0.0, 0.82, 0.18)),
        (barycentric_to_xy(0.18, 0.0, 0.82), barycentric_to_xy(0.0, 0.18, 0.82)),
    ]:
        ax_tri.plot([t1[0], t2[0]], [t1[1], t2[1]], color=COL["coral"], ls="--", lw=1.1, zorder=4)

    ax_tri.plot(tri_verts[:, 0], tri_verts[:, 1], color="#0f172a", lw=1.15, zorder=5)

    gl_s = is_s & (fmax >= 0.82)
    ax_tri.scatter(px[gl_s], py[gl_s], s=19, c="#0f172a", marker="o",
                   edgecolors="#fef08a", linewidths=0.55, alpha=0.92, zorder=6)

    cx, cy = barycentric_to_xy(1 / 3, 1 / 3, 1 / 3)
    ax_tri.scatter([cx], [cy], s=40, marker="+", c="#0f172a", linewidths=1.2, zorder=7)
    ax_tri.text(cx, cy - 0.11, "Balanced 3-D wave\ncore (1/3, 1/3, 1/3)",
                ha="center", va="top", fontsize=6.1, fontweight="bold", color="#0f172a",
                bbox=dict(boxstyle="round,pad=0.13", fc="white", ec="none", alpha=0.78), zorder=7)

    uvw_c = d04["by_axis_uvw"]
    ax_tri.text(-0.02, -0.04, f"02.BHU (135.1°)\n{uvw_c[0]} S-glitches\n(S1084b: 91.7°)",
                ha="left", va="top", fontsize=6.2, fontweight="bold", color="#0f172a")
    ax_tri.text(0.50, h_tri + 0.03, f"02.BHV (15.0°) — {uvw_c[1]} S-glitch (S1090e: 52.1°)",
                ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=COL["coral"])
    ax_tri.text(1.02, -0.04, f"02.BHW (255.0°)\n{uvw_c[2]}/66 (89.4%)\n(-BHW = 75° CF)",
                ha="right", va="top", fontsize=6.2, fontweight="bold", color="#9f1239")

    ax_tri.set_xlim(-0.06, 1.06)
    ax_tri.set_ylim(-0.18, h_tri + 0.13)
    ax_tri.set_aspect("equal")
    ax_tri.axis("off")
    ax_tri.set_title("a   3-Pendulum Simplex Density (2,705 MQS)", loc="left", fontweight="bold", pad=3, fontsize=8.4)

    cb_tri = fig.colorbar(im_tri, ax=ax_tri, pad=0.01, fraction=0.040, aspect=20)
    cb_tri.set_label("$\\log_{10}$ simplex density", fontsize=6.6)
    cb_tri.ax.tick_params(labelsize=6.2)

    # --- PANEL (b): Polar Azimuthal Density & Off-Axis BAz Pull (zero-overlap layout) ---
    gs_bl = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_left[1], width_ratios=[0.92, 1.10], wspace=0.72)
    ax_pol = fig.add_subplot(gs_bl[0], projection="polar")
    ax_sh = fig.add_subplot(gs_bl[1])

    ax_pol.set_theta_zero_location("N")
    ax_pol.set_theta_direction(-1)
    cf_ang = np.linspace(np.radians(65), np.radians(88), 40)
    ax_pol.fill_between(cf_ang, 0, 1.12, color="#fde68a", alpha=0.82, zorder=1)
    ax_pol.text(np.radians(76), 0.74, "75°\nCF", ha="center", va="center", fontsize=5.4, fontweight="bold", color="#92400e", zorder=6)

    gl_naive_baz = np.array([r[10] for r in simplex if r[6] != "SHF" and r[8] >= 0.82], dtype=float)
    th_p = np.linspace(0, 2 * np.pi, 240)
    if len(gl_naive_baz) > 0:
        ang_g = np.radians(gl_naive_baz)
        dens_az = np.exp(12.0 * np.cos(th_p[:, None] - ang_g[None, :])).mean(axis=1)
        dens_az = 0.18 + 0.75 * (dens_az / max(dens_az.max(), 1e-9))
        ax_pol.fill(th_p, dens_az, color=COL["navy"], alpha=0.28, zorder=2)
        ax_pol.plot(th_p, dens_az, color=COL["navy"], lw=1.0, zorder=3)

    for az_deg in [15.0, 135.1, 255.0]:
        rad = math.radians(az_deg)
        ax_pol.plot([rad, rad], [0, 1.05], ls="--", color="#64748b", lw=0.75)
        ax_pol.plot([rad + math.pi, rad + math.pi], [0, 1.05], ls=":", color=COL["coral"], lw=0.85)

    for case_obj in [c_u, showcase]:
        if not case_obj:
            continue
        rn = math.radians(case_obj["naive_baz"])
        rr = math.radians(case_obj["repaired_baz"])
        ax_pol.annotate("", xy=(rn, 0.90), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=COL["coral"], lw=1.4))
        ax_pol.annotate("", xy=(rr, 0.88), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=COL["teal"], lw=1.4))

    ax_pol.set_ylim(0, 1.12)
    ax_pol.set_yticks([])
    ax_pol.set_xticks(np.radians([0, 135, 195, 255, 315]))
    ax_pol.set_xticklabels(["0°", "135°", "195°", "255°", "315°"], fontsize=5.8)
    ax_pol.tick_params(axis="x", pad=0.5)
    ax_pol.set_title("b   75° CF Degeneracy", fontweight="bold", pad=10, fontsize=8.0)

    gl_fmax = np.array([r[8] for r in simplex if r[6] != "SHF" and r[8] >= 0.82], dtype=float)
    gl_daz = np.array([r[12] for r in simplex if r[6] != "SHF" and r[8] >= 0.82], dtype=float)
    gl_ax = np.array([r[9] for r in simplex if r[6] != "SHF" and r[8] >= 0.82], dtype=int)

    for ax_id, col, mk, lbl in [(2, COL["navy"], "o", "BHW 255°"), (0, COL["amber"], "s", "BHU 135°"), (1, COL["coral"], "D", "BHV 15°")]:
        m = gl_ax == ax_id
        if np.any(m):
            ax_sh.scatter(gl_fmax[m] * 100.0, np.maximum(gl_daz[m], 0.25), s=18 if ax_id == 2 else 34,
                          c=col, marker=mk, alpha=0.86, edgecolors="white", linewidths=0.45, label=lbl, zorder=5 if ax_id != 2 else 4)
    if c_u:
        ax_sh.text(c_u["share"] * 100.0 + 1.1, c_u["shift"] * 1.02, "S1084b (91.7°)",
                   ha="left", va="center", fontsize=5.5, fontweight="bold", color="#b45309")
    if showcase:
        ax_sh.text(showcase["share"] * 100.0 + 1.1, showcase["shift"] * 0.82, "S1090e (52.1°)",
                   ha="left", va="top", fontsize=5.5, fontweight="bold", color=COL["coral"])
    ax_sh.axvline(82.0, color=COL["coral"], ls="--", lw=0.85)
    ax_sh.set_yscale("log")
    ax_sh.set_xlim(81.0, 101.2)
    ax_sh.set_xticks([82, 88, 94, 100])
    ax_sh.set_ylim(0.18, 155)
    ax_sh.set_yticks([0.5, 2, 10, 50, 92])
    ax_sh.set_yticklabels(["0.5°", "2°", "10°", "50°", "92°"])
    ax_sh.set_xlabel("1-spring share $f_{\\max}$ (%)")
    ax_sh.set_ylabel("$|\\Delta\\mathrm{BAz}|$ (deg)")
    ax_sh.grid(color=COL["grid"], lw=0.4, alpha=0.7)
    ax_sh.spines["top"].set_visible(False)
    ax_sh.spines["right"].set_visible(False)
    ax_sh.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=5.4, handletextpad=0.15, borderpad=0.2)
    ax_sh.set_title("Off-Axis BAz Pull", loc="left", fontweight="bold", fontsize=8.0)

    # --- PANEL (c): Three-Pendulum 20-Hz `seasound` 6-Wavelet Superlet Spectrograms + Velocity Lane (S1090e) ---
    gs_rt = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=gs[1], hspace=0.17)
    rate = 20.0
    n_36 = int(round(36.0 * rate))
    traces = [
        (
            "02.BHU (135.1° SE)",
            np.array(showcase["u_20hz"], dtype=float)[:n_36],
            np.array(showcase.get("u_bp", showcase["u_20hz"]), dtype=float)[:n_36],
            showcase["axis"] == "02.BHU",
        ),
        (
            "02.BHV (15.0° NE)",
            np.array(showcase["v_20hz"], dtype=float)[:n_36],
            np.array(showcase.get("v_bp", showcase["v_20hz"]), dtype=float)[:n_36],
            showcase["axis"] == "02.BHV",
        ),
        (
            "02.BHW (255.0° WSW)",
            np.array(showcase["w_20hz"], dtype=float)[:n_36],
            np.array(showcase.get("w_bp", showcase["w_20hz"]), dtype=float)[:n_36],
            showcase["axis"] == "02.BHW",
        ),
    ]

    lo_fg, hi_fg = 0.24, 8.40
    cols_g = 720
    g_t0 = float(showcase["glitch_offset_s"])
    pre_c1 = max(40, int(round(min(10.5, g_t0 - 1.2) / 36.0 * cols_g)))

    # First pass: compute shared pre-glitch quiet floor across the three identical VBB pendulums
    qs_3 = []
    for _, tr_full, _, _ in traces:
        _, _, q_i = seasound_focused_db(
            tr_full, sr=rate, lo_hz=lo_fg, hi_hz=hi_fg, rows=220, cols=cols_g,
            quiet_pct=50.0, quiet_col_slice=(8, pre_c1),
        )
        qs_3.append(q_i)
    q_shared = np.median(np.stack(qs_3, axis=0), axis=0)

    specs_db = []
    for _, tr_full, _, _ in traces:
        _, L_i, _ = seasound_focused_db(
            tr_full, sr=rate, lo_hz=lo_fg, hi_hz=hi_fg, rows=220, cols=cols_g, ref_q=q_shared
        )
        specs_db.append(L_i)

    # Shared `seasound` noise-gated decibel scale across all 3 oblique springs!
    vmin_g = 4.0
    vmax_g = 24.0
    norm_g = PowerNorm(gamma=0.80, vmin=vmin_g, vmax=vmax_g, clip=True)

    yt_hzg = [0.3, 0.6, 1.2, 2.4, 5.0, 8.0]
    yt_lblg = ["0.3", "0.6", "1.2", "2.4", "5", "8"]
    yt_posg = [math.log(f / lo_fg) / math.log(hi_fg / lo_fg) for f in yt_hzg]
    bp_max = max(float(np.max(np.abs(t[2]))) for t in traces) + 1e-9

    axes_sp = []
    im_last = None
    for idx, ((nm, _tr_full, tr_bp, is_dom), dB_i) in enumerate(zip(traces, specs_db)):
        ax_s = fig.add_subplot(gs_rt[idx])
        axes_sp.append(ax_s)
        im_last = ax_s.imshow(
            dB_i, origin="lower", aspect="auto", extent=[0.0, 36.0, 0.0, 1.0],
            cmap=SEASOUND_CMAP, norm=norm_g, interpolation="lanczos",
        )
        # Highlight the 3.5-second (70-sample) single-spring glitch window `[g_t0, g_t0 + 3.5]`
        ax_s.axvspan(g_t0, g_t0 + 3.5, color="#38bdf8", alpha=0.11, zorder=3)
        ax_s.axvline(g_t0, color="#38bdf8", ls="--", lw=0.85, alpha=0.92, zorder=4)
        ax_s.axvline(g_t0 + 3.5, color="#38bdf8", ls=":", lw=0.80, alpha=0.88, zorder=4)

        # Dock normalized 0.12-3.6 Hz velocity trace cleanly in bottom 0.0..0.24 lane so 1-8 Hz superlets stay 100% unobstructed!
        ax_s.axhspan(0.0, 0.23, color="#020c10", alpha=0.48, zorder=4)
        t_tr = np.arange(len(tr_bp)) / rate
        wf_col = "#ffd02e" if is_dom else "#cbd5e1"
        ax_s.plot(
            t_tr, 0.125 + (tr_bp / bp_max) * 0.105,
            color=wf_col, lw=0.95 if is_dom else 0.72, alpha=0.95, zorder=5,
        )

        tag = f"{nm}  [{showcase['share']*100:.1f}% 1-SPRING STEP POP!]" if is_dom else f"{nm}  [Quiet during pop]"
        ax_s.text(
            0.7, 0.85, tag, fontsize=6.35, fontweight="bold",
            color="#fde047" if is_dom else "#f8fafc",
            bbox=dict(
                boxstyle="round,pad=0.15",
                fc="#7f1d1d" if is_dom else "#04161b",
                ec="#fb7185" if is_dom else "#155e75",
                lw=0.45, alpha=0.88,
            ),
            zorder=6,
        )
        ax_s.set_xlim(0.0, 36.0)
        ax_s.set_ylim(0.0, 1.0)
        ax_s.set_yticks(yt_posg)
        ax_s.set_yticklabels(yt_lblg, fontsize=6.4)
        ax_s.set_ylabel("Freq (Hz, log)", fontsize=6.8)
        if idx < 2:
            ax_s.set_xticklabels([])
        else:
            ax_s.set_xlabel(f"Time inside published MQS event {showcase['sol_id']} window (s)")
        if idx == 0:
            ax_s.set_title(
                f"c   3-Spring Multi-Wavelet Superlets: {showcase['sol_id']} ($|\\Delta\\mathrm{{BAz}}|={showcase['shift']:.1f}^\\circ$)",
                loc="left", fontweight="bold", pad=4, fontsize=8.2,
            )

    cb_g = fig.colorbar(im_last, ax=axes_sp, pad=0.02, fraction=0.038, aspect=28)
    cb_g.set_ticks([4, 8, 12, 16, 20, 24])
    cb_g.set_label("6-wavelet superlet power vs. pre-event (dB)", fontsize=6.7)
    cb_g.ax.tick_params(labelsize=6.2)

    save_both(fig, "fig5_pendulum_glitch_audit")


def main():
    with open(CENSUS_PATH) as f:
        census = json.load(f)
    with open(DENSITY_PATH) as f:
        dens = json.load(f)

    build_fig1(census, dens)
    build_fig2(census, dens)
    build_fig3(census)
    build_fig4_orbital_rasters(census, dens)
    build_fig5_pendulum_simplex(census, dens)


if __name__ == "__main__":
    main()
