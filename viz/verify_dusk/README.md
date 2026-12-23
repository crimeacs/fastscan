# Re-test of the Mars census from raw miniSEED

Produces `viz/data/dusk_source.js` for `viz/dusk-source.html`. Needs numpy, scipy, obspy and the cached InSight archive.
Run from this folder with an empty `scan/lean/` directory:

1. `scan.py`: cuts member waveforms into `scan/tpl.pkl`. Only that first stage is needed; stop it once the log says "cut", because the full scan after it uses a lot of memory.
2. `pairall.py`: compares every family's members forward and time-reversed.
3. `lean.py`: runs 18 templates and their reversed copies over the whole archive (3 workers, a few minutes).
4. `ext.py`: merges and aligns the detections. `hear.py`: estimates which evenings were calm enough to hear the source. `mk.py`: writes the page data.

`resid.py` measures how much energy is left after subtracting one year from the other.

## Seasonal drift and direction

- `drift.py`: closest cross-year match against season.
- `pol.py` cuts raw aligned ZNE windows; `pol3.py`, `pol4.py`, `pol5.py` measure first-arrival particle motion with bootstrap, band, gain-error and noise-window tests; `mkpol.py` writes the stacks used by the page.
- `ctl.py`, `onset.py`: the same measurement on unrelated thermal events (control).
- Result: axis about 308/128 degrees, northwest end favored but not proven (weak, elliptical motion; the 4-9 Hz band does not settle it). Distance 0.1-2 km assumes the arrivals are P and S.

## Distance and second source (supersedes the 0.1-2 km range above)

- `clus.py` (compare 1,168 other thermal events) -> `fam.py` -> `fam2.py` (merge duplicates) -> `loc.py`/`loc2.py` -> `loc3.py` (directions, delays, distances) -> `mkloc.py` (page data). `dist.py`: layered travel times. `site.py`: marsquake coda control.
- Main: 314 deg, delay 1.17 s, median 3.0 km (68%: 1.8-4.5). Second: axis 59/239 deg with no preferred end, delay 0.80 s, median 2.0 km (1.2-3.1), Ls 108-185 in both years.
- `loc.py`/`loc2.py` delays for the second source are picker artifacts (too short); use `loc3.py`.

## Joint location probabilities and orbiter images (supersedes the distances above)

- `prob.py` -> `post.py` -> `mkdemo.py`. Main: 311 deg, 3.5 km (68%: 2.2-4.8), NW support 87%. Second: 245 deg (67%) or 65 deg (33%), 2.4 km (1.5-3.4). 68% areas about 4 km2 each.
- Images: `final.py`, `west2.py`, `mosaic2.py`. Anchored on InSight's blast mark in HiRISE ESP_058005_1845.
- WARNING: USGS CTX product N13_067632_1860_XI_06N224W__N15_068239_1823_XN_02N224W does not match the lander image anywhere (correlation 0.09); its coordinates are wrong here. Use N15_068239_1823_XN_02N224W__F18_042827_1842_XN_04N224W (0.76). HiRISE ESP_056198_1845 also failed to match. `orb.py` still names the bad product in `P`; `final.py` uses the good one.

## Sky, Sun and shadows (sky/)

- `sky.py` (about 90 s): Mie dust + backward Monte Carlo in a spherical atmosphere -> `export.py` -> `viz/data/mars_sky.js`. `prev.py` renders test views.
- `sunchk.py`: page Sun position against astropy. The LMST clock is referenced to 135.97 E but the lander is at 135.62 E; without the 0.3466 deg correction the evening Sun is one diameter too low.
- Removed claim: the "283-296 deg sunset corridor". About 95% of ALL 16:36-18:30 times in that season fall in it (`sunpos.js`), so it says nothing about a crater rim. 38 of 235 main events also came after sunset.
- Dust opacity: NASA PDS insight_cameras_tau (doi 10.17189/dc8r-ag55). Dust recipe: Schneegans et al. 2024 (doi 10.1111/cgf.15010).
- Limits: well-mixed dust assumed; twilight below about -10 deg is uncertain; no water-ice clouds.

## Does the second source fire only in the dark? (allhours.py, allhours_read.py)

Archive-wide search (all hours, 4 workers, about 2.5 min) with each source's stacked waveform and its time reversal.
- Second source: 234 matches above 0.5, all with the Sun at least 2.4 deg below the horizon; reversed never above 0.42.
- In season a typical event would be heard 44% of the time at 16-17 h, 83% at 17-18 h, about 0% from 6 to 14 h (wind), so mid-day is unknown, not silent.
- 25 sols (26 pairs) have both sources: main always with the Sun up, second always after sunset.
