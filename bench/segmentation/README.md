# Similarity segmentation

Results and what they mean: [RESULTS.md](RESULTS.md)

    P=~/.cache/fastscan-domains/venv/bin/python
    $P server.py 7891            # the playground, at http://127.0.0.1:7891/
    $P run.py "sleep"            # tune and score one kind of data (names in domains.py)
    $P names.py "sleep"          # how much a few names label
    $P live.py                   # speed of making everything again while data arrives
    $P encoder_check.py          # why earthquakes fail
    $P compare.py                # differences to each comparison with intervals, in COMPARE.md
    $P test_seg.py               # checks with known answers
    $P shortcuts.py              # are joined clips told apart by loudness or bandwidth?
    $P confirm.py --check sleep  # repeats old scores; unused recordings can be scored only once
    $P confirm2.py --freeze      # the same for logs and code, from unused stretches and files
    $P confirm3.py --look        # the same for six kinds, from newly downloaded recordings
    $P aftershocks.py            # the day of the Hector Mine earthquake; scored once
    $P confirm4.py --score       # quiet against new quakes; scored once
    $P confirm_report.py         # table of the unused recordings
    $P report.py                 # writes RESULTS.md from results/ and NOTE.md
    $P final_table.py            # then this: puts the table of recordings scored once on top

Best setup for each kind: `fit.py --tune KIND` (search, with `mel.py`), `fit.py --freeze`, `fit.py KIND` (scores the final recordings once), `fit_cycles.py`, `fit_report.py`, then `brief_build2.py` writes FIT.md and brief.html. `codas.py` and `codas2.py`: which whale made each click.

`seg.py` and `louvain.c` are the pipeline, `domains.py` is the data. The data and builds are in `~/.cache/fastscan-domains`.

## Where this came from

It started from `~/Documents/poseidon-grow/waveform-fastscan` (`engine.py`, `coda_hunter.py`, the playground on port 7884 and the controls in its README). Kept: sliding windows, a 2,048-bit fingerprint per window, comparing all windows, grouping, colouring the timeline. Left out: the whale-only rules in `coda_hunter.py` that name groups as ship, sonar or click families. Groups here are only A, B, C. `coda_hunter.py` is called in one place, `whale_bits` in `domains.py`, for the "whale fingerprint" that is compared on audio and is never the default.

Its README controls shaped the scoring: no "any window touches it" hits, shifted true segments as chance, a comparison without long-range similarity, one final scoring, and a check with other recordings added (`run.py`, `stability.py`).

Fast pair search: the fingerprint encoders are fastscan 0.4.0 (a copy of `~/Documents/fastscan-improve`, called through a small C interface in `~/.cache/fastscan-domains/enc`). The all-pairs step is an exact matrix product in `seg.py`, not fastscan's pair search, because at the loose thresholds used here that search misses pairs (see NOTE.md). `pairsearch.py` runs the same pipeline with fastscan's pair search; see PAIRSEARCH.md.

Cycles and instructions: `count_fastscan.py` (stages), `leaders/count_leader.py` (leaders, development recordings only), `count_pair.py` (one comparison), `links.c` (compiled comparison, built to `~/.cache/fastscan-domains/liblinks.dylib`), `cycles_table.py`, then `brief_build.py` for CYCLES.md and brief.html. `shots.mjs` takes the playground pictures.

## Added on 24 December

- `confidence.py`, `compare.js`: right, wrong and how sure, in the playground. `card.js` with `shots2/`: the same as a card you can drag, in the brief.
- `whaleday/`: one day of sea sound on a phone, with its own README.

## Pretrained vectors and live colouring, 24 and 25 December

Read in this order. Each folder has its own `brief/index.html`, a one-page summary for a phone.

- `PRETRAINED.md`, `pretrained/`: vectors of a sound model lift soundscapes from 0.51 to 0.77, on artificial mixes.
- `field/FIELD.md`: real recordings, coloured live. fastscan's links lose to running averages; six sound models; archive search against FAISS.
- `linking/LINKING.md`: ten rules for how a window joins a group. `linking/rule/src/live.rs` is the chosen one, in Rust (`cargo test --release` there).
  `diagnose.py` (where the score is lost), `grid.py` then `pick.py` (all rules), `final.py` (frozen test), `hints.py` (a few labels). Outputs in `linking/runs`.

Recordings, models and vectors are in `~/.cache/fastscan-field`. The three test sets are used up: a new claim needs new recordings.
