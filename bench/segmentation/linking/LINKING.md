# How should a live window join a group? (2026-12-25)

**In short:** a new Rust rule, running averages whose limit comes from the recording itself, clearly beats fastscan's links on the main sound model
(+0.11 to +0.13 on all three test sets) with one setting for four models, but it does not beat plain running averages: level on birds, slightly
worse on streets (-0.039, -0.077 to -0.007). k-means told the number of sounds and given the whole recording does no better on the tuning sets.
What is missing is not a better rule but knowing what counts as one sound: a few labelled windows add more than any rule.

Score `recognised()` as in `../field/FIELD.md`: 0 chance, 1 perfect. Design used the tuning sets only (Powdermill birds, TUT development streets).

Raw outputs are in `runs/` and `out/`.

## Where the score is lost (`diagnose.py`, tuning sets, birds / streets, sl-BEATs)
- Nearest average of the true class, all earlier labels known: 0.570 / 0.450. Averages 0.260 / 0.133, exact links 0.319 / 0.056.
- Telling same from different (AUC): one earlier window 0.73 / 0.63, average of ten 0.86 / 0.72. Links cannot use this.
- The best limit for each recording, chosen with labels: averages 0.354 / 0.235.
- The commonest mistake of both rules is joining a wrong group: 46 to 61% of one-class windows. Several sounds at once: 49% / 24% of windows.

## Rules tried (`grid.py`, `pick.py`; settings chosen on one tuning set, scored on the other; mean over 4 models and both directions)
| Rule | Score | Tuned on both |
|---|---|---|
| Exact links | 0.075 | 0.127 |
| Averages, fixed limit | 0.074 | 0.143 |
| **Averages, own limit** | **0.123** | 0.137 |
| The same, doubtful rows left out of the average | 0.114 | 0.144 |
| The same, several averages per colour | 0.084 | 0.118 |
| Limit grows with group size (Links, 2018) | 0.115 | 0.132 |
| Own scale per group (as z-norm in speaker recognition) | 0.083 | 0.109 |
| Likelihood ratio, scale from earlier recordings | 0.122 | 0.142 |
| Likelihood ratio, scale measured live | 0.082 | 0.141 |
| k-means with hindsight, told the number | 0.128 | 0.128 |

A likelihood ratio in learned directions (`study.py`) did not transfer: 0.64 to 0.85 on the set it learned from with labels, 0.03 to 0.17 on the other.
Own limit was taken because one setting (0.5 deviations, no bonus) won in both directions. Averages and scales known beforehand come from both tuning
sets without labels, so "the other set" is not wholly unseen. Differences between the top rules are small and have no interval.

## The rule (`rule/src/live.rs`)
Centre the row by the average so far; cosine to each group's average; join the closest if cosine >= mean + 0.5 deviations of the cosines between rows
30 or more apart in this recording (blended with a prior worth 60 rows), else open a group. Keeps the averages and at most 64 rows.
Cost with 11 groups, 768 numbers: about 5,600 cycles, 17,900 instructions a window. A CLAP vector costs 359 M cycles.
The ideas are known (leader algorithm, score normalisation). We found no published live test on field recordings scored on returning sounds.

## Test (`final.py`, `plan.json` frozen first, scored once, `results.json`)
| Model | Set | Own limit | Averages | fastscan links | minus averages (95%) | minus links (95%) |
|---|---|---|---|---|---|---|
| sl-BEATs (main) | streets, 7 | 0.082 | 0.121 | -0.025 | -0.039 (-0.077 to -0.007) | +0.108 (+0.049 to +0.161) |
| | coffee, 23 | 0.273 | 0.259 | 0.147 | +0.013 (-0.010 to +0.038) | +0.125 (+0.052 to +0.197) |
| | Sierra, 79 | 0.252 | 0.232 | 0.122 | +0.020 (-0.009 to +0.050) | +0.130 (+0.084 to +0.175) |
| Perch 2 | streets | -0.004 | -0.014 | -0.002 | +0.010 (-0.075 to +0.104) | -0.003 (-0.108 to +0.115) |
| | coffee | 0.293 | 0.267 | 0.161 | +0.026 (-0.007 to +0.061) | +0.132 (+0.057 to +0.213) |
| | Sierra | 0.250 | 0.256 | 0.221 | -0.006 (-0.038 to +0.024) | +0.029 (-0.014 to +0.072) |
| CLAP unfused | streets | 0.041 | 0.044 | 0.049 | -0.003 (-0.028 to +0.030) | -0.009 (-0.072 to +0.043) |
| | coffee | 0.127 | 0.145 | 0.113 | -0.017 (-0.049 to +0.012) | +0.014 (-0.020 to +0.048) |
| | Sierra | 0.136 | 0.150 | 0.126 | -0.015 (-0.037 to +0.007) | +0.010 (-0.022 to +0.041) |
| EAT | streets | 0.118 | 0.154 | 0.051 | -0.036 (-0.090 to +0.004) | +0.067 (-0.002 to +0.116) |
| | coffee | 0.090 | 0.101 | 0.042 | -0.010 (-0.024 to +0.003) | +0.048 (+0.015 to +0.083) |
| | Sierra | 0.072 | 0.071 | 0.072 | +0.001 (-0.018 to +0.022) | +0.000 (-0.031 to +0.031) |

Averages and links had their settings chosen for each model; own limit has one for all. These test sets had been scored before with the other rules,
never with this one. After scoring, `final.py` got a guard so that it can be imported; its hash in `plan.json` is the one before that.

## A few labels (`hints.py`, after the test, description only)
Nearest average of the first k labelled windows of each class. In brackets the own-limit rule on the same pairs.

| | 1 label | 3 labels | 10 labels | all earlier |
|---|---|---|---|---|
| sl-BEATs streets | 0.214 (0.085) | 0.230 (0.081) | 0.210 (0.099) | 0.420 |
| sl-BEATs coffee | 0.295 (0.275) | 0.344 (0.278) | 0.373 (0.268) | 0.555 |
| sl-BEATs Sierra | 0.318 (0.254) | 0.323 (0.251) | 0.354 (0.261) | 0.604 |
| Perch 2 streets | 0.132 (-0.006) | 0.140 (-0.017) | 0.171 (-0.061) | 0.477 |
| Perch 2 coffee | 0.352 (0.296) | 0.400 (0.302) | 0.440 (0.302) | 0.624 |
| Perch 2 Sierra | 0.366 (0.254) | 0.421 (0.253) | 0.473 (0.252) | 0.658 |

Optimistic: labels are correct, every new class is announced, and only windows with one sound are coloured. On Powdermill birds one label did not
help (0.232 against 0.291; Perch 2 no help up to ten). No intervals were computed.
