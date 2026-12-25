# Pretrained vectors for segmentation

**In short:** vectors of a pretrained sound model lift fastscan on soundscapes from 0.51 to 0.77 on nine clean recordings, level with the
leader that groups the same vectors (0.76). The vectors do this, not the new encoder and mostly not centring.

Agreement with the true segments (adjusted mutual information; 0 is chance, 1 perfect). "New" is `encode::Dense`, centred except for plays.

| Kind | Recordings | fastscan before | New | Exact cosine, centred | Leader, same vectors | New minus leader (95% interval) |
|---|---|---|---|---|---|---|
| Soundscapes, clean | 9 | 0.509 | 0.765 | 0.777 | 0.758 | +0.007 (-0.020 to +0.034) |
| Soundscapes, used before | 20 | 0.503 | 0.781 | 0.783 | 0.737 | +0.044 (+0.024 to +0.064) |
| Code projects, used before | 5 | 0.370 | 0.498 | 0.511 | 0.527 | -0.029 (-0.098 to +0.023) |
| Code languages, used before | 8 | 0.645 | 0.621 | 0.623 | 0.611 | +0.011 (-0.007 to +0.028) |
| Plays, used before | 8 | 0.151 | 0.185 | 0.212 | 0.228 | -0.043 (-0.064 to -0.019) |

## A stricter score, added later
AMI also rewards sounds that merely last: a clock that gives a new colour every 5 seconds gets 0.44 on the clean soundscapes and 0.47 on the
used ones. Counting only pairs of windows at least 30 s apart (`field/live.py`, `recognised()`; the clock gets 0, the truth 1), without new tuning:

| Soundscapes | fastscan before | New | Leader, same vectors |
|---|---|---|---|
| Clean, 9 recordings | 0.217 | 0.732 | 0.748 |
| Used before, 20 recordings | 0.224 | 0.765 | 0.707 |

## Centring
With settings tuned for each, centring gains 0.06 on soundscapes (clean +0.058, +0.021 to +0.093) and 0.05 on code languages, and nothing clear on
projects or plays. But most of the soundscape gain is the setting: with the *same* setting, own average minus none is +0.011 (-0.006 to +0.030)
on the clean recordings and +0.015 (-0.003 to +0.032) on the others. An average known beforehand (from the tuning recordings) scored
0.785 clean and 0.759 used; that of the first 30 seconds 0.768 and 0.753; the recording's own 0.765 and 0.781. This check was made after scoring.

## The encoder
New minus `fly_f32`, both centred: clean soundscapes -0.019 (-0.036 to -0.002), used -0.003, projects -0.029 (-0.046 to -0.012), languages +0.027
(+0.001 to +0.055), plays -0.021 (-0.033 to -0.011). Not centred, soundscapes: -0.067 clean, -0.034 used. Its price does not matter here: a CLAP
window costs 359 million cycles and 0.9 billion instructions, a code 15,000 cycles (`fly_f32` 150,000).

## How
- Vectors: `laion/larger_clap_general` for sound, `Qwen3-Embedding-0.6B` for text, made as in `leaders/run_leader.py`. The leader's scores
  came out identical to those in `results-leaders.json`.
- Settings were chosen on the tuning recordings, then frozen in `pretrained/plan.json`; every recording was scored once. After scoring, only a
  comment in `src/encode.rs` changed.
- The clean soundscapes are joined from 270 ESC-50 clips that no earlier mix used, with the same recipe. They are artificial, six kinds each.
- The leader for soundscapes always makes six groups, which is the true number in nearly every mix. fastscan is not told.
- Grouping compares every pair of codes exactly. fastscan's fast search was not used or tested. The average is over the whole recording, so the scores are not live.
- Code: `pretrained/{embed,clean,score,live,cost}.py`, `pretrained/bridge`.
