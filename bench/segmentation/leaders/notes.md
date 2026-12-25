# fastscan against the leading tool of each field

Same recordings, same windows and same scoring code for both. The score is agreement with the true segments (adjusted mutual information): 0 is chance, 1 is perfect. "Difference" is fastscan minus leader, with a bootstrap interval over recordings.

**In short:** in 11 of the 13 kinds with at least five recordings, a leader is clearly ahead of fastscan. The exceptions are aftershocks (fastscan ahead, but its score is poor) and phone motion (no clear difference). The gap is smallest for meetings, server logs, sleep and plays, and largest for bacterial DNA and soundscapes. Three more kinds have only two or three recordings, too few to say.

TABLE

## How it was done

- Settings were chosen on development recordings and written to `leaders-plan.json` before the scored recordings were run. Tools without settings ran at their defaults. fastscan was not rescored.
- The leaders got the recordings and window centres, never the true labels. "What it was given" says which ones learned from labelled data elsewhere. fastscan uses no labels, but its voice fingerprint also starts from a pretrained speaker model.
- Code: `leaders/export.py`, `run_leader.py`, `score.py`, `report.py`.

## What to keep in mind

- **Meetings:** mean diarization error was 13.4% for DiariZen and 16.9% for fastscan, with the speech regions given. DiariZen was trained on the AMI collection. By the usual AMI split, ES2003a, ES2005a and TS3005a are training meetings and ES2011a, IB4001, IS1008a and TS3004a are validation meetings, so its score here may be flattering. Both methods are scored only on the given speech windows.
- **Bacterial DNA:** four of the six genomes were scored twice. The first time, my code read ISEScan's intermediate gene file and lost every mobile element. The tool's output did not change. FragGeneScan and the alignment library had to be ported to Apple chips.
- **Sleep:** the first scored run stopped after one night because my code could not line up the start times. The other seven ran after the fix.
- **Phone motion:** CLaP crashes when it finds no change; that is counted as one state for the whole recording (person 14, score 0). This rule was added after the crash.
- **Aftershocks:** EQTransformer expects three channels at 100 Hz and got one channel at 20 Hz, resampled. This is not its best case.
- **Human DNA:** RepeatMasker made the true labels, so it cannot be compared. Red is the leading kind of tool that uses no repeat library.
- **Heartbeats:** no open beat classifier with published weights was found, so there is no leader in the table.
- **Voices joined from readings:** DiariZen was built for real conversation. On one development pair it missed whole turns. Its batch size was cut from 32 to 4 to save memory; both development pairs gave the same output.
- **Music:** SongFormer was trained on about 15,000 songs, 4,314 of them a private set, so overlap with our songs cannot be ruled out. It ran on the graphics chip with its attention computed in slices, to save memory. Two whole development songs gave the same sections with and without the slices, and two 90-second clips the same on processor and graphics chip.
- Running times are not compared: the Mac was shared with other heavy jobs.

## Published figures of these tools

Measured by others on other data with other scores, so they cannot be set beside the table. They show what each field reports.

| Tool | Published result | Source |
|---|---|---|
| DiariZen | 13.3% diarization error over several collections, best open system there; the commercial PyannoteAI had 11.2% | [Benchmarking Diarization Models](https://arxiv.org/html/2509.26177v1) |
| SongFormer | section names right for 80.7% of the time (HarmonixSet part) and 89.1% (Chinese part), by its authors | [SongFormer](https://arxiv.org/html/2510.02797v2) |
| YASA | median accuracy 87.5% over test nights, by its authors | [Vallat and Walker](https://elifesciences.org/articles/70092) |
| Red | finds 62.8% of the known human repeats, by its author | [Girgis](https://bmcbioinformatics.biomedcentral.com/articles/10.1186/s12859-015-0654-5) |
| CLaP | best of the compared methods for finding states in time series, by its authors | [CLaP](https://arxiv.org/html/2504.01783v2) |

