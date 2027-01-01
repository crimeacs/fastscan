# Can a sparse neighbor graph reproduce Butina clustering?

These experiments use three public datasets. Run on macOS or Linux with Python 3.12.
From this folder, in a fresh virtual environment, run

```sh
python -m pip install fastscan==0.8.0 rdkit==2026.9.3 numpy==2.6.0 scikit-learn==1.10.0 datamol==0.13.0
mkdir inputs && cd inputs
sh ../fetch.sh
python ../compare.py lesson
python ../check.py
python ../repeat.py
```

[fetch.sh](fetch.sh) pins the data and two Python versions of RDKit's Butina module by commit and SHA-256.
Inspect the modules before running them. To run just the lesson, skip Datamol and the last two commands.
Eight NCI records produce RDKit valence errors and are skipped consistently. No source data is redistributed.

## TeachOpenCADD T007

Following [the notebook](https://github.com/volkamerlab/teachopencadd/blob/834b9ff59af69e8ba8d42aae23e92c15eb734ef0/teachopencadd/talktorials/T007_compound_activity_machine_learning/talktorial.ipynb),
use its CSV order, 20% test split, seed 22 and positive label pIC50 ≥ 6.3.
The default model uses MACCS. Grouping by the exact MACCS bit string found 352 cross-split pairs
covering 243 of 927 test compounds. Of those 352 pairs, 57 have opposite labels.

A separate similarity check uses the notebook's Morgan radius 2 option (2,048 bits, no chirality).
Fastscan found 1,291 train–test pairs at Tanimoto ≥ 0.8 covering 458 test compounds.
Exhaustive RDKit agreed on all pair IDs. 166 pairs had opposite labels.
The lesson command prints the four summary lines and a CSV of all Morgan hits.

Try CHEMBL250130 (train, R, pIC50 8.52) and CHEMBL403785 (test, S, 5.59).
They have identical MACCS keys and a Morgan score of 1.0. With chirality enabled the score is 0.8873.
Identical model inputs cannot distinguish the two labels. This illustrates representation limits.
It establishes neither data leakage nor an explanation for the activity difference.

## Datamol and RDKit

[compare.py](compare.py) uses the default Butina order with reordering disabled.
For nonempty binary fingerprints, distance ≤ 0.2 means Tanimoto ≥ 0.8.
Every point is its own neighbor. Dropping that one entry per point leaves the degree order unchanged.
Sort centers by decreasing degree then decreasing index, visit unseen neighbors in increasing index order,
and skip any center already assigned. This includes isolated points at the end.
Exact neighbor lists therefore suffice to reproduce every cluster, including tie breaks and member order.

Both graph variants store only qualifying edges. The stream variant checks every pair with RDKit,
retaining hits one row at a time. The Fastscan variant uses one thread to generate edges.
[check.py](check.py) independently verifies all edge IDs. [repeat.py](repeat.py) compares SHA-256
of every ordered cluster list in each fresh process and stops on disagreement.
The graph approach still has quadratic output for dense neighborhoods. The prototype only targets
nonempty 2,048-bit binary fingerprints and this one cutoff.

* Datamol uses all 1,935 rows of chembl_drugs.csv and the installed 0.13.0 dm.cluster_mols default.
  All methods start with parsed molecules, use dm.to_fp (Morgan radius 3), and include fingerprinting
  and grouping molecules. Compare cluster indices and membership, without requiring identical container types.
  The 81 qualifying edges give 1,858 clusters.
* RDKit uses 4,991 of 4,999 NCI first_5K.smi rows. All methods start with radius 2 Morgan fingerprints.
  For [PR 10071](https://github.com/rdkit/rdkit/pull/10071) base and head we include constructing
  the Python list of 12,452,545 distances and calling ClusterData. The graph runs use 668 edges.
  All paths yield 4,593 clusters. The graph runs bypass ClusterData and measure a different API.

### Measurements on Apple M5 Max

Python 3.12.16, macOS, pinned packages above. Seven shuffled blocks after one warmup block,
fresh processes, one Fastscan thread. Medians and observed wall-time ranges are descriptive
on a busy machine. Counters are process deltas from Darwin proc_pid_rusage v4 around the timed work.
Peak RSS covers the whole process, including imports. Off macOS the counter placeholders are zero.
Graph means Fastscan plus the Python clustering step. Stream uses RDKit plus the same clustering step.

| Path | ms | Range (ms) | Peak MiB | Billion instructions | Billion cycles |
|---|---:|---:|---:|---:|---:|
| datamol default | 596.74 | 509.43–847.22 | 396.1 | 7.590 | 1.351 |
| datamol graph | 98.36 | 74.41–119.21 | 215.0 | 1.099 | 0.214 |
| datamol stream | 454.36 | 402.81–583.79 | 214.9 | 6.605 | 1.041 |
| rdkit base | 3062.04 | 2321.19–3915.90 | 1303.2 | 40.588 | 6.757 |
| rdkit graph | 159.00 | 125.93–183.33 | 143.6 | 1.401 | 0.364 |
| rdkit pr | 2817.61 | 2187.17–3561.37 | 804.2 | 39.451 | 6.431 |
| rdkit stream | 2695.07 | 2082.01–3501.71 | 135.9 | 39.292 | 5.974 |

[Raw rows](results.txt) contain block (0 is warmup), dataset, method, rows, clusters,
edge count where available, seconds, peak MiB, instructions, cycles and ordered cluster SHA-256.
Streaming used the least memory. The PR reduced peak memory while preserving its condensed input API.
The largest savings here come from omitting the distance matrix entirely on sparse inputs.
These results do not establish a speedup for other cutoffs, denser data or the general RDKit API.
