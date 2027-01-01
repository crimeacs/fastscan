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
