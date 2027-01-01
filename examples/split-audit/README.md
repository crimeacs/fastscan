# Does a test molecule have a close training neighbor?

Find every train–test pair whose 2,048-bit Morgan fingerprints have binary Tanimoto
similarity **at least 0.8**. Get a CSV of original IDs and scores, ranked by similarity.
Keep the input files unchanged.

[Open in Colab](https://colab.research.google.com/github/crimeacs/fastscan/blob/main/examples/split-audit/audit.ipynb) ·
[Read the executed notebook](audit.ipynb) · [Inspect the script](audit.py)

## Try the public benchmark

With [uv](https://docs.astral.sh/uv/), run this from a directory where you can create `neighbors.csv`.
The URL pins the script to a specific source revision.

```sh
uv run --script https://raw.githubusercontent.com/crimeacs/fastscan/b148c0ca08c83269f60366f9201fed14e51c6119/examples/split-audit/audit.py --demo
```

The demo downloads and checks the [Open Graph Benchmark](https://ogb.stanford.edu/docs/graphprop/)
[ogbg-mollipo v1 archive](https://snap.stanford.edu/ogb/data/graphproppred/csv_mol_download/lipophilicity.zip).
It uses the published scaffold split and ignores the target values and 420 validation rows.
With Fastscan 0.8.0 and RDKit 2026.09.3 we got

```text
51/420 test molecules (12.1%) have a training neighbor.
94 pairs written to neighbors.csv
RDKit checked all 1,411,200 cross-split pairs. IDs agree.
```

The [notebook](audit.ipynb) also shuffles the same 4,200 records with seeds 0–4 and keeps
3,360 training, 420 test and 420 validation rows per split. The five counts of test molecules
with close training neighbors were **100, 107, 99, 103 and 101**. These are descriptive
results for this dataset and fingerprint definition. No model was trained.

### Why inspect the pairs?

![Two pairs of molecules with identical fingerprints but different ring sizes. Training molecules on the left and test molecules on the right.](../../docs/assets/split-neighbors.png)

Two pairs scored **1.0** despite different canonical SMILES. Look at the left ring of
the top pair. One has six atoms, the other five. A fingerprint can lose that distinction.
If the task rewards generalization to unfamiliar chemistry, inspect the closest pairs
and report performance separately for test molecules with and without a close neighbor.
A similar training neighbor alone does not establish leakage or justify removing a record.

## Audit your own CSVs locally

Use Python 3.10+ with `audit.py` from this folder. To get just the script and its dependencies, run

```sh
curl -fsSLO https://raw.githubusercontent.com/crimeacs/fastscan/b148c0ca08c83269f60366f9201fed14e51c6119/examples/split-audit/audit.py
python -m pip install "fastscan[rdkit]==0.8.0"
```

Each file needs a header, a unique ID per record within the file, and SMILES.

```csv
id,smiles
a,CCO
b,CCN
```

```sh
python audit.py train.csv test.csv --output pairs.csv
```

For different column names, add `--id compound_id --smiles canonical_smiles`.
With your own CSVs the script makes no network requests. Inputs must contain valid
RDKit-readable structures. The script stops on malformed structures, duplicate or missing
IDs and existing output files. Use a fresh filename each run.

| Column | Meaning |
|---|---|
| `test_id`, `train_id` | Source IDs, even if both files use the same ID namespace |
| `tanimoto` | RDKit score for the reported pair |
| `same_canonical_smiles` | Whether RDKit generated identical canonical SMILES |

The audit uses radius 2, 2,048 bits, no chirality and RDKit default parsing. It performs
no extra salt removal, tautomer standardization or structure normalization.
Choose preprocessing appropriate to your task. Exactness applies to these fingerprints.

**For CI**, add `--fail-on-match` if your own policy forbids all such neighbors.
Exit 0 means success, 1 means matches under that policy, and 2 indicates an input or
argument error. Check the log and CSV before acting. For small datasets, `--verify`
independently compares every train–test combination with RDKit.

**Scale.** Fastscan materializes the complete self-join before selecting cross-split pairs.
Large duplicate families can exhaust memory. There is a combined limit of 8,388,607 rows.
The demo illustrates a workflow, without claiming a speed advantage over RDKit at this size.

[Report a result or a blocker](https://github.com/crimeacs/fastscan/issues/new?template=field-report.yml).
Share counts and the decision the audit helped you make. Leave private IDs and structures out.
