#!/bin/sh
# Run in a new directory. The two pinned RDKit Python modules run in the comparison.
set -eu
fetch() {
    test ! -e "$1"
    curl -fsSL "https://raw.githubusercontent.com/$2" -o "$1"
    printf '%s  %s\n' "$3" "$1" | shasum -a 256 -c -
}
fetch EGFR_compounds_lipinski.csv volkamerlab/teachopencadd/834b9ff59af69e8ba8d42aae23e92c15eb734ef0/teachopencadd/talktorials/T007_compound_activity_machine_learning/data/EGFR_compounds_lipinski.csv 0095da98a0c8811d56cee7f8c5e24e9c1778d35c10308ceee1f993aae2fb3e7d
fetch chembl_drugs.csv datamol-io/datamol/69cea51b53f03ec08d541ec4f736457e55ba0649/datamol/data/chembl_drugs.csv 673813db8822a17a78adc05146d60bcf796bbe6161c1b991eabb86e63c71cdd4
fetch first_5K.smi rdkit/rdkit/a1fef4de7b288ac50d37ea9acab93ce976681c39/Data/NCI/first_5K.smi 91e71c015f14939837f2943dcc904f7c87e5a3a0124d82b05c28ad2f23004def
fetch base.py rdkit/rdkit/bb36b928669f59f8b7824c4af3a5ae389a816af3/rdkit/ML/Cluster/Butina.py b6028a319ad770bb07539c7d89912bf1357e62a4d9d3c79f6a817a32b5b6e56e
fetch pr.py rdkit/rdkit/9a7b495b789b2a138de76bc0ada83210227d38c3/rdkit/ML/Cluster/Butina.py e8fd65df56466d4d40e8112adc603da551ffea4ad670a36848ec4b5815b309a3
