"""Step 30 - Supplementary Information Table 2: the MolPort compounds selected at the end of a branch, with every pipeline endpoint.

One row per compound in a leaf of the step 25 selection tree: malaria (molport_ab), broad spectrum (molport_acdf)
and narrow spectrum (molport_acde), in that order and in step 25 rank order. Columns: MolPort ID, standardized
SMILES (as scored by the models), the raw value of every model output that a step of the tree filters on
(``{model}_{vMajor}__{output}``, in step order), and one 0/1 column per branch.

Version labels: the Model Hub reset 87 models to v1 in December 2026 without changing their outputs. Steps 24 and 25
may still carry the earlier labels (such as eos4rta_v3), so the reset models are written here as v1.

MolPort IDs: step 25 leaves the ID empty in chunks where standardization dropped molecules, because the rows after
a drop shift. Here such an ID is recovered by structure among the few catalogue rows the compound can come from.
Then every ID, recovered or not, is looked up in the catalogue and its structure compared with the table's.
The script stops if any ID is missing, ambiguous, repeated or belongs to another structure.

Inputs
------
output/25_molport_selection_tree/25_molport_{ab,acdf,acde}_selection.csv   (branch members)
output/25_molport_selection_tree/25_tree_percentiles.csv                   (the columns the tree filters on)
output/25_molport_selection_tree/25_tree_counts.csv                        (expected compounds per branch)
tmp/molport_condensed/part_NNN.parquet                              (step 24: endpoint values)
data/raw/molport/Molport_Screening_Compounds_5.3M_smiles_ids.csv    (MolPort catalogue)
config/molport_chunk_sizes.csv                                      (rows per standardized chunk)
config/model_version_reset_20261217.csv                             (models reset to v1, and their earlier release)

Outputs
-------
output/30_molport_selection_table/supplementary_information_table_2.csv
"""

import os
import sys

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from chembl_models_analyses_common import require
from default import (
    MOLPORT_CHUNK_SIZE,
    MOLPORT_CHUNK_SIZES_FILE,
    MOLPORT_CONDENSED_SUBDIR,
    MOLPORT_LAST_CHUNK_SIZE,
    MOLPORT_N_CHUNKS,
    MOLPORT_N_COMPOUNDS,
    MOLPORT_SMILES_IDS_FILE,
)

recipes_dir = os.path.join(root, "..", "output", "25_molport_selection_tree")
condensed_dir = os.path.join(root, "..", "tmp", MOLPORT_CONDENSED_SUBDIR)
catalogue_path = os.path.join(
    root, "..", "data", "raw", "molport", MOLPORT_SMILES_IDS_FILE
)
chunk_sizes_path = os.path.join(root, "..", "config", MOLPORT_CHUNK_SIZES_FILE)
version_reset_path = os.path.join(
    root, "..", "config", "model_version_reset_20261217.csv"
)
output_dir = os.path.join(root, "..", "output", "30_molport_selection_table")
os.makedirs(output_dir, exist_ok=True)

BRANCHES = {  # table column -> step 25 dataset, in row order
    "malaria": "molport_ab",
    "broad_spectrum": "molport_acdf",
    "narrow_spectrum": "molport_acde",
}
DERIVED_COLUMNS = {
    "eos19mt_v3__any_class"
}  # step 25 summary of the classes, not a model output


def structure_key(smiles):
    """Canonical SMILES of the largest fragment, neutralized; None if the SMILES cannot be parsed."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = rdMolStandardize.LargestFragmentChooser().choose(mol)
    mol = rdMolStandardize.Uncharger().uncharge(mol)
    # Round trip, so that both sides get the same stereo perception.
    return Chem.CanonSmiles(Chem.MolToSmiles(mol))


def load_members():
    """Members of the three branches, with their chunk, row, SMILES and step 25 MolPort ID."""
    counts = pd.read_csv(
        require(os.path.join(recipes_dir, "25_tree_counts.csv"), "Run step 25.")
    )
    expected = counts.set_index("dataset")["compounds"]
    tables = []
    for branch, dataset in BRANCHES.items():
        path = require(
            os.path.join(recipes_dir, f"25_{dataset}_selection.csv"), "Run step 25."
        )
        table = pd.read_csv(path).sort_values("rank")
        if len(table) != expected[dataset]:
            sys.exit(
                f"{dataset}: {len(table)} compounds, 25_tree_counts.csv says {expected[dataset]}."
            )
        tables.append(
            table[["molport_id", "input", "chunk", "row"]].assign(branch=branch)
        )
    members = pd.concat(tables, ignore_index=True)
    if members.duplicated(["chunk", "row"]).any():
        sys.exit("A compound is in more than one branch.")
    return members


def read_endpoints(members, columns):
    """Endpoint values of the members, in their order, checking the SMILES of every row."""
    pieces = []
    for chunk, group in members.groupby("chunk"):
        path = require(
            os.path.join(condensed_dir, f"part_{chunk:03d}.parquet"), "Run step 24."
        )
        part = pd.read_parquet(path, columns=["row", "input", *columns]).set_index(
            "row"
        )
        piece = part.loc[group["row"]].set_index(group.index)
        if not (piece["input"] == group["input"]).all():
            sys.exit(
                f"Chunk {chunk}: SMILES differ between steps 24 and 25; rerun step 25."
            )
        pieces.append(piece[columns])
    return pd.concat(pieces).loc[members.index]


def current_labels(columns):
    """Map each endpoint column to its name with the model's version after the Model Hub reset."""
    reset = pd.read_csv(version_reset_path).set_index("model_id")[
        "release_before_reset"
    ]
    names = {}
    for column in columns:
        label, output = column.split("__", 1)
        model_id, version = label.split("_")
        if model_id in reset.index:
            if version not in (reset[model_id].split(".")[0], "v1"):
                sys.exit(
                    f"{column}: unexpected version, the reset list says {reset[model_id]}."
                )
            version = "v1"
        names[column] = f"{model_id}_{version}__{output}"
    if len(set(names.values())) != len(columns):
        sys.exit("Two endpoint columns have the same name after the version reset.")
    return names


def assign_molport_ids(members):
    """MolPort ID of every member: recovered where step 25 has none, and all checked by structure."""
    catalogue = pd.read_csv(
        require(catalogue_path, "eosvc download --path data/raw/molport"),
        usecols=["smiles", "collection_id"],
    )
    if len(catalogue) != MOLPORT_N_COMPOUNDS:
        sys.exit(
            f"Catalogue holds {len(catalogue):,} rows, expected {MOLPORT_N_COMPOUNDS:,}."
        )
    # The catalogue lists 9,087 IDs twice, each time with the same SMILES; one row per ID is enough.
    by_id = catalogue.drop_duplicates()
    if by_id["collection_id"].duplicated().any():
        sys.exit("The catalogue gives one MolPort ID to different structures.")
    n_rows = pd.read_csv(chunk_sizes_path).set_index("chunk")["n_rows"]

    ids = members["molport_id"].copy()
    missing = ids.isna()
    for i, m in members[missing].iterrows():
        raw_rows = (
            MOLPORT_LAST_CHUNK_SIZE
            if m["chunk"] == MOLPORT_N_CHUNKS - 1
            else MOLPORT_CHUNK_SIZE
        )
        dropped = raw_rows - n_rows[m["chunk"]]
        # A drop only ever moves a compound up, by at most the number of dropped molecules.
        start = m["chunk"] * MOLPORT_CHUNK_SIZE + m["row"]
        window = catalogue.iloc[start : start + dropped + 1]
        hits = window[window["smiles"].map(structure_key) == structure_key(m["input"])]
        if len(hits) != 1:
            sys.exit(f"{m['input']}: {len(hits)} catalogue matches, expected one.")
        ids[i] = hits["collection_id"].iloc[0]
    print(
        f"  MolPort IDs: {(~missing).sum()} from step 25, {missing.sum()} recovered by structure"
    )

    if ids.duplicated().any():
        sys.exit("Two compounds share a MolPort ID.")
    raw = by_id.set_index("collection_id")["smiles"].reindex(ids).tolist()
    wrong = [
        (molport_id, catalogue_smiles, smiles)
        for molport_id, catalogue_smiles, smiles in zip(ids, raw, members["input"])
        if structure_key(catalogue_smiles) is None
        or structure_key(catalogue_smiles) != structure_key(smiles)
    ]
    if wrong:
        sys.exit(
            "MolPort IDs whose catalogue structure differs:\n"
            + "\n".join(map(str, wrong))
        )
    print(f"  all {len(ids)} IDs have the table's structure in the MolPort catalogue")
    return ids


def main():
    """Build and write the table."""
    RDLogger.DisableLog("rdApp.*")
    members = load_members()
    tree = pd.read_csv(
        require(os.path.join(recipes_dir, "25_tree_percentiles.csv"), "Run step 25.")
    )
    columns = [c for c in tree["column"].drop_duplicates() if c not in DERIVED_COLUMNS]

    endpoints = read_endpoints(members, columns).rename(columns=current_labels(columns))
    table = pd.concat(
        [assign_molport_ids(members), members["input"].rename("smiles"), endpoints],
        axis=1,
    )
    for branch in BRANCHES:
        table[branch] = (members["branch"] == branch).astype(int)

    n_empty = int(table.isna().sum().sum())
    if n_empty:
        print(f"  WARNING: {n_empty} empty cells, left as they are")
    path = os.path.join(output_dir, "supplementary_information_table_2.csv")
    table.to_csv(path, index=False)
    print(f"  -> {path}  ({len(table)} compounds, {len(columns)} endpoints)")
    print(table[list(BRANCHES)].sum().to_string())


if __name__ == "__main__":
    main()
