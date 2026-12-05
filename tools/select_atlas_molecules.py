"""One-off helper: build ``config/atlas_molecules.csv``, the example molecules for the atlas.

Source: ChEMBL REST API, approved small molecules (``max_phase = 4``), pulled live; the release is
printed and written to the output's header comment file. Anti-infective class comes from the WHO ATC
code ChEMBL stores for each molecule (J01 antibacterial, J04 antimycobacterial, P01 antiprotozoal,
J02 / D01 antifungal, P02 anthelmintic).

The reference library is never modified or canonicalised. Each ChEMBL parent molecule is reduced to
a flat (no stereo) RDKit canonical SMILES on the ChEMBL side and looked up by EXACT string in the
library's ``input`` column; a molecule that is not found is simply left out (this is for finding
examples, not for maximising coverage).

Selection (sign-off 2026-11-30, random picks seeded with ``RANDOM_SEED``):
  * every anti-infective found in the library;
  * ``N_CONTRAST`` random withdrawn-or-black-box drugs that are not anti-infectives;
  * ``N_CONTRAST`` random drugs that are none of the above.

    python tools/select_atlas_molecules.py
"""

import json
import os
import sys
import time
import urllib.request

import pandas as pd
from rdkit import Chem, RDLogger

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from airtable_utils import prediction_version  # noqa: E402
from default import ISAURA_PREDS_SUBDIR, RANDOM_SEED  # noqa: E402

RDLogger.DisableLog("rdApp.*")

N_CONTRAST = 30
CHEMBL = "https://www.ebi.ac.uk"
ATC_GROUPS = [
    ("J01", "antibacterial"),
    ("J04", "antimycobacterial"),
    ("P01", "antiprotozoal"),
    ("J02", "antifungal"),
    ("D01", "antifungal"),
    ("P02", "anthelmintic"),
]
library_path = os.path.join(
    root, "..", "data", "processed", ISAURA_PREDS_SUBDIR, f"eos18ie_{prediction_version('eos18ie')}.csv"
)
out_path = os.path.join(root, "..", "config", "atlas_molecules.csv")


def fetch_approved():
    """Download approved small molecules from ChEMBL (name, ATC, flags, structure)."""
    status = json.load(
        urllib.request.urlopen(f"{CHEMBL}/chembl/api/data/status.json", timeout=60)
    )
    print(f"ChEMBL {status['chembl_db_version']} ({status['chembl_release_date']})")
    url = (
        f"{CHEMBL}/chembl/api/data/molecule.json?max_phase=4&molecule_type=Small%20molecule&limit=1000"
        "&only=molecule_chembl_id,pref_name,atc_classifications,molecule_structures,withdrawn_flag,black_box_warning"
    )
    out = []
    while url:
        for _ in range(3):
            try:
                page = json.load(urllib.request.urlopen(url, timeout=120))
                break
            except Exception as err:  # noqa: BLE001
                print("retry:", err)
                time.sleep(3)
        else:
            raise RuntimeError("ChEMBL request failed three times")
        out += page["molecules"]
        nxt = page["page_meta"]["next"]
        url = CHEMBL + nxt if nxt else None
    return out, status["chembl_db_version"], status["chembl_release_date"]


def parent_flat_smiles(smiles):
    """Largest fragment, flat canonical SMILES (the library's convention); None if unparsable."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    frags = sorted(
        Chem.GetMolFrags(mol, asMols=True),
        key=lambda m: m.GetNumHeavyAtoms(),
        reverse=True,
    )
    return Chem.MolToSmiles(frags[0], isomericSmiles=False)


def anti_infective_group(atc):
    """Comma-joined anti-infective classes for a ``;``-joined list of ATC codes ('' if none)."""
    found = {
        name
        for prefix, name in ATC_GROUPS
        for code in atc.split(";")
        if code.startswith(prefix)
    }
    return ",".join(sorted(found))


def main():
    mols, version, date = fetch_approved()
    rows = []
    for m in mols:
        smi = (m.get("molecule_structures") or {}).get("canonical_smiles")
        flat = parent_flat_smiles(smi) if smi else None
        if not flat:
            continue
        atc = ";".join(
            a if isinstance(a, str) else a.get("level5", "")
            for a in (m.get("atc_classifications") or [])
        )
        rows.append(
            {
                "chembl_id": m["molecule_chembl_id"],
                "name": m["pref_name"],
                "smiles": flat,
                "atc": atc,
                "group": anti_infective_group(atc),
                "withdrawn": bool(m.get("withdrawn_flag")),
                "black_box": m.get("black_box_warning") == 1,
            }
        )
    drugs = pd.DataFrame(rows).drop_duplicates("smiles")

    # Read-only lookup in the reference library by exact string.
    lib = pd.read_csv(library_path, usecols=["key", "input"])
    found = drugs.merge(lib, left_on="smiles", right_on="input", how="inner").drop(
        columns="input"
    )
    print(f"{len(drugs)} approved parents; {len(found)} found in the reference library")

    anti = found[found["group"] != ""].assign(role="anti-infective")
    rest = found[found["group"] == ""]
    flagged = rest[rest["withdrawn"] | rest["black_box"]]
    neutral = rest[~(rest["withdrawn"] | rest["black_box"])]
    pick = [
        anti,
        flagged.sample(N_CONTRAST, random_state=RANDOM_SEED).assign(
            role="withdrawn-or-black-box"
        ),
        neutral.sample(N_CONTRAST, random_state=RANDOM_SEED).assign(
            role="other-approved"
        ),
    ]
    sel = pd.concat(pick).sort_values(["role", "group", "name"]).reset_index(drop=True)
    cols = [
        "key",
        "chembl_id",
        "name",
        "role",
        "group",
        "atc",
        "withdrawn",
        "black_box",
        "smiles",
    ]
    with open(out_path, "w") as f:
        f.write(
            f"# {version} ({date}); approved small molecules; seed {RANDOM_SEED}; see tools/select_atlas_molecules.py\n"
        )
        sel[cols].to_csv(f, index=False)
    print(sel["role"].value_counts().to_string())
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
