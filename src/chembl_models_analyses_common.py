"""Small shared helper for the ChEMBL/PubChem pathogen-model scripts.

Used by ``x02_pathogen_model_summary_table.py``. The applicability-domain scripts that also shared this
module (``xx_chembl_models_drugbank.py``, ``xx_chembl_models_reflib.py``) and their helpers (consensus
threshold rebuilt from ``12b_k_star.json``, SMILES filtering, summary merging, comparison plots) were
removed on 2026-12-05: LazyQSAR 3.9.2 calibrates every sub-model so its 0.65 cutoff admits about 1% of
drug-like chemistry, and step 17 covers distance to the training data.
"""

import os


def require(path, hint):
    """Return ``path`` if it exists, else raise FileNotFoundError with ``hint``.

    Parameters
    ----------
    path : str
        File that must exist.
    hint : str
        How to produce it, appended to the error message.

    Returns
    -------
    str
        ``path``, unchanged.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found.\n  {hint}")
    return path
