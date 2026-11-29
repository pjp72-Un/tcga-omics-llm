"""Load MLOmics (TCGA multi-omics) tables as samples x features DataFrames.

The raw CSVs are stored features x samples and are slow to parse (the
pan-cancer files are ~500 MB each), so the first load of each file writes a
Parquet copy under ``outputs/cache`` and later loads read that instead.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(
    os.environ.get(
        "MLOMICS_ROOT",
        PROJECT_ROOT / "data" / "Cancer-Multi-Omics-Benchmark" / "datasets",
    )
)
CACHE_DIR = PROJECT_ROOT / "outputs" / "cache"

OMICS_TYPES = ("mRNA", "miRNA", "Methy", "CNV")
TASK_DIRS = (
    "Classification_datasets",
    "Clustering_datasets",
    "Imputation_datasets",
)


def dataset_dir(dataset: str, version: str = "Original") -> Path:
    """Return the folder for e.g. ("Pan-cancer", "Original") or ("GS-BRCA", "Top")."""
    for task in TASK_DIRS:
        folder = DATA_ROOT / task / dataset / version
        if folder.is_dir():
            return folder
    raise FileNotFoundError(
        f"No dataset {dataset!r} with version {version!r} under {DATA_ROOT}. "
        "See data/README.md for download instructions."
    )


def load_omics(
    dataset: str = "Pan-cancer",
    omics: str = "mRNA",
    version: str = "Original",
) -> pd.DataFrame:
    """Load one modality as a float32 DataFrame of shape (samples, features).

    Values are z-scored per feature by the MLOmics authors.
    """
    if omics not in OMICS_TYPES:
        raise ValueError(f"omics must be one of {OMICS_TYPES}, got {omics!r}")
    folder = dataset_dir(dataset, version)
    matches = sorted(folder.glob(f"*_{omics}*.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one {omics} CSV in {folder}, found {len(matches)}"
        )
    csv_path = matches[0]

    cache_path = CACHE_DIR / dataset / version / f"{csv_path.stem}.parquet"
    if cache_path.exists() and cache_path.stat().st_mtime >= csv_path.stat().st_mtime:
        return pd.read_parquet(cache_path)

    table = pd.read_csv(csv_path, index_col=0, low_memory=False)
    table = table.T.astype(np.float32)
    table.index.name = "sample"
    table.columns.name = None
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(cache_path)
    return table


def load_labels(dataset: str = "Pan-cancer", version: str = "Original") -> np.ndarray:
    """Load integer class labels, in the same sample order as ``load_omics``."""
    folder = dataset_dir(dataset, version)
    matches = sorted(folder.glob("*_label_num.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one label CSV in {folder}, found {len(matches)}"
        )
    return pd.read_csv(matches[0]).iloc[:, 0].to_numpy(dtype=np.int64)
