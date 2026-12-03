"""Load MLOmics (TCGA multi-omics) tables as samples x features DataFrames."""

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
# CNV's leading features are near-copies of each other, so it is sampled evenly.
SELECTION = {"mRNA": "first", "miRNA": "first", "Methy": "first", "CNV": "spread"}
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


def load_multi_omics(
    dataset: str = "Pan-cancer",
    omics: tuple[str, ...] = OMICS_TYPES,
    version: str = "Original",
) -> dict[str, pd.DataFrame]:
    """Load several modalities, keyed by name, with identical sample rows."""
    tables = {name: load_omics(dataset, name, version) for name in omics}
    samples = next(iter(tables.values())).index
    for name, table in tables.items():
        if not table.index.equals(samples):
            raise ValueError(f"{name} samples differ from {next(iter(tables))}")
    return tables


def select_features(table: pd.DataFrame, k: int, how: str = "first") -> pd.DataFrame:
    """Keep ``k`` columns: the leading ones, or ones evenly spaced over the table."""
    if k > table.shape[1]:
        raise ValueError(f"asked for {k} features, table has {table.shape[1]}")
    if how == "first":
        return table.iloc[:, :k]
    if how == "spread":
        columns = np.linspace(0, table.shape[1] - 1, k).round().astype(int)
        return table.iloc[:, columns]
    raise ValueError(f"how must be 'first' or 'spread', got {how!r}")


def load_joint(
    dataset: str = "Pan-cancer",
    omics: tuple[str, ...] = OMICS_TYPES,
    k: int = 128,
    version: str = "Original",
) -> pd.DataFrame:
    """Join ``k`` features from each modality into one samples x features table.

    The columns are a (modality, feature) MultiIndex.
    """
    tables = load_multi_omics(dataset, omics, version)
    chosen = {
        name: select_features(table, k, SELECTION[name])
        for name, table in tables.items()
    }
    return pd.concat(chosen, axis=1)


def load_table(
    dataset: str, omics: str | list[str] | tuple[str, ...], k: int = 128
) -> pd.DataFrame:
    """Load one modality in full, or ``k`` features from each of several."""
    names = (omics,) if isinstance(omics, str) else tuple(omics)
    if len(names) == 1:
        return load_omics(dataset, names[0])
    return load_joint(dataset, names, k)


def slot_groups(table: pd.DataFrame) -> np.ndarray:
    """Return each column's modality as an integer, 0 for a single modality."""
    if table.columns.nlevels == 1:
        return np.zeros(table.shape[1], dtype=np.int64)
    return pd.factorize(table.columns.get_level_values(0))[0].astype(np.int64)


def load_labels(dataset: str = "Pan-cancer", version: str = "Original") -> np.ndarray:
    """Load integer class labels, in the same sample order as ``load_omics``."""
    folder = dataset_dir(dataset, version)
    matches = sorted(folder.glob("*_label_num.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one label CSV in {folder}, found {len(matches)}"
        )
    return pd.read_csv(matches[0]).iloc[:, 0].to_numpy(dtype=np.int64)
