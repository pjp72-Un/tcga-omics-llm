"""Smoke tests for the data loader. Skipped when the dataset isn't downloaded."""

import numpy as np
import pytest

from omics_llm.data import DATA_ROOT, load_labels, load_omics

pytestmark = pytest.mark.skipif(
    not DATA_ROOT.is_dir(), reason="MLOmics data not downloaded"
)


def test_pan_cancer_mirna_matches_labels():
    table = load_omics("Pan-cancer", "miRNA")
    labels = load_labels("Pan-cancer")

    assert table.shape[0] == len(labels)
    assert table.dtypes.unique().tolist() == [np.float32]
    assert not table.isna().any().any()
    assert table.index[0].startswith("TCGA-")


def test_unknown_dataset_raises():
    with pytest.raises(FileNotFoundError):
        load_omics("NOPE", "mRNA")
