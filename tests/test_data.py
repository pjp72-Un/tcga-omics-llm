"""Smoke tests for the data loader. Skipped when the dataset isn't downloaded."""

import numpy as np
import pandas as pd
import pytest

from omics_llm.data import (
    DATA_ROOT,
    OMICS_TYPES,
    load_joint,
    load_labels,
    load_multi_omics,
    load_omics,
    load_table,
    select_features,
    slot_groups,
)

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


def test_pan_cancer_modalities_share_samples():
    tables = load_multi_omics("Pan-cancer")
    labels = load_labels("Pan-cancer")

    assert list(tables) == list(OMICS_TYPES)
    for table in tables.values():
        assert table.shape[0] == len(labels)
        assert table.columns.is_unique
        assert not table.isna().any().any()


def test_joint_table_has_k_features_per_modality():
    table = load_joint("Pan-cancer", k=8)

    assert table.shape == (len(load_labels("Pan-cancer")), 8 * len(OMICS_TYPES))
    modalities = table.columns.get_level_values(0)
    assert [(modalities == name).sum() for name in OMICS_TYPES] == [8] * 4


def test_load_table_and_slot_groups():
    single = load_table("Pan-cancer", "miRNA")
    joint = load_table("Pan-cancer", ["miRNA", "CNV"], k=4)

    assert single.equals(load_omics("Pan-cancer", "miRNA"))
    assert slot_groups(single).tolist() == [0] * single.shape[1]
    assert slot_groups(joint).tolist() == [0, 0, 0, 0, 1, 1, 1, 1]


def test_select_features_first_and_spread():
    table = pd.DataFrame(np.zeros((2, 10)), columns=list("abcdefghij"))

    assert list(select_features(table, 3).columns) == ["a", "b", "c"]
    assert list(select_features(table, 4, "spread").columns) == ["a", "d", "g", "j"]
    with pytest.raises(ValueError):
        select_features(table, 11)


def test_unknown_dataset_raises():
    with pytest.raises(FileNotFoundError):
        load_omics("NOPE", "mRNA")
