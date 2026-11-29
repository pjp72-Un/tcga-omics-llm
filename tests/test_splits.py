"""Tests for the train/val/test split. Uses synthetic labels, no dataset needed."""

import numpy as np

from omics_llm.baseline import run_baselines
from omics_llm.splits import split_indices


def make_labels() -> np.ndarray:
    labels = np.repeat([0, 1, 2, 3], [400, 300, 200, 100])
    return np.random.default_rng(0).permutation(labels)


def test_splits_cover_every_sample_once():
    labels = make_labels()
    train, val, test = split_indices(labels)

    combined = np.concatenate([train, val, test])
    assert sorted(combined) == list(range(len(labels)))
    assert len(val) == 150
    assert len(test) == 150


def test_splits_are_stratified():
    labels = make_labels()
    overall = np.bincount(labels) / len(labels)

    for part in split_indices(labels):
        share = np.bincount(labels[part]) / len(part)
        np.testing.assert_allclose(share, overall, atol=0.01)


def test_splits_depend_only_on_seed():
    labels = make_labels()
    first = split_indices(labels, seed=1)
    again = split_indices(labels, seed=1)
    other = split_indices(labels, seed=2)

    for a, b in zip(first, again, strict=True):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(first[2], other[2])


def test_baselines_learn_an_easy_problem():
    labels = make_labels()
    rng = np.random.default_rng(0)
    x = rng.normal(size=(len(labels), 8)).astype(np.float32)
    x[np.arange(len(labels)), labels] += 5.0

    results = run_baselines(x, labels)

    for by_split in results.values():
        assert by_split["test"]["accuracy"] > 0.9
        assert by_split["test"]["macro_f1"] > 0.9
