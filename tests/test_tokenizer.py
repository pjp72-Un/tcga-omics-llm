"""Tests for the quantile-bin tokeniser. Uses synthetic values, no dataset needed."""

import numpy as np
import pytest

from omics_llm.tokenizer import QuantileBinTokenizer


def make_values(n_samples: int = 1600, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.column_stack(
        [
            rng.normal(size=n_samples),
            rng.exponential(size=n_samples),
            rng.normal(loc=50.0, scale=0.1, size=n_samples),
        ]
    ).astype(np.float32)


def test_ids_are_in_range_and_bins_are_equally_full():
    values = make_values()
    tokenizer = QuantileBinTokenizer(n_bins=16).fit(values)

    ids = tokenizer.encode(values)

    assert ids.shape == values.shape
    assert ids.dtype == np.int64
    assert ids.min() == 0
    assert ids.max() == 15
    for j in range(values.shape[1]):
        np.testing.assert_allclose(np.bincount(ids[:, j]), 100, atol=2)


def test_special_ids_do_not_overlap_value_bins():
    tokenizer = QuantileBinTokenizer(n_bins=16)

    special = [tokenizer.mask_id, tokenizer.cls_id, tokenizer.bos_id]

    assert special == [16, 17, 18]
    assert tokenizer.vocab_size == 19


def test_values_outside_the_training_range_go_to_the_end_bins():
    tokenizer = QuantileBinTokenizer(n_bins=16).fit(make_values())

    ids = tokenizer.encode(np.array([[-1e6, -1e6, -1e6], [1e6, 1e6, 1e6]]))

    assert ids.tolist() == [[0, 0, 0], [15, 15, 15]]


def test_decode_returns_a_value_from_the_same_bin():
    values = make_values()
    tokenizer = QuantileBinTokenizer(n_bins=16).fit(values)
    ids = tokenizer.encode(values)

    decoded = tokenizer.decode(ids)

    assert decoded.shape == values.shape
    np.testing.assert_array_equal(tokenizer.encode(decoded), ids)


def test_encode_before_fit_raises():
    with pytest.raises(RuntimeError):
        QuantileBinTokenizer().encode(make_values())


def test_save_and_load_round_trip(tmp_path):
    values = make_values()
    tokenizer = QuantileBinTokenizer(n_bins=8).fit(values)
    path = tmp_path / "tokenizer.npz"

    tokenizer.save(path)
    loaded = QuantileBinTokenizer.load(path)

    assert loaded.n_bins == 8
    np.testing.assert_array_equal(loaded.encode(values), tokenizer.encode(values))
