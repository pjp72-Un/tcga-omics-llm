"""Tests for cross-modal imputation. Uses synthetic tokens, no dataset needed."""

import numpy as np
import torch

from omics_llm.impute import column_correlations, imputation_scores, impute
from omics_llm.model import ModelConfig, OmicsTransformer
from omics_llm.train import add_cls, pretrain

N_BINS = 4
MASK_ID = 4
CLS_ID = 5


def make_model() -> OmicsTransformer:
    torch.manual_seed(0)
    config = ModelConfig(
        vocab_size=7, seq_len=9, n_bins=N_BINS, d_model=16, n_heads=2, n_layers=1
    )
    return OmicsTransformer(config)


def make_ids(n_samples: int = 200) -> torch.Tensor:
    bins = np.random.default_rng(0).integers(N_BINS, size=(n_samples, 1))
    return add_cls(np.repeat(bins, 8, axis=1), CLS_ID)


def hidden_half() -> torch.Tensor:
    return torch.tensor([False] + [True] * 4 + [False] * 4)


def test_impute_returns_probabilities_for_the_hidden_slots():
    probabilities = impute(make_model(), make_ids(10), hidden_half(), MASK_ID)

    assert probabilities.shape == (10, 4, N_BINS)
    assert np.allclose(probabilities.sum(axis=-1), 1.0, atol=1e-5)


def test_impute_ignores_the_hidden_values_and_batches_cleanly():
    model, ids, hidden = make_model(), make_ids(10), hidden_half()
    changed = ids.clone()
    changed[:, 1:5] = (changed[:, 1:5] + 1) % N_BINS

    first = impute(model, ids, hidden, MASK_ID)

    assert np.allclose(first, impute(model, changed, hidden, MASK_ID))
    assert np.allclose(
        first, impute(model, ids, hidden, MASK_ID, batch_size=3), atol=1e-5
    )


def test_trained_model_imputes_a_hidden_group():
    model, ids = make_model(), make_ids()
    groups = torch.tensor([-1] + [0] * 4 + [1] * 4)
    pretrain(
        model,
        ids[:160],
        ids[160:],
        MASK_ID,
        epochs=30,
        batch_size=16,
        peak_lr=3e-3,
        mask_prob=0.3,
        groups=groups,
        group_prob=0.5,
    )

    probabilities = impute(model, ids[160:], hidden_half(), MASK_ID)

    predicted = probabilities.argmax(axis=-1)
    assert (predicted == ids[160:, 1:5].numpy()).mean() > 0.9


def test_column_correlations_are_per_column():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(500, 3))
    b = np.column_stack([a[:, 0], -a[:, 1], rng.normal(size=500)])

    correlations = column_correlations(a, b)

    assert np.allclose(correlations[:2], [1.0, -1.0])
    assert abs(correlations[2]) < 0.2


def test_imputation_scores_count_exact_and_near_bins():
    true_ids = np.array([[0, 1], [2, 3], [1, 1], [3, 0]])
    predicted_ids = np.array([[0, 2], [2, 0], [1, 1], [3, 0]])
    values = np.arange(8, dtype=float).reshape(4, 2)

    result = imputation_scores(values, values, true_ids, predicted_ids)

    assert result["accuracy"] == 0.75
    assert result["within_one"] == 0.875
    assert np.isclose(result["correlation"], 1.0)
