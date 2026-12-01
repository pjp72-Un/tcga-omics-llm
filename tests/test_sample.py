"""Tests for sampling from a causal model. Uses synthetic tokens, no dataset needed."""

import numpy as np
import torch

from omics_llm.model import ModelConfig, OmicsTransformer
from omics_llm.sample import agreement, restore_order, sample
from omics_llm.train import pretrain

N_BINS = 4
BOS_ID = 6


def make_model() -> OmicsTransformer:
    torch.manual_seed(0)
    config = ModelConfig(
        vocab_size=7,
        seq_len=8,
        n_bins=N_BINS,
        d_model=16,
        n_heads=2,
        n_layers=1,
        dropout=0.0,
        causal=True,
    )
    return OmicsTransformer(config)


def test_sample_returns_value_bins_for_every_slot():
    drawn = sample(make_model(), 10, BOS_ID, torch.Generator().manual_seed(0))

    assert drawn.shape == (10, 8)
    assert drawn.min() >= 0
    assert drawn.max() < N_BINS


def test_sample_is_reproducible_and_batches_cleanly():
    model = make_model()

    first = sample(model, 10, BOS_ID, torch.Generator().manual_seed(1))
    again = sample(model, 10, BOS_ID, torch.Generator().manual_seed(1))
    batched = sample(model, 10, BOS_ID, torch.Generator().manual_seed(1), batch_size=4)

    assert torch.equal(first, again)
    assert batched.shape == (10, 8)


def test_samples_follow_the_training_pattern():
    model = make_model()
    bins = np.random.default_rng(0).integers(N_BINS, size=(200, 1))
    ids = torch.from_numpy(np.repeat(bins, 8, axis=1))
    pretrain(
        model,
        ids[:160],
        ids[160:],
        BOS_ID,
        objective="causal",
        epochs=20,
        batch_size=16,
        peak_lr=3e-3,
    )

    drawn = sample(model, 50, BOS_ID, torch.Generator().manual_seed(0))

    constant_rows = (drawn == drawn[:, :1]).all(dim=1).float().mean().item()
    assert constant_rows > 0.8
    assert len(drawn[:, 0].unique()) == N_BINS


def test_restore_order_undoes_the_permutation():
    rng = np.random.default_rng(0)
    ids = rng.integers(N_BINS, size=(5, 8))
    order = rng.permutation(8)

    assert np.array_equal(restore_order(ids[:, order], order), ids)


def test_agreement_separates_matching_from_shuffled_tables():
    rng = np.random.default_rng(0)
    shared = rng.normal(size=(2000, 1))
    scale = np.linspace(0.5, 2.0, 6)
    offset = np.arange(6)

    def table(n_rows: slice) -> np.ndarray:
        noise = rng.normal(size=(2000, 6))
        return ((shared + 0.5 * noise) * scale + offset)[n_rows]

    real, similar = table(slice(0, 1000)), table(slice(1000, 2000))
    shuffled = rng.permuted(similar, axis=0)

    close = agreement(real, similar)
    broken = agreement(real, shuffled)
    shifted = agreement(real, similar + scale)

    assert close["mean_gap"] < 0.15
    assert close["stds"] > 0.9
    assert broken["mean_gap"] < 0.15
    assert shifted["mean_gap"] > 0.5
    assert np.isfinite(close["correlations"])
