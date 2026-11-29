"""Tests for masked pretraining. Uses synthetic tokens, no dataset needed."""

import math

import numpy as np
import pytest
import torch

from omics_llm.model import ModelConfig, OmicsTransformer
from omics_llm.train import add_cls, learning_rate, mask_tokens, pretrain

N_BINS = 4
MASK_ID = 4
CLS_ID = 5
VOCAB_SIZE = 7


def make_ids(n_samples: int = 200, n_features: int = 10) -> torch.Tensor:
    rng = np.random.default_rng(0)
    bins = rng.integers(N_BINS, size=(n_samples, 1))
    return add_cls(np.repeat(bins, n_features, axis=1), CLS_ID)


def test_add_cls_prepends_one_slot():
    ids = add_cls(np.zeros((3, 5), dtype=np.int64), CLS_ID)

    assert ids.shape == (3, 6)
    assert ids[:, 0].tolist() == [CLS_ID] * 3
    assert ids[:, 1:].sum() == 0


def test_mask_tokens_hides_the_requested_share():
    ids = make_ids(n_samples=2000)
    generator = torch.Generator().manual_seed(0)

    inputs, is_masked = mask_tokens(ids, MASK_ID, 0.15, generator)

    assert not is_masked[:, 0].any()
    assert is_masked[:, 1:].float().mean().item() == pytest.approx(0.15, abs=0.01)
    assert (inputs[is_masked] == MASK_ID).all()
    assert (inputs[~is_masked] == ids[~is_masked]).all()


def test_learning_rate_warms_up_then_decays():
    rates = [learning_rate(step, 100, 10, peak=1.0) for step in range(100)]

    assert rates[0] == pytest.approx(0.1)
    assert max(rates) == pytest.approx(1.0)
    assert rates.index(max(rates)) in (9, 10)
    assert rates[-1] < 0.01
    assert rates[10:] == sorted(rates[10:], reverse=True)


@pytest.mark.parametrize("bottleneck", [False, True])
def test_pretraining_learns_a_predictable_pattern(tmp_path, bottleneck):
    torch.manual_seed(0)
    ids = make_ids()
    train_ids, val_ids = ids[:160], ids[160:]
    config = ModelConfig(
        vocab_size=VOCAB_SIZE,
        seq_len=ids.shape[1],
        n_bins=N_BINS,
        d_model=16,
        n_heads=2,
        n_layers=1,
        dropout=0.0,
        bottleneck=bottleneck,
    )
    model = OmicsTransformer(config)

    history = pretrain(
        model,
        train_ids,
        val_ids,
        MASK_ID,
        epochs=15,
        batch_size=16,
        peak_lr=3e-3,
        mask_prob=0.3,
        run_dir=tmp_path,
    )

    assert len(history) == 15
    assert history[-1]["val_loss"] < 0.2 < math.log(N_BINS)
    assert history[-1]["val_accuracy"] > 0.95
    assert (tmp_path / "model.pt").exists()
    assert (tmp_path / "metrics.csv").read_text().count("\n") == 16
