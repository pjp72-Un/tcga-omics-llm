"""Tests for the embedding probe. Uses a tiny random model, no dataset needed."""

import json
from dataclasses import asdict

import numpy as np
import pytest
import torch

from omics_llm.model import ModelConfig, OmicsTransformer
from omics_llm.probe import embed, fit_probe, load_run
from omics_llm.tokenizer import QuantileBinTokenizer
from omics_llm.train import add_cls


def make_model() -> OmicsTransformer:
    torch.manual_seed(0)
    config = ModelConfig(
        vocab_size=7, seq_len=9, n_bins=4, d_model=16, n_heads=2, n_layers=1
    )
    return OmicsTransformer(config)


def make_ids(n_samples: int = 20) -> torch.Tensor:
    bins = np.random.default_rng(0).integers(4, size=(n_samples, 8))
    return add_cls(bins, cls_id=5)


@pytest.mark.parametrize("pooling", ["cls", "mean"])
def test_embed_gives_one_vector_per_patient(pooling):
    embeddings = embed(make_model(), make_ids(), pooling, batch_size=8)

    assert embeddings.shape == (20, 16)
    assert np.isfinite(embeddings).all()


def test_embed_does_not_depend_on_batch_size():
    model, ids = make_model(), make_ids()

    small = embed(model, ids, batch_size=3)
    large = embed(model, ids, batch_size=20)

    np.testing.assert_allclose(small, large, atol=1e-5)


def test_embed_rejects_unknown_pooling():
    with pytest.raises(ValueError):
        embed(make_model(), make_ids(), pooling="max")


def test_fit_probe_separates_easy_classes():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 50)
    x = rng.normal(size=(150, 3))
    x[np.arange(150), y] += 6.0

    probe = fit_probe(x, y)

    assert probe.score(x, y) > 0.95


def test_load_run_restores_the_saved_model(tmp_path):
    model = make_model()
    values = np.random.default_rng(0).normal(size=(50, 8)).astype(np.float32)
    tokenizer = QuantileBinTokenizer(n_bins=4).fit(values)
    tokenizer.save(tmp_path / "tokenizer.npz")
    torch.save(model.state_dict(), tmp_path / "model.pt")
    settings = {"model": asdict(model.config), "training": {"seed": 0}}
    (tmp_path / "config.json").write_text(json.dumps(settings))

    loaded, loaded_tokenizer, training = load_run(tmp_path)

    ids = make_ids()
    np.testing.assert_allclose(embed(loaded, ids), embed(model, ids))
    assert loaded_tokenizer.n_bins == 4
    assert training == {"seed": 0}
