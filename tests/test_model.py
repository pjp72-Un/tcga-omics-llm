"""Tests for the hand-written transformer. Uses random tokens, no dataset needed."""

import pytest
import torch
import torch.nn.functional as F

from omics_llm.model import ModelConfig, MultiHeadSelfAttention, OmicsTransformer


def make_config(**overrides) -> ModelConfig:
    settings = {
        "vocab_size": 19,
        "seq_len": 12,
        "n_bins": 16,
        "d_model": 32,
        "n_heads": 4,
        "n_layers": 2,
        "dropout": 0.0,
    }
    return ModelConfig(**(settings | overrides))


def random_ids(config: ModelConfig, batch: int = 5) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.randint(
        config.vocab_size, (batch, config.seq_len), generator=generator
    )


def test_output_shapes():
    config = make_config()
    model = OmicsTransformer(config)
    ids = random_ids(config)

    assert model.hidden(ids).shape == (5, 12, 32)
    assert model(ids).shape == (5, 12, 16)


@pytest.mark.parametrize("causal", [False, True])
def test_attention_matches_pytorch_reference(causal):
    config = make_config(causal=causal)
    attention = MultiHeadSelfAttention(config)
    x = torch.randn(3, config.seq_len, config.d_model)

    expected = F.scaled_dot_product_attention(
        attention.split_heads(attention.query(x)),
        attention.split_heads(attention.key(x)),
        attention.split_heads(attention.value(x)),
        is_causal=causal,
    )
    expected = attention.out(expected.transpose(1, 2).reshape(x.shape))

    torch.testing.assert_close(attention(x), expected, atol=1e-5, rtol=1e-5)


def test_causal_model_cannot_see_later_slots():
    config = make_config(causal=True)
    model = OmicsTransformer(config).eval()
    ids = random_ids(config)
    changed = ids.clone()
    changed[:, 6:] = (changed[:, 6:] + 1) % config.vocab_size

    before = model(ids)
    after = model(changed)

    torch.testing.assert_close(before[:, :6], after[:, :6])
    assert not torch.allclose(before[:, 6:], after[:, 6:])


def test_bidirectional_model_sees_every_slot():
    config = make_config(causal=False)
    model = OmicsTransformer(config).eval()
    ids = random_ids(config)
    changed = ids.clone()
    changed[:, -1] = (changed[:, -1] + 1) % config.vocab_size

    assert not torch.allclose(model(ids)[:, 0], model(changed)[:, 0])


def test_bottleneck_predictions_depend_only_on_the_cls_vector():
    config = make_config(bottleneck=True)
    model = OmicsTransformer(config).eval()
    ids = random_ids(config)

    logits = model(ids)
    summary = model.hidden(ids)[:, 0]
    rebuilt = model.head(model.decoder(summary))

    assert logits.shape == (5, 12, 16)
    torch.testing.assert_close(logits, rebuilt)
    same = model.head(model.decoder(summary[:1].repeat(2, 1)))
    torch.testing.assert_close(same[0], same[1])


@pytest.mark.parametrize("bottleneck", [False, True])
def test_every_parameter_receives_a_gradient(bottleneck):
    config = make_config(bottleneck=bottleneck)
    model = OmicsTransformer(config)

    model(random_ids(config)).sum().backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert parameter.grad.abs().sum() > 0, name


def test_head_count_must_divide_model_width():
    with pytest.raises(ValueError):
        OmicsTransformer(make_config(d_model=30, n_heads=4))
