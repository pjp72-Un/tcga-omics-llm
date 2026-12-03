"""Generate synthetic patients from a causal run and compare them with real ones.

Run with:  uv run python -m omics_llm.sample --run miRNA-causal
"""

import argparse

import numpy as np
import torch

from omics_llm.data import load_labels, load_table
from omics_llm.model import OmicsTransformer
from omics_llm.probe import load_run
from omics_llm.splits import split_indices
from omics_llm.train import CHECKPOINT_DIR


@torch.no_grad()
def sample(
    model: OmicsTransformer,
    n_samples: int,
    bos_id: int,
    generator: torch.Generator,
    temperature: float = 1.0,
    batch_size: int = 256,
) -> torch.Tensor:
    """Draw bin ids one slot at a time, shape (n_samples, seq_len).

    Each slot is sampled from the model's predicted distribution given the
    slots already drawn. The ids are in the model's slot order.
    """
    model.eval()
    chunks = []
    for start in range(0, n_samples, batch_size):
        size = min(batch_size, n_samples - start)
        ids = torch.full((size, 1), bos_id, dtype=torch.int64)
        for _ in range(model.config.seq_len):
            logits = model(ids)[:, -1] / temperature
            drawn = torch.multinomial(
                torch.softmax(logits, dim=-1), num_samples=1, generator=generator
            )
            ids = torch.cat([ids, drawn], dim=1)
        chunks.append(ids[:, 1:])
    return torch.cat(chunks)


def restore_order(ids: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Undo the feature permutation used for training."""
    restored = np.empty_like(ids)
    restored[:, order] = ids
    return restored


def agreement(real: np.ndarray, synthetic: np.ndarray) -> dict[str, float]:
    """Compare summary statistics of two samples x features tables.

    ``mean_gap`` is the average distance between per-feature means, in units
    of the real standard deviation (0 = same). ``stds`` and ``correlations``
    correlate the per-feature standard deviations and the feature-to-feature
    correlations (upper triangle only) of the two tables (1 = same).
    """

    def correlation(a: np.ndarray, b: np.ndarray) -> float:
        keep = np.isfinite(a) & np.isfinite(b)
        return float(np.corrcoef(a[keep], b[keep])[0, 1])

    upper = np.triu_indices(real.shape[1], k=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        real_pairs = np.corrcoef(real.T)[upper]
        synthetic_pairs = np.corrcoef(synthetic.T)[upper]
        gaps = np.abs(real.mean(axis=0) - synthetic.mean(axis=0)) / real.std(axis=0)
    return {
        "mean_gap": float(gaps[np.isfinite(gaps)].mean()),
        "stds": correlation(real.std(axis=0), synthetic.std(axis=0)),
        "correlations": correlation(real_pairs, synthetic_pairs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="miRNA-causal")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    run_dir = CHECKPOINT_DIR / args.run
    model, tokenizer, training = load_run(run_dir)
    if not model.config.causal:
        parser.error(f"{args.run} is not a causal run")
    order = np.load(run_dir / "order.npy")

    x = load_table(
        training["dataset"], training["omics"], training.get("features", 128)
    ).to_numpy()
    labels = load_labels(training["dataset"])
    train, _, test = split_indices(labels, seed=training["seed"])
    train_ids, test_ids = tokenizer.encode(x[train]), tokenizer.encode(x[test])
    rng = np.random.default_rng(args.seed)

    generator = torch.Generator().manual_seed(args.seed)
    drawn = sample(model, len(test), tokenizer.bos_id, generator, args.temperature)
    synthetic_ids = restore_order(drawn.numpy(), order)
    np.save(run_dir / "samples.npy", tokenizer.decode(synthetic_ids))

    # Ceiling: other real patients. Floor: real values shuffled within each
    # feature, which keeps every feature's distribution but no relationships.
    candidates = {
        "real train patients": train_ids[rng.choice(len(train), len(test), False)],
        "generated patients": synthetic_ids,
        "shuffled features": rng.permuted(train_ids, axis=0)[: len(test)],
    }
    real = tokenizer.decode(test_ids)
    print(f"agreement with {len(test)} real test patients")
    print("mean gap in standard deviations (0 = same); others correlations (1 = same)")
    print(f"{'compared sample':<22}{'mean gap':>10}{'stds':>8}{'correlations':>14}")
    for name, ids in candidates.items():
        result = agreement(real, tokenizer.decode(ids))
        print(
            f"{name:<22}{result['mean_gap']:>10.3f}{result['stds']:>8.3f}"
            f"{result['correlations']:>14.3f}"
        )
    print(f"saved {len(test)} generated patients to {run_dir / 'samples.npy'}")


if __name__ == "__main__":
    main()
