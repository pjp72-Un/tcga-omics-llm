"""Linear probe: classify cancer type from frozen patient embeddings.

Run with:  uv run python -m omics_llm.probe --run miRNA-masked
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from omics_llm.baseline import score
from omics_llm.data import load_labels, load_table
from omics_llm.model import ModelConfig, OmicsTransformer
from omics_llm.splits import split_indices
from omics_llm.tokenizer import QuantileBinTokenizer
from omics_llm.train import CHECKPOINT_DIR, add_cls, shift_right

POOLINGS = ("cls", "mean", "last")


def load_run(run_dir: Path) -> tuple[OmicsTransformer, QuantileBinTokenizer, dict]:
    """Rebuild the model and tokeniser saved by ``omics_llm.train``."""
    settings = json.loads((run_dir / "config.json").read_text())
    tokenizer = QuantileBinTokenizer.load(run_dir / "tokenizer.npz")
    model = OmicsTransformer(ModelConfig(**settings["model"]))
    model.load_state_dict(torch.load(run_dir / "model.pt", weights_only=True))
    return model, tokenizer, settings["training"]


def model_inputs(
    values: np.ndarray, tokenizer: QuantileBinTokenizer, run_dir: Path, causal: bool
) -> torch.Tensor:
    """Tokenise values the way the run's model was trained to read them."""
    ids = tokenizer.encode(values)
    if not causal:
        return add_cls(ids, tokenizer.cls_id)
    order = np.load(run_dir / "order.npy")
    return shift_right(torch.from_numpy(ids[:, order]), tokenizer.bos_id)


@torch.no_grad()
def embed(
    model: OmicsTransformer,
    ids: torch.Tensor,
    pooling: str = "mean",
    batch_size: int = 256,
) -> np.ndarray:
    """Turn each patient into one vector, shape (samples, d_model).

    "cls" takes the final vector of slot 0, "last" that of the final slot, and
    "mean" averages every slot after the first.
    """
    if pooling not in POOLINGS:
        raise ValueError(f"pooling must be one of {POOLINGS}, got {pooling!r}")
    model.eval()
    chunks = []
    for start in range(0, len(ids), batch_size):
        hidden = model.hidden(ids[start : start + batch_size])
        if pooling == "cls":
            pooled = hidden[:, 0]
        elif pooling == "last":
            pooled = hidden[:, -1]
        else:
            pooled = hidden[:, 1:].mean(dim=1)
        chunks.append(pooled.numpy())
    return np.concatenate(chunks)


def fit_probe(x: np.ndarray, y: np.ndarray):
    """Fit logistic regression on standardised inputs."""
    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return probe.fit(x, y)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="miRNA-masked")
    args = parser.parse_args()

    run_dir = CHECKPOINT_DIR / args.run
    model, tokenizer, training = load_run(run_dir)
    x = load_table(
        training["dataset"], training["omics"], training.get("features", 128)
    ).to_numpy()
    y = load_labels(training["dataset"])
    train, val, test = split_indices(y, seed=training["seed"])
    ids = model_inputs(x, tokenizer, run_dir, model.config.causal)
    # A causal model's first slot sees only BOS, so it has no CLS summary.
    poolings = ("mean", "last") if model.config.causal else ("cls", "mean")

    torch.manual_seed(training["seed"])
    untrained = OmicsTransformer(model.config)

    # Reference inputs: raw values, the binned values, and a linear
    # compression to the same width as the embeddings.
    d_model = model.config.d_model
    pca = PCA(n_components=d_model, random_state=0).fit(x[train])
    inputs = {
        f"raw values ({x.shape[1]} features)": x,
        f"bin ids ({x.shape[1]} features)": tokenizer.encode(x).astype(np.float32),
        f"PCA of raw values ({d_model} dims)": pca.transform(x),
    }
    for name, network in (("pretrained", model), ("random weights", untrained)):
        for pooling in poolings:
            inputs[f"{name}, {pooling} ({d_model} dims)"] = embed(network, ids, pooling)

    print(f"{'probe input':<36}{'split':<6}{'accuracy':>10}{'macro-F1':>10}")
    for name, features in inputs.items():
        probe = fit_probe(features[train], y[train])
        for split, rows in (("val", val), ("test", test)):
            metrics = score(probe, features[rows], y[rows])
            print(
                f"{name:<36}{split:<6}"
                f"{metrics['accuracy']:>10.3f}{metrics['macro_f1']:>10.3f}"
            )


if __name__ == "__main__":
    main()
