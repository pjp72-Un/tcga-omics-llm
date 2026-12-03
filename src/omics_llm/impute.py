"""Cross-modal imputation: hide one modality and predict it from the others.

Run with:  uv run python -m omics_llm.impute --run mRNA-miRNA-Methy-CNV-masked
"""

import argparse

import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from omics_llm.data import load_labels, load_table, slot_groups
from omics_llm.model import OmicsTransformer
from omics_llm.probe import load_run
from omics_llm.splits import split_indices
from omics_llm.train import CHECKPOINT_DIR, add_cls


@torch.no_grad()
def impute(
    model: OmicsTransformer,
    ids: torch.Tensor,
    hidden: torch.Tensor,
    mask_id: int,
    batch_size: int = 256,
) -> np.ndarray:
    """Hide the slots marked in ``hidden`` and return their bin probabilities.

    ``hidden`` is a boolean vector over slots. The result has shape
    (samples, hidden slots, n_bins).
    """
    model.eval()
    chunks = []
    for start in range(0, len(ids), batch_size):
        inputs = ids[start : start + batch_size].masked_fill(hidden, mask_id)
        logits = model(inputs)[:, hidden]
        chunks.append(torch.softmax(logits, dim=-1).numpy())
    return np.concatenate(chunks)


def column_correlations(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation of each column of ``a`` with the same column of ``b``."""
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(axis=0) / np.sqrt((a**2).sum(axis=0) * (b**2).sum(axis=0))


def imputation_scores(
    true_values: np.ndarray,
    predicted_values: np.ndarray,
    true_ids: np.ndarray,
    predicted_ids: np.ndarray,
) -> dict[str, float]:
    """Score predictions of one hidden modality, shape (samples, features).

    ``correlation`` is the per-feature correlation across patients, averaged
    over features; the other two compare bin ids.
    """
    error = np.abs(predicted_ids - true_ids)
    return {
        "correlation": float(
            np.nanmean(column_correlations(true_values, predicted_values))
        ),
        "accuracy": float((error == 0).mean()),
        "within_one": float((error <= 1).mean()),
    }


def fit_ridge(x: np.ndarray, y: np.ndarray):
    """Fit ridge regression from standardised inputs to every column of ``y``."""
    ridge = RidgeCV(alphas=np.logspace(-1, 4, 11))
    return make_pipeline(StandardScaler(), ridge).fit(x, y)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="mRNA-miRNA-Methy-CNV-masked")
    args = parser.parse_args()

    model, tokenizer, training = load_run(CHECKPOINT_DIR / args.run)
    if model.config.causal or len(training["omics"]) < 2:
        parser.error(f"{args.run} is not a masked multi-omics run")

    table = load_table(training["dataset"], training["omics"], training["features"])
    x = table.to_numpy()
    groups = slot_groups(table)
    train, _, test = split_indices(load_labels(training["dataset"]), seed=0)
    test_ids = tokenizer.encode(x[test])
    model_ids = add_cls(test_ids, tokenizer.cls_id)

    print(f"{len(test)} test patients, one modality hidden at a time")
    print(f"chance: accuracy {1 / tokenizer.n_bins:.3f}, correlation 0")
    print(
        f"{'hidden':<8}{'predictor':<14}"
        f"{'correlation':>12}{'accuracy':>10}{'within one':>12}"
    )
    for group, name in enumerate(training["omics"]):
        columns = groups == group
        hidden = torch.from_numpy(np.concatenate([[False], columns]))

        # Model: the expected value under the predicted bin distribution.
        probabilities = impute(model, model_ids, hidden, tokenizer.mask_id)
        model_values = (probabilities * tokenizer.centres[columns]).sum(axis=-1)
        model_bins = probabilities.argmax(axis=-1)

        # Ridge reads the raw values of the other modalities, then its
        # predictions are binned with the same edges.
        ridge = fit_ridge(x[train][:, ~columns], x[train][:, columns])
        ridge_values = ridge.predict(x[test][:, ~columns])
        filled = x[test].copy()
        filled[:, columns] = ridge_values
        ridge_bins = tokenizer.encode(filled)[:, columns]

        predictions = {
            "transformer": (model_values, model_bins),
            "ridge": (ridge_values, ridge_bins),
        }
        for predictor, (values, bins) in predictions.items():
            result = imputation_scores(
                x[test][:, columns], values, test_ids[:, columns], bins
            )
            print(
                f"{name:<8}{predictor:<14}{result['correlation']:>12.3f}"
                f"{result['accuracy']:>10.3f}{result['within_one']:>12.3f}"
            )


if __name__ == "__main__":
    main()
