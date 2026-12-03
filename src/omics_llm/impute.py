"""Cross-modal imputation: hide one modality and predict it from the others.

Run with:  uv run python -m omics_llm.impute --run mRNA-miRNA-Methy-CNV-masked
Add --context-mask-prob 0.4 to also hide a share of the other modalities, as
in training.
"""

import argparse
from pathlib import Path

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


def evaluate_imputation(
    run_dir: Path, context_mask_prob: float = 0.0
) -> dict[str, dict[str, dict[str, float]]]:
    """Score a masked multi-omics run on test patients, one modality at a time.

    Returns scores keyed by hidden modality, then by predictor: the
    transformer, and ridge regression reading the other modalities as raw or
    as binned values. ``context_mask_prob`` also hides that share of the
    other modalities from the transformer.
    """
    model, tokenizer, training = load_run(run_dir)
    if model.config.causal or len(training["omics"]) < 2:
        raise ValueError(f"{run_dir.name} is not a masked multi-omics run")

    table = load_table(training["dataset"], training["omics"], training["features"])
    x = table.to_numpy()
    groups = slot_groups(table)
    labels = load_labels(training["dataset"])
    train, _, test = split_indices(labels, seed=training["seed"])
    test_ids = tokenizer.encode(x[test])
    model_ids = add_cls(test_ids, tokenizer.cls_id)
    if context_mask_prob > 0:
        generator = torch.Generator().manual_seed(0)
        dropped = torch.rand(model_ids.shape, generator=generator) < context_mask_prob
        dropped[:, 0] = False
        model_ids = model_ids.masked_fill(dropped, tokenizer.mask_id)
    # What the transformer sees of each value: the median of its bin.
    binned = tokenizer.decode(tokenizer.encode(x))

    results = {}
    for group, name in enumerate(training["omics"]):
        columns = groups == group
        hidden = torch.from_numpy(np.concatenate([[False], columns]))

        # Model: the expected value under the predicted bin distribution.
        probabilities = impute(model, model_ids, hidden, tokenizer.mask_id)
        model_values = (probabilities * tokenizer.centres[columns]).sum(axis=-1)
        predictions = {"transformer": (model_values, probabilities.argmax(axis=-1))}

        # Ridge predictions are binned with the tokeniser's edges.
        for predictor, source in (("ridge", x), ("ridge on bins", binned)):
            ridge = fit_ridge(source[train][:, ~columns], x[train][:, columns])
            ridge_values = ridge.predict(source[test][:, ~columns])
            filled = x[test].copy()
            filled[:, columns] = ridge_values
            ridge_bins = tokenizer.encode(filled)[:, columns]
            predictions[predictor] = (ridge_values, ridge_bins)

        results[name] = {
            predictor: imputation_scores(
                x[test][:, columns], values, test_ids[:, columns], bins
            )
            for predictor, (values, bins) in predictions.items()
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="mRNA-miRNA-Methy-CNV-masked")
    parser.add_argument(
        "--context-mask-prob",
        type=float,
        default=0.0,
        help="share of the visible slots also hidden from the transformer",
    )
    args = parser.parse_args()

    results = evaluate_imputation(CHECKPOINT_DIR / args.run, args.context_mask_prob)
    print("test patients, one modality hidden at a time (chance: correlation 0)")
    print(
        f"{'hidden':<8}{'predictor':<15}"
        f"{'correlation':>12}{'accuracy':>10}{'within one':>12}"
    )
    for name, by_predictor in results.items():
        for predictor, result in by_predictor.items():
            print(
                f"{name:<8}{predictor:<15}{result['correlation']:>12.3f}"
                f"{result['accuracy']:>10.3f}{result['within_one']:>12.3f}"
            )


if __name__ == "__main__":
    main()
