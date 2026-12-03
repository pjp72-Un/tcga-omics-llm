"""Baseline classifiers: predict cancer type from the raw values.

Run with:  uv run python -m omics_llm.baseline --omics miRNA
           uv run python -m omics_llm.baseline --omics mRNA miRNA Methy CNV
"""

import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier

from omics_llm.data import OMICS_TYPES, load_labels, load_multi_omics
from omics_llm.splits import split_indices


def score(model, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Return the accuracy and macro-F1 of a fitted classifier."""
    predicted = model.predict(x)
    return {
        "accuracy": accuracy_score(y, predicted),
        "macro_f1": f1_score(y, predicted, average="macro"),
    }


def run_baselines(
    x: np.ndarray, y: np.ndarray, seed: int = 0
) -> dict[str, dict[str, dict[str, float]]]:
    """Fit each baseline on the train split and score it on val and test."""
    train, val, test = split_indices(y, seed=seed)

    models = {
        "logistic regression": LogisticRegression(max_iter=2000),
        "MLP (256 hidden)": MLPClassifier(
            hidden_layer_sizes=(256,),
            early_stopping=True,
            random_state=seed,
        ),
    }

    results = {}
    for name, model in models.items():
        model.fit(x[train], y[train])
        results[name] = {
            "val": score(model, x[val], y[val]),
            "test": score(model, x[test], y[test]),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="Pan-cancer")
    parser.add_argument(
        "--omics",
        nargs="+",
        default=["miRNA"],
        choices=OMICS_TYPES,
        help="one or more modalities; several are joined side by side",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    tables = load_multi_omics(args.dataset, tuple(args.omics))
    x = np.hstack([table.to_numpy() for table in tables.values()])
    y = load_labels(args.dataset)
    names = " + ".join(args.omics)
    print(f"{args.dataset} {names}: {x.shape[0]} samples x {x.shape[1]} features")

    results = run_baselines(x, y, seed=args.seed)
    print(f"{'model':<22}{'split':<6}{'accuracy':>10}{'macro-F1':>10}")
    for name, by_split in results.items():
        for split, metrics in by_split.items():
            print(
                f"{name:<22}{split:<6}"
                f"{metrics['accuracy']:>10.3f}{metrics['macro_f1']:>10.3f}"
            )


if __name__ == "__main__":
    main()
