"""Draw the README figures from the saved pretraining runs.

Run with:  uv run python -m scripts.make_figures
"""

import json
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import PercentFormatter
from plot_style.theme import (
    MUTED,
    THEME_COLOURS,
    plot_theme,
    save_figure,
    theme_figure,
)
from sklearn.decomposition import PCA

from omics_llm.baseline import score
from omics_llm.data import PROJECT_ROOT, load_labels, load_omics
from omics_llm.model import OmicsTransformer
from omics_llm.probe import embed, fit_probe, load_run
from omics_llm.splits import split_indices
from omics_llm.train import CHECKPOINT_DIR, add_cls

FIGURE_DIR = PROJECT_ROOT / "docs" / "figures"
RUNS = {
    "miRNA-masked": "mineral",
    "miRNA-masked-m40": "orange",
    "miRNA-masked-m40-e100": "sky",
    "miRNA-bottleneck-m40": "plum",
}


def run_label(run: str) -> str:
    """Describe a run by its masking rate, length and decoder."""
    training = json.loads((CHECKPOINT_DIR / run / "config.json").read_text())[
        "training"
    ]
    label = f"{training['mask_prob']:.0%} masked, {training['epochs']} epochs"
    return f"{label}, bottleneck" if training.get("bottleneck") else label


def titled_axes(title: str, left: float, height: float = 5.5):
    """Return a figure with a title and one plot, without subtitle or caption."""
    fig, ax = theme_figure(title, height=height)
    fig.subplots_adjust(left=left, right=0.95, bottom=0.14, top=0.86)
    return fig, ax


def plot_validation_loss() -> None:
    with plot_theme():
        fig, ax = titled_axes("Masked-prediction loss on validation patients", 0.105)
        for run, colour in RUNS.items():
            metrics = pd.read_csv(CHECKPOINT_DIR / run / "metrics.csv")
            ax.plot(
                metrics["epoch"],
                metrics["val_loss"],
                color=THEME_COLOURS[colour],
                label=run_label(run),
            )
        ax.axhline(math.log(16), color=MUTED, linestyle="--", linewidth=1)
        ax.text(100, math.log(16) - 0.02, "uniform guess", ha="right", va="top")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-entropy loss")
        ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.9))
        save_figure(fig, FIGURE_DIR / "validation_loss.png")
        plt.close(fig)


def probe_accuracy() -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Return test accuracy for the reference inputs and for each run's embeddings."""
    x = load_omics("Pan-cancer", "miRNA").to_numpy()
    y = load_labels("Pan-cancer")
    train, _, test = split_indices(y)

    def accuracy(features: np.ndarray) -> float:
        probe = fit_probe(features[train], y[train])
        return score(probe, features[test], y[test])["accuracy"]

    model, tokenizer, _ = load_run(CHECKPOINT_DIR / next(iter(RUNS)))
    ids = add_cls(tokenizer.encode(x), tokenizer.cls_id)
    torch.manual_seed(0)
    untrained = OmicsTransformer(model.config)
    pca = PCA(n_components=model.config.d_model, random_state=0).fit(x[train])

    references = {
        "Raw values (383 features)": accuracy(x),
        "PCA of raw values (64 dims)": accuracy(pca.transform(x)),
    }
    runs = {}
    for run in RUNS:
        model, _, _ = load_run(CHECKPOINT_DIR / run)
        runs[run_label(run)] = {
            pooling: accuracy(embed(model, ids, pooling)) for pooling in ("cls", "mean")
        }
    runs["Random weights"] = {
        pooling: accuracy(embed(untrained, ids, pooling)) for pooling in ("cls", "mean")
    }
    return references, runs


def plot_probe_accuracy() -> None:
    references, runs = probe_accuracy()
    labels = list(references) + list(runs)
    positions = np.arange(len(labels))[::-1]
    reference_rows = positions[: len(references)]
    run_rows = positions[len(references) :]

    with plot_theme(grid="x", categorical_axis="y"):
        fig, ax = titled_axes(
            "Cancer-type accuracy of a linear probe, test patients", 0.33
        )
        ax.barh(
            reference_rows,
            list(references.values()),
            height=0.4,
            color=THEME_COLOURS["slate"],
            label="Reference input",
        )
        for offset, pooling, colour, name in (
            (0.2, "cls", "mineral", "CLS embedding"),
            (-0.2, "mean", "orange", "Mean-pooled embedding"),
        ):
            ax.barh(
                run_rows + offset,
                [values[pooling] for values in runs.values()],
                height=0.4,
                color=THEME_COLOURS[colour],
                label=name,
            )
        ax.set_yticks(positions, labels)
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_xlabel("Accuracy")
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(0.02, 0.925),
            bbox_transform=fig.transFigure,
            ncols=3,
        )
        save_figure(fig, FIGURE_DIR / "probe_accuracy.png")
        plt.close(fig)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot_validation_loss()
    plot_probe_accuracy()
    print(f"saved to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
