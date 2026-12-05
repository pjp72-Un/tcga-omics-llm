"""Draw the README figures from the saved pretraining runs.

Run with:  uv run python -m scripts.make_figures
Add --refresh to refit the probes and the imputation baselines instead of
reusing the cached scores.
"""

import argparse
import json
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from plot_style.theme import INK, MUTED, THEME_COLOURS, plot_theme, save_figure
from sklearn.decomposition import PCA

from omics_llm.baseline import score
from omics_llm.data import CACHE_DIR, PROJECT_ROOT, load_labels, load_omics
from omics_llm.impute import evaluate_imputation
from omics_llm.model import OmicsTransformer
from omics_llm.probe import embed, fit_probe, load_run, model_inputs
from omics_llm.splits import split_indices
from omics_llm.train import CHECKPOINT_DIR, add_cls

FIGURE_DIR = PROJECT_ROOT / "docs" / "figures"
PROBE_CACHE = CACHE_DIR / "figure_probe_accuracy.json"
IMPUTATION_CACHE = CACHE_DIR / "figure_imputation.json"
JOINT_RUN = "mRNA-miRNA-Methy-CNV-masked"
# Runs on all four modalities; ones not trained yet are skipped.
JOINT_RUNS = {JOINT_RUN: "sky", "joint-d128": "olive"}
JOINT_NAMES = {JOINT_RUN: "Transformer, 64-dim", "joint-d128": "Transformer, 128-dim"}
FIGURE_SIZE = (10, 6.2)
RUNS = {
    "miRNA-masked": "mineral",
    "miRNA-masked-m40": "orange",
    "miRNA-masked-m40-e100": "sky",
    "miRNA-bottleneck-m40": "plum",
    "miRNA-causal": "fig",
    "miRNA-causal-d128": "olive",
}
BASE_WIDTH = 64
# Bar name: (legend label, colour, vertical offset within the row).
POOLINGS = {
    "cls": ("CLS slot", "sky", 0.18),
    "last": ("Last slot", "mineral", 0.18),
    "mean": ("Mean of slots", "orange", -0.18),
}


def run_label(run: str) -> str:
    """Describe a run by its objective, length, decoder and width."""
    config = json.loads((CHECKPOINT_DIR / run / "config.json").read_text())
    training, width = config["training"], config["model"]["d_model"]
    if training.get("objective") == "causal":
        label = f"Next-token, {training['epochs']} epochs"
    else:
        label = f"{training['mask_prob']:.0%} masked, {training['epochs']} epochs"
    if training.get("bottleneck"):
        label += ", bottleneck"
    return label if width == BASE_WIDTH else f"{label}, {width}-dim"


def add_title(figure: Figure, title: str) -> None:
    """Put a bold, left-aligned title at the top of the figure."""
    figure.suptitle(title, x=0.03, y=0.96, ha="left", weight="bold", fontsize=13)


def plot_validation_loss(
    runs: dict[str, str], filename: str, title: str, lowest: float
) -> None:
    """Plot validation loss by epoch for ``runs`` (run name: colour)."""
    uniform = math.log(16)
    with plot_theme(base_size=11):
        figure, axis = plt.subplots(figsize=FIGURE_SIZE)
        for run, colour in runs.items():
            if not (CHECKPOINT_DIR / run / "metrics.csv").exists():
                continue
            metrics = pd.read_csv(CHECKPOINT_DIR / run / "metrics.csv")
            axis.plot(
                metrics["epoch"],
                metrics["val_loss"],
                color=THEME_COLOURS[colour],
                linewidth=2.2,
                label=run_label(run),
            )
            axis.plot(
                metrics["epoch"].iloc[-1],
                metrics["val_loss"].iloc[-1],
                marker="o",
                color=THEME_COLOURS[colour],
            )
        axis.axhline(uniform, color=MUTED, linestyle="--", linewidth=1)
        axis.text(
            100, uniform + 0.015, "Uniform guess", ha="right", va="bottom", color=MUTED
        )

        axis.set_xlim(0, 103)
        axis.set_ylim(lowest, 2.85)
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Validation loss (cross-entropy)")
        axis.legend(title="Training run", loc="center left", bbox_to_anchor=(1.02, 0.5))

        add_title(figure, title)
        figure.subplots_adjust(left=0.09, right=0.68, top=0.88, bottom=0.13)
        save_figure(figure, FIGURE_DIR / filename)
        plt.close(figure)


def probe_accuracy() -> dict[str, dict[str, float]]:
    """Return test accuracy per probe input, keyed by row label then bar name."""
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

    rows = {
        "Raw values (383 features)": {"reference": accuracy(x)},
        "PCA of raw values (64 dims)": {"reference": accuracy(pca.transform(x))},
    }
    for run in RUNS:
        run_dir = CHECKPOINT_DIR / run
        network, run_tokenizer, _ = load_run(run_dir)
        causal = network.config.causal
        run_ids = model_inputs(x, run_tokenizer, run_dir, causal)
        rows[run_label(run)] = {
            pooling: accuracy(embed(network, run_ids, pooling))
            for pooling in (("mean", "last") if causal else ("cls", "mean"))
        }
    rows["Random weights"] = {
        pooling: accuracy(embed(untrained, ids, pooling)) for pooling in ("cls", "mean")
    }
    return rows


def cached_probe_accuracy(refresh: bool) -> dict[str, dict[str, float]]:
    """Reuse the saved accuracies unless asked to refit the probes."""
    if PROBE_CACHE.exists() and not refresh:
        return json.loads(PROBE_CACHE.read_text())
    rows = probe_accuracy()
    PROBE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    PROBE_CACHE.write_text(json.dumps(rows, indent=2))
    return rows


def plot_probe_accuracy(refresh: bool) -> None:
    rows = cached_probe_accuracy(refresh)
    # Best input at the top; barh draws position 0 at the bottom.
    ordered = sorted(rows.items(), key=lambda item: max(item[1].values()))
    labels = [label for label, _ in ordered]
    positions = np.arange(len(labels))

    def draw(bar: str, name: str, colour: str, offset: float, height: float) -> None:
        shown = [i for i, (_, values) in enumerate(ordered) if bar in values]
        bars = axis.barh(
            positions[shown] + offset,
            [ordered[i][1][bar] for i in shown],
            height=height,
            color=THEME_COLOURS[colour],
            label=name,
        )
        axis.bar_label(bars, fmt="{:.0%}", padding=5, color=INK, fontsize=9.5)

    with plot_theme(base_size=11, grid="x", categorical_axis="y"):
        figure, axis = plt.subplots(figsize=FIGURE_SIZE)
        draw("reference", "No model", "slate", 0.0, 0.36)
        for pooling, (name, colour, offset) in POOLINGS.items():
            draw(pooling, name, colour, offset, 0.36)

        axis.set_yticks(positions, labels)
        axis.set_xlim(0, 1)
        axis.xaxis.set_major_formatter(PercentFormatter(1.0))
        axis.set_xlabel("Cancer-type accuracy of a linear probe, test patients")
        axis.legend(title="Probe input", loc="center left", bbox_to_anchor=(1.07, 0.5))

        add_title(
            figure,
            "Pretraining improves the embeddings, but raw values still classify best",
        )
        figure.subplots_adjust(left=0.29, right=0.76, top=0.88, bottom=0.13)
        save_figure(figure, FIGURE_DIR / "probe_accuracy.png")
        plt.close(figure)


def cached_imputation(refresh: bool) -> dict[str, dict]:
    """Return imputation scores per joint run, computing any not yet saved."""
    cached = {}
    if IMPUTATION_CACHE.exists() and not refresh:
        cached = json.loads(IMPUTATION_CACHE.read_text())
    for run in JOINT_RUNS:
        if run not in cached and (CHECKPOINT_DIR / run / "model.pt").exists():
            cached[run] = evaluate_imputation(CHECKPOINT_DIR / run)
    IMPUTATION_CACHE.parent.mkdir(parents=True, exist_ok=True)
    IMPUTATION_CACHE.write_text(json.dumps(cached, indent=2))
    return cached


def plot_imputation(refresh: bool) -> None:
    by_run = cached_imputation(refresh)
    modalities = list(by_run[JOINT_RUN])
    # Ridge does not depend on the run, so take it from the first.
    series = [
        (JOINT_NAMES[run], JOINT_RUNS[run], by_run[run], "transformer")
        for run in JOINT_RUNS
        if run in by_run
    ]
    series.append(("Ridge regression", "slate", by_run[JOINT_RUN], "ridge"))
    positions = np.arange(len(modalities))
    width = 0.8 / len(series)

    with plot_theme(base_size=11, categorical_axis="x"):
        figure, axis = plt.subplots(figsize=FIGURE_SIZE)
        for i, (name, colour, results, predictor) in enumerate(series):
            bars = axis.bar(
                positions + (i - (len(series) - 1) / 2) * width,
                [results[m][predictor]["correlation"] for m in modalities],
                width=width,
                color=THEME_COLOURS[colour],
                label=name,
            )
            axis.bar_label(bars, fmt="{:.2f}", padding=3, color=INK, fontsize=9.5)

        axis.set_xticks(positions, modalities)
        axis.set_ylim(0, 1)
        axis.set_xlabel("Hidden modality, predicted from the other three")
        axis.set_ylabel("Correlation with the true values, test patients")
        axis.legend(title="Predictor", loc="center left", bbox_to_anchor=(1.02, 0.5))

        add_title(
            figure,
            "A larger transformer narrows the gap to ridge regression",
        )
        figure.subplots_adjust(left=0.09, right=0.74, top=0.88, bottom=0.13)
        save_figure(figure, FIGURE_DIR / "imputation.png")
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true", help="recompute scores")
    args = parser.parse_args()

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot_validation_loss(
        RUNS,
        "validation_loss.png",
        "Longer training keeps lowering the prediction loss",
        lowest=1.7,
    )
    plot_validation_loss(
        JOINT_RUNS,
        "validation_loss_joint.png",
        "Prediction loss of the four-modality model",
        lowest=1.5,
    )
    plot_probe_accuracy(args.refresh)
    plot_imputation(args.refresh)
    print(f"saved to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
