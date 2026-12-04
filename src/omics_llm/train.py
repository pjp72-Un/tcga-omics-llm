"""Pretrain the transformer by masked or next-token (causal) prediction.

Run with:  uv run python -m omics_llm.train --omics miRNA --epochs 20
           uv run python -m omics_llm.train --objective causal --epochs 50
           uv run python -m omics_llm.train --omics mRNA miRNA Methy CNV
               --mask-prob 0.4 --modality-mask-prob 0.25  (one line)
Repeat the same command with --resume to continue a run that was stopped.
"""

import argparse
import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from omics_llm.data import (
    OMICS_TYPES,
    PROJECT_ROOT,
    load_labels,
    load_table,
    slot_groups,
)
from omics_llm.model import ModelConfig, OmicsTransformer
from omics_llm.splits import split_indices
from omics_llm.tokenizer import QuantileBinTokenizer

CHECKPOINT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"
OBJECTIVES = ("masked", "causal")


def add_cls(ids: np.ndarray, cls_id: int) -> torch.Tensor:
    """Prepend a CLS slot to every patient: (samples, features + 1)."""
    cls_column = np.full((ids.shape[0], 1), cls_id, dtype=np.int64)
    return torch.from_numpy(np.concatenate([cls_column, ids], axis=1))


def shift_right(ids: torch.Tensor, bos_id: int) -> torch.Tensor:
    """Put BOS in slot 0 and move every value one slot later.

    Slot t then holds the value of feature t-1, and the causal model predicts
    feature t from it and everything before it.
    """
    bos_column = torch.full((ids.shape[0], 1), bos_id, dtype=ids.dtype)
    return torch.cat([bos_column, ids[:, :-1]], dim=1)


def mask_tokens(
    ids: torch.Tensor,
    mask_id: int,
    mask_prob: float,
    generator: torch.Generator,
    groups: torch.Tensor | None = None,
    group_prob: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace a random share of slots with MASK, never slot 0 (CLS).

    With ``groups`` (one modality number per slot), a ``group_prob`` share of
    patients also have one whole randomly chosen modality hidden.
    Returns the masked inputs and a boolean table marking the hidden slots.
    """
    is_masked = torch.rand(ids.shape, generator=generator) < mask_prob
    if groups is not None and group_prob > 0:
        n_groups = int(groups.max()) + 1
        hides = torch.rand(len(ids), generator=generator) < group_prob
        chosen = torch.randint(n_groups, (len(ids),), generator=generator)
        is_masked |= hides[:, None] & (groups[None, :] == chosen[:, None])
    is_masked[:, 0] = False
    inputs = ids.masked_fill(is_masked, mask_id)
    return inputs, is_masked


def learning_rate(step: int, total_steps: int, warmup_steps: int, peak: float) -> float:
    """Linear warm-up to ``peak``, then cosine decay to zero."""
    if step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return peak * 0.5 * (1.0 + math.cos(math.pi * progress))


def prediction_loss(
    model: OmicsTransformer,
    ids: torch.Tensor,
    objective: str,
    special_id: int,
    mask_prob: float,
    generator: torch.Generator,
    groups: torch.Tensor | None = None,
    group_prob: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the cross-entropy, the logits and the targets of one batch.

    Masked: predict the hidden slots; ``special_id`` is the MASK id.
    Causal: predict every slot from the earlier ones; ``special_id`` is BOS.
    """
    if objective == "masked":
        inputs, is_masked = mask_tokens(
            ids, special_id, mask_prob, generator, groups, group_prob
        )
        logits = model(inputs)[is_masked]
        targets = ids[is_masked]
    elif objective == "causal":
        logits = model(shift_right(ids, special_id)).flatten(0, 1)
        targets = ids.flatten()
    else:
        raise ValueError(f"objective must be one of {OBJECTIVES}, got {objective!r}")
    return F.cross_entropy(logits, targets), logits, targets


@torch.no_grad()
def evaluate(
    model: OmicsTransformer,
    ids: torch.Tensor,
    objective: str,
    special_id: int,
    mask_prob: float,
    seed: int,
    batch_size: int = 256,
    groups: torch.Tensor | None = None,
    group_prob: float = 0.0,
) -> dict[str, float]:
    """Return prediction loss and accuracy on a held-out set.

    Any mask is drawn from a fixed seed, so every call scores the same slots.
    """
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    loss_sum, exact, within_one, count = 0.0, 0, 0, 0
    for start in range(0, len(ids), batch_size):
        batch = ids[start : start + batch_size]
        loss, logits, targets = prediction_loss(
            model,
            batch,
            objective,
            special_id,
            mask_prob,
            generator,
            groups,
            group_prob,
        )
        error = (logits.argmax(dim=-1) - targets).abs()

        loss_sum += loss.item() * len(targets)
        exact += (error == 0).sum().item()
        within_one += (error <= 1).sum().item()
        count += len(targets)
    return {
        "val_loss": loss_sum / count,
        "val_accuracy": exact / count,
        "val_within_one": within_one / count,
    }


def pretrain(
    model: OmicsTransformer,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    special_id: int,
    *,
    objective: str = "masked",
    epochs: int = 20,
    batch_size: int = 64,
    peak_lr: float = 1e-3,
    mask_prob: float = 0.15,
    groups: torch.Tensor | None = None,
    group_prob: float = 0.0,
    seed: int = 0,
    run_dir: Path | None = None,
    resume: bool = False,
) -> list[dict[str, float]]:
    """Train ``model`` in place and return one row of metrics per epoch.

    ``special_id`` is the MASK id for the masked objective and the BOS id for
    the causal one. ``groups`` and ``group_prob`` switch on whole-modality
    masking (see ``mask_tokens``). If ``run_dir`` is given, the metrics are
    written to ``metrics.csv``, the weights with the best validation loss are
    kept in ``model.pt`` and the training state after each epoch in
    ``state.pt``. ``resume`` continues from that state; the other arguments
    must match the stopped run.
    """
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_ids) / batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, total_steps // 20)

    history = []
    best_val_loss = float("inf")
    step = 0
    if resume:
        if run_dir is None:
            raise ValueError("resume needs run_dir")
        state = torch.load(run_dir / "state.pt", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["generator"])
        torch.set_rng_state(state["torch_rng"])
        history = state["history"]
        best_val_loss = state["best_val_loss"]
        step = state["step"]

    for epoch in range(len(history) + 1, epochs + 1):
        started = time.time()
        model.train()
        order = torch.randperm(len(train_ids), generator=generator)
        loss_sum = 0.0
        for start in range(0, len(order), batch_size):
            batch = train_ids[order[start : start + batch_size]]
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, total_steps, warmup_steps, peak_lr)
            loss, _, _ = prediction_loss(
                model,
                batch,
                objective,
                special_id,
                mask_prob,
                generator,
                groups,
                group_prob,
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            loss_sum += loss.item()
            step += 1

        row = {"epoch": epoch, "train_loss": loss_sum / steps_per_epoch}
        row |= evaluate(
            model,
            val_ids,
            objective,
            special_id,
            mask_prob,
            seed,
            groups=groups,
            group_prob=group_prob,
        )
        row["seconds"] = time.time() - started
        history.append(row)
        print(
            f"epoch {epoch:>3}  train loss {row['train_loss']:.3f}  "
            f"val loss {row['val_loss']:.3f}  "
            f"val acc {row['val_accuracy']:.3f}  "
            f"within one {row['val_within_one']:.3f}  "
            f"({row['seconds']:.0f}s)"
        )

        if run_dir is not None:
            write_metrics(run_dir / "metrics.csv", history)
            if row["val_loss"] < best_val_loss:
                best_val_loss = row["val_loss"]
                torch.save(model.state_dict(), run_dir / "model.pt")
            state = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "generator": generator.get_state(),
                "torch_rng": torch.get_rng_state(),
                "history": history,
                "best_val_loss": best_val_loss,
                "step": step,
            }
            # Write to a second file first so a crash cannot leave half a state.
            torch.save(state, run_dir / "state.tmp")
            (run_dir / "state.tmp").replace(run_dir / "state.pt")
    return history


def write_metrics(path: Path, history: list[dict[str, float]]) -> None:
    """Write one CSV row per epoch."""
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="Pan-cancer")
    parser.add_argument(
        "--omics",
        nargs="+",
        default=["miRNA"],
        choices=OMICS_TYPES,
        help="one modality in full, or several joined into one sequence",
    )
    parser.add_argument(
        "--features",
        type=int,
        default=128,
        help="features kept per modality when several are joined",
    )
    parser.add_argument("--objective", default="masked", choices=OBJECTIVES)
    parser.add_argument(
        "--run", help="output folder name (default: <omics>-<objective>)"
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mask-prob", type=float, default=0.15)
    parser.add_argument(
        "--modality-mask-prob",
        type=float,
        default=0.0,
        help="share of patients with one whole modality hidden (masked only)",
    )
    parser.add_argument("--n-bins", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--bottleneck",
        action="store_true",
        help="predict hidden values from the CLS vector alone (masked only)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue a stopped run; repeat its other arguments unchanged",
    )
    args = parser.parse_args()
    causal = args.objective == "causal"
    if causal and args.bottleneck:
        parser.error("--bottleneck needs the masked objective")
    if causal and args.modality_mask_prob > 0:
        parser.error("--modality-mask-prob needs the masked objective")
    if args.modality_mask_prob > 0 and len(args.omics) < 2:
        parser.error("--modality-mask-prob needs more than one modality")

    torch.manual_seed(args.seed)
    name = "-".join(args.omics)
    run_dir = CHECKPOINT_DIR / (args.run or f"{name}-{args.objective}")
    if args.resume and not (run_dir / "state.pt").exists():
        parser.error(f"nothing to resume in {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    table = load_table(args.dataset, args.omics, args.features)
    x = table.to_numpy()
    train, val, _ = split_indices(load_labels(args.dataset), seed=args.seed)
    tokenizer = QuantileBinTokenizer(args.n_bins).fit(x[train])
    train_ids, val_ids = tokenizer.encode(x[train]), tokenizer.encode(x[val])

    if causal:
        # The features have no natural order, so fix a random one.
        order = np.random.default_rng(args.seed).permutation(x.shape[1])
        np.save(run_dir / "order.npy", order)
        train_ids = torch.from_numpy(train_ids[:, order])
        val_ids = torch.from_numpy(val_ids[:, order])
        special_id = tokenizer.bos_id
        groups = None
    else:
        train_ids = add_cls(train_ids, tokenizer.cls_id)
        val_ids = add_cls(val_ids, tokenizer.cls_id)
        special_id = tokenizer.mask_id
        # The CLS slot belongs to no modality.
        groups = torch.from_numpy(np.concatenate([[-1], slot_groups(table)]))

    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        seq_len=train_ids.shape[1],
        n_bins=tokenizer.n_bins,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
        causal=causal,
        bottleneck=args.bottleneck,
    )
    model = OmicsTransformer(config)

    tokenizer.save(run_dir / "tokenizer.npz")
    training = {key: value for key, value in vars(args).items() if key != "resume"}
    settings = {"model": asdict(config), "training": training}
    (run_dir / "config.json").write_text(json.dumps(settings, indent=2))

    print(
        f"{args.dataset} {name}: {len(train_ids)} train / {len(val_ids)} val "
        f"patients, {train_ids.shape[1]} slots, {model.count_parameters():,} parameters"
    )
    print(f"uniform-guess loss: {math.log(args.n_bins):.3f}")
    pretrain(
        model,
        train_ids,
        val_ids,
        special_id,
        objective=args.objective,
        epochs=args.epochs,
        batch_size=args.batch_size,
        peak_lr=args.lr,
        mask_prob=args.mask_prob,
        groups=groups,
        group_prob=args.modality_mask_prob,
        seed=args.seed,
        run_dir=run_dir,
        resume=args.resume,
    )
    print(f"saved to {run_dir}")


if __name__ == "__main__":
    main()
