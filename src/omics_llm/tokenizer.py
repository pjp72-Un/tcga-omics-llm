"""Turn numeric omics values into integer tokens by quantile binning."""

from pathlib import Path

import numpy as np


class QuantileBinTokenizer:
    """Map each value to the index of its per-feature quantile bin.

    Ids ``0..n_bins-1`` are value bins; the next three are MASK, CLS and BOS.
    """

    def __init__(self, n_bins: int = 16) -> None:
        self.n_bins = n_bins
        self.edges: np.ndarray | None = None
        self.centres: np.ndarray | None = None

    @property
    def mask_id(self) -> int:
        """Stands in for a hidden value during masked training."""
        return self.n_bins

    @property
    def cls_id(self) -> int:
        """Fills the extra slot whose output becomes the patient embedding."""
        return self.n_bins + 1

    @property
    def bos_id(self) -> int:
        """Beginning-of-sequence, used by the GPT-style model."""
        return self.n_bins + 2

    @property
    def vocab_size(self) -> int:
        """Value bins plus the three special tokens."""
        return self.n_bins + 3

    def fit(self, values: np.ndarray) -> "QuantileBinTokenizer":
        """Learn the bin edges from training values, shape (samples, features)."""
        inner = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges = np.quantile(values, inner, axis=0).T
        middles = (np.arange(self.n_bins) + 0.5) / self.n_bins
        self.centres = np.quantile(values, middles, axis=0).T.astype(np.float32)
        return self

    def encode(self, values: np.ndarray) -> np.ndarray:
        """Convert values (samples, features) to bin ids of the same shape."""
        if self.edges is None:
            raise RuntimeError("Call fit() before encode().")
        n_samples, n_features = values.shape
        ids = np.empty((n_samples, n_features), dtype=np.int64)
        for j in range(n_features):
            ids[:, j] = np.searchsorted(self.edges[j], values[:, j], side="right")
        return ids

    def decode(self, ids: np.ndarray) -> np.ndarray:
        """Convert bin ids back to approximate values (each bin's median)."""
        if self.centres is None:
            raise RuntimeError("Call fit() before decode().")
        return np.take_along_axis(self.centres.T, ids, axis=0)

    def save(self, path: Path) -> None:
        """Write the fitted tokeniser to a .npz file."""
        np.savez(path, n_bins=self.n_bins, edges=self.edges, centres=self.centres)

    @classmethod
    def load(cls, path: Path) -> "QuantileBinTokenizer":
        """Rebuild a tokeniser saved with save()."""
        with np.load(path) as stored:
            tokenizer = cls(n_bins=int(stored["n_bins"]))
            tokenizer.edges = stored["edges"]
            tokenizer.centres = stored["centres"]
        return tokenizer
