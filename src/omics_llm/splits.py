"""Split patients into stratified train, validation and test sets."""

import numpy as np
from sklearn.model_selection import train_test_split


def split_indices(
    labels: np.ndarray,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return sorted row indices for the train, val and test splits.

    Both fractions are shares of the whole dataset.
    """
    indices = np.arange(len(labels))
    rest, test = train_test_split(
        indices,
        test_size=test_fraction,
        stratify=labels,
        random_state=seed,
    )
    train, val = train_test_split(
        rest,
        test_size=val_fraction / (1.0 - test_fraction),
        stratify=labels[rest],
        random_state=seed,
    )
    return np.sort(train), np.sort(val), np.sort(test)
