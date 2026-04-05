"""
DataProcessing_Extended.py
--------------------------
Label conversion helpers (2-class, 3-class) and Leave-One-Pair-Out (LOPO)
cross-validation split generator.  Extends the original DataProcessing.py
to work with the YCB-Handovers key schema.
"""

import numpy as np
from typing import Generator


# # ── Label converters ─────────────────────────────────────────────────────────
# def weights_to_2class(y: np.ndarray, threshold: float = 500.0) -> np.ndarray:
#     """
#     Binary: 0 = light (≤ threshold g), 1 = heavy (> threshold g).
#     Default 500 g separates most everyday objects from heavy YCB items.
#     """
#     return (y > threshold).astype(int)
def weights_to_2class(y: np.ndarray, threshold: float = 1000.0) -> np.ndarray:
    """
    Binary:
    0 = light (≤ 1000 g)
    1 = heavy (> 1000 g)
    """
    return (y > threshold).astype(int)


# def weights_to_3class(
#     y: np.ndarray,
#     th_low: float = 300.0,
#     th_high: float = 1000.0,
# ) -> np.ndarray:
#     """
#     0 = light  (≤ th_low)
#     1 = medium (th_low < w ≤ th_high)
#     2 = heavy  (> th_high)
#     """
#     result = np.zeros_like(y, dtype=int)
#     result[y > th_low]  = 1
#     result[y > th_high] = 2
#     counts = np.bincount(result, minlength=3)
#     print(f"Class distribution: light={counts[0]}, medium={counts[1]}, heavy={counts[2]}")
#     return result
def weights_to_3class(
    y: np.ndarray,
    th_low: float = 200.0,
    th_high: float = 800.0,
) -> np.ndarray:
    """
    0 = light  (≤ 100 g)
    1 = medium (100 g < w ≤ 950 g)
    2 = heavy  (> 950 g)
    """
    result = np.zeros_like(y, dtype=int)
    
    result[y > th_low]  = 1
    result[y > th_high] = 2

    counts = np.bincount(result, minlength=3)
    print(f"Class distribution: light={counts[0]}, medium={counts[1]}, heavy={counts[2]}")
    
    return result

# ── LOPO split generator ─────────────────────────────────────────────────────
def lopo_splits(
    X: np.ndarray,
    y: np.ndarray,
    keys: list,
    key_pair_idx: int = 0,       # position in the key tuple that holds the pair id
) -> Generator[tuple, None, None]:
    """
    Leave-One-Pair-Out cross-validation generator.

    Yields (X_train, X_test, y_train, y_test, left_out_pair) for each pair.

    Parameters
    ----------
    X            : feature matrix  (N, F)
    y            : label vector    (N,)
    keys         : list of tuples, each key[key_pair_idx] is the pair id
    key_pair_idx : which element of each key tuple is the pair identifier
    """
    pair_ids = sorted(set(k[key_pair_idx] for k in keys))
    key_arr  = np.array([k[key_pair_idx] for k in keys])

    for test_pair in pair_ids:
        test_mask  = key_arr == test_pair
        train_mask = ~test_mask

        if test_mask.sum() == 0:
            continue

        yield (
            X[train_mask], X[test_mask],
            y[train_mask], y[test_mask],
            test_pair,
        )


# ── Normalisation ─────────────────────────────────────────────────────────────
def normalise_train_test(
    X_train: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Z-score normalisation fit on training data, applied to both splits.
    Returns (X_train_norm, X_test_norm).
    """
    mu  = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-8
    return (X_train - mu) / std, (X_test - mu) / std
