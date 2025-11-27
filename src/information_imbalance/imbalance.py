from __future__ import annotations

import numpy as np
from typing import Callable, Iterable, Tuple, Union

ArrayLike = Union[np.ndarray, Iterable[float]]
DistanceFn = Callable[[np.ndarray, np.ndarray], float]


def hamming_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Count the number of coordinates that differ between ``x`` and ``y``."""
    return float(np.count_nonzero(np.asarray(x) != np.asarray(y)))


def l2_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Compute the Euclidean distance between two vectors."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    return float(np.linalg.norm(x_arr - y_arr))


def pairwise_distances(
    distance_fn: DistanceFn, xs: np.ndarray, ys: np.ndarray
) -> np.ndarray:
    """Compute the pairwise distances between two sets of vectors."""
    xs_arr = np.asarray(xs)
    ys_arr = np.asarray(ys)
    if xs_arr.ndim != 2 or ys_arr.ndim != 2:
        raise ValueError("pairwise_distances expects two 2D arrays.")

    if distance_fn is l2_distance:
        # Fast path for Euclidean distances.
        diff = xs_arr[:, None, :] - ys_arr[None, :, :]
        return np.linalg.norm(diff, axis=-1)

    distances = np.empty((xs_arr.shape[0], ys_arr.shape[0]), dtype=float)
    for i, x in enumerate(xs_arr):
        for j, y in enumerate(ys_arr):
            distances[i, j] = distance_fn(x, y)
    return distances


def information_imbalance(
    X: ArrayLike,
    Y: ArrayLike,
    *,
    distance_fn: DistanceFn = l2_distance,
    k: int = 1,
    maxk: int | None = None,
    subset_size: int | None = None,
    rng: np.random.Generator | int | None = None,
) -> Tuple[float, float]:
    """Compute the information imbalance between two spaces.

    The implementation mirrors the definition used in DADApy's tutorial on
    information imbalance, excluding the periodic-distance extensions. The
    imbalance :math:`\\Delta(A \\rightarrow B)` measures how well the nearest
    neighbours in ``X`` (space A) are preserved when ranked in ``Y`` (space B).

    Args:
        X: Sample matrix of shape (n_samples, n_features_X) for the origin space.
        Y: Sample matrix of shape (n_samples, n_features_Y) for the destination space.
        distance_fn: Function used to compute distances between points.
        k: Number of neighbours from the origin space whose ranks are compared.
        maxk: Maximum neighbour order considered in the destination space. If a
            neighbour from ``X`` ranks beyond ``maxk`` in ``Y`` a random rank in
            ``[maxk + 1, n_samples - 1]`` is assigned, following DADApy.
        subset_size: Optional number of samples to subsample (without replacement)
            before computing distances. Defaults to using the entire dataset.
        rng: Random generator or seed for subsampling and random rank assignment.

    Returns:
        A tuple ``(delta_X_to_Y, delta_Y_to_X)`` with the two directional
        information imbalances.
    """
    rng = np.random.default_rng(rng)
    X_arr = np.asarray(X, dtype=float)
    Y_arr = np.asarray(Y, dtype=float)

    if X_arr.ndim != 2 or Y_arr.ndim != 2:
        raise ValueError("X and Y must be two-dimensional arrays.")
    if X_arr.shape[0] != Y_arr.shape[0]:
        raise ValueError("X and Y must contain the same number of samples.")

    n_samples = X_arr.shape[0]
    if n_samples < 2:
        raise ValueError("At least two samples are required.")
    if k < 1:
        raise ValueError("k must be at least 1.")

    if subset_size is not None:
        if subset_size < 2:
            raise ValueError("subset_size must be at least 2.")
        subset_size = min(subset_size, n_samples)
        if subset_size < n_samples:
            indices = rng.choice(n_samples, size=subset_size, replace=False)
            X_arr = X_arr[indices]
            Y_arr = Y_arr[indices]
            n_samples = subset_size

    if k >= n_samples:
        raise ValueError("k must be smaller than the number of samples.")

    if maxk is None:
        maxk = n_samples - 1
    maxk = max(min(maxk, n_samples - 1), k)

    order_x, order_y, rank_x, rank_y = _sorted_neighbors(
        X_arr, Y_arr, distance_fn=distance_fn
    )
    imb_xy = _directional_imbalance(order_x, rank_y, rng=rng, k=k, maxk=maxk)
    imb_yx = _directional_imbalance(order_y, rank_x, rng=rng, k=k, maxk=maxk)
    return float(imb_xy), float(imb_yx)


def build_information_imbalance(
    *,
    distance_fn: DistanceFn = l2_distance,
    k: int = 1,
    maxk: int | None = None,
    subset_size: int | None = None,
    rng: np.random.Generator | int | None = None,
) -> Callable[[ArrayLike, ArrayLike], Tuple[float, float]]:
    """Create a reusable information-imbalance callable with preset parameters."""

    def imbalance_fn(X: ArrayLike, Y: ArrayLike) -> Tuple[float, float]:
        return information_imbalance(
            X,
            Y,
            distance_fn=distance_fn,
            k=k,
            maxk=maxk,
            subset_size=subset_size,
            rng=rng,
        )

    return imbalance_fn


def _sorted_neighbors(
    X: np.ndarray, Y: np.ndarray, distance_fn: DistanceFn
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dist_x = pairwise_distances(distance_fn, X, X)
    dist_y = pairwise_distances(distance_fn, Y, Y)

    _ensure_self_first(dist_x)
    _ensure_self_first(dist_y)

    order_x = np.argsort(dist_x, axis=1, kind="stable")
    order_y = np.argsort(dist_y, axis=1, kind="stable")

    rank_x = np.empty_like(order_x)
    rank_y = np.empty_like(order_y)

    row_indices = np.arange(order_x.shape[0])[:, None]
    rank_x[row_indices, order_x] = np.arange(order_x.shape[1])
    rank_y[row_indices, order_y] = np.arange(order_y.shape[1])

    return order_x, order_y, rank_x, rank_y


def _directional_imbalance(
    origin_order: np.ndarray,
    target_ranks: np.ndarray,
    *,
    rng: np.random.Generator,
    k: int,
    maxk: int,
) -> float:
    n_samples = origin_order.shape[0]
    neighbours = origin_order[:, 1 : k + 1]

    conditional_ranks = target_ranks[np.arange(n_samples)[:, None], neighbours]
    out_of_range = conditional_ranks > maxk
    if np.any(out_of_range):
        conditional_ranks = conditional_ranks.copy()
        conditional_ranks[out_of_range] = rng.integers(
            low=maxk + 1, high=n_samples, size=int(out_of_range.sum())
        )

    return float(conditional_ranks.mean() / (n_samples / 2.0))


def _ensure_self_first(distances: np.ndarray) -> None:
    np.fill_diagonal(distances, -np.inf)


# Backwards compatible alias.
L2_distance = l2_distance

__all__ = [
    "build_information_imbalance",
    "hamming_distance",
    "information_imbalance",
    "l2_distance",
    "pairwise_distances",
]
