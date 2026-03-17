"""Information Imbalance computation in JAX.

Adapted from the DADApy definition and the deepseek-hidden-states
implementation (Acevedo, Mascaretti, Rende et al.).

The Information Imbalance Δ(X→Y) measures how well nearest-neighbour
structure in space X predicts nearest-neighbour structure in space Y.
Values close to 0 mean X is highly informative about Y.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import random
from jax.scipy.stats import rankdata

Array = jax.Array
DistanceFn = Callable[[Array, Array], float]


# ---------------------------------------------------------------------------
# Distance functions
# ---------------------------------------------------------------------------


def l2_distance(x: Array, y: Array) -> Array:
    """Euclidean distance between two vectors."""
    return jnp.linalg.norm(x - y)


def l1_distance(x: Array, y: Array) -> Array:
    """Manhattan (L1) distance between two vectors."""
    return jnp.sum(jnp.abs(x - y))


def hamming_distance(x: Array, y: Array) -> Array:
    """Count the number of coordinates that differ between ``x`` and ``y``."""
    return jnp.sum(x != y)


def lhalf_distance(x: Array, y: Array) -> Array:
    """L_{1/2} pseudo-metric: ``(sum sqrt|x_i - y_i|)^2``."""
    return jnp.sum(jnp.sqrt(jnp.abs(x - y))) ** 2


# ---------------------------------------------------------------------------
# Pairwise distances
# ---------------------------------------------------------------------------


def pairwise_distances(distance_fn: DistanceFn, xs: Array, ys: Array) -> Array:
    """Pairwise distances between rows of ``xs`` and ``ys``.

    Returns array of shape ``(len(xs), len(ys))``.
    """
    return jax.vmap(lambda x: jax.vmap(lambda y: distance_fn(x, y))(ys))(xs)


# ---------------------------------------------------------------------------
# Core rank computation (vmapped)
# ---------------------------------------------------------------------------


def _compute_relative_rank(x_dist: Array, y_dist: Array) -> tuple[Array, Array]:
    """For one query point, compute its Y-rank among X-nearest neighbours."""
    x_rank = rankdata(x_dist, method="min")
    y_rank = rankdata(y_dist, method="min")
    rel_ranks = jnp.where(x_rank == 1, y_rank - 1, -1)
    return jnp.sum(rel_ranks, where=rel_ranks != -1), jnp.asarray(rel_ranks != -1).sum()


_batch_relative_ranks = jax.vmap(_compute_relative_rank)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def information_imbalance(
    X: Array,
    Y: Array,
    *,
    key: Array,
    distance_fn: DistanceFn = l2_distance,
    subset_size: int | None = None,
) -> tuple[Array, Array]:
    """Compute the information imbalance between two spaces.

    Uses a row/column subsampling scheme for scalability:
    - 500 row samples (queries) if ``N >= 2500``, else 20% of N
    - remaining points serve as the reference set

    Args:
        X: (N, p_x) origin space.
        Y: (N, p_y) destination space.
        key: JAX random key for subsampling.
        distance_fn: function ``(x, y) -> scalar``; defaults to L2.
        subset_size: optional fixed number of row samples.

    Returns:
        ``(Δ(X→Y), Δ(Y→X))`` — both in [0, 1].
    """
    X = jnp.asarray(X)
    Y = jnp.asarray(Y)
    N = X.shape[0]

    if subset_size is not None:
        n_row_samples = jnp.minimum(subset_size, N).astype(int)
    else:
        n_row_samples = (
            jnp.array(500) if N >= 2500 else jnp.floor(0.2 * N).astype(int)
        )
    n_col_samples = (N - n_row_samples).astype(int)

    key, k1, k2 = random.split(key, 3)
    indices_rows = random.choice(k1, N, shape=(n_row_samples,), replace=False)

    remaining = jnp.setdiff1d(jnp.arange(N), indices_rows)
    indices_cols = random.choice(k2, remaining, shape=(n_col_samples,), replace=False)

    d_X = pairwise_distances(distance_fn, X[indices_rows], X[indices_cols])
    d_Y = pairwise_distances(distance_fn, Y[indices_rows], Y[indices_cols])

    ranks, cards = _batch_relative_ranks(d_X, d_Y)
    total_cards = jnp.sum(cards)
    imb_xy = jnp.where(
        total_cards > 0,
        2.0 * (jnp.sum(ranks) / total_cards) / (n_col_samples - 1.0),
        jnp.nan,
    )

    r_ranks, r_cards = _batch_relative_ranks(d_Y, d_X)
    total_r_cards = jnp.sum(r_cards)
    imb_yx = jnp.where(
        total_r_cards > 0,
        2.0 * (jnp.sum(r_ranks) / total_r_cards) / (n_col_samples - 1.0),
        jnp.nan,
    )

    return imb_xy, imb_yx


def build_information_imbalance(
    key: Array,
    sample_size: int,
    distance_fn: DistanceFn = l2_distance,
    subset_size: int | None = None,
) -> Callable[[Array, Array], tuple[Array, Array]]:
    """Construct a JIT-compiled function that computes ``II(X→Y)`` and ``II(Y→X)``.

    Pre-computes the row/column subsampling indices so repeated calls
    reuse the same partition.

    Args:
        key: JAX random key for subsampling.
        sample_size: number of data points N.
        distance_fn: function ``(x, y) -> scalar``; defaults to L2.
        subset_size: optional fixed number of row samples.

    Returns:
        Callable ``(X, Y) -> (Δ(X→Y), Δ(Y→X))``.
    """
    N = sample_size

    if subset_size is not None:
        n_row_samples = min(subset_size, N)
    else:
        n_row_samples = 500 if N >= 2500 else int(0.2 * N)
    n_col_samples = N - n_row_samples

    key, k1, k2 = random.split(key, 3)
    indices_rows = random.choice(k1, N, shape=(n_row_samples,), replace=False)

    remaining = jnp.setdiff1d(jnp.arange(N), indices_rows)
    indices_cols = random.choice(k2, remaining, shape=(n_col_samples,), replace=False)

    def _imbalance(X: Array, Y: Array) -> tuple[Array, Array]:
        d_X = pairwise_distances(distance_fn, X[indices_rows], X[indices_cols])
        d_Y = pairwise_distances(distance_fn, Y[indices_rows], Y[indices_cols])

        ranks, cards = _batch_relative_ranks(d_X, d_Y)
        total_cards = jnp.sum(cards)
        imb_xy = jnp.where(
            total_cards > 0,
            2.0 * (jnp.sum(ranks) / total_cards) / (n_col_samples - 1.0),
            jnp.nan,
        )

        r_ranks, r_cards = _batch_relative_ranks(d_Y, d_X)
        total_r_cards = jnp.sum(r_cards)
        imb_yx = jnp.where(
            total_r_cards > 0,
            2.0 * (jnp.sum(r_ranks) / total_r_cards) / (n_col_samples - 1.0),
            jnp.nan,
        )

        return imb_xy, imb_yx

    return jax.jit(_imbalance)


# Backwards compatible alias
L2_distance = l2_distance

__all__ = [
    "build_information_imbalance",
    "hamming_distance",
    "information_imbalance",
    "l1_distance",
    "l2_distance",
    "lhalf_distance",
    "pairwise_distances",
]
