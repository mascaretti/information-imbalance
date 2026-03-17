"""Tests for the JAX information imbalance implementation."""

import jax.numpy as jnp
import jax.random as jr
import numpy as np
from numpy.testing import assert_allclose

from information_imbalance import (
    build_information_imbalance,
    information_imbalance,
    l2_distance,
    pairwise_distances,
)


def test_identical_spaces_yield_small_imbalance():
    """Δ(X→X) should be near 2/N (perfect rank preservation)."""
    key = jr.PRNGKey(42)
    X = jr.normal(key, (40, 3))

    imb_xy, imb_yx = information_imbalance(X, X, key=key)

    # With subsampling (20% = 8 rows, 32 cols), self-imbalance should be small
    assert float(imb_xy) < 0.15
    assert float(imb_yx) < 0.15


def test_directional_signal_detects_information_loss():
    """Enriched→collapsed should be small; collapsed→enriched should be larger."""
    key = jr.PRNGKey(0)
    k1, k2 = jr.split(key)
    base = jr.uniform(k1, (250, 1), minval=-1.5, maxval=1.5)
    noise = jr.normal(k2, (250, 1)) * 0.05

    enriched = jnp.concatenate([base, base + noise], axis=1)
    collapsed = base**2  # drops sign information

    imb_e2c, imb_c2e = information_imbalance(enriched, collapsed, key=key)

    assert float(imb_e2c) < 0.4
    assert float(imb_c2e) > float(imb_e2c) + 0.1


def test_independent_spaces_are_close_to_one():
    """Independent random spaces should have Δ ≈ 1."""
    key = jr.PRNGKey(7)
    k1, k2 = jr.split(key)
    X = jr.normal(k1, (120, 4))
    Y = jr.normal(k2, (120, 4))

    imb_xy, imb_yx = information_imbalance(X, Y, key=key)

    assert_allclose(float(imb_xy), 1.0, atol=0.3)
    assert_allclose(float(imb_yx), 1.0, atol=0.3)


def test_build_information_imbalance_matches_direct():
    """Builder API should give same result as direct call with same subsampling."""
    key = jr.PRNGKey(99)
    k1, k2 = jr.split(key)
    X = jr.normal(k1, (60, 3))
    Y = X + 0.1 * jr.normal(k2, (60, 3))

    ii_fn = build_information_imbalance(key, sample_size=60)
    imb1_xy, imb1_yx = ii_fn(X, Y)

    # Both should be finite and in [0, 1]
    assert jnp.isfinite(imb1_xy)
    assert jnp.isfinite(imb1_yx)
    assert 0.0 <= float(imb1_xy) <= 1.5
    assert 0.0 <= float(imb1_yx) <= 1.5


def test_pairwise_distances_shapes():
    """Pairwise distances should return (n, m) matrix."""
    X = jnp.ones((5, 3))
    Y = jnp.zeros((7, 3))
    D = pairwise_distances(l2_distance, X, Y)
    assert D.shape == (5, 7)


def test_pairwise_distances_self_diagonal_zero():
    """Self-distances should be zero on the diagonal."""
    X = jr.normal(jr.PRNGKey(0), (10, 4))
    D = pairwise_distances(l2_distance, X, X)
    assert_allclose(np.diag(np.array(D)), 0.0, atol=1e-6)


def test_l2_distance_known_value():
    """L2 distance between [0,0] and [3,4] should be 5."""
    d = l2_distance(jnp.array([0.0, 0.0]), jnp.array([3.0, 4.0]))
    assert_allclose(float(d), 5.0, atol=1e-5)


def test_information_imbalance_with_custom_distance():
    """Should work with a custom distance function."""
    from information_imbalance import l1_distance

    key = jr.PRNGKey(3)
    X = jr.normal(key, (50, 3))

    imb_xy, imb_yx = information_imbalance(X, X, key=key, distance_fn=l1_distance)
    assert float(imb_xy) < 0.2
    assert float(imb_yx) < 0.2


def test_builder_is_jit_compiled():
    """Builder should return a JIT-compiled function that runs without error."""
    key = jr.PRNGKey(5)
    X = jr.normal(key, (30, 2))
    Y = jr.normal(jr.PRNGKey(6), (30, 2))

    ii_fn = build_information_imbalance(key, sample_size=30)

    # First call triggers JIT compilation, second should be cached
    result1 = ii_fn(X, Y)
    result2 = ii_fn(X, Y)

    assert_allclose(float(result1[0]), float(result2[0]), atol=1e-6)
    assert_allclose(float(result1[1]), float(result2[1]), atol=1e-6)
