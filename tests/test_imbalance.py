import numpy as np
import hypothesis.extra.numpy as hnp
from hypothesis import given, settings, strategies as st
from numpy.testing import assert_allclose

from information_imbalance import information_imbalance


def test_identical_spaces_yield_small_imbalance():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 3))

    imb_xy, imb_yx = information_imbalance(
        X, X, rng=rng, maxk=X.shape[0] - 1
    )

    expected = 2.0 / X.shape[0]
    assert_allclose(imb_xy, expected, rtol=0.05, atol=1e-6)
    assert_allclose(imb_yx, expected, rtol=0.05, atol=1e-6)


def test_directional_signal_detects_information_loss():
    rng = np.random.default_rng(0)
    base = rng.uniform(-1.5, 1.5, size=(250, 1))
    noise = rng.normal(scale=0.05, size=(250, 1))

    enriched = np.hstack([base, base + noise])
    collapsed = base**2  # drops sign information

    imb_enriched_to_collapsed, imb_collapsed_to_enriched = information_imbalance(
        enriched, collapsed, rng=rng, maxk=60
    )

    assert imb_enriched_to_collapsed < 0.35
    assert imb_collapsed_to_enriched > imb_enriched_to_collapsed + 0.2


def test_independent_spaces_are_close_to_one():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(120, 4))
    Y = rng.normal(size=(120, 4))

    imb_xy, imb_yx = information_imbalance(
        X, Y, rng=rng, maxk=X.shape[0] - 1
    )

    assert_allclose(imb_xy, 1.0, atol=0.2)
    assert_allclose(imb_yx, 1.0, atol=0.2)


@settings(max_examples=25)
@given(
    hnp.arrays(
        dtype=np.float64,
        shape=hnp.array_shapes(min_dims=2, max_dims=2, min_side=3, max_side=8),
        elements=st.floats(min_value=-5, max_value=5, allow_nan=False, allow_infinity=False),
    )
)
def test_self_imbalance_remains_small_for_random_data(samples: np.ndarray):
    imbalances = information_imbalance(
        samples, samples, rng=0, maxk=samples.shape[0] - 1
    )
    expected = 2.0 / samples.shape[0]
    assert imbalances[0] < expected * 1.5
    assert imbalances[1] < expected * 1.5


@settings(max_examples=20)
@given(
    hnp.arrays(
        dtype=np.float64,
        shape=hnp.array_shapes(min_dims=2, max_dims=2, min_side=3, max_side=7),
        elements=st.floats(min_value=-3, max_value=3, allow_nan=False, allow_infinity=False),
    )
)
def test_permuting_samples_does_not_change_imbalance(samples: np.ndarray):
    permuted = samples.copy()
    rng = np.random.default_rng(1)
    rng.shuffle(permuted, axis=0)

    first = information_imbalance(
        samples, samples, rng=0, maxk=samples.shape[0] - 1
    )
    second = information_imbalance(
        permuted, permuted, rng=0, maxk=permuted.shape[0] - 1
    )

    assert_allclose(first, second, rtol=1e-6, atol=1e-6)
