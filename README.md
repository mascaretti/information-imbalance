# Information Imbalance

Pure NumPy implementation of the information imbalance metric from the [DADApy tutorial](https://dadapy.readthedocs.io/en/latest/jupyter_example_2.html). The package measures how well neighbourhood structure in one space is preserved in another (no periodic-distance support).

## Why this exists
- Lightweight, dependency-minimal alternative for computing the two directional information imbalances.
- Supports custom distance functions, subsampling, and reproducible randomness.
- Exposes both a one-shot API and a small builder for repeated calls.

## Installation

```bash
pip install information-imbalance
```

For development (tests, Hypothesis):

```bash
pip install -e .[dev]
```

## Usage

```python
import numpy as np
from information_imbalance import information_imbalance, build_information_imbalance

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 3))          # origin space A
Y = X[:, :2] + rng.normal(scale=0.05, size=(200, 2))  # destination space B

imb_a_to_b, imb_b_to_a = information_imbalance(X, Y, rng=0, maxk=80)
print(imb_a_to_b, imb_b_to_a)

# If you plan to reuse the same parameters repeatedly
imbalance_fn = build_information_imbalance(k=2, maxk=80)
imb_a_to_b, imb_b_to_a = imbalance_fn(X, Y)
```

Key arguments:
- `k`: how many neighbours from the origin space are compared (default: 1).
- `maxk`: last neighbour considered in the destination space before assigning a random rank (default: `n_samples - 1`).
- `subset_size`: optional random subsampling of points to reduce the cost on large datasets.
- `distance_fn`: any callable returning a scalar distance; defaults to Euclidean.
- `rng`: `numpy.random.Generator` or seed for reproducible sampling and rank tie-breaking.

The function returns `(Δ(X→Y), Δ(Y→X))`, where values near 0 mean the first space predicts the second well, and values near 1 mean little shared structure.

## Testing

```bash
pytest
```

## License

MIT License © Andrea Mascaretti
