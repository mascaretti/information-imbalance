# Information Imbalance

JAX implementation of the information imbalance metric from the [DADApy tutorial](https://dadapy.readthedocs.io/en/latest/jupyter_example_2.html). The package measures how well neighbourhood structure in one space is preserved in another.

## Why this exists
- Fast, JIT-compiled computation via JAX (`vmap` + `jit`).
- Supports custom distance functions and row/column subsampling for scalability.
- Exposes both a one-shot API and a builder for repeated calls with pre-computed indices.

## Installation

```bash
pip install git+https://github.com/mascaretti/information-imbalance.git
```

For development:

```bash
pip install -e ".[dev]"
```

## Usage

```python
import jax.numpy as jnp
from jax import random
from information_imbalance import information_imbalance, build_information_imbalance

key = random.PRNGKey(0)
k1, k2 = random.split(key)
X = random.normal(k1, (200, 3))
Y = X[:, :2] + 0.05 * random.normal(k2, (200, 2))

imb_xy, imb_yx = information_imbalance(X, Y, key=key)
print(float(imb_xy), float(imb_yx))

# Pre-compute subsampling indices for repeated calls
ii_fn = build_information_imbalance(key, sample_size=200)
imb_xy, imb_yx = ii_fn(X, Y)
```

The function returns `(Δ(X→Y), Δ(Y→X))`, where values near 0 mean the first space predicts the second well, and values near 1 mean little shared structure.

### Distance functions

Built-in: `l2_distance` (default), `l1_distance`, `lhalf_distance`, `hamming_distance`.

Any callable `(x, y) -> scalar` works:

```python
def cosine_distance(x, y):
    return 1 - jnp.dot(x, y) / (jnp.linalg.norm(x) * jnp.linalg.norm(y))

imb_xy, imb_yx = information_imbalance(X, Y, key=key, distance_fn=cosine_distance)
```

## Testing

```bash
pytest
```

## License

MIT License © Andrea Mascaretti
