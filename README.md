# CALM: Bivariate Latent Causal Discovery from Mixed Data

Official core implementation of **Beyond Multiple Proxies: Bivariate Latent Causal Discovery from Mixed Data**.

## Overview

This repository provides the core implementation of **COCALM** (Algorithm 2 in the paper), a nonparametric causal direction discovery method for bivariate continuous–ordinal mixed data $`(X, Y)`$ induced by continuous latent variables $`(Z_1, Z_2)`$ under non-injective mechanisms.

Given a continuous variable $`X`$ and an ordinal variable $`Y \in \{0, 1, \dots, K-1\}`$, the method:
1. Constructs empirical copula ranks for $`X`$ and category-wise probability interval midpoints for $`Y`$.
2. Estimates the observable directional dependence components $`\widehat{D}_{X \to Y}`$ (via equal-frequency binning with $`B_n = \max(2, \lfloor n^{1/3} \rfloor)`$) and $`\widehat{D}_{Y \to X}`$ (via category-wise aggregation).
3. Applies interval-based discretization error corrections $`\widehat{\Delta}_{X \to Y}`$ and $`\widehat{\Delta}_{Y \to X}`$.
4. Compares the corrected directional scores $`\widehat{\rho}^{2}_{X \to Y}`$ and $`\widehat{\rho}^{2}_{Y \to X}`$ to determine the causal direction (`"X->Y"` or `"Y->X"`).

## Requirements

- Python >= 3.9
- `numpy`
- `scipy`

Install dependencies via:

```bash
pip install -r requirements.txt
```

## Quick Start

```python
import numpy as np
from COCALM import mixed_causal_direction

# Generate a synthetic continuous -> ordinal pair: Z1 -> Z2 = Z1^2 + noise
rng = np.random.default_rng(42)
n = 1000
z1 = rng.normal(size=n)
z2 = z1**2 + 0.3 * rng.normal(size=n)

# X is continuous; Y is discretized into K = 4 ordered categories {0, 1, 2, 3}
X = z1
thresholds = np.quantile(z2, [0.25, 0.5, 0.75])
Y = np.digitize(z2, thresholds)

direction = mixed_causal_direction(X, Y)
print("Estimated causal direction:", direction)  # Expected: "X->Y"
```

## API Reference

```python
mixed_causal_direction(X, Y, n_bins=None) -> str
```

- **`X`** (`array-like`, shape `(n,)`): Continuous observations (finite, non-constant).
- **`Y`** (`array-like`, shape `(n,)`): Ordinal observations consecutively encoded as `0, 1, ..., K-1` in their ordinal order ($`K \ge 2`$).
- **`n_bins`** (`int` or `None`, default=`None`): Number of equal-frequency bins for estimating $`\widehat{D}_{X \to Y}`$. If `None`, automatically set to $`\min(n, \max(2, \lfloor n^{1/3} \rfloor))`$.
- **Returns**: `"X->Y"` or `"Y->X"`.

## Repository Structure

```text
.
├── COCALM.py          # Core implementation of COCALM (Algorithm 2)
├── requirements.txt   # Python dependencies
└── README.md
```

## Citation

If you find this code useful, please cite our paper:

```bibtex
@inproceedings{zeng2027beyond,
  title={Beyond Multiple Proxies: Bivariate Latent Causal Discovery from Mixed Data},
  author={Zeng, Yan and Lai, Zhiqiang and Zhou, Keli and Liu, Furan and Xie, Feng},
  booktitle={AAAI},
  year={2027}
}
```

## License

This project is released under the MIT License.