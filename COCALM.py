"""
Causal-direction identification for bivariate mixed data.

The method compares corrected directional-dependence scores for one
continuous variable X and one ordinal discrete variable Y.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.stats import rankdata


def mixed_causal_direction(
    X,
    Y,
    n_bins: Optional[int] = None,
) -> str:
    """
    Estimate the causal direction between one continuous variable and one
    ordinal discrete variable.

    Parameters
    ----------
    X : array-like
        Preprocessed continuous observations.

    Y : array-like
        Preprocessed ordinal observations. Categories must be consecutively
        encoded as 0, 1, ..., K-1 in their ordinal order.

    n_bins : int or None, default=None
        Number of equal-frequency bins used to estimate
        Var(E[tilde V | U]). When None, the number of bins is selected as

            max(2, floor(n^(1/3)))

        and capped at the sample size.

    Returns
    -------
    str
        Either "X->Y" or "Y->X".

    Raises
    ------
    ValueError
        If the inputs are invalid, non-finite, have inconsistent lengths,
        contain a constant X, or use invalid ordinal labels.
    """
    x = np.asarray(X, dtype=float)
    y_float = np.asarray(Y, dtype=float)

    if x.ndim != 1 or y_float.ndim != 1:
        raise ValueError("X and Y must both be one-dimensional arrays.")

    if len(x) != len(y_float):
        raise ValueError("X and Y must contain the same number of samples.")

    n = len(x)
    if n < 2:
        raise ValueError("At least two paired observations are required.")

    if not np.all(np.isfinite(x)):
        raise ValueError("X contains non-finite values.")

    if not np.all(np.isfinite(y_float)):
        raise ValueError("Y contains non-finite values.")

    if np.std(x) <= 1e-12:
        raise ValueError("X must not be constant.")

    if not np.all(y_float == np.floor(y_float)):
        raise ValueError("Y must contain integer-valued ordinal labels.")

    y = y_float.astype(int)
    unique_categories = np.unique(y)

    if len(unique_categories) < 2:
        raise ValueError("Y must contain at least two ordinal categories.")

    expected_categories = np.arange(len(unique_categories))
    if not np.array_equal(unique_categories, expected_categories):
        raise ValueError(
            "Y categories must be consecutively encoded as 0, 1, ..., K-1."
        )

    # Select the number of equal-frequency bins from the sample size.
    if n_bins is None:
        n_bins = min(
            n,
            max(
                2,
                int(np.floor(np.cbrt(n))),
            ),
        )
    else:
        try:
            n_bins_float = float(n_bins)
        except (TypeError, ValueError) as exc:
            raise ValueError("n_bins must be an integer or None.") from exc

        if not np.isfinite(n_bins_float) or not n_bins_float.is_integer():
            raise ValueError("n_bins must be a finite integer.")

        n_bins = int(n_bins_float)
        if n_bins < 2:
            raise ValueError("n_bins must be at least 2.")

        n_bins = min(n_bins, n)

    K = len(unique_categories)

    # Step 1: Compute the empirical copula rank U.
    U = (
        rankdata(
            x,
            method="average",
        )
        - 0.5
    ) / n

    # Step 2: Compute category probabilities and interval midpoints tilde V.
    category_counts = np.bincount(
        y,
        minlength=K,
    ).astype(float)

    category_probabilities = category_counts / n

    left_boundaries = np.r_[
        0.0,
        np.cumsum(category_probabilities)[:-1],
    ]

    category_midpoints = (
        left_boundaries
        + category_probabilities / 2.0
    )

    tilde_V = category_midpoints[y]

    # Step 3: Compute
    #
    #     D_X_to_Y = 12 Var(E[tilde V | U])
    #
    # using equal-frequency bins of U.
    order = np.argsort(
        U,
        kind="mergesort",
    )

    tilde_V_sorted = tilde_V[order]

    bin_index = np.minimum(
        np.arange(n) * n_bins // n,
        n_bins - 1,
    )

    bin_counts = np.bincount(
        bin_index,
        minlength=n_bins,
    ).astype(float)

    bin_sums = np.bincount(
        bin_index,
        weights=tilde_V_sorted,
        minlength=n_bins,
    )

    bin_means = np.divide(
        bin_sums,
        bin_counts,
        out=np.zeros(
            n_bins,
            dtype=float,
        ),
        where=bin_counts > 0,
    )

    bin_probabilities = bin_counts / n

    D_X_to_Y = (
        12.0
        * np.sum(
            bin_probabilities
            * (
                bin_means
                - tilde_V.mean()
            )
            ** 2
        )
    )

    # Step 4: Compute
    #
    #     D_Y_to_X = 12 Var(E[U | Y]).
    category_U_sums = np.bincount(
        y,
        weights=U,
        minlength=K,
    )

    category_U_means = np.divide(
        category_U_sums,
        category_counts,
        out=np.zeros(
            K,
            dtype=float,
        ),
        where=category_counts > 0,
    )

    D_Y_to_X = (
        12.0
        * np.sum(
            category_probabilities
            * (
                category_U_means
                - U.mean()
            )
            ** 2
        )
    )

    # Step 5: Compute the midpoint correction for X -> Y.
    probability_cubic_sum = np.sum(
        category_probabilities**3
    )

    radius_X_to_Y = np.sqrt(
        probability_cubic_sum
    )

    lower_X_to_Y = (
        max(
            0.0,
            np.sqrt(
                max(
                    D_X_to_Y,
                    0.0,
                )
            )
            - radius_X_to_Y,
        )
        ** 2
    )

    upper_X_to_Y = min(
        1.0,
        (
            np.sqrt(
                max(
                    D_X_to_Y,
                    0.0,
                )
            )
            + radius_X_to_Y
        )
        ** 2,
    )

    midpoint_X_to_Y = (
        lower_X_to_Y
        + upper_X_to_Y
    ) / 2.0

    # Use alpha_X_to_Y = 1.
    delta_X_to_Y = (
        midpoint_X_to_Y
        - D_X_to_Y
    )

    D_X_to_Y_corrected = np.clip(
        D_X_to_Y
        + delta_X_to_Y,
        0.0,
        1.0,
    )

    # Step 6: Compute the midpoint correction for Y -> X.
    #
    # The base identification interval is [D_Y_to_X, 1], and
    # alpha_Y_to_X = 1 / K.
    midpoint_Y_to_X = (
        D_Y_to_X + 1.0
    ) / 2.0

    alpha_Y_to_X = 1.0 / K

    delta_Y_to_X = (
        alpha_Y_to_X
        * (
            midpoint_Y_to_X
            - D_Y_to_X
        )
    )

    D_Y_to_X_corrected = np.clip(
        D_Y_to_X
        + delta_Y_to_X,
        0.0,
        1.0,
    )

    # Step 7: Compare the corrected directional scores.
    if D_X_to_Y_corrected > D_Y_to_X_corrected:
        return "X->Y"

    # Preserve the original decision rule: an exact tie is assigned to Y->X.
    return "Y->X"