"""Polynomial spatial trend and residual decomposition."""

import numpy as np


def fit_spatial_trend(image, mask, degree=1):

    image = np.asarray(image, dtype=float)
    mask = np.asarray(mask, dtype=bool)

    if image.ndim != 2 or image.shape != mask.shape:
        raise ValueError("Invalid image or mask")

    if degree not in (0, 1, 2):
        raise ValueError("Degree must be 0, 1 or 2")

    if not mask.any():
        raise ValueError("Empty mask")

    values = image[mask]

    if not np.isfinite(values).all():
        raise ValueError("Nonfinite observations")

    y, x = np.indices(image.shape, dtype=float)

    x = (
        x - (image.shape[1] - 1) / 2
    ) / max(image.shape[1] - 1, 1)

    y = (
        y - (image.shape[0] - 1) / 2
    ) / max(image.shape[0] - 1, 1)

    terms = [np.ones(image.shape)]

    if degree >= 1:
        terms.extend([x, y])

    if degree == 2:
        terms.extend([x*x, x*y, y*y])

    design = np.column_stack([
        term[mask] for term in terms
    ])

    coefficients, _, rank, _ = np.linalg.lstsq(
        design, values, rcond=None
    )

    if rank != len(terms):
        raise ValueError("Rank-deficient trend model")

    fitted = design @ coefficients
    residual = values - fitted

    trend_image = np.full(image.shape, np.nan)
    residual_image = np.full(image.shape, np.nan)

    trend_image[mask] = fitted
    residual_image[mask] = residual

    observed_variance = float(np.var(values))
    residual_variance = float(np.var(residual))

    reduction = (
        100 * (
            1 - residual_variance / observed_variance
        )
        if observed_variance > 0
        else None
    )

    return {
        "coefficients": coefficients,
        "trend": trend_image,
        "residual": residual_image,
        "observed_variance": observed_variance,
        "residual_variance": residual_variance,
        "variance_reduction_percent": reduction,
        "rank": int(rank),
    }
