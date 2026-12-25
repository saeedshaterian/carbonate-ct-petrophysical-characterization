"""Numerical routines extracted from historical research workflows."""

import math
import numpy as np




def paired_values(image, mask, dy, dx):

    h, w = image.shape

    if abs(dy) >= h or abs(dx) >= w:
        return np.array([]), np.array([])

    y0 = max(0, -dy)
    y1 = min(h, h - dy)

    x0 = max(0, -dx)
    x1 = min(w, w - dx)

    a = image[y0:y1, x0:x1]

    b = image[
        y0 + dy:y1 + dy,
        x0 + dx:x1 + dx
    ]

    valid = (
        mask[y0:y1, x0:x1]
        & mask[
            y0 + dy:y1 + dy,
            x0 + dx:x1 + dx
        ]
    )

    return (
        a[valid].astype(np.float64),
        b[valid].astype(np.float64)
    )

def pair_metrics(a, b, mu, variance):

    n = len(a)

    if n == 0:
        raise ValueError("No valid pixel pairs")

    diff = a - b

    gamma = float(0.5 * np.mean(diff ** 2))

    da = a - mu
    db = b - mu

    covariance = float(np.mean(da * db))

    endpoint_second_moment = float(
        0.5 * np.mean(da ** 2 + db ** 2)
    )

    identity_error = abs(
        gamma - (endpoint_second_moment - covariance)
    )

    ac = covariance / variance if variance > 0 else np.nan

    normalized_gamma = (
        gamma / variance if variance > 0 else np.nan
    )

    va = float(np.var(a))
    vb = float(np.var(b))

    if va > 0 and vb > 0:
        pearson = float(
            np.mean((a - a.mean()) * (b - b.mean()))
            / math.sqrt(va * vb)
        )
    else:
        pearson = np.nan

    return {
        "valid_pixel_pairs": n,
        "semivariance": gamma,
        "normalized_semivariance": normalized_gamma,
        "roi_centered_covariance": covariance,
        "roi_centered_autocorrelation": ac,
        "pair_pearson_correlation": pearson,
        "endpoint_a_mean": float(a.mean()),
        "endpoint_b_mean": float(b.mean()),
        "endpoint_a_variance": va,
        "endpoint_b_variance": vb,
        "endpoint_second_moment": endpoint_second_moment,
        "semivariance_identity_error": identity_error
    }
