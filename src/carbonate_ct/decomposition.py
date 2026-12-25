"""Numerical routines extracted from historical research workflows."""

import numpy as np




def pair_increments(array, mask, dy, dx):

    h, w = mask.shape

    y0 = max(0, -dy)
    y1 = min(h, h - dy)

    x0 = max(0, -dx)
    x1 = min(w, w - dx)

    a = (
        slice(y0, y1),
        slice(x0, x1)
    )

    b = (
        slice(y0 + dy, y1 + dy),
        slice(x0 + dx, x1 + dx)
    )

    valid = mask[a] & mask[b]

    return array[b][valid] - array[a][valid]

def decompose(di, dt, dr):

    if not (len(di) == len(dt) == len(dr)):
        raise RuntimeError("Pair count mismatch")

    if len(di) == 0:
        raise RuntimeError("No valid pixel pairs")

    gi = float(0.5 * np.mean(di * di))
    gt = float(0.5 * np.mean(dt * dt))
    gr = float(0.5 * np.mean(dr * dr))

    cross = float(np.mean(dt * dr))

    return {
        "valid_pixel_pairs": len(di),
        "original_semivariance": gi,
        "trend_semivariance": gt,
        "residual_semivariance": gr,
        "trend_residual_cross_term": cross,
        "reconstructed_semivariance": gt + gr + cross,
        "semivariance_identity_error": abs(
            gi - gt - gr - cross
        ),
        "increment_reconstruction_error": float(
            np.max(np.abs(di - dt - dr))
        )
    }
