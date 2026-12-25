"""Numerical routines extracted from historical research workflows."""

import numpy as np




LEVELS = [16, 32, 64]

def quantize(gray, levels):

    assert gray.dtype == np.uint8
    assert levels in LEVELS

    q = (
        gray.astype(np.int32) * levels // 256
    )

    assert q.min() >= 0
    assert q.max() < levels

    return q

def paired_arrays(q, mask, dy, dx):

    h, w = q.shape

    y0 = max(0, -dy)
    y1 = min(h, h - dy)

    x0 = max(0, -dx)
    x1 = min(w, w - dx)

    a = q[y0:y1, x0:x1]
    b = q[y0+dy:y1+dy, x0+dx:x1+dx]

    ma = mask[y0:y1, x0:x1]
    mb = mask[y0+dy:y1+dy, x0+dx:x1+dx]

    valid = ma & mb

    return a[valid], b[valid]

def glcm(q, mask, levels, dy, dx):

    a, b = paired_arrays(q, mask, dy, dx)

    n = len(a)

    assert n > 0

    counts = np.bincount(
        a * levels + b,
        minlength=levels * levels
    ).reshape(levels, levels)

    assert counts.sum() == n

    symmetric = counts + counts.T

    assert symmetric.sum() == 2 * n

    p = symmetric.astype(np.float64) / (2 * n)

    assert np.isclose(p.sum(), 1.0)
    assert np.allclose(p, p.T)

    return p, n

def texture_features(p):

    levels = p.shape[0]

    i, j = np.indices(p.shape)

    diff = i - j

    pi = p.sum(axis=1)
    pj = p.sum(axis=0)

    index = np.arange(levels, dtype=float)

    mui = np.sum(index * pi)
    muj = np.sum(index * pj)

    sdi = np.sqrt(
        np.sum((index - mui)**2 * pi)
    )

    sdj = np.sqrt(
        np.sum((index - muj)**2 * pj)
    )

    contrast = np.sum(p * diff**2)
    dissimilarity = np.sum(p * np.abs(diff))
    homogeneity = np.sum(p / (1 + diff**2))
    asm = np.sum(p**2)

    positive = p[p > 0]

    correlation = (
        np.sum(
            p * (i - mui) * (j - muj)
        ) / (sdi * sdj)
        if sdi > 0 and sdj > 0
        else np.nan
    )

    return {
        "contrast": float(contrast),
        "normalized_contrast": float(
            contrast / (levels - 1)**2
        ),
        "dissimilarity": float(dissimilarity),
        "normalized_dissimilarity": float(
            dissimilarity / (levels - 1)
        ),
        "homogeneity": float(homogeneity),
        "asm": float(asm),
        "energy": float(np.sqrt(asm)),
        "correlation": float(correlation),
        "joint_entropy_bits": float(
            -np.sum(positive * np.log2(positive))
        ),
        "normalized_joint_entropy": float(
            -np.sum(positive * np.log2(positive))
            / np.log2(levels**2)
        ),
        "maximum_probability": float(p.max())
    }
