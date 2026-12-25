"""Numerical routines extracted from historical research workflows."""

import numpy as np
from scipy.stats import skew, kurtosis




def calculate_features(values):

    raw = np.asarray(values)

    assert raw.ndim == 1
    assert raw.dtype == np.uint8
    assert len(raw) > 1

    x = raw.astype(np.float64)

    counts = np.bincount(
        raw, minlength=256
    )

    probabilities = counts / len(raw)
    positive = probabilities[probabilities > 0]

    entropy = -np.sum(
        positive * np.log2(positive)
    )

    uniformity = np.sum(probabilities ** 2)

    q = np.percentile(
        x,
        [1, 5, 10, 25, 50, 75, 90, 95, 99],
        method="linear"
    )

    mean = np.mean(x)
    median = q[4]
    variance = np.var(x, ddof=0)
    sd = np.std(x, ddof=0)

    nonconstant = variance > 0

    features = {
        "pixel_count": int(len(x)),
        "minimum": float(np.min(x)),
        "maximum": float(np.max(x)),
        "mean": float(mean),
        "median": float(median),
        "variance_population": float(variance),
        "sd_population": float(sd),
        "mad_unscaled": float(
            np.median(np.abs(x - median))
        ),
        "iqr": float(q[5] - q[3]),
        "skewness_bias_corrected": (
            float(skew(x, bias=False))
            if nonconstant else np.nan
        ),
        "excess_kurtosis_bias_corrected": (
            float(kurtosis(x, fisher=True, bias=False))
            if nonconstant else np.nan
        ),
        "shannon_entropy_bits": float(entropy),
        "histogram_uniformity": float(uniformity),
        "rms": float(np.sqrt(np.mean(x ** 2))),
        "p01": float(q[0]),
        "p05": float(q[1]),
        "p10": float(q[2]),
        "p25": float(q[3]),
        "p75": float(q[5]),
        "p90": float(q[6]),
        "p95": float(q[7]),
        "p99": float(q[8]),
        "robust_range_p95_p05": float(q[7] - q[1]),
        "intensity_zero_fraction": float(
            probabilities[0]
        ),
        "intensity_255_fraction": float(
            probabilities[255]
        ),
        "occupied_gray_levels": int(
            np.count_nonzero(counts)
        ),
        "constant_intensity": bool(not nonconstant)
    }

    return features, counts
