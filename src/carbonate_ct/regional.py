"""Numerical routines extracted from historical research workflows."""

import numpy as np




def regions(mask, cx, cy, radius):

    yy, xx = np.indices(mask.shape)

    x = (xx - cx) / radius
    y = (yy - cy) / radius

    left = x < 0
    top = y < 0

    core = x*x + y*y <= 0.5

    return {
        "FULL": mask,
        "LEFT": mask & left,
        "RIGHT": mask & ~left,
        "TOP": mask & top,
        "BOTTOM": mask & ~top,
        "TL": mask & top & left,
        "TR": mask & top & ~left,
        "BL": mask & ~top & left,
        "BR": mask & ~top & ~left,
        "CORE": mask & core,
        "RING": mask & ~core
    }

def gamma1(image, mask, axis):

    if axis == 0:
        a, b = image[:, :-1], image[:, 1:]
        valid = mask[:, :-1] & mask[:, 1:]
    else:
        a, b = image[:-1, :], image[1:, :]
        valid = mask[:-1, :] & mask[1:, :]

    delta = b[valid] - a[valid]

    if len(delta) == 0:
        raise RuntimeError("No valid regional pairs")

    return float(0.5 * np.mean(delta**2)), len(delta)

def region_stats(image, mask):

    v = image[mask]

    if len(v) < 100:
        raise RuntimeError("Insufficient regional pixels")

    median = float(np.median(v))
    mad = float(np.median(np.abs(v - median)))

    gx, nx = gamma1(image, mask, 0)
    gy, ny = gamma1(image, mask, 1)

    return {
        "pixel_count": len(v),
        "mean": float(v.mean()),
        "variance": float(v.var(ddof=0)),
        "sd": float(v.std(ddof=0)),
        "median": median,
        "mad": mad,
        "iqr": float(np.quantile(v, .75) - np.quantile(v, .25)),
        "gamma1_horizontal": gx,
        "gamma1_vertical": gy,
        "gamma1_axial_mean": (gx + gy) / 2,
        "horizontal_pairs": nx,
        "vertical_pairs": ny
    }

def index(a, b):
    if a + b == 0:
        return np.nan
    return (a - b) / (a + b)

def variance_partition(stats, names):

    n = np.array([stats[k]["pixel_count"] for k in names])
    m = np.array([stats[k]["mean"] for k in names])
    v = np.array([stats[k]["variance"] for k in names])

    w = n / n.sum()
    mean = float(np.sum(w*m))

    within = float(np.sum(w*v))
    between = float(np.sum(w*(m-mean)**2))

    return mean, within, between
