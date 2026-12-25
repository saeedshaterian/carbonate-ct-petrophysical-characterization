"""Numerical routines extracted from historical research workflows."""

import numpy as np




def gamma(d):
    d = np.asarray(d, dtype=float)
    return float(0.5 * np.mean(d ** 2))

def increments(y, lag):
    y = np.asarray(y, dtype=float)
    return y[lag:] - y[:-lag]

def pearson(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if len(a) < 3:
        return np.nan

    ac = a - a.mean()
    bc = b - b.mean()

    den = np.sqrt((ac @ ac) * (bc @ bc))

    if den <= 0:
        return np.nan

    return float((ac @ bc) / den)

def decomposition(y, t, r, lag):
    dy = increments(y, lag)
    dt = increments(t, lag)
    dr = increments(r, lag)

    gy = gamma(dy)
    gt = gamma(dt)
    gr = gamma(dr)

    cross = float(np.mean(dt * dr))

    return dy, dt, dr, gy, gt, gr, cross
