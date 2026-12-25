"""Numerical routines extracted from historical research workflows."""

import numpy as np




def signed_index(a, b):

    a = float(a)
    b = float(b)

    if a + b == 0:
        return np.nan

    return (a - b) / (a + b)

def absolute_index(a, b):
    return abs(signed_index(a, b))
