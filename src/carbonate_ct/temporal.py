"""Numerical routines extracted from historical research workflows."""

import math


def require(condition, label):
    if not condition:
        raise ValueError(label)


def average_ranks(values):
    indexes = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)

    i = 0

    while i < len(indexes):
        k = i + 1

        while k < len(indexes) and values[indexes[k]] == values[indexes[i]]:
            k += 1

        average = ((i + 1) + k) / 2.0

        for pos in indexes[i:k]:
            ranks[pos] = average

        i = k

    return ranks

def rank_correlation(x, y):
    if len(x) < 3:
        return None, "INSUFFICIENT_BLOCK_COMPARISONS"

    if len(set(x)) < 3:
        return None, "INSUFFICIENT_DISTINCT_TIME_COORDINATES"

    if len(set(y)) < 2:
        return None, "CONSTANT_PROPERTY_RESPONSE"

    rx = average_ranks(x)
    ry = average_ranks(y)

    mx = math.fsum(rx) / len(rx)
    my = math.fsum(ry) / len(ry)

    dx = [v - mx for v in rx]
    dy = [v - my for v in ry]

    denominator = math.sqrt(
        math.fsum(v * v for v in dx)
        * math.fsum(v * v for v in dy)
    )

    if denominator == 0:
        return None, "UNDEFINED_RANK_CORRELATION"

    rho = math.fsum(
        a * b for a, b in zip(dx, dy)
    ) / denominator

    require(-1.000000000001 <= rho <= 1.000000000001,
            "valid Spearman range")

    rho = max(-1.0, min(1.0, rho))

    return format(rho, ".12g"), "DESCRIPTIVE_RANK_ASSOCIATION_AVAILABLE"
