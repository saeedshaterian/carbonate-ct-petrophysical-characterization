"""Numerical routines extracted from historical research workflows."""

from decimal import Decimal




def median(values):

    if not values:
        return None

    values = sorted(values)

    n = len(values)

    if n % 2:
        return values[n // 2]

    return (
        values[n // 2 - 1] + values[n // 2]
    ) / Decimal(2)
