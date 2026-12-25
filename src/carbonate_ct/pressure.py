"""Exact-coordinate descriptive pressure comparisons."""

from collections import defaultdict
from decimal import Decimal, localcontext


def finite_decimal(value):

    if value is None:
        return None

    if not str(value).strip():
        return None

    result = Decimal(str(value).strip())

    if not result.is_finite():
        raise ValueError("Nonfinite observation")

    return result


def decimal_median(values):

    values = sorted(values)

    if not values:
        return None

    with localcontext() as context:

        context.prec = 50
        n = len(values)

        if n % 2:
            return values[n // 2]

        return (
            values[n // 2 - 1]
            + values[n // 2]
        ) / Decimal(2)


def relative_change(reference, observed):

    reference = finite_decimal(reference)
    observed = finite_decimal(observed)

    if reference is None or observed is None:

        return None, "MISSING_PROPERTY"

    if reference == 0:

        return None, "ZERO_REFERENCE"

    with localcontext() as context:

        context.prec = 50

        result = (
            Decimal(100)
            * (observed - reference)
            / reference
        )

    return result, "AVAILABLE"


def pressure_groups(records):

    groups = defaultdict(list)

    for pressure, value in records:

        pressure = finite_decimal(pressure)
        value = finite_decimal(value)

        if pressure is None:
            raise ValueError("Missing pressure")

        groups[pressure]

        if value is not None:
            groups[pressure].append(value)

    return dict(groups)


def matched_pressure_response(
    reference_records,
    observed_records,
):
    """Compare group medians at exactly shared coordinates.

    Inputs must describe one compatible property,
    pressure representation and unit convention.
    No unit conversion or interpolation is performed.
    """

    reference = pressure_groups(
        reference_records
    )

    observed = pressure_groups(
        observed_records
    )

    common = sorted(
        reference.keys() & observed.keys()
    )

    results = []

    for pressure in common:

        a = decimal_median(reference[pressure])
        b = decimal_median(observed[pressure])

        change, status = relative_change(a, b)

        with localcontext() as context:

            context.prec = 50

            difference = (
                b - a
                if a is not None and b is not None
                else None
            )

        results.append({
            "pressure": pressure,
            "reference_count": len(
                reference[pressure]
            ),
            "observed_count": len(
                observed[pressure]
            ),
            "reference_median": a,
            "observed_median": b,
            "signed_difference": difference,
            "relative_change_percent": change,
            "status": status,
        })

    return results


def summarize_response(records):

    values = [
        row["relative_change_percent"]
        for row in records
        if row["relative_change_percent"]
        is not None
    ]

    return {
        "matched_levels": len(records),
        "available_levels": len(values),
        "missing_levels": len(records) - len(values),
        "median_signed_change_percent":
            decimal_median(values),
        "negative_levels": sum(v < 0 for v in values),
        "positive_levels": sum(v > 0 for v in values),
        "zero_levels": sum(v == 0 for v in values),
    }
