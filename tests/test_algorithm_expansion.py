from decimal import Decimal

import numpy as np
import pytest

from carbonate_ct.geometry import (
    circular_mask,
    controlled_roi,
)

from carbonate_ct.pressure import (
    relative_change,
    matched_pressure_response,
    summarize_response,
)

from carbonate_ct.robustness import (
    pairwise_agreement,
    selection_sensitivity,
    summarize_sensitivity,
)

from carbonate_ct.trend import fit_spatial_trend


def test_circle_geometry():

    mask = circular_mask((11, 11), (5, 5), 2)

    assert mask.sum() == 13
    assert mask[5, 5]
    assert np.array_equal(mask, mask[::-1])
    assert np.array_equal(mask, mask[:, ::-1])


def test_controlled_roi():

    image = np.ones((11, 11))

    mask, values = controlled_roi(
        image, (5, 5), 4, 0.5
    )

    assert mask.sum() == 13
    assert len(values) == 13
    assert np.all(values == 1)


def test_roi_exclusion():

    image = np.ones((11, 11))
    valid = np.ones_like(image, dtype=bool)
    valid[5, 5] = False

    mask, values = controlled_roi(
        image, (5, 5), 4, 0.5, valid
    )

    assert mask.sum() == 12
    assert len(values) == 12


@pytest.mark.parametrize("radius", [0, -1, np.nan])
def test_invalid_radius(radius):

    with pytest.raises(ValueError):

        circular_mask((10, 10), (5, 5), radius)


def test_relative_change():

    value, status = relative_change("0.8", "0.4")

    assert value == Decimal("-50")
    assert status == "AVAILABLE"


def test_zero_reference():

    assert relative_change(0, 1) == (
        None, "ZERO_REFERENCE"
    )


def test_missing_property():

    assert relative_change(None, 1) == (
        None, "MISSING_PROPERTY"
    )


def test_exact_pressure_matching():

    rows = matched_pressure_response(
        [(1000, 10), (2000, 8), (3000, 6)],
        [(1000, 8), (2001, 7), (3000, 3)],
    )

    assert [r["pressure"] for r in rows] == [
        Decimal(1000), Decimal(3000)
    ]

    summary = summarize_response(rows)

    assert summary["matched_levels"] == 2

    assert (
        summary["median_signed_change_percent"]
        == Decimal("-35")
    )


def test_duplicate_pressure_levels():

    rows = matched_pressure_response(
        [(1000, 8), (1000, 12)],
        [(1000, 4), (1000, 6)],
    )

    assert len(rows) == 1
    assert rows[0]["reference_count"] == 2
    assert rows[0]["reference_median"] == Decimal(10)

    assert (
        rows[0]["relative_change_percent"]
        == Decimal("-50")
    )


def test_missing_pressure_property():

    rows = matched_pressure_response(
        [(1000, None)],
        [(1000, 5)],
    )

    assert len(rows) == 1
    assert rows[0]["status"] == "MISSING_PROPERTY"

    assert summarize_response(rows)[
        "median_signed_change_percent"
    ] is None


def test_no_interpolation():

    rows = matched_pressure_response(
        [(1000, 10), (2000, 8)],
        [(1500, 9)],
    )

    assert rows == []


def test_full_concordance():

    result = pairwise_agreement(
        {"A": 1, "B": 2, "C": 3},
        {"A": 2, "B": 4, "C": 6},
    )

    assert result["concordant"] == 3
    assert result["score"] == 3


def test_full_discordance():

    result = pairwise_agreement(
        {"A": 1, "B": 2, "C": 3},
        {"A": 6, "B": 4, "C": 2},
    )

    assert result["discordant"] == 3
    assert result["score"] == -3


def test_tied_responses():

    result = pairwise_agreement(
        {"A": 1, "B": 2, "C": 3},
        {"A": 0, "B": 0, "C": 0},
    )

    assert result["tied"] == 3
    assert result["score"] == 0


def test_selection_enumeration():

    records = selection_sensitivity(
        {
            "A": [1],
            "B": [2, 3, 4],
            "C": [5, 6, 7, 8],
        },
        {"A": 1, "B": 2, "C": 3},
    )

    result = summarize_sensitivity(records)

    assert result["scenario_count"] == 12
    assert result["fully_concordant"] == 12

    assert result[
        "all_selections_fully_concordant"
    ] is True


def test_nonuniversal_concordance():

    records = selection_sensitivity(
        {"A": [1, 5], "B": [2], "C": [3]},
        {"A": 1, "B": 2, "C": 3},
    )

    result = summarize_sensitivity(records)

    assert result["scenario_count"] == 2
    assert result["fully_concordant"] == 1
    assert result["mixed"] == 1

    assert result[
        "all_selections_fully_concordant"
    ] is False


def test_scenario_limit():

    with pytest.raises(ValueError):

        selection_sensitivity(
            {"A": [1, 2], "B": [3, 4]},
            {"A": 1, "B": 2},
            max_scenarios=3,
        )


@pytest.mark.parametrize("degree", [0, 1, 2])
def test_exact_polynomial_recovery(degree):

    y, x = np.indices((20, 20))

    image = np.full((20, 20), 10.0)

    if degree >= 1:
        image += 2*x + 3*y

    if degree == 2:
        image += x*x + x*y + y*y

    mask = np.ones_like(image, dtype=bool)

    result = fit_spatial_trend(
        image, mask, degree
    )

    assert np.max(
        np.abs(result["residual"][mask])
    ) < 1e-9

    assert np.allclose(
        result["trend"][mask]
        + result["residual"][mask],
        image[mask],
    )


def test_trend_mask():

    y, x = np.indices((20, 20))
    image = 2*x + 3*y

    mask = np.ones_like(image, dtype=bool)
    mask[:5] = False

    result = fit_spatial_trend(
        image, mask, degree=1
    )

    assert np.isnan(
        result["residual"][~mask]
    ).all()

    assert result[
        "variance_reduction_percent"
    ] == pytest.approx(100)


def test_rank_deficient_trend():

    image = np.ones((5, 5))
    mask = np.zeros_like(image, dtype=bool)
    mask[0] = True

    with pytest.raises(ValueError):

        fit_spatial_trend(image, mask, degree=2)
