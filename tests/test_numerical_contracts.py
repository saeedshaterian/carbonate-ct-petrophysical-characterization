from decimal import Decimal

import numpy as np
import pytest

from carbonate_ct.first_order import calculate_features
from carbonate_ct.texture import LEVELS, quantize, glcm, texture_features
from carbonate_ct.anisotropy import signed_index, absolute_index
from carbonate_ct.spatial import paired_values, pair_metrics
from carbonate_ct.decomposition import pair_increments, decompose
from carbonate_ct.regional import regions, gamma1, region_stats, variance_partition
from carbonate_ct.axial import gamma, increments, pearson, decomposition
from carbonate_ct.petrophysics import median
from carbonate_ct.temporal import average_ranks, rank_correlation
from carbonate_ct.integration import rank_agreement


def test_constant_intensity():

    x = np.full(100, 50, dtype=np.uint8)
    f, counts = calculate_features(x)

    assert counts.sum() == 100
    assert f["mean"] == 50
    assert f["variance_population"] == 0
    assert f["shannon_entropy_bits"] == 0


def test_binary_entropy():

    x = np.array([0, 255] * 100, dtype=np.uint8)
    f, _ = calculate_features(x)

    assert f["mean"] == 127.5
    assert f["shannon_entropy_bits"] == pytest.approx(1)


@pytest.mark.parametrize("levels", list(LEVELS))
def test_quantization(levels):

    x = np.array([[0, 255]], dtype=np.uint8)
    q = quantize(x, levels)

    assert q[0, 0] == 0
    assert q[0, 1] == levels - 1


def test_glcm_symmetry():

    q = np.array([[0, 1], [1, 0]])
    mask = np.ones_like(q, dtype=bool)

    p, n = glcm(q, mask, 2, 0, 1)

    assert n == 2
    assert p.sum() == pytest.approx(1)
    assert np.allclose(p, p.T)
    assert texture_features(p)["contrast"] == pytest.approx(1)


def test_mask_exclusion():

    q = np.array([[0, 1, 0]])
    mask = np.array([[True, True, False]])

    _, n = glcm(q, mask, 2, 0, 1)

    assert n == 1


def test_anisotropy():

    assert signed_index(3, 1) == pytest.approx(0.5)
    assert absolute_index(1, 3) == pytest.approx(0.5)
    assert np.isnan(signed_index(0, 0))


def test_spatial_semivariance():

    image = np.array([[0., 2., 4.]])
    mask = np.ones_like(image, dtype=bool)

    a, b = paired_values(image, mask, 0, 1)

    result = pair_metrics(
        a, b, image.mean(), image.var()
    )

    assert result["semivariance"] == pytest.approx(2)
    assert result["semivariance_identity_error"] < 1e-12


def test_spatial_cross_term():

    t = np.array([[0., 1., 2.]])
    r = np.array([[0., 2., 4.]])
    mask = np.ones_like(t, dtype=bool)

    dt = pair_increments(t, mask, 0, 1)
    dr = pair_increments(r, mask, 0, 1)

    result = decompose(dt + dr, dt, dr)

    assert result["original_semivariance"] == pytest.approx(4.5)
    assert result["semivariance_identity_error"] < 1e-12
    assert result["increment_reconstruction_error"] < 1e-12


def test_regional_masks():

    mask = np.ones((32, 32), dtype=bool)
    result = regions(mask, 15.5, 15.5, 16)

    assert not np.any(result["LEFT"] & result["RIGHT"])
    assert np.array_equal(
        result["LEFT"] | result["RIGHT"], mask
    )


def test_regional_constant():

    image = np.ones((20, 20), dtype=float)
    mask = np.ones_like(image, dtype=bool)

    value, n = gamma1(image, mask, 0)

    assert value == 0
    assert n == 380
    assert region_stats(image, mask)["variance"] == 0


def test_variance_partition():

    stats = {
        "A": {"pixel_count": 2, "mean": 0, "variance": 1},
        "B": {"pixel_count": 2, "mean": 2, "variance": 1},
    }

    mean, within, between = variance_partition(
        stats, ["A", "B"]
    )

    assert mean == pytest.approx(1)
    assert within == pytest.approx(1)
    assert between == pytest.approx(1)


def test_axial_increments():

    assert np.allclose(
        increments([0, 2, 4, 6], 1),
        [2, 2, 2],
    )

    assert gamma([2, 2, 2]) == pytest.approx(2)
    assert pearson([1, 2, 3], [3, 2, 1]) == pytest.approx(-1)


def test_axial_decomposition():

    t = np.array([0., 1., 2., 3.])
    r = 2 * t

    _, _, _, gy, gt, gr, cross = decomposition(
        t + r, t, r, 1
    )

    assert gy == pytest.approx(gt + gr + cross)


def test_decimal_median():

    assert median([]) is None

    assert median([
        Decimal("0.1"), Decimal("0.2")
    ]) == Decimal("0.15")


def test_average_ranks():

    assert average_ranks(
        [1, 2, 2, 4]
    ) == [1, 2.5, 2.5, 4]


@pytest.mark.parametrize("y,expected", [
    ([1, 2, 3, 4], 1),
    ([4, 3, 2, 1], -1),
])
def test_rank_correlation(y, expected):

    rho, status = rank_correlation(
        [1, 2, 3, 4], y
    )

    assert float(rho) == pytest.approx(expected)
    assert status == "DESCRIPTIVE_RANK_ASSOCIATION_AVAILABLE"


def test_unavailable_rank_correlation():

    rho, status = rank_correlation(
        [1, 2], [2, 1]
    )

    assert rho is None
    assert status == "INSUFFICIENT_BLOCK_COMPARISONS"


@pytest.mark.parametrize("a,b,expected", [
    (1, 1, "CONCORDANT"),
    (-1, -1, "CONCORDANT"),
    (1, -1, "DISCORDANT"),
    (0, 1, "TIE"),
])
def test_rank_agreement(a, b, expected):

    assert rank_agreement(a, b) == expected
