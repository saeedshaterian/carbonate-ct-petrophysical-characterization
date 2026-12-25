"""Independent geometric ROI utilities."""

import numpy as np


def circular_mask(shape, center, radius):
    """Construct a circular mask in pixel coordinates."""

    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError("Invalid image shape")

    cy, cx = map(float, center)
    radius = float(radius)

    if not np.all(np.isfinite([cy, cx, radius])):
        raise ValueError("Nonfinite geometry")

    if radius <= 0:
        raise ValueError("Radius must be positive")

    y, x = np.ogrid[:shape[0], :shape[1]]

    return (
        (x - cx) ** 2 + (y - cy) ** 2
        <= radius ** 2
    )


def controlled_roi(
    image,
    center,
    outer_radius,
    radius_fraction=0.8,
    valid_mask=None,
):
    """Extract a user-defined interior circular ROI."""

    image = np.asarray(image)

    if image.ndim != 2:
        raise ValueError("Expected a 2D image")

    if not 0 < radius_fraction <= 1:
        raise ValueError("Invalid radius fraction")

    mask = circular_mask(
        image.shape,
        center,
        outer_radius * radius_fraction,
    )

    if valid_mask is not None:

        valid_mask = np.asarray(
            valid_mask, dtype=bool
        )

        if valid_mask.shape != image.shape:
            raise ValueError("Mask shape mismatch")

        mask &= valid_mask

    if not mask.any():
        raise ValueError("Empty ROI")

    values = image[mask]

    if not np.isfinite(values).all():
        raise ValueError("Nonfinite ROI values")

    return mask, values
