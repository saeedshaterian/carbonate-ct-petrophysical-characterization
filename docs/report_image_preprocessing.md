# Report-image CT preprocessing

This extension provides exploratory two-dimensional
image processing for CT report images.

## Scientific functions

- Fixed-profile report layout detection.
- Pixel-preserving RGB panel extraction.
- Specimen envelope detection and geometry fitting.
- Nested guarded region-of-interest construction.
- Topological and grayscale diagnostics.
- Conservative bright-component screening.
- Spatial-window overlap and separation assessment.

## Scope

The report-layout algorithm assumes three rows of
four transverse panels, two rows of two longitudinal
panels, and one optical panel.

The methods operate on image pixels. They do not
establish Hounsfield-unit calibration, physical
voxel dimensions, pore volume, porosity, mineral
identity, or absence of annotations.

Bright connected components are screening candidates
rather than semantically verified annotations.

No automatic removal of internal image intensities
is performed.

## Installation

    python -m pip install .[imaging,test]

## Validation

Public tests use synthetic images only.
No experimental images or private measurement tables
are included in the repository.

Version 0.2.0 is archived in Zenodo: [10.5281/zenodo.25663907](https://doi.org/10.5281/zenodo.25663907).

## Synthetic demonstration

Run `python examples/report_preprocessing_demo.py` after installing the imaging extra.
