# Carbonate CT and Petrophysical Characterization

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25641433.svg)](https://doi.org/10.5281/zenodo.25641433)

**Research software | Version 0.1.0**

Numerical methods for quantitative CT image
characterization, spatial heterogeneity analysis,
pressure-dependent petrophysical response and
descriptive parent-core integration.

## Research background

This project extends my MSc research in petroleum
engineering on the hysteresis of carbonate reservoir
rock properties under changes in hydrostatic pressure.

My original experimental research examined changes
in porosity and permeability during loading and
subsequent unloading. The computational development
combines quantitative analysis of archived CT imagery
with pressure-dependent petrophysical evidence.

The broader research archive contains eight numerical
CT specimen records associated with three parent-core
identifiers and CMS300 records for four experimental
samples.

This software release provides selected numerical
methods and independently implemented research
utilities. It does not distribute the original
experimental archive.

## Scientific capabilities

| Research component | Numerical methods |
|---|---|
| Image geometry | Controlled circular ROI extraction |
| Intensity statistics | First-order features and entropy |
| Texture | Masked gray-level co-occurrence matrices |
| Anisotropy | Signed and absolute directional indices |
| Spatial statistics | Pairwise metrics and semivariance |
| Spatial trends | Polynomial trend and residual fitting |
| Decomposition | Trend-residual cross-term analysis |
| Regional heterogeneity | Regional variance partitioning |
| Axial analysis | Profile increments and local variability |
| Petrophysics | Decimal median and relative response |
| Pressure matching | Exact-coordinate comparisons |
| Temporal analysis | Descriptive rank association |
| Parent integration | Pairwise rank agreement |
| Robustness | Deterministic sample-selection sensitivity |

## Scientific demonstrations

All figures in this section are generated from
synthetic numerical inputs. They are not measurements
of carbonate specimens.

### Spatial characterization

![Synthetic CT decomposition](figures/fig01_synthetic_ct_decomposition.png)

Controlled ROI extraction, polynomial spatial trend
estimation and residual heterogeneity.

### Pressure-dependent response

![Synthetic pressure response](figures/fig02_synthetic_pressure_response.png)

Exact pressure-coordinate matching and signed relative
property changes without interpolation.

### Parent-level sensitivity

![Synthetic selection sensitivity](figures/fig03_synthetic_selection_sensitivity.png)

Deterministic enumeration of descriptor selections
across three synthetic parent groups.

## Installation

Python 3.12 is recommended.

```bash
python -m pip install -e ".[test]"
```

For figure generation:

```bash
python -m pip install -e ".[test,visualization]"
```

## Run the examples

```bash
python examples/synthetic_demo.py
python examples/integrated_synthetic_demo.py
```

## Generate the figures

```bash
python examples/generate_figures.py --output figures
```

## Numerical validation

```bash
python -m pytest -q
```

The package includes 48 synthetic numerical tests
covering selected mathematical contracts, missing
values, zero denominators, exact pressure matching,
rank agreement, spatial decomposition and deterministic
selection sensitivity.

Twenty-four historical numerical functions were
transferred using AST-checked extraction. Additional
utilities were implemented independently and tested
using synthetic inputs.

## Relevance to porous-media research

The numerical methods support investigations of
structural heterogeneity and pressure-dependent
properties in porous materials.

Potential research applications include reservoir
characterization, geological carbon storage and
geothermal reservoir analysis.

The package does not simulate reactive transport,
mineral dissolution, precipitation or four-dimensional
particle image velocimetry.

## Scientific interpretation

- Archived image intensities are not established as
  physically calibrated Hounsfield-unit measurements.
- Pressure matching requires compatible units and
  pressure representations.
- Missing property values are not imputed.
- Zero-reference relative changes remain undefined.
- Parent-core comparisons are descriptive.
- Selection frequencies are not probability estimates.
- Synthetic validation does not establish full
  experimental reproduction.

## Documentation

- [Numerical methodology](docs/methodology.md)
- [Algorithm expansion](docs/algorithm_expansion.md)
- [Research context](docs/research_context.md)
- [Validation scope](docs/validation.md)
- [Algorithm provenance](docs/algorithm_provenance.md)
- [Data availability](docs/data_availability.md)

## Author

Saeed Shaterian Bidgoli

MSc Petroleum Engineering — Drilling and Production

## Citation

See [CITATION.cff](CITATION.cff).

## Release status

Version 0.1.0 is prepared for distribution as research software under the MIT License.

The original experimental archive and unpublished manuscript are not distributed.

## License

This software is licensed under the [MIT License](LICENSE).

## Archival DOI

- Version 0.1.0: https://doi.org/10.5281/zenodo.25641434
- All versions: https://doi.org/10.5281/zenodo.25641433


## Report-image CT preprocessing

Version 0.2.0 extends the package with report layout detection, lossless panel extraction, specimen geometry, nested ROI construction, and annotation-candidate screening.

See [methodology and limitations](docs/report_image_preprocessing.md).

### Archived software releases

| Version | DOI |
|---|---|
| v0.2.0 | [10.5281/zenodo.25663907](https://doi.org/10.5281/zenodo.25663907) |
| v0.1.0 | [10.5281/zenodo.25641434](https://doi.org/10.5281/zenodo.25641434) |

Use the version-specific DOI corresponding to the software version used in your research.
