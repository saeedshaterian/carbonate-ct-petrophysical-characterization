# Algorithm provenance

The following historical functions were transferred using AST-checked extraction.

| Public module | Function | Historical workflow |
|---|---|---|
| `first_order` | `calculate_features` | `ct_03a_1_first_order_statistics.py` |
| `texture` | `quantize` | `ct_03b_1_masked_glcm.py` |
| `texture` | `paired_arrays` | `ct_03b_1_masked_glcm.py` |
| `texture` | `glcm` | `ct_03b_1_masked_glcm.py` |
| `texture` | `texture_features` | `ct_03b_1_masked_glcm.py` |
| `anisotropy` | `signed_index` | `ct_03c_1_directional_anisotropy.py` |
| `anisotropy` | `absolute_index` | `ct_03c_1_directional_anisotropy.py` |
| `spatial` | `paired_values` | `ct_03d1_spatial_autocorrelation.py` |
| `spatial` | `pair_metrics` | `ct_03d1_spatial_autocorrelation.py` |
| `decomposition` | `pair_increments` | `ct_03e_7_2b_2_cross_term_decomposition.py` |
| `decomposition` | `decompose` | `ct_03e_7_2b_2_cross_term_decomposition.py` |
| `regional` | `regions` | `ct_03e_7_2b_3_variance_heterogeneity.py` |
| `regional` | `gamma1` | `ct_03e_7_2b_3_variance_heterogeneity.py` |
| `regional` | `region_stats` | `ct_03e_7_2b_3_variance_heterogeneity.py` |
| `regional` | `index` | `ct_03e_7_2b_3_variance_heterogeneity.py` |
| `regional` | `variance_partition` | `ct_03e_7_2b_3_variance_heterogeneity.py` |
| `axial` | `gamma` | `ct_04d3_r1_1_local_variability.py` |
| `axial` | `increments` | `ct_04d3_r1_1_local_variability.py` |
| `axial` | `pearson` | `ct_04d3_r1_1_local_variability.py` |
| `axial` | `decomposition` | `ct_04d3_r1_1_local_variability.py` |
| `petrophysics` | `median` | `ct_05b7_cross_block_pressure_evolution.py` |
| `temporal` | `average_ranks` | `ct_05c1_temporal_response.py` |
| `temporal` | `rank_correlation` | `ct_05c1_temporal_response.py` |
| `integration` | `rank_agreement` | `ct_05d3_parent_level_integration.py` |

## Independent implementations

- geometry.py
- pressure.py
- robustness.py
- trend.py

These four modules are independent numerical implementations with synthetic tests.

Full equivalence with the original historical experimental workflows has not been established.
