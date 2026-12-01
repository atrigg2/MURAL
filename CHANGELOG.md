# Changelog

## [0.1.1] - 2026-12-01

Early research-software release for Fermi GBM analysis using the Gamma-ray Data Tools (GDT).

### Added

- Optional TNC-to-Nelder-Mead fallback for time-integrated P-stat spectral fitting, available through the interactive and batch menus and the Python API. Both completed attempts retain their diagnostics and plots; selection prefers the lower finite fit statistic. Optimizer convergence and goodness of fit remain separate diagnostics.
- Optional native GDT fitter persistence (`save_fitters=True`) for time-integrated P-stat fits using TNC, with or without fallback. Archives include fitter objects, provenance, checksums and associated plots. Only trusted archives should be loaded.
- Explicit trigger-relative background fitting intervals (`fit_ranges`) in the native background-fitting API, with complete-bin protection and full detector energy-channel axes.
- Adaptive polynomial candidate selection (`min_bins_per_coefficient`) in the native background-fitting API. The optional rule limits candidate orders using usable background bins; the existing sequential F-test determines the selected order.

### Fixed and improved

- Corrected the Bayesian Blocks light-curve overlay to use summed detector count rates and the same timing detector set as the observed light curve and background. Native block boundaries and rates are unchanged.
- Recorded actual background fitting intervals and polynomial selection settings in analysis provenance.
- Removed misleading spectral quality warning text concerning automatic optimizer retries.
- Configured setuptools to obtain the distribution version from `mural.__version__` and excluded generated Python and packaging files from Git.
- Updated internal comments and docstrings to follow GDT conventions and revised the README to reflect the implemented analysis workflows, timing references, API options and limitations.

### Compatibility and validation

- The new optimizer fallback, fitter persistence, explicit background intervals and adaptive candidate selection are opt-in. Existing default scientific behavior is retained, apart from the plotting correction.
- Validated with Python 3.12, `astro-gdt` 2.2.3 and `astro-gdt-fermi` 2.2.2. Runtime dependency declarations were not changed during this release integration.
- All 61 regression tests passed before the documentation updates. Subsequent checks confirmed executable AST equivalence for all 21 source modules and passed all three protected scientific-core integrity tests.
- Representative GBM reference analyses reproduced historical duration and spectral fit statistics exactly in the tested cases. This is not a complete catalog-wide revalidation or a guarantee of scientific fit adequacy.

### Scope and limitations

- Independent post-analysis optimizer recovery and automated catalog merging are not included. Native GDT fitter archives do not restore an entire MURAL analysis session.
- Explicit background intervals and adaptive candidate selection are currently Python API options, not standard interactive or batch menu options.
- GBM detector response generation is external to MURAL. Existing response files are consumed through GDT.
- Duration uncertainties are approximate and may be censored or unavailable. Optimizer convergence does not establish scientific model adequacy. Review quality flags, goodness of fit and diagnostic plots before interpreting results.
