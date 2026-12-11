# Changelog

## Unreleased — GitHub documentation and simulation release preparation

- Adopt the author-provided README, organized around the scientific overview, research uses, input preparation and analysis workflow.
- Publish the repository documentation in English.
- Add the original manuscript simulation data, archived generators, portable fitting/evaluation commands and frozen numerical source tables under `benchmarks/simulation/`.
- Add a self-contained synthetic workflow exporting networks, fate preferences, ancestry weights and an intermediate population.
- Expand the input, fitting, example and development guides.
- Update the package description, source-distribution document list and standardized license metadata; preserve the existing MIT license and notices.
- Retain the original CSPano 1.0 Python implementation and package version, including finite-candidate interval velocity calibration. This preparation does not change the mathematical model, fitting algorithm or parameter defaults.

## Source baseline: CSPano 1.0

This tree uses the archived 1.0 source with `GuideConfig.clock_grid=(0.5, 0.75, 1.0, 1.25, 1.5, 2.0)`. See [interval velocity calibration](docs/clock_calibration.md) for the implemented selection procedure. Legacy identifiers in saved-model formats and existing copyright notices are retained for compatibility and attribution.
