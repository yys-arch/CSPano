# User guide

[Repository overview](../README.md) · [Outputs and API](api.md) · [Runnable examples](../examples/README.md)

## Installation

Use Python 3.10 or later. From the repository root, install `python -m pip install .` for prepared molecular coordinates or gene-space velocities. Add the `singlecell` extra for scVelo preprocessing, the `tfvelo` extra for the TFvelo bridge, or `plot` for ancestry plots:

```bash
python -m pip install ".[singlecell,plot]"
```

The core fit defaults to CPU. A compatible CUDA-enabled PyTorch installation is needed to use `device="cuda"` in Python or `--device cuda` in the CLI. These select the fitting device; input preparation and path construction also use NumPy, SciPy and scikit-learn on the CPU.

## Prepare the input

Provide an AnnData object or a `.h5ad` file with unique, nonempty cell IDs in `.obs_names` and at least two distinct observation times in `.obs[time_key]`. The default column is `time`. All stages must describe a shared molecular coordinate system.

### Experimental time

Numeric times are used directly. Simple numeric labels such as `D0`, `D1` and `D2` are parsed by the implementation. For other labels, supply an explicit mapping:

```python
import cspano as cp

prepared = cp.prepare_anndata(
    "cells.h5ad",
    time_key="stage",
    time_mapping={"early": 0.0, "middle": 2.0, "late": 5.0},
    input_mode="embedding",
)
print(prepared.stage_names)
```

Use actual experimental times in a common unit. Cells are grouped and stages sorted by their numeric time. Pseudotime is not a replacement for the experimental time input.

### Select an input mode

| Mode | Required fields | Processing |
| --- | --- | --- |
| `"embedding"` | `.obsm["X_pca"]` and `.obsm["velocity_pca"]` by default | Uses supplied coordinates and corresponding velocities |
| `"layers"` | `.layers["Ms"]` and `.layers["velocity"]` by default | Constructs molecular coordinates from supplied expression and gene-space velocities |
| `"splicing"` | `.layers["spliced"]` and `.layers["unspliced"]` | Runs the implemented scVelo preprocessing and deterministic velocity estimator, then constructs molecular coordinates |
| `"tfvelo"` | Expression counts, TFvelo source and TF–target resource | Runs the TFvelo bridge, then constructs molecular coordinates |
| `"auto"` (default) | Both splicing layers, or TFvelo inputs | Chooses `"splicing"` if both layers exist; chooses `"tfvelo"` otherwise |

Automatic selection does not inspect precomputed velocities to choose `"embedding"` or `"layers"`. Select either mode explicitly when using supplied velocities.

For `"embedding"`, `basis` and `velocity_key` choose the two `.obsm` keys. Both arrays must be finite, have identical cell-by-coordinate shape, and use the same basis across stages. Supplied velocities must correspond to those coordinates and their time units. The input names do not guarantee this correspondence: check how the arrays were generated.

For `"layers"`, `expression_layer` and `velocity_layer` select the layers. Coordinate construction uses `n_pcs` (default 30) and `n_kinetic` (default 10); the resulting transformation is stored in `model.coordinate_map`. The [input implementation](../src/cspano/anndata.py) defines the transformation and gene filtering.

### Cell weights and velocity confidence

By default, cells have equal weight before within-stage normalization. Optional `.obs` columns can be supplied with:

| Option | Meaning |
| --- | --- |
| `weight_key` | Explicit positive finite cell weights |
| `sample_key` | Balances total input weight across samples represented within each observation time |
| `confidence_key` | Finite velocity confidence values between 0 and 1 |

Use either `weight_key` or `sample_key`. For supplied coordinates in embedding mode, velocity confidence defaults to one. Other modes obtain confidence during molecular-coordinate preparation unless `confidence_key` overrides it.

Cell-type annotations are used after fitting to aggregate networks, select endpoints and summarize cellular origins. They are not required for the fit.

### TFvelo

Install the bridge dependencies and separately obtain upstream TFvelo source and a matching TF–target resource. The bridge accepts a table with `TF` and `target` columns or a ChEA-style GMT file. Gene identifiers in the resource must match those in the AnnData input.

```bash
python -m pip install ".[tfvelo]"
cspano fit --input cells.h5ad --time-key day --input-mode tfvelo \
  --tf-source ../TFvelo --tf-network TF_target.tsv --output runs/model
```

The Python options are `tf_source`, `tf_network`, `tf_counts_layer` and `tf_input_scale`. Counts are read from `.X` by default; use `tf_counts_layer="counts"` for a count layer or `tf_input_scale="log1p"` for log1p-transformed expression. An explicit `tf_python` can select the Python interpreter used by the bridge.

Existing native TFvelo output can be read in `input_mode="layers"` with `expression_layer="M_total"`. When the velocity layer is absent, converting native `velo_hat` requires `.var["fit_scaling_y"]`; the implementation applies this scaling before molecular-coordinate preparation.

## Fit, save and load

For supplied molecular coordinates and velocities:

```python
import cspano as cp

model = cp.fit("cells.h5ad", time_key="day", input_mode="embedding")
model.save("runs/model")
restored = cp.Model.load("runs/model")
```

`cp.fit` also accepts an AnnData object or a list of `cp.Snapshot` objects. A snapshot supplies positions, velocities, positive weights, velocity confidence, an experimental time and optional cell IDs. See [quickstart.py](../examples/quickstart.py) for the low-level interface.

Saving creates a new directory; it does not overwrite an existing model. The manifest records configuration and file checksums. Loading verifies saved artifacts, including the coordinate map when present.

### Fitting settings

| Setting | Purpose |
| --- | --- |
| `config=cp.FitConfig(...)` | Population-fit penalties, basis size and optimization settings |
| `guide_config=cp.GuideConfig(...)` | Local velocity guide, integration and interval velocity calibration |
| `support_config=cp.SupportConfig(...)` | Retained source–target connections |
| `max_iterations` | Maximum optimization steps per initialization; `None` uses the implemented stopping procedure |
| `max_candidate_paths` | Candidate-path budget; default 10,000,000 |
| `max_geometry_bytes` | Stored geometry-array budget; default 2,000,000,000 bytes |
| `progress` | Optional callback receiving progress dictionaries |

This release uses the original finite-candidate [interval velocity calibration](clock_calibration.md).

Defaults are defined in [config.py](../src/cspano/config.py), [_guide.py](../src/cspano/_core/_guide.py) and [_support.py](../src/cspano/_core/_support.py). The geometry-array budget is not a bound on total process or GPU memory.

The fit constructs candidate paths before optimizing the population allocations. It optimizes from two initializations and retains the one with the lower final objective. A short `max_iterations` cap can stop before convergence. Inspect `model.fit_metadata["starts"]`, `model.fit_metadata["final50_gate_pass"]` and `model.trace` when assessing a research run; the example's three-step setting is only a workflow check.

`cp.refit(saved_model_or_path, ...)` refits the saved candidate paths. It does not rerun input preparation or interval velocity calibration. Changes to those steps require a new call to `cp.fit` on the input data.

## Analyze a fitted model

The [complete workflow](../examples/workflow.py) exports all four analyses on synthetic input. For a research model and its original annotated input:

```bash
python examples/readouts.py --model runs/model --input cells.h5ad \
  --cell-type-key cell_type --target-type target_state
```

| Analysis | Input after fitting | Output |
| --- | --- | --- |
| `model.stage_network(labels)` | One annotation vector per observed stage, aligned to fitted cell IDs | Table of stage-specific connections between groups |
| `model.map_terminal_anchors(anchors)` | Labels aligned to final-stage target IDs: selected `1`, known alternative `0`, unknown `-1` | Fate scores and endpoint support for earlier cells |
| `model.trace_ancestry(endpoint_ids)` | IDs of a selected cohort at an observed time | Contributions of earlier cells, normalized within each stage |
| `model.iter_population(time)` | Experimental time within the fitted range | Batches of molecular positions, velocities and normalized relative weights |

See [outputs and API](api.md) for array definitions, score normalization, selection of an earlier endpoint stage and plots. Same-label transitions between observation times do not imply that the molecular state remained constant throughout the interval. `M` is a relative state maintenance effect, not a separately measured proliferation or death rate. Inferred connections and cellular origins require independent evidence when interpreted as biological lineage relationships.

## Command-line use

```bash
cspano fit --input cells.h5ad --time-key day --input-mode embedding --output runs/model
cspano inspect --model runs/model
cspano ancestry --model runs/model --input cells.h5ad --cell-type-key cell_type \
  --target-label target_state --output runs/ancestry
```

`ancestry` writes `ancestry_cells.tsv`, optional `ancestry_composition.tsv` and `ancestry_summary.json` into a new output directory. Use `--end-stage` to choose an earlier endpoint stage, or `--endpoint-ids` with one fitted cell ID per line to select a cohort directly. Annotated `.h5ad` input is optional for ID-based tracing.

For a CLI-only workflow check with supplied synthetic coordinates:

```bash
cspano demo --output runs/cli_input
cspano validate-input --input runs/cli_input/demo.h5ad --input-mode embedding
cspano fit --input runs/cli_input/demo.h5ad --input-mode embedding \
  --smoke --output runs/cli_model
cspano inspect --model runs/cli_model
```

`--smoke` limits each initialization to three steps. `cspano demo --format snapshots` instead writes prepared NPZ inputs and an `INPUT.json` manifest, which `cspano fit --input .../INPUT.json` can read. All command options are listed by `cspano <command> --help`; `python -m cspano` is an equivalent entry point.
