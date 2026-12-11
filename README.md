# CSPano

**CSPano provides panoramic profiling of cell state dynamics**

[User guide](docs/guide.md) · [API reference](docs/api.md) · [Examples](examples/README.md)

## Overview

Understanding how cells change over time is fundamental to elucidating biological mechanisms and controlling cell state transitions.

CSPano (Cell State Panorama) is a Python package for inferring cell state dynamics from time-resolved single-cell transcriptomic data. By integrating gene expression profiles, RNA velocity and experimental sampling times, CSPano characterizes the dynamic behaviors of different cell states between successive observation times and examines how these behaviors change throughout a biological process.

CSPano enables researchers to identify when particular cell state transitions are favored, infer cellular fates, trace the potential cellular origins of emerging cell states, and reconstruct the molecular changes accompanying cell state transitions.

## Overview figure

<p align="center">
  <img src="docs/fig_overview.png" alt="Overview of CSPano" width="1000"/>
</p>

<p align="center">
  <em>Overview of CSPano. CSPano characterizes cell state changes across biological stages, models cell state maintenance and transition behaviors, and supports downstream analyses including developmental differentiation, cellular origin tracing and perturbation response characterization.</em>
</p>

## Key features

- **Stage-specific cell state dynamics:** Characterize state persistence and transition preferences across successive experimental stages.
- **Cell fate inference:** Infer the preferences of cells at earlier stages towards selected terminal cell states.
- **Cellular origin inference:** Trace selected cell states back to their potential cellular origins and quantify the relative contributions of earlier cells.
- **Molecular state reconstruction:** Reconstruct cellular molecular states between experimental observations and characterize the temporal progression of gene expression and transcriptional programs.
- **Flexible input support:** Support spliced and unspliced RNA counts, precomputed gene-level velocities, molecular coordinates and corresponding velocities, and TFvelo-based velocity estimation.

Cell-type annotations are optional for model fitting and can be incorporated into downstream analyses.

## Installation

CSPano requires **Python 3.10 or later**.

Download or clone this repository and install CSPano from the repository root:

```bash
python -m pip install .
```

Optional dependencies are available for RNA velocity estimation and visualization.

| Installation | Purpose |
| --- | --- |
| `python -m pip install ".[singlecell]"` | RNA velocity estimation using scVelo |
| `python -m pip install ".[tfvelo]"` | Integration with TFvelo |
| `python -m pip install ".[plot]"` | Visualization of cellular origin inference results |

The TFvelo integration requires separately supplied TFvelo source code and a TF–target resource. See the [user guide](docs/guide.md#tfvelo) for configuration details.

CSPano uses CPU computation by default. GPU computation can be enabled with `device="cuda"` in Python or `--device cuda` in the command-line interface when a compatible CUDA-enabled PyTorch installation is available.

## Quick start

### Run the example workflow

A runnable example is provided to demonstrate the complete CSPano workflow.

```bash
python examples/workflow.py --output runs/demo
```

The example generates synthetic data, fits a CSPano model, saves and reloads the fitted model, and performs the following analyses:

- Stage-specific cell state transition networks
- Cell fate inference
- Cellular origin inference
- Intermediate cell state reconstruction

The generated results are saved in `runs/demo`.

This example uses three optimization steps per initialization to demonstrate the software workflow. For research analyses, use the fitting settings described in the [user guide](docs/guide.md).

See the [example documentation](examples/README.md) for details of the generated outputs.

### Prepare your data

CSPano accepts an AnnData object or an `.h5ad` file containing single-cell molecular measurements and experimental sampling times.

The input data should contain:

- Unique cell identifiers in `.obs_names`.
- Experimental sampling times in `.obs`.
- Cells collected at two or more observation times.
- Molecular measurements and velocity information appropriate to the selected input mode.

Experimental sampling times should be numerical or explicitly mapped to numerical values.

### Fit a model

The following example uses precomputed molecular coordinates and their corresponding velocities.

```python
import cspano as cp

model = cp.fit(
    "cells.h5ad",
    time_key="day",
    input_mode="embedding",
    basis="X_pca",
    velocity_key="velocity_pca",
)
```

To enable GPU computation:

```python
model = cp.fit(
    "cells.h5ad",
    time_key="day",
    input_mode="embedding",
    basis="X_pca",
    velocity_key="velocity_pca",
    device="cuda",
)
```

### Save and load a model

```python
model.save("runs/model")

model = cp.Model.load("runs/model")
```

The saved model can be loaded for subsequent analyses without repeating model fitting.

Model information can be accessed using:

```python
model.info()
```

## Supported input modes

CSPano supports multiple input modes according to the available molecular measurements and RNA velocity information.

| Input mode | Input data | Required AnnData fields |
| --- | --- | --- |
| `splicing` | Spliced and unspliced RNA counts | `.layers["spliced"]`, `.layers["unspliced"]` |
| `layers` | Precomputed gene expression and gene-level velocities | `.layers["Ms"]`, `.layers["velocity"]` by default |
| `embedding` | Molecular coordinates and corresponding velocities | `.obsm["X_pca"]`, `.obsm["velocity_pca"]` by default |
| `tfvelo` | Gene expression counts for TFvelo-based velocity estimation | `.X` by default, TFvelo source code and a TF–target resource |

For precomputed molecular coordinates, cells from all observation times must be represented in a shared coordinate space, and the supplied velocities must correspond to that space.

The default `input_mode="auto"` selects scVelo when both spliced and unspliced RNA layers are available and TFvelo otherwise. When using precomputed velocities, explicitly specify `input_mode="layers"` or `input_mode="embedding"`.

Detailed instructions for data preparation, preprocessing, observation weights, velocity confidence and model fitting are available in the [user guide](docs/guide.md).

## Downstream analysis

### Stage-specific cell state dynamics

CSPano characterizes the preferences of cells for retaining their original states or transitioning towards other states within each interval between successive observation times. Comparing these preferences across intervals enables the analysis of temporal changes in cell state dynamics.

**API:** `model.stage_network(...)`

### Cell fate inference

CSPano connects cellular changes across successive observation times to infer the preferences of cells at earlier stages towards selected terminal cell states. These preferences can be used to examine molecular characteristics associated with different cellular outcomes before the corresponding terminal states become established.

**API:** `model.map_terminal_anchors(...)`

### Cellular origin inference

CSPano traces selected cell states or cellular outcomes back to their potential origins at earlier observation times. The inferred contributions enable the investigation of earlier molecular characteristics associated with particular cellular outcomes.

**API:** `model.trace_ancestry(...)`

### Molecular state reconstruction

CSPano reconstructs cellular molecular states between experimental observation times. Molecular coordinates, velocities and relative probability weights along inferred trajectories can be accessed to examine the temporal progression of cellular changes.

**API:** `model.iter_population(...)`

### Run downstream analyses

The provided analysis script demonstrates how to perform downstream analyses using a fitted model and an annotated dataset.

```bash
python examples/readouts.py \
    --model runs/model \
    --input cells.h5ad \
    --cell-type-key cell_type \
    --target-type target_state
```

Replace `target_state` with the cell state annotation of interest.

See the [API reference](docs/api.md) for detailed function arguments, output definitions and visualization examples.

## Model outputs

Each interval between successive observation times is accessible through `model.intervals`.

| Output | Description |
| --- | --- |
| `interval.T` | Cell state transition allocations, normalized over target cells for each source cell |
| `interval.M` | Relative state maintenance effects, represented by centered target-state log weights |
| `interval.coupling` | Normalized relative probability mass connecting source and target cells after accounting for transition allocations and relative state maintenance effects |
| `interval.prediction` | Inferred cell state distribution at the subsequent observation time |
| `interval.source_ids` | Cell identifiers at the source observation time |
| `interval.target_ids` | Cell identifiers at the target observation time |

Cell annotations should be aligned with the corresponding source and target cell identifiers before downstream aggregation.

Relative state maintenance effects characterize relative adjustments of probability mass rather than absolute rates of cell proliferation or death. Fate preferences and cellular origin weights represent distinct quantities inferred from the fitted model.

Detailed definitions and normalization conventions are provided in the [API reference](docs/api.md).

## Command-line interface

CSPano provides a command-line interface for model fitting, model inspection and cellular origin inference.

### Fit a model

```bash
cspano fit \
    --input cells.h5ad \
    --time-key day \
    --input-mode embedding \
    --output runs/model
```

### Inspect a model

```bash
cspano inspect --model runs/model
```

### Infer cellular origins

```bash
cspano ancestry \
    --model runs/model \
    --input cells.h5ad \
    --cell-type-key cell_type \
    --target-label target_state \
    --output runs/ancestry
```

The same interface is available through `python -m cspano`.

For available commands and fitting options, run:

```bash
cspano --help
cspano fit --help
```

Use new output directories when running fitting or ancestry commands.

## Documentation

| Documentation | Contents |
| --- | --- |
| [User guide](docs/guide.md) | Data preparation, preprocessing, model fitting and computational settings |
| [API reference](docs/api.md) | Model outputs, mathematical definitions and downstream analysis interfaces |
| [Examples](examples/README.md) | Runnable workflows and generated results |
| [Paper simulation](benchmarks/simulation/README.md) | Manuscript simulation data, generating code, fitting and evaluation |
| [Development](docs/development.md) | Package development, testing and optional integrations |
| [Changelog](CHANGELOG.md) | Version history |

## Citation

If you use CSPano in your research, please cite:

**CSPano provides panoramic profiling of cell state dynamics.**

Full citation information will be provided upon publication.

## License

CSPano is distributed under the [MIT License](LICENSE).

Optional external software and resources are subject to their respective licenses. See [third-party notices](THIRD_PARTY_NOTICES.md) for details.
