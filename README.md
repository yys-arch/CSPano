
# CSPano

**Panoramic profiling of cell state dynamics**

[Installation](docs/installation.md) · [Quickstart](docs/quickstart.md) · [Tutorials](docs/tutorials/README.md) · [API reference](docs/api.md)

Understanding how cells change over time is fundamental to elucidating biological mechanisms and controlling cell state transitions.

CSPano (Cell State Panorama) is a computational framework and Python package for panoramic profiling of cell state dynamics from time-resolved single-cell transcriptomic data. By integrating gene expression profiles, RNA velocity and experimental sampling times, CSPano jointly infers cell state transitions and state maintenance across successive sampling intervals, characterizing the dynamic behaviors of different cell states at specific biological stages and how these behaviors change over time.

By connecting cell state dynamics across successive stages, CSPano enables researchers to:

- Characterize stage-specific cell state transition preferences and state maintenance.
- Infer cell fate preferences throughout biological processes.
- Trace the potential cellular origins of specific cell states.
- Reconstruct continuous molecular changes between experimental observations.

These analyses help identify candidate cell states, molecular processes and time windows relevant to mechanistic investigations and experimental interventions.

## Model overview

<p align="center">
  <img src="docs/fig_overview.png" alt="Overview of the CSPano framework and downstream analyses" width="1000"/>
</p>

<p align="center">
  <em>Overview of CSPano. CSPano jointly characterizes cell state transitions and state maintenance across successive biological stages, supporting downstream analyses of stage-specific cell differentiation, cell fate preferences, cellular origins and the temporal progression of molecular changes.</em>
</p>

## Installation

Install from the repository directory with Python 3.10 or later:

```bash
python -m pip install ".[plot]"
```

See the [installation guide](docs/installation.md) for RNA velocity estimation and GPU support.

## Quickstart

Fit CSPano to an AnnData object containing gene expression profiles, precomputed RNA velocity and experimental sampling times:

```python
import anndata as ad
import cspano as cp

adata = ad.read_h5ad("cells.h5ad")

model = cp.fit(
    adata,
    time_key="day",
    input_mode="layers",
    expression_layer="Ms",
    velocity_layer="velocity"
)
```

Examine cell state transition preferences across successive sampling intervals:

```python
dynamics = model.stage_dynamics(adata.obs["cell_type"])
interval = model.intervals[0]

cp.plot_transition_matrix(
    dynamics["transitions"],
    interval.source_stage,
    interval.target_stage
)
```

## Tutorials

- [Data preparation](docs/data_preparation.md)
- [Characterizing stage-specific cell state dynamics](docs/tutorials/cell_state_dynamics.md)
- [Inferring cell fate preferences](docs/tutorials/cell_fate.md)
- [Tracing potential cellular origins](docs/tutorials/cellular_origins.md)
- [Reconstructing temporal molecular changes](docs/tutorials/molecular_dynamics.md)

## Reproducibility

The code, input data and numerical source tables for the four-gene differentiation simulation presented in the manuscript are available in [`simulation/`](simulation/).

To reproduce the simulation results, install CSPano from this repository and follow the instructions in [`simulation/README.md`](simulation/README.md).

## Citation

If you use CSPano in your research, please cite our manuscript:

*CSPano provides panoramic profiling of cell state dynamics.*

## License

[MIT License](LICENSE).
