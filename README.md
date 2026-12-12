# CSPano

**Panoramic profiling of cell state dynamics**

[Installation](docs/installation.md) · [Quickstart](docs/quickstart.md) · [Tutorials](docs/tutorials/README.md) · [API reference](docs/api.md)

Understanding how cells change over time is fundamental to elucidating biological mechanisms and controlling cell state transitions.

CSPano (Cell State Panorama) is a Python package for inferring cell state dynamics from time-resolved single-cell transcriptomic data. By integrating gene expression profiles, RNA velocity and experimental sampling times, CSPano characterizes the dynamic behaviors of different cell states between successive observation times and examines how these behaviors change throughout a biological process.

CSPano enables researchers to identify when particular cell state transitions are favored, infer cellular fates, trace the potential cellular origins of emerging cell states, and reconstruct the molecular changes accompanying cell state transitions. These analyses provide a basis for identifying candidate cell states, molecular features and time windows for mechanistic studies and experimental interventions.

## Model overview

<p align="center">
  <img src="docs/fig_overview.png" alt="Overview of the CSPano model and downstream analyses" width="1000"/>
</p>

<p align="center">
  <em>Overview of CSPano. CSPano characterizes cell state changes across biological stages, models cell state maintenance and transition behaviors, and supports downstream analyses including developmental differentiation, cellular origin tracing and perturbation response characterization.</em>
</p>

## Installation

Install from the repository directory with Python 3.10 or later:

```bash
python -m pip install ".[plot]"
```

See [installation](docs/installation.md) for RNA velocity estimation and GPU support.

## Quickstart

Fit CSPano to an AnnData dataset containing experimental sampling times, expression and precomputed RNA velocity:

```python
import anndata as ad
import cspano as cp

adata = ad.read_h5ad("cells.h5ad")
model = cp.fit(adata, time_key="day", input_mode="layers",
               expression_layer="Ms", velocity_layer="velocity")
```

Compare cell state dynamics between successive sampling times:

```python
dynamics = model.stage_dynamics(adata.obs["cell_type"])
interval = model.intervals[0]
cp.plot_transition_matrix(dynamics["transitions"],
                          interval.source_stage, interval.target_stage)
```

## Tutorials

- [Data preparation](docs/data_preparation.md)
- [Comparing cell state dynamics](docs/tutorials/cell_state_dynamics.md)
- [Inferring cell fates](docs/tutorials/cell_fate.md)
- [Tracing cellular origins](docs/tutorials/cellular_origins.md)
- [Reconstructing molecular changes](docs/tutorials/molecular_dynamics.md)

## Reproducibility

The four-gene simulation code, input data and numerical source tables are included in [`simulation/`](simulation/). Install CSPano 1.0 from this repository and follow the instructions in [`simulation/README.md`](simulation/README.md). The simulation directory covers the manuscript simulation, not all analyses in the manuscript.

## Citation

If you use CSPano in your research, please cite *CSPano provides panoramic profiling of cell state dynamics*.

## License

[MIT License](LICENSE).
