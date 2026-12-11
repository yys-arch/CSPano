# Quickstart

This workflow uses your own time-resolved single-cell RNA-seq data. It assumes a file `cells.h5ad` containing an experimental time column `day`, a cell-state annotation column `cell_type`, linear expression in `layers["Ms"]`, RNA velocities in `layers["velocity"]`, and a shared UMAP in `obsm["X_umap"]`. Change the names to match your dataset. For other velocity inputs, see [data preparation](data_preparation.md).

## Fit the model

```python
import anndata as ad
import pandas as pd
import cspano as cp

adata = ad.read_h5ad("cells.h5ad")
model = cp.fit(adata, time_key="day", input_mode="layers",
               expression_layer="Ms", velocity_layer="velocity")
```

Experimental sampling times determine the order and duration of intervals. Cell-state annotations are not used for model fitting. Inspect the fitted intervals:

```python
for interval in model.intervals:
    print(interval.source_stage, interval.target_stage)
```

## Compare cell state dynamics

```python
labels = adata.obs["cell_type"]
dynamics = model.stage_dynamics(labels)
interval = model.intervals[0]
cp.plot_transition_matrix(dynamics["transitions"],
                          interval.source_stage, interval.target_stage)
cp.plot_mass_adjustment(dynamics["mass_adjustment"],
                        interval.source_stage, interval.target_stage)
```

The transition matrix describes how the fitted probability mass of each source state is allocated among target states before relative mass adjustment. Entries connecting the same annotation describe retention of that annotated state. The second plot compares predicted mass with mass allocated by transitions alone. See [cell state dynamics](tutorials/cell_state_dynamics.md) for interpretation.

## Infer fates and origins

Choose an annotation present at the final sampling time. Here `selected_state` is the name of the terminal state of interest; replace it with an actual annotation in your dataset.

```python
terminal = labels.loc[model.intervals[-1].target_ids]
selected_state = "your_terminal_state"
terminal_labels = terminal.eq(selected_state).fillna(False).astype(int)
terminal_labels.loc[terminal.isna()] = -1
fate = model.fate_scores(terminal_labels)
origin = model.trace_origins(terminal_labels.index[terminal_labels.eq(1)])

embedding = pd.DataFrame(adata.obsm["X_umap"], index=adata.obs_names,
                         columns=["UMAP 1", "UMAP 2"])
cp.plot_fate_embedding(fate, embedding, interval.source_stage)
cp.plot_origin_composition(origin, labels)
```

Fate scores quantify the relative output toward selected versus alternative labeled terminal states. Origin weights quantify the modeled contribution of earlier cells to the selected terminal state. Neither is a directly observed lineage.

## Reconstruct intermediate states

```python
time = (interval.source_time + interval.target_time) / 2
for coordinates, velocities, weights in model.iter_state_distribution(time):
    # Each batch contains molecular coordinates and their probability weights.
    print(coordinates.shape)
```

The [molecular dynamics tutorial](tutorials/molecular_dynamics.md) shows how to reconstruct gene expression from these coordinates.

## Save and load

```python
model.save("cspano_model")
model = cp.Model.load("cspano_model")
```

Saving requires a new directory. All fitted intervals and the expression coordinate map, when available, are stored with the model.
