# Trace cellular origins

To investigate how a cell state emerges, select cells at a particular observed time and trace the modeled contributions of cells at earlier observation times. Unlike fate inference, this analysis conditions on the selected endpoint cells.

```python
import pandas as pd
import cspano as cp

labels = adata.obs["cell_type"]
last = model.intervals[-1]
terminal = labels.loc[last.target_ids]
selected_state = "your_terminal_state"  # replace with an observed annotation
ids = terminal.index[terminal.eq(selected_state).fillna(False)]
origin = model.trace_origins(ids)
```

To trace a state observed before the final time, select IDs from the corresponding interval's `target_ids` and pass its `target_stage` as `end_stage`.

## Compare contributions by stage

```python
composition = origin.composition(labels)
cp.plot_origin_composition(origin, labels)
```

At each stage, the weights sum to one. A larger fraction indicates a larger modeled contribution to the selected endpoint cells, not a higher probability that every cell of the corresponding annotation reaches the endpoint. The selected endpoints are weighted by their fitted mass rather than counted equally.

## Locate contributing cells

```python
embedding = pd.DataFrame(adata.obsm["X_umap"], index=adata.obs_names,
                         columns=["UMAP 1", "UMAP 2"])
first_stage = model.intervals[0].source_stage
cp.plot_origin_embedding(origin, embedding, first_stage)
origin.cells.to_csv("origin_weights.csv", index=False)
composition.to_csv("origin_composition.csv", index=False)
```

The same trace can be queried between sampling times using `origin.iter_state_distribution(time)`. It returns molecular coordinates, velocities and normalized weights conditional on the selected endpoints. These reconstructed states are model estimates, not tracked individual cells.
