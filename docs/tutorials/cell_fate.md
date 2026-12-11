# Infer cell fates

When multiple terminal states are observed, CSPano estimates how the descendant output associated with earlier cells is distributed among these outcomes. Select a terminal annotation of biological interest and define which other outcomes are known alternatives.

```python
import pandas as pd
import cspano as cp

labels = adata.obs["cell_type"]
terminal = labels.loc[model.intervals[-1].target_ids]
# Replace this name with a terminal annotation in your data.
selected_state = "your_terminal_state"
terminal_labels = pd.Series(-1, index=terminal.index, dtype=int)
terminal_labels.loc[terminal.notna()] = 0
terminal_labels.loc[terminal.eq(selected_state).fillna(False)] = 1
fate = model.fate_scores(terminal_labels)
```

Labels are `1` for the selected outcome, `0` for a known alternative and `-1` for unknown outcomes. Here all other annotated terminal states are alternatives; restrict the zero labels if only some alternatives are known. The Series must cover all fitted terminal cells.

```python
embedding = pd.DataFrame(adata.obsm["X_umap"], index=adata.obs_names,
                         columns=["UMAP 1", "UMAP 2"])
for interval in model.intervals:
    cp.plot_fate_embedding(fate, embedding, interval.source_stage)
```

`fate_score` is the fraction of labeled descendant output directed toward the selected outcome. `labeled_endpoint_support` is the fraction of represented descendant output directed toward any labeled outcome. Inspect the two together: high scores with little labeled support are less informative. The score is undefined when support is zero. The lower and upper selected-mass fractions describe uncertainty from unlabeled endpoints within the fitted model, not statistical confidence intervals.

```python
fate.to_csv("cell_fates.csv", index=False)
```

These estimates are conditional on the observed terminal states and the inferred dynamics. They are not experimentally measured lineage probabilities.
