# Compare cell state dynamics

Cell states can exhibit different transition tendencies at different stages of a biological process. CSPano estimates transitions between molecular states at successive observation times and the relative change in probability mass associated with target states. Annotations allow these results to be summarized at a biologically interpretable level.

```python
import cspano as cp

labels = adata.obs["cell_type"]
results = model.stage_dynamics(labels)
transitions = results["transitions"]
adjustment = results["mass_adjustment"]
```

## Retention and transition tendencies

```python
for interval in model.intervals:
    cp.plot_transition_matrix(transitions, interval.source_stage,
                              interval.target_stage)
```

Rows represent source states and columns represent target states. The default measure, `transition_probability`, aggregates the fitted transition allocation matrix `T` using the incoming probability mass of the source cells, then divides by the total incoming mass of that annotated state. A diagonal entry for matching annotations summarizes the tendency to retain that annotation; off-diagonal entries summarize tendencies to acquire another annotation. This is not proof of unchanged molecular expression or clonal identity.

To inspect retention across stages:

```python
retention = transitions.loc[
    transitions["source_label"].eq(transitions["target_label"]),
    ["source_stage", "target_stage", "source_label", "transition_probability"]
]
print(retention)
```

Only represented connections appear in the table. A missing matching annotation is not a measured retention value.

## Relative mass adjustment

```python
for interval in model.intervals:
    cp.plot_mass_adjustment(adjustment, interval.source_stage,
                            interval.target_stage)
```

The model first allocates incoming mass according to `T` and then applies a target-dependent adjustment `exp(M)`, followed by normalization. `mass_ratio` is the predicted mass divided by the transition-allocated mass for an annotated target state. A ratio greater than one indicates relative enrichment compared with allocation alone; a ratio less than one indicates relative depletion. It is neither a state-retention probability nor an absolute proliferation or death rate.

Use `measure="descendant_fraction"` in `plot_transition_matrix` to visualize the distribution of modeled descendant output after the adjustment. This is distinct from `transition_probability`.

## Export results

```python
transitions.to_csv("stage_transitions.csv", index=False)
adjustment.to_csv("state_mass_adjustment.csv", index=False)
```

See the [API reference](../api.md#interval-outputs) for the relationship between `T`, `M` and `C`.
