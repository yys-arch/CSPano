# Model outputs and API

A fitted CSPano `Model` contains one entry in `model.intervals` for each pair of adjacent collection times. The entries align to `interval.source_ids` and `interval.target_ids`.

## Interval outputs

| Attribute | Shape | Meaning |
| --- | --- | --- |
| `T` | Sources &times; targets | Fitted transition allocation matrix, normalized over destinations for each source |
| `M` | Targets | Relative state maintenance effects on the log scale, centered under the population allocated by $T$ |
| `coupling` | Sources &times; targets | Descendant mass $C$, with total mass one |
| `source_weight` | Sources | Normalized population $p$ entering the interval |
| `prediction` | Targets | Predicted population at the next observation time |
| `source_time`, `target_time` | Scalars | Experimental time bounds of the interval |

CSPano propagates relative mass across intervals. With $p_i$ the mass of source cell $i$, each connection to target cell $j$ carries

$$
C_{ij}=\frac{p_i T_{ij}\exp(M_j)}{\sum_{a,b}p_a T_{ab}\exp(M_b)},\qquad
p'_j=\sum_i C_{ij}.
$$

Here $p'_j$ is the predicted mass at target cell $j$. The centering condition is $\sum_j (pT)_j M_j=0$. Each $M_j$ is a dimensionless log weight. Its multiplier $\exp(M_j)$ adjusts all connections ending at target $j$. The fitting objective compares observed and fitted distributions by KL divergence and regularizes $T$, $M$ and path directions. The allocation penalty compares $T$ with the fixed transition propensity matrix $R$. Default penalties are defined in [config.py](../src/cspano/config.py).

## Stage-specific networks

`model.stage_network(labels)` returns a pandas table of connections between annotated groups. Supply one vector for each observed stage. The first follows the first interval's `source_ids` and the remaining vectors follow each interval's `target_ids`.

- `routing_fraction` aggregates $p_i T_{ij}$ for each pair of groups and divides by the input mass of the source group.
- `fraction_of_source_output` aggregates $C_{ij}$ for each pair of groups and divides by the total descendant mass from the source group.

The table also includes the two underlying masses, the group labels and the stage times. A self-loop is the entry for a shared source and target group label. Its value follows the allocation or coupling measure selected for the network.

## Continuous-time populations

`model.iter_population(time)` returns an iterator of `(positions, velocities, weights)` arrays. Positions and velocities have one row per retained connection and use the fitted molecular coordinates. At fraction $u$ of an interval, weights are proportional to $p_iT_{ij}\exp(uM_j)$. The weights sum to one across the full iterator.

`block_size` defaults to 4096 and caps the number of rows per batch. Lowering it reduces the memory used for each batch of positions and velocities. For summaries over the whole population, accumulate over all batches.

## Time-specific fate inference

`model.map_terminal_anchors(anchors)` expects one label per final-stage target cell in fitted order. Use `1` for selected endpoints, `0` for known alternatives and `-1` for unknown endpoints.

The result is keyed by earlier stage. Each entry contains the fitted cell IDs, an `anchor_conditioned_score` and `labeled_endpoint_support`. The score is the relative descendant mass reaching the selected endpoints divided by the mass reaching labeled endpoints. Support is the share of represented descendant mass reaching labeled endpoints. The score is `NaN` when support is zero. Each entry also reports the known and possible selected-fate mass fractions and the log relative descendant output.

## Endpoint ancestry and plots

`model.trace_ancestry(endpoint_ids, end_stage=None)` takes the fitted cell IDs of a cohort at one observed stage. The default is the final stage. Provide a stage name to trace a cohort ending at an earlier fitted snapshot. The chosen stage must have an upstream interval.

`trace.cells` is a pandas table with `stage`, `time`, `cell_id` and `weight`. It includes the selected endpoint stage. Weights sum to one at each stage. `trace.endpoint_mass` is the fitted fraction of the endpoint population represented by the selected cells. `trace.composition(labels)` sums the weights by annotation. Pass a pandas Series indexed by fitted cell IDs, such as `adata.obs["cell_type"]`. Missing annotation values appear as `Unannotated`.

For an already fitted model and an annotated AnnData object:

```python
import pandas as pd
import cspano as cp

model = cp.Model.load("runs/model")
labels = adata.obs["cell_type"]
terminal = labels.loc[model.intervals[-1].target_ids]
trace = model.trace_ancestry(terminal.index[terminal.eq("SMPs").fillna(False)])

trace.cells.to_csv("ancestry_cells.tsv", sep="\t", index=False)
trace.composition(labels).to_csv("ancestry_composition.tsv", sep="\t", index=False)
cp.plot_ancestry_composition(trace, labels).figure.savefig("ancestry_composition.pdf")

umap = pd.DataFrame(adata.obsm["X_umap"], index=adata.obs_names,
                    columns=["UMAP 1", "UMAP 2"])
first_stage = model.intervals[0].source_stage
cp.plot_ancestry_embedding(trace, umap, first_stage).figure.savefig("ancestry_umap.pdf")
```

Both plotting functions return Matplotlib axes, accept an optional `ax=` and use the `.[plot]` installation extra. Supply an existing shared embedding for the UMAP plot.

The trace starts with the fitted marginal restricted to the selected endpoints. For each interval it passes the current target weight back to sources using the column fractions of `interval.coupling`. The result answers what contributed to the endpoint cohort. The per-cell fate inference above evaluates selected descendant output from each source.

`trace.iter_population(time)` uses the same batch interface as `model.iter_population(time)`. It yields molecular positions, velocities and the ancestry weights of the corresponding paths. These weights are fixed within each interval. At fitted times the path weights per cell agree with `trace.cells`.

## Saved models

`model.save(path)` writes a manifest and the fitted interval arrays, along with the preprocessing coordinate map when available. `Model.load(path)` validates the file checksums. The transition propensity matrix $R$ for interval `k` is saved in `interval_k_prior.npz`.

Loading a previously saved 1.0 model exposes the fitted transition allocation and relative maintenance terms as `interval.T` and `interval.M`.

See [examples/readouts.py](../examples/readouts.py) for all four analyses in one script.

## Reading the fitting code

1. [Prepare the input](../src/cspano/anndata.py). `prepare_anndata` groups cells by collection time and represents each stage as a weighted snapshot with molecular coordinates and velocities.
2. [Build candidate paths](../src/cspano/_core/_guided_paths.py). `build_guided_paths` connects source forecasts to retained targets. The optimizer corrects the initial propensities for local target density and normalizes each source row to form $R$ before fitting.
3. [Follow the population recurrence and loss](../src/cspano/_objective.py). `Objective.objective` computes $T$, $M$, $C$ and the predicted target distribution in that order. `Optimizer` in [_optimizer.py](../src/cspano/_optimizer.py) updates transition logits and maintenance coefficients. [config.py](../src/cspano/config.py) defines the default penalties.
4. [Run a small example](../examples/quickstart.py). This passes prepared snapshots into the same fitting code and queries an intermediate population.
