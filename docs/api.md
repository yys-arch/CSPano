# API reference

## Fit a model

### `cspano.fit`

```python
cp.fit(snapshots, *, stage_names=None, config=None, guide_config=None,
       support_config=None, device="cpu", max_iterations=None,
       max_candidate_paths=10_000_000, max_geometry_bytes=2_000_000_000,
       progress=None, **input_options)
```

Fits a `Model` to an AnnData object, `.h5ad` path or time-ordered sequence of `Snapshot` objects.

| Parameter | Description |
| --- | --- |
| `snapshots` | AnnData, path or list of molecular snapshots. |
| `stage_names` | Optional unique names for the observation times in increasing time order. |
| `config` | `FitConfig` controlling the joint optimization. |
| `guide_config` | `GuideConfig` controlling velocity-guided path construction. |
| `support_config` | `SupportConfig` controlling candidate connections. |
| `device` | `"cpu"` or `"cuda"`. |
| `max_iterations` | Optional maximum number of optimization steps per initialization. `None` uses the default stopping procedure. |
| `max_candidate_paths`, `max_geometry_bytes` | Limits on candidate connection count and stored path geometry in bytes. |
| `progress` | Optional callable receiving fitting progress dictionaries. |
| `**input_options` | AnnData preparation options below; only for AnnData or `.h5ad` inputs. |

### `cspano.prepare_anndata`

```python
cp.prepare_anndata(data, *, time_key="time", time_mapping=None,
    input_mode="auto", basis="X_pca", velocity_key="velocity_pca",
    expression_layer="Ms", velocity_layer="velocity", weight_key=None,
    confidence_key=None, sample_key=None, n_pcs=30, n_kinetic=10,
    velocity_scale=1.0, tf_network=None, tf_source=None, tf_python=None,
    tf_counts_layer="X", tf_input_scale="linear", tf_max_iter=5,
    tf_time_points=200, tf_max_targets=256)
```

Prepares a dataset without fitting. Returns an object containing `snapshots`, `stage_names`, `metadata` and `coordinate_map`. See [data preparation](data_preparation.md) for usage by input mode. `fit_anndata(data, ...)` and its alias `fit_h5ad(data, ...)` accept the fitting options from `fit` and these same preparation options.

| Parameter | Description |
| --- | --- |
| `data` | AnnData object or `.h5ad` path. |
| `time_key`, `time_mapping` | Observation column and optional mapping from labels to numeric experimental times. |
| `input_mode` | `layers`, `embedding`, `splicing`, `tfvelo`, or `auto` (splicing if available, otherwise TFvelo). |
| `basis`, `velocity_key` | Keys for coordinates and matching velocities in `obsm` (embedding mode). |
| `expression_layer`, `velocity_layer` | Linear-scale expression and corresponding velocity layers (gene-space modes). `X` may be used for expression. |
| `weight_key`, `sample_key` | Explicit positive observation weights or sample-balanced weighting; mutually exclusive. |
| `confidence_key` | Observation column with velocity confidence in [0, 1]. |
| `n_pcs` | Number of expression-derived dimensions before rank limitations. |
| `n_kinetic` | Maximum additional velocity-derived dimensions. |
| `velocity_scale` | Positive multiplier applied to prepared velocities. |
| `tf_network`, `tf_source`, `tf_python` | TF–target resource, upstream TFvelo source directory and optional interpreter. |
| `tf_counts_layer`, `tf_input_scale` | TFvelo input count location and `linear` or `log1p` scale. |
| `tf_max_iter`, `tf_time_points`, `tf_max_targets` | TFvelo iteration, time-grid and target-count settings. |

### `cspano.Snapshot`

```python
cp.Snapshot(position, velocity, weight, confidence, time, cell_id=None)
```

Low-level input at one experimental time. `position` and `velocity` are finite arrays of shape `(n_cells, n_dimensions)` in the same coordinates; `weight` is a positive vector normalized during preparation; `confidence` is a vector in [0, 1]; `time` is numeric; `cell_id` contains unique, nonempty identifiers without missing values. If omitted, stage-specific IDs are generated. Use distinct IDs across sampling times for annotation-based analyses.

### Configuration

`cp.FitConfig()` defaults:

| Field | Default | Meaning |
| --- | ---: | --- |
| `n_g_basis` | 64 | Number of basis centers for the target-dependent log mass adjustment. |
| `kernel_penalty` | 0.03 | Transition allocation regularization against the reference propensity. |
| `g_magnitude_penalty` | 0.01 | Magnitude penalty for log mass adjustment. |
| `g_smoothness_penalty` | 0.005 | Spatial smoothness penalty for the adjustment. |
| `local_direction_penalty` | 0.05 | Penalty on local path-direction inconsistency. |
| `prior_log_cost_scale` | 4.0 | Cost scale for the reference transition propensity. |
| `boundary_penalty` | 0.02 | Penalty on direction mismatch at adjacent interval boundaries. |
| `max_iterations` | 2000 | Optimization chunk size; not the total step cap. |
| `learning_rate` | 0.15 | Initial optimization step size. |
| `direction_features` | 8 | Number of features used in the boundary-direction regularizer. |
| `feature_seed` | 20261012 | Seed for the direction features. |

`cp.GuideConfig()` controls local velocity guidance and the expression-clock calibration. Its parameters are `neighbors=48` (local regression neighbors), `time_weight=0.5` (time coordinate weight), `slope_ridge=0.05` (local slope regularization), `substeps=24` (integration steps), `initial_innovation_decay=2.0` (initial velocity correction decay), `clock_grid=(0.5, 0.75, 1., 1.25, 1.5, 2.)` (candidate velocity scales), `bandwidth_floor=0.05` (minimum endpoint bandwidth), `log_prior_cap=60.0` (log cost cap), `query_block_size=512` and `distance_block_size=512` (computation batch sizes).

`cp.SupportConfig()` controls candidate connections and matches the default used by `fit`. The default `mode="mass_controlled"` selects candidates using `omitted_mass_budget=0.0005` and reverse-neighbor coverage (`reverse_neighbors=64`). `mode="dense"` considers all source–target pairs; `"sparse"` uses forward and reverse neighbors (`forward_neighbors=64`, `reverse_neighbors=4` for sparse mode). All modes retain support for each source and target. `distance_block_size=512`, `selection_row_block_size=128` and `geometry_block_size=512` control computation batches. Restricting candidate connections can change results; compare support when changing these settings.

## Interval outputs

`model.intervals` contains one fitted interval per adjacent pair of experimental sampling times. `source_stage`, `target_stage`, `source_time`, `target_time`, `source_ids` and `target_ids` identify its bounds and array ordering.

| Attribute | Shape | Meaning |
| --- | --- | --- |
| `T` | Sources × targets | Row-normalized transition allocation (sparse matrix). |
| `M` | Targets | Centered log relative mass adjustment. |
| `C` | Sources × targets | Normalized coupling of source and target probability mass (sparse matrix). |
| `source_weight` | Sources | Incoming probability mass. |
| `prediction` | Targets | Predicted probability mass at the target time. |

With incoming mass $p_i$, the coupling and predicted distribution are

$$
C_{ij}=\frac{p_iT_{ij}\exp(M_j)}{\sum_{a,b}p_aT_{ab}\exp(M_b)},\qquad p'_j=\sum_i C_{ij}.
$$

The centering condition is $\sum_j(pT)_j M_j=0$. The model compares observed and predicted distributions using KL divergence and regularizes transitions, relative mass adjustment and path directions. `M` is not a probability of retaining a state. Retention of an annotation is summarized by the corresponding within-annotation entries of `T`. The scale of total biological cell numbers is not identified by normalized probability distributions.

## Stage-specific dynamics

### `Model.stage_dynamics(labels)`

`labels` is a pandas Series of annotations indexed by unique cell IDs covering all fitted cells. Missing annotation values are grouped as `Unannotated`. Returns a dictionary of two DataFrames, with stage names and times in each.

`transitions`:

| Column | Meaning |
| --- | --- |
| `source_label`, `target_label` | Source and target annotations. |
| `allocated_mass` | Sum of $p_iT_{ij}$ over the annotated pair. |
| `source_mass` | Total incoming mass of the source annotation. |
| `transition_probability` | Allocated mass divided by source mass. |
| `coupled_mass` | Sum of $C_{ij}$ over the annotated pair. |
| `descendant_fraction` | Coupled mass divided by all coupled mass from the source annotation. |

`mass_adjustment`:

| Column | Meaning |
| --- | --- |
| `state` | Target annotation. |
| `transported_mass` | Sum of $(pT)_j$ for the target annotation. |
| `predicted_mass`, `observed_mass` | Predicted and observed normalized mass of the target annotation. |
| `mean_M` | Allocated-mass-weighted mean of the log adjustment. |
| `mass_ratio` | Predicted mass divided by transported mass (includes global normalization). |

See [cell state dynamics](tutorials/cell_state_dynamics.md) for examples.

## Cell fate inference

### `Model.fate_scores(terminal_labels)`

`terminal_labels` is a pandas Series indexed by the final-stage cell IDs: `1` selected outcome, `0` known alternative, `-1` unknown (missing values are treated as unknown). Returns one row per fitted cell at earlier times, with `stage`, `cell_id` and the following columns.

| Column | Meaning |
| --- | --- |
| `fate_score` | Selected descendant mass divided by labeled descendant mass; NaN if no labeled output. |
| `labeled_endpoint_support` | Labeled descendant mass divided by total represented descendant mass. |
| `selected_mass_fraction` | Selected descendant mass divided by total represented mass. |
| `upper_selected_mass_fraction` | Selected plus unknown descendant mass divided by total represented mass. |
| `log_relative_descendant_output` | Log descendant output relative to the weighted mean output at that stage. |

These quantities are conditional on the fitted model and represented endpoints. See [cell fate inference](tutorials/cell_fate.md).

## Cellular origins

### `Model.trace_origins(endpoint_ids, *, end_stage=None)`

Returns an `OriginTrace` for selected fitted cell IDs. `end_stage` defaults to the final stage; it must have an upstream interval. IDs must be unique and belong to that stage. `OriginTrace` exposes:

| Member | Meaning |
| --- | --- |
| `end_stage` | Selected observation stage. |
| `endpoint_mass` | Fitted probability mass of the selected endpoint cells. |
| `cells` | DataFrame of `stage`, `time`, `cell_id`, `weight`; weights sum to one per stage. |
| `composition(labels)` | DataFrame of stage, time, annotation and fraction, aggregated by cell-ID-indexed labels. |
| `iter_state_distribution(time, *, block_size=4096)` | Batches of coordinates, velocities and normalized endpoint-conditioned path weights. |

See [cellular origins](tutorials/cellular_origins.md).

## Molecular state reconstruction

### `Model.iter_state_distribution(time, *, block_size=4096)`

Returns an iterator of `(coordinates, velocities, weights)` batches at an experimental time within the fitted range. Coordinates and velocities have shape `(n_paths_in_batch, n_dimensions)`; weights sum to one across **all** batches. At fraction $u$ of an interval, weights are proportional to $p_iT_{ij}\exp(uM_j)$. `block_size` is the maximum number of path states in each batch.

### `StageInterval.state_distribution(fraction)`

Returns the complete coordinate and weight arrays for one interval at a fractional time in [0, 1]. Use the model iterator for memory-efficient queries.

### `Model.decode_expression(positions, *, genes=None, log_scale=False)`

Reconstructs an array of expression values of shape `(n_positions, n_genes)` from fitted coordinates using the Moore–Penrose pseudoinverse of the complete loading matrix. `genes` is a gene name or ordered sequence of names (default all retained genes). `log_scale=True` returns log1p-scale expression; otherwise applies `expm1`. Requires a stored gene-space coordinate map. Reconstructed values may be negative and are not measured counts.

### `Model.mean_expression(times, *, genes=None, log_scale=False, block_size=4096)`

Returns a DataFrame indexed by experimental time with one column per requested gene, averaged using the reconstructed probability distribution. Arguments follow `decode_expression` and `iter_state_distribution`. See [molecular dynamics](tutorials/molecular_dynamics.md).

## Plotting

All functions return a Matplotlib `Axes`. `ax` optionally supplies an existing axes. `embedding` must be a finite, two-column pandas DataFrame indexed by unique cell IDs covering the plotted stage.

| Function | Input and output |
| --- | --- |
| `cp.plot_transition_matrix(transitions, source_stage, target_stage, *, measure="transition_probability", ax=None, cmap="Blues")` | Heatmap from the transitions table. `measure` may also be `descendant_fraction`, `coupled_mass` or `allocated_mass`. |
| `cp.plot_mass_adjustment(mass_adjustment, source_stage, target_stage, *, ax=None)` | Bar plot of predicted-to-transported mass ratio for each target annotation. |
| `cp.plot_fate_embedding(fate, embedding, stage, *, ax=None, cmap="viridis")` | Fate scores of earlier cells on a shared embedding. |
| `cp.plot_origin_embedding(trace, embedding, stage, *, ax=None, cmap="viridis")` | Endpoint-conditioned weights on a shared embedding. |
| `cp.plot_origin_composition(trace, labels, *, ax=None)` | Stacked origin fractions by annotation and observation stage. |
| `cp.plot_expression(means, *, ax=None)` | Expression curves from `mean_expression`. |

## Model storage and advanced queries

| Member | Description |
| --- | --- |
| `model.save(destination)` | Save the model to a new directory. |
| `cp.Model.load(destination)` | Load a saved CSPano model and check file integrity. |
| `model.config` | Fitting configuration. |
| `model.info()` | Summary of time range, fitted cell counts and configuration. |
| `cp.refit(model, *, config=None, device="cpu", max_iterations=..., progress=None)` | Fit again using stored candidate paths and the original configuration unless overridden. Omitting `max_iterations` inherits the saved per-start limit; explicitly passing `None` removes it. Does not resume optimizer state. Changing `prior_log_cost_scale` requires a new fit. |
| `model.validate()` | Check fitted array, coupling and interval consistency. |
| `model.forward_distribution(initial_weight=None)` | Propagate a normalized initial weight vector in first-stage cell order through the fitted chain. Returns per-stage records with `stage`, `cell_id`, `weight` and `log_relative_total_output`. |
| `interval.fields_at(query, *, fraction, bandwidth)` | Evaluate Gaussian-smoothed density, mean velocity, centered relative reaction, flux divergence and support at supplied molecular coordinates. |
| `interval.g_rate_at(query, *, fraction, bandwidth)` | Return the centered relative reaction from `fields_at`. |
| `model.support_report()`, `model.target_support_report()` | Candidate-connection support diagnostics for source and target cells. |

Run `cspano --help` for command-line fitting, origin tracing and model inspection. `cspano refit` inherits the saved iteration limit; use `--max-iterations` to change it or `--no-iteration-limit` to remove it.
