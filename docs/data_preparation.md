# Data preparation

CSPano integrates expression, RNA velocity and experimental sampling time. All cells must share a common molecular coordinate system. Use unique, nonempty cell and gene identifiers, and at least two distinct observation times.

The Python examples below assume `import cspano as cp` and an AnnData object named `adata`, loaded as in the [quickstart](quickstart.md).

## Experimental time and annotations

Set `time_key` to the column in `adata.obs` containing collection times. Numeric values and labels such as `D0`, `D1` and `D2` are supported. For other labels, specify their experimental times explicitly:

```python
model = cp.fit(adata, time_key="stage", input_mode="layers",
               time_mapping={"early": 0, "middle": 2, "late": 5})
```

Use a common time unit. Pseudotime does not replace experimental sampling time. Optional cell-state annotations are used for downstream analysis, not fitting.

## Precomputed gene-space RNA velocity

```python
model = cp.fit(adata, time_key="day", input_mode="layers",
               expression_layer="Ms", velocity_layer="velocity")
```

The expression layer must contain finite, nonnegative **linear-scale** expression. Use `expression_layer="X"` if it is stored in `adata.X`. Velocity must correspond to the same cells and genes. If `adata.var["velocity_genes"]` exists, it identifies the genes used to project velocity; otherwise genes with finite velocity are used. CSPano constructs shared coordinates from log1p expression and additional velocity-derived directions with nonzero numerical rank after projection outside the expression basis. If all measured velocities are below the existing velocity-confidence floor, no additional velocity directions are added. The expression coordinate map is retained for gene-expression reconstruction.

## Precomputed molecular coordinates and velocities

```python
model = cp.fit(adata, time_key="day", input_mode="embedding",
               basis="X_pca", velocity_key="velocity_pca")
```

Supply cell-by-coordinate arrays of the same shape in `adata.obsm`. Velocities must correspond to the supplied coordinates and be comparable across stages. A UMAP used for visualization is not necessarily a suitable coordinate system for fitting. This mode does not provide a gene-expression decoder.

## scVelo

If spliced and unspliced counts are available in `adata.layers`, CSPano can estimate RNA velocity using scVelo's deterministic model:

```python
model = cp.fit(adata, time_key="day", input_mode="splicing")
```

Install `.[singlecell,plot]` first. This workflow filters and normalizes the data, selects variable genes, computes moments and estimates velocities before constructing the shared molecular coordinates. To use velocity estimated with another scVelo configuration, use the precomputed layers or embedding mode instead.

## TFvelo

Install `.[tfvelo]` and obtain the upstream TFvelo source and a TF–target resource. Supply a TSV with `TF` and `target` columns or a ChEA-style GMT file. Gene identifiers must match the expression data.

```python
model = cp.fit(adata, time_key="day", input_mode="tfvelo",
               tf_source="path/to/TFvelo", tf_network="TF_target.tsv",
               tf_counts_layer="counts")
```

The default count source is `adata.X`; `tf_counts_layer="counts"` selects a layer. Set `tf_input_scale="log1p"` if that input contains log1p-transformed expression. Use `tf_python` to specify a separate compatible Python interpreter if needed.

For existing TFvelo results, use `input_mode="layers", expression_layer="M_total"`. Native `velo_hat` can be converted when `adata.var["fit_scaling_y"]` is available and a velocity layer has not already been supplied.

The default `input_mode="auto"` selects splicing when both count layers exist and TFvelo otherwise. It does not automatically select precomputed velocity modes.

## Cell weights and confidence

By default, observed cells have equal weights within each sampling time. Provide `weight_key` for explicit positive weights or `sample_key` to give each sample equal total weight within its time point; these options are mutually exclusive. Provide `confidence_key` for velocity confidence values in [0, 1]. For supplied coordinates, confidence defaults to one; gene-space modes estimate confidence from velocity projection unless overridden.

For other settings, see the [API reference](api.md).
