# Example workflow

`workflow.py` fits CSPano to an annotated `.h5ad` file and exports the main analysis tables and figures. The dataset must contain experimental times, precomputed gene-space RNA velocities, cell-state annotations and a shared UMAP embedding. See [data preparation](../docs/data_preparation.md) for other input modes.

```bash
python examples/workflow.py --input cells.h5ad --output results \
    --time-key day --cell-type-key cell_type --terminal-state YOUR_STATE
```

Replace `YOUR_STATE` with a terminal annotation in your data. The output directory must be new. The script uses `Ms` and `velocity` by default; these can be changed with `--expression-layer` and `--velocity-layer`. Use `--genes GATA1 KLF1` to additionally export reconstructed expression, selecting genes present in the input.

See the [tutorials](../docs/tutorials/README.md) for interpretation of the results.
