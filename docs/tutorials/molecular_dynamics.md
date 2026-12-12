# Reconstruct molecular changes

Time-resolved experiments observe cells only at selected sampling times. CSPano reconstructs weighted molecular states between observations from the fitted paths and probability mass. This allows changes in state distributions and gene expression to be examined between experimental time points.

## Intermediate state distributions

```python
import numpy as np

interval = model.intervals[0]
time = (interval.source_time + interval.target_time) / 2
blocks = list(model.iter_state_distribution(time))
coordinates, velocities, weights = (
    np.concatenate([block[i] for block in blocks]) for i in range(3)
)
```

Each row represents a reconstructed molecular state along a retained path, not a newly observed cell. The weights sum to one across the full distribution. For large datasets, process batches separately instead of concatenating them.

To visualize the distribution, use a shared fitted coordinate system. The following is a weighted histogram in the first two fitted molecular dimensions (not UMAP):

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
h = ax.hist2d(coordinates[:, 0], coordinates[:, 1], weights=weights,
              bins=40, cmap="viridis")
fig.colorbar(h[3], ax=ax, label="Probability mass")
ax.set(xlabel="Molecular coordinate 1", ylabel="Molecular coordinate 2")
```

This plot requires at least two fitted dimensions. Histogram values represent probability mass per bin, not absolute cell counts.

## Gene expression over time

For models fitted from gene-space data, reconstruct mean gene expression over a series of experimental times. Choose genes retained during input preparation.

```python
import cspano as cp

times = np.linspace(model.intervals[0].source_time,
                    model.intervals[-1].target_time, 50)
genes = ["GATA1", "KLF1"]  # choose genes in your dataset
means = model.mean_expression(times, genes=genes)
cp.plot_expression(means)
```

The returned means are weighted by the fitted state distribution. They describe expression changes across that distribution, not necessarily expression along one lineage. To examine an endpoint-conditioned distribution, use `origin.iter_state_distribution(time)` and apply `model.decode_expression(coordinates, genes=genes)` to its coordinates, then compute the weighted mean across all batches.

Expression is reconstructed using the Moore–Penrose pseudoinverse of the full coordinate loading matrix. By default, values are transformed back to linear scale with `expm1`; `log_scale=True` returns log1p-scale reconstructions. Reconstructed values can be negative due to approximation and should not be interpreted as measured counts. Models fitted with precomputed embeddings have no gene-expression decoder.
