"""Plot endpoint-conditioned source weights from a CSPano ancestry trace."""

import numpy as np
import pandas as pd


def plot_ancestry_composition(trace, labels, *, ax=None):
    """Plot per-stage source fractions and return the Matplotlib axes."""
    import matplotlib.pyplot as plt

    groups = trace.composition(labels)
    order = groups.stage.drop_duplicates()
    shares = groups.pivot(index="stage", columns="label", values="fraction").reindex(order)
    shares = shares.fillna(0)
    if ax is None:
        _, ax = plt.subplots(layout="constrained")
    shares.loc[:, shares.any()].plot.bar(stacked=True, width=.72, rot=0, ax=ax)
    ax.set(xlabel="Stage", ylabel="Ancestry fraction", ylim=(0, 1))
    ax.legend(title="Cell annotation", bbox_to_anchor=(1, 1), loc="upper left")
    return ax


def plot_ancestry_embedding(trace, embedding, stage, *, ax=None, cmap="viridis"):
    """Color a supplied two-dimensional embedding by per-cell ancestry weights.

    Pass a pandas DataFrame with two numeric columns and cell IDs as its index.
    All supplied coordinates form the gray background. The specified stage's
    cells with positive weight are drawn in weight order over that background.
    """
    import matplotlib.pyplot as plt

    if not isinstance(embedding, pd.DataFrame) or embedding.shape[1] != 2 or not embedding.index.is_unique:
        raise ValueError("Provide a two-column embedding DataFrame indexed by unique cell IDs")
    coordinates = embedding.to_numpy(dtype=float)
    if not np.isfinite(coordinates).all():
        raise ValueError("Embedding coordinates must be finite")
    cells = trace.cells
    cells = cells[cells.stage.eq(stage)].sort_values("weight")
    if cells.empty:
        raise ValueError(f"Stage {stage!r} is absent from the ancestry trace")
    if not cells.cell_id.isin(embedding.index).all():
        raise ValueError(f"Embedding is missing fitted cell IDs for stage {stage!r}")
    cells = cells[cells.weight.gt(0)]
    foreground = embedding.loc[cells.cell_id].to_numpy(dtype=float)

    if ax is None:
        _, ax = plt.subplots(layout="constrained")
    ax.scatter(*coordinates.T, s=4, color="#dfe3e7", linewidths=0, rasterized=True)
    points = ax.scatter(*foreground.T, c=cells.weight.to_numpy(), s=4,
                        cmap=cmap, vmin=0, linewidths=0, rasterized=True)
    ax.set(title=stage, xlabel=str(embedding.columns[0]), ylabel=str(embedding.columns[1]))
    ax.set_aspect("equal", adjustable="box")
    ax.figure.colorbar(points, ax=ax, label="Ancestry weight")
    return ax
