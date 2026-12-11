"""Visualizations of fitted cell state dynamics and downstream analyses."""

import numpy as np
import pandas as pd


def plot_origin_composition(trace, labels, *, ax=None):
    """Plot per-stage source fractions and return the Matplotlib axes."""
    import matplotlib.pyplot as plt

    groups = trace.composition(labels)
    order = groups.stage.drop_duplicates()
    shares = groups.pivot(index="stage", columns="label", values="fraction").reindex(order)
    shares = shares.fillna(0)
    if ax is None:
        _, ax = plt.subplots(layout="constrained")
    shares.loc[:, shares.any()].plot.bar(stacked=True, width=.72, rot=0, ax=ax)
    ax.set(xlabel="Stage", ylabel="Origin fraction", ylim=(0, 1))
    ax.legend(title="Cell annotation", bbox_to_anchor=(1, 1), loc="upper left")
    return ax


def plot_origin_embedding(trace, embedding, stage, *, ax=None, cmap="viridis"):
    """Color a supplied two-dimensional embedding by per-cell origin weights.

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
        raise ValueError(f"Stage {stage!r} is absent from the origin trace")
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
    ax.figure.colorbar(points, ax=ax, label="Origin weight")
    return ax


def plot_transition_matrix(transitions, source_stage, target_stage, *, measure="transition_probability", ax=None, cmap="Blues"):
    """Plot an annotated transition matrix for one fitted interval."""
    import matplotlib.pyplot as plt

    if measure not in {"transition_probability", "descendant_fraction", "coupled_mass", "allocated_mass"}:
        raise ValueError("Unknown transition measure")
    subset = transitions.loc[transitions.source_stage.eq(source_stage) & transitions.target_stage.eq(target_stage)]
    if subset.empty:
        raise ValueError("The selected interval is absent from the transition table")
    matrix = subset.pivot(index="source_label", columns="target_label", values=measure).fillna(0)
    if ax is None:
        _, ax = plt.subplots(layout="constrained")
    image = ax.imshow(matrix.to_numpy(), cmap=cmap, vmin=0, vmax=1 if measure in {"transition_probability", "descendant_fraction"} else None, aspect="auto")
    ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    ax.set(xlabel=target_stage, ylabel=source_stage)
    ax.figure.colorbar(image, ax=ax, label=measure.replace("_", " "))
    return ax


def plot_fate_embedding(fate, embedding, stage, *, ax=None, cmap="viridis"):
    """Plot fate scores conditional on labeled terminal states on a cell-indexed 2D embedding."""
    import matplotlib.pyplot as plt

    if not isinstance(embedding, pd.DataFrame) or embedding.shape[1] != 2 or not embedding.index.is_unique:
        raise ValueError("Provide a two-column embedding indexed by unique cell IDs")
    background = embedding.to_numpy(dtype=float)
    if not np.isfinite(background).all():
        raise ValueError("Embedding coordinates must be finite")
    subset = fate.loc[fate.stage.eq(stage)]
    if subset.empty or not subset.cell_id.isin(embedding.index).all():
        raise ValueError("Embedding does not cover the selected fate stage")
    subset = subset.loc[subset.fate_score.notna()].sort_values("fate_score")
    if ax is None:
        _, ax = plt.subplots(layout="constrained")
    ax.scatter(*background.T, s=4, color="#dfe3e7", linewidths=0, rasterized=True)
    points = ax.scatter(*embedding.loc[subset.cell_id].to_numpy(dtype=float).T,
                        c=subset.fate_score, vmin=0, vmax=1,
                        s=5, cmap=cmap, linewidths=0, rasterized=True)
    ax.set(title=str(stage), xlabel=str(embedding.columns[0]), ylabel=str(embedding.columns[1]))
    ax.set_aspect("equal", adjustable="box")
    ax.figure.colorbar(points, ax=ax, label="Fate score")
    return ax


def plot_expression(means, *, ax=None):
    """Plot mass-weighted reconstructed expression over experimental time."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(layout="constrained")
    means.plot(ax=ax)
    ax.set(xlabel="Time", ylabel="Mean reconstructed expression")
    return ax


def plot_mass_adjustment(mass_adjustment, source_stage, target_stage, *, ax=None):
    """Plot the predicted-to-transported mass ratio for each target state."""
    import matplotlib.pyplot as plt

    subset = mass_adjustment.loc[mass_adjustment.source_stage.eq(source_stage) & mass_adjustment.target_stage.eq(target_stage)]
    if subset.empty:
        raise ValueError("The selected interval is absent from the mass adjustment table")
    if ax is None:
        _, ax = plt.subplots(layout="constrained")
    ax.bar(subset.state, subset.mass_ratio, color="#4c78a8")
    ax.axhline(1, color="0.35", linestyle="--", linewidth=1)
    ax.set(xlabel="Target state", ylabel="Predicted / transported mass")
    ax.tick_params(axis="x", labelrotation=45)
    return ax
