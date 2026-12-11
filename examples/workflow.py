"""Fit and analyze a time-resolved single-cell RNA-seq dataset."""

import argparse
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cspano as cp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--time-key", default="day")
    parser.add_argument("--cell-type-key", default="cell_type")
    parser.add_argument("--terminal-state", required=True)
    parser.add_argument("--expression-layer", default="Ms")
    parser.add_argument("--velocity-layer", default="velocity")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--genes", nargs="+")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must name a new directory")
    adata = ad.read_h5ad(args.input)
    labels = adata.obs[args.cell_type_key]
    embedding = pd.DataFrame(adata.obsm["X_umap"], index=adata.obs_names,
                             columns=["UMAP 1", "UMAP 2"])
    model = cp.fit(adata, time_key=args.time_key, input_mode="layers",
                   expression_layer=args.expression_layer,
                   velocity_layer=args.velocity_layer, device=args.device)
    terminal = labels.loc[model.intervals[-1].target_ids]
    terminal_labels = pd.Series(-1, index=terminal.index, dtype=int)
    terminal_labels.loc[terminal.notna()] = 0
    terminal_labels.loc[terminal.eq(args.terminal_state).fillna(False)] = 1
    if not terminal_labels.eq(1).any():
        parser.error("--terminal-state is absent from the fitted terminal stage")
    args.output.mkdir(parents=True)
    model.save(args.output / "model")
    dynamics = model.stage_dynamics(labels)
    for name, table in dynamics.items():
        table.to_csv(args.output / f"{name}.csv", index=False)
    fate = model.fate_scores(terminal_labels)
    origin = model.trace_origins(terminal_labels.index[terminal_labels.eq(1)])
    fate.to_csv(args.output / "cell_fates.csv", index=False)
    origin.cells.to_csv(args.output / "origin_weights.csv", index=False)
    origin.composition(labels).to_csv(args.output / "origin_composition.csv", index=False)

    def save(ax, name):
        ax.figure.savefig(args.output / f"{name}.pdf", bbox_inches="tight")
        plt.close(ax.figure)

    for k, interval in enumerate(model.intervals):
        stages = interval.source_stage, interval.target_stage
        save(cp.plot_transition_matrix(dynamics["transitions"], *stages), f"transitions_{k}")
        save(cp.plot_mass_adjustment(dynamics["mass_adjustment"], *stages), f"mass_adjustment_{k}")
        save(cp.plot_fate_embedding(fate, embedding, interval.source_stage), f"fate_{k}")
        save(cp.plot_origin_embedding(origin, embedding, interval.source_stage), f"origins_{k}")
    save(cp.plot_origin_composition(origin, labels), "origin_composition")
    if args.genes:
        times = np.linspace(model.intervals[0].source_time, model.intervals[-1].target_time, 50)
        means = model.mean_expression(times, genes=args.genes)
        means.to_csv(args.output / "mean_expression.csv")
        save(cp.plot_expression(means), "expression")


if __name__ == "__main__":
    main()
