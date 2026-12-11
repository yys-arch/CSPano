"""Demonstrate CSPano with synthetic data and a short, unconverged fit.

Run from the repository root after installation:
    python examples/workflow.py --output runs/demo
"""

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch

import cspano as cp


def make_synthetic_data():
    """Create artificial coordinates; the annotations have no biological meaning."""
    rng = np.random.default_rng(42)
    times = [0.0, 1.0, 2.0]
    per_stage = 24
    annotation = np.tile(np.repeat(["state_A", "state_B"], per_stage // 2), len(times))
    positions = []
    for time in times:
        position = rng.normal(scale=0.12, size=(per_stage, 2))
        position[:, 0] += 0.35 * time
        position[:, 1] += np.repeat([-0.45, 0.45], per_stage // 2)
        positions.append(position)
    cells = ad.AnnData(
        np.zeros((per_stage * len(times), 2)),
        obs=pd.DataFrame(
            {"day": np.repeat(times, per_stage), "cell_type": annotation},
            index=[f"cell_{i}" for i in range(per_stage * len(times))],
        ),
    )
    # In embedding mode CSPano reads these arrays; .X is unused in this example.
    cells.obsm["X_pca"] = np.vstack(positions)
    cells.obsm["velocity_pca"] = np.tile([0.35, 0.0], (cells.n_obs, 1))
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/demo"))
    parser.add_argument("--max-iterations", type=int, default=3)
    args = parser.parse_args()
    if args.max_iterations < 1:
        parser.error("--max-iterations must be positive")
    if args.output.exists():
        parser.error("--output must name a new directory")
    args.output.mkdir(parents=True)
    torch.set_num_threads(2)

    cells = make_synthetic_data()
    cells.write_h5ad(args.output / "cells.h5ad")
    model = cp.fit(
        cells,
        time_key="day",
        input_mode="embedding",
        max_iterations=args.max_iterations,
    )
    model.save(args.output / "model")
    model = cp.Model.load(args.output / "model")
    assert model.validate()

    # Align all annotations to the model's cell IDs rather than the input row order.
    annotation = cells.obs["cell_type"]
    stage_ids = [model.intervals[0].source_ids]
    stage_ids.extend(interval.target_ids for interval in model.intervals)
    labels = [annotation.loc[ids].to_numpy() for ids in stage_ids]
    network = model.stage_network(labels)
    network.to_csv(args.output / "stage_network.tsv", sep="\t", index=False)

    terminal_ids = model.intervals[-1].target_ids
    terminal_annotation = annotation.loc[terminal_ids]
    # This demonstration has no unknown labels. For real inputs use -1 for unknown.
    anchors = terminal_annotation.eq("state_B").to_numpy(dtype=int)
    tables = []
    for stage, result in model.map_terminal_anchors(anchors).items():
        tables.append(pd.DataFrame({
            "stage": stage,
            "cell_id": result.cell_id,
            "anchor_conditioned_score": result.anchor_conditioned_score,
            "labeled_endpoint_support": result.labeled_endpoint_support,
            "known_selected_mass_fraction": result.known_success_mass_fraction,
            "possible_selected_mass_fraction": result.possible_success_mass_fraction,
            "log_relative_descendant_output": result.log_relative_descendant_output,
        }))
    fate = pd.concat(tables, ignore_index=True)
    fate.to_csv(args.output / "fate_preferences.tsv", sep="\t", index=False)

    trace = model.trace_ancestry(terminal_ids[anchors == 1])
    ancestry_cells = trace.cells
    ancestry_cells.to_csv(args.output / "ancestry_cells.tsv", sep="\t", index=False)
    trace.composition(annotation).to_csv(
        args.output / "ancestry_composition.tsv", sep="\t", index=False
    )

    first = model.intervals[0]
    query_time = 0.5 * (first.source_time + first.target_time)
    # The example is small; for large datasets accumulate summaries batch by batch.
    blocks = list(model.iter_population(query_time))
    positions, velocities, weights = [
        np.concatenate([block[k] for block in blocks], axis=0) for k in range(3)
    ]
    np.savez_compressed(
        args.output / "intermediate_population.npz",
        positions=positions,
        velocities=velocities,
        weights=weights,
        time=np.asarray(query_time),
    )

    np.testing.assert_allclose(weights.sum(), 1.0)
    np.testing.assert_allclose(ancestry_cells.groupby("stage").weight.sum(), 1.0)
    np.testing.assert_allclose(
        network.groupby(["source_stage", "source_label"]).routing_fraction.sum(), 1.0
    )
    assert fate.anchor_conditioned_score.between(0, 1).all()
    np.testing.assert_allclose(fate.labeled_endpoint_support, 1.0)
    summary = {
        "package_version": cp.__version__,
        "synthetic_demonstration": True,
        "max_iterations_per_initialization": args.max_iterations,
        "cells_per_stage": model.info()["cells"],
        "intervals": len(model.intervals),
        "network_rows": len(network),
        "fate_rows": len(fate),
        "selected_endpoint_cells": int((anchors == 1).sum()),
        "selected_endpoint_mass": trace.endpoint_mass,
        "query_time": query_time,
        "intermediate_weight_sum": float(weights.sum()),
        "fit_final50_gate_pass": bool(model.fit_metadata["final50_gate_pass"]),
        "workflow_checks_passed": True,
    }
    content = json.dumps(summary, indent=2) + "\n"
    (args.output / "summary.json").write_text(content, encoding="utf-8")
    print(content, end="")


if __name__ == "__main__":
    main()
