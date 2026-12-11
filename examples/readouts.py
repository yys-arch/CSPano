"""Inspect stage networks, continuous-time states and terminal-fate readouts."""

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import cspano as cp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--target-type", required=True)
    parser.add_argument("--cell-type-key", default="cell_type")
    parser.add_argument("--time", type=float)
    args = parser.parse_args()

    model = cp.Model.load(args.model)
    adata = ad.read_h5ad(args.input)
    stage_ids = [model.intervals[0].source_ids]
    stage_ids.extend(interval.target_ids for interval in model.intervals)
    labels = [adata.obs.loc[ids, args.cell_type_key].to_numpy() for ids in stage_ids]
    network = model.stage_network(labels)

    first_interval = model.intervals[0]
    query_time = args.time
    if query_time is None:
        query_time = 0.5 * (first_interval.source_time + first_interval.target_time)
    total_mass = 0.0
    state_count = 0
    for states, velocities, weights in model.iter_population(query_time):
        assert states.shape == velocities.shape
        assert states.shape[0] == len(weights)
        total_mass += weights.sum()
        state_count += len(weights)
    np.testing.assert_allclose(total_mass, 1.0, atol=1e-10)

    terminal_ids = model.intervals[-1].target_ids
    terminal_types = adata.obs.loc[terminal_ids, args.cell_type_key]
    known = terminal_types.notna().to_numpy()
    anchors = np.full(len(terminal_ids), -1, dtype=int)
    selected = terminal_types.loc[known].astype(str).eq(args.target_type)
    anchors[known] = selected.to_numpy(dtype=int)
    ancestry = model.trace_ancestry(terminal_ids[anchors == 1])
    source_composition = ancestry.composition(adata.obs[args.cell_type_key])
    fate_by_stage = model.map_terminal_anchors(anchors)
    first_fate = fate_by_stage[first_interval.source_stage]
    assert first_fate.cell_id.shape == first_fate.anchor_conditioned_score.shape

    print(json.dumps(dict(
        package_version=cp.__version__,
        network_rows=len(network),
        network_columns=network.columns.tolist(),
        query_time=query_time,
        interpolated_path_states=state_count,
        total_interpolated_mass=float(total_mass),
        ancestry_end_stage=ancestry.end_stage,
        ancestry_endpoint_mass=ancestry.endpoint_mass,
        ancestry_composition=source_composition.to_dict("records"),
        fate_stages=list(fate_by_stage),
        first_stage_fate_cells=len(first_fate.cell_id),
        selected_terminal_anchors=int(np.sum(anchors == 1)),
        alternative_terminal_anchors=int(np.sum(anchors == 0)),
        unknown_terminal_anchors=int(np.sum(anchors == -1)),
        first_interval_kernel_shape=first_interval.kernel.shape,
        first_interval_g_shape=first_interval.delta_g.shape,
        first_interval_coupling_shape=first_interval.coupling.shape,
        first_interval_prediction_shape=first_interval.prediction.shape,
    ), indent=2))


if __name__ == "__main__":
    main()
