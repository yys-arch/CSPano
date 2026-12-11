import json
import numpy as np
import pytest
import torch

from cspano import Model, Snapshot, fit, refit
from cspano.cli import demo
from cspano.inputs import load_inputs

torch.set_num_threads(1)


def snapshots(count=3):
    rng = np.random.default_rng(19)
    return [
        Snapshot(
            rng.normal(size=(8, 2)) * 0.1 + [0.3 * i, 0],
            np.tile([0.3, 0], (8, 1)),
            np.ones(8),
            np.ones(8),
            float(i),
        )
        for i in range(count)
    ]


@pytest.mark.parametrize("count", [2, 3])
def test_fit_roundtrip(tmp_path, count):
    model = fit(snapshots(count), max_iterations=3)
    assert model.validate()
    for start in model.fit_metadata["starts"]:
        assert np.all(np.diff(start["history"]) <= 1e-12)
    destination = tmp_path / "model"
    model.save(destination)
    loaded = Model.load(destination)
    assert loaded.validate()
    assert sum(
        m.sum() for x, v, m in loaded.iter_state_distribution(0.5, block_size=7)
    ) == pytest.approx(1.0)
    np.testing.assert_allclose(
        loaded.intervals[0].prediction, model.intervals[0].prediction
    )
    repeated = refit(loaded, max_iterations=3)
    for old, new in zip(model.intervals, repeated.intervals):
        np.testing.assert_allclose(
            old._fit.prior_kernel.toarray(), new._fit.prior_kernel.toarray()
        )
    assert repeated.trace[-1]["objective"] == pytest.approx(
        model.trace[-1]["objective"], abs=1e-10
    )
    with pytest.raises(FileExistsError):
        model.save(destination)
    with pytest.raises(ValueError):
        list(loaded.iter_state_distribution(-1))


def test_input_and_tamper_detection(tmp_path):
    demo(tmp_path / "inputs")
    manifest = tmp_path / "inputs/INPUT.json"
    _, raw, binding = load_inputs(manifest)
    assert len(raw) == 3 and binding["cells"] == 72
    content = json.loads(manifest.read_text(encoding="utf-8"))
    content["stages"][0]["sha256"] = "0" * 64
    manifest.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_inputs(manifest)


def test_artifact_tamper_detection(tmp_path):
    model = fit(snapshots(2), max_iterations=1)
    model.save(tmp_path / "model")
    artifact = tmp_path / "model/interval_0_arrays.npz"
    artifact.write_bytes(artifact.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        Model.load(tmp_path / "model")


@pytest.mark.parametrize("count", [1, 5])
def test_rank_deficient_small_snapshots(count):
    stages = [
        Snapshot(
            np.full((count, 2), time * 0.3),
            np.full((count, 2), 0.3),
            np.ones(count),
            np.ones(count),
            float(time),
        )
        for time in [0, 1]
    ]
    model = fit(stages, max_iterations=2)
    assert model.validate()


def test_chunk_continuation_budget():
    from cspano import FitConfig

    model = fit(snapshots(2), config=FitConfig(max_iterations=2), max_iterations=5)
    for start in model.fit_metadata["starts"]:
        assert start["iterations"] == 5
        assert len(start["history"]) == 6
        assert np.all(np.diff(start["history"]) <= 1e-12)


def test_origins_matches_column_conditionals_after_reload(tmp_path):
    model = fit(snapshots(3), max_iterations=1)
    model.save(tmp_path / "model")
    model = Model.load(tmp_path / "model")
    first, last = model.intervals
    terminal_ids = last.target_ids[[0, 2]]
    origins = model.trace_origins(terminal_ids)
    endpoint_mass = last.prediction[[0, 2]].sum()
    expected_middle = np.asarray(last.coupling[:, [0, 2]].sum(axis=1)).ravel() / endpoint_mass
    expected_first = first.coupling @ (expected_middle / first.prediction)

    cells = origins.cells
    assert origins.endpoint_mass == pytest.approx(endpoint_mass)
    np.testing.assert_allclose(cells.loc[cells.stage.eq(first.source_stage), "weight"], expected_first)
    np.testing.assert_allclose(cells.loc[cells.stage.eq(first.target_stage), "weight"], expected_middle)
    np.testing.assert_allclose(cells.groupby("stage").weight.sum(), 1)
    terminal = cells[cells.stage.eq(last.target_stage)]
    assert set(terminal.loc[terminal.weight.gt(0), "cell_id"]) == set(terminal_ids)
    for time in (0, .3, 1, 1.7, 2):
        assert sum(weight.sum() for _, _, weight in origins.iter_state_distribution(time,
                                                                             block_size=7)) == pytest.approx(1)
    earlier = model.trace_origins(first.target_ids[0], end_stage=first.target_stage)
    assert earlier.cells.stage.unique().tolist() == [first.source_stage, first.target_stage]
    with pytest.raises(ValueError, match="absent from stage"):
        model.trace_origins(["absent"])
    with pytest.raises(ValueError, match="repeated IDs"):
        model.trace_origins([terminal_ids[0]] * 2)
    with pytest.raises(ValueError, match="between the first and selected"):
        list(earlier.iter_state_distribution(2))


def test_refit_retains_configuration(tmp_path):
    from cspano import FitConfig
    from copy import deepcopy

    config = FitConfig(kernel_penalty=0.123, learning_rate=0.07, max_iterations=4)
    model = fit(snapshots(2), config=config, max_iterations=1)
    assert deepcopy(model).config == config
    model.save(tmp_path / "configured_model")
    loaded = Model.load(tmp_path / "configured_model")
    assert loaded.config == config
    assert refit(loaded, max_iterations=1).config == config


def test_stage_dynamics_cell_alignment():
    import pandas as pd
    model = fit(snapshots(2), max_iterations=1)
    interval = model.intervals[0]
    ids = np.r_[interval.source_ids, interval.target_ids]
    labels = pd.Series("state", index=ids[::-1])
    table = model.stage_dynamics(labels)
    assert table["transitions"].transition_probability.iloc[0] == pytest.approx(1)
    assert table["mass_adjustment"].mass_ratio.iloc[0] == pytest.approx(1)
    anchors = pd.Series(1, index=interval.target_ids[::-1])
    assert model.fate_scores(anchors).fate_score.eq(1).all()


def test_blank_cell_ids_rejected():
    data = snapshots(2)
    data[0].cell_id = np.array(["", *[f"cell_{i}" for i in range(7)]])
    with pytest.raises(ValueError, match="nonempty"):
        fit(data, max_iterations=1)


def test_coupling_validation_rejects_changed_connections():
    from scipy import sparse
    model = fit(snapshots(2), max_iterations=1)
    fit_result = model.intervals[0]._fit.endpoint_fit
    coupling = fit_result.coupling.toarray()
    change = 0.1 * min(coupling[0, 0], coupling[0, 1], coupling[1, 0], coupling[1, 1])
    assert change > 1e-9
    coupling[:2, :2] += change * np.array([[1, -1], [-1, 1]])
    fit_result.coupling = sparse.csr_matrix(coupling)
    with pytest.raises(ValueError, match="Coupling does not match"):
        model.validate()


def test_expression_decoder():
    model = fit(snapshots(2), max_iterations=1)
    model.coordinate_map = dict(gene_ids=np.array(["A", "B"]), loading=np.eye(2),
                                mean=np.array([0.5, 0.5]), coordinate_scale=np.array(2.0))
    x = np.array([[0.1, 0.2]])
    np.testing.assert_allclose(model.decode_expression(x, genes=["B"]), np.expm1([[0.9]]))
    means = model.mean_expression([0, 0.5], genes=["B"])
    assert means.shape == (2, 1)
