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
        m.sum() for x, v, m in loaded.iter_population(0.5, block_size=7)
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
        list(loaded.iter_population(-1))


def test_input_and_tamper_detection(tmp_path):
    demo(tmp_path / "inputs")
    manifest = tmp_path / "inputs/INPUT.json"
    _, raw, binding = load_inputs(manifest)
    assert len(raw) == 3 and binding["cells"] == 72
    content = json.loads(manifest.read_text())
    content["stages"][0]["sha256"] = "0" * 64
    manifest.write_text(json.dumps(content))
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
def test_rank_deficient_small_populations(count):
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


def test_ancestry_matches_column_conditionals_after_reload(tmp_path):
    model = fit(snapshots(3), max_iterations=1)
    model.save(tmp_path / "model")
    model = Model.load(tmp_path / "model")
    first, last = model.intervals
    terminal_ids = last.target_ids[[0, 2]]
    ancestry = model.trace_ancestry(terminal_ids)
    endpoint_mass = last.prediction[[0, 2]].sum()
    expected_middle = np.asarray(last.coupling[:, [0, 2]].sum(axis=1)).ravel() / endpoint_mass
    expected_first = first.coupling @ (expected_middle / first.prediction)

    cells = ancestry.cells
    assert ancestry.endpoint_mass == pytest.approx(endpoint_mass)
    np.testing.assert_allclose(cells.loc[cells.stage.eq(first.source_stage), "weight"], expected_first)
    np.testing.assert_allclose(cells.loc[cells.stage.eq(first.target_stage), "weight"], expected_middle)
    np.testing.assert_allclose(cells.groupby("stage").weight.sum(), 1)
    terminal = cells[cells.stage.eq(last.target_stage)]
    assert set(terminal.loc[terminal.weight.gt(0), "cell_id"]) == set(terminal_ids)
    for time in (0, .3, 1, 1.7, 2):
        assert sum(weight.sum() for _, _, weight in ancestry.iter_population(time,
                                                                             block_size=7)) == pytest.approx(1)
    earlier = model.trace_ancestry(first.target_ids[0], end_stage=first.target_stage)
    assert earlier.cells.stage.unique().tolist() == [first.source_stage, first.target_stage]
    with pytest.raises(ValueError, match="absent from stage"):
        model.trace_ancestry(["absent"])
    with pytest.raises(ValueError, match="repeated IDs"):
        model.trace_ancestry([terminal_ids[0]] * 2)
    with pytest.raises(ValueError, match="between the first and selected"):
        list(earlier.iter_population(2))
