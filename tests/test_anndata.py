import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cspano import Model, fit, prepare_anndata, refit
from cspano.cli import main


def embedding_data():
    rng = np.random.default_rng(51)
    data = ad.AnnData(
        sparse.csr_matrix(np.ones((24, 5))),
        obs=pd.DataFrame(
            {"day": np.repeat(["D2", "D0", "D1"], 8)},
            index=[f"cell_{i}" for i in range(24)],
        ),
    )
    data.obsm["X_pca"] = rng.normal(size=(24, 2)) * 0.2
    data.obsm["velocity_pca"] = np.tile([0.2, 0], (24, 1))
    return data


def test_h5ad_fit_matches_snapshot_fit(tmp_path):
    data = embedding_data()
    source = tmp_path / "cells.h5ad"
    data.write_h5ad(source)
    original_bytes = source.read_bytes()
    prepared = prepare_anndata(data, time_key="day", input_mode="embedding")
    assert prepared.stage_names == ["D0", "D1", "D2"]
    lowlevel = fit(
        prepared.snapshots, stage_names=prepared.stage_names, max_iterations=2
    )
    direct = fit(source, time_key="day", input_mode="embedding", max_iterations=2)
    for expected, actual in zip(lowlevel.intervals, direct.intervals):
        np.testing.assert_array_equal(expected.source_ids, actual.source_ids)
        np.testing.assert_allclose(
            expected.kernel.toarray(), actual.kernel.toarray(), atol=1e-12
        )
    assert source.read_bytes() == original_bytes
    assert direct.fit_metadata["input_binding"]["time_key"] == "day"
    direct.save(tmp_path / "model")
    assert Model.load(tmp_path / "model").validate()


def test_h5ad_cli(tmp_path):
    source = tmp_path / "cells.h5ad"
    embedding_data().write_h5ad(source)
    assert (
        main(
            [
                "validate-input",
                "--input",
                str(source),
                "--time-key",
                "day",
                "--input-mode",
                "embedding",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "fit",
                "--input",
                str(source),
                "--time-key",
                "day",
                "--output",
                str(tmp_path / "model"),
                "--input-mode",
                "embedding",
                "--max-iterations", "3",
            ]
        )
        == 0
    )
    assert Model.load(tmp_path / "model").validate()


def test_layers_coordinate_map_roundtrip(tmp_path):
    rng = np.random.default_rng(63)
    data = ad.AnnData(
        np.ones((32, 25)),
        obs=pd.DataFrame(
            {"time": np.repeat([0.0, 1.0], 16)}, index=[f"c{i}" for i in range(32)]
        ),
    )
    data.layers["Ms"] = sparse.csr_matrix(rng.gamma(2, 1, (32, 25)))
    data.layers["velocity"] = rng.normal(scale=0.1, size=(32, 25))
    data.var["velocity_genes"] = True
    before = data.layers["Ms"].copy()
    model = fit(data, input_mode="layers", n_pcs=6, n_kinetic=3, max_iterations=2)
    assert (before != data.layers["Ms"]).nnz == 0
    assert model.coordinate_map["loading"].shape == (25, 9)
    # Independently reproduce the original application's QR velocity projection.
    prepared = prepare_anndata(data, input_mode="layers", n_pcs=6, n_kinetic=3)
    loading = prepared.coordinate_map["loading"]
    measured = data.layers["velocity"] / (1 + data.layers["Ms"].toarray())
    orthogonal, upper = np.linalg.qr(loading, mode="reduced")
    expected = np.linalg.solve(upper, ((measured @ orthogonal) / 1.1).T).T
    expected /= float(prepared.coordinate_map["coordinate_scale"])
    np.testing.assert_allclose(
        np.vstack([s.velocity for s in prepared.snapshots]), expected, atol=1e-10
    )
    model.save(tmp_path / "model")
    restored = Model.load(tmp_path / "model")
    np.testing.assert_array_equal(
        restored.coordinate_map["loading"], model.coordinate_map["loading"]
    )
    repeated = refit(restored, max_iterations=1)
    np.testing.assert_array_equal(
        repeated.coordinate_map["loading"], model.coordinate_map["loading"]
    )
    artifact = tmp_path / "model/coordinate_map.npz"
    artifact.write_bytes(artifact.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="Coordinate-map hash mismatch"):
        Model.load(tmp_path / "model")


def test_stage_mapping_and_sample_weights():
    data = embedding_data()
    data.obs["day"] = np.repeat(["late", "early", "middle"], 8)
    data.obs["sample"] = np.tile(["a"] * 2 + ["b"] * 6, 3)
    prepared = prepare_anndata(
        data,
        time_key="day",
        time_mapping={"early": 0, "middle": 1, "late": 2},
        input_mode="embedding",
        sample_key="sample",
    )
    assert prepared.stage_names == ["early", "middle", "late"]
    for stage in prepared.snapshots:
        assert stage.weight[:2].sum() == pytest.approx(0.5)
        assert stage.weight[2:].sum() == pytest.approx(0.5)
    del data.obsm["velocity_pca"]
    with pytest.raises(ValueError, match="Provide both"):
        prepare_anndata(
            data,
            time_key="day",
            input_mode="embedding",
            time_mapping={"early": 0, "middle": 1, "late": 2},
        )


def test_negative_day_and_explicit_layers():
    data = embedding_data()
    data.obs["day"] = np.repeat(["D1", "D-1", "D0"], 8)
    assert [
        s.time
        for s in prepare_anndata(data, time_key="day", input_mode="embedding").snapshots
    ] == [
        -1.0,
        0.0,
        1.0,
    ]
    del data.obsm["velocity_pca"]
    rng = np.random.default_rng(74)
    data.layers["Ms"] = rng.gamma(2, 1, size=data.shape)
    data.layers["velocity"] = rng.normal(size=data.shape)
    prepared = prepare_anndata(
        data, time_key="day", input_mode="layers", n_pcs=2, n_kinetic=1
    )
    assert prepared.metadata["input_mode"] == "layers"


def test_splicing_preprocessing():
    pytest.importorskip("scvelo")
    rng = np.random.default_rng(145)
    spliced = rng.poisson(8, size=(64, 120)).astype(np.float32)
    unspliced = rng.poisson(2 + spliced * 0.3).astype(np.float32)
    data = ad.AnnData(
        sparse.csr_matrix(spliced),
        obs=pd.DataFrame(
            {"time": np.repeat([0.0, 1.0], 32)}, index=[f"raw_{i}" for i in range(64)]
        ),
    )
    data.layers["spliced"] = sparse.csr_matrix(spliced)
    data.layers["unspliced"] = sparse.csr_matrix(unspliced)
    data.obsm["X_pca"] = np.full((64, 2), np.nan)
    data.obsm["velocity_pca"] = np.full((64, 2), np.nan)
    data.layers["velocity"] = np.full(data.shape, np.nan)
    prepared = prepare_anndata(data, tf_network="unused.tsv", n_pcs=5, n_kinetic=2)
    assert len(prepared.snapshots) == 2
    assert prepared.metadata["requested_input_mode"] == "auto"
    assert prepared.metadata["velocity_estimator"] == "scVelo"
    assert all(np.isfinite(stage.velocity).all() for stage in prepared.snapshots)
    assert np.isnan(data.layers["velocity"]).all()
