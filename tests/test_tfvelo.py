import importlib.util
import os
import anndata as ad
import numpy as np
import pandas as pd
import pytest

from cspano import fit, prepare_anndata, Model


def test_native_tfvelo_result_scaling():
    rng = np.random.default_rng(12)
    data = ad.AnnData(
        np.ones((48, 6)),
        obs=pd.DataFrame(
            {"time": np.repeat([0.0, 1.0], 24)}, index=[f"c{i}" for i in range(48)]
        ),
    )
    data.layers["M_total"] = rng.gamma(2, 1, data.shape)
    data.layers["velo_hat"] = rng.normal(scale=0.1, size=data.shape)
    data.var["fit_scaling_y"] = [2.0, 3.0, 4.0, np.nan, np.nan, np.nan]
    prepared = prepare_anndata(data, input_mode="layers", n_pcs=2, n_kinetic=0)
    assert prepared.metadata["tfvelo"]["source"] == "existing_TFvelo_result"
    assert "velocity" not in data.layers
    assert prepared.coordinate_map["velocity_gene_mask"].sum() == 3
    moments = data.layers["M_total"]
    loading = prepared.coordinate_map["loading"][:3]
    measured = (data.layers["velo_hat"][:, :3] / np.array([2.0, 3.0, 4.0])) / (
        1 + moments[:, :3]
    )
    expected = np.linalg.lstsq(loading, (measured / 1.1).T, rcond=None)[0].T
    expected /= float(prepared.coordinate_map["coordinate_scale"])
    np.testing.assert_allclose(
        np.vstack([s.velocity for s in prepared.snapshots]), expected
    )
    assert all(np.isfinite(stage.velocity).all() for stage in prepared.snapshots)


def test_tfvelo_requires_network():
    data = ad.AnnData(
        np.ones((48, 6)),
        obs=pd.DataFrame(
            {"time": np.repeat([0.0, 1.0], 24)}, index=[f"c{i}" for i in range(48)]
        ),
    )
    with pytest.raises(ValueError, match="tf_network"):
        prepare_anndata(data)


@pytest.mark.parametrize("present_layers", [[], ["spliced"], ["unspliced"]])
def test_auto_selects_tfvelo_without_both_splicing_layers(monkeypatch, present_layers):
    import json
    import cspano.tfvelo as backend

    rng = np.random.default_rng(91)
    data = ad.AnnData(
        np.ones((48, 6)),
        obs=pd.DataFrame(
            {"time": np.repeat([0.0, 1.0], 24)}, index=[f"c{i}" for i in range(48)]
        ),
    )
    data.obsm["X_pca"] = np.full((48, 2), np.nan)
    data.obsm["velocity_pca"] = np.full((48, 2), np.nan)
    data.layers["Ms"] = np.ones(data.shape)
    data.layers["velocity"] = np.full(data.shape, np.nan)
    for layer in present_layers:
        data.layers[layer] = np.ones(data.shape)
    calls = []

    def estimator(adata, **options):
        calls.append(options)
        result = adata.copy()
        result.layers["M_total"] = rng.gamma(2, 1, data.shape)
        result.layers["velocity"] = rng.normal(scale=0.1, size=data.shape)
        result.var["velocity_genes"] = True
        result.uns["cspano_tfvelo"] = dict(
            targets=["G0"],
            parameters=json.dumps({}),
            resource_sha256="test",
            source_sha256="test",
        )
        return result

    monkeypatch.setattr(backend, "estimate_tfvelo", estimator)
    prepared = prepare_anndata(data, n_pcs=2, n_kinetic=0)
    assert len(calls) == 1
    assert calls[0]["network"] is None
    assert prepared.metadata["requested_input_mode"] == "auto"
    assert prepared.metadata["input_mode"] == "tfvelo"
    assert prepared.metadata["velocity_estimator"] == "TFvelo"


def test_native_tfvelo_fit(tmp_path):
    source = os.environ.get("CSPANO_TFVELO_SOURCE")
    if source is None and importlib.util.find_spec("TFvelo") is None:
        pytest.skip("Native TFvelo source is an optional dependency")
    theta = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    x = np.column_stack(
        [
            3 + 2 * np.sin(theta),
            3 + 2 * np.cos(theta),
            3 + 1.5 * np.sin(theta - 0.4),
            3 + 1.5 * np.cos(theta - 0.4),
        ]
    )
    data = ad.AnnData(
        x,
        obs=pd.DataFrame(
            {"time": np.repeat([0.0, 1.0], 48)}, index=[f"c{i}" for i in range(96)]
        ),
        var=pd.DataFrame(index=["TF1", "TF2", "G1", "G2"]),
    )
    network = tmp_path / "network.tsv"
    network.write_text("TF\ttarget\nTF1\tG1\nTF2\tG1\nTF1\tG2\nTF2\tG2\n", encoding="utf-8")
    data.write_h5ad(tmp_path / "input.h5ad")
    model = fit(
        tmp_path / "input.h5ad",
        tf_network=network,
        tf_source=source,
        tf_max_iter=1,
        tf_time_points=50,
        tf_max_targets=2,
        n_pcs=2,
        n_kinetic=0,
        max_iterations=1,
    )
    assert model.validate()
    assert model.fit_metadata["input_binding"]["input_mode"] == "tfvelo"
    assert model.coordinate_map["velocity_gene_mask"].sum() == 2
    model.save(tmp_path / "model")
    assert Model.load(tmp_path / "model").validate()
