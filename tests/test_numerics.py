from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

import cspano as cp
from cspano.anndata import _molecular_coordinates
from cspano._core._fit import _canonical_snapshots


torch.set_num_threads(1)


def snapshots():
    a = np.array([[0., 0.], [.1, .2], [.2, -.1]])
    b = np.array([[.25, .05], [.45, .2], [.6, -.05]])
    return [cp.Snapshot(x, np.tile([.3, .05], (3, 1)), np.ones(3),
                        np.ones(3), float(i)) for i, x in enumerate([a, b])]


def test_fitted_reference():
    """Fixed small-system reference with three optimization steps per start."""
    model = cp.fit(snapshots(), max_iterations=3)
    interval = model.intervals[0]
    expected_t = [[.3942614871340245, .3195810464604538, .2861574664055216],
                  [.30057566334496066, .438443904712632, .2609804319424072],
                  [.25310203583314905, .27501569799183034, .4718822661750207]]
    expected_m = [.08459875564676804, -.03713741992927952, -.04104924775295879]
    expected_c = [[.1427824422177612, .10247126924230708, .09139602289581893],
                  [.10885396794799797, .1405837545907657, .08335471316819261],
                  [.091661316121043, .08818172400054741, .15071478981556613]]
    np.testing.assert_allclose(interval.T.toarray(), expected_t, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(interval.M, expected_m, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(interval.C.toarray(), expected_c, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(interval.prediction, np.sum(expected_c, axis=0), rtol=1e-5, atol=1e-7)
    assert model.trace[-1]['objective'] == pytest.approx(.00035579099429203286, rel=1e-5, abs=1e-8)


def test_default_support_matches_explicit():
    support = cp.SupportConfig()
    assert support.mode == 'mass_controlled' and support.reverse_neighbors == 64
    assert cp.SupportConfig(mode='sparse').reverse_neighbors == 4
    implicit = cp.fit(snapshots(), max_iterations=1)
    explicit = cp.fit(snapshots(), support_config=support, max_iterations=1)
    np.testing.assert_array_equal(implicit.intervals[0].T.toarray(), explicit.intervals[0].T.toarray())
    assert implicit.intervals[0].diagnostics['support_config'] == explicit.intervals[0].diagnostics['support_config']


@pytest.mark.parametrize('missing', [None, np.nan, pd.NA, pd.NaT])
def test_missing_cell_id(missing):
    stages = snapshots()
    stages[0].cell_id = [missing, 'b', 'c']
    with pytest.raises(ValueError, match='missing values'):
        _canonical_snapshots(stages)


def test_cell_id_string_conversion():
    stages = snapshots()
    stages[0].cell_id = [1, '1', 'c']
    with pytest.raises(ValueError, match='Unique nonempty'):
        _canonical_snapshots(stages)
    stages[0].cell_id = ['None', 'nan', 'c']
    assert _canonical_snapshots(stages)[0].cell_id.tolist() == ['None', 'nan', 'c']


@pytest.mark.parametrize('rank, amplitude, expected', [(0, 1., 0), (1, 1., 1), (2, 1., 2), (1, 1e-13, 0)])
def test_velocity_rank(rank, amplitude, expected):
    rng = np.random.default_rng(12)
    expression = rng.gamma(2, 1, (30, 8))
    measured = amplitude * (rng.normal(size=(30, rank)) @ rng.normal(size=(rank, 8)))
    data = SimpleNamespace(X=expression, layers={'velocity': measured * (1 + expression)},
                           var=pd.DataFrame(index=[f'g{i}' for i in range(8)]),
                           var_names=pd.Index([f'g{i}' for i in range(8)]), n_obs=30, n_vars=8)
    position, velocity, confidence, mapping = _molecular_coordinates(data, 'X', 'velocity', 2, 4)
    assert position.shape == velocity.shape == (30, 2 + expected)
    assert np.isfinite(velocity).all()
    if expected == 0:
        assert not confidence.any()
    loading = mapping['loading']
    np.testing.assert_allclose(loading.T @ loading, np.eye(2 + expected), atol=1e-6)


def test_velocity_directions_already_in_expression_basis():
    rng = np.random.default_rng(72)
    expression = rng.gamma(2, 1, (30, 8))
    data = SimpleNamespace(X=expression, layers={'velocity': np.zeros_like(expression)},
                           var=pd.DataFrame(index=[f'g{i}' for i in range(8)]),
                           var_names=pd.Index([f'g{i}' for i in range(8)]), n_obs=30, n_vars=8)
    _, _, _, mapping = _molecular_coordinates(data, 'X', 'velocity', 2, 0)
    measured = rng.normal(size=(30, 2)) @ mapping['loading'].T
    data.layers['velocity'] = measured * (1 + expression)
    position, _, _, _ = _molecular_coordinates(data, 'X', 'velocity', 2, 4)
    assert position.shape == (30, 2)


def test_expression_pseudoinverse():
    model = cp.fit(snapshots(), max_iterations=1)
    loading = np.array([[2., 1.], [0., 1.], [1., 1.]])
    model.coordinate_map = dict(gene_ids=np.array(['A', 'B', 'C']), loading=loading,
                                mean=np.array([.4, .5, .6]), coordinate_scale=np.array(2.))
    x = np.array([[.1, .2], [.3, -.1]])
    expected = 2 * x @ np.linalg.pinv(loading) + model.coordinate_map['mean']
    np.testing.assert_allclose(model.decode_expression(x, log_scale=True), expected)
    np.testing.assert_allclose(model.decode_expression(x, genes=['C', 'A']), np.expm1(expected[:, [2, 0]]))
    assert not np.allclose(expected, 2*x @ loading.T + model.coordinate_map['mean'])
    positions, _, mass = next(model.iter_state_distribution(.5, block_size=100))
    reconstructed = 2 * positions @ np.linalg.pinv(loading) + model.coordinate_map['mean']
    np.testing.assert_allclose(model.mean_expression([.5], genes=['C', 'A'], block_size=2).to_numpy()[0],
                               mass @ np.expm1(reconstructed[:, [2, 0]]))


def test_refit_iteration_limit(tmp_path):
    model = cp.fit(snapshots(), max_iterations=2)
    model.save(tmp_path / 'model')
    loaded = cp.Model.load(tmp_path / 'model')
    repeated = cp.refit(loaded)
    assert repeated.fit_metadata['max_iterations_per_start'] == 2
    assert all(s['iterations'] <= 2 for s in repeated.fit_metadata['starts'])
    changed = cp.refit(loaded, max_iterations=1)
    assert changed.fit_metadata['max_iterations_per_start'] == 1
    from cspano.cli import main
    assert main(['refit', '--model', str(tmp_path / 'model'), '--output', str(tmp_path / 'refit')]) == 0
    assert cp.Model.load(tmp_path / 'refit').fit_metadata['max_iterations_per_start'] == 2


def test_refit_explicit_none(monkeypatch):
    import importlib
    fitting = importlib.import_module('cspano.fit')
    model = cp.fit(snapshots(), max_iterations=1)
    original = fitting._fit_intervals
    def intercept(intervals, config, path_config, device, corrected_prior, max_iterations, progress):
        assert max_iterations is None
        return original(intervals, config, path_config, device, corrected_prior, 1, progress)
    monkeypatch.setattr(fitting, '_fit_intervals', intercept)
    cp.refit(model, max_iterations=None)
