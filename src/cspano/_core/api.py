"""Fitted intervals, distribution validation and downstream readouts."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._fit import JointConfig, PathIntervalFit, distribution_fields
from ._paths import PathConfig
from ._lineage import IntervalOperator, chain_readout
from ._chain import forward_distribution

@dataclass(frozen=True)
class StageInterval:
    source_stage: str
    target_stage: str
    source_time: float
    target_time: float
    source_ids: np.ndarray
    target_ids: np.ndarray
    _fit: PathIntervalFit

    @property
    def T(self):
        """Row-normalized transition allocation from source to target cells."""
        return self.kernel

    @property
    def M(self):
        """Centered target-state relative mass adjustment on the log scale."""
        return self.delta_g

    @property
    def C(self):
        """Normalized descendant mass connecting source and target cells."""
        return self.coupling

    @property
    def kernel(self):
        return self._fit.kernel

    @property
    def coupling(self):
        return self._fit.coupling

    @property
    def delta_g(self):
        return self._fit.delta_g

    @property
    def source_weight(self):
        return self._fit.source_weight

    @property
    def prediction(self):
        return self._fit.prediction

    @property
    def diagnostics(self):
        return self._fit.diagnostics

    def state_distribution(self, fraction):
        """Return reconstructed molecular coordinates and normalized weights at an interval fraction."""
        return self._fit.bridge(fraction)

    def fields_at(self, query, *, fraction, bandwidth):
        """Density, local mixture velocity and effective centered reaction."""
        return distribution_fields(self._fit, query, fraction, bandwidth=bandwidth)

    def g_rate_at(self, query, *, fraction, bandwidth):
        return self.fields_at(query, fraction=fraction, bandwidth=bandwidth)["relative_reaction"]

    def operator(self):
        return IntervalOperator(self.source_stage, self.target_stage, self.source_ids,
            self.target_ids, self.source_weight.copy(), self.coupling)


@dataclass
class StateDynamicsModel:
    intervals: list[StageInterval]
    trace: list[dict]
    joint_config: JointConfig
    path_config: PathConfig

    def validate(self):
        if not self.intervals:
            raise ValueError("At least one fitted interval required")
        for interval in self.intervals:
            f = interval._fit
            if interval.target_time <= interval.source_time:
                raise ValueError("Nonpositive interval duration")
            np.testing.assert_allclose(f.delta_time, interval.target_time-interval.source_time, atol=1e-12)
            if (not np.isfinite(f.kernel.data).all() or np.any(f.kernel.data < 0)
                    or not np.isfinite(f.source_weight).all()):
                raise ValueError("Invalid transition allocation or source mass")
            np.testing.assert_allclose(np.asarray(f.kernel.sum(axis=1)).ravel(), 1, atol=1e-10)
            np.testing.assert_allclose(np.asarray(f.coupling.sum(axis=0)).ravel(), f.prediction, atol=1e-10)
            if (not np.isfinite(f.delta_g).all() or not np.isfinite(f.coupling.data).all()
                    or np.any(f.coupling.data < 0) or np.any(f.source_weight <= 0)):
                raise ValueError("Invalid fitted mass or reaction")
            transported = np.asarray(f.source_weight @ f.kernel).ravel()
            np.testing.assert_allclose([f.coupling.sum(), transported @ f.delta_g], [1, 0], atol=1e-10)
            for fraction, ids, expected in [(0, f.paths.row, f.source_weight), (1, f.paths.col, f.prediction)]:
                mass = self._endpoint_mass(f, fraction)
                np.testing.assert_allclose(np.bincount(ids, weights=mass, minlength=len(expected)), expected, atol=1e-10)
            from scipy import sparse
            expected_coupling = sparse.csr_matrix(
                (mass, (f.paths.row, f.paths.col)), shape=f.kernel.shape
            )
            difference = (f.coupling - expected_coupling).tocoo()
            if difference.nnz and np.max(np.abs(difference.data)) > 1e-10:
                raise ValueError("Coupling does not match the fitted transition and mass adjustment terms")
            interval.operator()
        for left, right in zip(self.intervals[:-1], self.intervals[1:]):
            if (left.target_stage != right.source_stage or left.target_time != right.source_time
                    or not np.array_equal(left.target_ids, right.source_ids)):
                raise ValueError("Intervals do not form one aligned time chain")
            np.testing.assert_array_equal(left._fit.target, right._fit.source)
            np.testing.assert_allclose(left.prediction, right.source_weight, atol=1e-10)
        if not np.all(np.diff([r["objective"] for r in self.trace]) <= 1e-12):
            raise ValueError("Recorded objective increased")
        return True

    def _endpoint_mass(self, fit, fraction):
        row, col = fit.paths.row, fit.paths.col
        probability = np.asarray(fit.kernel[row, col]).ravel()
        log_weight = np.log(fit.source_weight[row]) + np.log(probability) + fraction * fit.delta_g[col]
        weight = np.exp(log_weight - log_weight.max())
        weight /= weight.sum()
        for start, stop, position, tangent in fit.paths.iter_state_blocks(fraction, fit.delta_time):
            expected = fit.source[row[start:stop]] if fraction == 0 else fit.target[col[start:stop]]
            np.testing.assert_allclose(position, expected, rtol=1e-12, atol=1e-12)
            if not np.isfinite(tangent).all():
                raise ValueError('Nonfinite implicit path tangent')
        return weight

    def forward_distribution(self, initial_weight=None):
        return forward_distribution([i.operator() for i in self.intervals], initial_weight)

    def _map_terminal_labels(self, labels):
        """Post-fit endpoint mapping; labels 1/0/-1 mean selected/alternative/unknown."""
        return chain_readout([i.operator() for i in self.intervals], labels, mode="relative_descendants")

    def _aggregate_transitions(self, labels):
        """Aggregate after fitting; all nonzero edges retained, no pruning."""
        if len(labels) != len(self.intervals)+1:
            raise ValueError("One annotation vector per observed snapshot required")
        labels = [np.asarray(x, dtype=str) for x in labels]
        expected = [len(self.intervals[0].source_ids), *[len(i.target_ids) for i in self.intervals]]
        if any(x.shape != (n,) for x, n in zip(labels, expected)):
            raise ValueError("Annotations must align with snapshot cell order")
        rows = []
        for k, interval in enumerate(self.intervals):
            f = interval._fit
            edges = f.coupling.tocoo()
            r, c = edges.row, edges.col
            route = np.asarray(f.kernel[r, c]).ravel()*f.source_weight[r]
            table = pd.DataFrame(dict(source_label=labels[k][r], target_label=labels[k+1][c],
                coupled_mass=edges.data, allocated_mass=route))
            grouped = table.groupby(["source_label", "target_label"], sort=True)[["coupled_mass", "allocated_mass"]].sum().reset_index()
            total = grouped.groupby("source_label").coupled_mass.transform("sum")
            grouped["descendant_fraction"] = grouped.coupled_mass / total
            occupancy = {name: float(f.source_weight[labels[k] == name].sum()) for name in np.unique(labels[k])}
            grouped["source_mass"] = grouped.source_label.map(occupancy)
            grouped["transition_probability"] = grouped.allocated_mass / grouped.source_mass
            grouped["source_stage"], grouped["target_stage"] = interval.source_stage, interval.target_stage
            grouped["source_time"], grouped["target_time"] = interval.source_time, interval.target_time
            rows.append(grouped)
        return pd.concat(rows, ignore_index=True)


    def support_report(self):
        rows = []
        for k, interval in enumerate(self.intervals):
            values = interval.diagnostics.get('forecast_support', {})
            ids = interval.source_ids
            fallback = values.get('target_mass_only_prior', [None] * len(ids))
            distance = values.get('nearest_target_distance', [np.nan] * len(ids))
            retained = values.get('retained_full_prior_mass', [np.nan] * len(ids))
            entropy = values.get('conditional_prior_entropy', [np.nan] * len(ids))
            outdegree = interval.diagnostics.get('source_outdegree', [None] * len(ids))
            for j, cell_id in enumerate(ids):
                rows.append(dict(interval=k, source_stage=interval.source_stage,
                                 source_id=str(cell_id), target_mass_only_prior=fallback[j],
                                 nearest_target_distance=distance[j],
                                 retained_full_prior_mass=retained[j],
                                 discarded_full_prior_mass=1-retained[j],
                                 conditional_prior_entropy=entropy[j],
                                 candidate_outdegree=outdegree[j],
                                 endpoint_support_mode=interval.diagnostics.get('endpoint_support_mode', 'dense'),
                                 support_diagnostic_available=bool(values)))
        return pd.DataFrame(rows)

    def target_support_report(self):
        rows = []
        for k, interval in enumerate(self.intervals):
            degrees = interval.diagnostics.get('target_indegree', [None] * len(interval.target_ids))
            for j, cell_id in enumerate(interval.target_ids):
                rows.append(dict(interval=k, target_stage=interval.target_stage,
                                 target_id=str(cell_id), candidate_indegree=degrees[j],
                                 prediction_mass=float(interval.prediction[j]),
                                 ))
        return pd.DataFrame(rows)
