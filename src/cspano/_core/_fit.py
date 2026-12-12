"""Snapshots, interval results and numerical helpers for distribution fitting."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from ._numerics import IntervalFit, graph_edges, normalize_weights
from ._paths import PathLibrary


@dataclass(frozen=True)
class JointConfig:
    n_g_basis: int = 16
    kernel_penalty: float = .01
    g_magnitude_penalty: float = .10
    g_smoothness_penalty: float = .05
    local_direction_penalty: float = .05
    prior_log_cost_scale: float = 4.0
    boundary_penalty: float = .02
    max_iterations: int = 400
    learning_rate: float = .15
    direction_features: int = 8
    feature_seed: int = 20261012

    def validate(self):
        for name in ["n_g_basis", "direction_features"]:
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ["max_iterations"]:
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ["kernel_penalty", "g_magnitude_penalty", "g_smoothness_penalty",
                     "local_direction_penalty", "boundary_penalty"]:
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite/nonnegative")
        if (not np.isfinite(self.learning_rate) or self.learning_rate <= 0
                or not np.isfinite(self.prior_log_cost_scale) or self.prior_log_cost_scale <= 0):
            raise ValueError("Learning rate and prior cost scale must be finite/positive")


@dataclass
class Snapshot:
    position: np.ndarray
    velocity: np.ndarray
    weight: np.ndarray
    confidence: np.ndarray
    time: float
    cell_id: np.ndarray | None = None


@dataclass
class PathIntervalFit:
    endpoint_fit: IntervalFit
    paths: PathLibrary

    def __getattr__(self, key):
        return getattr(object.__getattribute__(self, "endpoint_fit"), key)

    def path_state(self, fraction):
        position, velocity = self.paths.state(fraction, self.delta_time)
        row, col = self.paths.row, self.paths.col
        probability = np.asarray(self.kernel[row, col]).ravel()
        log_weight = np.log(self.source_weight[row]) + np.log(probability) + fraction * self.delta_g[col]
        weight = np.exp(log_weight - log_weight.max())
        weight /= weight.sum()
        return position, velocity, weight, self.delta_g[col] / self.delta_time

    def bridge(self, fraction):
        x, _, w, _ = self.path_state(fraction)
        return x, w

    def local_mean_velocity(self, *, arrival=False):
        _, velocity = self.paths.state(1. if arrival else 0., self.delta_time)
        r, c = self.paths.row, self.paths.col
        if arrival:
            mass = np.asarray(self.coupling[r, c]).ravel()
            norm = np.asarray(self.coupling.sum(axis=0)).ravel()
            result = np.zeros_like(self.target)
            np.add.at(result, c, velocity * mass[:, None])
        else:
            mass = np.asarray(self.kernel[r, c]).ravel()
            norm = np.ones(len(self.source))
            result = np.zeros_like(self.source)
            np.add.at(result, r, velocity * mass[:, None])
        return result / norm[:, None]


def _canonical_snapshots(snapshots):
    snapshots = list(snapshots)
    if len(snapshots) < 2:
        raise ValueError('At least two snapshots required')
    canonical = []
    dimension = None
    for k, item in enumerate(snapshots):
        x = np.array(item.position, dtype=float, copy=True)
        v = np.array(item.velocity, dtype=float, copy=True)
        c = np.array(item.confidence, dtype=float, copy=True)
        if (x.ndim != 2 or not len(x) or not x.shape[1] or v.shape != x.shape
                or not np.isfinite(x).all() or not np.isfinite(v).all()
                or c.shape != (len(x),) or not np.isfinite(c).all()
                or np.any((c < 0) | (c > 1)) or not np.isfinite(item.time)):
            raise ValueError('Finite compatible expression, derivative, confidence and time required')
        if dimension is None:
            dimension = x.shape[1]
        if x.shape[1] != dimension:
            raise ValueError('All snapshots must use the same molecular coordinates')
        if item.cell_id is None:
            ids = np.array([f'{k}:{j}' for j in range(len(x))])
        else:
            raw_ids = np.asarray(item.cell_id, dtype=object)
            if raw_ids.shape != (len(x),) or pd.isna(raw_ids).any():
                raise ValueError("Unique nonempty cell IDs without missing values must match each snapshot")
            ids = raw_ids.astype(str)
        if (ids.shape != (len(x),) or len(np.unique(ids)) != len(x)
                or np.any(np.char.strip(ids) == "")):
            raise ValueError("Unique nonempty cell IDs must match each snapshot")
        canonical.append(Snapshot(x, v, normalize_weights(item.weight, len(x)).copy(),
                                  c, float(item.time), ids))
    if np.any(np.diff([s.time for s in canonical]) <= 0):
        raise ValueError('Collection times must strictly increase')
    return canonical


def _smoothing(points):
    r, c, w = graph_edges(points)
    matrix = sparse.csr_matrix((w, (r, c)), shape=(len(points), len(points))) + sparse.eye(len(points)) / max(len(points), 1)
    return sparse.diags(1 / np.asarray(matrix.sum(axis=1)).ravel()) @ matrix


def distribution_fields(fit, query, fraction, *, bandwidth, chunk=32):
    query = np.asarray(query, dtype=float)
    if (query.ndim != 2 or query.shape[1] != fit.source.shape[1] or not np.isfinite(query).all()
            or not np.isfinite(bandwidth) or bandwidth <= 0 or not isinstance(chunk, int) or chunk < 1):
        raise ValueError("Finite query, matching dimensions and positive bandwidth/chunk required")
    x, u, w, rate = fit.path_state(fraction)
    h2 = bandwidth**2
    norm = np.exp(-.5 * query.shape[1] * np.log(2*np.pi*h2))
    if not np.isfinite(norm) or norm <= 0:
        raise FloatingPointError("Kernel normalization is not representable")
    rho, flux, reaction, divergence = np.zeros(len(query)), np.zeros_like(query), np.zeros(len(query)), np.zeros(len(query))
    for begin in range(0, len(query), chunk):
        qq = query[begin:begin+chunk]
        for start in range(0, len(x), 2048):
            xx, uu, ww, rr = x[start:start+2048], u[start:start+2048], w[start:start+2048], rate[start:start+2048]
            displacement = qq[:, None, :] - xx[None, :, :]
            phi = norm * np.exp(-.5*np.sum(displacement*displacement, axis=2)/h2) * ww
            rho[begin:begin+len(qq)] += phi.sum(axis=1)
            flux[begin:begin+len(qq)] += phi @ uu
            reaction[begin:begin+len(qq)] += phi @ rr
            divergence[begin:begin+len(qq)] += np.sum(phi * (-np.sum(displacement*uu[None, :, :], axis=2)/h2), axis=1)
    supported = rho > np.finfo(float).tiny
    velocity, g = np.full_like(query, np.nan), np.full(len(query), np.nan)
    velocity[supported] = flux[supported] / rho[supported, None]
    g[supported] = reaction[supported] / rho[supported] - w @ rate
    return dict(density=rho, velocity=velocity, relative_reaction=g, flux_divergence=divergence, supported=supported)
