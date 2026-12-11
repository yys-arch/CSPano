"""Weights, smoothing bases and fitted interval arrays."""
from __future__ import annotations


from dataclasses import asdict, dataclass, field


from typing import Any


import numpy as np


import torch


from scipy import sparse


from sklearn.neighbors import NearestNeighbors


@dataclass(frozen=True)
class FitConfig:
    n_neighbors: int = 64
    reverse_neighbors: int = 4
    n_g_basis: int = 16
    direction_weight: float = 1.0
    temporal_weight: float = 2.0
    kernel_penalty: float = 0.01
    g_magnitude_penalty: float = 0.10
    g_smoothness_penalty: float = 0.05
    max_iterations: int = 400
    learning_rate: float = 0.15
    convergence_tolerance: float = 1e-9
    max_backtracks: int = 14
    prior_cost_cap: float = 40.0
    reference_time: float = 1.0
    net_direction_weight: float = 1.0
    backward_flux_weight: float = 0.2
    field_smoothness_weight: float = 0.02
    direction_norm_floor: float = 0.02
    impute_missing_direction: bool = True

    def validate(self) -> None:
        for name in ["n_neighbors", "reverse_neighbors", "n_g_basis"]:
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        for name in ["max_iterations", "max_backtracks"]:
            value = getattr(self, name)
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer.")
        for name in ["direction_weight", "temporal_weight", "kernel_penalty",
                     "g_magnitude_penalty", "g_smoothness_penalty", "convergence_tolerance",
                     "net_direction_weight", "backward_flux_weight", "field_smoothness_weight"]:
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        for name in ["learning_rate", "prior_cost_cap", "reference_time", "direction_norm_floor"]:
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive.")


def normalize_weights(weights: np.ndarray, n: int) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (n,) or not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("Particle weights must be finite, positive and match the population.")
    weights = weights / weights.max()
    return weights / weights.sum()


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    p, q = p / p.sum(), q / q.sum()
    mid = (p + q) / 2
    return float(0.5 * np.sum(p * np.log(np.maximum(p, 1e-300) / np.maximum(mid, 1e-300)))
                 + 0.5 * np.sum(q * np.log(np.maximum(q, 1e-300) / np.maximum(mid, 1e-300))))


@dataclass
class SmoothBasis:
    centers: np.ndarray
    bandwidth: float

    def evaluate(self, points: np.ndarray) -> np.ndarray:
        distance2 = np.sum((np.asarray(points)[:, None, :] - self.centers[None, :, :]) ** 2, axis=2)
        return np.exp(-distance2 / (2 * self.bandwidth**2))


def make_basis(points: np.ndarray, n_basis: int) -> SmoothBasis:
    count = min(max(1, n_basis), len(points))
    first = int(np.argmin(np.sum((points - points.mean(axis=0)) ** 2, axis=1)))
    chosen = [first]
    closest = np.sum((points - points[first]) ** 2, axis=1)
    for _ in range(count - 1):
        index = int(np.argmax(closest))
        chosen.append(index)
        closest = np.minimum(closest, np.sum((points - points[index]) ** 2, axis=1))
    centers = points[chosen]
    if len(centers) > 1:
        distances = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
        distances[distances == 0] = np.inf
        bandwidth = float(np.median(distances.min(axis=1)))
    else:
        bandwidth = float(np.std(points, axis=0).mean())
    if not np.isfinite(bandwidth):
        bandwidth = 1e-3
    return SmoothBasis(centers, max(bandwidth, 1e-3))


def graph_edges(points: np.ndarray, k: int = 12):
    if len(points) < 2:
        return np.empty(0, dtype=int), np.empty(0, dtype=int), np.empty(0)
    distances, indices = NearestNeighbors(n_neighbors=min(k + 1, len(points))).fit(points).kneighbors(points)
    row = np.repeat(np.arange(len(points)), indices.shape[1] - 1)
    col = indices[:, 1:].ravel()
    scale = max(float(np.median(distances[:, 1:])), 1e-8)
    weights = np.exp(-0.5 * (distances[:, 1:].ravel() / scale) ** 2)
    return row, col, weights / max(weights.sum(), 1e-300)


def sparse_log_softmax(logits: torch.Tensor, row: torch.Tensor, n_rows: int) -> torch.Tensor:
    maxima = torch.full((n_rows,), -torch.inf, dtype=logits.dtype)
    maxima.scatter_reduce_(0, row, logits, reduce="amax", include_self=True)
    numerator = torch.exp(logits - maxima[row])
    denominator = torch.zeros(n_rows, dtype=logits.dtype).index_add(0, row, numerator)
    return logits - maxima[row] - torch.log(denominator[row])


def direction_evidence(source, velocity, confidence, impute=True):
    """Keep observed directions; impute only missing, locally concordant ones.

    This uses the source snapshot alone, not targets, fate labels or truth.
    Imputed directions have reduced confidence and cannot provide speed units.
    """
    norm = np.linalg.norm(velocity, axis=1)
    observed = (norm > 1e-10) & (confidence > 0)
    direction = velocity / np.maximum(norm[:, None], 1e-10)
    output_confidence = confidence.copy()
    output_confidence[~observed] = 0
    imputed = np.zeros(len(source), dtype=bool)
    if impute and np.any(observed) and len(source) > 1:
        distance, index = NearestNeighbors(n_neighbors=min(17, len(source))).fit(source).kneighbors(source)
        distance, index = distance[:, 1:], index[:, 1:]
        width = max(float(np.median(distance)), 1e-8)
        local_weight = np.exp(-0.5 * (distance / width)**2) * output_confidence[index]
        total = local_weight.sum(axis=1)
        consensus = np.sum(local_weight[:, :, None] * direction[index], axis=1) / np.maximum(total[:, None], 1e-12)
        concordance = np.linalg.norm(consensus, axis=1)
        count = observed[index].sum(axis=1)
        imputed = (~observed) & (count >= 4) & (concordance >= 0.8) & (total > 1e-8)
        direction[imputed] = consensus[imputed] / concordance[imputed, None]
        output_confidence[imputed] = np.minimum(0.4, 0.5 * total[imputed] / index.shape[1] * concordance[imputed])
    return direction, output_confidence, observed, imputed


@dataclass
class IntervalFit:
    source: np.ndarray
    target: np.ndarray
    source_weight: np.ndarray
    target_weight: np.ndarray
    delta_time: float
    kernel: sparse.csr_matrix
    prior_kernel: sparse.csr_matrix
    delta_g: np.ndarray
    g_coefficients: np.ndarray
    g_offset: float
    basis: SmoothBasis
    coupling: sparse.csr_matrix
    prediction: np.ndarray
    trace: list[dict[str, Any]]
    audit: dict[str, Any]
    config: FitConfig = field(repr=False)

    @property
    def descendant_kernel(self) -> sparse.csr_matrix:
        total = np.asarray(self.coupling.sum(axis=1)).ravel()
        return sparse.diags(1 / total) @ self.coupling

    @property
    def mean_velocity(self) -> np.ndarray:
        return (self.kernel @ self.target - self.source) / self.delta_time

    @property
    def descendant_mean_velocity(self) -> np.ndarray:
        return (self.descendant_kernel @ self.target - self.source) / self.delta_time

    @property
    def velocity_covariance_diagonal(self) -> np.ndarray:
        mean_destination = self.kernel @ self.target
        second = self.kernel @ (self.target**2)
        return np.maximum(second - mean_destination**2, 0) / self.delta_time**2

    def g_rate_at(self, query: np.ndarray) -> np.ndarray:
        return (self.basis.evaluate(query) @ self.g_coefficients - self.g_offset) / self.delta_time

    def bridge(self, fraction: float) -> tuple[np.ndarray, np.ndarray]:
        """Return the full path mixture at a fraction of the observed interval.

        At 0 and 1, duplicate particles aggregate exactly to the fitted marginals.
        Intermediate positions are a straight-path interpolation assumption.
        """
        if not np.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError("Interpolation fraction must lie in [0, 1].")
        edges = self.kernel.tocoo()
        position = (1 - fraction) * self.source[edges.row] + fraction * self.target[edges.col]
        log_mass = np.log(self.source_weight[edges.row]) + np.log(edges.data) + fraction * self.delta_g[edges.col]
        weight = np.exp(log_mass - log_mass.max())
        weight /= weight.sum()
        return position, weight

    def branch_probability(self, target_mask: np.ndarray) -> np.ndarray:
        mask = np.asarray(target_mask, dtype=float)
        if mask.shape != (len(self.target),) or not np.all(np.isfinite(mask)) or np.any((mask < 0) | (mask > 1)):
            raise ValueError("Branch mask must match the target population.")
        return np.asarray(self.descendant_kernel @ mask).ravel()
