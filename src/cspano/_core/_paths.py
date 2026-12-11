"""Path configuration, direction vectors and path storage."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class PathConfig:
    graph_neighbors: int = 12
    cross_neighbors: int = 12
    candidate_neighbors: int = 64
    reverse_neighbors: int = 4
    graph_direction_weight: float = 2.0
    evidence_radius: float = 3.0
    unsupported_gap_penalty: float = 4.0
    impute_missing_direction: bool = False

    def validate(self):
        for key in ["graph_neighbors", "cross_neighbors", "candidate_neighbors", "reverse_neighbors"]:
            if not isinstance(getattr(self, key), int) or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        if not np.isfinite(self.graph_direction_weight) or self.graph_direction_weight < 0:
            raise ValueError("Direction weight must be finite/nonnegative")
        if not np.isfinite(self.evidence_radius) or self.evidence_radius <= 0:
            raise ValueError("Evidence radius must be finite/positive")
        if not np.isfinite(self.unsupported_gap_penalty) or self.unsupported_gap_penalty < 0:
            raise ValueError("Gap penalty must be finite/nonnegative")


def unit_vectors(v):
    v = np.asarray(v, dtype=float)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


@dataclass
class PathLibrary:
    source: np.ndarray
    target: np.ndarray
    row: np.ndarray
    col: np.ndarray
    route_length: np.ndarray
    route_cost: np.ndarray
    local_direction_cost: np.ndarray
    first_tangent: np.ndarray
    last_tangent: np.ndarray
    segment_edge: np.ndarray
    segment_start: np.ndarray
    segment_end: np.ndarray
    segment_begin_fraction: np.ndarray
    segment_end_fraction: np.ndarray
    graph: sparse.csr_matrix
    spatial_scale: float
    diagnostics: dict

    def state(self, fraction, delta_time):
        if not np.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError("Path fraction must be in [0,1]")
        if not np.isfinite(delta_time) or delta_time <= 0:
            raise ValueError("delta_time must be positive")
        # At internal knots choose the segment immediately to the right.
        active = ((self.segment_begin_fraction <= fraction) &
                  (self.segment_end_fraction > fraction))
        if fraction == 1:
            active = self.segment_end_fraction == 1
        index = np.flatnonzero(active)
        edge = self.segment_edge[index]
        if len(edge) != len(self.row) or len(np.unique(edge)) != len(edge):
            raise AssertionError("Every route must have exactly one active segment")
        order = np.argsort(edge)
        index = index[order]
        width = self.segment_end_fraction[index] - self.segment_begin_fraction[index]
        step = self.segment_end[index] - self.segment_start[index]
        proportion = (fraction - self.segment_begin_fraction[index]) / width
        position = self.segment_start[index] + proportion[:, None] * step
        tangent = step / (width[:, None] * delta_time)
        return position, tangent
