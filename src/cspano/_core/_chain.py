"""Uninterrupted forward population propagation through fitted operators."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from ._lineage import IntervalOperator


def normalized_weight(values, size):
    values = np.array(values, dtype=float, copy=True)
    if (values.shape != (size,) or not np.isfinite(values).all()
            or np.any(values < 0) or values.sum() <= 0):
        raise ValueError("Finite nonnegative weights with positive total are required")
    return values / values.sum()


def align_weight(ids, weight, target_ids):
    ids, target_ids = np.asarray(ids, dtype=str), np.asarray(target_ids, dtype=str)
    if len(np.unique(ids)) != len(ids) or set(ids) != set(target_ids):
        raise ValueError("Adjacent cell sets differ; no implicit interpolation is allowed")
    lookup = {key: i for i, key in enumerate(ids)}
    return np.asarray(weight)[[lookup[key] for key in target_ids]]


def js_distance(p, q):
    p, q = normalized_weight(p, len(p)), normalized_weight(q, len(p))
    middle = .5 * (p + q)
    total = 0.
    for value in [p, q]:
        positive = value > 0
        total += .5 * np.dot(value[positive], np.log(value[positive] / middle[positive]))
    return float(total)


@dataclass
class ForwardState:
    stage: str
    cell_id: np.ndarray
    weight: np.ndarray
    log_relative_total_output: float


def forward_population(operators: list[IntervalOperator], initial_weight=None):
    """Normalize only global scale; do not reset to observed intermediate weights.

    The arbitrary stage-wide output scale is retained for algebra diagnostics,
    never interpreted as absolute biological population growth.
    """
    if not operators:
        raise ValueError("At least one interval is required")
    first = operators[0]
    weight = normalized_weight(first.source_weight if initial_weight is None else initial_weight,
                               len(first.source_ids))
    states = [ForwardState(first.source_stage, first.source_ids.copy(), weight, 0.)]
    for operator in operators:
        previous = states[-1]
        if previous.stage != operator.source_stage:
            raise ValueError("Stage chain is not contiguous")
        weight = align_weight(previous.cell_id, previous.weight, operator.source_ids)
        output = np.asarray(weight @ operator.matrix("relative_descendants")).ravel()
        if not np.isfinite(output).all() or output.sum() <= 0 or np.any(output < 0):
            raise FloatingPointError("Chain propagation lost finite positive mass")
        scale = float(output.sum())
        states.append(ForwardState(operator.target_stage, operator.target_ids.copy(), output / scale,
                                   previous.log_relative_total_output + np.log(scale)))
    return states


def boundary_diagnostics(operators, initial_weight=None):
    states = forward_population(operators, initial_weight)
    rows = []
    for index, operator in enumerate(operators):
        source = align_weight(states[index].cell_id, states[index].weight, operator.source_ids)
        target = align_weight(states[index + 1].cell_id, states[index + 1].weight, operator.target_ids)
        local_target = np.asarray(operator.coupling.sum(axis=0)).ravel()
        rows.append(dict(source_stage=operator.source_stage, target_stage=operator.target_stage,
                         source_reset_js=js_distance(source, operator.source_weight),
                         source_reset_tv=float(.5 * np.abs(source - operator.source_weight).sum()),
                         propagated_vs_local_js=js_distance(target, local_target),
                         propagated_vs_local_tv=float(.5 * np.abs(target - local_target).sum()),
                         propagated_target_support=int(np.sum(target > 0))))
    return states, rows
