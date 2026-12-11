"""Stage-chain fate readouts with explicit relative descendant output.

These are conditional readouts of a fitted population model, not absolute
clone growth estimates or calibrated probabilities for unobserved biology.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse


@dataclass
class IntervalOperator:
    source_stage: str
    target_stage: str
    source_ids: np.ndarray
    target_ids: np.ndarray
    source_weight: np.ndarray
    coupling: sparse.csr_matrix

    def __post_init__(self):
        self.source_ids = np.asarray(self.source_ids, dtype=str)
        self.target_ids = np.asarray(self.target_ids, dtype=str)
        self.source_weight = np.asarray(self.source_weight, dtype=float)
        self.coupling = sparse.csr_matrix(self.coupling, dtype=float)
        shape = (len(self.source_ids), len(self.target_ids))
        if self.coupling.shape != shape or self.source_weight.shape != (shape[0],):
            raise ValueError("Coupling, weights and cell IDs have inconsistent shapes.")
        if any(len(np.unique(ids)) != len(ids) for ids in [self.source_ids, self.target_ids]):
            raise ValueError("A stage contains duplicate cell IDs.")
        if not np.all(np.isfinite(self.source_weight)) or np.any(self.source_weight <= 0):
            raise ValueError("Source weights must be finite and positive.")
        if not np.all(np.isfinite(self.coupling.data)) or np.any(self.coupling.data < 0):
            raise ValueError("Coupling must be finite and nonnegative.")
        if np.any(np.asarray(self.coupling.sum(axis=1)).ravel() <= 0):
            raise ValueError("An observed source has no descendant support.")
        self.source_weight /= self.source_weight.sum()

    @classmethod
    def load(cls, folder: Path, source: str, target: str):
        name = f"{source}_to_{target}".replace(".", "p")
        with np.load(folder / f"metadata_{name}.npz", allow_pickle=True) as meta:
            return cls(source, target, meta["source_cell_id"], meta["target_cell_id"],
                       meta["source_weight"], sparse.load_npz(folder / f"coupling_{name}.npz"))

    def matrix(self, mode: str) -> sparse.csr_matrix:
        if mode == "relative_descendants":
            # Removing the source marginal retains nonconstant row output.
            # A stage-wide scalar is arbitrary and cancels in final ratios.
            return sparse.diags(1 / self.source_weight) @ self.coupling
        if mode == "stepwise_markov":
            total = np.asarray(self.coupling.sum(axis=1)).ravel()
            return sparse.diags(1 / total) @ self.coupling
        raise ValueError(f"Unknown readout mode: {mode}")


@dataclass
class FateReadout:
    stage: str
    cell_id: np.ndarray
    anchor_conditioned_score: np.ndarray
    labeled_endpoint_support: np.ndarray
    known_success_mass_fraction: np.ndarray
    possible_success_mass_fraction: np.ndarray
    log_relative_descendant_output: np.ndarray


def summarize_messages(stage, ids, messages, weight):
    total = messages.sum(axis=1)
    if not np.all(np.isfinite(messages)) or np.any(messages < 0) or np.any(total <= 0):
        raise FloatingPointError("Descendant messages lost finite positive support.")
    labeled = messages[:, 0] + messages[:, 1]
    score = np.divide(messages[:, 0], labeled, out=np.full(len(ids), np.nan), where=labeled > 0)
    support = labeled / total
    lower = messages[:, 0] / total
    upper = (messages[:, 0] + messages[:, 2]) / total
    log_output = np.log(total) - np.log(np.dot(weight / weight.sum(), total))
    return FateReadout(stage, np.asarray(ids, dtype=str), score, support, lower, upper, log_output)


def chain_readout(operators: list[IntervalOperator], terminal_labels, *, mode="relative_descendants"):
    """Propagate success, failure and unknown endpoint mass together.

    Labels are 1 (known success), 0 (known failure), -1 (unlabeled).
    The score is conditional on labeled endpoints. Bounds apply only to the
    model's represented terminal population, not all biological descendants.
    Intermediate ID sets must match; ordering is reconciled explicitly.
    """
    if not operators:
        raise ValueError("At least one interval is required.")
    labels = np.asarray(terminal_labels)
    last = operators[-1]
    if labels.shape != (len(last.target_ids),) or not np.all(np.isin(labels, [-1, 0, 1])):
        raise ValueError("Terminal labels must match terminal IDs and be -1, 0 or 1.")
    messages = np.column_stack([labels == 1, labels == 0, labels == -1]).astype(float)
    ids = last.target_ids
    stage = last.target_stage
    results = {}
    for operator in reversed(operators):
        if operator.target_stage != stage:
            raise ValueError("Adjacent operators do not describe a contiguous stage chain.")
        if set(operator.target_ids) != set(ids):
            raise ValueError("Intermediate cell sets differ; an explicit bridge is required.")
        lookup = {value: index for index, value in enumerate(ids)}
        order = np.array([lookup[value] for value in operator.target_ids])
        messages = operator.matrix(mode) @ messages[order]
        # Only a common scalar is removed. Row-wise normalization here would
        # discard future relative output before earlier ancestors see it.
        scale = float(messages.max())
        if not np.isfinite(scale) or scale <= 0:
            raise FloatingPointError("The full chain has no terminal support.")
        messages /= scale
        ids, stage = operator.source_ids, operator.source_stage
        results[stage] = summarize_messages(stage, ids, messages, operator.source_weight)
    return results
