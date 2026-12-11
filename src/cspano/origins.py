"""Trace a selected endpoint cohort through a fitted time series."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class OriginTrace:
    """Model-inferred source distribution for a selected cohort at one stage."""

    end_stage: str
    endpoint_mass: float
    _intervals: tuple = field(repr=False)
    _weights: tuple = field(repr=False)

    @property
    def cells(self):
        """Return one row per fitted cell, including zero contributions."""
        first = self._intervals[0]
        stages = [(first.source_stage, first.source_time, first.source_ids)]
        stages.extend((i.target_stage, i.target_time, i.target_ids) for i in self._intervals)
        return pd.concat(
            [pd.DataFrame(dict(stage=stage, time=time, cell_id=ids, weight=weight))
             for (stage, time, ids), weight in zip(stages, self._weights)],
            ignore_index=True,
        )

    def composition(self, labels):
        """Sum origin weights by stage and annotation indexed by cell ID."""
        if not isinstance(labels, pd.Series) or not labels.index.is_unique:
            raise ValueError("Provide a pandas Series of labels indexed by unique cell IDs")
        cells = self.cells
        missing = pd.Index(cells.cell_id.unique()).difference(labels.index)
        if len(missing):
            raise ValueError(f"Missing annotations for {len(missing)} fitted cells")
        aligned = labels.reindex(cells.cell_id).astype("string").fillna("Unannotated")
        cells["label"] = aligned.to_numpy()
        return (cells.groupby(["stage", "time", "label"], sort=False, as_index=False)
                .weight.sum().rename(columns={"weight": "fraction"}))

    def iter_state_distribution(self, time, *, block_size=4096):
        """Yield positions, velocities and cohort weights for retained paths.

        Weights are fixed within each interval and sum to one across blocks.
        At fitted times, aggregating path weights by cell recovers .cells.
        """
        if not np.isfinite(time):
            raise ValueError("Query time must be finite")
        if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        for k, interval in enumerate(self._intervals):
            if interval.source_time <= time <= interval.target_time:
                break
        else:
            raise ValueError("Query time must lie between the first and selected stages")

        fit = interval._fit
        fraction = (time - interval.source_time) / fit.delta_time
        multiplier = _target_multiplier(self._weights[k + 1], interval.prediction)
        for start, stop, positions, velocities in fit.paths.iter_state_blocks(
            fraction, fit.delta_time, block_size=block_size
        ):
            row, col = fit.paths.row[start:stop], fit.paths.col[start:stop]
            coupling = np.asarray(interval.coupling[row, col]).ravel()
            weights = coupling * multiplier[col]
            positive = weights > 0
            if positive.any():
                yield positions[positive], velocities[positive], weights[positive]


def _target_multiplier(weight, marginal):
    return np.divide(weight, marginal, out=np.zeros_like(weight), where=marginal > 0)


def trace_origins(intervals, endpoint_ids, *, end_stage=None):
    if end_stage is not None:
        for k, interval in enumerate(intervals):
            if interval.target_stage == end_stage:
                intervals = intervals[:k + 1]
                break
        else:
            raise ValueError(f"Unknown endpoint stage or no upstream interval: {end_stage!r}")

    endpoint_ids = pd.Index([endpoint_ids] if isinstance(endpoint_ids, str) else list(endpoint_ids))
    if endpoint_ids.empty or endpoint_ids.hasnans or not endpoint_ids.is_unique:
        raise ValueError("Provide at least one endpoint ID, with no missing or repeated IDs")
    last = intervals[-1]
    target = pd.Index(last.target_ids)
    index = target.get_indexer(endpoint_ids)
    if np.any(index < 0):
        bad_id = endpoint_ids[index < 0][0]
        raise ValueError(f"Endpoint {bad_id!r} is absent from stage {last.target_stage!r}")

    terminal = np.zeros(len(target))
    terminal[index] = last.prediction[index]
    total = float(terminal.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Selected endpoints have no fitted probability mass")
    weights = [terminal / total]
    for interval in reversed(intervals):
        # Dividing by the column marginal allocates each target's weight to its sources.
        previous = interval.coupling @ _target_multiplier(weights[-1], interval.prediction)
        weights.append(previous)
    return OriginTrace(last.target_stage, total, tuple(intervals), tuple(reversed(weights)))
