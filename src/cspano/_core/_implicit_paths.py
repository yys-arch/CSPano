"""Candidate paths with endpoint tangents computed on demand."""
from dataclasses import fields

import numpy as np

from ._compact_paths import CompactGuidedPaths
from ._paths import PathLibrary, unit_vectors

class EndpointTangents:
    """Expose bounded slices, rejecting accidental complete materialization."""

    def __init__(self, library, arrival):
        self.library, self.arrival = library, bool(arrival)
        self.shape = (len(library.row), library.source.shape[1])

    def __getitem__(self, selection):
        if not isinstance(selection, slice) or selection.step not in (None, 1):
            raise ValueError('Endpoint tangents require contiguous block slices')
        start, stop, _ = selection.indices(self.shape[0])
        row, col = self.library.row[start:stop], self.library.col[start:stop]
        step = self.library.forecast.shape[1] - 2 if self.arrival else 0
        return unit_vectors(self.library._node(row, col, step + 1)
                            - self.library._node(row, col, step))

    def __array__(self, dtype=None, copy=None):
        raise MemoryError('Use bounded endpoint-tangent slices; dense allocation is prohibited')


class ImplicitGuidedPaths(CompactGuidedPaths):
    """The same C2-corrected forecast nodes without two E-by-d arrays."""

    @classmethod
    def from_compact(cls, library):
        if not isinstance(library, CompactGuidedPaths):
            raise TypeError('Expected guided paths backed by a forecast')
        result = cls.__new__(cls)
        result.__dict__ = library.__dict__.copy()
        result.diagnostics = library.diagnostics.copy()
        result.first_tangent = EndpointTangents(result, False)
        result.last_tangent = EndpointTangents(result, True)
        result.materialization_budget_bytes = 256_000_000
        result.diagnostics['geometry_storage'] = 'implicit_endpoint_tangents'
        return result

    def iter_state_blocks(self, fraction, delta_time, *, block_size=None):
        if not np.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError('Path fraction must be in [0,1]')
        if (not np.isfinite(delta_time) or delta_time <= 0
                or not np.isclose(delta_time, self.delta_time, rtol=1e-12, atol=1e-12)):
            raise ValueError('Compact forecast duration must match the interval time units')
        block_size = self.block_size if block_size is None else block_size
        if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
            raise ValueError('Positive state block size required')
        steps = self.forecast.shape[1] - 1
        boundaries = np.arange(steps + 1) / steps
        step = min(int(np.searchsorted(boundaries, fraction, side='right') - 1), steps - 1)
        width = boundaries[step + 1] - boundaries[step]
        part = (fraction - boundaries[step]) / width
        for start in range(0, len(self.row), block_size):
            stop = min(start + block_size, len(self.row))
            row, col = self.row[start:stop], self.col[start:stop]
            first, last = self._node(row, col, step), self._node(row, col, step + 1)
            displacement = last - first
            yield start, stop, first + part * displacement, displacement / (width * delta_time)

    def state(self, fraction, delta_time):
        needed = 2 * len(self.row) * self.source.shape[1] * 8
        if needed > self.materialization_budget_bytes:
            raise MemoryError('Complete path state exceeds explicit budget; use iter_state_blocks')
        position = np.empty((len(self.row), self.source.shape[1]))
        tangent = np.empty_like(position)
        for start, stop, x, v in self.iter_state_blocks(fraction, delta_time):
            position[start:stop], tangent[start:stop] = x, v
        return position, tangent

    def storage_report(self):
        names = [f.name for f in fields(PathLibrary)] + [
            'forecast', 'forecast_end_velocity', 'target_end_velocity']
        seen, stored = set(), 0
        for name in names:
            value = getattr(self, name)
            if isinstance(value, np.ndarray) and id(value) not in seen:
                seen.add(id(value))
                stored += value.nbytes
        stored += self.graph.data.nbytes + self.graph.indices.nbytes + self.graph.indptr.nbytes
        return dict(stored_array_bytes=int(stored), candidate_paths=len(self.row),
                    molecular_dimensions=self.source.shape[1],
                    eliminated_dense_tangent_bytes=2 * len(self.row) * self.source.shape[1] * 8,
                    optimizer_memory_included=False, measured_process_peak_memory=False)
