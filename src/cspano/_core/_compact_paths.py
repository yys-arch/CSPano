"""Factorized storage of the same piecewise-linear time-guided C2 bridges."""
import numpy as np

from ._paths import PathLibrary


class CompactGuidedPaths(PathLibrary):
    """Source forecasts are stored once; pair-specific nodes are evaluated in blocks."""

    def attach_forecast(self, forecast, forecast_end_velocity, target_end_velocity,
                        delta_time, block_size):
        forecast = np.asarray(forecast, dtype=float)
        end_velocity = np.asarray(forecast_end_velocity, dtype=float)
        target_velocity = np.asarray(target_end_velocity, dtype=float)
        if (forecast.ndim != 3 or forecast.shape[0] != len(self.source)
                or forecast.shape[1] < 2 or forecast.shape[2] != self.source.shape[1]
                or end_velocity.shape != self.source.shape or target_velocity.shape != self.target.shape
                or not all(np.isfinite(x).all() for x in [forecast, end_velocity, target_velocity])
                or not np.isfinite(delta_time) or delta_time <= 0):
            raise ValueError('Finite, compatible compact forecast and interval duration required')
        if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
            raise ValueError('Geometry block size must be positive')
        np.testing.assert_array_equal(forecast[:, 0], self.source)
        self.forecast = forecast.copy()
        self.forecast_end_velocity = end_velocity.copy()
        self.target_end_velocity = target_velocity.copy()
        self.delta_time = float(delta_time)
        self.block_size = block_size
        return self

    def _node(self, row, col, step):
        steps = self.forecast.shape[1]-1
        if step == 0:
            return self.source[row].copy()
        if step == steps:
            return self.target[col].copy()
        fraction = np.linspace(0., 1., steps+1)[step]
        position_basis = 10*fraction**3-15*fraction**4+6*fraction**5
        derivative_basis = -4*fraction**3+7*fraction**4-3*fraction**5
        nodes = self.forecast[row, step].copy()
        nodes += position_basis*(self.target[col]-self.forecast[row, -1])
        nodes += self.delta_time*derivative_basis*(self.target_end_velocity[col]-self.forecast_end_velocity[row])
        return nodes

    def state(self, fraction, delta_time):
        if not np.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError('Path fraction must be in [0,1]')
        if (not np.isfinite(delta_time) or delta_time <= 0
                or not np.isclose(delta_time, self.delta_time, rtol=1e-12, atol=1e-12)):
            raise ValueError('Compact forecast duration must match the interval time units')
        steps = self.forecast.shape[1]-1
        boundaries = np.arange(steps+1)/steps
        step = min(int(np.searchsorted(boundaries, fraction, side='right')-1), steps-1)
        width = boundaries[step+1]-boundaries[step]
        part = (fraction-boundaries[step])/width
        position = np.empty((len(self.row), self.source.shape[1]))
        tangent = np.empty_like(position)
        for start in range(0, len(self.row), self.block_size):
            stop = min(start+self.block_size, len(self.row))
            row, col = self.row[start:stop], self.col[start:stop]
            first, last = self._node(row, col, step), self._node(row, col, step+1)
            displacement = last-first
            position[start:stop] = first+part*displacement
            tangent[start:stop] = displacement/(width*delta_time)
        return position, tangent
