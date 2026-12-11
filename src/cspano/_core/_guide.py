"""Time-conditioned local drift and label-free expression-clock calibration."""
from dataclasses import dataclass, asdict
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors


@dataclass(frozen=True)
class GuideConfig:
    neighbors: int = 48
    time_weight: float = .5
    slope_ridge: float = .05
    substeps: int = 24
    initial_innovation_decay: float = 2.
    clock_grid: tuple = (.5, .75, 1., 1.25, 1.5, 2.)
    bandwidth_floor: float = .05
    log_prior_cap: float = 60.
    query_block_size: int = 512
    distance_block_size: int = 512


class LocalDriftGuide:
    def __init__(self, snapshots, config=None):
        self.config = config or GuideConfig()
        self.times = np.array([s.time for s in snapshots])
        self.time_scale = float(np.median(np.diff(self.times)))
        self.position = np.vstack([s.position for s in snapshots])
        self.velocity = np.vstack([s.velocity for s in snapshots])
        self.confidence = np.concatenate([s.confidence for s in snapshots])
        times = np.concatenate([np.full(len(s.position), s.time) for s in snapshots])
        self.points = np.column_stack([self.position, times/self.time_scale*self.config.time_weight])
        self.tree = NearestNeighbors(n_neighbors=min(self.config.neighbors, len(self.points)), algorithm='kd_tree').fit(self.points)

    def predict(self, position, time):
        if len(position) > self.config.query_block_size:
            return np.vstack([self.predict(position[i:i+self.config.query_block_size], time)
                              for i in range(0, len(position), self.config.query_block_size)])
        query = np.column_stack([position, np.full(len(position), time/self.time_scale*self.config.time_weight)])
        distance, index = self.tree.kneighbors(query)
        relative = self.points[index] - query[:, None, :]
        bandwidth = np.maximum(distance[:, -1], 1e-6)
        weight = np.exp(-2*distance**2/bandwidth[:, None]**2) * self.confidence[index]
        # Local affine regression preserves nonlinear changes better than averaging vectors.
        design = np.concatenate([np.ones((*relative.shape[:2], 1)), relative], axis=2)
        gram = np.einsum('nki,nk,nkj->nij', design, weight, design)
        rhs = np.einsum('nki,nk,nkd->nid', design, weight, self.velocity[index])
        dimension = design.shape[2]
        penalty = self.config.slope_ridge*np.trace(gram[:, 1:, 1:], axis1=1, axis2=2)/(dimension-1)
        diagonal = np.arange(1, dimension)
        gram[:, diagonal, diagonal] += penalty[:, None] + 1e-8
        gram[:, 0, 0] += 1e-10
        estimate = np.linalg.solve(gram, rhs)[:, 0, :]
        # Bound extrapolation by observed local speeds, not by fate labels.
        limit = 2*np.max(np.linalg.norm(self.velocity[index], axis=2), axis=1)
        norm = np.linalg.norm(estimate, axis=1)
        estimate *= np.minimum(1., limit/np.maximum(norm, 1e-12))[:, None]
        return estimate

    def integrate(self, source, target_time, clocks):
        clocks = np.asarray(clocks, dtype=float)
        n, d = source.position.shape
        current = np.tile(source.position, (len(clocks), 1))
        multiplier = np.repeat(clocks, n)[:, None]
        shared_initial = self.predict(source.position, source.time)
        innovation = source.confidence[:, None]*(source.velocity-shared_initial)
        innovation = np.tile(innovation, (len(clocks), 1))
        dt = target_time-source.time
        h = dt/self.config.substeps
        trajectory = [current.reshape(len(clocks), n, d).copy()]
        for step in range(self.config.substeps):
            fraction = step/self.config.substeps
            first = multiplier*(self.predict(current, source.time+fraction*dt)
                + innovation*np.exp(-self.config.initial_innovation_decay*fraction))
            middle = current + .5*h*first
            midpoint = fraction+.5/self.config.substeps
            second = multiplier*(self.predict(middle, source.time+midpoint*dt)
                + innovation*np.exp(-self.config.initial_innovation_decay*midpoint))
            current = current + h*second
            if not np.isfinite(current).all():
                raise FloatingPointError('Nonfinite guided trajectory')
            trajectory.append(current.reshape(len(clocks), n, d).copy())
        return np.stack(trajectory, axis=2)


def weighted_distance_sum(x, y, px, py, block_size=512):
    """Exact weighted pairwise distance sum without a cohort-sized matrix."""
    result = 0.
    for i in range(0, len(x), block_size):
        for j in range(0, len(y), block_size):
            distances = cdist(x[i:i+block_size], y[j:j+block_size])
            result += float(px[i:i+block_size] @ distances @ py[j:j+block_size])
    return result


def energy_distance(x, y, px=None, py=None, *, block_size=512, target_self=None):
    px = np.full(len(x), 1/len(x)) if px is None else px/px.sum()
    py = np.full(len(y), 1/len(y)) if py is None else py/py.sum()
    yy = weighted_distance_sum(y, y, py, py, block_size) if target_self is None else target_self
    return (2*weighted_distance_sum(x, y, px, py, block_size)
            - weighted_distance_sum(x, x, px, px, block_size) - yy)


def calibrated_forecast(guide, source, target):
    candidates = guide.integrate(source, target.time, guide.config.clock_grid)
    block = guide.config.distance_block_size
    q = target.weight/target.weight.sum()
    target_self = weighted_distance_sum(target.position, target.position, q, q, block)
    scores = np.array([energy_distance(path[:, -1], target.position, source.weight, target.weight,
                                      block_size=block, target_self=target_self)
                       for path in candidates])
    selected = int(np.argmin(scores))
    record = dict(clock_grid=list(guide.config.clock_grid), expression_energy_scores=scores.tolist(),
                  selected_clock=float(guide.config.clock_grid[selected]), selected_index=selected,
                  labels_used_for_clock_selection=False, clock_not_uniquely_identified_biological_speed=True,
                  distance_calculation='exact blocked weighted energy distance',
                  distance_block_size=block)
    return candidates[selected], record


def endpoint_bandwidth(position, config=None):
    config = config or GuideConfig()
    distances = NearestNeighbors(n_neighbors=min(9, len(position))).fit(position).kneighbors(position)[0]
    positive = distances[:, 1:][distances[:, 1:] > 1e-10]
    return max(float(np.median(positive)) if len(positive) else config.bandwidth_floor,
               config.bandwidth_floor)


def endpoint_prior(forecast, target, config=None):
    config = config or GuideConfig()
    bandwidth = endpoint_bandwidth(target.position, config)
    energy = .5*cdist(forecast, target.position, metric='sqeuclidean')/bandwidth**2
    energy = np.minimum(energy, config.log_prior_cap)
    log_probability = -energy + np.log(target.weight/target.weight.sum())[None, :]
    log_probability -= log_probability.max(axis=1, keepdims=True)
    probability = np.exp(log_probability)
    probability /= probability.sum(axis=1, keepdims=True)
    return probability, energy, bandwidth


def _validate_guide(config):
    for name in ['neighbors', 'substeps', 'query_block_size', 'distance_block_size']:
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    for name in ['time_weight', 'slope_ridge', 'bandwidth_floor', 'log_prior_cap']:
        value = getattr(config, name)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and positive')
    decay = config.initial_innovation_decay
    if not np.isfinite(decay) or decay < 0:
        raise ValueError('initial_innovation_decay must be finite and nonnegative')
    grid = np.asarray(config.clock_grid, dtype=float)
    if grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all() or np.any(grid <= 0):
        raise ValueError('clock_grid must contain finite positive calibration multipliers')
