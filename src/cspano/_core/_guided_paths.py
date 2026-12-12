"""Conditional time-parametrized bridges around a learned forward forecast."""
from dataclasses import asdict
import numpy as np
from scipy import sparse

from ._paths import unit_vectors
from ._support import SupportConfig, endpoint_pairs, mass_controlled_pairs, supported_prior
from ._compact_paths import CompactGuidedPaths
from ._implicit_paths import ImplicitGuidedPaths


def conditional_bridge_nodes(source, target, forecast, forecast_end_velocity,
                             target_end_velocity, dt, row=None, col=None):
    n, steps_plus_one, dimension = forecast.shape
    m = len(target)
    if row is None and col is None:
        row = np.repeat(np.arange(n), m)
        col = np.tile(np.arange(m), n)
    elif row is None or col is None:
        raise ValueError('Both endpoint index arrays are required')
    fraction = np.linspace(0., 1., steps_plus_one)
    # C2 endpoint correction: no imposed source displacement or derivative jump.
    position_basis = 10*fraction**3 - 15*fraction**4 + 6*fraction**5
    derivative_basis = -4*fraction**3 + 7*fraction**4 - 3*fraction**5
    discrepancy = target[col] - forecast[row, -1]
    derivative_discrepancy = target_end_velocity[col] - forecast_end_velocity[row]
    nodes = forecast[row].copy()
    nodes += position_basis[None, :, None] * discrepancy[:, None, :]
    nodes += dt * derivative_basis[None, :, None] * derivative_discrepancy[:, None, :]
    nodes[:, 0] = source[row]
    nodes[:, -1] = target[col]
    if not np.isfinite(nodes).all():
        raise FloatingPointError('Nonfinite conditional bridge')
    return row, col, nodes


def build_guided_paths(a, b, forecast, guide, clock, *, prior_log_cost_scale=4.,
                       support_config=None, max_candidate_paths=250_000,
                       max_geometry_bytes=2_000_000_000):
    support_config = support_config or SupportConfig(mode="dense", reverse_neighbors=4)
    support_config.validate()
    row, col, support_diagnostics = (mass_controlled_pairs(forecast[:, -1], b, guide.config,
                            support_config, max_candidate_paths)
                            if support_config.mode == 'mass_controlled' else
                            endpoint_pairs(forecast[:, -1], b.position, support_config))
    if len(row) > max_candidate_paths:
        raise ValueError(f'Selected support needs {len(row)} paths; explicit budget is '
                         f'{max_candidate_paths}. No cells have been subsampled.')
    steps, dimension = forecast.shape[1]-1, forecast.shape[2]
    # Stored arrays plus a conservative allowance for construction temporaries.
    stored_bytes = (len(row) * 7 * 8 + forecast.nbytes
                    + (len(a.position) + len(b.position)) * dimension * 8)
    peak_bytes = stored_bytes + min(len(row), support_config.geometry_block_size)*((4*steps+4)*dimension*8+5*8)
    if peak_bytes > max_geometry_bytes:
        raise ValueError(f'Path geometry needs approximately {peak_bytes} bytes with '
                         f'{len(row)} paths; remaining explicit geometry budget is '
                         f'{max_geometry_bytes}. No cells have been subsampled.')
    dt = b.time-a.time
    initial = guide.predict(a.position, a.time)
    innovation = a.confidence[:, None]*(a.velocity-initial)
    forecast_end_velocity = clock*(guide.predict(forecast[:, -1], b.time)
        + innovation*np.exp(-guide.config.initial_innovation_decay))
    target_shared = guide.predict(b.position, b.time)
    target_end_velocity = clock*(target_shared + b.confidence[:, None]*(b.velocity-target_shared))
    probability, energy, bandwidth, forecast_diagnostics = supported_prior(
        forecast[:, -1], b, row, col, guide.config, support_config)
    source_evidence = a.confidence * (np.linalg.norm(a.velocity, axis=1) > 1e-10)
    target_evidence = b.confidence * (np.linalg.norm(b.velocity, axis=1) > 1e-10)
    source_direction = unit_vectors(a.velocity)
    target_direction = unit_vectors(b.velocity)

    def direction_cost(rows, cols, first, last):
        source_cost = source_evidence[rows] * (1 - np.sum(first * source_direction[rows], axis=1))
        target_cost = target_evidence[cols] * (1 - np.sum(last * target_direction[cols], axis=1))
        return .5 * (source_cost + target_cost)

    route_length = np.empty(len(row))
    local_cost = np.empty(len(row))
    block_size = support_config.geometry_block_size
    for start in range(0, len(row), block_size):
        block = slice(start, start + block_size)
        rows, cols = row[block], col[block]
        _, _, nodes = conditional_bridge_nodes(a.position, b.position, forecast,
            forecast_end_velocity, target_end_velocity, dt, row=rows, col=cols)
        displacement = np.diff(nodes, axis=1)
        route_length[block] = np.linalg.norm(displacement, axis=2).sum(axis=1)
        first_block = unit_vectors(displacement[:, 0])
        last_block = unit_vectors(displacement[:, -1])
        local_cost[block] = direction_cost(rows, cols, first_block, last_block)
        del nodes, displacement
    # Reference logits become exactly -energy + log(target_weight).
    route_cost = np.expm1(energy/prior_log_cost_scale)
    diagnostics = dict(path_geometry='time-evolved molecular drift plus C2 conditional endpoint correction',
        timing='uniform real-time integration fractions, not constant arc length',
        learned_path_geometry=True, guide_fixed_during_distribution_fit=True,
        n_candidate_paths=len(row), n_segments=len(row)*steps,
        no_duplicate_endpoint_pairs=True, intermediate_points_are_predicted_not_observed=True,
        selected_clock=float(clock),
        endpoint_bandwidth=float(bandwidth), guide_config=asdict(guide.config),
        labels_used_for_path_generation=False, log_prior_cap=guide.config.log_prior_cap,
        forecast_support=forecast_diagnostics,
        estimated_stored_geometry_bytes=int(stored_bytes),
        estimated_construction_peak_bytes=int(peak_bytes),
        geometry_budget_does_not_include_optimizer_or_guide=True,
        **support_diagnostics)
    graph = sparse.csr_matrix((len(a.position)+len(b.position),)*2)
    empty = np.empty((0, dimension))
    library = CompactGuidedPaths(a.position, b.position, row, col, route_length, route_cost,
        local_cost, empty, empty, np.empty(0, int), empty, empty,
        np.empty(0), np.empty(0), graph, bandwidth, diagnostics)
    library.attach_forecast(forecast, forecast_end_velocity, target_end_velocity, dt,
                            support_config.geometry_block_size)
    library = ImplicitGuidedPaths.from_compact(library)
    probability = sparse.csr_matrix((probability, (row, col)), shape=(len(a.position), len(b.position)))
    return library, probability
