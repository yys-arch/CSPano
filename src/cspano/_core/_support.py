"""Candidate endpoint selection and transition propensities."""
from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import logsumexp
from sklearn.neighbors import NearestNeighbors

from ._guide import endpoint_bandwidth


@dataclass(frozen=True)
class SupportConfig:
    mode: str = 'mass_controlled'
    forward_neighbors: int = 64
    reverse_neighbors: int | None = None
    distance_block_size: int = 512
    omitted_mass_budget: float = .0005
    selection_row_block_size: int = 128
    geometry_block_size: int = 512

    def __post_init__(self):
        if self.reverse_neighbors is None:
            object.__setattr__(self, "reverse_neighbors", 64 if self.mode == "mass_controlled" else 4)

    def validate(self):
        if self.mode not in ('dense', 'sparse', 'mass_controlled'):
            raise ValueError('Support mode must be dense, sparse or mass_controlled')
        for key in ('forward_neighbors', 'reverse_neighbors', 'distance_block_size',
                    'selection_row_block_size', 'geometry_block_size'):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{key} must be a positive integer')
        if not np.isfinite(self.omitted_mass_budget) or not 0 < self.omitted_mass_budget < 1:
            raise ValueError('omitted_mass_budget must be strictly between zero and one')


def endpoint_pairs(forecast, target, config):
    """Forward/reverse kNN union, sorted by source then target, without duplicates."""
    config.validate()
    if config.mode == 'mass_controlled':
        raise ValueError('Mass-controlled support requires target mass and guide configuration')
    n, m = len(forecast), len(target)
    if config.mode == 'dense' or config.forward_neighbors >= m:
        row, col = np.repeat(np.arange(n), m), np.tile(np.arange(m), n)
    else:
        forward = NearestNeighbors(n_neighbors=min(config.forward_neighbors, m)).fit(target)
        col = forward.kneighbors(forecast, return_distance=False).ravel()
        row = np.repeat(np.arange(n), min(config.forward_neighbors, m))
        reverse = NearestNeighbors(n_neighbors=min(config.reverse_neighbors, n)).fit(forecast)
        reverse_row = reverse.kneighbors(target, return_distance=False).ravel()
        reverse_col = np.repeat(np.arange(m), min(config.reverse_neighbors, n))
        pairs = np.unique(np.column_stack([np.r_[row, reverse_row], np.r_[col, reverse_col]]), axis=0)
        row, col = pairs.T
    outgoing, incoming = np.bincount(row, minlength=n), np.bincount(col, minlength=m)
    if np.any(outgoing == 0) or np.any(incoming == 0):
        raise AssertionError('Endpoint support must retain every source and every target')
    diagnostics = dict(support_config=asdict(config), endpoint_support_mode=config.mode,
                 dense_endpoint_pairs=n*m, retained_endpoint_pairs=len(row),
                 retained_pair_fraction=float(len(row)/(n*m)),
                 source_outdegree=outgoing.tolist(), target_indegree=incoming.tolist(),
                 zero_outdegree_source_count=0, uncovered_target_count=0,
                 cells_subsampled=False, sparse_tail_is_not_propagated=config.mode == 'sparse')
    return row, col, diagnostics


def mass_controlled_pairs(forecast, target, guide_config, config, max_paths):
    """Retain the highest-probability prefix under the unchanged complete prior."""
    from scipy.spatial.distance import cdist

    config.validate()
    bandwidth = endpoint_bandwidth(target.position, guide_config)
    log_weight = np.log(target.weight/target.weight.sum())
    row_parts, col_parts, retained_parts = [], [], []
    total = 0
    for start in range(0, len(forecast), config.selection_row_block_size):
        stop = min(start+config.selection_row_block_size, len(forecast))
        log_p = -.5*cdist(forecast[start:stop], target.position, metric='sqeuclidean')/bandwidth**2
        log_p = np.maximum(log_p, -guide_config.log_prior_cap)+log_weight[None, :]
        log_p -= logsumexp(log_p, axis=1, keepdims=True)
        order = np.argsort(-log_p, axis=1, kind='stable')
        cumulative = np.cumsum(np.exp(np.take_along_axis(log_p, order, axis=1)), axis=1)
        sizes = np.minimum((cumulative < 1-config.omitted_mass_budget).sum(axis=1)+1, len(target.position))
        total += int(sizes.sum())
        if total > max_paths:
            raise ValueError(f'Mass-controlled support already needs {total} paths; '
                             f'explicit budget is {max_paths}. No cells or tail silently discarded.')
        for j, size in enumerate(sizes):
            row_parts.append(np.full(size, start+j, dtype=int)); col_parts.append(order[j, :size])
        retained_parts.append(cumulative[np.arange(stop-start), sizes-1])
    reverse_count = min(config.reverse_neighbors, len(forecast))
    reverse = NearestNeighbors(n_neighbors=reverse_count).fit(forecast)
    reverse_row = reverse.kneighbors(target.position, return_distance=False).ravel()
    reverse_col = np.repeat(np.arange(len(target.position)), reverse_count)
    pairs = np.unique(np.column_stack([np.r_[np.concatenate(row_parts), reverse_row],
                                      np.r_[np.concatenate(col_parts), reverse_col]]), axis=0)
    row, col = pairs.T
    if len(row) > max_paths:
        raise ValueError(f'Selected support needs {len(row)} paths after coverage union; budget {max_paths}')
    outgoing = np.bincount(row, minlength=len(forecast))
    incoming = np.bincount(col, minlength=len(target.position))
    if np.any(outgoing == 0) or np.any(incoming == 0):
        raise AssertionError('Mass-controlled support lost source or target coverage')
    diagnostics = dict(support_config=asdict(config), endpoint_support_mode=config.mode,
        omitted_prior_mass_budget=float(config.omitted_mass_budget),
        minimum_retained_prior_mass_before_reverse=float(np.concatenate(retained_parts).min()),
        retained_pairs_before_reverse=total, retained_endpoint_pairs=len(row),
        dense_endpoint_pairs=len(forecast)*len(target.position),
        retained_pair_fraction=float(len(row)/(len(forecast)*len(target.position))),
        source_outdegree=outgoing.tolist(), target_indegree=incoming.tolist(),
        zero_outdegree_source_count=0, uncovered_target_count=0, cells_subsampled=False,
        sparse_tail_is_not_propagated=True, labels_used_for_support_selection=False,
        )
    return row, col, diagnostics


def supported_prior(forecast, target, row, col, guide_config, support_config):
    """Restricted prior plus exact full-prior retained mass in bounded-memory blocks.

    Sparse likelihood is conditioned on retained endpoints. Lost probability is
    reported, not invented as an unobserved descendant or silently renormalized
    away in the support diagnostics. The absolute-energy cap bounds extreme costs.
    """
    from scipy.spatial.distance import cdist

    bandwidth = endpoint_bandwidth(target.position, guide_config)
    energy = np.empty(len(row))
    block_size = support_config.geometry_block_size
    for start in range(0, len(row), block_size):
        stop = min(start + block_size, len(row))
        delta = forecast[row[start:stop]] - target.position[col[start:stop]]
        energy[start:stop] = .5 * np.sum(delta**2, axis=1) / bandwidth**2
    energy = np.minimum(energy, guide_config.log_prior_cap)
    log_q = np.log(target.weight/target.weight.sum())
    logits = -energy + log_q[col]
    starts = np.r_[0, np.flatnonzero(np.diff(row))+1]
    lengths = np.diff(np.r_[starts, len(row)])
    maxima = np.maximum.reduceat(logits, starts)
    exp_shifted = np.exp(logits-np.repeat(maxima, lengths))
    sums = np.add.reduceat(exp_shifted, starts)
    retained_log_z = maxima + np.log(sums)
    probability = exp_shifted/np.repeat(sums, lengths)
    full_log_z = np.full(len(forecast), -np.inf)
    nearest = np.full(len(forecast), np.inf)
    block = support_config.distance_block_size
    for i in range(0, len(forecast), block):
        stop = min(i+block, len(forecast))
        for j in range(0, len(target.position), block):
            dist2 = cdist(forecast[i:stop], target.position[j:j+block], metric='sqeuclidean')
            nearest[i:stop] = np.minimum(nearest[i:stop], np.sqrt(dist2.min(axis=1)))
            log_weight = -np.minimum(.5*dist2/bandwidth**2, guide_config.log_prior_cap)
            log_weight += log_q[None, j:j+block]
            full_log_z[i:stop] = np.logaddexp(full_log_z[i:stop], logsumexp(log_weight, axis=1))
    retained_mass = np.minimum(1., np.exp(retained_log_z-full_log_z))
    entropy = np.add.reduceat(-probability*np.log(np.maximum(probability, 1e-300)), starts)
    diagnostics = dict(nearest_target_distance=nearest.tolist(),
                 target_mass_only_prior=(.5*nearest**2/bandwidth**2 >= guide_config.log_prior_cap).tolist(),
                 retained_full_prior_mass=retained_mass.tolist(),
                 discarded_full_prior_mass=(1-retained_mass).tolist(),
                 conditional_prior_entropy=entropy.tolist(),
                 conditional_effective_endpoints=np.exp(entropy).tolist(),
                 )
    return probability, energy, bandwidth, diagnostics
