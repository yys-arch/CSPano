"""Read and write fitted CSPano models with array checksums."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from .api import StageInterval
from ..inputs import sha
from ._fit import JointConfig, PathIntervalFit
from ._paths import PathConfig
from ._numerics import FitConfig, IntervalFit, SmoothBasis
from ._compact_paths import CompactGuidedPaths
from ._implicit_paths import ImplicitGuidedPaths

SCHEMA = 'cellpano.model'


def save_model(model, folder):
    model.validate()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    records = []
    for k, interval in enumerate(model.intervals):
        f, p = interval._fit, interval._fit.paths
        sparse.save_npz(folder/f'interval_{k}_kernel.npz', f.kernel)
        sparse.save_npz(folder/f'interval_{k}_prior.npz', f.prior_kernel)
        sparse.save_npz(folder/f'interval_{k}_coupling.npz', f.coupling)
        np.savez_compressed(folder/f'interval_{k}_arrays.npz',
            source=f.source, target=f.target, source_ids=interval.source_ids, target_ids=interval.target_ids,
            source_weight=f.source_weight, target_weight=f.target_weight, prediction=f.prediction,
            delta_g=f.delta_g, coefficients=f.g_coefficients, offset=f.g_offset,
            basis_centers=f.basis.centers, basis_bandwidth=f.basis.bandwidth,
            row=p.row, col=p.col, route_length=p.route_length, route_cost=p.route_cost,
            local_direction_cost=p.local_direction_cost, forecast=p.forecast,
            forecast_end_velocity=p.forecast_end_velocity, target_end_velocity=p.target_end_velocity,
            block_size=p.block_size)
        records.append(dict(source_stage=interval.source_stage, target_stage=interval.target_stage,
            source_time=interval.source_time, target_time=interval.target_time, audit=f.audit))
    # The public wrapper completes the algorithm/version manifest before return.
    info = dict(complete=True,
        schema=SCHEMA,
        joint_config=asdict(model.joint_config), path_config=asdict(model.path_config),
        intervals=records, trace=model.trace,
        artifacts={p.name: sha(p) for p in sorted(folder.glob('*.npz'))})
    (folder/'MODEL_MANIFEST.json').write_text(json.dumps(info, indent=2)+'\n')
    return folder


def load_model(folder, model_class, info):
    if not info.get('complete') or info.get('schema') != SCHEMA:
        raise ValueError('Expected a saved CSPano model')
    required = {f'interval_{k}_{kind}.npz' for k in range(len(info['intervals']))
                for kind in ['kernel', 'prior', 'coupling', 'arrays']}
    if set(info['artifacts']) != required:
        raise ValueError('Model artifact list is incomplete or unexpected')
    for name, value in info['artifacts'].items():
        file = folder/name
        if file.parent != folder or sha(file) != value:
            raise ValueError('Model artifact path or hash mismatch')
    intervals = []
    for k, record in enumerate(info['intervals']):
        with np.load(folder/f'interval_{k}_arrays.npz', allow_pickle=False) as archive:
            d = {key: archive[key].copy() for key in archive.files}
        x, y = d['source'], d['target']
        dt = record['target_time']-record['source_time']
        empty = np.empty((0, x.shape[1]))
        paths = CompactGuidedPaths(x, y, d['row'], d['col'], d['route_length'], d['route_cost'],
            d['local_direction_cost'], empty, empty, np.empty(0, int),
            np.empty((0, x.shape[1])), np.empty((0, x.shape[1])), np.empty(0), np.empty(0),
            sparse.csr_matrix((len(x)+len(y),)*2), record['audit']['endpoint_bandwidth'], record['audit'].copy())
        paths.attach_forecast(d['forecast'], d['forecast_end_velocity'], d['target_end_velocity'],
                              dt, int(d['block_size']))
        paths = ImplicitGuidedPaths.from_compact(paths)
        endpoint = IntervalFit(x, y, d['source_weight'], d['target_weight'], dt,
            sparse.load_npz(folder/f'interval_{k}_kernel.npz'), sparse.load_npz(folder/f'interval_{k}_prior.npz'),
            d['delta_g'], d['coefficients'], float(d['offset']),
            SmoothBasis(d['basis_centers'], float(d['basis_bandwidth'])),
            sparse.load_npz(folder/f'interval_{k}_coupling.npz'), d['prediction'], info['trace'], record['audit'], FitConfig())
        intervals.append(StageInterval(record['source_stage'], record['target_stage'],
            record['source_time'], record['target_time'], d['source_ids'], d['target_ids'],
            PathIntervalFit(endpoint, paths)))
    result = model_class(intervals, info['trace'], JointConfig(**info['joint_config']), PathConfig(**info['path_config']))
    result.validate()
    return result
