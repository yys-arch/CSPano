"""Fit CSPano and refit it with the same candidate paths."""

from dataclasses import replace, asdict
import numpy as np
from scipy import sparse
import torch

from .config import FitConfig
from .model import Model, DENSITY_CORRECTED_PROPENSITY_TAG
from ._optimizer import Optimizer
from ._core._fit import PathIntervalFit, _canonical_snapshots
from ._core._numerics import IntervalFit, make_basis
from ._core._guide import GuideConfig, LocalDriftGuide, calibrated_forecast, _validate_guide
from ._core._support import SupportConfig
from ._core._paths import PathConfig
from ._core.api import StageInterval
from ._core._guided_paths import build_guided_paths


def _device(device):
    if device not in ["cpu", "cuda"]:
        raise ValueError("device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    return device


def _fit_intervals(
    intervals, config, path_config, device, corrected_prior, max_iterations, progress
):
    config.validate()
    if config.max_iterations < 1:
        raise ValueError("The optimization chunk size must be positive")
    if max_iterations is not None and (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, int)
        or max_iterations < 1
    ):
        raise ValueError("max_iterations must be a positive integer or None")
    optimizer = Optimizer(
        intervals, config, _device(device), corrected_prior=corrected_prior
    )
    results = [
        optimizer.run(start, max_iterations, progress) for start in ["prior", "mixture"]
    ]
    selected = min(results, key=lambda result: (result["objective"], result["start"]))
    with torch.no_grad():
        for parameter, saved in zip(optimizer.parameters, selected["parameters"]):
            parameter.copy_(saved)
        _, outputs, boundary = optimizer.objective()
    trace = [
        dict(iteration=i, objective=value)
        for i, value in enumerate(selected["history"])
    ]
    fitted = []
    for original, state, output in zip(intervals, optimizer.states, outputs):
        old = original._fit
        paths = state["export_paths"]

        def array(value):
            return value.detach().cpu().numpy()

        shape = (state["n"], state["m"])
        kernel = sparse.csr_matrix(
            (array(output["prob"]), (paths.row, paths.col)), shape=shape
        )
        prior = sparse.csr_matrix(
            (array(state["prior"].exp()), (paths.row, paths.col)), shape=shape
        )
        coupling = sparse.csr_matrix(
            (array(output["mass"]), (paths.row, paths.col)), shape=shape
        )
        transform = state["adjustment_transform"]
        coefficients = np.linalg.lstsq(transform, array(state["theta"]), rcond=None)[0]
        basis = state["export_basis"]
        raw = basis.evaluate(old.target) @ coefficients
        source_weight = array(output["source"])
        offset = float(np.asarray(source_weight @ kernel).ravel() @ raw)
        np.testing.assert_allclose(
            raw - offset, array(output["g"]), atol=1e-8, rtol=1e-8
        )
        diagnostics = dict(
            old.diagnostics,
            joint_config=asdict(config),
            prior_variant=DENSITY_CORRECTED_PROPENSITY_TAG,
            final_objective=selected["objective"],
            iteration_stop_reason=selected["stop"],
        )
        endpoint = IntervalFit(
            old.source,
            old.target,
            source_weight,
            old.target_weight,
            old.delta_time,
            kernel,
            prior,
            array(output["g"]),
            coefficients,
            offset,
            basis,
            coupling,
            array(output["pred"]),
            trace,
            diagnostics,
        )
        fitted.append(replace(original, _fit=PathIntervalFit(endpoint, paths)))
    model = Model(
        fitted,
        trace,
        config,
        path_config,
    )
    model.fit_metadata = dict(
        selected_start=selected["start"],
        iterations=selected["iterations"],
        max_iterations_per_start=max_iterations,
        device=device,
        converged_last_50=selected["converged_last_50"],
        boundary=float(boundary),
        starts=[
            {k: v for k, v in result.items() if k != "parameters"} for result in results
        ],
    )
    model.validate()
    return model


def fit(
    snapshots,
    *,
    stage_names=None,
    config=None,
    guide_config=None,
    support_config=None,
    device="cpu",
    max_iterations=None,
    max_candidate_paths=10_000_000,
    max_geometry_bytes=2_000_000_000,
    progress=None,
    **input_options,
):
    """Fit CSPano to a .h5ad path, AnnData object or snapshots.

    max_iterations limits steps per start. None continues 2,000-step chunks
    until the final-50 relative-drop rule or line-search stopping condition.
    """
    from pathlib import Path

    if isinstance(snapshots, (str, Path)) or hasattr(snapshots, "obsm"):
        from .anndata import fit_anndata

        return fit_anndata(
            snapshots,
            stage_names=stage_names,
            config=config,
            guide_config=guide_config,
            support_config=support_config,
            device=device,
            max_iterations=max_iterations,
            max_candidate_paths=max_candidate_paths,
            max_geometry_bytes=max_geometry_bytes,
            progress=progress,
            **input_options,
        )
    if input_options:
        raise TypeError(
            f"AnnData input options require a .h5ad path or AnnData object: {sorted(input_options)}"
        )
    _device(device)
    config = config or FitConfig()
    config.validate()
    snapshots = _canonical_snapshots(snapshots)
    names = (
        list(stage_names)
        if stage_names is not None
        else [f"t{i}" for i in range(len(snapshots))]
    )
    if (
        len(names) != len(snapshots)
        or len(set(names)) != len(names)
        or any(not isinstance(name, str) or not name.strip() for name in names)
    ):
        raise ValueError("Provide one unique nonempty stage name per snapshot")
    guide_config = guide_config or GuideConfig()
    _validate_guide(guide_config)
    support_config = support_config or SupportConfig()
    support_config.validate()
    for value in [max_candidate_paths, max_geometry_bytes]:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("Geometry budgets must be positive integers")
    # Build fixed candidate geometry before joint fitting of the distribution chain.
    guide = LocalDriftGuide(snapshots, guide_config)
    intervals = []
    stored = 0
    initial_weight = snapshots[0].weight
    for k, (source, target) in enumerate(zip(snapshots[:-1], snapshots[1:])):
        forecast, record = calibrated_forecast(guide, source, target)
        paths, prior = build_guided_paths(
            source,
            target,
            forecast,
            guide,
            record["selected_clock"],
            prior_log_cost_scale=config.prior_log_cost_scale,
            support_config=support_config,
            max_candidate_paths=max_candidate_paths,
            max_geometry_bytes=max_geometry_bytes - stored,
        )
        stored += paths.storage_report()["stored_array_bytes"]
        paths.diagnostics["expression_clock_calibration"] = record
        prediction = np.asarray(initial_weight @ prior).ravel()
        basis = make_basis(target.position, config.n_g_basis)
        coupling = sparse.diags(initial_weight) @ prior
        endpoint = IntervalFit(
            source.position,
            target.position,
            initial_weight,
            target.weight,
            target.time - source.time,
            prior,
            prior,
            np.zeros(len(target.position)),
            np.zeros(len(basis.centers)),
            0.0,
            basis,
            coupling,
            prediction,
            [],
            paths.diagnostics,
        )
        intervals.append(
            StageInterval(
                names[k],
                names[k + 1],
                source.time,
                target.time,
                source.cell_id,
                target.cell_id,
                PathIntervalFit(endpoint, paths),
            )
        )
        initial_weight = prediction
        if progress:
            progress(dict(phase="geometry", interval=k, routes=len(paths.row)))
    path_config = PathConfig(
        candidate_neighbors=support_config.forward_neighbors,
        reverse_neighbors=support_config.reverse_neighbors,
    )
    return _fit_intervals(
        intervals, config, path_config, device, False, max_iterations, progress
    )


def refit(model, *, config=None, device="cpu",
          max_iterations=..., progress=None):
    """Fit again using saved candidate paths and the original fitting configuration.

    Pass a FitConfig to change optimization settings. Input preprocessing and
    path construction are not repeated. The saved per-start iteration limit
    is inherited unless explicitly overridden; pass None to remove the limit.
    """
    if not isinstance(model, Model):
        model = Model.load(model)
    model.validate()
    if config is None:
        config = FitConfig(**asdict(model.joint_config))
    if max_iterations is ...:
        max_iterations = model.fit_metadata.get("max_iterations_per_start")
    if config.prior_log_cost_scale != model.joint_config.prior_log_cost_scale:
        raise ValueError("Changing prior_log_cost_scale requires a new fit from input data")
    corrected = [i.diagnostics.get("prior_variant") == DENSITY_CORRECTED_PROPENSITY_TAG for i in model.intervals]
    if any(corrected) and not all(corrected):
        raise ValueError("Mixed corrected and uncorrected interval priors")
    result = _fit_intervals(
        model.intervals,
        config,
        model.path_config,
        device,
        all(corrected),
        max_iterations,
        progress,
    )
    result.coordinate_map = getattr(model, "coordinate_map", {})
    if "input_binding" in model.fit_metadata:
        result.fit_metadata["input_binding"] = model.fit_metadata["input_binding"]
    return result
