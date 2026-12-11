"""Monotone two-start optimization with the final-model stopping rule."""

import time
import copy
import numpy as np
import torch

from ._objective import Objective, row_log_softmax
from ._core._numerics import make_basis, graph_edges
from ._core._fit import _smoothing


class Optimizer(Objective):
    def __init__(self, intervals, config, device, *, corrected_prior):
        self.settings = vars(config)
        self.states = []
        self.parameters = []
        for interval in intervals:
            fit = interval._fit
            paths = copy.copy(fit.paths)
            paths.audit = dict(fit.paths.audit)

            def tensor(value):
                return torch.as_tensor(value, dtype=torch.float64, device=device)

            row = torch.as_tensor(paths.row, device=device)
            col = torch.as_tensor(paths.col, device=device)
            prior = np.asarray(fit.prior_kernel[paths.row, paths.col]).ravel()
            logprior = tensor(np.log(prior))
            if not corrected_prior:
                from scipy.spatial.distance import cdist

                density = np.empty(len(fit.target))
                width = paths.audit["endpoint_bandwidth"]
                for start in range(0, len(density), 512):
                    stop = min(start + 512, len(density))
                    distance = cdist(fit.target[start:stop], fit.target, "sqeuclidean")
                    density[start:stop] = (
                        np.exp(-0.5 * distance / width**2) @ fit.target_weight
                    )
                logprior = row_log_softmax(
                    logprior - tensor(np.log(density[paths.col])), row, len(fit.source)
                )
                energy = config.prior_log_cost_scale * np.log1p(
                    paths.route_cost
                ) + np.log(density[paths.col])
                minimum = np.full(len(fit.source), np.inf)
                np.minimum.at(minimum, paths.row, energy)
                paths.route_cost = np.expm1(
                    (energy - minimum[paths.row]) / config.prior_log_cost_scale
                )
            basis = make_basis(fit.target, config.n_g_basis)
            features = basis.evaluate(fit.target)
            orthogonal, transform = np.linalg.qr(features, mode="reduced")
            if np.linalg.matrix_rank(transform) < transform.shape[0]:
                left, singular, right = np.linalg.svd(features, full_matrices=False)
                rank = np.linalg.matrix_rank(features)
                orthogonal = left[:, :rank]
                transform = singular[:rank, None] * right[:rank]
            scale = np.sqrt(len(features))
            orthogonal *= scale
            transform /= scale
            projection = (
                np.random.default_rng(config.feature_seed).normal(
                    size=(fit.source.shape[1], config.direction_features)
                )
                * 2
            )
            tangents = []
            for arrival in [False, True]:
                endpoint = paths.last_tangent if arrival else paths.first_tangent
                blocks = []
                for start in range(0, len(paths.row), 8192):
                    unit = endpoint[start : start + 8192]
                    phase = unit @ projection
                    blocks.append(
                        np.column_stack([np.sin(phase), np.cos(phase)])
                        * (np.linalg.norm(unit, axis=1, keepdims=True) > 1e-10)
                    )
                tangents.append(tensor(np.concatenate(blocks)))
            graph_row, graph_col, graph_weight = graph_edges(fit.target)
            smoothing = _smoothing(fit.target).tocoo()
            smoother = torch.sparse_coo_tensor(
                np.array([smoothing.row, smoothing.col]),
                smoothing.data,
                smoothing.shape,
                dtype=torch.float64,
                device=device,
                check_invariants=True,
            ).coalesce()
            logits = logprior.detach().clone().requires_grad_(True)
            theta = tensor(np.zeros(orthogonal.shape[1])).requires_grad_(True)
            state = dict(
                n=len(fit.source),
                m=len(fit.target),
                r=row,
                c=col,
                dt=fit.delta_time,
                q=tensor(fit.target_weight),
                initial_p=tensor(fit.source_weight),
                prior=logprior.detach(),
                local_cost=tensor(paths.local_direction_cost),
                gr=torch.as_tensor(graph_row, device=device),
                gc=torch.as_tensor(graph_col, device=device),
                gw=tensor(graph_weight),
                basis=tensor(orthogonal),
                logits=logits,
                theta=theta,
                first=tangents[0],
                last=tangents[1],
                smoothing=smoother,
                growth_transform=transform,
                export_basis=basis,
                export_paths=paths,
            )
            self.states.append(state)
            self.parameters.extend([theta, logits])

    def _search(self, original, directions, value, attempts, strict):
        step = self.settings["learning_rate"]
        with torch.no_grad():
            for _ in range(attempts):
                for parameter, old, direction in zip(
                    self.parameters, original, directions
                ):
                    parameter.copy_(old - step * direction)
                proposed = self.objective()[0]
                accepted = torch.isfinite(proposed) and (
                    float(proposed) < value if strict else float(proposed) <= value
                )
                if accepted:
                    return True
                step *= 0.5
            for parameter, old in zip(self.parameters, original):
                parameter.copy_(old)
        return False

    def run(self, start, max_iterations=None, progress=None):
        with torch.no_grad():
            for state in self.states:
                probability = state["prior"].exp()
                if start == "mixture":
                    degree = torch.bincount(state["r"], minlength=state["n"]).to(
                        torch.float64
                    )
                    probability = 0.75 * probability + 0.25 / degree[state["r"]]
                state["logits"].copy_(probability.log())
                state["theta"].zero_()
        history = []
        started = time.monotonic()
        iteration = 0
        stop = "budget"
        fallback_count = 0
        while True:
            momentum = [torch.zeros_like(p) for p in self.parameters]
            variance = [torch.zeros_like(p) for p in self.parameters]
            chunk_history = []
            chunk_steps = self.settings["max_iterations"]
            if max_iterations is not None:
                chunk_steps = min(chunk_steps, max_iterations - iteration)
            for local_iteration in range(chunk_steps + 1):
                values = self.objective()
                value = float(values[0].detach())
                if not np.isfinite(value):
                    raise FloatingPointError("Nonfinite objective")
                chunk_history.append(value)
                if local_iteration or not history:
                    history.append(value)
                if progress and local_iteration % 10 == 0:
                    progress(dict(start=start, iteration=iteration, objective=value))
                minimum = 500 if iteration == local_iteration else 50
                if local_iteration >= minimum:
                    relative_drop = (chunk_history[-51] - value) / max(
                        abs(chunk_history[-51]), 1e-300
                    )
                    if relative_drop <= 1e-4:
                        stop = "final50_relative_drop"
                        break
                if local_iteration == chunk_steps:
                    break
                gradient = torch.autograd.grad(values[0], self.parameters)
                if not all(torch.isfinite(g).all() for g in gradient):
                    raise FloatingPointError("Nonfinite gradient")
                step_number = local_iteration + 1
                for mean, variance_value, grad in zip(momentum, variance, gradient):
                    mean.mul_(0.9).add_(grad, alpha=0.1)
                    variance_value.mul_(0.999).addcmul_(grad, grad, value=0.001)
                directions = [
                    (mean / (1 - 0.9**step_number))
                    / (torch.sqrt(var / (1 - 0.999**step_number)) + 1e-8)
                    for mean, var in zip(momentum, variance)
                ]
                if sum(float((g * d).sum()) for g, d in zip(gradient, directions)) <= 0:
                    directions = gradient
                original = [p.detach().clone() for p in self.parameters]
                accepted = self._search(original, directions, value, 15, False)
                if not accepted:
                    accepted = self._search(original, gradient, value, 20, True)
                    if accepted:
                        fallback_count += 1
                        for mean, var in zip(momentum, variance):
                            mean.zero_()
                            var.zero_()
                if not accepted:
                    stop = "line_search_stalled_after_gradient_fallback"
                    break
                iteration += 1
            if stop != "budget" or (
                max_iterations is not None and iteration >= max_iterations
            ):
                break
        final50 = None
        if len(history) >= 51:
            final50 = (history[-51] - history[-1]) / max(abs(history[-51]), 1e-300)
        return dict(
            start=start,
            objective=history[-1],
            iterations=iteration,
            stop=stop,
            final50_relative_drop=final50,
            final50_gate_pass=final50 is not None and final50 <= 1e-4,
            gradient_fallbacks=fallback_count,
            seconds=time.monotonic() - started,
            history=history,
            parameters=[p.detach().clone() for p in self.parameters],
        )
