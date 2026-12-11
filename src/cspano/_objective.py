"""The CSPano distribution recurrence and fitting objective."""

import torch


def row_log_softmax(logits, row, n):
    """Normalize retained edge logits over the destinations of each source cell."""
    maxima = logits.new_full((n,), -torch.inf)
    maxima.scatter_reduce_(0, row, logits, reduce="amax", include_self=True)
    unnormalized = torch.exp(logits - maxima[row])
    sums = logits.new_zeros(n).index_add(0, row, unnormalized)
    return logits - maxima[row] - torch.log(sums[row])


def scatter(values, index, features, n):
    """Sum weighted edge features at their indexed endpoints."""
    result = values.new_zeros((n, features.shape[1]))
    return result.index_add(0, index, values[:, None] * features)


class Objective:
    def objective(self):
        """Propagate probability mass and evaluate the loss across all intervals."""
        terms = []
        outputs = []
        source = self.states[0]["initial_p"]
        for state in self.states:
            # Each edge stores the indices of one source cell and one target cell.
            row, col = state["r"], state["c"]
            observed_target = state["q"]

            # T is conditional on the source cell. Transported mass is (pT)_j.
            log_kernel = row_log_softmax(state["logits"], row, state["n"])
            kernel = log_kernel.exp()
            transported = torch.zeros_like(observed_target).index_add(
                0, col, source[row] * kernel
            )

            # Center the target log-mass adjustment term M under the transported mass.
            raw_adjustment = state["basis"] @ state["theta"]
            g = raw_adjustment - torch.dot(transported, raw_adjustment)

            # C_ij is proportional to p_i T_ij exp(M_j), normalized over the interval.
            log_mass = torch.log(source[row]) + log_kernel + g[col]
            coupling_mass = torch.softmax(log_mass, dim=0)
            predicted_target = torch.zeros_like(observed_target).index_add(
                0, col, coupling_mass
            )

            # Penalize departures from the fixed transition propensity matrix R.
            kernel_kl = torch.sum(source[row] * kernel * (log_kernel - state["prior"]))

            magnitude = torch.zeros((), dtype=torch.float64, device=observed_target.device)
            for fraction, weight in [(0.0, 0.25), (0.5, 0.5), (1.0, 0.25)]:
                current = torch.softmax(
                    torch.log(transported.clamp_min(1e-300)) + fraction * g, dim=0
                )
                centered = g - torch.dot(current, g)
                magnitude = (
                    magnitude + weight * torch.sum(current * centered**2) / state["dt"]
                )
            smooth = torch.sum(
                state["gw"] * (g[state["gr"]] - g[state["gc"]]) ** 2
            ) / state["dt"]

            # For directional readouts, normalize T_ij exp(M_j) within each source row.
            descendant = torch.exp(
                row_log_softmax(log_kernel + g[col], row, state["n"])
            )
            direction = torch.sum(
                source[row] * 0.5 * (kernel + descendant) * state["local_cost"]
            )
            # Match the predicted target distribution to the observed weights q.
            observation_kl = torch.sum(
                observed_target
                * (torch.log(observed_target) - torch.log(predicted_target.clamp_min(1e-300)))
            )
            incoming = scatter(coupling_mass, col, state["last"], state["m"]) / (
                predicted_target[:, None].clamp_min(1e-300)
            )
            outgoing = scatter(descendant, row, state["first"], state["n"])
            loss = (
                observation_kl
                + self.settings["kernel_penalty"] * kernel_kl
                + self.settings["g_magnitude_penalty"] * magnitude
            )
            loss = (
                loss
                + self.settings["g_smoothness_penalty"] * smooth
                + self.settings["local_direction_penalty"] * direction
            )
            terms.append(loss)
            outputs.append(
                dict(
                    prob=kernel,
                    pred=predicted_target,
                    g=g,
                    mass=coupling_mass,
                    source=source,
                    incoming=incoming,
                    outgoing=outgoing,
                    observation_KL=observation_kl,
                    kernel_KL=kernel_kl,
                    g_magnitude=magnitude,
                    g_smooth=smooth,
                    direction=direction,
                )
            )
            source = predicted_target

        # Compare incoming and outgoing direction profiles at shared time points.
        boundaries = []
        for i in range(len(outputs) - 1):
            left, right = outputs[i : i + 2]
            delta = self.states[i]["smoothing"] @ (left["incoming"] - right["outgoing"])
            boundaries.append(torch.sum(right["source"] * torch.mean(delta**2, dim=1)))
        boundary = (
            torch.stack(boundaries).mean()
            if boundaries
            else self.states[0]["q"].new_zeros(())
        )
        total = torch.stack(terms).mean() + self.settings["boundary_penalty"] * boundary
        return total, outputs, boundary
