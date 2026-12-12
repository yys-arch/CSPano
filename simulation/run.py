"""Reproduce the manuscript simulation using CSPano.

Run from the repository root. See this directory's README for data definitions.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

HERE = Path(__file__).resolve().parent
NAMES = ["P", "I", "A", "B", "C"]
GENES = ["A", "R", "B", "C"]
GROUPS = [[0], list(range(1, 6)), list(range(6, 11)), list(range(11, 16)), list(range(16, 21))]


def load_npz(name):
    with np.load(HERE / "data" / name, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def activation(z, threshold=1.):
    power = (np.asarray(z) / threshold) ** 4
    return power / (1 + power)


def rhs(z, t, mechanism, signal=None):
    a, r, b, c = np.moveaxis(np.asarray(z), -1, 0)
    d = expit((t - 1.5) / .8) if signal is None else signal
    if mechanism == "progression":
        return np.stack([.12 + 1.6 * d - a, .15 + .9 * activation(a) - r,
                         .03 + .5 * activation(r) - b, .03 + .4 * activation(b) - c], axis=-1)
    ha, hr, hb, hc = np.moveaxis(activation(z), -1, 0)
    gate = activation(r, 1.7)
    fa = .05 + (.5 + 3.5 * d * ha) * (1 - hr) - a
    fr = .05 + (.5 + 3.5 * d * hr) * (1 - ha) - r
    if mechanism == "branch3":
        fb = .03 + gate * (.5 + 3.5 * hb) * (1 - hc) - .85 * b
        fc = .03 + gate * (.5 + 3.5 * hc) * (1 - hb) - .85 * c
    else:
        fb = .03 + gate * .5 - .85 * b
        fc = .03 + gate * .5 - .85 * c
    return np.stack([fa, fr, .85 * fb, .85 * fc], axis=-1)


def labels(x, ref):
    return np.linalg.norm(np.log1p(x)[..., None, :] - np.log1p(ref), axis=-1).argmin(axis=-1)


def field(x, time):
    # Preserve the exact time rescaling and B/C operation order in the original source.
    value = rhs(x, time / 2, "branch3") / 2
    value[..., 2:] *= 2
    return value


def verify_data():
    records = json.loads((HERE / "PROVENANCE.json").read_text(encoding="utf-8"))
    for relative, record in records["frozen_files"].items():
        path = HERE / relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"], relative
    observed = load_npz("SIMULATION_TRUTH.npz")
    quarter = load_npz("QUARTER_TIME_TRUTH.npz")
    assert observed["expression"].shape == (21, 1000, 4)
    assert quarter["expression"].shape == (81, 1000, 4)
    np.testing.assert_allclose(quarter["expression"][::4], observed["expression"], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(quarter["measured"][::4], observed["measured"])
    np.testing.assert_array_equal(quarter["label"][::4], observed["label"])
    print(json.dumps({"frozen_files_verified": len(records["frozen_files"]),
                      "observation_times": 21, "held_out_times": 60, "cells_per_time": 1000}))


def regenerate(output):
    from sklearn.decomposition import PCA

    frozen = load_npz("SIMULATION_TRUTH.npz")
    reference = frozen["reference"]
    initial = reference[0] * np.exp(np.random.default_rng(1101).normal(0, .22, (1000, 4)) - .22**2 / 2)
    x = initial.copy()
    saved = [x.copy()]
    for step in range(2000):
        time = step * .01
        k1 = field(x, time)
        k2 = field(x + .005 * k1, time + .005)
        k3 = field(x + .005 * k2, time + .005)
        k4 = field(x + .01 * k3, time + .01)
        x += .01 * (k1 + 2*k2 + 2*k3 + k4) / 6
        assert np.isfinite(x).all() and (x >= 0).all()
        if (step + 1) % 25 == 0:
            saved.append(x.copy())
    latent = np.asarray(saved)
    integer = latent[::4]
    measured = integer * np.exp(np.random.default_rng(2026110201).normal(0, .15, integer.shape) - .15**2 / 2)
    measured[::2] = integer[::2] * np.exp(np.random.default_rng(101101).normal(0, .15, integer[::2].shape) - .15**2 / 2)
    pca = PCA(n_components=4, svd_solver="full")
    position = pca.fit_transform(np.log1p(measured.reshape(-1, 4)))
    scale = float(np.sqrt(position.var(axis=0).mean()))
    position = (position / scale).reshape(21, 1000, 4)
    velocity = np.asarray([field(integer[t], t) for t in range(21)])
    clean = (velocity / (1 + integer)) @ pca.components_.T / scale
    speed = np.linalg.norm(clean, axis=2)
    rms = float(np.sqrt(np.mean(speed**2)))
    sd = (.20 * speed + .01 * rms) / 2
    noisy = clean + np.random.default_rng(2026102406).normal(size=clean.shape) * sd[..., None]
    observed = dict(expression=integer, measured=measured, label=labels(integer, reference),
                    reference=reference, pca_mean=pca.mean_, pca_components=pca.components_,
                    coordinate_scale=np.asarray(scale), position=position,
                    clean_velocity=clean, noisy_velocity=noisy)
    # Use the supplied reference coordinate map for held-out evaluation data.
    times = np.arange(81) / 4
    internal = np.flatnonzero(np.arange(81) % 4)
    quarter_measured = latent.copy()
    quarter_measured[internal] *= np.exp(np.random.default_rng(2026110301).normal(0, .15, (60, 1000, 4)) - .15**2 / 2)
    quarter_measured[::4] = frozen["measured"]
    def transform(value):
        return (np.log1p(value) - frozen["pca_mean"]) @ frozen["pca_components"].T / frozen["coordinate_scale"]
    quarter = dict(time=times, expression=latent, measured=quarter_measured,
                   latent_position=transform(latent), measured_position=transform(quarter_measured),
                   clean_velocity=(np.asarray([field(a, t) for a, t in zip(latent, times)]) / (1+latent))
                                  @ frozen["pca_components"].T / frozen["coordinate_scale"],
                   label=labels(latent, reference), reference=reference,
                   pca_mean=frozen["pca_mean"], pca_components=frozen["pca_components"],
                   coordinate_scale=frozen["coordinate_scale"])
    errors = {}
    for name, generated in [("SIMULATION_TRUTH.npz", observed), ("QUARTER_TIME_TRUTH.npz", quarter)]:
        original = load_npz(name)
        for key, value in generated.items():
            np.testing.assert_allclose(value, original[key], atol=1e-10, rtol=1e-10)
            errors[name + ":" + key] = float(np.max(np.abs(value - original[key])))
        np.savez_compressed(output / name, **generated)
    (output / "REGENERATION_CHECK.json").write_text(json.dumps(errors, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"regeneration_verified": True, "max_absolute_error": max(errors.values())}))


def fit(output, device, max_iterations):
    import torch
    import cspano as cp

    torch.set_num_threads(2)
    if cp.GuideConfig().clock_grid != (.5, .75, 1., 1.25, 1.5, 2.):
        raise ValueError("This benchmark requires the documented CSPano 1.0 clock grid")
    data = load_npz("SIMULATION_TRUTH.npz")
    snapshots = [cp.Snapshot(data["position"][k], data["noisy_velocity"][k],
                            np.full(1000, .001), np.ones(1000), float(k),
                            np.array([f"dt1_s1101_t{k:02d}_obs{i:04d}" for i in range(1000)]))
                 for k in range(21)]
    # No state labels, true concentrations, true velocities or internal times enter fit().
    model = cp.fit(snapshots, stage_names=[f"t{k}" for k in range(21)], device=device,
                   max_iterations=max_iterations,
                   progress=lambda event: print(json.dumps(event), flush=True))
    model.save(output / "model")
    print(json.dumps({"model": str(output / "model"), "fit_metadata": model.fit_metadata}))


def evaluate(model_path, output):
    import cspano as cp

    model = cp.Model.load(model_path)
    observed = load_npz("SIMULATION_TRUTH.npz")
    truth = load_npz("QUARTER_TIME_TRUTH.npz")
    assert len(model.intervals) == 20
    for k, interval in enumerate(model.intervals):
        np.testing.assert_array_equal(interval.source_ids, [f"dt1_s1101_t{k:02d}_obs{i:04d}" for i in range(1000)])
        np.testing.assert_array_equal(interval.target_ids, [f"dt1_s1101_t{k+1:02d}_obs{i:04d}" for i in range(1000)])
        np.testing.assert_allclose(interval._fit.source, observed["position"][k], atol=1e-12)
        np.testing.assert_allclose(interval._fit.target, observed["position"][k+1], atol=1e-12)
    mean_rows, state_rows = [], []
    for index in np.flatnonzero(np.arange(81) % 4):
        time = float(truth["time"][index])
        means, state_mass, total = np.zeros(4), np.zeros(5), 0.
        for positions, _, weights in model.iter_state_distribution(time):
            log_expression = positions * truth["coordinate_scale"] @ truth["pca_components"] + truth["pca_mean"]
            means += weights @ np.expm1(log_expression)
            labels = np.linalg.norm(log_expression[:, None, :] - np.log1p(truth["reference"]), axis=2).argmin(axis=1)
            state_mass += np.bincount(labels, weights=weights, minlength=5)
            total += float(weights.sum())
        np.testing.assert_allclose(total, 1, atol=1e-10)
        true_mean = truth["expression"][index].mean(axis=0)
        true_mass = np.bincount(truth["label"][index], minlength=5) / 1000
        for j, gene in enumerate(GENES):
            mean_rows.append(dict(time=time, gene=gene, predicted=means[j], truth=true_mean[j], residual=means[j]-true_mean[j]))
        for j, state in enumerate(NAMES):
            state_rows.append(dict(time=time, state=state, predicted=state_mass[j], truth=true_mass[j], residual_pp=100*(state_mass[j]-true_mass[j])))
    pd.DataFrame(mean_rows).to_csv(output / "mean_concentrations.tsv", sep="\t", index=False)
    pd.DataFrame(state_rows).to_csv(output / "state_proportions.tsv", sep="\t", index=False)
    summary = {}
    for name, rows, group, residual in [("mean_concentration_errors", mean_rows, "gene", "residual"),
                                         ("state_proportion_errors", state_rows, "state", "residual_pp")]:
        table = pd.DataFrame(rows)
        result = table.groupby(group)[residual].agg(validation_times="count", MAE=lambda x: abs(x).mean(), RMSE=lambda x: np.sqrt(np.mean(x*x)))
        result.to_csv(output / (name + ".tsv"), sep="\t")
        summary[name] = result.reset_index().to_dict("records")
    indicators = np.eye(5)[observed["label"]]
    edges = []
    for stage, (left, right) in enumerate(zip(GROUPS[:-1], GROUPS[1:])):
        denominator = indicators[left].mean(axis=(0, 1))
        joint, true_joint = np.zeros((5, 5)), np.zeros((5, 5))
        for target in right:
            message = indicators[target].copy()
            for source in range(target-1, min(left)-1, -1):
                message = model.intervals[source].T @ message
                if source in left:
                    joint += indicators[source].T @ message / (1000*len(left)*len(right))
                    true_joint += indicators[source].T @ indicators[target] / (1000*len(left)*len(right))
        fitted = np.divide(joint, denominator[:, None], out=np.full((5,5), np.nan), where=denominator[:, None]>0)
        actual = np.divide(true_joint, denominator[:, None], out=np.full((5,5), np.nan), where=denominator[:, None]>0)
        for i, source in enumerate(NAMES):
            for j, target in enumerate(NAMES):
                edges.append(dict(stage_pair=stage, source=source, target=target, true_K=actual[i,j], K=fitted[i,j]))
    pd.DataFrame(edges).to_csv(output / "stage_transitions.tsv", sep="\t", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify-data")
    for command in ["regenerate", "fit", "evaluate"]:
        sub = commands.add_parser(command)
        sub.add_argument("--output", required=True, type=Path, help="New output directory")
        if command == "fit":
            sub.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
            sub.add_argument("--max-iterations", type=int, default=None)
        if command == "evaluate":
            sub.add_argument("--model", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "verify-data":
        verify_data()
        return
    if hasattr(args, "max_iterations") and args.max_iterations is not None and args.max_iterations < 1:
        parser.error("--max-iterations must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.command == "regenerate": regenerate(args.output)
    elif args.command == "fit": fit(args.output, args.device, args.max_iterations)
    else: evaluate(args.model, args.output)


if __name__ == "__main__":
    main()
