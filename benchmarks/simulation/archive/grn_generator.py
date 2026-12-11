"""Freeze a continuous-GRN benchmark without reading any fitted model scores."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.optimize import root
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
# Use the immutable capture bundled with this standalone benchmark copy.
CAPTURE = ROOT / "capture"
MECHANISMS = ["branch3", "branch2", "progression"]
SEEDS = [1101, 1102, 1103, 1104, 1105]
N = 5000
# Full-data benchmark: retain every persistent cell at every observed time.
PER_TIME = N


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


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


def integrate(initial, mechanism, dt=.01):
    z = initial.copy()
    snapshots = [z.copy()]
    for k in range(int(round(10 / dt))):
        t = k * dt
        f1 = rhs(z, t, mechanism)
        f2 = rhs(z + dt * f1 / 2, t + dt / 2, mechanism)
        f3 = rhs(z + dt * f2 / 2, t + dt / 2, mechanism)
        f4 = rhs(z + dt * f3, t + dt, mechanism)
        z += dt * (f1 + 2 * f2 + 2 * f3 + f4) / 6
        if not np.isfinite(z).all() or (z < 0).any():
            raise FloatingPointError("Invalid concentration; do not clip or discard particles")
        if (k + 1) % int(round(1 / dt)) == 0:
            snapshots.append(z.copy())
    return np.array(snapshots)


def references(mechanism):
    if mechanism == "progression":
        center = np.array([.12, .15, .03, .03])
        path = integrate(center[None, :], mechanism)[:, 0]
        return ["Early", "Intermediate", "Late"], path[[0, 5, 10]], []
    roots = []
    for a in [.05, .55, 1.2, 4.]:
        for r in [.05, .55, 1.2, 4.]:
            for b, c in [(.04, .04), (1., 1.), (4., .04), (.04, 4.)]:
                fit = root(lambda x: rhs(x, 10., mechanism, signal=1.), [a, r, b, c])
                z = fit.x
                if not fit.success or (z < 0).any() or np.max(np.abs(rhs(z, 10., mechanism, 1.))) > 1e-7:
                    continue
                if any(np.linalg.norm(z - old["expression"]) < 1e-4 for old in roots):
                    continue
                eps = 1e-5
                jac = np.column_stack([(rhs(z + eps * e, 10., mechanism, 1.) - rhs(z - eps * e, 10., mechanism, 1.)) / (2 * eps) for e in np.eye(4)])
                eig = np.linalg.eigvals(jac)
                roots.append(dict(expression=z.tolist(), stable=bool((eig.real < 0).all()),
                                  max_real_eigenvalue=float(eig.real.max())))
    early = root(lambda x: rhs(x, 0., mechanism, signal=0.), [.5, .5, .04, .04])
    assert early.success and np.max(np.abs(rhs(early.x, 0., mechanism, 0.))) < 1e-7
    stable = [row for row in roots if row["stable"]]
    assert len(stable) == (3 if mechanism == "branch3" else 2), roots
    a = next(row["expression"] for row in stable if row["expression"][0] > row["expression"][1])
    if mechanism == "branch2":
        r = next(row["expression"] for row in stable if row["expression"][0] < row["expression"][1])
        return ["P", "A", "R"], np.array([early.x, a, r]), roots
    i = next(row["expression"] for row in roots if not row["stable"] and row["expression"][0] < row["expression"][1] / 2)
    b = next(row["expression"] for row in stable if row["expression"][1] > row["expression"][0] and row["expression"][2] > row["expression"][3])
    c = next(row["expression"] for row in stable if row["expression"][1] > row["expression"][0] and row["expression"][3] > row["expression"][2])
    return ["P", "I", "A", "B", "C"], np.array([early.x, i, a, b, c]), roots


def labels(x, ref):
    return np.linalg.norm(np.log1p(x)[..., None, :] - np.log1p(ref), axis=-1).argmin(axis=-1)


def temporal_guide(position):
    result = []
    for k, x in enumerate(position):
        target = position[k + 1] if k < 10 else position[k - 1]
        distance, ix = NearestNeighbors(n_neighbors=32).fit(target).kneighbors(x)
        bandwidth = np.maximum(distance[:, -1], 1e-12)
        w = np.exp(-.5 * (distance / bandwidth[:, None]) ** 2)
        w /= w.sum(axis=1, keepdims=True)
        barycenter = np.einsum("ij,ijk->ik", w, target[ix])
        result.append(barycenter - x if k < 10 else x - barycenter)
    return np.array(result)


def prepare_runtime():
    manifest = CAPTURE / "SOURCE_CAPTURE_MANIFEST.json"
    assert sha(manifest) == "1f3a7d22124051d4e727aae420a0a40498b39fb59414d5374a20abf3b9e12346"
    capture = json.loads(manifest.read_text())
    destination = ROOT / "runtime"
    destination.mkdir(exist_ok=False)
    for name, record in capture["source_map"].items():
        assert sha(CAPTURE / name) == record["sha256"], name
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(CAPTURE / name, target)
    for name in ["SOURCE_CAPTURE_MANIFEST.json", "run_likelihood_newdata.py", "NEW_DATA_USAGE.md"]:
        shutil.copyfile(CAPTURE / name, destination / name)
    source = (destination / "run_likelihood_newdata.py").read_text()
    old = "JointConfig(max_iterations=3 if args.smoke else 1200)"
    new = "JointConfig(max_iterations=3 if args.smoke else 6000)"
    assert source.count(old) == 1
    changed = source.replace(old, new)
    (destination / "benchmark_cli.py").write_text(changed)
    write(ROOT / "EXECUTION_WRAPPER.json", dict(original_cli_sha256=sha(destination / "run_likelihood_newdata.py"),
        wrapper_sha256=sha(destination / "benchmark_cli.py"), single_literal_substitution=dict(old=old, new=new),
        solver_objective_geometry_and_penalties_unchanged=True,
        captured_source_manifest_sha256=sha(manifest)))


def main():
    assert not (ROOT / "FREEZE.json").exists(), "Do not regenerate a frozen benchmark"
    assert not (ROOT / "data").exists(), "Preserve any incomplete preparation"
    write(ROOT / "PREPARATION_STATUS.json", dict(phase="generating", complete=False))
    prepare_runtime()
    jobs, checks, descriptors = [], [], {}
    for mechanism in MECHANISMS:
        names, ref, critical = references(mechanism)
        descriptors[mechanism] = dict(names=names, reference_expression=ref.tolist(), critical_points=critical,
            interpretation="fixed expression regions, not biological cell annotations")
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            center = np.array([.12, .15, .03, .03]) if mechanism == "progression" else ref[0]
            initial = center * np.exp(rng.normal(0., .22, (N, 4)) - .22 ** 2 / 2)
            latent = integrate(initial, mechanism)
            if seed == SEEDS[0]:
                fine = integrate(initial[:128], mechanism, dt=.005)
                error = float(np.max(np.abs(latent[:, :128] - fine)))
                assert error < 1e-6, (mechanism, error)
                checks.append(dict(mechanism=mechanism, rk4_half_step_max_error=error))
            noise = np.random.default_rng(seed + 100000)
            measured = latent * np.exp(noise.normal(0., .15, latent.shape) - .15 ** 2 / 2)
            truth_labels = labels(latent, ref)
            draw = np.random.default_rng(seed + 200000)
            particles = np.array([draw.choice(N, PER_TIME, replace=False) for _ in range(11)])
            observed = measured[np.arange(11)[:, None], particles]
            pca = PCA(n_components=4, svd_solver="full")
            position = pca.fit_transform(np.log1p(observed.reshape(-1, 4)))
            scale = float(np.sqrt(np.mean(np.var(position, axis=0))))
            position = (position / scale).reshape(11, PER_TIME, 4)
            estimated = temporal_guide(position)
            oracle = np.array([rhs(observed[k], k, mechanism) / (1 + observed[k]) @ pca.components_.T / scale for k in range(11)])
            case = f"{mechanism}_s{seed}"
            truth_dir = ROOT / "truth_only" / case
            truth_dir.mkdir(parents=True)
            np.savez_compressed(truth_dir / "latent.npz", expression=latent, label=truth_labels,
                measured=measured, sampled_particle=particles, pca_components=pca.components_,
                pca_mean=pca.mean_, coordinate_scale=scale,
                sampled_true_label=truth_labels[np.arange(11)[:, None], particles],
                observed_region_label=labels(observed, ref), oracle_guide=oracle)
            for condition, velocity in [("observation_only", estimated)] + ([("oracle", oracle)] if seed == SEEDS[0] else []):
                name = f"{case}_{condition}"
                folder = ROOT / "data" / name
                folder.mkdir(parents=True)
                stages = []
                for k in range(11):
                    file = f"snapshot_{k:03d}.npz"
                    ids = np.array([f"{name}_t{k:02d}_r{j:04d}" for j in range(PER_TIME)])
                    np.savez_compressed(folder / file, position=position[k], velocity=velocity[k],
                        weight=np.full(PER_TIME, 1 / PER_TIME), confidence=np.ones(PER_TIME),
                        time=float(k), cell_id=ids)
                    stages.append(dict(name=f"t{k}", time=k, file=file, sha256=sha(folder / file)))
                write(folder / "INPUT.json", dict(schema="OmniState_prepared_snapshots_v1",
                    coordinate_system="Shared PCA4 log1p measured concentrations, one global RMS scale",
                    time_units="simulation_time_units", velocity_units="coordinate_units_per_time_unit", stages=stages))
                jobs.append(dict(name=name, case=case, mechanism=mechanism, seed=seed, condition=condition,
                    input=f"data/{name}/INPUT.json", truth=f"truth_only/{case}/latent.npz"))
            print(json.dumps(dict(prepared=case, final_state_counts=np.bincount(truth_labels[-1], minlength=len(names)).tolist())), flush=True)
    write(ROOT / "MECHANISMS.json", descriptors)
    write(ROOT / "JOBS.json", jobs)
    write(ROOT / "GENERATOR_CHECKS.json", dict(passed=True, checks=checks,
        particle_count=N, snapshot_count=11, observation_sd=.15, process_noise=0,
        training_records_per_job=PER_TIME * 11, population_replicates_per_mechanism=len(SEEDS),
        no_model_scores_read=True, no_mechanism_or_seed_search=True))
    immutable = [p for p in ROOT.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                 and p.name != "PREPARATION_STATUS.json"]
    write(ROOT / "FREEZE.json", dict(files={str(p.relative_to(ROOT)): sha(p) for p in immutable},
        jobs=len(jobs), truth_local_only=True, selection="training objective only", scope="continuous concentrations"))
    write(ROOT / "PREPARATION_STATUS.json", dict(phase="frozen", complete=True, jobs=len(jobs)))


if __name__ == "__main__":
    main()
