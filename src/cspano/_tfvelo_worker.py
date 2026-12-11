"""Run the upstream TFvelo estimator in an isolated interpreter."""

import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--network", required=True)
    parser.add_argument("--source")
    parser.add_argument("--max-iter", type=int, default=5)
    parser.add_argument("--time-points", type=int, default=200)
    parser.add_argument("--max-targets", type=int, default=256)
    args = parser.parse_args()
    # A direct worker launch must resolve the external AnnData distribution.
    script_directory = Path(__file__).resolve().parent
    sys.path[:] = [
        entry for entry in sys.path if Path(entry or ".").resolve() != script_directory
    ]
    import anndata as ad
    import numpy as np
    import pandas as pd
    import scanpy as sc
    import matplotlib
    import matplotlib.cbook as cbook
    from scipy import sparse, stats
    from threadpoolctl import threadpool_limits

    # Compatibility aliases stay inside this subprocess.
    if not hasattr(sc, "read"):
        sc.read = ad.read_h5ad
    if not hasattr(cbook, "mplDeprecation"):
        cbook.mplDeprecation = matplotlib.MatplotlibDeprecationWarning
    for matrix_type in [sparse.csr_matrix, sparse.csc_matrix, sparse.coo_matrix]:
        if not hasattr(matrix_type, "A"):
            matrix_type.A = property(lambda value: value.toarray())
    if args.source:
        source = Path(args.source).resolve()
        sys.path.insert(
            0,
            str(
                source.parent
                if source.name == "TFvelo" and (source / "__init__.py").exists()
                else source
            ),
        )
    import TFvelo as TFv

    data = ad.read_h5ad(args.input)
    if not data.var_names.is_unique:
        raise ValueError("TFvelo requires unique gene names")
    counts = data.layers["total"]
    values = counts.data if sparse.issparse(counts) else np.asarray(counts)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("TFvelo requires finite nonnegative expression")
    data.obs = pd.DataFrame(index=data.obs_names.copy())
    data.uns.clear()
    data.obsm.clear()
    data.obsp.clear()
    data.varm.clear()
    genes = {gene: i for i, gene in enumerate(data.var_names)}
    links = {}
    lines = Path(args.network).read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t") if lines else []
    normalized = [word.strip().lower() for word in header]
    if "tf" in normalized and "target" in normalized:
        ti, gi = normalized.index("tf"), normalized.index("target")
        pairs = [
            (fields[ti], fields[gi])
            for fields in [line.split("\t") for line in lines[1:]]
            if len(fields) > max(ti, gi)
        ]
    else:
        pairs = [
            (fields[0].split()[0], target)
            for fields in [line.split("\t") for line in lines]
            if len(fields) >= 3
            for target in fields[2:]
        ]
    detected = np.asarray((counts > 0).sum(axis=0)).ravel()
    for tf, target in pairs:
        if (
            tf in genes
            and target in genes
            and tf != target
            and detected[genes[tf]] >= np.ceil(0.01 * data.n_obs)
        ):
            relation = links.setdefault(target, {})
            relation[tf] = relation.get(tf, 0) + 1
    if not links:
        raise ValueError(
            "No matching TF-target pairs. Supply TF/target TSV headers or ChEA GMT with matching gene identifiers"
        )
    components = min(30, data.n_obs - 1, data.n_vars - 1)
    data.X = counts.copy()
    sc.pp.log1p(data)
    sc.pp.pca(data, n_comps=components, svd_solver="arpack", random_state=20261020)
    neighbors = min(30, data.n_obs - 1)
    sc.pp.neighbors(
        data,
        n_neighbors=neighbors,
        n_pcs=components,
        use_rep="X_pca",
        random_state=20261020,
    )
    TFv.pp.moments(data, n_neighbors=neighbors, n_pcs=components, use_rep="X_pca")
    moments = np.asarray(data.layers["M_total"])
    selected, metadata = [], {}
    order = sorted(
        links,
        key=lambda gene: (-float(np.var(np.log1p(moments[:, genes[gene]]))), gene),
    )
    for gene in order:
        tf_names = [
            tf
            for tf, weight in sorted(
                links[gene].items(), key=lambda item: (-item[1], item[0])
            )[:99]
        ]
        y = moments[:, genes[gene]]
        x = moments[:, [genes[tf] for tf in tf_names]]
        mask = (x > 0).any(axis=1) & (y > 0)
        if mask.sum() > 2:
            upper = np.percentile(y[mask], 99)
            if upper > 0:
                mask &= y <= upper
            if mask.any():
                mask &= y > np.max(y[mask]) / 10
        if mask.sum() <= max(5 * len(tf_names), 30) or np.std(y[mask]) <= 1e-8:
            continue
        entries = []
        for tf in tf_names:
            z = moments[:, genes[tf]]
            joint = (z > 0.1) & (y > 0.1)
            variable = (
                joint.sum() >= 2 and np.ptp(z[joint]) > 0 and np.ptp(y[joint]) > 0
            )
            correlation = (
                float(stats.spearmanr(z[joint], y[joint]).statistic)
                if variable
                else 0.0
            )
            entries.append((tf, correlation))
        selected.append(gene)
        metadata[gene] = entries
        if len(selected) >= args.max_targets:
            break
    if not selected:
        raise ValueError(
            "No identifiable TFvelo targets under the application screening rule"
        )
    output_velocity = np.zeros(data.shape)
    valid_genes = np.zeros(data.n_vars, dtype=bool)
    parameters = dict(
        max_iter=args.max_iter,
        n_time_points=args.time_points,
        max_n_TF=99,
        WX_method="lsq_linear",
        WX_thres=20,
        fit_scaling=True,
        use_raw=False,
        init_weight_method="correlation",
        n_jobs=1,
        backend="threading",
    )
    for batch_index, start in enumerate(range(0, len(selected), 8)):
        targets = selected[start : start + 8]
        needed = set(targets) | {tf for gene in targets for tf, rho in metadata[gene]}
        batch = data[:, [gene for gene in data.var_names if gene in needed]].copy()
        batch.obsm.clear()
        batch.obsp.clear()
        batch.uns.clear()
        batch.varm.clear()
        local = {gene: i for i, gene in enumerate(batch.var_names)}
        width = max(len(metadata[gene]) for gene in targets)
        batch.var["n_TFs"] = 0
        batch.varm["TFs_id"] = np.full((batch.n_vars, width), -1, dtype=int)
        batch.varm["TFs_correlation"] = np.zeros((batch.n_vars, width))
        batch.varm["knockTF_Log2FC"] = np.zeros((batch.n_vars, width))
        for gene in targets:
            i = local[gene]
            batch.var.loc[gene, "n_TFs"] = len(metadata[gene])
            for j, (tf, rho) in enumerate(metadata[gene]):
                batch.varm["TFs_id"][i, j] = local[tf]
                batch.varm["TFs_correlation"][i, j] = rho
        np.random.seed(20261020 + batch_index)
        with threadpool_limits(limits=1):
            TFv.tl.recover_dynamics(
                batch,
                var_names=targets,
                n_top_genes=len(targets),
                return_model=False,
                **parameters
            )
        columns = [local[gene] for gene in targets]
        scale = batch.var.loc[targets, "fit_scaling_y"].to_numpy(dtype=float)
        if not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("TFvelo produced invalid target scaling")
        velocity = (
            np.asarray(batch.layers["velo_hat"][:, columns], dtype=float)
            / scale[None, :]
        )
        if not np.isfinite(velocity).all():
            raise ValueError("TFvelo produced nonfinite gene velocities")
        for j, gene in enumerate(targets):
            output_velocity[:, genes[gene]] = velocity[:, j]
            valid_genes[genes[gene]] = np.linalg.norm(velocity[:, j]) > 1e-12
    if not valid_genes.any():
        raise ValueError("TFvelo produced no nonzero identifiable velocity channels")
    data.layers["velocity"] = output_velocity
    data.var["velocity_genes"] = valid_genes
    data.uns.clear()
    data.obsm.clear()
    data.obsp.clear()
    data.varm.clear()
    source_digest = hashlib.sha256()
    source_root = Path(TFv.__file__).resolve().parent
    for source_file in sorted(source_root.rglob("*.py")):
        source_digest.update(source_file.relative_to(source_root).as_posix().encode())
        source_digest.update(source_file.read_bytes())
    data.uns["cspano_tfvelo"] = dict(
        targets=selected,
        parameters=json.dumps(parameters),
        resource_sha256=hashlib.sha256(Path(args.network).read_bytes()).hexdigest(),
        source_sha256=source_digest.hexdigest(),
    )
    data.write_h5ad(args.output)


if __name__ == "__main__":
    main()
