"""AnnData input and the expression-plus-kinetic molecular representation."""

from dataclasses import dataclass
from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.utils.extmath import randomized_svd

from ._core._fit import Snapshot
from .inputs import sha


@dataclass
class PreparedAnnData:
    snapshots: list
    stage_names: list
    metadata: dict
    coordinate_map: dict


def _dense(matrix):
    return np.asarray(
        matrix.toarray() if sparse.issparse(matrix) else matrix, dtype=float
    )


def _times(values, mapping):
    if values.isna().any():
        raise ValueError("Collection times contain missing values")
    if mapping is not None:
        missing = set(values.astype(str)) - set(mapping)
        if missing:
            raise ValueError(f"Time mapping is missing labels {sorted(missing)}")
        numeric = np.array([mapping[str(value)] for value in values], dtype=float)
    else:
        converted = pd.to_numeric(values, errors="coerce")
        if converted.notna().all():
            numeric = converted.to_numpy(dtype=float)
        else:
            labels = values.astype(str)
            pattern = r"(?:D|E|day)[ _]?([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+))"
            matched = [
                re.fullmatch(pattern, label, flags=re.IGNORECASE) for label in labels
            ]
            if not all(matched):
                raise ValueError(
                    "Use numeric times, D/E/day labels, or provide time_mapping"
                )
            numeric = np.array([float(match.group(1)) for match in matched])
    if not np.isfinite(numeric).all() or len(np.unique(numeric)) < 2:
        raise ValueError("At least two finite collection times are required")
    return numeric


def _molecular_coordinates(adata, expression_layer, velocity_layer, n_pcs, n_kinetic):
    if expression_layer != "X" and expression_layer not in adata.layers:
        raise ValueError(f"Missing expression layer {expression_layer!r}")
    if velocity_layer not in adata.layers:
        raise ValueError(f"Missing velocity layer {velocity_layer!r}")
    moment = _dense(
        adata.X if expression_layer == "X" else adata.layers[expression_layer]
    )
    velocity = _dense(adata.layers[velocity_layer])
    if np.any(moment < 0) or not np.isfinite(moment).all():
        raise ValueError(
            "The expression layer must contain finite nonnegative linear expression"
        )
    gene_mask = (
        adata.var["velocity_genes"].fillna(False).to_numpy(dtype=bool)
        if "velocity_genes" in adata.var
        else np.isfinite(velocity).all(axis=0)
    )
    if not gene_mask.any() or not np.isfinite(velocity[:, gene_mask]).all():
        raise ValueError("Finite velocity genes are required")
    for value, name in [(n_pcs, "n_pcs"), (n_kinetic, "n_kinetic")]:
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < (1 if name == "n_pcs" else 0)
        ):
            raise ValueError(f"{name} has an invalid value")
    count = min(n_pcs, adata.n_obs - 1, adata.n_vars)
    if count < 1:
        raise ValueError("At least two cells and one expression feature are required")
    features = np.log1p(moment)
    pca = PCA(
        n_components=count,
        svd_solver="randomized",
        random_state=20261014,
        iterated_power=7,
    )
    pca.fit(features.astype(np.float32))
    mean = pca.mean_.astype(float)
    expression_basis = pca.components_.T.astype(float)
    centered = features - mean
    scale = float(np.sqrt(np.mean((centered @ expression_basis) ** 2)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(
            "Expression variation is required to construct molecular coordinates"
        )
    measured = velocity[:, gene_mask] / (1 + moment[:, gene_mask])
    kinetic_count = min(
        n_kinetic, int(gene_mask.sum()), adata.n_obs, adata.n_vars - count
    )
    loading = expression_basis
    energy = np.sum(measured * measured, axis=1)
    # Do not extend the basis when no cell has velocity above the confidence floor.
    if kinetic_count and np.any(energy > 1e-20):
        _, singular, right = randomized_svd(
            measured, n_components=kinetic_count, n_iter=3, random_state=20261020
        )
        tolerance = singular[0] * max(measured.shape) * np.finfo(singular.dtype).eps
        right = right[singular > tolerance]
        if len(right):
            embedded = np.zeros((adata.n_vars, len(right)))
            embedded[gene_mask] = right.T
            residual = (
                embedded
                - expression_basis
                @ np.linalg.lstsq(expression_basis, embedded, rcond=None)[0]
            )
            extra, triangular = np.linalg.qr(residual, mode="reduced")
            singular_residual = np.linalg.svd(triangular, compute_uv=False)
            if np.any(singular_residual <= 1e-10):
                left, singular_residual, _ = np.linalg.svd(residual, full_matrices=False)
                extra = left[:, singular_residual > 1e-10]
            loading = np.column_stack([expression_basis, extra])
    observed = loading[gene_mask]
    latent = np.linalg.lstsq(observed, (measured / 1.1).T, rcond=None)[0].T
    reconstruction = latent @ observed.T
    error = np.sum((measured - reconstruction) ** 2, axis=1)
    confidence = np.where(
        energy > 1e-20, np.clip(1 - error / np.maximum(energy, 1e-20), 0, 1), 0
    )
    coordinate_map = dict(
        gene_ids=adata.var_names.to_numpy(dtype=str),
        loading=loading,
        mean=mean,
        coordinate_scale=np.array(scale),
        velocity_gene_mask=gene_mask,
    )
    return centered @ loading / scale, latent / scale, confidence, coordinate_map


def prepare_anndata(
    data,
    *,
    time_key="time",
    time_mapping=None,
    input_mode="auto",
    basis="X_pca",
    velocity_key="velocity_pca",
    expression_layer="Ms",
    velocity_layer="velocity",
    weight_key=None,
    confidence_key=None,
    sample_key=None,
    n_pcs=30,
    n_kinetic=10,
    velocity_scale=1.0,
    tf_network=None,
    tf_source=None,
    tf_python=None,
    tf_counts_layer="X",
    tf_input_scale="linear",
    tf_max_iter=5,
    tf_time_points=200,
    tf_max_targets=256,
):
    """Read a .h5ad path or AnnData object and construct time-ordered snapshots.

    Auto mode selects scVelo when both spliced and unspliced layers exist.
    Otherwise it selects TFvelo. Supplied velocities use explicit embedding
    or layers mode.
    """
    import anndata as ad

    path = Path(data).resolve() if isinstance(data, (str, Path)) else None
    adata = ad.read_h5ad(path) if path is not None else data
    if not isinstance(adata, ad.AnnData):
        raise TypeError("Expected an AnnData object or a .h5ad path")
    if not adata.obs_names.is_unique or np.any(
        np.char.strip(adata.obs_names.to_numpy(dtype=str)) == ""
    ):
        raise ValueError("AnnData observation names must be unique and nonempty")
    for key in [time_key, weight_key, confidence_key, sample_key]:
        if key is not None and key not in adata.obs:
            raise ValueError(f"Missing .obs field {key!r}")
    if input_mode not in ["auto", "embedding", "layers", "splicing", "tfvelo"]:
        raise ValueError(
            "input_mode must be auto, embedding, layers, splicing or tfvelo"
        )
    if not adata.var_names.is_unique or np.any(
        np.char.strip(adata.var_names.to_numpy(dtype=str)) == ""
    ):
        raise ValueError("AnnData variable names must be unique and nonempty")
    for value, name, minimum in [(n_pcs, "n_pcs", 1), (n_kinetic, "n_kinetic", 0)]:
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    time = _times(adata.obs[time_key], time_mapping)
    if weight_key and sample_key:
        raise ValueError("Choose explicit cell weights or sample-balanced weights")
    if not np.isfinite(velocity_scale) or velocity_scale <= 0:
        raise ValueError("velocity_scale must be finite and positive")
    mode = input_mode
    tf_metadata = None
    if mode == "auto":
        mode = "splicing" if {"spliced", "unspliced"} <= set(adata.layers) else "tfvelo"
    if (
        mode == "layers"
        and "M_total" in adata.layers
        and (expression_layer == "M_total" or expression_layer not in adata.layers)
    ):
        adata = adata.copy()
        expression_layer = "M_total"
        if velocity_layer not in adata.layers and "velo_hat" in adata.layers:
            if "fit_scaling_y" not in adata.var:
                raise ValueError("Native TFvelo velo_hat requires fit_scaling_y")
            scale = adata.var["fit_scaling_y"].to_numpy(dtype=float)
            mask = np.isfinite(scale) & (scale > 0)
            velocity = np.zeros(adata.shape)
            velocity[:, mask] = (
                _dense(adata.layers["velo_hat"])[:, mask] / scale[None, mask]
            )
            adata.layers[velocity_layer] = velocity
            adata.var["velocity_genes"] = mask & np.isfinite(velocity).all(axis=0)
        tf_metadata = {"source": "existing_TFvelo_result"}
    coordinate_map = {}
    if mode == "embedding":
        if basis not in adata.obsm or velocity_key not in adata.obsm:
            raise ValueError(
                f"Provide both .obsm[{basis!r}] and .obsm[{velocity_key!r}]"
            )
        position, velocity = _dense(adata.obsm[basis]), _dense(adata.obsm[velocity_key])
        confidence = np.ones(adata.n_obs)
    else:
        if mode == "tfvelo":
            from .tfvelo import estimate_tfvelo

            adata = estimate_tfvelo(
                adata,
                network=tf_network,
                source=tf_source,
                python=tf_python,
                counts_layer=tf_counts_layer,
                input_scale=tf_input_scale,
                max_iter=tf_max_iter,
                time_points=tf_time_points,
                max_targets=tf_max_targets,
            )
            expression_layer = "M_total"
            velocity_layer = "velocity"
            record = adata.uns["cspano_tfvelo"]
            import json

            tf_metadata = dict(
                targets=np.asarray(record["targets"]).tolist(),
                parameters=json.loads(record["parameters"]),
                resource_sha256=record["resource_sha256"],
                source_sha256=record["source_sha256"],
                counts_layer=tf_counts_layer,
                input_scale=tf_input_scale,
            )
        if mode == "splicing":
            try:
                import scanpy as sc
                import scvelo as scv
            except ImportError as error:
                raise ImportError(
                    "Install cspano[singlecell] for spliced/unspliced preprocessing"
                ) from error
            if not {"spliced", "unspliced"} <= set(adata.layers):
                raise ValueError("Splicing mode requires spliced and unspliced layers")
            adata = adata.copy()
            scv.pp.filter_and_normalize(adata, min_shared_counts=30)
            sc.pp.log1p(adata)
            sc.pp.highly_variable_genes(
                adata, flavor="seurat", n_top_genes=2000, subset=True
            )
            components = min(n_pcs, adata.n_obs - 1, adata.n_vars - 1)
            if components < 1:
                raise ValueError("Splicing preprocessing requires at least two retained cells and genes")
            neighbors = min(30, adata.n_obs - 1)
            sc.pp.pca(adata, n_comps=components, svd_solver="arpack")
            sc.pp.neighbors(adata, n_neighbors=neighbors, n_pcs=components)
            scv.pp.moments(adata, n_pcs=components, n_neighbors=neighbors)
            scv.tl.velocity(adata, mode="deterministic", vkey=velocity_layer)
            expression_layer = "Ms"
        position, velocity, confidence, coordinate_map = _molecular_coordinates(
            adata, expression_layer, velocity_layer, n_pcs, n_kinetic
        )
    if (
        position.ndim != 2
        or position.shape != velocity.shape
        or position.shape[0] != adata.n_obs
    ):
        raise ValueError(
            "Position and velocity must have equal cell-by-coordinate shape"
        )
    if not np.isfinite(position).all() or not np.isfinite(velocity).all():
        raise ValueError("Molecular positions and velocities must be finite")
    if confidence_key:
        confidence = adata.obs[confidence_key].to_numpy(dtype=float)
    if not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1)):
        raise ValueError("Confidence must be finite and in [0,1]")
    weight = (
        adata.obs[weight_key].to_numpy(dtype=float)
        if weight_key
        else np.ones(adata.n_obs)
    )
    if sample_key:
        if adata.obs[sample_key].isna().any():
            raise ValueError("Sample identifiers contain missing values")
        for stamp in np.unique(time):
            mask = time == stamp
            sample = adata.obs[sample_key].to_numpy()[mask]
            _, inverse, counts = np.unique(
                sample.astype(str), return_inverse=True, return_counts=True
            )
            weight[mask] = 1 / (len(counts) * counts[inverse])
    if not np.isfinite(weight).all() or np.any(weight <= 0):
        raise ValueError("Cell weights must be finite and positive")
    snapshots, names = [], []
    for stamp in np.unique(time):
        mask = time == stamp
        labels = adata.obs[time_key].astype(str).to_numpy()[mask]
        name = labels[0] if len(np.unique(labels)) == 1 else format(stamp, "g")
        names.append(name)
        snapshots.append(
            Snapshot(
                position[mask],
                velocity[mask] * velocity_scale,
                weight[mask],
                confidence[mask],
                float(stamp),
                adata.obs_names.to_numpy(dtype=str)[mask],
            )
        )
    metadata = dict(
        format="h5ad/AnnData",
        input_mode=mode,
        requested_input_mode=input_mode,
        velocity_estimator={
            "splicing": "scVelo",
            "tfvelo": "TFvelo",
            "embedding": "provided",
            "layers": "provided",
        }[mode],
        time_key=time_key,
        time_mapping=time_mapping,
        basis=basis,
        velocity_key=velocity_key,
        expression_layer=expression_layer,
        velocity_layer=velocity_layer,
        n_pcs=n_pcs,
        n_kinetic=n_kinetic,
        weight_key=weight_key,
        confidence_key=confidence_key,
        sample_key=sample_key,
        velocity_scale=velocity_scale,
        cells=adata.n_obs,
        genes=adata.n_vars,
        molecular_dimensions=position.shape[1],
        stage_names=names,
        times=np.unique(time).tolist(),
    )
    if path is not None:
        metadata["input_sha256"] = sha(path)
    if tf_metadata is not None:
        metadata["tfvelo"] = tf_metadata
    return PreparedAnnData(snapshots, names, metadata, coordinate_map)


def fit_anndata(
    data,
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
    from .fit import fit

    prepared = prepare_anndata(data, **input_options)
    model = fit(
        prepared.snapshots,
        stage_names=stage_names or prepared.stage_names,
        config=config,
        guide_config=guide_config,
        support_config=support_config,
        device=device,
        max_iterations=max_iterations,
        max_candidate_paths=max_candidate_paths,
        max_geometry_bytes=max_geometry_bytes,
        progress=progress,
    )
    model.fit_metadata["input_binding"] = prepared.metadata
    model.coordinate_map = prepared.coordinate_map
    return model


fit_h5ad = fit_anndata
