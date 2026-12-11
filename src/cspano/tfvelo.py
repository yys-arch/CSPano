"""TFvelo subprocess bridge using an explicitly supplied TF-target resource."""

from pathlib import Path
import subprocess
import sys
import tempfile
import anndata as ad
import numpy as np
from scipy import sparse


def estimate_tfvelo(
    adata,
    *,
    network,
    source=None,
    python=None,
    counts_layer="X",
    input_scale="linear",
    max_iter=5,
    time_points=200,
    max_targets=256,
):
    if network is None:
        raise ValueError(
            "TFvelo requires tf_network with TF-target TSV or ChEA GMT annotations"
        )
    network = Path(network).resolve()
    if not network.is_file():
        raise FileNotFoundError(network)
    if input_scale not in ["linear", "log1p"]:
        raise ValueError("tf_input_scale must be linear or log1p")
    for value in [max_iter, time_points, max_targets]:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(
                "TFvelo iteration, grid and target counts must be positive integers"
            )
    if counts_layer != "X" and counts_layer not in adata.layers:
        raise ValueError(f"Missing TFvelo expression layer {counts_layer!r}")
    counts = adata.X if counts_layer == "X" else adata.layers[counts_layer]
    counts = counts.copy()
    if input_scale == "log1p":
        if sparse.issparse(counts):
            counts.data = np.expm1(counts.data)
        else:
            counts = np.expm1(counts)
    clean = ad.AnnData(
        counts, obs=adata.obs.iloc[:, :0].copy(), var=adata.var.iloc[:, :0].copy()
    )
    clean.layers["total"] = counts.copy()
    with tempfile.TemporaryDirectory(prefix="cspano-tfvelo-") as temporary:
        folder = Path(temporary)
        clean.write_h5ad(folder / "input.h5ad")
        command = [
            str(python or sys.executable),
            str(Path(__file__).with_name("_tfvelo_worker.py")),
            "--input",
            str(folder / "input.h5ad"),
            "--output",
            str(folder / "output.h5ad"),
            "--network",
            str(network),
            "--max-iter",
            str(max_iter),
            "--time-points",
            str(time_points),
            "--max-targets",
            str(max_targets),
        ]
        if source is not None:
            command.extend(["--source", str(Path(source).resolve())])
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode:
            raise RuntimeError(
                "TFvelo preprocessing failed\n"
                + result.stderr[-6000:]
                + result.stdout[-2000:]
            )
        fitted = ad.read_h5ad(folder / "output.h5ad")
    np.testing.assert_array_equal(fitted.obs_names, adata.obs_names)
    fitted.obs = adata.obs.copy()
    return fitted
