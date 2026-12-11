"""Create a small .h5ad input and run the public fitting entry point."""

from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
import torch
import cspano as cp

torch.set_num_threads(2)
output = Path("runs")
output.mkdir(exist_ok=True)
rng = np.random.default_rng(42)
data = ad.AnnData(
    np.zeros((72, 2)),
    obs=pd.DataFrame(
        {"day": np.repeat([0.0, 1.0, 2.0], 24)}, index=[f"cell_{i}" for i in range(72)]
    ),
)
data.obsm["X_pca"] = np.vstack(
    [rng.normal(scale=0.15, size=(24, 2)) + [0.4 * time, 0] for time in [0, 1, 2]]
)
data.obsm["velocity_pca"] = np.tile([0.4, 0], (72, 1))
data.write_h5ad(output / "cells.h5ad")
model = cp.fit(
    output / "cells.h5ad", time_key="day", input_mode="embedding", max_iterations=3
)
model.save(output / "h5ad_model")
restored = cp.Model.load(output / "h5ad_model")
print(restored.info()["time_range"])
