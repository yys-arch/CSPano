"""Fit a small synthetic dataset, save it, and query intermediate populations."""

import numpy as np
import torch
from cspano import Snapshot, fit, Model

torch.set_num_threads(2)
rng = np.random.default_rng(42)
snapshots = []
for time in [0.0, 1.0, 2.0]:
    position = rng.normal(scale=0.15, size=(24, 2)) + [0.4 * time, 0]
    snapshots.append(
        Snapshot(
            position=position,
            velocity=np.tile([0.4, 0], (24, 1)),
            weight=np.ones(24),
            confidence=np.ones(24),
            time=time,
        )
    )

model = fit(snapshots, max_iterations=3)
model.save("runs/example_model")
restored = Model.load("runs/example_model")
total = sum(weight.sum() for position, tangent, weight in restored.iter_population(0.5))
print("Relative population mass", total)
print("Selected start", restored.fit_metadata["selected_start"])
