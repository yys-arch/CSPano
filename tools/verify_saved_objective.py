"""Replay an archived final-model training objective."""

import argparse
import json
import numpy as np
import torch
from cspano import Model, FitConfig
from cspano._optimizer import Optimizer

parser = argparse.ArgumentParser()
parser.add_argument("model")
parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
args = parser.parse_args()
torch.set_num_threads(2)
model = Model.load(args.model)
config = FitConfig(**vars(model.joint_config))
optimizer = Optimizer(model.intervals, config, args.device, corrected_prior=True)
with torch.no_grad():
    for state, interval in zip(optimizer.states, model.intervals):
        paths = interval._fit.paths
        probability = np.asarray(interval.kernel[paths.row, paths.col]).ravel()
        state["logits"].copy_(torch.as_tensor(np.log(probability), device=args.device))
        state["theta"].copy_(
            torch.as_tensor(
                state["growth_transform"] @ interval._fit.g_coefficients,
                device=args.device,
            )
        )
    replay = float(optimizer.objective()[0])
expected = model.trace[-1]["objective"]
error = abs(replay - expected)
print(
    json.dumps(
        dict(
            intervals=len(model.intervals),
            device=args.device,
            expected=expected,
            replay=replay,
            absolute_error=error,
            passed=error < 1e-8,
        ),
        indent=2,
    )
)
if error >= 1e-8:
    raise SystemExit(1)
