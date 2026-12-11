# Installation

CSPano requires Python 3.10 or later. In the downloaded repository directory, run:

```bash
python -m pip install ".[plot]"
```

This installs CSPano and Matplotlib. To estimate RNA velocity from spliced and unspliced counts with scVelo, install the additional dependencies:

```bash
python -m pip install ".[singlecell,plot]"
```

For TFvelo integration, install `.[tfvelo]` and obtain the TFvelo source and TF–target resource separately (see [data preparation](data_preparation.md#tfvelo)). Precomputed RNA velocities can be used without either estimator.

CSPano uses the CPU by default. To fit on a GPU, install a CUDA-compatible PyTorch build and use `device="cuda"` in `cp.fit`. Data preparation and path construction run on the CPU.

Check the installation:

```python
import cspano as cp
print(cp.__version__)
```

Continue to the [quickstart](quickstart.md).
