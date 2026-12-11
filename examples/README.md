# Examples

Run these commands from the repository root after installing CSPano. Output directories must be new directories.

## Complete workflow with synthetic data

```bash
python examples/workflow.py --output runs/demo
```

This example requires only the core installation (`python -m pip install .`). It uses three observation times, two artificial annotations and supplied molecular coordinates and velocities. Both annotations occur at all times. No external data, velocity estimator or network resource is required.

The default fit runs three optimization steps per initialization. It checks that the interfaces work together; its results are not biological evidence or a converged fit. Use `--max-iterations` to change the demonstration budget.

| File under the output directory | Contents |
| --- | --- |
| `cells.h5ad` | Synthetic input, including `day`, `cell_type`, molecular positions and velocities |
| `model/` | Saved model manifest and fitted arrays |
| `stage_network.tsv` | Connections between annotated groups in successive intervals |
| `fate_preferences.tsv` | Per-cell fate scores and labeled endpoint support for earlier stages |
| `ancestry_cells.tsv` | Per-cell contributions to the selected terminal cohort, normalized within each stage |
| `ancestry_composition.tsv` | Ancestry weights aggregated by annotation at each stage |
| `intermediate_population.npz` | Positions, velocities, relative weights and query time for one intermediate population |
| `summary.json` | Dimensions and basic normalization checks |

The selected terminal cohort is the artificial annotation `state_B`. The fate analysis treats other terminal cells as known alternatives. For real data, endpoint annotations may also be unknown; see the [API reference](../docs/api.md#time-specific-fate-inference).

## Smaller fitting examples

```bash
python examples/quickstart.py
python examples/quickstart_h5ad.py
```

`quickstart.py` fits an explicit list of `Snapshot` objects. `quickstart_h5ad.py` creates a small `.h5ad` file and fits it in embedding mode. Both use three optimization steps per initialization and save under `runs/`.

## Analyze your saved model

```bash
python examples/readouts.py --model runs/model --input cells.h5ad \
  --cell-type-key cell_type --target-type target_state
```

This prints a JSON summary of networks, intermediate populations, fate preferences and ancestry. It requires an annotation column in the original input and at least one selected terminal cell. It also works with `--model runs/demo/model --input runs/demo/cells.h5ad --target-type state_B` after the complete workflow above.

For fitting inputs with splicing counts or TFvelo, see the [user guide](../docs/guide.md). For plotting ancestry weights, see [outputs and API](../docs/api.md#endpoint-ancestry-and-plots).
