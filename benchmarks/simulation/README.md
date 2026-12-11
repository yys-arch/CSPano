# Manuscript simulation: hierarchical cell state transitions

This directory contains the four-gene simulation used for **Figure 2, Supplementary Figures 1–2 and the simulation tables** in the original finite-candidate CSPano manuscript. It is separate from the small, three-step software demonstration in [`examples/workflow.py`](../../examples/workflow.py).

The A/R module produces an A-high state and an R-high intermediate state; the latter can progress towards B-high or C-high states. One cohort of 1,000 simulated cells is followed from time 0 to 20. CSPano receives noisy molecular coordinates and velocities at the 21 integer times. The 60 quarter-interval times are held out from fitting and used for evaluation.

## Run from the repository root

Install the core package with `python -m pip install .`. No external single-cell dataset or RNA velocity estimator is required.

```bash
# Check frozen data, original source files and their checksums.
python benchmarks/simulation/run.py verify-data

# Replay the generating system and noise realizations without fitting CSPano.
python benchmarks/simulation/run.py regenerate --output runs/paper_simulation/regenerated

# Fit the 21 observed snapshots with the original finite-candidate release.
python benchmarks/simulation/run.py fit --output runs/paper_simulation/fit

# Evaluate a fitted model at 60 held-out times and across stages S0–S4.
python benchmarks/simulation/run.py evaluate \
  --model runs/paper_simulation/fit/model --output runs/paper_simulation/evaluation
```

Each output directory must be new. The full 21,000-observation fit is a research run and is considerably larger than the quick-start example. The fit uses the implemented stopping procedure by default. An optional `--max-iterations` caps steps per initialization; a capped run need not reproduce converged results. `--device cuda` selects GPU fitting when supported by the installed PyTorch build.

`regenerate` keeps the frozen reference-state concentrations and replays the original RK4 integration and random-number streams. It recomputes the observation PCA and compares all regenerated arrays with the frozen data using tolerance `1e-10`. The quarter-time reference uses the archived observation coordinate map, as in the original evaluator. This check is numerical; it does not require compressed NPZ bytes to be identical across software versions.

## Data and variables

| File | Contents |
| --- | --- |
| `data/SIMULATION_TRUTH.npz` | Frozen 21-time cohort, noisy measurements, labels, observation coordinates and velocities |
| `data/QUARTER_TIME_TRUTH.npz` | Ground truth and reference measurements at 81 times: 21 observed plus 60 held-out times |
| `data/SIMULATION_INITIAL_CONCENTRATIONS.tsv` | The initial four-gene concentrations of all 1,000 cells |
| `data/SIMULATION_REFERENCE_STATES.tsv` | Fixed concentration vectors for states P, I, A, B and C |
| `source_data/` | Frozen numerical readouts corresponding to the current manuscript |
| `PROVENANCE.json` | Source descriptions, file sizes and SHA-256 hashes |

Gene order is **A, R, B, C**. State-label codes are **0=P, 1=I, 2=A, 3=B, 4=C**. Times and concentrations use the simulation's arbitrary units. Cell index tracks the same simulated cell across time in the reference data; this correspondence is used only for evaluation.

`SIMULATION_TRUTH.npz` contains:

| Key | Shape | Meaning |
| --- | --- | --- |
| `expression` | 21 × 1000 × 4 | True concentrations at integer times |
| `measured` | 21 × 1000 × 4 | Noisy concentration measurements |
| `label` | 21 × 1000 | Nearest-reference labels in log1p concentration space |
| `position` | 21 × 1000 × 4 | Shared, scaled PCA coordinates of the noisy measurements |
| `clean_velocity` | 21 × 1000 × 4 | True concentration derivatives transformed into the shared coordinates |
| `noisy_velocity` | 21 × 1000 × 4 | Velocity input supplied to the primary CSPano fit |
| `reference` | 5 × 4 | Reference concentrations in state-label order |
| `pca_mean`, `pca_components`, `coordinate_scale` | 4; 4 × 4; scalar | Observation coordinate transformation |

The quarter-time archive has `time`, `expression`, `measured`, `label`, `latent_position`, `measured_position`, `clean_velocity` and the same coordinate-map fields. Only the 60 noninteger entries are used for interpolation evaluation. Its noisy intermediate measurements are evaluation references, not fitting inputs.

## Generating settings and original source

The RK4 step is 0.01. Initial concentrations use lognormal standard deviation 0.22 and seed 1101. Measurement noise uses lognormal standard deviation 0.15. The 11 even-time observations retain seed 101101; odd-time observations use the original 21-time random stream with seed 2026110201. Velocity noise uses seed 2026102406 and component standard deviation `(0.20 * speed + 0.01 * RMS_speed) / 2`. New quarter-time measurement noise uses seed 2026110301.

The unmodified historical generator files are preserved in `archive/`. They retain their historical directory assumptions and are source evidence, rather than standalone commands. `run.py` supplies portable paths and entry points while retaining their numerical relationships and operation order. True concentrations, state labels, true velocities and held-out times are excluded from the CSPano fit inputs.

## Outputs and relation to the paper

`evaluate` writes per-time mean concentrations, state proportions, their MAE/RMSE summaries and 100 stage-transition entries. Gene means are calculated on the linear concentration scale without clipping. State-proportion residuals are reported in percentage points. Stages are S0={0}, S1={1,…,5}, S2={6,…,10}, S3={11,…,15} and S4={16,…,20}. Stage transitions use ordered products of `T`, equally weighted source cells and all time pairs between adjacent stages; `M` and population prediction are different readouts and are not used for this calculation.

The frozen `source_data/` tables document the current manuscript analysis. `published_mean_concentration_comparisons.tsv` contains the 240 entries underlying Supplementary Table S4. `published_stage_transitions.tsv` contains all 100 state pairs, including undefined absent-source entries left empty (read as `NaN`). Additional tables retain the seven-case stability readouts and display decisions. A 5% display cutoff does not remove values from these complete tables.

The repository includes inputs and numerical source data, rather than the approximately 206 MB frozen fitted model. A new fit can be evaluated with the commands above. Repeating a fit under a different numerical environment is not a guarantee of byte-identical model parameters or figure artwork. The archived numerical tables remain the reference for the manuscript results; the scripts do not overwrite them.

See [the software user guide](../../docs/guide.md), [model outputs](../../docs/api.md) and the [repository license](../../LICENSE).
