# Development and release checks

## Install for local development

From the repository root:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

The tests cover input validation, fitting on small synthetic datasets, model serialization, normalized populations, fate and ancestry interfaces, and TFvelo input handling. Integration tests requiring optional software may be skipped when that software is absent.

To include the scVelo preprocessing test:

```bash
python -m pip install -e ".[dev,singlecell]"
python -m pytest -q
```

The native TFvelo integration also requires separately supplied upstream TFvelo source. Its source can be declared with the existing `CELLPANO_TFVELO_SOURCE` environment variable. This compatibility name is retained by the implementation; installing the `tfvelo` extra alone does not supply the upstream source or a regulatory resource.

## Exercise the public workflow

```bash
python examples/workflow.py --output runs/release_check
cspano inspect --model runs/release_check/model
python examples/readouts.py --model runs/release_check/model \
  --input runs/release_check/cells.h5ad --target-type state_B
python tools/verify_saved_objective.py runs/release_check/model
```

The objective replay verifies the saved parameters against the implementation's objective; the synthetic workflow checks software behavior, not biological inference accuracy.

## Build distributions

```bash
python -m build
```

The build writes a wheel and source distribution to `dist/`. Test an installation from the built wheel in a separate environment before publishing it.

License metadata follows the [Python Packaging User Guide](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/#license-and-license-files); existing license text and attribution are retained.

The repository uses a `src/` layout: install it before running examples and tests. `src/cspano/_version.py` supplies the package version. Keep documentation, examples and the implementation in agreement; describe algorithmic changes explicitly in release notes.

## Files for GitHub

Track the source, tests, examples, documentation, packaging files and existing license notices. The `.gitignore` excludes fitted runs, local environments, Python caches and build output. Keep research datasets, saved models, manuscript working files and machine-specific paths outside the repository.

Before publishing, verify the repository URL and citation metadata against the author's confirmed information. Documentation does not supply an unconfirmed paper identifier, author list or package-index release.
