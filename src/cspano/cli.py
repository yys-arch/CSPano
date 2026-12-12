"""Command-line workflows for prepared snapshots and saved models."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from ._version import __version__


def demo(output, format="snapshots"):
    import numpy as np
    from .inputs import SCHEMA

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    if format == "h5ad":
        import anndata as ad
        import pandas as pd

        positions = [
            rng.normal(scale=0.15, size=(24, 2)) + [index * 0.4, 0]
            for index in range(3)
        ]
        data = ad.AnnData(
            np.zeros((72, 2)),
            obs=pd.DataFrame(
                {"time": np.repeat([0.0, 1.0, 2.0], 24)},
                index=[f"cell_{j}" for j in range(72)],
            ),
        )
        data.obsm["X_pca"] = np.vstack(positions)
        data.obsm["velocity_pca"] = np.tile([0.4, 0], (72, 1))
        path = output / "demo.h5ad"
        data.write_h5ad(path)
        print(path)
        return
    stages = []
    for index in range(3):
        x = rng.normal(scale=0.15, size=(24, 2)) + [index * 0.4, 0]
        path = output / f"stage_{index}.npz"
        np.savez_compressed(
            path,
            position=x,
            velocity=np.tile([0.4, 0], (24, 1)),
            weight=np.ones(24),
            confidence=np.ones(24),
            time=np.array(float(index)),
            cell_id=np.array([f"{index}_{j}" for j in range(24)]),
        )
        stages.append(
            dict(
                name=f"t{index}",
                time=float(index),
                file=path.name,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    manifest = dict(
        schema=SCHEMA,
        coordinate_system="synthetic shared molecular coordinates",
        time_units="arbitrary_time_unit",
        velocity_units="coordinate_units_per_time_unit",
        stages=stages,
    )
    (output / "INPUT.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(output / "INPUT.json")


def add_anndata_options(parser):
    parser.add_argument("--time-key", default="time")
    parser.add_argument(
        "--time-mapping",
        type=json.loads,
        default=None,
        help="JSON mapping of stage labels to numeric times",
    )
    parser.add_argument(
        "--input-mode",
        choices=["auto", "embedding", "layers", "splicing", "tfvelo"],
        default="auto",
    )
    parser.add_argument("--basis", default="X_pca")
    parser.add_argument("--velocity-key", default="velocity_pca")
    parser.add_argument("--expression-layer", default="Ms")
    parser.add_argument("--velocity-layer", default="velocity")
    parser.add_argument("--weight-key")
    parser.add_argument("--confidence-key")
    parser.add_argument("--sample-key")
    parser.add_argument("--n-pcs", type=int, default=30)
    parser.add_argument("--n-kinetic", type=int, default=10)
    parser.add_argument("--velocity-scale", type=float, default=1.0)
    parser.add_argument("--tf-network", type=Path)
    parser.add_argument("--tf-source", type=Path)
    parser.add_argument("--tf-python")
    parser.add_argument("--tf-counts-layer", default="X")
    parser.add_argument(
        "--tf-input-scale", choices=["linear", "log1p"], default="linear"
    )
    parser.add_argument("--tf-max-iter", type=int, default=5)
    parser.add_argument("--tf-time-points", type=int, default=200)
    parser.add_argument("--tf-max-targets", type=int, default=256)


def anndata_options(args):
    names = [
        "time_key",
        "time_mapping",
        "input_mode",
        "basis",
        "velocity_key",
        "expression_layer",
        "velocity_layer",
        "weight_key",
        "confidence_key",
        "sample_key",
        "n_pcs",
        "n_kinetic",
        "velocity_scale",
        "tf_network",
        "tf_source",
        "tf_python",
        "tf_counts_layer",
        "tf_input_scale",
        "tf_max_iter",
        "tf_time_points",
        "tf_max_targets",
    ]
    return {name: getattr(args, name) for name in names}


def run_origins(args, model):
    """Export the origin weights and, when available, their composition."""
    import shutil

    labels = None
    if args.input is not None:
        from anndata import read_h5ad

        adata = read_h5ad(args.input, backed="r")
        try:
            if args.cell_type_key not in adata.obs:
                raise ValueError(f"Annotation column {args.cell_type_key!r} is missing")
            labels = adata.obs[args.cell_type_key].copy()
        finally:
            adata.file.close()
    if args.endpoint_ids is not None:
        endpoints = args.endpoint_ids.read_text(encoding="utf-8-sig").splitlines()
        endpoints = [cell_id for cell_id in endpoints if cell_id.strip()]
    else:
        if labels is None:
            raise ValueError("--target-label requires --input")
        interval = model.intervals[-1]
        if args.end_stage is not None:
            interval = next((i for i in model.intervals if i.target_stage == args.end_stage), None)
            if interval is None:
                raise ValueError(f"Unknown endpoint stage or no upstream interval: {args.end_stage!r}")
        terminal = labels.reindex(interval.target_ids)
        endpoints = terminal.index[terminal.astype("string").eq(args.target_label).fillna(False)]
        if len(endpoints) == 0:
            raise ValueError(f"No cells labeled {args.target_label!r} in stage {interval.target_stage!r}")
    trace = model.trace_origins(endpoints, end_stage=args.end_stage)
    cells = trace.cells
    shares = None if labels is None else trace.composition(labels)
    summary = dict(end_stage=trace.end_stage, endpoint_mass=trace.endpoint_mass,
                   endpoint_cells=len(endpoints), output=str(args.output))
    args.output.mkdir(parents=True)
    try:
        cells.to_csv(args.output / "origins_cells.tsv", sep="\t", index=False)
        if shares is not None:
            shares.to_csv(args.output / "origins_composition.tsv", sep="\t", index=False)
        (args.output / "origins_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    except BaseException:
        shutil.rmtree(args.output)
        raise
    print(json.dumps(summary, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="cspano", description="Fit and analyze CSPano (Cell State Panorama)"
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    example = commands.add_parser("demo", help="Write small synthetic prepared inputs")
    example.add_argument("--output", type=Path, required=True)
    example.add_argument("--format", choices=["h5ad", "snapshots"], default="h5ad")
    validate = commands.add_parser(
        "validate-input", help="Validate prepared snapshots and hashes"
    )
    validate.add_argument("--input", type=Path, required=True)
    add_anndata_options(validate)
    inspect = commands.add_parser(
        "inspect", help="Load, validate and summarize a saved model"
    )
    inspect.add_argument("--model", type=Path, required=True)
    origins = commands.add_parser("origins", help="Trace an endpoint cohort through a saved model")
    origins.add_argument("--model", type=Path, required=True)
    origins.add_argument("--end-stage", help="Endpoint stage name, default is the final stage")
    origins.add_argument("--output", type=Path, required=True, help="New output directory")
    origins.add_argument("--input", type=Path, help="Annotated h5ad for cohort selection or aggregation")
    origins.add_argument("--cell-type-key", default="cell_type")
    cohort = origins.add_mutually_exclusive_group(required=True)
    cohort.add_argument("--endpoint-ids", type=Path, help="Text file with one endpoint cell ID per line")
    cohort.add_argument("--target-label", help="Select endpoint cells with this annotation")
    for command in ["fit", "refit"]:
        fit_parser = commands.add_parser(command)
        fit_parser.add_argument(
            "--input" if command == "fit" else "--model", type=Path, required=True
        )
        fit_parser.add_argument("--output", type=Path, required=True)
        fit_parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        fit_parser.add_argument("--threads", type=int, default=2)
        limit = fit_parser.add_mutually_exclusive_group()
        limit.add_argument(
            "--max-iterations",
            type=int,
            default=argparse.SUPPRESS,
            help=("Maximum steps per start (default: inherit saved limit)"
                  if command == "refit" else "Maximum steps per start (default: stopping rule)"),
        )
        if command == "refit":
            limit.add_argument("--no-iteration-limit", dest="max_iterations",
                               action="store_const", const=None, default=argparse.SUPPRESS,
                               help="Remove the saved iteration limit")
        if command == "fit":
            add_anndata_options(fit_parser)
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            demo(args.output, args.format)
            return 0
        from .inputs import load_inputs

        if args.command == "validate-input":
            if args.input.suffix.lower() == ".h5ad":
                from .anndata import prepare_anndata

                binding = prepare_anndata(args.input, **anndata_options(args)).metadata
            else:
                _, _, binding = load_inputs(args.input)
            print(json.dumps(binding, indent=2))
            return 0
        from .model import Model

        if args.command == "inspect":
            print(json.dumps(Model.load(args.model).info(), indent=2))
            return 0
        if args.command == "origins":
            run_origins(args, Model.load(args.model))
            return 0
        import torch
        from .fit import fit, refit
        from ._core._fit import Snapshot

        if args.threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(args.threads)
        if args.output.exists():
            raise FileExistsError(args.output)
        options = dict(
            device=args.device,
            progress=lambda value: print(json.dumps(value), flush=True),
        )
        if hasattr(args, "max_iterations"):
            options["max_iterations"] = args.max_iterations
        if args.command == "fit" and args.input.suffix.lower() == ".h5ad":
            model = fit(args.input, **anndata_options(args), **options)
        elif args.command == "fit":
            document, raw, binding = load_inputs(args.input)
            snapshots = [
                Snapshot(
                    row["position"],
                    row["velocity"],
                    row["weight"],
                    row["confidence"],
                    float(row["time"]),
                    row["cell_id"],
                )
                for row in raw
            ]
            model = fit(
                snapshots,
                stage_names=[s["name"] for s in document["stages"]],
                **options,
            )
            model.fit_metadata["input_binding"] = binding
        else:
            model = refit(args.model, **options)
        model.save(args.output)
        print(
            json.dumps(
                dict(
                    output=str(args.output),
                    selected_start=model.fit_metadata["selected_start"],
                    converged_last_50=model.fit_metadata["converged_last_50"],
                ),
                indent=2,
            )
        )
        return 0
    except (
        ValueError,
        OSError,
        MemoryError,
        FloatingPointError,
        ImportError,
        RuntimeError,
        AssertionError,
    ) as error:
        print(f"cspano: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
