"""Hash-verified models and population queries."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from ._core._compact_io import SCHEMA, load_model, save_model
from ._core.api import PopulationModel
from ._version import __version__
from .ancestry import trace_ancestry

# Variant identifier in the 1.0 model file format.
VARIANT = "CellPano"
MODEL_NAME = "CSPano"
# Saved marker used to apply target-density correction only once.
DENSITY_CORRECTED_PROPENSITY_TAG = "weighted_target_density_corrected"


def _readable_manifest(manifest):
    if manifest.get("scientific_variant") == VARIANT:
        return manifest
    if (
        manifest.get("serialization_schema") != "OmniState_time_guided_implicit_computation_experiment_v1"
        or manifest.get("scientific_variant") != "time_guided_flow_observation_likelihood_dev_v1"
    ):
        raise ValueError("Expected a saved CSPano model")
    # The frozen paper models use the same arrays under their earlier manifest format.
    intervals = []
    for item in manifest["intervals"]:
        audit = item["audit"].copy()
        if audit.get("prior_variant") == "weighted_target_density_corrected_v1":
            audit["prior_variant"] = DENSITY_CORRECTED_PROPENSITY_TAG
        intervals.append(dict(item, audit=audit))
    return dict(manifest, schema=SCHEMA, intervals=intervals)

class Model(PopulationModel):
    """Fitted CSPano (Cell State Panorama) model."""

    def save(self, destination):
        destination = Path(destination).resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(destination)
        temporary = Path(
            tempfile.mkdtemp(prefix=".cspano-", dir=destination.parent)
        )
        try:
            folder = save_model(self, temporary / "model")
            manifest = json.loads((folder / "MODEL_MANIFEST.json").read_text())
            manifest.update(
                scientific_variant=VARIANT,
                release_version=__version__,
                prior_variant=(
                    DENSITY_CORRECTED_PROPENSITY_TAG
                    if all(
                        i.audit.get("prior_variant") == DENSITY_CORRECTED_PROPENSITY_TAG for i in self.intervals
                    )
                    else "uncorrected"
                ),
                population_fit_term="mean_observed_to_predicted_snapshot_KL",
                likelihood_coefficient=1.0,
                fit_metadata=getattr(self, "fit_metadata", {}),
            )
            coordinate_map = getattr(self, "coordinate_map", {})
            if coordinate_map:
                import numpy as np

                coordinate_path = folder / "coordinate_map.npz"
                np.savez_compressed(coordinate_path, **coordinate_map)
                manifest["coordinate_map_artifact"] = dict(
                    file=coordinate_path.name,
                    sha256=hashlib.sha256(coordinate_path.read_bytes()).hexdigest(),
                )
            (folder / "MODEL_MANIFEST.json").write_text(
                json.dumps(manifest, indent=2) + "\n"
            )
            # Reserving the destination prevents concurrent saves from replacing a model.
            destination.mkdir()
            try:
                for artifact in sorted(
                    folder.iterdir(), key=lambda p: p.name == "MODEL_MANIFEST.json"
                ):
                    shutil.move(str(artifact), destination / artifact.name)
            except BaseException:
                shutil.rmtree(destination)
                raise
            return destination
        finally:
            shutil.rmtree(temporary)

    @classmethod
    def load(cls, destination):
        destination = Path(destination)
        manifest = json.loads((destination / "MODEL_MANIFEST.json").read_text())
        model = load_model(destination, cls, _readable_manifest(manifest))
        model.fit_metadata = manifest.get("fit_metadata", {})
        model.manifest = manifest
        model.coordinate_map = {}
        if "coordinate_map_artifact" in manifest:
            import numpy as np

            artifact = manifest["coordinate_map_artifact"]
            if artifact["file"] != "coordinate_map.npz":
                raise ValueError("Unexpected coordinate-map artifact")
            path = destination / artifact["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != artifact["sha256"]:
                raise ValueError("Coordinate-map hash mismatch")
            with np.load(path, allow_pickle=False) as data:
                model.coordinate_map = {key: data[key].copy() for key in data.files}
        return model

    def iter_population(self, time, *, block_size=4096):
        """Yield positions, tangents and normalized relative mass at a query time."""
        import numpy as np

        if not np.isfinite(time):
            raise ValueError("Query time must be finite")
        if (
            isinstance(block_size, bool)
            or not isinstance(block_size, int)
            or block_size < 1
        ):
            raise ValueError("block_size must be a positive integer")
        interval = next(
            (i for i in self.intervals if i.source_time <= time <= i.target_time), None
        )
        if interval is None:
            raise ValueError("Query time must lie within the fitted time range")
        fit = interval._fit
        fraction = (time - interval.source_time) / fit.delta_time
        row, col = fit.paths.row, fit.paths.col
        probability = np.asarray(fit.kernel[row, col]).ravel()
        logs = (
            np.log(fit.source_weight[row])
            + np.log(probability)
            + fraction * fit.delta_g[col]
        )
        mass = np.exp(logs - logs.max())
        mass /= mass.sum()
        for start, stop, position, tangent in fit.paths.iter_state_blocks(
            fraction, fit.delta_time, block_size=block_size
        ):
            yield position, tangent, mass[start:stop]

    def trace_ancestry(self, endpoint_ids, *, end_stage=None):
        """Trace cell IDs in the selected stage, defaulting to the final stage."""
        return trace_ancestry(self.intervals, endpoint_ids, end_stage=end_stage)

    def info(self):
        return dict(
            model_name=MODEL_NAME,
            variant=MODEL_NAME,
            intervals=len(self.intervals),
            time_range=[self.intervals[0].source_time, self.intervals[-1].target_time],
            cells=[
                len(self.intervals[0].source_ids),
                *[len(i.target_ids) for i in self.intervals],
            ],
            config=asdict(self.joint_config),
            fit_metadata=self.fit_metadata,
        )
