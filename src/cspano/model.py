"""Fitted models and state distribution queries."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from ._core._compact_io import SCHEMA, load_model, save_model
from ._core.api import StateDynamicsModel
from ._version import __version__
from .origins import trace_origins

# Variant identifier in the 1.0 model file format.
MODEL_NAME = "CSPano"
# Saved marker used to apply target-density correction only once.
DENSITY_CORRECTED_PROPENSITY_TAG = "weighted_target_density_corrected"


class Model(StateDynamicsModel):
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
            manifest = json.loads((folder / "MODEL_MANIFEST.json").read_text(encoding="utf-8"))
            manifest.update(
                model_name=MODEL_NAME,
                release_version=__version__,
                prior_variant=(
                    DENSITY_CORRECTED_PROPENSITY_TAG
                    if all(
                        i.diagnostics.get("prior_variant") == DENSITY_CORRECTED_PROPENSITY_TAG for i in self.intervals
                    )
                    else "uncorrected"
                ),
                distribution_fit_term="mean_observed_to_predicted_snapshot_KL",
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
            , encoding="utf-8")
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
        manifest = json.loads((destination / "MODEL_MANIFEST.json").read_text(encoding="utf-8"))
        if manifest.get("model_name") != MODEL_NAME or manifest.get("schema") != SCHEMA:
            raise ValueError("Expected a saved CSPano model")
        model = load_model(destination, cls, manifest)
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

    def iter_state_distribution(self, time, *, block_size=4096):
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

    def trace_origins(self, endpoint_ids, *, end_stage=None):
        """Trace cell IDs in the selected stage, defaulting to the final stage."""
        return trace_origins(self.intervals, endpoint_ids, end_stage=end_stage)

    @property
    def config(self):
        """Configuration used for fitting."""
        return self.joint_config

    def stage_dynamics(self, labels):
        """Summarize transition tendencies and relative mass adjustments by annotated state.

        Parameters
        ----------
        labels : pandas.Series
            Cell-state annotations indexed by unique fitted cell identifiers.

        Returns
        -------
        dict
            ``transitions`` and ``mass_adjustment`` tables for all intervals.
        """
        import numpy as np
        import pandas as pd

        if not isinstance(labels, pd.Series) or not labels.index.is_unique:
            raise ValueError("Provide a pandas Series indexed by unique cell IDs")
        ids = [self.intervals[0].source_ids, *[i.target_ids for i in self.intervals]]
        missing = pd.Index(np.concatenate(ids)).unique().difference(labels.index)
        if len(missing):
            raise ValueError(f"Missing annotations for {len(missing)} fitted cells")
        aligned = [labels.reindex(x).astype("string").fillna("Unannotated").to_numpy(dtype=str)
                   for x in ids]
        rows = []
        for k, interval in enumerate(self.intervals):
            f = interval._fit
            transported = np.asarray(interval.source_weight @ interval.T).ravel()
            for state in np.unique(aligned[k + 1]):
                mask = aligned[k + 1] == state
                p = float(transported[mask].sum())
                q = float(interval.prediction[mask].sum())
                rows.append(dict(source_stage=interval.source_stage,
                                 target_stage=interval.target_stage,
                                 source_time=interval.source_time,
                                 target_time=interval.target_time, state=state,
                                 transported_mass=p, predicted_mass=q,
                                 observed_mass=float(f.target_weight[mask].sum()),
                                 mean_M=float(transported[mask] @ interval.M[mask] / p) if p > 0 else np.nan,
                                 mass_ratio=q / p if p > 0 else np.nan))
        return {"transitions": self._aggregate_transitions(aligned),
                "mass_adjustment": pd.DataFrame(rows)}

    def fate_scores(self, terminal_labels):
        """Infer cell-specific fate scores conditional on labeled terminal outcomes.

        Labels are 1 (selected), 0 (alternative) or -1 (unknown).
        """
        import pandas as pd

        if not isinstance(terminal_labels, pd.Series) or not terminal_labels.index.is_unique:
            raise ValueError("Provide terminal labels as a Series indexed by unique cell IDs")
        ids = self.intervals[-1].target_ids
        if len(pd.Index(ids).difference(terminal_labels.index)):
            raise ValueError("Terminal labels must cover every fitted terminal cell")
        labels = terminal_labels.reindex(ids).fillna(-1).to_numpy()
        results = self._map_terminal_labels(labels)
        return pd.concat([pd.DataFrame(dict(stage=stage, cell_id=result.cell_id,
                    fate_score=result.fate_score,
                    labeled_endpoint_support=result.labeled_endpoint_support,
                    selected_mass_fraction=result.selected_mass_fraction,
                    upper_selected_mass_fraction=result.upper_selected_mass_fraction,
                    log_relative_descendant_output=result.log_relative_descendant_output))
                    for stage, result in results.items()], ignore_index=True)

    def decode_expression(self, positions, *, genes=None, log_scale=False):
        """Reconstruct expression from fitted molecular coordinates.

        Available for gene-space input modes with a stored expression map.
        Returns a position-by-gene array in the supplied gene order. The result is
        a low-dimensional reconstruction, not an observed transcript count.
        """
        return self._expression_decoder(genes, log_scale)(positions)

    def _expression_decoder(self, genes, log_scale):
        import numpy as np
        import pandas as pd

        mapping = getattr(self, "coordinate_map", {})
        if not {"loading", "mean", "coordinate_scale", "gene_ids"} <= mapping.keys():
            raise ValueError("This model has no expression coordinate map; use a gene-space input mode")
        loading = np.asarray(mapping["loading"], dtype=float)
        index = pd.Index(mapping["gene_ids"])
        columns = np.arange(len(index)) if genes is None else index.get_indexer([genes] if isinstance(genes, str) else list(genes))
        if np.any(columns < 0):
            raise ValueError("Requested genes are absent from the expression coordinate map")
        inverse = np.linalg.pinv(loading)[:, columns]
        offset = mapping["mean"][columns]
        scale = float(mapping["coordinate_scale"])

        def decode(positions):
            x = np.asarray(positions, dtype=float)
            if x.ndim != 2 or x.shape[1] != loading.shape[1] or not np.isfinite(x).all():
                raise ValueError("Positions must be a finite cell-by-coordinate array matching the model")
            value = (x * scale) @ inverse + offset
            return value if log_scale else np.expm1(value)

        return decode

    def mean_expression(self, times, *, genes=None, log_scale=False, block_size=4096):
        """Return mass-weighted mean reconstructed expression at requested times."""
        import numpy as np
        import pandas as pd

        mapping = getattr(self, "coordinate_map", {})
        if "gene_ids" not in mapping:
            raise ValueError("This model has no expression coordinate map")
        genes = list(mapping["gene_ids"]) if genes is None else ([genes] if isinstance(genes, str) else list(genes))
        times = np.atleast_1d(np.asarray(times, dtype=float))
        decode = self._expression_decoder(genes, log_scale)
        rows = []
        for time in times:
            mean = np.zeros(len(genes))
            for positions, _, mass in self.iter_state_distribution(time, block_size=block_size):
                mean += mass @ decode(positions)
            rows.append(mean)
        return pd.DataFrame(rows, index=pd.Index(times, name="time"), columns=genes)

    def info(self):
        return dict(
            model_name=MODEL_NAME,
            intervals=len(self.intervals),
            time_range=[self.intervals[0].source_time, self.intervals[-1].target_time],
            cells=[
                len(self.intervals[0].source_ids),
                *[len(i.target_ids) for i in self.intervals],
            ],
            config=asdict(self.joint_config),
            fit_metadata=self.fit_metadata,
        )
