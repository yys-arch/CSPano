"""Validated, hash-bound prepared molecular snapshots."""

from pathlib import Path
import hashlib
import json
import math
import zipfile

SCHEMA = "cellpano.snapshots"
ARRAYS = {"position", "velocity", "weight", "confidence", "time", "cell_id"}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_inputs(manifest_path, max_input_bytes=512_000_000):
    import numpy as np

    manifest_path = Path(manifest_path).resolve()
    document = json.loads(manifest_path.read_text())
    if set(document) != {
        "schema",
        "coordinate_system",
        "time_units",
        "velocity_units",
        "stages",
    }:
        raise ValueError("Only the documented molecular-input fields are accepted")
    if document["schema"] != SCHEMA:
        raise ValueError("Wrong prepared-input schema")
    for name in ("coordinate_system", "time_units"):
        if not isinstance(document[name], str) or not document[name].strip():
            raise ValueError("Declare " + name)
    if document["velocity_units"] != "coordinate_units_per_time_unit":
        raise ValueError(
            "Velocity must share molecular coordinates and declared time units"
        )
    stages = document["stages"]
    if not isinstance(stages, list) or len(stages) < 2:
        raise ValueError("At least two explicitly ordered snapshots required")
    raw, bindings, names, files = [], [], [], set()
    bytes_total, dimension, previous_time = 0, None, -math.inf
    for stage in stages:
        if not isinstance(stage, dict) or set(stage) != {
            "name",
            "time",
            "file",
            "sha256",
        }:
            raise ValueError("Each stage needs exactly name, time, file and sha256")
        name, timestamp = stage["name"], stage["time"]
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Nonempty unique stage names required")
        if (
            isinstance(timestamp, bool)
            or not isinstance(timestamp, (int, float))
            or not math.isfinite(timestamp)
            or timestamp <= previous_time
        ):
            raise ValueError("Stage times must be finite and strictly increasing")
        if not isinstance(stage["file"], str) or Path(stage["file"]).is_absolute():
            raise ValueError("Snapshot files must be input-directory-relative")
        path = (manifest_path.parent / stage["file"]).resolve()
        if not path.is_relative_to(manifest_path.parent) or path in files:
            raise ValueError("Escaping or duplicate snapshot file")
        if sha(path) != stage["sha256"]:
            raise ValueError("Snapshot hash mismatch: " + stage["file"])
        # Inspect NPY headers before decompressing arrays or allowing allocations.
        with zipfile.ZipFile(path) as archive:
            expected = {key + ".npy" for key in ARRAYS}
            if set(archive.namelist()) != expected or len(archive.namelist()) != len(
                expected
            ):
                raise ValueError("Only the six documented NPZ arrays are accepted")
            for key in ARRAYS:
                with archive.open(key + ".npy") as stream:
                    version = np.lib.format.read_magic(stream)
                    if version == (1, 0):
                        shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                    elif version == (2, 0):
                        shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                    else:
                        raise ValueError("Unsupported NPY header version")
                    if dtype.hasobject:
                        raise ValueError("Object/pickled arrays are prohibited")
                    bytes_total += math.prod(shape) * dtype.itemsize
                    if bytes_total > max_input_bytes:
                        raise MemoryError(
                            "Declared input-array byte budget exceeded before loading"
                        )
        with np.load(path, allow_pickle=False) as archive:
            values = {key: archive[key] for key in ARRAYS}
        for key in ("position", "velocity", "weight", "confidence", "time"):
            if (
                values[key].dtype.kind not in "fiu"
                or not np.isfinite(values[key]).all()
            ):
                raise ValueError("Finite real numeric input required: " + key)
            values[key] = values[key].astype(np.float64, copy=False)
        x, v, w, c = [
            values[key] for key in ("position", "velocity", "weight", "confidence")
        ]
        if x.ndim != 2 or not len(x) or not x.shape[1] or v.shape != x.shape:
            raise ValueError(
                "Position and velocity must be equal nonempty cell-by-coordinate arrays"
            )
        if dimension is not None and x.shape[1] != dimension:
            raise ValueError(
                "All snapshots must share the same molecular coordinate basis"
            )
        if w.shape != (len(x),) or np.any(w <= 0) or not np.isfinite(w.sum()):
            raise ValueError(
                "Strictly positive finite cell weights required for likelihood"
            )
        if c.shape != w.shape or np.any((c < 0) | (c > 1)):
            raise ValueError("Confidence must be one number in [0,1] per cell")
        if values["time"].shape != () or float(values["time"]) != timestamp:
            raise ValueError("NPZ scalar time must equal its manifest time")
        ids = values["cell_id"]
        if (
            ids.dtype.kind != "U"
            or ids.shape != w.shape
            or np.any(np.char.strip(ids) == "")
            or len(np.unique(ids)) != len(ids)
        ):
            raise ValueError(
                "Unique nonempty Unicode cell IDs required within each stage"
            )
        raw.append(values)
        bindings.append(
            dict(
                stage=name,
                time=timestamp,
                file=stage["file"],
                sha256=stage["sha256"],
                cells=len(x),
                raw_weight_sum=float(w.sum()),
            )
        )
        names.append(name)
        files.add(path)
        dimension, previous_time = x.shape[1], timestamp
    return (
        document,
        raw,
        dict(
            input_manifest_sha256=sha(manifest_path),
            stages=bindings,
            cells=sum(len(row["position"]) for row in raw),
            molecular_dimensions=dimension,
            declared_input_array_bytes=bytes_total,
            hidden_subsampling=False,
            molecular_basis_and_velocity_semantics_are_user_declared=True,
        ),
    )
