"""Portable paths, hashing and fail-closed input validation (no GIS or GPU required)."""

import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np


TERRAIN_SCHEMA = [
    "flow_accumulation_cells",
    "crossing_angle_perpendicularity",
    "valley_depth_9x9_m",
    "valley_depth_15x15_m",
    "negative_tpi_9x9_m",
    "route_elevation_dip_60m",
    "slope_degrees",
    "terrain_roughness_9x9_m",
    "distance_to_dem_road_drainage_crossing_0p1km2_m",
    "nearest_crossing_upstream_area_0p1km2_m2",
    "hydrology_edge_risk",
    "distance_to_nearest_stream_m",
]


def root():
    return Path(os.environ.get("V11_PROJECT_ROOT", Path(__file__).resolve().parents[3])).resolve()


def paths():
    r = root()
    return dict(
        root=r,
        data=Path(os.environ.get("V11_DATA_DIR", r / "data/v11/prepared")),
        imagery=Path(os.environ.get("V11_IMAGERY_CACHE", r / "data/imagery")),
        checkpoints=Path(os.environ.get("V11_CHECKPOINT_DIR", r / "runs/v11/checkpoints")),
        output=Path(os.environ.get("V11_MODEL_OUTPUT", r / "runs/v11/output")),
        config=Path(os.environ.get("V11_CONFIG", r / "configs/v11/ood.json")),
    )


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def signature(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def validate(data, config, require_approval=False):
    data = Path(data)
    config = Path(config)
    missing = [str(p) for p in [data / "dataset.json", config] if not p.is_file()]
    if missing:
        raise ValueError("Missing required inputs: " + ", ".join(missing))
    meta = json.loads((data / "dataset.json").read_text())
    cfg = json.loads(config.read_text())
    if require_approval and meta.get("gpu_ready") is False:
        raise ValueError(
            "GPU training is blocked by the sealed dataset manifest: "
            + meta.get("gpu_blocker", "dataset readiness has not been established")
        )
    if meta.get("terrain_features") != TERRAIN_SCHEMA:
        raise ValueError("Unexpected inference feature schema")
    if meta.get("schema") != "v11-prepared-1":
        raise ValueError("Unsupported dataset schema")
    for name, h in meta["files"].items():
        p = data / name
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Unsafe data path")
        if not p.is_file():
            raise ValueError("Missing required dataset: " + str(p))
        if sha(p) != h:
            raise ValueError("Dataset checksum mismatch: " + name)
    images = np.load(data / "images.npy", mmap_mode="r", allow_pickle=False)
    terrain = np.load(data / "terrain.npy", mmap_mode="r", allow_pickle=False)
    labels = np.load(data / "labels.npy", allow_pickle=False)
    rows = list(csv.DictReader((data / "manifest.csv").open()))
    n = len(rows)
    if images.shape != (n, 2, 3, 96, 96) or images.dtype != np.uint8:
        raise ValueError("Invalid RGB context tensor")
    if (
        terrain.shape != (n, len(meta["terrain_features"]))
        or not np.isin(labels, [-1, 0, 1]).all()
        or labels.shape != (n,)
    ):
        raise ValueError("Invalid features or labels")
    if len({r["physical_site_id"] for r in rows}) != n:
        raise ValueError("Duplicate physical crossing")
    if len({r["candidate_id"] for r in rows}) != n:
        raise ValueError("Duplicate candidate")
    for row, y in zip(rows, labels):
        if y >= 0 and (
            row["label_status"] not in ("verified_positive", "verified_negative")
            or row["coverage_status"] != "confirmed_complete"
        ):
            raise ValueError("Unverified label admitted")
        if row["label_status"] == "quarantined":
            raise ValueError("Quarantined data admitted")
    for name, fold in meta["folds"].items():
        a, b = fold["train"], fold["validation"]
        if set(a) & set(b) or not a or not b:
            raise ValueError("Invalid geographic split " + name)
        if min(a + b) < 0 or max(a + b) >= n or np.any(labels[a + b] < 0):
            raise ValueError("Unlabeled or invalid fold index")
        if set(rows[i]["route"] for i in a) & set(rows[i]["route"] for i in b):
            raise ValueError("Route leakage")
        if len(np.unique(labels[a])) < 2 or len(np.unique(labels[b])) < 2:
            raise ValueError("Fold lacks a class")
    if cfg.get("pu", {}).get("enabled"):
        raise ValueError(
            "PU disabled: no defensible prevalence or selection model; unlabeled is not negative"
        )
    if cfg.get("include_rf") is not False:
        raise ValueError("RF is an exposed baseline only, not a V11 neural feature")
    if (
        set(cfg["optimizers"]) != {"adamw", "sgd"}
        or cfg["optimizers"]["sgd"].get("momentum") != 0.9
    ):
        raise ValueError("Use the predefined AdamW and SGD momentum 0.9 comparison")
    if cfg["architecture"] != "compact_two_context_v1":
        raise ValueError("Unsupported architecture")
    if cfg["epochs"] < 1 or cfg["batch_size"] < 1 or cfg["patience"] < 1:
        raise ValueError("Invalid training configuration")
    if (
        require_approval
        and not meta.get("synthetic")
        and os.environ.get("V11_DATA_APPROVED") != "1"
    ):
        raise ValueError(
            "Confirm NYSDOT/imagery transfer and use permission first; then set V11_DATA_APPROVED=1. No permission is inferred from inventory possession."
        )
    return meta, cfg, rows
