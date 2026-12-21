"""Local experimental V10 jobs and previews; no evaluation inventory is loaded."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import re
import threading
import uuid
from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterio.io import MemoryFile
from shapely.geometry import Point

from culvert_ai.aerial_classifier import read_patch
from scripts.predict_aerial_classifier_v10 import run, export_predictions

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/experiments/aerial_culvert_classifier_v10"
RETRAINED = ROOT / "reports/experiments/aerial_culvert_retraining_v10_1"
JOBS = ROOT / "data/imagery/v10_staging_jobs"
POOL = ThreadPoolExecutor(max_workers=1)
LOCK = threading.Lock()
FUTURES = {}


def safe_job(job):
    if not re.fullmatch(r"[a-f0-9]{32}", job):
        raise ValueError("Invalid job identifier")
    return JOBS / job


@lru_cache(maxsize=2)
def development_sites(model="v10"):
    # These are saved route-held-out scores, not full-fit training scores.
    return gpd.read_parquet(
        RETRAINED / "ranked_v10_1_oof.parquet"
        if model == "v10_1"
        else REPORT / "ranked_v10_oof.parquet"
    )


def payload(frame):
    keep = [
        "candidate_id",
        "physical_site_id",
        "route",
        "segment_id",
        "original_v7_rank",
        "experimental_rank",
        "existing_rf_score",
        "image_score",
        "terrain_score",
        "combined_score",
        "imagery_usable",
        "ranking_fallback",
        "failure_reason",
        "score_scope",
        "ranking_model",
        "score_interpretation",
        "physical_evidence",
        "image_year_30m",
        "image_year_100m",
        "flow_accumulation_cells",
        "valley_depth_9x9_m",
        "crossing_angle_perpendicularity",
        "hydrology_edge_risk",
        "confidence_status",
        "quality_warnings",
        "terrain_missing_features",
    ]
    # No truth coordinates or labels in inference API, even for the saved demo.
    result = frame[[c for c in keep if c in frame] + ["geometry"]].to_crs(4326)
    return json.loads(result.to_json(na="null"))


def create_job(request):
    if not isinstance(request, dict):
        raise ValueError("Expected an object")
    if request.get("model", "v10") not in {"v7", "v10", "v10_1", "v11"}:
        raise ValueError("Unknown aerial model")
    scope = request.get("scope", "development")
    if scope not in {"development", "region"}:
        raise ValueError("Choose development or region")
    if scope == "region":
        values = np.array(
            [
                float(request["latitude"]),
                float(request["longitude"]),
                float(request.get("radius_m", 500)),
            ]
        )
        if (
            not np.isfinite(values).all()
            or not -90 <= values[0] <= 90
            or not -180 <= values[1] <= 180
            or not 100 <= values[2] <= 2000
        ):
            raise ValueError("Valid coordinates and a 100–2000 m radius are required")
    with LOCK:
        if any(not future.done() for future in FUTURES.values()):
            raise ValueError("An aerial analysis is already running. Wait for it to finish.")
        job = uuid.uuid4().hex
        directory = safe_job(job)
        directory.mkdir(parents=True)
        (directory / "request.json").write_text(json.dumps(request))
        FUTURES[job] = POOL.submit(execute, request, directory)
    return job


def v11_checkpoint():
    pointer = ROOT / "staging/v11_active.json"
    if not pointer.exists():
        raise ValueError(
            "V11 is not trained/imported yet. Train on HPC and import the verified results ZIP first."
        )
    target = Path(json.loads(pointer.read_text())["directory"]).resolve()
    if not target.is_relative_to((ROOT / "models/experiments/v11_imports").resolve()):
        raise ValueError("Invalid V11 import path")
    return target / "weights.pt"


def execute(request, directory):
    selected_checkpoint = (
        v11_checkpoint()
        if request.get("model") == "v11"
        else (RETRAINED if request.get("model") == "v10_1" else REPORT) / "checkpoint.joblib"
    )
    if request.get("scope", "development") == "development" and request.get("model") == "v11":
        frame = run(
            directory / "result",
            checkpoint=selected_checkpoint,
            candidates=ROOT
            / "reports/experiments/v7_physical_crossings_final_20261020/ranked_v7_frozen_rf.parquet",
            patch_manifest=ROOT / "data/imagery/nys_v7_20261103/full/patch_manifest.csv",
        )
        route = request.get("route", "ALL")
        if route not in {"ALL", "NY214", "NY28"}:
            raise ValueError("Unknown development route")
        if route != "ALL":
            frame = frame.loc[frame.route.eq(route)].copy()
        export_predictions(frame, directory / "result")
        return payload(frame)
    if request.get("scope", "development") == "development":
        frame = development_sites(request.get("model", "v10")).copy()
        route = request.get("route", "ALL")
        if route not in {"ALL", "NY214", "NY28"}:
            raise ValueError("Unknown development route")
        if route != "ALL":
            frame = frame.loc[frame.route.eq(route)].copy()
        frame["ranking_fallback"] = False
        export_predictions(frame, directory / "result")
        return payload(frame)
    center = (
        gpd.GeoSeries([Point(float(request["longitude"]), float(request["latitude"]))], crs=4326)
        .to_crs(32618)
        .iloc[0]
    )
    area = center.buffer(float(request.get("radius_m", 500)))
    # The shared inference entry point checks actual road geometry and DEM masks.
    # A search circle alone is not a valid coverage test for the selected road.
    roads = gpd.read_file(ROOT / "data/raw/roads.gpkg").to_crs(32618)
    roads = roads.loc[roads.intersects(area)].copy()
    road_name = str(request.get("road_name", "")).strip()
    if road_name:
        roads = roads.loc[roads["name"].fillna("").str.casefold().eq(road_name.casefold())]
    roads.geometry = roads.geometry.intersection(area)
    roads = roads.explode(index_parts=False).reset_index(drop=True)
    roads = roads.loc[roads.geom_type.eq("LineString") & roads.length.gt(30)].copy()
    if roads.empty:
        raise ValueError("No supported road lines in this area or with that exact name")
    if roads.length.sum() > 12000:
        raise ValueError("Choose a smaller radius or one road; maximum 12 road km per job")
    roads["segment_id"] = [f"request_{i}_{row.id}" for i, row in enumerate(roads.itertuples())]
    roads["route"] = roads["name"].fillna(roads["id"].astype(str)).astype(str)
    roads["name"] = roads.route
    roadpath = directory / "requested_roads.parquet"
    roads[["segment_id", "route", "name", "geometry"]].to_parquet(roadpath, index=False)
    frame = run(
        directory / "result",
        checkpoint=selected_checkpoint,
        segments=roadpath,
        allow_download=request.get("allow_download") is True,
    )
    return payload(frame)


def status(job):
    directory = safe_job(job)
    status_path = directory / "result/run_status.json"
    operation = json.loads(status_path.read_text()) if status_path.exists() else {}
    future = FUTURES.get(job)
    if future is None:
        path = directory / "result/predictions.parquet"
        if path.exists():
            return {
                "status": "complete",
                "sites": payload(gpd.read_parquet(path)),
                "operation": operation,
            }
        raise ValueError("Unknown or interrupted job; start a new analysis")
    if not future.done():
        return {"status": "running"}
    error = future.exception()
    if error:
        return {"status": "failed", "error": str(error), "operation": operation}
    return {"status": "complete", "sites": future.result(), "operation": operation}


def preview(job, candidate_id, context):
    if context not in (30, 100):
        raise ValueError("Invalid image context")
    directory = safe_job(job)
    result = gpd.read_parquet(directory / "result/predictions.parquet")
    rows = result.loc[result.candidate_id.eq(candidate_id)]
    if len(rows) != 1:
        raise ValueError("Unknown candidate")
    path = rows.iloc[0].get(f"patch_{context}m")
    if not isinstance(path, str):
        raise ValueError("No usable image preview")
    path = Path(path).resolve()
    if not path.is_relative_to((ROOT / "data/imagery").resolve()):
        raise ValueError("Invalid preview path")
    image, _ = read_patch(path, rows.iloc[0].geometry, context)
    with MemoryFile() as mem:
        with mem.open(
            driver="PNG", width=image.shape[2], height=image.shape[1], count=3, dtype="uint8"
        ) as dst:
            dst.write(np.clip(image[:3] * 255, 0, 255).astype("uint8"))
        return mem.read()


def download(job, kind):
    if kind not in {"csv", "geojson"}:
        raise ValueError("Unknown export format")
    path = safe_job(job) / "result" / f"predictions.{kind}"
    return path.read_bytes()
