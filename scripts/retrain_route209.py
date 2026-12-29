#!/usr/bin/env python3
"""Train a new review model and rescore Route 209. Never overwrite baseline/models."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
from shapely.geometry import Point
from threadpoolctl import threadpool_limits
from culvert_ai.aerial_classifier import extract_features
from culvert_ai.imagery import save_json
from culvert_ai.route209_learning import (
    latest_reviews,
    review_fingerprint,
    eligible,
    feature_matrix,
    make_model,
    held_route_metrics,
)
from scripts.build_route209 import public_id, DATA, compatible_features
from scripts.train_aerial_classifier_v10 import build_dataset, CACHE
from scripts.predict_aerial_classifier_v10 import acquire_contexts
from scripts.evaluate_v7_physical_crossings import frozen_scores
from staging.hydrology_sites import physical_measurements


def read_reviews(store):
    return latest_reviews([json.loads(p.read_text()) for p in (store / "reviews").glob("*.json")])


def measure_manual(reviews, store):
    manual = [r for r in reviews if r["origin"] == "manual"]
    if not manual:
        return None
    roads = gpd.read_file(ROOT / "data/raw/roads.gpkg").to_crs(32618)
    roads["route_id"] = roads.id.astype(str)
    route = gpd.read_parquet(DATA / "roads.parquet").to_crs(32618)
    points = gpd.GeoDataFrame(
        [
            {
                "candidate_id": r["site_id"],
                "physical_site_id": r["site_id"],
                "route": "US209",
                "geometry": Point(r["longitude"], r["latitude"]),
            }
            for r in manual
        ],
        crs=4326,
    ).to_crs(32618)
    nearest = [route.geometry.distance(p).idxmin() for p in points.geometry]
    points["road_id"] = [str(route.loc[i].id) for i in nearest]
    points["route_id"] = points.road_id
    points["segment_id"] = [route.loc[i].segment_id for i in nearest]
    points["road_part_index"] = 0
    points["proposal_kind"] = "human_added_site"
    # No surveyed crossing bearing was supplied for a manual point.
    points["crossing_angle_degrees"] = np.nan
    measured = physical_measurements(
        points,
        roads,
        gpd.read_file(ROOT / "data/raw/streams.gpkg"),
        ROOT / "data/processed/hydrology/usgs_3dep_10m",
    )
    measured["existing_rf_score"] = frozen_scores(measured)
    measured.to_parquet(store / "manual_features.parquet", index=False)
    return measured


def run_once(store, reviews):
    revision = review_fingerprint(reviews)
    baseline_id = json.loads((ROOT / "web/data/route209/baseline.geojson").read_text())["metadata"][
        "baseline_id"
    ]
    version = (
        "review209_"
        + hashlib.sha256(f"{revision}:{baseline_id}:physical51_rgbpca8_v1".encode()).hexdigest()[
            :16
        ]
    )
    output = store / "models" / version
    output.mkdir(parents=True, exist_ok=True)
    if (output / "result.json").exists() and (output / "model.joblib").exists():
        save_json(store / "model-state.json", json.loads((output / "result.json").read_text()))
        return
    save_json(
        store / "model-state.json",
        {
            "status": "training",
            "review_fingerprint": revision,
            "model_version": version,
            "started_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    development = build_dataset()
    development = development.loc[development.label_eligible].reset_index(drop=True)
    dev_features, _ = extract_features(development, pd.read_csv(CACHE / "patch_manifest.csv"))
    sites = (
        gpd.read_parquet(DATA / "generation/ranked_v7_sites.parquet")
        .to_crs(32618)
        .reset_index(drop=True)
    )
    descriptors = pd.read_parquet(DATA / "image_features.parquet")
    for relative in ["route209_accuracy_improvement/selected_features.parquet", "route209_ranking_optimization/selected_features.parquet", "route209_precision_optimization/selected_features.parquet"]:
        experimental_path = ROOT / "reports/experiments" / relative
        if not experimental_path.exists():
            continue
        extra = gpd.read_parquet(experimental_path).to_crs(32618)
        extra = extra.loc[~extra.candidate_id.isin(sites.candidate_id)].copy()
        reviewed_ids = {r['site_id'] for r in reviews if eligible(r)}
        extra = extra.loc[extra.candidate_id.map(public_id).isin(reviewed_ids)].copy()
        sites = gpd.GeoDataFrame(pd.concat([sites, extra], ignore_index=True), crs=32618)
        descriptors = pd.concat([descriptors, pd.DataFrame(np.nan, index=range(len(extra)), columns=descriptors.columns)], ignore_index=True)
    # build_route209 stores descriptors in exactly the generator's row order.
    manual = measure_manual(reviews, store)
    if manual is not None:
        manifest = acquire_contexts(
            manual,
            gpd.read_parquet(DATA / "roads.parquet"),
            store / "manual_imagery",
            allow_download=False,
            source_roots=(DATA / "imagery",),
        )
        manual_descriptors, _ = extract_features(manual, manifest)
        sites = gpd.GeoDataFrame(pd.concat([sites, manual], ignore_index=True), crs=32618)
        descriptors = pd.concat([descriptors, manual_descriptors], ignore_index=True)
    # Manual identifiers are preserved instead of hashed so exports join to reviews.
    ids = [
        str(r.candidate_id)
        if str(r.candidate_id).startswith("manual_")
        else public_id(r.candidate_id)
        for r in sites.itertuples()
    ]
    lookup = {sid: i for i, sid in enumerate(ids)}
    selected = [r for r in reviews if eligible(r)]
    if not selected:
        raise ValueError("No verified training labels")
    if any(r["site_id"] not in lookup for r in selected):
        raise ValueError("Review refers to an unknown candidate")
    review_indices = [lookup[r["site_id"]] for r in selected]
    # Match the operational feature contract, including road normalization,
    # instead of silently filling the historical V7's absent fields with zero.
    development, fitted = compatible_features(development)
    sites, _ = compatible_features(
        sites, gpd.read_parquet(DATA / "generation/internal_measurements.parquet")
    )
    physical = list(
        dict.fromkeys(
            [
                *fitted["feature_columns"],
                "flow_accumulation_cells",
                "upstream_area_m2",
                "crossing_angle_perpendicularity",
            ]
        )
    )
    xdev = feature_matrix(development, dev_features, physical)
    xroute = feature_matrix(sites, descriptors, physical)
    x = pd.concat([xdev, xroute.iloc[review_indices]], ignore_index=True)
    y = np.r_[
        development.label.to_numpy(int), [int(r["status"] == "confirmed_culvert") for r in selected]
    ]
    routes = np.r_[development.route.to_numpy(), ["US209"] * len(selected)]
    geometry = list(development.geometry) + list(sites.geometry.iloc[review_indices])
    xy = np.array([[p.x, p.y] for p in geometry])
    image = [c for c in x if c.startswith("im")]
    # If route imagery is absent, don't train on an image-domain missingness shortcut.
    use_images = bool(xroute[image].notna().any(axis=1).any())
    with threadpool_limits(limits=2):
        metrics = held_route_metrics(x, y, routes, xy, physical, image, use_images)
        model = make_model(physical, image, use_images)
        model.fit(x, y)
        scores = model.predict_proba(xroute)[:, 1]
    ordered = sorted(range(len(sites)), key=lambda i: (-scores[i], ids[i]))
    ranks = {idx: rank + 1 for rank, idx in enumerate(ordered)}
    result = {sid: {"score": float(scores[i]), "rank": ranks[i]} for i, sid in enumerate(ids)}
    joblib.dump(
        {
            "model": model,
            "columns": list(x),
            "physical_columns": physical,
            "version": version,
            "review_fingerprint": revision,
        },
        output / "model.joblib",
    )
    save_json(
        output / "training_manifest.json",
        {
            "reviews": selected,
            "development_labels": len(development),
            "total_labels": len(y),
            "feature_columns": list(x),
            "use_rgb": use_images,
            "folds": metrics,
        },
    )
    payload = {
        "status": "complete",
        "model_version": version,
        "review_fingerprint": revision,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "baseline_id": json.loads((ROOT / "web/data/route209/baseline.geojson").read_text())[
            "metadata"
        ]["baseline_id"],
        "review_labels": len(selected),
        "positive_reviews": sum(r["status"] == "confirmed_culvert" for r in selected),
        "negative_reviews": sum(r["status"] == "no_culvert" for r in selected),
        "development_labels": len(development),
        "physical_feature_count": len(physical),
        "rgb_used": use_images,
        "folds": metrics,
        "scores": result,
        "notice": "Experimental feedback-trained model. Reviewed sites are training data; their fitted scores are not validation. Baseline remains sealed.",
    }
    save_json(output / "result.json", payload)
    save_json(store / "model-state.json", payload)


def run(store):
    store = Path(store)
    store.mkdir(parents=True, exist_ok=True)
    with (store / "training.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        # Drain updates made while a model was fitting. A remote polling worker
        # also retries unprocessed revisions after interruption/restart.
        while True:
            reviews = read_reviews(store)
            if not any(eligible(r) for r in reviews):
                return
            state = (
                json.loads((store / "model-state.json").read_text())
                if (store / "model-state.json").exists()
                else {}
            )
            baseline_id = json.loads((ROOT / "web/data/route209/baseline.geojson").read_text())[
                "metadata"
            ]["baseline_id"]
            if (
                state.get("status") == "complete"
                and state.get("review_fingerprint") == review_fingerprint(reviews)
                and state.get("baseline_id") == baseline_id
            ):
                return
            try:
                run_once(store, reviews)
            except Exception as error:
                save_json(
                    store / "model-state.json",
                    {
                        "status": "failed",
                        "message": str(error),
                        "review_fingerprint": review_fingerprint(reviews),
                    },
                )
                traceback.print_exc()
                raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=DATA / "review-store")
    run(parser.parse_args().store)
