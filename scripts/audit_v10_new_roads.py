#!/usr/bin/env python3
"""Audit fresh geometry-only road requests; record failures instead of repairing models."""

# ruff: noqa: E402
from pathlib import Path
import json
import sys
import traceback
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import geopandas as gpd
import pandas as pd
from shapely.geometry import box
from sklearn.pipeline import Pipeline
from scripts.predict_aerial_classifier_v10 import run
from culvert_ai.imagery import digest, save_json

OUT = ROOT / "reports/experiments/aerial_v10_generalization_audit"
TRAIN = ROOT / "reports/experiments/aerial_culvert_classifier_v10"


def run_one(name, index, options, training_patches):
    roads = options.loc[options.road_name.eq(name)].copy()
    roads["segment_id"] = [f"audit_new_road_{index}_{i}" for i in range(len(roads))]
    roads["route"] = name
    roads["name"] = name
    source = OUT / f"new_road_{index}_input.parquet"
    roads[["segment_id", "route", "name", "geometry"]].to_parquet(source, index=False)
    reads = []
    denials = []
    fits = []

    def guard(original):
        def read(path, *args, **kwargs):
            identity = str(path)
            if any(
                token in Path(identity).name.lower()
                for token in [
                    "inventory",
                    "experimental_suppression_scores",
                    "negative_label_conflicts",
                    "training_manifest",
                    "candidate_rankings",
                ]
            ):
                denials.append(identity)
                raise AssertionError("Evaluation input denied: " + identity)
            reads.append(identity)
            return original(path, *args, **kwargs)

        return read

    def no_fit(*args, **kwargs):
        fits.append(True)
        raise AssertionError("No training permitted")

    result = dict(
        road=name,
        input=str(source),
        road_length_m=float(roads.length.sum()),
        minimum_distance_to_training_candidates_m=float(roads.minimum_training_distance_m.min()),
        label_inventory_used=False,
        new_to_v10_training=True,
        independent_survey_evidence=False,
    )
    print("Testing " + name, flush=True)
    try:
        with (
            patch.object(pd, "read_csv", guard(pd.read_csv)),
            patch.object(pd, "read_parquet", guard(pd.read_parquet)),
            patch.object(gpd, "read_parquet", guard(gpd.read_parquet)),
            patch.object(gpd, "read_file", guard(gpd.read_file)),
            patch.object(Pipeline, "fit", no_fit),
        ):
            predictions = run(OUT / f"new_road_{index}_inference", segments=source)
        footprints = [box(p.x - 50, p.y - 50, p.x + 50, p.y + 50) for p in predictions.geometry]
        overlaps = sum(a.intersects(b) for a in footprints for b in training_patches)
        result.update(
            status="complete",
            candidate_count=len(predictions),
            imagery_usable=int(predictions.imagery_usable.sum()),
            fallback=bool(predictions.ranking_fallback.any()),
            training_patch_footprint_overlaps=overlaps,
        )
        assert overlaps == 0
    except Exception as exc:
        result.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        (OUT / f"new_road_{index}_traceback.txt").write_text(traceback.format_exc())
    result.update(
        inventory_read_attempts=len(denials), fit_attempts=len(fits), observed_reads=reads
    )
    save_json(OUT / f"new_road_{index}_result.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "observed_reads"}), flush=True)
    return result


if __name__ == "__main__":
    options = gpd.read_parquet(OUT / "new_road_geometry_options.parquet")
    manifest = pd.read_csv(ROOT / "data/imagery/nys_v7_20261103/full/patch_manifest.csv")
    footprints = [box(*json.loads(bounds)) for bounds in manifest.bounds]
    protected = {
        str(p): digest(p)
        for p in [
            TRAIN / "checkpoint.joblib",
            TRAIN / "route_fold_models.joblib",
            ROOT / "models/flow_c_frozen_v1.joblib",
        ]
    }
    results = [
        run_one(name, index, options, footprints)
        for index, name in [(2, "Evergreen Dr"), (3, "Oliverea Rd")]
    ]
    assert protected == {p: digest(Path(p)) for p in protected}
    save_json(OUT / "NEW_ROAD_TESTS.json", dict(models_unchanged=True, results=results))
