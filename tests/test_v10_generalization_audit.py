"""Audit-only checks. No model fitting; operational regressions use the compatibility adapter."""

import json
from pathlib import Path

import geopandas as gpd
import joblib
import pandas as pd
import pytest
import rasterio
from shapely.geometry import LineString, Point

from scripts.audit_v10_generalization import (
    assert_fold_preprocessing,
    model_stationarity,
    forbidden_fit,
)
from scripts.predict_aerial_classifier_v10 import acquire_contexts
from staging.aerial_v7_adapter import terrain_crossing_hypotheses

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/experiments/aerial_v10_generalization_audit"
TRAIN = ROOT / "reports/experiments/aerial_culvert_classifier_v10"
CACHE = ROOT / "data/imagery/nys_v7_20261103/full"


@pytest.fixture(scope="module")
def saved():
    manifest = pd.read_csv(TRAIN / "training_manifest.csv")
    features = pd.read_parquet(TRAIN / "inference_features.parquet")
    model = joblib.load(TRAIN / "route_fold_models.joblib")["fusion_both_four:NY28"]
    eligible = manifest.label_eligible & manifest.route.eq("NY214")
    return model, features, manifest, eligible


def test_fold_moments_and_training_objective_without_fitting(saved):
    model, features, manifest, eligible = saved
    assert assert_fold_preprocessing(model, features.loc[eligible]) < 1e-9
    assert (
        model_stationarity(
            model, features.loc[eligible], manifest.loc[eligible, "label"].to_numpy()
        )
        < 1e-5
    )


def test_wrong_route_moments_are_rejected(saved):
    model, features, manifest, _ = saved
    with pytest.raises(AssertionError):
        assert_fold_preprocessing(
            model, features.loc[manifest.label_eligible & manifest.route.eq("NY28")]
        )


def test_wrong_training_labels_fail_stationarity(saved):
    model, features, manifest, eligible = saved
    y = 1 - manifest.loc[eligible, "label"].to_numpy()
    assert model_stationarity(model, features.loc[eligible], y) > 0.01


def test_reported_metrics_reproduce_exactly():
    old = pd.read_csv(TRAIN / "retrieval_metrics.csv")
    new = pd.read_csv(REPORT / "pooled_budget_metrics.csv")
    key = ["model", "route", "budget", "tolerance_m"]
    old = old.set_index(key).sort_index()
    new = new.set_index(key).loc[old.index]
    pd.testing.assert_frame_equal(old, new[old.columns], check_dtype=False, rtol=1e-12, atol=1e-12)


def test_all_culverts_and_nonoverlapping_folds_accounted_for():
    records = pd.read_csv(REPORT / "every_culvert_rank_diagnosis.csv")
    assert len(records) == 31 and records.actual_id.is_unique
    assert records.candidates_within_20m.eq(0).sum() == 5
    leaks = pd.read_csv(REPORT / "fold_leakage_checks.csv")
    assert (
        (
            leaks[
                [
                    "candidate_identity_overlap",
                    "physical_identity_overlap",
                    "patch_sha_overlap",
                    "patch_footprint_overlaps",
                    "source_tile_overlap",
                ]
            ]
            == 0
        )
        .all()
        .all()
    )
    assert leaks.minimum_site_separation_m.min() > 5700


def test_audit_rejects_training():
    with pytest.raises(AssertionError, match="must not fit"):
        forbidden_fit()


def test_empty_terrain_hypotheses_should_return_valid_empty_frame():
    roads = gpd.GeoDataFrame(
        {"id": ["new_road"]}, geometry=[LineString([(0, 0), (100, 0)])], crs=32618
    )
    points = gpd.GeoDataFrame(
        {
            "candidate_id": ["p0", "p1"],
            "road_id": ["new_road"] * 2,
            "road_part_index": [0, 0],
            "road_chainage_m": [0, 100],
            "proposal_kind": ["internal_road_probe"] * 2,
            "elevation_m": [10, 10],
            "negative_tpi_9x9_m": [0, 0],
            "negative_tpi_15x15_m": [0, 0],
            "route_elevation_dip_60m": [0, 0],
            "upstream_area_m2": [0, 0],
        },
        geometry=[Point(0, 0), Point(100, 0)],
        crs=32618,
    )
    assert terrain_crossing_hypotheses(points, roads).empty


def test_cached_contexts_should_survive_missing_original_source(monkeypatch, tmp_path):
    sites = gpd.read_parquet(TRAIN / "ranked_v10_oof.parquet").head(1)
    source = next(iter(json.loads((CACHE / "source_manifest.json").read_text()).values()))[
        "raster"
    ]["path"]
    old = rasterio.open

    def unavailable(path, *args, **kwargs):
        if str(path) == source:
            raise FileNotFoundError("Simulated unavailable original tile")
        return old(path, *args, **kwargs)

    monkeypatch.setattr(rasterio, "open", unavailable)
    patches = acquire_contexts(sites, gpd.GeoDataFrame(geometry=[], crs=32618), tmp_path)
    assert len(patches) == 2
