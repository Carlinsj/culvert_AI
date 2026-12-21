"""Leakage, image contracts, fallback and real-checkpoint inference regressions."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.enums import ColorInterp
from rasterio.transform import from_origin
from shapely.geometry import Point

from culvert_ai.aerial_classifier import (
    TERRAIN,
    extract_features,
    image_descriptor,
    make_model,
    model_columns,
    predict,
    read_patch,
    route_splits,
)
from culvert_ai.imagery import digest

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/experiments/aerial_culvert_classifier_v10"


def raster(path, alpha=False):
    rng = np.random.default_rng(19)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=100,
        height=100,
        count=4,
        dtype="uint8",
        photometric="MINISBLACK",
        crs=32618,
        transform=from_origin(0, 30, 0.3, 0.3),
    ) as dst:
        dst.write(rng.integers(0, 256, (4, 100, 100), dtype="uint8"))
        dst.colorinterp = (
            ColorInterp.red,
            ColorInterp.green,
            ColorInterp.blue,
            ColorInterp.alpha if alpha else ColorInterp.undefined,
        )
        dst.write_mask(np.full((100, 100), 255, dtype="uint8"))


def test_band_mask_alignment_and_hash(tmp_path):
    p = tmp_path / "four.tif"
    raster(p)
    image, meta = read_patch(p, Point(15, 15), 30, digest(p))
    assert image.shape == (4, 96, 96) and meta["valid_fraction"] == 1
    assert image.min() >= 0 and image.max() <= 1
    with pytest.raises(ValueError, match="center"):
        read_patch(p, Point(16, 15), 30)
    with pytest.raises(ValueError, match="checksum"):
        read_patch(p, expected_hash="bad")
    with pytest.raises(ValueError, match="geographic size"):
        read_patch(p, side=100)
    p = tmp_path / "alpha.tif"
    raster(p, True)
    with pytest.raises(ValueError, match="alpha"):
        read_patch(p)


def test_fourth_band_is_explicit_and_rgb_unchanged():
    image = np.random.default_rng(20).uniform(size=(4, 96, 96))
    first = image_descriptor(image, 30)
    image[3] = 0
    second = image_descriptor(image, 30)
    assert any(first[k] != second[k] for k in first if "_band4_" in k)
    assert all(first[k] == second[k] for k in first if "_band4_" not in k)
    assert not any("ndvi" in k for k in first)


def test_feature_whitelist_excludes_label_and_identity_shortcuts():
    columns = (
        list(image_descriptor(np.zeros((4, 96, 96)), 30)) + list(TERRAIN) + ["existing_rf_score"]
    )
    forbidden = [
        "label",
        "longitude",
        "route",
        "candidate_id",
        "nearest_recorded_culvert_m",
        "is_culvert",
        "source_field_report_observed",
    ]
    image, terrain = model_columns(columns + forbidden, "fusion_30_four")
    assert not set(forbidden) & set(image + terrain)


def test_fold_scaling_and_pca_train_only():
    rng = np.random.default_rng(31)
    x = pd.DataFrame(rng.normal(size=(30, 10)), columns=[f"im30_red_{i}" for i in range(10)])
    labels = np.arange(30) % 2
    model = make_model(x, "image_30_rgb").fit(x.iloc[:20], labels[:20])
    scaler = model.named_steps["features"].named_transformers_["image"].named_steps["scale"]
    np.testing.assert_allclose(scaler.mean_, x.iloc[:20].mean())
    before = scaler.mean_.copy()
    model.predict_proba(x.iloc[20:] * 10000)
    np.testing.assert_array_equal(before, scaler.mean_)


def test_routes_and_context_overlap_are_purged():
    sites = gpd.GeoDataFrame(
        {"route": ["A", "A", "B", "B"]},
        geometry=[Point(0, 0), Point(10, 0), Point(50, 0), Point(3000, 0)],
        crs=32618,
    )
    _, train, held, sep = next(route_splits(sites, np.ones(4, bool)))
    assert train.tolist() == [3] and held.tolist() == [0, 1] and sep[train].min() > 1000


@pytest.fixture
def actual():
    if not (REPORT / "checkpoint.joblib").exists():
        pytest.skip("Local experiment artifacts unavailable")
    sites = gpd.read_parquet(
        ROOT
        / "reports/experiments/v7_physical_crossings_final_20261020/ranked_v7_frozen_rf.parquet"
    ).head(4)
    manifest = pd.read_csv(ROOT / "data/imagery/nys_v7_20261103/full/patch_manifest.csv")
    return sites, manifest


def test_real_prediction_ignores_label_fields_and_preserves_geometry(actual):
    sites, manifest = actual
    a = predict(sites, manifest, REPORT / "checkpoint.joblib")
    altered = sites.copy()
    for col in ["is_culvert", "label", "longitude", "latitude", "source_field_report_observed"]:
        altered[col] = 9999
    manifest = manifest.copy()
    manifest["label"] = 9999
    manifest["label_eligible"] = False
    b = predict(altered, manifest, REPORT / "checkpoint.joblib")
    np.testing.assert_array_equal(a.combined_score, b.combined_score)
    assert a.candidate_id.tolist() == b.candidate_id.tolist()
    assert a.set_index("candidate_id").geometry.equals(
        sites.set_index("candidate_id").loc[a.candidate_id].geometry
    )


def test_missing_patch_falls_back_to_whole_v7_order(actual):
    sites, manifest = actual
    manifest = manifest.loc[~manifest.candidate_id.eq(sites.iloc[0].candidate_id)]
    out = predict(sites, manifest, REPORT / "checkpoint.joblib")
    assert len(out) == len(sites) and out.ranking_fallback.all()
    assert out.original_v7_rank.tolist() == [1, 2, 3, 4]
    assert not out.iloc[0].imagery_usable


def test_duplicate_context_rejected(actual):
    sites, manifest = actual
    with pytest.raises(ValueError, match="Duplicate image"):
        extract_features(sites, pd.concat([manifest, manifest.head(1)]))


def test_audit_counts_quarantine_and_overlaps():
    from scripts.train_aerial_classifier_v10 import build_dataset

    sites = build_dataset()
    assert sites.label.eq(1).sum() == 25 and sites.label.eq(0).sum() == 92
    assert sites.quarantined.sum() == 3
    assert sites.loc[sites.quarantined, "label"].isna().all()
    assert sites.loc[sites.label.notna(), "coverage_status"].eq("confirmed_complete").all()
    for _, train, held, distance in route_splits(sites, sites.label_eligible.to_numpy()):
        assert not set(sites.iloc[train].physical_site_id) & set(sites.iloc[held].physical_site_id)
        assert distance[train].min() > 1000


def test_checkpoint_replay_matches_saved_full_fit(actual):
    sites, manifest = actual
    predictions = predict(sites, manifest, REPORT / "checkpoint.joblib").set_index("candidate_id")
    saved = pd.read_csv(REPORT / "candidate_rankings.csv").set_index("candidate_id")
    np.testing.assert_allclose(
        predictions.combined_score, saved.loc[predictions.index, "fit_fusion_both_four"], rtol=1e-12
    )


def test_staging_payload_excludes_labels_and_preview_paths():
    from staging.aerial_service import development_sites, payload, safe_job

    result = payload(development_sites().head(1))
    properties = result["features"][0]["properties"]
    assert "label" not in properties and "patch_30m" not in properties
    assert "original_v7_rank" in properties and "experimental_rank" in properties
    with pytest.raises(ValueError):
        safe_job("../../private")


def test_saved_coordinates_match_original():
    original = gpd.read_parquet(
        ROOT
        / "reports/experiments/v7_physical_crossings_final_20261020/ranked_v7_frozen_rf.parquet"
    ).set_index("candidate_id")
    result = (
        gpd.read_parquet(REPORT / "ranked_v10_oof.parquet")
        .set_index("candidate_id")
        .loc[original.index]
    )
    assert len(result) == 142 and result.geometry.equals(original.geometry)


def test_scored_adapter_uses_frozen_rf_without_changing_geometry(monkeypatch, actual):
    from staging import aerial_v7_adapter
    from scripts import evaluate_v7_physical_crossings

    sites, _ = actual
    raw = sites.drop(columns="existing_rf_score")
    monkeypatch.setattr(aerial_v7_adapter, "sealed_with_empty_schema", lambda *_: raw.copy())
    monkeypatch.setattr(
        evaluate_v7_physical_crossings, "frozen_scores", lambda frame: np.arange(len(frame)) / 10
    )
    result = aerial_v7_adapter.scored_baseline(None, None)
    assert result.geometry.equals(raw.geometry)
    assert result.candidate_id.equals(raw.candidate_id)
    assert result.existing_rf_score.tolist() == [0, 0.1, 0.2, 0.3]


def test_adapter_isolates_namespace_without_mutating_frozen_runner(monkeypatch):
    from staging import aerial_v7_adapter
    from scripts import validate_independent_v7_routes as frozen

    original = frozen.generate.__globals__["sealed_candidates"]
    seen = {}

    def fake_function(code, namespace, *args):
        seen.update(namespace)
        return lambda segments, output: (segments, output)

    monkeypatch.setattr(aerial_v7_adapter, "FunctionType", fake_function)
    assert aerial_v7_adapter.generate("road", "output") == ("road", "output")
    assert seen["sealed_candidates"] is aerial_v7_adapter.scored_baseline
    assert frozen.generate.__globals__["sealed_candidates"] is original


def test_real_saved_inference_exports_have_no_evaluation_labels(tmp_path):
    from scripts.predict_aerial_classifier_v10 import export_predictions

    sites = gpd.read_parquet(REPORT / "ranked_v10_oof.parquet").head(3)
    export_predictions(sites, tmp_path)
    frame = pd.read_csv(tmp_path / "predictions.csv")
    assert len(frame) == 3
    assert not {"label", "actual_id", "historical_label", "label_provenance"} & set(frame)
    geo = gpd.read_file(tmp_path / "predictions.geojson")
    assert set(geo.candidate_id) == set(frame.candidate_id)


def test_region_validation_rejects_invalid_coordinates():
    from staging.aerial_service import create_job

    for request in [
        dict(scope="invalid"),
        dict(scope="region", latitude=100, longitude=0),
        dict(scope="region", latitude=42, longitude=-74, radius_m=99999),
    ]:
        with pytest.raises(ValueError):
            create_job(request)


def test_empty_candidate_scoring_does_not_call_rf(monkeypatch):
    from staging.aerial_v7_adapter import frozen_scores_with_empty
    from scripts import evaluate_v7_physical_crossings

    def forbidden(_):
        raise AssertionError("RF must not receive an empty batch")

    monkeypatch.setattr(evaluate_v7_physical_crossings, "frozen_scores", forbidden)
    assert frozen_scores_with_empty(gpd.GeoDataFrame(geometry=[])).shape == (0,)
