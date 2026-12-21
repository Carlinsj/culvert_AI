import json
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import LineString
from culvert_ai.route209_learning import (
    latest_reviews,
    review_fingerprint,
    eligible,
    feature_matrix,
    make_model,
    held_route_metrics,
)
from scripts.build_route209 import select_roads


def test_old_route_is_not_the_current_highway():
    roads = gpd.GeoDataFrame(
        {
            "id": ["1", "2", "3"],
            "name": ["US Hwy 209", "Old Rte 209", "US Hwy 2090"],
            "geometry": [LineString([(-74, 42), (-74, 42.01)])] * 3,
        },
        crs=4326,
    )
    result = select_roads(roads)
    assert list(result.id) == ["1"]


def test_revision_and_label_eligibility():
    first = {
        "site_id": "a",
        "event_id": "1",
        "saved_at": "2026-01-01",
        "status": "confirmed_culvert",
        "evidence_basis": "field",
    }
    later = {**first, "event_id": "2", "saved_at": "2026-01-02", "status": "uncertain"}
    assert latest_reviews([later, first]) == [later]
    assert eligible(first) and not eligible(later)
    assert not eligible({**first, "status": "no_culvert", "evidence_basis": "imagery"})
    assert review_fingerprint([first]) != review_fingerprint([later])


def test_features_exclude_labels_coordinates_and_unverified_band():
    sites = pd.DataFrame({"slope": [2, 3], "label": [0, 1], "longitude": [-74, -74]})
    descriptors = pd.DataFrame(
        {"im30_red_mean": [0.1, 0.3], "im30_band4_mean": [0.1, 0.2], "label": [0, 1]}
    )
    matrix = feature_matrix(sites, descriptors, ["slope"])
    assert list(matrix) == ["slope", "im30_red_mean"]


def test_training_changes_scores_and_held_routes_are_disjoint():
    rng = np.random.default_rng(209)
    x = pd.DataFrame({"a": rng.normal(size=40), "b": rng.normal(size=40)})
    y = (x.a > 0).to_numpy(int)
    model = make_model(["a", "b"], [], False).fit(x, y)
    first = model.predict_proba(x)[:, 1]
    reversed_model = make_model(["a", "b"], [], False).fit(x, 1 - y)
    assert not np.allclose(first, reversed_model.predict_proba(x)[:, 1])
    groups = np.array(["A"] * 20 + ["B"] * 20)
    xy = np.c_[np.arange(40) * 2000, np.zeros(40)]
    metrics = held_route_metrics(x, y, groups, xy, ["a", "b"], [], False)
    assert all(m["train_count"] == 20 and m["held_count"] == 20 for m in metrics)


def test_actual_baseline_is_unique_finite_inventory_free_and_route_bounded():
    path = Path("web/data/route209/baseline.geojson")
    payload = json.loads(path.read_text())
    assert payload["metadata"]["inventory_used_for_generation"] is False
    features = payload["features"]
    assert len(features) == len({f["properties"]["site_id"] for f in features})
    assert sorted(f["properties"]["rank_v7"] for f in features) == list(range(1, len(features) + 1))
    assert all(np.isfinite(f["geometry"]["coordinates"]).all() for f in features)
    assert not any(
        key in path.read_text()
        for key in ['"label":', '"ground_truth"', '"known_culvert_distance_m"']
    )
    roads = gpd.read_file("web/data/route209/roads.geojson").to_crs(32618).geometry.union_all()
    points = gpd.GeoDataFrame.from_features(features, crs=4326).to_crs(32618)
    assert points.geometry.distance(roads).max() < 2


def test_review_training_measures_manual_point_and_publishes_only_to_test_store(tmp_path):
    """Execution fixture only: these simulated decisions never enter real reviews."""
    from scripts.retrain_route209 import run

    baseline = json.loads(Path("web/data/route209/baseline.geojson").read_text())
    original = baseline["features"][0]
    road = gpd.read_parquet("data/route209/roads.parquet").to_crs(32618)
    manual = (
        gpd.GeoSeries([road.geometry.iloc[0].interpolate(1000)], crs=32618).to_crs(4326).iloc[0]
    )
    event = {
        "event_id": "simulated1",
        "saved_at": "2026-11-23T00:00:00Z",
        "site_id": original["properties"]["site_id"],
        "origin": "prediction",
        "longitude": original["geometry"]["coordinates"][0],
        "latitude": original["geometry"]["coordinates"][1],
        "status": "confirmed_culvert",
        "evidence_basis": "field",
        "reviewer": "SYNTHETIC EXECUTION FIXTURE",
        "notes": "Not a real field label",
    }
    added = {
        **event,
        "event_id": "simulated2",
        "site_id": "manual_fixture",
        "origin": "manual",
        "longitude": manual.x,
        "latitude": manual.y,
        "status": "no_culvert",
    }
    (tmp_path / "reviews").mkdir()
    for item in [event, added]:
        (tmp_path / "reviews" / (item["event_id"] + ".json")).write_text(json.dumps(item))
    sealed = Path("web/data/route209/baseline.geojson").read_bytes()
    run(tmp_path)
    result = json.loads((tmp_path / "model-state.json").read_text())
    assert result["status"] == "complete"
    assert result["review_labels"] == 2 and result["development_labels"] == 117
    assert len(result["scores"]) == len(baseline["features"]) + 1
    assert "manual_fixture" in result["scores"]
    assert result["physical_feature_count"] == 51
    assert Path("web/data/route209/baseline.geojson").read_bytes() == sealed
    before = (tmp_path / "model-state.json").stat().st_mtime_ns
    run(tmp_path)
    assert (tmp_path / "model-state.json").stat().st_mtime_ns == before
