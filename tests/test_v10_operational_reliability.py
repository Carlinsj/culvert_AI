"""Inference reliability tests use saved models only; original data are read-only."""

import json
import shutil
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString

from culvert_ai.imagery import digest
from culvert_ai.inference_quality import terrain_coverage, TerrainCoverageError
from scripts import predict_aerial_classifier_v10 as inference

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "reports/experiments/aerial_culvert_classifier_v10"
CACHE = ROOT / "data/imagery/nys_v7_20261103/full"


@pytest.fixture
def example(tmp_path):
    sites = gpd.read_parquet(TRAIN / "ranked_v10_oof.parquet").head(1).copy()
    manifest = pd.read_csv(CACHE / "patch_manifest.csv")
    manifest = manifest.loc[manifest.candidate_id.isin(sites.candidate_id)].copy()
    path = tmp_path / "sites.parquet"
    sites.to_parquet(path, index=False)
    return sites, manifest, path


def test_retry_is_bounded_and_recovers_transient_io():
    calls = []

    def transient():
        calls.append(1)
        if len(calls) == 1:
            raise OSError("temporary")
        return 42

    assert inference.retry_io(transient) == 42 and len(calls) == 2
    calls = []

    def permanent():
        calls.append(1)
        raise OSError("unavailable")

    with pytest.raises(OSError):
        inference.retry_io(permanent)
    assert len(calls) == 2


def test_partial_missing_images_keep_all_sites_and_null_scores(example, tmp_path):
    sites, manifest, path = example
    manifest = manifest.loc[manifest.context_side_m.eq(100)]
    mp = tmp_path / "partial.csv"
    manifest.to_csv(mp, index=False)
    result = inference.run(tmp_path / "out", candidates=path, patch_manifest=mp)
    assert len(result) == 1 and result.ranking_fallback.all()
    assert result.image_score.isna().all() and result.combined_score.isna().all()
    output = json.loads((tmp_path / "out/predictions.geojson").read_text())
    assert output["features"][0]["properties"]["combined_score"] is None
    assert "NaN" not in (tmp_path / "out/predictions.geojson").read_text()
    assert len(pd.read_csv(tmp_path / "out/predictions.csv")) == 1


def test_corrupt_patch_and_no_sources_falls_back_without_modifying_patch(
    example, tmp_path, monkeypatch
):
    sites, manifest, _ = example
    source = tmp_path / "source"
    source.mkdir()
    corrupt = source / "bad.tif"
    corrupt.write_bytes(b"not a raster")
    before = digest(corrupt)
    manifest.loc[manifest.context_side_m.eq(30), "path"] = str(corrupt)
    manifest.to_csv(source / "patch_manifest.csv", index=False)
    (source / "source_manifest.json").write_text("{}")
    monkeypatch.setattr(inference, "EXISTING", source)
    recovered = inference.acquire_contexts(sites, None, tmp_path / "cache")
    assert recovered.usable.sum() == 1
    assert digest(corrupt) == before
    from culvert_ai.aerial_classifier import predict

    result = predict(sites, recovered, TRAIN / "checkpoint.joblib")
    assert result.ranking_fallback.all() and result.combined_score.isna().all()


def test_corrupt_patch_repaired_to_new_file(example, tmp_path, monkeypatch):
    sites, manifest, _ = example
    source = tmp_path / "source"
    source.mkdir()
    good = manifest.loc[manifest.context_side_m.eq(30)].iloc[0]
    corrupt = source / "bad.tif"
    corrupt.write_bytes(b"bad")
    manifest.loc[manifest.context_side_m.eq(30), "path"] = str(corrupt)
    manifest.to_csv(source / "patch_manifest.csv", index=False)
    (source / "source_manifest.json").write_text(
        json.dumps({"original": {"source_id": "available", "raster": {"path": good.path}}})
    )
    monkeypatch.setattr(inference, "EXISTING", source)

    def rebuild(sources, point, side, destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(good.path, destination)
        return {
            **good.to_dict(),
            "path": str(destination),
            "sha256": digest(destination),
            "usable": True,
        }

    monkeypatch.setattr(inference, "extract_patch", rebuild)
    repaired = inference.acquire_contexts(sites, None, tmp_path / "cache")
    assert repaired.usable.all()
    assert corrupt.read_bytes() == b"bad"
    assert repaired.loc[repaired.context_side_m.eq(30), "path"].iloc[0] != str(corrupt)


def test_valid_empty_queue_exports_successfully(example, tmp_path):
    sites, manifest, path = example
    sites.iloc[:0].to_parquet(path, index=False)
    result = inference.run(tmp_path / "empty", candidates=path)
    assert result.empty
    assert json.loads((tmp_path / "empty/run_status.json").read_text())["status"] == "no_candidates"
    assert json.loads((tmp_path / "empty/predictions.geojson").read_text())["features"] == []
    assert pd.read_csv(tmp_path / "empty/predictions.csv").empty


def dem_fixture(path, holes=False):
    for name in ["dem_projected.tif", "upstream_area_m2.tif", "flow_direction.tif"]:
        with rasterio.open(
            path / name,
            "w",
            driver="GTiff",
            width=100,
            height=100,
            count=1,
            dtype="float32",
            crs=32618,
            transform=from_origin(0, 1000, 10, 10),
            nodata=-9999,
        ) as raster:
            data = np.ones((100, 100), dtype="float32")
            if holes:
                data[50, 50] = -9999
            raster.write(data, 1)


def test_partial_dem_and_nodata_are_data_failures(tmp_path):
    dem_fixture(tmp_path)
    roads = gpd.GeoDataFrame(geometry=[LineString([(500, 500), (550, 500)])], crs=32618)
    assert terrain_coverage(roads, tmp_path)["status"] == "complete"
    roads.geometry = [LineString([(50, 500), (550, 500)])]
    with pytest.raises(TerrainCoverageError, match="Partial terrain coverage"):
        terrain_coverage(roads, tmp_path)
    dem_fixture(tmp_path, holes=True)
    roads.geometry = [LineString([(500, 500), (550, 500)])]
    with pytest.raises(TerrainCoverageError, match="Missing terrain cells"):
        terrain_coverage(roads, tmp_path)


def test_data_failure_is_not_a_no_candidate_result(tmp_path, monkeypatch):
    road = tmp_path / "road.parquet"
    gpd.GeoDataFrame(
        {"segment_id": ["s"], "route": ["r"]}, geometry=[LineString([(0, 0), (10, 0)])], crs=32618
    ).to_parquet(road, index=False)

    def unavailable(*args):
        raise TerrainCoverageError("Partial terrain coverage")

    monkeypatch.setattr(inference, "terrain_coverage", unavailable)
    with pytest.raises(TerrainCoverageError):
        inference.run(tmp_path / "failure", segments=road)
    state = json.loads((tmp_path / "failure/run_status.json").read_text())
    assert state["status"] == "data_failure" and state["candidate_count"] is None
    assert not (tmp_path / "failure/predictions.geojson").exists()


def test_corrupt_runtime_cache_does_not_hide_valid_original(example, tmp_path, monkeypatch):
    sites, manifest, _ = example
    source, cache = tmp_path / "original", tmp_path / "runtime"
    source.mkdir()
    cache.mkdir()
    manifest.to_csv(source / "patch_manifest.csv", index=False)
    (source / "source_manifest.json").write_text('{"unavailable": {"raster": {"path": "missing.tif"}}}')
    bad = manifest.copy()
    bad["path"] = str(tmp_path / "missing_patch.tif")
    bad.to_csv(cache / "patch_manifest.csv", index=False)
    monkeypatch.setattr(inference, "EXISTING", source)
    result = inference.acquire_contexts(sites, None, cache)
    assert result.usable.all() and result.cache_reused.all()
    assert set(result.path) == set(manifest.path)
