#!/usr/bin/env python3
"""Execute operational failure cases using real saved models and isolated fixtures."""

# ruff: noqa: E402
from pathlib import Path
import sys, json
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import geopandas as gpd
import pandas as pd
import rasterio
from shapely.geometry import LineString
from scripts import predict_aerial_classifier_v10 as inference
from culvert_ai.imagery import digest, save_json
from culvert_ai.inference_quality import TerrainCoverageError

OUT = ROOT / "reports/experiments/v10_operational_reliability"


def main():
    candidates = OUT / "hinkley/generation/ranked_v7_sites.parquet"
    roads = OUT / "hinkley/generation/surveyed_route_segments.parquet"
    sites = gpd.read_parquet(candidates)
    predictions = gpd.read_parquet(OUT / "hinkley/predictions.parquet")
    records = []
    for row in predictions.itertuples():
        for context in (30, 100):
            path = getattr(row, f"patch_{context}m")
            records.append(
                dict(
                    candidate_id=row.candidate_id,
                    physical_site_id=row.physical_site_id,
                    context_side_m=context,
                    path=path,
                    sha256=digest(Path(path)),
                    usable=True,
                    acquisition_years="[2025]",
                )
            )
    manifest = pd.DataFrame(records)
    fixture = OUT / "fixtures"
    fixture.mkdir(exist_ok=True)
    empty = fixture / "missing_patches.csv"
    manifest.iloc[:0].to_csv(empty, index=False)
    partial = fixture / "partial_patches.csv"
    manifest.iloc[1:].to_csv(partial, index=False)
    result = []
    for name, path in [("missing_imagery", empty), ("partial_imagery", partial)]:
        queue = inference.run(
            OUT / name, candidates=candidates, segments=roads, patch_manifest=path
        )
        assert queue.ranking_fallback.all() and len(queue) == len(sites)
        assert queue.original_v7_rank.tolist() == list(range(1, len(sites) + 1))
        result.append(
            dict(
                case=name,
                status="passed",
                sites=len(queue),
                usable=int(queue.imagery_usable.sum()),
                fallback=True,
            )
        )
    corrupt = fixture / "corrupt.tif"
    corrupt.write_bytes(b"isolated corrupted cached-image fixture")
    original_hash = digest(corrupt)
    bad = manifest.copy()
    bad.loc[bad.index[0], "path"] = str(corrupt)
    bad.to_csv(fixture / "corrupt_patches.csv", index=False)
    queue = inference.run(
        OUT / "corrupt_without_repair",
        candidates=candidates,
        segments=roads,
        patch_manifest=fixture / "corrupt_patches.csv",
    )
    assert queue.ranking_fallback.all() and queue.combined_score.isna().sum() == 1
    result.append(
        dict(
            case="corrupt_cached_image_no_source_repair",
            status="passed",
            sites=len(queue),
            fallback=True,
        )
    )
    # Real repair from existing original source rasters, without overwriting the bad fixture.
    cache_input = fixture / "cache_input"
    cache_input.mkdir(exist_ok=True)
    bad.to_csv(cache_input / "patch_manifest.csv", index=False)
    (cache_input / "source_manifest.json").write_bytes(
        (inference.EXISTING / "source_manifest.json").read_bytes()
    )
    repair_cache = ROOT / "data/imagery/v10_runtime/operational_reliability_repair"
    with patch.object(inference, "EXISTING", cache_input):
        repaired = inference.acquire_contexts(sites, gpd.read_parquet(roads), repair_cache)
    assert repaired.usable.all() and digest(corrupt) == original_hash
    queue = inference.run(
        OUT / "repaired_cache",
        candidates=candidates,
        segments=roads,
        patch_manifest=repair_cache / "patch_manifest.csv",
    )
    assert not queue.ranking_fallback.any()
    result.append(
        dict(
            case="corrupt_cached_image_real_source_repair",
            status="passed",
            sites=len(queue),
            fallback=False,
        )
    )
    # A valid empty generator result exercises the complete orchestrator and export path.
    from staging import aerial_v7_adapter

    def empty_generator(segments, output):
        output.mkdir()
        sites.iloc[:0].to_parquet(output / "ranked_v7_sites.parquet", index=False)
        gpd.read_parquet(segments).to_parquet(
            output / "surveyed_route_segments.parquet", index=False
        )

    with patch.object(aerial_v7_adapter, "generate", empty_generator):
        queue = inference.run(OUT / "valid_zero_candidate_fixture", segments=roads)
    assert queue.empty
    assert (
        json.loads((OUT / "valid_zero_candidate_fixture/predictions.geojson").read_text())[
            "features"
        ]
        == []
    )
    result.append(
        dict(case="valid_zero_candidate_generator_fixture", status="passed", sites=0, fixture=True)
    )
    # An explicit road line crossing the DEM coverage margin must fail before generation.
    with rasterio.open(ROOT / "data/processed/hydrology/usgs_3dep_10m/dem_projected.tif") as ds:
        x = ds.bounds.left
        y = (ds.bounds.top + ds.bounds.bottom) / 2
        crs = ds.crs
    line = gpd.GeoDataFrame(
        {"segment_id": ["dem_edge_fixture"], "route": ["coverage_fixture"]},
        geometry=[LineString([(x + 10, y), (x + 300, y)])],
        crs=crs,
    )
    edge = fixture / "partial_dem_road.parquet"
    line.to_parquet(edge, index=False)
    try:
        inference.run(OUT / "partial_dem", segments=edge)
    except TerrainCoverageError:
        pass
    else:
        raise AssertionError("Partial DEM was incorrectly treated as usable")
    state = json.loads((OUT / "partial_dem/run_status.json").read_text())
    assert state["status"] == "data_failure"
    assert not (OUT / "partial_dem/predictions.geojson").exists()
    result.append(
        dict(
            case="partial_dem_coverage_fixture", status="passed", candidate_count=None, fixture=True
        )
    )
    pd.DataFrame(result).to_csv(OUT / "failure_case_results.csv", index=False)
    save_json(OUT / "FAILURE_CASE_RESULTS.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
