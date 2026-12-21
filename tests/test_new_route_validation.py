import json

import geopandas as gpd
from shapely.geometry import LineString, Point

from scripts.new_route_validation import evaluate_inventory, seal_candidates


def test_new_route_workflow_seals_before_loading_inventory(tmp_path):
    boundaries_path = tmp_path / "boundaries.parquet"
    candidates_path = tmp_path / "candidates.parquet"
    inventory_path = tmp_path / "inventory.parquet"
    sealed = tmp_path / "sealed"
    evaluated = tmp_path / "evaluated"
    gpd.GeoDataFrame(
        {"segment_id": ["route-a"]},
        geometry=[LineString([(0, 0), (100, 0)])],
        crs="EPSG:32618",
    ).to_parquet(boundaries_path)
    gpd.GeoDataFrame(
        {
            "candidate_id": ["candidate-a"],
            "road_id": ["route-a"],
            "road_part_index": [0],
            "road_chainage_m": [50.0],
            "candidate_source": ["multiscale_conditioned_d8_crossing"],
            "physical_evidence": [json.dumps({"flow": True})],
            "existing_rf_score": [0.7],
        },
        geometry=[Point(50, 0)],
        crs="EPSG:32618",
    ).to_parquet(candidates_path)

    seal_candidates(boundaries_path, [candidates_path], sealed, 100.0)

    seal = json.loads((sealed / "candidate_seal.json").read_text())
    assert seal["inventory_loaded"] is False
    assert seal["inventory_coordinates_used_for_generation"] is False
    gpd.GeoDataFrame(
        {"actual_id": ["actual-a"]},
        geometry=[Point(55, 0)],
        crs="EPSG:32618",
    ).to_parquet(inventory_path)
    evaluate_inventory(sealed, inventory_path, evaluated)
    results = (evaluated / "matching_results.csv").read_text()
    assert "1,1,1.0,5.0" in results
