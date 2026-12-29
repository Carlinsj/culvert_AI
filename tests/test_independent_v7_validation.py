import hashlib
import json

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point

from culvert_ai.flow_c_bundle import sha256_file
from scripts.validate_independent_v7_routes import evaluate, normalize_segments


def test_segment_normalization_requires_exact_unique_line_boundaries(tmp_path):
    source = tmp_path / "segments.parquet"
    gpd.GeoDataFrame(
        {"segment_id": ["a"], "route": ["Route A"]},
        geometry=[LineString([(0, 0), (100, 0)])],
        crs="EPSG:32618",
    ).to_parquet(source)

    result = normalize_segments(source)

    assert result.iloc[0].id == "a"
    assert result.iloc[0].route_id == "a"
    assert result.iloc[0].length_m == 100


def test_evaluation_verifies_seal_and_keeps_uncertain_records(tmp_path):
    sealed = tmp_path / "sealed"
    output = tmp_path / "evaluation"
    inventory_path = tmp_path / "inventory.parquet"
    sealed.mkdir()
    segments = gpd.GeoDataFrame(
        {"segment_id": ["a"], "route": ["Route A"], "length_m": [100.0]},
        geometry=[LineString([(0, 0), (100, 0)])],
        crs="EPSG:32618",
    )
    segments.to_parquet(sealed / "surveyed_route_segments.parquet", index=False)
    queue = gpd.GeoDataFrame(
        {
            "candidate_id": ["candidate-a"],
            "physical_site_id": ["site-a"],
            "route": ["Route A"],
            "global_rank": [1],
        },
        geometry=[Point(50, 0)],
        crs="EPSG:32618",
    )
    queue_path = sealed / "ranked_v7_sites.parquet"
    queue.to_parquet(queue_path, index=False)
    ids_hash = hashlib.sha256(b"candidate-a").hexdigest()
    (sealed / "candidate_seal.json").write_text(
        json.dumps(
            {
                "ranked_queue_sha256": sha256_file(queue_path),
                "candidate_ids_sha256": ids_hash,
            }
        )
    )
    gpd.GeoDataFrame(
        {"actual_id": ["near", "uncertain"], "route": ["Route A", "Route A"]},
        geometry=[Point(55, 0), Point(80, 30)],
        crs="EPSG:32618",
    ).to_parquet(inventory_path)

    with pytest.raises(ValueError, match="inventory-complete"):
        evaluate(sealed, inventory_path, output, False)
    evaluate(sealed, inventory_path, output, True)

    audit = gpd.read_parquet(output / "inventory_scope_audit.parquet")
    assert len(audit) == 2
    assert audit.road_association_uncertain.sum() == 1
    complete = json.loads((output / "EVALUATION_COMPLETE.json").read_text())
    assert complete["inventory_records"] == 2
    assert complete["uncertain_road_associations_included"] == 1
