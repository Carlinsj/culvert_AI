import json

import geopandas as gpd
from shapely.geometry import Point

from staging.v9_physical_sites import combine_v7_v8, rank_v7_preserving


def site(candidate_id, x, source, *, physical_site_id=None, score=0.5):
    return {
        "candidate_id": candidate_id,
        "physical_site_id": physical_site_id or "site-" + candidate_id,
        "road_id": "road-a",
        "road_part_index": 0,
        "road_chainage_m": x,
        "candidate_source": source,
        "physical_evidence": json.dumps({"source": source}),
        "member_candidate_ids": json.dumps([candidate_id]),
        "member_physical_evidence": json.dumps([]),
        "member_count": 1,
        "existing_rf_score": score,
        "upstream_area_at_link_m2": 1_000.0,
        "drainage_path_identity": candidate_id,
        "geometry": Point(x, 0),
    }


def frame(records):
    return gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:32618")


def test_v9_preserves_v7_anchor_coordinates_and_independent_crossings():
    anchors = frame(
        [
            site("v7-a", 10, "road_profile_terrain_crossing", physical_site_id="v7-site-a"),
            site("v7-b", 50, "multiscale_conditioned_d8_crossing", physical_site_id="v7-site-b"),
        ]
    )
    incoming = frame(
        [
            site("shared", 12, "highres_terrain_crossing"),
            site("independent", 56, "multiscale_conditioned_d8_crossing"),
        ]
    )

    combined = combine_v7_v8(anchors, {"v7-a", "v7-b"}, incoming)

    anchored = combined.loc[combined.v7_physical_site_id.ne("")]
    assert list(anchored.geometry.x) == [10, 50]
    assert len(combined) == 3
    assert combined.loc[combined.v7_physical_site_id.eq("v7-site-a"), "v8_attached_count"].iloc[0] == 1
    assert combined.generator_sources.value_counts().to_dict() == {
        "v7,v8": 1,
        "v7": 1,
        "v8": 1,
    }


def test_v7_preserving_rank_keeps_entire_v7_prefix_before_v8_only_sites():
    combined = frame(
        [
            {**site("v7-a", 10, "mapped", physical_site_id="v7-site-a", score=0.1), "v7_physical_site_id": "v7-site-a"},
            {**site("v7-b", 20, "mapped", physical_site_id="v7-site-b", score=0.2), "v7_physical_site_id": "v7-site-b"},
            {**site("v8-c", 30, "highres_terrain_crossing", physical_site_id="v9-site-c", score=0.9), "v7_physical_site_id": ""},
        ]
    )
    ranked_v7 = frame(
        [
            {**site("v7-b", 20, "mapped", physical_site_id="v7-site-b"), "global_rank": 1},
            {**site("v7-a", 10, "mapped", physical_site_id="v7-site-a"), "global_rank": 2},
        ]
    )

    result = rank_v7_preserving(combined, ranked_v7)

    assert list(result.physical_site_id) == ["v7-site-b", "v7-site-a", "v9-site-c"]
    assert list(result.global_rank) == [1, 2, 3]
