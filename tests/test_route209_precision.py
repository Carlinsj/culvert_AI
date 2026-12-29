import geopandas as gpd
from shapely.geometry import Point

from scripts.precision_route209 import prepare, variant


def test_overlap_needs_same_road_and_measured_absence_of_distinct_cues():
    frame = gpd.GeoDataFrame(
        {
            "candidate_id": ["crossing", "weak", "small_but_distinct", "other_road", "unknown"],
            "road_id": ["r", "r", "r", "s", "r"],
            "road_part_index": [0] * 5,
            "provenance": ["original"] + ["previous_experimental_road_search_anchor"] * 4,
            "candidate_source": ["explicit_water_road_intersection", "", "", "", ""],
            "flow_accumulation_cells": [10, 1, 2, 1, None],
            "route_elevation_dip_60m": [0] * 5,
            "valley_depth_9x9_m": [0] * 5,
            "score_frozen_rf": [.5, .99, .3, .4, .4],
        },
        geometry=[Point(500000 + i, 4600000) for i in range(5)],
        crs=32618,
    )
    prepared = prepare(frame)
    queue, audit, representatives = variant(prepared, ("overlapping_anchor", "saved", 0, None))
    assert queue.candidate_id.tolist() == ["crossing", "small_but_distinct", "other_road", "unknown"]
    assert "no distinct flow" in audit.iloc[1]
    assert prepared.loc[1, "nearby_supported_id"] == "crossing"
    assert not representatives  # deferral is not a claim of physical identity


def test_grouping_prefers_physical_crossing_despite_lower_rf_score():
    frame = gpd.GeoDataFrame(
        {"candidate_id": ["crossing", "probe", "distinct"], "road_id": ["r"] * 3,
         "road_part_index": [0] * 3, "drainage_path_identity": ["a", "a", "b"],
         "candidate_source": ["explicit_water_road_intersection", "", ""],
         "score_frozen_rf": [.1, .9, .5]},
        geometry=[Point(500000 + i, 4600000) for i in range(3)], crs=32618,
    )
    queue, audit, representatives = variant(prepare(frame), ("none", "saved", 0, None))
    assert queue.candidate_id.tolist() == ["crossing", "distinct"]
    assert representatives == {"probe": "crossing"}
    assert "stronger physical representative" in audit.iloc[1]
