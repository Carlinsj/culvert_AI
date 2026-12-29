"""Conservative v7 false-positive analysis invariants."""

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

from staging.v7_false_positive_analysis import (
    apply_conservative_filter,
    false_positive_analysis,
)


def frame(rows):
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=32618)


def candidate(identifier, **overrides):
    row = {
        "candidate_id": identifier,
        "physical_site_id": identifier,
        "proposal_kind": "internal_road_probe",
        "existing_rf_score": 0.5,
        "distance_to_nearest_road_m": 0.0,
        "dem_data_available": True,
        "road_profile_available": True,
        "candidate_edge_risk": 0.0,
        "hydrology_edge_risk": 0.0,
        "crossing_angle_degrees": float("nan"),
        "bilateral_drainage": False,
        "is_exact_road_stream_intersection": False,
        "local_profile_dip_20m": float("nan"),
        "geometry": Point(0, 0),
    }
    row.update(overrides)
    return row


def test_conservative_filter_uses_candidate_evidence_not_truth_columns():
    candidates = frame(
        [
            candidate("supported"),
            candidate("unsupported", road_profile_available=False),
            candidate(
                "explicit",
                road_profile_available=False,
                bilateral_drainage=True,
                crossing_angle_degrees=60,
            ),
        ]
    )
    candidates["actual_id"] = ["secret-a", "secret-b", "secret-c"]
    result = apply_conservative_filter(candidates)
    assert list(result.filter_status) == ["retained", "filtered_out", "retained"]
    changed = candidates.copy()
    changed["actual_id"] = ["other-a", "other-b", "other-c"]
    pd.testing.assert_series_equal(
        result.filter_status,
        apply_conservative_filter(changed).filter_status,
        check_names=False,
    )


def test_saved_v7_reliability_filter_is_narrow_and_preserves_recall():
    result = false_positive_analysis("ALL", 125)
    assert result["original_population"] == 142
    assert result["filtered_population"] == 139
    assert result["filtered_out_population"] == 3
    assert result["before_matches"] == 24
    assert result["after_matches"] == 25
    assert result["filter_uses_inventory_coordinates"] is False
    assert result["filtered_invalid_unmatched"] == 3
    assert result["filtered_verified_unmatched"] == 0
    assert result["filtered_uncertain_unmatched"] == 0
    filtered = result["filtered_predictions"]["features"]
    assert {row["properties"]["audit_class"] for row in filtered} == {
        "invalid_or_poorly_aligned_hypothesis"
    }
    assert {
        row["properties"]["original_population_match_status"] for row in filtered
    } == {"unmatched"}


def test_false_positive_analysis_reports_ny28_separately():
    result = false_positive_analysis("NY28", 125)
    assert result["route"] == "NY28"
    assert result["actual_culverts"] == 16
    assert result["after_matches"] <= 11
