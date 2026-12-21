"""Label-free v7 suppression rules and retrospective staging diagnostics.

This module never changes the frozen v7 queue.  The conservative rule uses only
candidate-side physical evidence.  Inventory coordinates enter only after the
rule has been applied, to annotate the development-exposed diagnostic map.
"""

from __future__ import annotations

from functools import lru_cache

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from scripts.validate_inventory_heldout_roads import match_one_to_one
from staging.hydrology_service import ROOT, geojson


V7 = ROOT / "reports/experiments/v7_physical_crossings_final_20261020"
SURVEYED = ROOT / "reports/experiments/surveyed_route_supervision_v4_20261020"
SUPPORTED_BUDGETS = {40, 50, 60, 75, 90, 100, 116, 119, 125, 139, 142}


def _column(frame: pd.DataFrame, name: str, default) -> pd.Series:
    if name in frame:
        return frame[name]
    return pd.Series(default, index=frame.index)


def conservative_filter_reasons(frame: pd.DataFrame) -> pd.Series:
    """Return label-free reasons for candidates that fail the narrow reliability gate."""
    score = pd.to_numeric(_column(frame, "existing_rf_score", np.nan), errors="coerce")
    road_distance = pd.to_numeric(
        _column(frame, "distance_to_nearest_road_m", np.nan), errors="coerce"
    )
    dem_available = _column(frame, "dem_data_available", False).fillna(False).astype(bool)
    profile_available = _column(frame, "road_profile_available", False).fillna(False).astype(bool)
    edge_risk = pd.to_numeric(_column(frame, "candidate_edge_risk", np.nan), errors="coerce")
    hydro_edge_risk = pd.to_numeric(
        _column(frame, "hydrology_edge_risk", np.nan), errors="coerce"
    )
    angle = pd.to_numeric(_column(frame, "crossing_angle_degrees", np.nan), errors="coerce")
    bilateral = _column(frame, "bilateral_drainage", False).fillna(False).astype(bool)
    exact = _column(frame, "is_exact_road_stream_intersection", False).fillna(False).astype(bool)
    profile_dip = pd.to_numeric(
        _column(frame, "local_profile_dip_20m", np.nan), errors="coerce"
    )
    explicit_geometry = exact | (bilateral & angle.ge(30)) | profile_dip.ge(0.15)
    internal_probe = _column(frame, "proposal_kind", "").fillna("").astype(str).eq(
        "internal_road_probe"
    )

    reasons = pd.Series("", index=frame.index, dtype=object)
    reasons.loc[~score.map(np.isfinite) | ~dem_available] = (
        "unsupported or invalid DEM/RF feature calculation"
    )
    reasons.loc[reasons.eq("") & (~road_distance.map(np.isfinite) | road_distance.gt(2))] = (
        "unreliable road association"
    )
    reasons.loc[
        reasons.eq("")
        & (
            ~edge_risk.map(np.isfinite)
            | ~hydro_edge_risk.map(np.isfinite)
            | edge_risk.gt(0)
            | hydro_edge_risk.gt(0)
        )
    ] = "hydrology feature affected by raster-edge risk"
    reasons.loc[
        reasons.eq("") & internal_probe & ~profile_available & ~explicit_geometry
    ] = "terrain-only internal probe lacks a usable road profile and explicit crossing geometry"
    return reasons


def apply_conservative_filter(frame: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Annotate and return the retained queue without consulting inventory labels."""
    result = frame.copy()
    result["filtering_reason"] = conservative_filter_reasons(result)
    result["filter_status"] = np.where(
        result.filtering_reason.eq(""), "retained", "filtered_out"
    )
    return result


@lru_cache(maxsize=1)
def frozen_queue() -> gpd.GeoDataFrame:
    return gpd.read_parquet(V7 / "ranked_v7_frozen_rf.parquet").to_crs(32618)


@lru_cache(maxsize=1)
def surveyed_truth() -> gpd.GeoDataFrame:
    return gpd.read_parquet(SURVEYED / "heldout_survey_inventory.parquet").to_crs(32618)


def _matched_annotations(
    predictions: gpd.GeoDataFrame, truth: gpd.GeoDataFrame
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, pd.DataFrame]:
    sites = predictions.copy().reset_index(drop=True)
    actual = truth.copy().reset_index(drop=True)
    matched = match_one_to_one(
        sites, np.c_[actual.geometry.x, actual.geometry.y], 20
    )
    sites["match_status"] = "unmatched"
    sites["matched_actual_id"] = ""
    sites["match_distance_m"] = np.nan
    actual["match_status"] = "missed"
    actual["matched_prediction_id"] = ""
    actual["match_distance_m"] = np.nan
    for row in matched.itertuples():
        site_id = str(
            sites.iloc[int(row.site_row)].get(
                "physical_site_id", sites.iloc[int(row.site_row)].candidate_id
            )
        )
        sites.loc[
            int(row.site_row), ["match_status", "matched_actual_id", "match_distance_m"]
        ] = ["matched", actual.iloc[int(row.real_row)].actual_id, row.distance_m]
        actual.loc[
            int(row.real_row),
            ["match_status", "matched_prediction_id", "match_distance_m"],
        ] = ["matched", site_id, row.distance_m]
    return sites, actual, matched


def audit_unmatched_sites(
    predictions: gpd.GeoDataFrame, truth: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Classify unmatched sites for audit only; these classes never drive filtering."""
    sites, _, matched = _matched_annotations(predictions, truth)
    matched_rows = set(matched.site_row.astype(int))
    truth_xy = np.c_[truth.geometry.x, truth.geometry.y]
    nearest_distance, nearest_index = cKDTree(truth_xy).query(
        np.c_[sites.geometry.x, sites.geometry.y]
    )
    sites["nearest_recorded_culvert_m"] = nearest_distance
    sites["nearest_actual_id"] = truth.iloc[nearest_index].actual_id.to_numpy()

    ambiguous = truth.loc[truth.road_association_ambiguous].reset_index(drop=True)
    if len(ambiguous):
        ambiguous_distance, _ = cKDTree(
            np.c_[ambiguous.geometry.x, ambiguous.geometry.y]
        ).query(np.c_[sites.geometry.x, sites.geometry.y])
    else:
        ambiguous_distance = np.full(len(sites), np.inf)
    sites["nearest_uncertain_inventory_m"] = ambiguous_distance
    sites["audit_class"] = "matched_actual_culvert"
    sites["filtering_reason"] = conservative_filter_reasons(sites)

    for index in sites.index.difference(list(matched_rows)):
        row = sites.loc[index]
        if row.nearest_uncertain_inventory_m <= 40:
            category = "inventory_or_coordinate_uncertainty"
        elif row.nearest_recorded_culvert_m <= 20:
            category = "possible_duplicate_or_close_distinct_crossing"
        elif row.filtering_reason:
            category = "invalid_or_poorly_aligned_hypothesis"
        elif row.nearest_recorded_culvert_m > 40:
            category = "verified_non_culvert"
        else:
            category = "physically_plausible_uncertain"
        sites.loc[index, "audit_class"] = category
    return sites.loc[~sites.index.isin(matched_rows)].copy()


def false_positive_analysis(route: str = "ALL", budget: int = 125) -> dict:
    """Build the staging-only before/after diagnostic payload."""
    if budget not in SUPPORTED_BUDGETS:
        raise ValueError("Choose a supported false-positive-analysis budget.")
    route = str(route).upper()
    if route not in {"ALL", "NY214", "NY28"}:
        raise ValueError("Choose ALL, NY214, or NY28.")

    queue = frozen_queue().copy().sort_values(
        ["global_rank", "candidate_id"], kind="stable"
    )
    truth = surveyed_truth().copy()
    if route != "ALL":
        queue = queue.loc[queue.route.eq(route)].copy()
        truth = truth.loc[truth.route.eq(route)].copy()
    annotated = apply_conservative_filter(queue)
    # Audit annotations are retrospective display fields only.  Build them after
    # the label-free keep/remove decision so neither inventory proximity nor
    # match status can affect filtering.
    original_population_matched, _, _ = _matched_annotations(annotated, truth)
    original_population_audit = audit_unmatched_sites(annotated, truth)
    original_audit_lookup = original_population_audit.set_index("physical_site_id")[
        ["audit_class", "nearest_recorded_culvert_m", "nearest_uncertain_inventory_m"]
    ]
    original_population_matched = original_population_matched.merge(
        original_audit_lookup,
        left_on="physical_site_id",
        right_index=True,
        how="left",
    )
    original_population_matched["audit_class"] = (
        original_population_matched.audit_class.fillna("matched_actual_culvert")
    )
    original_population_matched = original_population_matched.rename(
        columns={
            "match_status": "original_population_match_status",
            "matched_actual_id": "original_population_matched_actual_id",
            "match_distance_m": "original_population_match_distance_m",
        }
    )
    audit_columns = [
        "physical_site_id",
        "audit_class",
        "nearest_recorded_culvert_m",
        "nearest_uncertain_inventory_m",
        "original_population_match_status",
        "original_population_matched_actual_id",
        "original_population_match_distance_m",
    ]
    annotated = annotated.merge(
        original_population_matched[audit_columns],
        on="physical_site_id",
        how="left",
        validate="one_to_one",
    )
    original = annotated.head(min(budget, len(annotated))).copy()
    retained_population = annotated.loc[annotated.filter_status.eq("retained")].copy()
    retained = retained_population.head(min(budget, len(retained_population))).copy()
    removed = annotated.loc[annotated.filter_status.eq("filtered_out")].copy()

    original_matched, _, original_pairs = _matched_annotations(original, truth)
    retained_matched, actual, retained_pairs = _matched_annotations(retained, truth)
    retained_audit = audit_unmatched_sites(retained, truth)
    audit_lookup = retained_audit.set_index("physical_site_id")[
        ["audit_class", "nearest_recorded_culvert_m", "nearest_uncertain_inventory_m"]
    ]
    retained_matched = retained_matched.drop(
        columns=[
            "audit_class",
            "nearest_recorded_culvert_m",
            "nearest_uncertain_inventory_m",
        ],
        errors="ignore",
    )
    retained_matched = retained_matched.merge(
        audit_lookup, left_on="physical_site_id", right_index=True, how="left"
    )
    retained_matched["audit_class"] = retained_matched.audit_class.fillna(
        "matched_actual_culvert"
    )
    retained_matched["analysis_status"] = "retained"
    removed["analysis_status"] = "filtered_out"
    removed["match_status"] = removed.original_population_match_status
    removed["matched_actual_id"] = removed.original_population_matched_actual_id
    removed["match_distance_m"] = removed.original_population_match_distance_m

    prediction_columns = [
        "candidate_id",
        "physical_site_id",
        "route",
        "global_rank",
        "existing_rf_score",
        "filter_status",
        "analysis_status",
        "filtering_reason",
        "audit_class",
        "match_status",
        "matched_actual_id",
        "match_distance_m",
        "original_population_match_status",
        "original_population_matched_actual_id",
        "original_population_match_distance_m",
        "nearest_recorded_culvert_m",
        "nearest_uncertain_inventory_m",
        "candidate_source",
        "proposal_kind",
        "physical_evidence",
        "support_sources",
        "member_count",
        "drainage_path_identity",
        "flow_accumulation_cells",
        "upstream_area_m2",
        "upstream_area_at_link_m2",
        "distance_to_dem_road_drainage_crossing_0p1km2_m",
        "distance_to_nearest_stream_m",
        "crossing_angle_degrees",
        "bilateral_drainage",
        "local_profile_dip_20m",
        "valley_depth_9x9_m",
        "valley_depth_15x15_m",
        "negative_tpi_9x9_m",
        "negative_tpi_15x15_m",
        "route_elevation_dip_60m",
        "dem_data_available",
        "road_profile_available",
        "candidate_edge_risk",
        "distance_to_nearest_road_m",
    ]
    actual_columns = [
        "actual_id",
        "route",
        "road_association_ambiguous",
        "road_distance_m",
        "match_status",
        "matched_prediction_id",
        "match_distance_m",
    ]
    unmatched_counts = retained_matched.loc[
        retained_matched.match_status.ne("matched"), "audit_class"
    ].value_counts()
    filtered_unmatched_counts = removed.loc[
        removed.original_population_match_status.ne("matched"), "audit_class"
    ].value_counts()
    return {
        "experimental": True,
        "diagnostic": "False-Positive Analysis",
        "route": route,
        "budget": budget,
        "filter_name": "conservative physical reliability",
        "filter_uses_inventory_coordinates": False,
        "original_population": len(annotated),
        "filtered_population": len(retained_population),
        "filtered_out_population": len(removed),
        "original_active_count": len(original_matched),
        "retained_active_count": len(retained_matched),
        "before_matches": len(original_pairs),
        "after_matches": len(retained_pairs),
        "actual_culverts": len(truth),
        "before_recall": len(original_pairs) / len(truth) if len(truth) else None,
        "after_recall": len(retained_pairs) / len(truth) if len(truth) else None,
        "verified_unmatched": int(unmatched_counts.get("verified_non_culvert", 0)),
        "uncertain_unmatched": int(
            unmatched_counts.drop(labels=["verified_non_culvert"], errors="ignore").sum()
        ),
        "filtered_verified_unmatched": int(
            filtered_unmatched_counts.get("verified_non_culvert", 0)
        ),
        "filtered_invalid_unmatched": int(
            filtered_unmatched_counts.get("invalid_or_poorly_aligned_hypothesis", 0)
        ),
        "filtered_uncertain_unmatched": int(
            filtered_unmatched_counts.drop(
                labels=[
                    "verified_non_culvert",
                    "invalid_or_poorly_aligned_hypothesis",
                ],
                errors="ignore",
            ).sum()
        ),
        "retained_predictions": geojson(retained_matched, prediction_columns),
        "filtered_predictions": geojson(removed, prediction_columns),
        "original_predictions": geojson(original_matched, prediction_columns),
        "actuals": geojson(actual, actual_columns),
        "notice": (
            "Development-exposed retrospective diagnostic. Filtering is label-free; "
            "inventory coordinates are used only for after-the-fact display and metrics."
        ),
    }
