#!/usr/bin/env python3
"""Reproduce v7/v8 overlap and evaluate a label-free v7-anchored v9 union."""

# ruff: noqa: E402
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from culvert_ai.flow_c_bundle import sha256_file
from scripts.evaluate_v7_physical_crossings import controls, rank
from scripts.validate_inventory_heldout_roads import match_one_to_one
from staging.v9_physical_sites import VERSION, combine_v7_v8, rank_v7_preserving


EXPERIMENTS = ROOT / "reports/experiments"
V4 = EXPERIMENTS / "surveyed_route_supervision_v4_20261020"
V7 = EXPERIMENTS / "v7_physical_crossings_final_20261020"
V8 = EXPERIMENTS / "vexcel_terrain_transfer_v8"
REPORT = EXPERIMENTS / "v7_v8_combined_v9_20261031"
BUDGETS = (117, 125, 130, 142)
TOLERANCE_M = 20.0


def save_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n")


def reconstruct_v8_raw() -> gpd.GeoDataFrame:
    baseline = gpd.read_parquet(V4 / "sealed_physical_crossing_features.parquet").to_crs(32618)
    flow = gpd.read_parquet(V8 / "nys_1m_flow_crossings.parquet").to_crs(32618)
    terrain = gpd.read_parquet(V8 / "nys_1m_terrain_lows.parquet").to_crs(32618)
    admitted_flow = flow.loc[flow.upstream_area_at_link_m2.ge(1_000)].copy()
    return gpd.GeoDataFrame(
        pd.concat([baseline, admitted_flow, terrain], ignore_index=True, sort=False),
        geometry="geometry",
        crs=32618,
    )


def matched_details(
    system: str,
    budget: int | str,
    queue: gpd.GeoDataFrame,
    truth: gpd.GeoDataFrame,
) -> tuple[list[dict], set[str]]:
    count = len(queue) if budget == "full" else min(int(budget), len(queue))
    selected = queue.head(count).reset_index(drop=True)
    actual = truth.reset_index(drop=True)
    matched = match_one_to_one(
        selected, np.c_[actual.geometry.x, actual.geometry.y], TOLERANCE_M
    )
    by_actual = {int(row.real_row): row for row in matched.itertuples()}
    actual_wgs = actual.to_crs(4326)
    selected_wgs = selected.to_crs(4326)
    rows = []
    for actual_index, actual_row in actual.iterrows():
        match = by_actual.get(actual_index)
        site = selected.iloc[int(match.site_row)] if match is not None else None
        site_wgs = selected_wgs.iloc[int(match.site_row)] if match is not None else None
        rows.append(
            {
                "system": system,
                "budget": budget,
                "predicted_sites": count,
                "actual_id": actual_row.actual_id,
                "culvert_id": actual_row.culvert_id,
                "route": actual_row.route,
                "segment_id": actual_row.segment_id,
                "actual_longitude": actual_wgs.iloc[actual_index].geometry.x,
                "actual_latitude": actual_wgs.iloc[actual_index].geometry.y,
                "matched_20m": match is not None,
                "localization_error_m": match.distance_m if match is not None else np.nan,
                "candidate_id": site.candidate_id if match is not None else "",
                "physical_site_id": getattr(site, "physical_site_id", "") if match is not None else "",
                "candidate_longitude": site_wgs.geometry.x if match is not None else np.nan,
                "candidate_latitude": site_wgs.geometry.y if match is not None else np.nan,
                "road_id": getattr(site, "road_id", "") if match is not None else "",
                "road_name": getattr(site, "road_name", "") if match is not None else "",
                "candidate_source": getattr(site, "candidate_source", "") if match is not None else "",
                "generator_sources": getattr(site, "generator_sources", system.lower()) if match is not None else "",
                "physical_evidence": getattr(site, "physical_evidence", "") if match is not None else "",
                "member_physical_evidence": getattr(site, "member_physical_evidence", "") if match is not None else "",
                "v8_attached_physical_evidence": getattr(site, "v8_attached_physical_evidence", "") if match is not None else "",
            }
        )
    ids = {row["actual_id"] for row in rows if row["matched_20m"]}
    return rows, ids


def comparison_metrics(
    queues: dict[str, gpd.GeoDataFrame],
    truth: gpd.GeoDataFrame,
    segments: gpd.GeoDataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, str], set[str]]]:
    detail_rows, metric_rows, matched_sets = [], [], {}
    route_lengths = segments.groupby("route").length_m.sum().to_dict()
    route_lengths["ALL"] = float(segments.length_m.sum())
    for system, queue in queues.items():
        for budget in (*BUDGETS, "full"):
            details, identifiers = matched_details(system, budget, queue, truth)
            detail_rows.extend(details)
            matched_sets[(system, str(budget))] = identifiers
            frame = pd.DataFrame(details)
            for route in ("ALL", "NY214", "NY28"):
                scoped = frame if route == "ALL" else frame.loc[frame.route.eq(route)]
                selected_count = (
                    min(int(budget), len(queue)) if budget != "full" else len(queue)
                )
                selected = queue.head(selected_count)
                route_sites = len(selected) if route == "ALL" else int(selected.route.eq(route).sum())
                errors = scoped.loc[scoped.matched_20m, "localization_error_m"]
                metric_rows.append(
                    {
                        "system": system,
                        "budget": budget,
                        "candidate_population": len(queue),
                        "predicted_sites": selected_count,
                        "route": route,
                        "route_sites": route_sites,
                        "actual_culverts": len(scoped),
                        "matched_20m": int(scoped.matched_20m.sum()),
                        "recall": float(scoped.matched_20m.mean()),
                        "median_localization_error_m": float(errors.median()) if len(errors) else np.nan,
                        "sites_per_road_km": route_sites / (route_lengths[route] / 1000),
                    }
                )
    metrics = pd.DataFrame(metric_rows)
    for budget in (*BUDGETS, "full"):
        baseline = matched_sets[("v7", str(budget))]
        mask = metrics.budget.astype(str).eq(str(budget)) & metrics.route.eq("ALL")
        for index in metrics.index[mask]:
            current = matched_sets[(metrics.loc[index, "system"], str(budget))]
            metrics.loc[index, "added_vs_v7"] = len(current - baseline)
            metrics.loc[index, "lost_vs_v7"] = len(baseline - current)
    return metrics, pd.DataFrame(detail_rows), matched_sets


def overlap_table(
    truth: gpd.GeoDataFrame,
    matched_sets: dict[tuple[str, str], set[str]],
) -> pd.DataFrame:
    rows = []
    wgs = truth.to_crs(4326).set_index("actual_id")
    for budget in (*BUDGETS, "full"):
        v7 = matched_sets[("v7", str(budget))]
        v8 = matched_sets[("v8", str(budget))]
        combined = matched_sets[("v9_v7_preserving", str(budget))]
        for actual_id in truth.actual_id:
            if actual_id in v7 and actual_id in v8:
                category = "both_v7_v8"
            elif actual_id in v7:
                category = "v7_only"
            elif actual_id in v8:
                category = "v8_only"
            else:
                category = "neither"
            actual = wgs.loc[actual_id]
            rows.append(
                {
                    "budget": budget,
                    "actual_id": actual_id,
                    "route": actual.route,
                    "longitude": actual.geometry.x,
                    "latitude": actual.geometry.y,
                    "overlap_category": category,
                    "matched_v7": actual_id in v7,
                    "matched_v8": actual_id in v8,
                    "matched_v9_v7_preserving": actual_id in combined,
                }
            )
    return pd.DataFrame(rows)


def nearest_fields(
    truth: gpd.GeoDataFrame,
    candidates: gpd.GeoDataFrame,
    prefix: str,
    fields: list[str],
) -> pd.DataFrame:
    candidates = candidates.reset_index(drop=True)
    distance, indexes = cKDTree(
        np.c_[candidates.geometry.x, candidates.geometry.y]
    ).query(np.c_[truth.geometry.x, truth.geometry.y])
    records = {f"nearest_{prefix}_distance_m": distance}
    for field in fields:
        records[f"nearest_{prefix}_{field}"] = [
            candidates.iloc[int(index)].get(field) for index in indexes
        ]
    return pd.DataFrame(records, index=truth.index)


def ny28_diagnosis(
    truth: gpd.GeoDataFrame,
    matched_sets: dict[tuple[str, str], set[str]],
    v8_grouped: gpd.GeoDataFrame,
) -> pd.DataFrame:
    misses = truth.loc[
        truth.route.eq("NY28")
        & ~truth.actual_id.isin(matched_sets[("v8", "full")])
    ].copy()
    existing = gpd.read_parquet(V7 / "all_culvert_diagnostics.parquet").to_crs(32618)
    columns = [
        "actual_id",
        "road_distance_m",
        "road_association_ambiguous",
        "nearest_raw_probe_distance_m",
        "nearest_raw_probe_route_elevation_dip_60m",
        "nearest_raw_probe_negative_tpi_9x9_m",
        "nearest_raw_probe_negative_tpi_15x15_m",
        "nearest_d8_distance_m",
        "nearest_d8_upstream_area_at_link_m2",
        "nearest_terrain_distance_m",
        "distance_to_mapped_stream_m",
        "distance_to_dem_0p1km2_channel_m",
    ]
    diagnostic_columns = [
        column for column in columns if column == "actual_id" or column not in misses.columns
    ]
    result = misses.merge(
        existing[diagnostic_columns], on="actual_id", validate="one_to_one"
    )
    result = gpd.GeoDataFrame(result, geometry="geometry", crs=32618)
    flow = gpd.read_parquet(V8 / "nys_1m_flow_crossings.parquet").to_crs(32618)
    terrain = gpd.read_parquet(V8 / "nys_1m_terrain_lows.parquet").to_crs(32618)
    for frame, prefix, fields in (
        (flow, "v8_flow", ["candidate_id", "upstream_area_at_link_m2", "crossing_angle_degrees"]),
        (terrain, "v8_terrain", ["candidate_id", "profile_dip_m", "negative_tpi_3m", "negative_tpi_15m"]),
        (v8_grouped, "v8_grouped", ["candidate_id", "candidate_source"]),
    ):
        values = nearest_fields(result, frame.loc[frame.route.eq("NY28")], prefix, fields)
        for column in values:
            result[column] = values[column].to_numpy()

    def classify(row: pd.Series) -> tuple[str, str]:
        if bool(row.road_association_ambiguous) or row.road_distance_m > 20:
            return (
                "inventory_or_road_association_uncertainty",
                "Recorded point is more than 20 m from the surveyed road; diagnose GPS and road association before changing generation.",
            )
        if row.nearest_d8_distance_m <= 20 and row.nearest_v8_flow_distance_m > 20:
            return (
                "one_metre_flow_routing_or_admission_gap",
                "The 10 m v7 D8 path crosses within 20 m, but the 1 m routed network has no nearby admitted crossing; inspect conditioning, roadside routing, and hydro-flattening effects.",
            )
        if row.nearest_v8_grouped_distance_m <= 25:
            return (
                "near_miss_and_weak_profile_admission",
                "A physical hypothesis is just outside tolerance and the nearest road profile lacks the required 0.15 m dip; review geometry uncertainty without moving the candidate.",
            )
        if row.nearest_raw_probe_route_elevation_dip_60m < 0.15:
            return (
                "small_or_ditch_mediated_drainage_without_profile_low",
                "Concavity may be present, but there is no qualifying road-profile depression or nearby 1 m flow crossing; a ditch-mediated or very small channel remains plausible.",
            )
        return (
            "candidate_admission_or_localization_gap",
            "Some terrain evidence exists, but no physically admitted crossing localizes within 20 m; inspect road representation and crossing continuity.",
        )

    classifications = result.apply(classify, axis=1)
    result["diagnostic_category"] = [value[0] for value in classifications]
    result["diagnostic_interpretation"] = [value[1] for value in classifications]
    result["matched_by_v7_full"] = result.actual_id.isin(matched_sets[("v7", "full")])
    result["development_exposed"] = True
    result["inventory_used_for_candidate_generation"] = False
    wgs = result.to_crs(4326)
    result["longitude"], result["latitude"] = wgs.geometry.x, wgs.geometry.y
    return pd.DataFrame(result.drop(columns="geometry"))


def main() -> None:
    if (REPORT / "COMPLETE.json").exists():
        raise FileExistsError("Completed v9 experiment is immutable")
    REPORT.mkdir(parents=True, exist_ok=True)

    v7_raw = gpd.read_parquet(V7 / "combined_unconsolidated.parquet").to_crs(32618)
    v7_sites = gpd.read_parquet(V7 / "v7_conservative_physical_sites.parquet").to_crs(32618)
    ranked_v7 = gpd.read_parquet(V7 / "ranked_v7_frozen_rf.parquet").to_crs(32618)
    v8_raw = reconstruct_v8_raw()
    v8_sites = gpd.read_parquet(V8 / "grouped_v8_sites.parquet").to_crs(32618)
    ranked_v8 = gpd.read_parquet(V8 / "ranked_grouped_frozen_rf.parquet").to_crs(32618)
    combined = combine_v7_v8(v7_sites, set(v7_raw.candidate_id.astype(str)), v8_raw)
    ranked_preserving = rank_v7_preserving(combined, ranked_v7)
    ranked_rf = rank(combined)

    combined.to_parquet(REPORT / "v9_combined_physical_sites.parquet", index=False)
    ranked_preserving.to_parquet(REPORT / "ranked_v9_sites.parquet", index=False)
    ranked_rf.to_parquet(REPORT / "ranked_v9_frozen_rf.parquet", index=False)
    ranked_csv = ranked_preserving.copy()
    ranked_wgs = ranked_csv.to_crs(4326)
    ranked_csv["longitude"] = ranked_wgs.geometry.x
    ranked_csv["latitude"] = ranked_wgs.geometry.y
    ranked_csv["geometry_wkt_epsg32618"] = ranked_csv.geometry.to_wkt()
    pd.DataFrame(ranked_csv.drop(columns="geometry")).to_csv(
        REPORT / "ranked_v9_sites.csv", index=False
    )
    geojson_columns = [
        "candidate_id", "physical_site_id", "road_id", "road_name", "route",
        "candidate_source", "generator_sources", "physical_evidence",
        "v8_attached_physical_evidence", "existing_rf_score", "global_rank", "geometry",
    ]
    ranked_preserving[geojson_columns].to_crs(4326).to_file(
        REPORT / "ranked_v9_sites.geojson", driver="GeoJSON"
    )
    seal = {
        "version": VERSION,
        "sealed_before_inventory_load": True,
        "inventory_coordinates_used_for_generation": False,
        "v7_sites": len(v7_sites),
        "v8_sites": len(v8_sites),
        "v9_sites": len(combined),
        "v9_site_ids_sha256": hashlib.sha256(
            "\n".join(sorted(combined.physical_site_id.astype(str))).encode()
        ).hexdigest(),
        "policy": "immutable v7 anchors; attach compatible v8 evidence; retain consolidated v8-only residual sites",
    }
    save_json(REPORT / "candidate_seal.json", seal)
    save_json(
        REPORT / "input_hashes.json",
        {
            "v7_sites": sha256_file(V7 / "v7_conservative_physical_sites.parquet"),
            "v7_raw": sha256_file(V7 / "combined_unconsolidated.parquet"),
            "v8_sites": sha256_file(V8 / "grouped_v8_sites.parquet"),
            "v8_flow": sha256_file(V8 / "nys_1m_flow_crossings.parquet"),
            "v8_terrain": sha256_file(V8 / "nys_1m_terrain_lows.parquet"),
        },
    )

    # Inventory is intentionally loaded only after the candidate seal is written.
    truth = gpd.read_parquet(V4 / "heldout_survey_inventory.parquet").to_crs(32618)
    segments = gpd.read_parquet(V4 / "surveyed_route_segments.parquet").to_crs(32618)
    queues = {
        "v7": ranked_v7,
        "v8": ranked_v8,
        "v9_frozen_rf": ranked_rf,
        "v9_v7_preserving": ranked_preserving,
    }
    metrics, details, matched_sets = comparison_metrics(queues, truth, segments)
    metrics.to_csv(REPORT / "EQUAL_BUDGET_COMPARISON.csv", index=False)
    details.to_csv(REPORT / "SITE_LEVEL_MATCHES.csv", index=False)
    overlap_table(truth, matched_sets).to_csv(REPORT / "MATCH_OVERLAP.csv", index=False)
    control_frame = controls(segments, truth, set(BUDGETS))
    control_frame.to_csv(REPORT / "ROAD_SAMPLING_CONTROLS.csv", index=False)
    ny28_diagnosis(truth, matched_sets, v8_sites).to_csv(
        REPORT / "NY28_MISSED_CROSSINGS.csv", index=False
    )
    save_json(
        REPORT / "COMPLETE.json",
        {
            "completed": True,
            "production_modified": False,
            "frozen_models_modified": False,
            "inventory_used_after_candidate_seal": True,
        },
    )
    print(json.dumps(seal, indent=2))


if __name__ == "__main__":
    main()
