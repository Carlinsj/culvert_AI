#!/usr/bin/env python3
"""Two-phase v7 generation and withheld-inventory evaluation for new routes."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import numpy as np
import pandas as pd

from culvert_ai.flow_c_bundle import sha256_file
from scripts.evaluate_v7_physical_crossings import (
    FROZEN,
    HYDRO,
    controls,
    frozen_scores,
    prepare_baseline,
    rank,
    route_metadata,
)
from scripts.train_surveyed_route_models import sealed_candidates
from scripts.validate_inventory_heldout_roads import match_one_to_one
from staging.hydrology_sites import physical_measurements
from staging.v7_physical_sites import (
    DEFAULT_D8_AREA_M2,
    DIAGNOSTIC_D8_AREAS_M2,
    VERSION,
    conservative_consolidation,
    multiscale_d8_crossings,
    terrain_crossing_hypotheses,
)


BUDGETS = (25, 50, 75, 100, 117, 125, 142)
TOLERANCES = (5, 10, 15, 20, 25, 50)


def read_vector(path: Path) -> gpd.GeoDataFrame:
    frame = gpd.read_parquet(path) if path.suffix.casefold() == ".parquet" else gpd.read_file(path)
    if frame.crs is None:
        raise ValueError(f"Missing CRS: {path}")
    return frame.to_crs(32618)


def save_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n")


def normalize_segments(path: Path) -> gpd.GeoDataFrame:
    segments = read_vector(path).copy().reset_index(drop=True)
    required = {"segment_id", "route"}
    missing = required - set(segments.columns)
    if missing:
        raise ValueError(f"Survey boundaries require fields: {sorted(missing)}")
    if segments.empty or not segments.segment_id.is_unique:
        raise ValueError("Survey boundaries require non-empty, unique segment_id values")
    if not segments.geometry.geom_type.isin(["LineString", "MultiLineString"]).all():
        raise ValueError("Exact surveyed boundaries must be line geometries")
    segments["id"] = segments.segment_id.astype(str)
    segments["route_id"] = segments.segment_id.astype(str)
    segments["length_m"] = segments.geometry.length
    return segments


def generate(segments_path: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError("Choose a new generation directory; sealed runs are immutable")
    output.mkdir(parents=True)
    segments = normalize_segments(segments_path)
    segments.to_parquet(output / "surveyed_route_segments.parquet", index=False)
    baseline = prepare_baseline(sealed_candidates(segments, output))
    probes = gpd.read_parquet(output / "internal_terrain_measurement_probes.parquet").to_crs(32618)
    events = gpd.read_parquet(output / "physical_crossing_events.parquet").to_crs(32618)

    d8_all, supporting_links = multiscale_d8_crossings(segments, HYDRO)
    d8_all = route_metadata(d8_all, segments)
    all_roads = gpd.read_file(ROOT / "data/raw/roads.gpkg").to_crs(32618)
    all_roads["route_id"] = all_roads.id.astype(str)
    feature_roads = gpd.GeoDataFrame(
        pd.concat([all_roads, segments], ignore_index=True, sort=False),
        geometry="geometry",
        crs=32618,
    )
    streams = gpd.read_file(ROOT / "data/raw/streams.gpkg").to_crs(32618)
    raw_points = gpd.GeoDataFrame(
        pd.concat([events, probes], ignore_index=True, sort=False), geometry="geometry", crs=32618
    )
    raw_measured = route_metadata(
        physical_measurements(raw_points, feature_roads, streams, HYDRO), segments
    )
    terrain = route_metadata(terrain_crossing_hypotheses(raw_measured, segments), segments)
    d8 = d8_all.loc[d8_all.upstream_area_at_link_m2.ge(DEFAULT_D8_AREA_M2)].copy()
    new_points = gpd.GeoDataFrame(
        pd.concat([d8, terrain], ignore_index=True, sort=False), geometry="geometry", crs=32618
    )
    new_measured = route_metadata(
        physical_measurements(new_points, feature_roads, streams, HYDRO), segments
    )
    new_measured["existing_rf_score"] = frozen_scores(new_measured)
    combined = gpd.GeoDataFrame(
        pd.concat([baseline, new_measured], ignore_index=True, sort=False),
        geometry="geometry",
        crs=32618,
    )
    if not combined.candidate_id.is_unique:
        raise ValueError("V7 generation produced duplicate candidate IDs")
    sites = conservative_consolidation(combined)
    queue = rank(sites)
    d8_all.to_parquet(output / "multiscale_d8_crossings.parquet", index=False)
    supporting_links.to_parquet(output / "supporting_d8_links.parquet", index=False)
    raw_measured.to_parquet(output / "internal_measurements.parquet", index=False)
    terrain.to_parquet(output / "road_profile_terrain_hypotheses.parquet", index=False)
    combined.to_parquet(output / "combined_unconsolidated.parquet", index=False)
    sites.to_parquet(output / "v7_physical_sites.parquet", index=False)
    queue.to_parquet(output / "ranked_v7_sites.parquet", index=False)
    candidate_ids_hash = hashlib.sha256(
        "\n".join(sorted(sites.candidate_id.astype(str))).encode()
    ).hexdigest()
    seal = {
        "version": VERSION,
        "sealed_before_inventory_load": True,
        "inventory_path_argument_available_in_generation": False,
        "inventory_coordinates_used": False,
        "exact_boundary_source": str(segments_path),
        "segments": len(segments),
        "road_length_km": float(segments.length_m.sum() / 1000),
        "default_d8_area_m2": DEFAULT_D8_AREA_M2,
        "diagnostic_d8_areas_m2": list(DIAGNOSTIC_D8_AREAS_M2),
        "baseline_sites": len(baseline),
        "combined_unconsolidated": len(combined),
        "physical_sites": len(sites),
        "candidate_ids_sha256": candidate_ids_hash,
        "ranked_queue_sha256": sha256_file(output / "ranked_v7_sites.parquet"),
        "frozen_rf_sha256": sha256_file(FROZEN),
    }
    save_json(output / "candidate_seal.json", seal)
    save_json(
        output / "GENERATION_COMPLETE.json",
        {
            "complete": True,
            "inventory_loaded": False,
            "production_modified": False,
            "frozen_model_modified": False,
        },
    )


def evaluation_rows(
    queue: gpd.GeoDataFrame,
    truth: gpd.GeoDataFrame,
    segments: gpd.GeoDataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    truth = truth.reset_index(drop=True)
    xy = np.c_[truth.geometry.x, truth.geometry.y]
    length_km = float(segments.length_m.sum() / 1000)
    metrics, details = [], []
    checkpoints: list[int | str] = [*BUDGETS, "full"]
    for budget in checkpoints:
        count = len(queue) if budget == "full" else min(int(budget), len(queue))
        selected = queue.head(count).reset_index(drop=True)
        matched = match_one_to_one(selected, xy, 20)
        metrics.append(
            {
                "budget": budget,
                "predicted_sites": count,
                "candidate_population": len(queue),
                "actual_culverts": len(truth),
                "matched_20m": len(matched),
                "recall_20m": len(matched) / len(truth) if len(truth) else np.nan,
                "median_localization_error_m": float(matched.distance_m.median()) if len(matched) else np.nan,
                "predictions_per_road_km": count / length_km,
            }
        )
        lookup = {int(row.real_row): row for row in matched.itertuples()}
        for index, actual in truth.iterrows():
            match = lookup.get(index)
            site = selected.iloc[int(match.site_row)] if match is not None else None
            details.append(
                {
                    "budget": budget,
                    "actual_id": actual.actual_id,
                    "route": actual.get("route", ""),
                    "matched_20m": match is not None,
                    "localization_error_m": match.distance_m if match is not None else np.nan,
                    "physical_site_id": site.physical_site_id if match is not None else "",
                    "candidate_id": site.candidate_id if match is not None else "",
                }
            )
    return pd.DataFrame(metrics), pd.DataFrame(details)


def evaluate(
    sealed: Path,
    inventory_path: Path,
    output: Path,
    inventory_complete: bool,
) -> None:
    if not inventory_complete:
        raise ValueError("Evaluation requires --inventory-complete attestation")
    if output.exists():
        raise FileExistsError("Choose a new evaluation directory")
    seal = json.loads((sealed / "candidate_seal.json").read_text())
    queue_path = sealed / "ranked_v7_sites.parquet"
    if sha256_file(queue_path) != seal["ranked_queue_sha256"]:
        raise ValueError("Ranked queue does not match the pre-inventory seal")
    queue = gpd.read_parquet(queue_path).to_crs(32618)
    candidate_ids_hash = hashlib.sha256(
        "\n".join(sorted(queue.candidate_id.astype(str))).encode()
    ).hexdigest()
    if candidate_ids_hash != seal["candidate_ids_sha256"]:
        raise ValueError("Candidate membership does not match the pre-inventory seal")
    segments = gpd.read_parquet(sealed / "surveyed_route_segments.parquet").to_crs(32618)

    # Withheld inventory enters for the first time here, after seal verification.
    inventory = read_vector(inventory_path).reset_index(drop=True)
    if "actual_id" not in inventory or not inventory.actual_id.is_unique:
        raise ValueError("Complete inventory requires unique actual_id values")
    output.mkdir(parents=True)
    road_union = segments.geometry.union_all()
    inventory["road_distance_m"] = inventory.geometry.distance(road_union)
    inventory["road_association_uncertain"] = inventory.road_distance_m.gt(20)
    inventory[["actual_id", "road_distance_m", "road_association_uncertain", "geometry"]].to_parquet(
        output / "inventory_scope_audit.parquet", index=False
    )

    fixed, details = evaluation_rows(queue, inventory, segments)
    control_counts = set(fixed.predicted_sites.astype(int))
    control_frame = controls(segments, inventory, control_counts)
    fixed = fixed.merge(
        control_frame,
        left_on="predicted_sites",
        right_on="prediction_count",
        how="left",
        validate="many_to_one",
    )
    fixed.to_csv(output / "fixed_budget_metrics.csv", index=False)
    details.to_csv(output / "per_culvert_matches.csv", index=False)
    control_frame.to_csv(output / "road_sampling_controls.csv", index=False)

    sensitivity = []
    xy = np.c_[inventory.geometry.x, inventory.geometry.y]
    for tolerance in TOLERANCES:
        matched = match_one_to_one(queue, xy, tolerance)
        sensitivity.append(
            {
                "tolerance_m": tolerance,
                "physical_sites": len(queue),
                "actual_culverts": len(inventory),
                "matched_one_to_one": len(matched),
                "recall": len(matched) / len(inventory) if len(inventory) else np.nan,
                "median_localization_error_m": float(matched.distance_m.median()) if len(matched) else np.nan,
            }
        )
    pd.DataFrame(sensitivity).to_csv(output / "tolerance_sensitivity.csv", index=False)

    route_rows = []
    if "route" in inventory:
        for route, actual in inventory.groupby("route", sort=True):
            sites = queue.loc[queue.route.eq(route)]
            matched = match_one_to_one(
                sites, np.c_[actual.geometry.x, actual.geometry.y], 20
            )
            length_km = segments.loc[segments.route.eq(route), "length_m"].sum() / 1000
            route_rows.append(
                {
                    "route": route,
                    "physical_sites": len(sites),
                    "actual_culverts": len(actual),
                    "matched_20m": len(matched),
                    "recall_20m": len(matched) / len(actual),
                    "predictions_per_road_km": len(sites) / length_km,
                    "median_localization_error_m": float(matched.distance_m.median()) if len(matched) else np.nan,
                }
            )
    pd.DataFrame(route_rows).to_csv(output / "route_metrics.csv", index=False)
    save_json(
        output / "EVALUATION_COMPLETE.json",
        {
            "complete": True,
            "inventory_complete_attested": True,
            "inventory_records": len(inventory),
            "uncertain_road_associations_included": int(inventory.road_association_uncertain.sum()),
            "candidate_seal": seal,
            "independent_only_if_route_was_genuinely_untouched": True,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generation = commands.add_parser("generate")
    generation.add_argument("--segments", type=Path, required=True)
    generation.add_argument("--output", type=Path, required=True)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--sealed", type=Path, required=True)
    evaluation.add_argument("--inventory", type=Path, required=True)
    evaluation.add_argument("--inventory-complete", action="store_true")
    evaluation.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.command == "generate":
        generate(arguments.segments, arguments.output)
    else:
        evaluate(
            arguments.sealed,
            arguments.inventory,
            arguments.output,
            arguments.inventory_complete,
        )


if __name__ == "__main__":
    main()
