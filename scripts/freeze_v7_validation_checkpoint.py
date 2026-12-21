#!/usr/bin/env python3
"""Create or verify the immutable v7 independent-validation checkpoint."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point

from culvert_ai.flow_c_bundle import load_frozen_flow_c_bundle, sha256_file
from scripts.validate_inventory_heldout_roads import match_one_to_one
from staging.v7_physical_sites import (
    DEFAULT_D8_AREA_M2,
    DIAGNOSTIC_D8_AREAS_M2,
    EXACT_CROSSING_DUPLICATE_M,
    TERRAIN_GROUP_DISTANCE_M,
    VERSION,
)


V4 = ROOT / "reports/experiments/surveyed_route_supervision_v4_20261020"
V7 = ROOT / "reports/experiments/v7_physical_crossings_final_20261020"
V9 = ROOT / "reports/experiments/v7_v8_combined_v9_20261031"
HYDRO = ROOT / "data/processed/hydrology/usgs_3dep_10m"
MODEL = ROOT / "models/flow_c_frozen_v1.joblib"
OUTPUT = ROOT / "reports/experiments/v7_frozen_validation_checkpoint_20261031"


ARTIFACTS = {
    "frozen_rf": MODEL,
    "dem_projected_10m": HYDRO / "dem_projected.tif",
    "flow_direction_10m": HYDRO / "flow_direction.tif",
    "upstream_area_10m": HYDRO / "upstream_area_m2.tif",
    "hydrology_metadata": HYDRO / "hydrology_metadata.json",
    "hydrology_source_manifest": HYDRO / "source_manifest.json",
    "survey_segments": V4 / "surveyed_route_segments.parquet",
    "baseline_candidates": V4 / "sealed_physical_crossing_features.parquet",
    "internal_probes": V4 / "internal_terrain_measurement_probes.parquet",
    "physical_events": V4 / "physical_crossing_events.parquet",
    "development_inventory_evaluation_only": V4 / "heldout_survey_inventory.parquet",
    "v7_d8_crossings": V7 / "multiscale_d8_crossings.parquet",
    "v7_terrain_hypotheses": V7 / "road_profile_terrain_hypotheses.parquet",
    "v7_unconsolidated": V7 / "combined_unconsolidated.parquet",
    "v7_physical_sites": V7 / "v7_conservative_physical_sites.parquet",
    "v7_ranked_queue": V7 / "ranked_v7_frozen_rf.parquet",
    "v7_candidate_seal": V7 / "candidate_seal.json",
    "v7_runner": ROOT / "scripts/evaluate_v7_physical_crossings.py",
    "v7_generator": ROOT / "staging/v7_physical_sites.py",
    "feature_extraction": ROOT / "staging/hydrology_sites.py",
    "matching": ROOT / "scripts/validate_inventory_heldout_roads.py",
    "independent_validation_runner": ROOT / "scripts/validate_independent_v7_routes.py",
}


def relative(path: Path) -> str:
    return str(path.relative_to(ROOT))


def manifest() -> dict:
    records = {}
    for name, path in ARTIFACTS.items():
        if not path.exists():
            raise FileNotFoundError(path)
        records[name] = {
            "path": relative(path),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "role": "evaluation_only" if "evaluation_only" in name else "generation_or_reproduction",
        }
    return {"checkpoint": "culvert-ai-v7.1-independent-validation", "artifacts": records}


def write_map(output: Path) -> None:
    sites = gpd.read_parquet(V7 / "ranked_v7_frozen_rf.parquet").to_crs(32618).head(125)
    truth = gpd.read_parquet(V4 / "heldout_survey_inventory.parquet").to_crs(32618).reset_index(drop=True)
    roads = gpd.read_parquet(V4 / "surveyed_route_segments.parquet").to_crs(32618)
    matched = match_one_to_one(sites, np.c_[truth.geometry.x, truth.geometry.y], 20)
    matched_actual = set(matched.real_row.astype(int))
    matched_sites = set(matched.site_row.astype(int))
    layers = []
    actual = truth.copy()
    actual["map_layer"] = ["actual_matched" if index in matched_actual else "actual_missed" for index in range(len(actual))]
    actual["label"] = actual.actual_id
    layers.append(actual[["map_layer", "label", "geometry"]])
    predictions = sites.copy().reset_index(drop=True)
    predictions["map_layer"] = ["prediction_matched" if index in matched_sites else "prediction_unverified" for index in range(len(predictions))]
    predictions["label"] = predictions.physical_site_id
    layers.append(predictions[["map_layer", "label", "geometry"]])
    lines = []
    for row in matched.itertuples():
        lines.append(
            {
                "map_layer": "one_to_one_match",
                "label": truth.iloc[int(row.real_row)].actual_id,
                "geometry": LineString(
                    [sites.iloc[int(row.site_row)].geometry, truth.iloc[int(row.real_row)].geometry]
                ),
            }
        )
    layers.append(gpd.GeoDataFrame(lines, geometry="geometry", crs=32618))
    gpd.GeoDataFrame(pd.concat(layers, ignore_index=True), geometry="geometry", crs=32618).to_crs(4326).to_file(
        output / "actual_vs_predicted_v7_top125.geojson", driver="GeoJSON"
    )

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="700" viewBox="0 0 1200 700">',
        '<rect width="1200" height="700" fill="#f7f8fa"/>',
        '<text x="600" y="28" text-anchor="middle" font-family="sans-serif" font-size="20" font-weight="700">V7 Actual vs Predicted — Top 125, 20 m one-to-one</text>',
    ]
    for panel, route in enumerate(["NY214", "NY28"]):
        route_roads = roads.loc[roads.route.eq(route)]
        route_sites = sites.loc[sites.route.eq(route)].reset_index(drop=True)
        route_truth = truth.loc[truth.route.eq(route)].reset_index(drop=True)
        route_match = match_one_to_one(
            route_sites, np.c_[route_truth.geometry.x, route_truth.geometry.y], 20
        )
        bounds = np.array(
            [route_roads.total_bounds, route_sites.total_bounds, route_truth.total_bounds]
        )
        left, bottom = np.nanmin(bounds[:, :2], axis=0)
        right, top = np.nanmax(bounds[:, 2:], axis=0)
        x0, y0, width, height = 25 + panel * 590, 65, 560, 570
        pad_x = max((right - left) * 0.04, 1.0)
        pad_y = max((top - bottom) * 0.04, 1.0)
        left, right, bottom, top = left - pad_x, right + pad_x, bottom - pad_y, top + pad_y

        def project(point):
            return (
                x0 + (point.x - left) / (right - left) * width,
                y0 + (top - point.y) / (top - bottom) * height,
            )

        svg.append(f'<rect x="{x0}" y="{y0}" width="{width}" height="{height}" fill="#edf2f5" stroke="#c8d1d8"/>')
        for geometry in route_roads.geometry:
            parts = [geometry] if geometry.geom_type == "LineString" else list(geometry.geoms)
            for part in parts:
                points = " ".join(f"{x:.1f},{y:.1f}" for x, y in map(project, map(Point, part.coords)))
                svg.append(f'<polyline points="{points}" fill="none" stroke="#666" stroke-width="2"/>')
        for point in route_sites.geometry:
            x, y = project(point)
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="#7651a8" fill-opacity="0.7"/>')
        for match in route_match.itertuples():
            a = route_sites.iloc[int(match.site_row)].geometry
            b = route_truth.iloc[int(match.real_row)].geometry
            ax, ay = project(a)
            bx, by = project(b)
            svg.append(f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke="#6f5b8e" stroke-dasharray="4 3"/>')
        matched_rows = set(route_match.real_row.astype(int))
        for index, actual_row in route_truth.iterrows():
            x, y = project(actual_row.geometry)
            if index in matched_rows:
                svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="#22863a" stroke="white" stroke-width="2"/>')
            else:
                svg.append(f'<path d="M {x-5:.1f} {y-5:.1f} L {x+5:.1f} {y+5:.1f} M {x-5:.1f} {y+5:.1f} L {x+5:.1f} {y-5:.1f}" stroke="#d64545" stroke-width="3"/>')
        title = escape(f"{route}: {len(route_match)}/{len(route_truth)} matched")
        svg.append(f'<text x="{x0 + width/2}" y="{y0 + height + 24}" text-anchor="middle" font-family="sans-serif" font-size="16" font-weight="700">{title}</text>')
    svg += [
        '<circle cx="350" cy="675" r="5" fill="#7651a8"/><text x="360" y="680" font-family="sans-serif" font-size="13">V7 prediction</text>',
        '<circle cx="500" cy="675" r="6" fill="#22863a"/><text x="512" y="680" font-family="sans-serif" font-size="13">matched actual</text>',
        '<path d="M 650 670 L 660 680 M 650 680 L 660 670" stroke="#d64545" stroke-width="3"/><text x="668" y="680" font-family="sans-serif" font-size="13">missed actual</text>',
        '<text x="600" y="654" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#555">Development-exposed diagnostic; dashed lines show one-to-one matches.</text>',
        '</svg>',
    ]
    (output / "ACTUAL_VS_PREDICTED_V7_TOP125.svg").write_text("\n".join(svg) + "\n")


def create() -> None:
    if OUTPUT.exists():
        raise FileExistsError("Checkpoint already exists; use --verify-only")
    OUTPUT.mkdir(parents=True)
    bundle = load_frozen_flow_c_bundle(MODEL)
    specification = {
        "bundle_format_version": bundle["bundle_format_version"],
        "model_class": bundle["model_class"],
        "model_parameters": bundle["model_parameters"],
        "feature_columns": bundle["feature_columns"],
        "feature_schema": bundle["feature_schema"],
        "schema_sha256": bundle["schema_sha256"],
        "fill_values": bundle["fill_values"],
        "preprocessing": bundle["preprocessing"],
        "missing_value_policy": bundle["missing_value_policy"],
        "training_data_provenance": bundle["training_data_provenance"],
        "training_date_utc": bundle["training_date_utc"],
        "code_version": bundle["code_version"],
    }
    (OUTPUT / "FROZEN_RF_SPEC.json").write_text(json.dumps(specification, indent=2) + "\n")
    hydrology = json.loads((HYDRO / "hydrology_metadata.json").read_text())
    configuration = {
        "version": VERSION,
        "crs": "EPSG:32618",
        "candidate_generation": {
            "baseline": "sealed v4 explicit water-road intersections and multiscale terrain extrema",
            "internal_road_probe_spacing_m": 10.0,
            "default_d8_area_m2": DEFAULT_D8_AREA_M2,
            "diagnostic_d8_areas_m2": list(DIAGNOSTIC_D8_AREAS_M2),
            "minimum_crossing_angle_degrees": 30.0,
            "terrain_minimum_profile_dip_m": 0.15,
            "terrain_tpi_scales": ["9x9", "15x15"],
            "terrain_localization": "quadratic DEM low interpolated along road",
        },
        "grouping": {
            "exact_crossing_duplicate_m": EXACT_CROSSING_DUPLICATE_M,
            "terrain_attachment_m": TERRAIN_GROUP_DISTANCE_M,
            "nested_d8_existing_area_m2": 10 * DEFAULT_D8_AREA_M2,
            "identity_fields": ["road_id", "road_part_index", "drainage_path_identity"],
            "representative_priority": ["conditioned D8", "existing explicit intersection", "terrain low"],
        },
        "ranking": {
            "model": relative(MODEL),
            "sort": ["existing_rf_score descending", "candidate_id ascending"],
            "score_is_probability": False,
        },
        "matching": {
            "method": "deterministic maximum-cardinality one-to-one bipartite matching",
            "primary_tolerance_m": 20,
            "sensitivity_tolerances_m": [5, 10, 15, 20, 25, 50],
        },
        "hydrology": hydrology,
    }
    (OUTPUT / "V7_CONFIG.json").write_text(json.dumps(configuration, indent=2) + "\n")
    artifacts = manifest()
    (OUTPUT / "ARTIFACT_MANIFEST.json").write_text(json.dumps(artifacts, indent=2) + "\n")

    misses = pd.read_csv(V9 / "NY28_MISSED_CROSSINGS.csv")
    misses = misses.loc[
        misses.actual_id.isin(
            ["actual_00012", "actual_00016", "actual_00021", "actual_00022", "actual_00024"]
        )
    ].copy()
    misses["checkpoint_classification"] = np.where(
        misses.road_association_ambiguous,
        "uncertain_ground_truth_road_association",
        "candidate_generation_or_localization_failure",
    )
    misses.to_csv(OUTPUT / "REMAINING_MISS_AUDIT.csv", index=False)
    write_map(OUTPUT)
    verify()
    (OUTPUT / "COMPLETE.json").write_text(
        json.dumps(
            {
                "complete": True,
                "checkpoint": "culvert-ai-v7.1-independent-validation",
                "production_modified": False,
                "frozen_model_modified": False,
            },
            indent=2,
        )
        + "\n"
    )


def verify() -> None:
    saved = json.loads((OUTPUT / "ARTIFACT_MANIFEST.json").read_text())
    failures = []
    for name, record in saved["artifacts"].items():
        path = ROOT / record["path"]
        actual = sha256_file(path) if path.exists() else None
        if actual != record["sha256"]:
            failures.append({"artifact": name, "expected": record["sha256"], "actual": actual})
    sites = gpd.read_parquet(V7 / "v7_conservative_physical_sites.parquet").to_crs(32618)
    ranked = gpd.read_parquet(V7 / "ranked_v7_frozen_rf.parquet").to_crs(32618)
    replay = sites.sort_values(
        ["existing_rf_score", "candidate_id"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)
    if list(replay.candidate_id) != list(ranked.candidate_id):
        failures.append({"artifact": "rank_replay", "expected": "exact", "actual": "mismatch"})
    truth = gpd.read_parquet(V4 / "heldout_survey_inventory.parquet").to_crs(32618)
    xy = np.c_[truth.geometry.x, truth.geometry.y]
    matches_125 = len(match_one_to_one(ranked.head(125), xy, 20))
    matches_142 = len(match_one_to_one(ranked.head(142), xy, 20))
    if (matches_125, matches_142) != (24, 26):
        failures.append(
            {"artifact": "metric_replay", "expected": [24, 26], "actual": [matches_125, matches_142]}
        )
    result = {
        "verified": not failures,
        "artifact_count": len(saved["artifacts"]),
        "v7_sites": len(ranked),
        "matches_at_125": matches_125,
        "matches_at_142": matches_142,
        "failures": failures,
    }
    (OUTPUT / "INTEGRITY_VERIFICATION.json").write_text(json.dumps(result, indent=2) + "\n")
    if failures:
        raise RuntimeError(f"Checkpoint verification failed: {failures}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    arguments = parser.parse_args()
    verify() if arguments.verify_only else create()


if __name__ == "__main__":
    main()
