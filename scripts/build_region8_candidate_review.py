#!/usr/bin/env python3
"""Build evidence-first review artifacts without promoting spatial matches to labels."""

from __future__ import annotations

import json
import math
import shutil
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.errors import NotGeoreferencedWarning
from rasterio.windows import from_bounds
from scipy.spatial import cKDTree
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from culvert_ai.v11.common import atomic_json, sha  # noqa: E402

SOURCE = ROOT / "reports/experiments/v11_held_route_and_expansion"
OUTPUT = ROOT / "reports/experiments/region8_candidate_review"
PACKAGES = OUTPUT / "site_packages"
PREVIEW_LIMIT = 75
warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)


def _safe(value):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    return value


def _records_within(candidates, records, radius):
    tree = cKDTree(np.c_[records.geometry.x, records.geometry.y])
    output = []
    for candidate in candidates.itertuples():
        point = np.array([candidate.geometry.x, candidate.geometry.y])
        indexes = tree.query_ball_point(point, radius)
        if not indexes:
            distance, index = tree.query(point)
            indexes = [int(index)]
        for index in indexes:
            record = records.iloc[index]
            output.append(
                {
                    "candidate_id": candidate.candidate_id,
                    "record_index": int(index),
                    "distance_m": float(candidate.geometry.distance(record.geometry)),
                    "within_20m": bool(candidate.geometry.distance(record.geometry) <= 20),
                    "within_40m": bool(candidate.geometry.distance(record.geometry) <= 40),
                    "within_100m": bool(candidate.geometry.distance(record.geometry) <= 100),
                }
            )
    return pd.DataFrame(output)


def _normalize_rgb(path):
    with rasterio.open(path) as dataset:
        array = dataset.read([1, 2, 3], out_shape=(3, 256, 256)).astype(np.float32)
    if array.max() <= 1.5:
        array *= 255
    for band in range(3):
        lo, hi = np.nanpercentile(array[band], [1, 99])
        if hi > lo:
            array[band] = (array[band] - lo) * 255 / (hi - lo)
    return np.moveaxis(np.clip(array, 0, 255).astype(np.uint8), 0, -1)


def _save_png(path, rgb):
    with rasterio.open(
        path,
        "w",
        driver="PNG",
        width=rgb.shape[1],
        height=rgb.shape[0],
        count=3,
        dtype="uint8",
    ) as dataset:
        dataset.write(np.moveaxis(rgb, -1, 0))


def _draw_line(rgb, start, end, color, width=3):
    x0, y0 = start
    x1, y1 = end
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    xs = np.rint(np.linspace(x0, x1, steps + 1)).astype(int)
    ys = np.rint(np.linspace(y0, y1, steps + 1)).astype(int)
    for offset_x in range(-width // 2, width // 2 + 1):
        for offset_y in range(-width // 2, width // 2 + 1):
            x = np.clip(xs + offset_x, 0, 255)
            y = np.clip(ys + offset_y, 0, 255)
            rgb[y, x] = color


def _draw_geometry(rgb, geometry, bounds, color, width=3):
    minx, miny, maxx, maxy = bounds

    def pixel(x, y):
        return (
            int((x - minx) / (maxx - minx) * 255),
            int((maxy - y) / (maxy - miny) * 255),
        )

    parts = list(geometry.geoms) if hasattr(geometry, "geoms") else [geometry]
    for part in parts:
        if part.geom_type == "LineString":
            points = [pixel(x, y) for x, y in part.coords]
            if len(points) > 1:
                for start, end in zip(points, points[1:]):
                    _draw_line(rgb, start, end, color, width)


def _terrain_preview(candidate, roads, authoritative_roads, links, official, path):
    point = candidate.geometry
    bounds = (point.x - 75, point.y - 75, point.x + 75, point.y + 75)
    dem_path = ROOT / "data/processed/hydrology/usgs_3dep_10m/dem_projected.tif"
    with rasterio.open(dem_path) as dataset:
        window = from_bounds(*bounds, transform=dataset.transform)
        dem = dataset.read(1, window=window, out_shape=(256, 256), boundless=True).astype(float)
        nodata = dataset.nodata
    if nodata is not None:
        dem[dem == nodata] = np.nan
    fill = np.nanmedian(dem) if np.isfinite(dem).any() else 0
    dem = np.nan_to_num(dem, nan=fill)
    dy, dx = np.gradient(dem)
    slope = np.pi / 2 - np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    azimuth, altitude = np.deg2rad(315), np.deg2rad(45)
    shade = np.sin(altitude) * np.sin(slope) + np.cos(altitude) * np.cos(slope) * np.cos(
        azimuth - aspect
    )
    shade = ((shade - shade.min()) / max(np.ptp(shade), 1e-9) * 220 + 20).astype(np.uint8)
    image = np.dstack([shade, shade, shade])
    box_geometry = Point(point.x, point.y).buffer(75).envelope
    for geometry in roads.loc[roads.intersects(box_geometry), "geometry"]:
        _draw_geometry(image, geometry, bounds, (245, 197, 66), 4)
    for geometry in authoritative_roads.loc[
        authoritative_roads.intersects(box_geometry), "geometry"
    ]:
        _draw_geometry(image, geometry, bounds, (38, 166, 91), 2)
    for geometry in links.loc[links.intersects(box_geometry), "geometry"]:
        _draw_geometry(image, geometry, bounds, (29, 120, 181), 3)
    for geometry in official.loc[official.intersects(box_geometry), "geometry"]:
        x = int((geometry.x - bounds[0]) / 150 * 255)
        y = int((bounds[3] - geometry.y) / 150 * 255)
        yy, xx = np.ogrid[:256, :256]
        mask = (xx - x) ** 2 + (yy - y) ** 2 <= 4**2
        image[mask] = (224, 82, 82)
    yy, xx = np.ogrid[:256, :256]
    center = (xx - 128) ** 2 + (yy - 128) ** 2
    image[center <= 5**2] = (255, 255, 255)
    image[(center >= 4**2) & (center <= 6**2)] = (23, 59, 41)
    _save_png(path, image)


def _classification(row):
    if row.label_status == "verified_positive":
        return "verified_culvert"
    if row.label_status == "verified_negative":
        return "verified_non_culvert"
    if row.get("nearest_inventory_m", math.inf) <= 20:
        if row.get("inventory_duplicate_xy", False) or row.get(
            "inventory_identity_ambiguous", False
        ):
            return "duplicate_or_uncertain_physical_crossing"
        return "probable_culvert_requiring_review"
    if (
        not bool(row.get("dem_data_available", True))
        or row.get("distance_to_nearest_road_m", 0) > 20
    ):
        return "invalid_or_poorly_localized_candidate"
    return "physically_plausible_unlabeled"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    PACKAGES.mkdir(parents=True, exist_ok=True)

    candidates = gpd.read_parquet(SOURCE / "future_candidates.parquet").to_crs(32618)
    official_audit = pd.read_csv(
        ROOT / "reports/experiments/region8_provenance_audit_20261102/all_3028_record_audit.csv"
    )
    official = gpd.GeoDataFrame(
        official_audit.copy(),
        geometry=gpd.points_from_xy(official_audit.longitude, official_audit.latitude),
        crs=4326,
    ).to_crs(32618)
    summer = gpd.read_parquet(
        ROOT / "reports/experiments/summer_inventory_20261016/inventory_coverage.parquet"
    ).to_crs(32618)
    roads = gpd.read_parquet(SOURCE / "expansion_run/inventory_blind_road_scope.parquet").to_crs(
        32618
    )
    authoritative_roads = gpd.read_parquet(
        ROOT
        / "reports/experiments/surveyed_route_supervision_v4_20261020/surveyed_route_segments.parquet"
    ).to_crs(32618)
    links = gpd.read_parquet(
        SOURCE / "expansion_run/generation/supporting_d8_links.parquet"
    ).to_crs(32618)
    rankings = gpd.read_parquet(SOURCE / "complete_held_route_rankings.parquet")
    patch_manifest = pd.read_csv(SOURCE / "expanded_patch_manifest.csv")

    official_pairs = _records_within(candidates, official, 100).merge(
        official.drop(columns="geometry").reset_index(drop=True).reset_index(names="record_index"),
        on="record_index",
        how="left",
        validate="many_to_one",
    )
    official_pairs["record_source"] = "official_region8_inventory"
    official_pairs.to_csv(OUTPUT / "candidate_inventory_cross_reference.csv", index=False)

    summer_pairs = _records_within(candidates, summer, 100).merge(
        summer.drop(columns="geometry").reset_index(drop=True).reset_index(names="record_index"),
        on="record_index",
        how="left",
        validate="many_to_one",
    )
    summer_pairs["record_source"] = "summer_field_inventory"
    summer_pairs.to_csv(OUTPUT / "candidate_summer_cross_reference.csv", index=False)

    nearest = (
        official_pairs.sort_values(["candidate_id", "distance_m"])
        .groupby("candidate_id", as_index=False)
        .first()
    )
    nearest = nearest.rename(
        columns={
            "distance_m": "nearest_inventory_m",
            "source_row_id": "nearest_inventory_source_row",
            "culvert_id": "nearest_inventory_culvert_id",
            "duplicate_xy": "inventory_duplicate_xy",
            "duplicate_id": "inventory_duplicate_id",
            "known_exposure": "inventory_known_exposure",
            "road_distance_m": "inventory_road_distance_m",
            "road_association_20m": "inventory_road_association_20m",
        }
    )
    keep = [
        "candidate_id",
        "nearest_inventory_m",
        "nearest_inventory_source_row",
        "nearest_inventory_culvert_id",
        "inventory_duplicate_xy",
        "inventory_duplicate_id",
        "inventory_known_exposure",
        "inventory_road_distance_m",
        "inventory_road_association_20m",
        "candidate_compatible",
    ]
    evidence = candidates.merge(nearest[keep], on="candidate_id", how="left", validate="one_to_one")
    evidence["inventory_identity_ambiguous"] = evidence.inventory_duplicate_xy.fillna(
        False
    ) | evidence.inventory_duplicate_id.fillna(False)
    authoritative_distance = []
    authoritative_route = []
    authoritative_segment = []
    for geometry in evidence.geometry:
        distances = authoritative_roads.geometry.distance(geometry)
        index = distances.idxmin()
        authoritative_distance.append(float(distances.loc[index]))
        authoritative_route.append(str(authoritative_roads.loc[index, "route"]))
        authoritative_segment.append(str(authoritative_roads.loc[index, "segment_id"]))
    evidence["authoritative_road_distance_m"] = authoritative_distance
    evidence["authoritative_route"] = authoritative_route
    evidence["authoritative_segment_id"] = authoritative_segment
    evidence["authoritative_road_covered"] = evidence.authoritative_road_distance_m.le(25)

    score_columns = [
        column
        for column in ["candidate_id", "v11_oof", "v10", "v10_1", "original_v7_rank"]
        if column in rankings
    ]
    evidence = evidence.merge(
        rankings[score_columns], on="candidate_id", how="left", validate="one_to_one"
    )
    evidence["v7_score"] = pd.to_numeric(evidence.existing_rf_score, errors="coerce")
    for column in ["v7_score", "v10", "v11_oof"]:
        evidence[column + "_pct"] = evidence[column].rank(pct=True, na_option="keep")
    evidence["model_disagreement"] = evidence[["v7_score_pct", "v10_pct", "v11_oof_pct"]].max(
        axis=1
    ) - evidence[["v7_score_pct", "v10_pct", "v11_oof_pct"]].min(axis=1)
    evidence["model_score_coverage"] = evidence[["v7_score", "v10", "v11_oof"]].notna().sum(axis=1)
    evidence["evidence_strength"] = (
        evidence.drainage_path_identity.notna().astype(float) * 2
        + evidence.bilateral_drainage.fillna(False).astype(float)
        + np.log1p(pd.to_numeric(evidence.upstream_area_m2, errors="coerce").fillna(0)) / 10
        + pd.to_numeric(evidence.route_elevation_dip_60m, errors="coerce").fillna(0).clip(0, 3) / 3
    )
    evidence["review_class"] = evidence.apply(_classification, axis=1)
    evidence["independent_validation_status"] = "not_certified_independent"
    evidence.loc[
        evidence.exposure_status.eq("previously_exposed_development_route"),
        "independent_validation_status",
    ] = "development_exposed"

    unlabeled = evidence.loc[
        ~evidence.label_status.isin(["verified_positive", "verified_negative"])
    ].copy()
    unlabeled["review_value"] = (
        unlabeled.review_class.eq("probable_culvert_requiring_review").astype(float) * 5
        + unlabeled.model_disagreement.fillna(0) * 3
        + unlabeled.evidence_strength.fillna(0)
        + unlabeled.nearest_inventory_m.fillna(500).rsub(500).clip(0, 500) / 100
    )
    # Stable diversity penalty: later sites on the same road segment remain reviewable but rank lower.
    unlabeled = unlabeled.sort_values(["review_value", "candidate_id"], ascending=[False, True])
    unlabeled["segment_order"] = unlabeled.groupby("segment_id").cumcount()
    unlabeled["diversity_adjusted_value"] = unlabeled.review_value - unlabeled.segment_order * 0.75
    unlabeled = unlabeled.sort_values(
        ["diversity_adjusted_value", "review_value", "candidate_id"], ascending=[False, False, True]
    ).reset_index(drop=True)
    unlabeled["review_priority"] = np.arange(1, len(unlabeled) + 1)
    unlabeled["priority_tier"] = np.where(
        unlabeled.review_priority.le(PREVIEW_LIMIT), "priority_review", "backlog"
    )
    unlabeled["priority_reason"] = unlabeled.apply(
        lambda row: (
            "; ".join(
                part
                for part in [
                    "near official record; identity review required"
                    if row.nearest_inventory_m <= 20
                    else None,
                    "model ranking disagreement" if row.model_disagreement >= 0.25 else None,
                    "conditioned drainage-path evidence"
                    if pd.notna(row.drainage_path_identity)
                    else None,
                    "road-segment diversity" if row.segment_order == 0 else None,
                ]
                if part
            )
            or "physically plausible unlabeled candidate"
        ),
        axis=1,
    )
    unlabeled["unresolved_questions"] = unlabeled.apply(
        lambda row: (
            "Is a culvert physically present at this crossing, and can its identity be tied to the nearby official or field record?"
            if row.nearest_inventory_m <= 40
            else "Is there field or record-plan evidence of a culvert, and is the generated location correctly localized on the road?"
        ),
        axis=1,
    )

    queue_columns = [
        "review_priority",
        "priority_tier",
        "candidate_id",
        "physical_site_id",
        "latitude",
        "longitude",
        "segment_id",
        "route",
        "review_class",
        "priority_reason",
        "unresolved_questions",
        "nearest_inventory_m",
        "nearest_inventory_source_row",
        "nearest_inventory_culvert_id",
        "inventory_identity_ambiguous",
        "inventory_known_exposure",
        "authoritative_road_covered",
        "authoritative_route",
        "authoritative_segment_id",
        "authoritative_road_distance_m",
        "model_score_coverage",
        "v7_score",
        "v10",
        "v11_oof",
        "model_disagreement",
        "evidence_strength",
        "drainage_path_identity",
        "upstream_area_m2",
        "route_elevation_dip_60m",
        "distance_to_nearest_stream_m",
        "independent_validation_status",
    ]
    queue = unlabeled[queue_columns].copy()
    queue.to_csv(OUTPUT / "unlabeled_review_queue.csv", index=False)
    gpd.GeoDataFrame(unlabeled, geometry="geometry", crs=32618).to_parquet(
        OUTPUT / "unlabeled_review_queue.parquet", index=False
    )

    template = queue[["review_priority", "candidate_id", "physical_site_id"]].copy()
    for column in [
        "review_decision",
        "evidence_type",
        "evidence_reference",
        "reviewer",
        "reviewed_at_utc",
        "survey_completeness_reference",
        "review_notes",
    ]:
        template[column] = ""
    template.to_csv(OUTPUT / "review_decision_template.csv", index=False)

    patches = patch_manifest.set_index(["candidate_id", "context_side_m"])
    priority_ids = set(unlabeled.head(PREVIEW_LIMIT).candidate_id)
    for directory in PACKAGES.iterdir():
        if directory.is_dir() and directory.name not in priority_ids:
            shutil.rmtree(directory)
    for row in unlabeled.head(PREVIEW_LIMIT).itertuples():
        site_dir = PACKAGES / row.candidate_id
        site_dir.mkdir(parents=True, exist_ok=True)
        for side in (30.0, 100.0):
            source = patches.loc[(row.candidate_id, side), "path"]
            _save_png(site_dir / f"imagery_{int(side)}m.png", _normalize_rgb(source))
        _terrain_preview(
            row,
            roads,
            authoritative_roads,
            links,
            official,
            site_dir / "terrain_drainage_150m.png",
        )
        nearby_official = official_pairs.loc[
            (official_pairs.candidate_id.eq(row.candidate_id)) & official_pairs.within_100m
        ].sort_values("distance_m")
        nearby_summer = summer_pairs.loc[
            (summer_pairs.candidate_id.eq(row.candidate_id)) & summer_pairs.within_100m
        ].sort_values("distance_m")
        payload = {
            "candidate": {column: _safe(getattr(row, column)) for column in queue_columns},
            "imagery": {"30m": "imagery_30m.png", "100m": "imagery_100m.png"},
            "terrain_and_drainage": {
                "preview": "terrain_drainage_150m.png",
                "dem_source": "USGS 3DEP 10 m projected DEM",
                "road_geometry_source": "inventory-blind cached road scope",
                "authoritative_road_overlay": "confirmed NY214/NY28 survey segments where covered",
                "drainage_source": "conditioned D8 supporting links",
            },
            "nearby_official_records": nearby_official.replace({np.nan: None}).to_dict("records"),
            "nearby_summer_records": nearby_summer.replace({np.nan: None}).to_dict("records"),
            "review_fields": {
                "allowed_decisions": [
                    "verified_culvert",
                    "verified_non_culvert",
                    "uncertain",
                    "invalid_candidate",
                    "duplicate_crossing",
                ],
                "decision": None,
                "evidence_type": None,
                "evidence_reference": None,
                "reviewer": None,
                "reviewed_at_utc": None,
                "survey_completeness_reference": None,
                "notes": None,
            },
        }
        atomic_json(site_dir / "review_packet.json", payload)

    evidence.drop(columns="geometry").to_csv(
        OUTPUT / "candidate_evidence_classification.csv", index=False
    )
    gpd.GeoDataFrame(evidence, geometry="geometry", crs=32618).to_file(
        OUTPUT / "candidate_evidence_classification.geojson", driver="GeoJSON"
    )

    matched = pd.read_csv(SOURCE / "positive_association_review_queue.csv")
    matched["zero_label_reason"] = np.select(
        [
            matched.already_in_development_inventory.fillna(False).astype(bool),
            matched.duplicate_xy.fillna(False).astype(bool),
            ~matched.road_association_20m.fillna(False).astype(bool),
        ],
        [
            "existing_development_inventory_or_duplicate_site",
            "duplicate_inventory_coordinate",
            "insufficient_road_identity",
        ],
        default="known_exposure_but_insufficient_candidate_record_identity",
    )
    matched.to_csv(OUTPUT / "zero_new_positive_diagnosis.csv", index=False)
    reason_counts = matched.zero_label_reason.value_counts().to_dict()

    counts = evidence.review_class.value_counts().to_dict()
    summary = {
        "candidate_sites": len(evidence),
        "official_inventory_records": len(official),
        "summer_field_records": len(summer),
        "review_classes": {key: int(value) for key, value in counts.items()},
        "unlabeled_review_queue": len(unlabeled),
        "priority_packets": min(PREVIEW_LIMIT, len(unlabeled)),
        "newly_verified_by_automation": 0,
        "newly_verified_after_human_review": 0,
        "remaining_unresolved": len(unlabeled),
        "official_records_with_generated_candidate_20m": int(len(matched)),
        "zero_new_positive_reasons": {key: int(value) for key, value in reason_counts.items()},
        "independent_corridors_available": 0,
        "candidates_with_authoritative_ny214_ny28_geometry": int(
            evidence.authoritative_road_covered.sum()
        ),
        "training_allowed": False,
        "ranking_note": "Priority is for human evidence collection; model scores are not ground truth.",
    }
    atomic_json(OUTPUT / "review_summary.json", summary)
    atomic_json(
        OUTPUT / "artifact_hashes.json",
        {
            str(path.relative_to(OUTPUT)): sha(path)
            for path in OUTPUT.rglob("*")
            if path.is_file()
            and path.name != "artifact_hashes.json"
            and path.name != "review_events.jsonl"
        },
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
