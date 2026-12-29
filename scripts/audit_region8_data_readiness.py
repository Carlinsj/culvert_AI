"""Recover evidence from saved sources only. No training, labeling or candidate insertion."""

# ruff: noqa: E402
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString
from culvert_ai.field_reports import _extract_text
from culvert_ai.flow_c_bundle import sha256_file
from culvert_ai.surveyed_routes import marker_in_interval

OUT = ROOT / "reports/experiments/region8_data_readiness"
PRE = ROOT / "reports/experiments/region8_provenance_audit_20261102"
SURVEY = ROOT / "reports/experiments/surveyed_route_supervision_v4_20261020"
SOURCE = ROOT / "data/processed/nysdot/nysdot_small_culverts_r8_2026_07_14.geoparquet"


def coordinate_group(x, y):
    return "coord_" + hashlib.sha256(f"{x:.8f}|{y:.8f}".encode()).hexdigest()[:16]


def run(output=OUT):
    # A new directory is mandatory: never replace a reviewed audit package.
    OUT = Path(output)
    OUT.mkdir(parents=True, exist_ok=False)
    inv = gpd.read_parquet(SOURCE).to_crs(32618)
    original_hash = sha256_file(SOURCE)
    audit = pd.read_csv(PRE / "all_3028_record_audit.csv").set_index("source_row_id")
    inv["coordinate_group_id"] = [
        coordinate_group(x, y) for x, y in zip(inv.source_x_raw, inv.source_y_raw)
    ]
    inv["record_identity"] = "region8_row_" + inv.source_row_id.astype(str)
    inv["physical_crossing_identity"] = "unresolved:" + inv.coordinate_group_id
    inv[
        [
            "source_row_id",
            "record_identity",
            "culvert_id",
            "legacy_culvert_id",
            "coordinate_group_id",
            "physical_crossing_identity",
            "longitude",
            "latitude",
        ]
    ].to_csv(OUT / "record_site_crosswalk.csv", index=False)
    group_rows = []
    for key, g in inv.groupby("coordinate_group_id"):
        if len(g) < 2:
            continue
        comment_cols = [c for c in inv.columns if "Comments" in c]
        text = " ".join(str(v) for c in comment_cols for v in g[c].dropna())
        group_rows.append(
            {
                "coordinate_group_id": key,
                "records": len(g),
                "source_rows": ",".join(g.source_row_id.astype(str)),
                "distinct_current_ids": g.culvert_id.replace("", np.nan).nunique(),
                "distinct_legacy_ids": g.legacy_culvert_id.replace("", np.nan).nunique(),
                "distinct_routes": g.route.replace("", np.nan).nunique(),
                "distinct_reference_markers": g["Reference Marker"].replace("", np.nan).nunique(),
                "distinct_inspection_dates": g["2026 Inspection Date"].nunique(),
                "distinct_marker_offsets": g["Ref Marker Offset (Ft)"].nunique(),
                "missing_marker_offsets": int(g["Ref Marker Offset (Ft)"].isna().sum()),
                "barrel_comment_signal": bool(
                    re.search(r"\b(twin|double|multiple|parallel|barrels)\b", text, re.I)
                ),
                "duplicate_comment_signal": bool(re.search(r"\bduplicat", text, re.I)),
                "confirmed_classification": "unresolved",
                "reason": "Separate source rows at identical coordinates; no authoritative parent-crossing or inspection-event linkage. Blank IDs remain unresolved.",
                "longitude": g.longitude.iloc[0],
                "latitude": g.latitude.iloc[0],
            }
        )
    groups = pd.DataFrame(group_rows)
    groups.to_csv(OUT / "duplicate_coordinate_groups.csv", index=False)
    # Authoritative cached route paths cover only NY214 and NY28.
    payload = json.loads((SURVEY / "nysdot_measured_routes_snapshot.json").read_text())
    records = []
    for f in payload["features"]:
        for path in f["geometry"]["paths"]:
            records.append(
                {**f["attributes"], "geometry": LineString([(p[0], p[1]) for p in path])}
            )
    official = gpd.GeoDataFrame(records, geometry="geometry", crs=26918).to_crs(32618)
    route_geoms = {key: g.geometry.union_all() for key, g in official.groupby("Route_ID")}
    route_names = official.groupby("Route_ID").Route_Display_Value.first().str.strip().to_dict()
    roads = gpd.read_file(ROOT / "data/raw/roads.gpkg").to_crs(32618)
    additions = inv[inv.source_row_id.isin(audit.index[audit.additional_compatible_rf])]
    recovery = []
    for row in additions.itertuples():
        distances = sorted(
            (row.geometry.distance(shape), key) for key, shape in route_geoms.items()
        )
        nearby = roads[roads.geometry.distance(row.geometry).le(40)].copy()
        nearby["distance_m"] = nearby.geometry.distance(row.geometry)
        nearby = nearby.sort_values(["distance_m", "id"])
        named = nearby.drop_duplicates("name")
        best = distances[0]
        recovery.append(
            {
                "source_row_id": row.source_row_id,
                "culvert_id": row.culvert_id,
                "longitude": row.longitude,
                "latitude": row.latitude,
                "exposure_status": audit.loc[row.source_row_id, "exposure_status"],
                "source_route": row.route,
                "source_reference_marker": inv.loc[
                    inv.source_row_id.eq(row.source_row_id), "Reference Marker"
                ].iloc[0],
                "authoritative_nearest_route": route_names[best[1]],
                "authoritative_route_id": best[1],
                "authoritative_distance_m": best[0],
                "authoritative_runner_up_distance_m": distances[1][0],
                "authoritative_within20m": best[0] <= 20,
                "local_inferred_road": named.iloc[0]["name"] if len(named) else "",
                "local_distance_m": named.iloc[0].distance_m if len(named) else np.nan,
                "distinct_local_names_within40m": len(named),
                "local_alternatives": json.dumps(
                    named[["id", "name", "distance_m"]].to_dict("records")
                ),
                "confidence": "moderate_spatial_only"
                if best[0] <= 20
                else "low_non_authoritative_or_missing_authoritative_coverage",
                "verified_route_identity": False,
                "new_verified_positive": False,
                "provenance": "saved NYSDOT measured route snapshot (NY214/NY28 only); Census roads fallback",
            }
        )
    pd.DataFrame(recovery).to_csv(OUT / "prospective_positive_recovery.csv", index=False)
    # Reconcile historical negatives with full source and original scope gate.
    flagged = pd.read_csv(PRE / "existing_negative_label_review.csv").query("review_required")
    candidates = gpd.read_parquet(
        ROOT
        / "reports/experiments/v7_false_positive_analysis_20261101/experimental_suppression_scores.parquet"
    ).to_crs(32618)
    segments = gpd.read_parquet(SURVEY / "surveyed_route_segments.parquet").to_crs(32618)
    negatives = []
    for row in flagged.itertuples():
        c = candidates[candidates.candidate_id.eq(row.candidate_id)].iloc[0]
        record = inv[inv.source_row_id.eq(row.nearest_region8_source_row)].iloc[0]
        segment = segments[segments.segment_id.eq(c.segment_id)].iloc[0]
        chain = segment.geometry.project(c.geometry)
        negatives.append(
            {
                "candidate_id": c.candidate_id,
                "physical_site_id": c.physical_site_id,
                "route": c.route,
                "segment_id": c.segment_id,
                "official_source_row": int(record.source_row_id),
                "official_culvert_id": record.culvert_id,
                "candidate_longitude": float(
                    candidates.loc[[c.name]].to_crs(4326).geometry.x.iloc[0]
                ),
                "candidate_latitude": float(
                    candidates.loc[[c.name]].to_crs(4326).geometry.y.iloc[0]
                ),
                "official_longitude": record.longitude,
                "official_latitude": record.latitude,
                "official_marker": record["Reference Marker"],
                "official_offset_ft": record["Ref Marker Offset (Ft)"],
                "start_marker": segment.start_marker,
                "end_marker": segment.end_marker,
                "official_marker_inside_interval": marker_in_interval(
                    record["Reference Marker"], segment.start_marker, segment.end_marker
                ),
                "candidate_to_official_m": c.geometry.distance(record.geometry),
                "official_to_survey_geometry_m": record.geometry.distance(segment.geometry),
                "candidate_to_survey_geometry_m": c.geometry.distance(segment.geometry),
                "candidate_nearest_endpoint_chainage_m": min(
                    chain, segment.geometry.length - chain
                ),
                "within20m": c.geometry.distance(record.geometry) <= 20,
                "candidate_source": c.candidate_source,
                "evidence": c.physical_evidence,
                "disposition": "quarantine_for_boundary_and_location_review_no_relabel",
                "source_document": segment.source_document,
            }
        )
    pd.DataFrame(negatives).to_csv(OUT / "negative_label_conflicts.csv", index=False)
    # Stored query ownership determines assessed footprint, not inventory density.
    cells = pd.read_csv(ROOT / "reports/experiments/summer_inventory_20261016/regional_cells.csv")
    cells = cells.set_index(["cell_x", "cell_y"])
    gaps = inv[["source_row_id", "coordinate_group_id", "geometry"]].merge(
        audit, left_on="source_row_id", right_index=True
    )
    reasons = []
    statuses = []
    for row in gaps.itertuples():
        key = (int(np.floor(row.geometry.x / 2000)), int(np.floor(row.geometry.y / 2000)))
        status = (
            "not_queried"
            if key not in cells.index
            else ("success" if bool(cells.loc[key, "success"]) else "failed")
        )
        statuses.append(status)
        if row.regional_physical_one_to_one:
            reason = "matched_saved_population"
        elif not row.valid_coordinates:
            reason = "invalid_coordinate"
        elif not row.dem10_available:
            reason = "missing_dem"
        elif not row.road_association_20m:
            reason = "no_available_road_within20m_association_or_coverage_gap"
        elif status != "success":
            reason = "outside_successful_saved_query_coverage"
        elif row.duplicate_xy:
            reason = "unresolved_shared_coordinate"
        elif row.regional_physical_nearest_m <= 20:
            reason = "one_to_one_capacity_conflict"
        else:
            reason = "no_saved_physical_candidate_within20m_in_covered_cell"
        reasons.append(reason)
    gaps["saved_query_status"] = statuses
    gaps["primary_gap"] = reasons
    gaps.drop(columns="geometry").to_csv(OUT / "candidate_coverage_gaps.csv", index=False)
    gaps.groupby("primary_gap").agg(
        records=("source_row_id", "size"), coordinate_groups=("coordinate_group_id", "nunique")
    ).to_csv(OUT / "coverage_gap_summary.csv")
    gaps.groupby(["spatial_county", "primary_gap"], dropna=False).size().rename(
        "records"
    ).reset_index().to_csv(OUT / "coverage_by_spatial_county.csv", index=False)
    # Read every local Team 3 report; record source hash and decisive text.
    documents = []
    for p in sorted((ROOT / "data/raw/field_reports").rglob("*")):
        if p.suffix.lower() not in (".pdf", ".docx"):
            continue
        text = _extract_text(p)
        notes = text[text.rfind("Notes of Interest") :]
        documents.append(
            {
                "source_file": str(p.relative_to(ROOT)),
                "sha256": sha256_file(p),
                "notes": notes,
                "has_explicit_marker_interval": bool(re.search(r"8601", notes)),
                "completeness_review": "see corridor manifest; visits alone do not establish completeness",
            }
        )
    pd.DataFrame(documents).to_csv(OUT / "field_document_search.csv", index=False)
    paths = []
    for p in (ROOT / "data").rglob("*"):
        if p.suffix.lower() in (".gpx", ".kml", ".kmz", ".xlsx", ".docx", ".pdf"):
            paths.append(
                {
                    "path": str(p.relative_to(ROOT)),
                    "kind": p.suffix,
                    "sha256": sha256_file(p),
                    "scope": "local project data",
                }
            )
    pd.DataFrame(paths).to_csv(OUT / "searched_source_files.csv", index=False)
    input_paths = [
        SOURCE,
        ROOT / "data/incoming_nysdot/Small Culverts_R8_2026.07.14.xlsx",
        ROOT / "data/raw/roads.gpkg",
        PRE / "all_3028_record_audit.csv",
        PRE / "existing_negative_label_review.csv",
        SURVEY / "nysdot_measured_routes_snapshot.json",
        SURVEY / "surveyed_route_segments.parquet",
        SURVEY / "survey_extent_audit.csv",
        SURVEY / "surveyed_route_extent_exclusions.csv",
        ROOT / "reports/experiments/summer_inventory_20261016/regional_cells.csv",
        ROOT
        / "reports/experiments/v7_false_positive_analysis_20261101/experimental_suppression_scores.parquet",
    ]
    (OUT / "INPUT_HASHES.json").write_text(
        json.dumps({str(p.relative_to(ROOT)): sha256_file(p) for p in input_paths}, indent=2) + "\n"
    )
    manifest = pd.read_csv(SURVEY / "survey_extent_audit.csv")
    manifest["independent_validation"] = False
    manifest["new_corridor"] = False
    manifest.to_csv(OUT / "available_surveyed_corridors.csv", index=False)
    pd.read_csv(SURVEY / "surveyed_route_extent_exclusions.csv").to_csv(
        OUT / "excluded_surveyed_intervals.csv", index=False
    )
    summary = {
        "inventory_records": len(inv),
        "shared_coordinate_records": int(groups.records.sum()),
        "shared_coordinate_groups": len(groups),
        "confirmed_repeat_inspection_groups": 0,
        "confirmed_separate_barrel_groups": 0,
        "confirmed_duplicate_groups": 0,
        "unresolved_groups": len(groups),
        "barrel_comment_signal_groups": int(groups.barrel_comment_signal.sum()),
        "duplicate_comment_signal_groups": int(groups.duplicate_comment_signal.sum()),
        "prospective_positives_reviewed": len(recovery),
        "authoritative_route_spatial_associations_20m": sum(
            x["authoritative_within20m"] for x in recovery
        ),
        "negative_conflicts_reviewed": len(negatives),
        "local_team_reports_reviewed": len(documents),
        "additional_verified_positives": 0,
        "additional_verified_negatives": 0,
        "additional_complete_corridors": 0,
        "independent_corridors_certified": 0,
        "training_performed": False,
    }
    (OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    assert sha256_file(SOURCE) == original_hash
    (OUT / "SOURCE_INTEGRITY.json").write_text(
        json.dumps(
            {
                "inventory_sha256": original_hash,
                "v7_sha256": sha256_file(
                    ROOT
                    / "reports/experiments/v7_physical_crossings_final_20261020/ranked_v7_frozen_rf.parquet"
                ),
                "model_sha256": sha256_file(ROOT / "models/flow_c_frozen_v1.joblib"),
                "script_sha256": sha256_file(Path(__file__)),
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=OUT, help="New output directory; must not exist"
    )
    run(parser.parse_args().output)
