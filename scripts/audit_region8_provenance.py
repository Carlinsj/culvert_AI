"""Read-only source/provenance audit. Never trains a model or creates candidates."""

# ruff: noqa: E402
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from scipy.spatial import cKDTree
from culvert_ai.flow_c_bundle import sha256_file
from scripts.validate_inventory_heldout_roads import match_one_to_one

OUT = ROOT / "reports/experiments/region8_provenance_audit_20261102"
BUNDLED = "/Users/Carli/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3"
WORKBOOK = ROOT / "data/incoming_nysdot/Small Culverts_R8_2026.07.14.xlsx"
SOURCE = ROOT / "data/processed/nysdot/nysdot_small_culverts_r8_2026_07_14.geoparquet"
SUMMER = ROOT / "reports/experiments/summer_inventory_20261016/inventory_coverage.parquet"
SITES = ROOT / "reports/experiments/summer_inventory_20261016/regional_current_sites.parquet"
V7 = ROOT / "reports/experiments/v7_physical_crossings_final_20261020/ranked_v7_frozen_rf.parquet"
HISTORY = (
    ROOT
    / "reports/experiments/real_inventory_heldout_roads_20261015/inventory_training_overlap.csv"
)


def identifier(value):
    if pd.isna(value):
        return ""
    if str(value).strip().casefold() in {"null", "none", "nan"}:
        return ""
    return str(value).strip().removesuffix(".0")


def culvert_key(value):
    """Normalize the summer SC prefix only for identity crosswalks, never features."""
    key = identifier(value).upper()
    return key[2:] if key.startswith("SC") and key[2:].isdigit() else key


def raster_valid(path, frame):
    with rasterio.open(path) as src:
        points = frame.to_crs(src.crs)
        return np.array(
            [
                not np.ma.is_masked(v[0]) and np.isfinite(v[0])
                for v in src.sample(zip(points.geometry.x, points.geometry.y), masked=True)
            ]
        )


def run():
    OUT.mkdir(parents=True, exist_ok=False)
    tracked = [
        WORKBOOK,
        SOURCE,
        SUMMER,
        SITES,
        V7,
        HISTORY,
        ROOT / "models/flow_c_frozen_v1.joblib",
    ]
    before = {str(p.relative_to(ROOT)): sha256_file(p) for p in tracked}
    # Read source cells through the bundled spreadsheet reader, never edit Excel.
    code = """import openpyxl,json,sys
w=openpyxl.load_workbook(sys.argv[1],read_only=True,data_only=True)
s=w['Small Culverts - R8']; rows=iter(s.values); h=list(next(rows))
fields=['Small Culvert ID','Legacy Culvert ID','County','Route','x','y']
data=[dict(source_row_id=i,**{k:r[h.index(k)] for k in fields}) for i,r in enumerate(rows,2) if any(v is not None for v in r)]
print(json.dumps(dict(columns=len(h),records=data),default=str));w.close()
"""
    source = json.loads(subprocess.check_output([BUNDLED, "-c", code, str(WORKBOOK)], text=True))
    raw = pd.DataFrame(source["records"]).set_index("source_row_id")
    inv = gpd.read_parquet(SOURCE).to_crs(32618).reset_index(drop=True)
    assert len(raw) == len(inv) == 3028
    for col in ["Small Culvert ID", "Legacy Culvert ID", "County", "Route", "x", "y"]:
        a = inv[col].map(identifier).tolist()
        b = raw.loc[inv.source_row_id, col].map(identifier).tolist()
        if col in ("x", "y"):
            assert np.allclose(np.array(a, float), np.array(b, float), rtol=0, atol=1e-8), col
        else:
            assert a == b, col
    audit = inv[
        [
            "source_row_id",
            "culvert_id",
            "legacy_culvert_id",
            "county",
            "route",
            "longitude",
            "latitude",
            "geometry",
        ]
    ].copy()
    audit["missing_id"] = audit.culvert_id.eq("")
    audit["duplicate_id"] = audit.culvert_id.ne("") & audit.culvert_id.duplicated(False)
    audit["duplicate_xy"] = inv[["source_x_raw", "source_y_raw"]].duplicated(keep=False)
    audit["valid_coordinates"] = np.isfinite(inv.longitude) & np.isfinite(inv.latitude)
    assert audit.valid_coordinates.all(), "Handle invalid coordinates before spatial audit"
    xy = np.c_[audit.geometry.x, audit.geometry.y]
    pairs = sorted(cKDTree(xy).query_pairs(20))
    pd.DataFrame(
        [
            {
                "row_a": int(inv.iloc[a].source_row_id),
                "row_b": int(inv.iloc[b].source_row_id),
                "distance_m": float(np.linalg.norm(xy[a] - xy[b])),
            }
            for a, b in pairs
        ]
    ).to_csv(OUT / "near_location_pairs_20m.csv", index=False)
    counties = gpd.read_file(
        "zip://" + str(ROOT / "data/raw/sources/cb_2024_us_county_500k.zip")
    ).to_crs(32618)
    joined = gpd.sjoin(
        audit[["geometry"]], counties[["NAME", "geometry"]], how="left", predicate="within"
    )
    audit["spatial_county"] = joined.groupby(level=0).NAME.first().reindex(audit.index)
    audit["county_disagreement"] = audit.county.ne("") & audit.spatial_county.str.upper().ne(
        audit.county
    )
    roads = gpd.read_file(ROOT / "data/raw/roads.gpkg").to_crs(32618)
    nearest = gpd.sjoin_nearest(
        audit[["geometry"]],
        roads[["id", "name", "geometry"]],
        how="left",
        distance_col="road_distance_m",
    )
    nearest = (
        nearest.sort_values(["road_distance_m", "id"]).groupby(level=0).first().reindex(audit.index)
    )
    audit["nearest_road_id"] = nearest.id
    audit["nearest_road_name"] = nearest["name"]
    audit["road_distance_m"] = nearest.road_distance_m
    audit["road_association_20m"] = audit.road_distance_m.le(20)
    # Proximity alone is not a verified route identity or survey boundary.
    for key, file in [("dem10", "dem_projected.tif"), ("hydrology10", "upstream_area_m2.tif")]:
        audit[key + "_available"] = raster_valid(
            ROOT / "data/processed/hydrology/usgs_3dep_10m" / file, audit
        )
    audit["dem1_available"] = False
    for route in ("ny214", "ny28"):
        audit["dem1_available"] |= raster_valid(
            ROOT / f"data/raw/vexcel_terrain_transfer_v8/nys_1m/{route}_1m.tif", audit
        )
    summer = gpd.read_parquet(SUMMER).to_crs(32618)
    dist, idx = cKDTree(np.c_[summer.geometry.x, summer.geometry.y]).query(xy)
    audit["summer_distance_m"] = dist
    audit["nearest_summer_source_row"] = summer.iloc[idx].source_excel_row.to_numpy()
    summer_ids = set(summer["Culvert ID"].map(culvert_key)) - {""}
    audit["summer_id_overlap"] = audit.culvert_id.map(culvert_key).isin(
        summer_ids
    ) & audit.culvert_id.ne("")
    audit["summer_legacy_id_overlap"] = audit.legacy_culvert_id.map(culvert_key).isin(
        summer_ids
    ) & audit.legacy_culvert_id.ne("")
    identity_pairs = []
    for i, row in audit.iterrows():
        keys = {culvert_key(row.culvert_id), culvert_key(row.legacy_culvert_id)} - {""}
        for j, other in summer.loc[summer["Culvert ID"].map(culvert_key).isin(keys)].iterrows():
            identity_pairs.append(
                {
                    "source_excel_row": int(row.source_row_id),
                    "summer_source_excel_row": int(other.source_excel_row),
                    "distance_m": float(row.geometry.distance(other.geometry)),
                }
            )
    pd.DataFrame(identity_pairs).to_csv(OUT / "summer_id_crosswalk.csv", index=False)
    for tolerance in (5, 20, 25, 40):
        audit[f"summer_near_{tolerance}m"] = dist <= tolerance
    pairsummer = match_one_to_one(audit, np.c_[summer.geometry.x, summer.geometry.y], 20)
    pairsummer["official_source_excel_row"] = audit.iloc[
        pairsummer.site_row.astype(int)
    ].source_row_id.to_numpy()
    pairsummer["summer_source_excel_row"] = summer.iloc[
        pairsummer.real_row.astype(int)
    ].source_excel_row.to_numpy()
    pairsummer.to_csv(OUT / "summer_one_to_one_20m.csv", index=False)
    history = pd.read_csv(HISTORY).set_index("source_excel_row")
    for name in [
        "rf_direct_inventory_label",
        "hgb_direct_inventory_label",
        "prior_performance_or_policy_development_use",
        "road_represented_in_rf_training",
    ]:
        audit[name] = audit.source_row_id.map(history[name]).fillna(False).astype(bool)
    train = pd.read_csv(ROOT / "models/flow_c_frozen_v1.joblib.training_records.csv")
    positive = train[train.experiment_target.eq(1)]
    audit["rf_positive_distance_m"] = cKDTree(positive[["x_m", "y_m"]]).query(xy)[0]
    audit["documented_or_spatial_exposure"] = (
        audit.prior_performance_or_policy_development_use
        | audit.summer_near_25m
        | audit.rf_positive_distance_m.le(25)
    )
    audit["known_exposure"] = (
        audit.prior_performance_or_policy_development_use
        | audit.summer_near_25m
        | audit.summer_id_overlap
        | audit.summer_legacy_id_overlap
        | audit.rf_positive_distance_m.le(25)
    )
    audit["exposure_status"] = np.where(
        audit.known_exposure,
        "documented_spatial_or_possible_identifier_overlap",
        "historical_nonuse_not_certified",
    )
    for name, path in [("regional_physical", SITES), ("frozen_v7", V7)]:
        sites = gpd.read_parquet(path).to_crs(32618).reset_index(drop=True)
        d, i = cKDTree(np.c_[sites.geometry.x, sites.geometry.y]).query(xy)
        audit[name + "_nearest_m"] = d
        audit[name + "_nearest_id"] = sites.iloc[i].candidate_id.to_numpy()
        matched = match_one_to_one(sites, xy, 20)
        audit[name + "_one_to_one"] = False
        audit.loc[matched.real_row.astype(int), name + "_one_to_one"] = True
        matched["source_excel_row"] = audit.iloc[
            matched.real_row.astype(int)
        ].source_row_id.to_numpy()
        matched["candidate_id"] = sites.iloc[matched.site_row.astype(int)].candidate_id.to_numpy()
        audit[name + "_matched_id"] = ""
        audit[name + "_matched_distance_m"] = np.nan
        audit.loc[matched.real_row.astype(int), name + "_matched_id"] = (
            matched.candidate_id.to_numpy()
        )
        audit.loc[matched.real_row.astype(int), name + "_matched_distance_m"] = (
            matched.distance_m.to_numpy()
        )
        matched.to_csv(OUT / f"{name}_matches.csv", index=False)
    audit["additional_to_rf_direct"] = ~audit.rf_direct_inventory_label
    audit["spatially_usable"] = (
        audit.valid_coordinates
        & ~audit.duplicate_xy
        & audit.road_association_20m
        & audit.dem10_available
        & audit.hydrology10_available
    )
    audit["candidate_compatible"] = audit.spatially_usable & audit.regional_physical_one_to_one
    audit["additional_compatible_rf"] = audit.candidate_compatible & audit.additional_to_rf_direct
    audit["additional_compatible_no_known_exposure"] = (
        audit.candidate_compatible & ~audit.known_exposure
    )
    audit.drop(columns="geometry").to_csv(OUT / "all_3028_record_audit.csv", index=False)
    audit.to_crs(4326).to_file(OUT / "inventory_coverage_and_exposure.geojson", driver="GeoJSON")
    audit.groupby(["county", "spatial_county"], dropna=False).agg(
        records=("source_row_id", "size"),
        road_near=("road_association_20m", "sum"),
        dem=("dem10_available", "sum"),
        represented=("regional_physical_one_to_one", "sum"),
        compatible=("candidate_compatible", "sum"),
        additional_compatible=("additional_compatible_rf", "sum"),
    ).to_csv(OUT / "county_coverage.csv")
    audit.groupby("route", dropna=False).agg(
        records=("source_row_id", "size"),
        compatible=("candidate_compatible", "sum"),
        known_exposure=("known_exposure", "sum"),
    ).to_csv(OUT / "route_audit.csv")
    # Candidate IDs only in prospective training manifest; no source-coordinate insertion.
    prospective = audit[audit.candidate_compatible].copy()
    prospective[
        [
            "source_row_id",
            "regional_physical_matched_id",
            "regional_physical_matched_distance_m",
            "county",
            "route",
            "additional_to_rf_direct",
            "exposure_status",
        ]
    ].to_csv(OUT / "prospective_positive_manifest.csv", index=False)
    schema = json.loads((ROOT / "models/flow_c_frozen_v1.joblib.schema.json").read_text())[
        "feature_columns"
    ]
    regional = gpd.read_parquet(SITES)
    missing = [c for c in schema if c not in regional.columns]
    (OUT / "FEATURE_PARITY.json").write_text(
        json.dumps(
            {
                "required_features": len(schema),
                "available_features": len(schema) - len(missing),
                "missing_features": missing,
                "training_ready": False,
                "reason": "Exported physical candidate features are not the complete frozen RF schema; re-extract at unchanged candidates before fitting.",
            },
            indent=2,
        )
        + "\n"
    )
    counts = {col: int(audit[col].sum()) for col in audit.select_dtypes("bool")}
    negatives = gpd.read_parquet(
        ROOT
        / "reports/experiments/v7_false_positive_analysis_20261101/experimental_suppression_scores.parquet"
    )
    negatives = negatives.loc[negatives.development_label.eq(0)].to_crs(32618).copy()
    nd, ni = cKDTree(xy).query(np.c_[negatives.geometry.x, negatives.geometry.y])
    negatives["nearest_region8_source_row"] = audit.iloc[ni].source_row_id.to_numpy()
    negatives["region8_distance_m"] = nd
    negatives["review_required"] = nd <= 40
    negatives[
        [
            "candidate_id",
            "route",
            "nearest_region8_source_row",
            "region8_distance_m",
            "review_required",
        ]
    ].to_csv(OUT / "existing_negative_label_review.csv", index=False)
    counts.update(
        records=len(audit),
        source_columns=source["columns"],
        near_coordinate_pairs_20m=len(pairs),
        summer_one_to_one_matches_20m=len(pairsummer),
        missing_county=int(audit.county.eq("").sum()),
        missing_route=int(audit.route.eq("").sum()),
        independent_records_certified=0,
        verified_negative_v7=95,
        negative_labels_requiring_review=int((nd <= 40).sum()),
        negative_labels_within20m=int((nd <= 20).sum()),
        negative_labels_without_new_spatial_conflict=int((nd > 40).sum()),
        verified_negative_routes=2,
        training_permitted=False,
        exact_coordinate_groups=int(
            inv.groupby(["source_x_raw", "source_y_raw"]).size().gt(1).sum()
        ),
        distinct_coordinate_locations=int(
            inv[["source_x_raw", "source_y_raw"]].drop_duplicates().shape[0]
        ),
        additional_compatible_named_route=int(
            (audit.additional_compatible_rf & audit.route.ne("")).sum()
        ),
    )
    (OUT / "SUMMARY.json").write_text(json.dumps(counts, indent=2) + "\n")
    assert all(sha256_file(ROOT / p) == h for p, h in before.items())
    (OUT / "INPUT_HASHES.json").write_text(json.dumps(before, indent=2) + "\n")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    run()
