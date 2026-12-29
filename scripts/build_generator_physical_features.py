"""Build and audit a label-free physical feature contract on saved proposals."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from shapely.geometry import Point
from sklearn.metrics import average_precision_score, roc_auc_score

from culvert_ai.flow_c_bundle import load_frozen_flow_c_bundle
from culvert_ai.imagery import digest
from scripts.evaluate_v7_physical_crossings import FROZEN
from scripts.train_aerial_classifier_v10 import CORRIDORS, V7, build_dataset
from staging import anchor_acquisition_service as acquisition
from staging import hydrology_service
from staging.candidate_physical_features import FEATURES, RASTERS, VERSION, extract_candidate_features


EXP = ROOT / "reports/experiments"
OUT = EXP / "candidate_physical_features_v1"
HYDRO = ROOT / "data/processed/hydrology/usgs_3dep_10m"
DATA = ROOT / "data/route209"
TARGET_GEN = DATA / "generation"
DEV_GEN = EXP / "v7_physical_crossings_20261020"
UNION = EXP / "route209_precision_optimization/union_features.parquet"
PRIORITY = EXP / "route209_top250_ranking/selected_features.parquet"
OLD = EXP / "route209_evaluation_anchor_recovery/corrected_anchor_flow_features.csv"
ANCHOR = "road_search_anchor"
PREFIX = "physical_v1__"


def csv(frame, path):
    frame.to_csv(path, index=False, float_format="%.9g")


def load(path):
    return gpd.read_parquet(path).to_crs(32618)


def physical_inputs(sites, roads, directory, mapped_directory):
    return extract_candidate_features(
        sites, roads, load(directory / "multiscale_d8_crossings.parquet"),
        load(directory / "supporting_d8_links.parquet"),
        load(mapped_directory / "physical_crossing_events.parquet"), HYDRO,
    )


def mapped_geometry_check(frame, roads, streams):
    """Check independent mapped streams against the validated D8 crossing location."""
    roads_by_id = roads.set_index("segment_id").geometry
    rows = []
    for row in frame.loc[frame.channel_flow_available].itertuples():
        point = Point(row.channel_crossing_easting, row.channel_crossing_northing)
        road = roads_by_id.at[row.segment_id]
        cross = []
        for line in streams.iloc[streams.sindex.query(point.buffer(20))].geometry:
            if not road.crosses(line):
                continue
            intersection = road.intersection(line)
            points = (intersection,) if intersection.geom_type == "Point" else getattr(intersection, "geoms", ())
            cross.extend(p for p in points if p.geom_type == "Point" and p.distance(point) <= 20)
        nearest = min((p.distance(point) for p in cross), default=np.nan)
        rows.append(dict(candidate_id=row.candidate_id, route=row.route, generator_type=row.generator_type,
                         segment_id=row.segment_id, channel_link_key=row.channel_link_key,
                         mapped_crossing_distance_from_validated_d8_m=nearest,
                         agreement_within_one_dem_cell=bool(nearest <= row.dem_pixel_m)))
    return pd.DataFrame(rows, columns=[
        "candidate_id", "route", "generator_type", "segment_id", "channel_link_key",
        "mapped_crossing_distance_from_validated_d8_m",
        "agreement_within_one_dem_cell",
    ])


def frozen_contract_audit(dataset):
    frozen = load_frozen_flow_c_bundle(FROZEN)["feature_columns"]
    compatible = hydrology_service.load_model("RF")["feature_columns"]
    new_columns = set(dataset)
    records = []
    for model, required in (("frozen_v7", frozen), ("compatible_hydrology_rf", compatible)):
        missing = sorted(set(required) - new_columns)
        records.append(dict(model=model, required_columns=len(required), supplied_under_exact_names=len(required)-len(missing),
                            missing_columns=missing, compatible_with_new_dataset_alone=not missing,
                            newly_consumed_columns=sorted(set(required) & {PREFIX + f for f in FEATURES}),
                            safe_interface="Keep the original feature table and checkpoint together. Join separately by candidate ID for offline research."))
    return records


def measure_development(features, old, labels, out):
    """Fixed univariate comparison on identical reviewed sites. No classifier is fitted."""
    verified = labels.loc[labels.label_eligible, ["candidate_id", "label", "label_provenance", "route"]]
    development = features.merge(verified.drop(columns="route"), on="candidate_id", validate="1:1")
    joined = development.merge(old[["candidate_id", "channel_flow_cells"]], on="candidate_id", how="left")
    metrics = []
    for cohort, d in [("pooled_previously_exposed", joined), *joined.groupby("route")]:
        for scope, cols, subset in (
            ("all_reviewed", ("proposal_cell_flow",), d),
            ("matched_new_channel_coverage", ("proposal_cell_flow", "channel_inflow_cells"),
             d.dropna(subset=["proposal_cell_flow", "channel_inflow_cells"])),
            ("shared_previous_and_new_channel_coverage", ("channel_flow_cells", "channel_inflow_cells"),
             d.dropna(subset=["channel_flow_cells", "channel_inflow_cells"])),
        ):
            for col in cols:
                sample = subset[["label", col]].dropna()
                valid = sample.label.nunique() == 2
                metrics.append(dict(road=cohort, scope=scope, signal=col, measured=len(sample),
                                    verified_total=len(d), positives=int(sample.label.eq(1).sum()),
                                    negatives=int(sample.label.eq(0).sum()),
                                    ap=average_precision_score(sample.label, sample[col]) if valid else np.nan,
                                    auc=roc_auc_score(sample.label, sample[col]) if valid else np.nan,
                                    status="historically_exposed_development"))
    csv(pd.DataFrame(metrics), out / "development_signal_check.csv")
    # Labels are audit data and must not be joined into the feature contract.
    csv(verified, out / "development_label_audit.csv")
    return development


def distributions(features, verified, out):
    route = features.route.eq("US209")
    cohorts = {
        "Route_209_anchors": features.loc[route & features.generator_type.eq(ANCHOR)],
        "Route_209_other": features.loc[route & features.generator_type.ne(ANCHOR)],
        "development_verified_positive": verified.loc[verified.label.eq(1)],
        "development_verified_negative": verified.loc[verified.label.eq(0)],
        "development_review_anchors": features.loc[~route & features.generator_type.eq(ANCHOR)],
    }
    result = []
    for name, cohort in cohorts.items():
        for f in FEATURES:
            values = pd.to_numeric(cohort[f]).dropna().astype(float)
            result.append(dict(cohort=name, feature=f, total=len(cohort), available=len(values),
                               median=values.median(), p25=values.quantile(.25), p75=values.quantile(.75)))
    csv(pd.DataFrame(result), out / "feature_distributions.csv")


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    protected = (FROZEN, UNION, PRIORITY, ROOT / "web/data/route209/baseline.geojson",
                 acquisition.REPORT / "review_queue.csv", acquisition.REPORT / "reviewed_labels/reviewed_label_manifest.csv")
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in protected}
    use = ["candidate_id", "segment_id", "route", "generator_type", "geometry"]
    union = load(UNION)
    union["generator_type"] = union.candidate_source.where(
        union.provenance.ne("previous_experimental_road_search_anchor"), ANCHOR)
    route_roads = load(DATA / "roads.parquet")
    route = physical_inputs(union[use], route_roads, TARGET_GEN, TARGET_GEN)
    policy = acquisition.config()["review"]
    reserved = set(policy["reserved_independent_routes"])
    dev_roads = load(CORRIDORS)
    dev = load(V7)
    dev["generator_type"] = dev.candidate_source
    roster = acquisition.roster().query("review_lane=='surveyed_development'")
    probe_paths = [ROOT / item["probes"] for item in policy["development_batches"]]
    probes = gpd.GeoDataFrame(pd.concat([load(p) for p in probe_paths]), crs=32618)
    probes = probes.loc[probes.candidate_id.isin(roster.candidate_id)].copy()
    probes["generator_type"] = ANCHOR
    overlap = sorted(set(probes.candidate_id) & set(dev.candidate_id))
    first = dev.set_index("candidate_id").loc[overlap]
    second = probes.set_index("candidate_id").loc[overlap]
    if not (first.geometry == second.geometry).all() or not (first.segment_id == second.segment_id).all():
        raise ValueError("Overlapping candidate IDs disagree on coordinates or segment")
    # A saved probe can also have been retained by the V7 terrain generator.
    # Keep one row per immutable candidate ID and record both sources.
    development = gpd.GeoDataFrame(pd.concat(
        [dev.loc[~dev.candidate_id.isin(overlap), use], probes[use]], ignore_index=True
    ), crs=32618)
    development = development.loc[~development.route.isin(reserved)]
    development_features = physical_inputs(development, dev_roads, DEV_GEN, CORRIDORS.parent)
    features = gpd.GeoDataFrame(pd.concat([route, development_features], ignore_index=True), crs=32618)
    features["also_retained_by_development_v7"] = features.candidate_id.isin(overlap)
    features["overlapping_v7_generator_type"] = features.candidate_id.map(first.generator_type)
    sites = pd.concat([union[use], development[use]]).set_index("candidate_id")
    assert features.candidate_id.is_unique and (features.geometry == sites.loc[features.candidate_id].geometry.reset_index(drop=True)).all()
    assert features.channel_inflow_cells.notna().eq(features.channel_flow_available).all()
    dataset = features.rename(columns={f: PREFIX+f for f in FEATURES})
    dataset.to_parquet(out / "candidate_features.parquet", index=False)
    seal = digest(out / "candidate_features.parquet")
    (out / "feature_contract.json").write_text(json.dumps({
        "version": VERSION, "geometry_crs": "EPSG:32618", "model_feature_allowlist": [PREFIX+f for f in FEATURES],
        "optional_generator_category": "generator_type",
        "join_key": "candidate_id", "feature_only_exclusion": "Every field outside the allowlist is geographic, provenance, or quality metadata. Never train on location, IDs, outcomes or scores.",
        "null_policy": "No link, ambiguous link, blocked trace or raster gaps remain null. Flags describe availability only.",
        "dataset_sha256": seal, "model_compatibility": frozen_contract_audit(dataset),
    }, indent=2)+"\n")

    # Only after writing the feature contract do we open the historical label ledger.
    old = pd.read_csv(OLD)
    verified = measure_development(features, old, build_dataset(), out)
    distributions(features, verified, out)
    streams = gpd.read_file(ROOT / "data/raw/streams.gpkg").to_crs(32618)
    agreement = mapped_geometry_check(features, pd.concat([route_roads, dev_roads]), streams)
    csv(agreement, out / "mapped_geometry_check.csv")
    comparison = features[["candidate_id", "route", "generator_type", "channel_flow_available",
                           "channel_status", "road_profile_available", "proposal_cell_flow"]].merge(
        old[["candidate_id", "channel_flow_available", "road_cell_flow_cells"]].rename(
            columns={"channel_flow_available": "previous_channel_available"}),
        on="candidate_id", how="left", validate="1:1")
    csv(comparison, out / "before_after_availability.csv")
    raster_contract = []
    for filename in RASTERS.values():
        path = HYDRO / filename
        with rasterio.open(path) as layer:
            raster_contract.append(dict(layer=filename, sha256=digest(path), epsg=layer.crs.to_epsg(),
                                        shape=layer.shape, affine=list(layer.transform)[:6],
                                        nodata=layer.nodata))
    structural_paths = [DATA/"roads.parquet", CORRIDORS, V7, *probe_paths, OLD, ROOT/"data/raw/streams.gpkg"]
    for folder in (TARGET_GEN, DEV_GEN):
        structural_paths.extend(folder / f for f in ("multiscale_d8_crossings.parquet", "supporting_d8_links.parquet"))
    structural_paths.extend([TARGET_GEN/"physical_crossing_events.parquet", CORRIDORS.parent/"physical_crossing_events.parquet",
                             HYDRO/"hydrology_metadata.json"])
    assert all(digest(ROOT / path) == checksum for path, checksum in hashes.items())
    assert digest(out / "candidate_features.parquet") == seal
    (out / "run.json").write_text(json.dumps(dict(
        protected_sha256=hashes, feature_inputs_sha256={str(p.relative_to(ROOT)): digest(p) for p in structural_paths},
        raster_inputs=raster_contract, feature_dataset_sha256=seal, candidates=len(dataset),
        reviewed_examples=len(verified), anchor_review_counts=acquisition.counts(), reserved_roads=sorted(reserved),
        independent_data_used=False, models_fitted=0,
    ), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    main(parser.parse_args().out)
