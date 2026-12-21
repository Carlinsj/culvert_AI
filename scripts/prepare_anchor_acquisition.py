#!/usr/bin/env python3
"""Assemble review packets from saved candidates and cached imagery. No model work."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image
import rasterio

from culvert_ai.aerial_classifier import read_patch
from culvert_ai.imagery import digest
from scripts.build_region8_candidate_review import _terrain_preview
from scripts.diagnose_route209_ml import OUT as DIAGNOSIS, PRECISION
from scripts.predict_aerial_classifier_v10 import acquire_contexts
from scripts.train_aerial_classifier_v10 import build_dataset
from staging.anchor_acquisition_service import REPORT, config, counts

HYDRO = ROOT / "data/processed/hydrology/usgs_3dep_10m"


def select_interval(probes, road, limit, gap):
    """Evenly cover the measured corridor without using inventory or model scores."""
    g = probes.loc[probes.segment_id.eq(road.segment_id) & probes.route.eq(road.route)].copy()
    distance = g.geometry.distance(road.geometry)
    g = g.loc[distance.lt(2)].copy()
    g["chain_m"] = g.geometry.map(road.geometry.project)
    # Omit interval boundaries where the surveyed side of a junction is ambiguous.
    g = g.loc[g.chain_m.between(20, road.geometry.length - 20)]
    used = []
    for target in np.linspace(0, road.geometry.length, limit*2+1)[1::2]:
        for row in g.assign(delta=(g.chain_m-target).abs()).sort_values(["delta", "candidate_id"]).itertuples():
            if all(row.geometry.distance(point) >= gap for point in used):
                used.append(row.geometry)
                yield row.candidate_id
                break


def records_near(point, official):
    distances = official.geometry.distance(point)
    return [
        {"source_row_id": int(row.source_row_id), "culvert_id": str(row.culvert_id),
         "distance_m": round(float(distances.loc[row.Index]), 2), "source": "Region 8 inventory provenance audit",
         "identity_ambiguous": bool(row.duplicate_id or row.duplicate_xy)}
        for row in official.loc[distances.lt(100)].sort_index().itertuples()
    ]


def raster_evidence(frame):
    result = {}
    coordinates = list(zip(frame.geometry.x, frame.geometry.y))
    for field, name in (("dem_elevation_m", "dem_projected.tif"),
                        ("flow_accumulation_cells", "flow_accumulation_cells.tif")):
        with rasterio.open(HYDRO / name) as raster:
            if raster.crs.to_epsg() != 32618:
                raise ValueError(f"Unexpected CRS for {name}")
            for cid, sample in zip(frame.candidate_id, raster.sample(coordinates, masked=True)):
                value = sample[0]
                result.setdefault(cid, {})[field] = (
                    float(value) if not np.ma.is_masked(value) and np.isfinite(value) else None
                )
    return result


def main(out):
    policy = config()["review"]
    reserved = set(policy["reserved_independent_routes"])
    paths = {k: [ROOT / b[k] for b in policy["development_batches"]] for k in ("corridors", "probes")}
    def read_group(key):
        return gpd.GeoDataFrame(pd.concat([gpd.read_parquet(p).to_crs(32618) for p in paths[key]],
                                          ignore_index=True), crs=32618)

    corridors = read_group("corridors")
    if corridors.segment_id.duplicated().any():
        raise ValueError("Survey interval IDs must be globally unique")
    complete = corridors.loc[
        corridors.coverage_status.eq("confirmed_complete")
        & corridors[["source_document", "source_date", "start_marker", "end_marker"]].fillna("").ne("").all(axis=1)
        & ~corridors.route.isin(reserved | set(policy["retrospective_routes"]))
    ]
    dev = build_dataset()
    labeled = dev.loc[dev.label_eligible]
    probes = read_group("probes")
    if probes.candidate_id.duplicated().any():
        raise ValueError("Saved road-probe IDs must be globally unique")
    probes = probes.loc[probes.source.eq("route_interval_sample") & probes.proposal_kind.eq("internal_road_probe")
                        & ~probes.candidate_id.isin(labeled.candidate_id)]
    union_path = PRECISION / "union_features.parquet"
    union = gpd.read_parquet(union_path).to_crs(32618)
    anchors = union.loc[union.provenance.eq("previous_experimental_road_search_anchor")]
    prior = pd.read_csv(DIAGNOSIS / "review_queue.csv").set_index("candidate_id")
    rte = union.set_index("candidate_id", drop=False).loc[prior.index].reset_index(drop=True)
    rte = rte.loc[~rte.route.isin(reserved)]
    dev_ids = [
        cid for rd in complete.sort_values(["route", "segment_id"]).itertuples()
        for cid in select_interval(probes, rd, policy["per_complete_interval"], policy["minimum_visit_spacing_m"])
    ]
    chosen = probes.set_index("candidate_id", drop=False).loc[dev_ids].copy()
    # No physical drainage identity exists for these internal road probes.
    chosen["physical_site_id"] = chosen.candidate_id
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "imagery_cache"
    if set(chosen.candidate_id) & set(rte.candidate_id):
        raise ValueError("Development and Route 209 acquisition IDs overlap")
    dev_images = acquire_contexts(chosen, complete, cache, False,
                                  [ROOT / root for root in policy["extra_cached_imagery_roots"]])
    rte_images = pd.read_csv(DIAGNOSIS / "route209_imagery_audit.csv").set_index("candidate_id")

    # Cross-reference only AFTER both queues are fixed. Inventory is evidence for
    # review, never a selection, coordinate adjustment, or training label.
    provenance = ROOT / "reports/experiments/region8_provenance_audit_20261102/all_3028_record_audit.csv"
    inventory = pd.read_csv(provenance).query("valid_coordinates").dropna(subset=["longitude", "latitude"])
    official = gpd.GeoDataFrame(inventory, geometry=gpd.points_from_xy(inventory.longitude, inventory.latitude), crs=4326).to_crs(32618)
    roads = gpd.read_parquet(ROOT / "data/route209/roads.parquet").to_crs(32618)
    links = gpd.read_parquet(HYDRO / "drainage_0p1km2.parquet").to_crs(32618)
    registry = corridors.set_index("segment_id")
    scope = [(chosen, "surveyed_development"), (rte, "route209_diagnostic")]
    measurements = raster_evidence(gpd.GeoDataFrame(pd.concat([chosen, rte]), crs=32618))
    rows = []
    for batch, lane in scope:
        coordinates = batch.geometry.to_crs(4326)
        is_dev = lane == "surveyed_development"
        for row, point in zip(batch.itertuples(), coordinates):
            anchor = is_dev or row.provenance == "previous_experimental_road_search_anchor"
            interval = registry.loc[row.segment_id] if is_dev else None
            reference = f"{row.segment_id} | {interval.source_document}" if is_dev else None
            candidate = dict(
                review_priority=len(rows)+1, candidate_id=row.candidate_id,
                physical_site_id=row.candidate_id, latitude=point.y, longitude=point.x, route=row.route,
                segment_id=row.segment_id, review_lane=lane, review_class=lane,
                coverage_status="confirmed_complete" if is_dev else "not_documented_complete",
                survey_completeness_key=reference, independent_validation_status="previously_exposed_development" if is_dev else "route209_retrospective_only",
                generator_type=("saved_internal_road_probe" if is_dev else
                                "route209_road_search_anchor" if anchor else "original_v7_physical_hypothesis"),
                priority_reason=("Evenly spaced saved probe in a documented complete interval" if is_dev
                                 else f"Existing Route 209 queue: {prior.loc[row.candidate_id, 'category']}"),
                unresolved_questions=("Is there a road-crossing culvert here? Check both sides, distinguish a parallel ditch, "
                                      "and record a stable crossing identity if present." if is_dev else prior.loc[row.candidate_id, "question"]),
                survey_source_date=str(interval.source_date) if is_dev else None,
                survey_markers=f"{interval.start_marker} to {interval.end_marker}" if is_dev else None,
            )
            site = out / "site_packages" / row.candidate_id
            site.mkdir(parents=True, exist_ok=True)
            imagery, failures = {}, {}
            for side in (30, 100):
                name = f"imagery_{side}m.png"
                if is_dev:
                    entry = dev_images.loc[dev_images.candidate_id.eq(row.candidate_id)
                                           & dev_images.context_side_m.eq(side)].iloc[0]
                    file, sha = (entry.path, entry.sha256) if entry.usable else (None, None)
                    failure = entry.get("failure_reason")
                    source = entry.get("source_urls") if entry.usable else None
                else:
                    entry = rte_images.loc[row.candidate_id]
                    file, sha = entry.get(f"patch_{side}m"), entry.get(f"sha256_{side}m")
                    failure, source = entry.get(f"status_{side}m"), entry.get(f"source_{side}m")
                if not isinstance(file, str) or not isinstance(sha, str):
                    failures[f"{side}m"] = str(failure) if pd.notna(failure) else "No usable cached patch"
                    continue
                rgb, meta = read_patch(file, row.geometry, side, sha)
                Image.fromarray((rgb[:3].transpose(1, 2, 0)*255).round().astype("uint8")).resize(
                    (288, 288), Image.Resampling.LANCZOS
                ).save(site / name)
                imagery[f"{side}m"] = {"preview": name, "source": source, "sha256": sha,
                                        "resolution_m": meta["resolution_m"], "crs": meta["crs"]}
            records = records_near(row.geometry, official)
            _terrain_preview(row, roads if not is_dev else roads.iloc[:0], complete, links, official.iloc[:0],
                             site / "terrain_drainage_150m.png")
            packet = dict(candidate=candidate, imagery=imagery, imagery_unavailable=failures,
                          nearby_official_records=records, nearby_summer_records=[],
                          terrain_and_drainage={"preview": "terrain_drainage_150m.png", "dem": "USGS 3DEP 10 m",
                                                "drainage": "0.1 km² conditioned DEM drainage network",
                                                "sampled_at_anchor": measurements[row.candidate_id],
                                                "legend": "White: probe. Green: surveyed road. Yellow: Route 209. Blue: DEM drainage."})
            (site / "review_packet.json").write_text(json.dumps(packet, indent=2, allow_nan=False) + "\n")
            rows.append({**candidate, "paired_imagery": len(imagery)==2})
    pd.DataFrame(rows).to_csv(out / "review_queue.csv", index=False)
    audited = (labeled.groupby(["route", "candidate_source", "label", "label_provenance"]).size().rename("count")
               .reset_index().rename(columns={"candidate_source": "generator_type", "label": "training_label"}))
    absent = pd.DataFrame([
        dict(route=route, generator_type=generator, training_label=label, label_provenance="no eligible examples", count=0)
        for route, generator in [(r, "saved_internal_road_probe") for r in sorted(complete.route.unique())]
        + [("US209", "route209_road_search_anchor")] for label in (0, 1)])
    pd.concat([audited, absent], ignore_index=True).to_csv(out / "verified_label_audit.csv", index=False)
    frozen_ledger = ROOT / "models/flow_c_frozen_v1.joblib.training_records.csv"
    historical = pd.read_csv(frozen_ledger)
    historical.groupby(["source", "training_label_class", "experiment_label_source"], dropna=False).size().rename(
        "count"
    ).reset_index().to_csv(out / "historical_v7_label_provenance.csv", index=False)
    source_counts = (probes.groupby(["route", "segment_id"]).size().rename("saved_probes")).reset_index()
    source_counts.to_csv(out / "saved_development_probe_pool.csv", index=False)
    anchors[["candidate_id", "segment_id", "latitude", "longitude"]].assign(
        in_existing_diagnostic_queue=anchors.candidate_id.isin(prior.index),
        label_status="unlabeled", development_admission=False,
    ).to_csv(out / "route209_anchor_backlog.csv", index=False)
    (out / "packet_sources.json").write_text(json.dumps({
        str(p.relative_to(ROOT)): digest(p) for p in (
            *paths["probes"], *paths["corridors"], union_path, provenance, frozen_ledger
        )
    }, indent=2) + "\n")
    print(json.dumps(counts(out), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT)
    main(parser.parse_args().output)
