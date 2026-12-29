"""One fixed evidence-policy comparison on unchanged candidates and matcher."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import rasterio
from rasterio.warp import transform_bounds
from scipy.stats import ks_2samp
from shapely.geometry import box
from shapely.ops import unary_union

from culvert_ai.aerial_classifier import TERRAIN
from culvert_ai.anchor_review import validate_anchor_observation
from culvert_ai.imagery import digest
from culvert_ai.route209_learning import latest_reviews
from scripts.build_route209 import public_id
from scripts.diagnose_route209_ml import INITIAL, OUT as DIAGNOSIS, PRECISION, PRIORITY
from scripts.route209_crossing_evidence import evidence, inspection_orders
from scripts.train_aerial_classifier_v10 import CORRIDORS, build_dataset
from scripts.validate_inventory_heldout_roads import match_one_to_one
from staging import anchor_acquisition_service as review
from staging.region8_review_service import _events as region8_events

OUT = ROOT / "reports/experiments/route209_generator_aware_precision"
HYDRO = ROOT / "data/processed/hydrology/usgs_3dep_10m"
GEN = ROOT / "data/route209/generation"
DEV_GEN = ROOT / "reports/experiments/v7_physical_crossings_20261020"
ANCHOR = "previous_experimental_road_search_anchor"
BUDGETS = (50, 100, 150, 200, 250, 300, 500, "all")
FEATURES = (*TERRAIN, "upstream_area_m2", "upstream_area_at_link_m2", "local_profile_dip_20m",
            "bilateral_drainage", "road_profile_available", "candidate_edge_risk", "elevation_m",
            "road_density_m_per_sqkm", "local_road_stream_separation_m")


def save(table, path):
    table.to_csv(path, index=False, float_format="%.8g")


def describe_shift(dev, union):
    anchors = union.loc[union.provenance.eq(ANCHOR)]
    strata = {"development_verified_positive": dev.loc[dev.label.eq(1)],
              "development_verified_negative": dev.loc[dev.label.eq(0)],
              "route209_road_search_anchor": anchors,
              "route209_original": union.loc[union.provenance.ne(ANCHOR)]}
    rows = []
    for col in FEATURES:
        vals = {name: pd.to_numeric(frame[col], errors="coerce").dropna().astype(float) for name, frame in strata.items()}
        for name, series in vals.items():
            comparison = vals["route209_road_search_anchor"]
            rows.append(dict(feature=col, cohort=name, n=len(strata[name]), present=len(series),
                             missing=len(strata[name])-len(series), zero=int(series.eq(0).sum()),
                             p25=series.quantile(.25), median=series.median(), p75=series.quantile(.75),
                             descriptive_ks_vs_anchors=ks_2samp(series, comparison).statistic if (
                                 len(series) and len(comparison) and name != "route209_road_search_anchor") else None))
    return pd.DataFrame(rows)


def collect_observations(union):
    """Keep label-free or incompletely documented observations out of outcomes."""
    roster = review.roster().set_index("candidate_id", drop=False)
    anchor_log = review.latest()
    approved = pd.read_csv(review.REPORT / "reviewed_labels/reviewed_label_manifest.csv")
    field = {}
    for cid, row in anchor_log.items():
        if cid not in roster.index or not row.get("authorized_observation"):
            continue
        try:
            checked = validate_anchor_observation(row, roster.loc[cid].to_dict(), review.config()["review"])
        except ValueError:
            continue
        if checked["observed_label"] in (0, 1):
            field[cid] = checked["observed_label"]
    valid_approved = approved.loc[approved.apply(
        lambda r: r.candidate_id in anchor_log and r.event_sequence == anchor_log[r.candidate_id]["event_sequence"]
        and r.candidate_id in field and field[r.candidate_id] == r.training_label, axis=1
    ).astype(bool)] if len(approved) else approved
    store = Path(os.environ.get("CULVERT_ROUTE209_LOCAL_DIR", ROOT / "data/route209/review-store"))
    local = latest_reviews([json.loads(p.read_text()) for p in sorted((store / "reviews").glob("*.json"))])
    public = {public_id(cid): cid for cid in union.candidate_id}
    unqualified = 0
    for row in local:
        cid = public.get(row["site_id"])
        if not cid or row.get("evidence_basis") != "field" or not row.get("reviewer"):
            continue
        if row["status"] == "confirmed_culvert" and (row.get("notes") or row.get("photo_reference")):
            field.setdefault(cid, 1)
        elif row["status"] == "no_culvert" and row.get("survey_completeness_reference") and row.get("notes"):
            field.setdefault(cid, 0)
        elif row["status"] == "no_culvert":
            unqualified += 1
    indexed_approvals = valid_approved.set_index("candidate_id").training_label
    audit_rows = []
    for cid, row in roster.iterrows():
        records = review.site(cid)["nearby_official_records"]
        near = [r for r in records if r["distance_m"] <= 20]
        audit_rows.append(dict(candidate_id=cid, review_lane=row.review_lane, coverage_status=row.coverage_status,
                               authorized_observation=cid in anchor_log,
                               approved_training_label=indexed_approvals.get(cid),
                               inventory_context_rows=len(records), inventory_context_20m=len(near),
                               inventory_identity_ambiguities_20m=sum(r["identity_ambiguous"] for r in near)))
    inventory_xref = pd.DataFrame(audit_rows)
    metadata = {"authorized_ledger_events": len(review.events()), "local_route209_latest_reviews": len(local),
                "region8_review_events": len(region8_events()), "inadequate_local_negative_observations": unqualified,
                "approved_anchor_positive": int(valid_approved.training_label.eq(1).sum()),
                "approved_anchor_negative": int(valid_approved.training_label.eq(0).sum())}
    return field, inventory_xref, metadata


def imagery_audit(union, out):
    audit = pd.read_csv(DIAGNOSIS / "route209_imagery_audit.csv")
    locations = union.set_index("candidate_id").geometry
    assert set(locations.index) == set(audit.candidate_id)
    descriptors = pd.read_parquet(DIAGNOSIS / "route209_rgb_descriptors.parquet")
    if set(descriptors.index) != set(audit.loc[audit.imagery_pair, "candidate_id"]):
        raise ValueError("Cached RGB features and verified coverage disagree")
    refs = sorted({*list((ROOT / "data").rglob("source.json")),
                   *list((INITIAL / "imagery/sources").glob("*/source.json"))})
    extents, source_rows = [], []
    for receipt in refs:
        source = json.loads(receipt.read_text())
        raw = source.get("raster", {}).get("path")
        url = source.get("url", "")
        if not raw or not Path(raw).is_file() or "gisdata.ny.gov/" not in url:
            continue
        with rasterio.open(raw) as ds:
            extent = box(*transform_bounds(ds.crs, locations.crs, *ds.bounds))
        extents.append(extent)
        source_rows.append({"receipt": str(receipt.relative_to(ROOT)), "source_url": url,
                            "year": source.get("year"), "footprint_candidates": int(locations.intersects(extent).sum())})
    footprint = unary_union(extents)
    def complete_bbox(point, half):
        return footprint.covers(box(point.x-half, point.y-half, point.x+half, point.y+half))
    for side in (30, 100):
        audit[f"locally_cached_bbox_{side}m"] = audit.candidate_id.map(
            lambda cid: complete_bbox(locations.loc[cid], side/2))
    save(audit, out / "imagery_coverage.csv")
    save(pd.DataFrame(source_rows), out / "observed_local_imagery_sources.csv")
    sample = review.roster().query("paired_imagery").groupby("review_lane", sort=True).head(3)
    canvas = Image.new("RGB", (580, 220 * len(sample)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, r in enumerate(sample.itertuples()):
        draw.text((8, i*220+4), f"{r.route} | {r.candidate_id} | 30 m (left), 100 m (right)", fill="black")
        for j, side in enumerate((30, 100)):
            p = review.REPORT / "site_packages" / r.candidate_id / f"imagery_{side}m.png"
            with Image.open(p) as image:
                canvas.paste(image.resize((194, 194)), (6+j*202, i*220+20))
    canvas.save(out / "aerial_review_sample.jpg", quality=90)
    return audit.set_index("candidate_id").imagery_pair


def evaluate(orders, truth, road_lengths):
    xy = np.c_[truth.geometry.x, truth.geometry.y]
    rows, matches = [], []
    for name, order in orders.items():
        for budget in BUDGETS:
            part = (order if budget == "all" else order.head(budget)).reset_index(drop=True)
            paired = match_one_to_one(part, xy, 20)
            for row in paired.itertuples():
                site = part.iloc[row.site_row]
                matches.append(dict(variant=name, budget=budget, candidate_id=site.candidate_id,
                                    generator=site.provenance, inventory_id=truth.iloc[row.real_row].inventory_id,
                                    distance_m=row.distance_m, tier=site.tier))
            known_duplicate = part.topology_identity.notna() & part.topology_identity.duplicated()
            pos = int(part.verification.eq("verified_culvert").sum())
            neg = int(part.verification.eq("confirmed_non_culvert").sum())
            bins = part.dropna(subset=["chainage_m"]).assign(km=lambda f: (f.chainage_m // 1000).astype(int))
            rows.append(dict(variant=name, budget=budget, recommendations=len(part), matches=len(paired),
                             inventory=len(truth), recall=len(paired)/len(truth), verified_positive=pos,
                             verified_false_positive=neg, unverified=len(part)-pos-neg,
                             duplicate_topology_visits=int(known_duplicate.sum()), road_segments=part.segment_id.nunique(),
                             occupied_segment_km_bins=len(bins[["segment_id", "km"]].drop_duplicates()),
                             available_segment_km_bins=int(np.ceil(road_lengths / 1000).sum()),
                             anchor_recommendations=int(part.provenance.eq(ANCHOR).sum()),
                             anchor_matches=int(part.iloc[paired.site_row].provenance.eq(ANCHOR).sum())))
    return pd.DataFrame(rows), pd.DataFrame(matches)


def prep_evidence(sites, roads, generation, mapped_path):
    return evidence(sites, roads, gpd.read_parquet(generation / "multiscale_d8_crossings.parquet"),
                    gpd.read_parquet(generation / "supporting_d8_links.parquet"),
                    gpd.read_parquet(mapped_path),
                    gpd.read_file(ROOT / "data/raw/streams.gpkg").to_crs(32618), HYDRO)


def reviewed_policy_metrics(surveyed):
    """Treat acceptance as a binary decision only on the labeled development set."""
    rows = []
    for name, strata in [("all_exposed_development", surveyed), *surveyed.groupby("route")]:
        actual = strata.label.eq(1)
        for policy, accept in (
            ("supported_only", strata.tier.isin(["high_confidence_physical", "plausible_requires_inspection"])),
            ("high_confidence_only", strata.tier.eq("high_confidence_physical")),
        ):
            tp, fp = int((accept & actual).sum()), int((accept & ~actual).sum())
            fn, tn = int((~accept & actual).sum()), int((~accept & ~actual).sum())
            rows.append(dict(population=name, policy=policy, verified_examples=len(strata),
                             true_positive=tp, false_positive=fp, withheld_positive=fn, withheld_negative=tn,
                             precision=tp/(tp+fp) if tp+fp else None, false_positive_rate=fp/(fp+tn),
                             f1=2*tp/(2*tp+fp+fn), classification_accuracy=(tp+tn)/len(strata)))
    return pd.DataFrame(rows)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    protected = [PRECISION / "union_features.parquet", PRIORITY / "selected_features.parquet",
                 ROOT / "web/data/route209/baseline.geojson", ROOT / "models/flow_c_frozen_v1.joblib",
                 review.REPORT / "review_queue.csv", INITIAL / "original_v7.parquet",
                 INITIAL / "diagnostic_inventory.parquet"]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in protected}
    union = gpd.read_parquet(protected[0]).to_crs(32618)
    priority = gpd.read_parquet(protected[1])
    dev = build_dataset().query("label_eligible").copy()
    dev_roads = gpd.read_parquet(CORRIDORS).to_crs(32618)
    roads = gpd.read_parquet(ROOT / "data/route209/roads.parquet").to_crs(32618)
    save(describe_shift(dev, union), out / "training_inference_shift.csv")
    label_counts = dev.groupby(["route", "candidate_source", "label", "label_provenance"]).size().rename("count").reset_index()
    save(label_counts, out / "generator_label_counts.csv")
    labels, review_audit, metadata = collect_observations(union)
    save(review_audit, out / "review_label_audit.csv")
    paired = imagery_audit(union, out)
    prior = pd.read_csv(DIAGNOSIS / "development_classification.csv")
    save(prior.loc[prior.cohort.eq("paired_imagery")], out / "existing_image_ablation_verified.csv")

    u = union.merge(prep_evidence(union, roads, GEN, GEN / "physical_crossing_events.parquet"),
                    on="candidate_id", validate="1:1")
    u["verification"] = u.candidate_id.map(labels).map({1:"verified_culvert", 0:"confirmed_non_culvert"}).fillna("unverified")
    u.loc[u.verification.eq("confirmed_non_culvert"), "tier"] = "confirmed_non_culvert"
    u.loc[u.verification.eq("verified_culvert"), "tier"] = "verified_culvert"
    u["paired_imagery"] = u.candidate_id.map(paired)
    u["saved_rank"] = u.candidate_id.map({cid: i for i, cid in enumerate(priority.candidate_id, 1)})
    cols = ["candidate_id", "segment_id", "provenance", "longitude", "latitude", "saved_rank", "verification",
            "paired_imagery", "slope_degrees", "route_elevation_dip_60m", "valley_depth_9x9_m", "road_profile_available",
            "upstream_area_m2"]
    cols += [c for c in u if c not in union and c not in cols]
    save(u[cols], out / "candidate_physical_evidence.csv")
    base = u.loc[u.saved_rank.notna()].sort_values("saved_rank")
    visits, supported = inspection_orders(base)
    grouped = base.loc[base.topology_identity.notna() & base.topology_identity.duplicated(keep=False), cols].copy()
    grouped["scheduled_in_visit_policy"] = grouped.candidate_id.isin(visits.candidate_id)
    save(grouped, out / "topology_visit_groups.csv")
    save(u.loc[~u.candidate_id.isin(supported.candidate_id), cols], out / "optional_review_candidates.csv")
    # For the union only its total geometric ceiling is relevant. Missing rank
    # is never converted into a score or a promoted inspection recommendation.
    original = gpd.read_parquet(INITIAL / "original_v7.parquet").sort_values(["original_rank", "candidate_id"])
    frozen = u.set_index("candidate_id", drop=False).loc[original.candidate_id].reset_index(drop=True)
    orders = {"priority_unchanged": base, "topology_visit_policy": visits, "supported_first_pass_only": supported,
              "frozen_v7_saved_order": frozen}
    (out / "sealed_orders.json").write_text(json.dumps({k: v.candidate_id.tolist() for k,v in orders.items()}))
    truth = gpd.read_parquet(protected[-1]).to_crs(32618)
    budgets, matches = evaluate(orders, truth, roads.length)
    ceiling = match_one_to_one(u, np.c_[truth.geometry.x,truth.geometry.y], 20)
    save(budgets, out / "inspection_budgets.csv")
    save(matches, out / "matching_evidence.csv")

    # Evaluate transfer of the evidence tiers on the actual surveyed populations;
    # their labels are separate from Route 209, and they supplied no tuning.
    surveyed = prep_evidence(dev, dev_roads, DEV_GEN, CORRIDORS.parent/"physical_crossing_events.parquet")
    surveyed = surveyed.merge(dev[["candidate_id", "route", "candidate_source", "label"]], on="candidate_id")
    save(surveyed.groupby(["route", "candidate_source", "tier", "label"]).size().rename("count").reset_index(),
         out / "surveyed_road_evidence_check.csv")
    save(reviewed_policy_metrics(surveyed), out / "verified_development_policy_metrics.csv")

    # Reuse the existing human review roster and packets. Group only proven
    # proposal redundancy; weak and withheld candidates remain available.
    roster = review.roster()
    development_ids = roster.loc[roster.review_lane.eq("surveyed_development"), "candidate_id"]
    probe_paths = [ROOT / batch["probes"] for batch in review.config()["review"]["development_batches"]]
    probes = gpd.GeoDataFrame(pd.concat([gpd.read_parquet(p).to_crs(32618) for p in probe_paths]), crs=32618)
    acquisition = prep_evidence(probes.loc[probes.candidate_id.isin(development_ids)], dev_roads, DEV_GEN,
                                CORRIDORS.parent/"physical_crossing_events.parquet")
    detail_columns = ["candidate_id", "topology_identity", "tier", "reason"]
    acquisition = pd.concat([acquisition.reindex(columns=detail_columns), u[detail_columns]], ignore_index=True)
    roster = roster.merge(acquisition, on="candidate_id", how="left", validate="1:1")
    roster["representative"] = roster.candidate_id
    have_id = roster.topology_identity.notna()
    roster.loc[have_id,"representative"] = roster.loc[have_id].groupby(
        "topology_identity", sort=False).candidate_id.transform("first")
    roster["field_action"] = np.where(roster.candidate_id.eq(roster.representative),
                                      "inspect both sides and record crossing identity or uncertainty",
                                      "review together with the shared-topology representative")
    save(roster, out / "existing_review_priorities.csv")
    assert len(ceiling) == 37
    assert all(digest(ROOT / p) == h for p, h in hashes.items())
    metadata.update(protected_sha256=hashes, union_ceiling=len(ceiling), union_recommendations=len(u),
                    models_trained=False, independent_corridors=review.config()["review"]["reserved_independent_routes"])
    (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    main(p.parse_args().out)
