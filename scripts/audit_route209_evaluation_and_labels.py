"""Reconcile saved RF baselines and recover evidence without fitting or reranking."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from culvert_ai.anchor_review import validate_anchor_observation
from culvert_ai.imagery import digest
from scripts.diagnose_route209_ml import INITIAL, PRECISION, PRIORITY
from scripts.evaluate_route209_generator_precision import DEV_GEN, HYDRO, prep_evidence
from scripts.evaluate_v7_physical_crossings import FROZEN, frozen_scores
from scripts.train_aerial_classifier_v10 import CORRIDORS, TRUTH, build_dataset
from scripts.validate_inventory_heldout_roads import BUNDLED_PYTHON, match_one_to_one
from staging import anchor_acquisition_service as review
from staging import hydrology_service
from staging.anchor_flow import crossing_flow_features
from staging.region8_review_service import _events as region8_events

OUT = ROOT / "reports/experiments/route209_evaluation_anchor_recovery"
EXP = ROOT / "reports/experiments"
DATA = ROOT / "data/route209"
ANCHOR = "previous_experimental_road_search_anchor"
BUDGETS = (50, 100, 150, 200, 250, 300, 500, "all")


def csv(frame, out):
    frame.to_csv(out, index=False, float_format="%.9g")


def baseline_audit(out, union):
    current = gpd.read_parquet(DATA / "scored.parquet").to_crs(32618)
    original = gpd.read_parquet(DATA / "generation/ranked_v7_sites.parquet").to_crs(32618)
    original = original.set_index("candidate_id").loc[current.candidate_id].reset_index()
    assert (current.geometry.reset_index(drop=True) == original.geometry).all()
    v7 = frozen_scores(original)
    np.testing.assert_allclose(v7, current.existing_rf_score, rtol=0, atol=1e-12)
    compatible = hydrology_service.load_model("RF")
    columns = compatible["feature_columns"]
    values = current[columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    with threadpool_limits(limits=2):
        physical = compatible["model"].predict_proba(values.fillna(compatible["medians"]))[:, 1]
    np.testing.assert_allclose(physical, current.score_physical, rtol=0, atol=1e-12)
    public = json.loads((ROOT / "web/data/route209/baseline.geojson").read_text())
    properties = pd.DataFrame([p["properties"] for p in public["features"]]).set_index("candidate_id")
    assert set(properties.index) == set(current.candidate_id) and current.ranking_fallback.all()
    replayed = pd.DataFrame({"candidate_id": current.candidate_id, "flow_c_frozen_v7_score": v7,
                             "compatible_physical_rf_score": physical})
    replayed = replayed.join(properties[["rank_v7", "rank_physical", "rank_v10"]], on="candidate_id")
    csv(replayed, out / "baseline_replayed_scores.csv")
    same_pool_definitions = (
        ("frozen_v7_saved_order", "original_v7", "rank_v7", v7, FROZEN),
        ("compatible_physical_rf_saved_order", "original_physical", "rank_physical", physical,
         hydrology_service.OUT / f"{compatible['contract']['version']}_RF_experimental.joblib"),
        ("v10_whole_request_v7_fallback", "original_v10_fallback", "rank_v10", v7, FROZEN),
    )
    populations, identities = {}, []
    for name, historical, rank, score, model in same_pool_definitions:
        saved = gpd.read_parquet(INITIAL / f"{historical}.parquet").sort_values("original_rank").to_crs(32618)
        order = current.assign(replayed=score).sort_values(["replayed", "candidate_id"], ascending=[False, True])
        assert list(saved.candidate_id) == order.candidate_id.tolist()
        assert list(saved.candidate_id) == properties.sort_values(rank).index.tolist()
        assert (saved.geometry.reset_index(drop=True) == order.geometry.reset_index(drop=True)).all()
        model_hash = digest(model)
        if rank == "rank_physical":
            assert model_hash == public["metadata"]["physical_checkpoint_sha256"]
        populations[name] = saved
        identities.append(dict(baseline=name, candidates=len(saved), input_rank=rank,
                               model_path=str(model.relative_to(ROOT)), model_sha256=model_hash,
                               ordering="saved order replay verified", post_score_filter="none"))
    for name, path in (
        ("experimental750_saved_order", INITIAL / "selected_features.parquet"),
        ("combined629_saved_order", EXP / "route209_ranking_optimization/selected_features.parquet"),
        ("precision628_saved_order", PRECISION / "selected_features.parquet"),
        ("priority628_saved_order", PRIORITY / "selected_features.parquet"),
    ):
        frame = gpd.read_parquet(path).to_crs(32618)
        populations[name] = frame
        identities.append(dict(baseline=name, candidates=len(frame), input_rank=str(path.relative_to(ROOT)),
                               ordering="stored row order", post_score_filter="historical list selection"))
    # Union is intentionally reported only at its full-list ceiling.
    populations["complete_union_ceiling"] = union
    scopes = gpd.read_parquet(DATA / "roads.parquet").to_crs(32618)
    total_km = scopes.geometry.length.sum()/1000
    truth = gpd.read_parquet(INITIAL / "diagnostic_inventory.parquet").to_crs(32618)
    xy = np.c_[truth.geometry.x, truth.geometry.y]
    known = set(truth.inventory_id)
    rows, matches = [], []
    for name, queue in populations.items():
        assert queue.candidate_id.is_unique and set(queue.segment_id).issubset(set(scopes.segment_id))
        for budget in ("all",) if name == "complete_union_ceiling" else BUDGETS:
            part = (queue if budget == "all" else queue.head(budget)).reset_index(drop=True)
            pairs = match_one_to_one(part, xy, 20)
            rows.append(dict(baseline=name, budget=budget, recommendations=len(part), inventory_matches=len(pairs),
                             inventory_records=len(known), recall=len(pairs)/len(known),
                             tolerance_m=20, road_segments=part.segment_id.nunique(), scope_centerline_km=total_km))
            for match in pairs.itertuples():
                matches.append(dict(baseline=name, budget=budget, candidate_id=part.iloc[match.site_row].candidate_id,
                                    inventory_id=truth.iloc[match.real_row].inventory_id, distance_m=match.distance_m))
    a, b = (populations[item] for item in ("frozen_v7_saved_order", "compatible_physical_rf_saved_order"))
    overlap = len(set(a.head(250).candidate_id) & set(b.head(250).candidate_id))
    metrics = pd.DataFrame(rows)
    csv(metrics, out / "baseline_budgets.csv")
    csv(pd.DataFrame(matches), out / "baseline_matching_evidence.csv")
    csv(pd.DataFrame(identities), out / "baseline_order_provenance.csv")
    return {"top250_roster_overlap": overlap, "eligible_baseline_population": len(current),
            "scope_road_segments": len(scopes), "scope_centerline_km": total_km, "ranker_v10_fallback": True}


def field_sources(workbook):
    audit = pd.read_csv(EXP / "region8_provenance_audit_20261102/all_3028_record_audit.csv")
    audit = audit.loc[audit.valid_coordinates].dropna(subset=["longitude", "latitude"])
    official = gpd.GeoDataFrame(audit, geometry=gpd.points_from_xy(audit.longitude, audit.latitude), crs=4326)
    sources = {
        "official": (official.to_crs(32618), "culvert_id"),
        "summer": (gpd.read_parquet(EXP / "summer_inventory_20261016/inventory_coverage.parquet").to_crs(32618), "Culvert ID"),
        "survey_linked_inventory": (gpd.read_parquet(TRUTH).to_crs(32618), "canonical_culvert_id"),
        "field_positive": (gpd.read_file(ROOT / "data/processed/confirmed_field_observations.gpkg").to_crs(32618), "observation_id"),
        "field_negative": (gpd.read_file(ROOT / "data/processed/no_culvert_observations.gpkg").to_crs(32618), "observation_id"),
        "map_observations": (gpd.read_file(ROOT / "data/processed/field_observations.geojson").to_crs(32618), "observation_id"),
    }
    if workbook is not None:
        code = "import pandas as pd, sys; print(pd.read_excel(sys.argv[1]).to_json(orient='records', date_format='iso'))"
        rows = pd.DataFrame(json.loads(subprocess.check_output([str(BUNDLED_PYTHON), "-c", code, str(workbook)])))
        earlier = gpd.read_parquet(ROOT / "data/processed/nysdot/nysdot_small_culverts_r8_2026_07_14.geoparquet")
        shared = rows.merge(earlier[["Small Culvert ID", "x", "y"]], on="Small Culvert ID", suffixes=("", "_old"))
        if int(np.hypot(shared.x-shared.x_old, shared.y-shared.y_old).lt(.01).sum()) < 100:
            raise ValueError("Cannot establish the inventory workbook CRS against the prior authoritative import")
        rows["source_row"] = rows.index+2
        rows = rows.loc[rows.County.eq("ULSTER") & rows.Route.isin(["NY28", "NY214"])].dropna(subset=["x", "y"])
        rows["photo_reference_available"] = rows["Photo URL"].fillna("").str.strip().ne("")
        rows["inspection_date"] = rows["2026 Inspection Date"].combine_first(rows["Previous Inspection Date"])
        rows["source_file"] = workbook.name
        latest = gpd.GeoDataFrame(rows, geometry=gpd.points_from_xy(rows.x,rows.y), crs=26918).to_crs(32618)
        sources["official_november_inspection_export"] = (latest, "Small Culvert ID")
    return sources


def evidence_recovery(probes, corridors, out, workbook):
    """Geographic leads go to the authorized reviewer. Recheck approved revisions."""
    sources = field_sources(workbook)
    sources = {name: (f.loc[f.geometry.notna() & ~f.geometry.is_empty], key) for name, (f, key) in sources.items()}
    active = review.latest()
    manifest = pd.read_csv(review.REPORT / "reviewed_labels/reviewed_label_manifest.csv").set_index("candidate_id")
    policy = review.config()["review"]
    roster = review.roster().set_index("candidate_id", drop=False)
    survey = corridors.set_index("segment_id")
    conflicts = pd.read_csv(EXP / "region8_data_readiness/negative_label_conflicts.csv")
    csv(conflicts, out / "existing_negative_conflicts.csv")
    rows, references = [], []
    for probe in probes.itertuples():
        cid = probe.candidate_id
        interval = survey.loc[probe.segment_id]
        prior = active.get(cid)
        approved = None
        if (prior and prior.get("authorized_observation") and cid in manifest.index
                and prior["event_sequence"] == manifest.at[cid, "event_sequence"]):
            validated = validate_anchor_observation(prior, roster.loc[cid].to_dict(), policy)
            if validated["pending_import_approval"] and manifest.at[cid, "label_eligible"]:
                if validated["observed_label"] != int(manifest.at[cid,"training_label"]):
                    raise ValueError("Approved label differs from current authorized review decision")
                approved = validated["observed_label"]
        row = dict(candidate_id=cid, route=probe.route, segment_id=probe.segment_id,
                   survey_status=interval.coverage_status, survey_document=interval.source_document,
                   start_marker=interval.start_marker, end_marker=interval.end_marker,
                   interval_notes=interval.evidence_note, ledger_observation=bool(prior), approved_label=approved,
                   explicit_interval_absence_report=probe.segment_id == "ny28_276_286",
                   candidate_identity_status="approved" if approved is not None else "unresolved")
        rows.append(row)
        exact_ids = {cid}
        for name, (data, key) in sources.items():
            delta = data.geometry.distance(probe.geometry)
            exact = data.get("candidate_id", pd.Series("", index=data.index)).isin(exact_ids)
            close = delta.le(100)
            row[f"{name}_within20m"] = int(delta.le(20).sum())
            row[f"{name}_exact_candidate_id"] = int(exact.sum())
            for evidence_row in data.loc[close | exact].itertuples():
                record = data.loc[evidence_row.Index]
                references.append(dict(candidate_id=cid, source=name, record_key=str(record[key]),
                                       source_row=record.get("source_excel_row", record.get("source_row_id", record.get("source_row"))),
                                       source_file=record.get("source_file"), distance_m=delta.loc[evidence_row.Index],
                                       exact_candidate_id=bool(exact.loc[evidence_row.Index]),
                                       source_route=record.get("route", record.get("Route")),
                                       reference_marker=record.get("reference_marker", record.get("Reference Marker")),
                                       inspection_date=record.get("inspection_date"),
                                       photo_reference_available=record.get("photo_reference_available"),
                                       ambiguous_road_association=record.get("road_association_ambiguous"),
                                       evidence_class="review_lead"))
        if approved is not None:
            row["review_action"] = "approved revision is ready for the existing importer"
        elif row["explicit_interval_absence_report"]:
            row["review_action"] = "check exact probe location and both shoulders against documented no-find interval"
        elif row.get("official_november_inspection_export_within20m", row["official_within20m"]):
            row["review_action"] = "resolve named inspection asset to this crossing with geolocated outlet/inlet evidence"
        else:
            row["review_action"] = "verify both shoulders on site or request a geolocated inspection record"
    result = pd.DataFrame(rows)
    csv(result, out / "anchor_label_recovery.csv")
    csv(pd.DataFrame(references), out / "anchor_evidence_crosswalk.csv")
    return {"original_approved_positives": 0, "original_approved_negatives": 0,
            "current_approved_positives": int(result.approved_label.eq(1).sum()),
            "current_approved_negatives": int(result.approved_label.eq(0).sum()),
            "unresolved_development_anchors": int(result.approved_label.isna().sum()),
            "legacy_region8_review_events": len(region8_events())}


def flow_audit(union, dev, probes, corridors, out):
    topology = pd.read_csv(EXP / "route209_generator_aware_precision/candidate_physical_evidence.csv")
    anchors = union.loc[union.provenance.eq(ANCHOR)].copy()
    original = union.loc[union.provenance.ne(ANCHOR)].copy()
    measured = gpd.GeoDataFrame(pd.concat([anchors, original, dev, probes], ignore_index=True), crs=32618)
    other = gpd.GeoDataFrame(pd.concat([dev, probes], ignore_index=True), crs=32618)
    resolved = prep_evidence(other, corridors, DEV_GEN, CORRIDORS.parent / "physical_crossing_events.parquet")
    keys = ["candidate_id", "topology_identity", "d8_link_key", "d8_area_m2", "d8_distance_m"]
    evidence = pd.concat([topology.reindex(columns=keys), resolved.reindex(columns=keys)], ignore_index=True)
    raster = crossing_flow_features(measured, evidence, HYDRO)
    legacy = measured[["candidate_id", "flow_accumulation_cells", "upstream_area_m2"]]
    rows = raster.merge(legacy, on="candidate_id", validate="1:1")
    rows["cohort"] = (["route209_anchor"]*len(anchors) + ["route209_original"]*len(original)
                      + ["development_positive" if n==1 else "development_negative" for n in dev.label]
                      + ["development_review_anchor"]*len(probes))
    rows["saved_road_cell_flow_matches"] = np.isclose(rows.road_cell_flow_cells, rows.flow_accumulation_cells)
    rows["saved_road_cell_area_matches"] = np.isclose(rows.road_cell_area_m2, rows.upstream_area_m2)
    csv(rows, out / "corrected_anchor_flow_features.csv")
    summary = rows.groupby("cohort").agg(
        candidates=("candidate_id", "size"), road_cell_median=("road_cell_flow_cells", "median"),
        road_cell_ones=("road_cell_flow_cells", lambda x: int(x.eq(1).sum())),
        valid_channel_measurements=("channel_flow_available", "sum"),
        conditional_channel_median=("channel_flow_cells", "median"),
        stored_flow_present=("flow_accumulation_cells", "count"),
        stored_flow_reproduced=("saved_road_cell_flow_matches", "sum"),
        stored_area_present=("upstream_area_m2", "count"), stored_area_reproduced=("saved_road_cell_area_matches", "sum"),
        local_3x3_median_max_diagnostic=("local_3x3_max_flow_diagnostic", "median"),
    ).reset_index()
    csv(summary, out / "anchor_flow_summary.csv")


def main(out, workbook=None):
    out.mkdir(parents=True, exist_ok=True)
    protected = [
        FROZEN, PRIORITY / "selected_features.parquet", INITIAL / "diagnostic_inventory.parquet",
        PRECISION / "union_features.parquet", ROOT / "web/data/route209/baseline.geojson",
        review.REPORT / "review_queue.csv", review.REPORT / "reviewed_labels/reviewed_label_manifest.csv",
    ]
    hashes = {str(path.relative_to(ROOT)): digest(path) for path in protected}
    union = gpd.read_parquet(PRECISION / "union_features.parquet").to_crs(32618)
    baseline = baseline_audit(out, union)
    policy = review.config()["review"]
    withheld = set(policy["reserved_independent_routes"]) | set(policy["retrospective_routes"])
    development_ids = review.roster().query("review_lane == 'surveyed_development'").candidate_id
    batch = policy["development_batches"]
    corridors = gpd.GeoDataFrame(pd.concat([gpd.read_parquet(ROOT / r["corridors"]).to_crs(32618) for r in batch],
                                         ignore_index=True), crs=32618)
    probes = gpd.GeoDataFrame(pd.concat([gpd.read_parquet(ROOT / r["probes"]).to_crs(32618) for r in batch],
                                      ignore_index=True), crs=32618)
    probes = probes.loc[probes.candidate_id.isin(development_ids) & ~probes.route.isin(withheld)]
    # Preexisting supervised labels and saved Route 209 proposals occupy
    # disjoint lanes. No retrospective outcome is used in feature extraction.
    dev = build_dataset().query("label_eligible")
    dev = dev.loc[~dev.route.isin(withheld)]
    labels = evidence_recovery(probes, corridors, out, workbook)
    flow_audit(union, dev, probes, corridors, out)
    assert all(digest(ROOT / path) == sha for path, sha in hashes.items())
    input_workbook = {"filename": workbook.name, "sha256": digest(workbook)} if workbook else None
    (out / "run.json").write_text(json.dumps(dict(baseline=baseline, labels=labels, protected_sha256=hashes,
                                                inspection_workbook=input_workbook,
                                                trained_models=0, reserved_independent_roads=sorted(withheld-{"US209"})),
                                            indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--inspection-workbook", type=Path, default=DATA / "anchor_evidence_inputs/Small Culverts R8 as of 2026.11.24.xlsx")
    args = parser.parse_args()
    main(args.out, args.inspection_workbook if args.inspection_workbook.is_file() else None)
