"""Regression checks on the recovery evidence, not on historical model accuracy."""

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/experiments/region8_data_readiness"


def test_record_identity_is_preserved_without_claiming_physical_identity():
    rows = pd.read_csv(OUT / "record_site_crosswalk.csv")
    groups = pd.read_csv(OUT / "duplicate_coordinate_groups.csv")
    assert len(rows) == 3028 and rows.source_row_id.is_unique
    assert rows.record_identity.is_unique
    assert rows.physical_crossing_identity.str.startswith("unresolved:").all()
    counts = rows.groupby("coordinate_group_id").size()
    repeated = counts[counts.gt(1)]
    assert repeated.sum() == 1072 and len(repeated) == 353
    assert groups.set_index("coordinate_group_id").records.to_dict() == repeated.to_dict()
    assert groups.confirmed_classification.eq("unresolved").all()
    # A missing ID must not be turned into evidence for another physical crossing.
    ambiguous = groups[groups.source_rows.eq("271,2986")].iloc[0]
    assert ambiguous.records == 2 and ambiguous.distinct_current_ids == 1


def test_coverage_denominators_and_capacity_conflicts_are_separate():
    rows = pd.read_csv(OUT / "candidate_coverage_gaps.csv")
    totals = pd.read_csv(OUT / "coverage_gap_summary.csv").set_index("primary_gap")
    assert len(rows) == 3028 and rows.source_row_id.is_unique
    assert totals.records.sum() == 3028
    assert totals.records.to_dict() == rows.primary_gap.value_counts().to_dict()
    matched = rows[rows.primary_gap.eq("matched_saved_population")]
    assert len(matched) == 274
    assert matched.regional_physical_matched_id.is_unique
    assert matched.regional_physical_matched_distance_m.le(20).all()
    eligible = rows[
        rows.dem10_available
        & rows.road_association_20m
        & rows.saved_query_status.eq("success")
        & ~rows.duplicate_xy
    ]
    assert len(eligible) == 614
    assert eligible.primary_gap.value_counts().to_dict() == {
        "matched_saved_population": 274,
        "one_to_one_capacity_conflict": 6,
        "no_saved_physical_candidate_within20m_in_covered_cell": 334,
    }
    conflicts = eligible[eligible.primary_gap.eq("one_to_one_capacity_conflict")]
    assert conflicts.regional_physical_nearest_m.le(20).all()
    assert not conflicts.regional_physical_one_to_one.any()


def test_conflicts_are_not_automatically_relabelled():
    conflicts = pd.read_csv(OUT / "negative_label_conflicts.csv")
    assert len(conflicts) == 3 and conflicts.candidate_id.is_unique
    assert conflicts.official_source_row.nunique() == 2
    assert conflicts.within20m.sum() == 1
    assert not conflicts.official_marker_inside_interval.any()
    assert conflicts.disposition.str.contains("no_relabel").all()
    ny28 = conflicts[conflicts.route.eq("NY28")]
    assert ny28.candidate_nearest_endpoint_chainage_m.gt(300).all()
    ny214 = conflicts[conflicts.route.eq("NY214")].iloc[0]
    assert abs(ny214.candidate_nearest_endpoint_chainage_m - 5) < 1e-5


def test_route_inference_does_not_certify_new_labels_or_independence():
    prospective = pd.read_csv(OUT / "prospective_positive_recovery.csv")
    prior = pd.read_csv(
        ROOT
        / "reports/experiments/region8_provenance_audit_20261102/prospective_positive_manifest.csv"
    )
    assert set(prospective.source_row_id) == set(
        prior.loc[prior.additional_to_rf_direct, "source_row_id"]
    )
    assert len(prospective) == 29
    assert prospective.authoritative_within20m.sum() == 1
    assert prospective.loc[prospective.authoritative_within20m, "source_row_id"].tolist() == [2970]
    assert not prospective.verified_route_identity.any()
    assert not prospective.new_verified_positive.any()
    corridors = pd.read_csv(OUT / "available_surveyed_corridors.csv")
    assert set(corridors.route) == {"NY28", "NY214"}
    assert not corridors.independent_validation.any() and not corridors.new_corridor.any()
    summary = json.loads((OUT / "SUMMARY.json").read_text())
    assert summary["additional_verified_positives"] == 0
    assert summary["additional_verified_negatives"] == 0
    assert summary["independent_corridors_certified"] == 0
    assert summary["training_performed"] is False


def test_source_and_frozen_checkpoint_hashes_still_match():
    inputs = json.loads((OUT / "INPUT_HASHES.json").read_text())
    for relative, expected in inputs.items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected, relative
    integrity = json.loads((OUT / "SOURCE_INTEGRITY.json").read_text())
    for field, relative in {
        "model_sha256": "models/flow_c_frozen_v1.joblib",
        "v7_sha256": "reports/experiments/v7_physical_crossings_final_20261020/ranked_v7_frozen_rf.parquet",
        "script_sha256": "scripts/audit_region8_data_readiness.py",
    }.items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == integrity[field]
