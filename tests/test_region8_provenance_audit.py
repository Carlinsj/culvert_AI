import json
from pathlib import Path

import pandas as pd

from scripts.audit_region8_provenance import culvert_key, identifier


def test_source_id_normalization_preserves_non_numeric_identifiers():
    assert identifier("null") == ""
    assert identifier(None) == ""
    assert culvert_key("SC150100") == "150100"
    assert culvert_key(150100.0) == "150100"
    assert culvert_key("SCHOOL") == "SCHOOL"


def test_audit_conserves_rows_and_uses_one_to_one_candidate_ids():
    root = Path(__file__).resolve().parents[1]
    out = root / "reports/experiments/region8_provenance_audit_20261102"
    audit = pd.read_csv(out / "all_3028_record_audit.csv")
    manifest = pd.read_csv(out / "prospective_positive_manifest.csv")
    pairs = pd.read_csv(out / "regional_physical_matches.csv")
    assert len(audit) == 3028 and audit.source_row_id.is_unique
    assert manifest.regional_physical_matched_id.is_unique
    joined = manifest.merge(pairs, left_on="source_row_id", right_on="source_excel_row")
    assert len(joined) == len(manifest)
    assert (joined.regional_physical_matched_id == joined.candidate_id).all()
    assert joined.distance_m.le(20).all()
    assert audit.additional_compatible_rf.sum() == 29
    summary = json.loads((out / "SUMMARY.json").read_text())
    assert summary["training_permitted"] is False
    assert summary["independent_records_certified"] == 0
