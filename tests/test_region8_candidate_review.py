import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from culvert_ai.review_labels import validate_review
from staging import region8_review_service as service

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/experiments/region8_candidate_review"


def test_review_artifacts_cover_every_unresolved_site():
    summary = json.loads((REPORT / "review_summary.json").read_text())
    queue = pd.read_csv(REPORT / "unlabeled_review_queue.csv")
    assert summary["candidate_sites"] == 444
    assert summary["unlabeled_review_queue"] == 327
    assert summary["newly_verified_by_automation"] == 0
    assert len(queue) == 327 and queue.candidate_id.is_unique
    assert queue.review_priority.tolist() == list(range(1, 328))
    assert queue.review_class.isin(
        {
            "probable_culvert_requiring_review",
            "physically_plausible_unlabeled",
            "invalid_or_poorly_localized_candidate",
            "duplicate_or_uncertain_physical_crossing",
        }
    ).all()


def test_priority_packets_include_all_required_previews():
    queue = pd.read_csv(REPORT / "unlabeled_review_queue.csv").head(75)
    for candidate_id in queue.candidate_id:
        directory = REPORT / "site_packages" / candidate_id
        packet = json.loads((directory / "review_packet.json").read_text())
        assert packet["candidate"]["candidate_id"] == candidate_id
        assert (directory / "imagery_30m.png").stat().st_size > 100
        assert (directory / "imagery_100m.png").stat().st_size > 100
        assert (directory / "terrain_drainage_150m.png").stat().st_size > 100


def test_label_validation_requires_positive_identity_and_complete_negative_survey():
    candidate = {
        "candidate_id": "site-1",
        "physical_site_id": "physical-1",
        "independent_validation_status": "not_certified_independent",
    }
    base = {
        "candidate_id": "site-1",
        "evidence_reference": "record-plan-7",
        "reviewer": "authorized reviewer",
        "reviewed_at_utc": "2026-11-16T14:30:00-05:00",
    }
    positive = validate_review(
        {
            **base,
            "review_decision": "verified_culvert",
            "evidence_type": "record_plan",
            "culvert_presence": "present",
            "observed_latitude": "42.1",
            "observed_longitude": "-74.2",
            "location_accuracy_m": "3.5",
            "physical_crossing_identity": "single crossing",
        },
        candidate,
    )
    assert positive["label_eligible"] and positive["training_label"] == 1
    assert positive["culvert_presence"] == "present"
    assert positive["physical_crossing_identity"] == "single crossing"
    with pytest.raises(ValueError, match="survey_completeness_reference"):
        validate_review(
            {
                **base,
                "review_decision": "verified_non_culvert",
                "evidence_type": "complete_field_survey",
            },
            candidate,
        )
    uncertain = validate_review(
        {**base, "review_decision": "uncertain", "evidence_type": "insufficient_evidence"},
        candidate,
    )
    assert not uncertain["label_eligible"] and uncertain["training_label"] is None


def test_local_review_service_records_provenance_without_model_edits(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "EVENTS", tmp_path / "events.jsonl")
    candidate = service._queue().iloc[0]
    result = service.save_review(
        {
            "candidate_id": candidate.candidate_id,
            "review_decision": "uncertain",
            "evidence_type": "insufficient_evidence",
            "evidence_reference": "desk-review-1",
            "reviewer": "test reviewer",
            "reviewed_at_utc": "2026-11-16T20:00:00Z",
            "review_notes": "Needs field confirmation",
        }
    )
    assert result["event_sequence"] == 1
    saved = json.loads(service.EVENTS.read_text())
    assert saved["review_provenance"] == "authorized_human_review"
    assert not saved["label_eligible"]


def test_review_importer_writes_a_separate_validated_manifest(tmp_path):
    candidate = pd.read_csv(REPORT / "unlabeled_review_queue.csv").iloc[0]
    reviews = tmp_path / "reviews.csv"
    pd.DataFrame(
        [
            {
                "candidate_id": candidate.candidate_id,
                "review_decision": "uncertain",
                "evidence_type": "insufficient_evidence",
                "evidence_reference": "desk-review-2",
                "reviewer": "test reviewer",
                "reviewed_at_utc": "2026-11-16T20:30:00Z",
                "survey_completeness_reference": "",
                "review_notes": "Field visit required",
            }
        ]
    ).to_csv(reviews, index=False)
    output = tmp_path / "imported"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/import_region8_review_labels.py"),
            "--reviews",
            str(reviews),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads((output / "IMPORT_SUMMARY.json").read_text())
    assert summary["reviews_imported"] == 1
    assert summary["new_verified_positives"] == 0
    assert summary["new_verified_negatives"] == 0
    assert "models_modified" in result.stdout
