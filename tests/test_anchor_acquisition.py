import json

import pandas as pd
import pytest

from scripts.import_region8_review_labels import import_anchor_observations
from staging import anchor_acquisition_service as svc


@pytest.fixture
def review_setup(tmp_path, monkeypatch):
    rows = [
        dict(candidate_id="a", physical_site_id="a", review_lane="surveyed_development",
             coverage_status="confirmed_complete", survey_completeness_key="segment | field report",
             paired_imagery=True, route="NY214", segment_id="segment", generator_type="saved_internal_road_probe"),
        dict(candidate_id="b", physical_site_id="b", review_lane="route209_diagnostic",
             coverage_status="not_documented_complete", paired_imagery=False, route="US209",
             segment_id="us209", generator_type="route209_road_search_anchor"),
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "review_queue.csv", index=False)
    token = "test-secret-for-authorized-reviewer-only"
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps({"Reviewer A": token}))
    monkeypatch.setenv("CULVERT_ANCHOR_REVIEWERS_FILE", str(registry))
    return tmp_path, f"Bearer {token}"


def observation(cid="a", **changes):
    return dict(candidate_id=cid, review_decision="verified_culvert", evidence_type="field_observation",
                evidence_reference="field notes #44", reviewer="Reviewer A",
                reviewed_at_utc="2026-11-29T00:00:00Z", physical_crossing_identity="structure-01") | changes


def test_authentication_and_human_observation_are_separate_from_approval(review_setup):
    report, token = review_setup
    with pytest.raises(PermissionError):
        svc.save_review(observation(), "Bearer invalid", report)
    assert not svc.events(report)
    submitted = svc.save_review(observation(), token, report)
    assert submitted["pending_import_approval"] and submitted["training_label"] is None
    assert "Bearer" not in (report / "review_events.jsonl").read_text()
    assert svc.counts(report)["approved_training_positives"] == 0
    output = report / "reviewed_labels"
    first = import_anchor_observations(output, ["a:1"], report)
    assert first["approved_training_positives"] == 1
    assert not first["experiment_enabled"]
    assert svc.counts(report)["approved_training_positives"] == 1
    svc.save_review(observation(review_decision="uncertain"), token, report)
    assert svc.counts(report)["approved_training_positives"] == 0
    with pytest.raises(ValueError, match="superseded"):
        import_anchor_observations(output, ["a:1"], report)
    with pytest.raises(ValueError, match="diagnostic or uncertain"):
        import_anchor_observations(output, ["a:2"], report)


def test_negative_requires_exact_complete_interval_and_both_sides(review_setup):
    report, token = review_setup
    no_culvert = dict(review_decision="verified_non_culvert", evidence_type="complete_field_survey")
    checked = dict(both_sides_checked="yes", review_notes="Both shoulders checked; ditch runs parallel.")
    with pytest.raises(ValueError, match="exact documented complete interval"):
        svc.save_review(observation(**no_culvert, **checked, survey_completeness_reference="some report"), token, report)
    with pytest.raises(ValueError, match="both sides"):
        svc.save_review(observation(**no_culvert, survey_completeness_reference="segment | field report"), token, report)
    with pytest.raises(ValueError, match="exact documented complete interval"):
        svc.save_review(observation("b", **no_culvert, **checked, survey_completeness_reference="segment | field report"), token, report)
    svc.save_review(observation(**no_culvert, **checked, survey_completeness_reference="segment | field report"), token, report)
    count = import_anchor_observations(report / "reviewed_labels", ["a:1"], report)
    assert count["approved_training_negatives"] == 1


def test_route209_and_registered_independent_roads_cannot_enter_acquisition_training(review_setup, monkeypatch):
    report, token = review_setup
    row = svc.save_review(observation("b"), token, report)
    assert row["observed_label"] == 1 and not row["pending_import_approval"]
    with pytest.raises(ValueError, match="diagnostic or uncertain"):
        import_anchor_observations(report / "reviewed_labels", ["b:1"], report)
    spec = svc.config()
    spec["review"]["reserved_independent_routes"] = ["NY214"]
    monkeypatch.setattr(svc, "config", lambda: spec)
    with pytest.raises(ValueError, match="reserved for independent"):
        svc.save_review(observation("a"), token, report)
