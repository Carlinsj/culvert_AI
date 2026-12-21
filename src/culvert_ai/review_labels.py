"""Validation for human-reviewed candidate labels; never edits model artifacts."""

from __future__ import annotations

from datetime import datetime

ALLOWED_DECISIONS = {
    "verified_culvert",
    "verified_non_culvert",
    "uncertain",
    "invalid_candidate",
    "duplicate_crossing",
}
POSITIVE_EVIDENCE = {
    "field_observation",
    "record_plan",
    "official_inventory_identity_resolved",
    "authorized_gis_confirmation",
}
NEGATIVE_EVIDENCE = {"complete_field_survey", "authorized_non_culvert_observation"}


def validate_review(payload: dict, candidate: dict) -> dict:
    """Return a normalized review or raise without promoting uncertain evidence."""
    required = [
        "candidate_id",
        "review_decision",
        "evidence_type",
        "evidence_reference",
        "reviewer",
        "reviewed_at_utc",
    ]
    missing = [name for name in required if not str(payload.get(name, "")).strip()]
    if missing:
        raise ValueError("Missing required review fields: " + ", ".join(missing))
    if str(payload["candidate_id"]) != str(candidate["candidate_id"]):
        raise ValueError("Review candidate does not match the evidence packet")
    decision = str(payload["review_decision"])
    if decision not in ALLOWED_DECISIONS:
        raise ValueError("Unsupported review decision")
    try:
        timestamp = datetime.fromisoformat(str(payload["reviewed_at_utc"]).replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("reviewed_at_utc must be ISO-8601") from error
    if timestamp.tzinfo is None:
        raise ValueError("reviewed_at_utc must include a timezone")
    if candidate.get("independent_validation_status") == "reserved_independent_corridor":
        raise ValueError("Candidate belongs to a sealed independent-validation corridor")

    evidence_type = str(payload["evidence_type"])
    training_label = None
    label_eligible = False
    if decision == "verified_culvert":
        if evidence_type not in POSITIVE_EVIDENCE:
            raise ValueError(
                "Verified culverts require field, record-plan, or authorized identity evidence"
            )
        training_label, label_eligible = 1, True
    elif decision == "verified_non_culvert":
        if evidence_type not in NEGATIVE_EVIDENCE:
            raise ValueError(
                "Verified non-culverts require a complete survey or authorized observation"
            )
        if not str(payload.get("survey_completeness_reference", "")).strip():
            raise ValueError("Verified non-culverts require survey_completeness_reference")
        training_label, label_eligible = 0, True

    observed_latitude = str(payload.get("observed_latitude", "")).strip()
    observed_longitude = str(payload.get("observed_longitude", "")).strip()
    if bool(observed_latitude) != bool(observed_longitude):
        raise ValueError("Observed latitude and longitude must be supplied together")
    if observed_latitude:
        latitude, longitude = float(observed_latitude), float(observed_longitude)
        if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
            raise ValueError("Observed coordinates are outside valid latitude/longitude bounds")
    location_accuracy = str(payload.get("location_accuracy_m", "")).strip()
    if location_accuracy and float(location_accuracy) < 0:
        raise ValueError("location_accuracy_m cannot be negative")

    return {
        "candidate_id": str(payload["candidate_id"]),
        "physical_site_id": str(candidate.get("physical_site_id", "")),
        "review_decision": decision,
        "evidence_type": evidence_type,
        "evidence_reference": str(payload["evidence_reference"]).strip(),
        "reviewer": str(payload["reviewer"]).strip(),
        "reviewed_at_utc": timestamp.isoformat(),
        "survey_completeness_reference": str(
            payload.get("survey_completeness_reference", "")
        ).strip(),
        "review_notes": str(payload.get("review_notes", "")).strip(),
        "culvert_presence": str(payload.get("culvert_presence", "")).strip(),
        "observed_latitude": observed_latitude,
        "observed_longitude": observed_longitude,
        "location_accuracy_m": location_accuracy,
        "physical_crossing_identity": str(
            payload.get("physical_crossing_identity", "")
        ).strip(),
        "training_label": training_label,
        "label_eligible": label_eligible,
        "review_provenance": "authorized_human_review",
        "independent_validation_status": candidate.get(
            "independent_validation_status", "not_certified_independent"
        ),
    }
