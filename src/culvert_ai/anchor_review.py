"""Review rules for acquisition-only observations on saved anchor candidates."""
import hmac
import json
import os
from pathlib import Path

from culvert_ai.review_labels import validate_review


def authenticate_reviewer(reviewer, authorization):
    """Opt-in local credential registry outside tracked application assets."""
    path = os.environ.get("CULVERT_ANCHOR_REVIEWERS_FILE")
    if not path:
        raise PermissionError("Anchor review submissions are disabled until a reviewer registry is configured")
    try:
        registry = json.loads(Path(path).read_text())
        expected = registry.get(str(reviewer).strip())
    except (OSError, ValueError, AttributeError) as error:
        raise PermissionError("Reviewer registry is unavailable") from error
    prefix = "Bearer "
    if not isinstance(expected, str) or len(expected) < 32 or not authorization.startswith(prefix):
        raise PermissionError("A valid reviewer credential is required")
    if not hmac.compare_digest(expected.encode(), authorization[len(prefix):].encode()):
        raise PermissionError("A valid reviewer credential is required")


def validate_anchor_observation(payload, candidate, policy):
    route = candidate["route"]
    if route in policy["reserved_independent_routes"]:
        raise ValueError("This road is reserved for independent evaluation")
    raw = validate_review(payload, candidate)
    decision = raw["review_decision"]
    if decision not in {"verified_culvert", "verified_non_culvert", "uncertain"}:
        raise ValueError("Select a positive, negative, or uncertain observation")
    if decision == "verified_culvert" and not raw["physical_crossing_identity"]:
        raise ValueError("Provide a structure ID or a stable field crossing ID")
    if decision == "verified_non_culvert":
        ref = candidate.get("survey_completeness_key")
        if (candidate.get("coverage_status") != "confirmed_complete" or not ref
                or raw["survey_completeness_reference"] != ref):
            raise ValueError("A negative requires the exact documented complete interval reference from the packet")
        if payload.get("both_sides_checked") not in (True, "yes") or not raw["review_notes"]:
            raise ValueError("Document the inspection of both sides and the basis for ruling out a culvert")
    eligible = (raw["label_eligible"] and candidate["review_lane"] == "surveyed_development"
                and route not in policy["retrospective_routes"])
    raw.update(
        authorized_observation=True, both_sides_checked=payload.get("both_sides_checked") in (True, "yes"),
        review_lane=candidate["review_lane"], route=route, segment_id=candidate["segment_id"],
        generator_type=candidate["generator_type"], observed_label=raw["training_label"],
        pending_import_approval=eligible, training_label=None, label_eligible=False,
    )
    return raw
