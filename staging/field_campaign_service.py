"""Read-only staging view of the sealed Region 8 field campaign."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from staging.region8_review_service import _events

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/experiments/region8_field_campaign"


def campaign() -> dict:
    summary = json.loads((REPORT / "CAMPAIGN_SUMMARY.json").read_text())
    sites = pd.read_csv(REPORT / "selected_field_sites.csv").replace({float("nan"): None})
    corridors = pd.read_csv(REPORT / "corridor_survey_plan.csv").replace({float("nan"): None})
    latest = {event["candidate_id"]: event for event in _events()}
    rows = sites.to_dict("records")
    for row in rows:
        row["current_review"] = latest.get(row["candidate_id"])
    return {
        "summary": summary,
        "sites": rows,
        "corridors": corridors.to_dict("records"),
        "notice": "Field selection is an evidence-collection plan, not model output or ground truth.",
    }
