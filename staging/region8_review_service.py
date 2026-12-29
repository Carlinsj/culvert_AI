"""Local-only evidence review service for the expanded Region 8 candidate queue."""

from __future__ import annotations

import csv
import io
import json
import os
import threading
from functools import lru_cache
from pathlib import Path

import pandas as pd

from culvert_ai.review_labels import validate_review

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/experiments/region8_candidate_review"
EVENTS = REPORT / "review_events.jsonl"
LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _queue() -> pd.DataFrame:
    return pd.read_csv(REPORT / "unlabeled_review_queue.csv")


def _events() -> list[dict]:
    if not EVENTS.exists():
        return []
    events = []
    for line in EVENTS.read_text().splitlines():
        if line.strip():
            events.append(json.loads(line))
    return events


def summary() -> dict:
    payload = json.loads((REPORT / "review_summary.json").read_text())
    events = _events()
    latest = {event["candidate_id"]: event for event in events}
    payload["review_events"] = len(events)
    payload["sites_reviewed"] = len(latest)
    payload["current_decisions"] = {
        str(key): int(value)
        for key, value in pd.Series(
            [event["review_decision"] for event in latest.values()], dtype="object"
        )
        .value_counts()
        .items()
    }
    verified = {"verified_culvert", "verified_non_culvert"}
    resolved = verified | {"invalid_candidate", "duplicate_crossing"}
    payload["newly_verified_after_human_review"] = sum(
        event["review_decision"] in verified for event in latest.values()
    )
    payload["remaining_unresolved"] = payload["unlabeled_review_queue"] - sum(
        event["review_decision"] in resolved for event in latest.values()
    )
    return payload


def queue(limit=75, offset=0, review_class="ALL") -> dict:
    frame = _queue()
    if review_class != "ALL":
        frame = frame.loc[frame.review_class.eq(review_class)]
    frame = frame.iloc[max(0, offset) : max(0, offset) + min(max(1, limit), 327)]
    latest = {event["candidate_id"]: event for event in _events()}
    rows = frame.replace({float("nan"): None}).to_dict("records")
    for row in rows:
        row["current_review"] = latest.get(row["candidate_id"])
    return {"total": len(_queue()), "returned": len(rows), "sites": rows}


def site(candidate_id: str) -> dict:
    candidate_id = str(candidate_id)
    row = _queue().loc[_queue().candidate_id.eq(candidate_id)]
    if row.empty:
        raise ValueError("Unknown review candidate")
    packet = REPORT / "site_packages" / candidate_id / "review_packet.json"
    if packet.exists():
        payload = json.loads(packet.read_text())
    else:
        payload = {
            "candidate": row.iloc[0].replace({float("nan"): None}).to_dict(),
            "imagery": {},
            "terrain_and_drainage": {},
            "nearby_official_records": [],
            "nearby_summer_records": [],
        }
    latest = [event for event in _events() if event["candidate_id"] == candidate_id]
    payload["review_history"] = latest
    return payload


def preview(candidate_id: str, kind: str) -> bytes:
    names = {
        "30m": "imagery_30m.png",
        "100m": "imagery_100m.png",
        "terrain": "terrain_drainage_150m.png",
    }
    if kind not in names:
        raise ValueError("Choose 30m, 100m, or terrain preview")
    path = REPORT / "site_packages" / str(candidate_id) / names[kind]
    if not path.is_file():
        raise FileNotFoundError("Preview is not prepared for this backlog site")
    return path.read_bytes()


def save_review(payload: dict) -> dict:
    candidate_id = str(payload.get("candidate_id", ""))
    from staging.anchor_acquisition_service import registered

    if registered(candidate_id):
        raise ValueError("Use Road-search anchor acquisition to review this site")
    row = _queue().loc[_queue().candidate_id.eq(candidate_id)]
    if row.empty:
        raise ValueError("Unknown review candidate")
    normalized = validate_review(payload, row.iloc[0].to_dict())
    with LOCK:
        normalized["event_sequence"] = len(_events()) + 1
        serialized = json.dumps(normalized, sort_keys=True, allow_nan=False) + "\n"
        EVENTS.parent.mkdir(parents=True, exist_ok=True)
        with EVENTS.open("a") as stream:
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
    return normalized


def export_reviews(kind: str) -> bytes:
    events = _events()
    if kind == "jsonl":
        return "".join(json.dumps(event, sort_keys=True) + "\n" for event in events).encode()
    if kind != "csv":
        raise ValueError("Choose csv or jsonl")
    if not events:
        return b"candidate_id,review_decision,evidence_type,evidence_reference,reviewer,reviewed_at_utc,survey_completeness_reference,review_notes\n"
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(events[0]))
    writer.writeheader()
    writer.writerows(events)
    return output.getvalue().encode()
