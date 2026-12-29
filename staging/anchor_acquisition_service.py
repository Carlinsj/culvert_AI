"""Local Evidence Review lane for acquisition on saved road-search anchors."""
import json
import os
from pathlib import Path
import threading

import pandas as pd

from culvert_ai.anchor_review import authenticate_reviewer, validate_anchor_observation

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/experiments/route209_anchor_acquisition"
CONFIG = ROOT / "configs/route209_anchor_acquisition.json"
LOCK = threading.Lock()


def config():
    return json.loads(CONFIG.read_text())


def roster(report=REPORT):
    frame = pd.read_csv(report / "review_queue.csv").astype(object)
    return frame.where(frame.notna(), None)


def registered(candidate_id):
    return (REPORT / "review_queue.csv").is_file() and candidate_id in set(roster().candidate_id)


def events(report=REPORT):
    path = report / "review_events.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def latest(report=REPORT):
    return {event["candidate_id"]: event for event in events(report)}


def counts(report=REPORT):
    rows, observations = roster(report), latest(report)
    active_ids = set(rows.candidate_id)
    active = [e for cid, e in observations.items() if cid in active_ids]
    approved_path = report / "reviewed_labels/reviewed_label_manifest.csv"
    approved = []
    if approved_path.is_file():
        approved = [r for r in pd.read_csv(approved_path).itertuples()
                    if r.candidate_id in active_ids and r.label_eligible
                    and r.event_sequence == observations.get(r.candidate_id, {}).get("event_sequence")]
    return dict(
        proposed_sites=len(rows), proposed_development=int(rows.review_lane.eq("surveyed_development").sum()),
        proposed_route209_diagnostic=int(rows.review_lane.eq("route209_diagnostic").sum()),
        usable_image_pairs=int(rows.paired_imagery.sum()),
        recorded_observations=len(active), verified_positive_observations=sum(e["observed_label"] == 1 for e in active),
        verified_negative_observations=sum(e["observed_label"] == 0 for e in active),
        uncertain_observations=sum(e["observed_label"] is None for e in active),
        pending_import_approval=sum(e["pending_import_approval"] for e in active) - len(approved),
        approved_training_positives=sum(r.training_label == 1 for r in approved),
        approved_training_negatives=sum(r.training_label == 0 for r in approved),
    )


def queue(report=REPORT):
    rows = roster(report).to_dict("records")
    observations = latest(report)
    for row in rows:
        row["current_review"] = observations.get(row["candidate_id"])
    return {"sites": rows, "summary": counts(report)}


def candidate(candidate_id, report=REPORT):
    frame = roster(report).set_index("candidate_id", drop=False)
    if candidate_id not in frame.index:
        raise ValueError("Unknown acquisition candidate")
    return frame.loc[candidate_id].to_dict()


def site(candidate_id, report=REPORT):
    candidate(candidate_id, report)
    packet = json.loads((report / "site_packages" / candidate_id / "review_packet.json").read_text())
    packet["review_history"] = [e for e in events(report) if e["candidate_id"] == candidate_id]
    return packet


def preview(candidate_id, kind, report=REPORT):
    packet = site(candidate_id, report)
    if kind == "terrain":
        name = "terrain_drainage_150m.png"
    elif kind in ("30m", "100m") and kind in packet["imagery"]:
        name = f"imagery_{kind}.png"
    else:
        raise ValueError("No usable preview of that kind")
    return (report / "site_packages" / candidate_id / name).read_bytes()


def save_review(payload, authorization, report=REPORT):
    authenticate_reviewer(payload.get("reviewer", ""), authorization)
    row = candidate(str(payload.get("candidate_id", "")), report)
    normalized = validate_anchor_observation(payload, row, config()["review"])
    with LOCK:
        normalized["event_sequence"] = len(events(report)) + 1
        with (report / "review_events.jsonl").open("a") as stream:
            stream.write(json.dumps(normalized, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    return normalized
