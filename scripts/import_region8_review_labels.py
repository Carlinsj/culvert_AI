#!/usr/bin/env python3
"""Validate reviewer decisions and emit a training-label manifest without model edits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from culvert_ai.review_labels import validate_review  # noqa: E402
from culvert_ai.v11.common import atomic_json, sha  # noqa: E402

DEFAULT_REPORT = ROOT / "reports/experiments/region8_candidate_review"


def load_reviews(path: Path) -> list[dict]:
    if path.suffix.casefold() == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return pd.read_csv(path, keep_default_na=False).to_dict("records")


def import_anchor_observations(output, approvals, report=None):
    """Admit only explicitly approved versions from the authorized review ledger."""
    from culvert_ai.anchor_review import validate_anchor_observation
    from staging.anchor_acquisition_service import REPORT, config, latest, roster

    report = report or REPORT
    spec = config()
    candidates = roster(report).set_index("candidate_id", drop=False)
    events = latest(report)
    rows, seen_crossings = [], set()
    for approval in approvals:
        cid, sep, revision = approval.rpartition(":")
        if not sep or not revision.isdigit() or cid not in candidates.index:
            raise ValueError("Use --approve CANDIDATE_ID:EVENT_SEQUENCE from the authorized review ledger")
        event = events.get(cid)
        if not event or not event.get("authorized_observation") or event["event_sequence"] != int(revision):
            raise ValueError(f"Missing or superseded authorized observation: {approval}")
        row = validate_anchor_observation(event, candidates.loc[cid].to_dict(), spec["review"])
        if not row["pending_import_approval"]:
            raise ValueError(f"Review is diagnostic or uncertain and cannot be admitted: {cid}")
        crossing = row["physical_crossing_identity"].strip().casefold()
        prior = {(r["route"], r["physical_crossing_identity"].strip().casefold()) for r in rows
                 if r["physical_crossing_identity"]}
        if cid in seen_crossings or (crossing and (row["route"], crossing) in prior):
            raise ValueError("Duplicate approved candidate or crossing; approve one representation")
        seen_crossings.add(cid)
        rows.append({**row, "event_sequence": int(revision), "training_label": row["observed_label"],
                     "label_eligible": True, "pending_import_approval": False,
                     "canonical_road": row["route"], "approval_status": "operator_approved"})
    columns = ["candidate_id", "event_sequence", "training_label", "label_eligible", "canonical_road", "segment_id"]
    frame = pd.DataFrame(rows).sort_values("candidate_id") if rows else pd.DataFrame(columns=columns)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "reviewed_label_manifest.csv"
    # An approval batch is a complete allowlist. No implicit current or future admissions.
    if not approvals and path.exists() and not pd.read_csv(path).empty:
        raise ValueError("Existing approved manifest preserved; provide the complete approval list to replace it")
    frame.to_csv(path, index=False)
    frame.to_parquet(output / "reviewed_label_manifest.parquet", index=False)
    future = spec["future_experiment"]
    checks = {
        "distinct_anchor_positives": (int(frame.training_label.eq(1).sum()), future["minimum_distinct_verified_anchor_positives"]),
        "distinct_anchor_negatives": (int(frame.training_label.eq(0).sum()), future["minimum_distinct_verified_anchor_negatives"]),
        "labeled_development_intervals": (frame.segment_id.nunique(), future["minimum_labeled_development_intervals"]),
        "labeled_development_roads": (frame.canonical_road.nunique(), future["minimum_labeled_development_roads"]),
        "registered_independent_roads": (len(set(spec["review"]["reserved_independent_routes"])), future["minimum_reserved_independent_roads"]),
    }
    summary = {
        "approved_training_positives": checks["distinct_anchor_positives"][0],
        "approved_training_negatives": checks["distinct_anchor_negatives"][0],
        "observations_in_ledger": len(events), "models_modified": False,
        "training_manifest_sha256": sha(path),
        "collection_gates": {k: {"actual": n, "required": required, "met": n >= required}
                             for k, (n, required) in checks.items()},
        "experiment_enabled": future["enabled"],
        "required_before_fit": ["review approval identity and overlapping sites across generators",
                                "verify common measured features and post-purge per-class fold support",
                                "confirm independent corridor completeness and historical non-exposure"],
    }
    atomic_json(output / "IMPORT_SUMMARY.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--reviews", type=Path)
    source.add_argument("--anchor-acquisition", action="store_true")
    parser.add_argument("--approve", action="append", default=[], metavar="CANDIDATE_ID:EVENT_SEQUENCE")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.anchor_acquisition:
        from staging.anchor_acquisition_service import REPORT
        print(json.dumps(import_anchor_observations(args.output or REPORT / "reviewed_labels", args.approve), indent=2))
        return
    if args.approve:
        parser.error("--approve requires --anchor-acquisition")

    queue = pd.read_csv(DEFAULT_REPORT / "unlabeled_review_queue.csv").set_index("candidate_id")
    from staging.anchor_acquisition_service import registered

    reviews = load_reviews(args.reviews)
    if not reviews:
        raise ValueError("No review decisions supplied")
    normalized = []
    seen = set()
    for payload in reviews:
        candidate_id = str(payload.get("candidate_id", ""))
        if registered(candidate_id):
            raise ValueError(f"Acquisition site requires an authorized observation and explicit anchor approval: {candidate_id}")
        if candidate_id not in queue.index:
            raise ValueError(f"Unknown or non-reviewable candidate: {candidate_id}")
        if candidate_id in seen:
            raise ValueError(f"Duplicate review in import: {candidate_id}")
        seen.add(candidate_id)
        candidate = {"candidate_id": candidate_id, **queue.loc[candidate_id].to_dict()}
        normalized.append(validate_review(payload, candidate))

    output = args.output or DEFAULT_REPORT / "reviewed_labels"
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(normalized).sort_values("candidate_id")
    frame.to_csv(output / "reviewed_label_manifest.csv", index=False)
    frame.to_parquet(output / "reviewed_label_manifest.parquet", index=False)
    summary = {
        "reviews_imported": len(frame),
        "new_verified_positives": int((frame.training_label == 1).sum()),
        "new_verified_negatives": int((frame.training_label == 0).sum()),
        "unresolved_or_excluded": int((~frame.label_eligible).sum()),
        "remaining_unreviewed": int(len(queue) - len(frame)),
        "training_manifest_sha256": sha(output / "reviewed_label_manifest.csv"),
        "models_modified": False,
    }
    atomic_json(output / "IMPORT_SUMMARY.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
