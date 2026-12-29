#!/usr/bin/env python3
"""Run a geometry-only smoke test while rejecting known inventory/label file reads."""

# ruff: noqa: E402
import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import geopandas as gpd
import pandas as pd
from scripts.predict_aerial_classifier_v10 import run, CHECKPOINT


def smoke(segments, output, checkpoint=CHECKPOINT):
    reads = []

    def guarded(original):
        def wrapped(path, *args, **kwargs):
            name = str(path)
            if any(
                term in Path(name).name.lower()
                for term in [
                    "inventory",
                    "experimental_suppression_scores",
                    "negative_label_conflicts",
                    "training_manifest",
                    "candidate_rankings",
                ]
            ):
                raise AssertionError("Inference tried to load evaluation/label data: " + name)
            reads.append(name)
            return original(path, *args, **kwargs)

        return wrapped

    with (
        patch.object(pd, "read_parquet", guarded(pd.read_parquet)),
        patch.object(gpd, "read_parquet", guarded(gpd.read_parquet)),
        patch.object(pd, "read_csv", guarded(pd.read_csv)),
        patch.object(gpd, "read_file", guarded(gpd.read_file)),
    ):
        result = run(output, segments=segments, checkpoint=checkpoint)
    evidence = {
        "passed": True,
        "prediction_sites": len(result),
        "inventory_or_label_file_reads": 0,
        "observed_vector_and_table_reads": reads,
    }
    (output / "INVENTORY_READ_GUARD.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    print(json.dumps(smoke(args.segments, args.output, args.checkpoint), indent=2))
