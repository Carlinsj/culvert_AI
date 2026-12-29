#!/usr/bin/env python3
"""Verify frozen inputs, image cache, saved V10 artifacts and candidate geometry."""

# ruff: noqa: E402
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import geopandas as gpd
import pandas as pd
from culvert_ai.imagery import digest, save_json
from scripts.train_aerial_classifier_v10 import OUTPUT, CACHE, V7


def verify(seal=False):
    protected = json.loads(
        (
            ROOT
            / "reports/experiments/v7_frozen_validation_checkpoint_20261031/ARTIFACT_MANIFEST.json"
        ).read_text()
    )["artifacts"]
    for item in protected.values():
        assert digest(ROOT / item["path"]) == item["sha256"], item["path"]
    for path, expected in json.loads((OUTPUT / "INPUT_HASHES.json").read_text()).items():
        assert digest(Path(path)) == expected, path
    patch_manifest = pd.read_csv(CACHE / "patch_manifest.csv")
    for row in patch_manifest.itertuples():
        assert digest(Path(row.path)) == row.sha256, row.path
    sources = json.loads((CACHE / "source_manifest.json").read_text())
    for item in sources.values():
        raster = item["raster"]
        assert digest(Path(raster["path"])) == raster["sha256"], raster["path"]
    for path, expected in json.loads((OUTPUT / "INTEGRITY.json").read_text())["artifacts"].items():
        assert digest(OUTPUT / path) == expected, path
    original = gpd.read_parquet(V7).set_index("candidate_id")
    ranked = (
        gpd.read_parquet(OUTPUT / "ranked_v10_oof.parquet")
        .set_index("candidate_id")
        .loc[original.index]
    )
    assert len(ranked) == 142 and ranked.geometry.equals(original.geometry)
    artifact_hashes = {
        str(p.relative_to(ROOT)): digest(p)
        for p in OUTPUT.iterdir()
        if p.is_file() and p.name != "FINAL_INTEGRITY.json"
    }
    code_paths = [
        "src/culvert_ai/aerial_classifier.py",
        "scripts/train_aerial_classifier_v10.py",
        "scripts/predict_aerial_classifier_v10.py",
        "scripts/report_aerial_classifier_v10.py",
        "scripts/smoke_aerial_classifier_v10.py",
        "scripts/verify_aerial_classifier_v10.py",
        "staging/aerial_service.py",
        "staging/aerial_v7_adapter.py",
        "staging/feature_web/aerial.js",
        "tests/test_aerial_classifier_v10.py",
        "scripts/test_aerial_web.mjs",
        "scripts/serve_feature_staging.py",
        "staging/comparison_service.py",
        "staging/feature_web/app.js",
        "staging/feature_web/comparison.js",
        "staging/feature_web/comparison.css",
        "staging/feature_web/index.html",
    ]
    code_hashes = {p: digest(ROOT / p) for p in code_paths}
    result = dict(
        passed=True,
        frozen_artifacts_verified=len(protected),
        patches_verified=len(patch_manifest),
        original_sources_verified=len(sources),
        original_training_inputs_unchanged=True,
        original_v7_candidate_coordinates_unchanged=True,
        training_artifacts_unchanged=True,
        artifacts=artifact_hashes,
        code=code_hashes,
    )
    if seal:
        save_json(OUTPUT / "FINAL_INTEGRITY.json", result)
    elif (OUTPUT / "FINAL_INTEGRITY.json").exists():
        sealed = json.loads((OUTPUT / "FINAL_INTEGRITY.json").read_text())
        for path, expected in {**sealed["artifacts"], **sealed["code"]}.items():
            assert digest(ROOT / path) == expected, path
    print(json.dumps({k: v for k, v in result.items() if k not in ["artifacts", "code"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seal",
        action="store_true",
        help="Seal the completed experimental package after reviewing changes",
    )
    verify(parser.parse_args().seal)
