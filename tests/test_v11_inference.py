"""Local GIS/inference regressions; all V11 weights used here are synthetic smoke only."""

from pathlib import Path
import json
import geopandas as gpd
import pandas as pd
import pytest
from scripts.predict_aerial_classifier_v10 import run
from scripts.train_aerial_classifier_v10 import build_dataset, CACHE
from culvert_ai.v11.inference import predict

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "reports/experiments/v11_ood_preparation/synthetic_smoke/output/weights.pt"


def test_missing_imagery_uses_v7_and_no_artificial_scores(tmp_path):
    sites = build_dataset().head(2)
    manifest = pd.read_csv(CACHE / "patch_manifest.csv").iloc[:0]
    result = predict(sites, manifest, CHECKPOINT)
    assert result.ranking_fallback.all() and result.combined_score.isna().all()
    assert result.experimental_rank.equals(result.original_v7_rank)
    assert result.score_scope.str.contains("SYNTHETIC").all()


def test_empty_v11_export(tmp_path):
    sites = build_dataset().iloc[:0]
    path = tmp_path / "empty.parquet"
    sites.to_parquet(path)
    result = run(tmp_path / "out", checkpoint=CHECKPOINT, candidates=path)
    assert (
        result.empty
        and json.loads((tmp_path / "out/predictions.geojson").read_text())["features"] == []
    )


def test_v11_not_available_until_import():
    from staging import aerial_service

    if (ROOT / "staging/v11_active.json").exists():
        pytest.skip("A genuine V11 model was already imported")
    with pytest.raises(ValueError, match="not trained/imported"):
        aerial_service.v11_checkpoint()


def test_corrupt_imagery_falls_back(tmp_path):
    sites = build_dataset().head(1)
    manifest = pd.read_csv(CACHE / "patch_manifest.csv")
    manifest = manifest.loc[manifest.candidate_id.isin(sites.candidate_id)].copy()
    bad = tmp_path / "broken.tif"
    bad.write_bytes(b"bad")
    manifest.loc[manifest.context_side_m.eq(30), "path"] = str(bad)
    result = predict(sites, manifest, CHECKPOINT)
    assert result.ranking_fallback.all() and result.combined_score.isna().all()
