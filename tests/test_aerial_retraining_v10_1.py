"""Saved-checkpoint verification: no training and no mutation of original data."""

import json
from pathlib import Path
import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
from culvert_ai import aerial_retraining as new
from scripts.train_aerial_classifier_v10 import build_dataset, CACHE
from scripts.predict_aerial_classifier_v10 import run

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/experiments/aerial_culvert_retraining_v10_1"


def test_trustworthy_labels_and_immutable_candidates():
    sites = build_dataset()
    saved = gpd.read_parquet(OUT / "ranked_v10_1_oof.parquet").set_index("candidate_id")
    assert len(sites) == 142 and sites.physical_site_id.is_unique
    assert (
        sites.label_eligible.sum() == 117
        and sites.label.eq(1).sum() == 25
        and sites.label.eq(0).sum() == 92
    )
    assert sites.quarantined.sum() == 3 and sites.label_status.eq("uncertain").sum() == 22
    assert (
        saved.loc[sites.candidate_id]
        .geometry.reset_index(drop=True)
        .equals(sites.geometry.reset_index(drop=True))
    )


def test_no_identity_or_fourth_band_model_inputs():
    bundle = joblib.load(OUT / "checkpoint.joblib")
    columns = bundle["features"]
    assert not any(
        "_band4_" in c
        or c in {"label", "candidate_id", "route", "latitude", "longitude", "segment_id"}
        for c in columns
    )
    for variant, head in bundle["models"].items():
        names = head["features"].get_feature_names_out()
        assert ("terrain__existing_rf_score" in names) == (variant == "fusion_rf")


def test_outer_and_inner_fold_separation():
    s = pd.read_csv(OUT / "split_manifest.csv")
    m = pd.read_csv(OUT / "training_manifest.csv").set_index("candidate_id")
    for route, part in s.groupby("held_route"):
        train = part.loc[part.role.eq("train")]
        held = part.loc[part.role.eq("held_out")]
        assert train.distance_to_held_m.min() > 1000
        assert set(train.candidate_id).isdisjoint(held.candidate_id)
        assert m.loc[train.candidate_id].route.ne(route).all()
    for outer in json.loads((OUT / "INNER_SPLITS.json").read_text()):
        for block in outer["blocks"]:
            assert set(block["train_ids"]).isdisjoint(block["held_ids"])
            assert block["minimum_separation_m"] > 150
            if outer["outer_holdout"] != "FINAL_ALL_LABELS":
                assert (
                    m.loc[block["train_ids"] + block["held_ids"]]
                    .route.ne(outer["outer_holdout"])
                    .all()
                )


def test_hard_negative_mining_training_only_and_bounded():
    h = pd.read_csv(OUT / "hard_negative_mining.csv")
    m = pd.read_csv(OUT / "training_manifest.csv").set_index("candidate_id")
    assert h.weight.between(1, 1.5).all()
    assert m.loc[h.candidate_id].label.eq(0).all()
    assert h.route.ne(h.held_route).all()
    for _, p in h.groupby("held_route"):
        assert p.hard.sum() <= np.ceil(len(p) * 0.25)


def test_fold_preprocessing_and_scores_replay():
    sites = build_dataset()
    X = pd.read_parquet(OUT / "inference_features.parquet")
    splits = pd.read_csv(OUT / "split_manifest.csv")
    saved = gpd.read_parquet(OUT / "ranked_v10_1_oof.parquet").set_index("candidate_id")
    folds = joblib.load(OUT / "route_fold_models.joblib")
    for route in ("NY214", "NY28"):
        tr = sites.candidate_id.isin(
            splits.loc[splits.held_route.eq(route) & splits.role.eq("train"), "candidate_id"]
        )
        held = sites.route.eq(route)
        for v in new.CONFIGS:
            head = folds[f"{v}:{route}"]
            pred = head.predict_proba(X.loc[held])[:, 1]
            np.testing.assert_allclose(pred, saved.loc[sites.loc[held, "candidate_id"], f"oof_{v}"])
            if v != "terrain":
                cols = head["features"].transformers_[0][2]
                np.testing.assert_allclose(
                    head["features"].named_transformers_["image"]["scale"].mean_,
                    X.loc[tr, cols].mean(),
                )


def test_rgb_encoder_rotation_invariance_and_fourth_band_exclusion():
    rng = np.random.default_rng(8)
    im = rng.uniform(size=(4, 96, 96))
    a = new.robust_descriptor(im, 30)
    im[3] = 0
    b = new.robust_descriptor(im, 30)
    np.testing.assert_allclose(list(a.values()), list(b.values()))
    c = new.robust_descriptor(np.rot90(im, 1, axes=(1, 2)), 30)
    np.testing.assert_allclose(list(a.values()), list(c.values()), atol=1e-7)


def test_missing_images_dispatch_to_new_model_and_fallback(tmp_path):
    sites = build_dataset().head(2)
    p = tmp_path / "sites.parquet"
    sites.to_parquet(p)
    manifest = pd.read_csv(CACHE / "patch_manifest.csv").iloc[:0]
    mp = tmp_path / "empty.csv"
    manifest.to_csv(mp, index=False)
    result = run(
        tmp_path / "out", checkpoint=OUT / "checkpoint.joblib", candidates=p, patch_manifest=mp
    )
    assert len(result) == 2 and result.ranking_fallback.all() and result.combined_score.isna().all()
    assert result.experimental_rank.equals(result.original_v7_rank)
    assert "NaN" not in (tmp_path / "out/predictions.geojson").read_text()


def test_corrupt_imagery_does_not_get_artificial_score(tmp_path):
    sites = build_dataset().head(1)
    manifest = pd.read_csv(CACHE / "patch_manifest.csv")
    manifest = manifest.loc[manifest.candidate_id.isin(sites.candidate_id)].copy()
    bad = tmp_path / "bad.tif"
    bad.write_bytes(b"not imagery")
    manifest.loc[manifest.context_side_m.eq(30), "path"] = str(bad)
    result = new.predict(sites, manifest, OUT / "checkpoint.joblib")
    assert result.ranking_fallback.all() and result.combined_score.isna().all()


def test_new_checkpoint_empty_export(tmp_path):
    sites = build_dataset().iloc[:0]
    p = tmp_path / "empty.parquet"
    sites.to_parquet(p)
    result = run(tmp_path / "out", checkpoint=OUT / "checkpoint.joblib", candidates=p)
    assert result.empty
    assert json.loads((tmp_path / "out/predictions.geojson").read_text())["features"] == []


def test_staging_development_model_dispatch():
    from staging.aerial_service import development_sites, payload

    old = development_sites("v10")
    new_sites = development_sites("v10_1")
    assert set(old.candidate_id) == set(new_sites.candidate_id)
    props = payload(new_sites)["features"][0]["properties"]
    assert "label" not in props and "actual_id" not in props
    assert "V10.1" in props["score_scope"]
