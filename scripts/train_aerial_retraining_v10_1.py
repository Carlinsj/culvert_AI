#!/usr/bin/env python3
"""Predeclared V10.1 development experiment; all legacy inputs read-only."""

# ruff: noqa: E402
from __future__ import annotations
import sys
import json
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import geopandas as gpd
import pandas as pd
import numpy as np
import joblib
from scipy.spatial import cKDTree
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    log_loss,
    brier_score_loss,
    precision_score,
    recall_score,
)
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from culvert_ai import aerial_retraining as model
from culvert_ai.aerial_classifier import route_splits
from culvert_ai.imagery import digest, save_json
from scripts import train_aerial_classifier_v10 as old

OUT = ROOT / "reports/experiments/aerial_culvert_retraining_v10_1"


def fit(X, y, indices, variant, weights=None):
    estimator = model.make_model(X, variant)
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=2):
        warnings.simplefilter("always", ConvergenceWarning)
        estimator.fit(X.iloc[indices], y[indices].astype(int), classifier__sample_weight=weights)
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        raise RuntimeError("Convergence failure")
    return estimator


def inner_scores(sites, X, y, indices, variant):
    """Three spatial blocks per training route; never sees outer held-route labels."""
    xy = np.c_[sites.geometry.x, sites.geometry.y]
    groups = np.full(len(sites), -1)
    for route in sites.iloc[indices].route.unique():
        ids = indices[sites.iloc[indices].route.eq(route)]
        centered = xy[ids] - xy[ids].mean(axis=0)
        _, _, axis = np.linalg.svd(centered, full_matrices=False)
        ordered = ids[np.argsort(centered @ axis[0])]
        for k, block in enumerate(np.array_split(ordered, 3)):
            groups[block] = k
    score = np.full(len(sites), np.nan)
    logs = []
    for k in range(3):
        held = indices[groups[indices] == k]
        if not len(held):
            continue
        dist = cKDTree(xy[held]).query(xy)[0]
        train = indices[(groups[indices] != k) & (dist[indices] > 150)]
        if len(train) < 6 or len(np.unique(y[train])) < 2:
            continue
        estimator = fit(X, y, train, variant)
        score[held] = estimator.predict_proba(X.iloc[held])[:, 1]
        logs.append(
            {
                "block": k,
                "train_ids": sites.iloc[train].candidate_id.tolist(),
                "held_ids": sites.iloc[held].candidate_id.tolist(),
                "minimum_separation_m": float(dist[train].min()),
            }
        )
    return score, logs


def metrics(y, p):
    return dict(
        roc_auc=roc_auc_score(y, p),
        average_precision=average_precision_score(y, p),
        log_loss=log_loss(y, p, labels=[0, 1]),
        brier=brier_score_loss(y, p),
        precision_at_05=precision_score(y, p >= 0.5, zero_division=0),
        recall_at_05=recall_score(y, p >= 0.5, zero_division=0),
    )


def train(output=OUT):
    if (output / "checkpoint.joblib").exists():
        raise FileExistsError("Checkpoint immutable: use a separate run directory")
    plan = json.loads((output / "EXPERIMENT_PLAN.json").read_text())
    save_json(output / "PLAN_SEAL.json", {"sha256": digest(output / "EXPERIMENT_PLAN.json")})
    before = json.loads((output / "PROTECTED_BEFORE.json").read_text())
    assert all(digest(Path(p)) == h for p, h in before.items())
    sites = old.build_dataset()
    assert len(sites) == 142 and sites.physical_site_id.is_unique and sites.candidate_id.is_unique
    sites["original_v7_rank"] = sites.global_rank
    manifest = pd.read_csv(old.CACHE / "patch_manifest.csv")
    X, audit = model.extract_features(sites, manifest)
    assert audit.imagery_usable.all()
    for c in audit:
        if c not in ("candidate_id", "physical_site_id"):
            sites[c] = audit[c].to_numpy()
    eligible = sites.label_eligible.to_numpy(bool)
    y = sites.label.to_numpy()
    assert not sites.loc[eligible].quarantined.any()
    sites.drop(columns="geometry").to_csv(output / "training_manifest.csv", index=False)
    X.to_parquet(output / "inference_features.parquet", index=False)
    audit.to_csv(output / "image_verification.csv", index=False)
    save_json(
        output / "DATASET_AUDIT.json",
        {
            "sites": len(sites),
            "eligible": int(eligible.sum()),
            "positives": int((y == 1).sum()),
            "negatives": int((y == 0).sum()),
            "uncertain": int(sites.label_status.eq("uncertain").sum()),
            "quarantined": int(sites.quarantined.sum()),
            "features": list(X),
            "label_provenance": sites.label_provenance.value_counts().to_dict(),
            "band4_used": False,
        },
    )
    validation = []
    logs = []
    hardrows = []
    splits = []
    foldmodels = {}
    calibrators = {}
    innerlogs = []
    scores = {v: np.full(len(sites), np.nan) for v in model.CONFIGS}
    cal_scores = np.full(len(sites), np.nan)
    for route, trainids, held, dist in route_splits(sites, eligible):
        assert set(sites.iloc[trainids].physical_site_id).isdisjoint(
            sites.iloc[held].physical_site_id
        )
        assert dist[trainids].min() > 1000  # exceeds any pair of 100 m patch diagonals
        hashes_train = set(
            manifest.loc[manifest.candidate_id.isin(sites.iloc[trainids].candidate_id), "sha256"]
        )
        hashes_held = set(
            manifest.loc[manifest.candidate_id.isin(sites.iloc[held].candidate_id), "sha256"]
        )
        assert hashes_train.isdisjoint(hashes_held)
        for i in range(len(sites)):
            splits.append(
                dict(
                    held_route=route,
                    candidate_id=sites.iloc[i].candidate_id,
                    role="train" if i in trainids else "held_out" if i in held else "excluded",
                    distance_to_held_m=dist[i],
                )
            )
        mining, blocks = inner_scores(sites, X, y, trainids, "fusion")
        innerlogs.append({"outer_holdout": route, "blocks": blocks})
        negatives = trainids[(y[trainids] == 0) & np.isfinite(mining[trainids])]
        count = int(np.ceil(0.25 * len(negatives)))
        hard = negatives[np.argsort(-mining[negatives], kind="stable")[:count]]
        for idx in negatives:
            hardrows.append(
                dict(
                    held_route=route,
                    candidate_id=sites.iloc[idx].candidate_id,
                    route=sites.iloc[idx].route,
                    inner_oof_score=mining[idx],
                    hard=idx in hard,
                    weight=1.5 if idx in hard else 1.0,
                )
            )
        tested = held[eligible[held]]
        for variant in model.CONFIGS:
            print("Training", route, variant, flush=True)
            start = time.monotonic()
            weights = (
                np.where(np.isin(trainids, hard), 1.5, 1.0) if variant == "fusion_hard" else None
            )
            estimator = fit(X, y, trainids, variant, weights)
            foldmodels[f"{variant}:{route}"] = estimator
            scores[variant][held] = estimator.predict_proba(X.iloc[held])[:, 1]
            logs.append(
                dict(
                    model=variant,
                    held_route=route,
                    train_sites=len(trainids),
                    train_positive=int((y[trainids] == 1).sum()),
                    train_negative=int((y[trainids] == 0).sum()),
                    held_labeled=len(tested),
                    held_positive=int((y[tested] == 1).sum()),
                    held_negative=int((y[tested] == 0).sum()),
                    train_log_loss=log_loss(
                        y[trainids], estimator.predict_proba(X.iloc[trainids])[:, 1]
                    ),
                    iterations=int(estimator["classifier"].n_iter_[0]),
                    seconds=time.monotonic() - start,
                )
            )
            validation.append(
                dict(model=variant, held_route=route, **metrics(y[tested], scores[variant][tested]))
            )
        ci = trainids[np.isfinite(mining[trainids])]
        if len(ci) > 5 and len(np.unique(y[ci])) == 2:
            calibration = LogisticRegression(C=0.1, max_iter=2000).fit(
                logit(np.clip(mining[ci], 1e-6, 1 - 1e-6)).reshape(-1, 1), y[ci]
            )
            calibrators[route] = calibration
            cal_scores[held] = model.calibrated(calibration, scores["fusion"][held])
            validation.append(
                dict(
                    model="fusion_calibrated",
                    held_route=route,
                    **metrics(y[tested], cal_scores[tested]),
                )
            )
    scores["fusion_calibrated"] = cal_scores
    validation_df = pd.DataFrame(validation)
    # Selection uses aggregate labeled-site AP only; inventory is not loaded yet.
    criterion = (
        validation_df.loc[validation_df.model.isin(["fusion", "fusion_hard"])]
        .groupby("model")
        .average_precision.min()
    )
    primary = sorted(criterion.index, key=lambda v: (-criterion[v], v != "fusion"))[0]
    save_json(
        output / "SELECTION.json",
        {
            "primary": primary,
            "minimum_route_AP": criterion.to_dict(),
            "criterion": plan["selection"],
            "independent": False,
        },
    )
    models = {}
    ids = np.flatnonzero(eligible)
    mine, blocks = inner_scores(sites, X, y, ids, "fusion")
    innerlogs.append({"outer_holdout": "FINAL_ALL_LABELS", "blocks": blocks})
    neg = ids[(y[ids] == 0) & np.isfinite(mine[ids])]
    hard = neg[np.argsort(-mine[neg], kind="stable")[: int(np.ceil(len(neg) * 0.25))]]
    for v in model.CONFIGS:
        models[v] = fit(
            X, y, ids, v, np.where(np.isin(ids, hard), 1.5, 1.0) if v == "fusion_hard" else None
        )
    bundle = dict(
        version=model.VERSION,
        primary=primary,
        models=models,
        features=list(X),
        config=plan,
        training_candidate_ids=sites.loc[eligible, "candidate_id"].tolist(),
        training_routes=sorted(sites.route.unique()),
        independent_validation=False,
        encoder="fixed normalized RGB descriptors; NOT pretrained",
        band4_semantics="unverified; excluded",
    )
    joblib.dump(bundle, output / "checkpoint.joblib")
    joblib.dump(foldmodels, output / "route_fold_models.joblib")
    joblib.dump(calibrators, output / "calibration_diagnostics.joblib")
    pd.DataFrame(logs).to_csv(output / "training_log.csv", index=False)
    pd.DataFrame(hardrows).to_csv(output / "hard_negative_mining.csv", index=False)
    pd.DataFrame(splits).to_csv(output / "split_manifest.csv", index=False)
    save_json(output / "INNER_SPLITS.json", innerlogs)
    v10 = gpd.read_parquet(old.OUTPUT / "ranked_v10_oof.parquet").set_index("candidate_id")
    scores["v10"] = v10.loc[sites.candidate_id, "combined_score"].to_numpy()
    scores["v7"] = sites.existing_rf_score.to_numpy()
    scores["conservative_blend"] = model.blend_scores(scores["v7"], scores["fusion_hard"])
    scores["v10_1"] = scores[primary].copy()
    for v, p in scores.items():
        assert np.isfinite(p).all()
        sites[f"oof_{v}"] = p
        for route in ["NY214", "NY28", "ALL"]:
            use = eligible & (sites.route.eq(route).to_numpy() if route != "ALL" else True)
            if v in ["v7", "v10", "conservative_blend", "v10_1"] or route == "ALL":
                validation.append(dict(model=v, held_route=route, **metrics(y[use], p[use])))
    pd.DataFrame(validation).to_csv(output / "route_validation.csv", index=False)
    reliability = []
    for v in scores:
        for lo in np.arange(0, 1, 0.2):
            mask = eligible & (scores[v] >= lo) & (scores[v] < (lo + 0.2 + 1e-9))
            reliability.append(
                dict(
                    model=v,
                    lower=lo,
                    n=int(mask.sum()),
                    mean_score=float(np.mean(scores[v][mask])) if mask.any() else None,
                    positive_rate=float(np.mean(y[mask])) if mask.any() else None,
                )
            )
    pd.DataFrame(reliability).to_csv(output / "calibration_bins.csv", index=False)
    # Ground truth enters only after models, predictions and selection have been sealed.
    save_json(
        output / "PRE_EVALUATION_SEAL.json",
        {
            "checkpoint_sha256": digest(output / "checkpoint.joblib"),
            "selection_sha256": digest(output / "SELECTION.json"),
            "feature_sha256": digest(output / "inference_features.parquet"),
        },
    )
    truth = gpd.read_parquet(old.TRUTH).to_crs(32618)
    segments = gpd.read_parquet(old.CORRIDORS)
    old.BUDGETS = tuple(plan["budgets"])
    metrics_df, matches = old.retrieval(sites, {v: f"oof_{v}" for v in scores}, truth, segments)
    metrics_df.to_csv(output / "retrieval_metrics.csv", index=False)
    matches.to_csv(output / "per_culvert_matches.csv", index=False)
    local = []
    for route in ["NY214", "NY28"]:
        sub = sites.loc[sites.route.eq(route)].copy()
        actual = truth.loc[truth.route.eq(route)].copy()
        for v in scores:
            q = sub.sort_values([f"oof_{v}", "candidate_id"], ascending=[False, True])
            for budget in plan["budgets"]:
                selected = q.head(budget)
                pairs = old.match_one_to_one(
                    selected, np.c_[actual.geometry.x, actual.geometry.y], 20
                )
                local.append(
                    dict(
                        model=v,
                        route=route,
                        budget=budget,
                        budget_scope="within_route",
                        predicted_sites=len(selected),
                        matched=len(pairs),
                        actual_culverts=len(actual),
                        recall=len(pairs) / len(actual),
                        matched_recommendation_rate=len(pairs) / len(selected),
                        verified_false_positives=int(selected.label.eq(0).sum()),
                        uncertain_recommendations=int(selected.label.isna().sum()),
                    )
                )
    pd.DataFrame(local).to_csv(output / "per_route_local_budgets.csv", index=False)
    first = []
    changes = []
    for v in scores:
        q = sites.sort_values([f"oof_{v}", "candidate_id"], ascending=[False, True]).reset_index(
            drop=True
        )
        needed = None
        for n in range(1, 143):
            pairs = old.match_one_to_one(q.head(n), np.c_[truth.geometry.x, truth.geometry.y], 20)
            if len(pairs) >= 22 and needed is None:
                needed = n
            for pair in pairs.itertuples():
                identity = truth.iloc[int(pair.real_row)].actual_id
                changes.append(
                    dict(
                        model=v,
                        actual_id=identity,
                        budget=n,
                        candidate_id=q.iloc[int(pair.site_row)].candidate_id,
                        distance_m=pair.distance_m,
                        route=truth.iloc[int(pair.real_row)].route,
                    )
                )
        first.append(dict(model=v, sites_for_22_matches=needed))
    pd.DataFrame(first).to_csv(output / "recall_target_budget.csv", index=False)
    changes = pd.DataFrame(changes).sort_values("budget").drop_duplicates(["model", "actual_id"])
    changes.to_csv(output / "culvert_first_retrieval.csv", index=False)
    changes.pivot(index=["actual_id", "route"], columns="model", values="budget").reindex(
        pd.MultiIndex.from_frame(truth[["actual_id", "route"]])
    ).to_csv(output / "culvert_rank_comparison.csv")
    sites["image_score"] = scores["image"]
    sites["terrain_score"] = scores["terrain"]
    sites["combined_score"] = scores[primary]
    order = sites.sort_values(["combined_score", "candidate_id"], ascending=[False, True]).index
    sites["experimental_rank"] = sites.index.map({idx: i + 1 for i, idx in enumerate(order)})
    sites["global_rank"] = sites.experimental_rank
    sites["ranking_fallback"] = False
    sites["score_scope"] = (
        "V10.1 route-held-out development scores; configuration selected on these exposed routes"
    )
    sites["confidence_status"] = "Uncalibrated; independent-road confidence not established"
    sites["quality_warnings"] = (
        "RGB descriptors only; band4 unverified; field verification required"
    )
    sites = sites.sort_values("experimental_rank")
    sites.to_parquet(output / "ranked_v10_1_oof.parquet", index=False)
    from scripts.predict_aerial_classifier_v10 import export_predictions

    export_predictions(sites, output / "development_exports")
    sites.loc[
        sites.label.eq(0),
        ["candidate_id", "route", "experimental_rank", "original_v7_rank", "combined_score"],
    ].to_csv(output / "false_positive_analysis.csv", index=False)
    assert all(digest(Path(p)) == h for p, h in before.items())
    save_json(
        output / "INTEGRITY.json",
        {
            "all_protected_unchanged": True,
            "checked_files": len(before),
            "candidate_geometry_unchanged": sites.set_index("candidate_id").geometry.equals(
                old.build_dataset().set_index("candidate_id").loc[sites.candidate_id].geometry
            ),
            "plan_unchanged": digest(output / "EXPERIMENT_PLAN.json")
            == json.loads((output / "PLAN_SEAL.json").read_text())["sha256"],
        },
    )
    print("Selected", primary, flush=True)


if __name__ == "__main__":
    import argparse
    import shutil

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if args.output.resolve() != OUT.resolve():
        args.output.mkdir(parents=True, exist_ok=False)
        for name in ("EXPERIMENT_PLAN.json", "PROTECTED_BEFORE.json"):
            shutil.copyfile(OUT / name, args.output / name)
    train(args.output)
