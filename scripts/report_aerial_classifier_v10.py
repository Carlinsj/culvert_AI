#!/usr/bin/env python3
"""Post-fit diagnostics only; never selects parameters or retrains models."""

# ruff: noqa: E402
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
from culvert_ai.aerial_classifier import PRIMARY
from scripts.train_aerial_classifier_v10 import OUTPUT, BUDGETS, TRUTH, CORRIDORS
from scripts.validate_inventory_heldout_roads import match_one_to_one


def main():
    sites = gpd.read_parquet(OUTPUT / "ranked_v10_oof.parquet")
    truth = gpd.read_parquet(TRUTH).to_crs(32618)
    roads = gpd.read_parquet(CORRIDORS).to_crs(32618)
    manifest = pd.read_csv(OUTPUT / "training_manifest.csv")
    features = pd.read_parquet(OUTPUT / "inference_features.parquet")
    dataset = pd.concat(
        [manifest.reset_index(drop=True), features.drop(columns=manifest.columns, errors="ignore")],
        axis=1,
    )
    dataset.to_parquet(OUTPUT / "dataset_with_features.parquet", index=False)
    metrics = pd.read_csv(OUTPUT / "retrieval_metrics.csv")
    cols = {"v7": "existing_rf_score", PRIMARY: f"oof_{PRIMARY}"}
    local = []
    for route in ("NY214", "NY28"):
        actual = truth.loc[truth.route.eq(route)].reset_index(drop=True)
        available = sites.loc[sites.route.eq(route)]
        km = roads.loc[roads.route.eq(route)].length.sum() / 1000
        for model, column in cols.items():
            queue = available.sort_values([column, "candidate_id"], ascending=[False, True])
            for budget in BUDGETS:
                selected = queue.head(budget).reset_index(drop=True)
                pairs = match_one_to_one(selected, np.c_[actual.geometry.x, actual.geometry.y], 20)
                pos = int(selected.label.eq(1).sum())
                neg = int(selected.label.eq(0).sum())
                local.append(
                    dict(
                        model=model,
                        route=route,
                        requested_budget=budget,
                        actual_sites=len(selected),
                        available_sites=len(queue),
                        matched=len(pairs),
                        recall=len(pairs) / len(actual),
                        matched_recommendation_rate=len(pairs) / len(selected),
                        verified_positive_sites=pos,
                        verified_false_positives=neg,
                        uncertain_including_quarantine=int(selected.label.isna().sum()),
                        verified_site_precision=pos / (pos + neg) if pos + neg else None,
                        predictions_per_road_km=len(selected) / km,
                        median_error_m=pairs.distance_m.median() if len(pairs) else None,
                    )
                )
    pd.DataFrame(local).to_csv(OUTPUT / "route_local_budget_metrics.csv", index=False)
    matches = pd.read_csv(OUTPUT / "per_culvert_matches.csv")
    changes = []
    for budget in BUDGETS:
        for route in ("ALL", "NY214", "NY28"):
            subset = matches.loc[matches.budget.eq(budget) & matches.route.eq(route)]
            base = set(subset.loc[subset.model.eq("v7"), "actual_id"])
            new = set(subset.loc[subset.model.eq(PRIMARY), "actual_id"])
            for status, ids in [
                ("added", new - base),
                ("lost", base - new),
                ("retained", base & new),
            ]:
                for actual_id in sorted(ids):
                    changes.append(
                        dict(budget=budget, route=route, status=status, actual_id=actual_id)
                    )
    pd.DataFrame(changes).to_csv(OUTPUT / "added_lost_matches.csv", index=False)
    # Exact linear attribution through the held-fold PCA. Relative to train means,
    # not a saliency map, physical explanation or causal identification.
    folds = joblib.load(OUTPUT / "route_fold_models.joblib")
    attributions = []
    for route in ("NY214", "NY28"):
        model = folds[f"{PRIMARY}:{route}"]
        prep = model.named_steps["features"]
        encoder = prep.named_transformers_["image"]
        columns = prep.transformers_[0][2]
        indices = manifest.index[manifest.route.eq(route)]
        scaled = encoder.named_steps["scale"].transform(features.loc[indices, columns])
        pca = encoder.named_steps["pca"]
        coef = model.named_steps["classifier"].coef_[0][:8] @ pca.components_
        contribution = (scaled - pca.mean_) * coef
        expected = (
            encoder.transform(features.loc[indices, columns])
            @ model.named_steps["classifier"].coef_[0][:8]
        )
        assert np.allclose(contribution.sum(axis=1), expected)
        for j, i in enumerate(indices):
            for context in (30, 100):
                for band in ("red", "green", "blue", "band4"):
                    mask = np.array([c.startswith(f"im{context}_{band}_") for c in columns])
                    attributions.append(
                        dict(
                            candidate_id=manifest.iloc[i].candidate_id,
                            route=route,
                            context_m=context,
                            band=band,
                            logit_contribution=contribution[j, mask].sum(),
                        )
                    )
    pd.DataFrame(attributions).to_csv(
        OUTPUT / "oof_image_band_context_attributions.csv", index=False
    )
    # Concise ablation table; all choices were registered before training.
    summary = []
    validation = pd.read_csv(OUTPUT / "route_validation.csv")
    target = pd.read_csv(OUTPUT / "recall_target_budget.csv").set_index("model")
    for model in metrics.model.unique():
        current = metrics.loc[
            metrics.model.eq(model)
            & metrics.route.eq("ALL")
            & metrics.budget.eq(125)
            & metrics.tolerance_m.eq(20)
        ].iloc[0]
        scores = validation.loc[validation.model.eq(model)].set_index("held_route")
        summary.append(
            dict(
                model=model,
                matches_at_125=current.matched,
                verified_fp_at_125=current.verified_false_positives,
                sites_for_22_matches=target.loc[model, "sites_for_22_matches"],
                ny214_auc=scores.loc["NY214", "roc_auc"],
                ny214_ap=scores.loc["NY214", "average_precision"],
                ny28_auc=scores.loc["NY28", "roc_auc"],
                ny28_ap=scores.loc["NY28", "average_precision"],
                pooled_auc=scores.loc["ALL_OOF", "roc_auc"],
                pooled_ap=scores.loc["ALL_OOF", "average_precision"],
            )
        )
    pd.DataFrame(summary).to_csv(OUTPUT / "ablation_summary.csv", index=False)
    print("Wrote route-local metrics, match changes, exact band/context attribution and dataset.")


if __name__ == "__main__":
    main()
