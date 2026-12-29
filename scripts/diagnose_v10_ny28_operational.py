#!/usr/bin/env python3
"""Retrospective signal diagnostics only. No fitting, rank edits or coordinate edits."""

# ruff: noqa: E402
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
import pandas as pd
from culvert_ai.aerial_classifier import read_patch

OUT = ROOT / "reports/experiments/v10_operational_reliability"
TRAIN = ROOT / "reports/experiments/aerial_culvert_classifier_v10"


def main():
    manifest = pd.read_csv(TRAIN / "training_manifest.csv")
    features = pd.read_parquet(TRAIN / "inference_features.parquet")
    scores = pd.read_csv(TRAIN / "candidate_rankings.csv").set_index("candidate_id")
    opportunities = pd.read_csv(
        ROOT
        / "reports/experiments/aerial_v10_generalization_audit/culvert_candidate_opportunities.csv"
    )
    choices = (
        opportunities.loc[opportunities.culvert_id.isin([149793, 150095, 150099, 150098])]
        .sort_values("v7_pooled_rank")
        .groupby("culvert_id", sort=False)
        .head(1)
    )
    model = joblib.load(TRAIN / "route_fold_models.joblib")["fusion_both_four:NY28"]
    transform = model.named_steps["features"]
    names = transform.get_feature_names_out()
    rows = []
    signals = []
    for record in choices.itertuples():
        index = manifest.index[manifest.candidate_id.eq(record.candidate_id)][0]
        vector = transform.transform(features.iloc[[index]])[0]
        contribution = vector * model.named_steps["classifier"].coef_[0]
        for name, z, value in zip(names, vector, contribution):
            signals.append(
                dict(
                    culvert_id=record.culvert_id,
                    candidate_id=record.candidate_id,
                    feature=name,
                    transformed_value=z,
                    logit_contribution=value,
                )
            )
        row = dict(
            culvert_id=record.culvert_id,
            candidate_id=record.candidate_id,
            image_logit=record.image_logit_contribution,
            terrain_rf_logit=record.terrain_rf_logit_contribution,
            held_route_fusion=record.fusion_score,
            full_fit_fusion=scores.loc[record.candidate_id, "fit_fusion_both_four"],
        )
        for side in (30, 100):
            image, meta = read_patch(manifest.iloc[index][f"patch_{side}m"])
            row[f"valid_fraction_{side}m"] = meta["valid_fraction"]
            row[f"rgb_std_{side}m"] = float(image[:3].std())
            row[f"dark_pixel_fraction_{side}m"] = float((image[:3].mean(axis=0) < 0.15).mean())
            row[f"green_excess_fraction_{side}m"] = float(
                (2 * image[1] - image[0] - image[2] > 0.10).mean()
            )
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "ny28_signal_diagnosis.csv", index=False)
    pd.DataFrame(signals).to_csv(OUT / "ny28_transformed_feature_contributions.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
