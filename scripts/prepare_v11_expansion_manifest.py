"""Conservative expanded manifest; unresolved cross-population identities excluded, not merged."""

# ruff: noqa: E402, E741

from pathlib import Path
import sys

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
import geopandas as gpd
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
from scripts.train_aerial_classifier_v10 import build_dataset
from culvert_ai.aerial_classifier import terrain_features
from culvert_ai.v11.common import atomic_json

O = R / "reports/experiments/v11_held_route_and_expansion"


def main():
    existing = build_dataset()
    new = gpd.read_parquet(O / "expansion_run/generation/ranked_v7_sites.parquet").to_crs(32618)
    distance, idx = cKDTree(np.c_[existing.geometry.x, existing.geometry.y]).query(
        np.c_[new.geometry.x, new.geometry.y]
    )
    new["nearest_existing_candidate"] = existing.iloc[idx].candidate_id.to_numpy()
    new["distance_to_existing_m"] = distance
    new["label_status"] = "unlabeled"
    new["label"] = np.nan
    new["admission_status"] = np.where(
        distance <= 100,
        "review_near_existing_physical_crossing",
        "eligible_unlabeled_pending_context_validation",
    )
    new.drop(columns="geometry").to_csv(O / "expanded_region8_candidate_manifest.csv", index=False)
    new.to_parquet(O / "expanded_candidates_with_terrain.parquet", index=False)
    terrain_features(new).to_parquet(O / "expanded_inference_features.parquet", index=False)
    base = existing.loc[~existing.quarantined].copy()
    base["admission_status"] = "existing_audited_label_or_uncertain"
    combined = gpd.GeoDataFrame(
        pd.concat([base, new.loc[distance > 100]], ignore_index=True), crs=32618
    )
    assert combined.candidate_id.is_unique and combined.physical_site_id.is_unique
    combined.drop(columns="geometry").to_csv(O / "future_training_manifest.csv", index=False)
    combined.to_parquet(O / "future_candidates.parquet", index=False)
    split = pd.DataFrame(
        {
            "candidate_id": combined.candidate_id,
            "route": combined.route,
            "label_status": combined.label_status,
            "split_status": np.where(
                combined.label.isna(),
                "excluded_from_supervised_loss",
                "existing_exposed_route_folds_only",
            ),
        }
    )
    split.to_csv(O / "geographic_split_readiness.csv", index=False)
    review = pd.read_csv(O / "expansion_run/inventory_match_review.csv")
    truth = gpd.read_parquet(
        R
        / "reports/experiments/surveyed_route_supervision_v4_20261020/heldout_survey_inventory.parquet"
    )
    ids = set(pd.to_numeric(truth.culvert_id, errors="coerce").dropna().astype(int))
    review["already_in_development_inventory"] = pd.to_numeric(
        review.culvert_id, errors="coerce"
    ).isin(ids)
    review.loc[review.within20m].to_csv(O / "positive_association_review_queue.csv", index=False)
    atomic_json(
        O / "EXPANSION_COUNTS.json",
        dict(
            generated=len(new),
            candidate_manifest_total=len(combined),
            verified_positives=int(combined.label.eq(1).sum()),
            verified_negatives=int(combined.label.eq(0).sum()),
            unlabeled=int(combined.label.isna().sum()),
            near_existing_candidates_held_for_identity_review=int((distance <= 100).sum()),
            additional_verified_positives=0,
            matched_inventory_records=int(review.within20m.sum()),
            matches_outside_development_inventory=int(
                (review.within20m & ~review.already_in_development_inventory).sum()
            ),
            gpu_ready=False,
            remaining="Validate imagery contexts and physical/asset identities; no new verified positives or independent survey corridors established",
        ),
    )


if __name__ == "__main__":
    main()
