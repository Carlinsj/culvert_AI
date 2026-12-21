#!/usr/bin/env python3
"""Train fixed V10 ablations on cached imagery and audited labels; never deploy."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
from threadpoolctl import threadpool_limits

from culvert_ai.aerial_classifier import (
    PRIMARY,
    SEED,
    VERSION,
    extract_features,
    make_model,
    route_splits,
)
from culvert_ai.imagery import digest, save_json
from scripts.download_aerial_imagery import V7, LABELS, QUARANTINE, CORRIDORS
from scripts.validate_inventory_heldout_roads import match_one_to_one

OUTPUT = ROOT / "reports/experiments/aerial_culvert_classifier_v10"
CACHE = ROOT / "data/imagery/nys_v7_20261103/full"
TRUTH = CORRIDORS.parent / "heldout_survey_inventory.parquet"
BUDGETS = (25, 40, 50, 60, 75, 90, 100, 110, 113, 119, 125, 142)
VARIANTS = (
    "image_30_rgb",
    "image_100_rgb",
    "image_both_rgb",
    "image_both_four",
    "terrain_no_rf",
    "terrain",
    "fusion_30_four",
    "fusion_100_four",
    "fusion_both_rgb",
    PRIMARY,
    "fusion_both_four_no_rf",
)


def build_dataset():
    sites = gpd.read_parquet(V7).to_crs(32618).sort_values("global_rank").reset_index(drop=True)
    historical = gpd.read_parquet(LABELS).set_index("candidate_id")
    source = pd.read_csv(CACHE / "candidate_manifest.csv").set_index("candidate_id")
    conflicts = pd.read_csv(QUARANTINE)
    segments = gpd.read_parquet(CORRIDORS).to_crs(32618).set_index("segment_id")
    labels = historical.loc[sites.candidate_id, "development_label"].to_numpy()
    provenance = historical.loc[sites.candidate_id, "label_interpretation"].to_numpy()
    quarantined = sites.candidate_id.isin(conflicts.candidate_id).to_numpy()
    distance = []
    coverage = []
    for row in sites.itertuples():
        road = segments.loc[row.segment_id]
        distance.append(row.geometry.distance(road.geometry))
        coverage.append(road.coverage_status == "confirmed_complete" and row.route == road.route)
    eligible = (
        np.isin(labels, [0, 1]) & ~quarantined & np.array(coverage) & (np.array(distance) < 2)
    )
    expected = source.loc[sites.candidate_id, "label_eligible"].to_numpy(bool)
    if not np.array_equal(eligible, expected):
        raise ValueError("Audit/cache eligibility conflict")
    sites["label"] = np.where(eligible, labels, np.nan)
    sites["historical_label"] = labels
    sites["label_eligible"] = eligible
    sites["quarantined"] = quarantined
    sites["label_provenance"] = provenance
    sites["label_status"] = np.where(
        quarantined,
        "quarantined",
        np.where(
            eligible, np.where(labels == 1, "verified_positive", "verified_negative"), "uncertain"
        ),
    )
    sites["coverage_status"] = np.where(coverage, "confirmed_complete", "unverified")
    sites["survey_road_distance_m"] = distance
    sites["exposure_status"] = "previously_exposed_development_route"
    sites["split_group"] = sites.route
    return sites


def retrieval(sites, score_columns, truth, segments):
    rows = []
    matches = []
    for variant, column in score_columns.items():
        queue = sites.sort_values([column, "candidate_id"], ascending=[False, True], kind="stable")
        for tolerance in (10, 15, 20, 25, 40):
            for budget in BUDGETS:
                selected = queue.head(budget)
                for route in ["ALL", "NY214", "NY28"]:
                    actual = truth if route == "ALL" else truth.loc[truth.route.eq(route)]
                    current = selected if route == "ALL" else selected.loc[selected.route.eq(route)]
                    actual = actual.reset_index(drop=True)
                    current = current.reset_index(drop=True)
                    pairs = match_one_to_one(
                        current, np.c_[actual.geometry.x, actual.geometry.y], tolerance
                    )
                    positives = int(current.label.eq(1).sum())
                    negative = int(current.label.eq(0).sum())
                    km = (
                        segments.length_m.sum() / 1000
                        if route == "ALL"
                        else segments.loc[segments.route.eq(route), "length_m"].sum() / 1000
                    )
                    rows.append(
                        dict(
                            model=variant,
                            route=route,
                            budget=budget,
                            tolerance_m=tolerance,
                            predicted_sites=len(current),
                            candidate_population=len(sites),
                            actual_culverts=len(actual),
                            matched=len(pairs),
                            recall=len(pairs) / len(actual),
                            matched_recommendation_rate=len(pairs) / len(current)
                            if len(current)
                            else np.nan,
                            verified_false_positives=negative,
                            verified_positives=positives,
                            uncertain_recommendations=int(current.label.isna().sum()),
                            verified_site_precision=positives / (positives + negative)
                            if positives + negative
                            else np.nan,
                            predictions_per_road_km=len(current) / km,
                            median_error_m=float(pairs.distance_m.median())
                            if len(pairs)
                            else np.nan,
                        )
                    )
                    if tolerance == 20:
                        for pair in pairs.itertuples():
                            site = current.iloc[int(pair.site_row)]
                            matches.append(
                                dict(
                                    model=variant,
                                    route=route,
                                    budget=budget,
                                    actual_id=actual.iloc[int(pair.real_row)].actual_id,
                                    candidate_id=site.candidate_id,
                                    physical_site_id=site.physical_site_id,
                                    distance_m=pair.distance_m,
                                )
                            )
    metrics = pd.DataFrame(rows)
    base = metrics.loc[
        metrics.model.eq("v7"), ["route", "budget", "tolerance_m", "matched"]
    ].rename(columns={"matched": "v7_matched"})
    metrics = metrics.merge(base, on=["route", "budget", "tolerance_m"], validate="many_to_one")
    metrics["matches_added_net"] = metrics.matched - metrics.v7_matched
    return metrics, pd.DataFrame(matches)


def fit_model(features, labels, indices, variant, scope, logs):
    model = make_model(features, variant)
    start = time.monotonic()
    with warnings.catch_warnings(record=True) as alerts, threadpool_limits(limits=2):
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(features.iloc[indices], labels[indices].astype(int))
    if any(issubclass(a.category, ConvergenceWarning) for a in alerts):
        raise RuntimeError(f"{variant} failed convergence")
    head = model.named_steps["classifier"]
    logs.append(
        dict(
            model=variant,
            scope=scope,
            training_sites=len(indices),
            positives=int(np.sum(labels[indices] == 1)),
            negatives=int(np.sum(labels[indices] == 0)),
            optimization_iterations=int(head.n_iter_[0]),
            epochs=None,
            trainable_head_parameters=int(head.coef_.size + head.intercept_.size),
            seconds=time.monotonic() - start,
            converged=True,
        )
    )
    return model


def train(output):
    if (output / "checkpoint.joblib").exists():
        raise FileExistsError("Use a new output directory for another run")
    output.mkdir(parents=True, exist_ok=True)
    plan = json.loads((OUTPUT / "EXPERIMENT_PLAN.json").read_text())
    if output.resolve() != OUTPUT.resolve():
        save_json(output / "EXPERIMENT_PLAN.json", plan)
    paths = [
        V7,
        LABELS,
        QUARANTINE,
        CORRIDORS,
        TRUTH,
        CACHE / "patch_manifest.csv",
        CACHE / "candidate_manifest.csv",
        ROOT / "models/flow_c_frozen_v1.joblib",
    ]
    protected = json.loads(
        (
            ROOT
            / "reports/experiments/v7_frozen_validation_checkpoint_20261031/ARTIFACT_MANIFEST.json"
        ).read_text()
    )["artifacts"]
    # Verify all frozen checkpoint inputs, including generator code and terrain.
    for item in protected.values():
        path = ROOT / item["path"]
        if digest(path) != item["sha256"]:
            raise ValueError(f"Frozen checkpoint drift: {path}")
    before = {str(p): digest(p) for p in paths}
    save_json(output / "INPUT_HASHES.json", before)
    sites = build_dataset()
    manifest = pd.read_csv(CACHE / "patch_manifest.csv")
    features, audit = extract_features(sites, manifest)
    if not audit.imagery_usable.all():
        raise ValueError("Training requires all cached patches verified")
    for c in audit.columns:
        if c not in ["candidate_id", "physical_site_id"]:
            sites[c] = audit[c].to_numpy()
    eligible = sites.label_eligible.to_numpy(bool)
    labels = sites.label.to_numpy()
    features.to_parquet(output / "inference_features.parquet", index=False)
    audit.to_csv(output / "image_verification.csv", index=False)
    manifest_columns = [
        "candidate_id",
        "physical_site_id",
        "drainage_path_identity",
        "route",
        "segment_id",
        "label",
        "historical_label",
        "label_status",
        "label_provenance",
        "label_eligible",
        "quarantined",
        "coverage_status",
        "survey_road_distance_m",
        "exposure_status",
        "split_group",
        "patch_30m",
        "patch_100m",
        "existing_rf_score",
        "global_rank",
    ]
    sites[manifest_columns].to_csv(output / "training_manifest.csv", index=False)
    pd.concat(
        [
            sites[manifest_columns].reset_index(drop=True),
            features.drop(columns=manifest_columns, errors="ignore"),
        ],
        axis=1,
    ).to_parquet(output / "dataset_with_features.parquet", index=False)
    logs = []
    splitrows = []
    validation = []
    models = {}
    foldmodels = {}
    attributions = []
    for variant in VARIANTS:
        print(f"Training {variant}", flush=True)
        oof = np.full(len(sites), np.nan)
        for route, train_indices, held, separation in route_splits(sites, eligible):
            if len(np.unique(labels[train_indices])) != 2:
                raise ValueError("Fold lacks a class")
            model = fit_model(features, labels, train_indices, variant, f"holdout_{route}", logs)
            foldmodels[f"{variant}:{route}"] = model
            oof[held] = model.predict_proba(features.iloc[held])[:, 1]
            tested = held[eligible[held]]
            validation.append(
                dict(
                    model=variant,
                    held_route=route,
                    training_sites=len(train_indices),
                    validation_sites=len(tested),
                    positives=int(np.sum(labels[tested] == 1)),
                    roc_auc=roc_auc_score(labels[tested], oof[tested]),
                    average_precision=average_precision_score(labels[tested], oof[tested]),
                    log_loss=log_loss(labels[tested], oof[tested]),
                    minimum_train_holdout_separation_m=float(separation[train_indices].min()),
                )
            )
            if variant == PRIMARY:
                for i in range(len(sites)):
                    splitrows.append(
                        dict(
                            held_route=route,
                            candidate_id=sites.iloc[i].candidate_id,
                            role="train"
                            if i in train_indices
                            else ("held_out" if i in held else "excluded_or_purged"),
                            label_eligible=bool(eligible[i]),
                            distance_to_held_route_m=float(separation[i]),
                        )
                    )
                transformed = model.named_steps["features"].transform(features.iloc[held])
                contribution = transformed * model.named_steps["classifier"].coef_[0]
                feature_names = model.named_steps["features"].get_feature_names_out()
                for j, i in enumerate(held):
                    for name, value in zip(feature_names, contribution[j]):
                        attributions.append(
                            dict(
                                candidate_id=sites.iloc[i].candidate_id,
                                route=route,
                                component=name,
                                logit_contribution=float(value),
                            )
                        )
        if not np.isfinite(oof).all():
            raise ValueError("Unscored OOF candidate")
        sites[f"oof_{variant}"] = oof
        validation.append(
            dict(
                model=variant,
                held_route="ALL_OOF",
                training_sites=np.nan,
                validation_sites=int(eligible.sum()),
                positives=int(np.sum(labels[eligible] == 1)),
                roc_auc=roc_auc_score(labels[eligible], oof[eligible]),
                average_precision=average_precision_score(labels[eligible], oof[eligible]),
                log_loss=log_loss(labels[eligible], oof[eligible]),
            )
        )
        models[variant] = fit_model(
            features, labels, np.flatnonzero(eligible), variant, "all_eligible", logs
        )
        sites[f"fit_{variant}"] = models[variant].predict_proba(features)[:, 1]
    for route in ["NY214", "NY28", "ALL_OOF"]:
        mask = eligible & (
            np.ones(len(sites), dtype=bool)
            if route == "ALL_OOF"
            else sites.route.eq(route).to_numpy()
        )
        validation.append(
            dict(
                model="v7",
                held_route=route,
                validation_sites=int(mask.sum()),
                positives=int(np.sum(labels[mask] == 1)),
                roc_auc=roc_auc_score(labels[mask], sites.loc[mask, "existing_rf_score"]),
                average_precision=average_precision_score(
                    labels[mask], sites.loc[mask, "existing_rf_score"]
                ),
            )
        )
    bundle = dict(
        version=VERSION,
        primary=PRIMARY,
        seed=SEED,
        models=models,
        encoder="fixed spatial color/DCT/gradient descriptors; NOT pretrained",
        features=list(features.columns),
        training_candidate_ids=sites.loc[eligible, "candidate_id"].tolist(),
        training_routes=sorted(sites.route.unique()),
        independent_validation=False,
        band4_semantics="unverified spectral; no NDVI",
        config=plan,
    )
    joblib.dump(bundle, output / "checkpoint.joblib")
    joblib.dump(foldmodels, output / "route_fold_models.joblib")
    pd.DataFrame(logs).to_csv(output / "training_log.csv", index=False)
    pd.DataFrame(validation).to_csv(output / "route_validation.csv", index=False)
    pd.DataFrame(splitrows).to_csv(output / "split_manifest.csv", index=False)
    pd.DataFrame(attributions).to_csv(output / "oof_feature_contributions.csv", index=False)
    scorecols = {"v7": "existing_rf_score", **{v: f"oof_{v}" for v in VARIANTS}}
    # Inventory only enters the post-fit retrieval evaluation, not model features.
    truth = gpd.read_parquet(TRUTH).to_crs(32618)
    segments = gpd.read_parquet(CORRIDORS)
    metrics, matches = retrieval(sites, scorecols, truth, segments)
    metrics.to_csv(output / "retrieval_metrics.csv", index=False)
    matches.to_csv(output / "per_culvert_matches.csv", index=False)
    sites["original_v7_rank"] = sites.global_rank
    ordered = sites.sort_values([f"oof_{PRIMARY}", "candidate_id"], ascending=[False, True]).index
    sites["experimental_rank"] = sites.index.map({idx: i + 1 for i, idx in enumerate(ordered)})
    sites["image_score"] = sites.oof_image_both_four
    sites["terrain_score"] = sites.oof_terrain
    sites["combined_score"] = sites[f"oof_{PRIMARY}"]
    sites["global_rank"] = sites.experimental_rank
    sites["score_scope"] = (
        "route-held-out diagnostic; development-exposed; RF has prior historical exposure"
    )
    sites = sites.sort_values("experimental_rank")
    sites.to_parquet(output / "ranked_v10_oof.parquet", index=False)
    sites.drop(columns="geometry").to_csv(output / "candidate_rankings.csv", index=False)
    export_cols = manifest_columns + [
        "experimental_rank",
        "image_score",
        "terrain_score",
        "combined_score",
        "score_scope",
    ]
    sites[list(dict.fromkeys(export_cols)) + ["geometry"]].to_crs(4326).to_file(
        output / "recommendations.geojson", driver="GeoJSON"
    )
    fp = sites.loc[sites.label.eq(0)].head(12)
    fp[
        [
            "candidate_id",
            "route",
            "experimental_rank",
            "original_v7_rank",
            "image_score",
            "combined_score",
            "patch_30m",
            "patch_100m",
            "physical_evidence",
        ]
    ].to_csv(output / "highest_scoring_verified_false_positives.csv", index=False)
    first = []
    for variant, col in scorecols.items():
        queue = sites.sort_values([col, "candidate_id"], ascending=[False, True])
        needed = None
        for n in range(1, len(queue) + 1):
            if (
                len(match_one_to_one(queue.head(n), np.c_[truth.geometry.x, truth.geometry.y], 20))
                >= 22
            ):
                needed = n
                break
        first.append(dict(model=variant, sites_for_22_matches=needed))
    pd.DataFrame(first).to_csv(output / "recall_target_budget.csv", index=False)
    current = metrics.loc[
        (metrics.model == PRIMARY)
        & (metrics.tolerance_m == 20)
        & (metrics.budget == 125)
        & (metrics.route == "ALL")
    ].iloc[0]
    save_json(
        output / "RESULTS.json",
        dict(
            primary_model=PRIMARY,
            sites=len(sites),
            positive_sites=int(sum(labels == 1)),
            negative_sites=int(sum(labels == 0)),
            uncertain_sites=int(sites.label_status.eq("uncertain").sum()),
            quarantined_sites=int(sites.quarantined.sum()),
            primary_matches_at_125=int(current.matched),
            primary_recall_at_125=float(current.recall),
            baseline_remains_default=True,
            independent_validation=False,
            parameters_selected_before_training=True,
            epochs="not applicable; convex solver iterations in training_log.csv",
        ),
    )
    assert all(digest(Path(p)) == v for p, v in before.items())
    for item in protected.values():
        assert digest(ROOT / item["path"]) == item["sha256"]
    source_hashes = {str(Path(r.path)): r.sha256 for r in manifest.itertuples()}
    assert all(digest(Path(p)) == v for p, v in source_hashes.items())
    save_json(
        output / "INTEGRITY.json",
        dict(
            frozen_checkpoint_verified=True,
            original_inputs_unchanged=True,
            all_284_patches_unchanged=True,
            physical_coordinates_unchanged=bool(
                sites.set_index("candidate_id").geometry.equals(
                    gpd.read_parquet(V7).set_index("candidate_id").loc[sites.candidate_id].geometry
                )
            ),
            artifacts={p.name: digest(p) for p in output.iterdir() if p.is_file()},
        ),
    )
    print(json.dumps(json.loads((output / "RESULTS.json").read_text()), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    train(args.output)
