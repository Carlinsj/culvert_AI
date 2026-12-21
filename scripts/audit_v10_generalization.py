#!/usr/bin/env python3
"""Read-only model audit: replay saved folds, inspect leakage and compare queues.

No fit method is permitted. Outputs go to a separate generalization audit.
"""

# ruff: noqa: E402
from pathlib import Path
import argparse
import json
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
from shapely.geometry import box
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from culvert_ai.aerial_classifier import extract_features, route_splits, PRIMARY, predict
from culvert_ai.imagery import digest, save_json
from scripts.train_aerial_classifier_v10 import (
    OUTPUT as TRAIN,
    CACHE,
    V7,
    TRUTH,
    CORRIDORS,
    BUDGETS,
    VARIANTS,
    retrieval,
)
from scripts.predict_aerial_classifier_v10 import acquire_contexts

OUTPUT = ROOT / "reports/experiments/aerial_v10_generalization_audit"


def forbidden_fit(*args, **kwargs):
    raise AssertionError("Generalization audit must not fit or train any model")


def model_stationarity(model, features, labels):
    z = model.named_steps["features"].transform(features)
    head = model.named_steps["classifier"]
    prob = head.predict_proba(z)[:, 1]
    weights = np.where(
        labels == 1,
        len(labels) / (2 * np.sum(labels == 1)),
        len(labels) / (2 * np.sum(labels == 0)),
    )
    residual = weights * (prob - labels)
    gradient = (z.T @ residual + head.coef_[0] / head.C) / len(labels)
    return float(max(np.abs(gradient).max(), abs(residual.sum() / len(labels))))


def assert_fold_preprocessing(model, features):
    """Verify stored moments against training rows, without re-fitting anything."""
    errors = []
    for name, transform, cols in model.named_steps["features"].transformers_:
        if name == "remainder":
            continue
        values = features[cols].to_numpy(float)
        if name == "terrain":
            expected = np.nanmedian(values, axis=0)
            expected = np.nan_to_num(expected, nan=0)
            np.testing.assert_allclose(
                transform.named_steps["impute"].statistics_, expected, rtol=1e-10, atol=1e-10
            )
            values = transform.named_steps["impute"].transform(features[cols])
        scale = transform.named_steps["scale"]
        errors.append(float(np.max(np.abs(scale.mean_ - values.mean(axis=0)))))
        np.testing.assert_allclose(scale.mean_, values.mean(axis=0), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(scale.var_, values.var(axis=0), rtol=1e-10, atol=1e-10)
        if name == "image":
            standardized = scale.transform(features[cols])
            pca = transform.named_steps["pca"]
            np.testing.assert_allclose(pca.mean_, standardized.mean(axis=0), atol=1e-10)
            centered = standardized - pca.mean_
            # A stored PCA eigenvector must satisfy the TRAIN-only covariance equation.
            left = (centered.T @ (centered @ pca.components_.T)) / (len(centered) - 1)
            right = pca.components_.T * pca.explained_variance_
            np.testing.assert_allclose(left, right, rtol=1e-7, atol=1e-7)
    return max(errors, default=0)


def evaluate_queue(queue, actual, radius=20):
    from scripts.validate_inventory_heldout_roads import match_one_to_one

    selected = queue.reset_index(drop=True)
    actual = actual.reset_index(drop=True)
    return match_one_to_one(selected, np.c_[actual.geometry.x, actual.geometry.y], radius)


def record_diagnostics(sites, truth, output):
    ranks = {}
    first = {}
    stable = {}
    history = []
    # Pooled and per-route maximum-cardinality matching for every possible prefix.
    for scope in ("pooled", "route_local"):
        for route in ["ALL"] if scope == "pooled" else ["NY214", "NY28"]:
            actual = (truth if route == "ALL" else truth.loc[truth.route.eq(route)]).reset_index(
                drop=True
            )
            available = sites if route == "ALL" else sites.loc[sites.route.eq(route)]
            for model, column in [("v7", "existing_rf_score"), ("v10", f"audit_{PRIMARY}")]:
                queue = available.sort_values(
                    [column, "candidate_id"], ascending=[False, True]
                ).reset_index(drop=True)
                ranks[scope, route, model] = {c: i + 1 for i, c in enumerate(queue.candidate_id)}
                seen = {i: [] for i in actual.actual_id}
                for n in range(1, len(queue) + 1):
                    pairs = evaluate_queue(queue.head(n), actual)
                    mapping = {int(r.real_row): r for r in pairs.itertuples()}
                    for i, record in actual.iterrows():
                        pair = mapping.get(i)
                        seen[record.actual_id].append(pair is not None)
                        if n in BUDGETS or n == len(queue):
                            history.append(
                                dict(
                                    scope=scope,
                                    route=route,
                                    model=model,
                                    budget=n,
                                    actual_id=record.actual_id,
                                    matched=pair is not None,
                                    candidate_id=queue.iloc[int(pair.site_row)].candidate_id
                                    if pair is not None
                                    else "",
                                    distance_m=pair.distance_m if pair is not None else np.nan,
                                )
                            )
                for identity, states in seen.items():
                    first[scope, model, identity] = next(
                        (i + 1 for i, yes in enumerate(states) if yes), None
                    )
                    stable[scope, model, identity] = (
                        (max([i + 1 for i, yes in enumerate(states) if not yes], default=0) + 1)
                        if states[-1]
                        else None
                    )
    pd.DataFrame(history).to_csv(output / "record_budget_status.csv", index=False)
    contribution = pd.read_csv(TRAIN / "oof_feature_contributions.csv")
    contribution["group"] = np.where(
        contribution.component.str.startswith("image__"), "image", "terrain_rf"
    )
    grouped = contribution.groupby(["candidate_id", "group"]).logit_contribution.sum().unstack()
    rows = []
    opportunities = []
    xy = np.c_[sites.geometry.x, sites.geometry.y]
    for record in truth.itertuples():
        distance = np.linalg.norm(xy - [record.geometry.x, record.geometry.y], axis=1)
        nearest = sites.iloc[int(np.argmin(distance))]
        close = sites.loc[(distance <= 20) & sites.route.eq(record.route)].copy()
        result = dict(
            actual_id=record.actual_id,
            culvert_id=str(record.canonical_culvert_id),
            route=record.route,
            longitude=gpd.GeoSeries([record.geometry], crs=32618).to_crs(4326).iloc[0].x,
            latitude=gpd.GeoSeries([record.geometry], crs=32618).to_crs(4326).iloc[0].y,
            record_road_distance_m=record.road_distance_m,
            record_road_association_ambiguous=record.road_association_ambiguous,
            candidates_within_20m=len(close),
            nearest_candidate_id=nearest.candidate_id,
            nearest_distance_m=float(distance.min()),
        )
        for scope in ("pooled", "route_local"):
            for model in ("v7", "v10"):
                result[f"{model}_{scope}_first_match_budget"] = first[
                    scope, model, record.actual_id
                ]
                result[f"{model}_{scope}_stable_match_budget"] = stable[
                    scope, model, record.actual_id
                ]
                order = ranks[scope, "ALL" if scope == "pooled" else record.route, model]
                result[f"{model}_{scope}_first_opportunity"] = min(
                    [order[c] for c in close.candidate_id], default=None
                )
        for model, col in [("v7", "existing_rf_score"), ("v10", f"audit_{PRIMARY}")]:
            if len(close):
                best = close.sort_values([col, "candidate_id"], ascending=[False, True]).iloc[0]
                result[f"{model}_best_candidate_id"] = best.candidate_id
                result[f"{model}_best_distance_m"] = best.geometry.distance(record.geometry)
                result[f"{model}_best_image_logit"] = grouped.loc[best.candidate_id, "image"]
                result[f"{model}_best_terrain_rf_logit"] = grouped.loc[
                    best.candidate_id, "terrain_rf"
                ]
                result[f"{model}_physical_evidence"] = best.get("physical_evidence", "")
        for site in close.itertuples():
            opportunities.append(
                dict(
                    actual_id=record.actual_id,
                    culvert_id=str(record.canonical_culvert_id),
                    route=record.route,
                    candidate_id=site.candidate_id,
                    physical_site_id=site.physical_site_id,
                    distance_m=site.geometry.distance(record.geometry),
                    v7_pooled_rank=ranks["pooled", "ALL", "v7"][site.candidate_id],
                    v10_pooled_rank=ranks["pooled", "ALL", "v10"][site.candidate_id],
                    v7_route_rank=ranks["route_local", record.route, "v7"][site.candidate_id],
                    v10_route_rank=ranks["route_local", record.route, "v10"][site.candidate_id],
                    rf_score=site.existing_rf_score,
                    image_score=getattr(site, "audit_image_both_four"),
                    terrain_score=getattr(site, "audit_terrain"),
                    fusion_score=getattr(site, f"audit_{PRIMARY}"),
                    image_logit_contribution=grouped.loc[site.candidate_id, "image"],
                    terrain_rf_logit_contribution=grouped.loc[site.candidate_id, "terrain_rf"],
                    physical_evidence=site.get("physical_evidence", "")
                    if hasattr(site, "get")
                    else site.physical_evidence,
                )
            )
        rows.append(result)
    records = pd.DataFrame(rows)
    for scope in ("pooled", "route_local"):
        records[f"{scope}_budget_improvement"] = (
            records[f"v7_{scope}_first_match_budget"] - records[f"v10_{scope}_first_match_budget"]
        )
    records.to_csv(output / "every_culvert_rank_diagnosis.csv", index=False)
    pd.DataFrame(opportunities).to_csv(output / "culvert_candidate_opportunities.csv", index=False)
    return records


def operational_faults(sites, manifest, output):
    tests = []
    subset = sites.head(4).copy()
    reference = predict(subset, manifest, TRAIN / "checkpoint.joblib").set_index("candidate_id")
    for name, changed in [
        ("all_images_missing", manifest.iloc[:0]),
        (
            "one_context_missing",
            manifest.loc[
                ~(
                    manifest.candidate_id.eq(subset.iloc[0].candidate_id)
                    & manifest.context_side_m.eq(30)
                )
            ],
        ),
    ]:
        result = predict(subset, changed, TRAIN / "checkpoint.joblib")
        ok = result.ranking_fallback.all() and result.original_v7_rank.tolist() == list(
            range(1, len(subset) + 1)
        )
        tests.append(
            dict(
                test=name, passed=bool(ok), observation="Whole v7 order preserved; no sites removed"
            )
        )
    tampered = manifest.copy()
    tampered.loc[tampered.candidate_id.eq(subset.iloc[0].candidate_id), "sha256"] = "bad_hash"
    result = predict(subset, tampered, TRAIN / "checkpoint.joblib")
    tests.append(
        dict(
            test="corrupted_patch_checksum",
            passed=bool(result.ranking_fallback.all()),
            observation="Checksum failure triggers whole-request fallback",
        )
    )
    renamed = subset.copy()
    mapping = {c: f"audit_identity_{i}" for i, c in enumerate(subset.candidate_id)}
    physical = {c: f"physical_audit_{i}" for i, c in enumerate(subset.physical_site_id)}
    renamed.candidate_id = renamed.candidate_id.map(mapping)
    renamed.physical_site_id = renamed.physical_site_id.map(physical)
    renamed["route"] = "unseen_name"
    renamed["label"] = 123
    renamed["actual_id"] = "forbidden"
    renamed["longitude"] = 999
    relabeled = manifest.loc[manifest.candidate_id.isin(mapping)].copy()
    relabeled.candidate_id = relabeled.candidate_id.map(mapping)
    relabeled.physical_site_id = relabeled.physical_site_id.map(physical)
    relabeled["label"] = 999
    relabeled["label_eligible"] = False
    result = predict(renamed, relabeled, TRAIN / "checkpoint.joblib").set_index("candidate_id")
    same = np.allclose(
        reference.loc[subset.candidate_id, "combined_score"],
        result.loc[[mapping[c] for c in subset.candidate_id], "combined_score"],
        rtol=0,
        atol=1e-14,
    )
    tests.append(
        dict(
            test="identity_route_label_perturbation",
            passed=bool(same),
            observation="Consistent renaming of joins and arbitrary label/coordinate metadata leave scores unchanged",
        )
    )
    import rasterio

    original_open = rasterio.open
    first_source = next(iter(json.loads((CACHE / "source_manifest.json").read_text()).values()))[
        "raster"
    ]["path"]

    def missing_source(path, *args, **kwargs):
        if str(path) == first_source:
            raise FileNotFoundError("Audit-simulated unavailable original source tile")
        return original_open(path, *args, **kwargs)

    try:
        with patch.object(rasterio, "open", missing_source):
            acquire_contexts(subset, gpd.read_parquet(CORRIDORS), output / "source_failure_probe")
        tests.append(
            dict(
                test="missing_original_source_with_cached_patches",
                passed=True,
                observation="Cached patches reused successfully",
            )
        )
    except FileNotFoundError as exc:
        tests.append(
            dict(
                test="missing_original_source_with_cached_patches",
                passed=False,
                observation=str(exc) + "; pipeline aborts before fallback despite reusable patches",
            )
        )
    pd.DataFrame(tests).to_csv(output / "operational_fault_tests.csv", index=False)
    return tests


def audit(output):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "AUDIT_RESULT.json").exists():
        raise FileExistsError("Use a new audit directory; completed audits are immutable")
    protected = {str(p): digest(p) for p in TRAIN.rglob("*") if p.is_file()}
    # Also protect the baseline, RF, inventories and frozen artifacts.
    protected.update(json.loads((TRAIN / "INPUT_HASHES.json").read_text()))
    frozen = json.loads(
        (
            ROOT
            / "reports/experiments/v7_frozen_validation_checkpoint_20261031/ARTIFACT_MANIFEST.json"
        ).read_text()
    )["artifacts"]
    protected.update({str(ROOT / r["path"]): r["sha256"] for r in frozen.values()})
    save_json(output / "PROTECTED_BEFORE.json", protected)
    manifest = pd.read_csv(TRAIN / "training_manifest.csv")
    raw = (
        gpd.read_parquet(V7)
        .to_crs(32618)
        .set_index("candidate_id")
        .loc[manifest.candidate_id]
        .reset_index()
    )
    for col in ("label", "label_eligible", "label_status", "quarantined"):
        raw[col] = manifest[col].to_numpy()
    patches = pd.read_csv(CACHE / "patch_manifest.csv")
    features, image_audit = extract_features(raw, patches)
    assert image_audit.imagery_usable.all()
    stored = pd.read_parquet(TRAIN / "inference_features.parquet")
    np.testing.assert_allclose(features, stored, rtol=0, atol=1e-12, equal_nan=True)
    saved = (
        gpd.read_parquet(TRAIN / "ranked_v10_oof.parquet")
        .set_index("candidate_id")
        .loc[raw.candidate_id]
    )
    folds = joblib.load(TRAIN / "route_fold_models.joblib")
    full = joblib.load(TRAIN / "checkpoint.joblib")
    splits = list(route_splits(raw, raw.label_eligible.to_numpy(bool)))
    split_manifest = pd.read_csv(TRAIN / "split_manifest.csv")
    fold_checks = []
    leakage = []
    scores = []
    for route, train, held, separation in splits:
        train_ids = set(raw.iloc[train].candidate_id)
        held_ids = set(raw.iloc[held].candidate_id)
        assert train_ids == set(
            split_manifest.loc[
                split_manifest.held_route.eq(route) & split_manifest.role.eq("train"),
                "candidate_id",
            ]
        )
        a = patches.loc[patches.candidate_id.isin(train_ids)]
        b = patches.loc[patches.candidate_id.isin(held_ids)]
        boxes_a = [box(*json.loads(bounds)) for bounds in a.bounds]
        boxes_b = [box(*json.loads(bounds)) for bounds in b.bounds]
        overlaps = sum(x.intersects(y) for x in boxes_a for y in boxes_b)
        sources_a = {v for values in a.source_ids for v in json.loads(values)}
        sources_b = {v for values in b.source_ids for v in json.loads(values)}
        leakage.append(
            dict(
                train_route="NY28" if route == "NY214" else "NY214",
                held_route=route,
                training_sites=len(train),
                training_positive=int(raw.iloc[train].label.eq(1).sum()),
                training_negative=int(raw.iloc[train].label.eq(0).sum()),
                held_candidate_sites=len(held),
                held_labeled_sites=int(raw.iloc[held].label.notna().sum()),
                candidate_identity_overlap=len(train_ids & held_ids),
                physical_identity_overlap=len(
                    set(raw.iloc[train].physical_site_id) & set(raw.iloc[held].physical_site_id)
                ),
                patch_sha_overlap=len(set(a.sha256) & set(b.sha256)),
                patch_footprint_overlaps=overlaps,
                source_tile_overlap=len(sources_a & sources_b),
                minimum_site_separation_m=float(separation[train].min()),
            )
        )
        assert overlaps == 0 and not set(a.sha256) & set(b.sha256) and not train_ids & held_ids
        for variant in VARIANTS:
            model = folds[f"{variant}:{route}"]
            error = assert_fold_preprocessing(model, features.iloc[train])
            stationarity = model_stationarity(
                model, features.iloc[train], raw.iloc[train].label.to_numpy()
            )
            predicted = model.predict_proba(features.iloc[held])[:, 1]
            expected = saved.iloc[held][f"oof_{variant}"].to_numpy()
            np.testing.assert_allclose(predicted, expected, rtol=0, atol=1e-12)
            raw.loc[held, f"audit_{variant}"] = predicted
            fold_checks.append(
                dict(
                    variant=variant,
                    held_route=route,
                    training_moment_max_error=error,
                    training_objective_gradient_max=stationarity,
                    maximum_saved_oof_score_difference=float(np.max(np.abs(predicted - expected))),
                    saved_fold_replayed=True,
                )
            )
            valid = raw.iloc[held].label.notna().to_numpy()
            y = raw.iloc[held].loc[valid, "label"]
            scores.append(
                dict(
                    model=variant,
                    scope="route_held_out",
                    held_route=route,
                    auc=roc_auc_score(y, predicted[valid]),
                    average_precision=average_precision_score(y, predicted[valid]),
                )
            )
    for variant in VARIANTS:
        raw[f"fullfit_{variant}"] = full["models"][variant].predict_proba(features)[:, 1]
        for route in ("NY214", "NY28", "ALL"):
            select = raw.label.notna() & (raw.route.eq(route) if route != "ALL" else True)
            for scope, col in [
                ("full_fit_resubstitution", f"fullfit_{variant}"),
                ("pooled_oof", f"audit_{variant}"),
            ]:
                if scope == "pooled_oof" and route != "ALL":
                    continue
                scores.append(
                    dict(
                        model=variant,
                        scope=scope,
                        held_route=route,
                        auc=roc_auc_score(raw.loc[select, "label"], raw.loc[select, col]),
                        average_precision=average_precision_score(
                            raw.loc[select, "label"], raw.loc[select, col]
                        ),
                    )
                )
    for route in ("NY214", "NY28", "ALL"):
        select = raw.label.notna() & (raw.route.eq(route) if route != "ALL" else True)
        scores.append(
            dict(
                model="v7",
                scope="historically_exposed_rf",
                held_route=route,
                auc=roc_auc_score(raw.loc[select, "label"], raw.loc[select, "existing_rf_score"]),
                average_precision=average_precision_score(
                    raw.loc[select, "label"], raw.loc[select, "existing_rf_score"]
                ),
            )
        )
    pd.DataFrame(fold_checks).to_csv(output / "fold_replay_and_preprocessing.csv", index=False)
    pd.DataFrame(leakage).to_csv(output / "fold_leakage_checks.csv", index=False)
    pd.DataFrame(scores).to_csv(output / "classification_metrics.csv", index=False)
    truth = gpd.read_parquet(TRUTH).to_crs(32618)
    roads = gpd.read_parquet(CORRIDORS).to_crs(32618)
    columns = {
        "v7": "existing_rf_score",
        **{v: f"audit_{v}" for v in VARIANTS},
        "v10_fullfit_resubstitution": f"fullfit_{PRIMARY}",
    }
    metrics, matches = retrieval(raw, columns, truth, roads)
    metrics.to_csv(output / "pooled_budget_metrics.csv", index=False)
    matches.to_csv(output / "one_to_one_matches.csv", index=False)
    local = []
    for route in ("NY214", "NY28"):
        actual = truth.loc[truth.route.eq(route)]
        available = raw.loc[raw.route.eq(route)]
        km = roads.loc[roads.route.eq(route)].length.sum() / 1000
        for model, column in columns.items():
            queue = available.sort_values([column, "candidate_id"], ascending=[False, True])
            for budget in BUDGETS:
                current = queue.head(budget)
                pairs = evaluate_queue(current, actual)
                local.append(
                    dict(
                        model=model,
                        route=route,
                        requested_budget=budget,
                        predicted_sites=len(current),
                        available_sites=len(available),
                        matched=len(pairs),
                        recall=len(pairs) / len(actual),
                        matched_recommendation_precision=len(pairs) / len(current),
                        verified_false_positives=int(current.label.eq(0).sum()),
                        uncertain_sites=int(current.label.isna().sum()),
                        quarantined_sites=int(current.quarantined.sum()),
                        median_localization_error_m=pairs.distance_m.median()
                        if len(pairs)
                        else None,
                        sites_per_road_km=len(current) / km,
                    )
                )
    pd.DataFrame(local).to_csv(output / "route_local_budget_metrics.csv", index=False)
    records = record_diagnostics(raw, truth, output)
    faults = operational_faults(raw, patches, output)
    raw.to_parquet(output / "replayed_candidate_scores.parquet", index=False)
    after = {p: digest(Path(p)) for p in protected}
    assert after == protected
    save_json(
        output / "AUDIT_RESULT.json",
        dict(
            models_trained=0,
            fold_models_replayed=len(fold_checks),
            cached_patches_verified=len(patches),
            all_reported_oof_scores_reproduced=True,
            fold_preprocessing_verified=True,
            protected_artifacts_unchanged=True,
            inventory_records_diagnosed=len(records),
            independent_validation_corridors=0,
            promote_v10=False,
            operational_fault_tests=faults,
        ),
    )
    print(json.dumps(json.loads((output / "AUDIT_RESULT.json").read_text()), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    with (
        patch.object(Pipeline, "fit", forbidden_fit),
        patch.object(LogisticRegression, "fit", forbidden_fit),
        patch.object(PCA, "fit", forbidden_fit),
        patch.object(PCA, "fit_transform", forbidden_fit),
        patch.object(StandardScaler, "fit", forbidden_fit),
    ):
        audit(args.output)
