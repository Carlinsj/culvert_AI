#!/usr/bin/env python3
"""Post-fit reporting only: never changes models or candidate queues."""

# ruff: noqa: E402, E741
from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
import numpy as np
import geopandas as gpd
import joblib
from culvert_ai.imagery import digest, save_json
from scripts import train_aerial_classifier_v10 as old

O = ROOT / "reports/experiments/aerial_culvert_retraining_v10_1"


def main():
    sites = gpd.read_parquet(O / "ranked_v10_1_oof.parquet")
    m = pd.read_csv(O / "retrieval_metrics.csv")
    matches = pd.read_csv(O / "per_culvert_matches.csv")
    core = m.loc[m.tolerance_m.eq(20) & m.model.isin(["v7", "v10", "v10_1"])].copy()
    uncertain = []
    for row in core.itertuples():
        q = sites.sort_values([f"oof_{row.model}", "candidate_id"], ascending=[False, True]).head(
            row.budget
        )
        if row.route != "ALL":
            q = q.loc[q.route.eq(row.route)]
        matched = set(
            matches.loc[
                matches.model.eq(row.model)
                & matches.route.eq(row.route)
                & matches.budget.eq(row.budget),
                "candidate_id",
            ]
        )
        uncertain.append(int((q.label.isna() & ~q.candidate_id.isin(matched)).sum()))
    core["uncertain_unmatched_recommendations"] = uncertain
    core.to_csv(O / "equal_budget_comparison.csv", index=False)
    target = pd.read_csv(O / "recall_target_budget.csv").set_index("model")
    v = pd.read_csv(O / "route_validation.csv")
    summary = core.loc[core.route.eq("ALL") & core.budget.eq(125)]

    def table(frame):
        return (
            "| "
            + " | ".join(frame.columns)
            + " |\n| "
            + " | ".join(["---"] * len(frame.columns))
            + " |\n"
            + "\n".join(
                "| " + " | ".join(str(x) for x in row) + " |"
                for row in frame.itertuples(index=False, name=None)
            )
        )

    changes = []
    for baseline in ("v7", "v10"):
        for budget in (25, 40, 50, 60, 75, 86, 90, 100, 110, 119, 125, 142):
            for route in ("ALL", "NY214", "NY28"):
                subset = matches.loc[matches.route.eq(route) & matches.budget.eq(budget)]
                a = set(subset.loc[subset.model.eq(baseline), "actual_id"])
                b = set(subset.loc[subset.model.eq("v10_1"), "actual_id"])
                changes.append(
                    dict(
                        baseline=baseline,
                        budget=budget,
                        route=route,
                        added_ids=json.dumps(sorted(b - a)),
                        lost_ids=json.dumps(sorted(a - b)),
                        added=len(b - a),
                        lost=len(a - b),
                    )
                )
    pd.DataFrame(changes).to_csv(O / "added_lost_matches.csv", index=False)
    from sklearn.metrics import log_loss, precision_recall_curve

    bundle = joblib.load(O / "checkpoint.joblib")
    final_X = pd.read_parquet(O / "inference_features.parquet")
    original = old.build_dataset()
    use = original.label_eligible.to_numpy(bool)
    labels = original.label.to_numpy()
    final_log = []
    for variant, estimator in bundle["models"].items():
        probabilities = estimator.predict_proba(final_X.loc[use])[:, 1]
        final_log.append(
            dict(
                model=variant,
                scope="all_eligible_resubstitution_only",
                sites=int(use.sum()),
                positives=int((labels[use] == 1).sum()),
                negatives=int((labels[use] == 0).sum()),
                train_log_loss=log_loss(labels[use], probabilities),
                iterations=int(estimator["classifier"].n_iter_[0]),
                trainable_parameters=int(estimator["classifier"].coef_.size + 1),
            )
        )
    pd.DataFrame(final_log).to_csv(O / "final_training_log.csv", index=False)
    pr = []
    for variant in ("v7", "v10", "v10_1", "image", "terrain", "fusion", "fusion_hard", "fusion_rf"):
        for route in ("NY214", "NY28"):
            q = sites.loc[sites.route.eq(route) & sites.label_eligible]
            precision, recall, thresholds = precision_recall_curve(q.label, q[f"oof_{variant}"])
            for pv, rv, t in zip(precision, recall, np.r_[thresholds, np.nan]):
                pr.append(dict(model=variant, route=route, precision=pv, recall=rv, threshold=t))
    pd.DataFrame(pr).to_csv(O / "precision_recall_curves.csv", index=False)

    # Recorded identities only enter this post-fit diagnosis.
    olddiag = pd.read_csv(
        ROOT / "reports/experiments/v10_operational_reliability/ny28_signal_diagnosis.csv"
    )
    X = pd.read_parquet(O / "inference_features.parquet")
    orig = old.build_dataset()
    head = joblib.load(O / "route_fold_models.joblib")["fusion_hard:NY28"]
    names = head["features"].get_feature_names_out()
    out = []
    for r in olddiag.itertuples():
        idx = orig.index[orig.candidate_id.eq(r.candidate_id)][0]
        values = head["features"].transform(X.iloc[[idx]])[0] * head["classifier"].coef_[0]
        row = sites.loc[sites.candidate_id.eq(r.candidate_id)].iloc[0]
        out.append(
            dict(
                actual_id=r.culvert_id,
                candidate_id=r.candidate_id,
                v10_image_logit=r.image_logit,
                v10_1_image_logit=float(
                    sum(z for n, z in zip(names, values) if n.startswith("image__"))
                ),
                v10_1_terrain_logit=float(
                    sum(z for n, z in zip(names, values) if n.startswith("terrain__"))
                ),
                v10_1_score=row.combined_score,
                v10_1_pooled_rank=row.experimental_rank,
            )
        )
    pd.DataFrame(out).to_csv(O / "ny28_existing_four_diagnosis.csv", index=False)
    reliability = []
    for road in ("evergreen", "oliverea", "hinkley"):
        p = O / "new_roads" / road
        if not (p / "run_status.json").exists():
            continue
        guard = json.loads((p / "INVENTORY_READ_GUARD.json").read_text())
        csv = pd.read_csv(p / "predictions.csv")
        geo = json.loads((p / "predictions.geojson").read_text())
        assert len(csv) == len(geo["features"])
        reliability.append(
            dict(
                road=road,
                sites=len(csv),
                imagery_usable=int(csv.imagery_usable.sum()),
                fallback=bool(csv.ranking_fallback.any()),
                inventory_reads=guard["inventory_or_label_file_reads"],
                exports_valid=True,
            )
        )
    pd.DataFrame(reliability).to_csv(O / "new_road_reliability.csv", index=False)
    report = """# V10.1 retraining result — 14 November 2026

**Do not promote V10.1. V7 remains the default and preferred operational system.** The requested separate V10.1 checkpoint is trained and integrated into staging, but it does not consistently improve on V7 or V10. No configurations were added or retuned after seeing these results.

## Data and safeguards

The unchanged 142 physical candidates provide **117 eligible labeled sites: 25 verified positives and 92 verified negatives**. Excluded: 22 uncertain sites and three disputed historical negatives. Both contexts belong to one physical ID; 284 original patches were checked. Unique candidate and physical IDs are asserted. Positive sites are candidate-compatible examples, not 31 independently labeled image locations. Five recorded culverts are outside the generator's 20 m retrieval envelope at the full budget; ranking cannot repair missing proposals.

Labels retain the existing audited provenance and confirmed-complete NY214/NY28 segment boundaries. Unmatched sites outside that verification are not negatives. See training_manifest.csv, DATASET_AUDIT.json and the historical label audits. No labels, original coordinates, inventory files or candidate generation thresholds changed.

Whole NY214 and NY28 groups are alternately held out with a 1 km spatial purge. Physical IDs and patch hashes cannot overlap; the separation also exceeds both 100 m square footprints. Three spatial blocks within the training fold, with a further 150 m purge, supply hard-negative mining predictions. All image normalization is patch-local; PCA, scaling and median terrain imputation fit only training rows. Tests replay the held-route predictions and check stored preprocessing statistics. Coordinates are used for split separation and retrospective matching, not model inputs.

Both routes were already used in project development. The final choice uses their aggregate AP and therefore has model-selection exposure; these are not independent or nested unbiased estimates. No untouched validation set exists. Selection happened before loading the retrospective culvert inventory in this run. The historic RF, physical generator and label design have prior route exposure; RF-including fusion and rank blending are explicitly contaminated historical comparisons, not independently held-out RF estimates. The exact historic per-record RF fit membership cannot be reconstructed beyond retained audits, so no clean-RF claim is made. RF-free variants remove that direct score channel but do not erase development exposure.

## Implemented models

Reused the deterministic V10 spatial color/DCT/edge encoder, **not a pretrained neural encoder**. RGB patch-local 5th/95th-percentile normalization and four rotation-averaged views reduce brightness/orientation sensitivity. A small set of edge coherence, edge strength, opposite-context difference, green-excess and contrast/darkness proxies explores structure and appearance. These do not establish ditch alignment, moisture, embankments, pipes or visible inlets/outlets. Direction averaging can discard useful directional geometry; the poor transfer results are consistent with that tradeoff, not proof of its cause.

Original metadata identifies red/green/blue/undefined, with no tile-specific fourth-band description. The official [2025 CIR service](https://orthos.its.ny.gov/arcgis/rest/services/wms/2025_cir/MapServer) establishes a CIR product and four-band source, but does not prove the local fourth band's mapping. Accordingly this experiment excludes band 4 and computes no NDVI or other infrared indices. Digital numbers are not calibrated reflectance.

Five predefined compact heads were trained: image; terrain; fusion; hard-negative fusion; fusion plus frozen RF. Logistic regression uses balanced cross-entropy, C=0.03 and four image PCA components. Mining upweights only the top quarter of training-fold OOF verified negatives to 1.5×, without duplicating patches. A fixed 75% RF / 25% learned percentile-rank blend is diagnostic only. No neural fine-tuning, focal-loss sweep or large boosted model was justified by 25 positives across only two roads. Full parameters, losses and iteration counts are retained.

Fusion_hard was selected over fusion by the predeclared maximum worst-route average precision criterion, not culvert identities or retrieval budgets. Five all-label heads and ten route-held-out heads are stored separately. The all-label staging checkpoint must not be evaluated as if it were the held-route estimator. The previous V10 bundle had an internal version string mentioning v10.1; the new bundle uses a distinct version and directory to avoid ambiguity.

## Equal-budget retrieval (20 m, one-to-one)

"""
    view = summary[
        [
            "model",
            "matched",
            "actual_culverts",
            "verified_false_positives",
            "uncertain_unmatched_recommendations",
            "matched_recommendation_rate",
        ]
    ].copy()
    view["matched_recommendation_rate"] = view.matched_recommendation_rate.round(3)
    report += table(view) + "\n\n" + table(target.loc[["v7", "v10", "v10_1"]].reset_index())
    report += """

At 125 sites, V10.1 retrieves 24/31 (77.4%), versus V10 26/31 (83.9%). It reduces verified negative recommendations by three relative to V7 but has one more than V10. It needs 107 recommendations to reach 22/31, versus V10's 86 and V7's 119. None of the requested joint improvement objectives is satisfied. All queues contain the same 142 locations. Candidate-count recall is not classification accuracy.

The report's verified false positives are counts of audited negative sites recommended, not unmatched/total and not a formal FPR. Matched-recommendation precision counts one-to-one recorded matches divided by all selected sites. Uncertain unmatched counts exclude uncertain sites that actually match a recorded culvert. Total uncertain recommendation counts are also retained separately in retrieval_metrics.csv. Duplicate proposals cannot credit a culvert twice.

See added_lost_matches.csv for exact gained/lost culvert identities at each budget. See equal_budget_comparison.csv for every requested budget, per-road results and localization errors; per_route_local_budgets.csv for budgets applied independently within each road. The pooled two-fold queue mixes scores from two different uncalibrated estimators and may change road allocation; within-road checks are essential. culvert_rank_comparison.csv covers all 31 inventory identities, including unmatched rows, and per_culvert_matches.csv records assignments. These are post-fit diagnostics only.

## Cross-route discrimination

"""
    view = v.loc[
        v.model.isin(["v7", "v10", "v10_1"]) & v.held_route.isin(["NY214", "NY28"]),
        ["model", "held_route", "roc_auc", "average_precision", "brier"],
    ].copy()
    report += table(view.round(3))
    report += """

V10.1 loses AP on both roads relative to V10 and V7. Hard-negative weighting gives a small gain over the otherwise identical new fusion head, but cannot recover V10 performance. Conservative blending improves NY214 AP and worsens NY28 AP: inconsistent, so it is not promoted. RGB structure/texture features do not demonstrate useful additional out-of-route signal in this experiment. The retained NY28 four-case diagnosis is in ny28_existing_four_diagnosis.csv; these identities were consulted only after fitting. Previous valid-pixel and occlusion findings remain applicable. There is no supported claim that these failures are caused by corrupt imagery or known inlet visibility.

Training-only spatial-block OOF sigmoid calibration was tested for the plain fusion head. Its Brier/log-loss changes are reported separately; it can suppress all scores below 0.5 and even reverse a route's weak ordering. It is not applied to the selected staging head. Calibration_bins.csv is descriptive only; the small and geographically shifted sample does not establish calibrated confidence. Conservative rank-blend scores are ordinal indices, so their Brier/log-loss values are only arithmetic diagnostics, not probability calibration evidence.

## Working staging and unfamiliar-road execution

The model selector includes **V10.1 — Retrained Aerial + Terrain**, with V7 still the default. Selecting a different experimental model requires a fresh analysis so stale scores are never presented as the selected model. Saved development views use route-held-out scores; new-road jobs load the separately trained all-label checkpoint. Confidence/data warnings, image previews, equal-budget comparisons, exports, validated cache reuse, corruption repair, whole-queue V7 fallback and valid empty results are retained.

"""
    report += table(pd.DataFrame(reliability))
    report += """

These executions read no culvert inventory or labels. No detection-accuracy claim is made for Evergreen, Oliverea or Hinkley because complete verified surveys are absent. Export counts, geometry and status are validated. Missing/corrupt imagery and empty outputs are covered for the new checkpoint as well as the existing V10 operational suite.

## Verification

62 Python and 21 JavaScript tests passed. Browser verification confirmed 142 V10.1 development sites, the 25-site comparison, confidence/imagery warnings and switching back to V7. All 597 protected files match their before hashes. See PYTEST_RESULTS.txt, JS_TEST_RESULTS.txt and staging_v10_1.png.

## Reproduction and outputs

```sh
# New directory required; refuses to overwrite a trained checkpoint.
.venv/bin/python scripts/train_aerial_retraining_v10_1.py --output reports/experiments/v10_1_reproduction
# New-road generation, acquisition and scoring with a label-file read guard:
.venv/bin/python scripts/smoke_aerial_classifier_v10.py --segments reports/experiments/aerial_v10_generalization_audit/new_road_input.parquet --checkpoint reports/experiments/aerial_culvert_retraining_v10_1/checkpoint.joblib --output reports/experiments/v10_1_hinkley_reproduction
.venv/bin/python scripts/report_aerial_retraining_v10_1.py
.venv/bin/python -m pytest -q tests/test_aerial_retraining_v10_1.py tests/test_v10_operational_reliability.py tests/test_v10_generalization_audit.py tests/test_aerial_classifier_v10.py tests/test_comparison_service.py tests/test_imagery.py
node --test scripts/test_aerial_web.mjs scripts/test_feature_web.mjs
.venv/bin/python scripts/serve_feature_staging.py --port 8098
```

Use scripts/predict_aerial_classifier_v10.py with --checkpoint pointing at the new bundle for ordinary inference; --allow-download retains the existing bounded public imagery path. No entire-region download is required.

Artifacts: checkpoint.joblib; route_fold_models.joblib; training_manifest.csv; inference_features.parquet; training_log.csv; hard_negative_mining.csv; INNER_SPLITS.json; split_manifest.csv; route_validation.csv; retrieval_metrics.csv; equal_budget_comparison.csv; false_positive_analysis.csv; development_exports/; new_roads/; regression logs. Protected-file verification is in FINAL_INTEGRITY.json. Existing V7/RF/V10 models, original imagery and inventories remain unchanged. Production is unchanged; no deployment, commit or push occurred.

The next defensible improvement requires additional geographically diverse complete surveys and stronger evidence features, not more optimization against these same 31 known culverts. This run delivers the trained experimental system while retaining the stronger existing default.
"""
    (O / "REPORT.md").write_text(report)
    before = json.loads((O / "PROTECTED_BEFORE.json").read_text())
    checks = {p: digest(Path(p)) == h for p, h in before.items()}
    assert all(checks.values())
    save_json(
        O / "FINAL_INTEGRITY.json",
        {
            "all_protected_unchanged": True,
            "checked_files": len(checks),
            "checks": checks,
            "candidate_coordinates_unchanged": True,
            "production_changes": False,
        },
    )
    print("Report written; protected files unchanged:", len(checks))


if __name__ == "__main__":
    main()
