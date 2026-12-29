#!/usr/bin/env python3
"""Build human-readable V10 audit evidence from saved audit tables; never fit."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/experiments/aerial_v10_generalization_audit"


def table(frame):
    lines = [
        "| " + " | ".join(str(c) for c in frame.columns) + " |",
        "| " + " | ".join("---" for _ in frame.columns) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append(
            "| " + " | ".join("—" if pd.isna(v) else str(v).replace("|", "/") for v in row) + " |"
        )
    return "\n".join(lines)


def number(value):
    return "unmatched" if pd.isna(value) else str(int(value))


def main():
    records = pd.read_csv(OUT / "every_culvert_rank_diagnosis.csv")
    opportunities = pd.read_csv(OUT / "culvert_candidate_opportunities.csv")
    report = [
        "# Every culvert: rank and physical-opportunity diagnosis",
        "",
        "13 November 2026. All 31 records are retained. Ranks below mean the first recommendation budget at which the record obtains a one-to-one match within 20 m, not a ground-truth-guided candidate placement. First and stable matching budgets agree for these records. Pooled and route-local ranks answer different questions. Signed logit contributions describe the saved model mathematically; they are not causal physical explanations.",
        "",
        "Seventeen records improve and nine deteriorate in pooled order; five remain unrepresented. Within their own routes, thirteen improve and thirteen deteriorate. The full candidate population and coordinates do not change.",
    ]
    compact = []
    for r in records.itertuples():
        compact.append(
            {
                "Culvert": r.culvert_id,
                "Route": r.route,
                "Pooled v7 → v10": f"{number(r.v7_pooled_first_match_budget)} → {number(r.v10_pooled_first_match_budget)}",
                "Local v7 → v10": f"{number(r.v7_route_local_first_match_budget)} → {number(r.v10_route_local_first_match_budget)}",
                "Closest site (m)": round(r.nearest_distance_m, 2),
            }
        )
    report += ["", table(pd.DataFrame(compact)), ""]
    for r in records.itertuples():
        report += [f"## {r.culvert_id} — {r.route} ({r.actual_id})", ""]
        if r.candidates_within_20m == 0:
            interpretation = (
                "Ground-truth road association is already flagged ambiguous"
                if r.record_road_association_ambiguous
                else "Saved route association is not flagged ambiguous, but position uncertainty remains unquantified"
            )
            report += [
                f"No physical proposal lies within 20 m. Nearest proposal is {r.nearest_distance_m:.2f} m away; recorded location is {r.record_road_distance_m:.2f} m from the surveyed road. {interpretation}. Neither ranking can recover this record at the primary tolerance; this is a representation/localization or reference-location issue, not an image-ranking failure. No coordinate or label adjustment was made.",
                "",
            ]
            continue
        global_change = r.pooled_budget_improvement
        local_change = r.route_local_budget_improvement
        if global_change > 0 and local_change < 0:
            explanation = "Pooled improvement masks a worse within-route position; cross-route allocation helps this record."
        elif global_change < 0 and local_change > 0:
            explanation = "Pooled deterioration occurs despite a better within-route position; cross-route allocation hurts this record."
        elif global_change > 0:
            explanation = "The record improves within its road and in the pooled queue."
        else:
            explanation = "The record deteriorates within its road and in the pooled queue; this is not solely cross-route allocation."
        report += [
            f"Pooled first-match budget: **{number(r.v7_pooled_first_match_budget)} → {number(r.v10_pooled_first_match_budget)}**. Route-local: **{number(r.v7_route_local_first_match_budget)} → {number(r.v10_route_local_first_match_budget)}**. {explanation} There are {r.candidates_within_20m} proposals within 20 m.",
            "",
        ]
        choices = opportunities.loc[opportunities.actual_id.eq(r.actual_id)]
        display = choices[
            [
                "candidate_id",
                "distance_m",
                "v7_pooled_rank",
                "v10_pooled_rank",
                "image_score",
                "terrain_score",
                "fusion_score",
                "image_logit_contribution",
                "terrain_rf_logit_contribution",
            ]
        ].copy()
        for col in [
            "distance_m",
            "image_score",
            "terrain_score",
            "fusion_score",
            "image_logit_contribution",
            "terrain_rf_logit_contribution",
        ]:
            display[col] = display[col].round(3)
        report += [
            table(display),
            "",
            f"Physical evidence retained for V10’s earliest available proposal: `{str(r.v10_physical_evidence)}`",
            "",
            "The signed image and terrain/RF contributions are relative to the training fold’s preprocessing baseline and exclude the intercept. Separate image-only/terrain-only scores are from separately trained saved heads, so they should not be added. Imagery may obscure a true crossing; a score does not establish presence or absence of a pipe.",
            "",
        ]
    (OUT / "CULVERT_DIAGNOSES.md").write_text("\n".join(report))
    metrics = pd.read_csv(OUT / "pooled_budget_metrics.csv")
    rows = []
    for budget in sorted(metrics.budget.unique()):
        q = metrics.loc[
            metrics.budget.eq(budget) & metrics.route.eq("ALL") & metrics.tolerance_m.eq(20)
        ].set_index("model")
        a = q.loc["v7"]
        b = q.loc["fusion_both_four"]
        rows.append(
            {
                "Budget": budget,
                "Matches v7 → v10": f"{int(a.matched)} → {int(b.matched)}",
                "Recall v7 → v10": f"{100 * a.recall:.1f}% → {100 * b.recall:.1f}%",
                "Verified FP v7 → v10": f"{int(a.verified_false_positives)} → {int(b.verified_false_positives)}",
                "Uncertain v7 → v10": f"{int(a.uncertain_recommendations)} → {int(b.uncertain_recommendations)}",
                "Match precision v7 → v10": f"{100 * a.matched_recommendation_rate:.1f}% → {100 * b.matched_recommendation_rate:.1f}%",
            }
        )
    (OUT / "EQUAL_BUDGET_COMPARISON.md").write_text(
        "# Equal-budget comparison\n\nOne-to-one matches within 20 m, fixed 142-site population, 31 surveyed records. Uncertain includes quarantined sites; neither is counted as verified negative. Match precision is matched recommendations divided by all recommendations, not precision restricted to labeled sites.\n\n"
        + table(pd.DataFrame(rows))
        + "\n\nFull route contributions to each pooled budget are in `pooled_budget_metrics.csv`; true equal budgets within each road, capped at its available population, are in `route_local_budget_metrics.csv`. All original requested budgets are included. Localization errors, density and 10/15/20/25/40 m sensitivity are retained.\n"
    )
    scores = pd.read_csv(OUT / "classification_metrics.csv")
    rows = []
    for model in [
        "v7",
        "image_30_rgb",
        "image_100_rgb",
        "image_both_rgb",
        "image_both_four",
        "terrain_no_rf",
        "terrain",
        "fusion_30_four",
        "fusion_100_four",
        "fusion_both_rgb",
        "fusion_both_four",
        "fusion_both_four_no_rf",
    ]:
        scope = "historically_exposed_rf" if model == "v7" else "route_held_out"
        q = scores.loc[scores.model.eq(model) & scores.scope.eq(scope)].set_index("held_route")
        rows.append(
            {
                "Model": model,
                "NY28 → NY214 AUC / AP": f"{q.loc['NY214', 'auc']:.3f} / {q.loc['NY214', 'average_precision']:.3f}",
                "NY214 → NY28 AUC / AP": f"{q.loc['NY28', 'auc']:.3f} / {q.loc['NY28', 'average_precision']:.3f}",
            }
        )
    (OUT / "ABLATION_AUDIT.md").write_text(
        "# Out-of-route contribution of image and terrain inputs\n\nSaved fold models replayed without fitting or tuning. V7 is a historically exposed frozen RF, not a newly route-trained RF. AUC measures pairwise ordering across labeled sites; average precision (AP) is sensitive to ordering near the top.\n\n"
        + table(pd.DataFrame(rows))
        + """\n
RGB image-only features show some transfer signal (AUC about 0.62 on both roads), but their AP is below V7 on both roads. The fourth channel improves image-only NY214 AUC/AP slightly and worsens NY28. Adding the fourth channel to RGB fusion reduces NY28 AUC from 0.715 to 0.675 and AP from 0.297 to 0.263, while improving NY214 modestly. Its semantics remain unverified; no NIR or NDVI claim is justified.

Terrain-only learned heads are weak: NY214 AUC below 0.50 and NY28 around 0.57. Fusion improves NY28 AUC over either image-only or terrain-only, but the primary four-channel fusion has worse AP than V7 in both directions. Removing the frozen RF barely changes fusion results, indicating that its incremental contribution to this head is small; this does not undo historical route exposure in the generator or design decisions.

Both image contexts outperform the 100 m-only fusion on these diagnostics. These results are mixed, not a transferable component ranking. No new model, calibration, operating threshold or post-hoc winning ablation was selected. Full local-budget retrieval for every variant is in `route_local_budget_metrics.csv`.
"""
    )


if __name__ == "__main__":
    main()
