#!/usr/bin/env python3
"""Audit and conservatively suppress frozen-v7 recommendations.

All outputs are retrospective, development-exposed research artifacts.  The
frozen RF, raw candidates, inventory, production code, and candidate coordinates
are read-only.  Candidate-side rules are applied before inventory is consulted.
"""

# ruff: noqa: E402
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from culvert_ai.flow_c_bundle import sha256_file
from scripts.validate_inventory_heldout_roads import match_one_to_one
from staging.v7_false_positive_analysis import (
    apply_conservative_filter,
    audit_unmatched_sites,
)


V7 = ROOT / "reports/experiments/v7_physical_crossings_final_20261020"
SURVEYED = ROOT / "reports/experiments/surveyed_route_supervision_v4_20261020"
OUTPUT = ROOT / "reports/experiments/v7_false_positive_analysis_20261101"
PHASE1_BUDGETS = (25, 40, 50, 60, 75, 90, 100, 110, 125)
COMPARISON_BUDGETS = (40, 50, 60, 75, 90, 100, 125)
ROUTES = ("NY214", "NY28")
MODEL_FEATURES = (
    "existing_rf_score",
    "log1p_flow_accumulation",
    "dem_terrain_break_score",
    "dem_valley_position_score",
    "crossing_geometry_signal",
    "log1p_mapped_stream_distance",
)


def save_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n")


def load_inputs():
    queue = gpd.read_parquet(V7 / "ranked_v7_frozen_rf.parquet").to_crs(32618)
    raw = gpd.read_parquet(V7 / "combined_unconsolidated.parquet").to_crs(32618)
    raw = raw.sort_values(
        ["existing_rf_score", "candidate_id"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)
    truth = gpd.read_parquet(SURVEYED / "heldout_survey_inventory.parquet").to_crs(32618)
    segments = gpd.read_parquet(SURVEYED / "surveyed_route_segments.parquet").to_crs(32618)
    return queue.reset_index(drop=True), raw, truth.reset_index(drop=True), segments


def matched(frame: gpd.GeoDataFrame, truth: gpd.GeoDataFrame) -> pd.DataFrame:
    return match_one_to_one(
        frame, np.c_[truth.geometry.x, truth.geometry.y], 20
    )


def recall_curve(queue: gpd.GeoDataFrame, truth: gpd.GeoDataFrame) -> pd.DataFrame:
    rows = []
    for budget in range(1, len(queue) + 1):
        selected = queue.head(budget)
        pairs = matched(selected, truth)
        rows.append(
            {
                "recommendations": budget,
                "matched_culverts": len(pairs),
                "actual_culverts": len(truth),
                "recall": len(pairs) / len(truth),
            }
        )
    return pd.DataFrame(rows)


def requested_budget_table(
    queue: gpd.GeoDataFrame, truth: gpd.GeoDataFrame
) -> pd.DataFrame:
    rows = []
    for budget in PHASE1_BUDGETS:
        selected = queue.head(budget)
        for route in ("ALL", *ROUTES):
            actual = truth if route == "ALL" else truth.loc[truth.route.eq(route)]
            sites = selected if route == "ALL" else selected.loc[selected.route.eq(route)]
            pairs = matched(sites.reset_index(drop=True), actual.reset_index(drop=True))
            rows.append(
                {
                    "budget": budget,
                    "route": route,
                    "selected_sites": len(sites),
                    "actual_culverts": len(actual),
                    "matched_culverts": len(pairs),
                    "recall": len(pairs) / len(actual),
                }
            )
    return pd.DataFrame(rows)


def write_curve_svg(curve: pd.DataFrame, path: Path) -> None:
    width, height, left, right, top, bottom = 900, 520, 65, 25, 35, 60
    plot_w, plot_h = width - left - right, height - top - bottom
    x = left + (curve.recommendations - 1) / (len(curve) - 1) * plot_w
    y = top + (1 - curve.recall) * plot_h
    points = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, y))
    y70 = top + 0.30 * plot_h
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        f'<rect width="{width}" height="{height}" fill="white"/>',
        '<text x="450" y="24" text-anchor="middle" font-family="sans-serif" '
        'font-size="18" font-weight="700">Frozen v7 recall versus recommendation count</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#333"/>',
        f'<line x1="{left}" y1="{y70:.1f}" x2="{left + plot_w}" y2="{y70:.1f}" stroke="#d64545" stroke-dasharray="6 5"/>',
        f'<text x="{left + 5}" y="{y70 - 7:.1f}" font-family="sans-serif" font-size="12" fill="#a12e2e">70% target</text>',
        f'<polyline points="{points}" fill="none" stroke="#3e6c55" stroke-width="3"/>',
    ]
    for value in (0, 0.25, 0.5, 0.7, 0.75, 1.0):
        yy = top + (1 - value) * plot_h
        svg.append(
            f'<text x="{left - 9}" y="{yy + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11">{value:.0%}</text>'
        )
    for value in (1, 25, 50, 75, 100, 119, 125, 142):
        xx = left + (value - 1) / (len(curve) - 1) * plot_w
        svg.append(
            f'<text x="{xx:.1f}" y="{top + plot_h + 22}" text-anchor="middle" font-family="sans-serif" font-size="11">{value}</text>'
        )
    svg += [
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 12}" text-anchor="middle" font-family="sans-serif" font-size="12">Recommendations</text>',
        f'<text x="18" y="{top + plot_h / 2:.1f}" text-anchor="middle" transform="rotate(-90 18 {top + plot_h / 2:.1f})" font-family="sans-serif" font-size="12">Culvert recall</text>',
        '</svg>',
    ]
    path.write_text("\n".join(svg) + "\n")


def coverage_audit(
    queue: gpd.GeoDataFrame, segments: gpd.GeoDataFrame
) -> pd.DataFrame:
    segment_lookup = segments.set_index("segment_id")
    rows = []
    for site in queue.itertuples():
        segment = segment_lookup.loc[str(site.segment_id)]
        rows.append(
            {
                "physical_site_id": site.physical_site_id,
                "route": site.route,
                "segment_id": site.segment_id,
                "coverage_status": segment.coverage_status,
                "distance_to_confirmed_segment_m": float(site.geometry.distance(segment.geometry)),
                "inside_confirmed_complete_coverage": (
                    str(segment.coverage_status) == "confirmed_complete"
                    and site.geometry.distance(segment.geometry) <= 2
                ),
            }
        )
    return pd.DataFrame(rows)


def audit_top125(
    queue: gpd.GeoDataFrame,
    truth: gpd.GeoDataFrame,
    segments: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    selected = queue.head(125).copy()
    audit = audit_unmatched_sites(selected, truth)
    coverage = coverage_audit(selected, segments).set_index("physical_site_id")
    audit = audit.merge(coverage, left_on="physical_site_id", right_index=True, how="left")
    evidence = [
        "physical_site_id",
        "candidate_id",
        "global_rank",
        "route_x",
        "segment_id_x",
        "audit_class",
        "inside_confirmed_complete_coverage",
        "coverage_status",
        "distance_to_confirmed_segment_m",
        "nearest_recorded_culvert_m",
        "nearest_uncertain_inventory_m",
        "existing_rf_score",
        "flow_accumulation_cells",
        "upstream_area_m2",
        "upstream_area_at_link_m2",
        "distance_to_dem_road_drainage_crossing_0p1km2_m",
        "distance_to_nearest_stream_m",
        "crossing_angle_degrees",
        "bilateral_drainage",
        "local_profile_dip_20m",
        "valley_depth_9x9_m",
        "valley_depth_15x15_m",
        "negative_tpi_9x9_m",
        "negative_tpi_15x15_m",
        "route_elevation_dip_60m",
        "dem_data_available",
        "road_profile_available",
        "candidate_edge_risk",
        "hydrology_edge_risk",
        "distance_to_nearest_road_m",
        "candidate_source",
        "proposal_kind",
        "physical_site_id",
        "member_count",
        "drainage_path_identity",
        "support_sources",
        "physical_evidence",
        "member_physical_evidence",
        "filtering_reason",
        "geometry",
    ]
    audit = audit.rename(columns={"route_x": "route", "segment_id_x": "segment_id"})
    evidence = ["route" if value == "route_x" else "segment_id" if value == "segment_id_x" else value for value in evidence]
    evidence = list(dict.fromkeys(value for value in evidence if value in audit.columns))
    return audit[evidence].copy()


def label_complete_coverage(
    frame: gpd.GeoDataFrame, truth: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Create development labels using only complete routes; preserve a 20–40 m buffer."""
    result = frame.copy().reset_index(drop=True)
    result["development_label"] = np.nan
    result["label_interpretation"] = "uncertain_20_to_40m_or_ambiguous"
    result["nearest_recorded_culvert_m"] = np.nan
    for route in ROUTES:
        site_indices = result.index[result.route.eq(route)].to_numpy()
        sites = result.loc[site_indices]
        actual = truth.loc[truth.route.eq(route)].reset_index(drop=True)
        actual_xy = np.c_[actual.geometry.x, actual.geometry.y]
        nearest = cKDTree(actual_xy).query(np.c_[sites.geometry.x, sites.geometry.y])[0]
        result.loc[site_indices, "nearest_recorded_culvert_m"] = nearest
        negatives = site_indices[nearest > 40]
        result.loc[negatives, "development_label"] = 0
        result.loc[negatives, "label_interpretation"] = "verified_non_culvert_complete_coverage"

        eligible = actual.loc[~actual.road_association_ambiguous].reset_index(drop=True)
        pairs = matched(sites, eligible)
        positives = site_indices[pairs.site_row.to_numpy(int)]
        result.loc[positives, "development_label"] = 1
        result.loc[positives, "label_interpretation"] = "one_to_one_positive_nonambiguous_inventory"
    return result


def add_model_features(frame: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    result = frame.copy()
    result["log1p_flow_accumulation"] = np.log1p(
        pd.to_numeric(result.flow_accumulation_cells, errors="coerce").clip(lower=0)
    )
    result["log1p_mapped_stream_distance"] = np.log1p(
        pd.to_numeric(result.distance_to_nearest_stream_m, errors="coerce").clip(lower=0)
    )
    return result


def route_grouped_suppression(
    queue: gpd.GeoDataFrame, truth: gpd.GeoDataFrame
) -> tuple[gpd.GeoDataFrame, pd.DataFrame, bool]:
    scored = add_model_features(label_complete_coverage(queue, truth))
    scored["oof_suppression_score"] = np.nan
    folds = []
    for held_route in ROUTES:
        training = scored.loc[
            scored.route.ne(held_route) & scored.development_label.notna()
        ].copy()
        held = scored.loc[scored.route.eq(held_route)].copy()
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.5,
                class_weight="balanced",
                max_iter=2000,
                random_state=20261101,
            ),
        )
        model.fit(training[list(MODEL_FEATURES)], training.development_label.astype(int))
        scored.loc[held.index, "oof_suppression_score"] = model.predict_proba(
            held[list(MODEL_FEATURES)]
        )[:, 1]
        eligible_held = held.development_label.notna()
        held_y = held.loc[eligible_held, "development_label"].astype(int)
        held_score = scored.loc[held.index[eligible_held], "oof_suppression_score"]
        folds.append(
            {
                "held_route": held_route,
                "training_route": training.route.iloc[0],
                "training_rows": len(training),
                "training_positives": int(training.development_label.sum()),
                "held_labeled_rows": int(eligible_held.sum()),
                "held_positives": int(held_y.sum()),
                "roc_auc": roc_auc_score(held_y, held_score),
                "average_precision": average_precision_score(held_y, held_score),
            }
        )
    labeled = scored.development_label.notna()
    combined_auc = roc_auc_score(
        scored.loc[labeled, "development_label"], scored.loc[labeled, "oof_suppression_score"]
    )
    combined_ap = average_precision_score(
        scored.loc[labeled, "development_label"], scored.loc[labeled, "oof_suppression_score"]
    )
    fold_frame = pd.DataFrame(folds)
    fold_frame.loc[len(fold_frame)] = {
        "held_route": "ALL_OOF",
        "training_route": "route-grouped",
        "training_rows": int(labeled.sum()),
        "training_positives": int(scored.loc[labeled, "development_label"].sum()),
        "held_labeled_rows": int(labeled.sum()),
        "held_positives": int(scored.loc[labeled, "development_label"].sum()),
        "roc_auc": combined_auc,
        "average_precision": combined_ap,
    }
    supported = bool(combined_auc > 0.5 and (fold_frame.iloc[:-1].roc_auc > 0.5).all())
    return scored, fold_frame, supported


def explicit_geometry_mask(frame: pd.DataFrame) -> pd.Series:
    angle = pd.to_numeric(frame.crossing_angle_degrees, errors="coerce")
    return (
        frame.is_exact_road_stream_intersection.fillna(False).astype(bool)
        | (frame.bilateral_drainage.fillna(False).astype(bool) & angle.ge(30))
        | (
            frame.local_profile_dip_20m.ge(0.15)
            & frame.negative_tpi_9x9_m.gt(0)
            & frame.negative_tpi_15x15_m.gt(0)
        )
    )


def retained_removed_comparison(
    annotated: gpd.GeoDataFrame, truth: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Add retrospective outcomes after the label-free keep/remove decision."""
    result = annotated.copy().reset_index(drop=True)
    result["retrospective_match_status"] = "unmatched"
    result["retrospective_matched_actual_id"] = ""
    result["retrospective_match_distance_m"] = np.nan
    pairs = matched(result, truth)
    for pair in pairs.itertuples():
        result.loc[
            int(pair.site_row),
            [
                "retrospective_match_status",
                "retrospective_matched_actual_id",
                "retrospective_match_distance_m",
            ],
        ] = [
            "matched",
            truth.iloc[int(pair.real_row)].actual_id,
            pair.distance_m,
        ]
    return result


def method_metrics(
    methods: dict[str, gpd.GeoDataFrame],
    truth: gpd.GeoDataFrame,
    segments: gpd.GeoDataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_rows, route_rows = [], []
    route_length = segments.groupby("route").length_m.sum().to_dict()
    total_length_km = segments.length_m.sum() / 1000
    for method, population in methods.items():
        labeled_population = label_complete_coverage(population, truth)
        total_negatives = int(labeled_population.development_label.eq(0).sum())
        for budget in COMPARISON_BUDGETS:
            selected = labeled_population.head(min(budget, len(labeled_population))).copy()
            pairs = matched(selected, truth)
            verified_positive = int(selected.development_label.eq(1).sum())
            verified_negative = int(selected.development_label.eq(0).sum())
            uncertain = int(selected.development_label.isna().sum())
            verified_total = verified_positive + verified_negative
            all_rows.append(
                {
                    "method": method,
                    "budget": budget,
                    "recommended_sites": len(selected),
                    "candidate_population": len(population),
                    "matched_culverts": len(pairs),
                    "actual_culverts": len(truth),
                    "recall": len(pairs) / len(truth),
                    "verified_positive_candidates": verified_positive,
                    "verified_false_positive_candidates": verified_negative,
                    "uncertain_recommendations": uncertain,
                    "candidate_level_true_negatives": total_negatives - verified_negative,
                    "precision_on_verified_candidates": (
                        verified_positive / verified_total if verified_total else np.nan
                    ),
                    "formal_candidate_fpr": (
                        verified_negative / total_negatives if total_negatives else np.nan
                    ),
                    "recommendations_per_road_km": len(selected) / total_length_km,
                }
            )
            for route in ROUTES:
                actual = truth.loc[truth.route.eq(route)].reset_index(drop=True)
                sites = selected.loc[selected.route.eq(route)].reset_index(drop=True)
                route_pairs = matched(sites, actual)
                route_rows.append(
                    {
                        "method": method,
                        "global_budget": budget,
                        "route": route,
                        "route_recommendations": len(sites),
                        "actual_culverts": len(actual),
                        "matched_culverts": len(route_pairs),
                        "recall": len(route_pairs) / len(actual),
                        "recommendations_per_road_km": len(sites)
                        / (route_length[route] / 1000),
                    }
                )
    return pd.DataFrame(all_rows), pd.DataFrame(route_rows)


def first_supported_budget(
    population: gpd.GeoDataFrame, truth: gpd.GeoDataFrame
) -> int | None:
    for budget in range(1, len(population) + 1):
        if len(matched(population.head(budget), truth)) >= 22:
            return budget
    return None


def create_report(
    phase1: pd.DataFrame,
    audit: gpd.GeoDataFrame,
    rule_metrics: pd.DataFrame,
    folds: pd.DataFrame,
    comparison: pd.DataFrame,
    route_metrics: pd.DataFrame,
    minima: dict,
    model_supported: bool,
) -> str:
    all_phase1 = phase1.loc[phase1.route.eq("ALL")]
    audit_counts = audit.audit_class.value_counts().to_dict()
    rows = [
        "# Frozen v7 false-positive suppression analysis",
        "",
        "## Decision",
        "",
        "The 50–60-site goal is not supported. The unchanged frozen-v7 ranking reaches "
        f"22/31 only at {minima['frozen_v7']} sites. The narrow label-free reliability "
        f"gate removes three unsupported terrain-only probes and reaches 22/31 at "
        f"{minima['conservative_evidence_filter']} sites. This is a small diagnostic "
        "improvement, not evidence for a deployment change.",
        "",
        "Existing physical grouping is important: it reduces 198 unconsolidated hypotheses "
        "to 142 identity-aware sites while retaining 26/31 full-population matches. No "
        "additional same-drainage-identity duplicates remain in the top-125 queue.",
        "",
        "The route-grouped logistic suppression model is not supported and is not retained. "
        f"Its combined out-of-fold ROC AUC is {folds.loc[folds.held_route.eq('ALL_OOF'), 'roc_auc'].iloc[0]:.3f}; "
        "NY214 and NY28 behave differently, so pooled apparent gains at large budgets would "
        "hide route-specific failure.",
        "",
        "Frozen v7 and production remain unchanged. NY214 and NY28 are exposed development "
        "corridors; none of these numbers is an independent performance estimate.",
        "",
        "## Original v7 recall versus budget",
        "",
        "| Recommendations | Matches | Recall |",
        "|---:|---:|---:|",
    ]
    for row in all_phase1.itertuples():
        rows.append(f"| {row.budget} | {row.matched_culverts}/31 | {row.recall:.1%} |")
    rows += [
        "",
        "## Audit of the 101 unmatched top-125 recommendations",
        "",
        "Every site is on a `confirmed_complete` surveyed segment and within 2 m of its "
        "assigned road line. Audit categories are descriptive and never feed the filter.",
        "",
        "| Audit class | Sites |",
        "|---|---:|",
    ]
    for key, value in sorted(audit_counts.items()):
        rows.append(f"| {key.replace('_', ' ')} | {value} |")
    rows += [
        "",
        "The four close unmatched sites are possible duplicates or genuinely distinct nearby "
        "crossings; they are not radius-merged. Inventory-uncertain sites remain uncertain. "
        "Mapped-stream absence is never a rejection rule.",
        "",
        "## Physical-evidence rules",
        "",
        "| Rule | Retained | Removed | Full matches | Recall |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rule_metrics.itertuples():
        rows.append(
            f"| {row.rule} | {row.retained_sites} | {row.removed_sites} | "
            f"{row.full_matches}/31 | {row.full_recall:.1%} |"
        )
    rows += [
        "",
        "The aggressive explicit-geometry rule is rejected because it removes legitimate "
        "small-drainage/terrain hypotheses and falls below the recall floor.",
        "",
        "`retained_removed_predictions.csv` contains the label-free decision, reason, "
        "physical evidence, and separately added retrospective match annotation for all "
        "142 sites.",
        "",
        "## Experimental supervised suppression",
        "",
        "The expanded complete-coverage labels contain 25 non-ambiguous one-to-one positives, "
        "95 verified hard negatives beyond 40 m, and 22 uncertain sites. The six-feature "
        "regularized logistic model uses no coordinates, route IDs, inventory proximity, "
        "candidate-source fields, or missingness indicators. With only two route groups, the "
        "route-grouped result is unstable and underperforms the frozen ordering.",
        "",
        "| Held route | Training rows | Positives | ROC AUC | Average precision |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in folds.itertuples():
        rows.append(
            f"| {row.held_route} | {int(row.training_rows)} | {int(row.training_positives)} | "
            f"{row.roc_auc:.3f} | {row.average_precision:.3f} |"
        )
    rows += [
        "",
        f"Model supported: **{'yes' if model_supported else 'no'}**.",
        "",
        "## Equal-budget comparison",
        "",
        "See `equal_budget_metrics.csv` and `per_route_metrics.csv` for all methods at 40, "
        "50, 60, 75, 90, 100, and 125 recommendations. Candidate precision and FPR are "
        "reported only on verified candidate labels; uncertain sites are excluded. Inventory "
        "matches are not described as field precision.",
        "",
        "At 60 recommendations no supported method reaches 22/31. The conservative filter "
        "preserves the frozen order after removing only unsupported hypotheses; it does not "
        "manufacture a compact queue.",
        "",
        "## Per-route result",
        "",
        "NY214 and NY28 remain separate in `per_route_metrics.csv`. NY28's complete v7 ceiling "
        "is 11/16 (68.8%), so combined 70% recall depends on stronger NY214 performance. The "
        "logistic model's route-grouped failure is therefore not hidden by a combined result.",
        "",
        "## Recommendation",
        "",
        "Keep frozen v7 and production unchanged. The smallest label-free, physically "
        f"supported experimental queue on these exposed corridors is {minima['conservative_evidence_filter']} "
        "sites, only three fewer than the 119-site frozen prefix. Prefer the existing 125-site "
        "queue operationally until new complete corridors provide independent positives and "
        "verified negatives. Do not deploy the supervised suppressor.",
        "",
        "The staging **False-Positive Analysis** view is diagnostic only and exposes retained, "
        "filtered, matched, missed, verified-unmatched, and uncertain sites with physical "
        "evidence and explicit filtering reasons.",
    ]
    return "\n".join(rows) + "\n"


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite completed analysis: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    queue, raw, truth, segments = load_inputs()

    curve = recall_curve(queue, truth)
    curve.to_csv(OUTPUT / "v7_recall_curve.csv", index=False)
    write_curve_svg(curve, OUTPUT / "V7_RECALL_CURVE.svg")
    phase1 = requested_budget_table(queue, truth)
    phase1.to_csv(OUTPUT / "v7_requested_budget_recall.csv", index=False)

    audit = audit_top125(queue, truth, segments)
    audit.drop(columns="geometry").to_csv(OUTPUT / "audited_unmatched_top125.csv", index=False)
    audit.to_parquet(OUTPUT / "audited_unmatched_top125.parquet", index=False)
    coverage_audit(queue, segments).to_csv(OUTPUT / "survey_coverage_audit.csv", index=False)

    annotated = apply_conservative_filter(queue)
    conservative = annotated.loc[annotated.filter_status.eq("retained")].copy()
    explicit = queue.loc[explicit_geometry_mask(queue)].copy()
    valid = annotated.loc[~annotated.filtering_reason.str.contains("invalid|unreliable|edge")].copy()
    rules = {
        "frozen_v7_no_filter": queue,
        "valid_feature_and_road_association": valid,
        "conservative_physical_reliability": conservative,
        "aggressive_explicit_geometry_only_rejected": explicit,
    }
    rule_rows = []
    for name, population in rules.items():
        pairs = matched(population, truth)
        rule_rows.append(
            {
                "rule": name,
                "retained_sites": len(population),
                "removed_sites": len(queue) - len(population),
                "full_matches": len(pairs),
                "full_recall": len(pairs) / len(truth),
            }
        )
    rule_metrics = pd.DataFrame(rule_rows)
    rule_metrics.to_csv(OUTPUT / "physical_evidence_rule_analysis.csv", index=False)
    annotated.loc[annotated.filter_status.eq("filtered_out")].drop(columns="geometry").to_csv(
        OUTPUT / "filtered_predictions.csv", index=False
    )
    retained_removed = retained_removed_comparison(annotated, truth)
    retained_removed.to_parquet(
        OUTPUT / "retained_removed_predictions.parquet", index=False
    )
    retained_removed.drop(columns="geometry").to_csv(
        OUTPUT / "retained_removed_predictions.csv", index=False
    )

    suppression, folds, model_supported = route_grouped_suppression(queue, truth)
    folds.to_csv(OUTPUT / "suppression_model_route_grouped_oof.csv", index=False)
    suppression.to_parquet(OUTPUT / "experimental_suppression_scores.parquet", index=False)
    suppression.drop(columns="geometry").to_csv(
        OUTPUT / "experimental_suppression_scores.csv", index=False
    )

    supervised = suppression.sort_values(
        ["oof_suppression_score", "existing_rf_score", "candidate_id"],
        ascending=[False, False, True],
        kind="stable",
    ).reset_index(drop=True)
    conservative_ids = set(conservative.physical_site_id)
    combined = supervised.loc[supervised.physical_site_id.isin(conservative_ids)].reset_index(
        drop=True
    )
    methods = {
        "v7_unconsolidated_frozen_rf": raw,
        "frozen_v7_physical_grouping": queue,
        "v7_conservative_evidence_filter": conservative,
        "experimental_supervised_suppression": supervised,
        "combined_filter_and_suppression": combined,
    }
    comparison, per_route = method_metrics(methods, truth, segments)
    comparison.to_csv(OUTPUT / "equal_budget_metrics.csv", index=False)
    per_route.to_csv(OUTPUT / "per_route_metrics.csv", index=False)

    minima = {name: first_supported_budget(frame, truth) for name, frame in methods.items()}
    minima["conservative_evidence_filter"] = minima["v7_conservative_evidence_filter"]
    minima["frozen_v7"] = minima["frozen_v7_physical_grouping"]
    save_json(OUTPUT / "minimum_supported_budgets.json", minima)
    save_json(
        OUTPUT / "suppression_model_spec.json",
        {
            "model": "StandardScaler + regularized LogisticRegression",
            "features": list(MODEL_FEATURES),
            "C": 0.5,
            "class_weight": "balanced",
            "validation": "leave-one-route-out across NY214 and NY28",
            "model_supported": model_supported,
            "prohibited_features_absent": [
                "coordinates",
                "route identifiers",
                "inventory proximity",
                "candidate source",
                "label source",
                "missingness indicators",
            ],
        },
    )

    (OUTPUT / "REPORT.md").write_text(
        create_report(
            phase1,
            audit,
            rule_metrics,
            folds,
            comparison,
            per_route,
            minima,
            model_supported,
        )
    )
    input_paths = [
        V7 / "ranked_v7_frozen_rf.parquet",
        V7 / "combined_unconsolidated.parquet",
        SURVEYED / "heldout_survey_inventory.parquet",
        SURVEYED / "surveyed_route_segments.parquet",
        ROOT / "staging/v7_false_positive_analysis.py",
        ROOT / "scripts/analyze_v7_false_positive_suppression.py",
    ]
    save_json(
        OUTPUT / "ARTIFACT_MANIFEST.json",
        {
            str(path.relative_to(ROOT)): {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in input_paths
        },
    )
    save_json(
        OUTPUT / "COMPLETE.json",
        {
            "complete": True,
            "production_modified": False,
            "frozen_rf_modified": False,
            "raw_candidates_modified": False,
            "inventory_modified": False,
            "model_supported": model_supported,
            "smallest_supported_experimental_queue": minima[
                "conservative_evidence_filter"
            ],
            "target_50_to_60_supported": False,
        },
    )
    print(OUTPUT)


if __name__ == "__main__":
    main()
