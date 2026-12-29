"""Small fixed-policy experiment on immutable v7 sites; no inventory before sealing."""

# ruff: noqa: E402
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import Point
from sklearn.metrics import roc_auc_score

from culvert_ai.flow_c_bundle import sha256_file
from scripts.run_vexcel_terrain_transfer_v8 import load_census_roads
from scripts.analyze_v7_false_positive_suppression import label_complete_coverage, write_curve_svg
from scripts.validate_inventory_heldout_roads import match_one_to_one
from staging.vexcel_physical_evidence import FEATURES, features, score
from staging.v7_false_positive_analysis import conservative_filter_reasons

V7 = ROOT / "reports/experiments/v7_physical_crossings_final_20261020"
SURVEY = ROOT / "reports/experiments/surveyed_route_supervision_v4_20261020"
WORK = ROOT / "data/interim/vexcel_terrain_transfer_v8"
RAW = ROOT / "data/raw/vexcel_terrain_transfer_v8"
BUDGETS = (40, 50, 60, 75, 90, 100, 110, 119, 125, 142)
METHODS = {
    "original_rf": "existing_rf_score",
    "cross_road": "drainage_score",
    "road_barrier": "barrier_score",
    "valley_profile": "valley_score",
    "combined_physical": "physical_score",
    "rf_plus_physical": "blend_score",
}


def save(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + "\n")


def matches(queue, truth):
    return match_one_to_one(
        queue.reset_index(drop=True), np.c_[truth.geometry.x, truth.geometry.y], 20
    )


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    inputs = [
        V7 / "ranked_v7_frozen_rf.parquet",
        SURVEY / "surveyed_route_segments.parquet",
        ROOT / "models/flow_c_frozen_v1.joblib",
        Path(__file__),
        ROOT / "staging/vexcel_physical_evidence.py",
    ]
    # Corning selection inherited from v8: four relief strata, no culvert labels.
    selection = pd.read_csv(
        ROOT / "reports/experiments/vexcel_terrain_transfer_v8/vexcel_window_selection.csv"
    )
    roads = load_census_roads().to_crs(32618)
    transformer = Transformer.from_crs(3857, 32618, always_xy=True)
    comparisons = []
    for row in selection.itertuples():
        road = roads.loc[roads.id.eq(str(row.road_id))].geometry.iloc[0]
        if road.geom_type == "MultiLineString":
            road = max(road.geoms, key=lambda part: part.length)
        center = Point(*transformer.transform(row.center_x_3857, row.center_y_3857))
        chain = road.project(center)
        for resolution in ("0p15", "1p0"):
            dem = WORK / "vexcel_pilot" / row.window_id / f"dem_{resolution}m.tif"
            inputs.append(dem)
            for offset in (-40, -30, -20, -10, 0, 10, 20, 30, 40):
                point = road.interpolate(np.clip(chain + offset, 0, road.length))
                comparisons.append(
                    {
                        "window_id": row.window_id,
                        "road": row.road_name,
                        "window_relief_m": row.relief_m,
                        "offset_m": offset,
                        "resolution": resolution,
                        **features(dem, point, road),
                    }
                )
    comparison = pd.DataFrame(comparisons)
    comparison.to_csv(output / "corning_resolution_features.csv", index=False)
    recovery = []
    for window, group in comparison.groupby("window_id"):
        a = group[group.resolution.eq("0p15")].set_index("offset_m")
        b = group[group.resolution.eq("1p0")].set_index("offset_m")
        for feature in FEATURES:
            valid = a.reliable & b.reliable
            recovery.append(
                {
                    "window": window,
                    "feature": feature,
                    "paired_samples": int(valid.sum()),
                    "mean_absolute_error": float(
                        (a.loc[valid, feature] - b.loc[valid, feature]).abs().mean()
                    ),
                    "spearman": a.loc[valid, feature].corr(
                        b.loc[valid, feature], method="spearman"
                    ),
                }
            )
    pd.DataFrame(recovery).to_csv(output / "resolution_recovery.csv", index=False)

    queue = gpd.read_parquet(inputs[0]).to_crs(32618).reset_index(drop=True)
    segments = gpd.read_parquet(inputs[1]).to_crs(32618)
    if not segments.coverage_status.eq("confirmed_complete").all():
        raise ValueError("Negative-label evaluation requires confirmed complete coverage")
    measurements = []
    for row in queue.itertuples():
        road = segments.loc[segments.segment_id.eq(row.segment_id)].geometry.iloc[0]
        if road.geom_type == "MultiLineString":
            road = min(road.geoms, key=lambda part: part.distance(row.geometry))
        dem = RAW / "nys_1m" / f"{row.route.lower()}_1m.tif"
        if dem not in inputs:
            inputs.append(dem)
        measurements.append(features(dem, row.geometry, road))
    measured = score(
        gpd.GeoDataFrame(
            pd.concat([queue, pd.DataFrame(measurements)], axis=1), geometry="geometry", crs=32618
        )
    )
    measured["longitude"] = measured.to_crs(4326).geometry.x
    measured["latitude"] = measured.to_crs(4326).geometry.y
    measured.drop(columns="geometry").to_csv(output / "candidate_features.csv", index=False)
    rankings = {}
    for name, column in METHODS.items():
        rankings[name] = measured.sort_values(
            [column, "candidate_id"], ascending=[False, True], na_position="last", kind="stable"
        ).reset_index(drop=True)
        ranked = rankings[name].copy()
        ranked["experimental_rank"] = np.arange(1, len(ranked) + 1)
        ranked.drop(columns="geometry").to_csv(output / f"ranked_{name}.csv", index=False)
        ranked[
            [
                "candidate_id",
                "physical_site_id",
                "global_rank",
                "experimental_rank",
                "existing_rf_score",
                column,
                "reliable",
                "geometry",
            ]
        ].loc[:, lambda df: ~df.columns.duplicated()].to_crs(4326).to_file(
            output / f"ranked_{name}.geojson", driver="GeoJSON"
        )
        assert set(ranked.candidate_id) == set(queue.candidate_id)
        assert all(
            ranked.set_index("candidate_id").geometry.loc[queue.candidate_id].to_numpy()
            == queue.geometry.to_numpy()
        )
    assert rankings["original_rf"].candidate_id.tolist() == queue.candidate_id.tolist()
    seal = {
        "inventory_loaded": False,
        "candidate_count": len(queue),
        "policies": METHODS,
        "blend_weights": [0.8, 0.2],
        "inputs": {str(p.relative_to(ROOT)): sha256_file(p) for p in inputs},
        "ranked_files": {name: sha256_file(output / f"ranked_{name}.csv") for name in METHODS},
    }
    save(output / "PRE_EVALUATION_SEAL.json", seal)
    # Evaluation starts here; no inventory-derived fields enter any ranking.
    truth = (
        gpd.read_parquet(SURVEY / "heldout_survey_inventory.parquet")
        .to_crs(32618)
        .reset_index(drop=True)
    )
    labels = label_complete_coverage(queue, truth).set_index("candidate_id").development_label
    invalid = conservative_filter_reasons(queue).ne("")
    invalid_ids = set(queue.loc[invalid, "candidate_id"])
    curve = []
    metrics = []
    outcomes = []
    auc = []
    for name, ranked in rankings.items():
        for count in range(1, len(ranked) + 1):
            pair = matches(ranked.head(count), truth)
            curve.append(
                {
                    "method": name,
                    "recommendations": count,
                    "matched_culverts": len(pair),
                    "actual_culverts": len(truth),
                    "recall": len(pair) / len(truth),
                }
            )
        for budget in BUDGETS:
            selected = ranked.head(budget)
            for route in ("ALL", "NY214", "NY28"):
                sites = selected if route == "ALL" else selected[selected.route.eq(route)]
                actual = truth if route == "ALL" else truth[truth.route.eq(route)]
                base = queue.head(budget)
                if route != "ALL":
                    base = base[base.route.eq(route)]
                pair = matches(sites, actual)
                base_pair = matches(base, actual)
                ids = set(actual.iloc[pair.real_row.astype(int)].actual_id)
                base_ids = set(actual.iloc[base_pair.real_row.astype(int)].actual_id)
                y = labels.reindex(sites.candidate_id)
                bad = sites.candidate_id.isin(invalid_ids).to_numpy()
                negative = (y.eq(0).to_numpy() & ~bad).sum()
                uncertain = (y.isna().to_numpy() & ~bad).sum()
                length = (
                    segments.length_m.sum()
                    if route == "ALL"
                    else segments.loc[segments.route.eq(route), "length_m"].sum()
                )
                metrics.append(
                    {
                        "method": name,
                        "budget": budget,
                        "route": route,
                        "sites": len(sites),
                        "matches": len(pair),
                        "actual": len(actual),
                        "recall": len(pair) / len(actual),
                        "matched_fraction": len(pair) / len(sites) if len(sites) else 0,
                        "verified_negative_noninvalid": int(negative),
                        "uncertain_noninvalid": int(uncertain),
                        "invalid": int(bad.sum()),
                        "sites_per_km": len(sites) / (length / 1000),
                        "added_ids": ",".join(sorted(ids - base_ids)),
                        "lost_ids": ",".join(sorted(base_ids - ids)),
                        "median_error_m": pair.distance_m.median(),
                    }
                )
                for idx, record in actual.reset_index(drop=True).iterrows():
                    outcomes.append(
                        {
                            "method": name,
                            "budget": budget,
                            "route_scope": route,
                            "actual_id": record.actual_id,
                            "matched": record.actual_id in ids,
                        }
                    )
        for route in ("NY214", "NY28"):
            group = ranked[ranked.route.eq(route)]
            y = labels.reindex(group.candidate_id)
            values = group[METHODS[name]].to_numpy()
            valid = y.notna().to_numpy() & np.isfinite(values)
            auc.append(
                {
                    "method": name,
                    "route": route,
                    "labeled_sites": int(valid.sum()),
                    "auc": roc_auc_score(y.to_numpy()[valid], values[valid]),
                }
            )
    curves = pd.DataFrame(curve)
    table = pd.DataFrame(metrics)
    curves.to_csv(output / "recall_curves.csv", index=False)
    for name, group in curves.groupby("method"):
        figure = output / f"curve_{name}.svg"
        write_curve_svg(group.reset_index(drop=True), figure)
        figure.write_text(
            figure.read_text().replace(
                "Frozen v7 recall versus recommendation count",
                f"{name}: development recall versus recommendation count",
            )
        )
    table.to_csv(output / "equal_budget_and_per_route.csv", index=False)
    pd.DataFrame(outcomes).to_csv(output / "match_outcomes.csv", index=False)
    pd.DataFrame(auc).to_csv(output / "feature_ablation_discrimination.csv", index=False)
    minima = {
        name: (
            int(g.loc[g.matched_culverts.ge(22), "recommendations"].min())
            if g.matched_culverts.ge(22).any()
            else None
        )
        for name, g in curves.groupby("method")
    }
    save(
        output / "RESULTS.json",
        {
            "minimum_22_matches": minima,
            "reliable_sites": int(measured.reliable.sum()),
            "candidate_count": len(queue),
            "full_matches": {
                name: int(g.iloc[-1].matched_culverts) for name, g in curves.groupby("method")
            },
            "independent_validation": False,
            "production_changed": False,
        },
    )
    print(json.dumps(minima, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports/experiments/vexcel_physical_reranking"
    )
    run(parser.parse_args().output)
