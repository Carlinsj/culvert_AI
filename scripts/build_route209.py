#!/usr/bin/env python3
"""Seal Route 209 predictions before reviews; publish a portable, inventory-free map."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image
import rasterio
from rasterio.enums import Resampling
from culvert_ai.imagery import save_json, digest
from culvert_ai.aerial_classifier import predict, extract_features
from culvert_ai.inference_quality import terrain_coverage
from scripts.predict_aerial_classifier_v10 import acquire_contexts
from staging.hydrology_service import load_model
from staging.hydrology_sites import apply_feature_contract

DATA = ROOT / "data/route209"
PUBLIC = ROOT / "web/data/route209"
CHECKPOINT = ROOT / "reports/experiments/aerial_culvert_classifier_v10/checkpoint.joblib"


def select_roads(roads):
    # Exact aliases exclude Old Route 209, ramps, and unrelated route numbers.
    selected = (
        roads.loc[
            roads["name"]
            .fillna("")
            .str.casefold()
            .isin({"us hwy 209", "rte 209", "us route 209", "us 209"})
        ]
        .copy()
        .to_crs(32618)
    )
    if selected.empty:
        raise ValueError("Route 209 road geometry is unavailable")
    selected["route"] = "US209"
    selected["segment_id"] = "US209_" + selected.id.astype(str)
    return selected


def public_id(candidate_id):
    return "r209_" + hashlib.sha256(str(candidate_id).encode()).hexdigest()[:20]


def preview(source, destination):
    with rasterio.open(source) as ds:
        pixels = ds.read([1, 2, 3], out_shape=(3, 320, 320), resampling=Resampling.average)
    Image.fromarray(np.moveaxis(pixels, 0, -1)).save(destination, quality=85)


def compatible_features(sites, context=None):
    fitted = load_model("RF")
    return apply_feature_contract(sites, fitted["contract"], normalization_context=context), fitted


def build(allow_download=False, refresh=False):
    if (PUBLIC / "baseline.geojson").exists() and not refresh:
        raise FileExistsError(
            "Route 209 baseline is sealed. Use a new campaign/version to regenerate it."
        )
    DATA.mkdir(parents=True, exist_ok=True)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    roads = select_roads(gpd.read_file(ROOT / "data/raw/roads.gpkg"))
    roads.to_parquet(DATA / "roads.parquet", index=False)
    coverage = terrain_coverage(roads, ROOT / "data/processed/hydrology/usgs_3dep_10m")
    save_json(DATA / "terrain_coverage.json", coverage)
    if not (DATA / "generation/ranked_v7_sites.parquet").exists():
        from staging.aerial_v7_adapter import generate

        generate(DATA / "roads.parquet", DATA / "generation")
    sites = gpd.read_parquet(DATA / "generation/ranked_v7_sites.parquet").to_crs(32618)
    print(f"Route 209: {len(sites)} physical hypotheses; acquiring aerial contexts", flush=True)
    manifest = acquire_contexts(sites, roads, DATA / "imagery", allow_download)
    result = predict(sites, manifest, CHECKPOINT)
    context = gpd.read_parquet(DATA / "generation/internal_measurements.parquet")
    compatible, fitted = compatible_features(result, context)
    columns = fitted["feature_columns"]
    values = (
        compatible[columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    )
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=2):
        result["score_physical"] = fitted["model"].predict_proba(values.fillna(fitted["medians"]))[
            :, 1
        ]
    order = result.sort_values(["score_physical", "candidate_id"], ascending=[False, True]).index
    result["rank_physical"] = result.index.map({idx: i + 1 for i, idx in enumerate(order)})
    for column in columns:
        result[column] = compatible[column]
    result["missing_feature_count"] = values.isna().sum(axis=1)
    result.to_parquet(DATA / "scored.parquet", index=False)
    features, audit = extract_features(sites, manifest)
    features.to_parquet(DATA / "image_features.parquet", index=False)
    audit.to_csv(DATA / "image_audit.csv", index=False)
    default = "physical" if result.ranking_fallback.any() else "v10"
    baseline_id = "US209_" + digest(DATA / "scored.parquet")[:16]
    metadata = {
        "baseline_id": baseline_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "route": "US209",
        "scope": "Available Route 209 road centerlines in Ulster County, New York",
        "road_length_km": float(roads.length.sum() / 1000),
        "road_segments": len(roads),
        "candidate_count": len(result),
        "imagery_usable": int(result.imagery_usable.sum()),
        "default_model": default,
        "terrain_features": columns,
        "physical_model": fitted["model_version"],
        "physical_checkpoint_sha256": digest(
            ROOT
            / "reports/experiments/hydrology_driven_sites_20261015/hydrology-sites-v2_RF_experimental.joblib"
        ),
        "physical_feature_missing_counts": {c: int(values[c].isna().sum()) for c in columns},
        "terrain_coverage": coverage["status"],
        "baseline_sha256": digest(DATA / "scored.parquet"),
        "checkpoint_sha256": digest(CHECKPOINT),
        "inventory_used_for_generation": False,
        "vexcel": {
            "used": False,
            "reason": "Supplied Vexcel archive is a Corning DTM sample with no Route 209 overlap; it contains no RGB imagery.",
        },
        "imagery": {
            "source": "NYS orthoimagery; source years shown per site",
            "contexts_m": [30, 100],
            "fourth_band": "Spectral identity unverified; no NDVI claim",
        },
        "score_notice": "Relative ranking scores, not probabilities. Route 209 accuracy has not been established.",
        "comparison_notice": "Export this sealed baseline before reviewing. Feedback-trained predictions are a separate version and are not an independent test on reviewed sites.",
    }
    wgs = result.to_crs(4326)
    previews = PUBLIC / "previews"
    previews.mkdir(exist_ok=True)
    output = []
    for i, row in result.iterrows():
        sid = public_id(row.candidate_id)
        props = {
            "site_id": sid,
            "candidate_id": str(row.candidate_id),
            "physical_site_id": str(row.physical_site_id),
            "baseline_id": baseline_id,
            "rank_physical": int(row.rank_physical),
            "score_physical": float(row.score_physical),
            "missing_feature_count": int(row.missing_feature_count),
            "rank_v7": int(row.original_v7_rank),
            "rank_v10": int(row.experimental_rank),
            "score_v7": float(row.existing_rf_score),
            "score_v10": row.combined_score,
            "image_score": row.image_score,
            "terrain_score": row.terrain_score,
            "imagery_usable": bool(row.imagery_usable),
            "ranking_fallback": bool(row.ranking_fallback),
            "physical_evidence": str(row.get("physical_evidence", row.get("support_sources", ""))),
            "terrain": {
                c: row.get(c)
                for c in dict.fromkeys(
                    [
                        *columns,
                        "flow_accumulation_cells",
                        "upstream_area_m2",
                        "crossing_angle_perpendicularity",
                    ]
                )
            },
            "source": str(row.get("candidate_source", "physical_hypothesis")),
        }
        for side in (30, 100):
            patch = row.get(f"patch_{side}m")
            if isinstance(patch, str) and Path(patch).exists():
                filename = f"{sid}_{side}.jpg"
                preview(patch, previews / filename)
                props[f"preview_{side}m"] = "/data/route209/previews/" + filename
                props[f"image_year_{side}m"] = str(row.get(f"image_year_{side}m", "unknown"))
        # All missing measurements remain JSON null, never invented zeros.
        props = json.loads(pd.Series(props).to_json(default_handler=str))
        output.append(
            {
                "type": "Feature",
                "geometry": json.loads(gpd.GeoSeries([wgs.geometry.iloc[i]], crs=4326).to_json())[
                    "features"
                ][0]["geometry"],
                "properties": props,
            }
        )
    collection = {"type": "FeatureCollection", "metadata": metadata, "features": output}
    if (PUBLIC / "baseline.geojson").exists():
        old = json.loads((PUBLIC / "baseline.geojson").read_text())
        archive = PUBLIC / "baselines" / (old["metadata"]["baseline_id"] + ".geojson")
        if not archive.exists():
            save_json(archive, old)
    save_json(
        PUBLIC / "roads.geojson",
        json.loads(roads[["route", "segment_id", "geometry"]].to_crs(4326).to_json()),
    )
    save_json(PUBLIC / "baseline.geojson", collection)
    export_rows = []
    for feature in output:
        props = feature["properties"]
        export_rows.append(
            {
                "site_id": props["site_id"],
                "baseline_id": baseline_id,
                "latitude": feature["geometry"]["coordinates"][1],
                "longitude": feature["geometry"]["coordinates"][0],
                "rank": props[f"rank_{default}"],
                "score": props[f"score_{default}"],
                "model": default,
                "rank_physical": props["rank_physical"],
                "rank_v7": props["rank_v7"],
                "rank_v10": props["rank_v10"],
                "source": props["source"],
                "imagery_usable": props["imagery_usable"],
                "missing_feature_count": props["missing_feature_count"],
                **props["terrain"],
            }
        )
    pd.DataFrame(export_rows).sort_values(["rank", "site_id"]).to_csv(
        PUBLIC / "predictions.csv", index=False
    )
    save_json(DATA / "baseline_manifest.json", metadata)
    print(
        json.dumps(
            {
                "count": len(result),
                "imagery_usable": metadata["imagery_usable"],
                "default_model": default,
                "baseline_id": baseline_id,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Keep the previous baseline in baselines/ and create a fresh snapshot",
    )
    args = parser.parse_args()
    build(args.allow_download, args.refresh)
