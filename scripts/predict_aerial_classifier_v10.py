#!/usr/bin/env python3
"""Inventory-free V7 generation / imagery acquisition / V10 inference on road lines."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import geopandas as gpd
import pandas as pd
import rasterio
from shapely.geometry import box
from culvert_ai.aerial_classifier import predict, read_patch, TERRAIN
from culvert_ai.inference_quality import terrain_coverage, TerrainCoverageError
import numpy as np
import uuid
from culvert_ai.imagery import (
    ImageryConfig,
    PublicImageryClient,
    discover_nys,
    extract_patch,
    fetch_sources,
    digest,
    key,
    save_json,
)

CHECKPOINT = ROOT / "reports/experiments/aerial_culvert_classifier_v10/checkpoint.joblib"
EXISTING = ROOT / "data/imagery/nys_v7_20261103/full"


def retry_io(operation, attempts=2):
    """Bounded local I/O retry; invalid data is not retried as if it were valid."""
    for attempt in range(attempts):
        try:
            return operation()
        except (OSError, rasterio.errors.RasterioError):
            if attempt + 1 == attempts:
                raise


def acquire_contexts(sites, segments, cache, allow_download=False, source_roots=(), registered_sources=None):
    """Validate and reuse patches BEFORE opening originals; repair to new files."""
    from rasterio.warp import transform_bounds
    from shapely.ops import unary_union

    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    failures = []
    old = {}
    for path in [EXISTING / "patch_manifest.csv", cache / "patch_manifest.csv"]:
        if path.exists():
            try:
                for row in pd.read_csv(path).to_dict("records"):
                    old.setdefault((row["candidate_id"], int(row["context_side_m"])), []).append(
                        row
                    )
            except (OSError, ValueError, KeyError) as exc:
                failures.append({"manifest": str(path), "error": str(exc)})
    records, pending = [], []
    for site in sites.itertuples():
        for context in (30, 100):
            reused = False
            for previous in reversed(old.get((site.candidate_id, context), [])):
                if previous.get("physical_site_id") != site.physical_site_id:
                    continue
                try:
                    if previous.get("usable") not in (True, "True", "true", 1):
                        raise ValueError("Previously unusable context")
                    retry_io(
                        lambda: read_patch(
                            previous["path"], site.geometry, context, previous["sha256"]
                        )
                    )
                    records.append({**previous, "cache_reused": True})
                    reused = True
                    break
                except (OSError, ValueError, KeyError, rasterio.errors.RasterioError) as exc:
                    failures.append(
                        {
                            "candidate_id": site.candidate_id,
                            "context_m": context,
                            "phase": "cached_patch",
                            "error": str(exc),
                        }
                    )
            if not reused:
                pending.append((site, context))
    sources, bounds = [], []
    # No source access at all is necessary when every patch has passed validation.
    if pending:
        source_manifest = EXISTING / "source_manifest.json"
        try:
            available = (
                list(json.loads(source_manifest.read_text()).values())
                if source_manifest.exists()
                else []
            )
        except (OSError, ValueError) as exc:
            available = []
            failures.append({"phase": "source_manifest", "error": str(exc)})

        # Reuse originals previously acquired for this corridor, including when
        # measuring a newly reviewed point without another network download.
        known_sources = {source.get("source_id") for source in available}
        for root in (cache, *map(Path, source_roots)):
            for receipt in (root / "sources").glob("*/source.json"):
                try:
                    source = json.loads(receipt.read_text())
                    if source.get("source_id") not in known_sources and source.get("raster"):
                        available.append(source)
                        known_sources.add(source.get("source_id"))
                except (OSError, ValueError) as exc:
                    failures.append({"phase": "cached_source", "error": str(exc)})

        def accept_source(source):
            def inspect():
                with rasterio.open(source["raster"]["path"]) as ds:
                    return box(*transform_bounds(ds.crs, 32618, *ds.bounds))

            try:
                extent = retry_io(inspect)
                sources.append(source)
                bounds.append(extent)
            except (OSError, ValueError, KeyError, rasterio.errors.RasterioError) as exc:
                failures.append(
                    {"phase": "source", "source": source.get("source_id"), "error": str(exc)}
                )

        if registered_sources is not None:
            available = list(registered_sources)
        for source in available:
            accept_source(source)
        cover = unary_union(bounds)
        uncovered = {
            site.candidate_id
            for site, side in pending
            if not cover.covers(
                box(
                    site.geometry.x - side / 2 - 1,
                    site.geometry.y - side / 2 - 1,
                    site.geometry.x + side / 2 + 1,
                    site.geometry.y + side / 2 + 1,
                )
            )
        }
        if uncovered and allow_download:
            try:
                client = PublicImageryClient(cache, ImageryConfig())
                _, selected, errors = discover_nys(
                    client, sites.loc[sites.candidate_id.isin(uncovered)], segments
                )
                downloaded, download_errors = fetch_sources(client, selected)
                failures.extend(errors)
                failures.append({"download_errors": download_errors})
                for source in downloaded.values():
                    accept_source(source)
            except Exception as exc:
                failures.append({"phase": "acquisition", "error": str(exc)})
    for site, context in pending:
        destination = (
            cache / "patches" / f"{key([site.candidate_id, site.geometry.wkt])}_{context}m.tif"
        )
        # Never overwrite a corrupted original or silently trust an old sidecar.
        if destination.exists():
            destination = destination.with_name(
                destination.stem + "_repair_" + uuid.uuid4().hex[:10] + ".tif"
            )
        item = dict(
            candidate_id=site.candidate_id,
            physical_site_id=site.physical_site_id,
            context_side_m=context,
            usable=False,
            path=str(destination),
            sha256="",
            cache_reused=False,
        )
        try:
            footprint = box(
                site.geometry.x - context / 2 - 1,
                site.geometry.y - context / 2 - 1,
                site.geometry.x + context / 2 + 1,
                site.geometry.y + context / 2 + 1,
            )
            local = [
                source for source, extent in zip(sources, bounds) if extent.intersects(footprint)
            ]
            if not local:
                raise ValueError("No usable source imagery coverage")
            info = retry_io(lambda: extract_patch(local, site.geometry, context, destination))
            retry_io(lambda: read_patch(info["path"], site.geometry, context, info["sha256"]))
            item.update(info)
            item["usable"] = True
            for field in ("acquisition_years", "source_ids", "source_urls"):
                if isinstance(item.get(field), list):
                    item[field] = json.dumps(item[field])
        except (OSError, ValueError, KeyError, rasterio.errors.RasterioError) as exc:
            item["usable"] = False
            item["failure_reason"] = str(exc)
            failures.append(
                {
                    "candidate_id": site.candidate_id,
                    "context_m": context,
                    "phase": "extraction",
                    "error": str(exc),
                }
            )
        records.append(item)
    result = pd.DataFrame(
        records,
        columns=None
        if records
        else ["candidate_id", "physical_site_id", "context_side_m", "usable", "path", "sha256"],
    )
    temporary = cache / "patch_manifest.tmp.csv"
    result.to_csv(temporary, index=False)
    temporary.replace(cache / "patch_manifest.csv")
    save_json(cache / "acquisition_failures.json", failures)
    return result


def export_predictions(result, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # Do not export any legacy label-looking fields carried by generator frames.
    keep = [
        "candidate_id",
        "physical_site_id",
        "route",
        "segment_id",
        "existing_rf_score",
        "original_v7_rank",
        "experimental_rank",
        "image_score",
        "terrain_score",
        "combined_score",
        "imagery_usable",
        "failure_reason",
        "ranking_fallback",
        "score_scope",
        "ranking_model",
        "score_interpretation",
        "confidence_status",
        "quality_warnings",
        "terrain_missing_features",
        "patch_30m",
        "patch_100m",
        "image_year_30m",
        "image_year_100m",
        "physical_evidence",
        "flow_accumulation_cells",
        "valley_depth_9x9_m",
        "crossing_angle_perpendicularity",
        "hydrology_edge_risk",
    ]
    keep = [c for c in keep if c in result]
    clean = result[keep + ["geometry"]].copy()
    for column in clean.select_dtypes(include="number").columns:
        clean[column] = clean[column].replace([np.inf, -np.inf], np.nan)
    ll = clean.to_crs(4326)
    clean["longitude"] = ll.geometry.x
    clean["latitude"] = ll.geometry.y
    clean.drop(columns="geometry").to_csv(output / "predictions.csv", index=False)
    # GeoJSON must never contain NaN/Infinity and empty exports must remain valid.
    (output / "predictions.geojson").write_text(clean.to_crs(4326).to_json(na="null") + "\n")
    clean.to_parquet(output / "predictions.parquet", index=False)
    return clean


def _run(
    output,
    checkpoint=CHECKPOINT,
    candidates=None,
    segments=None,
    patch_manifest=None,
    allow_download=False,
):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a new output directory")
    output.mkdir(parents=True)
    coverage = None
    if segments is not None:
        road_input = (
            gpd.read_parquet(segments)
            if Path(segments).suffix == ".parquet"
            else gpd.read_file(segments)
        )
        coverage = terrain_coverage(road_input, ROOT / "data/processed/hydrology/usgs_3dep_10m")
        save_json(output / "terrain_coverage.json", coverage)
    if candidates is None:
        if segments is None:
            raise ValueError("Supply exact road lines or saved candidates")
        from staging.aerial_v7_adapter import generate

        generate(Path(segments), output / "generation")
        candidates = output / "generation/ranked_v7_sites.parquet"
        segments = output / "generation/surveyed_route_segments.parquet"
    candidate_hash = digest(Path(candidates))
    sites = gpd.read_parquet(candidates).to_crs(32618)
    if sites.empty:
        # Valid empty generation is not a terrain failure and does not imply no culverts.
        result = sites.copy()
        for column in [
            "candidate_id",
            "physical_site_id",
            "route",
            "score_scope",
            "confidence_status",
            "quality_warnings",
        ]:
            result[column] = pd.Series(dtype=object)
        for column in [
            "original_v7_rank",
            "experimental_rank",
            "image_score",
            "terrain_score",
            "combined_score",
            "existing_rf_score",
        ]:
            result[column] = pd.Series(dtype=float)
        for column in ["imagery_usable", "ranking_fallback"]:
            result[column] = pd.Series(dtype=bool)
        clean = export_predictions(result, output)
        save_json(
            output / "inference_seal.json",
            dict(
                candidate_sha256=candidate_hash,
                checkpoint_sha256=digest(Path(checkpoint)),
                inventory_loaded=False,
                labels_used=False,
                candidate_coordinates_unchanged=True,
                candidate_count=0,
                imagery_usable=0,
                ranking_fallback=False,
                status="no_candidates",
                terrain_checked=coverage is not None,
                prediction_sha256=digest(output / "predictions.parquet"),
            ),
        )
        save_json(
            output / "run_status.json",
            dict(
                status="no_candidates",
                message="No physical hypotheses generated. This is not evidence that the road has no culverts.",
                terrain_checked=coverage is not None,
            ),
        )
        return clean
    if patch_manifest is not None:
        manifest = pd.read_csv(patch_manifest)
    else:
        if segments is None:
            raise ValueError("Road geometry required for imagery acquisition")
        roads = (
            gpd.read_parquet(segments)
            if Path(segments).suffix == ".parquet"
            else gpd.read_file(segments)
        )
        cache = ROOT / "data/imagery/v10_runtime" / key([candidate_hash, "operational-v2"])
        manifest = acquire_contexts(sites, roads.to_crs(32618), cache, allow_download)
    import joblib
    from culvert_ai import aerial_retraining

    if Path(checkpoint).name == "weights.pt":
        from culvert_ai.v11.inference import predict as v11_predict

        scorer = v11_predict
    else:
        version = joblib.load(checkpoint).get("version")
        scorer = aerial_retraining.predict if version == aerial_retraining.VERSION else predict
    result = scorer(sites, manifest, checkpoint)
    result["confidence_status"] = (
        "Uncalibrated ranking score; independent-road confidence not established"
    )
    missing = (
        result.reindex(columns=TERRAIN)
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .isna()
        .sum(axis=1)
    )
    result["terrain_missing_features"] = missing
    result["quality_warnings"] = [
        ("Imagery unusable; V7 order retained. " if not usable else "")
        + (f"{count} terrain inputs imputed. " if count else "")
        + "Fourth-band identity unverified; field verification required."
        for usable, count in zip(result.imagery_usable, missing)
    ]
    clean = export_predictions(result, output)
    save_json(
        output / "run_status.json",
        dict(
            status="complete",
            candidate_count=len(clean),
            imagery_usable=int(result.imagery_usable.sum()),
            ranking_fallback=bool(result.ranking_fallback.any()),
            terrain_checked=coverage is not None,
        ),
    )
    assert digest(Path(candidates)) == candidate_hash
    assert clean.set_index("candidate_id").geometry.equals(
        sites.set_index("candidate_id").loc[clean.candidate_id].geometry
    )
    save_json(
        output / "inference_seal.json",
        dict(
            candidate_sha256=candidate_hash,
            checkpoint_sha256=digest(Path(checkpoint)),
            inventory_loaded=False,
            labels_used=False,
            candidate_coordinates_unchanged=True,
            candidate_count=len(sites),
            imagery_usable=int(result.imagery_usable.sum()),
            ranking_fallback=bool(result.ranking_fallback.any()),
            fallback_policy="If any context is unusable, keep the whole original v7 ordering",
            prediction_sha256=digest(output / "predictions.parquet"),
        ),
    )
    return clean


def run(
    output,
    checkpoint=CHECKPOINT,
    candidates=None,
    segments=None,
    patch_manifest=None,
    allow_download=False,
):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a new output directory")
    try:
        return _run(output, checkpoint, candidates, segments, patch_manifest, allow_download)
    except Exception as exc:
        save_json(
            output / "run_status.json",
            {
                "status": "data_failure" if isinstance(exc, TerrainCoverageError) else "failed",
                "error_type": type(exc).__name__,
                "message": str(exc),
                "candidate_count": None,
            },
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--segments", type=Path)
    parser.add_argument("--patch-manifest", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Acquire bounded missing source tiles for new roads",
    )
    a = parser.parse_args()
    run(a.output, a.checkpoint, a.candidates, a.segments, a.patch_manifest, a.allow_download)
