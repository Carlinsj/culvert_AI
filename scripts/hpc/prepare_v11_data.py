#!/usr/bin/env python3
"""Local CPU preparation. Generate from fixed road geometry, then audit inventory proximity."""

# ruff: noqa: E402
from pathlib import Path
import os
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from culvert_ai.v11.common import paths, sha, atomic_json
from culvert_ai.aerial_classifier import read_patch, terrain_features, TERRAIN
from scripts.train_aerial_classifier_v10 import build_dataset, CACHE
from scripts.predict_aerial_classifier_v10 import acquire_contexts
from staging.aerial_v7_adapter import generate


def main():
    settings = paths()
    out = settings["data"]
    report = Path(
        os.environ.get(
            "V11_PREPARATION_REPORT", settings["root"] / "reports/experiments/v11_ood_preparation"
        )
    )
    if out.exists():
        raise FileExistsError("Prepared data is immutable; select a fresh V11_DATA_DIR")
    out.mkdir(parents=True)
    report.mkdir(parents=True, exist_ok=True)
    original = build_dataset()
    original["preparation_source"] = "audited_v7_142"
    frames = [original]
    manifest = pd.read_csv(CACHE / "patch_manifest.csv")
    manifests = [manifest]
    # Fixed, already saved road sections; never derived from current inventory coordinates.
    sources = [
        ("evergreen", "new_road_2_input.parquet"),
        ("oliverea", "new_road_3_input.parquet"),
        ("hinkley", "new_road_input.parquet"),
    ]
    for name, input_name in sources:
        target = report / "candidate_expansion" / name
        road = settings["root"] / "reports/experiments/aerial_v10_generalization_audit" / input_name
        generate(road, target)
        candidates = gpd.read_parquet(target / "ranked_v7_sites.parquet").to_crs(32618)
        roads = gpd.read_parquet(target / "surveyed_route_segments.parquet").to_crs(32618)
        images = acquire_contexts(
            candidates, roads, settings["imagery"] / f"v11_preparation/{name}", allow_download=False
        )
        candidates["label"] = np.nan
        candidates["label_eligible"] = False
        candidates["label_status"] = "unlabeled"
        candidates["coverage_status"] = "not_verified_complete"
        candidates["quarantined"] = False
        candidates["preparation_source"] = "geometry_only_expansion_" + name
        frames.append(candidates)
        manifests.append(images)
    all_sites = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=32618)
    if not all_sites.candidate_id.is_unique or not all_sites.physical_site_id.is_unique:
        raise ValueError("Duplicate proposal identity; review before preparation")
    # Label association is a post-generation audit only: no new positives are admitted.
    inventory_path = (
        settings["root"] / "data/processed/nysdot/nysdot_small_culverts_r8_2026_07_14.geoparquet"
    )
    inventory = gpd.read_parquet(inventory_path).to_crs(32618)
    assert len(inventory) == 3028
    crosswalk = pd.read_csv(
        settings["root"] / "reports/experiments/region8_data_readiness/record_site_crosswalk.csv"
    )
    distance, idx = cKDTree(np.c_[all_sites.geometry.x, all_sites.geometry.y]).query(
        np.c_[inventory.geometry.x, inventory.geometry.y]
    )
    review = pd.DataFrame(
        dict(
            source_row_id=inventory.source_row_id,
            nearest_candidate_id=all_sites.iloc[idx].candidate_id.to_numpy(),
            distance_m=distance,
            within20m=distance <= 20,
            new_label_admitted=False,
        )
    )
    review = review.merge(
        crosswalk[["source_row_id", "coordinate_group_id", "physical_crossing_identity"]],
        on="source_row_id",
        validate="one_to_one",
    )
    review.to_csv(report / "region8_candidate_association_review.csv", index=False)
    all_sites.drop(columns="geometry").to_csv(report / "all_candidate_provenance.csv", index=False)
    lookup = {
        (str(r.candidate_id), int(r.context_side_m)): r
        for r in pd.concat(manifests, ignore_index=True).itertuples()
    }
    accepted = []
    images = []
    rows = []
    excluded = []
    source_images = []
    for i, site in all_sites.iterrows():
        if bool(site.quarantined):
            excluded.append(
                dict(candidate_id=site.candidate_id, reason="historical_negative_quarantine")
            )
            continue
        contexts = []
        try:
            for side in (30, 100):
                entry = lookup[(str(site.candidate_id), side)]
                if not entry.usable:
                    raise ValueError("No usable imagery")
                image, meta = read_patch(entry.path, site.geometry, side, entry.sha256)
                contexts.append(np.rint(image[:3] * 255).clip(0, 255).astype(np.uint8))
                source_images.append(
                    dict(
                        candidate_id=site.candidate_id,
                        context_m=side,
                        original_path=entry.path,
                        sha256=entry.sha256,
                        acquisition_year=str(getattr(entry, "acquisition_years", "unknown")),
                        original_resolution_m=meta["resolution_m"],
                    )
                )
        except (KeyError, ValueError, OSError) as exc:
            excluded.append(dict(candidate_id=site.candidate_id, reason=str(exc)))
            continue
        accepted.append(i)
        images.append(np.stack(contexts))
        rows.append(
            dict(
                candidate_id=site.candidate_id,
                physical_site_id=site.physical_site_id,
                route=site.route,
                label_status=site.label_status,
                coverage_status=site.coverage_status,
                source=site.preparation_source,
                exposure="previously_exposed_development"
                if site.route in ["NY214", "NY28"]
                else "not_certified_independent",
            )
        )
    sites = all_sites.loc[accepted].reset_index(drop=True)
    labels = np.where(sites.label_eligible, sites.label, -1).astype(np.int8)
    np.save(out / "images.npy", np.stack(images), allow_pickle=False)
    np.save(
        out / "terrain.npy",
        terrain_features(sites)[list(TERRAIN)].to_numpy(np.float32),
        allow_pickle=False,
    )
    np.save(out / "labels.npy", labels, allow_pickle=False)
    np.save(out / "frozen_rf.npy", sites.existing_rf_score.to_numpy(np.float32), allow_pickle=False)
    pd.DataFrame(rows).to_csv(out / "manifest.csv", index=False)
    folds = {}
    for route in ("NY214", "NY28"):
        held = np.flatnonzero(sites.route.eq(route) & (labels >= 0))
        sep = cKDTree(np.c_[sites.iloc[held].geometry.x, sites.iloc[held].geometry.y]).query(
            np.c_[sites.geometry.x, sites.geometry.y]
        )[0]
        train = np.flatnonzero((labels >= 0) & sites.route.ne(route) & (sep > 1000))
        folds[route] = {
            "train": train.tolist(),
            "validation": held.tolist(),
            "minimum_separation_m": float(sep[train].min()),
        }
    files = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
    meta = dict(
        schema="v11-prepared-1",
        synthetic=False,
        files=files,
        terrain_features=list(TERRAIN),
        folds=folds,
        sites=len(sites),
        verified_positives=int((labels == 1).sum()),
        verified_negatives=int((labels == 0).sum()),
        unlabeled=int((labels == -1).sum()),
        new_inventory_labels=0,
        source_inventory_rows=3028,
        inventory_sha256=sha(inventory_path),
        independent_validation=False,
        rf_exposure="historical development exposure; baseline only, excluded from neural inputs",
        image_preprocessing={
            "contexts_m": [30, 100],
            "shape": [2, 3, 96, 96],
            "bands": "RGB only; fourth band unverified",
            "digital_numbers": "uint8",
            "model_normalization": "(x/255 - .5)/.25",
            "georeferencing": "original patches verified EPSG:32618 and centered before resampling",
        },
        pu={
            "viable": False,
            "reason": "Selection-biased inventory and unknown positive prevalence",
        },
        transfer_permission="UNVERIFIED: obtain NYSDOT/PI authorization for derived labels and verify public imagery terms before upload",
    )
    atomic_json(out / "dataset.json", meta)
    pd.DataFrame(excluded).to_csv(report / "excluded_candidates.csv", index=False)
    pd.DataFrame(source_images).to_csv(report / "local_imagery_lineage.csv", index=False)
    atomic_json(
        report / "DATA_READINESS.json",
        {
            **meta,
            "independently_regenerated_additional_candidates": sum(len(f) for f in frames[1:]),
            "candidate_locations_used_for_generation": "fixed saved road geometry only; inventory loaded afterward",
            "source_transfer_required": False,
        },
    )
    print(
        json.dumps(
            {
                k: meta[k]
                for k in [
                    "sites",
                    "verified_positives",
                    "verified_negatives",
                    "unlabeled",
                    "new_inventory_labels",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
