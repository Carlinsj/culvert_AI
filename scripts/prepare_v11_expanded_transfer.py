#!/usr/bin/env python3
"""Seal expanded V11 arrays without promoting inventory proximity to labels."""

# ruff: noqa: E402
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from culvert_ai.aerial_classifier import TERRAIN, read_patch, terrain_features
from culvert_ai.v11.common import atomic_json, sha

REPORT = ROOT / "reports/experiments/v11_held_route_and_expansion"
OUTPUT = ROOT / "data/v11/expanded_prepared"


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            "Expanded prepared dataset is immutable; choose a new output directory"
        )
    OUTPUT.mkdir(parents=True)

    sites = gpd.read_parquet(REPORT / "future_candidates.parquet").to_crs(32618)
    patches = pd.read_csv(REPORT / "expanded_patch_manifest.csv")
    lookup = {(str(row.candidate_id), int(row.context_side_m)): row for row in patches.itertuples()}
    images = []
    lineage = []
    manifest = []
    for index, site in sites.iterrows():
        contexts = []
        for side in (30, 100):
            item = lookup[(str(site.candidate_id), side)]
            if not bool(item.usable):
                raise ValueError(f"Unusable imagery for {site.candidate_id} at {side} m")
            image, metadata = read_patch(item.path, site.geometry, side, item.sha256)
            contexts.append(np.rint(image[:3] * 255).clip(0, 255).astype(np.uint8))
            lineage.append(
                {
                    "candidate_id": site.candidate_id,
                    "context_m": side,
                    "source_path": item.path,
                    "sha256": item.sha256,
                    "resolution_m": metadata["resolution_m"],
                }
            )
        images.append(np.stack(contexts))
        eligible = bool(site.get("label_eligible", False))
        manifest.append(
            {
                "candidate_id": site.candidate_id,
                "physical_site_id": site.physical_site_id,
                "route": site.route,
                "label_status": site.label_status,
                "coverage_status": site.get("coverage_status", "not_verified_complete"),
                "source": site.get("admission_status", "expanded_candidate"),
                "exposure": "previously_exposed_development"
                if site.route in {"NY214", "NY28"}
                else "not_certified_independent",
                "label_eligible": eligible,
            }
        )

    labels = np.where(
        sites.get("label_eligible", pd.Series(False, index=sites.index)).fillna(False),
        pd.to_numeric(sites.get("label"), errors="coerce"),
        -1,
    ).astype(np.int8)
    terrain = terrain_features(sites)
    np.save(OUTPUT / "images.npy", np.stack(images), allow_pickle=False)
    np.save(
        OUTPUT / "terrain.npy",
        terrain[list(TERRAIN)].to_numpy(np.float32),
        allow_pickle=False,
    )
    np.save(OUTPUT / "labels.npy", labels, allow_pickle=False)
    np.save(
        OUTPUT / "frozen_rf.npy",
        pd.to_numeric(sites.existing_rf_score, errors="coerce").to_numpy(np.float32),
        allow_pickle=False,
    )
    pd.DataFrame(manifest).to_csv(OUTPUT / "manifest.csv", index=False)
    pd.DataFrame(lineage).to_csv(REPORT / "expanded_imagery_lineage.csv", index=False)

    folds = {}
    xy = np.c_[sites.geometry.x, sites.geometry.y]
    for held_route in ("NY214", "NY28"):
        held = np.flatnonzero(sites.route.eq(held_route) & (labels >= 0))
        separation = cKDTree(xy[held]).query(xy)[0]
        training = np.flatnonzero((labels >= 0) & sites.route.ne(held_route) & (separation > 1000))
        folds[held_route] = {
            "train": training.tolist(),
            "validation": held.tolist(),
            "minimum_separation_m": float(separation[training].min()),
        }

    files = {
        path.name: sha(path)
        for path in OUTPUT.iterdir()
        if path.is_file() and path.name != "dataset.json"
    }
    metadata = {
        "schema": "v11-prepared-1",
        "synthetic": False,
        "files": files,
        "terrain_features": list(TERRAIN),
        "folds": folds,
        "sites": len(sites),
        "verified_positives": int((labels == 1).sum()),
        "verified_negatives": int((labels == 0).sum()),
        "unlabeled": int((labels == -1).sum()),
        "new_inventory_labels": 0,
        "independent_validation": False,
        "gpu_ready": False,
        "gpu_blocker": "No additional verified positives or independent survey corridors",
        "candidate_generation": {
            "inventory_used_for_scope": False,
            "road_scope_sha256": sha(REPORT / "expansion_run/inventory_blind_road_scope.parquet"),
            "generated_sites": 586,
            "near_existing_held_for_identity_review": 281,
        },
        "image_preprocessing": {
            "contexts_m": [30, 100],
            "shape": [2, 3, 96, 96],
            "bands": "RGB only; fourth band unverified",
            "digital_numbers": "uint8",
            "model_normalization": "(x/255 - .5)/.25",
            "georeferencing": "source patches validated EPSG:32618 and centered before resampling",
        },
        "pu": {
            "viable": False,
            "reason": "Inventory selection bias and unknown prevalence; unlabeled remains excluded",
        },
    }
    atomic_json(OUTPUT / "dataset.json", metadata)
    atomic_json(
        REPORT / "EXPANDED_TRANSFER_READINESS.json",
        {
            "data_directory": str(OUTPUT.relative_to(ROOT)),
            "files": {
                path.name: {"bytes": path.stat().st_size, "sha256": sha(path)}
                for path in OUTPUT.iterdir()
            },
            "sites": len(sites),
            "image_contexts": len(lineage),
            "usable_image_contexts": len(lineage),
            "verified_positives": metadata["verified_positives"],
            "verified_negatives": metadata["verified_negatives"],
            "unlabeled": metadata["unlabeled"],
            "gpu_ready": False,
        },
    )
    print(
        f"Sealed {len(sites)} sites: {metadata['verified_positives']} positive, "
        f"{metadata['verified_negatives']} negative, {metadata['unlabeled']} unlabeled"
    )


if __name__ == "__main__":
    main()
