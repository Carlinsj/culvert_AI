#!/usr/bin/env python3
"""Reopen every patch and verify data/metadata consistency without network access."""

import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from shapely.geometry import box

from culvert_ai.imagery import METRIC_CRS, digest, save_json, storage_bytes

ROOT = Path(__file__).resolve().parents[1]


def verify(root, stage="full"):
    output = root / stage
    patches = json.loads((output / "patch_manifest.json").read_text())
    sources = json.loads((output / "source_manifest.json").read_text())
    inputs = json.loads((output / "input_manifest.json").read_text())
    failures, footprints = [], []
    for path, expected in inputs["sha256"].items():
        if digest(Path(path)) != expected:
            failures.append({"kind": "input_changed", "path": path})
    for sid, source in sources.items():
        if digest(Path(source["raster"]["path"])) != source["raster"]["sha256"]:
            failures.append({"kind": "source_changed", "source_id": sid})
    for row in patches:
        try:
            assert row["usable"], row.get("status")
            path = Path(row["path"])
            assert digest(path) == row["sha256"], "patch hash"
            with rasterio.open(path) as src:
                assert src.crs.to_string() == METRIC_CRS, "patch CRS"
                assert src.count == row["bands"], "band count"
                assert all(c.name != "alpha" for c in src.colorinterp), "spectral band marked alpha"
                assert np.allclose(src.bounds, row["bounds"], rtol=0, atol=1e-8), "bounds"
                assert np.allclose(list(src.transform)[:6], row["transform"], rtol=0, atol=1e-8), (
                    "transform"
                )
                assert (
                    abs(float((src.dataset_mask() != 0).mean()) - row["valid_fraction"]) < 1e-9
                ), "valid mask"
                assert row["center_roundtrip_error_m"] < 1e-6, "center round trip"
                assert row["coordinate_alignment_pass"], "road/DEM alignment"
                footprints.append(
                    {
                        "physical_site_id": row["physical_site_id"],
                        "context_side_m": row["context_side_m"],
                        "route": row["route"],
                        "bands": src.count,
                        "geometry": box(*src.bounds),
                    }
                )
        except (AssertionError, OSError, KeyError) as exc:
            failures.append(
                {
                    "kind": "patch_verification",
                    "site": row["physical_site_id"],
                    "context": row["context_side_m"],
                    "error": str(exc),
                }
            )
    if footprints:
        gpd.GeoDataFrame(footprints, geometry="geometry", crs=METRIC_CRS).to_crs(4326).to_file(
            output / "patch_footprints.geojson", driver="GeoJSON"
        )
    checkpoint = json.loads(
        (
            ROOT
            / "reports/experiments/v7_frozen_validation_checkpoint_20261031/ARTIFACT_MANIFEST.json"
        ).read_text()
    )
    frozen = []
    for name, artifact in checkpoint["artifacts"].items():
        if name == "frozen_rf" or artifact["path"].endswith("/ranked_v7_frozen_rf.parquet"):
            ok = digest(ROOT / artifact["path"]) == artifact["sha256"]
            frozen.append({"name": name, "path": artifact["path"], "unchanged": ok})
            if not ok:
                failures.append({"kind": "frozen_artifact_changed", "name": name})
    result = {
        "patches_checked": len(patches),
        "sources_checked": len(sources),
        "failures": failures,
        "passed": not failures,
        "frozen_artifacts": frozen,
        "active_patch_bytes": sum(Path(p["path"]).stat().st_size for p in patches if p.get("path")),
        "total_storage_bytes": storage_bytes(root),
        "code_sha256": {
            str(p.relative_to(ROOT)): digest(p)
            for p in [
                ROOT / "src/culvert_ai/imagery.py",
                ROOT / "scripts/download_aerial_imagery.py",
                Path(__file__),
            ]
        },
    }
    save_json(output / "verification.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "data/imagery/nys_v7_20261103")
    parser.add_argument("--stage", choices=["pilot", "full"], default="full")
    args = parser.parse_args()
    result = verify(args.root, args.stage)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 2)
