#!/usr/bin/env python3
"""Download and verify georeferenced imagery. Pilot first; no model training."""

from __future__ import annotations

import argparse
import fcntl
import json
from dataclasses import asdict
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from culvert_ai.imagery import (
    ImageryConfig,
    METRIC_CRS,
    PublicImageryClient,
    alignment_checks,
    digest,
    discover_nys,
    extract_patch,
    fetch_export,
    fetch_sources,
    key,
    save_json,
    storage_bytes,
)

ROOT = Path(__file__).resolve().parents[1]
V7 = ROOT / "reports/experiments/v7_physical_crossings_final_20261020/ranked_v7_frozen_rf.parquet"
LABELS = (
    ROOT
    / "reports/experiments/v7_false_positive_analysis_20261101/experimental_suppression_scores.parquet"
)
CORRIDORS = (
    ROOT
    / "reports/experiments/surveyed_route_supervision_v4_20261020/surveyed_route_segments.parquet"
)
QUARANTINE = ROOT / "reports/experiments/region8_data_readiness/negative_label_conflicts.csv"
DEM = ROOT / "data/processed/hydrology/usgs_3dep_10m/dem_projected.tif"


def load_sites(candidates, labels=None, quarantine=None):
    sites = gpd.read_parquet(candidates)
    if sites.empty:
        raise ValueError("No physical candidates supplied")
    if sites.crs is None:
        raise ValueError("Candidate CRS is required")
    sites = sites.to_crs(METRIC_CRS)
    required = ["candidate_id", "physical_site_id", "route", "segment_id", "geometry"]
    if not all(c in sites for c in required):
        raise ValueError(f"Candidates must include {required}")
    sites = sites[required].copy()
    if not sites.physical_site_id.is_unique or not sites.candidate_id.is_unique:
        raise ValueError("Candidate and physical-site IDs must be unique")
    if (
        sites.geometry.is_empty.any()
        or sites.geometry.isna().any()
        or not sites.geom_type.eq("Point").all()
    ):
        raise ValueError("Candidates must be nonempty points")
    if not np.isfinite(sites.total_bounds).all():
        raise ValueError("Nonfinite candidate coordinates")
    sites["label"] = np.nan
    sites["label_provenance"] = "unlabeled_inference_candidate"
    if labels:
        existing = gpd.read_parquet(labels).to_crs(METRIC_CRS).set_index("candidate_id")
        if not existing.index.is_unique:
            raise ValueError("Existing labels have repeated candidate IDs")
        for index, row in sites.iterrows():
            if row.candidate_id not in existing.index:
                continue
            label = existing.loc[row.candidate_id]
            if row.geometry.distance(label.geometry) > 0.001:
                raise ValueError("Label join attempts to change a physical candidate location")
            sites.loc[index, "label"] = label.development_label
            sites.loc[index, "label_provenance"] = label.label_interpretation
    ids = set(pd.read_csv(quarantine).candidate_id) if quarantine else set()
    sites["quarantined"] = sites.candidate_id.isin(ids)
    sites.loc[sites.quarantined, "label"] = np.nan
    sites.loc[sites.quarantined, "label_provenance"] = (
        "quarantined_official_inventory_location_conflict"
    )
    sites["label_eligible"] = sites.label.isin([0, 1]) & ~sites.quarantined
    # Default inputs are historical development data; never declare independence from absence of labels.
    sites["exposure_status"] = "previously_exposed_development_or_unverified_nonuse"
    return sites.sort_values(["route", "physical_site_id"]).reset_index(drop=True)


def pilot_sites(sites):
    # Two spatially separated sites per route, chosen without labels or match outcomes.
    indices = []
    for _, group in sites.groupby("route", sort=True):
        ordered = group.assign(easting=group.geometry.x).sort_values("easting")
        indices.extend([ordered.index[0], ordered.index[-1]])
    return sites.loc[sorted(set(indices))].copy()


def run(args):
    config = ImageryConfig(
        workers=args.workers, max_cache_bytes=int(args.max_storage_gib * 1024**3)
    )
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    output = root / args.stage
    output.mkdir(exist_ok=True)
    sites = load_sites(args.candidates, args.labels, args.quarantine)
    corridors = gpd.read_parquet(args.corridors).to_crs(METRIC_CRS)
    inputs = {
        str(p.resolve()): digest(p)
        for p in [
            args.candidates,
            args.corridors,
            *([args.labels] if args.labels else []),
            *([args.quarantine] if args.quarantine else []),
        ]
    }
    identity = key(
        {
            "inputs": inputs,
            "config": asdict(config),
            "dem": str(args.dem.resolve()),
            "patch_format_version": 2,
        }
    )
    if args.stage == "full":
        pilot_path = root / "pilot" / "summary.json"
        if not pilot_path.exists():
            raise ValueError("Run the pilot before full acquisition")
        pilot = json.loads(pilot_path.read_text())
        if pilot["input_signature"] != identity or not pilot["download_validation_passed"]:
            raise ValueError("Pilot must pass with the same inputs and configuration")
    else:
        sites = pilot_sites(sites)
    save_json(
        output / "input_manifest.json",
        {
            "sha256": inputs,
            "config": asdict(config),
            "input_signature": identity,
            "candidate_bounds": list(sites.total_bounds),
            "candidate_crs": METRIC_CRS,
            "dem_path": str(args.dem.resolve()),
        },
    )
    site_table = sites.drop(columns="geometry").copy()
    site_table["x_m"] = sites.geometry.x
    site_table["y_m"] = sites.geometry.y
    ll = sites.to_crs(4326)
    site_table["longitude"] = ll.geometry.x
    site_table["latitude"] = ll.geometry.y
    site_table.to_csv(output / "candidate_manifest.csv", index=False)
    client = PublicImageryClient(root, config)
    print(f"Discovering actual source coverage for {len(sites)} physical sites", flush=True)
    assignments, sources, query_errors = discover_nys(client, sites, corridors)
    save_json(
        output / "source_plan.json",
        {"assignments": assignments, "sources": sources, "catalog_query_errors": query_errors},
    )
    print(f"Only {len(sources)} intersecting original tiles selected", flush=True)
    ready, failures = fetch_sources(client, sources, lambda msg: print(msg, flush=True))
    save_json(output / "source_download_failures.json", failures)
    alignment = alignment_checks(sites, corridors, args.dem)
    pd.DataFrame(alignment).to_csv(output / "alignment_checks.csv", index=False)
    align = {r["physical_site_id"]: r for r in alignment}
    patches = []
    source_manifest = dict(ready)
    for number, site in enumerate(sites.itertuples(), 1):
        selected = assignments.get(site.physical_site_id, [])
        source_data = [ready[sid] for sid in selected if sid in ready]
        fallback_errors = []
        if not source_data or len(source_data) != len(selected):
            source_data = []
            year = sources[selected[0]]["year"] if selected else None
            for provider in ("nys_render", "naip"):
                try:
                    fallback = fetch_export(client, site.geometry, provider, year)
                    source_data = [fallback]
                    source_manifest[fallback["source_id"]] = fallback
                    break
                except Exception as exc:
                    fallback_errors.append(f"{provider}: {exc}")
        for side in config.contexts_m:
            row = {
                "candidate_id": site.candidate_id,
                "physical_site_id": site.physical_site_id,
                "route": site.route,
                "context_side_m": side,
                "label": None if pd.isna(site.label) else int(site.label),
                "label_eligible": site.label_eligible,
                "quarantined": site.quarantined,
                "label_provenance": site.label_provenance,
                "coordinate_alignment_pass": align[site.physical_site_id][
                    "coordinate_alignment_pass"
                ],
                "fallback_errors": fallback_errors,
            }
            if not source_data:
                row.update(status="missing_coverage_or_download_failure", usable=False)
            else:
                try:
                    # Budget remaining disk before allowing another patch (uncompressed upper bound).
                    res = max(max(s["raster"]["native_resolution_m"]) for s in source_data)
                    estimated = math_patch_bytes(side, res, source_data)
                    if storage_bytes(root) + estimated > config.max_cache_bytes:
                        raise ValueError("Patch would exceed total imagery storage budget")
                    destination = (
                        root / "patches" / "v2" / f"{key(site.physical_site_id)}_{int(side)}m.tif"
                    )
                    info = extract_patch(
                        source_data, site.geometry, side, destination, config.min_valid_fraction
                    )
                    row.update(info)
                except Exception as exc:
                    row.update(status="patch_failure", usable=False, error=str(exc))
            row["training_patch_eligible"] = bool(
                row["usable"] and site.label_eligible and row["coordinate_alignment_pass"]
            )
            patches.append(row)
        # Checkpoint the manifest after each site: a process interruption loses no completed work.
        save_json(output / "patch_manifest.json", patches)
        print(f"Patches {number}/{len(sites)}: {site.route} {site.physical_site_id}", flush=True)
    save_json(output / "source_manifest.json", source_manifest)
    flat = [
        {k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in r.items()}
        for r in patches
    ]
    manifest = pd.DataFrame(flat)
    manifest.to_csv(output / "patch_manifest.csv", index=False)
    manifest.loc[~manifest.usable].to_csv(output / "remaining_failures.csv", index=False)
    site_ready = {
        sid
        for sid in sites.physical_site_id
        if all(r["usable"] for r in patches if r["physical_site_id"] == sid)
    }
    summary = {
        "stage": args.stage,
        "input_signature": identity,
        "physical_sites": len(sites),
        "expected_patches": len(sites) * len(config.contexts_m),
        "usable_patches": sum(r["usable"] for r in patches),
        "sites_with_both_contexts": len(site_ready),
        "remaining_patch_failures": sum(not r["usable"] for r in patches),
        "coordinate_alignment_failures": sum(not r["coordinate_alignment_pass"] for r in alignment),
        "eligible_positive_sites": int(sites.label.eq(1).sum()),
        "eligible_negative_sites": int(sites.label.eq(0).sum()),
        "quarantined_sites": int(sites.quarantined.sum()),
        "eligible_training_sites_with_both_contexts": sum(
            sid in site_ready
            and bool(sites.loc[sites.physical_site_id.eq(sid), "label_eligible"].iloc[0])
            and align[sid]["coordinate_alignment_pass"]
            for sid in sites.physical_site_id
        ),
        "original_sources": sum(s["is_original"] for s in source_manifest.values()),
        "rendered_sources": sum(s["is_rendered"] for s in source_manifest.values()),
        "acquisition_years": sorted({s["year"] for s in source_manifest.values() if s["year"]}),
        "total_storage_bytes": storage_bytes(root),
        "source_download_failures": failures,
        "download_validation_passed": len(site_ready) == len(sites)
        and all(r["coordinate_alignment_pass"] for r in alignment),
        "training_performed": False,
        "independent_validation": False,
        "spatial_accuracy_note": "Alignment checks do not certify absolute image accuracy or visibility of culverts",
    }
    # Detect unintended changes to candidate, labels, or geometry inputs.
    assert all(digest(Path(path)) == expected for path, expected in inputs.items())
    save_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def math_patch_bytes(side, resolution, sources):
    return (
        int(np.ceil(side / resolution)) ** 2 * len(sources[0]["raster"]["spectral_bands"]) * 4
        + 65536
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["pilot", "full"], required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "data/imagery/nys_v7_20261103")
    parser.add_argument("--candidates", type=Path, default=V7)
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--quarantine", type=Path, default=QUARANTINE)
    parser.add_argument(
        "--inference-only", action="store_true", help="Do not load any labels or inventory"
    )
    parser.add_argument("--corridors", type=Path, default=CORRIDORS)
    parser.add_argument("--dem", type=Path, default=DEM)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-storage-gib", type=float, default=2)
    args = parser.parse_args()
    if args.inference_only:
        args.labels = args.quarantine = None
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SystemExit(
                "Another downloader is using this cache; resume after it exits"
            ) from exc
        summary = run(args)
    raise SystemExit(0 if summary["download_validation_passed"] else 2)


if __name__ == "__main__":
    main()
