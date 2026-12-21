#!/usr/bin/env python3
"""Two-phase, candidate-sealed evaluation for completely surveyed new routes."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import numpy as np
import pandas as pd

from scripts.evaluate_v7_physical_crossings import rank
from scripts.validate_inventory_heldout_roads import match_one_to_one
from staging.v7_physical_sites import conservative_consolidation


TOLERANCES = (5, 10, 15, 20, 25, 50)


def read_vector(path: Path) -> gpd.GeoDataFrame:
    frame = gpd.read_parquet(path) if path.suffix.casefold() == ".parquet" else gpd.read_file(path)
    if frame.crs is None:
        raise ValueError(f"Missing CRS: {path}")
    return frame.to_crs(32618)


def digest_ids(frame: gpd.GeoDataFrame) -> str:
    return hashlib.sha256(
        "\n".join(sorted(frame.physical_site_id.astype(str))).encode()
    ).hexdigest()


def seal_candidates(
    boundaries_path: Path,
    candidate_paths: list[Path],
    output: Path,
    corridor_buffer_m: float,
) -> None:
    if output.exists():
        raise FileExistsError("Choose a new output directory; seals are immutable")
    output.mkdir(parents=True)
    boundaries = read_vector(boundaries_path)
    if boundaries.empty:
        raise ValueError("Exact surveyed route boundaries are empty")
    corridor = boundaries.geometry.buffer(corridor_buffer_m).union_all()
    frames = []
    for source_number, path in enumerate(candidate_paths, start=1):
        frame = read_vector(path)
        frame = frame.iloc[frame.sindex.query(corridor, predicate="intersects")].copy()
        frame["validation_source_file"] = path.name
        frame["validation_source_number"] = source_number
        frames.append(frame)
    candidates = gpd.GeoDataFrame(
        pd.concat(frames, ignore_index=True, sort=False), geometry="geometry", crs=32618
    )
    if candidates.empty:
        raise ValueError("No physical hypotheses fall inside the surveyed boundaries")
    if "candidate_id" not in candidates or "existing_rf_score" not in candidates:
        raise ValueError("Candidates require candidate_id and existing_rf_score")
    candidates = candidates.sort_values(
        ["candidate_id", "validation_source_number"], kind="stable"
    ).drop_duplicates("candidate_id")
    combined = conservative_consolidation(candidates)
    queue = rank(combined)
    boundaries.to_parquet(output / "survey_boundaries.parquet", index=False)
    queue.to_parquet(output / "sealed_ranked_candidates.parquet", index=False)
    seal = {
        "sealed": True,
        "inventory_loaded": False,
        "inventory_coordinates_used_for_generation": False,
        "corridor_buffer_m": corridor_buffer_m,
        "candidate_sources": [str(path) for path in candidate_paths],
        "physical_sites": len(queue),
        "physical_site_ids_sha256": digest_ids(queue),
    }
    (output / "candidate_seal.json").write_text(json.dumps(seal, indent=2) + "\n")


def evaluate_inventory(sealed: Path, inventory_path: Path, output: Path) -> None:
    seal = json.loads((sealed / "candidate_seal.json").read_text())
    queue = gpd.read_parquet(sealed / "sealed_ranked_candidates.parquet").to_crs(32618)
    if digest_ids(queue) != seal["physical_site_ids_sha256"]:
        raise ValueError("Candidate seal does not match the ranked candidate file")
    boundaries = gpd.read_parquet(sealed / "survey_boundaries.parquet").to_crs(32618)
    inventory = read_vector(inventory_path).reset_index(drop=True)
    if "actual_id" not in inventory or not inventory.actual_id.is_unique:
        raise ValueError("Complete inventory requires unique actual_id values")
    corridor = boundaries.geometry.buffer(float(seal["corridor_buffer_m"])).union_all()
    outside = ~inventory.geometry.intersects(corridor)
    if outside.any():
        raise ValueError(f"{int(outside.sum())} inventory records fall outside the exact survey corridor")
    output.mkdir(parents=True, exist_ok=False)
    truth_xy = np.c_[inventory.geometry.x, inventory.geometry.y]
    rows = []
    for tolerance in TOLERANCES:
        matched = match_one_to_one(queue, truth_xy, tolerance)
        rows.append(
            {
                "tolerance_m": tolerance,
                "physical_sites": len(queue),
                "actual_culverts": len(inventory),
                "matched_one_to_one": len(matched),
                "recall": len(matched) / len(inventory) if len(inventory) else np.nan,
                "median_localization_error_m": float(matched.distance_m.median()) if len(matched) else np.nan,
            }
        )
    pd.DataFrame(rows).to_csv(output / "matching_results.csv", index=False)
    (output / "evaluation_manifest.json").write_text(
        json.dumps(
            {
                "candidate_seal": seal,
                "inventory": str(inventory_path),
                "inventory_records": len(inventory),
                "development_exposed": False,
            },
            indent=2,
        )
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    seal = commands.add_parser("seal", help="Generate and seal a label-free candidate queue")
    seal.add_argument("--boundaries", type=Path, required=True)
    seal.add_argument("--candidates", type=Path, nargs="+", required=True)
    seal.add_argument("--output", type=Path, required=True)
    seal.add_argument("--corridor-buffer-m", type=float, default=100.0)
    evaluate = commands.add_parser("evaluate", help="Load inventory only after sealing")
    evaluate.add_argument("--sealed", type=Path, required=True)
    evaluate.add_argument("--inventory", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.command == "seal":
        seal_candidates(
            arguments.boundaries,
            arguments.candidates,
            arguments.output,
            arguments.corridor_buffer_m,
        )
    else:
        evaluate_inventory(arguments.sealed, arguments.inventory, arguments.output)


if __name__ == "__main__":
    main()
