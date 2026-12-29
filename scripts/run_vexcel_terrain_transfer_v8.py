#!/usr/bin/env python3
"""Run the controlled Vexcel-to-NYS 1 m terrain-transfer experiment."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import shutil
import struct
import sys
import tempfile
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio.transform import rowcol
from scipy.spatial import cKDTree
from shapely.geometry import box

from culvert_ai.flow_c_bundle import sha256_file
from culvert_ai.highres_terrain import (
    condition_and_route,
    flow_crossings,
    nearest_flow_support,
    reproject_dem,
    resample_dem,
    terrain_low_candidates,
    write_derivative_rasters,
)
from scripts.evaluate_v7_physical_crossings import (
    controls,
    coverage_metrics,
    frozen_scores,
    rank,
    retrieval_metrics,
)
from scripts.inspect_vexcel_archive import extract_tile_index
from scripts.validate_inventory_heldout_roads import match_one_to_one
from staging.hydrology_sites import physical_measurements
from staging.v7_physical_sites import conservative_consolidation


VEXCEL = Path("/Users/Carli/Downloads/vexcel.zip")
SOURCE = ROOT / "reports/experiments/surveyed_route_supervision_v4_20261020"
V7 = ROOT / "reports/experiments/v7_physical_crossings_final_20261020"
HYDRO10 = ROOT / "data/processed/hydrology/usgs_3dep_10m"
RAW = ROOT / "data/raw/vexcel_terrain_transfer_v8"
WORK = ROOT / "data/interim/vexcel_terrain_transfer_v8"
REPORT = ROOT / "reports/experiments/vexcel_terrain_transfer_v8"
RESOLUTIONS = (0.15, 0.5, 1.0, 3.0)
FLOW_THRESHOLDS = (500.0, 1_000.0, 2_500.0, 5_000.0, 10_000.0)


def save_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n")


def directory_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def load_census_roads() -> gpd.GeoDataFrame:
    parts = []
    for path in sorted((RAW / "census_roads").glob("*.zip")):
        frame = gpd.read_file(f"zip://{path}").to_crs(4326)
        parts.append(frame)
    if not parts:
        raise FileNotFoundError("Download the bounded Census road ZIPs before running v8")
    roads = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=4326)
    roads = roads.drop_duplicates("LINEARID").reset_index(drop=True)
    roads["id"] = roads.LINEARID.astype(str)
    roads["name"] = roads.FULLNAME.fillna(roads.MTFCC).astype(str)
    roads["route_id"] = roads.id
    return roads


def open_vexcel_index(temporary: Path) -> gpd.GeoDataFrame:
    return gpd.read_file(extract_tile_index(VEXCEL, temporary)).to_crs(4326)


def extract_vexcel_window(
    tiles: gpd.GeoDataFrame,
    bounds_3857: tuple[float, float, float, float],
    output: Path,
) -> Path:
    query = box(*bounds_3857)
    selected = tiles.to_crs(3857)
    selected = selected.loc[selected.geometry.intersects(query)].sort_values("ID", kind="stable")
    if selected.empty:
        raise ValueError(f"No Vexcel tiles cover {bounds_3857}")
    sources = []
    try:
        for tile_id in selected.ID.astype(str):
            sources.append(rasterio.open(f"zip://{VEXCEL}!vexcel/dtm/{tile_id}.tif"))
        data, transform = merge(
            sources,
            bounds=bounds_3857,
            res=sources[0].res,
            nodata=-9999.0,
            dtype="float32",
        )
        profile = sources[0].profile.copy()
        profile.update(
            width=data.shape[2],
            height=data.shape[1],
            transform=transform,
            count=1,
            dtype="float32",
            nodata=-9999.0,
            compress="deflate",
            tiled=True,
            BIGTIFF="IF_SAFER",
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(output, "w", **profile) as dst:
            dst.write(data[0], 1)
    finally:
        for source in sources:
            source.close()
    return output


def select_vexcel_windows(
    roads_wgs84: gpd.GeoDataFrame,
    tiles: gpd.GeoDataFrame,
    pilot_dir: Path,
) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    footprint = tiles.geometry.union_all()
    roads = gpd.clip(roads_wgs84, gpd.GeoDataFrame(geometry=[footprint], crs=4326))
    roads = roads.explode(index_parts=False).reset_index(drop=True).to_crs(3857)
    roads = roads.loc[roads.geometry.length.ge(300)].sort_values("id", kind="stable").reset_index(drop=True)
    if len(roads) < 24:
        raise ValueError("Too few road segments inside the Vexcel footprint")
    positions = np.unique(np.linspace(0, len(roads) - 1, 24).round().astype(int))
    candidates = []
    for position in positions:
        row = roads.iloc[position]
        center = row.geometry.interpolate(0.5, normalized=True)
        bounds = (center.x - 48, center.y - 48, center.x + 48, center.y + 48)
        preview = pilot_dir / "selection" / f"preview_{position:03d}.tif"
        extract_vexcel_window(tiles, bounds, preview)
        with rasterio.open(preview) as src:
            values = src.read(1, masked=True).astype(float).filled(np.nan)
        candidates.append(
            {
                "road_position": int(position),
                "road_id": str(row.id),
                "road_name": str(row["name"]),
                "center_x_3857": float(center.x),
                "center_y_3857": float(center.y),
                "relief_m": float(np.nanpercentile(values, 95) - np.nanpercentile(values, 5)),
                "stddev_m": float(np.nanstd(values)),
            }
        )
    table = pd.DataFrame(candidates).sort_values(
        ["relief_m", "road_id"], kind="stable"
    ).reset_index(drop=True)
    chosen_positions = np.unique(np.linspace(0, len(table) - 1, 4).round().astype(int))
    selected_table = table.iloc[chosen_positions].copy().reset_index(drop=True)
    selected_table["window_id"] = [f"vexcel_{index + 1}" for index in range(len(selected_table))]
    selected_roads = roads.loc[
        roads.id.astype(str).isin(selected_table.road_id.astype(str))
    ].copy()
    shutil.rmtree(pilot_dir / "selection", ignore_errors=True)
    return selected_table, selected_roads


def scaled_rgb(values: np.ndarray, *, diverging: bool = False) -> np.ndarray:
    finite = np.isfinite(values)
    if not finite.any():
        return np.full((*values.shape, 3), 245, dtype=np.uint8)
    if diverging:
        limit = max(abs(float(np.nanpercentile(values, 2))), abs(float(np.nanpercentile(values, 98))), 1e-9)
        scaled = np.clip(values / limit, -1, 1)
        rgb = np.stack(
            [np.where(scaled >= 0, 245, 245 * (1 + scaled)),
             245 * (1 - np.abs(scaled)),
             np.where(scaled <= 0, 245, 245 * (1 - scaled))],
            axis=-1,
        )
    else:
        low, high = np.nanpercentile(values, [2, 98])
        scaled = np.clip((values - low) / max(high - low, 1e-9), 0, 1)
        rgb = np.stack([40 + 190 * scaled, 70 + 170 * scaled, 110 + 120 * scaled], axis=-1)
    rgb[~finite] = (245, 245, 245)
    return np.asarray(rgb, dtype=np.uint8)


def _resize_panel(rgb: np.ndarray, side: int = 320) -> np.ndarray:
    rows = np.linspace(0, rgb.shape[0] - 1, side).round().astype(int)
    columns = np.linspace(0, rgb.shape[1] - 1, side).round().astype(int)
    return rgb[np.ix_(rows, columns)]


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))


def save_png(path: Path, rgb: np.ndarray) -> None:
    height, width, channels = rgb.shape
    if channels != 3 or rgb.dtype != np.uint8:
        raise ValueError("PNG writer requires uint8 RGB data")
    raw = b"".join(b"\x00" + rgb[row].tobytes() for row in range(height))
    payload = b"\x89PNG\r\n\x1a\n"
    payload += _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    payload += _png_chunk(b"IDAT", zlib.compress(raw, level=6))
    payload += _png_chunk(b"IEND", b"")
    path.write_bytes(payload)


def draw_line(canvas: np.ndarray, points: list[tuple[float, float]], color: tuple[int, int, int], width: int = 1) -> None:
    for (x0, y0), (x1, y1) in zip(points[:-1], points[1:], strict=False):
        steps = max(1, int(max(abs(x1 - x0), abs(y1 - y0))))
        xs = np.linspace(x0, x1, steps + 1).round().astype(int)
        ys = np.linspace(y0, y1, steps + 1).round().astype(int)
        for offset_x in range(-(width // 2), width // 2 + 1):
            for offset_y in range(-(width // 2), width // 2 + 1):
                xx, yy = xs + offset_x, ys + offset_y
                valid = (xx >= 0) & (xx < canvas.shape[1]) & (yy >= 0) & (yy < canvas.shape[0])
                canvas[yy[valid], xx[valid]] = color


def draw_circle(canvas: np.ndarray, x: float, y: float, radius: int, color: tuple[int, int, int]) -> None:
    cx, cy = int(round(x)), int(round(y))
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    mask = xx**2 + yy**2 <= radius**2
    y0, y1 = max(0, cy - radius), min(canvas.shape[0], cy + radius + 1)
    x0, x1 = max(0, cx - radius), min(canvas.shape[1], cx + radius + 1)
    submask = mask[y0 - (cy - radius) : y1 - (cy - radius), x0 - (cx - radius) : x1 - (cx - radius)]
    canvas[y0:y1, x0:x1][submask] = color


def diagnostic_figure(
    dem: Path,
    derivative_dir: Path,
    hydrology_dir: Path,
    roads: gpd.GeoDataFrame,
    crossings: gpd.GeoDataFrame,
    output: Path,
    truth: gpd.GeoDataFrame | None = None,
) -> None:
    with rasterio.open(dem) as src:
        elevation = src.read(1, masked=True).astype(float).filled(np.nan)
        transform = src.transform
        crs = src.crs
    with rasterio.open(derivative_dir / "slope_degrees.tif") as src:
        slope = src.read(1, masked=True).astype(float).filled(np.nan)
    with rasterio.open(derivative_dir / "profile_curvature.tif") as src:
        curvature = src.read(1, masked=True).astype(float).filled(np.nan)
    with rasterio.open(hydrology_dir / "upstream_area_m2.tif") as src:
        area = src.read(1, masked=True).astype(float).filled(np.nan)
    panels = [
        _resize_panel(scaled_rgb(elevation)),
        _resize_panel(scaled_rgb(slope)),
        _resize_panel(scaled_rgb(curvature, diverging=True)),
        _resize_panel(scaled_rgb(np.log1p(np.maximum(area, 0)))),
        _resize_panel(scaled_rgb(elevation)),
    ]
    canvas = np.full((340, 320 * 5, 3), 255, dtype=np.uint8)
    header_colors = [(80, 130, 180), (230, 150, 50), (170, 80, 150), (50, 150, 140), (90, 90, 90)]
    for index, (panel, header_color) in enumerate(zip(panels, header_colors, strict=True)):
        canvas[:20, index * 320 : (index + 1) * 320] = header_color
        canvas[20:340, index * 320 : (index + 1) * 320] = panel
    scale_x = 320 / elevation.shape[1]
    scale_y = 320 / elevation.shape[0]
    road_layer = roads.to_crs(crs)
    for geometry in road_layer.geometry:
        # Draw into final panel by offsetting pixel coordinates manually.
        for part in ([geometry] if geometry.geom_type == "LineString" else getattr(geometry, "geoms", [])):
            if part.geom_type != "LineString":
                continue
            pixels = []
            for x, y in part.coords:
                row, col = rowcol(transform, x, y)
                pixels.append((4 * 320 + col * scale_x, 20 + row * scale_y))
            if len(pixels) >= 2:
                draw_line(canvas, pixels, (255, 255, 255), width=3)
                draw_line(canvas, pixels, (20, 20, 20), width=1)
    for point in crossings.to_crs(crs).geometry:
        row, col = rowcol(transform, point.x, point.y)
        x, y = 4 * 320 + col * scale_x, 20 + row * scale_y
        draw_circle(canvas, x, y, 4, (255, 70, 20))
    if truth is not None:
        for point in truth.to_crs(crs).geometry:
            row, col = rowcol(transform, point.x, point.y)
            x, y = 4 * 320 + col * scale_x, 20 + row * scale_y
            draw_line(canvas, [(x - 5, y - 5), (x + 5, y + 5)], (0, 0, 0), width=2)
            draw_line(canvas, [(x - 5, y + 5), (x + 5, y - 5)], (0, 0, 0), width=2)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_png(output, canvas)


def run_vexcel_pilot(report: Path, work: Path) -> pd.DataFrame:
    pilot_dir = work / "vexcel_pilot"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vexcel-v8-index-") as temporary:
        tiles = open_vexcel_index(Path(temporary))
        roads = load_census_roads()
        selected, _selected_roads = select_vexcel_windows(roads, tiles, pilot_dir)
        selected.to_csv(report / "vexcel_window_selection.csv", index=False)
        all_roads = gpd.clip(roads, gpd.GeoDataFrame(geometry=[tiles.geometry.union_all()], crs=4326))
        metrics = []
        for row in selected.itertuples():
            bounds = (
                row.center_x_3857 - 128,
                row.center_y_3857 - 128,
                row.center_x_3857 + 128,
                row.center_y_3857 + 128,
            )
            source3857 = pilot_dir / row.window_id / "source_3857.tif"
            source015 = pilot_dir / row.window_id / "dem_0p15m.tif"
            extract_vexcel_window(tiles, bounds, source3857)
            reproject_dem(source3857, source015, "EPSG:32618", 0.15)
            with rasterio.open(source015) as src:
                window_bounds = src.bounds
            window_roads = gpd.clip(
                all_roads.to_crs(32618),
                gpd.GeoDataFrame(geometry=[box(*window_bounds)], crs=32618),
            )
            window_roads = window_roads.explode(index_parts=False).reset_index(drop=True)
            for road_position in range(len(window_roads)):
                if "id" not in window_roads or pd.isna(window_roads.loc[road_position, "id"]):
                    window_roads.loc[road_position, "id"] = f"vexcel_road_{road_position}"
            resolution_crossings = {}
            for resolution in RESOLUTIONS:
                label = str(resolution).replace(".", "p")
                dem = source015 if resolution == 0.15 else pilot_dir / row.window_id / f"dem_{label}m.tif"
                if resolution != 0.15:
                    resample_dem(source015, dem, resolution, method=Resampling.average)
                derivatives = pilot_dir / row.window_id / f"derivatives_{label}m"
                hydrology = pilot_dir / row.window_id / f"hydrology_{label}m"
                write_derivative_rasters(dem, derivatives)
                condition_and_route(dem, hydrology, maximum_search_distance_m=60, maximum_breach_cost_m=3)
                crossings = flow_crossings(
                    window_roads,
                    hydrology,
                    thresholds_m2=(100.0, 250.0, 500.0, 1_000.0),
                )
                resolution_crossings[resolution] = crossings
                with rasterio.open(dem) as src:
                    z = src.read(1, masked=True).astype(float).filled(np.nan)
                    cells = int(np.isfinite(z).sum())
                with rasterio.open(derivatives / "slope_degrees.tif") as src:
                    slope = src.read(1, masked=True).astype(float).filled(np.nan)
                with rasterio.open(derivatives / "negative_tpi_15m.tif") as src:
                    tpi = src.read(1, masked=True).astype(float).filled(np.nan)
                with rasterio.open(hydrology / "upstream_area_m2.tif") as src:
                    area = src.read(1, masked=True).astype(float).filled(np.nan)
                metrics.append(
                    {
                        "window_id": row.window_id,
                        "terrain_stratum_relief_m": row.relief_m,
                        "resolution_m": resolution,
                        "valid_cells": cells,
                        "slope_p95_degrees": float(np.nanpercentile(slope, 95)),
                        "positive_tpi15_fraction": float(np.nanmean(tpi > 0.05)),
                        "cells_with_500m2_area": int(np.nansum(area >= 500)),
                        "physical_flow_crossings": len(crossings),
                    }
                )
                if resolution == 1.0:
                    diagnostic_figure(
                        dem,
                        derivatives,
                        hydrology,
                        window_roads,
                        crossings,
                        report / "figures" / f"{row.window_id}_terrain.png",
                    )
            reference = resolution_crossings[0.15]
            reference_xy = np.c_[reference.geometry.x, reference.geometry.y] if len(reference) else np.empty((0, 2))
            for metric in metrics:
                if metric["window_id"] != row.window_id:
                    continue
                crossings = resolution_crossings[metric["resolution_m"]]
                if not len(reference):
                    metric["reference_crossings_retained_within_3m"] = None
                elif not len(crossings):
                    metric["reference_crossings_retained_within_3m"] = 0
                else:
                    retained = match_one_to_one(crossings, reference_xy, 3.0)
                    metric["reference_crossings_retained_within_3m"] = len(retained)
    result = pd.DataFrame(metrics)
    result.to_csv(report / "resolution_metrics.csv", index=False)
    return result


def route_metadata(frame: gpd.GeoDataFrame, segments: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    result = frame.copy()
    mapping = segments.set_index("segment_id").route.to_dict()
    result["segment_id"] = result.road_id.astype(str)
    result["route"] = result.segment_id.map(mapping)
    return result


def prepare_baseline() -> gpd.GeoDataFrame:
    baseline = gpd.read_parquet(SOURCE / "sealed_physical_crossing_features.parquet").to_crs(32618)
    baseline["candidate_source"] = baseline.candidate_source.fillna("current_physical_generator")
    baseline["physical_evidence"] = [
        json.dumps({"current_support_sources": str(value)}, sort_keys=True)
        for value in baseline.support_sources.fillna("")
    ]
    baseline["drainage_path_identity"] = baseline.channel_key.fillna("").astype(str)
    baseline["existing_rf_score"] = pd.to_numeric(baseline.existing_rf_score, errors="coerce")
    return baseline


def measure_new_candidates(
    candidates: gpd.GeoDataFrame,
    segments: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    if candidates.empty:
        return candidates
    all_roads = gpd.read_file(ROOT / "data/raw/roads.gpkg").to_crs(32618)
    all_roads["route_id"] = all_roads.id.astype(str)
    feature_roads = gpd.GeoDataFrame(
        pd.concat([all_roads, segments], ignore_index=True, sort=False),
        geometry="geometry",
        crs=32618,
    )
    streams = gpd.read_file(ROOT / "data/raw/streams.gpkg").to_crs(32618)
    measured = physical_measurements(candidates, feature_roads, streams, HYDRO10)
    measured = route_metadata(measured, segments)
    measured["existing_rf_score"] = frozen_scores(measured)
    return measured


def combine_unique(frames: list[gpd.GeoDataFrame]) -> gpd.GeoDataFrame:
    result = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True, sort=False), geometry="geometry", crs=32618)
    return result.drop_duplicates("candidate_id", keep="first").reset_index(drop=True)


def run_target_transfer(report: Path, work: Path) -> tuple[dict[str, gpd.GeoDataFrame], pd.DataFrame]:
    segments = gpd.read_parquet(SOURCE / "surveyed_route_segments.parquet").to_crs(32618)
    flow_parts, terrain_parts = [], []
    for route_key, route_name in (("ny214", "NY214"), ("ny28", "NY28")):
        dem = RAW / "nys_1m" / f"{route_key}_1m.tif"
        route_segments = segments.loc[segments.route.eq(route_name)].copy()
        route_work = work / "target" / route_key
        derivatives = route_work / "derivatives_1m"
        hydrology = route_work / "hydrology_1m"
        write_derivative_rasters(dem, derivatives)
        condition_and_route(dem, hydrology, maximum_search_distance_m=100, maximum_breach_cost_m=5)
        flow = route_metadata(flow_crossings(route_segments, hydrology, thresholds_m2=FLOW_THRESHOLDS), segments)
        terrain = route_metadata(terrain_low_candidates(route_segments, dem, derivatives), segments)
        terrain = nearest_flow_support(terrain, flow, maximum_distance_m=15)
        flow_parts.append(flow)
        terrain_parts.append(terrain)

    flow = combine_unique(flow_parts)
    terrain = combine_unique(terrain_parts)
    new = measure_new_candidates(combine_unique([flow, terrain]), segments)
    measured_flow = new.loc[new.candidate_source.eq("multiscale_conditioned_d8_crossing")].copy()
    measured_terrain = new.loc[new.candidate_source.eq("highres_terrain_crossing")].copy()
    baseline = prepare_baseline()

    multiscale_new = measured_flow.loc[measured_flow.threshold_support_count.ge(2)].copy()
    flow_new = measured_flow.loc[measured_flow.upstream_area_at_link_m2.ge(2_500)].copy()
    combined_new = combine_unique(
        [measured_flow.loc[measured_flow.upstream_area_at_link_m2.ge(1_000)], measured_terrain]
    )
    combined = combine_unique([baseline, combined_new])
    variants = {
        "BASELINE": baseline,
        "MULTISCALE": combine_unique([baseline, multiscale_new]),
        "TERRAIN": combine_unique([baseline, measured_terrain]),
        "FLOW": combine_unique([baseline, flow_new]),
        "COMBINED": combined,
        "GROUPED": conservative_consolidation(combined),
    }
    for name, frame in variants.items():
        if "route" not in frame:
            variants[name] = route_metadata(frame, segments)

    seal = {
        "sealed_before_inventory_load": True,
        "inventory_coordinates_used_for_generation": False,
        "flow_thresholds_m2": FLOW_THRESHOLDS,
        "terrain_profile_minimum_dip_m": 0.15,
        "terrain_sample_spacing_m": 2.0,
        "terrain_suppression_distance_m": 15.0,
        "variant_counts": {name: len(frame) for name, frame in variants.items()},
        "grouped_candidate_ids_sha256": hashlib.sha256(
            "\n".join(sorted(variants["GROUPED"].candidate_id.astype(str))).encode()
        ).hexdigest(),
    }
    save_json(report / "candidate_seal.json", seal)
    measured_flow.to_parquet(report / "nys_1m_flow_crossings.parquet", index=False)
    measured_terrain.to_parquet(report / "nys_1m_terrain_lows.parquet", index=False)
    variants["GROUPED"].to_parquet(report / "grouped_v8_sites.parquet", index=False)
    rank(variants["GROUPED"]).to_parquet(report / "ranked_grouped_frozen_rf.parquet", index=False)

    # Inventory enters only after the population and hashes above are saved.
    truth = gpd.read_parquet(SOURCE / "heldout_survey_inventory.parquet").to_crs(32618)
    coverage_rows, match_ids = [], {}
    for name, frame in variants.items():
        rows, ids = coverage_metrics(name, frame, truth, segments)
        coverage_rows.extend(rows)
        match_ids[name] = ids
    coverage = pd.DataFrame(coverage_rows)
    baseline_ids = match_ids["BASELINE"]
    coverage["added_matches_vs_baseline_at20"] = coverage.system.map(
        lambda name: len(match_ids[name] - baseline_ids)
    )
    coverage["lost_matches_vs_baseline_at20"] = coverage.system.map(
        lambda name: len(baseline_ids - match_ids[name])
    )
    coverage.to_csv(report / "MATCHING_RESULTS.csv", index=False)

    retrieval, counts = retrieval_metrics(variants, truth, segments)
    control_frame = controls(segments, truth, counts | {117})
    retrieval = retrieval.merge(
        control_frame,
        left_on="predicted_sites",
        right_on="prediction_count",
        how="left",
        validate="many_to_one",
    )
    retrieval.to_csv(report / "fixed_budget_retrieval.csv", index=False)
    control_frame.to_csv(report / "road_sampling_controls.csv", index=False)

    comparisons = []
    for name, frame in variants.items():
        wgs = frame.to_crs(4326)
        for row in wgs.itertuples():
            comparisons.append(
                {
                    "variant": name,
                    "candidate_id": row.candidate_id,
                    "physical_site_id": getattr(row, "physical_site_id", ""),
                    "route": getattr(row, "route", None),
                    "road_id": row.road_id,
                    "candidate_source": getattr(row, "candidate_source", None),
                    "is_new_v8": str(row.candidate_id) not in set(baseline.candidate_id.astype(str)),
                    "existing_rf_score": getattr(row, "existing_rf_score", np.nan),
                    "longitude": row.geometry.x,
                    "latitude": row.geometry.y,
                    "physical_evidence": getattr(row, "physical_evidence", None),
                }
            )
    pd.DataFrame(comparisons).to_csv(report / "CANDIDATE_COMPARISON.csv", index=False)

    per_culvert = []
    for name, frame in variants.items():
        ordered = frame.reset_index(drop=True)
        truth_xy = np.c_[truth.geometry.x, truth.geometry.y]
        matched = match_one_to_one(ordered, truth_xy, 20)
        lookup = {int(row.real_row): row for row in matched.itertuples()}
        nearest_distance, nearest_row = cKDTree(
            np.c_[ordered.geometry.x, ordered.geometry.y]
        ).query(truth_xy)
        for index, actual in truth.reset_index(drop=True).iterrows():
            match = lookup.get(index)
            matched_site = ordered.iloc[int(match.site_row)] if match is not None else None
            nearest_site = ordered.iloc[int(nearest_row[index])]
            per_culvert.append(
                {
                    "variant": name,
                    "actual_id": actual.actual_id,
                    "route": actual.route,
                    "matched_20m": match is not None,
                    "candidate_id": matched_site.candidate_id if match is not None else "",
                    "distance_m": match.distance_m if match is not None else np.nan,
                    "nearest_candidate_distance_m": nearest_distance[index],
                    "nearest_candidate_source": getattr(nearest_site, "candidate_source", ""),
                    "nearest_candidate_id": nearest_site.candidate_id,
                }
            )
    pd.DataFrame(per_culvert).to_csv(report / "per_culvert_matching.csv", index=False)

    for route_key, route_name in (("ny214", "NY214"), ("ny28", "NY28")):
        route_work = work / "target" / route_key
        route_truth = truth.loc[truth.route.eq(route_name)]
        route_sites = variants["GROUPED"].loc[variants["GROUPED"].route.eq(route_name)]
        diagnostic_figure(
            RAW / "nys_1m" / f"{route_key}_1m.tif",
            route_work / "derivatives_1m",
            route_work / "hydrology_1m",
            segments.loc[segments.route.eq(route_name)],
            route_sites,
            report / "figures" / f"{route_key}_transfer.png",
            truth=route_truth,
        )
    return variants, retrieval


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--skip-vexcel-pilot", action="store_true")
    arguments = parser.parse_args()
    report, work = arguments.output, arguments.work
    if (report / "COMPLETE.json").exists():
        raise FileExistsError("Completed v8 experiment is immutable")
    report.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    initial_disk = directory_bytes(work)
    resolution = None if arguments.skip_vexcel_pilot else run_vexcel_pilot(report, work)
    variants, retrieval = run_target_transfer(report, work)
    elapsed = time.perf_counter() - started
    usage = resource.getrusage(resource.RUSAGE_SELF)
    peak = int(usage.ru_maxrss)
    # macOS reports bytes; Linux reports KiB.
    peak_bytes = peak if sys.platform == "darwin" else peak * 1024
    profile = {
        "runtime_seconds": elapsed,
        "peak_process_rss_bytes": peak_bytes,
        "work_disk_bytes_added": directory_bytes(work) - initial_disk,
        "raw_nys_dem_bytes": directory_bytes(RAW / "nys_1m"),
        "vexcel_archive_bytes": VEXCEL.stat().st_size,
        "resolutions_m": RESOLUTIONS,
        "vexcel_windows": 0 if resolution is None else int(resolution.window_id.nunique()),
        "target_variant_counts": {name: len(frame) for name, frame in variants.items()},
    }
    save_json(report / "compute_profile.json", profile)
    inputs = {
        # The archive is roughly 68 GB.  Record immutable-enough local provenance
        # without re-reading the entire file after every bounded experiment run.
        "vexcel_archive_size_bytes": VEXCEL.stat().st_size,
        "vexcel_archive_mtime_ns": VEXCEL.stat().st_mtime_ns,
        "nys_ny214_1m": sha256_file(RAW / "nys_1m/ny214_1m.tif"),
        "nys_ny28_1m": sha256_file(RAW / "nys_1m/ny28_1m.tif"),
        "baseline_candidates": sha256_file(SOURCE / "sealed_physical_crossing_features.parquet"),
        "surveyed_inventory": sha256_file(SOURCE / "heldout_survey_inventory.parquet"),
    }
    save_json(report / "input_hashes.json", inputs)
    save_json(
        report / "COMPLETE.json",
        {
            "completed": True,
            "production_modified": False,
            "frozen_models_modified": False,
            "inventory_used_after_candidate_seal": True,
        },
    )
    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
