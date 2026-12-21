"""Resolution-aware, label-free terrain utilities for the v8 research experiment."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Callable

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform_bounds
from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter
from shapely.geometry import Point
from whitebox.whitebox_tools import WhiteboxTools

from staging.discovery_sites import crossing_links, drainage_links
from staging.hydrology_sites import line_parts, metric, raster_sample


CRS = "EPSG:32618"
NODATA = -9999.0


def stable_id(*parts: object) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:24]


def resample_dem(
    source: str | Path,
    destination: str | Path,
    resolution_m: float,
    *,
    method: Resampling = Resampling.average,
) -> Path:
    """Downsample a projected DTM with an explicit physical output resolution."""

    if resolution_m <= 0:
        raise ValueError("resolution_m must be positive")
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(source) as src:
        if src.crs is None or not src.crs.is_projected:
            raise ValueError("A projected source DTM is required")
        left, bottom, right, top = src.bounds
        width = math.ceil((right - left) / resolution_m)
        height = math.ceil((top - bottom) / resolution_m)
        transform = from_origin(left, top, resolution_m, resolution_m)
        profile = src.profile.copy()
        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)
        profile.update(
            width=width,
            height=height,
            transform=transform,
            count=1,
            dtype="float32",
            nodata=NODATA,
            compress="deflate",
            tiled=True,
            BIGTIFF="IF_SAFER",
        )
        destination_array = np.full((height, width), NODATA, dtype="float32")
        reproject(
            source=rasterio.band(src, 1),
            destination=destination_array,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=transform,
            dst_crs=src.crs,
            dst_nodata=NODATA,
            resampling=method,
        )
        with rasterio.open(destination, "w", **profile) as dst:
            dst.write(destination_array, 1)
    return destination


def reproject_dem(
    source: str | Path,
    destination: str | Path,
    target_crs: str,
    resolution_m: float,
    *,
    method: Resampling = Resampling.bilinear,
) -> Path:
    """Reproject a bounded elevation window to a square metric grid."""

    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(source) as src:
        left, bottom, right, top = transform_bounds(
            src.crs, target_crs, *src.bounds, densify_pts=21
        )
        width = math.ceil((right - left) / resolution_m)
        height = math.ceil((top - bottom) / resolution_m)
        transform = from_origin(left, top, resolution_m, resolution_m)
        profile = src.profile.copy()
        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)
        profile.update(
            crs=target_crs,
            transform=transform,
            width=width,
            height=height,
            count=1,
            dtype="float32",
            nodata=NODATA,
            compress="deflate",
            tiled=True,
            BIGTIFF="IF_SAFER",
        )
        values = np.full((height, width), NODATA, dtype="float32")
        reproject(
            source=rasterio.band(src, 1),
            destination=values,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=transform,
            dst_crs=target_crs,
            dst_nodata=NODATA,
            resampling=method,
        )
        with rasterio.open(destination, "w", **profile) as dst:
            dst.write(values, 1)
    return destination


def terrain_derivatives(elevation: np.ndarray, resolution_m: float) -> dict[str, np.ndarray]:
    """Calculate metric-scale terrain derivatives with nodata propagated as NaN."""

    z = np.asarray(elevation, dtype="float64")
    if z.ndim != 2 or resolution_m <= 0:
        raise ValueError("A two-dimensional elevation grid and positive resolution are required")
    finite = np.isfinite(z)
    if not finite.any():
        raise ValueError("Elevation grid has no finite cells")
    filled = z.copy()
    filled[~finite] = float(np.nanmedian(z))
    dzdy, dzdx = np.gradient(filled, resolution_m, resolution_m)
    d2x = np.gradient(dzdx, resolution_m, axis=1)
    d2y = np.gradient(dzdy, resolution_m, axis=0)
    dxy = np.gradient(dzdx, resolution_m, axis=0)
    gradient2 = dzdx**2 + dzdy**2
    slope = np.degrees(np.arctan(np.sqrt(gradient2)))
    epsilon = 1e-12
    profile = -(
        d2x * dzdx**2 + 2 * dxy * dzdx * dzdy + d2y * dzdy**2
    ) / ((gradient2 + epsilon) * (1 + gradient2) ** 1.5)
    plan = (
        d2y * dzdx**2 - 2 * dxy * dzdx * dzdy + d2x * dzdy**2
    ) / ((gradient2 + epsilon) ** 1.5)

    outputs: dict[str, np.ndarray] = {
        "slope_degrees": slope,
        "profile_curvature": profile,
        "plan_curvature": plan,
    }
    for radius_m in (3.0, 9.0, 15.0):
        size = max(3, int(round(2 * radius_m / resolution_m)) + 1)
        if size % 2 == 0:
            size += 1
        mean = uniform_filter(filled, size=size, mode="nearest")
        local_min = minimum_filter(filled, size=size, mode="nearest")
        local_max = maximum_filter(filled, size=size, mode="nearest")
        suffix = str(int(radius_m)) + "m"
        outputs[f"negative_tpi_{suffix}"] = mean - filled
        outputs[f"local_relief_{suffix}"] = local_max - local_min
        outputs[f"valley_bottom_{suffix}"] = (mean - filled) / (
            1.0 + np.maximum(slope, 0.0)
        )
    for values in outputs.values():
        values[~finite] = np.nan
    return outputs


def write_derivative_rasters(dem_path: str | Path, output_dir: str | Path) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with rasterio.open(dem_path) as src:
        elevation = src.read(1, masked=True).astype("float64").filled(np.nan)
        derivatives = terrain_derivatives(elevation, float(src.res[0]))
        profile = src.profile.copy()
        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)
        profile.update(dtype="float32", nodata=NODATA, compress="deflate", tiled=True)
        paths = {}
        for name, values in derivatives.items():
            path = output_dir / f"{name}.tif"
            data = np.where(np.isfinite(values), values, NODATA).astype("float32")
            with rasterio.open(path, "w", **profile) as dst:
                dst.write(data, 1)
            paths[name] = path
    return paths


def condition_and_route(
    dem_path: str | Path,
    output_dir: str | Path,
    *,
    maximum_search_distance_m: float = 100.0,
    maximum_breach_cost_m: float = 5.0,
    verbose: bool = False,
) -> dict[str, Path]:
    """Condition a bounded DTM and create aligned Whitebox-native D8 products."""

    dem_path, output_dir = Path(dem_path).resolve(), Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with rasterio.open(dem_path) as src:
        resolution = float(src.res[0])
        if src.crs is None or not src.crs.is_projected or not np.isclose(src.res[0], src.res[1]):
            raise ValueError("D8 routing requires a square-cell projected DTM")
    distance_cells = max(1, int(round(maximum_search_distance_m / resolution)))
    conditioned = output_dir / "dem_conditioned.tif"
    pointer = output_dir / "flow_direction.tif"
    accumulation = output_dir / "flow_accumulation_cells.tif"
    area = output_dir / "upstream_area_m2.tif"

    whitebox = WhiteboxTools()
    whitebox.verbose = verbose

    def valid_raster(path: Path) -> bool:
        if not path.exists() or path.stat().st_size == 0:
            return False
        try:
            with rasterio.open(path) as dataset:
                return dataset.width > 0 and dataset.height > 0
        except rasterio.errors.RasterioError:
            return False

    def run_checked(label: str, output: Path, operation: Callable[[], int]) -> None:
        if valid_raster(output):
            return
        for _attempt in range(2):
            output.unlink(missing_ok=True)
            code = operation()
            if code == 0 and valid_raster(output):
                return
        raise RuntimeError(f"Whitebox {label} failed to create a valid raster (last exit code {code})")

    run_checked(
        "conditioning",
        conditioned,
        lambda: whitebox.breach_depressions_least_cost(
            str(dem_path),
            str(conditioned),
            distance_cells,
            max_cost=maximum_breach_cost_m,
            min_dist=True,
            fill=True,
        ),
    )
    run_checked(
        "D8 pointer",
        pointer,
        lambda: whitebox.d8_pointer(str(conditioned), str(pointer), esri_pntr=False),
    )
    run_checked(
        "accumulation",
        accumulation,
        lambda: whitebox.d8_flow_accumulation(
            str(pointer), str(accumulation), out_type="cells", pntr=True, esri_pntr=False
        ),
    )
    if not area.exists() or area.stat().st_size == 0:
        area.unlink(missing_ok=True)
        with rasterio.open(accumulation) as src:
            values = src.read(1, masked=True).astype("float64").filled(np.nan)
            values *= abs(float(src.transform.a * src.transform.e))
            profile = src.profile.copy()
            profile.pop("blockxsize", None)
            profile.pop("blockysize", None)
            profile.update(dtype="float32", nodata=NODATA, compress="deflate", tiled=False)
            with rasterio.open(area, "w", **profile) as dst:
                dst.write(np.where(np.isfinite(values), values, NODATA).astype("float32"), 1)
    metadata = {
        "source_dem": str(dem_path),
        "resolution_m": resolution,
        "conditioning": "Whitebox BreachDepressionsLeastCost with residual fill",
        "maximum_search_distance_m": maximum_search_distance_m,
        "maximum_search_distance_cells": distance_cells,
        "maximum_breach_cost_m": maximum_breach_cost_m,
        "pointer_scheme": "Whitebox native",
        "accumulation_units": "cells",
        "upstream_area_units": "m2",
    }
    (output_dir / "hydrology_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "conditioned": conditioned,
        "pointer": pointer,
        "accumulation": accumulation,
        "area": area,
    }


def flow_crossings(
    roads: gpd.GeoDataFrame,
    hydrology_dir: str | Path,
    *,
    thresholds_m2: tuple[float, ...] = (500.0, 1_000.0, 2_500.0, 5_000.0, 10_000.0),
) -> gpd.GeoDataFrame:
    """Create road/flow intersections from the smallest threshold and annotate support."""

    roads, hydrology_dir = metric(roads), Path(hydrology_dir)
    thresholds = tuple(sorted(set(float(value) for value in thresholds_m2)))
    if not thresholds or thresholds[0] <= 0:
        raise ValueError("Positive area thresholds are required")
    with (
        rasterio.open(hydrology_dir / "flow_direction.tif") as pointer,
        rasterio.open(hydrology_dir / "upstream_area_m2.tif") as area,
    ):
        if pointer.crs.to_epsg() != 32618 or pointer.transform != area.transform:
            raise ValueError("Aligned EPSG:32618 flow rasters are required")
        p = pointer.read(1, masked=True).astype(float).filled(np.nan)
        a = area.read(1, masked=True).astype(float).filled(np.nan)
        links = drainage_links(p, a, pointer.transform, minimum_area=thresholds[0])
    result = crossing_links(roads, links)
    if result.empty:
        return result
    result["threshold_support_m2"] = [
        json.dumps([value for value in thresholds if area_value >= value])
        for area_value in result.upstream_area_at_link_m2
    ]
    result["threshold_support_count"] = [
        sum(area_value >= value for value in thresholds)
        for area_value in result.upstream_area_at_link_m2
    ]
    result["candidate_source"] = "multiscale_conditioned_d8_crossing"
    result["physical_evidence"] = [
        json.dumps(
            {
                "high_resolution_d8_crossing": True,
                "opposite_road_sides": True,
                "upstream_area_m2": float(area_value),
                "crossing_angle_degrees": float(angle),
                "threshold_support_count": int(count),
            },
            sort_keys=True,
        )
        for area_value, angle, count in zip(
            result.upstream_area_at_link_m2,
            result.crossing_angle_degrees,
            result.threshold_support_count,
            strict=False,
        )
    ]
    result["selection_policy"] = "v8-highres-flow-v1"
    return result


def terrain_low_candidates(
    roads: gpd.GeoDataFrame,
    dem_path: str | Path,
    derivative_dir: str | Path,
    *,
    sample_spacing_m: float = 2.0,
    minimum_profile_dip_m: float = 0.15,
    suppression_distance_m: float = 15.0,
) -> gpd.GeoDataFrame:
    """Emit distinct road-profile lows with two-scale terrain concavity support."""

    roads = metric(roads)
    derivative_dir = Path(derivative_dir)
    records = []
    for road in roads.sort_values("id", kind="stable").itertuples():
        for part_index, line in enumerate(line_parts(road.geometry)):
            distances = np.arange(sample_spacing_m, line.length, sample_spacing_m)
            if len(distances) < 31:
                continue
            points = [line.interpolate(float(distance)) for distance in distances]
            xy = np.array([(point.x, point.y) for point in points])
            z = raster_sample(dem_path, xy)
            tpi3 = raster_sample(derivative_dir / "negative_tpi_3m.tif", xy)
            tpi15 = raster_sample(derivative_dir / "negative_tpi_15m.tif", xy)
            candidates = []
            inner = max(2, int(round(10.0 / sample_spacing_m)))
            shoulder_near = max(inner + 1, int(round(20.0 / sample_spacing_m)))
            shoulder_far = max(shoulder_near + 1, int(round(60.0 / sample_spacing_m)))
            for index in range(shoulder_far, len(distances) - shoulder_far):
                local = z[index - inner : index + inner + 1]
                left = z[index - shoulder_far : index - shoulder_near + 1]
                right = z[index + shoulder_near : index + shoulder_far + 1]
                if not (
                    np.isfinite(local).all()
                    and np.isfinite(left).any()
                    and np.isfinite(right).any()
                    and np.isfinite(tpi3[index])
                    and np.isfinite(tpi15[index])
                ):
                    continue
                dip = min(float(np.nanmax(left)), float(np.nanmax(right))) - float(z[index])
                if not (
                    z[index] <= np.min(local) + 1e-8
                    and dip >= minimum_profile_dip_m
                    and tpi3[index] > 0
                    and tpi15[index] > 0
                ):
                    continue
                candidates.append((index, dip))
            selected: list[tuple[int, float]] = []
            for index, dip in sorted(candidates, key=lambda item: (-item[1], distances[item[0]])):
                if any(abs(distances[index] - distances[prior]) < suppression_distance_m for prior, _ in selected):
                    continue
                selected.append((index, dip))
            for index, dip in sorted(selected):
                point = points[index]
                candidate_id = "v8terrain_" + stable_id(
                    road.id, part_index, f"{distances[index]:.3f}"
                )
                evidence = {
                    "road_profile_dip_20_60m": float(dip),
                    "negative_tpi_3m": float(tpi3[index]),
                    "negative_tpi_15m": float(tpi15[index]),
                    "sample_spacing_m": sample_spacing_m,
                }
                records.append(
                    {
                        "candidate_id": candidate_id,
                        "road_id": str(road.id),
                        "road_name": getattr(road, "name", str(road.id)),
                        "route_id": str(getattr(road, "route_id", road.id)),
                        "road_part_index": part_index,
                        "route_part_index": part_index,
                        "road_chainage_m": float(distances[index]),
                        "route_sample_distance_m": float(distances[index]),
                        "proposal_kind": "highres_multiscale_concave_road_low",
                        "candidate_source": "highres_terrain_crossing",
                        "evidence_source": "nys_1m_road_profile_and_tpi",
                        "channel_key": "",
                        "upstream_area_at_link_m2": np.nan,
                        "crossing_angle_degrees": np.nan,
                        "bilateral_drainage": False,
                        "source": "route_interval_sample",
                        "profile_dip_m": float(dip),
                        "negative_tpi_3m": float(tpi3[index]),
                        "negative_tpi_15m": float(tpi15[index]),
                        "physical_evidence": json.dumps(evidence, sort_keys=True),
                        "selection_policy": "v8-highres-terrain-v1",
                        "geometry": Point(point.x, point.y),
                    }
                )
    return gpd.GeoDataFrame(records, geometry="geometry", crs=CRS)


def nearest_flow_support(
    terrain: gpd.GeoDataFrame,
    flow: gpd.GeoDataFrame,
    maximum_distance_m: float = 15.0,
) -> gpd.GeoDataFrame:
    result = terrain.copy()
    result["nearest_highres_flow_m"] = np.nan
    result["near_highres_flow"] = False
    if result.empty or flow.empty:
        return result
    (left, _right), distances = flow.sindex.nearest(
        result.geometry, return_all=False, return_distance=True
    )
    values = np.full(len(result), np.nan)
    values[left] = distances
    result["nearest_highres_flow_m"] = values
    result["near_highres_flow"] = np.isfinite(values) & (values <= maximum_distance_m)
    return result
