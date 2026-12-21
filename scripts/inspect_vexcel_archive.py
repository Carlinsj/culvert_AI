#!/usr/bin/env python3
"""Memory-bounded inspection of the NYU/Vexcel archive.

The script reads the ZIP central directory, extracts only the small tile-index
sidecars into a temporary directory, opens GeoTIFF headers through GDAL's ZIP
virtual filesystem, and reads at most a caller-bounded raster window.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.warp import transform_bounds
from shapely.geometry import box


TILE_INDEX_PREFIX = "vexcel/tile-index/"
DEFAULT_ARCHIVE = Path("/Users/Carli/Downloads/vexcel.zip")
DEFAULT_OUTPUT = Path("reports/experiments/vexcel_feasibility")


def safe_member_name(name: str) -> bool:
    """Return whether a ZIP member is a relative POSIX path without traversal."""

    path = PurePosixPath(name)
    parts = path.parts
    return bool(parts) and not path.is_absolute() and ".." not in parts and not (
        ":" in parts[0] or "\\" in name
    )


def validate_archive_members(infos: list[zipfile.ZipInfo]) -> None:
    unsafe = [info.filename for info in infos if not safe_member_name(info.filename)]
    if unsafe:
        raise ValueError(f"Unsafe ZIP member path(s): {unsafe[:3]}")
    encrypted = [info.filename for info in infos if info.flag_bits & 1]
    if encrypted:
        raise ValueError(f"Encrypted ZIP member(s) are unsupported: {encrypted[:3]}")


def extract_tile_index(archive: Path, destination: Path) -> Path:
    """Extract only the five small tile-index sidecars after path validation."""

    with zipfile.ZipFile(archive) as source:
        infos = [i for i in source.infolist() if i.filename.startswith(TILE_INDEX_PREFIX)]
        validate_archive_members(infos)
        for info in infos:
            target = destination / PurePosixPath(info.filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(info) as src, target.open("wb") as dst:
                while chunk := src.read(1024 * 1024):
                    dst.write(chunk)
    shapefiles = list(destination.rglob("*.shp"))
    if len(shapefiles) != 1:
        raise ValueError(f"Expected one tile-index shapefile, found {len(shapefiles)}")
    return shapefiles[0]


def read_window(
    archive: Path,
    member: str,
    window: Window,
    *,
    max_pixels: int = 4_194_304,
) -> np.ma.MaskedArray:
    """Read a bounded raster window without materializing a whole raster."""

    width = max(0, math.ceil(window.width))
    height = max(0, math.ceil(window.height))
    if width * height > max_pixels:
        raise ValueError(f"Requested {width * height:,} pixels; limit is {max_pixels:,}")
    uri = f"zip://{archive}!{member}"
    with rasterio.open(uri) as dataset:
        clipped = window.intersection(Window(0, 0, dataset.width, dataset.height))
        return dataset.read(1, window=clipped, masked=True)


def bounds_in_wgs84(bounds: tuple[float, float, float, float], crs: object) -> tuple[float, ...]:
    return tuple(float(value) for value in transform_bounds(crs, "EPSG:4326", *bounds))


def _entry_type(name: str) -> str:
    suffix = Path(name).suffix.lower()
    return {
        ".tif": "GeoTIFF digital terrain model tile",
        ".xml": "GDAL auxiliary raster metadata",
        ".shp": "ESRI Shapefile tile-index geometry",
        ".shx": "ESRI Shapefile geometry index",
        ".dbf": "ESRI Shapefile attribute table",
        ".prj": "ESRI Shapefile CRS definition",
        ".fix": "Shapefile feature index sidecar",
    }.get(suffix, "Unknown")


def _dataset_specs() -> list[tuple[str, str, str]]:
    return [
        ("Ulster County", "vector", "data/raw/ulster_county_boundary.gpkg"),
        (
            "Surveyed NY214/NY28 intervals",
            "parquet",
            "reports/experiments/surveyed_route_supervision_v4_20261020/"
            "surveyed_route_segments.parquet",
        ),
        (
            "Surveyed NY214/NY28 known culverts",
            "parquet",
            "reports/experiments/surveyed_route_supervision_v4_20261020/"
            "heldout_survey_inventory.parquet",
        ),
        (
            "Surveyed physical crossing sites",
            "parquet",
            "reports/experiments/surveyed_route_supervision_v4_20261020/"
            "sealed_physical_crossing_features.parquet",
        ),
        (
            "Region 8 inventory locations",
            "parquet",
            "data/processed/nysdot/nysdot_small_culverts_r8_2026_07_14.geoparquet",
        ),
        (
            "Summer field-team inventory",
            "parquet",
            "reports/experiments/summer_inventory_20261016/inventory_coverage.parquet",
        ),
        (
            "Existing compact physical candidates",
            "parquet",
            "reports/experiments/final_physical_optimization_20261019/"
            "ranked_compact_physical_sites.parquet",
        ),
        (
            "Existing frozen-RF candidate sites",
            "parquet",
            "reports/experiments/summer_inventory_20261016/regional_current_sites.parquet",
        ),
    ]


def _load_geodata(kind: str, path: str) -> gpd.GeoDataFrame:
    return gpd.read_file(path) if kind == "vector" else gpd.read_parquet(path)


def _svg_map(tile_index: gpd.GeoDataFrame, output: Path) -> None:
    """Write a dependency-free, coordinate-faithful overview of western/eastern NY."""

    layers = [("Vexcel DTM", tile_index.geometry.union_all(), "#e45756")]
    for label, kind, path in _dataset_specs():
        if label in {
            "Ulster County",
            "Surveyed NY214/NY28 intervals",
            "Region 8 inventory locations",
            "Summer field-team inventory",
            "Existing compact physical candidates",
        }:
            data = _load_geodata(kind, path).to_crs(4326)
            layers.append((label, box(*data.total_bounds), {
                "Ulster County": "#4c78a8",
                "Surveyed NY214/NY28 intervals": "#f2cf5b",
                "Region 8 inventory locations": "#54a24b",
                "Summer field-team inventory": "#b279a2",
                "Existing compact physical candidates": "#72b7b2",
            }[label]))

    minx = min(geom.bounds[0] for _, geom, _ in layers) - 0.15
    miny = min(geom.bounds[1] for _, geom, _ in layers) - 0.10
    maxx = max(geom.bounds[2] for _, geom, _ in layers) + 0.15
    maxy = max(geom.bounds[3] for _, geom, _ in layers) + 0.10
    width, height, pad = 1100, 540, 55

    def xy(x: float, y: float) -> tuple[float, float]:
        px = pad + (x - minx) / (maxx - minx) * (width - 2 * pad)
        py = height - pad - (y - miny) / (maxy - miny) * (height - 2 * pad)
        return px, py

    def rectangle(geom, color: str) -> str:
        x0, y0, x1, y1 = geom.bounds
        left, top = xy(x0, y1)
        right, bottom = xy(x1, y0)
        return (
            f'<rect x="{left:.1f}" y="{top:.1f}" width="{right-left:.1f}" '
            f'height="{bottom-top:.1f}" fill="{color}" fill-opacity="0.18" '
            f'stroke="{color}" stroke-width="2" />'
        )

    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="540" '
        'viewBox="0 0 1100 540">',
        '<rect width="1100" height="540" fill="#fbfbf8"/>',
        '<text x="55" y="30" font-family="sans-serif" font-size="20" font-weight="700">'
        "Vexcel DTM coverage versus Culvert AI data extents</text>",
        '<text x="55" y="50" font-family="sans-serif" font-size="12" fill="#555">'
        "WGS84 overview; rectangles are dataset bounding extents, not inferred coverage</text>",
    ]
    for label, geom, color in layers:
        elements.append(rectangle(geom, color))
    legend_y = 78
    for label, _, color in layers:
        elements.append(
            f'<rect x="65" y="{legend_y-10}" width="15" height="10" fill="{color}"/>'
            f'<text x="87" y="{legend_y}" font-family="sans-serif" font-size="12">{label}</text>'
        )
        legend_y += 18
    elements.append(
        f'<text x="55" y="525" font-family="monospace" font-size="11" fill="#555">'
        f"Longitude {minx:.2f} to {maxx:.2f}; latitude {miny:.2f} to {maxy:.2f}</text>"
    )
    elements.append("</svg>")
    output.write_text("\n".join(elements), encoding="utf-8")


def inspect(archive: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        infos = source.infolist()
    validate_archive_members(infos)

    with tempfile.TemporaryDirectory(prefix="vexcel-index-") as temporary:
        index_path = extract_tile_index(archive, Path(temporary))
        tiles = gpd.read_file(index_path).to_crs(4326)
        footprint = tiles.geometry.union_all()
        tile_bounds = {str(row.ID): tuple(row.geometry.bounds) for row in tiles.itertuples()}

        tif_infos = [info for info in infos if info.filename.lower().endswith(".tif")]
        raster_details: dict[str, dict] = {}
        for info in tif_infos:
            with rasterio.open(f"zip://{archive}!{info.filename}") as dataset:
                raster_details[info.filename] = {
                    "crs": str(dataset.crs) if dataset.crs else "Unavailable",
                    "bounds_wgs84": bounds_in_wgs84(tuple(dataset.bounds), dataset.crs),
                    "pixel_size": f"{dataset.res[0]:.12g} x {dataset.res[1]:.12g} m",
                    "bands": dataset.count,
                    "dtype": ";".join(dataset.dtypes),
                    "nodata": dataset.nodata,
                    "georeferenced": bool(dataset.crs and dataset.transform),
                    "width": dataset.width,
                    "height": dataset.height,
                }

        fields = [
            "archive_path", "extension", "data_type", "compressed_size_bytes",
            "uncompressed_size_bytes", "compression_method", "spatial_reference",
            "geographic_extent_wgs84", "pixel_size", "image_bands", "raster_dtype",
            "acquisition_date", "nodata", "georeferenced", "metadata_notes",
            "usage_restrictions",
        ]
        with (output / "DATA_INVENTORY.csv").open("w", newline="", encoding="utf-8") as dst:
            writer = csv.DictWriter(dst, fieldnames=fields)
            writer.writeheader()
            for info in infos:
                suffix = Path(info.filename).suffix.lower()
                raster = raster_details.get(info.filename)
                tile_id = Path(info.filename).stem
                extent = raster["bounds_wgs84"] if raster else (
                    tile_bounds.get(tile_id) if tile_id in tile_bounds else footprint.bounds
                    if suffix in {".shp", ".shx", ".dbf", ".prj", ".fix"} else None
                )
                writer.writerow({
                    "archive_path": info.filename,
                    "extension": suffix,
                    "data_type": _entry_type(info.filename),
                    "compressed_size_bytes": info.compress_size,
                    "uncompressed_size_bytes": info.file_size,
                    "compression_method": {0: "stored", 8: "deflate"}.get(
                        info.compress_type, str(info.compress_type)
                    ),
                    "spatial_reference": raster["crs"] if raster else (
                        "EPSG:4326" if suffix in {".shp", ".shx", ".dbf", ".prj", ".fix"}
                        else "Not applicable"
                    ),
                    "geographic_extent_wgs84": ";".join(f"{v:.9f}" for v in extent)
                    if extent else "Unavailable",
                    "pixel_size": raster["pixel_size"] if raster else "Not applicable",
                    "image_bands": raster["bands"] if raster else "Not applicable",
                    "raster_dtype": raster["dtype"] if raster else "Not applicable",
                    "acquisition_date": "Exact date unavailable; product name identifies 2024",
                    "nodata": raster["nodata"] if raster else "Not applicable",
                    "georeferenced": raster["georeferenced"] if raster else suffix in {
                        ".shp", ".shx", ".dbf", ".prj", ".fix"
                    },
                    "metadata_notes": "Single-band terrain elevation" if raster else (
                        "Tile-index component" if info.filename.startswith(TILE_INDEX_PREFIX)
                        else "Auxiliary statistics only"
                    ),
                    "usage_restrictions": "No license or usage terms present in archive",
                })

        coverage = []
        for label, kind, path in _dataset_specs():
            data = _load_geodata(kind, path).to_crs(4326)
            inside = data.geometry.intersects(footprint)
            coverage.append({
                "dataset": label,
                "path": path,
                "total_features": len(data),
                "features_inside_vexcel": int(inside.sum()),
                "bounds_wgs84": [float(v) for v in data.total_bounds],
            })
        (output / "coverage_metrics.json").write_text(
            json.dumps(coverage, indent=2), encoding="utf-8"
        )
        _svg_map(tiles, output / "coverage_footprint.svg")

    summary = {
        "archive": str(archive),
        "archive_size_bytes": archive.stat().st_size,
        "entry_count": len(infos),
        "compressed_member_bytes": sum(i.compress_size for i in infos),
        "uncompressed_member_bytes": sum(i.file_size for i in infos),
        "extensions": dict(Counter(Path(i.filename).suffix.lower() for i in infos)),
        "unsafe_member_count": 0,
        "encrypted_member_count": 0,
        "raster_tile_count": len(tif_infos),
        "footprint_crs": "EPSG:4326",
        "footprint_bounds_wgs84": [float(v) for v in footprint.bounds],
        "footprint_components": len(footprint.geoms) if hasattr(footprint, "geoms") else 1,
        "common_raster_crs": sorted({v["crs"] for v in raster_details.values()}),
        "common_raster_sizes": sorted({(v["width"], v["height"]) for v in raster_details.values()}),
        "common_pixel_sizes": sorted({v["pixel_size"] for v in raster_details.values()}),
        "common_band_counts": sorted({v["bands"] for v in raster_details.values()}),
        "common_dtypes": sorted({v["dtype"] for v in raster_details.values()}),
        "common_nodata": sorted({v["nodata"] for v in raster_details.values()}),
    }
    (output / "archive_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    print(json.dumps(inspect(arguments.archive, arguments.output), indent=2))


if __name__ == "__main__":
    main()
