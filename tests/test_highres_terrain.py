from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString

from culvert_ai.highres_terrain import (
    resample_dem,
    terrain_derivatives,
    terrain_low_candidates,
    write_derivative_rasters,
)


def write_dem(path: Path, values: np.ndarray, resolution: float = 1.0) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=values.shape[1],
        height=values.shape[0],
        count=1,
        dtype="float32",
        crs="EPSG:32618",
        transform=from_origin(0, values.shape[0] * resolution, resolution, resolution),
        nodata=-9999,
    ) as dataset:
        dataset.write(values.astype("float32"), 1)


def test_metric_derivatives_preserve_a_synthetic_valley_signal():
    axis = np.arange(-50, 51, dtype=float)
    x, y = np.meshgrid(axis, axis)
    elevation = 100 + 0.002 * x**2 + 0.001 * y**2

    result = terrain_derivatives(elevation, 1.0)

    assert result["negative_tpi_3m"][50, 50] > 0
    assert result["negative_tpi_15m"][50, 50] > result["negative_tpi_3m"][50, 50]
    assert result["local_relief_15m"][50, 50] > result["local_relief_3m"][50, 50]
    assert result["slope_degrees"][50, 50] < 0.01


def test_resampling_uses_requested_metric_cell_size(tmp_path):
    source = tmp_path / "source.tif"
    destination = tmp_path / "resampled.tif"
    write_dem(source, np.arange(80 * 120, dtype=float).reshape(80, 120), resolution=0.5)

    resample_dem(source, destination, 2.0)

    with rasterio.open(destination) as dataset:
        assert dataset.res == (2.0, 2.0)
        assert (dataset.width, dataset.height) == (30, 20)
        assert dataset.crs.to_epsg() == 32618


def test_terrain_detector_emits_one_distinct_supported_road_low(tmp_path):
    dem = tmp_path / "valley.tif"
    derivative_dir = tmp_path / "derivatives"
    x = np.arange(250, dtype=float)
    profile = 100 - 1.2 * np.exp(-((x - 125) / 6) ** 2)
    write_dem(dem, np.repeat(profile[np.newaxis, :], 100, axis=0))
    write_derivative_rasters(dem, derivative_dir)
    roads = gpd.GeoDataFrame(
        {"id": ["road-a"], "name": ["Synthetic Road"]},
        geometry=[LineString([(0, 50), (249, 50)])],
        crs="EPSG:32618",
    )

    candidates = terrain_low_candidates(roads, dem, derivative_dir)

    assert len(candidates) == 1
    candidate = candidates.iloc[0]
    assert candidate.candidate_source == "highres_terrain_crossing"
    assert candidate.profile_dip_m >= 0.15
    assert candidate.negative_tpi_3m > 0
    assert candidate.negative_tpi_15m > 0
    assert abs(candidate.geometry.x - 125) <= 2
