import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point

from staging.vexcel_physical_evidence import OFFSETS, measure_grid, sample_grid, score


def test_crossroad_valley_is_stronger_than_parallel_ditch():
    t, n = np.meshgrid(OFFSETS, OFFSETS, indexing="ij")
    cross = measure_grid(0.02 * t * t + 0.01 * n)
    ditch = measure_grid(0.02 * n * n + 0.01 * t)
    assert cross["cross_road"] > ditch["cross_road"]
    assert cross["valley"] > ditch["valley"]
    assert cross["reliable"]


def test_missing_grid_and_invalid_shape():
    z = np.zeros((49, 49))
    z[0, 0] = np.nan
    result = measure_grid(z)
    assert not result["reliable"]
    assert np.isnan(result["cross_road"])
    with pytest.raises(ValueError):
        measure_grid(np.zeros((3, 3)))


def test_barrier_proxy_requires_channel_evidence():
    t, n = np.meshgrid(OFFSETS, OFFSETS, indexing="ij")
    z = 0.02 * t * t + 2 * np.exp(-n * n / 8)
    result = measure_grid(z)
    assert result["barrier_height_m"] > 1
    assert result["breach_proxy"] > 0
    flat = measure_grid(2 * np.exp(-n * n / 8))
    assert flat["breach_proxy"] == 0


def test_metric_sampling_on_rotated_road_and_resolution(tmp_path):
    road = LineString([(480, 480), (520, 520)])
    for res in (0.15, 1):
        size = int(100 / res) + 1
        transform = from_origin(450, 550, res, res)
        r, c = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
        x = 450 + (c + 0.5) * res
        y = 550 - (r + 0.5) * res
        path = tmp_path / f"{res}.tif"
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=size,
            height=size,
            count=1,
            dtype="float32",
            crs=32618,
            transform=transform,
            nodata=-9999,
        ) as dst:
            dst.write((0.1 * x + 0.2 * y).astype("float32"), 1)
        with rasterio.open(path) as src:
            z = sample_grid(src, Point(500, 500), road)
        assert z[24, 24] == pytest.approx(150, abs=1e-4)
        assert z[25, 24] - z[24, 24] == pytest.approx(0.3 / np.sqrt(2), abs=1e-4)


def test_scoring_ignores_inventory_columns_and_preserves_rf():
    frame = pd.DataFrame(
        [
            {
                "cross_road": 0.3,
                "ditch": 0.1,
                "breach_proxy": 0.1,
                "valley": 0.2,
                "reliable": True,
                "existing_rf_score": 0.6,
            }
        ]
    )
    expected = score(frame)
    frame["nearest_culvert_m"] = 0
    frame["label"] = 1
    actual = score(frame)
    assert actual.blend_score.equals(expected.blend_score)
    assert actual.existing_rf_score.equals(frame.existing_rf_score)
