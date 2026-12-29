import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.inspect_vexcel_archive import (  # noqa: E402
    bounds_in_wgs84,
    read_window,
    safe_member_name,
    validate_archive_members,
)


def test_zip_path_traversal_is_rejected():
    assert safe_member_name("vexcel/dtm/tile.tif")
    assert not safe_member_name("../outside.tif")
    assert not safe_member_name("/absolute/outside.tif")
    assert not safe_member_name("C:/outside.tif")
    assert not safe_member_name("vexcel\\outside.tif")
    with pytest.raises(ValueError, match="Unsafe ZIP"):
        validate_archive_members([zipfile.ZipInfo("../outside.tif")])


def test_coordinate_transform_uses_verified_source_crs():
    transformed = bounds_in_wgs84((-8_600_000, 5_100_000, -8_590_000, 5_110_000), "EPSG:3857")
    assert -78 < transformed[0] < -76
    assert 41 < transformed[1] < 43
    assert transformed[0] < transformed[2]
    assert transformed[1] < transformed[3]


def test_windowed_zip_read_is_bounded(tmp_path):
    tif = tmp_path / "tiny.tif"
    values = np.arange(100, dtype="float32").reshape(10, 10)
    with rasterio.open(
        tif,
        "w",
        driver="GTiff",
        width=10,
        height=10,
        count=1,
        dtype="float32",
        crs="EPSG:3857",
        transform=from_origin(0, 10, 1, 1),
        nodata=-9999,
    ) as dataset:
        dataset.write(values, 1)
    archive = tmp_path / "sample.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as destination:
        destination.write(tif, "vexcel/dtm/tiny.tif")

    result = read_window(archive, "vexcel/dtm/tiny.tif", Window(2, 3, 4, 2), max_pixels=8)
    np.testing.assert_array_equal(result, values[3:5, 2:6])
    with pytest.raises(ValueError, match="limit"):
        read_window(archive, "vexcel/dtm/tiny.tif", Window(0, 0, 10, 10), max_pixels=99)
