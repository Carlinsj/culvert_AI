import json

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point

from staging.anchor_flow import crossing_flow_features


def test_channel_flow_is_distinct_from_road_cell_and_requires_verified_link(tmp_path):
    transform = from_origin(100, 200, 10, 10)
    layers = {
        "flow_accumulation_cells": [[1, 40, 41], [1, 1, 1]],
        "upstream_area_m2": [[100, 4000, 4100], [100, 100, 100]],
        "dem_conditioned": [[20, 10, 9], [11, 10, 10]],
        "flow_direction": [[2, 2, 8], [2, 2, 8]],
        "edge_originating_flowpaths": [[0, 0, 0], [0, 0, 0]],
    }
    for name, values in layers.items():
        with rasterio.open(tmp_path / (name + ".tif"), "w", driver="GTiff", width=3, height=2,
                           count=1, dtype="float32", crs=32618, transform=transform, nodata=-9999) as f:
            f.write(np.asarray(values, dtype="float32"), 1)
    (tmp_path / "hydrology_metadata.json").write_text(
        json.dumps({"routing": {"pointer_scheme": "Whitebox native"}})
    )
    sites = gpd.GeoDataFrame(
        {"candidate_id": ["attached", "ambiguous", "wrong_direction", "outside"], "segment_id": ["r"]*4},
        geometry=[Point(105, 195), Point(105, 185), Point(105, 195), Point(200, 200)], crs=32618,
    )
    links = pd.DataFrame([
        ("attached", "r|d8:0:1:0:2", "d8:0:1:0:2", 4000, 15),
        ("wrong_direction", "r|d8:0:1:1:1", "d8:0:1:1:1", 4000, 15),
    ], columns=["candidate_id", "topology_identity", "d8_link_key", "d8_area_m2", "d8_distance_m"])
    actual = crossing_flow_features(sites, links, tmp_path).set_index("candidate_id")
    assert actual.at["attached", "road_cell_flow_cells"] == 1
    assert actual.at["attached", "channel_flow_cells"] == 40
    assert actual.channel_flow_available.tolist() == [True, False, False, False]
    assert actual.channel_flow_cells.isna().tolist() == [False, True, True, True]
    assert actual.at["wrong_direction", "channel_flow_status"] == "link_grid_area_or_edge_check_failed"
    assert pd.isna(actual.at["outside", "road_cell_flow_cells"])
