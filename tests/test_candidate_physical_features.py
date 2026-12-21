import json

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point

from staging.candidate_physical_features import RASTERS, extract_candidate_features


@pytest.fixture
def inputs(tmp_path):
    x, y = 500000, 4670000
    transform = from_origin(x, y, 10, 10)
    shape = (10, 10)
    flow = np.broadcast_to(np.arange(10, 20, dtype=float), shape).copy()
    flow[3, 5] = 1
    surface = np.broadcast_to(np.arange(30, 20, -1, dtype=float), shape)
    layers = dict(surface=surface, conditioned=surface, flow=flow, area=flow*100,
                  pointer=np.full(shape, 2), edge=np.zeros(shape))
    for name, filename in RASTERS.items():
        with rasterio.open(tmp_path / filename, "w", driver="GTiff", width=10, height=10, count=1,
                           dtype="float32", nodata=-9999, transform=transform, crs=32618) as raster:
            raster.write(layers[name].astype("float32"), 1)
    (tmp_path / "hydrology_metadata.json").write_text(json.dumps({"routing":{"pointer_scheme":"Whitebox native"}}))
    centers = [(x+i, y-45) for i in (35,45,55,65)]
    road = LineString([(x+50,y-5),(x+50,y-95)])
    sites = gpd.GeoDataFrame(
        {"candidate_id":["anchor","end","outside"], "segment_id":["a"]*3, "route":["road"]*3,
         "generator_type":["road_search_anchor"]*3},
        geometry=[Point(x+50.3,y-35), Point(x+50.3,y-8), Point(x+50,y-102)],
        crs=32618,
    )
    roads = gpd.GeoDataFrame({"segment_id":["a"]}, geometry=[road], crs=32618)
    d8 = gpd.GeoDataFrame({"segment_id":["a"], "channel_key":["d8:4:4:4:5"],
                          "upstream_area_at_link_m2":[1400]}, geometry=[Point(x+50,y-45)], crs=32618)
    links = gpd.GeoDataFrame(
        {"link_key":["d8:4:3:4:4","d8:4:4:4:5","d8:4:5:4:6"], "upstream_area_m2":[1300,1400,1500]},
        geometry=[LineString(pair) for pair in zip(centers, centers[1:])], crs=32618,
    )
    mapped = gpd.GeoDataFrame({"segment_id":[], "evidence_source":[]}, geometry=[], crs=32618)
    return sites, roads, d8, links, mapped, tmp_path


def test_preserves_proposal_and_measures_channel_and_road_separately(inputs):
    result = extract_candidate_features(*inputs).set_index("candidate_id")
    anchor = result.loc["anchor"]
    assert anchor.geometry == inputs[0].iloc[0].geometry
    assert anchor.proposal_cell_flow == 1
    assert anchor.channel_inflow_cells == 14
    assert anchor.channel_outflow_cells == 15
    assert anchor.channel_angle_deg == 90
    assert anchor.channel_conditioned_drop_m == 3
    assert anchor.channel_upstream_reach_m == anchor.channel_downstream_reach_m == 15
    assert anchor.road_profile_available
    assert not result.at["end", "road_profile_available"]
    assert np.isnan(result.at["end", "road_grade_40m"])
    assert np.isnan(result.at["outside", "proposal_cell_flow"])
    assert not result.at["outside", "channel_flow_available"]


def test_rejects_bad_continuation_and_grid_misalignment(inputs):
    pointer = inputs[-1] / RASTERS["pointer"]
    with rasterio.open(pointer, "r+") as raster:
        values = raster.read(1)
        values[4,5] = 128  # The central link is still valid, downstream continuity is wrong.
        raster.write(values, 1)
    row = extract_candidate_features(*inputs).iloc[0]
    assert row.channel_status == "bilateral_trace_unresolved"
    assert np.isnan(row.channel_inflow_cells)
    with rasterio.open(pointer, "r+") as raster:
        a = raster.transform
        raster.transform = from_origin(a.c+1, a.f, a.a, -a.e)
    with pytest.raises(ValueError, match="share the UTM"):
        extract_candidate_features(*inputs)
