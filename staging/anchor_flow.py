"""Separate road-cell accumulation from flow on an identified crossing link."""
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

from staging.discovery_sites import D8


def link_cells(key):
    tokens = str(key).split(":")
    if len(tokens) != 5 or tokens[0] != "d8":
        return None
    try:
        row, col, down_row, down_col = (int(value) for value in tokens[1:])
    except ValueError:
        return None
    offset = down_row - row, down_col - col
    return ((row, col), (down_row, down_col)) if offset in D8.values() else None


def _cell(dataset, row, col):
    if not (0 <= row < dataset.height and 0 <= col < dataset.width):
        return np.nan
    value = dataset.read(1, window=Window(col, row, 1, 1), masked=True)[0, 0]
    return float(value) if not np.ma.is_masked(value) and np.isfinite(value) else np.nan


def crossing_flow_features(sites, topology, hydrology):
    """Use saved, unambiguous road intersections. Missing links never imply zero flow."""
    hydro = Path(hydrology)
    if not sites.candidate_id.is_unique or not topology.candidate_id.is_unique:
        raise ValueError("Unique candidate IDs are required")
    sites = sites.to_crs(32618)
    hints = topology.set_index("candidate_id")
    metadata = json.loads((hydro / "hydrology_metadata.json").read_text())
    if metadata["routing"]["pointer_scheme"] != "Whitebox native":
        raise ValueError("Unsupported flow direction convention")
    paths = {"flow": "flow_accumulation_cells.tif", "area": "upstream_area_m2.tif",
             "conditioned": "dem_conditioned.tif", "pointer": "flow_direction.tif",
             "edge": "edge_originating_flowpaths.tif"}
    rows = []
    with ExitStack() as stack:
        rasters = {name: stack.enter_context(rasterio.open(hydro / filename)) for name, filename in paths.items()}
        flow = rasters["flow"]
        if any(s.crs.to_epsg() != 32618 or s.transform != flow.transform or s.shape != flow.shape
               for s in rasters.values()):
            raise ValueError("Accumulation, direction, area and conditioned DEM grids must align")
        area_per_cell = abs(flow.transform.a * flow.transform.e - flow.transform.b * flow.transform.d)
        for site in sites.itertuples():
            point = site.geometry
            row, col = flow.index(point.x, point.y)
            center = _cell(flow, row, col)
            neighborhood = flow.read(
                1, window=Window(col-1, row-1, 3, 3), masked=True, boundless=True
            )
            area = _cell(rasters["area"], row, col)
            condition = _cell(rasters["conditioned"], row, col)
            edge = _cell(rasters["edge"], row, col)
            result = dict(candidate_id=site.candidate_id, road_pixel_row=row, road_pixel_col=col,
                          road_cell_flow_cells=center, road_cell_area_m2=area, road_conditioned_dem_m=condition,
                          road_cell_edge_risk=edge, flow_cell_area_m2=area_per_cell,
                          local_3x3_max_flow_diagnostic=float(neighborhood.max()) if neighborhood.count() else np.nan,
                          channel_flow_cells=np.nan,
                          channel_area_m2=np.nan, channel_flow_available=False)
            rows.append(result)
            if not np.isfinite([center, area, condition, edge]).all() or edge != 0:
                result["channel_flow_status"] = "road_cell_coverage_or_edge_risk"
                continue
            if not np.isclose(area, center * area_per_cell):
                result["channel_flow_status"] = "road_cell_units_inconsistent"
                continue
            if site.candidate_id not in hints.index or pd.isna(hints.loc[site.candidate_id, "topology_identity"]):
                result["channel_flow_status"] = "no_unambiguous_transverse_link"
                continue
            hint = hints.loc[site.candidate_id]
            key = hint.d8_link_key
            cells = link_cells(key)
            if cells is None or hint.topology_identity != f"{site.segment_id}|{key}":
                result["channel_flow_status"] = "invalid_saved_link_identity"
                continue
            start, end = cells
            pointer = _cell(rasters["pointer"], *start)
            expected = end[0]-start[0], end[1]-start[1]
            upstream, downstream = _cell(flow, *start), _cell(flow, *end)
            upstream_area = _cell(rasters["area"], *start)
            support = [upstream, downstream, upstream_area, _cell(rasters["area"], *end),
                       _cell(rasters["conditioned"], *start), _cell(rasters["conditioned"], *end)]
            if (D8.get(pointer) != expected or not np.isfinite(support).all() or upstream > downstream
                    or not np.isclose(upstream_area, upstream*area_per_cell)
                    or not np.isclose(support[3], downstream*area_per_cell)
                    or not np.isclose(upstream_area, hint.d8_area_m2)
                    or any(_cell(rasters["edge"], *cell) != 0 for cell in cells)):
                result["channel_flow_status"] = "link_grid_area_or_edge_check_failed"
                continue
            result.update(channel_flow_cells=upstream, channel_area_m2=upstream_area,
                          channel_flow_available=True, channel_flow_status="measured_at_upstream_link_cell",
                          channel_link_key=key, channel_downstream_flow_cells=downstream,
                          channel_road_to_link_distance_m=hint.d8_distance_m)
    return pd.DataFrame(rows)
