"""Versioned physical features for saved candidates. Requires no labels or inventory."""
from collections import defaultdict
from contextlib import ExitStack
from functools import lru_cache
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from shapely.geometry import LineString, Point

from culvert_ai.crossing_geometry import acute_angle_degrees, local_line_tangent
from staging.anchor_flow import _cell, link_cells
from staging.discovery_sites import D8


VERSION = "candidate-physical-v1"
RASTERS = {
    "surface": "dem_projected.tif",
    "conditioned": "dem_conditioned.tif",
    "flow": "flow_accumulation_cells.tif",
    "area": "upstream_area_m2.tif",
    "pointer": "flow_direction.tif",
    "edge": "edge_originating_flowpaths.tif",
}
FEATURES = (
    "proposal_cell_flow", "proposal_cell_area_m2", "proposal_surface_m",
    "road_center_surface_m", "road_profile_available", "road_profile_range_m",
    "road_depression_30m_m", "road_grade_40m", "road_transverse_relief_m",
    "channel_flow_available", "channel_inflow_cells", "channel_outflow_cells",
    "channel_upstream_area_m2", "channel_angle_deg", "channel_distance_m",
    "channel_surface_drop_m", "channel_conditioned_drop_m",
    "channel_upstream_surface_m", "channel_downstream_surface_m",
    "channel_upstream_reach_m", "channel_downstream_reach_m",
    "channel_trace_length_m", "channel_crossing_road_relief_m",
)


def _crossing(road, link):
    point = road.intersection(link)
    return point if point.geom_type == "Point" and road.crosses(link) else None


def _one_side_trace(start, step, origin, tangent, road, valid_edge, upstream):
    """Stop at adequate signed reach, rejecting a second cross or a side reversal."""
    tx, ty = tangent

    def side(point):
        return tx*(point[1]-origin.y) - ty*(point[0]-origin.x)

    seen = [start]
    signed = side(start)
    reach = signed
    for _ in range(4):
        if abs(reach) >= 10:
            return seen, reach
        nxt = step.get(seen[-1])
        if nxt is None or nxt in seen or side(nxt)*signed <= 0:
            return None, None
        edge = (nxt, seen[-1]) if upstream else (seen[-1], nxt)
        if not valid_edge(*edge):
            return None, None
        if road.intersects(LineString([seen[-1], nxt])):
            return None, None
        seen.append(nxt)
        reach = side(nxt)
    return (seen, reach) if abs(reach) >= 10 else (None, None)


class _Grid:
    def __init__(self, raster):
        self.layers = raster
        self.reference = raster["surface"]
        signature = lambda r: (r.crs, r.transform, r.shape)
        if self.reference.crs is None or self.reference.crs.to_epsg() != 32618 or any(
            signature(layer) != signature(self.reference) for layer in raster.values()
        ):
            raise ValueError("DEM, conditioned DEM, flow, area, pointer and edge mask must share the UTM 18N grid")
        affine = self.reference.transform
        if affine.a <= 0 or affine.e >= 0 or affine.b != 0 or affine.d != 0:
            raise ValueError("Road and channel sampling require a north-up grid")
        self.area = abs(affine.a*affine.e)
        self.pixel_m = max(self.reference.res)

    @lru_cache(maxsize=50000)
    def value(self, name, cell):
        return _cell(self.layers[name], *cell)

    def index(self, xy):
        return self.reference.index(*xy)

    def center(self, rowcol):
        return tuple(self.reference.xy(*rowcol))

    @lru_cache(maxsize=25000)
    def valid_edge(self, start, end):
        offset = end[0]-start[0], end[1]-start[1]
        if D8.get(self.value("pointer", start)) != offset:
            return False
        z = [self.value("conditioned", cell) for cell in (start, end)]
        cells = [self.value("flow", cell) for cell in (start, end)]
        areas = [self.value("area", cell) for cell in (start, end)]
        return (np.isfinite(z + cells + areas).all()
                and z[0] + 1e-6 >= z[1]
                and 1 <= cells[0] <= cells[1]
                and np.allclose(areas, np.asarray(cells)*self.area)
                and all(self.value("edge", cell) == 0 for cell in (start, end)))


def _road_profile(grid, road, origin, tangent, row):
    center = grid.value("surface", grid.index(origin.coords[0]))
    row["road_center_surface_m"] = center
    chain = road.project(origin)
    if min(chain, road.length-chain) >= 30:
        profile = [grid.index(road.interpolate(chain + delta).coords[0]) for delta in (-30,-20,0,20,30)]
        z = [grid.value("surface", cell) for cell in profile]
        if len(set(profile)) == len(profile) and np.isfinite(z).all():
            row.update(road_profile_available=True, road_profile_range_m=max(z)-min(z),
                       road_depression_30m_m=min(z[0], z[-1])-center, road_grade_40m=(z[3]-z[1])/40)
    tx, ty = tangent
    shoulders = [(origin.x-y*ty, origin.y+y*tx) for y in (-20, 20)]
    across = LineString(shoulders)
    # A sharply bending centerline can intersect the same cross section twice.
    if _crossing(road, across) is not None:
        z = [grid.value("surface", grid.index(xy)) for xy in shoulders]
        if np.isfinite([center, *z]).all():
            row["road_transverse_relief_m"] = center-max(z)


def _events_near(events, point, segment, radius=20):
    local = events.iloc[events.sindex.query(point.buffer(radius))]
    local = local.loc[local.segment_id.eq(segment)]
    return local.loc[local.geometry.distance(point).le(radius)]


def extract_candidate_features(candidates, roads, crossings, links, mapped_events, hydro):
    """Measure an unchanged candidate pool using saved road and D8 geometry."""
    candidates, roads, crossings, links, mapped_events = (
        frame.to_crs(32618).reset_index(drop=True)
        for frame in (candidates, roads, crossings, links, mapped_events)
    )
    if not candidates.candidate_id.is_unique or not roads.segment_id.is_unique or not links.link_key.is_unique:
        raise ValueError("Ambiguous candidate, segment or directed-link IDs")
    road_by_id = roads.set_index("segment_id").geometry
    links_by_id = links.set_index("link_key")
    mapped_events = mapped_events.loc[mapped_events.evidence_source.eq("mapped")].reset_index(drop=True)
    hydro = Path(hydro)
    if json.loads((hydro / "hydrology_metadata.json").read_text())["routing"]["pointer_scheme"] != "Whitebox native":
        raise ValueError("D8 direction convention does not match the saved links")
    result = []
    with ExitStack() as stack:
        grid = _Grid({name: stack.enter_context(rasterio.open(hydro / file)) for name, file in RASTERS.items()})
        downstream, parents = {}, defaultdict(list)
        for link in links.itertuples():
            cells = link_cells(link.link_key)
            if cells is None:
                continue
            start, end = cells
            downstream[start] = end
            parents[end].append((link.upstream_area_m2, start))
        upstream = {cell: max(incoming)[1] for cell, incoming in parents.items()}
        for s in candidates.itertuples():
            row = dict.fromkeys(FEATURES, np.nan)
            row.update(candidate_id=s.candidate_id, geometry=s.geometry, segment_id=s.segment_id,
                       route=s.route, generator_type=s.generator_type, feature_version=VERSION,
                       road_profile_available=False, channel_flow_available=False, dem_pixel_m=grid.pixel_m,
                       channel_status="no_associated_centerline", mapped_crossing_within_20m=False)
            result.append(row)
            if not isinstance(s.geometry, Point) or s.geometry.is_empty or not s.geometry.is_valid:
                row["channel_status"] = "invalid_proposal_geometry"
                continue
            cell = grid.index(s.geometry.coords[0])
            row.update(proposal_raster_row=cell[0], proposal_raster_col=cell[1],
                       proposal_cell_flow=grid.value("flow", cell), proposal_cell_area_m2=grid.value("area", cell),
                       proposal_surface_m=grid.value("surface", cell), proposal_edge_risk=grid.value("edge", cell))
            road = road_by_id.get(s.segment_id)
            if not isinstance(road, LineString):
                continue
            origin, tangent = local_line_tangent(road, s.geometry)
            row["road_offset_m"] = origin.distance(s.geometry)
            map_near = _events_near(mapped_events, s.geometry, s.segment_id)
            row["mapped_crossing_within_20m"] = bool(len(map_near))
            if not np.isfinite(tangent).all() or row["road_offset_m"] > grid.pixel_m:
                row["channel_status"] = "unreliable_centerline_association"
                continue
            _road_profile(grid, road, origin, tangent, row)
            if not np.isfinite(row["proposal_surface_m"]) or row["proposal_edge_risk"] != 0:
                row["channel_status"] = "proposal_dem_coverage_or_edge_risk"
                continue
            options = _events_near(crossings, s.geometry, s.segment_id, grid.pixel_m*2)
            row["d8_event_count"] = len(options)
            if len(options) != 1:
                row["channel_status"] = "multiple_d8_crossings" if len(options) else "no_saved_d8_crossing"
                continue
            event = options.iloc[0]
            key = event.channel_key
            cells = link_cells(key)
            if key not in links_by_id.index or cells is None:
                row["channel_status"] = "missing_link_geometry"
                continue
            link = links_by_id.at[key, "geometry"]
            point = _crossing(road, link)
            geometries_agree = (point is not None and point.distance(event.geometry) <= 0.05
                                and np.allclose(np.asarray(link.coords), [grid.center(c) for c in cells],
                                                rtol=0, atol=0.001))
            if not geometries_agree:
                row["channel_status"] = "saved_event_link_or_centerline_geometry_mismatch"
                continue
            start, end = cells
            if not grid.valid_edge(start, end) or not np.isclose(
                grid.value("area", start), event.upstream_area_at_link_m2
            ):
                row["channel_status"] = "crossing_pointer_area_dem_or_edge_mismatch"
                continue
            _, bearing = local_line_tangent(road, point)
            angle = acute_angle_degrees(bearing, np.subtract(link.coords[-1], link.coords[0]))
            if not np.isfinite(angle) or angle < 30:
                row["channel_status"] = "below_transverse_angle"
                continue
            # Trace endpoints use grid cells. Following the directed keys, not
            # arbitrary neighboring high-flow pixels, preserves network identity.
            def trace(start_cell, neighbors, going_up):
                node = start_cell
                step = {}
                for _ in range(4):
                    nxt = neighbors.get(node)
                    if nxt is None:
                        break
                    step[grid.center(node)] = grid.center(nxt)
                    node = nxt
                return _one_side_trace(grid.center(start_cell), step, point, bearing, road,
                                       lambda a,b: grid.valid_edge(grid.index(a),grid.index(b)), going_up)
            up, up_reach = trace(start, upstream, True)
            down, down_reach = trace(end, downstream, False)
            if up is None or down is None or up_reach*down_reach >= 0:
                row["channel_status"] = "bilateral_trace_unresolved"
                continue
            uu, dd = grid.index(up[-1]), grid.index(down[-1])
            surface_up, surface_down = [grid.value("surface", cell) for cell in (uu,dd)]
            crossing_z = grid.value("surface", grid.index(point.coords[0]))
            row.update(channel_status="validated_bilateral_transverse_d8", channel_link_key=key,
                       channel_crossing_easting=point.x, channel_crossing_northing=point.y,
                       channel_flow_available=True, channel_distance_m=point.distance(s.geometry),
                       channel_angle_deg=angle, channel_inflow_cells=grid.value("flow", start),
                       channel_outflow_cells=grid.value("flow", end), channel_upstream_area_m2=grid.value("area", start),
                       channel_upstream_surface_m=surface_up, channel_downstream_surface_m=surface_down,
                       channel_surface_drop_m=surface_up-surface_down,
                       channel_conditioned_drop_m=grid.value("conditioned",uu)-grid.value("conditioned",dd),
                       channel_upstream_reach_m=abs(up_reach), channel_downstream_reach_m=abs(down_reach),
                       channel_trace_length_m=LineString([*reversed(up),*down]).length,
                       channel_crossing_road_relief_m=crossing_z-max(surface_up,surface_down) if (
                           np.isfinite([surface_up,surface_down,crossing_z]).all()) else np.nan,
                       mapped_to_channel_gap_m=map_near.geometry.distance(point).min() if len(map_near) else np.nan)
        grid.value.cache_clear()
        grid.valid_edge.cache_clear()
    return gpd.GeoDataFrame(result, geometry="geometry", crs=32618)
