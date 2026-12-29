"""Measure topology on existing candidate coordinates and saved crossing events."""
from contextlib import ExitStack
from collections import defaultdict

import numpy as np
import pandas as pd
import rasterio
from shapely.geometry import LineString, Point

from culvert_ai.crossing_geometry import acute_angle_degrees, local_line_tangent, _sample


ATTACH_M = 20  # fixed candidate association window; does not move the candidate
AGREEMENT_M = 10  # one cell of the source DEM
SIDE_REACH_M = 10  # require connected drainage reaching at least one cell onto each side


def connected_reach(link, upstream, downstream, point, tangent):
    """Follow a directed D8 link upstream and downstream, at most four steps."""
    a, b = tuple(link.coords[0]), tuple(link.coords[-1])
    tx, ty = tangent

    def path(start, step):
        seen = [start]
        for _ in range(4):
            following = step.get(seen[-1])
            if following is None or following in seen:
                break
            seen.append(following)
        sides = [tx * (y - point.y) - ty * (x - point.x) for x, y in seen]
        idx = int(np.argmax(np.abs(sides)))
        return seen[idx], sides[idx]

    up, up_side = path(a, upstream)
    down, down_side = path(b, downstream)
    continuous = up_side * down_side < 0 and min(abs(up_side), abs(down_side)) >= SIDE_REACH_M
    return up, down, up_side, down_side, continuous


def evidence(candidates, roads, d8, links, mapped, streams, hydro):
    """Build named physical measurements. No score, fitted model, or labels are read."""
    road_index = roads.set_index("segment_id").geometry
    d8 = d8.reset_index(drop=True)
    mapped = mapped.loc[mapped.evidence_source.eq("mapped")].reset_index(drop=True)
    edges, parents, downstream = {}, defaultdict(list), {}
    for edge in links.itertuples():
        a, b = tuple(edge.geometry.coords[0]), tuple(edge.geometry.coords[-1])
        edges[edge.link_key] = edge.geometry
        parents[b].append((edge.upstream_area_m2, a))
        downstream[a] = b
    upstream = {node: max(choices)[1] for node, choices in parents.items()}
    rows = []
    with ExitStack() as stack:
        raw, areas, flow, edge_risk = [
            stack.enter_context(rasterio.open(hydro / name))
            for name in ("dem_projected.tif", "upstream_area_m2.tif", "flow_accumulation_cells.tif",
                         "edge_originating_flowpaths.tif")
        ]
        if any(ds.crs.to_epsg() != 32618 or ds.transform != raw.transform for ds in (raw, areas, flow, edge_risk)):
            raise ValueError("Physical rasters must share the metric DEM grid")
        for site in candidates.itertuples():
            point, segment = site.geometry, site.segment_id
            r = dict(candidate_id=site.candidate_id, road_confidence="unknown_segment",
                     dem_resolution_m=raw.res[0], d8_options=0, mapped_options=0,
                     topology_identity=None, tier="weak_or_unresolved", reason="no usable associated centerline")
            rows.append(r)
            if segment not in road_index.index:
                continue
            road = road_index.loc[segment]
            if not isinstance(road, LineString):
                continue
            origin, tangent = local_line_tangent(road, point)
            offset, chain = point.distance(origin), road.project(origin)
            r.update(road_offset_m=offset, chainage_m=chain,
                     road_confidence="consistent_with_saved_centerline" if offset <= raw.res[0] else "offset_over_one_cell")
            if min(chain, road.length - chain) < 30:
                r["road_confidence"] = "near_centerline_end"
            tx, ty = tangent
            if not np.isfinite(tangent).all():
                continue
            profile = [road.interpolate(chain + d).coords[0] for d in (-30, -20, 0, 20, 30)] if (
                min(chain, road.length - chain) >= 30) else [origin.coords[0]] * 5
            shoulders = [(origin.x + ty * d, origin.y - tx * d) for d in (-20, 20)]
            z = _sample(raw, profile + shoulders)
            valid = np.isfinite(z).all()
            edge_flag = _sample(edge_risk, [point.coords[0]])[0]
            r.update(profile_dem_complete=bool(valid), edge_originating_flowpath=edge_flag,
                     center_elevation_m=z[2], flow_cells=_sample(flow, [point.coords[0]])[0],
                     contributing_area_m2=_sample(areas, [point.coords[0]])[0])
            if valid:
                r.update(transverse_relief_m=z[2] - max(z[5:]), side_elevation_difference_m=z[6] - z[5])
                if min(chain, road.length-chain) >= 30:
                    r.update(road_profile_depression_m=min(z[[0, 4]])-z[2],
                             along_road_effective_slope=abs(z[1] - z[3])/40)
            r["terrain_reliable_for_policy"] = bool(valid and np.isfinite(edge_flag) and edge_flag == 0
                                                    and r["road_confidence"] == "consistent_with_saved_centerline")

            def nearby(frame):
                near = frame.iloc[frame.sindex.query(point.buffer(ATTACH_M))]
                return sorted(
                    ((item.geometry.distance(point), item) for item in near.itertuples()
                     if item.segment_id == segment and item.geometry.distance(point) <= ATTACH_M),
                    key=lambda pair: (pair[0], pair[1].candidate_id),
                )

            d8_near, map_near = nearby(d8), nearby(mapped)
            r.update(d8_options=len(d8_near), mapped_options=len(map_near))
            nearest_lines = streams.iloc[streams.sindex.query(origin.buffer(ATTACH_M))]
            nearest_lines = nearest_lines.loc[nearest_lines.distance(origin).le(ATTACH_M)]
            if len(nearest_lines):
                nearest = min(nearest_lines.geometry, key=lambda line: line.distance(origin))
                _, water_tangent = local_line_tangent(nearest, origin)
                angle = acute_angle_degrees(tangent, water_tangent)
                r["nearby_mapped_water_angle_deg"] = angle
                r["parallel_mapped_water_hint"] = bool(np.isfinite(angle) and angle < 30 and not map_near)

            if d8_near:
                distance, cross = d8_near[0]
                r.update(d8_link_key=cross.channel_key, d8_distance_m=distance,
                         d8_angle_deg=cross.crossing_angle_degrees, d8_area_m2=cross.upstream_area_at_link_m2)
                link = edges.get(cross.channel_key)
                _, cross_tangent = local_line_tangent(road, cross.geometry)
                if link is not None and np.isfinite(cross_tangent).all():
                    up, down, u_side, d_side, continuous = connected_reach(
                        link, upstream, downstream, cross.geometry, cross_tangent
                    )
                    up_z, dn_z = _sample(raw, [up, down])
                    up_area, dn_area = _sample(areas, [up, down])
                    gap = min((cross.geometry.distance(m.geometry) for _, m in map_near), default=np.nan)
                    r.update(connected_bilateral=continuous, upstream_reach_m=abs(u_side), downstream_reach_m=abs(d_side),
                             upstream_dem_m=up_z, downstream_dem_m=dn_z, upstream_minus_downstream_m=up_z-dn_z,
                             traced_upstream_area_m2=up_area, traced_downstream_area_m2=dn_area,
                             mapped_d8_agreement_m=gap)
                    # Multiple events may represent separate structures. Keep them
                    # unsuppressed even if one event is the nearest to both proposals.
                    if (r["terrain_reliable_for_policy"] and continuous and len(d8_near) == 1
                            and len(map_near) <= 1 and (not map_near or gap <= AGREEMENT_M)):
                        r["topology_identity"] = f"{segment}|{cross.channel_key}"
                    if r["topology_identity"] and gap <= AGREEMENT_M and up_z >= dn_z:
                        r.update(tier="high_confidence_physical", reason="directed drainage on both sides and independent mapped crossing agree")
            if r["tier"] == "high_confidence_physical":
                continue
            if d8_near or map_near:
                r.update(tier="plausible_requires_inspection",
                         reason="mapped or D8 crossing nearby; identity, flow direction or independent corroboration unresolved")
            elif not r["terrain_reliable_for_policy"]:
                r["reason"] = "centerline or DEM reliability is insufficient for physical classification"
            elif r.get("parallel_mapped_water_hint"):
                r["reason"] = "parallel mapped water may be a ditch"
            else:
                r["reason"] = "no distinct crossing in saved mapped/D8 evidence; small drains remain possible"
    return pd.DataFrame(rows)


def inspection_orders(frame):
    """Preserve the saved order. Only a shared, unambiguous topology can group visits."""
    active = frame.loc[~frame.verification.eq("confirmed_non_culvert")].copy()
    same = (active.topology_identity.notna() & active.topology_identity.duplicated()
            & ~active.verification.eq("verified_culvert"))
    visits = active.loc[~same]
    supported = visits.loc[visits.tier.isin(
        ["high_confidence_physical", "plausible_requires_inspection", "verified_culvert"]
    ) | visits.verification.eq("verified_culvert")]
    return visits, supported
