"""Build real, inventory-centered aerial and terrain inputs."""
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from scipy.spatial import cKDTree
from shapely.geometry import box
from shapely.ops import unary_union

from culvert_ai.imagery import digest
from scripts.validate_inventory_heldout_roads import BUNDLED_PYTHON
from staging.hydrology_sites import raster_sample

EXP = ROOT / "reports/experiments"
OUT = EXP / "inventory_positive_learning"
DATA = ROOT / "data/v11/inventory_positive"
BOOK = ROOT / "data/route209/anchor_evidence_inputs/Small Culverts R8 as of 2026.11.24.xlsx"
HYDRO = ROOT / "data/processed/hydrology/usgs_3dep_10m"


def route_key(value):
    value = str(value).upper().strip()
    for pattern, replacement in ((r"^STATE\s+(?:ROUTE|RTE)\s*", "NY"),
                                 (r"^US\s+(?:HWY|HIGHWAY|ROUTE|RTE)\s*", "US"),
                                 (r"^INTERSTATE\s*", "I"), (r"^(CO|COUNTY)\s+(RD|ROAD)\s*", "CR")):
        value = re.sub(pattern, replacement, value)
    key = re.sub(r"[\s-]+", "", value)
    if key in ("209", "US209"):
        return "US209"
    return key if re.fullmatch(r"(?:US|NY|I|CR)\d+[A-Z]?", key) else ""


def workbook():
    code = "import pandas as p,sys;print(p.read_excel(sys.argv[1]).to_json(orient='records'))"
    raw = pd.DataFrame(json.loads(subprocess.check_output([str(BUNDLED_PYTHON), "-c", code, str(BOOK)])))
    raw = raw[["Small Culvert ID","Route","County","x","y"]].copy()
    prior = gpd.read_parquet(ROOT/"data/processed/nysdot/nysdot_small_culverts_r8_2026_07_14.geoparquet")
    paired = raw.merge(prior[["Small Culvert ID","x","y"]],on="Small Culvert ID",suffixes=("","_old"))
    same = paired.loc[np.hypot(paired.x-paired.x_old,paired.y-paired.y_old).lt(.01),"Small Culvert ID"].nunique()
    if same < 100:
        raise ValueError("Workbook CRS lacks corroboration against prior official coordinates")
    raw["row_number"] = np.arange(2,len(raw)+2)
    raw["asset_id"] = raw["Small Culvert ID"].astype("string").str.removesuffix(".0")
    valid = raw.x.between(100000,900000) & raw.y.between(4400000,5100000)
    coordinates = gpd.GeoSeries(gpd.points_from_xy(raw.x,raw.y,crs=26918)).where(valid)
    inv = gpd.GeoDataFrame(raw,geometry=coordinates,crs=26918).to_crs(32618)
    inv["candidate_id"] = inv.row_number.map(lambda n:f"inventory:r8-nov24:{n}")
    inv["physical_site_id"] = inv.candidate_id
    inv["route"] = inv.Route.map(route_key)
    inv["coordinate_valid"] = valid
    inv["identity_unresolved"] = inv.asset_id.isna() | inv.asset_id.duplicated(keep=False)
    known = inv.loc[valid]
    for a,b in cKDTree(np.c_[known.geometry.x,known.geometry.y]).query_pairs(5):
        inv.loc[known.index[[a,b]],"identity_unresolved"] = True
    return inv, same


def validate(inv, roads, extents):
    county = gpd.read_file("zip://"+str(ROOT/"data/raw/sources/cb_2024_us_county_500k.zip"))
    county = county.loc[county.STATEFP.eq("36")].to_crs(32618)
    valid = inv.loc[inv.coordinate_valid]
    joined = gpd.sjoin(valid[["geometry"]],county[["NAME","geometry"]],predicate="within",how="left")
    inv["gis_county"] = joined.groupby(level=0).NAME.first().reindex(inv.index)
    inv["county_valid"] = inv.County.fillna("").str.upper().eq(inv.gis_county.fillna("<missing>").str.upper())
    available = roads.assign(route=roads.name.map(route_key))
    inv["road_id"] = pd.Series(pd.NA,index=inv.index,dtype="string")
    inv["road_distance_m"] = np.nan
    inv["road_association"] = "not_established"
    for code, rows in valid.loc[valid.route.ne("")].groupby("route"):
        subset = available.loc[available.route.eq(code)].reset_index(drop=True)
        for i, p in rows.geometry.items():
            near = subset.iloc[subset.sindex.query(p.buffer(20))]
            d = near.geometry.distance(p)
            d = d.loc[d.le(20)].sort_values()
            if len(d)>1 and d.iloc[1]-d.iloc[0]<2:
                inv.at[i,"road_association"] = "ambiguous_centerline"
            elif len(d):
                inv.at[i,"road_id"] = str(subset.at[d.index[0],"id"])
                inv.at[i,"road_distance_m"] = d.iloc[0]
                inv.at[i,"road_association"] = "matching_route_within_20m"
    inv["dem_available"] = False
    inv.loc[valid.index,"dem_available"] = np.isfinite(raster_sample(
        HYDRO/"dem_projected.tif",np.c_[valid.geometry.x,valid.geometry.y]))
    extent = unary_union(extents)
    for side in (30,100):
        inv[f"coverage_{side}m"] = False
        inv.loc[valid.index,f"coverage_{side}m"] = valid.geometry.map(
            lambda p:extent.covers(box(p.x-side/2,p.y-side/2,p.x+side/2,p.y+side/2)))
    route209 = gpd.read_parquet(ROOT/"data/route209/roads.parquet").to_crs(32618).geometry.union_all()
    inv["route209_holdout"] = inv.route.eq("US209") | inv.geometry.distance(route209).le(1000)
    inv["extract"] = (inv.coordinate_valid & inv.county_valid & ~inv.identity_unresolved
                      & inv.road_id.notna() & inv.dem_available & inv.coverage_30m & inv.coverage_100m)
    return inv


def local_sources():
    from rasterio.warp import transform_bounds
    roots = [ROOT/"data/imagery",EXP/"route209_accuracy_improvement/imagery/sources"]
    sources = {}
    for root in roots:
        for p in sorted(root.rglob("source.json")):
            s = json.loads(p.read_text())
            path = Path(s.get("raster",{}).get("path") or "/missing")
            if s.get("kind")!="nys_original_four_band" or not path.is_file():
                continue
            with rasterio.open(path) as ds:
                extent = box(*transform_bounds(ds.crs,32618,*ds.bounds))
            sources[s["source_id"]] = s, extent
    return sources


def prepare():
    path = OUT/"candidate_generation/candidate_seal.json"
    seal = json.loads(path.read_text())
    if not seal["sealed_before_inventory_load"] or digest(path.parent/"ranked_v7_sites.parquet")!=seal["ranked_queue_sha256"]:
        raise ValueError("Candidate seal or hash invalid")
    inv,corroborated = workbook()
    roads = gpd.read_file(ROOT/"data/raw/roads.gpkg").to_crs(32618)
    sources = local_sources()
    inv = validate(inv,roads,[extent for _,extent in sources.values()])
    DATA.mkdir(parents=True,exist_ok=True)
    inv.to_parquet(OUT/"inventory_sites.parquet",index=False)
    inv.drop(columns="geometry").to_csv(OUT/"inventory_coverage.csv",index=False)
    mask = inv.extract
    print(f"Coverage gates passed for {int(mask.sum())} assets before pixel checks; {int((mask & ~inv.route209_holdout).sum())} outside Route 209",flush=True)
    print(f"CRS corroborated on {corroborated} distinct asset IDs",flush=True)


if __name__ == "__main__":
    prepare()
