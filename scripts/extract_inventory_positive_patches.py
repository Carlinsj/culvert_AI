"""Materialize real image and 10 m terrain contexts for eligible inventory structures."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.prepare_inventory_positive_corpus import DATA, HYDRO, OUT, ROOT, BOOK, prepare, local_sources

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.shutil import copy as raster_copy
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from shapely.geometry import box

from culvert_ai.aerial_classifier import read_patch
from culvert_ai.imagery import digest
from culvert_ai.v11.common import atomic_json
from scripts.predict_aerial_classifier_v10 import acquire_contexts

LAYERS = ("dem_projected","dem_conditioned","flow_accumulation_cells","upstream_area_m2")


def terrain(sites, roads, streams):
    output = {}
    roads = roads.set_index("id")
    with ExitStack() as stack:
        rasters = [stack.enter_context(rasterio.open(HYDRO/f"{name}.tif")) for name in LAYERS]
        if any(x.crs.to_epsg()!=32618 or x.transform!=rasters[0].transform or x.shape!=rasters[0].shape for x in rasters):
            raise ValueError("DEM and drainage grids are misaligned")
        for site in sites.itertuples():
            x,y = site.geometry.coords[0]
            affine = from_origin(x-55,y+55,10,10)
            channels = []
            for raw in rasters:
                with WarpedVRT(raw,crs=raw.crs,transform=affine,width=11,height=11,resampling=Resampling.nearest) as layer:
                    channels.append(layer.read(1,masked=True).astype("float32").filled(np.nan))
            if not np.isfinite(channels).all():
                continue
            water = streams.iloc[streams.sindex.query(box(x-55,y-55,x+55,y+55),predicate="intersects")]
            for geoms in ([roads.at[site.road_id,"geometry"]], list(water.geometry)):
                channels.append(rasterize(geoms,out_shape=(11,11),transform=affine,dtype="uint8",all_touched=True)
                                if geoms else np.zeros((11,11),np.uint8))
            output[site.candidate_id] = np.asarray(channels,dtype=np.float32)
    return output


def extract():
    prepare()
    source = gpd.read_parquet(OUT/"inventory_sites.parquet")
    roads = gpd.read_file(ROOT/"data/raw/roads.gpkg").to_crs(32618)
    roads["id"] = roads.id.astype(str)
    streams = gpd.read_file(ROOT/"data/raw/streams.gpkg").to_crs(32618)
    windows = terrain(source.loc[source.extract],roads,streams)
    selected = source.loc[source.candidate_id.isin(windows)]
    if selected.empty:
        raise ValueError("No eligible native DEM windows")
    extent = selected.geometry.buffer(75).union_all()
    needed = [s for s,fp in local_sources().values() if fp.intersects(extent)]
    print(f"Extracting paired imagery for {len(selected)} real DEM windows from {len(needed)} cached tiles",flush=True)
    with tempfile.TemporaryDirectory(prefix="inventory_ortho_") as folder:
        def decode(s):
            s = json.loads(json.dumps(s))
            path = Path(s["raster"]["path"])
            if digest(path)!=s["raster"]["sha256"]:
                raise ValueError("Imagery checksum mismatch")
            cache = Path(folder)/(s["source_id"]+".tif")
            with rasterio.Env(GDAL_NUM_THREADS="1",OPJ_NUM_THREADS="1"):
                raster_copy(path,cache,driver="GTiff",tiled=True,compress="none",blockxsize=256,blockysize=256)
                with rasterio.open(path) as a,rasterio.open(cache) as b:
                    if (a.crs,a.transform,a.shape,a.count)!=(b.crs,b.transform,b.shape,b.count):
                        raise ValueError("Lossless decode changed geometry")
            s["raster"]["path"] = str(cache)
            return s
        with ThreadPoolExecutor(max_workers=3) as workers:
            registered = list(workers.map(decode,needed))
        manifest = acquire_contexts(selected,roads,DATA/"imagery",False,registered_sources=registered)
    groups = manifest.groupby("candidate_id")
    valid = [k for k,g in groups if len(g)==2 and set(g.context_side_m)=={30,100} and g.usable.all()]
    ready = selected.loc[selected.candidate_id.isin(valid)].sort_values("row_number").copy()
    if ready.empty:
        raise ValueError("No imagery pair passed actual pixel validation")
    ready["representation_eligible"] = ~ready.route209_holdout
    ready["candidate_label_eligible"] = False
    ready["role"] = "inventory_centered_positive"
    ready["tensor_row"] = np.arange(len(ready))
    ready["terrain_west"] = ready.geometry.x-55
    ready["terrain_north"] = ready.geometry.y+55
    images = []
    for s in ready.itertuples():
        rec = groups.get_group(s.candidate_id).set_index("context_side_m")
        images.append([np.rint(read_patch(rec.at[n,"path"],s.geometry,n,rec.at[n,"sha256"])[0][:3]*255)
                       for n in (30,100)])
    np.save(DATA/"images.npy",np.array(images,np.uint8))
    np.save(DATA/"terrain.npy",np.array([windows[s] for s in ready.candidate_id],np.float32))
    ready.to_parquet(DATA/"inventory_positive_corpus.parquet",index=False)
    source["usable_terrain_window"] = source.candidate_id.isin(windows)
    source["usable_paired_imagery"] = source.candidate_id.isin(valid)
    source.drop(columns="geometry").to_csv(OUT/"inventory_coverage.csv",index=False)
    files = ("inventory_positive_corpus.parquet","images.npy","terrain.npy","imagery/patch_manifest.csv")
    summary = dict(workbook=BOOK.name, workbook_sha256=digest(BOOK), inventory_rows=len(source),
                   coordinate_valid=int(source.coordinate_valid.sum()),
                   identity_unresolved=int(source.identity_unresolved.sum()), matching_road=int(source.road_id.notna().sum()),
                   dem_center=int(source.dem_available.sum()), local_aerial_30m=int(source.coverage_30m.sum()),
                   local_aerial_100m=int(source.coverage_100m.sum()), eligible_dem_windows=len(windows),
                   usable_30m=int((manifest.context_side_m.eq(30)&manifest.usable).sum()),
                   usable_100m=int((manifest.context_side_m.eq(100)&manifest.usable).sum()),
                   paired_assets=len(ready), representation_eligible=int(ready.representation_eligible.sum()),
                   excluded_route209_or_1km=int(ready.route209_holdout.sum()), terrain_resolution_m=10,
                   terrain_layers=[*LAYERS,"road_mask","mapped_water_mask"], crs="EPSG:32618",
                   input_crs="EPSG:26918", files={k:digest(DATA/k) for k in files})
    atomic_json(DATA/"corpus.json",summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__":
    extract()
