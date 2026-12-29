"""Inventory-blind generation across available imagery-covered roads; retrospective matching only afterward."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import geopandas as gpd
import pandas as pd
import rasterio
from rasterio.warp import transform_bounds
from shapely.geometry import box
from shapely.ops import unary_union
from scipy.spatial import cKDTree
import numpy as np
from staging.aerial_v7_adapter import generate
from culvert_ai.v11.common import sha,atomic_json
O=ROOT/'reports/experiments/v11_region8_expansion'
def main():
 sources=json.loads((ROOT/'data/imagery/nys_v7_20261103/full/source_manifest.json').read_text())
 footprints=[]
 for source in sources.values():
  with rasterio.open(source['raster']['path']) as ds:footprints.append(box(*transform_bounds(ds.crs,32618,*ds.bounds)))
 cover=unary_union(footprints).buffer(-100)
 with rasterio.open(ROOT/'data/processed/hydrology/usgs_3dep_10m/dem_projected.tif') as ds:cover=cover.intersection(box(*transform_bounds(ds.crs,32618,*ds.bounds)).buffer(-200))
 roads=gpd.read_file(ROOT/'data/raw/roads.gpkg').to_crs(32618)
 roads=roads.loc[roads.intersects(cover)].copy();roads.geometry=roads.geometry.intersection(cover)
 roads=roads.explode(index_parts=False).reset_index(drop=True);roads=roads.loc[roads.geom_type.eq('LineString')&roads.length.gt(30)].copy()
 roads['segment_id']=['cache_scope_'+str(i) for i in range(len(roads))];roads['route']=roads['name'].fillna(roads['id'].astype(str));roads['name']=roads.route
 path=O/'inventory_blind_road_scope.parquet';roads[['segment_id','route','name','geometry']].to_parquet(path,index=False)
 atomic_json(O/'SCOPE_SEAL.json',dict(road_file_sha256=sha(path),road_features=len(roads),road_km=float(roads.length.sum()/1000),inventory_used_for_scope=False,scope='All available road lines intersecting existing source imagery minus 100m edge and DEM minus 200m edge; historical imagery footprint is development-exposed'))
 print('Road scope',len(roads),roads.length.sum()/1000,'km',flush=True)
 generate(path,O/'generation')
 candidates=gpd.read_parquet(O/'generation/ranked_v7_sites.parquet').to_crs(32618)
 inventory=gpd.read_parquet(ROOT/'data/processed/nysdot/nysdot_small_culverts_r8_2026_07_14.geoparquet').to_crs(32618)
 distances,idx=cKDTree(np.c_[candidates.geometry.x,candidates.geometry.y]).query(np.c_[inventory.geometry.x,inventory.geometry.y])
 audit=pd.read_csv(ROOT/'reports/experiments/region8_provenance_audit_20261102/all_3028_record_audit.csv')
 match=pd.DataFrame(dict(source_row_id=inventory.source_row_id,candidate_id=candidates.iloc[idx].candidate_id.to_numpy(),distance_m=distances))
 match=match.merge(audit,on='source_row_id',validate='one_to_one');match['within20m']=match.distance_m.le(20);match['new_verified_label']=False
 match.to_csv(O/'inventory_match_review.csv',index=False)
 atomic_json(O/'GENERATION_RESULT.json',dict(sites=len(candidates),inventory_records=len(inventory),records_with_candidate20m=int(match.within20m.sum()),unique_coordinate_records_with_candidate20m=int((match.within20m&~match.duplicate_xy).sum()),verified_new_labels=0,verification='Spatial matches require identity/road association review; not automatically labels'))
 print('Generation and retrospective review complete',flush=True)
if __name__=='__main__':main()
