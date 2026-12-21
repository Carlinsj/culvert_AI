import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.geometry import Point
from scripts.optimize_route209_ranking import evidence_features,physical_groups,rank_variants,supported_crossings,OUT,PRIOR
from scripts.validate_inventory_heldout_roads import match_one_to_one

def sample():
    return gpd.GeoDataFrame(dict(candidate_id=['a','b','c'],road_id=['US209_r']*3,
        drainage_path_identity=['channel1','channel2','channel1'],score_frozen_rf=[.9,.8,.7],
        route_elevation_dip_60m=[1,2,3],flow_accumulation_cells=[10,20,30]),
        geometry=[Point(500000,4600000),Point(500001,4600000),Point(500002,4600000)],crs=32618)

def test_physical_identity_required_for_grouping_nearby_culverts():
    f=sample();groups=physical_groups(f)
    assert groups[0]!=groups[1]
    assert groups[0]==groups[2]
    assert len(f)==3  # Group audit does not remove coordinate records.

def test_rank_features_ignore_inventory_columns_and_preserve_coordinates():
    f=sample();a=rank_variants(f)
    b=rank_variants(f.assign(inventory_distance=[0,999,50],truth_label=[0,1,1]))
    for name in a:
        assert a[name].candidate_id.tolist()==b[name].candidate_id.tolist()
        assert set(a[name].geometry.to_wkt())==set(f.geometry.to_wkt())

def test_rankings_are_deterministic_under_input_shuffle():
    f=sample()
    a=rank_variants(f);b=rank_variants(f.sample(frac=1,random_state=9))
    for name in a:assert a[name].candidate_id.tolist()==b[name].candidate_id.tolist()

def test_unknown_edge_risk_does_not_count_as_supported_crossing():
    f=sample().assign(threshold_support_count=3,crossing_angle_perpendicularity=.9,hydrology_edge_risk=[np.nan,0,1])
    assert supported_crossings(f).tolist()==[False,True,False]

def test_saved_output_uses_only_exact_union_coordinates_and_preserves_target():
    if not (OUT/'selected_features.parquet').exists():return
    original=gpd.read_parquet(PRIOR/'ranking_only_frozen_rf.parquet')
    previous=gpd.read_parquet(PRIOR/'selected_features.parquet')
    allowed=pd.concat([original,previous]).drop_duplicates('candidate_id').set_index('candidate_id')
    selected=gpd.read_parquet(OUT/'selected_features.parquet').reset_index(drop=True)
    assert len(selected)<=750
    for row in selected.itertuples():assert row.geometry.equals_exact(allowed.loc[row.candidate_id].geometry,1e-8)
    truth=gpd.read_parquet(PRIOR/'diagnostic_inventory.parquet')
    xy=np.c_[truth.geometry.x,truth.geometry.y]
    assert len(match_one_to_one(selected,xy,20))>=30
    assert len(match_one_to_one(selected.head(250),xy,20))>=25
