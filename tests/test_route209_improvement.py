import geopandas as gpd
import numpy as np
from shapely.geometry import Point
from scripts.improve_route209 import physical_pool, spatial_order
from scripts.validate_inventory_heldout_roads import match_one_to_one


def fixture():
    return gpd.GeoDataFrame(dict(candidate_id=['probe_a','probe_b','probe_c'],road_id=['r']*3,
        road_part_index=[0]*3,road_chainage_m=[5.,15.,25.],sampling_spacing_m=[10.]*3,
        route_low_point_score=[0.,.5,0.],score=[.9,.8,.7]),
        geometry=[Point(500000+i,4600000) for i in [5,15,25]],crs=32618)


def test_sampling_preserves_half_interval_grid_and_uses_no_inventory():
    p=fixture();empty=p.iloc[:0]
    assert len(physical_pool(p,empty,10,False))==3
    assert len(physical_pool(p,empty,20,False))==2
    assert physical_pool(p,empty,10,True).candidate_id.tolist()==['probe_b']
    assert set(physical_pool(p,empty,10,False).candidate_id)==set(p.candidate_id)


def test_diversity_keeps_all_original_coordinates_and_is_deterministic():
    p=fixture();out=spatial_order(p,'score',20)
    assert out.candidate_id.tolist()==spatial_order(p.sample(frac=1,random_state=8),'score',20).candidate_id.tolist()
    assert set(out.geometry.to_wkt())==set(p.geometry.to_wkt())


def test_unchanged_matching_cannot_count_multiple_probes_for_one_structure():
    p=fixture()
    assert len(match_one_to_one(p,np.array([[500015,4600000]]),20))==1
