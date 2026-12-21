#!/usr/bin/env python3
"""Local retrospective ablations. Candidate construction never receives inventory."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import argparse, hashlib, json, subprocess, time
import geopandas as gpd
import numpy as np
import pandas as pd
import joblib
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from scripts.build_route209 import compatible_features, public_id
from scripts.validate_inventory_heldout_roads import match_one_to_one
from scripts.train_aerial_classifier_v10 import build_dataset

OUT = ROOT / 'reports/experiments/route209_accuracy_improvement'
GEN = ROOT / 'data/route209/generation'
HYDRO = ROOT / 'data/processed/hydrology/usgs_3dep_10m'

def seal(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def physical_pool(measured, baseline, spacing, supported):
    """Uniform corridor probes, optionally gated by measured terrain/drainage.

    No inventory coordinates, distance-to-truth, or labels enter this function.
    Uniform probes are explicitly search anchors, not detected structures.
    """
    p = measured.loc[measured.candidate_id.astype(str).str.startswith('probe_')].copy()
    p = p.loc[p.sampling_spacing_m.eq(5 if spacing==5 else 10)].copy()
    p['_road_key'] = p.road_id.astype(str).str.removeprefix('US209_')
    chain = pd.to_numeric(p.road_chainage_m)
    p['_cell'] = np.floor(chain / spacing).astype(int)
    p['_center_error'] = abs(chain - (p['_cell'] + .5) * spacing)
    p = p.sort_values(['_center_error','candidate_id']).drop_duplicates(['_road_key','road_part_index','_cell'])
    if supported:
        gate = pd.Series(False, index=p.index)
        for column, threshold in [('route_low_point_score', .25), ('dem_culvert_terrain_score', .25)]:
            if column in p: gate |= pd.to_numeric(p[column], errors='coerce').ge(threshold)
        if 'distance_to_nearest_stream_m' in p:
            gate |= pd.to_numeric(p.distance_to_nearest_stream_m, errors='coerce').le(30)
        p = p.loc[gate]
    return gpd.GeoDataFrame(pd.concat([baseline, p], ignore_index=True).drop_duplicates('candidate_id'), crs=32618)

def score(frame, context, models):
    x, fitted = compatible_features(frame, context)
    cols=fitted['feature_columns']
    values=x[cols].apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf],np.nan)
    with threadpool_limits(limits=2):
        x['score_frozen_rf']=fitted['model'].predict_proba(values.fillna(fitted['medians']))[:,1]
        for name, model in models.items(): x['score_'+name]=model.predict_proba(values)[:,1]
    return x

def spatial_order(frame, column, separation=20):
    """First inspect dispersed physical sites, then retain deferred search anchors."""
    ordered=frame.sort_values([column,'candidate_id'],ascending=[False,True],kind='stable').reset_index(drop=True)
    xy=np.c_[ordered.geometry.x,ordered.geometry.y]
    tree=cKDTree(xy); blocked=set(); first=[]; later=[]
    for i in range(len(ordered)):
        if i in blocked: later.append(i)
        else:
            first.append(i); blocked.update(tree.query_ball_point(xy[i],separation))
    return ordered.iloc[first+later].reset_index(drop=True)

def evaluate(name, queue, truth):
    rows=[]; evidence=[]
    xy=np.c_[truth.geometry.x,truth.geometry.y]
    for k in [50,100,150,200,250,500,len(queue)]:
        selected=queue.head(k).reset_index(drop=True)
        for tol in [10,20,50]:
            pairs=match_one_to_one(selected,xy,tol)
            err=pairs.distance_m
            rows.append(dict(experiment=name,budget=k,tolerance_m=tol,candidates=len(queue),matches=len(pairs),inventory=len(truth),recall=len(pairs)/len(truth),median_error_m=float(err.median()) if len(err) else None,p90_error_m=float(err.quantile(.9)) if len(err) else None))
            if tol==20 and k in [250,len(queue)]:
                for pair in pairs.itertuples():
                    r=selected.iloc[pair.site_row]; t=truth.iloc[pair.real_row]
                    evidence.append(dict(experiment=name,budget=k,inventory_id=t.inventory_id,candidate_id=r.candidate_id,distance_m=pair.distance_m,easting_m=r.geometry.x,northing_m=r.geometry.y,coordinate_crs='EPSG:32618'))
    return rows,evidence

def run(workbook, five=False):
    OUT.mkdir(parents=True,exist_ok=True)
    baselinepath=ROOT/'web/data/route209/baseline.geojson'
    protected={str(p.relative_to(ROOT)):seal(p) for p in [baselinepath,ROOT/'web/data/route209/roads.geojson',ROOT/'models/flow_c_frozen_v1.joblib']}
    start=time.monotonic()
    base=gpd.read_parquet(GEN/'ranked_v7_sites.parquet').to_crs(32618)
    measured=gpd.read_parquet(GEN/'internal_measurements.parquet').to_crs(32618)
    measured['sampling_spacing_m']=10.0
    models={}
    development=build_dataset(); development=development.loc[development.label_eligible].copy()
    dev,fitted=compatible_features(development)
    cols=fitted['feature_columns']
    x=dev[cols].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    with threadpool_limits(limits=2):
        for name, estimator in [('verified_rf',RandomForestClassifier(n_estimators=200,min_samples_leaf=5,class_weight='balanced',random_state=209,n_jobs=2)),('verified_hgb',HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,l2_regularization=5,random_state=209))]:
            model=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),estimator)
            model.fit(x,dev.label.astype(int)); models[name]=model
            joblib.dump(model,OUT/(name+'.joblib'))
    if five:
        cache=OUT/'measured_5m.parquet'
        if not cache.exists():
            from staging.hydrology_sites import search_candidates, physical_measurements
            roads=gpd.read_parquet(ROOT/'data/route209/roads.parquet').to_crs(32618)
            probes=search_candidates(roads,interval_m=5)
            probes['road_part_index']=probes.route_part_index
            probes['road_chainage_m']=probes.route_sample_distance_m
            probes['segment_id']=probes.road_id.astype(str);probes['route']='US209'
            allroads=gpd.read_file(ROOT/'data/raw/roads.gpkg').to_crs(32618)
            allroads['route_id']=allroads.id.astype(str)
            # Include exact route IDs used by the probes for profile repair.
            allroads=gpd.GeoDataFrame(pd.concat([allroads,roads],ignore_index=True),crs=32618)
            physical_measurements(probes,allroads,gpd.read_file(ROOT/'data/raw/streams.gpkg'),HYDRO).to_parquet(cache,index=False)
        extra=gpd.read_parquet(cache);extra['sampling_spacing_m']=5.0
        measured=gpd.GeoDataFrame(pd.concat([measured,extra],ignore_index=True).drop_duplicates('candidate_id'),crs=32618)
    pools={}
    for spacing in ([5,10,20] if five else [10,20]):
        for support in [True,False]:
            name=f'{"supported" if support else "scan"}_{spacing}m'
            pools[name]=score(physical_pool(measured,base,spacing,support),measured,models)
            print(name,len(pools[name]),flush=True)
    scored_base=score(base,measured,models)
    queues={}
    original=json.loads(baselinepath.read_text())
    for label,rank in [('original_v7','rank_v7'),('original_physical','rank_physical'),('original_v10_fallback','rank_v10')]:
        ids={f['properties']['candidate_id']:f['properties'][rank] for f in original['features']}
        queues[label]=base.assign(original_rank=base.candidate_id.map(ids)).sort_values(['original_rank','candidate_id']).reset_index(drop=True)
    for model in ['frozen_rf',*models]:
        queues['ranking_only_'+model]=scored_base.sort_values(['score_'+model,'candidate_id'],ascending=[False,True]).reset_index(drop=True)
    for name,pool in pools.items():
        for model in ['frozen_rf',*models]:
            queues[name+'_'+model]=spatial_order(pool,'score_'+model)
            if model=='frozen_rf' and name.startswith('scan'):
                # Fixed inspection-capacity screen; independent of inventory.
                queues[name+'_screen750_'+model]=queues[name+'_'+model].head(750).copy()
            if model=='frozen_rf':
                for separation in [40,80]:
                    queues[name+f'_spread{separation}_'+model]=spatial_order(pool,'score_'+model,separation)
    # Seal the full candidate populations and scores BEFORE loading inventory.
    for name,q in queues.items(): q.to_parquet(OUT/(name+'.parquet'),index=False)
    generation_seconds=time.monotonic()-start
    inventory_reader='/Users/Carli/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3'
    code='import pandas as pd,sys; print(pd.read_excel(sys.argv[1]).to_json(orient="records"))'
    records=pd.DataFrame(json.loads(subprocess.check_output([inventory_reader,'-c',code,str(workbook)])))
    # CRS corroborated against previous authoritative import by shared stable IDs.
    old=gpd.read_parquet(ROOT/'data/processed/nysdot/nysdot_small_culverts_r8_2026_07_14.geoparquet')
    shared=records.merge(old[['Small Culvert ID','x','y']],on='Small Culvert ID',suffixes=('','_old'))
    corroborated=int((np.hypot(shared.x-shared.x_old,shared.y-shared.y_old)<.01).sum())
    if corroborated<100: raise ValueError('Insufficient source CRS corroboration')
    rec=records.loc[records.Route.eq('US209') & records.County.eq('ULSTER')].sort_values('Small Culvert ID').copy()
    truth=gpd.GeoDataFrame(rec,geometry=gpd.points_from_xy(rec.x,rec.y),crs=26918).to_crs(32618).reset_index(drop=True)
    truth['inventory_id']=truth['Small Culvert ID'].astype(int).astype(str)
    truth[['inventory_id','geometry']].to_parquet(OUT/'diagnostic_inventory.parquet',index=False)
    rows=[];pairs=[]
    for name,q in queues.items():
        r,p=evaluate(name,q,truth);rows+=r;pairs+=p
    metrics=pd.DataFrame(rows);metrics.to_csv(OUT/'metrics.csv',index=False)
    pd.DataFrame(pairs).to_csv(OUT/'matching_evidence.csv',index=False)
    # Prefer retrieval at 250, then smaller populations among >=30-match experiments.
    summary=metrics[metrics.tolerance_m.eq(20)].pivot_table(index='experiment',columns='budget',values='matches')
    eligible=[]
    for name,q in queues.items():
        if not name.startswith(('supported','scan')):continue
        allmatch=int(metrics.loc[metrics.experiment.eq(name)&metrics.budget.eq(len(q))&metrics.tolerance_m.eq(20),'matches'].iloc[0])
        top=int(summary.loc[name,250]);eligible.append((allmatch>=30,top,-len(q),allmatch,name))
    best=sorted(eligible,reverse=True)[0][-1];q=queues[best]
    q.to_parquet(OUT/'selected_features.parquet',index=False)
    baseline_pairs=match_one_to_one(queues['original_physical'],np.c_[truth.geometry.x,truth.geometry.y],20)
    matched=set(baseline_pairs.real_row)
    roads=gpd.read_file(ROOT/'web/data/route209/roads.geojson').to_crs(32618).geometry.union_all()
    btree=cKDTree(np.c_[base.geometry.x,base.geometry.y]);ptree=cKDTree(np.c_[measured.geometry.x,measured.geometry.y])
    diagnostics=[]
    for i,t in truth.iterrows():
        distance,nearest=btree.query([t.geometry.x,t.geometry.y]);probe_distance,_=ptree.query([t.geometry.x,t.geometry.y])
        road_distance=t.geometry.distance(roads)
        cause='matched_baseline' if i in matched else 'outside_route_centerline_corridor' if road_distance>20 else 'probe_admission_or_consolidation_gap' if probe_distance<=20 else 'sampling_or_coverage_gap'
        diagnostics.append(dict(inventory_id=t.inventory_id,baseline_matched=i in matched,nearest_baseline_m=distance,baseline_20_to_50m=20<distance<=50,road_distance_m=road_distance,nearest_measured_probe_m=probe_distance,root_cause=cause,inlet_outlet_position='not established from available record',centerline_misalignment='unverified; road distance alone cannot establish misalignment',nearest_candidate_id=base.iloc[nearest].candidate_id,notes=str(t.get('2026 Inventory Comments',''))))
    pd.DataFrame(diagnostics).to_csv(OUT/'inventory_diagnostics_42.csv',index=False)
    pd.DataFrame(diagnostics).loc[lambda d:~d.baseline_matched].to_csv(OUT/'misses_18.csv',index=False)
    oldprops={f['properties']['candidate_id']:f['properties'] for f in original['features']}
    features=[];wgs=q.to_crs(4326)
    chosen_model=next(m for m in ['frozen_rf','verified_rf','verified_hgb'] if best.endswith(m))
    for j,r in q.reset_index(drop=True).iterrows():
        props=dict(oldprops.get(r.candidate_id,{}));props.update(site_id=public_id(r.candidate_id),candidate_id=str(r.candidate_id),rank_experimental=j+1,score_experimental=float(r['score_'+chosen_model]),source='physical_supported_probe' if best.startswith('supported') else 'corridor_search_anchor',experimental=True,imagery_usable=False,terrain={c:None if pd.isna(r.get(c)) else float(r[c]) for c in cols})
        features.append(dict(type='Feature',geometry=dict(type='Point',coordinates=[wgs.geometry.iloc[j].x,wgs.geometry.iloc[j].y]),properties=props))
    metadata={**original['metadata'],'candidate_count':len(q),'experiment':best,'inventory_used_for_generation':False,'retrospective_selection':True,'generation_seconds':generation_seconds}
    (OUT/'experimental.geojson').write_text(json.dumps(dict(type='FeatureCollection',metadata=metadata,features=features),allow_nan=False))
    for p,h in protected.items(): assert seal(ROOT/p)==h,p
    result=dict(selected=best,generation_seconds=generation_seconds,crs_corroborated_records=corroborated,training_labels=len(dev),training_positive=int(dev.label.eq(1).sum()),training_negative=int(dev.label.eq(0).sum()),protected_hashes=protected,source_inventory_sha256=seal(workbook),independent_validation=False,imagery_pairs=0)
    result['runner_sha256']=seal(Path(__file__))
    result['candidate_hashes']={name:seal(OUT/(name+'.parquet')) for name in queues}
    (OUT/'run.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)
    print(metrics.loc[metrics.experiment.isin(['original_physical','original_v7',best])&metrics.tolerance_m.eq(20)].to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inventory',type=Path,required=True);p.add_argument('--five-metre',action='store_true');a=p.parse_args();run(a.inventory,a.five_metre)
