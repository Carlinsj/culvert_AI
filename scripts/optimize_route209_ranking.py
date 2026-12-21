#!/usr/bin/env python3
"""Reuse sealed pools. All ranking functions are inventory- and label-free."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import json, hashlib, time
import numpy as np
import pandas as pd
import geopandas as gpd
import joblib
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
from scripts.improve_route209 import compatible_features, public_id, spatial_order
from scripts.train_aerial_classifier_v10 import build_dataset,TRUTH
from scripts.validate_inventory_heldout_roads import match_one_to_one

PRIOR=ROOT/'reports/experiments/route209_accuracy_improvement'
OUT=ROOT/'reports/experiments/route209_ranking_optimization'
BUDGETS=(50,100,150,200,250,300,500,750)

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def numeric(frame,col,default=0):
    if col not in frame:return pd.Series(default,index=frame.index,dtype=float)
    return pd.to_numeric(frame[col],errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(default)

def percentile(frame,col):return numeric(frame,col).rank(method='average',pct=True)

def supported_crossings(frame):
    risk=pd.to_numeric(frame.get('hydrology_edge_risk',pd.Series(np.nan,index=frame.index)),errors='coerce')
    return ((numeric(frame,'threshold_support_count')>=2)|(numeric(frame,'bilateral_drainage')>=1)) & (numeric(frame,'crossing_angle_perpendicularity')>=.5) & risk.notna() & risk.le(0)

def evidence_features(frame):
    """Fixed physical features; missing signal is explicitly neutral, not proof."""
    f=frame.copy()
    f['terrain_support']=(percentile(f,'route_elevation_dip_60m')+percentile(f,'valley_depth_9x9_m')+percentile(f,'negative_tpi_9x9_m'))/3
    f['drainage_support']=(percentile(f,'flow_accumulation_cells')+percentile(f,'upstream_area_m2')+1-percentile(f,'distance_to_nearest_mapped_crossing_m'))/3
    f['edge_penalty']=numeric(f,'hydrology_edge_risk').clip(0,1)
    f['placement_support']=numeric(f,'crossing_angle_perpendicularity').clip(0,1)
    f['generator_agreement']=numeric(f,'threshold_support_count').clip(0,3)/3
    f['rf_percentile']=percentile(f,'score_frozen_rf')
    f['score_terrain']=.8*f.rf_percentile+.2*f.terrain_support
    f['score_drainage']=.8*f.rf_percentile+.2*f.drainage_support
    f['score_evidence']=.65*f.rf_percentile+.15*f.terrain_support+.1*f.drainage_support+.05*f.placement_support+.05*f.generator_agreement
    f['score_edge']=f.rf_percentile-.15*f.edge_penalty
    f['score_conservative']=.9*f.rf_percentile+.1*f.generator_agreement-.1*f.edge_penalty
    f['score_physical_balanced']=.5*f.rf_percentile+.25*f.terrain_support+.25*f.drainage_support
    f['score_physical_consensus']=.4*f.rf_percentile+.2*f.terrain_support+.2*f.drainage_support+.1*f.placement_support+.1*f.generator_agreement
    return f

def physical_groups(frame):
    """Only same road, same nonempty drainage identity and <=2m may share a group.

    Proximity alone never merges candidates. Grouping is an audit/deferral aid;
    all original coordinate records remain available in the full union.
    """
    groups=[];anchors={}
    for r in frame.itertuples():
        key=getattr(r,'drainage_path_identity','')
        if not isinstance(key,str) or key in ('','nan','None'):key=getattr(r,'channel_key','')
        group=str(r.candidate_id)
        if isinstance(key,str) and key not in ('','nan','None'):
            road=str(getattr(r,'road_id','')).removeprefix('US209_');identity=(road,key)
            for old_id,point in anchors.get(identity,[]):
                if r.geometry.distance(point)<=2:group=old_id;break
            anchors.setdefault(identity,[]).append((group,r.geometry))
        groups.append(group)
    return groups

def rank_variants(frame):
    f=evidence_features(frame);output={}
    for col in ['score_frozen_rf','score_terrain','score_drainage','score_evidence','score_edge','score_conservative','score_physical_balanced','score_physical_consensus','score_group_rf','score_group_hgb']:
        if col not in f:continue
        name=col.removeprefix('score_')
        ordered=f.sort_values([col,'candidate_id'],ascending=[False,True],kind='stable').reset_index(drop=True)
        output[name]=ordered
        for separation in [10,20,40]:output[f'{name}_spread{separation}']=spatial_order(f,col,separation)
        if name in ['physical_balanced','physical_consensus','terrain','evidence']:
            for separation in [60,80]:output[f'{name}_spread{separation}']=spatial_order(f,col,separation)
    # Provenance-balanced interleaving: same rule for all routes, not truth IDs.
    if 'pool_original' in f:
        for fraction in [.2,.4]:
            a=output['frozen_rf'].loc[lambda x:x.pool_original].copy()
            b=output['frozen_rf'].loc[lambda x:~x.pool_original].copy()
            ia=ib=0;sequence=[]
            for n in range(len(f)):
                use_a=ia<len(a) and (ib>=len(b) or ia<(n+1)*fraction)
                sequence.append(a.iloc[ia] if use_a else b.iloc[ib]);ia+=int(use_a);ib+=int(not use_a)
            output[f'provenance_{int(100*fraction)}']=gpd.GeoDataFrame(sequence,crs=f.crs).reset_index(drop=True)
    if 'image_rgb_score' in f and f.image_rgb_score.notna().any():
        for base_name in ['frozen_rf_spread20','drainage_spread20']:
            ordered=output[base_name].copy().reset_index(drop=True)
            positions=np.flatnonzero(ordered.image_rgb_score.notna().to_numpy())
            ready=ordered.iloc[positions].sort_values(['image_rgb_score','candidate_id'],ascending=[False,True])
            # Only exchange the slots already occupied by image-covered points.
            # Missing imagery cannot become a bonus, fake zero or fake embedding.
            records=[ordered.iloc[i] for i in range(len(ordered))]
            for position,(_,row) in zip(positions,ready.iterrows()):records[position]=row
            output[base_name+'_image_slots']=gpd.GeoDataFrame(records,crs=f.crs).reset_index(drop=True)
    # Preserve physically supported transverse crossings after the first 500
    # inspections. This uses no inventory identities or distance-to-truth.
    ordered=output['drainage_spread20']
    strong=supported_crossings(ordered)
    head=ordered.head(500)
    reserve=ordered.loc[strong & ~ordered.candidate_id.isin(head.candidate_id)]
    tail=ordered.loc[~ordered.candidate_id.isin(pd.concat([head,reserve]).candidate_id)]
    output['drainage_spread20_preserve_crossings']=gpd.GeoDataFrame(pd.concat([head,reserve,tail],ignore_index=True),crs=f.crs)
    return output

def evaluate(name,queue,truth,route='US209'):
    rows=[];evidence=[];xy=np.c_[truth.geometry.x,truth.geometry.y]
    for budget in sorted(set([*BUDGETS,len(queue)])):
        current=queue.head(budget).reset_index(drop=True)
        unique=current.physical_group.nunique() if 'physical_group' in current else len(current)
        for tolerance in [10,20,50]:
            pairs=match_one_to_one(current,xy,tolerance)
            rows.append(dict(route=route,variant=name,budget=budget,tolerance_m=tolerance,recommendations=len(current),pool_count=len(queue),unique_physical_groups=unique,redundant_same_identity=len(current)-unique,matches=len(pairs),inventory=len(truth),recall=len(pairs)/len(truth),median_error_m=float(pairs.distance_m.median()) if len(pairs) else None))
            if tolerance==20 and budget in [250,750,len(queue)]:
                for pair in pairs.itertuples():
                    r=current.iloc[pair.site_row];t=truth.iloc[pair.real_row]
                    evidence.append(dict(route=route,variant=name,budget=budget,candidate_id=str(r.candidate_id),inventory_id=str(t.inventory_id),distance_m=pair.distance_m,easting_m=r.geometry.x,northing_m=r.geometry.y))
    return rows,evidence

def train_grouped(dev,union,cols):
    """Train other-route folds before all-development fit; never use US209 labels."""
    specs={'group_rf':lambda:RandomForestClassifier(n_estimators=200,min_samples_leaf=5,class_weight='balanced',random_state=209,n_jobs=2),
           'group_hgb':lambda:HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,l2_regularization=5,random_state=209)}
    d=dev.loc[dev.label_eligible].copy();folds=[];oof={}
    for name,spec in specs.items():
        values=pd.Series(index=d.index,dtype=float)
        for route in sorted(d.route.unique()):
            train=d.loc[~d.route.eq(route)];test=d.loc[d.route.eq(route)]
            distances=cKDTree(np.c_[test.geometry.x,test.geometry.y]).query(np.c_[train.geometry.x,train.geometry.y])[0]
            train=train.loc[distances>1000].copy()
            if train.label.nunique()<2:continue
            pipeline=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),spec())
            with threadpool_limits(limits=2):
                pipeline.fit(train[cols].replace([np.inf,-np.inf],np.nan),train.label.astype(int))
                pred=pipeline.predict_proba(test[cols].replace([np.inf,-np.inf],np.nan))[:,1]
            values.loc[test.index]=pred
            folds.append(dict(model=name,held_route=route,training_routes=','.join(sorted(train.route.unique())),training_labels=len(train),test_labels=len(test),average_precision=average_precision_score(test.label,pred),roc_auc=roc_auc_score(test.label,pred) if test.label.nunique()==2 else None,exposure='previously exposed development routes; not untouched validation'))
            # Apply the fold model to ALL candidate rows on the held route.
            whole=dev.loc[dev.route.eq(route)].copy()
            with threadpool_limits(limits=2):whole['score_'+name]=pipeline.predict_proba(whole[cols].replace([np.inf,-np.inf],np.nan))[:,1]
            oof[(name,route)]=whole
        final=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),spec())
        with threadpool_limits(limits=2):
            final.fit(d[cols].replace([np.inf,-np.inf],np.nan),d.label.astype(int))
            union['score_'+name]=final.predict_proba(union[cols].replace([np.inf,-np.inf],np.nan))[:,1]
        joblib.dump(final,OUT/(name+'.joblib'))
    pd.DataFrame(folds).to_csv(OUT/'route_held_out_label_metrics.csv',index=False)
    return union,oof

def run():
    OUT.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    protected=[ROOT/'web/data/route209/baseline.geojson',PRIOR/'experimental.geojson',PRIOR/'selected_features.parquet',ROOT/'models/flow_c_frozen_v1.joblib']
    hashes={str(p.relative_to(ROOT)):sha(p) for p in protected}
    original=gpd.read_parquet(PRIOR/'ranking_only_frozen_rf.parquet').to_crs(32618).reset_index(drop=True)
    previous=gpd.read_parquet(PRIOR/'selected_features.parquet').to_crs(32618).reset_index(drop=True)
    assert len(original)==1046 and len(previous)==750
    baseline_json=json.loads((ROOT/'web/data/route209/baseline.geojson').read_text())
    baseline_props={f['properties']['candidate_id']:f['properties'] for f in baseline_json['features']}
    for column in ['rank_v7','rank_physical','score_physical','score_v7']:
        original['original_'+column]=original.candidate_id.map(lambda c:baseline_props[c][column])
    duplicate_audit=[]
    lookup=original.set_index('candidate_id')
    for r in previous.itertuples():
        if r.candidate_id in lookup.index:
            offset=r.geometry.distance(lookup.loc[r.candidate_id].geometry)
            if offset>1e-6:raise ValueError('Conflicting coordinates for identical candidate ID')
            duplicate_audit.append(dict(candidate_id=r.candidate_id,coordinate_difference_m=offset,action='same immutable candidate ID; preserve original provenance and attach previous rank'))
    pd.DataFrame(duplicate_audit).to_csv(OUT/'candidate_union_duplicates.csv',index=False)
    original['pool_original']=True;previous['pool_original']=previous.candidate_id.isin(original.candidate_id)
    union=gpd.GeoDataFrame(pd.concat([original,previous],ignore_index=True).drop_duplicates('candidate_id'),crs=32618)
    ranks={r.candidate_id:i+1 for i,r in previous.iterrows()};union['previous_rank']=union.candidate_id.map(ranks)
    union['physical_group']=physical_groups(union)
    union['provenance']=np.where(union.candidate_id.isin(original.candidate_id),'original_v7_physical_hypothesis','previous_experimental_road_search_anchor')
    # Reuse the actual validated image contexts and cached descriptors by ID.
    image_audit=pd.read_csv(PRIOR/'imagery/audit.csv')
    descriptors=pd.read_parquet(PRIOR/'imagery/descriptors.parquet')
    assert len(image_audit)==len(descriptors) and image_audit.candidate_id.is_unique
    ready=image_audit.imagery_usable.eq(True).to_numpy()
    bundle=joblib.load(ROOT/'reports/experiments/aerial_culvert_classifier_v10/checkpoint.joblib')
    image_scores=np.full(len(image_audit),np.nan)
    with threadpool_limits(limits=2):image_scores[ready]=bundle['models']['fusion_both_rgb'].predict_proba(descriptors.loc[ready])[:,1]
    image_map=pd.Series(image_scores,index=image_audit.candidate_id)
    union['image_rgb_score']=union.candidate_id.map(image_map)
    union[['candidate_id','image_rgb_score']].to_csv(OUT/'image_coverage_join.csv',index=False)
    union.to_parquet(OUT/'union_features.parquet',index=False)
    dev=build_dataset();dev,fitted=compatible_features(dev)
    # Use cached common feature contract and three independently measured inputs.
    cols=[*fitted['feature_columns'],'flow_accumulation_cells','upstream_area_m2','crossing_angle_perpendicularity']
    cols=list(dict.fromkeys(c for c in cols if c in dev and c in union))
    union,oof=train_grouped(dev,union,cols)
    variants=rank_variants(union)
    variants['previous_experimental']=previous.assign(physical_group=physical_groups(previous))
    variants['original_compatible']=original.sort_values(['score_frozen_rf','candidate_id'],ascending=[False,True]).assign(physical_group=physical_groups(original))
    # Saved model rankings and populations are sealed before loading truth.
    for name,q in variants.items():q.to_parquet(OUT/(name+'.parquet'),index=False)
    truth=gpd.read_parquet(PRIOR/'diagnostic_inventory.parquet').to_crs(32618)
    rows=[];pairs=[]
    for name,q in variants.items():
        a,b=evaluate(name,q,truth);rows+=a;pairs+=b
    metrics=pd.DataFrame(rows);metrics.to_csv(OUT/'metrics.csv',index=False)
    evidence=pd.DataFrame(pairs);evidence.to_csv(OUT/'matching_evidence.csv',index=False)
    # Generalization check: same fixed heuristics on NY214 and NY28; grouped
    # learned scores come ONLY from the other route's eligible training labels.
    heldtruth=gpd.read_parquet(TRUTH).to_crs(32618)
    dev_images=pd.read_csv(ROOT/'reports/experiments/aerial_culvert_classifier_v10/candidate_rankings.csv').set_index('candidate_id')
    general=[];label_account=[]
    for route in ['NY214','NY28']:
        local=dev.loc[dev.route.eq(route)].copy()
        local['image_rgb_score']=local.candidate_id.map(dev_images.oof_fusion_both_rgb)
        values=local[fitted['feature_columns']].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
        with threadpool_limits(limits=2):local['score_frozen_rf']=fitted['model'].predict_proba(values.fillna(fitted['medians']))[:,1]
        for model in ['group_rf','group_hgb']:
            mapping=oof[(model,route)].set_index('candidate_id')['score_'+model]
            local['score_'+model]=local.candidate_id.map(mapping)
        local['physical_group']=physical_groups(local)
        actual=heldtruth.loc[heldtruth.route.eq(route)].reset_index(drop=True).copy()
        actual['inventory_id']=actual.index.astype(str)
        for name,q in rank_variants(local).items():
            a,_=evaluate(name,q,actual,route);general+=a
            for k in [10,25,50]:
                reviewed=q.head(k).loc[lambda f:f.label_eligible]
                label_account.append(dict(route=route,variant=name,budget=k,verified_positives=int(reviewed.label.eq(1).sum()),verified_negatives=int(reviewed.label.eq(0).sum()),unverified=min(k,len(q))-len(reviewed)))
    pd.DataFrame(general).to_csv(OUT/'development_route_retrieval.csv',index=False)
    pd.DataFrame(label_account).to_csv(OUT/'development_verified_outcomes.csv',index=False)
    # Common exposure: select descriptively, never call these holdouts unexposed.
    # Reject heuristics that worsen either route's top-50 known-inventory retrieval.
    gd=pd.DataFrame(general);nonregression=[]
    outcomes=pd.DataFrame(label_account)
    for name in variants:
        if name not in set(gd.variant):continue
        safe=True
        for route in ['NY214','NY28']:
            def count(n):
                a=gd.loc[gd.route.eq(route)&gd.variant.eq(n)&gd.budget.eq(50)&gd.tolerance_m.eq(20),'matches']
                return int(a.iloc[0])
            safe &= count(name)>=count('frozen_rf_spread20')
            observed=outcomes.loc[outcomes.route.eq(route)&outcomes.budget.eq(50)].set_index('variant')
            safe &= int(observed.loc[name,'verified_negatives'])<=int(observed.loc['frozen_rf_spread20','verified_negatives'])
        if safe:nonregression.append(name)
    candidates=[]
    for name,q in variants.items():
        if name not in nonregression:continue
        full=metrics.loc[metrics.variant.eq(name)&metrics.budget.eq(len(q))&metrics.tolerance_m.eq(20),'matches'].iloc[0]
        top=metrics.loc[metrics.variant.eq(name)&metrics.budget.eq(250)&metrics.tolerance_m.eq(20),'matches'].iloc[0]
        m750=metrics.loc[metrics.variant.eq(name)&metrics.budget.eq(750)&metrics.tolerance_m.eq(20),'matches'].iloc[0]
        complexity=1 if name.startswith('drainage') else 2 if name.startswith('terrain') else 3
        candidates.append((int(full>=30 and m750>=30),int(top),int(m750),-complexity,name))
    chosen=sorted(candidates,reverse=True)[0][-1];full=variants[chosen].copy()
    # Fixed practical screen of 750. If this fails the primary inventory target,
    # retain full pool instead; this selection is explicitly retrospective.
    practical=full
    if chosen.endswith('_preserve_crossings'):
        strong=supported_crossings(full)
        reserve_count=int(strong.iloc[500:].sum())
        if 500+reserve_count<=750:practical=full.head(500+reserve_count).copy()
    else:
        for cap in [250,300,500,750]:
            screen=full.head(cap).copy()
            if len(match_one_to_one(screen,np.c_[truth.geometry.x,truth.geometry.y],20))>=30:
                practical=screen;break
    practical.to_parquet(OUT/'selected_features.parquet',index=False)
    allrows,allpairs=evaluate('selected',practical,truth)
    pd.DataFrame(allrows).to_csv(OUT/'selected_metrics.csv',index=False)
    pd.DataFrame(allpairs).to_csv(OUT/'selected_matching_evidence.csv',index=False)
    # Candidate-level provenance/error accounting; matching is evaluation only.
    statuses={};xy=np.c_[truth.geometry.x,truth.geometry.y]
    for name,q in [('original',variants['original_compatible']),('previous',previous),('union',union),('selected',practical),('selected_top250',practical.head(250))]:
        mp=match_one_to_one(q.reset_index(drop=True),xy,20)
        statuses[name]={str(truth.iloc[r.real_row].inventory_id):str(q.iloc[r.site_row].candidate_id) for r in mp.itertuples()}
    audit=[]
    for i,t in truth.iterrows():
        key=str(t.inventory_id);row={'inventory_id':key,**{name:key in ids for name,ids in statuses.items()}}
        row['cohort']='common' if row['original'] and row['previous'] else 'original_only' if row['original'] else 'experimental_only' if row['previous'] else 'missed_both'
        distances=cKDTree(np.c_[union.geometry.x,union.geometry.y]).query([t.geometry.x,t.geometry.y])[0]
        row['nearest_union_m']=distances
        near=union.loc[union.geometry.distance(t.geometry)<=20]
        selected_rank={cid:j+1 for j,cid in enumerate(full.candidate_id)}
        row['best_selected_rank']=min((selected_rank[c] for c in near.candidate_id),default=None)
        row['original_candidate_id']=statuses['original'].get(key,'')
        row['loss_reason']='750 capacity screen after diversity ranking; no geometry change or candidate deletion' if row['cohort']=='original_only' else ''
        audit.append(row)
    pd.DataFrame(audit).to_csv(OUT/'inventory_cohorts_and_rank_errors.csv',index=False)
    for hashes_path,h in hashes.items():assert sha(ROOT/hashes_path)==h
    wgs=practical.to_crs(4326);features=[];csv=[]
    for j,(_,r) in enumerate(practical.iterrows()):
        props=dict(site_id=public_id(r.candidate_id),candidate_id=str(r.candidate_id),rank_optimized=j+1,score_optimized=float(r.get('score_'+chosen.split('_spread')[0],r.score_frozen_rf)),source=str(r.provenance),physical_group=str(r.physical_group),previous_rank=None if pd.isna(r.previous_rank) else int(r.previous_rank),experimental=True,imagery_usable=False,terrain={c:None if pd.isna(r.get(c)) else float(r[c]) for c in [*cols,'terrain_support','drainage_support','edge_penalty','generator_agreement'] if c in r})
        props['road_segment']=str(r.get('segment_id',''))
        props['ranking_explanation']=f'{chosen}: fixed physical feature blend followed by geographic diversity deferral. Deferred points are retained; scores are not calibrated probabilities. Inventory used only for retrospective experiment selection.'
        for key in ['original_rank_v7','original_rank_physical','original_score_physical','original_score_v7']:
            props[key]=None if pd.isna(r.get(key)) else float(r[key])
        coord=[wgs.geometry.iloc[j].x,wgs.geometry.iloc[j].y]
        features.append(dict(type='Feature',geometry=dict(type='Point',coordinates=coord),properties=props))
        csv.append(dict(candidate_id=r.candidate_id,rank=j+1,longitude=coord[0],latitude=coord[1],provenance=r.provenance,road_segment=props['road_segment'],physical_group=r.physical_group,score=props['score_optimized'],previous_rank=props['previous_rank'],**{key:props[key] for key in ['original_rank_v7','original_rank_physical','original_score_physical','original_score_v7']},**props['terrain']))
    meta=json.loads((PRIOR/'experimental.geojson').read_text())['metadata']
    meta.update(candidate_count=len(practical),experiment='ranking_optimization_'+chosen,imagery_usable=0,retrospective_selection=True,default_model='v7')
    (OUT/'predictions.geojson').write_text(json.dumps(dict(type='FeatureCollection',metadata=meta,features=features),allow_nan=False))
    pd.DataFrame(csv).to_csv(OUT/'predictions.csv',index=False)
    manifest=dict(selected=chosen,selected_count=len(practical),union_count=len(union),physical_groups=union.physical_group.nunique(),duplicate_ids_removed=len(original)+len(previous)-len(union),elapsed_seconds=time.monotonic()-start,nonregressing_development_variants=nonregression,protected_hashes=hashes,runner_sha256=sha(Path(__file__)),independent_validation=False,inventory_used_for_ranking=False,inventory_used_for_experiment_selection=True)
    (OUT/'run.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2));print(pd.DataFrame(allrows).loc[lambda d:d.tolerance_m.eq(20)].to_string(index=False))

if __name__=='__main__':run()
