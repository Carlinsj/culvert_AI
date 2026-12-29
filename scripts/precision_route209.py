"""Evaluate fixed evidence filters against saved Route 209 candidates."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import json
import os
import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from scripts.optimize_route209_ranking import (
    OUT as PRIOR, PRIOR as INITIAL, build_dataset, TRUTH, compatible_features,
    evidence_features, numeric, supported_crossings, physical_groups,
    spatial_order, public_id, match_one_to_one, sha,
)
from culvert_ai.route209_learning import latest_reviews

OUT = ROOT / 'reports/experiments/route209_precision_optimization'
BUDGETS = (50, 100, 150, 200, 250, 300, 400, 500)
SPEC = {
    'filtered_order': ('isolated_anchor', 'saved', 0, None),
    'filtered_rf': ('isolated_anchor', 'frozen_rf', 0, None),
    'filtered_drainage': ('isolated_anchor', 'drainage', 20, None),
    'screen400': ('isolated_anchor', 'saved', 0, 400),
    'screen500': ('isolated_anchor', 'saved', 0, 500),
    'precision_reserve': ('isolated_anchor', 'saved', 0, 'reserve'),
    'filtered_evidence': ('isolated_anchor', 'evidence', 20, None),
    'diverse_rf': ('none', 'frozen_rf', 20, None),
    'diverse_evidence': ('none', 'evidence', 20, None),
    'filtered_consensus': ('isolated_anchor', 'consensus', 20, None),
    'filtered_group_rf': ('isolated_anchor', 'group_rf', 20, None),
    'filtered_group_hgb': ('isolated_anchor', 'group_hgb', 20, None),
    'fixed500': ('none', 'saved', 0, 500),
    'fixed400': ('none', 'saved', 0, 400),
    'fixed300': ('none', 'saved', 0, 300),
    'corroborated_reserve': ('tail_corroboration', 'saved', 0, None),
    'near_supported_anchor': ('overlapping_anchor', 'saved', 0, None),
    'near_anchor_and_reserve': ('overlap_and_tail', 'saved', 0, None),
    'near_anchor_early_rf': ('overlapping_anchor', 'early_frozen_rf', 0, None),
    'near_anchor_early_evidence': ('overlapping_anchor', 'early_evidence', 0, None),
    'near_anchor_early_prior': ('overlapping_anchor', 'early_prior750', 0, None),
    'near_anchor_independent_reserve': ('overlap_and_independent_tail', 'saved', 0, None),
}

def measurements(frame, name):
    return pd.to_numeric(frame.get(name, pd.Series(np.nan, index=frame.index)), errors='coerce')

def quality(frame):
    f = frame.copy().reset_index(drop=True)
    anchor = f.get('provenance', pd.Series('', index=f.index)).eq('previous_experimental_road_search_anchor')
    strong = supported_crossings(f) | f.get('candidate_source', pd.Series('', index=f.index)).eq('explicit_water_road_intersection')
    f['supported_crossing'] = strong
    f['search_anchor'] = anchor
    flow = measurements(f, 'flow_accumulation_cells')
    dip = measurements(f, 'route_elevation_dip_60m')
    crossing = measurements(f, 'distance_to_nearest_mapped_crossing_m')
    valley = measurements(f, 'valley_depth_9x9_m')
    edge = measurements(f, 'hydrology_edge_risk')
    road = measurements(f, 'distance_to_nearest_road_m')
    # An isolated one-cell DEM signal is weak only when other measured cues
    # also fail to corroborate it. No minimum catchment-size requirement.
    weak = anchor & ~strong & flow.le(1) & dip.le(0) & valley.le(0) & crossing.gt(20)
    f['weak_isolated_anchor'] = weak
    # A nearby site is not a duplicate. Treat a road sample as a review
    # alternative only if it provides no distinct hydrology or profile cue.
    f['overlapping_anchor'] = False
    f['nearby_supported_id'] = pd.Series(pd.NA, index=f.index, dtype='string')
    f['nearby_supported_distance_m'] = np.nan
    for _, local in f.groupby(['road_id','road_part_index']):
        reference = local.loc[local.supported_crossing]
        probes = local.loc[local.search_anchor & ~local.supported_crossing]
        if not len(reference) or not len(probes):continue
        distances, index = cKDTree(np.c_[reference.geometry.x,reference.geometry.y]).query(np.c_[probes.geometry.x,probes.geometry.y])
        f.loc[probes.index,'nearby_supported_id'] = reference.iloc[index].candidate_id.to_numpy()
        f.loc[probes.index,'nearby_supported_distance_m'] = distances
        f.loc[probes.index,'overlapping_anchor'] = (distances<=10) & flow.loc[probes.index].le(1) & dip.loc[probes.index].le(0) & valley.loc[probes.index].le(0)
    # Nested flow thresholds count as one evidence family; the reserve
    # needs a second cue or particularly clear transverse placement.
    f['reserve_corroboration'] = strong & (
        measurements(f,'bilateral_drainage').ge(1) |
        measurements(f,'crossing_angle_perpendicularity').ge(np.sqrt(3)/2) |
        (crossing.le(20) & dip.gt(0)) |
        f.get('candidate_source',pd.Series('',index=f.index)).eq('explicit_water_road_intersection'))
    f['geometry_flag'] = road.isna() | road.gt(10)
    f['edge_flag'] = edge.isna() | edge.gt(0)
    f['quality'] = np.select(
        [strong, f.geometry_flag | f.edge_flag, weak, dip.gt(0) & ~strong],
        ['supported crossing', 'check DEM or road placement', 'isolated search anchor without corroboration', 'profile depression; crossing unconfirmed'],
        default='unverified physical hypothesis',
    )
    # Group outputs follow the input ordering rather than the identity sort.
    ordered = f.sort_values('candidate_id')
    f['physical_group'] = f.candidate_id.map(dict(zip(ordered.candidate_id, physical_groups(ordered))))
    return f

def variant(frame, spec):
    mode, ranking, spread, cap = spec
    f = frame.copy()
    audit = pd.Series('retained', index=f.index)
    if mode == 'isolated_anchor':
        audit.loc[f.weak_isolated_anchor] = 'isolated anchor: sampled flow <=1, no profile dip or valley, mapped crossing >20 m'
    if mode in ('overlapping_anchor','overlap_and_tail','overlap_and_independent_tail'):
        audit.loc[f.overlapping_anchor] = 'deferred: same-road supported crossing within 10 m and no distinct flow, dip or valley cue'
    if mode in ('tail_corroboration','overlap_and_tail'):
        tail = f.index[500:]
        replace = tail[audit.loc[tail].eq('retained') & ~f.loc[tail,'reserve_corroboration']]
        audit.loc[replace] = 'deferred reserve: lacks bilateral, strongly transverse, or mapped crossing corroboration'
    if mode == 'overlap_and_independent_tail':
        independent = f.supported_crossing & (
            measurements(f,'bilateral_drainage').ge(1) |
            (measurements(f,'distance_to_nearest_mapped_crossing_m').le(20) &
             measurements(f,'route_elevation_dip_60m').gt(0)) |
            f.candidate_source.eq('explicit_water_road_intersection'))
        tail = f.index[500:]
        replace = tail[audit.loc[tail].eq('retained') & ~independent.loc[tail]]
        audit.loc[replace] = 'deferred reserve: only one evidence family; no bilateral or mapped crossing corroboration'
    available = f.loc[audit.eq('retained')].copy()
    representative = {}
    ordered = available.sort_values(['supported_crossing', 'placement_support', 'score_frozen_rf', 'candidate_id'], ascending=[False, False, False, True])
    for _, group in ordered.groupby('physical_group', sort=False):
        for index in group.index[1:]:
            audit.loc[index] = 'same road and drainage identity within 2 m; stronger physical representative retained'
            representative[f.loc[index, 'candidate_id']] = group.iloc[0].candidate_id
    ready = f.loc[audit.eq('retained')].copy()
    if ranking.startswith('early_'):
        # Keep membership at 250 and above fixed. Reorder only the first
        # block so early budgets can improve without destabilizing coverage.
        head = ready.head(250)
        if ranking == 'early_prior750':
            # Blend prior and current inspection ranks on a common scale.
            head = head.assign(priority=.5*np.arange(1,len(head)+1)+.5*head.prior750_rank.fillna(750))
            head = head.sort_values(['priority','candidate_id'])
        else:
            head = head.sort_values(['score_'+ranking.removeprefix('early_'),'candidate_id'],ascending=[False,True])
        ready = gpd.GeoDataFrame(pd.concat([head,ready.iloc[250:]]),crs=f.crs)
    elif ranking != 'saved':
        col = 'score_' + ranking
        if spread:
            ready = spatial_order(ready, col, spread)
        else:
            ready = ready.sort_values([col, 'candidate_id'], ascending=[False, True])
    if cap is not None:
        if cap == 'reserve':
            # Follow the established 500 inspection budget, but keep all
            # independently supported crossings beyond it.
            keep = set(ready.head(500).candidate_id) | set(ready.loc[ready.supported_crossing, 'candidate_id'])
            trimmed = ready.loc[~ready.candidate_id.isin(keep)]
            ready = ready.loc[ready.candidate_id.isin(keep)]
        else:
            trimmed = ready.iloc[cap:]
            ready = ready.head(cap)
        audit.loc[f.candidate_id.isin(trimmed.candidate_id)] = 'deferred by inspection capacity; no physical absence inferred'
    return ready.reset_index(drop=True), audit, representative

def prepare(frame):
    f = quality(evidence_features(frame))
    # No image credit or penalty for missing imagery. V7/RF scores are
    # correlated, so the consensus is a diagnostic ranking, not validation.
    v7 = measurements(f, 'existing_rf_score').rank(pct=True).fillna(.5)
    image = measurements(f, 'image_rgb_score').rank(pct=True)
    f['score_consensus'] = .85*f.score_evidence + .15*v7 + .05*(image.fillna(.5)-.5)
    return f

def outcomes(queue, reviews):
    ids = queue.candidate_id.map(public_id)
    labels = ids.map(reviews)
    pos, neg = int(labels.eq(1).sum()), int(labels.eq(0).sum())
    return pos, neg, len(queue)-pos-neg

def evaluation(name, queue, truth, reviews, route, rows, evidence):
    xy = np.c_[truth.geometry.x, truth.geometry.y]
    for budget in (*BUDGETS, 'all'):
        q = (queue if budget == 'all' else queue.head(budget)).reset_index(drop=True)
        pos, neg, unknown = outcomes(q, reviews)
        coords = np.c_[q.geometry.x, q.geometry.y]
        nearby = len(cKDTree(coords).query_pairs(20))
        for tol in (10,20,50):
            pairs = match_one_to_one(q, xy, tol)
            rows.append(dict(route=route,variant=name,budget=budget,tolerance_m=tol,
                recommendations=len(q),groups=q.physical_group.nunique(),nearby_pairs_20m=nearby,
                matches=len(pairs),inventory=len(truth),recall=len(pairs)/len(truth),
                verified_positive=pos,verified_negative=neg,unverified=unknown,
                road_segments=q.segment_id.nunique()))
            if tol==20 and budget in (250,'all'):
                for p in pairs.itertuples():
                    r=q.iloc[p.site_row]
                    evidence.append(dict(route=route,variant=name,budget=budget,candidate_id=r.candidate_id,
                        inventory_id=truth.iloc[p.real_row].inventory_id,distance_m=p.distance_m))

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    baseline = gpd.read_parquet(PRIOR/'selected_features.parquet')
    union = gpd.read_parquet(PRIOR/'union_features.parquet')
    saved = json.loads((PRIOR/'predictions.geojson').read_text())
    protected = [PRIOR/'selected_features.parquet', PRIOR/'union_features.parquet',
                 PRIOR/'predictions.geojson', INITIAL/'experimental.geojson',
                 ROOT/'web/data/route209/baseline.geojson', ROOT/'models/flow_c_frozen_v1.joblib']
    hashes = {str(p.relative_to(ROOT)):sha(p) for p in protected}
    for model in ('group_rf','group_hgb'):
        m = gpd.read_parquet(PRIOR/(model+'.parquet')).set_index('candidate_id')
        union['score_'+model] = union.candidate_id.map(m['score_'+model])
    f = prepare(union)
    prior750 = gpd.read_parquet(INITIAL/'selected_features.parquet')
    f['prior750_rank'] = f.candidate_id.map({c:i+1 for i,c in enumerate(prior750.candidate_id)})
    f['previous_rank'] = f.candidate_id.map({c:i+1 for i,c in enumerate(baseline.candidate_id)})
    base = f.set_index('candidate_id',drop=False).loc[baseline.candidate_id].reset_index(drop=True)
    guides = {name: variant(base,spec) for name,spec in SPEC.items()}
    # Preserve the current combined queue as the exact comparison. Test
    # original screened order and the complete saved union separately.
    queues = {'baseline629':base, 'union1705':spatial_order(f,'score_drainage',20), **{k:v[0] for k,v in guides.items()}}
    for name in ('filtered_drainage','filtered_evidence','filtered_consensus'):
        key='union_'+name
        spec=SPEC[name]
        guides[key]=variant(f,(*spec[:3],'reserve'))
        queues[key]=guides[key][0]

    # Freeze all rankings before the Route 209 inventory is opened.
    sealed = {k:q.candidate_id.tolist() for k,q in queues.items()}
    (OUT/'sealed_candidate_orders.json').write_text(json.dumps(sealed))
    dev, fitted = compatible_features(build_dataset())
    with threadpool_limits(limits=2):
        dev['score_frozen_rf']=fitted['model'].predict_proba(dev[fitted['feature_columns']].fillna(fitted['medians']))[:,1]
    image = pd.read_csv(ROOT/'reports/experiments/aerial_culvert_classifier_v10/candidate_rankings.csv').set_index('candidate_id')
    dev['image_rgb_score']=dev.candidate_id.map(image.oof_fusion_both_rgb)
    devtruth = gpd.read_parquet(TRUTH)
    rows=[];pairs=[]
    for route, frame in dev.groupby('route'):
        frame=prepare(frame)
        actual=devtruth.loc[devtruth.route.eq(route)].reset_index(drop=True).copy()
        actual['inventory_id']=actual.index.astype(str)
        labels={public_id(r.candidate_id):int(r.label) for r in frame.itertuples() if r.label_eligible}
        reference=spatial_order(frame,'score_drainage',20)
        evaluation('baseline629',reference,actual,labels,route,rows,pairs)
        for name,spec in SPEC.items():
            if spec[1] in ('group_rf','group_hgb'):continue # historical route-held scores reported separately
            if spec[1]=='early_prior750':
                reference=reference.assign(prior750_rank=reference.existing_rf_score.rank(ascending=False,method='min'))
            lookup=reference if spec[1]=='saved' or spec[1].startswith('early_') else frame
            evaluation(name,variant(lookup,spec)[0],actual,labels,route,rows,pairs)
        for name in ('filtered_drainage','filtered_evidence','filtered_consensus'):
            evaluation('union_'+name,variant(frame,(*SPEC[name][:3],'reserve'))[0],actual,labels,route,rows,pairs)
    down=pd.DataFrame(rows)
    d50=down.loc[down.budget.eq(50)&down.tolerance_m.eq(20)]
    ref=d50.loc[d50.variant.eq('baseline629')].set_index('route')
    passed=['baseline629']
    for name,group in d50.groupby('variant'):
        g=group.set_index('route')
        if name!='baseline629' and (g.matches>=ref.matches).all() and (g.verified_negative<=ref.verified_negative).all():
            passed.append(name)
    truth=gpd.read_parquet(INITIAL/'diagnostic_inventory.parquet')
    store=Path(os.environ.get('CULVERT_ROUTE209_LOCAL_DIR',ROOT/'data/route209/review-store'))
    events=latest_reviews([json.loads(p.read_text()) for p in sorted((store/'reviews').glob('*.json'))])
    field={r['site_id']:int(r['status']=='confirmed_culvert') for r in events
           if r['evidence_basis']=='field' and r['status'] in ('confirmed_culvert','no_culvert')}
    processed=gpd.read_file(ROOT/'data/processed/no_culvert_observations.gpkg').to_crs(4326)
    route209=processed.loc[processed.route.str.strip().str.lower().isin(['us hwy 209','us209','us 209','route 209'])]
    origin_invalid=route209.geometry.x.eq(0)&route209.geometry.y.eq(0)
    field_map=gpd.read_file(ROOT/'data/processed/field_observations.geojson').to_crs(f.crs)
    negatives=field_map.loc[field_map.status.eq('no_culvert')&field_map.geometry.notna()]
    distances=cKDTree(np.c_[f.geometry.x,f.geometry.y]).query(np.c_[negatives.geometry.x,negatives.geometry.y])[0]
    from staging.region8_review_service import summary as region8_summary
    region8=region8_summary()
    surveyed=pd.read_csv(ROOT/'reports/experiments/region8_data_readiness/available_surveyed_corridors.csv')
    evidence_summary=dict(local_review_events=len(events),local_field_decisions=len(field),
        processed_negative_records=len(processed),route209_tagged_negatives=len(route209),
        route209_invalid_origin_count=int(origin_invalid.sum()),legacy_map_negatives_within20m=int((distances<=20).sum()),
        legacy_map_negatives_matching_candidate_id=int(negatives.candidate_id.isin(set(f.candidate_id)|set(f.candidate_id.map(public_id))).sum()),
        region8_review_events=region8['review_events'],region8_human_verified_after_review=region8['newly_verified_after_human_review'],
        accepted_survey_routes=sorted(surveyed.route.unique().tolist()),
        route209_negative_rate_measurable=False)
    (OUT/'field_evidence_audit.json').write_text(json.dumps(evidence_summary,indent=2))
    for name,q in queues.items():evaluation(name,q,truth,field,'US209',rows,pairs)
    # Exact baseline-cohort retention, not just same total recall.
    evidence=pd.DataFrame(pairs)
    full=evidence.loc[evidence.route.eq('US209')&evidence.budget.eq('all')]
    baseline_matches=set(full.loc[full.variant.eq('baseline629'),'inventory_id'])
    metrics=pd.DataFrame(rows)
    pareto=[]
    for name,q in queues.items():
        matched=set(full.loc[full.variant.eq(name),'inventory_id'])
        m=metrics.loc[metrics.route.eq('US209')&metrics.variant.eq(name)&metrics.tolerance_m.eq(20)].set_index('budget')
        pareto.append(dict(variant=name,development_gate=name in passed,recommendations=len(q),
            removed_from_source_pool=len(f if name.startswith('union') else base)-len(q),
            full_matches=len(matched),top250=int(m.loc[250,'matches']),top50=int(m.loc[50,'matches']),top100=int(m.loc[100,'matches']),
            top200=int(m.loc[200,'matches']),lost_baseline=';'.join(sorted(baseline_matches-matched)),
            added=';'.join(sorted(matched-baseline_matches)),
            nearby_pairs=int(m.loc['all','nearby_pairs_20m']),groups=int(m.loc['all','groups']),
            field_negatives=int(m.loc['all','verified_negative']),unverified=int(m.loc['all','unverified']),
            road_segments=int(m.loc['all','road_segments'])))
    p=pd.DataFrame(pareto)
    # Nearby pairs are overlap proxies, not duplicate counts or verified FPs.
    objectives=np.c_[p.recommendations,-p.full_matches,-p.top250,p.nearby_pairs,p.field_negatives,-p.road_segments]
    p['pareto_frontier']=[not ((objectives<=row).all(axis=1)&(objectives<row).any(axis=1)).any() for row in objectives]
    p['same_identity_extra']=p.recommendations-p.groups
    ref209=p.loc[p.variant.eq('baseline629')].iloc[0]
    eligible=p.loc[p.development_gate & p.full_matches.ge(30) & p.top250.ge(26) &
        p.top50.ge(ref209.top50) & p.top100.ge(ref209.top100) & p.top200.ge(ref209.top200) &
        p.lost_baseline.eq('') & p.field_negatives.le(int(p.loc[p.variant.eq('baseline629'),'field_negatives'].iloc[0]))]
    selected=eligible.sort_values(['recommendations','nearby_pairs','top250','top100','top200','variant'],
        ascending=[True,True,False,False,False,True]).iloc[0].variant
    q=queues[selected]
    order_map={c:i+1 for i,c in enumerate(q.candidate_id)}
    for name,(source,audit,reps) in guides.items():
        origin=f if name.startswith('union') else base
        positions={c:i+1 for i,c in enumerate(source.candidate_id)}
        audit_frame=origin[['candidate_id','quality','physical_group','previous_rank']].copy()
        audit_frame['decision']=audit
        audit_frame['new_rank']=audit_frame.candidate_id.map(positions)
        audit_frame['representative_id']=audit_frame.candidate_id.map(reps)
        audit_frame.to_csv(OUT/(name+'_decisions.csv'),index=False)
    f['selected_rank']=f.candidate_id.map(order_map)
    f['field_label']=f.candidate_id.map(public_id).map(field)
    f['decision']=np.where(f.selected_rank.notna(),'retained','outside selected source pool')
    if selected in guides:
        audit_source=f if selected.startswith('union') else base
        decisions=dict(zip(audit_source.candidate_id,guides[selected][1]))
        f['decision']=f.candidate_id.map(decisions).fillna(f.decision)
    else:
        f.loc[f.previous_rank.notna(),'decision']='retained (fallback)'
    coordinates=f.to_crs(4326).geometry
    f['longitude']=coordinates.x;f['latitude']=coordinates.y
    # Compare match identities as well as counts. A maximum matching can
    # reassign a competing candidate; the union-only cohort is diagnostic.
    by_variant={name:set(group.inventory_id) for name,group in full.groupby('variant')}
    opportunity=[]
    for target in truth.itertuples():
        nearby=f.loc[f.geometry.distance(target.geometry).le(20)]
        matching=full.loc[full.inventory_id.eq(target.inventory_id)]
        selected_match=target.inventory_id in by_variant[selected]
        for row in nearby.itertuples():
            opportunity.append(dict(inventory_id=target.inventory_id,candidate_id=row.candidate_id,
                in_union_assignment=target.inventory_id in by_variant['union1705'],
                in_629_assignment=target.inventory_id in baseline_matches,
                in_precision_assignment=selected_match,within_20m_candidates=len(nearby),
                distance_m=row.geometry.distance(target.geometry),previous_rank=row.previous_rank,
                selected_rank=row.selected_rank,quality=row.quality,supported_crossing=row.supported_crossing,
                evidence_source=row.evidence_source,decision=row.decision,
                assigned_variants=';'.join(sorted(matching.loc[matching.candidate_id.eq(row.candidate_id),'variant']))))
        if nearby.empty:
            opportunity.append(dict(inventory_id=target.inventory_id,within_20m_candidates=0,
                in_union_assignment=False,in_629_assignment=False,in_precision_assignment=False))
    pd.DataFrame(opportunity).to_csv(OUT/'union_inventory_opportunities.csv',index=False)
    cols=['candidate_id','previous_rank','selected_rank','quality','physical_group','search_anchor',
        'weak_isolated_anchor','supported_crossing','geometry_flag','edge_flag','field_label','decision',
        'nearby_supported_id','nearby_supported_distance_m','overlapping_anchor','reserve_corroboration',
        'longitude','latitude','road_id','segment_id','road_chainage_m','provenance','evidence_source','candidate_source',
        'score_frozen_rf','existing_rf_score','score_evidence','image_rgb_score','hydrology_edge_risk',
        'distance_to_nearest_road_m','distance_to_nearest_mapped_crossing_m','flow_accumulation_cells',
        'upstream_area_m2','crossing_angle_perpendicularity','bilateral_drainage','threshold_support_count',
        'route_elevation_dip_60m','valley_depth_9x9_m','slope_degrees','local_profile_dip_20m']
    f.reindex(columns=cols).to_csv(OUT/'union_quality.csv',index=False)
    f.to_parquet(OUT/'union_features.parquet',index=False)
    q.to_parquet(OUT/'selected_features.parquet',index=False)
    metrics.to_csv(OUT/'recall_vs_budget.csv',index=False)
    evidence.to_csv(OUT/'matching_evidence.csv',index=False)
    p.to_csv(OUT/'pareto_comparison.csv',index=False)
    oldprops={x['properties']['candidate_id']:x['properties'] for x in saved['features']}
    features=[]; export=q.reindex(columns=cols).copy()
    coords=q.to_crs(4326).geometry
    export['longitude']=coords.x;export['latitude']=coords.y;export['rank_precision']=range(1,len(q)+1)
    export.to_csv(OUT/'predictions.csv',index=False)
    for rank,(r,point) in enumerate(zip(q.itertuples(),coords),1):
        props=dict(oldprops.get(r.candidate_id,{}))
        terrain={k:float(getattr(r,k)) for k in cols if hasattr(r,k) and isinstance(getattr(r,k),(int,float)) and np.isfinite(getattr(r,k)) and k!='field_label'}
        props.update(site_id=public_id(r.candidate_id),candidate_id=r.candidate_id,rank_precision=rank,
            score_precision=float(r.score_frozen_rf if selected=='filtered_rf' else r.score_drainage),
            quality=r.quality,source=r.provenance,physical_group=r.physical_group,
            ranking_explanation=('Retained from the combined queue; no qualifying competing supported crossing was found.' if selected=='near_anchor_and_reserve' else 'Retained by '+selected+'.'),
            terrain={**props.get('terrain',{}),**terrain})
        features.append(dict(type='Feature',geometry={'type':'Point','coordinates':[point.x,point.y]},properties=props))
    records=json.loads(p.fillna('').to_json(orient='records'))
    metadata={**saved['metadata'],'experiment':'precision-first-'+selected,'candidate_count':len(q),
        'comparison':[
            dict(label='Original compatible RF',recommendations=1046,full_matches=24,top250=15),
            dict(label='Previous experiment',recommendations=750,full_matches=30,top250=25),
            *[dict(label='Combined reranking' if r['variant']=='baseline629' else 'Precision-First',**r) for r in records if r['variant'] in ('baseline629',selected)]],
        'retrospective':True}
    (OUT/'candidate_audit.json').write_text(f[[col for col in cols if col!='field_label' and col in f]].to_json(orient='records'))
    (OUT/'predictions.geojson').write_text(json.dumps(dict(type='FeatureCollection',metadata=metadata,features=features),allow_nan=False))
    assert all(sha(ROOT/path)==digest for path,digest in hashes.items())
    (OUT/'run.json').write_text(json.dumps(dict(selected=selected,spec=SPEC,development_gate=passed,
        input_hashes=hashes,review_events=len(events),inventory_used_for_ranking=False,
        inventory_used_for_variant_selection=True,independent_validation=False),indent=2))
    print(p.to_string(index=False),flush=True)

if __name__=='__main__':
    main()
