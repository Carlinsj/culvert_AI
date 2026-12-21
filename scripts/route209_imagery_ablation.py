"""Reuse authorized acquired originals; never refresh the frozen baseline."""
from scripts.improve_route209 import ROOT, OUT, evaluate
import geopandas as gpd
import pandas as pd
import json
from threadpoolctl import threadpool_limits
threadpool_limits(limits=2)
from scripts.predict_aerial_classifier_v10 import acquire_contexts
from culvert_ai.aerial_classifier import predict, extract_features

sites=gpd.read_parquet(ROOT/'data/route209/scored.parquet').sort_values('rank_physical').head(25)
roads=gpd.read_parquet(ROOT/'data/route209/roads.parquet')
manifest=acquire_contexts(sites,roads,OUT/'imagery',False)
result=predict(sites,manifest,ROOT/'reports/experiments/aerial_culvert_classifier_v10/checkpoint.joblib')
result.to_parquet(OUT/'image_assisted_baseline.parquet',index=False)
descriptors,audit=extract_features(result,manifest)
descriptors.to_parquet(OUT/'imagery/descriptors.parquet',index=False)
audit.to_csv(OUT/'imagery/audit.csv',index=False)
rows,pairs=evaluate('v10_actual_imagery',result,gpd.read_parquet(OUT/'diagnostic_inventory.parquet'))
pd.DataFrame(rows).to_csv(OUT/'imagery_metrics.csv',index=False)
summary=dict(candidates=len(result),coverage_population='bounded first 25 compatible-RF candidates; not all 1046 or the 750 experimental candidates',usable_pairs=int(result.imagery_usable.sum()),whole_request_fallback=bool(result.ranking_fallback.any()),encoder='existing V10 deterministic spectral/spatial descriptors; not a pretrained neural encoder',pretrained_encoder_experiment='not implemented; no existing trusted pretrained encoder checkpoint in this pipeline',source='NYS 2025 orthoimagery, 0.1524 m nominal pixels; GeoTIFF CRS and patch bounds validated by existing acquisition pipeline',visual_alignment='georeferencing checks only; independent visual/ground control verification outstanding',inference_note='V10 ranking is scoped to these 25 candidates; no image scores mixed into the physical experiment')
(OUT/'imagery_results.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
