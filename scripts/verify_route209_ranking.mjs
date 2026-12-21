import {readFile,writeFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {agreement,csvRows} from '../web/route209-core.js';
const folder='reports/experiments/route209_ranking_optimization/';
const run=JSON.parse(await readFile(folder+'run.json','utf8'));
for(const [file,hash] of Object.entries(run.protected_hashes))if(createHash('sha256').update(await readFile(file)).digest('hex')!==hash)throw Error(`Protected input changed: ${file}`);
const truth=JSON.parse(execFileSync('scripts/python.sh',['-c',"import geopandas as g;print(g.read_parquet('reports/experiments/route209_accuracy_improvement/diagnostic_inventory.parquet').to_crs(4326).to_json())"],{encoding:'utf8'})).features;
const q=JSON.parse(await readFile(folder+'predictions.geojson','utf8')).features;
const rows=[];
for(const budget of [50,100,150,200,250,300,500,750,q.length])for(const tolerance of [10,20,50]) {
  const current=q.slice(0,budget),matched=agreement(current,truth,tolerance);
  rows.push({budget,recommendations:current.length,tolerance_m:tolerance,matches:matched.matched,pairs:matched.pairs.map(([i,j])=>({candidate_id:current[i].properties.candidate_id,inventory_id:truth[j].properties.inventory_id}))});
}
const full=agreement(q,truth,20).matched,top=agreement(q.slice(0,250),truth,20).matched;
if(full<30||top<25||q.length>750)throw Error('Performance/capacity regression');
const [header,...expected]=csvRows(await readFile(folder+'selected_metrics.csv','utf8'));
for(const line of expected.filter(r=>r.length===header.length)) {
  const record=Object.fromEntries(header.map((key,i)=>[key,line[i]]));
  const actual=rows.find(r=>r.budget===Number(record.budget)&&r.tolerance_m===Number(record.tolerance_m));
  if(!actual||actual.matches!==Number(record.matches))throw Error(`Metric disagreement at ${record.budget}/${record.tolerance_m}`);
}
await writeFile(folder+'geographic_verification.json',JSON.stringify({matcher:'unchanged web/route209-core.js agreement',full,top250:top,count:q.length,protected_inputs_unchanged:true,rows},null,2));
console.log(`Verified unchanged geographic matcher: ${full}/42 full (${q.length} recommendations), ${top}/42 top250.`);
