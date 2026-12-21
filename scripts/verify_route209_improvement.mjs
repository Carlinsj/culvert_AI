import {readFile,writeFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {agreement} from '../web/route209-core.js';
const root='reports/experiments/route209_accuracy_improvement/';
const run=JSON.parse(await readFile(root+'run.json','utf8'));
for(const [file,hash] of Object.entries(run.protected_hashes)) {
  if(createHash('sha256').update(await readFile(file)).digest('hex')!==hash)throw Error(`Protected input changed: ${file}`);
}
const truth=JSON.parse(execFileSync('scripts/python.sh',['-c',`import geopandas as g; print(g.read_parquet('${root}diagnostic_inventory.parquet').to_crs(4326).to_json())`],{encoding:'utf8'})).features;
const predictions=JSON.parse(await readFile(root+'experimental.geojson','utf8')).features;
const full=agreement(predictions,truth,20),top=agreement(predictions.slice(0,250),truth,20);
if(full.matched!==30||top.matched!==25)throw Error('Geographic one-to-one matcher disagrees');
const result={matcher:'unchanged web/route209-core.js agreement',tolerance_m:20,candidates:predictions.length,inventory:truth.length,full_matches:full.matched,top250_matches:top.matched,full_pairs:full.pairs.map(([i,j])=>({candidate_id:predictions[i].properties.candidate_id,inventory_id:truth[j].properties.inventory_id})),protected_inputs_unchanged:true};
await writeFile(root+'geographic_verification.json',JSON.stringify(result,null,2));
console.log('Verified 30/42 full, 25/42 top250 with unchanged geographic matcher; protected inputs unchanged.');
