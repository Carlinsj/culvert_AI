import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {execFileSync} from "node:child_process";
import {readFile,writeFile} from "node:fs/promises";
import {agreement,csvRows} from "../web/route209-core.js";

const folder="reports/experiments/route209_top250_ranking/";
const run=JSON.parse(await readFile(folder+"run.json","utf8"));
for(const [file,hash] of Object.entries(run.protected_hashes))
  assert.equal(createHash("sha256").update(await readFile(file)).digest("hex"),hash,file);
const truth=JSON.parse(execFileSync("scripts/python.sh",["-c","import geopandas as g;print(g.read_parquet('reports/experiments/route209_accuracy_improvement/diagnostic_inventory.parquet').to_crs(4326).to_json())"],{encoding:"utf8"})).features;
const q=JSON.parse(await readFile(folder+"predictions.geojson","utf8")).features;
const old=JSON.parse(await readFile("reports/experiments/route209_precision_optimization/predictions.geojson","utf8")).features;
const ids=xs=>xs.map(x=>x.properties.candidate_id);
if(run.exported.startsWith("tier_")){
  assert.deepEqual(new Set(ids(q.slice(0,250))),new Set(ids(old.slice(0,250))));
  assert.deepEqual(ids(q.slice(250)),ids(old.slice(250)));
  const coords=new Map(old.map(x=>[x.properties.candidate_id,x.geometry.coordinates]));
  for(const x of q)assert.deepEqual(x.geometry.coordinates,coords.get(x.properties.candidate_id));
}
const [columns,...lines]=csvRows(await readFile(folder+"ranking_metrics.csv","utf8"));
const results=[];
for(const line of lines){
  const r=Object.fromEntries(columns.map((column,index)=>[column,line[index]]));
  if(r.route!=="US209"||r.variant!==run.exported)continue;
  const n=r.budget==="all"?q.length:Number(r.budget);
  const v=agreement(q.slice(0,n),truth,Number(r.tolerance_m));
  assert.equal(v.matched,Number(r.matches),`${r.budget} @ ${r.tolerance_m}`);
  results.push({budget:r.budget,tolerance_m:Number(r.tolerance_m),matches:v.matched});
}
assert.equal(results.length,18);
await writeFile(folder+"geographic_verification.json",JSON.stringify({variant:run.exported,matcher:"unchanged agreement()",results},null,2));
console.log("Verified all 18 budget/tolerance counts and protected hashes.");
