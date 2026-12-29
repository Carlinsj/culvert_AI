import {readFile,writeFile} from "node:fs/promises";
import {createHash} from "node:crypto";
import {execFileSync} from "node:child_process";
import assert from "node:assert/strict";
import {agreement,csvRows} from "../web/route209-core.js";

const dir="reports/experiments/route209_precision_optimization/";
const run=JSON.parse(await readFile(dir+"run.json","utf8"));
for(const [file,hash] of Object.entries(run.input_hashes))
  assert.equal(createHash("sha256").update(await readFile(file)).digest("hex"),hash,file);
const truth=JSON.parse(execFileSync("scripts/python.sh",["-c","import geopandas as g;print(g.read_parquet('reports/experiments/route209_accuracy_improvement/diagnostic_inventory.parquet').to_crs(4326).to_json())"],{encoding:"utf8"})).features;
const q=JSON.parse(await readFile(dir+"predictions.geojson","utf8")).features;
const old=JSON.parse(await readFile("reports/experiments/route209_ranking_optimization/predictions.geojson","utf8")).features;
const ids=new Set(q.map(f=>f.properties.candidate_id));
assert.equal(ids.size,q.length);
assert.ok(q.every((f,i)=>f.properties.rank_precision===i+1));
const oldFull=agreement(old,truth,20);
const newFull=agreement(q,truth,20);
const matchedIds=r=>new Set(r.pairs.map(([,i])=>truth[i].properties.inventory_id));
for(const id of matchedIds(oldFull))assert.ok(matchedIds(newFull).has(id),`Lost prior match ${id}`);
const [columns,...lines]=csvRows(await readFile(dir+"recall_vs_budget.csv","utf8"));
const results=[];
for(const row of lines){
  const r=Object.fromEntries(columns.map((c,i)=>[c,row[i]]));
  if(r.route!=="US209"||r.variant!==run.selected)continue;
  const budget=r.budget==="all"?q.length:Number(r.budget);
  const result=agreement(q.slice(0,budget),truth,Number(r.tolerance_m));
  assert.equal(result.matched,Number(r.matches),`${r.budget} at ${r.tolerance_m} m`);
  results.push({...r,matched_inventory_ids:[...matchedIds(result)]});
}
assert.equal(results.length,27);
await writeFile(dir+"geographic_verification.json",JSON.stringify({matcher:"unchanged agreement()",recommendations:q.length,full:newFull.matched,results},null,2));
console.log(`Verified ${q.length} recommendations, ${newFull.matched}/42 full; all 27 budget/tolerance cells and protected hashes agree.`);
