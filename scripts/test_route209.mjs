import test from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, rm, readFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { Readable } from "node:stream";
import { latestReviews, validateReview, distanceToRoad, reviews, saveReview, fingerprint } from "../api/_lib/route209.js";
import handler from "../api/route209.js";
import { visibleSites, agreement, parseTeam, toCsv } from "../web/route209-core.js";

const point=(id,x=-74,y=42,rank=1)=>({type:"Feature",geometry:{type:"Point",coordinates:[x,y]},properties:{site_id:id,rank_v7:rank,rank_v10:rank,score_v7:.5}});
const base={metadata:{baseline_id:"test"},features:[point("a")]};
const roads={features:[{geometry:{type:"LineString",coordinates:[[-74,41.9],[-74,42.1]]}}]};
const payload={site_id:"a",status:"confirmed_culvert",reviewer:"Test fixture",notes:"Synthetic test only",evidence_basis:"field"};
test("local experimental reviews preserve coordinates without changing baseline or training uncertainty",async()=>{
  let experimental;try{experimental=JSON.parse(await readFile("reports/experiments/route209_accuracy_improvement/experimental.geojson","utf8"));}catch{return;}
  const baseline=JSON.parse(await readFile("web/data/route209/baseline.geojson","utf8"));
  const ids=new Set(baseline.features.map(f=>f.properties.site_id));
  const feature=experimental.features.find(f=>!ids.has(f.properties.site_id));assert.ok(feature);
  const dir=await mkdtemp(path.join(os.tmpdir(),"route209-experimental-test-")),old=process.env.CULVERT_ROUTE209_LOCAL_DIR;process.env.CULVERT_ROUTE209_LOCAL_DIR=dir;
  try{const result=await saveReview({...payload,site_id:feature.properties.site_id,status:"uncertain"});
    assert.equal(result.training_eligible,false);assert.equal(result.longitude,feature.geometry.coordinates[0]);assert.equal(result.latitude,feature.geometry.coordinates[1]);
    assert.equal((await reviews()).length,1);
    assert.equal(JSON.parse(await readFile("web/data/route209/baseline.geojson","utf8")).features.length,baseline.features.length);
  }finally{if(old)process.env.CULVERT_ROUTE209_LOCAL_DIR=old;else delete process.env.CULVERT_ROUTE209_LOCAL_DIR;await rm(dir,{recursive:true,force:true});}
});
test("reviews preserve exact prediction geometry and reject invalid decisions",()=>{
  const r=validateReview({...payload,longitude:0,latitude:0},base,roads);
  assert.equal(r.longitude,-74);assert.equal(r.latitude,42);assert.equal(r.training_eligible,true);
  assert.throws(()=>validateReview({...payload,status:"maybe"},base,roads));
  assert.throws(()=>validateReview({...payload,site_id:"invented"},base,roads));
  assert.throws(()=>validateReview({...payload,reviewer:""},base,roads));
});
test("imagery rejections and uncertainty are not verified negative labels",()=>{
  assert.equal(validateReview({...payload,status:"no_culvert",evidence_basis:"imagery"},base,roads).training_eligible,false);
  assert.equal(validateReview({...payload,status:"no_culvert"},base,roads).training_eligible,true);
  assert.equal(validateReview({...payload,status:"uncertain"},base,roads).training_eligible,false);
});
test("manual sites must be valid, on corridor and not duplicated",()=>{
  for(const latitude of [null,"",NaN,91])assert.throws(()=>validateReview({...payload,site_id:"",latitude,longitude:-74},base,roads));
  assert.throws(()=>validateReview({...payload,site_id:"",latitude:42,longitude:-73},base,roads));
  assert.throws(()=>validateReview({...payload,site_id:"",latitude:42,longitude:-74},base,roads),/already exists/);
  const r=validateReview({...payload,site_id:"",latitude:42.01,longitude:-74},base,roads);
  assert.match(r.site_id,/^manual_/);assert.equal(r.origin,"manual");assert.ok(distanceToRoad(-74,42.01,roads)<1);
});
test("revision to uncertain replaces the earlier label without losing event history",()=>{
  const first={...payload,event_id:"1",saved_at:"2026-01-01"},last={...first,event_id:"2",saved_at:"2026-01-02",status:"uncertain"};
  assert.deepEqual(latestReviews([last,first]),[last]);assert.notEqual(fingerprint([first]),fingerprint([last]));
});
test("budget and status filters preserve the sealed rank; manual sites remain separate",()=>{
  const features=[point("a",-74,42,1),point("b",-74,42,30)];
  assert.equal(visibleSites(features,[{site_id:"b",status:"confirmed_culvert"}],"v7",{},25,"confirmed_culvert").length,0);
  const manual={site_id:"manual",origin:"manual",longitude:-74,latitude:42,status:"confirmed_culvert"};
  const before=JSON.stringify(features);assert.equal(visibleSites(features,[manual],"v7",{},25,"all").length,2);assert.equal(JSON.stringify(features),before);
});
test("comparison uses maximum one-to-one matching, never duplicate proximity hits",()=>{
  const ours=[point("a",-74,42),point("b",-74.0001,42)],theirs=[point("t",-74,42)];
  assert.equal(agreement(ours,theirs).matched,1);
  const a=point("a",0,0),b=point("b",.0002,0),c=point("c",.0001,0),d=point("d",-.0001,0);
  assert.equal(agreement([a,b],[c,d],20).matched,2);
});
test("imports reject blank coordinates; CSV quoting and JSON coordinates are correct",()=>{
  assert.throws(()=>parseTeam("latitude,longitude\n,-74\n","team.csv"));
  assert.equal(parseTeam('latitude,longitude,notes\r\n42,-74,"a,b"\r\n',"team.csv").length,1);
  assert.throws(()=>parseTeam(JSON.stringify({type:"FeatureCollection",features:[{geometry:{type:"LineString",coordinates:[]}}]}),"x.geojson"));
  const f=point("=formula");f.properties.review_status="uncertain";const out=toCsv([f],"v7","baseline");
  assert.match(out,/'=formula/);assert.match(out,/uncertain/);assert.match(out,/baseline/);
  assert.deepEqual(parseTeam(out,"roundtrip.csv")[0].geometry.coordinates,[-74,42]);
});
test("parallel durable saves retain both reviewers and survive a fresh read",async()=>{
  const dir=await mkdtemp(path.join(os.tmpdir(),"route209-test-"));const old=process.env.CULVERT_ROUTE209_LOCAL_DIR;process.env.CULVERT_ROUTE209_LOCAL_DIR=dir;
  try{
    const real=JSON.parse(await readFile("web/data/route209/baseline.geojson","utf8"));
    await Promise.all(real.features.slice(0,2).map(f=>saveReview({...payload,site_id:f.properties.site_id})));
    assert.equal((await reviews()).length,2);
  }finally{if(old)process.env.CULVERT_ROUTE209_LOCAL_DIR=old;else delete process.env.CULVERT_ROUTE209_LOCAL_DIR;await rm(dir,{recursive:true,force:true});}
});
async function call(method,action,body,authorization){const req=Readable.from(body?[JSON.stringify(body)]:[]);req.method=method;req.url=`/api/route209?action=${action}`;req.headers={authorization};let result;await handler(req,{statusCode:200,setHeader(){},end(text){result={status:this.statusCode,body:JSON.parse(text)};}});return result;}
test("the qualifying priority rerank preserves existing review identities and stays local",async(t)=>{
  let artifact;
  try{artifact=JSON.parse(await readFile("reports/experiments/route209_top250_ranking/predictions.geojson","utf8"));}
  catch(error){if(error.code==="ENOENT"){t.skip("No generated ranking");return;}throw error;}
  const local=await call("GET","top250");
  assert.equal(local.status,artifact.metadata.promotion_eligible?200:404);
  if(local.status===200&&artifact.metadata.experiment.startsWith("priority-tier_")){
    const precision=await call("GET","precision");
    assert.deepEqual(new Set(local.body.features.map(x=>x.properties.site_id)),new Set(precision.body.features.map(x=>x.properties.site_id)));
  }
  const prior=process.env.VERCEL;
  try{process.env.VERCEL="1";assert.equal((await call("GET","top250")).status,404);}
  finally{if(prior===undefined)delete process.env.VERCEL;else process.env.VERCEL=prior;}
});
test("precision list and audit agree locally and are unavailable in deployed mode",async (t)=>{
  try{await readFile("reports/experiments/route209_precision_optimization/predictions.geojson","utf8");}
  catch(error){if(error.code==="ENOENT"){t.skip("Precision experiment has not been generated");return;}throw error;}
  const predictions=await call("GET","precision"),audit=await call("GET","precision-audit");
  assert.equal(predictions.status,200);assert.equal(audit.status,200);
  assert.equal(audit.body.length,1705);
  const queue=predictions.body.features.map(x=>x.properties.candidate_id);
  assert.deepEqual(audit.body.filter(x=>x.selected_rank).sort((a,b)=>a.selected_rank-b.selected_rank).map(x=>x.candidate_id),queue);
  assert.ok(audit.body.every(x=>!("field_label" in x)));
  const previous=process.env.VERCEL;
  try{process.env.VERCEL="1";assert.equal((await call("GET","precision")).status,404);assert.equal((await call("GET","precision-audit")).status,404);}
  finally{if(previous===undefined)delete process.env.VERCEL;else process.env.VERCEL=previous;}
});
test("optimized layer is local-only and preserves export identities",async()=>{
  let saved;try{saved=JSON.parse(await readFile("reports/experiments/route209_ranking_optimization/predictions.geojson","utf8"));}catch{return;}
  const local=await call("GET","optimized");assert.equal(local.status,200);assert.equal(local.body.features.length,saved.features.length);
  assert.equal(new Set(local.body.features.map(f=>f.properties.site_id)).size,saved.features.length);
  const prior=process.env.VERCEL;
  try{process.env.VERCEL="1";assert.equal((await call("GET","optimized")).status,404);}
  finally{if(prior===undefined)delete process.env.VERCEL;else process.env.VERCEL=prior;}
});
test("deployed writes require authentication and refuse volatile persistence",async()=>{
  const names=["VERCEL","CULVERT_FEEDBACK_WRITE_TOKEN","BLOB_READ_WRITE_TOKEN","VERCEL_OIDC_TOKEN","BLOB_STORE_ID"],saved=names.map(n=>process.env[n]);
  try{process.env.VERCEL="1";process.env.CULVERT_FEEDBACK_WRITE_TOKEN="fixture-secret";for(const n of names.slice(2))delete process.env[n];
    assert.equal((await call("POST","review",payload)).status,401);
    assert.equal((await call("GET","reviews")).status,401);
    assert.equal((await call("POST","review",payload,"Bearer fixture-secret")).status,503);
  }finally{names.forEach((n,i)=>saved[i]===undefined?delete process.env[n]:process.env[n]=saved[i]);}
});
test("API returns a compact state and saves pre-parsed Vercel bodies durably",async()=>{
  const dir=await mkdtemp(path.join(os.tmpdir(),"route209-api-")),old=process.env.CULVERT_ROUTE209_LOCAL_DIR;process.env.CULVERT_ROUTE209_LOCAL_DIR=dir;
  try{
    const state=await call("GET","state");assert.equal(state.status,200);assert.ok(state.body.baseline_url);assert.ok(!state.body.predictions);assert.ok(JSON.stringify(state.body).length<20000);
    const real=JSON.parse(await readFile("web/data/route209/baseline.geojson","utf8"));
    const req=Readable.from([]);req.method="POST";req.url="/api/route209?action=review";req.headers={};req.body={...payload,status:"uncertain",site_id:real.features[0].properties.site_id};
    let result;await handler(req,{statusCode:200,setHeader(){},end(text){result={status:this.statusCode,body:JSON.parse(text)};}});
    assert.equal(result.status,201);assert.equal(result.body.persisted,true);assert.equal(result.body.retraining.status,"awaiting_verified_labels");assert.equal((await reviews()).length,1);
  }finally{if(old)process.env.CULVERT_ROUTE209_LOCAL_DIR=old;else delete process.env.CULVERT_ROUTE209_LOCAL_DIR;await rm(dir,{recursive:true,force:true});}
});
