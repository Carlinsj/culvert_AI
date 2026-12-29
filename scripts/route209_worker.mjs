// Run on a persistent machine with the GIS/model inputs and the deployment's
// private Blob token. Polling catches reviews even if a webhook is unavailable.
import { mkdir, writeFile, readFile } from "node:fs/promises";
import { spawn } from "node:child_process";
import path from "node:path";
import { put } from "@vercel/blob";
import { reviews, fingerprint, modelState, baseline } from "../api/_lib/route209.js";
import { blobConfigured } from "../api/_lib/feedback.js";

const root=process.cwd(),store=process.env.CULVERT_ROUTE209_WORKER_DIR||path.join(root,"data/route209/cloud-worker");
if(!blobConfigured())throw new Error("Set BLOB_READ_WRITE_TOKEN for the same private store used by the deployed app.");
await mkdir(path.join(store,"reviews"),{recursive:true});
async function publish(state){await put("culvert-ai/route209/model-state.json",JSON.stringify(state),{access:"private",addRandomSuffix:false,allowOverwrite:true,contentType:"application/json",cacheControlMaxAge:60});}
async function tick(){
  const current=await reviews(),revision=fingerprint(current),state=await modelState();
  const baselineId=(await baseline()).metadata.baseline_id;
  if(!current.some(r=>r.training_eligible)||state.status==="complete"&&state.review_fingerprint===revision&&state.baseline_id===baselineId)return;
  for(const review of current)await writeFile(path.join(store,"reviews",review.event_id+".json"),JSON.stringify(review));
  await publish({status:"training",review_fingerprint:revision,started_at:new Date().toISOString()});
  try{
    await new Promise((resolve,reject)=>{const child=spawn(process.env.PYTHON_BIN||path.join(root,".venv/bin/python"),["scripts/retrain_route209.py","--store",store],{cwd:root,env:{...process.env,PYTHONPATH:path.join(root,"src")},stdio:"inherit"});child.on("error",reject);child.on("exit",code=>code===0?resolve():reject(new Error(`Training exited ${code}`)));});
    const result=JSON.parse(await readFile(path.join(store,"model-state.json"),"utf8"));await publish(result);
    console.log(`Route 209 model ${result.model_version}: ${result.status}`);
  }catch(error){await publish({status:"failed",message:error.message,review_fingerprint:revision});throw error;}
}
do{try{await tick();}catch(error){console.error(error.message);}if(process.argv.includes("--once"))break;await new Promise(resolve=>setTimeout(resolve,30000));}while(true);
