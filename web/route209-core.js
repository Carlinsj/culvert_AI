export const statusLabel = value => ({ confirmed_culvert: "Confirmed", no_culvert: "Rejected", uncertain: "Uncertain", unreviewed: "Unreviewed" })[value] || "Unreviewed";

export function visibleSites(features, reviews, model, scores, budget, status) {
  const manual=reviews.filter(r=>r.origin==="manual").map(r=>({type:"Feature",geometry:{type:"Point",coordinates:[r.longitude,r.latitude]},properties:{site_id:r.site_id,source:"human_added_site",manual:true}}));
  const combined=[...features,...manual].map(f=>{
    const p=f.properties, review=reviews.find(r=>r.site_id===p.site_id), updated=scores?.[p.site_id];
    return {...f,properties:{...p,review_status:review?.status||"unreviewed",rank:model==="review"?updated?.rank:p[`rank_${model}`],score:model==="review"?updated?.score:p[`score_${model}`]}};
  }).sort((a,b)=>(a.properties.rank??Infinity)-(b.properties.rank??Infinity)||a.properties.site_id.localeCompare(b.properties.site_id));
  // A status filter never silently replaces top-budget sites with lower ranks.
  return combined.filter(f=>(f.properties.manual||budget==="all"||(f.properties.rank??Infinity)<=Number(budget))&&(status==="all"||(status==="manual"?f.properties.manual:f.properties.review_status===status)));
}

export function distance(a,b) {
  const rad=Math.PI/180,dlat=(a[1]-b[1])*rad,dlon=(a[0]-b[0])*rad;
  return 12742000*Math.asin(Math.min(1,Math.sqrt(Math.sin(dlat/2)**2+Math.cos(a[1]*rad)*Math.cos(b[1]*rad)*Math.sin(dlon/2)**2)));
}

export function agreement(ours,theirs,tolerance=20) {
  const edges=ours.map(a=>theirs.map((b,j)=>[j,distance(a.geometry.coordinates,b.geometry.coordinates)]).filter(x=>x[1]<=tolerance).sort((a,b)=>a[1]-b[1]).map(x=>x[0]));
  const assigned=new Map();
  function visit(i,seen){for(const j of edges[i]){if(seen.has(j))continue;seen.add(j);if(!assigned.has(j)||visit(assigned.get(j),seen)){assigned.set(j,i);return true;}}return false;}
  for(let i=0;i<ours.length;i++)visit(i,new Set());
  return {matched:assigned.size,ours:ours.length,theirs:theirs.length,pairs:[...assigned].map(([j,i])=>[i,j])};
}

export function csvRows(text) {
  const rows=[];let row=[],cell="",quoted=false;
  for(let i=0;i<text.length;i++){const c=text[i];if(c==='"'){if(quoted&&text[i+1]==='"'){cell+='"';i++;}else quoted=!quoted;}else if(!quoted&&c===","){row.push(cell);cell="";}else if(!quoted&&c==="\n"){row.push(cell.replace(/\r$/,""));rows.push(row);row=[];cell="";}else cell+=c;}
  if(quoted)throw new Error("CSV contains an unclosed quote.");
  if(cell||row.length){row.push(cell.replace(/\r$/,""));rows.push(row);}return rows;
}

export function parseTeam(text,filename) {
  let features;
  if(filename.toLowerCase().endsWith(".csv")){
    const [header,...rows]=csvRows(text.replace(/^\uFEFF/,""));if(!header)throw new Error("Empty CSV.");
    const names=header.map(s=>s.trim().toLowerCase()),lat=names.findIndex(s=>["latitude","lat"].includes(s)),lon=names.findIndex(s=>["longitude","lon","lng"].includes(s));
    if(lat<0||lon<0)throw new Error("CSV needs latitude and longitude columns.");
    features=rows.filter(r=>r.some(s=>s.trim())).map(r=>({type:"Feature",geometry:{type:"Point",coordinates:[r[lon]?.trim()?Number(r[lon]):NaN,r[lat]?.trim()?Number(r[lat]):NaN]},properties:{}}));
  }else{const json=JSON.parse(text);if(json.type!=="FeatureCollection")throw new Error("Use a GeoJSON FeatureCollection.");features=json.features;}
  if(!Array.isArray(features)||!features.length||features.length>10000)throw new Error("Import 1–10,000 point features.");
  for(const f of features){const c=f.geometry?.coordinates;if(f.geometry?.type!=="Point"||!Array.isArray(c)||!Number.isFinite(c[0])||!Number.isFinite(c[1])||Math.abs(c[0])>180||Math.abs(c[1])>90)throw new Error("Every imported point needs valid numeric longitude/latitude.");}
  return features;
}

export function toCsv(features,model,version) {
  const fields=["site_id","candidate_id","latitude","longitude","rank","score","model","model_version","review_status","source","imagery_usable","road_segment","physical_group","previous_rank","original_rank_v7","original_rank_physical","original_score_physical"];
  const escape=v=>`"${(typeof v==="number"?String(v):String(v??"").replace(/^[=+@\-]/,"'$&")).replaceAll('"','""')}"`;
  return [fields.join(","),...features.map(f=>{const p={...f.properties,longitude:f.geometry.coordinates[0],latitude:f.geometry.coordinates[1],model,model_version:version};return fields.map(c=>escape(p[c])).join(",");})].join("\r\n");
}
