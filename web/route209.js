import { statusLabel, visibleSites, agreement, parseTeam, toCsv } from "./route209-core.js";

const $=id=>document.getElementById(id), state={data:null,reviews:[],training:{},selected:null,visible:[],team:[],adding:false,map:null,markers:new Map()};
const color=status=>({confirmed_culvert:"#20704d",no_culvert:"#b64d4a",uncertain:"#718499",unreviewed:"#c98236"})[status];
const number=value=>value==null||!Number.isFinite(Number(value))?"Unavailable":Number(value).toFixed(3);
const element=(tag,text,klass)=>{const node=document.createElement(tag);node.textContent=text;if(klass)node.className=klass;return node;};
const headers=()=>({"content-type":"application/json",...($("token").value?{authorization:`Bearer ${$("token").value}`}:{})});
function message(text,error=false){$("message").textContent=text;$("message").classList.toggle("error",error);}
async function api(action,body){const response=await fetch(`/api/route209?action=${action}`,{method:body?"POST":"GET",headers:headers(),...(body?{body:JSON.stringify(body)}:{})});const data=await response.json();if(!response.ok)throw new Error(data.error||"Request failed");return data;}

async function initialize(){
  try{
    // The sealed route is usable even when the optional review store is offline.
    const [payload, baselineResponse] = await Promise.all([
      api("state").catch(() => ({persistence:"unavailable", training:{status:"unavailable"}})),
      fetch("/data/route209/baseline.geojson"),
    ]);
    if(!baselineResponse.ok) throw new Error("Route 209 predictions could not load.");
    state.data=await baselineResponse.json();
    state.training=payload.training;
    const readOnly = payload.persistence === "unavailable";
    for(const id of ["addPoint","reviewForm","retrain","unlock"]) $(id).hidden = readOnly;
    if(readOnly) {
      $("unlock").closest("details").hidden = true;
      $("retrain").closest("details").hidden = true;
    }
    state.original=state.data;
    if (payload.persistence === "local_disk") {
    try { state.experimental=await api("experimental");const option=element("option","Previous experiment · 71.4% inventory recall");option.value="experimental";$("model").append(option); } catch { /* Local experiment may not have been built. */ }
    try { state.optimized=await api("optimized");const option=element("option",`Combined reranking · ${state.optimized.metadata.experiment}`);option.value="optimized";$("model").append(option); } catch { /* Local experiment may not have been built. */ }
    try {
      state.precision=await api("precision");
      const option=element("option", "Precision-First · "+state.precision.features.length+" recommendations");
      option.value="precision";$("model").append(option);
      const panel=$("precisionAudit");panel.hidden=false;
      for (const row of state.precision.metadata.comparison) {
        $("precisionComparison").append(element("li", `${row.label || row.variant}: ${row.recommendations} recommendations · ${row.full_matches}/42 full · ${row.top250}/42 top 250 within 20 m`));
      }
      const audit=async()=>state.precisionAuditRows ||= await api("precision-audit");
      $("precisionAuditDownload").onclick=async()=>{try{download("route209_precision_candidate_audit.json",JSON.stringify(await audit(),null,2),"application/json");}catch(error){message(error.message,true);}};
      $("precisionAuditFind").onclick=async()=>{
        const query=$("precisionAuditId").value.trim(), result=$("precisionAuditResult");
        if(!query){result.textContent="Enter a candidate ID.";return;}
        try {
          const row=(await audit()).find(r=>r.candidate_id===query);
          result.textContent=row?`${row.decision}. Physical assessment: ${row.quality}.`+(row.nearby_supported_id?` Nearby supported candidate: ${row.nearby_supported_id} (${Number(row.nearby_supported_distance_m).toFixed(1)} m).`:""):"No candidate with that ID in the combined pool.";
        } catch(error){result.textContent=error.message;}
      };
    } catch { /* Local experiment may not have been built. */ }
    try {
      state.top250=await api("top250");
      const option=element("option","Priority rerank · terrain, drainage and RGB");option.value="top250";$("model").append(option);
      const m=state.top250.metadata;
      $("precisionComparison").append(element("li",`Priority rerank: ${m.candidate_count} recommendations · ${m.top200}/42 top 200 · ${m.top250}/42 top 250 · ${m.full_matches}/42 full within 20 m`));
    } catch { /* No qualifying local ordering. */ }
    }
    const meta=state.data.metadata;$("coverage").textContent=`${meta.road_length_km.toFixed(1)} km covered · ${meta.candidate_count.toLocaleString()} predicted sites · Select a site for details`;
    $("model").value=meta.default_model || "physical";
    if(meta.imagery_usable<meta.candidate_count){const option=$("model").querySelector('[value="v10"]');option.textContent="V10 · Partial imagery; V7 order retained";}
    $("provenance").append(element("p",meta.scope),element("p",`Terrain coverage: ${meta.terrain_coverage}. ${meta.terrain_features.length} physical features available.`),element("p",meta.vexcel.reason),element("p",meta.imagery.fourth_band),element("p",`Baseline: ${meta.baseline_id}`));
    if(payload.persistence === "local_disk") await loadReviews(false);
    initializeMap();renderTraining();render();
    message(readOnly ? "View and export predictions. Saving reviews is unavailable on this deployment." : "Select a site on the map or in the list to review it.");
    if (!readOnly) setInterval(refreshTraining,10000);
  }catch(error){message(error.message,true);$("sites").append(element("p","Route 209 predictions could not be loaded. Refresh after the prediction package is available.","empty"));}
}

async function loadReviews(announce=true){try{state.reviews=(await api("reviews")).reviews;if(announce){render();message(`Loaded ${state.reviews.length} saved site reviews.`);}}catch(error){if(announce)message(error.message,true);}}
function initializeMap(){
  if(!window.L){$("mapFailure").hidden=false;return;}
  state.map=L.map("map").setView([41.8,-74.2],10);
  state.street=L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",{maxZoom:19,attribution:"© OpenStreetMap"}).addTo(state.map);
  const Aerial=L.TileLayer.extend({getTileUrl(coords){const size=this.getTileSize(),nw=state.map.unproject(coords.scaleBy(size),coords.z),se=state.map.unproject(coords.add([1,1]).scaleBy(size),coords.z),a=L.CRS.EPSG3857.project(nw),b=L.CRS.EPSG3857.project(se);return `https://orthos.its.ny.gov/arcgis/rest/services/wms/Latest/MapServer/export?bbox=${a.x},${b.y},${b.x},${a.y}&bboxSR=3857&imageSR=3857&size=256,256&format=png&transparent=false&f=image`;}});
  state.aerial=new Aerial("",{maxZoom:20,attribution:"NYS GIS Program Office orthoimagery"});
  state.aerial.on("tileerror",()=>message("Some aerial basemap tiles could not load. Cached site imagery and prediction evidence remain separate.",true));
  state.layer=L.layerGroup().addTo(state.map);state.teamLayer=L.layerGroup().addTo(state.map);
  fetch("/data/route209/roads.geojson").then(r=>{if(!r.ok)throw new Error("Route geometry could not load.");return r.json();}).then(roads=>{state.roadLayer=L.geoJSON(roads,{style:{color:"#527a64",weight:4,opacity:.65}}).addTo(state.map);fitRoute();}).catch(e=>message(e.message,true));
  state.map.on("click",event=>{if(state.adding)openManual(event.latlng.lat,event.latlng.lng);});
}
function fitRoute(){if(state.roadLayer)state.map.fitBounds(state.roadLayer.getBounds(),{padding:[25,25]});}
function render(){
  if(!state.data)return;
  state.visible=visibleSites(state.data.features,state.reviews,$("model").value,state.training.scores,$("budget").value,$("status").value);
  const count=status=>state.reviews.filter(r=>r.status===status).length;$("counts").replaceChildren();
  for(const [value,label] of [[count("confirmed_culvert"),"CONFIRMED"],[count("no_culvert"),"REJECTED"],[state.reviews.filter(r=>r.origin==="manual").length,"ADDED POINTS"]]){const box=element("div","");box.append(element("strong",value),element("span",label));$("counts").append(box);}
  const additions=state.visible.filter(f=>f.properties.manual).length;$("shown").textContent=`${state.visible.length-additions} predictions${additions?` + ${additions} added`:""}`;$("sites").replaceChildren();state.layer?.clearLayers();state.markers.clear();
  for(const feature of state.visible){const p=feature.properties,button=element("button","","site"+(state.selected?.properties.site_id===p.site_id?" active":""));button.dataset.siteId=p.site_id;button.setAttribute("aria-label",`${p.manual?"Added point":"Prediction "+p.rank}, ${statusLabel(p.review_status)}`);
    const summary=element("span","");summary.append(element("strong",p.manual?"Reviewer-added location":"Route 209 · inspection site"),element("small",`${feature.geometry.coordinates[1].toFixed(5)}, ${feature.geometry.coordinates[0].toFixed(5)}`),element("br",""),element("span",statusLabel(p.review_status),"badge"));
    button.append(element("span",p.manual?"+":p.rank,"rank"),summary);button.onclick=()=>select(feature);$("sites").append(button);
    if(state.map){const marker=L.circleMarker([...feature.geometry.coordinates].reverse(),{radius:p.manual?8:6,weight:2,color:"#fff",fillColor:color(p.review_status),fillOpacity:.95,bubblingMouseEvents:false}).addTo(state.layer).bindTooltip(`${p.manual?"Added point":"#"+p.rank} · ${statusLabel(p.review_status)}`);marker.on("click",()=>select(feature));state.markers.set(p.site_id,marker);}
  }
  if(!state.visible.length)$("sites").append(element("p","No sites in this budget and status filter.","empty"));
  renderComparison();
}
function select(feature){
  state.selected=feature;setAdding(false);$("detail").hidden=false;document.body.classList.add("has-detail");
  const p=feature.properties,previous=state.reviews.find(r=>r.site_id===p.site_id);
  $("siteEyebrow").textContent=p.manual?"REVIEWER-ADDED LOCATION":`INSPECTION PRIORITY #${p.rank}`;$("siteTitle").textContent="Route 209";$("coordinates").textContent=`${feature.geometry.coordinates[1].toFixed(6)}, ${feature.geometry.coordinates[0].toFixed(6)}`;
  $("evidence").replaceChildren();const list=element("ul","");
  const terrain=p.terrain||{},lines=[`Ranking score: ${number(p.score)} (not a probability)`,p.imagery_usable?"Both aerial contexts passed imagery checks.":"Aerial feature coverage is incomplete or unavailable."];
  if(p.ranking_explanation)lines.push(p.ranking_explanation);
  if(p.quality)lines.push(`Physical assessment: ${p.quality}.`);
  if(p.candidate_id)lines.push(`Candidate ID: ${p.candidate_id}`);
  if(p.previous_rank)lines.push(`Previous experimental rank: #${p.previous_rank}.`);
  if(p.source)lines.push(`Candidate source: ${p.source.replaceAll("_"," ")}`);
  if(p.rank_physical&&p.rank_v7)lines.push(`48-feature rank #${p.rank_physical}; historical V7 rank #${p.rank_v7}.`);
  if(p.missing_feature_count)lines.push(`${p.missing_feature_count} unavailable physical inputs use the model's training medians.`);
  if(terrain.hydrology_edge_risk>0)lines.push("Drainage touches a terrain-data edge; upstream evidence may be incomplete.");
  for(const [key,label,unit] of [["distance_to_nearest_stream_m","Nearest mapped stream","m"],["flow_accumulation_cells","Upstream flow accumulation","cells"],["valley_depth_9x9_m","Local valley depth","m"],["route_elevation_dip_60m","Road elevation dip","m"],["crossing_angle_perpendicularity","Crossing perpendicularity",""]])if(terrain[key]!=null)lines.push(`${label}: ${number(terrain[key])} ${unit}`);
  for(const line of lines)list.append(element("li",line));$("evidence").append(list);
  $("previews").replaceChildren();for(const side of [30,100])if(p[`preview_${side}m`]){const figure=element("figure",""),image=element("img","");image.src=p[`preview_${side}m`];image.alt=`NYS aerial context ${side} metres square centered on prediction`;image.loading="lazy";figure.append(image,element("figcaption",`${side} m context · ${p[`image_year_${side}m`]||"year unknown"}`));$("previews").append(figure);}
  $("featureTable").replaceChildren();for(const [key,value]of Object.entries(terrain))$("featureTable").append(element("dt",key.replaceAll("_"," ")),element("dd",number(value)));
  fillForm(previous);$("manualCoordinates").hidden=true;$("reviewHeading").textContent="Review this prediction";$("reviewMessage").textContent=previous?`Saved ${new Date(previous.saved_at).toLocaleString()}. A new decision replaces this site's training label and retains its history.`:"";
  render();setTimeout(()=>{state.map?.invalidateSize();state.map?.setView([...feature.geometry.coordinates].reverse(),Math.max(state.map.getZoom(),17));},50);
}
function fillForm(review){$("reviewForm").reset();if(review){$("reviewForm").querySelector(`[value="${review.status}"]`).checked=true;$("basis").value=review.evidence_basis;$("reviewer").value=review.reviewer;$("notes").value=review.notes;$("photo").value=review.photo_reference||"";}else $("reviewer").value=state.reviewer||"";}
function setAdding(value){state.adding=value;document.body.classList.toggle("adding",value);$("addPoint").setAttribute("aria-pressed",String(value));}
function openManual(latitude="",longitude="",reset=false){
  state.selected=null;$("detail").hidden=false;document.body.classList.add("has-detail");if(reset)fillForm();$("manualCoordinates").hidden=false;$("latitude").value=latitude;$("longitude").value=longitude;
  $("siteEyebrow").textContent="ADD A MISSED LOCATION";$("siteTitle").textContent="New Route 209 point";$("coordinates").textContent="Click the map or enter coordinates within 50 m of the covered road.";
  $("evidence").replaceChildren();$("previews").replaceChildren();$("featureTable").replaceChildren();$("reviewHeading").textContent="Record your observation";$("reviewMessage").textContent="Added observations stay separate from the original prediction baseline.";setTimeout(()=>state.map?.invalidateSize(),50);
}
async function save(event){event.preventDefault();const decision=$("reviewForm").querySelector('input[name="decision"]:checked');if(!decision)return;$("saveReview").disabled=true;$("reviewMessage").textContent="Saving review…";
  const payload={site_id:state.selected?.properties.site_id||"",latitude:$("latitude").value,longitude:$("longitude").value,status:decision.value,evidence_basis:$("basis").value,reviewer:$("reviewer").value,notes:$("notes").value,photo_reference:$("photo").value};
  try{const result=await api("review",payload);state.reviews=state.reviews.filter(r=>r.site_id!==result.review.site_id).concat(result.review);state.reviewer=result.review.reviewer;setAdding(false);state.training.status="pending";renderTraining();render();$("reviewMessage").textContent=result.retraining.note||`Saved. Retraining: ${result.retraining.status}`;message(`Saved ${statusLabel(result.review.status).toLowerCase()} review. ${result.retraining.note||""}`);
    if(!state.selected){state.selected={type:"Feature",geometry:{type:"Point",coordinates:[result.review.longitude,result.review.latitude]},properties:{site_id:result.review.site_id,manual:true}};$("manualCoordinates").hidden=true;}
    await refreshTraining();
  }catch(error){$("reviewMessage").textContent=error.message;}finally{$("saveReview").disabled=false;}
}
function renderTraining(){const t=state.training,option=$("model").querySelector('[value="review"]');option.disabled=t.status!=="complete";option.textContent=t.status==="complete"?`Feedback model · ${t.review_labels} reviews`:"Feedback-trained model · pending";
  $("training").textContent=t.status==="complete"?`${t.model_version}: ${t.review_labels} verified review labels + ${t.development_labels} development labels. ${t.physical_feature_count} physical features${t.rgb_used?" + RGB imagery":"; imagery unavailable for this fit"}. Experimental; reviewed sites are training data.`:t.status==="training"?"Training a new version. You can keep reviewing while it runs.":t.status==="failed"?`Training failed: ${t.message}`:t.status==="stale"?"New reviews are awaiting training. Previous model scores are hidden until updated.":"A feedback-trained model will appear after verified reviews are processed.";
  if(option.disabled&&$("model").value==="review")$("model").value=state.data.metadata.default_model;
}
async function refreshTraining(){if(!state.data||document.hidden)return;try{const payload=await api("state");state.training=payload.training;renderTraining();render();}catch{/* Keep the last usable map; explicit actions report connection errors. */}}
function renderComparison(){state.teamLayer?.clearLayers();if(!state.team.length){$("comparison").textContent="";return;}const result=agreement(state.visible.filter(f=>!f.properties.manual),state.team);$("comparison").textContent=`${result.matched} one-to-one agreements within 20 m; ${result.ours-result.matched} of our displayed predictions and ${result.theirs-result.matched} imported points have no match. Compare equal route extents and budgets. This is not accuracy.`;
  if(state.map)for(const feature of state.team)L.circleMarker([...feature.geometry.coordinates].reverse(),{radius:4,color:"#8153a2",fillOpacity:.4,weight:2}).addTo(state.teamLayer);
}
function download(name,content,type){const link=document.createElement("a"),url=URL.createObjectURL(new Blob([content],{type}));link.href=url;link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
function version(){return $("model").value==="review"?state.training.model_version:state.data.metadata.experiment||state.data.metadata.baseline_id;}
for(const id of ["model","budget","status"])$(id).onchange=()=>{if(state.original){state.data=state[$("model").value]||state.original;$("coverage").textContent=`${state.data.metadata.road_length_km.toFixed(1)} km covered · ${state.data.features.length} recommendations${["experimental","optimized","precision","top250"].includes($("model").value)?" · Experimental; retrospective selection. Corridor probes are search anchors, not confirmed structures.":""}`;}render();if(state.selected){const feature=state.visible.find(f=>f.properties.site_id===state.selected.properties.site_id);if(feature)select(feature);else closeDetail();}};
function closeDetail(){$("detail").hidden=true;document.body.classList.remove("has-detail");setAdding(false);setTimeout(()=>state.map?.invalidateSize(),50);}
$("closeDetail").onclick=closeDetail;$("fitRoute").onclick=fitRoute;$("addPoint").onclick=()=>{setAdding(!state.adding);if(state.adding){openManual("","",true);message("Click the map to place a missed point, or enter its coordinates.");}else closeDetail();};
$("reviewForm").onsubmit=save;$("unlock").onclick=()=>loadReviews();$("retrain").onclick=async()=>{try{const result=await api("retrain",{});message(result.note||`Training: ${result.status}`);await refreshTraining();}catch(error){message(error.message,true);}};
$("aerialMap").onchange=()=>{if(!state.map)return;if($("aerialMap").checked){state.street.remove();state.aerial.addTo(state.map);}else{state.aerial.remove();state.street.addTo(state.map);}};
$("teamFile").onchange=async event=>{try{const file=event.target.files[0];if(!file)return;if(file.size>5000000)throw new Error("Use a file smaller than 5 MB.");state.team=parseTeam(await file.text(),file.name);renderComparison();message(`Loaded ${state.team.length} team points locally for comparison.`);}catch(error){message(error.message,true);}};
$("clearTeam").onclick=()=>{state.team=[];$("teamFile").value="";renderComparison();};
$("exportCsv").onclick=()=>state.data&&download("route209_predictions.csv",toCsv(state.visible,$("model").value,version()),"text/csv");
const reviewExport=element("button","Export review evidence JSON");reviewExport.onclick=()=>download("route209_reviews.json",JSON.stringify(state.reviews,null,2),"application/json");$("exportCsv").parentElement.after(reviewExport);
$("exportGeojson").onclick=()=>state.data&&download("route209_predictions.geojson",JSON.stringify({type:"FeatureCollection",metadata:{...state.data.metadata,selected_model:$("model").value,selected_version:version(),budget:$("budget").value,review_filter:$("status").value},features:state.visible},null,2),"application/geo+json");
document.addEventListener("keydown",event=>{if(event.key==="Escape")closeDetail();});
initialize();
