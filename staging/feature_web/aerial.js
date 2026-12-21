// Inventory-free inference UI. Text from data is inserted with textContent.
export function sortedAerialSites(features, model, budget) {
  const column = model !== 'v7' ? 'experimental_rank' : 'original_v7_rank';
  return [...features].sort((a,b) => a.properties[column]-b.properties[column]).slice(0, Number(budget));
}
export function setupAerial(map,L) {
  const $=id=>document.getElementById(id),layer=L.layerGroup();
  let active=false,sites=[],job=null,timer=null,loadedModel='v10';
  const text=(tag,value)=>{const n=document.createElement(tag);n.textContent=value;return n;};
  const score=v=>Number.isFinite(v)?v.toFixed(3):'unavailable';
  function details(feature) {
    const p=feature.properties,node=document.createElement('div');
    node.append(text('strong',`${p.route} · v7 #${p.original_v7_rank} / experimental #${p.experimental_rank}`));
    node.append(text('p',p.ranking_model==='culvert-v11-ood-1'?`Joint image + terrain ${score(p.combined_score)} (no separate head scores)`:`Image ${score(p.image_score)} · Terrain ${score(p.terrain_score)} · Combined ${score(p.combined_score)}`));
    node.append(text('p',p.confidence_status||'Uncalibrated ranking scores; independent-road confidence is not established.'));
    if(p.quality_warnings)node.append(text('p',p.quality_warnings));
    node.append(text('p',`Acquisition year: ${p.image_year_30m||'unknown'}. ${p.ranking_fallback?'Original v7 order retained.':''}`));
    node.append(text('p',`Flow accumulation: ${score(p.flow_accumulation_cells)} cells · Valley depth: ${score(p.valley_depth_9x9_m)} m · Crossing perpendicularity: ${score(p.crossing_angle_perpendicularity)}`));
    const previews=document.createElement('div');previews.className='aerial-previews';
    if(p.imagery_usable)for(const context of [30,100]){
      const image=document.createElement('img');image.width=112;image.height=112;
      image.alt=`${context} m aerial context for ${p.candidate_id}`;
      image.src=`/api/research/aerial/preview?${new URLSearchParams({job,candidate:p.candidate_id,context})}`;
      const figure=document.createElement('figure');figure.append(image,text('figcaption',`${context} m context`));previews.append(figure);
    } else node.append(text('p',`Imagery unusable: ${p.failure_reason||'missing coverage'}`));
    node.append(previews);
    node.append(text('small',p.score_scope||'Experimental inference. Field verification required.'));
    return node;
  }
  function render() {
    if(!active)return;
    layer.clearLayers();$('aerialResults').replaceChildren();
    const selected=sortedAerialSites(sites,$('aerialModel').value,$('aerialBudget').value);
    const table=document.createElement('table');table.className='aerial-rank-table';
    const header=document.createElement('tr');for(const label of ['Site','v7 rank','Experimental rank','Score'])header.append(text('th',label));
    table.append(header);
    for(const feature of selected){
      const p=feature.properties,[lon,lat]=feature.geometry.coordinates;
      const marker=L.circleMarker([lat,lon],{radius:6,color:$('aerialModel').value!=='v7'?'#714aa1':'#1b6656',weight:2,fillOpacity:.6});
      marker.bindPopup(()=>details(feature),{maxWidth:300,maxHeight:215});marker.addTo(layer);
      const row=document.createElement('tr'),cell=document.createElement('td'),button=text('button',`${p.route} ${p.candidate_id.slice(-6)}`);
      button.onclick=()=>{map.setView([lat,lon],18);marker.openPopup();};cell.append(button);row.append(cell,text('td',p.original_v7_rank),text('td',p.experimental_rank),text('td',score($('aerialModel').value!=='v7'?p.combined_score:p.existing_rf_score)));table.append(row);
    }
    $('aerialResults').append(table);layer.addTo(map);
    $('mapSummary').textContent=`${selected.length} of ${sites.length} physical sites · ${$('aerialModel').value} · field verification required`;
  }
  async function poll(){
    try{
      const response=await fetch(`/api/research/aerial/status?job=${encodeURIComponent(job)}`),data=await response.json();
      if(!response.ok||data.status==='failed')throw Error((data.operation?.status==='data_failure'?'Data coverage failure — no absence claim: ':'')+data.error);
      if(data.status==='running'){timer=setTimeout(poll,2000);return;}
      sites=data.sites.features;$('aerialStatus').textContent=data.operation?.status==='no_candidates'?'No physical candidates generated. This does not mean there are no culverts.':`${sites.length} sites scored. ${sites.some(f=>f.properties.ranking_fallback)?'Missing or unusable imagery: full v7 order retained; image scores may be unavailable.':'Compare both rankings at the same inspection budget below.'}`;
      $('aerialRun').disabled=false;$('aerialModel').disabled=false;$('aerialCSV').disabled=false;$('aerialGeoJSON').disabled=false;render();
      if(active&&sites.length)map.fitBounds(L.geoJSON(data.sites).getBounds(),{padding:[30,30],maxZoom:15});
    }catch(error){$('aerialStatus').textContent=error.message;$('aerialRun').disabled=false;$('aerialModel').disabled=false;}
  }
  $('aerialRun').onclick=async()=>{
    clearTimeout(timer);$('aerialRun').disabled=true;$('aerialModel').disabled=true;$('aerialCSV').disabled=true;$('aerialGeoJSON').disabled=true;sites=[];render();$('aerialStatus').textContent='Generating or loading physical sites, then scoring imagery…';
    loadedModel=$('aerialModel').value==='v7'?'v10':$('aerialModel').value;
    const body={model:loadedModel,scope:$('aerialScope').value,route:$('aerialRoute').value,latitude:Number($('aerialLatitude').value),longitude:Number($('aerialLongitude').value),radius_m:Number($('aerialRadius').value),road_name:$('aerialRoad').value,allow_download:$('aerialDownload').checked};
    try{const response=await fetch('/api/research/aerial',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}),data=await response.json();if(!response.ok)throw Error(data.error);job=data.job;poll();}
    catch(error){$('aerialStatus').textContent=error.message;$('aerialRun').disabled=false;$('aerialModel').disabled=false;}
  };
  $('aerialScope').onchange=()=>{const region=$('aerialScope').value==='region';$('aerialRegion').hidden=!region;$('aerialDevelopment').hidden=region;};
  $('aerialMapCenter').onclick=()=>{const c=map.getCenter();$('aerialLatitude').value=c.lat.toFixed(6);$('aerialLongitude').value=c.lng.toFixed(6);};
  $('aerialBudget').onchange=render;
  $('aerialModel').onchange=()=>{
    const requested=$('aerialModel').value;
    if(requested!=='v7' && requested!==loadedModel){
      sites=[];render();$('aerialCSV').disabled=true;$('aerialGeoJSON').disabled=true;
      $('aerialStatus').textContent='Model changed. Analyze the selected area to load this model’s scores.';
    } else render();
  };
  for(const [id,format] of [['aerialCSV','csv'],['aerialGeoJSON','geojson']])$(id).onclick=()=>{
    const link=document.createElement('a');link.href=`/api/research/aerial/export?${new URLSearchParams({job,format})}`;link.download=`culvert-${loadedModel}.${format}`;link.click();
  };
  return {show(){active=true;$('mapLegend').hidden=true;render();},hide(){active=false;$('mapLegend').hidden=false;map.removeLayer(layer);}};
}
