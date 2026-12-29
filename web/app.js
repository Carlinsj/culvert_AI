import {
  explanationLines,
  exportGeoJson,
  priorityLabel,
  rowsToCsv,
  safeExportRows,
} from "./product-core.js";
import { coordinates, distanceMeters, matchesArea, nearbyFindings, savedArea } from "./coverage.js";

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const state = {
  areas: [],
  pins: new Map(),
  markers: new Map(),
  observations: new Map(),
  mode: "checking",
  map: null,
  center: null,
  pending: null,
  selectedId: null,
  limit: 25,
  result: null,
  request: null,
};

function beginRequest() {
  state.request?.abort();
  state.request = new AbortController();
  return state.request.signal;
}

async function readJSON(url, options = {}, timeout = 10000) {
  if (options.signal?.aborted) throw new DOMException("Cancelled", "AbortError");
  const controller = new AbortController();
  const cancel = () => controller.abort();
  const timer = setTimeout(cancel, timeout);
  options.signal?.addEventListener("abort", cancel, { once: true });
  try {
    const response = await fetch(url, { ...options, signal: controller.signal });
    if (!response.ok) throw Object.assign(new Error("Request failed"), { status: response.status });
    return await response.json();
  } finally {
    clearTimeout(timer);
    options.signal?.removeEventListener("abort", cancel);
  }
}

// The area picker never waits for geolocation, storage, or model validation.
wireControls();
initializeMap();
loadAreas();
const modeCheck = loadMode();
loadObservations();

async function loadMode() {
  try {
    const data = await readJSON("/api/model-status", {}, 3000);
    state.mode = data.ready === true ? "live" : data.mode === "published" ? "published" : "static";
  } catch {
    state.mode = "static";
  }
  $("#liveSearch").classList.toggle(
    "hidden",
    state.mode !== "live" || state.result?.analysis?.source !== "saved_area",
  );
  $("#modelPill").textContent =
    (state.mode === "live" ? "Live analysis" : "Saved predictions") + " · Field verification required";
}

async function loadAreas() {
  try {
    const data = await readJSON("/data/supported-areas.json");
    state.areas = data.areas.filter(
      (a) => /^[a-z0-9-]+$/.test(a.id) && Number.isFinite(a.latitude) && Number.isFinite(a.longitude),
    );
    if (!state.areas.length) throw new Error("No areas");
    if (!state.result && !$("#supportedState").classList.contains("hidden")) renderAreas();
  } catch {
    $("#supportedAreaList").innerHTML =
      '<p class="note">The area list did not load. You can still open Route 209 below.<button>Retry area list</button></p>';
    $("#supportedAreaList button").onclick = loadAreas;
  }
}

async function loadObservations() {
  try {
    const data = await readJSON("/api/observations");
    for (const f of data.features || []) {
      const id = f.properties?.physical_site_id || f.properties?.candidate_id;
      if (id && !state.observations.has(String(id))) state.observations.set(String(id), f.properties);
    }
    if (state.result) renderResultsList();
  } catch {
    /* Review storage is independent of area selection. */
  }
}

function initializeMap() {
  if (!window.L) {
    document.body.classList.add("no-map");
    $("#chooseOnMap").classList.add("hidden");
    $("#recenterButton").classList.add("hidden");
    $("#supportedMessage").textContent =
      "The map could not load. Select an area below to browse ranked sites.";
    return;
  }
  const map = (state.map = L.map("map", {
    zoomControl: false,
    zoomSnap: 0.25,
    preferCanvas: true,
  }).setView([41.86, -74.35], 9));
  L.control.zoom({ position: "bottomright" }).addTo(map);
  const tiles = L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
  });
  let loaded = false;
  tiles.on("loading", () => {
    loaded = false;
  });
  tiles.on("tileload", () => {
    loaded = true;
    $("#mapMessage").classList.add("hidden");
  });
  tiles.on("load", () => {
    if (!loaded) {
      $("#mapMessage").textContent = "Street map unavailable. You can still use the pins and list.";
      $("#mapMessage").classList.remove("hidden");
    }
  });
  tiles.addTo(map);
  state.areaLayer = L.featureGroup().addTo(map);
  state.resultsLayer = L.layerGroup().addTo(map);
  state.sitesLayer = L.layerGroup().addTo(map);
  map.on("click", (e) => chooseMapPoint(e.latlng.lat, e.latlng.lng));
  new ResizeObserver(() => {
    map.invalidateSize({ animate: false });
    if (!state.pending && !state.result && !$("#nearbyPanel").classList.contains("hidden")) fitAreas();
  }).observe($(".map-frame"));
}

function wireControls() {
  $("#useLocation").onclick = requestLocation;
  $("#chooseOnMap").onclick = beginMapSelection;
  $("#cancelSelection").onclick = cancelSelection;
  $("#analyzeHere").onclick = () => state.pending && analyzeNearby(state.pending);
  $("#recenterButton").onclick = fitResults;
  $("#liveSearch").onclick = () => analyzeNearby({ ...state.center, source: "search" });
  $("#radiusSelect").onchange = () => state.center && analyzeNearby(state.center);
  $("#collapsePanel").onclick = collapsePanel;
  $("#openPanel").onclick = () => {
    cancelSelection();
    openPanel();
  };
  $("#fitAreas").onclick = $("#homeButton").onclick = () => showAreas();
  $$("[data-back]").forEach((b) => (b.onclick = () => showAreas()));
  $("#coordinateInput").oninput = () => {
    notice("");
    renderAreas();
  };
  $("#searchForm").onsubmit = search;
  $$("[data-limit]").forEach(
    (b) =>
      (b.onclick = () => {
        state.limit = b.dataset.limit === "all" ? "all" : Number(b.dataset.limit);
        closeDetails();
        renderResultsList();
        renderSites();
      }),
  );
  $("#closeDetails").onclick = closeDetails;
  $$("[data-view]").forEach((b) => (b.onclick = () => showView(b.dataset.view)));
  $$(".close-overlay").forEach((b) => (b.onclick = closeOverlays));
  $("#fieldSiteSelect").onchange = updateFieldSite;
  $("#fieldForm").onsubmit = saveFieldResult;
  $("#exportMenu").onclick = () => toggleExport($("#exportPopover").classList.contains("hidden"));
  $("#exportCsv").onclick = exportCsv;
  $("#exportGeoJson").onclick = exportGeoJSON;
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".result-toolbar")) toggleExport(false);
  });
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    if ($(".overlay-view:not(.hidden)")) closeOverlays();
    else if (!$("#exportPopover").classList.contains("hidden")) toggleExport(false);
    else if (!$("#detailSheet").classList.contains("hidden")) closeDetails();
    else if (!$("#selection").classList.contains("hidden")) cancelSelection();
    else showAreas();
  });
}

function notice(message) {
  $("#notice").textContent = message;
  $("#notice").classList.toggle("hidden", !message);
}

function renderAreas() {
  const query = $("#coordinateInput").value.trim();
  const point = coordinates(query);
  const matches = state.areas.filter((a) => matchesArea(a, query));
  const list = $("#supportedAreaList");
  list.replaceChildren();
  state.areaLayer?.clearLayers();
  state.pins.clear();
  $("#areaCount").textContent = point
    ? "Coordinate search"
    : query
      ? matches.length + " of " + state.areas.length
      : state.areas.length + " areas";
  if (point || !matches.length) {
    list.innerHTML = '<p class="note"></p>';
    list.firstChild.textContent = point
      ? "Press Go to find sites around these coordinates."
      : "No matching area. Try a road number, a name like Kingston, or coordinates such as 41.88, -74.11.";
    const clear = document.createElement("button");
    clear.textContent = "Show all areas";
    clear.onclick = () => showAreas();
    list.firstChild.append(clear);
    return;
  }
  for (const area of matches) {
    const code = String.fromCharCode(65 + state.areas.indexOf(area));
    const button = document.createElement("button");
    button.className = "area-row";
    button.innerHTML =
      '<span class="area-code">' +
      code +
      "</span><span><strong>" +
      escapeHtml(area.name) +
      "</strong><small>" +
      escapeHtml(area.roads) +
      '</small></span><span class="arrow" aria-hidden="true">›</span>';
    button.onclick = () => analyzeNearby({ ...area, source: "area" });
    list.append(button);
    if (!state.map) continue;
    const below = ["rock", "braden", "highland"].includes(area.id) ? " pin-below" : "";
    const pin = L.marker([area.latitude, area.longitude], {
      title: area.name,
      alt: area.name,
      bubblingMouseEvents: false,
      icon: L.divIcon({
        className: "area-pin",
        iconSize: [36, 36],
        html: code + '<span class="pin-name' + below + '">' + escapeHtml(area.name) + "</span>",
      }),
    }).addTo(state.areaLayer);
    pin.getElement().setAttribute("aria-label", "Explore " + area.name);
    pin.on("click", button.onclick);
    pin.on("mouseover", () => button.classList.add("hover"));
    pin.on("mouseout", () => button.classList.remove("hover"));
    button.onmouseenter = button.onfocus = () => pin.getElement()?.classList.add("hover");
    button.onmouseleave = button.onblur = () => pin.getElement()?.classList.remove("hover");
    state.pins.set(area.id, pin);
  }
  fitAreas();
}

function fitAreas() {
  if (!state.map || !state.pins.size) return;
  const small = state.map.getSize().x < 620;
  state.map.fitBounds(state.areaLayer.getBounds(), {
    paddingTopLeft: small ? [32, 44] : [85, 88],
    paddingBottomRight: small ? [57, 48] : [85, 92],
    maxZoom: 12,
    animate: false,
  });
}

function search(event) {
  event.preventDefault();
  const input = $("#coordinateInput").value.trim();
  const center = coordinates(input);
  if (center) return analyzeNearby({ ...center, source: "search" });
  if (/^(us\s*)?(route\s*|hwy\s*)?209$/i.test(input)) return $("#routeLink").click();
  const choices = $$(".area-row");
  if (choices.length === 1) return choices[0].click();
  if (!choices.length) notice("Enter a listed area or a latitude and longitude within range.");
  else {
    notice("Select one of the areas below.");
    choices[0].focus();
  }
}

function showAreas(message = "") {
  beginRequest();
  state.center = state.result = null;
  clearResults();
  cancelSelection();
  closeOverlays();
  openPanel();
  $("#coordinateInput").value = "";
  $("#radiusSelect").value = "4800";
  showState("supported");
  notice(message);
  if (state.areas.length) renderAreas();
}

function requestLocation() {
  if (!navigator.geolocation) return showAreas("Location access is unavailable. Choose an area below.");
  const signal = beginRequest();
  showLoading("Finding your location…", "Allow location access or return to the area list.");
  navigator.geolocation.getCurrentPosition(
    (position) => {
      if (!signal.aborted)
        analyzeNearby({
          latitude: position.coords.latitude,
          longitude: position.coords.longitude,
          source: "device",
        });
    },
    (error) => {
      if (!signal.aborted)
        showAreas(
          error.code === 1
            ? "Location permission was denied. Choose an area below or use the map."
            : "We couldn’t find your location. Try a listed area or the map.",
        );
    },
    { enableHighAccuracy: true, timeout: 10000, maximumAge: 60000 },
  );
}

function beginMapSelection() {
  if (!state.map) return;
  cancelSelection();
  state.wasPicking = true;
  collapsePanel();
  $("#map").classList.add("selecting-location");
  $("#pinLabel").textContent = "Pick a point on the map";
  $("#selection").classList.remove("hidden");
}

function chooseMapPoint(latitude, longitude) {
  if (!$("#loadingState").classList.contains("hidden")) return;
  closeDetails();
  state.pending = { latitude, longitude, source: "map" };
  state.pin?.remove();
  state.pin = L.circleMarker([latitude, longitude], {
    radius: 9,
    color: "#fff",
    weight: 3,
    fillColor: "#216bb5",
    fillOpacity: 1,
    interactive: false,
  }).addTo(state.map);
  $("#selection").classList.remove("hidden");
  $(".map-legend").classList.add("hidden");
  $("#pinLabel").textContent = latitude.toFixed(5) + ", " + longitude.toFixed(5);
  $("#analyzeHere").classList.remove("hidden");
}
function cancelSelection() {
  state.pending = null;
  state.pin?.remove();
  $("#map").classList.remove("selecting-location");
  $("#selection").classList.add("hidden");
  $("#analyzeHere").classList.add("hidden");
  $(".map-legend").classList.toggle("hidden", !state.result);
  if (state.wasPicking) {
    state.wasPicking = false;
    openPanel();
  }
}

async function countySearch(center, radius, signal) {
  const payload = JSON.stringify({
    latitude: center.latitude,
    longitude: center.longitude,
    radius_m: radius,
  });
  if (state.mode !== "static") {
    try {
      const result = await readJSON(
        "/api/analysis/nearby",
        { method: "POST", signal, headers: { "content-type": "application/json" }, body: payload },
        state.mode === "live" ? 90000 : 8000,
      );
      if (result?.sites?.features) return result;
    } catch (error) {
      if (signal.aborted) throw error;
    }
  }
  const data = await readJSON("/data/findings.geojson", { signal }, 20000);
  return nearbyFindings(data, center, radius);
}

async function analyzeNearby(center) {
  const signal = beginRequest();
  const preset = center.source === "area";
  const radius = preset ? center.radius_m : Number($("#radiusSelect").value);
  state.result = null;
  clearResults();
  cancelSelection();
  openPanel();
  state.areaLayer?.clearLayers();
  state.pins.clear();
  state.center = center;
  showLoading(
    "Finding inspection sites…",
    preset ? center.name : "Looking for sites around this location.",
  );
  try {
    let result;
    if (preset) {
      const pack = await readJSON("/data/areas/" + center.id + ".json", { signal });
      result = savedArea(center, pack);
    } else {
      await modeCheck;
      if (signal.aborted) return;
      result = await countySearch(center, radius, signal);
    }
    if (signal.aborted) return;
    if (!result?.sites?.features || !result.analysis) throw new Error("Results are unavailable");
    if (!result.sites.features.length) {
      if (radius >= 16000 || state.areas.every((a) => distanceMeters(a, center) > 95000)) {
        return showAreas(
          "No saved sites near that point. Coverage is limited to Ulster County and nearby areas in New York. Try one below.",
        );
      }
    }
    state.result = result;
    state.limit = 25;
    renderResults();
    renderMapData();
  } catch (error) {
    if (!signal.aborted)
      showAreas("Couldn’t load sites for this location. Select an area below to try again.");
  }
}

function showState(name) {
  for (const key of ["supported", "loading", "results"]) {
    const panel = $("#" + key + "State");
    panel.classList.toggle("hidden", key !== name);
    if (key === name) panel.scrollTop = 0;
  }
}
function showLoading(title, text) {
  showState("loading");
  $("#loadingState strong").textContent = title;
  $("#loadingState p").textContent = text;
}
function collapsePanel() {
  $("#nearbyPanel").classList.add("hidden");
  $("#openPanel").classList.remove("hidden");
  $("#openPanel").textContent = state.result ? "Show sites" : "Show areas";
  state.map?.invalidateSize({ animate: false });
}
function openPanel() {
  $("#nearbyPanel").classList.remove("hidden");
  $("#openPanel").classList.add("hidden");
  state.map?.invalidateSize({ animate: false });
}
function toggleExport(open) {
  $("#exportPopover").classList.toggle("hidden", !open);
  $("#exportMenu").setAttribute("aria-expanded", String(open));
}
function clearResults() {
  closeDetails();
  toggleExport(false);
  state.resultsLayer?.clearLayers();
  state.sitesLayer?.clearLayers();
  state.markers.clear();
  state.circle = null;
  $("#siteList").replaceChildren();
  $("#fieldSiteSelect").replaceChildren();
  $(".map-legend").classList.add("hidden");
}
function renderMapData() {
  if (!state.map) return;
  const { analysis } = state.result;
  if (analysis.roads)
    L.geoJSON(analysis.roads, {
      interactive: false,
      style: { color: "#245d4d", weight: 2, opacity: 0.5 },
    }).addTo(state.resultsLayer);
  const center = [state.center.latitude, state.center.longitude];
  state.circle = L.circle(center, {
    radius: analysis.radius_m,
    color: "#206095",
    weight: 1.5,
    dashArray: "6 6",
    fillOpacity: 0.035,
    interactive: false,
  }).addTo(state.resultsLayer);
  L.circleMarker(center, {
    radius: 7,
    color: "#fff",
    weight: 3,
    fillColor: "#216bb5",
    fillOpacity: 1,
    bubblingMouseEvents: false,
  })
    .addTo(state.resultsLayer)
    .bindTooltip("Search center");
  fitResults();
  renderSites();
}
function fitResults() {
  if (state.map && state.circle)
    state.map.fitBounds(state.circle.getBounds(), { padding: [24, 24], animate: false });
}
function visibleSites() {
  const all = state.result.sites.features;
  return state.limit === "all" ? all : all.slice(0, state.limit);
}
function renderSites() {
  if (!state.map) return;
  state.sitesLayer.clearLayers();
  state.markers.clear();
  const features = visibleSites();
  $(".map-legend").classList.toggle("hidden", !features.length);
  for (const { properties: p } of features.slice().reverse()) {
    const id = String(p.physical_site_id);
    const marker = L.circleMarker([p.latitude, p.longitude], {
      radius: 7,
      weight: 2,
      color: state.observations.has(id) ? "#174d3b" : "#fff",
      fillOpacity: 0.96,
      fillColor: p.global_rank <= 25 ? "#cc4b32" : p.global_rank <= 100 ? "#c88417" : "#427b70",
      bubblingMouseEvents: false,
    })
      .addTo(state.sitesLayer)
      .bindTooltip("#" + p.global_rank + " · " + escapeHtml(displayRoad(p)));
    marker.on("click", () => selectSite(id));
    state.markers.set(id, marker);
  }
}
function renderResults() {
  const { analysis, site_count: count } = state.result;
  const saved = analysis.source === "saved_area";
  const county = analysis.source === "published_county";
  showState("results");
  $("#areaTitle").textContent =
    state.center.name || (state.center.source === "device" ? "Near your location" : "Selected location");
  $("#areaMeta").textContent =
    (saved
      ? state.center.roads
      : state.center.latitude.toFixed(5) + ", " + state.center.longitude.toFixed(5)) +
    " · " +
    Math.round(analysis.radius_m / 1609.344) +
    " mi radius";
  $(".radius-control").classList.toggle("hidden", saved);
  $("#liveSearch").classList.toggle("hidden", !saved || state.mode !== "live");
  $("#sourceNote").textContent = saved
    ? "Saved FLOW-C predictions · Top " +
      count +
      " of " +
      state.result.total.toLocaleString() +
      " sites. Verify in the field."
    : county
      ? "Saved county results, ranked within this radius. Verify in the field."
      : "Live model results. Verify in the field.";
  $(".result-toolbar").classList.toggle("hidden", !count);
  populateFieldSites();
  renderResultsList();
  $("#areaTitle").focus({ preventScroll: true });
}
function renderResultsList() {
  if (!state.result) return;
  const visible = visibleSites();
  $$("[data-limit]").forEach((b) =>
    b.setAttribute("aria-pressed", String(b.dataset.limit === String(state.limit))),
  );
  $("#resultCount").textContent = visible.length
    ? "Showing " + visible.length + " of " + state.result.site_count + " sites"
    : "No saved sites in this radius.";
  const list = $("#siteList");
  list.innerHTML = visible.length
    ? visible.map(siteRow).join("")
    : '<p class="note">Try a larger search radius or choose a listed area.<button>Browse all areas</button></p>';
  if (!visible.length) list.querySelector("button").onclick = () => showAreas();
  $$(".site-row").forEach((b) => (b.onclick = () => selectSite(b.dataset.site)));
}
function siteRow(feature) {
  const p = feature.properties;
  const priority = priorityLabel(p.global_rank);
  const klass = priority.startsWith("High") ? "" : priority.startsWith("Medium") ? "medium" : "lower";
  const distance = distanceMeters(state.center, { latitude: p.latitude, longitude: p.longitude });
  const observation = state.observations.get(String(p.physical_site_id));
  return `<button class="site-row ${state.selectedId === p.physical_site_id ? "selected" : ""}" data-site="${escapeHtml(p.physical_site_id)}"><span class="rank-dot ${klass}">${p.global_rank}</span><span><strong>${escapeHtml(displayRoad(p))}</strong><small>${Number(p.latitude).toFixed(5)}, ${Number(p.longitude).toFixed(5)}</small></span><span class="row-meta">${priority.replace(" Priority", "")}<span>${formatDistance(distance)}${observation ? ` · ${statusLabel(observation.status)}` : ""}</span></span></button>`;
}

function closeDetails() {
  state.markers.get(state.selectedId)?.setRadius(7);
  state.selectedId = null;
  $("#detailSheet").classList.add("hidden");
  $(".site-row.selected")?.classList.remove("selected");
}
function selectSite(id) {
  const feature = state.result?.sites.features.find((f) => String(f.properties.physical_site_id) === id);
  if (!feature) return;
  cancelSelection();
  closeDetails();
  state.selectedId = id;
  const row = $$(".site-row").find((b) => b.dataset.site === id);
  row?.classList.add("selected");
  row?.scrollIntoView({ block: "nearest" });
  const p = feature.properties;
  const sheet = $("#detailSheet");
  sheet.classList.remove("hidden");
  sheet.scrollTop = 0;
  const marker = state.markers.get(id);
  marker?.setRadius(10).bringToFront();
  if (state.map) {
    const point = [p.latitude, p.longitude];
    state.map.setView(point, Math.max(state.map.getZoom(), 16), { animate: false });
    const mapBox = $("#map").getBoundingClientRect(),
      detail = sheet.getBoundingClientRect();
    if (detail.top < mapBox.bottom && detail.left > mapBox.left + 100) {
      state.map.panBy([Math.round((mapBox.right - detail.left) / 2), 0], { animate: false });
    }
  }
  const observation = state.observations.get(id);
  const county = state.result.analysis.source === "published_county";
  const lines = county
    ? ["This site is ranked #" + p.county_rank + " in the county discovery data."]
    : explanationLines(p);
  if (county && p.stream_name && !/^\d+$/.test(p.stream_name))
    lines.push("Nearby drainage feature: " + p.stream_name + ".");
  const info = county
    ? "County rank: " + p.county_rank
    : "FLOW-C score: " +
      formatNumber(p.flow_c_score) +
      "<br>ROUTE-Z score: " +
      formatNumber(p.route_z_score) +
      "<br>Road rank: " +
      (p.route_local_rank ?? "—");
  $("#detailContent").innerHTML = `<p class="eyebrow">INSPECTION SITE #${p.global_rank}</p>
    <h2>${escapeHtml(displayRoad(p))}</h2><span class="detail-priority">${priorityLabel(p.global_rank)}</span>
    <div class="detail-grid"><div><span>From search center</span>${formatDistance(distanceMeters(state.center, p))}</div>
    <div><span>Inspection</span>${observation ? statusLabel(observation.status) : "Not inspected"}</div>
    <div><span>Latitude</span>${p.latitude.toFixed(6)}</div><div><span>Longitude</span>${p.longitude.toFixed(6)}</div></div>
    <h3>Why inspect here?</h3><ul class="why">${lines.map((s) => "<li>" + escapeHtml(s) + "</li>").join("")}</ul>
    <p class="result-count">A field visit is needed to confirm a culvert.</p>
    <button class="primary-action" id="recordInspection">Record field check</button>
    <details><summary>Technical details</summary><div class="technical-list">${info}<br>Candidate: ${escapeHtml(p.candidate_id)}<br>Site: ${escapeHtml(id)}<br>Source: ${escapeHtml(state.result.model?.display_name)}</div></details>`;
  $("#recordInspection").onclick = () => showView("field");
  $("#closeDetails").focus({ preventScroll: true });
}
function showView(name) {
  closeOverlays();
  if (name === "map") return showAreas();
  if (name === "field") {
    if (!state.result?.site_count)
      return showAreas("Choose an area, then select a site to record a field check.");
    if (state.selectedId) $("#fieldSiteSelect").value = state.selectedId;
    updateFieldSite();
    $("#tokenRow").classList.toggle("hidden", state.mode === "live");
    $("#fieldMessage").textContent = "";
  }
  $$(".header-link").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
  $("#" + name + "View").classList.remove("hidden");
  $("#" + name + "View .close-overlay").focus();
}
function closeOverlays() {
  $("#fieldView").classList.add("hidden");
  $("#aboutView").classList.add("hidden");
  $$(".header-link").forEach((button) =>
    button.classList.toggle("active", button.dataset.view === "map"),
  );
}
function populateFieldSites() {
  const select = $("#fieldSiteSelect");
  select.innerHTML = state.result.sites.features
    .map(
      (feature) =>
        `<option value="${escapeHtml(feature.properties.physical_site_id)}">#${feature.properties.global_rank} · ${escapeHtml(displayRoad(feature.properties))}</option>`,
    )
    .join("");
  updateFieldSite();
}
function updateFieldSite() {
  if (!state.result) return;
  const select = $("#fieldSiteSelect");
  const feature =
    state.result.sites.features.find((item) => item.properties.physical_site_id === select.value) ||
    state.result.sites.features[0];
  if (!feature) return;
  const p = feature.properties;
  select.value = p.physical_site_id;
  $("#fieldSiteSummary").innerHTML =
    `<strong>#${p.global_rank} · ${escapeHtml(displayRoad(p))}</strong><br>${Number(p.latitude).toFixed(6)}, ${Number(p.longitude).toFixed(6)} · ${priorityLabel(p.global_rank)}`;
  const form = $("#fieldForm");
  form.elements.latitude.value = p.latitude;
  form.elements.longitude.value = p.longitude;
}
function exportCsv() {
  if (!state.result) return;
  download(
    "culvert-ai-nearby.csv",
    rowsToCsv(safeExportRows(state.result.sites.features, state.observations)),
    "text/csv",
  );
  toggleExport(false);
}
function exportGeoJSON() {
  if (!state.result) return;
  download(
    "culvert-ai-nearby.geojson",
    JSON.stringify(exportGeoJson(state.result.sites.features, state.observations), null, 2),
    "application/geo+json",
  );
  toggleExport(false);
}
function statusLabel(status) {
  return (
    { confirmed_culvert: "Culvert found", no_culvert: "No culvert", uncertain: "Uncertain" }[status] ||
    "Inspected"
  );
}
function formatNumber(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(4) : "—";
}
function formatDistance(meters) {
  return meters < 1000 ? `${Math.round(meters)} m` : `${(meters / 1609.344).toFixed(1)} mi`;
}
function escapeHtml(value) {
  return String(value ?? "").replace(
    /[&<>'"]/g,
    (character) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;" })[character],
  );
}
function download(filename, content, type) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([content], { type }));
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function displayRoad(p) {
  const road = p.road_name || p.route_id;
  return road && !/^\d+$/.test(road) ? road : "Unnamed road";
}
async function saveFieldResult(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const feature = state.result?.sites.features.find(
    (f) => String(f.properties.physical_site_id) === $("#fieldSiteSelect").value,
  );
  if (!feature) return;
  const p = feature.properties;
  const payload = {
    ...Object.fromEntries(new FormData(form)),
    observation_id: "inspection_" + p.physical_site_id,
    physical_site_id: p.physical_site_id,
    candidate_id: p.candidate_id,
    road_name: displayRoad(p),
    predicted_latitude: p.latitude,
    predicted_longitude: p.longitude,
    priority_rank: p.global_rank,
    priority_bucket: priorityLabel(p.global_rank),
    source: "culvert_ai_field_mode",
  };
  const token = $("#accessToken").value.trim();
  const headers = { "content-type": "application/json" };
  if (token) headers.authorization = "Bearer " + token;
  const message = $("#fieldMessage");
  message.textContent = "Saving…";
  try {
    const response = await fetch("/api/observations", {
      method: "POST",
      headers,
      body: JSON.stringify(payload),
    });
    if (response.status === 401) {
      $("#tokenRow").classList.remove("hidden");
      throw new Error("Enter a valid inspector access token to save your review.");
    }
    if (!response.ok)
      throw new Error(
        "This field check was not saved. Please check your reviewer access or contact the project team.",
      );
    const data = await response.json();
    if (data.storage === "memory" || data.warning)
      throw new Error("Review storage is unavailable. This field check was not saved.");
    state.observations.set(String(p.physical_site_id), payload);
    message.textContent = "Field check saved.";
    renderResultsList();
  } catch (error) {
    message.textContent = error.message;
  }
}
