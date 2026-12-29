import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  exportGeoJson,
  filterSites,
  priorityLabel,
  rowsToCsv,
  safeExportRows,
} from "../web/product-core.js";

const features = Array.from({ length: 300 }, (_, index) => ({
  type: "Feature",
  geometry: { type: "Point", coordinates: [-74, 42] },
  properties: {
    global_rank: index + 1,
    route_id: index % 2 ? "Unseen Road" : "Main Street",
    latitude: 42,
    longitude: -74,
    flow_c_score: 0.8,
    route_z_score: 1.2,
    candidate_id: `candidate-${index}`,
    physical_site_id: `site-${index}`,
    known_culvert_distance_m: 2,
    ground_truth_label: 1,
  },
}));

for (const limit of [25, 50, 100, 250]) assert.equal(filterSites(features, { limit }).length, limit);
assert.equal(filterSites(features, { limit: "all" }).length, 300);
const roadFiltered = filterSites(features, { limit: "all", road: "unseen" });
assert.deepEqual(
  roadFiltered.slice(0, 3).map((item) => item.properties.global_rank),
  [2, 4, 6],
);
assert.equal(priorityLabel(25), "High Priority");
assert.equal(priorityLabel(26), "Medium Priority");

const observations = new Map([["site-0", { status: "confirmed_culvert" }]]);
const rows = safeExportRows(features.slice(0, 1), observations);
assert.equal(rows[0].inspection_status, "confirmed_culvert");
assert.equal(rows[0].recommendation_tier, "review");
assert.ok(!("ground_truth_label" in rows[0]));
assert.ok(!("known_culvert_distance_m" in rows[0]));
assert.match(rowsToCsv(rows), /inspection_status/);
const geojson = exportGeoJson(features.slice(0, 1), observations);
assert.equal(geojson.features[0].properties.global_rank, 1);
assert.ok(!JSON.stringify(geojson).includes("ground_truth"));
assert.equal(geojson.features[0].properties.recommendation_tier, "review");
const html = readFileSync(new URL("../web/index.html", import.meta.url), "utf8");
assert.match(html, /Use my location/);
assert.match(html, /Analyze this area/);
assert.ok(!html.includes('id="roadFile"'));
console.log("Verified product filters, preserved ranks, field status, and safe exports.");

const { coordinates, distanceMeters, matchesArea, nearbyFindings, savedArea } = await import(
  "../web/coverage.js"
);
const { default: nearby } = await import("../api/analysis/nearby.js");
const { default: status } = await import("../api/model-status.js");
const { areas } = JSON.parse(readFileSync("web/data/supported-areas.json", "utf8"));
assert.deepEqual(coordinates(" 41.88, -74.11 "), { latitude: 41.88, longitude: -74.11 });
for (const input of ["41,", "91, 50", "1, -182", ",", "a", "1,2,3"])
  assert.equal(coordinates(input), null);
assert.ok(areas.some((area) => matchesArea(area, "Route 209")));
for (const area of areas) {
  assert.ok(matchesArea(area, area.name));
  const pack = JSON.parse(readFileSync("web/data/areas/" + area.id + ".json", "utf8"));
  const results = savedArea(area, pack);
  assert.equal(results.site_count, 250);
  assert.equal(results.sites.features[0].properties.global_rank, 1);
  assert.equal(results.sites.features.at(-1).properties.global_rank, 250);
  assert.throws(() => savedArea(area, { ...pack, id: "other" }));
  assert.doesNotMatch(
    JSON.stringify(pack),
    /known_culvert|ground_truth|field_report|nysdot|training_label/i,
  );
}
const callAPI = async (handler, method, body) => {
  const res = {
    setHeader() {},
    end(raw) {
      this.data = JSON.parse(raw);
    },
  };
  await handler({ method, body }, res);
  return res;
};
const query = { latitude: 41.880519, longitude: -74.110507, radius_m: 4800 };
const mode = await callAPI(status, "GET");
assert.equal(mode.data.mode, "published");
assert.equal(mode.data.ready, false);
const selected = await callAPI(nearby, "POST", query);
const source = JSON.parse(readFileSync("web/data/findings.geojson", "utf8"));
assert.equal(selected.statusCode, 200);
assert.deepEqual(
  selected.data,
  JSON.parse(JSON.stringify(nearbyFindings(source, query, query.radius_m))),
);
assert.ok(selected.data.site_count > 0);
assert.equal(
  (await callAPI(nearby, "POST", JSON.stringify(query))).data.site_count,
  selected.data.site_count,
);
assert.equal((await callAPI(nearby, "POST", { latitude: 0, longitude: 0 })).data.site_count, 0);
assert.equal((await callAPI(nearby, "POST", { ...query, latitude: 91 })).statusCode, 400);
assert.equal((await callAPI(nearby, "POST", { ...query, radius_m: 100000 })).statusCode, 400);
assert.equal((await callAPI(nearby, "POST", "{")).statusCode, 400);
assert.equal((await callAPI(nearby, "GET")).statusCode, 405);
const rowsInRadius = selected.data.sites.features;
rowsInRadius.forEach(({ properties: p }, i) => {
  assert.equal(p.global_rank, i + 1);
  assert.ok(distanceMeters(p, query) <= query.radius_m);
  assert.ok(i === 0 || p.county_rank > rowsInRadius[i - 1].properties.county_rank);
});
assert.doesNotMatch(JSON.stringify(selected.data), /ground_truth|is_known|field_report|dist_to_known/);
console.log("Verified named areas, published data, inputs, coverage and deployed map routes.");
