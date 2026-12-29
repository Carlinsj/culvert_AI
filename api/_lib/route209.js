import { createHash, randomUUID } from "node:crypto";
import { readFile, readdir, mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { spawn } from "node:child_process";
import { get, put, list } from "@vercel/blob";
import { blobConfigured } from "./feedback.js";

const ROOT = process.cwd();
const PREFIX = "culvert-ai/route209/";
const localRoot = () => process.env.CULVERT_ROUTE209_LOCAL_DIR || path.join(ROOT, "data/route209/review-store");
const deployed = () => Boolean(process.env.VERCEL || process.env.VERCEL_ENV);
const jsonFile = async (file) => JSON.parse(await readFile(file, "utf8"));
const clean = (value, length = 2000) => String(value ?? "").trim().slice(0, length);

export async function baseline() {
  return jsonFile(path.join(ROOT, "web/data/route209/baseline.geojson"));
}

export function latestReviews(events) {
  const current = new Map();
  for (const item of [...events].sort((a, b) => a.saved_at.localeCompare(b.saved_at) || a.event_id.localeCompare(b.event_id))) current.set(item.site_id, item);
  return [...current.values()].sort((a, b) => a.site_id.localeCompare(b.site_id));
}

export function fingerprint(reviews) {
  return createHash("sha256").update(JSON.stringify(reviews.map(r => r.event_id).sort())).digest("hex");
}

async function readBlob(key) {
  try {
    const result = await get(PREFIX + key, { access: "private", useCache: false });
    return result?.stream ? JSON.parse(await new Response(result.stream).text()) : null;
  } catch (error) {
    if (error.name === "BlobNotFoundError") return null;
    throw error;
  }
}

export async function reviews() {
  let events = [];
  if (blobConfigured()) {
    let cursor;
    do {
      const page = await list({ prefix: PREFIX + "reviews/", cursor, limit: 1000 });
      // Bound simultaneous reads; each event has its own immutable object.
      for (let i = 0; i < page.blobs.length; i += 12) {
        events.push(...await Promise.all(page.blobs.slice(i, i + 12).map(b => readBlob(b.pathname.slice(PREFIX.length)))));
      }
      cursor = page.hasMore ? page.cursor : undefined;
    } while (cursor);
  } else if (!deployed()) {
    const directory = path.join(localRoot(), "reviews");
    const names = await readdir(directory).catch(error => { if (error.code === "ENOENT") return []; throw error; });
    events = await Promise.all(names.filter(n => /^[a-f0-9-]+\.json$/.test(n)).map(n => jsonFile(path.join(directory, n))));
  }
  return latestReviews(events.filter(Boolean));
}

export function distanceToRoad(longitude, latitude, roads) {
  const xScale = 111320 * Math.cos(latitude * Math.PI / 180), yScale = 111320;
  let best = Infinity;
  for (const feature of roads.features) {
    const lines = feature.geometry.type === "MultiLineString" ? feature.geometry.coordinates : [feature.geometry.coordinates];
    for (const line of lines) for (let i = 1; i < line.length; i++) {
      const a = [(line[i-1][0]-longitude)*xScale, (line[i-1][1]-latitude)*yScale];
      const b = [(line[i][0]-longitude)*xScale, (line[i][1]-latitude)*yScale];
      const dx=b[0]-a[0], dy=b[1]-a[1], d=dx*dx+dy*dy;
      const t=d ? Math.max(0, Math.min(1, -(a[0]*dx+a[1]*dy)/d)) : 0;
      best=Math.min(best,Math.hypot(a[0]+t*dx,a[1]+t*dy));
    }
  }
  return best;
}

export function validateReview(payload, predictions, roads, previous = []) {
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) throw new Error("Review must be an object.");
  if (!["confirmed_culvert", "no_culvert", "uncertain"].includes(payload.status)) throw new Error("Choose confirm, reject, or uncertain.");
  if (!["field", "imagery"].includes(payload.evidence_basis)) throw new Error("Choose field or imagery evidence.");
  if (!clean(payload.reviewer, 120)) throw new Error("Reviewer name is required.");
  if (!clean(payload.notes)) throw new Error("Describe the evidence for this decision.");
  let site_id = clean(payload.site_id, 120), coordinate, origin;
  const prediction = predictions.features.find(f => f.properties.site_id === site_id);
  const existing = previous.find(r => r.site_id === site_id);
  if (prediction) { coordinate = prediction.geometry.coordinates; origin = "prediction"; }
  else if (existing?.origin === "manual") { coordinate = [existing.longitude, existing.latitude]; origin = "manual"; }
  else {
    if (site_id) throw new Error("Unknown prediction; refresh the route before reviewing.");
    if ([payload.longitude, payload.latitude].some(v => v === null || v === undefined || String(v).trim() === "")) throw new Error("Valid coordinates are required.");
    coordinate = [Number(payload.longitude), Number(payload.latitude)];
    if (!coordinate.every(Number.isFinite) || Math.abs(coordinate[0]) > 180 || Math.abs(coordinate[1]) > 90) throw new Error("Valid coordinates are required.");
    if (distanceToRoad(...coordinate, roads) > 50) throw new Error("Added points must be within 50 metres of the covered Route 209 road.");
    const near = [...predictions.features.map(f => ({ site_id: f.properties.site_id, longitude: f.geometry.coordinates[0], latitude: f.geometry.coordinates[1] })), ...previous.filter(r => r.origin === "manual")]
      .find(r => Math.hypot((r.longitude-coordinate[0])*111320*Math.cos(coordinate[1]*Math.PI/180),(r.latitude-coordinate[1])*111320) < 3);
    if (near) throw new Error(`A site already exists within 3 metres (${near.site_id}). Review that site instead.`);
    site_id = "manual_" + randomUUID(); origin = "manual";
  }
  return {
    event_id: randomUUID(), saved_at: new Date().toISOString(), site_id, origin,
    longitude: coordinate[0], latitude: coordinate[1], status: payload.status,
    evidence_basis: payload.evidence_basis, reviewer: clean(payload.reviewer, 120), notes: clean(payload.notes),
    photo_reference: clean(payload.photo_reference, 500),
    training_eligible: payload.status === "confirmed_culvert" || (payload.status === "no_culvert" && payload.evidence_basis === "field"),
    baseline_id: predictions.metadata.baseline_id,
  };
}

export async function saveReview(payload) {
  if (deployed() && !blobConfigured()) throw Object.assign(new Error("Persistent storage is not configured. No review was saved."), { status: 503 });
  const [predictions, roads, previous] = await Promise.all([baseline(), jsonFile(path.join(ROOT,"web/data/route209/roads.geojson")), reviews()]);
  if (!deployed()) {
    const known = new Set(predictions.features.map(f => f.properties.site_id));
    for (const variant of ["experimental", "optimized", "precision"]) {
      let collection;
      try { collection = await experimentalPredictions(variant); }
      catch (error) { if (error.code === "ENOENT") continue; throw error; }
      for (const feature of collection.features) if (!known.has(feature.properties.site_id)) {
        predictions.features.push(feature); known.add(feature.properties.site_id);
      }
    }
  }
  const event = validateReview(payload, predictions, roads, previous);
  const key = `reviews/${event.event_id}.json`;
  if (blobConfigured()) await put(PREFIX + key, JSON.stringify(event), { access: "private", addRandomSuffix: false, allowOverwrite: false, contentType: "application/json" });
  else {
    await mkdir(path.join(localRoot(), "reviews"), { recursive: true });
    await writeFile(path.join(localRoot(), key), JSON.stringify(event), { flag: "wx" });
  }
  return event;
}

export async function experimentalPredictions(variant = "experimental") {
  if (deployed()) throw Object.assign(new Error("Experimental predictions are local only."), {status:404});
  const files = { experimental: "route209_accuracy_improvement/experimental.geojson", optimized: "route209_ranking_optimization/predictions.geojson", precision: "route209_precision_optimization/predictions.geojson", "precision-audit": "route209_precision_optimization/candidate_audit.json", top250: "route209_top250_ranking/predictions.geojson" };
  if (!Object.hasOwn(files, variant)) throw Object.assign(new Error("Unknown local experiment."), {status:404});
  const data = await jsonFile(path.join(ROOT, "reports/experiments", files[variant]));
  if (variant === "top250" && data.metadata?.promotion_eligible !== true) throw Object.assign(new Error("This ordering did not meet the staging criteria."), {status:404});
  return data;
}

export async function modelState() {
  if (blobConfigured()) return await readBlob("model-state.json") || { status: "not_trained" };
  if (deployed()) return { status: "storage_not_configured" };
  return jsonFile(path.join(localRoot(), "model-state.json")).catch(error => { if (error.code === "ENOENT") return { status: "not_trained" }; throw error; });
}

export async function requestTraining() {
  const current = await reviews();
  if (!current.some(r => r.training_eligible)) return { status: "awaiting_verified_labels", note: "Saved. Uncertain reviews and imagery-only rejections do not become training labels." };
  const revision = fingerprint(current), state = await modelState();
  const campaign = (await baseline()).metadata.baseline_id;
  if (state.review_fingerprint === revision && state.baseline_id === campaign && state.status === "complete") return { status: "up_to_date" };
  if (!deployed() && !blobConfigured()) {
    const child = spawn(path.join(ROOT,".venv/bin/python"), [path.join(ROOT,"scripts/retrain_route209.py"), "--store", localRoot()], {
      cwd: ROOT, detached: true, stdio: "ignore", env: { ...process.env, PYTHONPATH: path.join(ROOT,"src") },
    });
    await new Promise((resolve,reject) => { child.once("spawn", resolve); child.once("error", reject); });
    child.unref();
    return { status: "queued", note: "Review saved. The local worker will train a versioned model and rescore the route." };
  }
  const url = process.env.CULVERT_ROUTE209_RETRAIN_WEBHOOK_URL;
  if (!url && process.env.CULVERT_ROUTE209_POLLING_WORKER === "1") return { status: "pending_worker", note: "Review saved; the configured polling worker will process the latest labels." };
  if (!url) return { status: "worker_not_configured", note: "Review saved durably. Connect the Route 209 training worker to process it." };
  try {
    const response = await fetch(url, { method: "POST", signal: AbortSignal.timeout(10000), headers: {
      "content-type": "application/json", "x-culvert-retrain-secret": process.env.CULVERT_ROUTE209_RETRAIN_WEBHOOK_SECRET || "",
    }, body: JSON.stringify({ route: "US209", review_fingerprint: revision, reason: "route209_review" }) });
    return { status: response.ok ? "queued" : "trigger_failed", note: response.ok ? "Review saved; training worker notified." : "Review saved; worker trigger failed. Retry retraining." };
  } catch { return { status: "trigger_failed", note: "Review saved; training worker could not be reached. Retry retraining." }; }
}

export async function routeState() {
  const [predictions, training] = await Promise.all([baseline(), modelState()]);
  const summary = { metadata: predictions.metadata, baseline_url: "/data/route209/baseline.geojson", persistence: blobConfigured() ? "vercel_blob" : deployed() ? "unavailable" : "local_disk" };
  if (training.status === "complete") {
    const current = await reviews();
    if (training.review_fingerprint !== fingerprint(current) || training.baseline_id !== predictions.metadata.baseline_id) {
      return { ...summary, training: { status: "stale", previous_model_version: training.model_version } };
    }
  }
  return { ...summary, training };
}
