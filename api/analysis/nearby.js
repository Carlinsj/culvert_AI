import { readFile } from "node:fs/promises";
import { readJsonBody, requireMethod, sendError, sendJson } from "../_lib/http.js";
import { nearbyFindings } from "../../web/coverage.js";

let county;
export default async function handler(request, response) {
  if (!requireMethod(request, response, ["POST"])) return;
  let point;
  try {
    point =
      typeof request.body === "string"
        ? JSON.parse(request.body)
        : (request.body ?? (await readJsonBody(request, 4096)));
  } catch {
    return sendError(response, 400, "Enter a location and search radius.");
  }
  try {
    county ??= JSON.parse(await readFile("web/data/findings.geojson", "utf8"));
    sendJson(response, nearbyFindings(county, point, point?.radius_m ?? 4800));
  } catch (error) {
    if (error instanceof RangeError) return sendError(response, 400, error.message);
    sendError(response, 503, "County results are unavailable. Try a listed area.");
  }
}
