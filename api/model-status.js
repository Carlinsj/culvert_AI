import { requireMethod, sendJson } from "./_lib/http.js";

export default function handler(request, response) {
  if (!requireMethod(request, response, ["GET"])) return;
  // The deployment serves saved predictions. Only the GIS server runs live inference.
  sendJson(response, { ready: false, mode: "published", areas_url: "/data/supported-areas.json" });
}
