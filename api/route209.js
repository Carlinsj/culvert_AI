import { requireFeedbackWriteAuth } from "./_lib/auth.js";
import { readJsonBody, requireMethod, sendJson, sendError } from "./_lib/http.js";
import { routeState, reviews, saveReview, requestTraining, experimentalPredictions } from "./_lib/route209.js";

export default async function handler(request, response) {
  if (!requireMethod(request, response, ["GET", "POST"])) return;
  const action = new URL(request.url, "http://localhost").searchParams.get("action") || "state";
  try {
    if (request.method === "GET" && action === "experimental") return sendJson(response, await experimentalPredictions());
    if (request.method === "GET" && action === "optimized") return sendJson(response, await experimentalPredictions("optimized"));
    if (request.method === "GET" && ["precision", "precision-audit", "top250"].includes(action)) return sendJson(response, await experimentalPredictions(action));
    if (request.method === "GET" && action === "state") return sendJson(response, await routeState());
    if (!requireFeedbackWriteAuth(request, response)) return;
    if (request.method === "GET" && action === "reviews") return sendJson(response, { reviews: await reviews() });
    if (request.method === "POST" && action === "review") {
      // Vercel may supply an already parsed body; local HTTP uses the stream.
      let payload;
      if (request.body !== undefined) {
        const serialized = typeof request.body === "string" ? request.body : JSON.stringify(request.body);
        if (Buffer.byteLength(serialized) > 16384) throw new Error("Review body is too large.");
        payload = typeof request.body === "string" ? JSON.parse(serialized) : request.body;
      } else payload = await readJsonBody(request, 16384);
      const review = await saveReview(payload);
      let retraining;
      try { retraining = await requestTraining(); }
      catch { retraining = { status: "trigger_failed", note: "Review saved; retraining needs a retry." }; }
      return sendJson(response, { review, retraining, persisted: true }, 201);
    }
    if (request.method === "POST" && action === "retrain") return sendJson(response, await requestTraining(), 202);
    sendError(response, 404, "Unknown Route 209 action.");
  } catch (error) { sendError(response, error.status || (request.method === "GET" ? 503 : 400), error.message); }
}
