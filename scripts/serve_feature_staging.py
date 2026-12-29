"""Separate Leaflet localization/ruler staging. Stop this server to roll back."""

import argparse
import json
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.serve_hydrology_staging import Handler as BaseHandler  # noqa:E402
from staging.feature_service import analyze  # noqa:E402


def benchmark_payload():
    path = ROOT / "reports/experiments/anti_saturation_validation_20261017/ui_benchmark.json"
    if not path.exists():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text())
    payload["full_population"] = [
        {
            "id": "existing_baseline_rf",
            "label": "Original RF",
            "sites": 13065,
            "matches": 347,
            "recall": 347 / 847,
        },
        {
            "id": "v3_physical_feature_model",
            "label": "v3 RF",
            "sites": 68302,
            "matches": 672,
            "recall": 672 / 847,
        },
    ]
    v4_path = ROOT / "reports/experiments/physical_ranker_v4_20261019/retrieval_metrics.csv"
    if v4_path.exists():
        import pandas as pd

        metrics = pd.read_csv(v4_path)
        challenger = metrics.loc[metrics.model.eq("v4_physical_ranker")]
        for budget, row in (
            challenger.loc[challenger.budget.ne("full_population")].set_index("budget").iterrows()
        ):
            key = str(int(float(budget)))
            if key in payload["budgets"]:
                payload["budgets"][key]["v4_physical_ranker"] = {
                    "matches": int(row.matched),
                    "recall": float(row.recall),
                    "matches_per_1000": float(row.matches_per_1000),
                    "median_distance_m": float(row.median_distance_m),
                }
        full = challenger.loc[challenger.budget.eq("full_population")].iloc[0]
        payload["full_population"].append(
            {
                "id": "v4_physical_ranker",
                "label": "v4 challenger",
                "sites": int(full.stops),
                "matches": int(full.matched),
                "recall": float(full.recall),
            }
        )
    v5_path = ROOT / "reports/experiments/baseline_preserving_v5_20261019/retrieval_metrics.csv"
    if v5_path.exists():
        import pandas as pd

        metrics = pd.read_csv(v5_path)
        challenger = metrics.loc[metrics.model.eq("original_population_v5_reranker")]
        for budget, row in (
            challenger.loc[challenger.budget.ne("full_population")].set_index("budget").iterrows()
        ):
            key = str(int(float(budget)))
            if key in payload["budgets"]:
                payload["budgets"][key]["v5_baseline_preserving"] = {
                    "matches": int(row.matched),
                    "recall": float(row.recall),
                    "matches_per_1000": float(row.matches_per_1000),
                    "median_distance_m": float(row.median_distance_m),
                }
        full = challenger.loc[challenger.budget.eq("full_population")].iloc[0]
        payload["full_population"].append(
            {
                "id": "v5_baseline_preserving",
                "label": "v5 baseline-preserving",
                "sites": int(full.stops),
                "matches": int(full.matched),
                "recall": float(full.recall),
            }
        )
    v6_path = (
        ROOT / "reports/experiments/final_physical_optimization_20261019/fixed_budget_metrics.csv"
    )
    if v6_path.exists():
        import pandas as pd

        metrics = pd.read_csv(v6_path)
        challenger = metrics.loc[metrics.system.eq("v6_compact_physical")]
        for budget, row in (
            challenger.loc[challenger.budget_label.ne("full")].set_index("budget").iterrows()
        ):
            key = str(int(float(budget)))
            if key in payload["budgets"]:
                payload["budgets"][key]["v6_compact_physical"] = {
                    "matches": int(row.matched),
                    "recall": float(row.recall),
                    "matches_per_1000": float(row.matches_per_1000),
                    "median_distance_m": float(row.median_localization_error_m),
                }
        full = challenger.loc[challenger.budget_label.eq("full")].iloc[0]
        payload["full_population"].append(
            {
                "id": "v6_compact_physical",
                "label": "v6 compact physical",
                "sites": int(full.predicted_sites),
                "matches": int(full.matched),
                "recall": float(full.recall),
            }
        )
    return payload


class Handler(BaseHandler):
    def route209_request(self, method):
        """Same Node handler/storage as deployment; bounded same-origin bridge."""
        import subprocess
        import os
        import shutil

        try:
            payload = None
            if method == "POST":
                origin = self.headers.get("Origin")
                if origin and urlparse(origin).netloc != self.headers.get("Host"):
                    return self.respond(403, {"error": "Same-origin requests only"})
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 16384:
                    return self.respond(400, {"error": "Invalid request size"})
                payload = json.loads(self.rfile.read(size))
            request = {"method": method, "url": self.path, "body": payload,
                       "headers": {"authorization": self.headers.get("Authorization", "")}}
            node = os.environ.get("CULVERT_NODE_BIN") or shutil.which("node")
            if not node:
                installed = sorted((Path.home() / ".nvm/versions/node").glob("v*/bin/node"),
                                   key=lambda p: tuple(int(v) for v in p.parents[1].name[1:].split(".")))
                node = str(installed[-1]) if installed else "node"
            completed = subprocess.run(
                [node, str(ROOT / "scripts/route209_bridge.mjs")],
                input=json.dumps(request), capture_output=True, text=True,
                cwd=ROOT, timeout=25, check=True,
            )
            result = json.loads(completed.stdout)
            return self.respond(result["status"], result["body"])
        except (ValueError, subprocess.SubprocessError) as error:
            self.log_error("Route 209 request failed: %r", error)
            return self.respond(503, {"error": "Route 209 service unavailable. Retry shortly."})

    def respond(self, status, payload, content_type="application/json"):
        # Navigation/reloads can disconnect while a read-only analysis finishes.
        # Do not turn an expected closed socket into a second 500 write.
        try:
            return super().respond(status, payload, content_type)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def do_GET(self):
        parsed_route = urlparse(self.path).path
        if parsed_route == "/api/route209":
            return self.route209_request("GET")
        route_assets = {"/route209.html", "/route209.js", "/route209-core.js", "/route209.css"}
        if parsed_route in route_assets or parsed_route.startswith("/data/route209/"):
            asset = (ROOT / "web" / parsed_route.lstrip("/")).resolve()
            if not asset.is_relative_to((ROOT / "web").resolve()) or not asset.is_file():
                return self.respond(404, {"error": "Not found"})
            import mimetypes
            return self.respond(200, asset.read_bytes(), mimetypes.guess_type(str(asset))[0] or "application/json")
        if urlparse(self.path).path == "/api/research/region8-field-campaign":
            try:
                from staging.field_campaign_service import campaign

                return self.respond(200, campaign())
            except (ValueError, KeyError, FileNotFoundError) as error:
                return self.respond(400, {"error": str(error)})
        if urlparse(self.path).path.startswith("/api/research/region8-review"):
            try:
                from staging.region8_review_service import (
                    export_reviews,
                    preview,
                    queue,
                    site,
                    summary,
                )

                parsed = urlparse(self.path)
                query = parse_qs(parsed.query)
                action = parsed.path.rsplit("/", 1)[-1]
                if query.get("campaign") == ["anchors"]:
                    from staging import anchor_acquisition_service as anchors

                    candidate_id = query.get("candidate", [""])[0]
                    if action == "queue":
                        return self.respond(200, anchors.queue())
                    if action == "site":
                        return self.respond(200, anchors.site(candidate_id))
                    if action == "preview":
                        return self.respond(
                            200, anchors.preview(candidate_id, query.get("kind", ["terrain"])[0]), "image/png"
                        )
                    return self.respond(404, {"error": "Unknown anchor acquisition action"})
                if action == "summary":
                    return self.respond(200, summary())
                if action == "queue":
                    return self.respond(
                        200,
                        queue(
                            int(query.get("limit", ["75"])[0]),
                            int(query.get("offset", ["0"])[0]),
                            query.get("class", ["ALL"])[0],
                        ),
                    )
                if action == "site":
                    return self.respond(200, site(query.get("candidate", [""])[0]))
                if action == "preview":
                    return self.respond(
                        200,
                        preview(query.get("candidate", [""])[0], query.get("kind", ["30m"])[0]),
                        "image/png",
                    )
                if action == "export":
                    kind = query.get("format", ["csv"])[0]
                    return self.respond(
                        200,
                        export_reviews(kind),
                        "text/csv" if kind == "csv" else "application/x-ndjson",
                    )
                return self.respond(404, {"error": "Not found"})
            except (ValueError, KeyError, FileNotFoundError) as error:
                return self.respond(400, {"error": str(error)})
        if urlparse(self.path).path.startswith("/api/research/aerial/"):
            try:
                from staging.aerial_service import status, preview, download

                query = parse_qs(urlparse(self.path).query)
                job = query.get("job", [""])[0]
                action = urlparse(self.path).path.rsplit("/", 1)[-1]
                if action == "status":
                    return self.respond(200, status(job))
                if action == "preview":
                    return self.respond(
                        200,
                        preview(
                            job,
                            query.get("candidate", [""])[0],
                            int(query.get("context", ["30"])[0]),
                        ),
                        "image/png",
                    )
                if action == "export":
                    kind = query.get("format", ["csv"])[0]
                    return self.respond(
                        200,
                        download(job, kind),
                        "text/csv" if kind == "csv" else "application/geo+json",
                    )
                return self.respond(404, {"error": "Not found"})
            except (ValueError, KeyError, FileNotFoundError) as error:
                return self.respond(400, {"error": str(error)})
        if urlparse(self.path).path == "/api/research/false-positive-analysis":
            try:
                query = parse_qs(urlparse(self.path).query)
                route = query.get("route", ["ALL"])[0]
                budget = int(query.get("budget", ["125"])[0])
                from staging.v7_false_positive_analysis import false_positive_analysis

                return self.respond(200, false_positive_analysis(route, budget))
            except (ValueError, KeyError, TypeError, OverflowError) as error:
                return self.respond(400, {"error": str(error)})
            except Exception as error:
                self.log_error("False-positive analysis failed:%r", error)
                return self.respond(
                    500,
                    {"error": "False-positive analysis failed; frozen v7 remains unchanged."},
                )
        if urlparse(self.path).path == "/api/research/comparison/options":
            from staging.comparison_service import options

            return self.respond(200, options())
        if urlparse(self.path).path == "/api/research/anti-saturation":
            try:
                payload = benchmark_payload()
            except FileNotFoundError:
                return self.respond(503, {"error": "Anti-saturation benchmark is unavailable."})
            return self.respond(200, payload)
        if urlparse(self.path).path == "/api/research/inventory":
            # Explicit diagnostic overlay only. Neither inference path reads it.
            import geopandas as gpd
            from staging.hydrology_service import geojson

            path = ROOT / "reports/experiments/summer_inventory_20261016/inventory_coverage.parquet"
            if not path.exists():
                return self.respond(503, {"error": "Summer inventory diagnostic is unavailable."})
            frame = gpd.read_parquet(path)
            audit = (
                ROOT
                / "reports/experiments/physical_discovery_20261016/all_959_record_diagnosis.csv"
            )
            if not audit.exists():
                return self.respond(
                    503, {"error": "Summer inventory coverage audit is unavailable."}
                )
            import pandas as pd

            coverage = pd.read_csv(audit)[["record_id", "query_success"]]
            frame = frame.merge(coverage, on="record_id", validate="one_to_one")
            frame["x_m"] = frame.geometry.x
            frame["y_m"] = frame.geometry.y
            return self.respond(
                200,
                geojson(
                    frame,
                    [
                        "record_id",
                        "source_excel_row",
                        "Latitude",
                        "Longitude",
                        "Region",
                        "Route",
                        "Team",
                        "Culvert ID",
                        "supported",
                        "query_success",
                        "x_m",
                        "y_m",
                    ],
                ),
            )
        paths = {
            "/": "index.html",
            "/app.js": "app.js",
            "/core.js": "core.js",
            "/comparison.js": "comparison.js",
            "/comparison.css": "comparison.css",
            "/false-positive.js": "false-positive.js",
            "/aerial.js": "aerial.js",
            "/ruler.js": "ruler.js",
            "/review.js": "review.js",
            "/styles.css": "styles.css",
        }
        name = paths.get(urlparse(self.path).path)
        if not name:
            return self.respond(404, {"error": "Not found"})
        mime = (
            "text/html"
            if name.endswith("html")
            else "text/css"
            if name.endswith("css")
            else "application/javascript"
        )
        self.respond(200, (ROOT / "staging/feature_web" / name).read_bytes(), mime)

    def do_POST(self):
        if urlparse(self.path).path == "/api/route209":
            return self.route209_request("POST")
        review_request = urlparse(self.path)
        if review_request.path == "/api/research/region8-review/decision":
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 16384:
                    raise ValueError("Invalid request size")
                origin = self.headers.get("Origin")
                if origin and urlparse(origin).netloc != self.headers.get("Host"):
                    return self.respond(403, {"error": "Same-origin requests only"})
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError("Expected an object")
                if parse_qs(review_request.query).get("campaign") == ["anchors"]:
                    from staging.anchor_acquisition_service import save_review as save_anchor_review

                    return self.respond(201, save_anchor_review(payload, self.headers.get("Authorization", "")))
                from staging.region8_review_service import save_review

                return self.respond(201, save_review(payload))
            except PermissionError as error:
                return self.respond(403, {"error": str(error)})
            except (ValueError, KeyError, TypeError) as error:
                return self.respond(400, {"error": str(error)})
        if self.path == "/api/research/aerial":
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 4096:
                    raise ValueError("Invalid request size")
                # Browser requests must originate from this loopback application.
                origin = self.headers.get("Origin")
                if origin and urlparse(origin).netloc != self.headers.get("Host"):
                    return self.respond(403, {"error": "Same-origin requests only"})
                from staging.aerial_service import create_job

                return self.respond(202, {"job": create_job(json.loads(self.rfile.read(size)))})
            except (ValueError, KeyError, TypeError) as error:
                return self.respond(400, {"error": str(error)})
        if self.path == "/api/research/comparison":
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 4096:
                    raise ValueError("Invalid request size")
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError("Expected an object")
                from staging.comparison_service import compare

                return self.respond(200, compare(payload))
            except (ValueError, KeyError, TypeError, OverflowError) as error:
                return self.respond(400, {"error": str(error)})
            except Exception as error:
                self.log_error("Comparison failed:%r", error)
                return self.respond(
                    500, {"error": "Comparison failed; production remains unchanged."}
                )
        if self.path != "/api/analysis/nearby":
            return self.respond(404, {"error": "Not found"})
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 4096:
                raise ValueError("Invalid request size")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("Expected an object")
            location = data.get("location", data)
            if data.get("mode") == "physical_discovery":
                from staging.discovery_service import analyze as physical_analysis

                result = physical_analysis(
                    location["latitude"],
                    location["longitude"],
                    data.get("radius_m", 1500),
                    data.get("policy", "dynamic_route_z"),
                )
            else:
                result = analyze(
                    location["latitude"],
                    location["longitude"],
                    data.get("radius_m", 1500),
                    data.get("policy", "dynamic_route_z"),
                    data.get("mode", "feature"),
                    data.get("grouping", "legacy20"),
                )
            self.respond(200, result)
        except FileNotFoundError:
            self.respond(
                503,
                {"error": "Required experimental v2 assets unavailable;no frozen model fallback."},
            )
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            self.respond(400, {"error": str(error)})
        except Exception as error:
            self.log_error("Feature analysis failed:%r", error)
            self.respond(
                500, {"error": "Experimental analysis failed;production remains unchanged."}
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8096)
    args = parser.parse_args()
    print(f"Feature localization staging only:http://{args.host}:{args.port}", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
