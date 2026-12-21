#!/usr/bin/env python3
"""Prepare a diverse, evidence-first field campaign from the sealed review queue."""

from __future__ import annotations

import json
import math
import shutil
import sys
from collections import deque
from pathlib import Path
from xml.sax.saxutils import escape

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from culvert_ai.v11.common import atomic_json, sha  # noqa: E402

REVIEW = ROOT / "reports/experiments/region8_candidate_review"
OUTPUT = ROOT / "reports/experiments/region8_field_campaign"
ASSETS = OUTPUT / "site_assets"
PDF = ROOT / "output/pdf/region8_targeted_field_verification.pdf"
PROBABLE_COUNT = 8
ADDITIONAL_COUNT = 24


def choose_unique(
    frame,
    count,
    sort_columns,
    ascending,
    used,
    used_points,
    reason,
    segment_cap=1,
    minimum_separation_m=10,
):
    selected = []
    for row in frame.sort_values(sort_columns, ascending=ascending).itertuples():
        segment_count = sum(item.segment_id == row.segment_id for item in selected)
        distances = [
            math.hypot((row.latitude - latitude) * 111_000, (row.longitude - longitude) * 82_000)
            for latitude, longitude in used_points
        ]
        if (
            row.candidate_id in used
            or segment_count >= segment_cap
            or (distances and min(distances) < minimum_separation_m)
        ):
            continue
        selected.append(row)
        used.add(row.candidate_id)
        used_points.append((row.latitude, row.longitude))
        if len(selected) == count:
            break
    result = pd.DataFrame([row._asdict() for row in selected])
    if not result.empty:
        result["selection_stratum"] = reason
    return result


def select_sites(queue):
    probable = queue.loc[queue.review_class.eq("probable_culvert_requiring_review")].copy()
    if len(probable) != PROBABLE_COUNT:
        raise ValueError(f"Expected eight probable sites, found {len(probable)}")
    probable["selection_stratum"] = "probable_identity_resolution"
    used = set(probable.candidate_id)
    used_points = list(zip(probable.latitude, probable.longitude))
    pool = queue.loc[
        queue.priority_tier.eq("priority_review")
        & queue.review_class.eq("physically_plausible_unlabeled")
    ].copy()

    disagreement = choose_unique(
        pool.loc[pool.model_score_coverage.eq(3)],
        8,
        ["model_disagreement", "evidence_strength", "review_priority"],
        [False, False, True],
        used,
        used_points,
        "model_disagreement",
        segment_cap=4,
        minimum_separation_m=10,
    )
    strong = choose_unique(
        pool.loc[pool.nearest_inventory_m.gt(40)],
        9,
        ["evidence_strength", "nearest_inventory_m", "review_priority"],
        [False, False, True],
        used,
        used_points,
        "strong_physical_unlabeled",
    )

    # Contrast sites deliberately come from later priorities and varied terrain evidence.
    contrast_pool = pool.loc[pool.review_priority.ge(35)].copy()
    contrast_pool["terrain_bin"] = pd.qcut(
        contrast_pool.evidence_strength.rank(method="first"), 4, labels=False
    )
    contrast_parts = []
    for bin_id in range(4):
        part = choose_unique(
            contrast_pool.loc[contrast_pool.terrain_bin.eq(bin_id)],
            2,
            ["review_priority", "nearest_inventory_m"],
            [False, False],
            used,
            used_points,
            "terrain_contrast_control",
        )
        contrast_parts.append(part)
    contrast = pd.concat(contrast_parts, ignore_index=True)
    missing = 8 - len(contrast)
    if missing:
        fill = choose_unique(
            pool,
            missing,
            ["review_priority", "nearest_inventory_m"],
            [False, False],
            used,
            used_points,
            "terrain_contrast_control",
            segment_cap=3,
        )
        contrast = pd.concat([contrast, fill], ignore_index=True)

    selected = pd.concat([probable, disagreement, strong, contrast], ignore_index=True)
    selected = selected.drop(columns=["Index", "terrain_bin"], errors="ignore")
    if len(selected) != PROBABLE_COUNT + ADDITIONAL_COUNT:
        raise ValueError(f"Expected 32 selected sites, found {len(selected)}")
    selected["field_sequence"] = np.arange(1, len(selected) + 1)
    return selected


def travel_components(selected, radius_m=3500):
    transformer = Transformer.from_crs(4326, 32618, always_xy=True)
    x, y = transformer.transform(selected.longitude.to_numpy(), selected.latitude.to_numpy())
    xy = np.c_[x, y]
    tree = cKDTree(xy)
    graph = {i: set(tree.query_ball_point(xy[i], radius_m)) - {i} for i in range(len(xy))}
    components = []
    remaining = set(graph)
    while remaining:
        start = min(remaining)
        queue = deque([start])
        component = set()
        while queue:
            item = queue.popleft()
            if item in component:
                continue
            component.add(item)
            queue.extend(graph[item] - component)
        remaining -= component
        components.append(sorted(component))
    components.sort(key=lambda values: (-len(values), min(values)))
    group_map = {}
    for number, values in enumerate(components, 1):
        for value in values:
            group_map[value] = f"C{number:02d}"
    return pd.Series([group_map[i] for i in range(len(selected))], index=selected.index)


def corridor_plan(selected, candidates, roads):
    selected = selected.merge(
        candidates[["candidate_id", "road_chainage_m"]],
        on="candidate_id",
        how="left",
        validate="one_to_one",
    )
    road_lengths = (
        roads.assign(segment_length_m=roads.length).set_index("segment_id").segment_length_m
    )
    rows = []
    for (travel_group, segment_id), group in selected.groupby(["travel_group", "segment_id"]):
        route = str(group.route.iloc[0])
        length = float(road_lengths.get(segment_id, np.nan))
        chainage = pd.to_numeric(group.road_chainage_m, errors="coerce").dropna()
        if np.isfinite(length) and length <= 2000:
            survey_scope = f"Complete sealed segment {segment_id} (0-{length:.0f} m)"
            complete_interval_required = True
        elif len(chainage) >= 2:
            start = max(0, float(chainage.min()) - 100)
            end = (
                min(length, float(chainage.max()) + 100)
                if np.isfinite(length)
                else float(chainage.max()) + 100
            )
            survey_scope = f"Systematic interval {start:.0f}-{end:.0f} m chainage on {segment_id}"
            complete_interval_required = True
        else:
            center = float(chainage.iloc[0]) if len(chainage) else math.nan
            survey_scope = (
                f"Candidate-centered verification +/-150 m near chainage {center:.0f} m"
                if np.isfinite(center)
                else "Candidate-centered verification; segment chainage unavailable"
            )
            complete_interval_required = False
        site_count = len(group)
        rows.append(
            {
                "travel_group": travel_group,
                "segment_id": segment_id,
                "road_corridor": route,
                "selected_sites": site_count,
                "candidate_ids": "|".join(group.candidate_id),
                "survey_scope": survey_scope,
                "complete_interval_required_for_negative_labels": complete_interval_required,
                "estimated_field_minutes": int(
                    25 + site_count * 12 + (15 if complete_interval_required else 0)
                ),
                "training_use": "development_review_only",
                "independent_validation_reserved": False,
            }
        )
    return pd.DataFrame(rows).sort_values(["travel_group", "road_corridor", "segment_id"])


def write_gpx(frame, path):
    points = []
    for row in frame.itertuples():
        name = escape(f"{row.field_sequence:02d} {row.candidate_id}")
        description = escape(f"{row.travel_group} | {row.route} | {row.selection_stratum}")
        points.append(
            f'<wpt lat="{row.latitude:.8f}" lon="{row.longitude:.8f}"><name>{name}</name><desc>{description}</desc><type>Culvert review</type></wpt>'
        )
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<gpx version="1.1" creator="Culvert AI evidence review" xmlns="http://www.topografix.com/GPX/1/1">\n'
        + "\n".join(points)
        + "\n</gpx>\n"
    )


def write_kml(frame, path):
    placemarks = []
    for row in frame.itertuples():
        name = escape(f"{row.field_sequence:02d} {row.candidate_id}")
        description = escape(
            f"{row.travel_group}; {row.route}; {row.selection_stratum}; {row.unresolved_questions}"
        )
        placemarks.append(
            f"<Placemark><name>{name}</name><description>{description}</description><Point><coordinates>{row.longitude:.8f},{row.latitude:.8f},0</coordinates></Point></Placemark>"
        )
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>Region 8 targeted field verification</name>'
        + "".join(placemarks)
        + "</Document></kml>\n"
    )


def wrapped(canvas, text, x, y, width, font="Helvetica", size=8, leading=10, max_lines=None):
    words = str(text).split()
    lines, current = [], ""
    for word in words:
        trial = (current + " " + word).strip()
        if stringWidth(trial, font, size) <= width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    if max_lines and len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1][: max(0, len(lines[-1]) - 3)] + "..."
    canvas.setFont(font, size)
    for line in lines:
        canvas.drawString(x, y, line)
        y -= leading
    return y


def checkbox(canvas, x, y, label):
    canvas.rect(x, y - 7, 8, 8)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(x + 12, y - 6, label)


def create_pdf(selected, corridor, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    document = canvas.Canvas(str(path), pagesize=letter, pageCompression=1)
    document.setTitle("Region 8 Targeted Field Verification")
    document.setAuthor("Culvert AI research staging")
    width, height = letter
    green, purple, pale = (
        colors.HexColor("#174f3d"),
        colors.HexColor("#6c4f86"),
        colors.HexColor("#edf4ef"),
    )

    document.setFillColor(green)
    document.rect(0, height - 155, width, 155, fill=1, stroke=0)
    document.setFillColor(colors.white)
    document.setFont("Helvetica-Bold", 22)
    document.drawString(42, height - 62, "Region 8 Targeted Field Verification")
    document.setFont("Helvetica", 11)
    document.drawString(
        42, height - 84, "Evidence collection package - no model training or automatic labels"
    )
    document.setFillColor(colors.black)
    document.setFont("Helvetica-Bold", 13)
    document.drawString(42, height - 190, "Campaign scope")
    y = height - 214
    for line in [
        "32 sites: 8 probable identity-resolution sites plus 24 diverse comparison sites.",
        f"{selected.travel_group.nunique()} travel groups and {corridor.segment_id.nunique()} road segments.",
        f"Estimated field effort: {corridor.estimated_field_minutes.sum() / 60:.1f} team-hours, excluding long-distance travel.",
        "Absence may become a verified negative only after documented complete survey coverage.",
        "Previously unexposed complete corridors must be sealed for independent validation and excluded from training.",
    ]:
        y = wrapped(document, "- " + line, 54, y, width - 108, size=9, leading=13) - 5
    document.setFillColor(pale)
    document.roundRect(42, y - 98, width - 84, 88, 8, fill=1, stroke=0)
    document.setFillColor(colors.black)
    document.setFont("Helvetica-Bold", 11)
    document.drawString(54, y - 30, "Required provenance")
    document.setFont("Helvetica", 9)
    for index, line in enumerate(
        [
            "Reviewer name, date/time, field method, photos or record-plan reference",
            "Culvert presence/absence/uncertain, observed coordinates, location error",
            "Physical crossing identity and complete-survey interval when absence is claimed",
        ]
    ):
        document.drawString(60, y - 48 - index * 15, line)
    document.setFont("Helvetica", 8)
    document.drawRightString(width - 42, 28, "Culvert AI research staging | V7 remains default")
    document.showPage()

    document.setFont("Helvetica-Bold", 18)
    document.setFillColor(green)
    document.drawString(42, height - 50, "Travel groups and systematic intervals")
    document.setFillColor(colors.black)
    y = height - 78
    for row in corridor.itertuples():
        if y < 90:
            document.showPage()
            y = height - 50
        document.setFillColor(pale)
        document.roundRect(42, y - 50, width - 84, 46, 5, fill=1, stroke=0)
        document.setFillColor(colors.black)
        document.setFont("Helvetica-Bold", 9)
        document.drawString(
            50, y - 16, f"{row.travel_group} | {row.road_corridor} | {row.selected_sites} site(s)"
        )
        wrapped(document, row.survey_scope, 50, y - 30, width - 110, size=8, max_lines=2)
        document.drawRightString(width - 50, y - 16, f"~{row.estimated_field_minutes} min")
        y -= 57
    document.showPage()

    for site in selected.sort_values(["travel_group", "route", "field_sequence"]).itertuples():
        document.setFillColor(green)
        document.rect(0, height - 65, width, 65, fill=1, stroke=0)
        document.setFillColor(colors.white)
        document.setFont("Helvetica-Bold", 14)
        document.drawString(36, height - 30, f"{site.field_sequence:02d} | {site.candidate_id}")
        document.setFont("Helvetica", 9)
        document.drawString(
            36,
            height - 47,
            f"{site.travel_group} | {site.route} | {site.selection_stratum.replace('_', ' ')}",
        )
        document.drawRightString(
            width - 36, height - 47, f"{site.latitude:.7f}, {site.longitude:.7f}"
        )
        asset_dir = ASSETS / site.candidate_id
        image_y, image_h, image_w = height - 245, 155, 168
        for index, name in enumerate(
            ["imagery_30m.png", "imagery_100m.png", "terrain_drainage_150m.png"]
        ):
            document.drawImage(
                ImageReader(asset_dir / name),
                36 + index * 180,
                image_y,
                image_w,
                image_h,
                preserveAspectRatio=True,
                anchor="c",
            )
        document.setFillColor(colors.black)
        document.setFont("Helvetica", 7)
        for index, label in enumerate(["30 m aerial", "100 m aerial", "DEM + road + drainage"]):
            document.drawCentredString(120 + index * 180, image_y - 10, label)
        y = image_y - 32
        document.setFont("Helvetica-Bold", 9)
        document.drawString(36, y, "Evidence question")
        y = (
            wrapped(
                document, site.unresolved_questions, 36, y - 13, width - 72, size=8, max_lines=2
            )
            - 5
        )
        document.setFont("Helvetica", 8)
        evidence = (
            f"Nearest official record: {site.nearest_inventory_source_row} / {site.nearest_inventory_culvert_id} at {site.nearest_inventory_m:.1f} m | "
            f"V7 {site.v7_score:.3f} | V10 {site.v10 if pd.notna(site.v10) else 'N/A'} | V11 {site.v11_oof if pd.notna(site.v11_oof) else 'N/A'} | "
            f"upstream {site.upstream_area_m2:.0f} m2 | stream distance {site.distance_to_nearest_stream_m:.1f} m"
        )
        y = wrapped(document, evidence, 36, y, width - 72, size=7, leading=9, max_lines=3) - 4
        document.setStrokeColor(purple)
        document.line(36, y, width - 36, y)
        document.setStrokeColor(colors.black)
        y -= 18
        document.setFont("Helvetica-Bold", 10)
        document.drawString(36, y, "Field observation")
        y -= 18
        checkbox(document, 40, y, "Culvert present")
        checkbox(document, 155, y, "No culvert observed")
        checkbox(document, 300, y, "Uncertain")
        checkbox(document, 390, y, "Duplicate crossing")
        y -= 22
        checkbox(document, 40, y, "Candidate correctly localized")
        checkbox(document, 230, y, "Location requires correction")
        checkbox(document, 405, y, "Invalid candidate")
        y -= 25
        document.setFont("Helvetica", 8)
        for label in [
            "Observed latitude / longitude:",
            "Location error and physical crossing identity:",
            "Photo / record-plan / evidence reference:",
            "Complete surveyed interval (required before negative promotion):",
            "Reviewer, organization, date/time:",
            "Notes:",
        ]:
            document.drawString(40, y, label)
            document.line(220 if len(label) < 32 else 300, y - 2, width - 40, y - 2)
            y -= 24
        document.setFont("Helvetica", 7)
        document.setFillColor(colors.HexColor("#555555"))
        document.drawString(
            36,
            24,
            "A checked box is not a training label until the reviewed export passes provenance validation.",
        )
        document.drawRightString(width - 36, 24, f"Site {site.field_sequence} of {len(selected)}")
        document.showPage()
    document.save()


def write_report(selected, corridor, summary, path):
    probable = selected.loc[selected.selection_stratum.eq("probable_identity_resolution")]
    lines = [
        "# Region 8 targeted field-verification campaign",
        "",
        "## Scope and status",
        "",
        f"This package selects {len(selected)} existing review candidates: eight probable identity-resolution sites and 24 deliberately diverse comparison sites. It creates no new labels. The estimated field effort is {summary['estimated_team_hours_excluding_long_distance_travel']:.1f} team-hours before long-distance travel.",
        "",
        "V7 remains the default. V10, V10.1, V11, the original inventories, and all protected artifacts remain unchanged.",
        "",
        "## Eight probable culverts requiring identity resolution",
        "",
        "| Seq | Candidate | Corridor | Coordinates | Nearby official record | Exact unresolved evidence |",
        "|---:|---|---|---|---|---|",
    ]
    for row in probable.sort_values("field_sequence").itertuples():
        lines.append(
            f"| {row.field_sequence} | `{row.candidate_id}` | {row.route} | {row.latitude:.6f}, {row.longitude:.6f} | row {int(row.nearest_inventory_source_row)}, culvert {row.nearest_inventory_culvert_id:g}, {row.nearest_inventory_m:.1f} m | {row.unresolved_questions} |"
        )
    lines.extend(
        [
            "",
            "Spatial proximity is a review lead only. Each site requires direct field, record-plan, or authorized identity evidence before positive promotion.",
            "",
            "## Selected sites by travel group and corridor",
            "",
            "| Travel group | Corridor | Segment | Sites | Survey scope | Estimated minutes |",
            "|---|---|---|---:|---|---:|",
        ]
    )
    for row in corridor.itertuples():
        lines.append(
            f"| {row.travel_group} | {row.road_corridor} | `{row.segment_id}` | {row.selected_sites} | {row.survey_scope} | {row.estimated_field_minutes} |"
        )
    lines.extend(
        [
            "",
            "## Selection design",
            "",
            f"The 24 comparison sites comprise {(selected.selection_stratum == 'model_disagreement').sum()} high-disagreement sites, {(selected.selection_stratum == 'strong_physical_unlabeled').sum()} strong physical hypotheses without close inventory support, and {(selected.selection_stratum == 'terrain_contrast_control').sum()} terrain-contrast controls drawn from later queue positions. This avoids selecting only the highest V7 scores. The 32 sites span {selected.segment_id.nunique()} road segments in {selected.travel_group.nunique()} geographic travel zones.",
            "",
            "## Field evidence requirements",
            "",
            "For every stop, record presence, absence, or uncertainty; observed coordinates; estimated location error; physical crossing identity; evidence reference; reviewer; organization; and timestamp. A non-culvert observation is not a verified negative unless the corridor interval was completely surveyed and the survey-completeness reference is supplied.",
            "",
            "The CSV observation template maps directly to `import_region8_review_labels.py`. The importer validates provenance and writes a separate reviewed-label manifest without editing model files.",
            "",
            "No previously unexposed complete corridor is included as training evidence. If the field team identifies such a corridor, seal its boundaries and inventory for independent validation before reviewing outcomes in this workflow.",
            "",
            "## Operational exports",
            "",
            "- `selected_field_sites.csv` and `.geojson`: full selected-site evidence and coordinates.",
            "- `selected_field_sites.gpx` and `.kml`: navigation waypoints.",
            "- `corridor_survey_plan.csv`: road grouping, interval scope, and effort.",
            "- `field_observation_import_template.csv`: field decisions and provenance fields.",
            "- `eight_probable_verification_summary.csv`: concise identity-resolution list.",
            "- `output/pdf/region8_targeted_field_verification.pdf`: printable campaign and one review sheet per site.",
            "",
            "No training, deployment, production change, commit, or push was performed.",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if ASSETS.exists():
        shutil.rmtree(ASSETS)
    ASSETS.mkdir(parents=True, exist_ok=True)
    queue = pd.read_csv(REVIEW / "unlabeled_review_queue.csv")
    candidates = gpd.read_parquet(REVIEW / "unlabeled_review_queue.parquet")
    roads = gpd.read_parquet(
        ROOT
        / "reports/experiments/v11_held_route_and_expansion/expansion_run/inventory_blind_road_scope.parquet"
    ).to_crs(32618)
    selected = select_sites(queue)
    selected["travel_group"] = travel_components(selected)
    selected["training_use"] = "eligible_only_after_authorized_review"
    selected["independent_validation_reserved"] = False
    selected["required_field_evidence"] = (
        "presence/absence/uncertain; observed coordinates; physical crossing identity; reviewer and evidence reference"
    )
    selected["negative_promotion_rule"] = (
        "requires documented complete-survey interval and authorized non-culvert evidence"
    )
    selected = selected.sort_values(["travel_group", "route", "review_priority"]).reset_index(
        drop=True
    )
    selected["field_sequence"] = np.arange(1, len(selected) + 1)
    corridor = corridor_plan(selected, candidates, roads)

    for candidate_id in selected.candidate_id:
        source = REVIEW / "site_packages" / candidate_id
        target = ASSETS / candidate_id
        if not source.is_dir():
            raise FileNotFoundError(f"Missing prepared evidence packet: {candidate_id}")
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source, target)

    selected.to_csv(OUTPUT / "selected_field_sites.csv", index=False)
    selected_geo = gpd.GeoDataFrame(
        selected.copy(),
        geometry=gpd.points_from_xy(selected.longitude, selected.latitude),
        crs=4326,
    )
    selected_geo.to_file(OUTPUT / "selected_field_sites.geojson", driver="GeoJSON")
    probable = selected.loc[
        selected.selection_stratum.eq("probable_identity_resolution"),
        [
            "field_sequence",
            "candidate_id",
            "route",
            "latitude",
            "longitude",
            "nearest_inventory_source_row",
            "nearest_inventory_culvert_id",
            "nearest_inventory_m",
            "priority_reason",
            "unresolved_questions",
        ],
    ]
    probable.to_csv(OUTPUT / "eight_probable_verification_summary.csv", index=False)
    corridor.to_csv(OUTPUT / "corridor_survey_plan.csv", index=False)
    write_gpx(selected, OUTPUT / "selected_field_sites.gpx")
    write_kml(selected, OUTPUT / "selected_field_sites.kml")

    forms = selected[
        [
            "field_sequence",
            "travel_group",
            "candidate_id",
            "physical_site_id",
            "latitude",
            "longitude",
        ]
    ].copy()
    for column in [
        "review_decision",
        "culvert_presence",
        "observed_latitude",
        "observed_longitude",
        "location_accuracy_m",
        "physical_crossing_identity",
        "evidence_type",
        "evidence_reference",
        "reviewer",
        "reviewed_at_utc",
        "survey_completeness_reference",
        "review_notes",
    ]:
        forms[column] = ""
    forms.to_csv(OUTPUT / "field_observation_import_template.csv", index=False)
    create_pdf(selected, corridor, PDF)

    summary = {
        "selected_sites": len(selected),
        "probable_identity_resolution": int(
            selected.selection_stratum.eq("probable_identity_resolution").sum()
        ),
        "additional_diverse_sites": int(
            (~selected.selection_stratum.eq("probable_identity_resolution")).sum()
        ),
        "travel_groups": int(selected.travel_group.nunique()),
        "road_segments": int(selected.segment_id.nunique()),
        "estimated_team_hours_excluding_long_distance_travel": round(
            corridor.estimated_field_minutes.sum() / 60, 1
        ),
        "new_verified_labels": 0,
        "independent_corridors_selected_for_training": 0,
        "pdf": str(PDF.relative_to(ROOT)),
    }
    atomic_json(OUTPUT / "CAMPAIGN_SUMMARY.json", summary)
    write_report(selected, corridor, summary, OUTPUT / "FIELD_CAMPAIGN_REPORT.md")
    hashes = {
        str(path.relative_to(OUTPUT)): sha(path)
        for path in OUTPUT.rglob("*")
        if path.is_file() and path.name != "ARTIFACT_HASHES.json"
    }
    hashes[str(PDF.relative_to(ROOT))] = sha(PDF)
    atomic_json(OUTPUT / "ARTIFACT_HASHES.json", hashes)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
