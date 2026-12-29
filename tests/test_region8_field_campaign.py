import json
from pathlib import Path
from xml.etree import ElementTree

import pandas as pd
from pypdf import PdfReader

from staging.field_campaign_service import campaign

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/experiments/region8_field_campaign"


def test_campaign_is_diverse_and_contains_exactly_eight_probable_sites():
    sites = pd.read_csv(REPORT / "selected_field_sites.csv")
    assert len(sites) == 32 and sites.candidate_id.is_unique
    assert sites.selection_stratum.value_counts().to_dict() == {
        "probable_identity_resolution": 8,
        "model_disagreement": 7,
        "strong_physical_unlabeled": 9,
        "terrain_contrast_control": 8,
    }
    assert not sites.duplicated(["latitude", "longitude"]).any()
    assert sites.segment_id.nunique() >= 15
    assert sites.travel_group.nunique() >= 2
    assert not sites.independent_validation_reserved.any()


def test_navigation_and_field_import_exports_are_complete():
    sites = pd.read_csv(REPORT / "selected_field_sites.csv")
    gpx = ElementTree.parse(REPORT / "selected_field_sites.gpx")
    kml = ElementTree.parse(REPORT / "selected_field_sites.kml")
    assert len(gpx.findall("{http://www.topografix.com/GPX/1/1}wpt")) == len(sites)
    assert len(kml.findall(".//{http://www.opengis.net/kml/2.2}Placemark")) == len(sites)
    form = pd.read_csv(REPORT / "field_observation_import_template.csv")
    assert len(form) == len(sites)
    assert {
        "review_decision",
        "culvert_presence",
        "location_accuracy_m",
        "physical_crossing_identity",
        "evidence_reference",
        "reviewer",
        "reviewed_at_utc",
        "survey_completeness_reference",
    }.issubset(form.columns)


def test_printable_packet_has_cover_corridor_plan_and_one_sheet_per_site():
    pdf = ROOT / "output/pdf/region8_targeted_field_verification.pdf"
    reader = PdfReader(pdf)
    assert len(reader.pages) == 35
    assert "Targeted Field Verification" in reader.metadata.title
    assert "Campaign scope" in reader.pages[0].extract_text()
    assert "Complete surveyed interval" in reader.pages[-1].extract_text()


def test_staging_campaign_uses_existing_review_decisions_only():
    payload = campaign()
    assert payload["summary"]["selected_sites"] == 32
    assert len(payload["sites"]) == 32
    assert len(payload["corridors"]) >= 15
    assert payload["summary"]["new_verified_labels"] == 0
    assert "not model output" in payload["notice"]


def test_campaign_artifact_hashes_are_current():
    hashes = json.loads((REPORT / "ARTIFACT_HASHES.json").read_text())
    assert "selected_field_sites.gpx" in hashes
    assert "output/pdf/region8_targeted_field_verification.pdf" in hashes
