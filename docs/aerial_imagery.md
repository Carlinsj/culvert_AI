# Local aerial imagery acquisition

The maintained acquisition and patch-extraction implementation is
`src/culvert_ai/imagery.py`; the runnable entry point is
`scripts/download_aerial_imagery.py`. It never trains or modifies a model.

## Run the pilot, inspect it, then acquire the full queue

From the repository with its Python environment installed:

```sh
.venv/bin/python scripts/download_aerial_imagery.py --stage pilot
.venv/bin/python scripts/download_aerial_imagery.py --stage full
.venv/bin/python scripts/verify_aerial_imagery.py
```

The default output is `data/imagery/nys_v7_20261103/`, excluded from Git. The pilot
uses the westernmost and easternmost physical candidate on each route, without
consulting labels. Full acquisition requires the pilot to pass with the same
inputs and configuration. Review the pilot's imagery/road/DEM alignment before
running the second command. Both commands are resumable: completed source files
and patches are hash-checked and reused. Use the same output directory to resume;
use a new versioned directory to refresh source discovery against updated services.
The verifier reopens every patch, checks its spectral-band interpretation, mask,
georeferencing and checksum, checks the original sources and frozen checkpoint,
and writes `verification.json` plus `patch_footprints.geojson`. A cache-directory
lock prevents two downloader processes from writing the same cache concurrently.

Options include `--workers 2` (maximum 4), `--max-storage-gib 2`, and `--output`.
Defaults limit an individual download to 128 MiB, an archive's expanded size to
256 MiB, and a patch to 2,048 pixels per side. HTTP reads are streamed, partial
files use Range/If-Range validators, and requests receive at most three attempts
with bounded backoff. A server ignoring Range causes replacement, not appending.
Files become complete only after byte-count and checksum verification.

For another already-generated candidate population:

```sh
.venv/bin/python scripts/download_aerial_imagery.py --stage pilot \
  --candidates /absolute/path/physical_candidates.parquet \
  --corridors /absolute/path/surveyed_or_requested_roads.parquet \
  --dem /absolute/path/dem.tif --inference-only \
  --output /absolute/path/culvert_AI/data/imagery/new_corridor
```

Repeat with `--stage full` after reviewing the pilot. Candidates must be a
GeoParquet with an explicit CRS, nonempty Point geometry, unique `candidate_id`
and `physical_site_id`, and `route` and `segment_id` fields. Corridors must contain
the actual road geometry with an explicit CRS. `--inference-only` does not read
labels, culvert inventories, or quarantine records. This downloader consumes
existing proposals; it does not place candidates at known culverts or generate
new road points.

## Source policy and access

1. Query the [official NYS tile index](https://orthos.its.ny.gov/arcgis/rest/services/vector/ortho_indexes/MapServer)
   within the requested road sections. Filter returned polygons against each
   candidate's largest context footprint, including a small reprojection margin.
   Select complete footprint coverage and download only the required source
   archives. Adjacent tiles are combined for contexts crossing a tile boundary.
2. Prefer recent original four-band tiles. Within the same year, prefer the
   standard collection over explicitly summer imagery to reduce leaf-on
   obstruction; within a collection, prefer finer resolution. This policy uses
   source metadata, never labels or validation outcomes. Discovery currently
   searches NYS four-band layers from 2020 onward.
3. If original acquisition fails, try a bounded
   [NYS map export](https://orthos.its.ny.gov/arcgis/rest/services/wms/Latest/MapServer),
   then the [USGS NAIP image service](https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer).
   Exports share 256 m cache cells with enough padding for the context window.
   They are not county downloads. Requests respect the services' advertised
   image-size limits. NAIP queries preserve catalog year, acquisition-date fields,
   raster IDs, and the None rendering rule with explicit four-band selection.

NYS states its program images are available at no cost through web services or
individual downloads ([NYS FAQ](https://gis.ny.gov/orthoimagery-faqs)). The USGS
service describes downloadable NAIP imagery as public domain. Preserve source
attribution and the service metadata; this does not certify positional accuracy
or grant any additional rights for third-party products. No authenticated,
watermarked, or commercial image service is used. The NYS MapServer disables
bulk tile export; this implementation uses its advertised bounded `export`
operation and the separate official original-file download links.

## Bands, geometry, time, and quality

- **30 m and 100 m mean square side lengths**, centered on the unchanged physical
  candidate. They are not radii. Output dimensions round upward to whole pixels,
  and both requested and actual ground side lengths are recorded.
- Original native CRS, WKT, affine transform, bounds, pixel units, color
  interpretations, band descriptions, checksums, and URLs are retained. In the
  executed dataset, original tiles are EPSG:6537, in US survey feet; a half-foot
  pixel is approximately 0.1524003 m. Derived patches use EPSG:32618 to align with
  candidate and DEM analysis coordinates. Windowed WarpedVRT reads use bilinear
  resampling and preserve physical scale. No county raster is loaded into RAM.
- Original four-band data remain four bands. The fourth GeoTIFF band is explicitly
  marked **undefined spectral interpretation**, not alpha. The original's first
  three bands identify red/green/blue; preserve the fourth band's samples and
  source metadata without inventing a radiometric calibration. Validity uses a
  separate raster mask. Consumers should read all four bands explicitly.
- An RGB map render remains three spectral bands even if the server returns an
  alpha channel. It is marked `is_rendered=true`, `multispectral=false`, and
  `is_original=false`. Its returned extent and dimensions define the output
  georeferencing; the requested bounding box is not silently substituted.
- A NAIP None-rule four-band export is multispectral, but is a processed service
  export, **not an original source file**. NAIP's catalog year may be older than
  the service publication date. Unknown acquisition dates stay unknown; HTTP
  Last-Modified is never used as the flight date.
- Quality checks measure valid-pixel fraction, nonconstant image content, center
  transform round trip, road distance, and valid DEM sampling. The default patch
  gate requires at least 99% valid pixels. Shadows, trees, water, and covered
  inlets can still obscure culverts. Passing these checks does not certify ground
  survey accuracy, visible culvert structures, or label correctness.

## Outputs and label boundary

Each `pilot/` or `full/` run contains:

- `input_manifest.json`: source-data hashes, configuration, CRS and candidate bounds.
- `candidate_manifest.csv`: unchanged proposal identities, coordinates, prior
  labels and provenance, quarantine and exposure flags.
- `source_plan.json`, `source_manifest.json`: queried footprints, selected original
  URLs, native raster metadata, acquisition-year evidence and source checksums.
- `patch_manifest.json` and `.csv`: one row per physical site/context, local
  GeoTIFF path, extent, source IDs, resolution, quality, usable status and label eligibility.
- `alignment_checks.csv`: candidate-to-road and DEM coordinate checks.
- `source_download_failures.json`, `remaining_failures.csv`, `summary.json`:
  failures, coverage totals, and local storage. An upstream failure recovered by
  a fallback is distinguished from a remaining unusable patch.

The shared `sources/` cache preserves downloaded ZIPs, JP2s and support files.
`patches/v2/` holds the corrected spectral-band GeoTIFFs; downstream consumers
must use the manifest, not glob arbitrary earlier diagnostic files. A correction
to output band semantics creates a new patch version, leaving originals intact.

Default labels come from the existing 142-site development analysis. The three
negative conflicts from `region8_data_readiness` are quarantined in the new
manifest only; historical labels remain untouched. The remaining reviewed set
contains 25 positives and 92 negatives, with 22 additional uncertain sites and
three quarantined sites. All 142 receive prediction imagery. These are previously
exposed NY214/NY28 development routes, not independent evaluation data. The 29
unverified prospective additions are not admitted. Acquiring imagery creates no
new verified labels, and no training is invoked by this implementation.

Future training must group entire routes/corridors and overlapping contexts,
exclude quarantined labels, and avoid using coordinates, route IDs, source names,
inventory fields, or label provenance as predictive shortcuts.

## Tests

```sh
.venv/bin/python -m pytest -q tests/test_imagery.py
```

Tests exercise interrupted range resume, servers ignoring Range, malformed range
responses, size limits, cache reuse, source sharing, pagination caps, patch
boundaries, missing coverage, four spectral bands versus alpha, rendered RGB
georeferencing, unchanged candidate coordinates, and quarantine handling.
