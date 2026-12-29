// Shared by the deployed nearby endpoint and the browser's static fallback.
export function coordinates(input) {
  const parts = input.trim().split(/\s*,\s*|\s+/);
  if (parts.length !== 2 || !parts.every((s) => /^[+-]?(?:\d+\.?\d*|\.\d+)$/.test(s))) return null;
  const [latitude, longitude] = parts.map(Number);
  return validCenter({ latitude, longitude }) ? { latitude, longitude } : null;
}

export function validCenter(point) {
  return (
    Number.isFinite(point?.latitude) &&
    Math.abs(point.latitude) <= 90 &&
    Number.isFinite(point?.longitude) &&
    Math.abs(point.longitude) <= 180
  );
}

export function distanceMeters(a, b) {
  const rad = Math.PI / 180;
  const dy = (b.latitude - a.latitude) * rad,
    dx = (b.longitude - a.longitude) * rad;
  const hav =
    Math.sin(dy / 2) ** 2 +
    Math.cos(a.latitude * rad) * Math.cos(b.latitude * rad) * Math.sin(dx / 2) ** 2;
  return 12742000 * Math.asin(Math.min(1, Math.sqrt(hav)));
}

export function matchesArea(area, query) {
  const simplify = (text) =>
    text
      .toLowerCase()
      .replace(/\b(route|rte|highway|hwy)\b/g, "")
      .replace(/\b(road)\b/g, "rd")
      .replace(/\blane\b/g, "ln")
      .replace(/[^a-z0-9]/g, "");
  const q = simplify(query);
  return !query.trim() || (q && simplify(area.name + " " + area.roads).includes(q));
}

export function savedArea(area, pack) {
  if (
    pack?.id !== area.id ||
    !pack.sites?.length ||
    pack.radius_m !== area.radius_m ||
    pack.center?.latitude !== area.latitude ||
    pack.center?.longitude !== area.longitude
  ) {
    throw new Error("The saved results for this area are incomplete.");
  }
  const features = pack.sites.map((p) => ({
    type: "Feature",
    properties: p,
    geometry: { type: "Point", coordinates: [p.longitude, p.latitude] },
  }));
  return {
    analysis: { source: "saved_area", center: pack.center, radius_m: pack.radius_m, roads: pack.roads },
    model: { display_name: pack.model, bundle_hash_short: pack.version },
    site_count: features.length,
    total: pack.total,
    sites: { type: "FeatureCollection", features },
  };
}

// The county export is a different ranking from the FLOW-C area runs. Keep its
// source rank and stable IDs while numbering the filtered list for inspection.
export function nearbyFindings(collection, center, radius) {
  if (!validCenter(center) || !Number.isFinite(radius) || radius < 500 || radius > 16000)
    throw new RangeError("Choose valid coordinates and a radius between 0.5 and 16 km.");
  if (!Array.isArray(collection?.features)) throw new Error("Invalid county data.");
  const rows = [];
  for (const f of collection.features) {
    const p = f.properties;
    const [longitude, latitude] = f.geometry?.coordinates || [];
    const county_rank = Number(p?.discovery_rank || p?.priority_rank);
    if (
      !validCenter({ latitude, longitude }) ||
      !p?.candidate_id ||
      !(county_rank > 0) ||
      p.discovery_status === "field_denied" ||
      p.is_known_field_match ||
      distanceMeters(center, { latitude, longitude }) > radius
    )
      continue;
    rows.push({
      candidate_id: p.candidate_id,
      physical_site_id: p.physical_site_id || p.candidate_id,
      county_rank,
      road_name: p.road_name,
      latitude,
      longitude,
      stream_name: p.stream_name,
      road_stream_distance_m: p.road_stream_distance_m,
      crossing_angle_degrees: p.crossing_angle_degrees,
      drainage_strength_score: p.drainage_strength_score,
    });
  }
  rows.sort((a, b) => a.county_rank - b.county_rank);
  const features = rows.map((p, i) => ({
    type: "Feature",
    geometry: { type: "Point", coordinates: [p.longitude, p.latitude] },
    properties: { ...p, global_rank: i + 1 },
  }));
  return {
    analysis: {
      source: "published_county",
      center: { latitude: center.latitude, longitude: center.longitude },
      radius_m: radius,
    },
    model: { display_name: "Ulster County discovery survey" },
    site_count: rows.length,
    sites: { type: "FeatureCollection", features },
  };
}
