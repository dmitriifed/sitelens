# Test fixtures: sources and attribution

- `tile_18_230758_101671.png`: one orthophoto tile, zoom 18, x 230758, y 101671,
  layer `20240102noto_wazimanaka_0111do` (flight of 11 January 2024), as served.
  Map tiles by GSI (地理院タイル), Geospatial Information Authority of Japan,
  https://maps.gsi.go.jp/.
- `footprints_18_230758_101671.geojson`: five building footprints from layer
  v2.5 that meet that tile, with their GeoPackage feature id (`fid`), the
  `read_index` of the published extraction, `s_fid` and `damage_val`.
  Vescovo, R. et al. (2025). 2024 Noto Peninsula Earthquake Building Damage
  Visual Assesment, version 2.5. Zenodo.
  https://doi.org/10.5281/zenodo.11055711. CC-BY 4.0.
- `bldg_000985.png`, `bldg_000986.png`, `bldg_000988.png`: three of the
  published 64 x 64 crops, derived from both sources above (CC-BY 4.0).
- `report_cases.json`: four building records and the report requests made
  from them. Each record carries Vescovo et al. attributes (`s_fid`, damage
  label, municipality, hazard flags, MMI, `conf`) and a prediction from GSI
  imagery; derived from both sources above (CC-BY 4.0).
- `reports/*.json`: the 12 answers to those requests, recorded on 23 December
  2026, with the requests themselves; they repeat the attributes above. The
  requests named gemini-2.5-flash; since 1 December 2026 Google routes those
  to gemini-3.5-flash-lite; each response still names gemini-2.5-flash.
- `report_misses.json`: the faults found in those answers.
