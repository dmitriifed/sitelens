# SiteLens Data Layer

This directory holds the committed data artefacts (crop labels, predictions, footprints, extraction provenance, sample records) and the attribution for the external datasets. The scripts described below live in `pipeline/` and `model/`.

## Data Sources

### Building Damage Labels

**Vescovo, R. et al. (2025).** *2024 Noto Peninsula Earthquake Building Damage Visual Assesment*, version 2.5. Zenodo. https://doi.org/10.5281/zenodo.11055711

- **License:** CC-BY 4.0
- **Label validation:** F1 = 0.94 on an independently surveyed validation subset; dataset n = 140,208 buildings
- **Geographic scope:** Noto Peninsula, Japan; 1 January 2024 Magnitude 7.6 earthquake
- **Damage classes:** binary, survived (0) or destroyed (1). Values 9 (obstructed) and 99 (inconsistent footprint) are dropped at extraction. Hazard flags for fire, tsunami and slope failure are separate columns.
- **Attribution requirement:** Any derived dataset, model, or visualization must cite Vescovo et al. 2025 and include the DOI

### Aerial Imagery

**Geospatial Information Authority of Japan (GSI).** Post-event orthophoto tiles, captured 11 January 2024.

- **Source:** GSI tile servers (z=17 and z=18)
- **Resolution:** ~0.47 m/pixel (z=18), ~1.2 m/pixel (z=17)
- **License:** Attribution required for derivatives
- **Attribution requirement:** Must include 「地理院タイル」 (Map tiles by GSI) on any derived imagery

## Hero Zone

**Wajima Asaichi morning market district fire zone**

- **Location:** ~37.4002°N, 136.8950°E, Wajima City, Noto Peninsula
- **Disaster context:** On 1 January 2024, a fire originating in the Asaichi market destroyed approximately 200 stalls across 48,000 m² in ~17 hours. The Noto earthquake of the same day contributed seismic damage to surrounding structures.
- **Dataset signal:** Among 442 destroyed buildings in the demo area, 311 are fire-damaged and 131 are seismic-damaged. This decomposition gives a visually distinctive signal for multi-hazard attribution and anchors the SiteLens demo narrative.
- **Reference:** Same zone featured in the Sensing Risk pitch deck (Slide 7).

## Scripts

### `fetch_gsi_tiles.py`

Fetches GSI orthophoto tiles for a specified bounding box, stitches them into a single georeferenced GeoTIFF, and produces a quick-look PNG for visual verification.

**Status:** Validated, no further work required.

**Inputs:** Layer name, bounding box (decimal degrees) and zoom level, set by hand in the CONFIG block of the script

**Outputs:**
- Georeferenced GeoTIFF (EPSG:4326, full resolution)
- Quick-look PNG (same pixels, no georeference)

Both files hold the mosaic after a brightness, contrast and gamma adjustment. Every crop, and so the trained classifier, is based on the adjusted imagery, not on the raw tiles.

**Attribution:** Produces a GeoTIFF with embedded GSI attribution in TIFF tags.

### `regenerate_multihazard.py`

Overlays Vescovo et al. damage polygons on the orthophoto, validates polygon-orthophoto alignment, and produces three visualizations:
- `quicklook_with_polygons.png`, all buildings (destroyed in red, survived in blue)
- `destroyed_only.png`, destroyed buildings only
- `multihazard.png`, destroyed buildings colored by damage class (fire vs seismic)

**Status:** Validated, CRS mismatch handling implemented, no further work required.

**Inputs:** Orthophoto GeoTIFF, polygon GeoPackage (Vescovo et al. format)

**Outputs:** Three PNG visualizations + validation log

### `extract_crops.py`

Extracts one crop per building polygon from the orthophoto, padded by 25% for context, squared in pixel space and resampled to 64×64 px, producing the dataset for CNN training.

**Status:** Validated; wrote 1,994 crops. The working set is 1,967 after `model/train.py` drops repeated IDs (28 footprints share the ID `manual`; one is kept).

**Inputs:** Orthophoto GeoTIFF, polygon GeoPackage

**Outputs:** `noto_crops/all/` with numbered `.png` files (not committed), `labels.csv`, `extraction_skipped.csv`, `extraction_summary.json`

`noto_crops/crop_fids.csv` gives every crop the GeoPackage feature id of its building, the unique key that `s_fid` is not. `scripts/make_crop_fids.py` wrote it from the GeoPackage; `tests/test_leakage.py` checks the splits by it.

## Framing Note: F1 Score Honesty

Vescovo et al. report F1 = 0.94. This is label validation: agreement between the authors' multi-source visual assessment and independent ground-survey photographs, measured on an independently surveyed subset, not across the full dataset (n = 140,208).

SiteLens is image-only. The model is trained and evaluated separately against a held-out split of the Vescovo labels; its F1 is lower than 0.94, which is the correct result for image-only classification.

Every audience-facing output (README, demo, papers) reports the two numbers separately:
- Vescovo et al. 2025 labels: F1 = 0.94 on an independently surveyed validation subset; dataset n = 140,208.
- SiteLens model: F1 = [measured] (image-only, evaluated against a held-out test split).

## Data Flow

```
GSI tiles (fetch_gsi_tiles.py)
    ↓
Orthophoto GeoTIFF + Vescovo polygons
    ↓
Polygon-orthophoto overlay validation (regenerate_multihazard.py)
    ↓
Per-building crop extraction (extract_crops.py)
    ↓
MobileNetV2 training on 64×64 crops, resized to 224×224 (model/train.py)
    ↓
Scoring of every crop to predictions.csv (model/evaluate.py)
    ↓
Streamlit app reads predictions.csv; reports are generated on request (src/translation/)
```

## Reproducibility and Licensing

All code in this project is MIT licensed (see ../LICENSE). All outputs that include Vescovo et al. data or GSI imagery must include the required attributions. Derived datasets should be shared under CC-BY 4.0 to maintain the license chain.

To set up a fresh environment:
```bash
cd ..
pip install -r app/requirements.txt
```

Then fetch tiles for the hero zone and validate with `regenerate_multihazard.py` as a first reproducibility test.
