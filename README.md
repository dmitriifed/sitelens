# SiteLens

[![Live Demo](https://img.shields.io/badge/▶_Live_Demo-sitelens.streamlit.app-A41E1E?style=for-the-badge)](https://sitelens.streamlit.app/)

<a href="https://sitelens.streamlit.app/">
  <img src="docs/wajima_hero.png" width="760"
       alt="Wajima Asaichi market - per-building fire vs seismic damage attribution">
</a>

<sub>Wajima Asaichi market, Noto Peninsula - per-building fire (311) and seismic (131) damage attribution. Imagery: GSI. Damage labels: Vescovo et al. 2025 (CC-BY 4.0).</sub>

> **SiteLens** turns post-event aerial imagery into per-building damage
> assessments and audience-specific inspection reports. The training data is
> self-assembled: government GSI orthophoto paired with peer-reviewed Noto
> 2024 damage labels, processed through a custom extraction pipeline (1,967
> building crops with full provenance). The demonstration handles a multi-cause
> case, the Wajima Asaichi market, where the 1 January 2024 earthquake and the
> fire it triggered destroyed buildings by different mechanisms (311 fire, 131
> seismic). The image-only classifier reaches F1 0.79 on the destroyed class
> on a held-out test split with no shared building IDs, reported separately
> from the dataset's label-validation F1 of 0.94. Through the v1.0 inference
> path the same weights reach 0.78, because that path cuts the crops on the
> GSI tile grid (see Evaluation). A rule that marks every
> building in the fire zone as destroyed scores 0.86 on the same split (see
> Error analysis).

---

## What this project does

Given a bounding box over a damaged area, SiteLens:

1. Fetches post-event aerial orthophoto imagery for the area.
2. Classifies per-building damage (destroyed vs survived; multi-class extension planned) against ground-truth polygons.
3. Generates a structured inspection report describing damage at building and zone level.
4. Presents the result via an interactive demo.

As of v1.0 the `sitelens` package chains the first two. `run_inference`
and the command `sitelens assess` go from a bounding box or a georeferenced
GeoTIFF to one record per building; the API's `POST /assess` does the same
for a bounding box. The third is not chained: `sitelens report` writes one
audience report for one building, on request. As of v1.1 an agent answers
questions in words over these functions (`sitelens agent`, see Agent). As of
v1.2 the API also builds as a container image that holds the weights and the
dataset (see Running it). Every scored building has a reference label in the
dataset, which the model does not read. The demo still shows precomputed
predictions.

The demonstration target is the Wajima Asaichi morning market district. On 1 January 2024, the Noto Peninsula earthquake triggered a fire in this district that destroyed approximately 200 stalls across 48,000 m². The dataset distinguishes 311 fire-damage and 131 seismic-damage buildings among 442 destroyed structures, a strong test case for multi-cause attribution.

## Status

- [x] Layer-0: GSI orthophoto fetcher (`pipeline/fetch_gsi_tiles.py`)
- [x] Layer-0: Polygon-orthophoto overlay validation (`pipeline/regenerate_multihazard.py`)
- [x] Layer-1: Per-building crop extractor (`pipeline/extract_crops.py`), 1,967 crops with provenance
- [x] Layer-1: MobileNetV2 damage classifier (`model/train.py`)
- [x] Layer-1: Held-out evaluation (`model/evaluate.py`), destroyed F1 0.79, macro F1 0.87, ROC-AUC 0.92
- [x] Layer-2: Audience-specific inspection report generator (worded by gemini-3.5-flash-lite: `sitelens report` requests it by name, and the demo's requests for gemini-2.5-flash have been routed to it by Google since 1 Dec 2026)
- [x] Layer-3: Interactive demo, live on Streamlit Community Cloud
- [x] Agent: a tool-calling loop over the inference path (`sitelens agent`), with one recorded evaluation run of 20 tasks (see Agent)
- [x] API image: CPU only, with the weights and the dataset inside, built and smoke-tested by a workflow on every push to `main` (see Running it)

## Architecture

```mermaid
flowchart TD
    A[GSI post-event orthophoto]:::data --> B[extract_crops.py\nper-building crops + provenance]:::det
    B --> C[MobileNetV2 classifier\ndestroyed / survived]:::model
    C --> D[Per-building record +\ndeterministic peril attribution]:::det
    D --> E[Precedent retrieval\nMiniLM + Pinecone]:::model
    D --> F[Rule-based narrative]:::det
    E --> G[Audit record\ntimestamped, attributable]:::det
    F --> G
    G --> H[Audience translation\ngemini-2.5-flash requested,\nrouted to gemini-3.5-flash-lite]:::model
    H --> I[Insurance]:::out
    H --> J[Structural engineer]:::out
    H --> K[Legal counsel]:::out
    classDef model fill:#A41E1E,color:#fff,stroke:#A41E1E;
    classDef det fill:#FAFAF7,color:#222,stroke:#999;
    classDef data fill:#eaeef7,color:#222,stroke:#88a;
    classDef out fill:#f4f4f1,color:#444,stroke:#bbb;
```

## Technical approach

SiteLens classifies per-building damage from post-event aerial imagery and generates audience-specific inspection reports.

### Data

The training set is self-assembled. GSI post-event orthophoto tiles
(Geospatial Information Authority of Japan) were georeferenced against the
peer-reviewed Vescovo et al. 2025 Noto Peninsula damage labels (Zenodo,
CC-BY 4.0) and run through a custom extraction pipeline
(`pipeline/extract_crops.py`) that wrote 1,994 per-building crops, 1,967 of
them in the working set, each carrying full provenance: source polygon ID,
centroid, pixel-space window, and the git commit that generated it.
Demonstration area: the Wajima Asaichi market, where the 1 January 2024
earthquake triggered a fire, splitting 311 fire-damaged from 131
seismic-damaged buildings into a multi-cause attribution case.

### Models

- **Damage classifier** - MobileNetV2 (ImageNet-pretrained, frozen backbone,
  retrained single-logit head). Binary destroyed/survived. `BCEWithLogitsLoss`
  with `pos_weight` derived from the training split to handle the ~3.5:1
  class imbalance. The held-out test split is random by building, stratified by
  class, and written to `model/weights/test_split.csv`. It is not locked:
  `train.py` rewrites the file on every run, and the split repeats only while
  the seed, the split fractions and `labels.csv` stay the same.
- **Precedent retrieval** - `sentence-transformers/all-MiniLM-L6-v2` over a
  Pinecone vector index.
- **Report generation** - peril attribution computed deterministically in the
  pipeline, not by the LLM. A Gemini model translates a single canonical
  record into insurance, structural-engineering, and legal registers, and also
  produces the cross-assessment summary. The demo requests gemini-2.5-flash;
  since 1 Dec 2026 Google routes those requests to gemini-3.5-flash-lite, and
  each response still names gemini-2.5-flash. Since v1.1 `sitelens report`
  requests gemini-3.5-flash-lite by name. In
  `sitelens.report` the condition is the model's prediction, never a
  determination: a building predicted to have survived is not cleared. Twelve
  recorded answers (four buildings, three audiences; requested as
  gemini-2.5-flash on 23 Dec 2026, and so answered by gemini-3.5-flash-lite)
  pass the automated checks fixed before the run. A check added afterwards,
  on the evidence basis, fails one of them, on a fault reading had found
  first. Reading found faults in two (`tests/fixtures/report_misses.json`).

### Evaluation

Per-class metrics on a held-out test split (n = 296). No building ID is in
both the training and the test set, but pixels are shared: 289 of the 296 test
crops overlap at least one training crop, and 140 have half or more of their
window inside a single training crop. Crops carry 25% context padding and the
split is random by building within one mosaic, so these figures may be
optimistic for a new area. Accuracy is reported but not relied on: on a
3.5:1 imbalance it is uninformative, and destroyed-class recall is what
matters for triage.

| | precision | recall | F1 |
|---|---|---|---|
| survived | 0.919 | 0.983 | 0.950 |
| destroyed | 0.918 | 0.692 | 0.789 |
| **macro** | **0.919** | **0.837** | **0.870** |

ROC-AUC 0.918.

These are the figures of the published crops. Through the v1.0 inference path
(`run_inference`), the same weights give destroyed-class F1 0.783 and ROC-AUC
0.912 on the same split: that path cuts the crops on the GSI tile grid in Web
Mercator, its true georeferencing, which moves each crop window by under 0.02
px. 12 of the 1,967 labels differ from the published predictions, all with a
published probability between 0.42 and 0.57, and the test split has 5 false
positives against 4. `scripts/reproduce_v1_numbers.py` reproduces both sets.

A building's result also depends on the area requested. A crop that reaches
past the fetched tiles is black there: the building is skipped when more than
20% of the crop is black, and scored on the partly black crop otherwise. Asked
for one tile in place of the published area, 20 of that tile's 86 buildings
are skipped that the larger request scores, and 10 of the other 66 get a
probability that differs by 0.01 to 0.11, with no label changed. In the
published area 27 of the 1,994 scored buildings have such a crop, and a record
does not say which.

The two F1 figures measure different things. The SiteLens model is image-only:
F1 = 0.789 on the destroyed class (0.870 macro), evaluated against a held-out
split of the Vescovo labels. The Vescovo et al. 2025 figure of 0.94 is label
validation: agreement between the authors' multi-source visual assessment and
independent ground-survey photographs, measured on an independently surveyed
validation subset of the 140,208 buildings. It describes label quality rather
than model performance.

### Error analysis (1 September 2026)

The per-building error review is done. The scripts and their captured output
are in `analysis/error_analysis_20260901/` and run from the committed CSVs
alone. Two separate checks are in `analysis/checks/`, with their output:
`verify_readme_numbers.py` recomputes the figures in this section, and
`crop_overlap_check.py` the pixel overlap reported above. Figures are on the
held-out split (n = 296, 65 destroyed) unless stated.

- **Recall depends on the cause of damage.** Inside the fire zone the model
  finds 42 of 49 destroyed buildings (recall 0.86). Outside it, where the
  damage is seismic only, it finds 3 of 16 (recall 0.19).
- **A one-line rule scores higher than the model.** "Destroyed if the building
  carries the GSI fire flag" reaches destroyed-class F1 0.86 on the same split.
  The model reaches 0.79.
- **The model's output follows the fire flag.** The two agree on 95% of rows.
- **One area.** All 1,967 crops come from a single mosaic of central Wajima,
  about 0.85 km by 0.73 km. Of the 442 destroyed buildings in the mosaic, 433
  are in the crop set: 6 were cut by the mosaic edge, and 3 were dropped
  because 28 footprints share the ID `manual` and de-duplication kept one.
  311 of the 433 carry the fire flag and none of the 1,534 survivors do. The
  split is random by building, so test buildings stand next to training
  buildings.

The threshold does not recover the missed buildings. A sweep over the held-out
split peaks at destroyed-class F1 0.81 (threshold 0.55), and recall 0.85 is
reached only at threshold 0.17, where precision falls to 0.53. Building size has
a smaller effect than cause: inside the fire zone recall runs from 0.69 for the
smallest quarter of buildings to 1.00 for the largest, and outside it recall is
0.33 or lower at every size.

The 0.79 describes this model on this district. It is not evidence that the
model identifies destroyed buildings in general.

### Agent (v1.1)

`sitelens agent` answers a question in words about an area. A language model
chooses among six tools built on the functions above: assess an area, look up
a building, list buildings by a fixed set of conditions, find the nearest
buildings that have a reference label, write a report, and escalate a building
to a human. The model words the answer; the code holds the rules.

- **Escalation is decided in code.** A building goes on the list when its
  probability is between 0.42 and 0.57 (the band in which a move of the crop
  window by under 0.02 px changed labels, see Evaluation), when the dataset's
  label disagrees with the model's, when that label is single-source, or when
  a report on it fails its own checks. On the published area the first three
  rules escalate 226 of the 1,994 scored buildings. The model can add
  buildings to the list and cannot remove any.
- **Every answer is checked for three things before it is returned.** Each
  number must come from the question or from a tool result. No sentence may use
  one of six clearance phrases ("desk approval", "no further action", "no
  damage", "cleared", "approved", 損害なし) unless it negates the phrase or
  makes it conditional. And an answer that draws on a list of buildings or
  names a predicted survivor must give the classifier's recall (0.86 inside the
  fire zone, 0.19 outside it) and the number of buildings that could not be
  assessed. An answer that fails is sent back once. The checks do not test
  that a number or a label belongs to the building it is given for, and a
  clearance in other words passes.

The evaluation is one recorded run of 20 tasks on `gemini-3.8-flash` (26
December 2026). Each task's expected tool calls, facts and pass rule were
committed before the run, and no task was rerun. By those rules, 20 of 20
passed at the first answer. Reading all 20 answers found no wrong fact, and one
fault the rules do not cover: in the three report tasks the agent re-worded the
report that the code had checked, and in one of them the classifier's limits
were lost. `sitelens agent` therefore prints each report as the code wrote and
checked it, below the model's answer. The table, with the words quoted, is
`tests/fixtures/agent_table.json`; the recorded runs are in
`tests/fixtures/agent_runs/` and replay in the tests with no network.

This is one run of one model on 20 tasks over one area, and the tasks were
written by the same hands as the rules. The report tasks were answered from
recorded reports; none was written anew. A pass says that an answer met its
task's rule and the loop's checks, not that the classifier is right about a
building. The model is called through an OpenAI-compatible chat-completions
request, so `--base-url` and `--model` can point it at another endpoint; only
Google's has been run.

## Dataset and attribution

This project uses two open datasets, both with full attribution preserved in derived outputs:

**Building damage labels.** Vescovo, R. et al. (2025). *2024 Noto Peninsula Earthquake Building Damage Visual Assesment*, version 2.5. Zenodo. https://doi.org/10.5281/zenodo.11055711. Licensed CC-BY 4.0. n = 140,208 buildings; F1 = 0.94 on an independently surveyed validation subset. The dataset is described in Vescovo, R. et al. (2025). The 2024 Noto Peninsula earthquake building damage dataset: multi-source visual assessment. *Earth System Science Data*, 17, 5259–5276. https://doi.org/10.5194/essd-17-5259-2025.

**Aerial imagery.** Geospatial Information Authority of Japan (GSI). Post-event orthophoto tiles, captured 11 January 2024, ~0.47 m/pixel at zoom 18. Required attribution on derivatives: 「地理院タイル」 (Map tiles by GSI).

**Note.** The 0.94 above is label-validation quality on a surveyed subset, not an image-only model score; the SiteLens model reports its own measured F1 separately (see Evaluation).

## Repository structure

```
sitelens/
├── README.md                   (this file)
├── LICENSE
├── pyproject.toml, uv.lock     (the sitelens package and its locked dependencies; torch by extra: cpu or cu132)
├── sitelens/                   (the package: tiles, footprints, crops, classify, records, report, inference, tools, agent, evaluation, CLI, API)
├── Dockerfile, docker/         (the API image: CPU only, with the weights and the dataset inside, and the notice that credits them)
├── scripts/                    (reproduction of the v1.0 numbers, report cases and their recording, the recording of the agent's runs, crop feature ids, the image's smoke test)
├── sitelens_build_log.md       (project decisions log)
├── SiteLens_competency_mapping.md  (bootcamp curriculum mapping, June 2026)
├── app/                        (Streamlit demo and its pinned dependency list; classifier predictions are precomputed, not run live)
├── src/
│   ├── translation/            (report layer: facts computed in code, a Gemini model for wording)
│   ├── retrieval/              (Pinecone client)
│   ├── embedding/              (MiniLM sentence embeddings)
│   └── data/                   (GeoPackage loading, record-to-text)
├── pipeline/                   (standalone scripts: tile fetch, crop extraction, overlay figures, Pinecone re-index)
├── model/                      (training and evaluation scripts; the weights are not in the repository)
├── data/                       (crop labels, predictions, footprints, extraction provenance, sample records)
├── analysis/                   (error analysis of 1 September 2026, checks of the README figures, split dumps, crop review sheet)
├── notebooks/                  (exploratory notebooks, weeks 8 and 9)
├── docs/                       (figures, December phase brief, a note on keeping the demo awake)
├── tests/                      (pytest suite for the sitelens package; fixtures hold the recorded reports and agent runs)
└── .github/                    (test workflow: pytest on CPU, Python 3.12 and 3.14; image workflow: build, smoke test, and publishing for a version tag; keep-awake job for the demo, its wake script and that script's test)
```

## Running it

The model weights are not committed; they are published as the GitHub Release
`weights-v1`. The footprints are the Vescovo et al. GeoPackage (Zenodo, link
above). An assessment fetches the GSI tiles that cover the bounding box.

```
uv sync --locked --extra cpu        # or --extra cu132 for an NVIDIA GPU
curl -fsSL -o model/weights/mobilenetv2_noto.pt \
  https://github.com/dmitriifed/sitelens/releases/download/weights-v1/mobilenetv2_noto.pt
echo "a2b787ca219baddfb2d1ef3a57790f9441e4ba497eb4fbef5acd50331b5935ba  model/weights/mobilenetv2_noto.pt" | sha256sum -c -
export SITELENS_FOOTPRINTS=path/to/the.gpkg SITELENS_WEIGHTS=model/weights/mobilenetv2_noto.pt

# every building in the bounding box, one JSON record each
uv run --locked --extra cpu sitelens assess --bbox 136.895 37.394 136.903 37.399 --out result.json
# one report for one building: one call to gemini-3.5-flash-lite, needs GEMINI_API_KEY
uv run --locked --extra cpu sitelens report result.json --fid 74869 --audience legal
# a question in words, answered with the tools: several calls to gemini-3.8-flash, and one
# to gemini-3.5-flash-lite for each report asked for; needs GEMINI_API_KEY. It prints the
# answer, then each report as the code wrote and checked it.
uv run --locked --extra cpu sitelens agent "Area: 136.895, 37.394, 136.903, 37.399. Which buildings should a field team visit first, and why?"
# the API: GET /health, POST /assess {"bbox": [...]}
uv run --locked --extra cpu --extra api uvicorn --factory sitelens.api:app_from_env
# the tests, against the installed package
UV_NO_EDITABLE=1 uv run --locked --extra cpu --group dev pytest
# the v1.0-path numbers through run_inference. With --geotiff and --adjusted, the
# legacy EPSG:4326 mosaic that pipeline/fetch_gsi_tiles.py writes gives the
# published set.
uv run --locked --extra cpu python scripts/reproduce_v1_numbers.py --gpkg "$SITELENS_FOOTPRINTS" --weights "$SITELENS_WEIGHTS"
```

The API also builds as a container image. The image holds the weights and the
whole dataset, so it answers with nothing mounted; it still fetches the GSI
tiles for each new area. It runs on CPU, as a user that is not root, and it
works with a read-only root filesystem. Unpacked it is about 1.65 GB.

```
docker build -t sitelens-api .
# The API has no authentication, so its port is published on this machine only.
docker run --rm --read-only -p 127.0.0.1:8000:8000 sitelens-api
# The container stays in the foreground. In a second terminal:
curl -s http://127.0.0.1:8000/health
# the published area: about a minute on a laptop, with 42 tiles fetched from GSI
curl -s -X POST http://127.0.0.1:8000/assess -H 'Content-Type: application/json' \
  -d '{"bbox": [136.895, 37.394, 136.903, 37.399]}'
```

The API runs one assessment at a time: `POST /assess` answers 503 with
`Retry-After` while another assessment runs and never queues, and `/health`
answers during it.

The image of the tag v1.2 is published, for linux/amd64 only and about 0.49 GB
to pull, so the build can be skipped:

```
docker pull ghcr.io/dmitriifed/sitelens-api:v1.2
docker run --rm --read-only -p 127.0.0.1:8000:8000 ghcr.io/dmitriifed/sitelens-api:v1.2
```

The image contains the Vescovo et al. dataset, version 2.5, unchanged (CC-BY
4.0, cited above), and the weights of the release `weights-v1`. The credits
are in the image at `/opt/sitelens/NOTICE.md`. Other footprints can be mounted
in place of the dataset, with `SITELENS_FOOTPRINTS` set to them. Weights with
another sha256 than the release's are refused.

## Context

SiteLens is the software demonstration layer of Sensing Risk, an early-stage venture building inspection-decision infrastructure for damaged building stock. This repository covers the imagery-in / structured-output-out pipeline; hardware, schema localisation, and commercial deployment sit in the venture.

## Author

Dmitrii Fedorov - computational architect building ML and computer vision tools for the built environment.

## License

MIT (see LICENSE).
