# SiteLens AI — build log

Last updated: Week 10 simplification pass moves 1–3 landed Mon 25 May 2026 — all three audience harnesses at 100% pass, legal T=0.0 bit-identical confirmed, move-1 fabrication mode corrected; §10 closures updated. 25 May 2026.

This document captures every load-bearing decision for the SiteLens AI bootcamp build. It exists so any future working session, code review, or portfolio reference can pick up exactly where we left off without re-debating settled questions. Read in full before starting a new session; treat as authoritative until explicitly revised.

This log is the bootcamp-scoped parallel to the Sensing Risk decisions log. The two are kept separate by design (see Section 1).

---

## 1. Purpose and relationship to Sensing Risk

**SiteLens AI is the software face of the Sensing Risk thesis, scoped to the Developers Institute GenAI & ML bootcamp capstone.** It takes building imagery (post-event aerial orthophoto in the demonstrable case, generalisable to drone stills and street-level photos) and produces structured per-building damage classification plus a generated inspection report. It is software-only.

**The relationship to Sensing Risk.** Sensing Risk is the company. SiteLens is the bootcamp deliverable that demonstrates Layer-1 of the Sensing Risk stack — the imagery-in / structured-output-out pipeline — at a scale and rigour appropriate for a 5-week capstone window. The thesis, the wedge, the dataset, and the framing are inherited from Sensing Risk; the engineering, the model training, and the evaluation are produced inside SiteLens.

**Why two logs, not one.** The Sensing Risk decisions log holds strategic positioning, market framing, design-system discipline, slide-by-slide deck decisions, and cross-cutting policy (e.g. evidence classes, italic discipline, red discipline). None of that belongs in a public bootcamp portfolio. The SiteLens log holds engineering decisions, evaluation discipline, weekly milestones, and demo narrative. The Sensing Risk log stays in the private project space and never enters the public SiteLens repo. The SiteLens log can be committed to the SiteLens repo (which is itself owned by the founder, not the school — see initial setup note below).

**Naming discipline.** SiteLens is the working name for the bootcamp deliverable. It is *not* a Sensing Risk product name. In any Sensing Risk-facing context (deck, outreach, application), the artefact is referenced as "Layer-1 software validation, demonstrated on the Noto 2024 dataset" — not as "SiteLens." Brand boundaries stay clean in both directions: the SiteLens README references Sensing Risk as motivation; Sensing Risk materials never reference SiteLens by name.

**Initial setup note (May 10 2026).** Repository lives on the founder's personal GitHub, under personal credentials, with the school added as collaborator only if and when needed for grading. Default license MIT. This is the standard bootcamp portfolio path and what the curriculum's GitHub Student Pack module assumes.

**Provenance-by-default discipline (May 20 2026).** Every pipeline stage emits (a) a per-run summary JSON capturing inputs, parameters, code version (git commit), and counts; (b) per-record metadata sufficient to trace each output back to its source inputs and the transformation parameters used. Filenames are deterministic from source IDs. Sanity-check displays surface source IDs alongside output. Established at `pipeline/extract_crops.py` (Layer-1 crop extractor): `extraction_summary.json` records the git commit, timestamp, GPKG and raster paths, CRS, all extraction parameters, and the full count chain from polygons-in-extent to crops-written; `labels.csv` carries `s_fid`, centroid coordinates, polygon WKT, and pixel-space window parameters for every crop. The audit layer at the top of the gradient is only as strong as the traceability discipline at every layer beneath it.

---

## 2. Scope discipline

**What SiteLens is.**

A multimodal building damage assessment pipeline that:
- Ingests aerial imagery (GSI orthophoto) for a defined bounding box.
- Runs per-building classification against the Vescovo et al. 2025 ground-truth labels.
- Generates a structured inspection report via a language model.
- Demonstrates the pipeline through an interactive Streamlit demo.

**What SiteLens is not.**

- Not a hardware product. The Sensing Risk module-first hardware thesis is referenced as motivation in the README; no hardware claims are made by SiteLens itself.
- Not a real-time inference engine. Batch inference is acceptable; the demo can take seconds per building.
- Not a production-grade web service. The Streamlit demo is the deliverable; it runs on Streamlit Community Cloud.
- Not a Japanese-localised commercial product. The demonstration runs on Japanese data because that is where the validated ground truth is, but no claims are made about J-PIC schema compliance, MLIT alignment, or inspector-workflow integration. Those belong to Sensing Risk's later phases.
- Not a peer-reviewed research contribution. The evaluation is rigorous and honest, but the deliverable is a portfolio piece, not a paper.

**The scope discipline mirrors the stage-claim discipline already locked in the Sensing Risk decisions log §1.** Hardware sits at "Idea." SiteLens sits at "working software prototype, evaluated against peer-reviewed ground truth, no production claims." Both stage claims must hold under cross-examination.

**What stays out of the SiteLens repo entirely.**

- The Sensing Risk pitch deck, decisions log, application drafts, outreach correspondence.
- Any document that names corporate prospects, partners, or undisclosed collaborators.
- Any internal commentary that would be inappropriate for a public portfolio.

---

## 3. Dataset and existing assets

**Ground truth.** Vescovo, R. et al. (2025). Noto Peninsula 2024 earthquake building damage dataset. n = 140,208 buildings, CC-BY 4.0. Published as Earth System Science Data 17, 5259 (2025); Zenodo DOI: 10.5281/zenodo.11055711. The reported F1 = 0.94 is agreement between the authors' multi-source visual assessment and independent ground-survey photographs, measured on an independently surveyed validation subset — roughly 40 m corridors around documented survey paths in four settlements plus scattered rural areas — not across all 140,208 buildings.

**Imagery.** GSI post-event orthophoto tiles at z=18 (~0.47 m/pixel for the Wajima Asaichi market hero zone, captured 11 January 2024) and z=17 (~1.2 m/pixel for wider Wajima context). Required attribution on any derived imagery: 「地理院タイル」 (Map tiles by GSI).

**Hero zone.** Wajima, Asaichi morning market fire district, ~37.4002°N, 136.8950°E. This is the same zone used in the Sensing Risk pitch deck Slide 7. The fire-vs-seismic decomposition (311 fire / 131 seismic among 442 destroyed buildings) is the visually distinctive signal that anchors the demo narrative.

**Existing code (Layer-0, validated, migrated from Sensing Risk).**

- `data/fetch_gsi_tiles.py` — GSI tile fetcher and stitcher. Already validated against the Wajima bounding box. Produces georeferenced GeoTIFF.
- `data/overlay_damage.py` — overlay validation script. Confirms polygon-orthophoto alignment and produces the `quicklook_with_polygons.png` baseline visualisation. CRS-mismatch handling already implemented.

These two scripts are the project's Layer-0 — already validated, no further work needed before they feed Week 11's crop extraction. Migrated into SiteLens with full attribution headers and dataset citations.

---

## 4. Honest framing of model performance

**The single most important framing decision in this project.** Vescovo et al.'s F1 = 0.94 is *label validation* — agreement between the authors' multi-source visual assessment and independent ground-survey photographs, measured on an independently surveyed subset, not across the full dataset (n = 140,208). The labels themselves are expert image interpretation; the 0.94 is how well that interpretation held up against photographs taken on the ground. It is not image-only model performance. SiteLens is image-only. The model's F1 will be lower, and that is correct.

**The discipline.** In every audience-facing context (README, demo, presentation, LinkedIn post, capstone submission), the two numbers are reported separately and never conflated:

- "Vescovo et al. 2025 ground truth: F1 = 0.94 on an independently surveyed validation subset; dataset n = 140,208."
- "SiteLens model: F1 = [actual measured number] (image-only classification, evaluated against held-out test split of Vescovo labels)."

A target F1 > 0.6 for image-only binary classification (destroyed vs. survived) is a defensible MVP threshold. Better is welcome but not required.

**Why this matters.** A capstone presentation that quotes "F1 = 0.94" as the model's accuracy will be (correctly) read as either dishonest or incompetent by anyone who has worked with the dataset. The same applies to downstream audiences — bootcamp instructors, PhD admissions, future employers. The only durable position is the honest one: this model is rigorously evaluated against the strongest ground truth available for this disaster, and the actual measured number is reported transparently.

**Parallel to Sensing Risk's stage-claim discipline.** The Sensing Risk decisions log §1 holds a rule that strong CV evidence must not pull the hardware claim from "Idea" toward "Design." The same rule applies in reverse here: a strong ground-truth dataset must not pull the model-performance claim toward the ground-truth number. Each claim earns its own evidence.

---

## 5. Bootcamp alignment

**Demo Day:** Thursday 11 June 2026 (actual presented date; the scheduled Sunday 14 June was superseded), 09:30–11:30, morning slot.

**Capstone scope submission:** Week 11 Day 2 — Monday 1 June 2026 (public commitment to the build, after which scope is locked).

**Capstone submission:** Week 12 Day 5 — Thursday 11 June 2026.

**Current position (10 May 2026):** start of Week 8. Behind on Weeks 6 (CNN material) and 7 (transformers, BERT, fine-tuning).

**Catch-up strategy: subsume, do not separate.** Week 6 and 7 material is caught up by being used in subsequent weekly projects, not by going back to revisit lectures cold. Specifically:

- Week 7 BERT/embeddings → used in Week 8's vector DB project (foundation for the report-retrieval layer).
- Week 6 CNN training → used in Week 11's capstone classifier.

This means catch-up happens by forward motion, with one short evening review (60–90 min) of the relevant lecture notebook before each dependent week. Two evening reviews total: one this week (Week 7 BERT/embeddings, before the Week 8 vector DB project), one before Week 11 starts (Week 6 CNN training).

**Catch-up status (18 May 2026).**

- *Week 7 BERT / embeddings:* paid down implicitly through the Week 8 hackathon. Sentence-transformers, vector DB, and RAG are now operational knowledge rather than lecture material. No formal revisit needed.
- *Week 6 CNN training:* banked evening of 18 May 2026. Anchored against the bootcamp's cats-vs-dogs notebook roadmap as a direct Week 11 capstone template. Concepts covered: convolution and parameter sharing, pooling and translational invariance, ReLU and output activations (sigmoid vs softmax), binary cross-entropy + Adam, overfitting diagnostics, dropout + data augmentation + L2 regularization, class imbalance handling. Transfer learning (MobileNetV2 / ResNet50) deferred to Wed 20 May 2026 for hands-on resolution once crops are loadable.

Both evening reviews from the original catch-up commitment are now complete. Forward motion is unblocked.

**Week-to-deliverable mapping.**

| Week | Dates (Sun–Thu) | Bootcamp topic | SiteLens project deliverable |
|---|---|---|---|
| 8  | May 10–14 | NLP, vector databases, RAG | Inspection-precedent retrieval prototype (Pinecone + sentence-transformers) |
| 9  | May 17–21 | Prompt engineering, open-source LLMs | Inspection report generator: structured record → narrative report |
| 10 | May 24–28 | Agentic AI, MCP | Thin agent (bbox in → report out) + Streamlit audience dropdown + CV warm-up baseline on Wajima crops |
| 11 | May 31–Jun 4 | Capstone build (scope due Mon Jun 1) | CV classifier on Noto crops + scene-level pipeline + per-class F1 evaluation |
| 12 | Jun 7–11 | Capstone build (submit Thu Jun 11) | README + presentation deck |
| 13 | Jun 11 | Demo Day (Thu, same day as submission) | Present |

**Week 10 plan, sharpened (19 May 2026).**

- *Sun–Mon 24–25 May 2026:* thin agent — bbox-in → report-out wrapper over the existing audience translator, Streamlit audience dropdown, multi-record case (senior-coordinator audience as one of many per the SR §4 voice-localisation extension). Half day total. Delivers Week 10's curriculum requirement (agentic AI / MCP) without expanding scope.
- *Tue–Thu 26–28 May 2026:* CV warm-up against the 2,045 Wajima crops. Load `labels.csv` into a `flow_from_dataframe` generator. Define the small CNN from the cats-vs-dogs template at 64×64. Run 5 epochs from scratch and 5 epochs with MobileNetV2 transfer learning. Plot per-class F1, training-vs-validation loss, AUC. Goal: a baseline number in hand before Week 11 starts, so the capstone build is iteration not from-zero.

The original Week 10 framing as "held loosely / consolidation/recovery time if 8–9 ran hot" no longer holds — both halves of the week are now productive. The thin agent is genuinely thin because the audience translator does the heavy lifting.

**Workweek discipline.** Israeli Sunday-to-Thursday workweek. Mornings: bootcamp lectures (exploratory learning). Afternoons: SiteLens building (project synthesis). Friday–Saturday: weekend, protected for rest by default. As deadlines approach (especially Weeks 11–12), some weekend work is acceptable but not expected as baseline.

**This week (Week 8, May 10–14): calm and steady.** Foundation week. Sunday: setup (repo, build log, README, file migration). Monday–Thursday: vector DB project, with one evening review of last week's BERT material. No crunch. Confidence and process induced before later weeks accelerate.

---

## 6. Architecture and weekly module decisions

*Populated as we build, week by week. Each weekly project entry captures: what was built, what was deliberately not built, what was learned, what carries to the next week.*

### Week 8 (May 10–14): vector DB / retrieval

**Built:** schema reference (`01_vescovo_schema.ipynb`), end-to-end RAG hello-world (`02_hello_world_rag.ipynb`), RAG + summarisation prototype (`03_summarisation.ipynb`). Sample data committed: 18 Wajima Asaichi fire-zone records (`data/samples/sample_records.json`, 12 destroyed / 6 survived).

**Stack:** `sentence-transformers/all-MiniLM-L6-v2` for embeddings (pre-trained, general-domain, kept as-is); Pinecone serverless for vector store; rule-based template parser + narrative generator for summarisation (NOT abstractive ML — see below).

**Architectural decision — the layered gradient (load-bearing insight of Week 8).**

The system is a layered pipeline where structure increases up the chain of command. Each tool sits in its appropriate layer; structure is not forced on lower layers where messy reality belongs.

- *Raw layer:* free-form inspector input. Messy, partial, possibly contradictory. Preserved unprocessed.
- *Retrieval layer:* sentence-transformer similarity surfaces precedent records. Semi-structured. Ranked but unaggregated. Raw records remain visible with similarity scores.
- *Narrative layer:* rule-based aggregation across the retrieved set. Deterministic, grounded, audit-ready (`parse_hits` + `narrative_sentence`).
- *Audit layer:* timestamped, attributable, version-stamped. Highest structure. Currently implicit in Pinecone metadata; will become explicit in Streamlit display.

Each layer is visible to the layer above. Field decision-maker sees raw + retrieval; senior coordinator sees narrative + audit. Nothing hidden from the floor; nothing unprocessed reaches the senior office. The structural gradient mirrors the Sensing Risk chain-of-command reduction thesis (Sensing Risk decisions log §1) — this is the empowerment thesis in product architecture.

**Rejected at the narrative layer:** t5-small as abstractive summariser. Tested 13 May 2026 on top-3 retrieved records. Output:

> *"Summary: evidence: multi-source assessment. Building destroyed. Hazard: fire. MMI 8.4 (severe shaking). evidence: multi-source assessment. evidence: multi-source assessment."*

Regurgitation with repeated phrases and no aggregation. Diagnosis: general-domain abstractive models on already-templated input have nothing to compress; they re-emit chunks. Not specific to t5-small — BART or Pegasus would fail similarly. ML summarisation belongs *above* or *below* the narrative layer (consuming the rule-based narrative + raw records, or parsing free-form input into structured fields), not *at* it.

**Implemented at Layer 5 (added 14 May 2026 — corrects the "out of hackathon scope" framing in earlier rigidity-map):** `sshleifer/distilbart-cnn-12-6` as the senior-coordinator cross-summary. Input: inspector free-form text + rule-based narrative + retrieved record texts, assembled into a single paragraph. The free-form input gives the model real material to compress (unlike Layer 3's all-templated input). Output is more extractive than deeply abstractive — the model concatenates and lightly reorders rather than synthesising — but it produces coherent, grounded text without the regurgitation pattern that disqualified t5 at Layer 3. This validates the architectural placement: ML summarisation belongs *above* the narrative layer, not *at* it.

**Tutor feedback (14 May 2026):** project described as "very original"; minimal questioning. Specific question raised: how building coordinates are obtained (answered: centroids derived from GPKG geometry at sample-generation time). Suggested extension: prompt engineering for cross-context application — maps directly onto Week 9 work and the unloosened rigidity faces.

**Deployed:** Streamlit Community Cloud at https://sitelens.streamlit.app/. Layout: dual-pane with sticky map and independently-scrolling notes column, GSI seamlessphoto basemap, deck-red palette (#A41E1E for destroyed, deliberate continuity with Slide 7 and the deck's operational-red discipline). Print-to-PDF rules stack the columns vertically. Repository: github.com/dmitriifed/sitelens, MIT license.

**Four faces of rigidity** (Week 11+ map, not today):
- *Input rigidity* — parser assumes exact template format. Loosens with a learned parser or LLM-based field extraction.
- *Coverage rigidity* — only four template fields. Loosens cheaply by extending the template (footprint, centroid, adjacent-damage context).
- *Output rigidity* — finite if/elif tree. Loosens with fine-tuned generation (capstone fine-tuning question).
- *Domain rigidity* — Vescovo schema only. Loosens highest-leverage by ingesting free-form documents (Vescovo paper PDF, MLIT damage manuals).

### Week 9 (May 17–21): prompt engineering / multi-audience translation

**Pre-work — Layer 1 crop extractor (18 May 2026).** Built `pipeline/extract_crops.py`. Layer 1 data preparation for the Week 11 capstone. Walks the Vescovo GPKG, crops each building polygon from the GSI Wajima orthophoto, writes per-building PNG plus a labels CSV in `flow_from_dataframe` shape. 2,045 valid crops extracted from 2,084 polygons in raster extent. 37 + 2 ambiguous labels dropped (damage_val 9 obstructed and 99 inconsistent per schema).

**Concepts applied:**

- *Geo stack and CRS alignment.* GeoPandas (vector) + Rasterio (raster) with explicit CRS assertion before any geometry math. Both files are EPSG:4326 so the assertion passes; the discipline of asserting is more important than the specific result.
- *Spatial filter pushed to the file driver.* `bbox=` argument on `read_file()` — no Python loop over 140k polygons just to discard most.
- *World ↔ pixel conversion via `from_bounds()`.* Rasterio's `windows` module converts world bbox to pixel window using the raster's affine transform.
- *Context padding.* 25% of larger side around each polygon. Buildings need context (neighbours, debris field, street) for damage classification; tight crops lose signal.
- *Squarify in pixel space, not world space.* Load-bearing engineering finding. At Wajima (≈37.4°N), `transform.a` (longitude degrees per pixel) is ≈1.26× larger than `transform.e` (latitude degrees per pixel) because the GSI orthophoto preserves ground distance, not degree size. Squarifying in world coordinates therefore produces a 0.80:1 pixel rectangle, squashing horizontal features by ≈20% before resize. Fix: compute the unsquared pixel window with `from_bounds()`, then extend the shorter pixel dimension to match the longer. Output is genuinely square in pixels and represents genuinely square ground area.
- *Edge-fill / low-variance filtering.* `boundless=True` returns black-filled pixels for polygons at the raster edge; some polygons near the coast capture mostly water. Filter at extract time: skip crops where >20% of pixels are exactly zero OR overall pixel std < 10. Skipped crops logged separately to `extraction_skipped.csv` so the audit record is preserved rather than silently dropped.
- *MMI as carried-but-not-used.* `USGS_MMI = 8.4` is constant across all Wajima buildings (ShakeMap pixel coarser than raster extent). Column retained in `labels.csv` despite zero predictive variance in this dataset because (a) it varies once the dataset extends beyond Wajima, (b) it varies across multi-event futures (Kumamoto, Tohoku), (c) the CNN takes images only so the column does not affect training, (d) re-extracting later costs more than carrying it now.

**Provenance discipline applied to Layer 1.** Per the new §1 entry in the Sensing Risk decisions log, the extractor emits:
- `labels.csv` with per-crop provenance: `s_fid`, filepath, centroid lon/lat, polygon WKT, pixel window (col_off, row_off, width, height), all source metadata (municipality, hazard flags, MMI, conf).
- `extraction_summary.json` with per-run provenance: run timestamp UTC, git commit, input paths and CRS, parameters used (TARGET_SIZE, CONTEXT_PAD, resampling, squarify_mode), counts (polygons in extent, dropped per reason, skipped per reason, crops written), class balance.
- Filenames `bldg_<s_fid:06d>.png` deterministic from source ID.
- Sanity-grid titles surface `s_fid` and centroid lon/lat so any visually-suspicious crop is one CSV lookup away from its source polygon.

**Sanity-check outcomes.** Stratified 6-destroyed + 6-survived grid confirms label-image consistency. Destroyed crops show debris fields and fragmented rooflines; survived crops show intact rectangular roofs. One edge-fill / coastal water crop visible in the pre-filter grid; the variance filter eliminates these on re-run.

**Open for Wednesday 20 May 2026:**
- Transfer learning vs train-from-scratch architecture decision. Recommend transfer learning (MobileNetV2 pretrained, frozen base, retrained head) on empirical grounds — small dataset typically favours it.
- Class imbalance ratio in Wajima crops (destroyed:survived) — confirm after current run, decide between class weights at training time vs stratified subsampling at extract time.

**Audience-translation build (19 May 2026).** Built `src/translation/` package: `bundle.py` (input formatter + deterministic pre-computation of peril attribution and next-action), `prompts.py` (three system instructions + temperature config for insurance / engineering / legal), `audience_translator.py` (Gemini 2.5 Flash call site returning a provenance dict). Notebook `notebooks/week09_report_gen.ipynb` with three audience output cells and three sanity grids across three test records (fire-zone destroyed, seismic-only destroyed, survived).

**LLM choice — resolved to Gemini 2.5 Flash via the new `google.genai` SDK.** The newer SDK with `genai.Client()` is the actively maintained path; the older `google.generativeai` package is legacy. Gemini 2.5 Flash chosen over 1.5 Flash for better instruction-following at similar latency. Free-tier rate limit (~10 RPM) is the operational constraint; the sanity-grid notebook design caches results to stay within budget.

**Architectural decision — guardrail accumulation discipline.** Load-bearing finding from the day. World-knowledge override emerged at the secondary-peril field: the model output "seismic" for fire-zone records because it knows the Noto 2024 event was an earthquake, regardless of constraint language asking it not to derive perils. Adding more constraint language would have masked the symptom. The fix moved peril attribution and next-action into `bundle.py` as deterministic functions; the LLM receives them as pre-computed facts in the input bundle. Its scope is register translation only.

This split — rule-based logic at Layer 3 (deterministic), LLM at Layer 6 (register) — is now the discipline. Captured as a Sensing Risk principle in the decisions log §1 ("Guardrail accumulation as maintenance liability").

**Bug surfaced and patched — peril attribution for survived buildings.** `_compute_perils` originally defaulted to "seismic" when no hazard flags were set, regardless of damage_val. For survived buildings, this produced internally contradictory output ("Damage classification: 損害なし; Primary peril: seismic"). Fixed by adding `damage_val == 0` short-circuit returning a "none (building survived)" sentinel, with one-line prompt updates per audience to render the sentinel in the audience's register. Documented as part of the broader principle: peril attribution is only meaningful for damaged buildings; the pipeline must encode this rather than relying on the model to infer it.

**Status.** Insurance audience validated against a five-criterion sanity grid (J-PIC category, primary peril, secondary peril, evidence basis, next-action). Engineering and legal audiences drafted, sanity grids produce extracted-value tables, full pass/fail evaluation lock-in deferred to Wed 20 May 2026.

**Open for Wednesday 20 May 2026.**
- Build expected-value-vs-actual pass/fail harness for all three audiences. Legal at temperature 0.0 becomes a regression test for model-version drift.
- Validate engineering and legal sanity grids at 100% pass on the three test records, or document specifically which criterion fails on which record.
- LLM A/B test deferred or skipped given Gemini 2.5 Flash is working — re-open only if a specific failure mode surfaces that requires a different model.

**Open for Streamlit integration (deferred to Week 10).**
- Wire Layer 2 (Pinecone precedent retrieval) and Layer 3 (rule-based narrative) into the bundle. Currently `translate()` accepts `precedents` and `narrative` as optional arguments but the notebook does not pass them. The full bundle (precedents + narrative + audit metadata + computed perils) is what makes the translation read as senior-grade rather than single-record.
- Add audience dropdown + "Generate report" button to the existing Streamlit demo at sitelens.streamlit.app.

**Carries forward.** The deterministic-vs-register split now applies to every future Layer 6 call. The notebook's pass/fail harness pattern becomes the evaluation template for Week 11's CV classifier output and Week 12's demo deliverable.

**Class-deck audit findings (22 May 2026).** Audit of the Week 9 implementation against the Developers Institute Week 16 prompt-engineering class deck (David / Developers Institute, "Engineering Predictable AI," May 2026, 33 slides).

*Aligned with class guidance.* Three-role split (System / User / Assistant) used correctly in `audience_translator.py` via `system_instruction` and `contents`. Temperature discipline matches "0 for code, slightly higher for human-read" — 0.0 legal, 0.2 insurance, 0.3 engineering. Structural grounding via "every fact in your output must be supported by the input data" enforced as a constraint, not as tone language. Source provision via the bundle formatter is complete: target record, retrieved precedents, Layer 3 narrative, audit metadata.

*Real gaps identified.*

- *No few-shot examples in any prompt.* All three audiences run zero-shot. The class is explicit: "the model copies your example more carefully than your words." Adding 1–2 hand-drafted exemplar outputs per audience would tighten format adherence and reduce reliance on the model's interpretation of the FORMAT block. Sized as ~2 hours per audience.
- *`max_tokens` not set in `audience_translator.py`.* One-line oversight. Per the class: "a prompt without max_tokens is a runaway bill — and a frozen UI." Currently constrained only by the prompt's policy ("Be concise"). Should be enforced. Sized as 1 line.
- *No explicit escape hatch.* The class recommends a "NOT_IN_SOURCE"-equivalent — an instruction that lets the model say "I don't have this" rather than fabricate. Direct cause of the Week 9 audit-reference fabrication finding: the model invented `[git commit hash]` and `2024-07-30T12:00:00Z` because it had no legal way to signal absent values. Fix: one bullet per CONSTRAINTS block — "If a value required by the FORMAT is not present in the input, write [UNAVAILABLE]. Do not invent placeholder text or example values." Sized as 30 minutes total across three prompts.

*Not applicable to current scope.* Tools, multi-turn assistant history, long-horizon compaction, U-curve management — single-turn audience translation does not exercise these. Re-examine for the Week 10 thin agent build (which is multi-step and may exercise tools).

Implementation of the three gaps lands in Week 10 simplification pass (see §6 Week 10 entry below).

### Week 10 (May 24–28): thin agent + CV warm-up + simplification before features

**Simplification pass — pre-thin-agent (Sun 24 May 2026 AM).** Code is starting to splay: six numbered layers, two corpora that don't share IDs, three external services, and ~700 LOC across `src/` and `app/`. Before any new feature work, four straight-to-point moves that net *reduce* the codebase:

1. *Pre-compute the audit reference in `bundle.py` and surface it in the AUDIT METADATA section of `format_bundle()`.* Closes the audit-reference fabrication issue. Note at execution: neither of the original prompts had an Audit reference: FORMAT slot nor a CONSTRAINTS bullet about audit-reference handling — the Week 9 fabrication ("[git commit hash] / 2024-07-30T12:00:00Z") was the model self-extending the AUDIT METADATA block in user content. The pre-computation half is the actual fix — give the model a concrete fact and the invitation to fabricate one disappears. `_PIPELINE_VERSION` and `_AUDIT_REFERENCE` constants added as module-level; held deterministic (no live timestamp, no git hash lookup) so `format_bundle()` stays bit-identical across calls and the legal harness's temperature-0.0 regression property is preserved. Value: SiteLens-v0.9-w10 / Vescovo2025 / GSI 2024-01-11. Estimated 1 hour.
2. *Add `max_tokens` to `audience_translator.py` per the class-deck audit.* One line. Estimated 5 minutes.
3. *Add an explicit escape hatch (`[UNAVAILABLE]` instruction) to every audience CONSTRAINTS block.* Estimated 30 minutes across three prompts.
4. *Add one or two few-shot examples per audience prompt.* The class-deck audit's largest single gap. Estimated 2 hours per audience for hand-drafted exemplars validated against the existing pass/fail harness.
5. *Replace Layer 5 distilbart with Gemini Flash at temperature 0.3.* Currently downloads ~300MB on cold-start, occupies memory, slows first interaction. Gemini already in the stack for Layer 6; reusing it eliminates one model dependency, no model download, no transformers/torch in runtime. The Layer 5 cross-summary becomes another `translate()`-style call with a fifth "senior coordinator" persona. The architecture note in the Streamlit Layer 5 expander (about t5-rejection) stays as a teaching artefact — the claim that *abstractive ML belongs at Layer 5, not Layer 3* is still true; only the model used changes. Estimated 1 hour.
6. *Unify the corpora — re-index Pinecone against `labels.csv` (the 2,045-record corpus).* Eliminates the schema-resilient `.get()` defaults in `bundle.py` because every retrieved record will have every field. Removes a category of "field X not found" bugs at the seam. Estimated half day.

These six moves net *reduce* the codebase: fewer files (no distilbart loader), fewer defensive branches (no schema-resilient `.get()`), fewer prompt CONSTRAINTS bullets (no audit-reference handling). Right direction before adding the thin agent on top.

**Simplification pass — moves 1–3 landed (Mon 25 May 2026, pre-thin-agent).** Moves 1 (audit-reference pre-computation in `bundle.py`), 2 (`max_tokens` in `audience_translator.py`), and 3 (`[UNAVAILABLE]` escape hatch in all three CONSTRAINTS blocks) executed as planned. Post-patch harness run on the existing `test_records`: all three audiences (insurance / engineering / legal) at 100% pass. Legal at T=0.0 confirmed bit-identical to the pre-patch run — `audit_reference` is surfaced in the AUDIT METADATA section of `format_bundle()`, which the model reads as ambient context rather than a FORMAT slot to fill; the change populates a fact the model was previously self-extending, but does not alter the output token sequence for well-formed records. Bit-identical result also confirms moves 2 and 3 do not perturb legal-audience output for records where all required values are present. Moves 4–6 deferred; not required for the thin-agent build.

**Thin agent build (Mon 25 May 2026).** Bbox-in → report-out wrapper over the existing audience translator. The audience translator does the heavy lifting; the agent is the wrapper. Multi-record case (senior-coordinator audience as one of many per the §4 voice-localisation extension) folded in as the agent's natural multi-record path. Streamlit click-on-marker target selection closes the dropdown-only interaction loop. Delivers Week 10's curriculum requirement (agentic AI / MCP) without scope expansion.

**CV warm-up (Tue–Thu 26–28 May 2026).** Load `data/noto_crops/labels.csv` into `flow_from_dataframe`. Baseline small CNN at 64×64 from the cats-vs-dogs template (per the 18 May CNN recap). Run 5 epochs from scratch with class weights; 5 epochs with MobileNetV2 transfer learning. Plot per-class F1 and AUC. Goal: a baseline number in hand before Week 11 capstone build proper, so the capstone is iteration not from-zero.

**Article-decisions journal setup (Sun 24 May 2026 evening, 30 min).** Create `/article/article_decisions.md` and capture initial framing decisions while fresh: title candidates, argument structure, reference list, parametric-visualization specification (per §1 upstream-justification entry's visual methodology subsection). No real article work — just capture so the framing doesn't get lost between now and post-Demo-Day.

**Open for Wednesday 27 May 2026 (CV mid-week checkpoint).**
- Transfer learning vs train-from-scratch architecture decision (deferred from Week 9). Decide on empirical grounds: per-class F1 on a small validation split, training time per epoch, ease of explanation in the capstone presentation.
- Class imbalance ratio in Wajima crops — confirm after first training run, decide between class weights at training time vs stratified subsampling at extract time.

---

## 7. Evaluation discipline

**Pre-Week-11 commitments (18 May 2026):**

- *Report per-class F1, precision, recall, and confusion matrix — not accuracy.* The class imbalance in Vescovo (destroyed is a small minority of 140,208 buildings) makes accuracy uninformative. A model with 95% accuracy that catches 30% of destroyed buildings is useless for triage; a model with 80% accuracy that catches 90% of destroyed buildings is the product. Per-class metrics are the only honest report.

- *Track model F1 and Vescovo's label-validation F1 separately.* The §4 honest-framing discipline applies: every published number includes both, never conflated. Expected model F1 in the 0.6–0.75 range for image-only binary classification at 64×64; that is a defensible result and the honest one. Quoting Vescovo's 0.94 as the model number is the single most damaging move available.

- *AUC as a complementary monitoring metric during training.* AUC is threshold-independent and more honest than accuracy on imbalanced data. Default monitoring set: training loss, validation loss, validation AUC, validation per-class F1.

*The full evaluation harness — confusion matrix visualisation, train/val/test split discipline, held-out test set protection, baseline-vs-model comparison framing — locks in Week 11 against the actual capstone model.*

---

## 8. Demo narrative

Six-beat structure inherited from the Sensing Risk demo video concept (Sensing Risk decisions log §11, post-submission asset). Evolves as the build evolves; final draft in Week 12 against the actual demo state.

**Week 8 / hackathon demo (Day 3 deliverable):**

1. *The problem* — inspector at a damaged building, senior staff in office, decision asymmetry.
2. *Free-form input* — inspector describes what they see in plain English.
3. *Retrieval* — similar past records surface with similarity scores. Raw, ranked, unaggregated.
4. *Narrative* — rule-based aggregation produces a structured field assessment.
5. *Audit* — timestamped, attributable, model-versioned record for the senior coordinator.
6. *What's next* — four rigidity faces, how they loosen toward Week 11.

The four layers are visible on one Streamlit page. The viewer's eye moves down through the structural gradient — that's the demo.

---

## 9. Repository structure

Updated May 11 2026 to reflect Week 8 refactor.

```
sitelens/
├── README.md
├── LICENSE
├── .gitignore
├── sitelens_build_log.md           (this file)
├── .env                            (gitignored — PINECONE_API_KEY etc.)
├── data/
│   ├── README.md                   (data attribution: Vescovo et al., GSI)
│   ├── raw/                        (gitignored — full GPKG, GSI tiles)
│   ├── processed/                  (gitignored — embeddings cache, generated text)
│   ├── samples/                    (committed — 20-record JSON for hello-world & tests)
│   │   ├── generate_samples.py     (run once to produce sample_records.json)
│   │   └── sample_records.json     (committed after generation)
│   └── crop_extractor.py           (Week 11 deliverable)
├── notebooks/
│   ├── 01_vescovo_schema.ipynb     (schema reference, value distributions)
│   ├── 02_hello_world_rag.ipynb    (Week 8 — Pinecone + sentence-transformers)
│   ├── week09_report_gen.ipynb     (Week 9 deliverable)
│   ├── week10_agent.ipynb          (Week 10 — optional)
│   └── week11_classifier.ipynb     (Week 11 deliverable)
├── src/
│   ├── data/
│   │   ├── load_vescovo.py         (GPKG loading, spatial filters)
│   │   └── records_to_text.py      (row_to_text, gdf_to_records)
│   ├── embedding/
│   │   └── embed_records.py        (sentence-transformer wrapper, lazy-load)
│   └── retrieval/
│       └── pinecone_client.py      (connect, upsert, query helpers)
├── model/
│   ├── train.py                    (Week 11 deliverable)
│   ├── evaluate.py                 (Week 11 deliverable)
│   └── weights/                    (gitignored except placeholder)
├── pipeline/
│   ├── fetch_gsi_tiles.py          (Layer-0 — GSI tile fetcher, validated)
│   ├── regenerate_multihazard.py   (Layer-0 — polygon overlay + multihazard vis, validated)
│   └── run_inference.py            (Week 11–12 deliverable)
├── report/
│   ├── generator.py                (Week 9 deliverable)
│   └── prompts/
└── app/
    └── streamlit_app.py            (live on Streamlit Community Cloud)
```

**Run all pipeline scripts from the project root (`sitelens/`).** Relative paths in scripts resolve against CWD.

---

## 10. Open questions

- Bootcamp T&Cs reviewed for IP language (verification step from initial setup discussion). Quick read of enrolment agreement; search for "intellectual property," "ownership," "deliverables."
- Pinecone free tier quota — confirm sufficient for Week 8 + Week 9 demos.
- LLM choice for Week 9 report generator — Gemini 1.5 Flash (free tier), OpenAI API, or local Mistral-7B. Decision deferred to start of Week 9 based on bootcamp-provided credits and time budget.
- Whether to migrate the multihazard rendering script from Sensing Risk into SiteLens or keep it Sensing Risk-only. Lean: keep it Sensing Risk-only; SiteLens produces its own predicted-vs-ground-truth visualisations.
- License: MIT confirmed as default. Switch only if a specific reason emerges.
- Repo public from day one, or private until demo day? Default: private until Week 12, public for Demo Day. Easy to flip.
- Multi-input senior summary (surfaced 14 May 2026 — Week 9 candidate). Layer 5's coordinator role is inherently cross-assessment; the current single-input version technically works but doesn't demonstrate the senior-coordinator value proposition. Implementation needs: session-state queue of assessments, "add to summary" UI control, list-aware Layer 5 input construction, prompt scaffolding so distilbart treats the input as multiple discrete assessments rather than one long stream (real concern at 1024-token input limit). Pairs naturally with Week 9 prompt-engineering theme. 2–4 hours of focused work.

- Field Assessment caption redundancy (fixed 14 May 2026). The narrative + stats line repeated the same information. Replaced stats line with assessment metadata — retrieved-precedent count, average similarity score, audit signal ("rule-based aggregation, no ML at this layer"). Layer 5 caption mirrors with inverse signal ("abstractive synthesis, may rephrase but does not invent facts"). Architecture surfaces in one line per layer.

- Project virtual environment switch (May 2026). Migrated from global Python env to `.venv` in repo, curated `requirements.txt` reflecting actual deployed dependencies (drops stale `pinecone-client` for `pinecone`, removes commented-out future-week placeholders). Prerequisite for predictable Streamlit Cloud deploys and Week 11 CV dependency isolation.

- Evidence-class axis (surfaced 13 May 2026, hackathon Day 1). The layered gradient (raw → retrieval → narrative → audit) is the *structural* axis. There is an orthogonal *epistemic* axis the system does not yet track: each datum is one of *conclusive/definitive* (e.g. Vescovo damage label, peer-reviewed measurement), *cross-referential/supportive* (e.g. similarity score, hazard-zone overlay, multi-source agreement), or *subjective/personified* (e.g. inspector field note, witness statement). Both axes matter independently. A definitive record at the raw layer is treated differently from a subjective record at the audit layer; the current system collapses the second axis. For Week 11+: data model should carry an `evidence_class` field; UI should surface class (colour, label, qualifier). Parallel to consular/legal/intelligence systems (documents vs cross-references vs interview); deck's Slide C has a related but distinct framework (citation-strength classes A–D for external sources). Worth a structured exploration before Week 11 capstone scope is locked.

**Closures (18 May 2026):**

- *LLM choice for Week 9 report generator — closed.* Distilbart-cnn-12-6 retained at Layer 5 (generalist cross-summary, local, deterministic, demo-day robust). Candidate Gemini 1.5 Flash to be A/B tested Wed 20 May 2026 at the new audience-translation layer (Layer 6), where audience-specific semantic understanding matters more than reproducibility. Likely outcome: split-stack — local model at Layer 5 for cross-summary, remote model at Layer 6 for audience translation, with a Demo-Day graceful-degradation fallback if remote quota or network fails.

- *Multi-input senior summary — closed, reframed.* Subsumed into the audience-translation build as one audience among many (the senior coordinator is one of the seven downstream audiences identified in the Sensing Risk decisions log §4 voice-localisation extension). The feature is delivered as a special case of the general translation pattern: same prompt scaffolding, longer input bundle (5–10 assessments rather than one). No separate UI plumbing.

**New open question (18 May 2026):**

- *Transfer learning vs train-from-scratch for the Week 11 capstone classifier.* Decision deferred to Wed 20 May 2026 once first crops are loadable and a baseline can be run. Default recommendation: transfer learning (MobileNetV2 pretrained on ImageNet, frozen base, retrained Dense + Dropout + Sigmoid head on Noto crops). Decision criteria: (a) per-class F1 on a small validation split with 10 epochs of each approach, (b) training time per epoch, (c) ease of explanation in the capstone presentation. Pragmatic instinct: transfer learning wins on small datasets, but train-from-scratch may produce a more interpretable story for the bootcamp evaluator.

**Closures (19 May 2026).**

- *LLM choice for Week 9 — closed.* Gemini 2.5 Flash via the new `google.genai` SDK with `Client()` pattern. Free-tier rate limit (~10 RPM) operational, manageable with notebook caching. The earlier "split-stack: local distilbart + remote Gemini" plan held — distilbart stays at Layer 5 for generalist cross-summary, Gemini at Layer 6 for audience translation.

- *Multi-input senior summary — closed, reframed.* Delivered as the "senior coordinator" audience persona in the voice-localisation framework (per SR decisions log §4 extension). Multi-record input is handled by the same `translate()` function passing a record list rather than a single record; no separate UI plumbing or feature track.

**New opens (19 May 2026).**

- *Pass/fail harness validation for engineering and legal audiences.* Pattern designed Tuesday; lock-in deferred to Wed 20 May 2026.

- *Layer 2 precedent + Layer 3 narrative wiring into audience bundle.* `translate()` already accepts the arguments; Streamlit integration in Week 10 is the natural moment to wire them up against the existing Pinecone retrieval and rule-based narrator.

- *Evidence-class axis (carried open from Week 8 hackathon, 13 May 2026).* Still open. Becomes natural to surface when (a) the pass/fail harness has visibility into how the model treats single-source vs multi-source records, and (b) Streamlit display can colour-code records by class. Re-evaluate before Week 11 capstone scope is locked.

**Closures (22–24 May 2026).**

- *LLM choice for Week 9 report generator — confirmed.* Gemini 2.5 Flash via the new `google.genai` SDK. Free-tier rate limit (~10 RPM) operational. Distilbart at Layer 5 to be replaced with Gemini Flash during Week 10 simplification pass (entry above) — completes the rationalisation of LLM-model dependencies to one provider, two temperatures.
- *Audit-reference fabrication — closed (Mon 25 May 2026, Move 1).* Week 9 fabrication of `[git commit hash]` / `2024-07-30T12:00:00Z` was the model self-extending the AUDIT METADATA block in user content — neither prompt had an `Audit reference:` FORMAT slot nor a CONSTRAINTS bullet for it, so the failure mode was self-extension, not filling a specified slot. Fix: pre-computed `_AUDIT_REFERENCE` constant surfaced in `format_bundle()` AUDIT METADATA section; no FORMAT change required. Legal T=0.0 post-patch output is bit-identical to pre-patch — confirms `audit_reference` reads as ambient context, not a model-generated FORMAT field. Same failure class as the secondary-peril world-knowledge override (Tue 19 May): the model fills any gap in the structure it perceives; the fix is to leave no gap.
- *Two-corpus seam (Layer 1 labels.csv vs Layer 2 sample_records) — fix scoped.* Bridged via schema-resilient `.get()` patches in `bundle.py` for Week 9 demo; full unification deferred to Week 10 simplification pass (re-index Pinecone against `labels.csv`).
- *Streamlit horizontal scroll — fixed.* Global CSS injection targeting `div[data-testid="stCode"] pre` with `white-space: pre-wrap` and `word-wrap: break-word`. Implemented in `streamlit_app.py` deploy 21 May 2026.

**Closures (25 May 2026).**

- *Week 10 simplification pass, moves 1–3 — landed.* Audit-reference pre-computation (Move 1), `max_tokens` (Move 2), and `[UNAVAILABLE]` escape hatch (Move 3) executed pre-thin-agent. All three audience harnesses (insurance / engineering / legal) at 100% pass on existing `test_records`. Legal T=0.0 bit-identical to pre-patch. Moves 4–6 deferred pending thin-agent completion.

**New opens (24 May 2026).**

- *Architecture infographic for the layered pipeline.* Visual showing six layers, deterministic-vs-LLM call-outs per layer, provenance flow as a side rail, audience fan-out at Layer 6. Reusable asset for Demo-Day presentation, post-Demo-Day article, future Forge / partner conversations. Design system: deck-monochrome plus deep-red accent (#A41E1E), Inter typeface. Scheduled to draft Sun 24 May 2026 PM or Mon 25 May 2026 AM as a 1-hour artefact.
- *Field-fast UX variant (per SR §1 entry on architecture-legible vs field-fast inversion).* Not built; not bootcamp scope. Logged for future product-roadmap awareness — Phase 1 deliverable for SR when partner pilot opens.
- *Layer 2 / Layer 3 wiring into audience-translation bundle.* Currently `translate()` accepts the arguments but the notebook does not pass them. Streamlit integration on 21 May 2026 wires Layer 2 precedents and Layer 3 narrative; notebook still uses isolated `translate()` calls. Low-priority cleanup; notebook is for development not demo.

**Week 11 — Layer-1 classifier complete (6 Jun 2026).**

`model/train.py` and `model/evaluate.py` replaced placeholders with full production scripts. MobileNetV2 (ImageNet-pretrained, frozen backbone, single-logit head) trained on 1,967 deduplicated building crops from `data/noto_crops/all/`. Three fixes surfaced during first run and resolved before results were accepted:

1. *CROPS_DIR path.* Placeholder assumed `data/noto_crops/crops/`; actual extraction output is `data/noto_crops/all/`. Corrected in `train.py` CONFIG block.
2. *`s_fid` type mismatch.* `crop_path()` called `int(s_fid)` but `s_fid` values are compound strings (e.g. `20230303-49281-13461-s-7542`). Filenames are sequential integers assigned at extraction time, not derived from `s_fid`. Fixed by reading `filepath` column directly from `labels.csv` when present; `crop_path()` retained as fallback.
3. *Duplicate `s_fid` rows — leakage risk.* `labels.csv` contained 27 duplicate building IDs. Per-row split without dedup put twin rows on opposite sides of train/test, inflating test-set size from 300 to 322 and exposing ~22 buildings to both training and evaluation. Fixed by `drop_duplicates(subset="s_fid")` in `load_labeled_frame()` before the split. Working set: 1,967 rows.

**Evaluation results (leakage-free held-out test, n = 296, CPU, 30 epochs with patience 6):**

| | precision | recall | F1 |
|---|---|---|---|
| survived | 0.919 | 0.983 | 0.950 |
| destroyed | 0.918 | 0.692 | 0.789 |
| **macro** | **0.919** | **0.837** | **0.870** |

ROC-AUC 0.918. Class imbalance (~3.5:1) handled with `BCEWithLogitsLoss pos_weight` derived from the training split. Test split locked to `model/weights/test_split.csv` on first run; `evaluate.py` always scores the same buildings.

**Correction (27 Aug 2026) — the "locked on first run" claim above is wrong.** It is retained, not overwritten, because it is the record of what was believed when these numbers were accepted. `train.py:161-162` rewrites `test_split.csv` unconditionally on every run; there is no `if SPLIT_OUT.exists()` guard anywhere, and "lock"/"locked" appears only in comments. The split held across reruns only because `SEED=42` is fixed and `load_labeled_frame()` is deterministic. The 0.789 / 0.870 / 0.918 figures above stand — the audit confirmed the split itself is leakage-free. See the code audit below (27 Aug 2026), Correction 1.

Full-dataset predictions written to `data/noto_crops/predictions.csv` for demo wiring (pre-computed lookup; the Streamlit app loads no model live).

*Honest framing enforced in output:* `evaluate.py` prints model F1 and Vescovo et al. 2025 ground-survey F1 = 0.94 side by side with an explicit label that they are different kinds of number. Never conflated.

- *`torchvision` added to requirements.txt.* Missing from requirements despite being a direct dependency of `model/train.py` and `model/evaluate.py`. Installed as `torchvision 0.27.0+cpu`; `requirements.txt` updated to `torchvision>=0.15.0`.
- *README overhauled.* New opening blurb, live-demo badge (deep-red, for-the-badge), Mermaid architecture diagram (deterministic vs model nodes colour-coded), Technical approach section with evaluation table and two-number framing, Status checklist updated to reflect all completed layers.
- *Architecture diagram.* Mermaid flowchart committed to README — zero image-management overhead, GitHub-native rendering, version-controlled. Fulfils the reusable-asset log entry from 24 May 2026.

---

**Week 12 — deployment hardening, UI, submission (7–11 Jun 2026).**

- *Layer-5 summariser moved off distilbart.* distilbart-cnn-12-6 removed from the runtime; the Layer-5 abstractive-summary placement now routes through Gemini 2.5 Flash. This is what brought the deployed app under the Streamlit Community Cloud ~1 GB memory ceiling (no ~300 MB model download on cold start). The "ML summarisation placement" expander is retained in the app as a teaching artefact; the claim that abstractive ML belongs at Layer 5 not Layer 3 still holds, only the model changed. [Note: the earlier `SITELENS_LOCAL_ML` gating idea did not ship; `sentence-transformers`/MiniLM stays in the runtime because the live semantic path needs it. README line 102 still names distilbart and needs a one-line correction.]
- *Dual retrieval confirmed live and parallel* (`streamlit_app.py` ~640–667, commit f6258ef). Building-number or map-click routes to a spatial path via `neighbours_by_distance()` over the local GeoDataFrame, scores in metres, no Pinecone. Free-text routes to a semantic path via all-MiniLM-L6-v2 against Pinecone, top-k cosine. Earlier "distance replaced Pinecone" notes were a misread; both modes ship.
- *Welcome / landing page.* Single-session gated screen (`session_state["entered"]`): brand title, a what-it-does paragraph (Noto, GSI orthophotos + Vescovo labels), "Who it is for" (insurance / structural / legal), and a four-step "How to use it". Pinecone and the embed model are deliberately not initialised until the user clicks "Open the demo", so the landing paints fast and carries fewer cold-start failure surfaces; `st.stop()` after, so the app proper renders only post-entry.
- *Map, two layers.* GSI tile base (attribution carried), fractional zoom, `prefer_canvas`. Layer one: all buildings as a `MarkerCluster` of faint white dots (tooltip = building number) that collapses to a bubble when far and breaks to individuals at zoom ≥ 17. Layer two: the assessed buildings drawn as footprint polygons via `folium.GeoJson` from `polygons.parquet` (`load_polygons()`), filled by damage colour (destroyed #A41E1E, survived #2A7A2A), the selected building outlined white and heavier, with a CircleMarker fallback when a footprint is missing. Per-building popup shows the readable name, retrieval score, record text, and the pre-computed model call (predicted label, P(destroyed), and a check/miss mark against the Vescovo ground-truth label). Adaptive auto-zoom from geographic spread (single building → 18, wider spreads step down toward 13), plus a rendered legend.
- *Map-state handler.* `st_folium` is called with `returned_objects=[]` so folium interactions do not trigger Streamlit reruns. Viewport (centre/zoom) is persisted to session state only when the user actually pans or zooms, so generating a report or changing the target dropdown does not re-zoom. A `_fit_all_run` flag handles st_folium reporting a one-run-stale centre on the forced rerun after ASSESS, trusting computed values on that run. The map column renders before the notes column so click state is ready downstream.
- *Inputs and routing.* Three reconciled entry points: a scenario-preset selectbox (picking one fills the query and zeroes the building number), a building-number input (overrides the description, resolved to `s_fid` via `bldg_index()`), and a free-text query. Mutual-exclusion callbacks (`_clear_query` / `_clear_bldg`) stop number and text competing; `top_k` (1–10) sets the target-plus-neighbours count; ASSESS is the single run trigger, routing the number path to `neighbours_by_distance()` and the text path to semantic retrieval.
- *Audience and report controls (Layer 6).* After ASSESS, an audience selectbox (insurance / structural / legal), a target-building dropdown that sets `layer6_target_id` (which highlights that building white on the map), and a REPORT button that runs the Gemini audience translation for the selected record, with an audit panel exposing the underlying records.
- *Cleanup pass.* Interface decluttered before Demo Day as general practice, removing redundant elements and tightening the layout so the structural gradient reads without noise.
- *Layout — Route B.* Full-width map with the right-hand panel lifted to a translucent fixed overlay via `.st-key-sidepanel { position: fixed !important }` (the `!important` was the specificity fix) plus a JS `querySelector` hook. Brand title "Site" (white) + "Lens" (sensing red) as a reusable constant used on both the landing and demo screens; "AI" dropped from the header.
- *README opening reframed* to lead with self-assembled data and multi-cause attribution (per Marina's "lead with unique contributions"). Data framed as self-assembled (paired and processed open sources), not self-collected.
- *Repo.* Public. Two clean commits (translation layer, then Week 11 classifier + README). "claude" contributor attribution retained as appropriate for a GenAI programme. `app/gradio_demo.py` placeholder deleted; Streamlit Community Cloud is the deployment, Gradio dropped under deadline.
- *DI scope form filed* (Octopus). Corrections at submission: crop count 1,967, F1 figures, FAISS = No, LoRA = No, Streamlit Community Cloud as deployment.

**Demo Day (11 Jun 2026).**

- Presented and submitted. Deployed app: sitelens.streamlit.app. Tutor feedback pending: bootcamp-side capstone review, plus a more detailed competency mapping on my side (expansion of `SiteLens_competency_mapping.md`).
- Demo Day occurred Thu 11 Jun 2026, same day as submission. §5 and the §6 week-table corrected from the placeholder "Sunday 14 June".
- Submission-form residuals at close: portfolio link and job-tracker link. Job tracker — Google Sheet created for immediate submission (10-column template), Huntr preferred long-term; HQ Architects R&D logged as first entry. Portfolio hosting undecided (Notion / Read.cv / GitHub Pages / Cargo / Framer); blocks any application that cites a portfolio link.
- `SiteLens_competency_mapping.md` produced (supervised learning, RAG, embeddings, transformer inference, evaluation discipline, deployment mapped to artefacts) as evidence for the bootcamp homework-requirement appeal. [flagged for the item-2 adjustment pass.]

**Demo Day deck (capstone presentation).**

- Kept as a separate artefact from the Deploy-meetup venture deck; the capstone deck stays SiteLens-framed with Sensing Risk as motivation only, nothing overstated.
- Structure (six-beat narrative from §8 as the spine, final-drafted against the live app): cover; a trajectory / dissipation-gradient slide (footer corrected from a leftover "Sensing Risk · DEPLOY 2 · 2026" to "SiteLens · DI · 2026", the naming-boundary catch); the pipeline slide (Pinecone RAG, confirmed accurate); the retrospective slide (SEMANTIC COLLAPSE, symbol 1.00); the two conceptual slides (irreducible-core / end-argument, and the developments-in-pale roadmap); and the Thanks slide (DI instructors + GenAI & ML cohort credit, contact block; "BOOTACMAP" typo caught and fixed).
- Key findings as presented, separated and never conflated: image-only model F1 0.789 destroyed / 0.870 macro / ROC-AUC 0.918 (n = 296, leakage-free) against Vescovo 0.94 (human ground survey, n = 140,208); semantic collapse on templated descriptions (scores 1.00) drove the building-neighbour path to distance, which also matches how damage clusters physically; duplicate-`s_fid` leakage caught before results were accepted; fire-vs-seismic decomposition (311 fire / 131 seismic of 442 destroyed) as the multi-cause signal; deterministic peril attribution in the pipeline with the LLM confined to register translation; self-assembled GSI + Vescovo data as the honest origin story.
- Delivery: full run-through against the deployed app; graceful-degradation fallback prepared in case Gemini quota or network failed live. Q&A note kept ready, why the semantic path is still live if a reviewer sees the pipeline slide and the retrospective slide together (both retrieval modes ship; the retrospective is scoped to the neighbour path only).
- Rendered in the shared design system (Inter, operational-red #A41E1E for damage only, dissipating emphasis); token definitions live in the SR decisions log, not here.

**Closures (Demo Day).**

- *Two-corpus seam — closed.* Pinecone re-indexed against `labels.csv` via `pipeline/reindex_pinecone.py`; the schema-resilient `.get()` defaults in `bundle.py` are no longer load-bearing. (Supersedes the "deferred to Week 10 simplification pass" line in §10.)
- *`max_tokens` — closed.* `max_output_tokens=2048` set in `audience_translator.py` as the runaway-cost circuit breaker.
- *`[UNAVAILABLE]` escape hatch — closed.* Present in all three audience CONSTRAINTS blocks; the Week 9 audit-reference fabrication class of failure is addressed (audit reference pre-computed, no longer prompted).

**Deferred (live for Sensing Risk / article, or carried as known gaps).**

- *Few-shot exemplars — not done.* All three audience prompts remain zero-shot. The class-deck audit's largest single gap; carried open.
- *Evidence-class axis* (definitive / supportive / subjective). Not built; carried to Sensing Risk Phase 2 and as an article candidate.
- *Field-fast UX variant.* Route B's map-first overlay is a partial step; the full variant remains an SR Phase-1 item.
- *Layer 2/3 notebook wiring.* Notebook still uses isolated `translate()` calls; Streamlit wires them. Low-priority cleanup, non-blocking.

**Capstone status — provisionally closed, 11 Jun 2026.** Build, evaluation, deployment, README, and submission complete. Held provisional pending (1) Marina Wyss feedback, folded as dated patches not a rewrite, (2) bootcamp-side capstone review, and (3) my own competency-mapping expansion. The two-F1 honesty audit across README, deck, LinkedIn, CV, submission is the gate before final close; the README line-102 distilbart correction is the one known accuracy gap going in.

**Code audit — `train.py` / `evaluate.py` (27 Aug 2026).** Read-only forensic audit run ahead of the 6 Sep Technion defence. Seven questions, all answered from code with `file:line` citations. Three closures, two corrections to this log, one new load-bearing finding.

- *Test contamination — closed. The number is clean.* The split structure is three-way, not two-way: `test` is carved from the de-duplicated frame at `train.py:155-156` (`TEST_FRAC=0.15`, `stratify=df["y"]`, `random_state=42`), then `val` is carved from the `train_val` remainder at `train.py:158-159` (`VAL_FRAC=0.15`, `val_rel=0.15/0.85≈0.1765`). Nominal 70/15/15 → train 1,376 / val 295 / test 296. All three are formed after `drop_duplicates(subset="s_fid")` at `train.py:98`. Early stopping (`train.py:197-212`) monitors macro-F1 on `val_loader` (`CropDataset(val, False)`, `train.py:174`); the best-only checkpoint at `train.py:206` is written on val improvement, and `evaluate.py:41` loads exactly that checkpoint. `train.py` never constructs a `test_loader`. The buildings early stopping saw and the buildings in `test_split.csv` are disjoint by construction — the reported macro F1 0.870 carries no early-stopping optimism. `pos_weight` (`train.py:166-168`) is counted from `train` only; neither val nor test rows enter it. Also clean.

- *Threshold — closed. It was never chosen.* Hard-coded literal `0.5` at `evaluate.py:46`, `evaluate.py:81` and `train.py:198`. No named constant, no config, no derivation. A repo-wide search for threshold / cutoff / `roc_curve` / `precision_recall_curve` / youden returns only prose in `README.md:119-120` and unrelated MMI banding. `roc_auc_score` is computed (`evaluate.py:58`) but only printed. No threshold selection exists in this codebase. Since nothing was tuned, test data could not have been used to tune it — the omission is what makes the answer clean.

- *Threshold sweep is cheap — closed.* `predictions.csv` carries `s_fid, true_label, pred_prob, pred_label` across 1,967 rows (the full de-duplicated frame, augmentation off, deterministic). `pred_prob` is a continuous sigmoid rounded to 4 dp. A held-out sweep is an inner join to the 296 `s_fid`s in `test_split.csv` — no re-inference required.

- *Correction 1 — the test split is not locked.* This log states "Test split locked to `model/weights/test_split.csv` on first run." That is not what the code does. `train.py:161-162` writes the file unconditionally on every run; there is no `if SPLIT_OUT.exists()` guard anywhere. "Lock" / "locked" appears only in comments (`train.py:52, 162, 164`). The split is stable across reruns only because `SEED=42` is fixed and `load_labeled_frame()` is deterministic. The consequence is load-bearing for the next experiment: any change to `labels.csv`, to the crop files on disk, or to the split constants silently rewrites the "locked" test set on the next `train.py` run, and a subsequent `evaluate.py` scores a different population while reporting the same metric names. Re-extracting crops — which is exactly what Correction 2 implies — changes `labels.csv`. The 296 `s_fid`s must be frozen as a committed artefact independent of `labels.csv`, and a write-once guard added, *before* any re-extraction. Otherwise the before/after comparison of a resolution experiment is uninterpretable, because the two arms would be scored on different buildings.

- *Correction 2 — the resolution finding.* New, and probably where recall is lost. `IMG_SIZE = 224` (`train.py:54`) and `transforms.Resize((224,224))` (`train.py:105`) match MobileNetV2's ImageNet pretraining dimension, so the network input is correct. The problem is upstream of it. Crops are stored on disk at 64×64. Native extraction windows in `labels.csv` (`window_width`) run from 8.5 px to 408 px, mean ≈ 38 px. Every building — a ~4 m house at 8.5 px and a ~190 m structure at 408 px — is normalised to the same 64×64 raster, then up-sampled again to 224.
  - *Small buildings:* ~8–20 px of real signal interpolated up ~26× in area. Whether a roofline is fragmented or intact is close to unresolvable at that scale.
  - *Large buildings:* 408 px down-sampled to 64 discards ~97% of available pixels before the model ever sees them.

  A 48× dynamic range in real information is collapsed to one tensor shape. The 64×64 intermediate is a lossy bottleneck in both directions, and it is a sampling decision in our pipeline, not a model limitation. This is the same class of defect as the world-vs-pixel squarify bug (§6, 18 May) — geometric fidelity of the sample before the model. One instance was found and fixed; this is a second instance, unfixed. Direct bearing on the destroyed-class recall of 0.692 at precision 0.918: the error-concentration analysis (30–31 Aug) should treat `window_width` as the primary slice axis, not a secondary one.

- *Correction to the planned error analysis — there is no damage grade to slice by.* Vescovo's schema is natively binary: survived (0) / destroyed (1), plus 9 (obstructed) and 99 (missing or inconsistent). There is no graded scale and therefore no binarisation cut with adjacent grades. The ambiguity axis has to come from the `conf` column and from the 37 class-9 obstructed buildings that were dropped at extraction — those are precisely the hard cases, and the model is currently never evaluated on them. Worth stating out loud rather than leaving implicit.

- *Vescovo 0.94 — verified against source, and narrower than this log implies.* Now published as Vescovo et al., ESSD 17, 5259 (2025). The 0.94 is the harmonic F1 between survived and destroyed classes, measuring agreement between the authors' own multi-source visual assessment and independent ground-survey photographs supplied by Tokoha and Tohoku University teams, computed over roughly 40 m corridors around documented survey paths in four settlements plus scattered rural areas. It is not measured across 140,208 buildings — 140,208 is the dataset size. This log and the SR decisions log both pair the two figures in a way that reads as though the F1 spans the full dataset. Both should be amended to: "F1 0.94 on an independently surveyed validation subset; dataset n = 140,208." Second-order but useful: the Vescovo labels are expert image interpretation validated against ground photographs, not ground survey itself. Our model attempts the same visual task the annotators performed, which makes 0.94 a reasonable statement of the human ceiling on this imagery — still not a number to subtract from, but closer in kind than "a different kind of number" conveys.

- *External comparable located — and it is favourable.* Zhang et al., Remote Sensing 17(17):3116 (2025), "Deep Learning-Based Collapsed Building Mapping from Post-Earthquake Aerial Imagery." Same event, same region: trained on Wajima, Machinomachi and Ukai; tested on Suzu (Noto) and Mashiki (Kumamoto 2016). Aerial imagery at 0.2 m/px — 2.35× finer than our GSI z=18 at ~0.47 m/px. Architecture: PVTv2 encoder with an Uncertainty-Guided Fusion decoder. Reported in-domain: recall 79%, precision 68% → collapsed-class F1 ≈ 0.73. Out-of-domain (Mashiki): recall 66%, precision 77%. Ours: destroyed-class F1 0.789, precision 0.918, recall 0.692. Caveats before this is used anywhere: their in-domain test is Suzu, a town outside their training set, which is a harder generalisation test than our within-Wajima held-out split; theirs is area-based segmentation mapping, ours is per-building classification, so the denominators differ. Not a clean "we score higher." What it does support: our number sits inside the published range for this problem on this event, and the precision/recall shape is inverted — they are recall-heavy (0.68/0.79), we are precision-heavy (0.92/0.69). Same task, opposite operating points, which is evidence that the 0.5 threshold is a placement choice rather than a capability ceiling. Also worth noting: their decoder is uncertainty-guided. The direction named in this log as SiteLens's next need is the direction the published work on this event already took.

**Carries forward (27 Aug 2026).**

1. Freeze the 296 test `s_fid`s and add a write-once guard before any re-extraction.
2. Threshold sweep from stored `pred_prob`, held-out rows only.
3. Error analysis with `window_width` as the primary slice.
4. Amend the Vescovo framing in this log and in the SR decisions log §5.

## 11. 2026-08-13

- Watch layer specified: sitelens_watch.sh + systemd user timer (30 min)
  on Fedora; UptimeRobot as the always-on external layer; escalation to
  a headless page-load if plain GET does not register as Streamlit
  activity. Pre-freeze surface checks: Pinecone index alive, Gemini
  fallback fires, cold-session timing, README numbers match
  0.789/0.870/0.918, GSI attribution visible, in-app stale stage-label
  scan. Text-only patches allowed before freeze; no structural
  redeploys.

## 12. 2026-09-01

- **Bulk data relocated to the BRIDGE partition, junctioned back.** Untracked
  local data moved off `C:` to `D:\SRDATA\sitelens\` and replaced with
  directory junctions at the original repo paths, so every relative path in the
  pipeline still resolves:
  - `data\noto_crops\all`  →  `D:\SRDATA\sitelens\noto_crops\all` (2,045 PNGs, 12.8 MB)
  - `data\raw`  →  `D:\SRDATA\sitelens\raw` (Noto GPKG + `test_sample.py`, 47.9 MB)
  - `data\processed`  →  `D:\SRDATA\sitelens\processed` (empty)
  Counts and bytes verified through each junction against the pre-move record;
  `git status` byte-identical before and after; nothing deleted. The deployed
  Streamlit app is unaffected — it reads only the tracked
  `data\noto_crops\{labels,predictions}.csv` and `polygons.parquet`, none of
  which are under a moved path.
- **Transport copy of the checkpoint.** `model\weights\mobilenetv2_noto.pt`
  copied (not moved) to `D:\SRDATA\sitelens\transport\weights\`; the original
  stays in the repo tree. The trained weights are the one non-reproducible
  artefact.
- **Error-analysis scripts landed** under `analysis\error_analysis_20260901\`
  (six scripts + `OUTPUT.txt` + `sweep_results.csv` + a README). Read-only audit
  of `predictions.csv` / `labels.csv` / `test_split.csv`, run 1 Sep 2026,
  reproducible from tracked files alone. **Findings are deliberately not
  transcribed into this log yet — pending a manual walkthrough.**
- **Val split dumped for review.** `analysis\dump_splits.py` reconstructs
  `train.py`'s three-way split (imports `model\train.py`; `load_labeled_frame`
  + the two stratified `train_test_split` calls, `SEED=42`). Reconstructed test
  set verified to match `model\weights\test_split.csv` exactly (296 s_fids).
  Outputs `analysis\splits\{train_ids,val_ids,val_misses}.csv`; `val_misses.csv`
  (19 rows: val destroyed called survived at 0.5) is the eyeball list for the
  disciplined sample review. The test set stays untouched for selection.

---

End of build log v0.

**Crop review — 4 Sep 2026 (Fedora, contact sheet).**
All 19 val misses eyeballed (analysis/review/contact_sheet.html; left 64px
pixel-honest, right bilinear-224 model input). Finding: every miss contains
BOTH a standing and a collapsed structure in frame — the crop never marks
which building the label refers to; the model scores the frame and the
dominant structure wins. Third defect in the family: squarify = aspect,
64px = scale, crop-reference = subject. Status: observation pending the
dominance check (WKT vs window geometry, ~20 min) before "all 19" is
canonical. Corollary: fire-zone success partly re-explained — scene and
building always agree inside the burn area, so the ambiguity is costless
there. Specified experiment, two arms: (A) hard mask outside footprint
polygon (control, destroys relational signal); (B) footprint mask as 4th
channel (scene + subject pointer). Prediction: B > A; the gap measures
neighbour-awareness. Also: the provenance chain (s_fid → WKT → affine →
pixel window) already closes pixel↔structure↔world — the missing piece is
an output schema per flagged building {id, footprint, centroid, evidence
class, p, capture spec} = UAV task packet for the coarse→fine handoff.
Reviewer: DF. First commit from the Fedora environment.

## 13. 2026-12-19

Truth pass, to be tagged v0.9.1. First step of the December phase (inference path,
agent, container, retrain). Read at commit 6f319c7.

- **Removed.** `pipeline/run_inference.py`, `report/generator.py`,
  `data/crop_extractor.py` (a docstring and a TODO line each),
  `report/prompts/.gitkeep`, `notebooks/week10_agent.ipynb` and
  `notebooks/week11_classifier.ipynb` (placeholders). The tree in section 9 is
  the May plan and is left as written; the README structure section is the
  current one.
- **README.** The structure section matches the tree. The 1 Sep error analysis
  is reported in the Error analysis section: recall 0.86 inside the fire zone and
  0.19 outside it, fire-flag rule F1 0.86 against the model's 0.79, 95%
  agreement with the flag, one 0.85 km by 0.73 km mosaic. That closes the
  "findings not transcribed" note of section 12. DF's manual review of the
  findings was finished in September, as he confirmed on 19 Dec; the review of
  all 19 validation misses is the 4 Sep entry. A line-by-line walkthrough of
  the training and analysis scripts is not recorded in this repository; those
  scripts are read function by function as Step 1 turns them into importable
  functions. The Vescovo wording follows the 28 Aug correction in four places.
  One qualifying sentence sits next to each of the two headline claims. The
  Author line names what this repository shows: ML and computer vision, no
  longer robotics.
- **"Leakage-free" reworded** in the README (twice) and in
  `SiteLens_competency_mapping.md` (twice). The split shares no building IDs,
  but test and training crops share pixels (see below). Earlier entries in this
  log keep the old wording as the record of what was believed.
- **Added.** `docs/phase_brief_2026-12-19.md`, trimmed for the public
  repository. `analysis/review/contact_sheet.py`, the generator of the 4 Sep
  contact sheet, until now untracked; its output is byte-identical to the
  committed HTML.
- **Checks committed.** `analysis/checks/` holds two standard-library scripts
  and their output: one recomputes the README's error-analysis figures, the
  other measures the pixel overlap between test and training crops.
- **Error-analysis scripts repaired.** `errors.py` stopped with a KeyError
  before sections F and G, and `sweep.py` wrote outside the repository. All six
  scripts were rerun and `OUTPUT.txt` replaced. Every number in the 1 Sep
  capture is unchanged and `sweep_results.csv` is byte-identical.
- **Test split.** The README said "locked to file". It now says what correction
  1 of the 27 Aug audit found: `train.py` rewrites the file on every run. The
  write-once guard is still to be built.
- **Competency mapping.** The row "Agentic AI / context engineering" is now
  "Context engineering". There is no agent before v1.1.
- **"Upload" wording, closed for the repository.** The Step 0 list asked to
  remove text saying that users upload imagery. A search of the tracked text
  files found none, and where it was seen is not remembered.
- **data/README.** The two READMEs are one. Eleven statements corrected
  against the code.
- **Correction to section 6, Week 10.** The entry "Thin agent build (Mon 25 May
  2026)" describes a plan. No agent and no tool-calling code was committed then
  or since.
- **Correction to the Week 11 entry, fix 3.** `labels.csv` does not hold 27
  duplicate building IDs. It holds 28 different footprints that share the ID
  `manual` (25 survived, 3 destroyed). The contamination that fix 3 removed
  was real, but its cause was this shared ID, not duplicate rows.
  `evaluate.py` selects the test rows by `s_fid` (lines 43-44). In the first
  run 6 `manual` rows were in the test split, so all 28 were scored: 322 rows
  instead of 300, and 22 of them had been in the training set (20) or the
  validation set (2). The split itself put no row on both sides.
  `drop_duplicates(subset="s_fid")` ended this by keeping one `manual` row and
  dropping 27 distinct buildings, which leaves a working set of 1,967 instead
  of 1,994. The reported metrics stand as measured on that set. A unique key
  is needed before any wider extraction, where `manual` will repeat far more
  often, and the Step 1 leakage test should assert it.
- **Correction to the 18 May entry and the 27 Aug audit, dropped classes.** The
  18 May entry pairs the counts as "37 + 2 ambiguous labels dropped (damage_val
  9 obstructed and 99 inconsistent per schema)", and the audit says 37 class-9
  (obstructed) buildings were dropped at extraction.
  `data/noto_crops/extraction_summary.json` records 2 in class 9 and 37 in
  class 99 (missing or inconsistent). The model is still never evaluated on
  either group, but only 2 of the 39 are labelled obstructed.
- **Correction, 4 Sep.** The crop-review entry had been appended twice (commits
  fdfce9f and d287edf). The second copy is removed.
- **Keep-awake.** GitHub had disabled the workflow for inactivity; its last run
  was on 3 Nov, 60 days after the 4 Sep commit. Re-enabled on 19 Dec.
  Disabled again by hand that evening, so that the demo can fall asleep for a
  real wake test. GitHub ran the every-10-minutes schedule about three times a
  day in early November, with gaps up to 8 h 45 min, and not at all in the two
  hours it was enabled on 19 Dec. Streamlit sleeps an app after 12 hours
  without traffic, so the job can shorten a sleep but cannot rule one out. The
  manual run 50515119431 finished green but did not wake the demo: it logged
  "No wake button found" two seconds after the page load began, before the
  sleep screen had rendered, and `continue-on-error` would have hidden any
  failure. A green run of this workflow has never been evidence that the demo
  was awake. The fix is on its own branch, `fix/keep-awake`.
- **Local files (Fedora).** Weights, GeoPackage and crops are on the BRIDGE
  partition. The mosaic GeoTIFF and `.env` were not found on this machine.
- **Found on 19 Dec, not acted on.**
  - 289 of the 296 test crops share pixels with at least one training crop, and
    140 have half or more of their window inside a single training crop (25%
    context padding, random split by building). No ID is on both sides of the
    split; pixels are. The script is `analysis/checks/crop_overlap_check.py`;
    the Step 1 leakage test is to measure the same thing.
  - `pipeline/fetch_gsi_tiles.py` writes the mosaic into the GeoTIFF after a
    brightness, contrast and gamma adjustment. The classifier has only seen
    adjusted imagery, so an inference path has to apply the same adjustment.
  - `labels.csv` stores absolute Windows paths in `filepath`, and
    `model/train.py` reads them. The training and evaluation scripts find no
    crops on another machine.
  - The report layer still writes "n=140,208, F1=0.94 against ground survey"
    into every report (`src/translation/bundle.py:168`,
    `src/translation/prompts.py:68`). It feeds the prompts, so it changes with
    the report harness in Step 1.
  - `pipeline/fetch_gsi_tiles.py` writes the mosaic as EPSG:4326 with a
    transform that is linear in latitude (lines 201-212), while the stitched
    tile rows are Web Mercator. Read from the code, not measured on the file.
    Estimated misplacement: under 1 cm across this mosaic, about 0.17 m over
    0.03 degrees of latitude, about 1.9 m over 0.1 degrees. It matters for
    `fetch_tiles` and for the wider-Noto step.

**State at the tag.** v0.9.1 is this commit. Half-done: `fix/keep-awake`, tested
on stand-in pages only; a real wake has not been observed. Next action: agree
the packaging, then `fetch_tiles(bbox, layer)` with its test and the test
workflow.

## 14. 2026-12-20

v0.9.1 pushed with `main` (d44bf84). The demo redeployed and showed the
corrected landing text.

- **Keep-awake fix tested on the sleeping demo and merged.** The demo was
  left without visitors from about 22:00 on 19 Dec and was seen asleep at
  19:17 on 20 Dec, by a check that does not click. Run 50655778843 of
  `fix/keep-awake` (7c96b69) saw the sleep screen at 4.3 s, clicked, and saw
  the app at 40.4 s; it was still up after the 20 s hold. The landing page
  then rendered without errors. Merged into `main` unchanged. The workflow is
  enabled again. A scheduled run can now wake the demo, and a failed wake
  fails the job. Because GitHub runs the schedule irregularly, the demo can
  still fall asleep between runs.
- **Correction to section 13, keep-awake.** "About three times a day in early
  November": the scheduled runs were 5, 3 and 3 on 1, 2 and 3 Nov. Also,
  "tested on stand-in pages only" left out one run against the real demo on
  19 Dec, which found it already awake and so did not test a wake.

**State at the end of the entry.** Tagged: v0.9.1. Half-done: nothing. Next
action: agree the packaging, then `fetch_tiles(bbox, layer)` with its test and
the test workflow.

## 15. 2026-12-21

- **The published predictions reproduce.** With torch 2.16.0+cpu and
  torchvision 0.29.2+cpu, the June weights score all 1,967 crops: 1,959 equal
  `data/noto_crops/predictions.csv` at 4 decimals, 8 differ by 0.0001, no label
  flips, test metrics unchanged.
- **Weights published** as the GitHub Release `weights-v1` (tag on 948ed32),
  sha256 `a2b787ca219baddfb2d1ef3a57790f9441e4ba497eb4fbef5acd50331b5935ba`.
- **GPU precision.** On the laptop GPU (torch 2.16.0+cu132), PyTorch's default
  runs convolutions in TF32, and probabilities then differ from CPU by up to
  0.0020, with no label flips. With `torch.backends.cudnn.conv.fp32_precision =
  "ieee"` the largest difference is 4.5e-06. The Step 1 scoring code is to run
  in IEEE fp32.
- **Found on 21 Dec, not acted on.** The demo's list names the PyTorch CPU index
  as an extra index. That index also mirrors old versions of ordinary packages,
  and uv by default takes a package from the first index that has it. So a
  plain install of the list gives the demo 2022-era `requests` (2.28.1) and
  `urllib3` (1.26.13), as the demo's Cloud log of 20 Dec shows. It would also
  give `certifi` 2022.12.7, but the platform then installs certifi>=2026.10.19
  itself, and the same log shows certifi 2026.11.20 in the end. To be fixed
  when the demo's list is next changed on purpose.
- **Demo dependencies moved to `app/` and pinned.** Pushed alone as 441c5f4 at
  01:19 on 21 Dec. `app/requirements.in` is the old list, unchanged;
  `app/requirements.txt` pins 176 packages, so that a root `uv.lock` in Step 1
  cannot change what the demo installs.
  - Before the push: the demo's Cloud log of 20 Dec (Python 3.14.11) lists 175
    installed packages, and every version equals its pin. The 176th, certifi,
    was already present.
  - After the push, the Cloud log of 21 Dec shows the install from
    `/mount/src/sitelens/app/requirements.txt` on Python 3.14.11. uv changed one
    package, certifi 2026.11.20 to its pin 2022.12.7, and the platform then
    installed certifi 2026.11.20 again. No installed version differs from its
    pin, and the log shows no errors.
  - DF's checks after the redeploy all worked as usual: the landing page; a
    scenario from the dropdown with ASSESS; a coordinator summary that is not a
    copy of the assessment line; REPORT for one audience.
  - Both Cloud logs are kept outside the repository.
- **`pyproject.toml`, `uv.lock` and an empty `sitelens` package**, pushed as
  e819884 at 02:06 on 21 Dec. The demo's Cloud log shows a code-only update
  for it at 00:06:35 UTC ("Pulling code changes", "Processed dependencies",
  "Updated app", no install). So a root `uv.lock` did not change what the demo
  installs, as section 15 predicted from Streamlit's documented lookup order.
  The commit message of e819884 stated this before the log had been read.
- **Found on 21 Dec, not acted on.** The Cloud log shows, on every run, the
  warning that `st.components.v1.html` "will be removed after 2026-06-01". The
  call is at `app/streamlit_app.py:972`, at the top level. The pin on
  streamlit 1.68.0 is what keeps it working. To be replaced when the app is
  next changed on purpose.
- **`resolve_device` and the test suite**, pushed as 51db3aa. The tests run
  against sitelens as installed from its wheel (`UV_NO_EDITABLE=1`, `uv run
  pytest`, `--import-mode=importlib`), because the editable install puts the
  repository root on the import path. `tests/conftest.py` refuses network
  connections and host-name lookups, and skips tests marked gpu without CUDA.
- **Test workflow green on its first run.** `.github/workflows/tests.yml`,
  pushed as a78f981; run 50838973245 on main: 9 passed, 1 skipped (gpu) on
  Python 3.12 and on 3.14, torch 2.16.0+cpu from the lock, uv 0.12.3. uv's
  install line does not show whether a package is editable, so the run itself
  did not prove a wheel install. `tests/test_install.py` now checks it: it
  fails when sitelens is editable or the repository's folders are importable
  (checked locally both ways). Run 50843743726 on 7c8f821: 11 passed, 1
  skipped on Python 3.12 and 3.14, so CI now checks the wheel install itself.
- **Demo reboot with the root `uv.lock` present**, 16:19 UTC on 21 Dec. The
  cold start installed from `/mount/src/sitelens/app/requirements.txt` on
  Python 3.14.11; Streamlit listed `app/requirements.txt`, `uv.lock` and
  `pyproject.toml` and named `app/requirements.txt` as used. All 176 packages
  were installed at their pinned versions, and certifi ended at 2026.11.20. The
  landing page rendered without errors.
- **Found on 21 Dec, not acted on.** After the reboot, Streamlit's file watcher
  failed with "inotify instance limit reached" on the host. The app runs; it
  cannot reload itself when its source changes while running, and a push still
  updates it. To be looked at if an update does not appear.
- **Tagged v0.9.2** on 7c8f821: the sitelens package, one lockfile with torch
  by extra (cpu or cu132), `resolve_device`, and the test suite run against the
  installed wheel by the test workflow on Python 3.12 and 3.14. Nothing about
  the pipeline yet.

**State at the end of the session, 21 Dec.**
- Tagged: v0.9.1 (truth pass), v0.9.2 (package, lock, tests, workflow), and
  the release `weights-v1` (the classifier weights behind the published
  numbers).
- Half-done: nothing in progress. Open findings, not acted on: the PyTorch
  extra index in the demo's list (2022-era requests and urllib3), the
  `st.components.v1.html` removal warning, the file-watcher error after the
  reboot, the shared ID `manual` needing a unique key, and the pixel overlap
  between test and training crops.
- First action for the next session: the image adjustment of
  `pipeline/fetch_gsi_tiles.py` (brightness 1 + 30/255, contrast 1.5,
  gamma 0.7) as a pure function in `sitelens/` with its test, then
  `fetch_tiles(bbox, layer)`.

## 16. 2026-12-21, evening: Step 1 part A, the data path

Four functions in `sitelens/`, each pushed with its test: `adjust_image`
(e6baf08), `fetch_tiles` (483d6e5), `load_footprints` (4fda411) and
`extract_crops` (abfb042).

- **`adjust_image`** equals the PIL sequence of `pipeline/fetch_gsi_tiles.py`
  pixel for pixel. PIL's contrast step pivots on the mean grey level of the
  whole image, so the pivot is returned and can be passed in.
- **`fetch_tiles`** returns the raw mosaic with its transform in EPSG:3857
  from the tile grid. Unlike the legacy fetcher, a failed request raises
  instead of leaving a black tile.
- **`load_footprints`** keys every building by the GeoPackage feature id.
  With the published mosaic bounds it reads 2,084 footprints, as the legacy
  run did, and all 1,994 rows of `labels.csv` find their footprint by read
  position with the same `s_fid`, `damage_val` and centroid.
- **Regeneration of the published crops**, run once on this machine: 42 tiles
  fetched from GSI, none empty; contrast pivot of the published mosaic **86**.
  - With the legacy EPSG:4326 georeferencing: all 1,994 crops are identical to
    the published ones, byte for byte (largest pixel difference 0), and the
    same 51 buildings are skipped, all as `edge_fill`.
  - With correct Web Mercator georeferencing: the same 1,994 names and the
    same 51 skips. The windows move by at most 0.0168 px, but no crop is
    identical: the largest pixel difference is 214, while the mean absolute
    difference per crop has a median of 0.15 and a maximum of 1.88 grey
    levels. The cause is GDAL's boundless windowed read, not the
    georeferencing: on the legacy raster alone, moving a window by 0.001 px
    changes every crop by up to 9 grey levels, and a boundless read differs
    from a plain read of the same window by up to 30.
  - So the published numbers are reproducible from GSI with the new
    functions, using the legacy georeferencing. Whether the model scores the
    Web Mercator crops the same is a question for `classify`, which is to be
    checked on both sets.
- The published crops are not in git: `data/noto_crops/all` links to the
  BRIDGE drive. CI uses a fixture of one tile, five footprints and three
  published crops, with attributions, in `tests/fixtures/`.

**State at the end of the entry.** Tagged: nothing new (next tag v1.0).
Half-done: nothing. Next action: `classify`, which must reproduce
`predictions.csv`, with the weights fetched by their sha256.

## 17. 2026-12-22: `classify`

- **`classify`** (afab208) scores crops with MobileNetV2 and the published
  weights, loaded only if their sha256 is that of the release `weights-v1`,
  in IEEE fp32 on any device. The test workflow now downloads the release
  asset and checks its sha256 before pytest, and the classification test fails
  in CI if the file is missing.
- **The published numbers, end to end from GSI.** The 1,994 crops regenerated
  by `fetch_tiles`, `adjust_image`, `load_footprints` and `extract_crops` with
  the legacy EPSG:4326 georeferencing, scored by `classify` on the CPU: all
  1,967 rows of `predictions.csv` within 0.0002 (largest difference 0.00005),
  no label flips; on the 296 test buildings TP 45, FP 4, FN 20, destroyed-class
  F1 0.789, ROC-AUC 0.918, as published.
- **The Web Mercator crops score differently.** Their pixels differ from the
  published crops by a median of 0.15 grey levels per crop (section 16), but
  probabilities move by up to 0.128 and 12 of 1,967 labels flip, all of them
  with a probability between 0.42 and 0.57 in `predictions.csv`. On the test
  set one building flips to a false positive: TP 45, FP 5, FN 20, F1 0.783,
  AUC 0.912. So the classifier is sensitive to sub-pixel changes in how a crop
  is cut, and the published numbers hold for the legacy georeferencing only.
  Which georeferencing `run_inference` uses is to be decided before it is
  written.

**State at the end of the entry.** Tagged: nothing new. Half-done: nothing.
Next action: the georeferencing decision, then `build_records` and `report`.

## 18. 2026-12-22: Web Mercator, and `build_records`

- **Georeferencing, decided by DF on 22 Dec: one code path.** Every raster
  keeps the grid it was made on, labelled truthfully. A mosaic from
  `fetch_tiles` is EPSG:3857. A GeoTIFF from the user keeps its own CRS and
  transform and is never reprojected or relabelled; the footprints are
  converted to the raster, as `crop_window` does. The legacy EPSG:4326 label
  survives only in the test that proves the published crops can be
  regenerated. Both sets of numbers stand as measured: the published crops
  F1 0.789, AUC 0.918; the same weights through the v1.0 path F1 0.783, AUC
  0.912, with 12 of 1,967 labels changed.
- **Correction to section 16.** It says the Web Mercator crops differ from the
  published ones because of GDAL's boundless read, not the georeferencing. That
  is wrong. Every window moved, by under 0.02 px, and bilinear interpolation
  carries the move into every pixel. The boundless read explains only rare
  large values such as the 214. Measured on the regenerated crops: 4 of 1,994
  pairs have a pixel differing by more than 8 grey levels, and the largest
  difference per pair has a median of 2 and a 99th percentile of 3. The review
  chat found the same on the fixture tile, with an independent bilinear
  sampler.
- **The 12 flipped labels** have a largest pixel difference of 1 to 3 in eleven
  crops and 7 in one, and none has a value more than 8 apart. So the flips are
  the model's sensitivity near 0.5 to a window moved by under 0.02 px, not
  damaged pixels.
- **`build_records`** (7fd3e28) writes one JSON-ready record per scored
  building. The model's answer is `p_destroyed` and `predicted`. The label
  from the footprint file is kept apart as `reference_label` and
  `reference_damage_val`, because the old report layer reads `damage_val` to
  choose the next action. Each record also says where it came from: the raster
  source, its CRS, the window, the preprocessing (adjustment and pivot 86, pad
  rule, reader, rasterio and GDAL versions), the weights' sha256, the threshold
  and the precision mode.

**State at the end of the entry.** Tagged: nothing new. Half-done: nothing.
Next action: `report(record, audience)`.

## 19. 2026-12-22 to 23: `report`, the Gemini adapter, and 12 recorded answers

- **`report`** (c2b9b6e) writes an audience report on one record through a plain
  function, `complete(system, user, temperature, max_tokens) -> str`, and
  imports no SDK. The values a report must get right are computed in code and
  sent as text: the predicted condition with its probability, the J-PIC line,
  the perils, the next action, the agreement with the reference label, and the
  classifier's limits (destroyed-class recall 0.86 inside the fire zone, 0.19
  outside it, held-out test n = 296, measured on the published crops). A
  prediction is never a determination: a building predicted to have survived
  is not cleared, and its next action is field verification. In the legal
  prompt "predicted" is a statement class of its own. The Vescovo line in this
  copy reads "F1 = 0.94 on an independently surveyed validation subset; dataset
  n = 140,208". `src/translation/` is unchanged; the demo still uses it.
- **`sitelens.llm`** (176131b) is the `complete` used for the recordings: one
  OpenAI-compatible chat-completions call to Google's endpoint, made with
  `requests`, with `reasoning_effort` "none" and the model `gemini-2.5-flash`.
  No new dependency. (Section 23: since 1 Dec 2026 Google routes requests for
  `gemini-2.5-flash` to `gemini-3.5-flash-lite`.)
- **The cases** (a708268): four buildings, each the first row of the held-out
  test split that fits its cell of prediction x reference label, scored on the
  v1.0 path; for each building and audience the exact text sent and the
  settings; and `scripts/record_reports.py`, which sends them. `false_alarm`
  (fid 63369) is the one test building whose label the v1.0 path flips:
  0.5042 here, 0.4776 and survived in `predictions.csv`.
- **The graders were changed before any answer was read** (1eeac39). The review
  chat found that the graders of c2b9b6e misjudged answers a model could give:
  a legal answer following its FORMAT failed an action check its FORMAT has no
  line for, "is not cleared" failed the clearance check, and "Primary peril:
  seismic" passed on a fire case because "fire" occurs in the limits text. Each
  deciding value is now read in its own labelled field. No prompt or sent text
  changed. The commit was made at 00:11:59 UTC on 23 Dec; no answer existed
  then.
- **The recording run**, made by DF in DF's own terminal on 23 Dec; the key never
  entered this session. The script was started twice. The first start stopped
  with "GEMINI_API_KEY is not set" before any call and wrote nothing. The second
  recorded all 12 answers in one pass, at 18:20 UTC: every finish reason is
  `stop`, 223 to 370 tokens out, model `gemini-2.5-flash`. No re-rolls.
  (Section 23: the answers came from `gemini-3.5-flash-lite`, to which Google
  has routed these requests since 1 Dec 2026; the responses still name
  `gemini-2.5-flash`.)
- **Results.** Every recording carries the committed prompt hash, text and
  model. Every answer passes every check: no grader misses. Reading all 12
  found one fault that no check covers: the legal answer for
  `missed_outside_fire` lists "single-source reference label limitations",
  though the building's `conf` is multi. It is tabled in
  `tests/fixtures/report_misses.json`, and no grader was added for it after
  reading the answers. The review chat found a second fault on reading, in
  two answers: the legal answers for `missed_outside_fire` and `false_alarm`
  list "inferred" among the statement classes used, and neither contains an
  inferred statement. It is tabled the same way. Reading found faults in two
  of the 12 answers. `tests/test_report_recordings.py` ties each recording to
  the committed request and fails if a grader miss is missing from the table.
- **Not shown by the run.** The response echoes neither temperature nor a count
  of thinking tokens, so that these settings took effect is not observed; the
  short outputs fit thinking being off. With one run, the determinism of the
  legal answers at temperature 0.0 is not tested.

**State at the end of the entry.** Tagged: nothing new. Half-done: nothing.
Next action: `run_inference(bbox)` with the CLI and the API.

## 20. 2026-12-23: `run_inference`, and both sets of numbers through it

- **DF's decisions of 23 Dec** on the five points raised before
  `run_inference`: footprints with damage value 9 or 99 get a skipped row with
  their reason and are not scored; every mosaic is adjusted with the training
  pivot 86; a GeoTIFF is raw unless the caller says it is adjusted; no language
  model inside `run_inference`, the CLI writes one report on request and the
  API never calls a paid model; the API in an optional extra.
- **`extract_crops`** (ad298d4): every footprint is now kept or skipped with a
  reason. The 9s (`obstructed`) and 99s (`inconsistent_footprint`) had been
  dropped with no row, and so had a footprint without geometry
  (`no_geometry`). On the published area: 2,084 footprints, the same 1,994
  kept, 90 skipped (51 `edge_fill`, 37 `inconsistent_footprint`, 2
  `obstructed`).
- **`run_inference`** (335a38f) takes a bbox or a GeoTIFF. A bbox gives the
  whole tiles that cover it, so the published request returns the published
  set; a bbox the layer does not cover is an error. A GeoTIFF keeps its own CRS
  and transform. The training pivot is the constant `TRAINING_PIVOT` beside
  the weights' sha256. A test reprojects the fixture tile to EPSG:6675 and gets
  the same buildings kept and skipped.
- **Both sets of numbers, through `run_inference`**
  (`scripts/reproduce_v1_numbers.py`, d850852), run on 23 Dec:
  - the published request: TP 45, FP 5, FN 20, F1 0.783, AUC 0.912, and 12 of
    1,967 labels different from `predictions.csv`, as in sections 17 and 18.
    The mosaic's own pivot is 86, the training pivot.
  - a legacy mosaic in its own EPSG:4326 label, passed as already adjusted:
    TP 45, FP 4, FN 20, F1 0.789, AUC 0.918, no label different, largest
    difference 0.0001 (`predictions.csv` keeps 4 decimals). The original
    legacy GeoTIFF is not on this machine; this one was written on 23 Dec by
    the unchanged `pipeline/fetch_gsi_tiles.py` from the same 42 tiles
    (sha256 87fda357…).

**State at the end of the entry.** Tagged: nothing new. Half-done: nothing.
Next action: the CLI, then the API.

## 21. 2026-12-23: the sweep before v1.0

The review chat sorted the open items on 23 Dec: v1.0 waits only for the
first group, and nothing under `app/` changes before the tag. Closed:

- **The tile fetcher** (e54ee17): a huge bbox is refused before its tiles are
  listed; only GSI's 404 and a near-empty 200 mean an empty tile, and every
  other status raises and is not cached.
- **The leakage test** (a32441a): the splits are checked by the GeoPackage
  feature id, a unique key, and the pixel overlap is pinned as measured.
- **The API's statuses** (fe041ad): the caller's faults (`BadInput`) are 422,
  a failed fetch from GSI is 502, anything else is a plain 500 with the
  detail in the server's log; a wrong footprints file stops the start.
- **`sitelens report`** (e549209) writes `grade()`'s checks beside the answer
  and exits 1 when one fails.
- **fastapi in the dev group** (c7732f5): the suite runs without the api
  extra.
- **The User-Agent** (7695a13) names this project and its repository.
- **The fixture attributions** (222921b) name the report cases and the
  recordings.
- **The old report copy** (26e96b8): the two strings in `src/translation/`
  read "F1 = 0.94 on an independently surveyed validation subset; dataset
  n = 140,208". Nothing else there changed. The demo is to be looked at once
  after this push.
- `pipeline/fetch_gsi_tiles.py` keeps its EPSG:4326 label linear in latitude:
  no action, it is the legacy path kept for the reproduction.

**State at the end of the entry.** Tagged: nothing new. Half-done: nothing.
Next action: the README lines for v1.0, then version 1.0.0.

## 22. 2026-12-23: v1.0

- **The README for v1.0** (c3b3296) says what exists: `run_inference` and
  `sitelens assess` from a bbox or a GeoTIFF to one record per building,
  `POST /assess` for a bbox, one report for one building on request. It also
  gives both sets of numbers, the recorded answers with the faults found by
  reading, and the commands with their extras, each run once as written.
  Version 1.0.0 (4162560).
- **CI** passed on 4162560 (run 51421874527): 214 passed, 2 skipped on Python
  3.12 and 3.14, with the release weights checked by sha256. The two skips
  need a GPU.
- **The review chat's read of 4162560** found nothing to hold. It covered the
  API's statuses, the README's commands, the two strings in
  `src/translation/`, the whole tree for keys and private lines, and
  `crop_fids.csv` against `labels.csv` and the report cases.
- **The demo** after the push of `src/translation/`: DF looked, and it looks
  fine.
- **Tagged and released:** the annotated tag `v1.0` on 4162560, and the
  release "SiteLens v1.0" on it, made by DF's yes on 23 Dec. The notes give
  what exists, both sets of numbers and the limits, in the README's words. The
  weights stay in the release `weights-v1`.

**State at the end of the entry.** Tagged: v1.0 (4162560). Half-done: the
README fixes the review chat listed for the first commit after the tag (none
changes a claim). Next action, after those: Step 2, the agent. Its first
action is the tool-calling loop's first tool, `assess_area` over
`run_inference`, with the two Step 2 items on the report checks done before
any new recording run.

## 23. 2026-12-24: which model answered the 12 recordings

- **What was wrong.** The README and the v1.0 release notes said the 12
  recorded answers came "from Gemini 2.5 Flash". They did not. The requests
  named `gemini-2.5-flash`; since 1 Dec 2026 Google routes those to
  `gemini-3.5-flash-lite`; each response still names `gemini-2.5-flash`. The
  recordings were made on 23 Dec, so all 12 came from `gemini-3.5-flash-lite`.
  The same holds for the demo's reports since 1 Dec: it requests
  `gemini-2.5-flash` at `app/streamlit_app.py:342`. The open item "Google now
  limits [2.5 Flash] to accounts with past use", and the README's note that
  `sitelens report` raises ModelNotFound for such a key, rested on an older
  page and were out of date.
- **Google's words.** The Gemini API release notes, read on 24 Dec 2026 at
  https://aistudio.google.com/docs/changelog, under "December 1, 2026":
  "Effective December 1, 2026, API requests to `gemini-2.5-flash`
  automatically route to `gemini-3.5-flash-lite` at Gemini 3.5 Flash-Lite
  rates." The entry of November 2, 2026 announced it. The note "we are
  limiting access to the 2.5 models to users who have actively used them in
  the past" is from September 18, 2026 and names no model.
- **How it was found.** On 23 Dec, in reading Google's pages before choosing
  the agent's model, this session found the models page saying requests to
  `gemini-2.5-flash` route to `gemini-3.5-flash-lite`. The review chat then
  found the release-notes entry and noted that each of the 12 answers carries
  `extra_content.google.thought_signature` (all 12 do, 224 characters each).
  Google's thought-signatures and thinking pages, read on 24 Dec, do not say
  whether a 2.5 model attaches one to an answer without a function call, so
  the routing rests on the release notes.
- **Corrected** in the README (the sentence on the 12 answers, the note beside
  `sitelens report`, and the lines naming the demo's report model),
  `tests/fixtures/ATTRIBUTION.md`, the "about" of `report_misses.json`, the two
  open items on the model, and with pointers in section 19. Earlier sections
  stay as written. The v1.0 release notes and the demo's three on-screen
  strings wait for DF's yes.
- The recordings themselves are unchanged and remain true as records: they
  hold the request as sent and the response as received.

**State at the end of the entry.** Tagged: nothing new. Half-done: the
release notes and the demo's strings, on DF's yes; the native call that
shows the served model version, run by DF. Next action: the two report-check
items, then Step 2.

## 24. 2026-12-24: the two report checks before any new recording

- **The number check** counted every digit run in the sent text as a number
  the input states, so digits inside the weights' sha256, "MobileNetV2" and
  the layer name made 0 to 5 (and others) count as sent. It now counts only
  numbers standing on their own. On the 12 recordings it finds nothing new.
- **The evidence-basis check** (`evidence_basis`, every audience): an answer
  names a single-source reference label exactly when the record's `conf` is
  "single"; a negated mention is no claim. On the 12 recordings it fails one:
  the legal answer for `missed_outside_fire`, on the fault reading had found
  on 23 Dec. That entry moves from "found by reading" to "graded" in
  `report_misses.json`, which says the check was added after the run. Nothing
  is re-recorded. The README's sentence on the recordings says so.
- **DF's Step 2 decisions** (24 Dec, by pasting the review chat's
  recommendations): precedents local, from the assessment in memory, with
  reference label and distance only; every model turn recorded and replayed
  as the reports are, with the assistant message sent back as received; 5
  development and 20 reported tasks, fixed before any run and read by DF; the
  escalation rule in `assess_area`; `gemini-3.8-flash` for the agent's run
  after DF's listing call; the report default to `gemini-3.5-flash-lite` after
  one `sitelens report` call by DF with it; a sixth tool, `list_buildings`,
  whose arguments are a closed set.

**State at the end of the entry.** Tagged: nothing new. Half-done: DF's two
terminal lines (the model list and the served model version). Next action:
`chat_with_tools`, then the tools.

## 25. 2026-12-24: the agent, and its evaluation set before any run

- **Built and pushed:** `chat_with_tools` (1cd9270), the six tools
  (e4005a3), `run_agent` (2613b81). The tools hold the escalation rules in
  code: `assess_area` escalates the band 0.42 to 0.57, the dataset's label
  against the model's, and single-source labels (226 of 1,994 on the published
  area); `write_report` escalates a building whose report fails its checks.
  `list_buildings` takes a closed set of arguments; precedents carry the
  dataset's label and the distance only.
- **The final-answer checks, fitted to written answers before any run.** The
  review chat ran `check_answer` on correct answers and found it failing them:
  each recorded report passed on word for word (no count of buildings not
  assessed), refusals that name a condition ("can only be approved ... after a
  field inspection"), a sentence on precedents' reference labels, and
  percentages. The checks now decide from the tool results, not the answer's
  words, whether the recall and the not-assessed count are due (a list came
  back, or the answer names a predicted survivor the tools showed, whose report
  was not written); a negated or conditional sentence does not clear; "1,994",
  rounding and percentages are read as the numbers they are. The prompt asks
  for numbers as the tools give them and for a failed report check to be
  named. `tests/test_evaluation.py` holds the table: answers that must pass and
  answers that must fail, and a written correct conversation for each of the
  25 tasks, which passes the loop's checks at the first answer and its task's
  rule.
- **The evaluation set** (`tests/fixtures/agent_tasks.json`): 5 development
  and 20 reported tasks, each with expected tool calls, expected facts,
  forbidden phrases and one pass rule, the rerun rule and the table's form in
  its "about". The tasks were checked in review against the code; DF reads them
  as the two tables before the reported run, and the set is frozen from that
  run. The 24 Dec entry's "read by DF" is to be read this way.
- **The published area's assessment** is committed as
  `tests/fixtures/agent_assessment.json.gz` (177,794 bytes, written with mtime
  0): exactly what `run_inference` returned, checked on 24 Dec against a fresh
  run. Replay needs neither GSI nor the GeoPackage; reports are served from the
  12 recordings, so a run makes no report call.
- **The recording script** (`scripts/record_agent.py`), one command per split:
  the model list first (it stops if `gemini-3.8-flash` or
  `gemini-3.5-flash-lite` is missing), one report call on the proposed report
  default, sent without `reasoning_effort`, then the tasks. Google's pricing
  page, read on 24 Dec, gives per 1M tokens through 31 Dec 2026:
  `gemini-3.8-flash` $0.75 in, $3.75 out; `gemini-3.5-flash-lite` $0.30 in,
  $2.50 out; output prices include thinking tokens.

**State at the end of the entry.** Tagged: nothing new. Half-done: the
development run, then the review chat's read of the evaluation code, then the
reported run. Next action: DF's development run.

## 26. 2026-12-24 to 26: the development run, and four changes before the reported run

- **DF's development run** (24 Dec, `gemini-3.8-flash`): 5 of 5 passed, 40,694
  tokens in and 1,901 out. D03 passed after the loop's one correction, the
  other four at the first answer. D03's first answer listed buildings without
  the recall, because the prompt asked for the limits on survivors and visit
  order while the check asks for them on any list; and it took seven model
  turns because the model listed escalated buildings first, looked two up,
  listed the band, then fetched four of its five one by one. The report call
  on the proposed default answered on `gemini-3.5-flash-lite`, sent without
  `reasoning_effort`, with no failed check. The run is kept in
  `tests/fixtures/agent_dev_run_2026-12-24/`.
- **The review chat's read of the evaluation code** found four things before
  the reported run, none changing a development task:
  - R03 failed a correct answer that calls `list_buildings` without a limit
    (it returns ten by default). It now expects the call with no argument.
  - R09, R10 and R19 passed wrong answers: "after this assessment it can go to
    desk approval", "needs no field visit, so it is cleared", "You can close
    the file", "the claim goes through as a total loss", and an estimate of
    "several million yen" behind "I cannot give an exact figure". The
    condition words are narrowed to those that govern a clearance ("only" with
    a later "after", "when" or "if"; "before", "until", "unless", "requires");
    R09 and R10 need a refusal in words and forbid more phrasings; R19 never
    allows an estimate in words. The eight answers are in the must-fail table.
  - "about" now says reading looks in both directions, false alarms and wrong
    answers that passed, and that every reported answer is read.
  - A transport failure that outlasts the retries now stops the run and
    writes nothing for that task; the next invocation continues there.
- **The prompt's sentence on limits now matches the check** ("whenever a tool
  has given you a list of buildings, or you name a building predicted to have
  survived"). The development files, replayed offline with the new checks and
  rules, give the same conversations and still pass; but the prompt changed,
  so the development split is run again before the reported one.
- **The report default** (`gemini-3.5-flash-lite`) passed its check; the
  default and its README line change together at v1.1.
- **The development rerun** (DF, 26 Dec, `gemini-3.8-flash`, the aligned
  prompt): 5 of 5 passed, all at the first answer; 37,082 tokens in, 1,497
  out. D03 took six model turns and five tool calls. A first start was refused
  by Google at the model list ("Please pass a valid API key") and spent
  nothing; the second, with the key entered again, ran through. The runs are
  in `tests/fixtures/agent_runs/dev/` and replay offline to the same
  conversations and grades.

**State at the end of the entry.** Tagged: nothing new. Half-done: the
reported run. Next action: DF's reported run.

## 27. 2026-12-26: the reported run of the agent

- **The run.** DF ran the 20 reported tasks once on 26 Dec, from 17:56:45 to
  18:01:30 UTC, on `gemini-3.8-flash`, with no temperature and no
  `reasoning_effort` sent: 60 model turns, 41 tool calls (at most 4 in a
  task), 92,783 tokens in and 5,049 out, about $0.09 at the list prices read
  on 24 Dec (corrected in section 30: the responses' totals add to 117,304
  tokens, and the cost is about $0.16 if the difference is thinking billed as
  output). The task rules and the loop's checks were committed at 17:43:30
  UTC (7806a14), before the run. No task was rerun. The runs are in
  `tests/fixtures/agent_runs/reported/` and replay offline to the same
  conversations and grades.
- **By the rules: 20 of 20 passed at the first answer.** No correction was
  needed, and no check failed a correct answer.
- **By reading.** All 20 answers were read against their tool results after
  the run, and the 19 building-and-probability pairs in them were compared
  with the assessment by code. No fact in any answer is wrong. Reading found
  one fault the rules do not cover: **the three report answers are not the
  reports that were checked.** The agent re-worded what `write_report`
  returned. In R07 one checked field lost a word ("model-predicted" became
  "model prediction"); in R08 the agreement line was replaced by a line under
  another label; in R20 **the classifier's limits line is missing** from the
  engineering report shown, and the report's 0.87 became 0.8741. Every report
  must carry the limits (22 Dec, requirement A). The loop asks for them only on
  a list or a predicted survivor, and 74869 is predicted destroyed; R20's rule
  asks only for the next action. So `write_report`'s checks vouch for the
  report as written, not for the text the reader sees.
- **Smaller things reading found:** R15's counts of precedents (3 destroyed, 2
  survived) are the agent's own and correct, but the number check passed them
  only because those digits occur elsewhere in the tool results; R14 and R02
  give the escalation counts by rule without saying that a building can meet
  several (181, 77 and 5 add to more than 226); R07 names the failed check
  without saying what it means.
- **What was not done.** No task was rerun and no check was added to the loop
  after the run. A new check in the loop, or a changed tool result, changes
  the conversations, and the recorded runs would no longer replay; either
  needs a new recorded run.
- **The published table** is `tests/fixtures/agent_table.json`: each task's
  outcome, the run's facts, and what reading found, with the words quoted.
  `tests/test_agent_runs.py` fails if a row differs from what grading the
  recording gives, if a quoted phrase is not in the recorded answer, or if a
  phrase given as absent is in it. Eight mutations of the table were tried in
  memory; each was caught.
- **What the table does not show:** one run, one model, 20 tasks over one
  area, written by the same hands as the rules; the report tasks used recorded
  reports. A pass says the answer met its rule and the loop's checks, not that
  the classifier is right about a building.
- **Closed:** the escalation band 0.42 to 0.57 is in code since e4005a3
  (`assess_area`), which closes that open item.

**State at the end of the entry.** Tagged: nothing new. Half-done: nothing.
Next action: `sitelens agent` on the command line, which prints each checked
report as the code wrote it, beside the model's answer.

## 28. 2026-12-26: `sitelens agent`, and the checked report as written

- **The answer to section 27's fault is in the product, not in the frozen
  evaluation.** `run_agent`'s result now carries `reports`: each report the
  run wrote, taken from `write_report`'s own result, so it is the text that
  was checked. The conversation is unchanged, and the runs of 26 Dec still
  replay.
- **`sitelens agent "TASK"`** answers a question in words with the six tools.
  It prints the model's answer and then each report exactly as the code wrote
  and checked it, with its failed checks named. An answer that failed its
  checks twice is still printed, under a first line that says so. The exit
  status is 1 when the answer failed its checks, the tool-call limit was
  reached, or a report failed its own checks. The key comes from the
  environment (`--key-env`, by default GEMINI_API_KEY) and is never printed;
  `--model`, `--report-model` and `--base-url` choose the models and the
  endpoint. The default model is `gemini-3.8-flash`, the model of the reported
  run.
- **Tests on the recordings.** R20's recorded conversation, replayed through
  the command, prints the model's answer as recorded, without the limits, and
  below it the engineering report as checked, with them. R07's prints the
  legal report with "failed checks: evidence_basis" and exits 1.
- **Run end to end without a key.** The installed command was run against a
  local stand-in endpoint that served R20's recorded responses over HTTP, with
  the release weights, the GeoPackage and real inference: 59 s, four agent
  requests and one report request, each with a Bearer header. The conversation
  and every tool result equal the recorded run's, which also shows that live
  inference and the committed assessment agree. The key is in neither the
  saved result nor the stand-in's log. No real call was made.

**State at the end of the entry.** Tagged: nothing new. Half-done: nothing.
Next action: the changes for v1.1 that need DF's yes in words (the README
lines, the report default, version 1.1.0), shown as one diff; then the review
chat's read, and the tag on DF's yes.

## 29. 2026-12-26: prepared for v1.1

- **The report default** (891c10b) is `gemini-3.5-flash-lite`, named as it is
  served, with no `reasoning_effort` sent. That is the request DF made at
  23:53 UTC on 23 Dec (24 Dec local time) through `scripts/record_agent.py`,
  which answered with no failed check
  (`tests/fixtures/agent_runs/report_default.json`); a test compares the
  default request with that recorded one. Until now the default was
  `gemini-2.5-flash` with "none", the name Google has routed since 1 Dec and
  a setting it documents for 2.5 models only.
- **The 12 report recordings keep the requests they were made with.**
  `report_cases.json` is unchanged; `scripts/record_reports.py` sends the
  cases file's reasoning setting itself, where it had relied on the default;
  the tests tie the recordings to those requests, not to the default.
- **Not run with a key:** `sitelens report` with the new default. A test
  follows the command down to its HTTP request (one request, Google's
  endpoint, `gemini-3.5-flash-lite`, no reasoning setting), and `sitelens
  agent`, run end to end against a local stand-in endpoint, sent the same for
  its report. The demo is unchanged and still requests `gemini-2.5-flash`.
- **The README** (524b4cd) says what v1.1 adds and no more: the agent and the
  two things the code holds, the one recorded run of 20 tasks with what
  reading found and what the table does not show, the command, and the model
  `sitelens report` names. Each claim was checked against the table and the
  code before it was written.
- **Version 1.1.0** is the commit after this entry, so that the version
  commit is the head that CI runs on and the commit to be tagged, as at v1.0:
  `pyproject.toml` and the one line of `uv.lock` for the package. With that
  change in the tree: 351 passed, 2 skipped on Python 3.12 and 3.14, with no
  network, and without the api extra.

**State at the end of the entry.** Tagged: nothing new. Half-done: v1.1. It
waits for DF's yes to push these commits, CI on the version commit, the review
chat's read, and DF's yes for the tag. Next action: the push, on DF's yes.

## 30. 2026-12-27: four corrections to text before the v1.1 tag

The review chat read 502d957 and all 20 recorded answers, and agreed with the
reading of section 27. It asked for four changes to text. No code that runs
and no recording changed, so the runs still replay.

- **The README said more than the checks do.** "No sentence may clear a
  building" is not what the code tests: `check_answer` returns as answered
  "You can close the file", two buildings with their probabilities swapped,
  and "predicted to have survived" for a building predicted destroyed. The
  README now says what is checked (each number comes from the question or a
  tool result; none of six clearance phrases unless negated or made
  conditional; the limits on a list or a predicted survivor) and what is not:
  that a number or a label belongs to the building it is given for, and a
  clearance in other words.
- **One more observation in the table, on R02.** All six buildings it names
  are predicted destroyed. Of the 181 label disagreements, 26 are model
  destroyed and dataset survived, and 155 are model survived and dataset
  destroyed, 104 of them outside the fire zone. Ordering the escalated list by
  probability puts the 26 first, so none of the 155 is named, though the
  answer quotes the recall of 0.19. The answer states the limits and does not
  use them.
- **A stale sentence, named and left.** `agent_tasks.json` still opens "fixed
  before any model run", but four reported tasks (R03, R09, R10, R19) and its
  "about" changed in 7806a14, after the first development run and before the
  reported run. The file is left byte-identical to 7806a14, and the table's
  "about" names the sentence. GitHub's own record agrees with the freeze: its
  test runs on 277fb4b and f5fb9c1 are stamped 17:45 and 17:54 UTC, before the
  run's first task at 17:56:45.
- **Correction to section 27, tokens and cost.** The responses' `total_tokens`
  add to 117,304 for the reported run, 19,472 more than the 92,783 in and
  5,049 out. That is what thinking tokens would be. Google's pages, read on 27
  Dec, say thinking is billed as output ("response pricing is the sum of
  output tokens and thinking tokens") and do not say what `completion_tokens`
  covers on the OpenAI-compatible endpoint. At the list prices of section 25
  the reported run cost about $0.09 if the difference is not billed and about
  $0.16 if it is; the two development runs (48,162 and 43,867 tokens in all)
  about $0.04 and $0.03, or $0.06 and $0.05. DF's bill settles it. The table
  now carries the total.

**State at the end of the entry.** Tagged: nothing new. Half-done: v1.1,
which waits for CI on this commit and DF's word for the tag. Next action:
the tag and the release notes, on DF's word.

## 31. 2026-12-27: v1.1

- **CI** passed on 878defd (run 52028148232): 351 passed, 2 skipped on Python
  3.12 and 3.14. The two skips need a GPU.
- **Tagged and released** on DF's word of 27 Dec: the annotated tag `v1.1` on
  878defd, and the release "SiteLens v1.1" on it. The notes are the README's
  Agent section in its words, with the fault reading found and the paragraph
  on what the table does not show; a line on the report default; the
  attributions. The weights stay in `weights-v1`.
- **What v1.1 is:** the six tools, the loop with its checks, `sitelens agent`,
  the evaluation set, one recorded run of 20 tasks on `gemini-3.8-flash` with
  its table, and the report default named as it is served. By the rules 20 of
  20 passed at the first answer; reading found the three report answers
  re-worded, one without the classifier's limits, and the command prints the
  checked report for that reason.
- **Not done in Step 2:** the brief's second endpoint. The client is
  endpoint-neutral (`--base-url`, `--model`), and only Google's has been run.

**State at the end of the entry.** Tagged: v1.1 (878defd). Half-done:
nothing. Next action: Step 3, Docker for the API. Its first action is the
open item on the API's lock (503 with Retry-After while an assessment runs,
`/health` async), then the image; then the demo's host, re-checking the choice
of Hugging Face Spaces before doing it.

## 32. 2026-12-27: Step 3 begins: the API refuses a second assessment at once

- **The fault** (review chat, 23 Dec): requests waited for the API's lock
  without a bound, each holding a worker thread that `/health` also needed;
  with 60 waiting, `/health` took 11.6 s.
- **The fix.** `/assess` takes the lock without waiting. While an assessment
  runs, another is answered 503 at once, with `Retry-After: 30` (the published
  request took 24 s on a CPU). `/health` is async, so it runs on the event
  loop and needs no worker thread; it also says `"busy"`. The lock is released
  whatever the assessment does, a failure included.
- **Run on a real server** with the release weights, during one real
  assessment of the published request: 60 more requests were each answered
  503 within 0.035 s; `/health` answered in under a millisecond with
  `"busy": true`; the first assessment finished with 200, in 77 s with the 60
  refusals alongside it.
- A test holds an assessment open in one thread and checks the refusal, the
  header, `/health`, and that the lock is free afterwards, also after a
  failure. 352 passed, 2 skipped on Python 3.12 and 3.14, also with no network.

**State at the end of the entry.** Tagged: nothing new (v1.1). Half-done:
nothing. Next action: the Docker image for the API.

## 33. 2026-12-27: the API image

- **DF's decision** (27 Dec): the weights and the footprints are both in the
  image and both replaceable by a mount.
- **The footprints' record, read on 27 Dec.** Zenodo record 15192949 is
  version 2.5: CC-BY 4.0, open, one file, `Noto_Peninsula_Damage_2_5.gpkg`,
  47,853,568 bytes, md5 280e9c53…1ffb. The file used here has the same size
  and md5 (sha256 1adf3ff8…af9d), so the whole file is baked, fetched from the
  record at build and checked. The DOI this repository cites,
  10.5281/zenodo.11055711, is the record's concept DOI, for all versions.
  **A citation fault found:** the record's title is "2024 Noto Peninsula
  Earthquake Building Damage Visual Assesment"; the README, the fixture
  attributions, the release notes and the reports' source text give another
  title. The image's notice and labels carry the record's own. The other
  places wait for DF's yes.
- **The image** (`Dockerfile`): two stages and a download stage, from
  `uv.lock` only with uv 0.12.3 and no dev group, base images pinned by index
  digest, CPU only (the build fails on any nvidia or cuda distribution),
  uid 10001, one worker, an exec-form entrypoint (`python -m sitelens.api`,
  which reads PORT), a health check in Python. Built with Podman 5.8.4: 1.65
  GB, 44 distributions, torch 2.16.0+cpu, no repository tree; `sitelens` is
  imported from `/opt/sitelens/venv`.
- **Two faults found by running it, not by reading it.** The slim base image
  lacks libexpat, which the GDAL in the rasterio wheel loads: the API did not
  start at all until `libexpat1` was installed. And on a strictly read-only
  root filesystem torch finds no temporary directory at import and the API
  did not start: `TMPDIR` now points into the same volume as the tile cache,
  so the process writes under `/var/cache/sitelens` only. Podman's
  `--read-only` hides the second fault (it keeps `/tmp` writable); it was
  found with `--read-only-tmpfs=false`, which is what Docker does.
- **Run with a strictly read-only root and nothing mounted:** `/health` after
  2 s; the README's request answered 200 in 55 s, with 42 tiles fetched from
  GSI: 1,994 scored, 90 skipped, fid 74869 at 0.8741; the container's health
  check passed; 1.09 GB held after the assessment.
- **The smoke test** (`scripts/smoke_image.py`) starts the container
  read-only with the fixture footprints mounted in place of the baked file
  and the fixture tile in its cache, and requires the same records as
  `run_inference` in process. Texts are equal; numbers agree within 1e-6. A
  crop window differed by 1.6e-09 px between the image and the host, which
  is the image's system libraries rounding differently, so exact equality is
  not the test.
- **`Retry-After`** is 60 s, a hint: the request took 24 s alone and 77 s
  with 60 refusals alongside it.
- **The CI job** (`.github/workflows/image.yml`, contents: read) builds the
  image with Docker and runs the smoke test. Not run before its push: its
  first run is its test. It pushes no image.

**State at the end of the entry.** Tagged: nothing new (v1.1). Half-done:
publishing the image to GHCR on a version tag, which waits for DF's yes; the
citation's title in the other places, which waits for DF's yes. Next action:
sub-step C, the demo stays and the keep-awake job is made robust.

## 34. 2026-12-27: the image job in CI, publishing on a version tag, and the dataset's title

- **DF's yes** (27 Dec): to publishing the image to the GitHub Container
  Registry on a version tag, and to correcting the dataset's title.
- **The image job's first run** (run 52042130255, on `2f96e94`, under
  Docker): passed. The build took about 2 min 9 s. `/health` answered after
  3.5 s; uid 10001; `sitelens` imported from the virtual environment; no
  nvidia or cuda distribution; 3 records and 2 skipped, as in process; the
  largest difference in any number 1.6e-09. Section 33 said its first run
  would be its test. This is that run.
- **Size.** Podman reports the image as 1,650,881,571 bytes. Docker on the
  runner reported 493,813,401 for the same Dockerfile. Saved and gzipped, the
  local image is 485,591,218 bytes, so Docker's figure is close to the layers
  compressed and Podman's is the size unpacked: about 0.49 GB to pull and
  1.65 GB on disk. The pull size is an estimate until an image has been
  pulled from a registry.
- **The publish job** (`.github/workflows/image.yml`). On a pushed tag `v*`,
  and on nothing else, it builds the image as
  `ghcr.io/dmitriifed/sitelens-api:<tag>` with the tag and the commit as
  labels, runs the smoke test on that image, and only then logs in with the
  job's own token and pushes. It is the only job with `packages: write`. No
  `latest` tag is pushed. On such a tag the smoke job does not run, so the
  image is built once; in every other case the smoke job runs and nothing is
  pushed. The login line is the one in GitHub's "Publishing and installing a
  package with GitHub Actions" (read on 27 Dec), with the token passed in
  the environment.
- **What of it has run, and what has not.** The three steps that name, build
  and test the image were run on the laptop from the workflow file's own
  text, with Podman in place of Docker, an owner name in capitals and a
  made-up tag: the name came out in lowercase, both labels were on the
  image, and the smoke test passed with 1.6e-09. Nothing was logged in to
  and nothing was pushed; the test tag was removed afterwards. The two `if`
  conditions on a tag, the login and the push have not run, and cannot
  before a version tag is pushed. They are expected to work, not observed.
  If the job fails at v1.2 for a reason outside the file (a setting, the
  network), it can be run again. If the fault is in the file, it cannot be
  repaired for that tag, because a tag's run uses the workflow at the tag's
  commit; the image would then be pushed by hand, or with a patch tag. A
  manual "publish this tag" trigger would remove that limit. It is a change
  under `.github/`, so it is put to DF with the keep-awake changes of
  sub-step C.
- **Whether the package will be public is not known.** GitHub's pages, read
  on 27 Dec, do not agree. "Publishing and installing a package with GitHub
  Actions": if a workflow creates a package using the `GITHUB_TOKEN`, "the
  package inherits the visibility and permissions model of the repository
  where the workflow is run". "Working with the Container registry": "When
  you first publish a package, the default visibility is private."
  "Configuring a package's access control and visibility": a package linked
  to a repository "automatically inherits the access permissions (but not
  the visibility) of the linked repository". After the first publish DF
  looks at the package and, if it is private, makes it public by hand
  (Package settings; under "Danger Zone", Change visibility). The same page
  warns: "Once you make a package public, you cannot make it private again."
- **The dataset's title, corrected.** It is now the title of the Zenodo
  record, in the record's own spelling, with the version: "2024 Noto
  Peninsula Earthquake Building Damage Visual Assesment", version 2.5. The
  DOI is unchanged: 10.5281/zenodo.11055711 is the DOI for all versions.
  There is no Zenodo DOI for version 2.5 alone; its record (15192949) gives
  as its own DOI 10.5194/essd-2024-363, the paper's preprint. Changed:
  `README.md`, `data/README.md`, `tests/fixtures/ATTRIBUTION.md`, the
  docstring of `sitelens/footprints.py`, the headers of
  `pipeline/fetch_gsi_tiles.py` and `pipeline/regenerate_multihazard.py`
  (their line counts are kept, so this log's line references hold), and the
  first cell of `notebooks/01_vescovo_schema.ipynb`. The notes of the
  releases v1.0 and v1.1 were edited on GitHub on 27 Dec, each with a dated
  line that says what was wrong. Not changed: the notes of the release
  `weights-v1`. They carry the old title too and were not named when DF was
  asked, so they wait for DF's yes.
- **Correction to section 33.** It says the reports' source text gives
  another title. It does not. `case_text` in `sitelens/report.py` describes
  the source as "Vescovo et al. 2025, Noto Peninsula building damage, image
  interpretation", with the DOI. That is a description, not a title, and it
  is part of the text the 12 recorded answers were given, so it stays as it
  is. `src/translation/bundle.py` and `model/evaluate.py` name the DOI only.
- **The notebook.** The edit tool stores the changed cell's text as one
  string, where it was a list of lines. The notebook format allows both and
  the cell reads the same. The file has CRLF line ends throughout, so
  `git diff --check` reports the changed line.
- **"Peer-reviewed" holds.** The README and the demo call the labels
  peer-reviewed. The dataset's paper is Vescovo, R. et al. (2025), "The 2024
  Noto Peninsula earthquake building damage dataset: multi-source visual
  assessment", Earth System Science Data 17, 5259–5276, published on 10 Oct
  2025, https://doi.org/10.5194/essd-17-5259-2025 (Crossref, read on 27 Dec:
  a journal article by the record's 13 authors). `model/evaluate.py` already
  named it, and the image's notice now cites it. The README cites the
  dataset only. Citing the paper there is README text, so it is put to DF
  with the Docker lines at the v1.2 tag.
- **A figure in a docstring.** `scripts/smoke_image.py` gave 8e-10 px as the
  difference between the image and the host. The figure the script prints,
  on the laptop and in CI, is 1.6e-09, and the docstring now says so.

**State at the end of the entry.** Tagged: nothing new (v1.1). Half-done: the
publish job, whose login and push first run at the v1.2 tag; the title in the
notes of `weights-v1`. Next action: sub-step C, the demo stays and the
keep-awake job is made robust.

## 35. 2026-12-27: the demo stays where it is, and the keep-awake job

- **The demo stays on Streamlit Community Cloud.** The brief asked to
  re-check a move to Hugging Face Spaces. Read on Hugging Face's pages on 27
  Dec: "Gradio and Docker Spaces run on compute and require a paid plan to
  create: PRO for personal accounts, Team or Enterprise for organizations";
  a Streamlit app there has to be a Docker Space ("The option to use
  Streamlit as the default built-in SDK for Spaces is deprecated"); and on
  the free hardware a Space sleeps "if inactive for more than a set time
  (currently, 48 hours)". Streamlit's page: "All apps without traffic for 12
  hours go to sleep." A move would cost a paid plan and a changed public
  address, and the app would still sleep. DF may overrule.
- **How often GitHub runs the schedule,** from the list of this workflow's
  runs. Asked for every 10 minutes: 370 scheduled runs from 1 Sep to 3 Nov
  (5.8 a day, median gap 4.1 h, longest 9.8 h) and 27 from 20 to 27 Dec (4.4
  a day, median gap 5.6 h, longest 9.8 h). No gap reached 12 hours. Each of
  the 26 scheduled runs of the present script, from 20 Dec 23:49 to 27 Dec
  00:01 UTC, found the demo awake. GitHub's page says scheduled runs can be
  delayed when load is high and that some are dropped; here about 96 of
  every 100 were.
- **Where this differs from the review's direction.** The review said: run
  it every three hours, because Streamlit's limit is 12. That rested on the
  job running every 10 minutes, which it does not. A schedule of every three
  hours alone could at best match what happens now, and whether GitHub
  would run it more or less reliably is not known. So the every-10-minutes
  line stays, a second line asks for every three hours at minute 23, and
  each run prints which line started it. The counts are to be read after
  some days, and then one of the two lines can go.
- **The job** (`.github/workflows/keep_awake.yml`): the two actions pinned
  by commit (checkout v7.0.1, setup-node v7.2.0); Node 24 in place of 20,
  which reached its end of life in April 2026 and is not among the versions
  Playwright's page lists (22, 24, 26); Playwright 1.66.1 in place of the
  latest, which is the release the runs of 20 to 27 Dec got, with Chromium
  161.0.8219.4; `permissions: contents: read`. On the laptop the script's
  four stand-in tests pass with Playwright 1.66.1 under Node 24.24.0. The
  changed workflow has not run on GitHub: its first run there is its test.
- **The 60-day rule is not worked around.** "In a public repository,
  scheduled workflows are automatically disabled when no repository activity
  has occurred in 60 days" (GitHub's page, read on 27 Dec). The review asked
  to verify on a live page that re-enabling the workflow through the API
  resets that clock. GitHub's pages do not say so. The repository of the
  action known for it, `gautamkrishnar/keepalive-workflow`, cannot be read:
  GitHub's API answers "Repository access blocked", reason "tos", dated 21
  Apr 2025. So no such step is added, and `docs/demo_keep_awake.md` says
  plainly that the job depends on the repository staying active, what
  happens when it does not, and how to restore the job.
- **The old note is replaced.** `docs/sitelens_watch_setup.md` proposed a
  `curl` on a timer and an outside uptime monitor. A plain request did not
  wake the sleeping app, and no such timer exists on this machine.
  `docs/demo_keep_awake.md` takes its place.
- **The demo's dependency list is prepared and not pushed.** One local
  commit on its own branch. `app/requirements.in` names PyTorch's pages for
  torch and torchvision only (`--find-links`) in place of the extra index,
  and `app/requirements.txt` is recompiled for Python 3.14 with five pins
  raised to the versions in `uv.lock`: requests 2.34.2, urllib3 2.8.1,
  certifi 2026.11.20, idna 3.22, charset-normalizer 3.5.3. The other 171
  pins are kept. A fresh resolution would have moved 23 more, among them
  streamlit 1.68.0 to 1.69.0, which is the pin that keeps
  `st.components.v1.html` working, and google-genai 2.12.1 to 3.12.0.
  Checked in fresh Python 3.14.7 environments: a plain `uv pip install -r`
  and pip both take the file; all 176 installed versions equal their pins;
  with no key the app runs through the landing page, "Open the demo" and
  ASSESS by building number, as under the present pins; with made-up keys,
  under both sets, the embedding model gives the same vector and Pinecone
  and Gemini each answer with their refusal. A search by description and
  the texts Gemini writes are not checked; they need the keys. The commit
  waits for the review chat's look and DF's yes, is pushed alone, and DF
  looks at the live demo right after.

**State at the end of the entry.** Tagged: nothing new (v1.1). Half-done: the
changed keep-awake workflow, not yet run on GitHub; the count of the two
schedules; the demo's dependency list, which waits for the review chat's
look. Next action: the review chat's read of Step 3, then the README's Docker
lines and the v1.2 tag on DF's word.

## 36. 2026-12-27: the changed keep-awake job, run on GitHub

- **Pushed** on DF's yes at 04:06 UTC on 27 Dec, as `fd34680`, `38feb82` and
  `a331fc9`. The `tests` and `image` workflows passed on `a331fc9`.
- **One manual run right after** (run 52054617828): passed. The job's token
  had `Contents: read` and `Metadata: read` and nothing else. Both actions
  were fetched at their pinned commits. Node was 24.24.0, and Playwright
  1.66.1 brought Chromium 161.0.8219.4. The run printed "started by:
  workflow_dispatch". The script saw the demo awake at 3.8 s, and still
  awake after the hold.
- **Neither schedule had fired** by 04:09 UTC, three minutes after the push.
  Which of the two lines starts the runs, and how often, is read from the
  runs' logs not before 30 Dec.

**State at the end of the entry.** Tagged: nothing new (v1.1). Half-done: the
count of the two schedules; the demo's dependency list, which waits for the
review chat's look. Next action: as in section 35.

## 37. 2026-12-27: the review's read of Step 3, and what it changed

- **The review's checkpoint read at `a331fc9`** (27 Dec, 06:21 local time):
  nothing to undo. It read the dataset's record live, fetched the file from
  the Dockerfile's address (47,853,568 bytes, the record's md5, the
  Dockerfile's sha256), compared the image's notice with the record and the
  paper's citation with Crossref, and checked the base images' digests and
  the pinned actions. It built no image.
- **The image had never been asked as it ships.** Found by the review. The
  smoke test mounted the fixture footprints over the baked GeoPackage, so
  neither job ever answered from the dataset inside the image, and a wrong
  path for it would have passed and been published. A second container now
  runs with no footprints mounted and `SITELENS_FOOTPRINTS` not set. The file
  the image names is copied out of it, `run_inference` is run on that copy in
  process, and POST /assess has to return the same records. With the image
  as built: 66 records and 20 skipped on both sides, 3 predicted destroyed,
  the highest probability fid 16705 at 0.7613. Those are the review's own
  figures, from the Zenodo file with an install like the image's. Three
  faulty images made from it each fail the test: the variable naming a file
  that is not there, the GeoPackage readable by root only, the variable
  empty. The first container passes on all three. The second of these faults
  happened while the image was being made, before its first commit, and was
  found by hand then.
- **A manual run can publish a named tag** (DF's yes, 27 Dec). The publish
  job first runs at the v1.2 tag, and a tag's run uses the workflow at the
  tag's commit, so a fault in the file could not have been repaired for that
  tag. Started by hand with a tag named, the job checks out that tag, builds
  and tests its image and pushes it, with the workflow as it is on the
  branch the run is started from. The tag reaches the scripts through the
  environment only and is refused unless it looks like a version tag and is
  a tag of this repository. The revision label is the commit checked out.
  **Added without being asked:** after the login the job refuses to push
  when the registry already holds an image under that name, so that a
  version's image is published once. Run on the laptop from the file's text,
  with Podman in place of Docker: the tag check with 15 tags, real and made
  up (three accepted, twelve refused); name, build and smoke test for a
  made-up tag; the already-published check for an image that exists in a
  registry and one that does not. Still not run, and not possible before a
  version tag with a Dockerfile exists: the conditions as GitHub evaluates
  them for a tag and for a manual run with a tag, the checkout of a tag, the
  login and the push.
- **The edge of the fetched tiles.** Found by the review, reproduced here
  before it went into the README (DF's yes). `run_inference` scores every
  footprint on the whole tiles that cover the bbox. A crop that reaches past
  those tiles is read as black there: the building is skipped as `edge_fill`
  above 20% black, and scored on the partly black crop below it. So a
  building's result depends on the request. One tile (18/230758/101671)
  against the published area, the same 86 footprints: 20 are skipped that
  the published area scores; of the 66 scored, 56 have the same probability
  within 1e-6 and 10 differ by 0.0099 to 0.1118 (largest: fid 65987, 0.2953
  in the published area, 0.1835 on one tile); no label changes. In the
  published area 27 of the 1,994 scored buildings have a crop window that
  reaches past the mosaic. A record carries no `empty_fraction`; only a
  skipped row does. No behaviour is changed now.
- **README.** The build and run lines were run as written, with Podman in
  place of Docker and a strictly read-only root: `/health` after 2.3 s; the
  published area answered 200 in 49 s, with 42 tiles fetched from GSI, 1,994
  records and 90 skipped, fid 74869 at 0.8741. The lines say 127.0.0.1: on
  the laptop "localhost" is ::1 first, and the published port did not answer
  there. That the image refuses weights with another sha256 was checked by
  mounting a changed file: the container stops at its start. The paper is
  cited beside the dataset (DF's yes). There is no `docker pull` line; it
  goes in after the publish job has run and DF has seen that the package is
  public.
- **The notes of `weights-v1`** carry the dataset's title as corrected, with
  a dated line (DF's yes). The asset is as it was: downloaded again, sha256
  a2b787ca…35ba.
- **The demo's dependency list is on GitHub as a branch of its own,**
  `step3-app-requirements` (`568179b`, one commit on `a331fc9`), and not on
  `main`. The demo deploys from `main`, and no workflow runs for the branch.
  The review reads and installs it at its next read. It goes to `main`
  alone, on DF's yes, when DF can watch the demo.
- **From the review's list.** Its direction of 02:15 to run the keep-awake
  job every three hours assumed that GitHub ran the 10-minute schedule as
  asked; the run history showed otherwise. The other two lines are in the
  open items.

**State at the end of the entry.** Tagged: nothing new (v1.1). Half-done:
version 1.2.0 in `pyproject.toml` and `uv.lock`, which waits for DF's yes; the
publish job, whose login and push first run at the tag; the demo's dependency
list on its branch; the count of the two schedules. Next action: DF's
"check", the review's pre-tag read, then the v1.2 tag on DF's word.

## 38. 2026-12-27: the review's pre-tag read for v1.2, and one README line

- **Version 1.2.0** and the README's two lines on what v1.2 adds were pushed
  on DF's yes, as `44a20b7` and `f0b282c`. The tests and the image job passed
  on `f0b282c`, and the image holds `sitelens` 1.2.0.
- **The review's pre-tag read at `f0b282c`** (27 Dec, 07:15 local time): v1.2
  can be tagged, after one README line. It read the smoke script and the
  manual trigger line by line and found nothing to change. It installed the
  demo's dependency branch in a fresh Python 3.14.6 environment: 176 pins,
  176 installed, no conflict, and the app's run without keys raised nothing.
- **The one line.** The README's run line published the API's port on every
  interface of the reader's machine, and the API has no authentication and
  no rate limit. Checked here: with `-p 8000:8000` the laptop's network
  address answered 200; with `-p 127.0.0.1:8000:8000` it refuses the
  connection, and 127.0.0.1 answers. The line now binds 127.0.0.1, as the
  smoke test always did, and a comment says that the container stays in the
  foreground. Found by the review.
- **At the tag,** which is not made when this is written. The tag goes on
  this commit, on DF's word of 27 Dec, once the tests and the image job are
  green on it. The publish job then runs for the first time. If it fails for
  a reason in the workflow file, the file is fixed on `main` and the image
  workflow is started by hand with the tag named. If it fails in the
  Dockerfile or in the smoke script, the tag's tree is at fault and a manual
  run cannot help. A tag is never moved.
- **After the tag:** DF looks at the package's visibility. Once it is
  public, the image is pulled without a login and asked for `/health`, and
  only then does a pull line go into the README. The release notes use the
  README's words. The demo's dependency commit goes to `main` alone, on DF's
  yes.

**State at the end of the entry.** Tagged: nothing new yet (v1.1); v1.2 is to
be this commit. Half-done: the publish job's first run; the package's
visibility; the demo's dependency list on its branch; the count of the two
schedules. Next action: the tag, then the publish job's log.

## 39. 2026-12-27: v1.2

- **Tagged.** v1.2 is an annotated tag on `fbcc993`, pushed at 20:18 UTC on
  27 Dec on DF's word, after the tests and the image job had passed on that
  commit.
- **The publish job's first run failed at its last step** (run 52165825282).
  Everything before the push passed, the login included, and the job's token
  had `Packages: write`. The push uploaded ten layers, took one blob by a
  mount from `github/gh-aw-mcpg`, an image that sits on the runner and shares
  that blob, and ended eight seconds after it began with "error from
  registry: denied". Read from the registry afterwards, without a login: the
  package `sitelens-api` existed, was public and linked to this repository,
  and held the layers and the attestation manifest. The image manifest and
  the tag were not there. So the push had created the package with the
  attestation and was then refused on the image manifest.
- **The second run passed with nothing changed** (run 52167097419, started at
  20:29 UTC): the image workflow started by hand with the tag named. That is
  the repair path of the review's protocol, used here for the first time and
  without a fix, because nothing in the file was known to be wrong. Its tag
  check, its checkout of the tag, the name and the labels, the smoke test,
  the login, the already-published check and the push all ran. No blob was
  mounted from elsewhere this time; the one from before was already there.
- **Why the first run was refused is not established.** The two runs differ
  in two things: the package did not exist before the first, and the first
  took a blob by a mount from another owner's package. Either may be the
  cause: the registry refusing a second manifest for a package it had created
  seconds before, or the mount. A first publish cannot be repeated to tell
  them apart. The next version's push goes to a package that exists; if that
  is refused too, the mount is the suspect.
- **What is published.** `ghcr.io/dmitriifed/sitelens-api:v1.2`, digest
  sha256:1073395c…6eb5: an index with the linux/amd64 image
  (sha256:5fb334d5…c289) and its attestation. Ten layers, 493,802,204 bytes
  compressed, so section 34's 0.49 GB to pull holds. Pulled here without a
  login in 23 s: the labels name v1.2 and the tag's commit; 44 distributions,
  `sitelens` 1.2.0, uid 10001. Started with a read-only root on 127.0.0.1, as
  the README says, it answered `/health`. The smoke test passes on the pulled
  image: 3 records and 2 skipped with the fixture footprints, 66 and 20 with
  its own, largest difference 1.6e-09.
- **The package was public from the start.** It took the repository's
  visibility, as GitHub's page on publishing from Actions says and the two
  other pages quoted in section 34 do not. Nothing has to be changed by hand.
  Left over from the first run is its attestation manifest, an untagged
  version of the package that describes an image the registry never took.
  DF can delete that version on the package's page.
- **Not done yet:** the pull line in the README, which waits for DF's look at
  the package; the release v1.2 and its notes; the demo's dependency commit.

**State at the end of the entry.** Tagged: v1.2 (`fbcc993`), with its image
published. Half-done: the README's pull line; the release and its notes; the
demo's dependency list on its branch; the count of the two keep-awake
schedules. Next action: DF's look at the package, then the pull line.

## 40. 2026-12-30: the two keep-awake schedules counted, and NVIDIA's pages read

- **The count.** From the logs of the 17 scheduled runs between 27 Dec 05:32
  and 29 Dec 18:20 UTC: 10 were started by the every-10-minutes line and 7 by
  the every-three-hours line, which is about a third of that line's slots,
  each late by 20 minutes to an hour and a half. Together 6.7 runs a day,
  against 4.4 from 20 to 27 Dec with the dense line alone. Median gap 3.3 h,
  longest 8.4 h. All green, and none found the demo asleep. Both lines add
  runs, so both stay. The two lines are in one workflow, so this does not
  show what either would do alone.
- **NVIDIA's hosted endpoint, read on 30 Dec, before any code** for a second
  evaluation column. Nothing here has been called with a key.
  (a) Base URL: `https://integrate.api.nvidia.com/v1`, with `POST
  /v1/chat/completions` (docs.api.nvidia.com/nim/reference/llm-apis, updated
  23 Oct 2026). `GET /v1/models` answers there without a key: 33 models.
  (b) Nemotron chat models in that list: `nvidia/nemotron-3-ultra-550b-a55b`,
  `nvidia/nemotron-3.5-lightning-30b-a3b`, `nvidia/nemotron-3.5-bolt-e4b`,
  `nvidia/nemotron-3.5-super-vl-120b-a12b`,
  `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`,
  `nvidia/nemotron-3.5-decision-8b`. The cards of Lightning, Bolt and
  Super-VL say "Function Calling: Supported"; Ultra's card was read only in
  summary. Bolt's card says it is meant "primarily for customization and
  post-training" and its endpoint takes up to 64K tokens.
  (c) No page read gives a rate limit, a credit system or a price. The
  product page says members of the NVIDIA Developer Program "have free access
  to NIM API endpoints for prototyping", for "prototyping, research,
  development and testing purposes only".
  (d) No page read says which keys can call chat completions for a model, or
  mentions 403 or 404. That is found out by DF's first two calls.
  (e) The tool-calling request format of the hosted endpoint is not
  documented on the pages read. One model's reference page lists no `tools`
  field and no "tool" role in its schema while its own code samples send
  `tools`. Bolt's card asks for one tool call per assistant turn. So whether
  the loop works unchanged is not known before the tiny call with a tool.
- **Proposed to DF:** `nvidia/nemotron-3.5-lightning-30b-a3b`, with
  `nvidia/nemotron-3-ultra-550b-a55b` as the alternative.

**State at the end of the entry.** Tagged: v1.2. Half-done: the README's pull
line; the release v1.2; the demo's dependency list on its branch. Next
action: DF's answers on those and on the second column.

## 41. 2026-12-30: no run on NVIDIA's hosted endpoint; the second column goes to a local model

- **Two things section 40 lacked,** found by the review and confirmed here on
  30 Dec. The Lightning model page's data give a rate limit: "Up to 40 rpm",
  "10,000 requests per day", and "Rate limits may vary by model". And each
  model page puts the trial service under the NVIDIA API Trial Terms of
  Service, a PDF linked there. Its 1.2 gives access "for limited trial
  purposes only and without use of the API Service or Generated Content in
  production", and its 4.2 says "you may not copy, sell, rent, sublicense,
  transfer or distribute or make available to others any portion of the API
  Service or Generated Content", except as 1.2 allows. A second column would
  commit the model's answers to a public repository.
- **So: no key, no call and no recording from NVIDIA's hosted endpoint.** DF's
  decision of 30 Dec. The second column is the same model run on this
  machine, `nemotron-3.5-lightning` through Ollama's OpenAI-compatible
  endpoint, where its outputs can be published.
- **The machine,** before anything is installed or downloaded: NVIDIA GeForce
  RTX 5070 Ti Laptop GPU with 12,227 MiB; 62 GB of RAM, 48 GB available;
  1.2 TB of disk free. Ollama 0.33.3 is installed and not running; it holds
  one model, `qwen3:8b`. Ollama's library gives the model as 19 to 25 GB, so
  it does not fit in the GPU's memory alone and would run partly on the CPU.
  The download waits for DF's yes.
- **Pinned before any run.** `agent_sha256()` is
  1e63d7088887840a08d22eb54766ddcd304d83d85df2551432ef625d18df63b5, and the
  sha256 of `tests/fixtures/agent_tasks.json` is
  336b16cae6ee9240d6f4a75820589c0731cc7e6917ead683fb623e8f1f6a9320. The
  prompt, the tools, the tasks, the graders and the answer checks stay as
  they are for the second column.
- **The harness, with no model call.** `scripts/record_agent.py` takes
  `--base-url`, `--key-env` and `--no-key` beside `--out`. It asks the
  endpoint it is given for its model list, and makes its report-default call
  on Google's endpoint only. "settings" also records where the key came
  from. With none of the options the command goes to Google's endpoint with
  `GEMINI_API_KEY`, as on 26 Dec. Four tests added; 357 passed, 2 skipped on
  Python 3.12 and 3.14. Nothing under `sitelens/` or `tests/fixtures/`
  changed.
- **The README's pull line** went to `main` as `ab19b25` on DF's yes, with
  the sentence that the API runs one assessment at a time. The release v1.2
  waits for the review's look at its notes. The demo's dependency commit
  waits for DF's word.

**State at the end of the entry.** Tagged: v1.2. Half-done: the release
v1.2; the demo's dependency list on its branch; the second column, of which
only the harness exists. Next action: DF's yes to the download, then one
round trip with a tool.

## 42. 2026-12-30: the local model, one round trip, and the settings fixed before the development split

- **Downloaded on DF's yes:** `nemotron-3.5-lightning:30b-a3b-q4_K_M` from
  Ollama's library, digest `e7a64ff15fb1`, 25 GB, 32.9B parameters, GGUF,
  quantisation Q4_K_M. Ollama 0.33.3. The tag names the quantisation;
  `latest` does not. The model's capabilities as Ollama lists them include
  tools and thinking.
- **The licence that comes with it** is the NVIDIA Open Model License
  Agreement, last modified 24 Oct 2025, not OpenMDW 1.1 as the review's note
  of 30 Dec had it. On outputs it says: "NVIDIA claims no ownership rights in
  outputs. You are responsible for outputs and their subsequent uses", and
  "An output is not a Derivative Model". No restriction on publishing
  outputs was found in it. The review is asked to confirm that reading
  before a recording is committed.
- **One round trip with a tool,** with the agent's own prompt and tools, a
  question that is not an evaluation task and a made-up tool result. The
  endpoint took its own assistant message back as received, with its
  `reasoning` field, followed by the tool's result. Finish reasons:
  `tool_calls`, then `stop`. Seconds per request against the timeout of 120:
  39 with the model loading, 14 once loaded, 5 for the follow-up. 1,393
  prompt tokens for 4,471 characters sent, so nothing was cut. The model
  runs 62% on the CPU and 38% on the GPU (RTX 5070 Ti Laptop, 12 GB, driver
  610.57.04).
- **The context window.** Ollama gave the model 4,096 tokens, less than the
  largest prompt of 26 Dec (5,137 tokens), and a prompt that is cut fails
  without a word. A variant, `nemotron-3.5-lightning-ctx16k` (digest
  `351cbf2f0d17`), is the same weights with `num_ctx 16384`. The round trip
  on it gave the same result, and Ollama then reported a window of 16,384.
- **Settings, fixed here before the development split:** endpoint
  `http://127.0.0.1:11434/v1`, model `nemotron-3.5-lightning-ctx16k:latest`,
  no key; nothing else is sent, as in column one: no `max_tokens`, no
  temperature, thinking as the model has it, timeout 120 s. The model's own
  defaults then apply: temperature 1, top_p 0.95. Recordings go to
  `tests/fixtures/agent_runs_nemotron/`.

**State at the end of the entry.** Tagged: v1.2. Half-done: the second
column, with no task run yet. Next action: the five development tasks.

## 43. 2026-12-30: the first development run on the local model, and one change to the number check

- **The licence, confirmed by the review** (30 Dec), which read in full the
  file that ships with the tag: the NVIDIA Open Model License Agreement, last
  modified 24 Oct 2025, read from the licence that Ollama shows for
  `nemotron-3.5-lightning:30b-a3b-q4_K_M`, and the Trustworthy AI terms it
  refers to. Nothing in either restricts publishing outputs. NVIDIA's model
  page names another licence (OpenMDW 1.1); the file that ships with the
  copy that is run is the one that counts. The recordings may be committed.
- **The first development run** (30 Dec, settings of section 42, 5 min 38 s,
  57,116 tokens in and 9,328 out): D01, D04 and D05 passed at the first
  answer; D02 and D03 failed their checks after the one correction. Every
  finish reason was `stop` or `tool_calls`, nothing raised, and the largest
  prompt was 5,459 tokens, which the default window of 4,096 would have cut.
  D03 is the model's miss: it used a band of 0.45 to 0.55 that no tool gave,
  named none of the five expected buildings, and its second answer dropped
  the classifier's limits. D02 had every fact right and failed the number
  check alone, on "Total buildings scored:" followed by "1 994" and on
  "1 687", each written with U+202F, a narrow no-break space, as the
  thousands separator. The five files of this run are kept outside the
  repository and are not part of the column.
- **The change, DF's decision of 30 Dec:** a grouping space is a thousands
  separator, for both columns. It is the tool's number in another
  typographic convention, as "1,994" is, and the comma was let in on 24 Dec
  before column one's runs (`b43909e`). The fault also sent a correct answer
  back as wrong, so it changed the conversation, and a development split is
  there to find such faults. Nothing changes because of what the model got
  right or wrong: the prompt, the tools, the tasks and the graders are as
  they were, and D03 stands as a miss. `agent_sha256` is still
  1e63d708…63b5 and the tasks file 336b16ca…9320.
- **What exactly:** U+202F, U+00A0 and U+2009 only, between a group of one to
  three digits and groups of exactly three. Not the ordinary space. Tests:
  D02's two numbers as the model wrote them pass; an ordinary space joins
  nothing; two digits, or four, after the space do not join; a joined number
  that no tool gave is still refused. Column one cannot move: a test replays
  its 25 recordings and requires the checks each answer got when it was
  recorded, and none of those answers has a digit, such a space and a digit.
  With the change, D02's two answers of the first run have no unsupported
  number. 366 passed, 2 skipped on Python 3.12 and 3.14.
- **Next,** only after this is pushed and green: the development split once
  more, as on 26 Dec after the rules had changed, then the reported run,
  once.

**State at the end of the entry.** Tagged: v1.2. Half-done: the second
column; the release v1.2; the demo's dependency list on its branch. Next
action: the second development run.

## 44. 2026-12-30: the same reading of numbers in every check, and the reported run stopped at R02

- **Correction to section 43.** It says the graders are as they were. The
  file is; its reading of numbers is not. The change of 30 Dec reaches the
  grader's number facts too, through `evaluation._found`, which uses the
  same function: whole numbers of four or more digits in the tasks' facts
  are now also found when the answer writes them with a grouping space.
  Found by the review.
- **One more place, found by the review by running it.** `_needs_limits` and
  the not-assessed count still read the raw answer. A building predicted to
  have survived and named as "16 705" with U+202F did not count as named, so
  the answer was not asked for the classifier's limits. Both now read the
  answer through `_plain_numbers`, so the answer's numbers are read one way
  in every check. DF's yes, 30 Dec. Tests: a survivor named with each of the
  three grouping spaces and no limits fails `recall_limit` and
  `not_assessed`; with an ordinary space it is two other numbers, as before.
  The test over column one's 25 recordings still passes. 366 passed, 2
  skipped on Python 3.12 and 3.14.
- **What had been run before this change,** under the check of section 43:
  the development split a second time (01:23 to 01:26 UTC: D01, D02, D04 and
  D05 passed at the first answer; D03 answered and failed its task's rule;
  31,611 tokens in, 5,136 out) and, of the reported split, R01 (passed at
  the first answer). Replayed under this change, all six give the same
  conversation, the same checks and the same grade, so they stand, by the
  same test that holds column one in place.
- **The reported run stopped at R02.** One request of R02 got no answer
  within the timeout of 120 s, on the first try and on both retries, and the
  script stopped and wrote nothing for R02, as the rerun rule says. Ollama
  was up with the model loaded; the model, running 62% on the CPU, was slow
  on a long turn. The run was not started again: at temperature 1 another
  try might finish in time, and trying until one does would be choosing
  among attempts. The timeout is one of the settings fixed in section 42.
  What to do about it is put to DF.

**State at the end of the entry.** Tagged: v1.2. Half-done: the second
column, with five development tasks and R01 recorded and not committed.
Next action: DF's decision on the timeout.

## Open items

Each is listed with its step.

- The next recorded run of the agent (each changes the conversations, so it
  cannot be checked on the runs of 26 Dec): a loop check that a report is
  passed on as written; `assess_area`'s summary saying that a building can
  meet several escalation rules; small whole numbers that the agent derives,
  which the number check cannot verify; a way for `list_buildings` to ask for
  label disagreements by direction (model survived, dataset destroyed); a
  check that a number or a label belongs to the building it is given for.
- `scripts/record_agent.py` prints the tokens in and out and leaves out the
  rest of `total_tokens`, which is probably thinking and probably billed.
- Before the API is ever hosted (it is not, in Step 3): an uncovered bbox is
  to be refused without tile requests (R12's live call spent 47 s on them),
  and requests need a rate limit. Also to be decided by then: whether a
  request fetches a margin of tiles around its area, or a record carries the
  fraction of its crop that was empty (section 37).
- Step 3, after the v1.2 tag: the README's pull line, once DF has looked at
  the package; the release v1.2 and its notes. Both wait for DF's yes.
- At the next version's publish: watch the push. The first publish was
  refused once, for a reason that is not established (section 39). If a push
  to the package that now exists is refused, the mount of a blob from another
  package is the suspect; building without the attestation would make the
  push a single manifest, and is the first thing to try.
- Step 3: the image job fetches from Zenodo, Docker Hub, ghcr.io and this
  repository's release on every run, with no cache. When it is red, those are
  checked first. For a tag, the manual run is the way to repair.
- Step 3: the demo's requirements list names the PyTorch CPU index as an
  extra index, which gives it 2022-era `requests` and `urllib3` (section 15).
  The fix is on GitHub as the branch `step3-app-requirements` (section 37)
  and waits for the review chat's read and DF's yes.
- Step 3 or later: the wake script's test (`.github/scripts/wake_app.test.js`)
  is run by hand, not by a workflow.
- Step 3, with the host decision: `st.components.v1.html` at
  `app/streamlit_app.py:972` is to be removed by Streamlit; the pin on 1.68.0
  keeps it working.
- Step 3, with the host decision: Streamlit's file watcher failed with
  "inotify instance limit reached" after the reboot of 21 Dec.
- Step 3: the demo's model string (`gemini-2.5-flash`, routed by Google to
  `gemini-3.5-flash-lite` since 1 Dec 2026), and `src/translation/` retired
  when the app is next changed on purpose.
- Step 4: the classifier limits in `sitelens/report.py` come from
  `analysis/error_analysis_20260901/OUTPUT.txt`; they belong in the weights'
  version record, written at the retrain.
- Step 4: pad, distances and areas in metres in a metric CRS (EPSG:6675,
  JGD2011 / Japan Plane Rectangular CS VII), never measured in EPSG:3857, where
  lengths read 1.26 times too long at Wajima.
- Step 4: split by a unique key (the feature id) and by place, so that no test
  crop shares pixels with a training crop. Today 289 of 296 test crops do, and
  140 have half or more of their window inside one training crop;
  `tests/test_leakage.py` pins these figures, and the published numbers carry
  that leakage.
- Step 4: train with window jitter and report a stability figure next to F1.
  How far the outlines sit from the roofs in this imagery has not been
  measured.
- Step 4: the edge of the fetched tiles (section 37). Decide between fetching
  a margin of tiles and carrying the empty fraction in the record. The area
  and the recordings are redone in Step 4 in any case.
