# Phase brief, 19 December 2026

Trimmed for the public repository.

Workstream: SiteLens build - truth pass, inference path, agent. Next action: Step 0.

You are working with me (Dima) on my repository github.com/dmitriifed/sitelens. Act as a strict senior engineer and reviewer: small steps, a test with every new function, and no claim in the README until the code behind it is tagged. Ask before anything that costs money or pushes to a remote.

First act: save this brief in the repository as docs/phase_brief_2026-12-19.md. This thread owns that file and the new entries in sitelens_build_log.md.

State of the repository (read 18 December, commit 6f319c7 of 4 September).
- Works: tile fetch (pipeline/fetch_gsi_tiles.py); crop extraction (pipeline/extract_crops.py, paths hard-coded); training and evaluation (model/); the LLM report layer (src/translation/, Gemini 2.5 Flash, facts computed in code); retrieval (src/retrieval/, MiniLM and Pinecone); the Streamlit app (app/, which reads precomputed predictions.csv).
- Missing or misleading: pipeline/run_inference.py, report/generator.py and data/crop_extractor.py are TODO stubs. notebooks/week10_agent.ipynb and notebooks/week11_classifier.ipynb are placeholders. No tests, no Dockerfile. CI is only a keep-awake job. Model weights are not in the repository. The README's first claim, bounding box in and report out, has no runnable entry point. There is no tool-calling code anywhere.
- A result that is not reported yet (analysis/error_analysis_20260901/OUTPUT.txt): on the held-out split, destroyed-class recall is 0.86 for fire-damaged buildings and 0.19 for seismic-only collapse. A rule "destroyed if inside the fire zone" scores destroyed-class F1 0.86 against the model's 0.79. The model agrees with the fire flag on 95% of rows. All training crops come from one district of Wajima.

Steps. One at a time. Each ends with a git tag as a restore point. Day counts are estimates.
0. Truth pass, 2 to 3 hours. Delete the three stubs and the two placeholder notebooks. Fix the README's structure section. Write the error-analysis result into the README in plain numbers. Fix the Author line. Remove any text that says users upload imagery. Tag v0.9.1.
1. Inference path, about 2 days. Turn the scripts into importable functions with no hard-coded paths: fetch_tiles(bbox, layer), load_footprints(bbox), extract_crops(raster, footprints), classify(crops, weights), build_records(...), report(record, audience), and run_inference(bbox) that chains them. Add a CLI and a FastAPI endpoint. Input is a bounding box in the Noto area or a georeferenced GeoTIFF. pytest with a small committed fixture (one tile, five footprints): the leakage check, crop geometry, one classification, and the report harness moved out of the notebook with recorded LLM outputs. A GitHub Actions workflow runs the tests. Tag v1.0.
2. Agent, about 2 days. A tool-calling loop over those functions: assess_area, get_building, retrieve_precedents, write_report, and escalate_to_human for low-confidence buildings. Call the model through an OpenAI-compatible client, so the endpoint can be NVIDIA's hosted API or Gemini. An evaluation set of about 20 tasks with the expected tool calls and facts. Publish the table, misses included. Tag v1.1.
3. Docker for the API. Then the demo's host: my July ladder named Hugging Face Spaces as the fix for the sleeping Streamlit app; re-check that choice before doing it. Tag v1.2.
4. Wider-Noto retrain as a SageMaker job, with the artifacts and a version record in S3. Add GSI layers beyond Wajima centre (Wajima East, Suzu), labels from the same published dataset, split by municipality, and report recall by cause of damage. The number to beat is 0.19 on seismic-only collapse. Tag v1.3.
5. Upload door in the app, an ONNX benchmark, and the README as a case study.

Rules.
- Every new function ships with a test. A step is done when CI is green and the tag is pushed.
- Claim discipline: production shape at demo scale. Nothing goes into the README before its tag exists. The app may say it identifies destroyed buildings in general only after step 4 shows it.
