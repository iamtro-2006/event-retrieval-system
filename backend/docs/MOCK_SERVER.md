# Mock UI with the current search planner

Run `mock_server:app` on port **8001** and `npm run dev:mock -- --port 5174` in frontend. No GPU, vLLM server, Elasticsearch or corpus indexes are required. Codex CLI must be installed and signed in under the backend OS user for AI chat.

## Private S3 mock

Use the local AWS credential chain with a profile allowed to read the bucket. Set these values in the ignored backend/.env after uploading a checkpoint and matching media for V3C, LHE or MVK. The S3 mock selects one dataset from MOCK_S3_CHECKPOINT. Clear MOCK_VIDEO_IDS or use IDs from that checkpoint, for example Ambon_Apr2012_000001.

```dotenv
MOCK_MEDIA_SOURCE=s3
S3_BUCKET=video-showdown-browser
AWS_REGION=ap-south-1
MOCK_S3_CHECKPOINT=backend/V3C/000001-000005.zip
MOCK_VIDEO_IDS=00001,00002,00003,00004,00005
```

Run `python -m uvicorn mock_server:app --env-file .env --host 127.0.0.1 --port 8001` from backend. Omit the env file for local mock data.
The S3 mock caches the ZIP by bucket, key and ETag. It uses the production signing routes with its own indexed ID lookup.
The UI requests the first 30 distinct keyframes at high priority with 36 in-flight slots.
Ranking and rerank scores are simulated. Refine uses the indexed reference endpoint. Never put AWS secrets in Vite variables.
Keep the mock on loopback.

## What is shared with production

The normal `/api/agent/chat`, `/api/agent/sessions/{id}`, stop and plan endpoints use `src/api/routers/plans.py`: the same `SearchPlan` validation, `RealTools`, runtime hierarchical search skill, sequential plan queue, SQLite sessions, immutable completed pools, scope resolution and NDJSON events as the real backend.

The registered tools are **list_capabilities**, **register_plans**, and **run_next_plan**. Each strategy publishes its own pool. Expand **Các nhóm kết quả** in chat to select a completed pool. A follow-up can use that pool as lineage or explicitly use `pool_frames`/`pool_videos`; selecting a pool alone does not impose scope. Original pools remain selectable after refinement. Stop prevents queued plans from starting; an active source operation may finish.

`src/mock_plans.py` supplies source adapters to the production plan dispatcher and `step_pipeline.py`. Multi-step pipelines therefore execute the real load/retrieve/map/filter/score/fuse/combine/rank/select/rerank operations and publish their step traces. Top-down and bottom-up hierarchy use the same scoring code, including missing-context 0.1 and fixed source weights. No rerank is automatically appended.

## What is simulated

The source vectors are small deterministic hashes, not Qwen embeddings. Shot/ASR contexts are synthetic groups of four local keyframes, with some missing ASR groups to exercise the fallback. OCR matching is a deterministic fixture, not recognized text. Semantic similarity, temporal relevance and rerank scores do not measure real relevance. Temporal cards do not verify event order. Color and caption plans are not advertised ready by the mock planner.

Local object extraction JSON, if available, supplies actual instance counts, labels, colors and PNG mask paths. Missing documents/processed labels remain unknown. This tests stored extraction predicates and rendering, not detector accuracy. Object conditions attach only matching instances. A persistent page-level MOCK SERVER banner identifies simulated ranking; thumbnail status/score labels are omitted to keep images clear. Overlay accessible labels still identify mock data. The agent does not inspect pixels.

Manual legacy search modes remain synthetic catalog previews. The old scripted/vision-worker playground is isolated under `/api/demo/agent/*`; the current frontend does not use it. Do not use that playground to assess the current planner.

## Start on Windows

From repository root:

```powershell
python -m venv backend/.venv-mock
backend/.venv-mock/Scripts/python.exe -m pip install -r backend/requirements-mock.txt
codex login status
$env:MOCK_DATASETS = 'v3c'
$env:MOCK_VIDEO_IDS = ((1..27 | ForEach-Object { '{0:D5}' -f $_ }) -join ',')
cd backend
.venv-mock/Scripts/python.exe -m uvicorn mock_server:app --host 127.0.0.1 --port 8001
```

In a second terminal, from `frontend/`:

```powershell
npm ci
npm run dev:mock -- --port 5174
```

On macOS/Linux use `.venv-mock/bin/python` and export environment variables normally. Set `MOCK_CODEX_BIN` if the official Codex executable is not on PATH. The bridge uses the CLI's managed login; credentials are never sent to Vite or stored in the repository. Real Codex turns consume account usage.

## Local data and media

`MOCK_DATA_ROOT` defaults to repository `data/`. `MOCK_DATASETS` selects `v3c`, `lhe`, or both. Optional comma-separated `MOCK_VIDEO_IDS` restricts startup scanning to named video folders. Restart after adding data. Empty selections never borrow other videos or datasets.

```text
data/keyframes/{V3C,LHE}/<video>/<frame>.jpg
data/videos/{V3C,LHE}/<video>.*
data/map_keyframes/{V3C,LHE}/<video>.csv   # local catalog playback maps
data/objects/{V3C,LHE}/<video>/<frame-six-digits>.json
data/masks/{V3C,LHE}/<video>/<frame-six-digits>/<instance>.png
data/mock-state/                  # ignored sessions and Codex runtime
```

The API serves local keyframes/video/masks. `.env.mock` uses API port 8001 and independently hosts masks at `http://127.0.0.1:3174/masks`. Start the data host with `npx http-server data -p 3174 --cors` from repository root, or change `VITE_MASKS_BASE_URL` to the mock API's `/masks` root. The host must contain matching mask files.

For manual overlay previews, Semantic query `mock:masks:person` attaches existing person PNGs to random samples. `mock:two-red-cars` supplies synthetic SVG masks. These fixtures are not object-search accuracy tests. In agent mode request an object plan or object filter to exercise actual stored predicates and related masks.

## Try the current UI

1. Enable **Reasoning**. Ask for two strategies, e.g. full-scene semantic recall and an action-only clue, each with 8 results.
2. Expand **Các nhóm kết quả** and switch between the two independent pools.
3. Select one pool and ask to search only within its current images; inspect plan details for `scope=pool_frames` and the selected pool reference.
4. Try a pipeline with visual retrieval, attached shot context and score fusion; expand its execution timeline.
5. Request rerank explicitly or click **Rerank**. Every input candidate must remain present.
6. Use **Refine** to attach a keyframe and add a text edit. Composed inputs exercise the same planner/image plumbing with synthetic source vectors.

Sessions/pools persist across reloads and backend restarts. A model ending early does not discard queued strategies: the host drains the queue. In-flight plans interrupted by a restart are marked interrupted, not resumed implicitly. Changing dataset/video filters requires a new session. The current agent uses up to 20 tool calls and a 1800-second inference timeout; image inputs are PNG/JPEG/WebP data URLs or valid selected keyframe references.

## Checks

From `backend/` in the mock environment:

```powershell
.venv-mock/Scripts/python.exe -m unittest discover -s tests -p test_mock_plans.py
.venv-mock/Scripts/python.exe -m unittest discover -s tests -p test_mock_server.py
.venv-mock/Scripts/python.exe -m unittest discover -s tests -p test_search_plans.py
.venv-mock/Scripts/python.exe -m unittest discover -s tests -p test_step_pipeline.py
```

Frontend: `npm run test:agent` and `npm run build:mock`. Scope tests additionally require FAISS CPU; it is intentionally not a runtime dependency of the mock.
