# God Mode verified-result relay

This service is intentionally independent from the retrieval backend. It submits to DRES,
persists only media candidates with `correct` verdicts in SQLite, and broadcasts those verified frames to clients
subscribed to the same evaluation ID.

## Start

From `backend/`:

```powershell
python -m pip install 'fastapi>=0.115,<1' 'requests>=2.31,<3' 'uvicorn[standard]>=0.34,<1'
uvicorn godmode_server:app --host 0.0.0.0 --port 8081
```

The relay can use an isolated, lightweight environment. The backend's full `requirements.txt` already contains these packages.

Optional environment variables:

- `GODMODE_DB_PATH`: SQLite file, default `backend/data/godmode.sqlite3`.
- `GODMODE_MAX_RESULTS`: retained frames per evaluation, default `200`.
- `GODMODE_CORS_ORIGINS`: comma-separated frontend origins; use explicit origins in production.
- Optional DRES collection overrides for V3C, MVK and LHE are in [`../configs/dres.env.example`](../configs/dres.env.example). Leave them empty for DRES to resolve the media name.

Configure every frontend client with the same public relay URL:

```dotenv
VITE_GODMODE_ENDPOINT=https://relay.example.com
```

`VITE_SOCKET_URL` is accepted as a backward-compatible alias. Use one variable, not both.

Restart the frontend after changing a `VITE_*` value. In Retrieval Settings, enter the DRES
credentials, log in, select an active evaluation, and enable God Mode. `http(s)` is automatically converted to `ws(s)` for the
live subscription.

The relay uses the same active-task preflight and single-answer payload as the main
backend. AVS is submitted one candidate at a time. QA answers do not generate verified
frames. Stored media results include the task name and type; the frontend only accepts
live verified results for the current task.

## Endpoints

- `GET /health`
- `GET /api/godmode/results?evaluation_id=...`
- `POST /api/godmode/preview`
- `POST /api/godmode/submit`
- `WS /ws?evaluation_id=...`

Deploy behind HTTPS/WSS when clients are not on a trusted LAN. The relay never broadcasts
DRES passwords or session IDs. Apply normal reverse-proxy rate limits and restrict CORS for
competition deployment.
