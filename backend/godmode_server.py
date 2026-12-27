"""Independent verified-result relay for collaborative DRES sessions.

The same router is mounted on the main FastAPI backend (`src.api.main`) so
deployments behind a single ngrok tunnel do not need an extra port.

To run separately from the retrieval API:
    uvicorn godmode_server:app --host 0.0.0.0 --port 8081
"""

from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routers.godmode import connections, router as godmode_router

app = FastAPI(title="DRES God Mode Relay", docs_url="/docs")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[value.strip() for value in os.environ.get("GODMODE_CORS_ORIGINS", "*").split(",")],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["content-type", "ngrok-skip-browser-warning"],
)
app.include_router(godmode_router)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "connections": len(connections)}
