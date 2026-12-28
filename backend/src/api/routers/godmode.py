"""Verified-result relay for collaborative DRES sessions (God Mode)."""

from __future__ import annotations

import asyncio
from contextlib import closing
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

import requests
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from src.api.legacy.dres_client import (
    DRES_HEADERS,
    clean_external_url,
    normalize_dres_verdict,
)

DB_PATH = Path(os.environ.get("GODMODE_DB_PATH", "data/godmode.sqlite3")).resolve()
MAX_RESULTS = max(1, int(os.environ.get("GODMODE_MAX_RESULTS", "200")))
SUPPORTED_DATASETS = {"v3c", "lhe", "mvk"}

router = APIRouter(tags=["godmode"])
connections: dict[WebSocket, str] = {}


class VerifiedSubmit(BaseModel):
    dres_url: str
    session_id: str
    evaluation_id: str
    task: str = "kis"
    items: list[dict[str, Any]] = Field(default_factory=list)
    answer: str | None = None
    result: dict[str, Any] = Field(default_factory=dict)


def _db_path() -> Path:
    return Path(DB_PATH)


def connect_db() -> sqlite3.Connection:
    path = _db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS verified_results (
            evaluation_id TEXT NOT NULL,
            video_id TEXT NOT NULL,
            frame_id INTEGER NOT NULL,
            timestamp REAL NOT NULL,
            result_json TEXT NOT NULL,
            verified_at REAL NOT NULL,
            PRIMARY KEY (evaluation_id, video_id, frame_id)
        )
    """)
    return connection


def read_results(evaluation_id: str) -> list[dict[str, Any]]:
    with closing(connect_db()) as db:
        rows = db.execute(
            "SELECT result_json FROM verified_results WHERE evaluation_id=? ORDER BY verified_at DESC LIMIT ?",
            (evaluation_id, MAX_RESULTS),
        ).fetchall()
    return [json.loads(row[0]) for row in rows]


def safe_result(payload: VerifiedSubmit) -> dict[str, Any]:
    source = payload.result
    item = payload.items[0]
    video_id = str(item.get("video_id") or "")
    # Queue items may carry the source video's frame_idx for DRES submission,
    # while the normalized result's frame_id is the keyframe identifier used
    # by retrieval endpoints. Keep the latter in the verified-result feed.
    frame_id = int(source.get("frame_id") or item.get("frame_id") or 0)
    timestamp = float(item.get("timestamp") or 0)
    datasets = [
        str(value or "").strip().lower()
        for value in (
            source.get("collection"), source.get("dataset"),
            item.get("collection"), item.get("dataset"),
        )
    ]
    dataset = next((value for value in datasets if value in SUPPORTED_DATASETS), "")
    return {
        "id": f"godmode:{payload.evaluation_id}:{dataset}:{video_id}:{frame_id}",
        "video_id": video_id,
        "frame_id": frame_id,
        "timestamp": timestamp,
        "dataset": dataset,
        "collection": dataset,
        "image_url": str(source.get("image_url") or ""),
        "image_rel_path": str(source.get("image_rel_path") or ""),
        "video_url": str(source.get("video_url") or ""),
        "video_rel_path": str(source.get("video_rel_path") or ""),
        "map_url": str(source.get("map_url") or ""),
        "map_rel_path": str(source.get("map_rel_path") or ""),
        "similarity": 1.0,
        "search_mode": "godmode",
        "godmode_verified": True,
        "evaluation_id": payload.evaluation_id,
        "verified_at": time.time(),
        "raw": {
            "frame_idx": frame_id,
            "keyframe_path": str((source.get("raw") or {}).get("keyframe_path") or ""),
            "dataset": dataset,
            "collection": dataset,
        },
    }


async def broadcast(message: dict[str, Any]) -> None:
    dead: list[WebSocket] = []
    evaluation_id = str(message.get("evaluation_id") or "")
    for socket, subscribed_evaluation in tuple(connections.items()):
        if subscribed_evaluation != evaluation_id:
            continue
        try:
            await socket.send_json(message)
        except Exception:
            dead.append(socket)
    for socket in dead:
        connections.pop(socket, None)


@router.get("/api/godmode/health")
def godmode_health() -> dict[str, Any]:
    return {"status": "ok", "connections": len(connections)}


@router.get("/api/godmode/results")
def godmode_results(evaluation_id: str) -> dict[str, Any]:
    return {"evaluation_id": evaluation_id, "results": read_results(evaluation_id)}


@router.post("/api/godmode/submit")
async def godmode_submit(payload: VerifiedSubmit) -> dict[str, Any]:
    if not payload.session_id.strip() or not payload.evaluation_id.strip():
        raise HTTPException(status_code=400, detail="Missing DRES session or evaluation ID")
    dres_url = clean_external_url(payload.dres_url)
    task = payload.task.strip().lower()
    if task not in {"kis", "trake", "qa"} or not payload.items:
        raise HTTPException(status_code=400, detail="Invalid task or empty submission queue")

    def time_ms(item: dict[str, Any]) -> int:
        timestamp = item.get("timestamp")
        if timestamp is None:
            raise HTTPException(status_code=400, detail="Submission item requires timestamp in seconds")
        value = float(timestamp)
        if value < 0:
            raise HTTPException(status_code=400, detail="Submission item timestamp must be non-negative")
        return int(round(value * 1000))

    def media(item: dict[str, Any]) -> dict[str, Any]:
        video_id = str(item.get("video_id") or "").strip()
        if not video_id:
            raise HTTPException(status_code=400, detail="Every queue item needs video_id")
        value = time_ms(item)
        return {"mediaItemName": video_id, "start": value, "end": value}

    if task == "kis":
        body = {"answerSets": [{"answers": [media(payload.items[0])]}]}
    elif task == "trake":
        video_ids = {str(item.get("video_id") or "").strip() for item in payload.items}
        if "" in video_ids or len(video_ids) != 1:
            raise HTTPException(status_code=400, detail="TRAKE requires all queued frames to belong to one video")
        video_id = next(iter(video_ids))
        frame_ids = ",".join(str(max(0, int(item.get("frame_id") or 0))) for item in payload.items)
        body = {"answerSets": [{"answers": [{"text": f"TR-{video_id}-{frame_ids}"}]}]}
    else:
        answer = (payload.answer or "").strip()
        if not answer:
            raise HTTPException(status_code=400, detail="QA requires an answer")
        # Standard DRES v2 text answer; adjust if a competition requires a custom prefix.
        body = {"answerSets": [{"answers": [{"text": answer}]}]}

    try:
        response = await asyncio.to_thread(
            requests.post,
            f"{dres_url}/api/v2/submit/{payload.evaluation_id}",
            params={"session": payload.session_id},
            headers=DRES_HEADERS,
            json=body,
            timeout=15,
        )
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"DRES submit connection failed: {exc}") from exc

    verdict = normalize_dres_verdict(response)
    if verdict.get("status") != "correct":
        return verdict

    item = safe_result(payload)
    database_video_id = f"{item['dataset']}::{item['video_id']}" if item["dataset"] else item["video_id"]
    with closing(connect_db()) as db:
        with db:
            db.execute(
                "INSERT OR REPLACE INTO verified_results VALUES (?, ?, ?, ?, ?, ?)",
                (
                    payload.evaluation_id,
                    database_video_id,
                    item["frame_id"],
                    item["timestamp"],
                    json.dumps(item, ensure_ascii=False),
                    item["verified_at"],
                ),
            )
            db.execute("""
                DELETE FROM verified_results WHERE rowid IN (
                    SELECT rowid FROM verified_results WHERE evaluation_id=?
                    ORDER BY verified_at DESC LIMIT -1 OFFSET ?
                )
            """, (payload.evaluation_id, MAX_RESULTS))
    await broadcast({"type": "verified_result", "evaluation_id": payload.evaluation_id, "result": item})
    return {**verdict, "verified_result": item}


@router.websocket("/ws")
async def godmode_websocket(socket: WebSocket, evaluation_id: str):
    await socket.accept()
    connections[socket] = evaluation_id
    await socket.send_json({
        "type": "snapshot",
        "evaluation_id": evaluation_id,
        "results": read_results(evaluation_id),
    })
    try:
        while True:
            await socket.receive_text()
    except WebSocketDisconnect:
        connections.pop(socket, None)
