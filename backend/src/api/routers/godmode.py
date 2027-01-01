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

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import Field

from src.api.legacy.dres_client import build_submission_payload, item_dataset, submit_dres_answer
from src.api.schemas.dres import DresAnswerRequest, DresSubmitRequest

DB_PATH = Path(os.environ.get("GODMODE_DB_PATH", "data/godmode.sqlite3")).resolve()
MAX_RESULTS = max(1, int(os.environ.get("GODMODE_MAX_RESULTS", "200")))

router = APIRouter(tags=["godmode"])
connections: dict[WebSocket, str] = {}


class VerifiedSubmit(DresSubmitRequest):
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


def safe_result(payload: VerifiedSubmit, current: dict) -> dict[str, Any]:
    item = payload.media_items[0]
    video_id = str(item.get("video_id") or "").strip()
    dataset = item_dataset(item)
    metadata_dataset = item_dataset(payload.result)
    source = payload.result if str(payload.result.get("video_id") or "").strip() == video_id and metadata_dataset == dataset else item
    # The normalized metadata may contain a keyframe ID rather than frame_idx.
    try:
        frame_id = int(source.get("frame_id") or item.get("frame_id") or 0)
    except (TypeError, ValueError, OverflowError):
        frame_id = 0
    timestamp = float(item["timestamp"])
    raw = source.get("raw") if isinstance(source.get("raw"), dict) else {}
    return {
        "id": "godmode:" + json.dumps([payload.evaluation_id, current["name"], current["taskType"], dataset, video_id, round(timestamp * 1000)]),
        "task_name": current["name"],
        "task_type": current["taskType"],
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
            "keyframe_path": str(raw.get("keyframe_path") or ""),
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
    verdict, current = await asyncio.to_thread(submit_dres_answer, payload)
    verdict = {**verdict, "task": current}
    # A correct textual answer does not verify a video.
    # Do not put QA answers into the verified-frame feed.
    if verdict.get("status") != "correct" or current["mode"] == "qa":
        return verdict

    item = safe_result(payload, current)
    # Preserve distinct submitted timestamps even when they share a keyframe.
    database_video_id = json.dumps([current["name"], current["taskType"], item["dataset"], item["video_id"], round(item["timestamp"] * 1000)])
    try:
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
    except (sqlite3.Error, OSError):
        # DRES has already accepted the submission. A relay failure must not
        # disguise that verdict as a failed submission and invite a duplicate.
        return {**verdict, "verified_result": item, "relay_error": "DRES accepted the answer, but the relay could not save or broadcast the verified frame."}
    await broadcast({"type": "verified_result", "evaluation_id": payload.evaluation_id, "result": item})
    return {**verdict, "verified_result": item}


@router.post("/api/godmode/preview")
def godmode_preview(payload: DresAnswerRequest):
    return build_submission_payload(payload)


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
