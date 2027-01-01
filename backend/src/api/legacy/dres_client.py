"""Helpers gọi ra DRES server (Video Retrieval evaluation server) — port
nguyên từ `main.py` gốc, dùng bởi `src/api/routers/dres.py`.
"""

from __future__ import annotations

import math
import os
import re
from typing import Any
from urllib.parse import quote

import requests
from fastapi import HTTPException

from src.api.schemas.dres import DresAnswerRequest, DresSubmitRequest

DRES_HEADERS = {"ngrok-skip-browser-warning": "true"}

# Physical retrieval datasets are not necessarily DRES collection names.
DRES_COLLECTION_ENV = {
    "v3c": "DRES_V3C_COLLECTION_NAME",
    "mvk": "DRES_MVK_COLLECTION_NAME",
    "lhe": "DRES_LHE_COLLECTION_NAME",
}


def normalize_video_id(video_id: str, dataset: str) -> str:
    """Remove the two leading padding digits from an MVK retrieval ID."""
    prefix, _, suffix = video_id.rpartition("_")
    if dataset == "mvk" and prefix and re.fullmatch(r"00[0-9]{4}", suffix):
        return f"{prefix}_{suffix[2:]}"
    return video_id


def item_dataset(item: dict) -> str:
    return str(item.get("dataset") or item.get("collection") or "").strip().lower()


def media_answer(item: dict[str, Any]) -> dict[str, Any]:
    """Build the outbound answer without changing the retrieval item."""
    dataset = item_dataset(item)
    env_name = DRES_COLLECTION_ENV.get(dataset)
    if not env_name:
        raise HTTPException(status_code=400, detail="Submission item requires dataset: v3c, mvk, or lhe")

    collection = os.environ.get(env_name, "").strip()
    if collection.startswith("TODO_") or collection.startswith("<"):
        collection = ""
    video_id = str(item.get("video_id") or "").strip()
    if not video_id:
        raise HTTPException(status_code=400, detail="Every queue item needs video_id")
    timestamp = item.get("timestamp")
    if isinstance(timestamp, bool):
        raise HTTPException(status_code=400, detail="Submission item requires timestamp in seconds")
    try:
        seconds = float(timestamp)
    except (TypeError, ValueError, OverflowError):
        raise HTTPException(status_code=400, detail="Submission item requires timestamp in seconds")
    if not math.isfinite(seconds * 1000) or seconds < 0:
        raise HTTPException(status_code=400, detail="Submission item timestamp must be finite and non-negative")
    time_ms = int(round(seconds * 1000))
    answer = {"mediaItemName": normalize_video_id(video_id, dataset), "start": time_ms, "end": time_ms}
    if collection:
        answer["mediaItemCollectionName"] = collection
    return answer


def clean_external_url(url: str) -> str:
    """Validate and clean an external URL."""
    cleaned = str(url or "").strip().rstrip("/")
    if not cleaned:
        raise HTTPException(status_code=400, detail="Missing URL")
    if not (cleaned.startswith("http://") or cleaned.startswith("https://")):
        raise HTTPException(status_code=400, detail="URL must start with http:// or https://")
    return cleaned


def fetch_dres_evaluations(dres_url: str, session_id: str) -> list[dict]:
    """Fetch evaluations visible to the DRES session."""
    try:
        res = requests.get(
            f"{dres_url}/api/v2/client/evaluation/list",
            params={"session": session_id},
            headers=DRES_HEADERS,
            timeout=10,
        )
    except requests.RequestException:
        raise HTTPException(status_code=502, detail="Cannot connect to DRES evaluation list")
    return _read_json(res, list, "evaluation list")


def _read_json(response: requests.Response, expected_type: type, operation: str):
    if not response.ok:
        code = response.status_code if response.status_code in {400, 401, 403, 404, 409, 412} else 502
        raise HTTPException(status_code=code, detail=f"DRES {operation} failed (HTTP {response.status_code})")
    try:
        data = response.json()
    except ValueError:
        raise HTTPException(status_code=502, detail=f"DRES {operation} returned invalid JSON")
    if not isinstance(data, expected_type):
        raise HTTPException(status_code=502, detail=f"Unexpected DRES {operation} response")
    return data


def task_mode(task_type: str, task_name: str = "") -> str | None:
    """Map known VBS type names; never guess an unsupported task format."""
    tokens = re.sub(r"[^A-Z0-9]+", "_", task_type.upper()).strip("_")
    if re.search(r"(?:^|_)KIS_?V(?:_|$)", tokens):
        return None
    if re.search(r"(?:^|_)KIS_?C(?:_|$)", tokens):
        return "kis-c"
    if re.search(r"(?:^|_)KIS_?T(?:_|$)", tokens):
        # A conversational task may reuse the temporal type. An explicit
        # KISC token in its name is sufficient to present the matching label.
        name = re.sub(r"[^A-Z0-9]+", "_", task_name.upper())
        return "kis-c" if re.search(r"(?:^|_)KIS_?C(?:[0-9]+)?(?:_|$)", name) else "kis-t"
    if re.search(r"(?:^|_)AVS(?:_|$)", tokens):
        return "avs"
    if re.search(r"(?:^|_)(?:QA|VQA)(?:_|$)", tokens):
        return "qa"
    return None


def task_dataset(task: dict) -> str | None:
    """Only infer a dataset when DRES metadata explicitly names it."""
    labels = f"{task.get('name', '')} {task.get('taskGroup', '')}".upper()
    matches = set(re.findall(r"(?<![A-Z0-9])(V3C|MVK|LHE)(?:[123])?(?![A-Z0-9])", labels))
    return next(iter(matches)).lower() if len(matches) == 1 else None


def fetch_current_task(dres_url: str, session_id: str, evaluation_id: str) -> dict:
    if not session_id.strip() or not evaluation_id.strip():
        raise HTTPException(status_code=400, detail="Select a DRES evaluation and log in first")
    try:
        response = requests.get(
            f"{dres_url}/api/v2/client/evaluation/currentTask/{quote(evaluation_id, safe='')}",
            params={"session": session_id}, headers=DRES_HEADERS, timeout=10,
        )
    except requests.RequestException:
        raise HTTPException(status_code=502, detail="Cannot connect to DRES current task")
    task = _read_json(response, dict, "current task")
    if not isinstance(task.get("name"), str) or not task["name"].strip() or not isinstance(task.get("taskType"), str):
        raise HTTPException(status_code=502, detail="DRES current task has no valid name or type")
    return {**task, "mode": task_mode(task["taskType"], task["name"]), "dataset": task_dataset(task)}


def build_submission_payload(payload: DresAnswerRequest) -> dict:
    """Serialize one video timestamp or one text answer for DRES."""
    requested = payload.task.strip().lower()
    items = payload.media_items
    if requested in {"kis", "kis-t", "kis-c", "avs"}:
        if len(items) != 1:
            raise HTTPException(status_code=400, detail="Submit exactly one media candidate per request")
        answer = media_answer(items[0])
    elif requested == "qa":
        if items:
            raise HTTPException(status_code=400, detail="QA requires a text-only answer, without media candidates")
        text = (payload.answer or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="QA requires a non-empty answer")
        answer = {"text": text}
    else:
        raise HTTPException(status_code=400, detail="Supported tasks: KIS-T, KIS-C, AVS, QA")
    return {"answerSets": [{"answers": [answer]}]}


def validate_submission_task(payload: DresSubmitRequest, current: dict) -> None:
    if current["name"] != payload.expected_task_name or current["taskType"] != payload.expected_task_type:
        raise HTTPException(status_code=409, detail={
            "message": "DRES task changed; refresh the current task and rebuild the queue",
            "refresh_task": True,
        })
    mode = current["mode"]
    requested = payload.task.strip().lower()
    if not mode or not (requested == mode or requested == "kis" and mode in {"kis-t", "kis-c"}):
        raise HTTPException(status_code=409, detail=f"Submission mode does not match active task type {current['taskType']}")
    dataset = current["dataset"]
    if mode != "qa" and dataset and item_dataset(payload.media_items[0]) != dataset:
        raise HTTPException(status_code=409, detail=f"Active task requires dataset {dataset.upper()}")


def submit_dres_answer(payload: DresSubmitRequest) -> tuple[dict, dict]:
    """Submit once after checking the selected evaluation and task."""
    try:
        dres_url = clean_external_url(payload.dres_url)
        evaluation_id = payload.evaluation_id.strip()
        session_id = payload.session_id.strip()
        if not evaluation_id or not session_id:
            raise HTTPException(status_code=400, detail="Explicit evaluation ID and DRES session are required")
        if not payload.expected_task_name.strip() or not payload.expected_task_type.strip():
            raise HTTPException(status_code=400, detail="Load the current DRES task before submitting")
        body = build_submission_payload(payload)
        evaluations = fetch_dres_evaluations(dres_url, session_id)
        if not any(isinstance(ev, dict) and ev.get("id") == evaluation_id and ev.get("status") == "ACTIVE" for ev in evaluations):
            raise HTTPException(status_code=409, detail={
                "message": "Select an active DRES evaluation before submitting",
                "refresh_task": True,
            })
        current = fetch_current_task(dres_url, session_id, evaluation_id)
        validate_submission_task(payload, current)
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, dict) else {"message": exc.detail}
        raise HTTPException(exc.status_code, {**detail, "submission_state": "not_sent"}, exc.headers) from exc

    try:
        response = requests.post(
            f"{dres_url}/api/v2/submit/{quote(evaluation_id, safe='')}",
            params={"session": session_id}, headers=DRES_HEADERS, json=body, timeout=15,
        )
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail={
            "message": "DRES submission outcome unknown; check the server before retrying",
            "submission_state": "unknown",
        }) from exc
    return normalize_dres_verdict(response), current


def normalize_dres_verdict(response: requests.Response) -> dict[str, Any]:
    """Parse and normalize the verdict response from DRES."""
    try:
        data = response.json()
    except Exception:
        data = {"raw": response.text or ""}

    description = data.get("description") if isinstance(data, dict) else None
    if response.status_code == 412:
        return {
            "status": "error",
            "message": description or "Submission rejected by server (HTTP 412)",
            "data": data,
        }
    if not response.ok:
        return {
            "status": "error",
            "message": description or f"HTTP Error {response.status_code}",
            "data": data,
        }
    if response.status_code == 202:
        return {
            "status": "pending",
            "message": description or "Submitted, waiting for verdict",
            "data": data,
        }

    verdict = str(data.get("submission", "")).strip().upper() if isinstance(data, dict) else ""
    if verdict == "CORRECT":
        return {"status": "correct", "message": description or "Correct!", "data": data}
    if verdict == "WRONG":
        return {"status": "wrong", "message": description or "Wrong Answer", "data": data}
    if verdict == "UNDECIDABLE":
        return {"status": "undecidable", "message": description or "Submission undecidable", "data": data}
    if verdict == "INDETERMINATE":
        return {
            "status": "pending",
            "message": description or verdict.title(),
            "data": data,
        }
    message = "Unknown DRES verdict; check the server before retrying"
    return {"status": "error", "message": f"{message}. {description}" if description else message, "data": data}
