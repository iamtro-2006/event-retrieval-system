"""`POST /api/dres/login` + `POST /api/dres/submit` GỐC — port nguyên từ
`main.py` cũ. Không phụ thuộc `RetrievalSystem` (chỉ gọi ra DRES server qua
`requests`), nên không cần `Depends(get_legacy_system)`.
"""

from __future__ import annotations

import requests
from fastapi import APIRouter, HTTPException

from src.api.legacy.dres_client import (
    DRES_HEADERS,
    build_submission_payload,
    clean_external_url,
    fetch_dres_evaluations,
    fetch_current_task,
    submit_dres_answer,
)
from src.api.schemas.dres import (
    DresAnswerRequest,
    DresCurrentTaskRequest,
    DresEvaluationsRequest,
    DresLoginRequest,
    DresSubmitRequest,
)

router = APIRouter(tags=["legacy-dres"])


@router.post("/api/dres/preview")
def dres_preview(payload: DresAnswerRequest):
    return build_submission_payload(payload)


@router.post("/api/dres/login")
def dres_login(payload: DresLoginRequest):
    """Authenticate with the DRES server and retrieve session details."""
    dres_url = clean_external_url(payload.dres_url)
    if not payload.username.strip() or not payload.password:
        raise HTTPException(status_code=400, detail="Missing username or password")

    session = requests.Session()
    session.headers.update(DRES_HEADERS)

    try:
        login_res = session.post(f"{dres_url}/api/v2/login", json={"username": payload.username, "password": payload.password}, timeout=15)
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"DRES login connection failed: {e}")

    if not login_res.ok:
        try:
            err_desc = login_res.json().get("description", "Login failed")
        except Exception:
            err_desc = login_res.text or "Login failed"
        raise HTTPException(status_code=login_res.status_code, detail=err_desc)

    login_data = login_res.json() if login_res.text else {}
    session_id = str(login_data.get("sessionId") or login_data.get("session_id") or "").strip()
    # Compatibility fallback for older DRES deployments.
    if not session_id:
        try:
            sess_res = session.get(f"{dres_url}/api/v2/user/session", timeout=15)
        except requests.RequestException as e:
            raise HTTPException(status_code=502, detail=f"DRES session fetch failed: {e}")
        if not sess_res.ok:
            raise HTTPException(status_code=sess_res.status_code, detail="Cannot fetch DRES session")
        session_id = sess_res.text.strip().strip('"')
    evaluations = fetch_dres_evaluations(dres_url, session_id)

    return {
        "status": "ok", "session_id": session_id,
        "evaluation_id": None,
        "evaluations": evaluations,
        "user": login_data
    }


@router.post("/api/dres/evaluations")
def dres_evaluations(payload: DresEvaluationsRequest):
    """Fetch all evaluations visible to the authenticated DRES session."""
    dres_url = clean_external_url(payload.dres_url)
    session_id = payload.session_id.strip()
    if not session_id:
        raise HTTPException(status_code=400, detail="Missing active session_id")
    evaluations = fetch_dres_evaluations(dres_url, session_id)
    return {
        "status": "ok",
        "evaluation_id": None,
        "evaluations": evaluations,
    }


@router.post("/api/dres/submit")
def dres_submit(payload: DresSubmitRequest):
    """Submit a single temporal or text answer against an explicit task."""
    verdict, current = submit_dres_answer(payload)
    return {**verdict, "task": current}


@router.post("/api/dres/current-task")
def dres_current_task(payload: DresCurrentTaskRequest):
    current = fetch_current_task(clean_external_url(payload.dres_url), payload.session_id, payload.evaluation_id)
    return {"evaluation_id": payload.evaluation_id, "task": current}
