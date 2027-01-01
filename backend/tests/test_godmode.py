"""Tests for God Mode relay router (mounted on main app and standalone server)."""

from __future__ import annotations

import ast
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.routers import godmode


def _mock_dres_response(submission_status: str, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.ok = 200 <= status_code < 300
    resp.status_code = status_code
    resp.json.return_value = {"submission": submission_status, "description": submission_status}
    resp.text = submission_status
    return resp


class GodModeTests(unittest.TestCase):
    def setUp(self) -> None:
        collections = patch.dict(os.environ, {
            "DRES_MVK_COLLECTION_NAME": "test_mvk_collection",
            "DRES_LHE_COLLECTION_NAME": "test_lhe_collection",
            "DRES_V3C_COLLECTION_NAME": "",
        })
        collections.start()
        self.addCleanup(collections.stop)
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_db = godmode.DB_PATH
        godmode.DB_PATH = Path(self._tmp.name) / "godmode.sqlite3"
        godmode.connections.clear()
        self.app = FastAPI()
        self.app.include_router(godmode.router)
        self.client = TestClient(self.app)
        current = patch("requests.get")
        self.get = current.start()
        self.addCleanup(current.stop)
        self.get.return_value = MagicMock(ok=True, status_code=200)
        self.get.return_value.json.return_value = {"name": "test-task", "taskType": "VBS27_KIST_TYPE", "taskGroup": "test", "duration": 420}
        evaluations = MagicMock(ok=True, status_code=200)
        evaluations.json.return_value = [
            {"id": evaluation_id, "status": "ACTIVE"}
            for evaluation_id in ("eval-1", "eval-wrong", "eval-scoped", "eval-failure")
        ]
        self.get.side_effect = lambda url, **kwargs: evaluations if url.endswith("/list") else self.get.return_value

    def tearDown(self) -> None:
        godmode.connections.clear()
        godmode.DB_PATH = self._orig_db
        self._tmp.cleanup()

    def test_health_and_websocket_broadcast_mvk_v3c_lhe(self) -> None:
        health = self.client.get("/api/godmode/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json(), {"status": "ok", "connections": 0})

        with self.client.websocket_connect("/ws?evaluation_id=eval-1") as ws:
            snapshot = ws.receive_json()
            self.assertEqual(snapshot, {"type": "snapshot", "evaluation_id": "eval-1", "results": []})

            for idx, ds in enumerate(("mvk", "v3c", "lhe"), start=1):
                video_id = {"mvk": "Ambon_Apr2012_000001", "v3c": "00007", "lhe": "LHE01"}[ds]
                payload = {
                    "dres_url": "https://dres.example.com",
                    "session_id": "sess-1",
                    "evaluation_id": "eval-1",
                    "task": "kis-t",
                    "expected_task_name": "test-task",
                    "expected_task_type": "VBS27_KIST_TYPE",
                    "items": [{"video_id": video_id, "frame_id": idx * 10, "timestamp": float(idx), "dataset": ds}],
                    "result": {"video_id": video_id, "video_rel_path": f"{video_id}.mp4", "frame_id": idx * 10, "dataset": ds, "collection": ds},
                }
                with patch("requests.post", return_value=_mock_dres_response("CORRECT")) as post:
                    res = self.client.post("/api/godmode/submit", json=payload)
                self.assertEqual(res.status_code, 200)
                data = res.json()
                self.assertEqual(data["status"], "correct")
                self.assertEqual(data["verified_result"]["dataset"], ds)
                self.assertEqual(data["verified_result"]["collection"], ds)
                self.assertTrue(data["verified_result"]["godmode_verified"])
                self.assertIn("headers", post.call_args.kwargs)
                answer = post.call_args.kwargs["json"]["answerSets"][0]["answers"][0]
                self.assertEqual(answer["mediaItemName"], "Ambon_Apr2012_0001" if ds == "mvk" else video_id)
                self.assertEqual(answer["start"], idx * 1000)
                self.assertEqual(answer["end"], idx * 1000)
                if ds == "v3c":
                    self.assertNotIn("mediaItemCollectionName", answer)
                else:
                    self.assertEqual(answer["mediaItemCollectionName"], f"test_{ds}_collection")

                pushed = ws.receive_json()
                self.assertEqual(pushed["type"], "verified_result")
                self.assertEqual(pushed["evaluation_id"], "eval-1")
                self.assertEqual(pushed["result"]["dataset"], ds)
                self.assertEqual(pushed["result"]["video_id"], video_id)
                self.assertEqual(pushed["result"]["video_rel_path"], f"{video_id}.mp4")

        stored = self.client.get("/api/godmode/results", params={"evaluation_id": "eval-1"}).json()
        self.assertEqual(len(stored["results"]), 3)
        self.assertEqual({item["dataset"] for item in stored["results"]}, {"mvk", "v3c", "lhe"})

    def test_wrong_verdict_not_persisted_or_broadcast(self) -> None:
        with self.client.websocket_connect("/ws?evaluation_id=eval-wrong") as ws:
            self.assertEqual(ws.receive_json()["results"], [])
            payload = {
                "dres_url": "https://dres.example.com",
                "session_id": "sess-1",
                "evaluation_id": "eval-wrong",
                "task": "kis-t",
                    "expected_task_name": "test-task",
                    "expected_task_type": "VBS27_KIST_TYPE",
                "items": [{"video_id": "Ambon_001", "frame_id": 5, "timestamp": 1.5, "dataset": "mvk"}],
                "result": {"video_id": "Ambon_001", "frame_id": 5, "dataset": "mvk"},
            }
            with patch("requests.post", return_value=_mock_dres_response("WRONG")):
                res = self.client.post("/api/godmode/submit", json=payload)
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["status"], "wrong")
            self.assertNotIn("verified_result", res.json())

        stored = self.client.get("/api/godmode/results", params={"evaluation_id": "eval-wrong"}).json()
        self.assertEqual(stored["results"], [])

    def test_verified_results_are_task_and_timestamp_scoped(self) -> None:
        payload = {
            "dres_url": "https://dres.example.com", "session_id": "sess-1",
            "evaluation_id": "eval-scoped", "task": "avs", "expected_task_type": "VBS27_AVS_TYPE",
            "items": [{"video_id": "00007", "frame_id": 2, "timestamp": 1.0, "dataset": "v3c"}],
            "result": {"video_id": "00007", "frame_id": 99, "dataset": "mvk"},
        }
        with patch("requests.post", return_value=_mock_dres_response("CORRECT")):
            for name, timestamp in (("avs-first", 1.0), ("avs-first", 1.5), ("avs-next", 1.0)):
                self.get.return_value.json.return_value = {"name": name, "taskType": "VBS27_AVS_TYPE", "taskGroup": "v3c"}
                payload["expected_task_name"] = name
                payload["items"][0]["timestamp"] = timestamp
                result = self.client.post("/api/godmode/submit", json=payload)
                self.assertEqual(result.status_code, 200, result.text)
                self.assertEqual(result.json()["verified_result"]["dataset"], "v3c")
                self.assertEqual(result.json()["verified_result"]["frame_id"], 2)
        stored = self.client.get("/api/godmode/results", params={"evaluation_id": "eval-scoped"}).json()["results"]
        self.assertEqual(len(stored), 3)
        self.assertEqual(len({row["id"] for row in stored}), 3)

    def test_relay_storage_failure_preserves_correct_dres_verdict(self) -> None:
        payload = {
            "dres_url": "https://dres.example.com", "session_id": "sess-1",
            "evaluation_id": "eval-failure", "task": "kis-t", "expected_task_name": "test-task", "expected_task_type": "VBS27_KIST_TYPE",
            "items": [{"video_id": "00007", "frame_id": 2, "timestamp": 1.0, "dataset": "v3c"}],
        }
        with patch("requests.post", return_value=_mock_dres_response("CORRECT")) as post, patch.object(godmode, "connect_db", side_effect=sqlite3.OperationalError("disk unavailable")):
            result = self.client.post("/api/godmode/submit", json=payload)
            self.assertEqual(result.status_code, 200, result.text)
            self.assertEqual(result.json()["status"], "correct")
            self.assertIn("relay_error", result.json())
            self.assertNotIn("submission_state", result.json())
            post.assert_called_once()

    def test_standalone_server_and_main_app_mount(self) -> None:
        import godmode_server

        standalone = TestClient(godmode_server.app)
        self.assertEqual(standalone.get("/health").status_code, 200)
        self.assertEqual(standalone.get("/api/godmode/health").status_code, 200)
        schema_paths = set(godmode_server.app.openapi()["paths"])
        self.assertTrue({"/api/godmode/health", "/api/godmode/results", "/api/godmode/submit"}.issubset(schema_paths))
        with standalone.websocket_connect("/ws?evaluation_id=eval-standalone") as ws:
            self.assertEqual(ws.receive_json()["type"], "snapshot")

        main_path = Path(__file__).resolve().parents[1] / "src" / "api" / "main.py"
        tree = ast.parse(main_path.read_text(encoding="utf-8"))
        mounted = any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "include_router"
            and node.args
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "godmode_router"
            for node in ast.walk(tree)
        )
        self.assertTrue(mounted, "godmode_router must be mounted in src/api/main.py")


if __name__ == "__main__":
    unittest.main()
