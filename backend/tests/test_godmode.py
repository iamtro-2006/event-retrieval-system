"""Tests for God Mode relay router (mounted on main app and standalone server)."""

from __future__ import annotations

import ast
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
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_db = godmode.DB_PATH
        godmode.DB_PATH = Path(self._tmp.name) / "godmode.sqlite3"
        godmode.connections.clear()
        self.app = FastAPI()
        self.app.include_router(godmode.router)
        self.client = TestClient(self.app)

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
                payload = {
                    "dres_url": "https://dres.example.com",
                    "session_id": "sess-1",
                    "evaluation_id": "eval-1",
                    "task": "kis",
                    "items": [{"video_id": f"vid_{ds}_{idx}", "frame_id": idx * 10, "timestamp": float(idx), "dataset": ds}],
                    "result": {"video_id": f"vid_{ds}_{idx}", "frame_id": idx * 10, "dataset": ds, "collection": ds},
                }
                with patch("src.api.routers.godmode.requests.post", return_value=_mock_dres_response("CORRECT")) as post:
                    res = self.client.post("/api/godmode/submit", json=payload)
                self.assertEqual(res.status_code, 200)
                data = res.json()
                self.assertEqual(data["status"], "correct")
                self.assertEqual(data["verified_result"]["dataset"], ds)
                self.assertEqual(data["verified_result"]["collection"], ds)
                self.assertTrue(data["verified_result"]["godmode_verified"])
                self.assertIn("headers", post.call_args.kwargs)

                pushed = ws.receive_json()
                self.assertEqual(pushed["type"], "verified_result")
                self.assertEqual(pushed["evaluation_id"], "eval-1")
                self.assertEqual(pushed["result"]["dataset"], ds)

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
                "task": "kis",
                "items": [{"video_id": "Ambon_001", "frame_id": 5, "timestamp": 1.5, "dataset": "mvk"}],
                "result": {"video_id": "Ambon_001", "frame_id": 5, "dataset": "mvk"},
            }
            with patch("src.api.routers.godmode.requests.post", return_value=_mock_dres_response("WRONG")):
                res = self.client.post("/api/godmode/submit", json=payload)
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["status"], "wrong")
            self.assertNotIn("verified_result", res.json())

        stored = self.client.get("/api/godmode/results", params={"evaluation_id": "eval-wrong"}).json()
        self.assertEqual(stored["results"], [])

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
