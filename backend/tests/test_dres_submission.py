"""DRES submission contract tests; no live DRES server is contacted."""

import os
import unittest
from unittest.mock import MagicMock, patch

import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient

from scripts.drive_artifacts import video_ids
from src.api.legacy.dres_client import normalize_video_id
from src.api.routers import dres, godmode


def test_video_ids_preserve_catalog_and_map_mvk_without_collisions():
    mvk_ids = video_ids("mvk", 1, 3192)
    normalized = [normalize_video_id(video_id, "mvk") for video_id in mvk_ids]
    assert len(set(normalized)) == len(mvk_ids) == 3192
    for source, target in zip(mvk_ids, normalized, strict=True):
        prefix, suffix = source.rsplit("_", 1)
        assert target == f"{prefix}_{int(suffix):04d}"
        assert normalize_video_id(target, "mvk") == target
    assert normalize_video_id("Group_010000", "mvk") == "Group_010000"
    for dataset, count in (("v3c", 28450), ("lhe", 75)):
        assert all(normalize_video_id(video_id, dataset) == video_id for video_id in video_ids(dataset, 1, count))


class DresSubmissionTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(dres.router)
        app.include_router(godmode.router)
        self.client = TestClient(app)
        current = patch("requests.get")
        self.get = current.start()
        self.addCleanup(current.stop)
        self.evaluations = MagicMock(ok=True, status_code=200)
        self.evaluations.json.return_value = [{"id": "test-evaluation", "status": "ACTIVE"}]
        self.get.side_effect = lambda url, **kwargs: self.evaluations if url.endswith("/list") else self.get.return_value
        self.set_task("test-task", "VBS27_KIST_TYPE")
        env = patch.dict(os.environ, {
            "DRES_MVK_COLLECTION_NAME": "Test-MVK",
            "DRES_LHE_COLLECTION_NAME": "Test-LHE",
            "DRES_V3C_COLLECTION_NAME": "",
        })
        env.start()
        self.addCleanup(env.stop)

    def set_task(self, name, task_type, group="test"):
        response = MagicMock(ok=True, status_code=200)
        response.json.return_value = {"name": name, "taskType": task_type, "taskGroup": group, "duration": 420}
        self.get.return_value = response

    def request_payload(self, dataset):
        video_id = {"v3c": "00007", "mvk": "Lanai_Jul2022_000039", "lhe": "LHE01"}[dataset.lower()]
        return {
            "dres_url": "https://dres.example.com",
            "session_id": "test-session",
            "evaluation_id": "test-evaluation",
            "task": "kis-t",
            "expected_task_name": "test-task",
            "expected_task_type": "VBS27_KIST_TYPE",
            "items": [{"dataset": dataset, "video_id": video_id, "timestamp": 12.345, "frame_id": 123}],
        }

    def test_configured_collection_and_timestamp_on_both_paths(self):
        response = MagicMock(ok=True, status_code=200)
        response.json.return_value = {"submission": "WRONG"}
        for path in ("/api/dres/submit", "/api/godmode/submit"):
            for dataset, expected in (("MVK", "Test-MVK"), ("lhe", "Test-LHE"), ("v3c", None)):
                with self.subTest(path=path, dataset=dataset), patch("requests.post", return_value=response) as post:
                    result = self.client.post(path, json=self.request_payload(dataset))
                    self.assertEqual(result.status_code, 200, result.text)
                    video_id = {"MVK": "Lanai_Jul2022_0039", "lhe": "LHE01", "v3c": "00007"}[dataset]
                    expected_answer = {"mediaItemName": video_id, "start": 12345, "end": 12345}
                    if expected:
                        expected_answer["mediaItemCollectionName"] = expected
                    self.assertEqual(post.call_args.kwargs["json"], {"answerSets": [{"answers": [expected_answer]}]})
                    self.assertEqual(post.call_args.kwargs["params"], {"session": "test-session"})

    def test_default_omits_collection_and_preview_matches_both_paths(self):
        response = MagicMock(ok=True, status_code=200)
        response.json.return_value = {"submission": "WRONG"}
        for path in ("/api/dres/submit", "/api/godmode/submit"):
            for dataset in ("mvk", "lhe", "v3c"):
                key = f"DRES_{dataset.upper()}_COLLECTION_NAME"
                for value in ("", f"TODO_{dataset.upper()}_COLLECTION_NAME", "<PENDING>"):
                    with self.subTest(path=path, dataset=dataset, value=value), patch.dict(os.environ, {key: value}), patch("requests.post", return_value=response) as post:
                        payload = self.request_payload(dataset)
                        preview = self.client.post(path.replace("submit", "preview"), json=payload)
                        self.assertEqual(preview.status_code, 200, preview.text)
                        post.assert_not_called()
                        result = self.client.post(path, json=payload)
                        self.assertEqual(result.status_code, 200, result.text)
                        self.assertEqual(preview.json(), post.call_args.kwargs["json"])
                        self.assertNotIn("mediaItemCollectionName", preview.json()["answerSets"][0]["answers"][0])

    def test_missing_dataset_and_invalid_timestamp_never_submit(self):
        for path in ("/api/dres/submit", "/api/godmode/submit"):
            for update in ({"dataset": ""}, {"dataset": "unknown"}, {"timestamp": -1}, {"timestamp": "NaN"},
                           {"timestamp": "Infinity"}, {"timestamp": None}, {"timestamp": "  "},
                           {"timestamp": True}, {"timestamp": False}):
                with self.subTest(path=path, update=update), patch("requests.post") as post:
                    payload = self.request_payload("mvk")
                    payload["items"][0].update(update)
                    result = self.client.post(path, json=payload)
                    self.assertEqual(result.status_code, 400, result.text)
                    self.assertEqual(result.json()["detail"]["submission_state"], "not_sent")
                    post.assert_not_called()

    def test_legacy_timestamp_never_coerces_boolean_to_seconds(self):
        payload = self.request_payload("v3c")
        payload.update(payload.pop("items")[0])
        with patch("requests.post") as post:
            for timestamp in (True, False):
                result = self.client.post("/api/dres/submit", json={**payload, "timestamp": timestamp})
                self.assertEqual(result.status_code, 422, result.text)
            post.assert_not_called()

    def test_legacy_single_item_and_optional_v3c_override(self):
        payload = self.request_payload("v3c")
        payload.update(payload.pop("items")[0])
        response = MagicMock(ok=True, status_code=200)
        response.json.return_value = {"submission": "CORRECT"}
        with patch.dict(os.environ, {"DRES_V3C_COLLECTION_NAME": "V3C-test"}), patch("requests.post", return_value=response) as post:
            result = self.client.post("/api/dres/submit", json=payload)
            self.assertEqual(result.status_code, 200, result.text)
            self.assertEqual(post.call_args.kwargs["json"]["answerSets"][0]["answers"][0]["mediaItemCollectionName"], "V3C-test")

    def test_current_task_and_explicit_evaluation(self):
        self.set_task("kist-lhe-test", "VBS27_KIST_TYPE", "LHE")
        payload = self.request_payload("lhe")
        result = self.client.post("/api/dres/current-task", json=payload)
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["task"]["mode"], "kis-t")
        self.assertEqual(result.json()["task"]["dataset"], "lhe")
        self.assertTrue(self.get.call_args.args[0].endswith("/currentTask/test-evaluation"))
        self.assertEqual(self.get.call_args.kwargs["params"], {"session": "test-session"})
        with patch("requests.post") as post:
            payload["evaluation_id"] = ""
            self.assertEqual(self.client.post("/api/dres/submit", json=payload).status_code, 400)
            post.assert_not_called()

    def test_current_task_unavailable_prevents_submission(self):
        self.get.return_value.ok = False
        self.get.return_value.status_code = 404
        with patch("requests.post") as post:
            result = self.client.post("/api/dres/submit", json=self.request_payload("v3c"))
            self.assertEqual(result.status_code, 404, result.text)
            post.assert_not_called()

    def test_preflight_timeouts_allow_manual_retry_on_both_paths(self):
        get_response = self.get.side_effect
        wrong = MagicMock(ok=True, status_code=200)
        wrong.json.return_value = {"submission": "WRONG"}
        for path in ("/api/dres/submit", "/api/godmode/submit"):
            for suffix, operation in (("/list", "evaluation list"), ("/currentTask/test-evaluation", "current task")):
                def timeout_before_submit(url, **kwargs):
                    if url.endswith(suffix):
                        raise requests.Timeout()
                    return get_response(url, **kwargs)

                with self.subTest(path=path, operation=operation), patch("requests.post", return_value=wrong) as post:
                    payload = self.request_payload("v3c")
                    self.get.side_effect = timeout_before_submit
                    result = self.client.post(path, json=payload)
                    self.assertEqual(result.status_code, 502, result.text)
                    post.assert_not_called()
                    self.assertEqual(result.json()["detail"], {
                        "message": f"Cannot connect to DRES {operation}",
                        "submission_state": "not_sent",
                    })

                    self.get.side_effect = get_response
                    result = self.client.post(path, json=payload)
                    self.assertEqual(result.json()["status"], "wrong")
                    post.assert_called_once()
                    self.assertEqual(post.call_args.kwargs["json"], {
                        "answerSets": [{"answers": [{"mediaItemName": "00007", "start": 12345, "end": 12345}]}],
                    })

    def test_timeout_during_post_has_unknown_outcome_and_no_retry(self):
        for path in ("/api/dres/submit", "/api/godmode/submit"):
            with self.subTest(path=path), patch("requests.post", side_effect=requests.Timeout()) as post:
                result = self.client.post(path, json=self.request_payload("v3c"))
                self.assertEqual(result.status_code, 502, result.text)
                detail = result.json()["detail"]
                self.assertEqual(detail["submission_state"], "unknown")
                self.assertIn("outcome unknown", detail["message"])
                post.assert_called_once()

    def test_evaluations_never_auto_select(self):
        result = self.client.post("/api/dres/evaluations", json=self.request_payload("v3c"))
        self.assertEqual(result.status_code, 200, result.text)
        self.assertIsNone(result.json()["evaluation_id"])

    def test_inactive_evaluation_prevents_submitting_on_both_paths(self):
        self.evaluations.json.return_value = [{"id": "test-evaluation", "status": "TERMINATED"}]
        with patch("requests.post") as post:
            for path in ("/api/dres/submit", "/api/godmode/submit"):
                result = self.client.post(path, json=self.request_payload("v3c"))
                self.assertEqual(result.status_code, 409, result.text)
                self.assertEqual(result.json()["detail"]["submission_state"], "not_sent")
                self.assertTrue(result.json()["detail"]["refresh_task"])
            post.assert_not_called()

    def test_stale_task_wrong_mode_wrong_dataset_and_unsupported(self):
        for path in ("/api/dres/submit", "/api/godmode/submit"):
            for name, task_type, group in (
                ("new-task", "VBS27_KIST_TYPE", "test"),
                ("test-task", "VBS27_AVS_TYPE", "test"),
                ("test-task", "VBS27_KIST_TYPE", "LHE"),
                ("test-task", "VBS27_KISV_TYPE", "test"),
                ("test-task", "UNKNOWN_TYPE", "test"),
            ):
                with self.subTest(path=path, name=name, task_type=task_type, group=group), patch("requests.post") as post:
                    self.set_task(name, task_type, group)
                    payload = self.request_payload("v3c")
                    if name == "test-task":
                        payload["expected_task_type"] = task_type
                    result = self.client.post(path, json=payload)
                    self.assertEqual(result.status_code, 409, result.text)
                    self.assertEqual(result.json()["detail"]["submission_state"], "not_sent")
                    self.assertEqual(result.json()["detail"].get("refresh_task", False), name != "test-task")
                    post.assert_not_called()

    def test_kisc_temporal_payload_for_explicit_and_shared_type(self):
        for name, task_type in (("kisc-test", "VBS27_KISC_TYPE"), ("kis-c-test", "VBS27_KIST_TYPE")):
            self.set_task(name, task_type)
            payload = self.request_payload("v3c")
            payload.update(task="kis-c", expected_task_name=name, expected_task_type=task_type)
            response = MagicMock(ok=True, status_code=200)
            response.json.return_value = {"submission": "WRONG"}
            with patch("requests.post", return_value=response) as post:
                result = self.client.post("/api/dres/submit", json=payload)
                self.assertEqual(result.status_code, 200, result.text)
                self.assertEqual(post.call_args.kwargs["json"], {"answerSets": [{"answers": [{"mediaItemName": "00007", "start": 12345, "end": 12345}]}]})

    def test_qa_text_only_and_no_verified_frame(self):
        self.set_task("qa-v3c-test", "VBS27_QA_TYPE")
        payload = self.request_payload("v3c")
        payload.update(task="qa", items=[], answer="  blue  ", expected_task_name="qa-v3c-test", expected_task_type="VBS27_QA_TYPE")
        response = MagicMock(ok=True, status_code=200)
        response.json.return_value = {"submission": "CORRECT"}
        for path in ("/api/dres/submit", "/api/godmode/submit"):
            with patch("requests.post", return_value=response) as post, patch.object(godmode, "connect_db") as db:
                result = self.client.post(path, json=payload)
                self.assertEqual(result.status_code, 200, result.text)
                self.assertEqual(result.json()["status"], "correct")
                self.assertNotIn("verified_result", result.json())
                self.assertEqual(post.call_args.kwargs["json"], {"answerSets": [{"answers": [{"text": "blue"}]}]})
                db.assert_not_called()
        with patch("requests.post") as post:
            for update in ({"answer": " "}, {"items": self.request_payload("v3c")["items"]}):
                result = self.client.post("/api/dres/submit", json={**payload, **update})
                self.assertEqual(result.status_code, 400, result.text)
            post.assert_not_called()

    def test_avs_single_candidate_and_distinct_verdicts(self):
        self.set_task("avs-v3c-test", "VBS27_AVS_TYPE")
        payload = self.request_payload("v3c")
        payload.update(task="avs", expected_task_name="avs-v3c-test", expected_task_type="VBS27_AVS_TYPE")
        for submission, http, status in (("WRONG", 200, "wrong"), ("UNDECIDABLE", 200, "undecidable"),
                                          ("INDETERMINATE", 200, "pending"), ("", 202, "pending"),
                                          ("UNKNOWN", 200, "error")):
            response = MagicMock(ok=True, status_code=http)
            response.json.return_value = {"submission": submission}
            with patch("requests.post", return_value=response) as post:
                result = self.client.post("/api/dres/submit", json=payload)
                self.assertEqual(result.json()["status"], status, result.text)
                post.assert_called_once()
        payload["items"] *= 2
        with patch("requests.post") as post:
            self.assertEqual(self.client.post("/api/dres/submit", json=payload).status_code, 400)
            post.assert_not_called()


if __name__ == "__main__":
    unittest.main()
