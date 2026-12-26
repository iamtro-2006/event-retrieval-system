"""Explicit rerank boundary: no inference during retrieval, preserve the chosen pool."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient
from src.api.routers import plans
from src.retrieval.system import RetrievalSystem


class ExplicitRerankTests(unittest.TestCase):
    def test_facade_does_not_implicitly_rerank(self):
        system = RetrievalSystem.__new__(RetrievalSystem)
        result = pd.DataFrame([dict(video_id="v", keyframe_id=1, score=0.8)])
        system._orchestrator = SimpleNamespace(
            run_search=Mock(return_value=(result, "plan"))
        )
        system.reranker = SimpleNamespace(
            rerank=Mock(side_effect=AssertionError("automatic rerank"))
        )
        system._translate_query = lambda query, *args: query
        system._assert_visual_model_isolation = lambda response, model: response
        self.assertIs(system.search_semantic("red car")[0], result)
        self.assertIs(system.run_search(query="red car")[0], result)
        with patch("src.retrieval.plan_search.search_plan", return_value=result):
            self.assertIs(system.search_plan(None, None, None), result)
        system.reranker.rerank.assert_not_called()

    def client(self, rank):
        app = FastAPI()
        app.include_router(plans.router)
        app.state.s3_media = object()

        def metadata(video, frame):
            if video != "00001" or frame not in ("1", "2"):
                return None
            return dict(
                video_id=video, keyframe_id=int(frame), keyframe_path="server.jpg"
            )

        system = SimpleNamespace(
            reranker=True,
            rerank_results=rank,
            orchestrator=SimpleNamespace(
                index=SimpleNamespace(metadata_row_for_ocr_hit=metadata)
            ),
        )
        return app, system

    def test_button_reranks_every_frame_using_server_paths(self):
        def rank(query, rows):
            self.assertEqual(query, "red car")
            self.assertEqual(rows.keyframe_path.tolist(), ["server.jpg", "server.jpg"])
            return rows.iloc[::-1].assign(
                rerank_score=[0.9, 0.4], rerank_status="completed"
            )

        app, system = self.client(rank)
        with (
            patch.object(
                plans, "get_dataset_resources", return_value=(system, None, None)
            ),
            TestClient(app) as client,
        ):
            response = client.post(
                "/api/rerank",
                data={"payload": json.dumps(dict(
                    dataset="v3c",
                    query="red car",
                    top_k=1,
                    results=[
                        dict(
                            video_id="00001",
                            frame_id=i,
                            image_path="untrusted.jpg",
                            similarity=0.7,
                        )
                        for i in [1, 2]
                    ],
                ))},
            )
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["count"], 2)
            self.assertEqual(
                [r["frame_id"] for r in response.json()["results"]], [2, 1]
            )
            self.assertEqual(response.json()["results"][0]["similarity"], 0.7)

    def test_unknown_duplicate_and_subset_outputs_are_rejected(self):
        app, system = self.client(lambda query, rows: rows.iloc[:1])
        with (
            patch.object(
                plans, "get_dataset_resources", return_value=(system, None, None)
            ),
            TestClient(app) as client,
        ):
            for rows, expected in [
                ([dict(video_id="unknown", frame_id=1)], 422),
                ([dict(video_id="00001", frame_id=1)] * 2, 422),
                ([dict(video_id="00001", frame_id=i) for i in [1, 2]], 502),
            ]:
                response = client.post(
                    "/api/rerank", data={"payload": json.dumps(dict(query="car", results=rows))}
                )
                self.assertEqual(response.status_code, expected, response.text)
