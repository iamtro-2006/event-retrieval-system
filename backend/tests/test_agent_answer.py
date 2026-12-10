"""Intent syntax and final chat answers must agree with completed search plans."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.agent_answer import SearchAnswerTools
from src.api.routers import plans
from src.retrieval.retriever.common.query_parser import parse_explicit_query


class AgentAnswerTests(unittest.TestCase):
    def test_lowercase_then_stays_inside_one_event_and_uppercase_splits(self):
        natural = "person picks up a cup then drinks"
        self.assertEqual(parse_explicit_query(natural), ([[natural]], []))
        self.assertEqual(
            parse_explicit_query("person picks up a cup THEN person drinks"),
            ([["person picks up a cup"], ["person drinks"]], ["THEN"]),
        )

    def test_answer_only_context_keeps_actual_failures_and_has_no_search_tools(self):
        source = SimpleNamespace(
            dataset="v3c", video_ids=["00001"], instructions="Runtime skill"
        )
        tools = SearchAnswerTools(
            source,
            "cầm cốc then uống",
            [
                dict(
                    plan={"mode": "shot", "query": "pick up a cup then drink"},
                    status="completed",
                    results=[{"keyframe_path": "private", "raw": "large"}],
                ),
                dict(
                    plan={"mode": "temporal", "query": "pick THEN drink"},
                    status="failed",
                    error="source unavailable",
                    results=[],
                ),
            ],
        )
        self.assertEqual(tools.specs(), [])
        self.assertEqual([item["count"] for item in tools.context["outcomes"]], [1, 0])
        self.assertEqual(tools.context["outcomes"][1]["status"], "failed")
        self.assertNotIn("private", tools.prompt())
        with self.assertRaises(ValueError):
            tools.execute("register_plans", {})

    def test_final_explanation_is_after_host_queue_and_preserved_for_followup(self):
        requests = [
            ("person picks up a cup then drinks", "shot"),
            ("person picks up a cup THEN person drinks", "temporal"),
        ]
        summaries, histories, executed = [], [], []
        explanation = "Bạn muốn diễn tiến cầm cốc rồi uống. Tôi tìm theo shot để giữ diễn tiến trong một đoạn; đã có 1 ứng viên."

        async def bridge(cwd, tools, message, history, model):
            if getattr(tools, "is_answer_only", False):
                summaries.append(tools.context)
                self.assertTrue(
                    all(
                        item["status"] == "completed"
                        for item in tools.context["outcomes"]
                    )
                )
                yield {"type": "delta", "text": explanation}
                return
            histories.append(list(history))
            query, mode = requests[len(histories) - 1]
            data, _ = tools.execute(
                "register_plans", {"plans": [{"query": query, "mode": mode}]}
            )
            yield {"type": "plans", **data}
            yield {"type": "delta", "text": "Premature generic answer"}

        def execute(plan, *args):
            executed.append((plan.query, plan.mode))
            return [], [{"id": "00001_1", "video_id": "00001", "frame_id": 1}]

        app = FastAPI()
        app.include_router(plans.router)
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(plans, "ROOT", Path(temporary)),
            patch.object(
                plans,
                "get_dataset_resources",
                return_value=(SimpleNamespace(), {}, SimpleNamespace()),
            ),
            patch.object(plans, "execute", execute),
            patch("src.mock_codex.stream_codex", bridge),
            TestClient(app) as client,
        ):
            identifier = None
            for request, mode in requests:
                response = client.post(
                    "/api/agent/chat",
                    json={
                        "dataset": "v3c",
                        "message": request,
                        **({"session_id": identifier} if identifier else {}),
                    },
                )
                events = [json.loads(line) for line in response.text.splitlines()]
                self.assertFalse(
                    [event for event in events if event["type"] == "error"], events
                )
                identifier = events[0]["session_id"]
                replacement = next(
                    i for i, event in enumerate(events) if event.get("replace")
                )
                pool = next(
                    i for i, event in enumerate(events) if event["type"] == "pool"
                )
                self.assertGreater(replacement, pool)
                self.assertEqual(events[replacement]["text"], explanation)
                self.assertEqual(summaries[-1]["outcomes"][0]["plan"]["query"], request)
                self.assertEqual(summaries[-1]["outcomes"][0]["plan"]["mode"], mode)
            saved = client.get(f"/api/agent/sessions/{identifier}").json()
            self.assertEqual(
                saved["history"][-1], {"role": "assistant", "text": explanation}
            )
            self.assertEqual(histories[1][-1]["text"], explanation)
        self.assertEqual(executed, requests)

    def test_agent_completed_search_keeps_its_own_answer_without_an_extra_turn(self):
        calls = []

        async def bridge(cwd, tools, message, history, model):
            calls.append(tools)
            data, _ = tools.execute(
                "register_plans",
                {"plans": [{"mode": "shot", "query": "pick then drink"}]},
            )
            yield {"type": "plans", **data}
            data, _ = tools.execute("run_next_plan", {})
            yield {"type": "pool", **data}
            yield {
                "type": "delta",
                "text": "Bạn cần diễn tiến trong một đoạn. Tôi tìm theo shot; chưa có ứng viên phù hợp.",
            }

        app = FastAPI()
        app.include_router(plans.router)
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(plans, "ROOT", Path(temporary)),
            patch.object(
                plans,
                "get_dataset_resources",
                return_value=(SimpleNamespace(), {}, SimpleNamespace()),
            ),
            patch.object(plans, "execute", return_value=([], [])),
            patch("src.mock_codex.stream_codex", bridge),
            TestClient(app) as client,
        ):
            response = client.post(
                "/api/agent/chat", json={"dataset": "v3c", "message": "pick then drink"}
            )
            events = [json.loads(line) for line in response.text.splitlines()]
            self.assertFalse(
                [event for event in events if event["type"] == "error"], events
            )
            self.assertFalse(any(event.get("replace") for event in events))
        self.assertEqual(len(calls), 1)

    def test_final_explanation_receives_failed_plans_without_losing_completed_pools(
        self,
    ):
        async def bridge(cwd, tools, message, history, model):
            if getattr(tools, "is_answer_only", False):
                outcomes = tools.context["outcomes"]
                self.assertEqual(
                    [item["status"] for item in outcomes], ["completed", "failed"]
                )
                self.assertEqual([item["count"] for item in outcomes], [1, 0])
                self.assertIn("unavailable", outcomes[1]["error"])
                yield {
                    "type": "delta",
                    "text": "Bạn cần chuỗi sự kiện. Tìm shot có 1 ứng viên; tìm chuỗi keyframe chưa chạy được vì nguồn chưa sẵn sàng.",
                }
                return
            data, _ = tools.execute(
                "register_plans",
                {
                    "plans": [
                        {"mode": "shot", "query": "pick then drink"},
                        {"mode": "temporal", "query": "pick THEN drink"},
                    ]
                },
            )
            yield {"type": "plans", **data}

        app = FastAPI()
        app.include_router(plans.router)
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(plans, "ROOT", Path(temporary)),
            patch.object(
                plans,
                "get_dataset_resources",
                return_value=(SimpleNamespace(), {}, SimpleNamespace()),
            ),
            patch.object(
                plans,
                "execute",
                side_effect=[
                    ([], [{"id": "00001_1"}]),
                    RuntimeError("source unavailable"),
                ],
            ),
            patch("src.mock_codex.stream_codex", bridge),
            TestClient(app) as client,
        ):
            response = client.post(
                "/api/agent/chat", json={"dataset": "v3c", "message": "pick THEN drink"}
            )
            events = [json.loads(line) for line in response.text.splitlines()]
            self.assertFalse(
                [event for event in events if event["type"] == "error"], events
            )
            self.assertEqual(
                [event["status"] for event in events if event["type"] == "pool"],
                ["completed", "failed"],
            )
            self.assertTrue(any(event.get("replace") for event in events))


if __name__ == "__main__":
    unittest.main()
