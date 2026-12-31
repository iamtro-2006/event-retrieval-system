import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.api.routers import plans


class SearchPlanTests(unittest.TestCase):
    def test_agent_plan_title(self):
        plan = dict(name="Semantic Search · Standing man in red shirt talking",
                    mode="semantic", scope="dataset", visual_queries=[
                        "A man wearing a red shirt standing and talking to someone, in a conversation"])
        parsed = plans.PlanBatch(plans=[plan]).plans[0]
        self.assertEqual(parsed.label, plan["name"])
        self.assertNotIn("name", parsed.model_dump())
        for extra in (dict(label="other"), dict(unknown=True)):
            with self.assertRaises(ValidationError):
                plans.PlanBatch(plans=[{**plan, **extra}])

    def test_fast_parallel_search_and_restored_references(self):
        import base64
        import io
        import threading
        from PIL import Image

        buffer = io.BytesIO()
        Image.new("RGB", (24, 12), "blue").save(buffer, format="PNG")
        image = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        gate = threading.Barrier(2, timeout=3)
        def execute(plan, *args):
            gate.wait()
            return [], [dict(video_id="00001", frame_id=0)]

        async def bridge(cwd, tools, message, history, model):
            self.assertEqual([s["name"] for s in tools.active_specs()], ["search", "view_attached_images"])
            self.assertNotIn("base64", json.dumps(history))
            args = {"plans": [
                dict(query="car"),
                dict(mode="pipeline", direction="top_down", steps=[
                    dict(id="speech", action="retrieve", source="asr", queries=["driving"], limit=10),
                    dict(id="frames", action="map", inputs=["speech"]),
                    dict(id="selected", action="select", inputs=["frames"], limit=5),
                ]),
            ]}
            import asyncio
            result, duplicate = await asyncio.gather(
                tools.dispatch("search", args, None), tools.dispatch("search", args, None),
                return_exceptions=True)
            self.assertIsInstance(duplicate, ValueError)
            self.assertEqual(tools.session["selected_pool_id"], result["pools"][0]["pool_id"])
            self.assertEqual(result["count"], 2)
            self.assertNotIn("results", result["pools"][0])
            with self.assertRaises(ValueError):
                await tools.dispatch("search", args, None)
            yield {"type": "delta", "text": "Done"}

        app = FastAPI()
        app.include_router(plans.router)
        app.state.plan_executor = execute
        index = SimpleNamespace(metadata_row_for_ocr_hit=lambda *args: {})
        system = SimpleNamespace(orchestrator=SimpleNamespace(index=index))
        app.state.plan_resources = lambda ds: (system, {}, None)
        with tempfile.TemporaryDirectory() as tmp, patch.object(plans, "ROOT", Path(tmp)), patch(
                "src.antigravity_bridge.stream_antigravity", bridge), TestClient(app) as client:
            reply = client.post("/api/agent/chat", json=dict(dataset="v3c", message="find", images=[image],
                                context_frame_ids=["00001_0"], context_frame_images=[image]))
            events = [json.loads(line) for line in reply.text.splitlines()]
            self.assertEqual(sum(e["type"] == "pool" for e in events), 2, events)
            url = "/api/agent/sessions/" + events[0]["session_id"]
            saved = client.get(url).json()
            self.assertEqual(len(saved["history"][0]["references"]), 2)
            self.assertTrue(saved["history"][0]["references"][0].startswith("data:image/jpeg;base64,"))
            self.assertNotIn("image_paths", saved["plans"][0])

    def test_deep_sheet_uses_pool_ranks_and_enforces_scope(self):
        import io
        import base64
        from PIL import Image
        def batches(dataset, rows):
            buffer = io.BytesIO()
            Image.new("RGB", (12, 8), "red").save(buffer, format="PNG")
            yield [1, 0], [buffer.getvalue()] * 2
        session = dict(id="test", dataset="lhe", video_ids=["LHE01"], plans=[
            dict(id="p", status="completed", results=[dict(video_id="LHE01", frame_id=i) for i in range(33)])])
        tools = plans.RealTools(session, None, None, [])
        tools.deep = True
        tools.media = SimpleNamespace(batches=batches)
        image, frames = tools.contact_sheet({"pool_id": "p", "ranks": [33, 4]}, True)
        self.assertEqual(frames[33]["keyframe_id"], 32)
        self.assertEqual(Image.open(io.BytesIO(base64.b64decode(image.split(",")[1]))).size, (1152, 324))
        with self.assertRaises(ValueError):
            tools.contact_sheet({"pool_id": "p", "ranks": [0]}, True)
        tools.video_ids = ["LHE03"]
        with self.assertRaises(ValueError):
            tools.contact_sheet({"pool_id": "p"}, False)

    def test_deep_multi_grid_review(self):
        import asyncio
        import io
        from PIL import Image

        def batches(dataset, rows):
            buf = io.BytesIO()
            Image.new("RGB", (16, 9)).save(buf, format="PNG")
            yield list(range(len(rows))), [buf.getvalue()] * len(rows)

        rows_a = [dict(video_id="LHE01", frame_id=i) for i in range(72)]
        rows_b = [dict(video_id="LHE02", frame_id=i) for i in range(72)]
        rows_c = [dict(video_id="LHE03", frame_id=i) for i in range(10)]
        session = dict(id="test", dataset="lhe", video_ids=None, plans=[
            dict(id="p", status="completed", results=rows_a),
            dict(id="p2", status="completed", results=rows_b),
            dict(id="p3", status="completed", results=rows_c),
        ])
        tools = plans.RealTools(session, None, None, [])
        tools.media = SimpleNamespace(batches=batches)
        tools.goal, tools.reasoning_effort = "red", "low"
        events = []
        tools.progress_sink = events.append
        def review(pool_id, pages):
            return asyncio.run(tools.review("overview", dict(pool_id=pool_id, pages=pages), "test"))
        for invalid in ([1, 1], [4], [0]):
            with self.assertRaises(ValueError):
                review("p", invalid)
        result = review("p", [1, 2, 3])
        self.assertEqual(result["frames"][72]["keyframe_id"], 71)
        self.assertEqual(result["count"], 72)
        self.assertEqual(result["sheet_count"], 3)
        self.assertEqual(len(result["_images"]), 3)
        self.assertIn("72", events[0]["message"])
        with self.assertRaisesRegex(ValueError, "already reviewed"):
            review("p", [1])
        # Second pool uses 3 more sheets (6/8); third pool uses 1 (7/8); 8th succeeds, 9th fails
        result2 = review("p2", [1, 2, 3])
        self.assertEqual(result2["sheet_count"], 3)
        result3 = review("p3", [1])
        self.assertEqual(result3["sheet_count"], 1)
        rows_d = [dict(video_id="LHE04", frame_id=i) for i in range(60)]
        session["plans"].append(dict(id="p4", status="completed", results=rows_d))
        result4 = review("p4", [1])
        self.assertEqual(result4["sheet_count"], 1)
        with self.assertRaisesRegex(ValueError, "At most 8 overview grids per turn"):
            review("p4", [2])

    def test_deep_selection_survives_analysis_and_next_turn(self):
        from src.retrieval.search_scope import pool_frame_keys
        def execute(plan, *args):
            ids = [1, 2] if plan.query == "first" else [2, 3]
            return ([dict(video_id="00001", keyframe_id=i) for i in ids],
                    [dict(video_id="00001", frame_id=i) for i in ids])

        async def bridge(cwd, tools, message, history, model):
            self.assertIn("shortlist", [s["name"] for s in tools.active_specs()])
            if "first turn" in message:
                response = await tools.dispatch("search", {"plans": [
                    dict(query="first"), dict(query="second")]}, None)
                a, b = [pool["pool_id"] for pool in response["pools"]]
                with self.assertRaisesRegex(ValueError, "empty_reason=unrelated"):
                    await tools.dispatch("shortlist", {"picks": [], "replace": True}, None)
                for pid, ranks in [(a, [2]), (b, [1, 2])]:
                    result = await tools.dispatch("shortlist", {"picks": [
                        dict(pool_id=pid, ranks=ranks)]}, None)
                self.assertEqual(result["count"], 2)
            elif message.startswith("refine"):
                pid = tools.session["selected_pool_id"]
                await tools.dispatch("shortlist", {"replace": True, "picks": [
                    dict(pool_id=pid, ranks=[2])]}, None)
            yield {"type": "delta", "text": "Done"}

        app = FastAPI()
        app.include_router(plans.router)
        app.state.plan_executor = execute
        app.state.s3_media = object()
        app.state.plan_resources = lambda ds: (SimpleNamespace(), {}, None)
        with tempfile.TemporaryDirectory() as tmp, patch.object(plans, "ROOT", Path(tmp)), patch(
                "src.antigravity_bridge.stream_antigravity", bridge), TestClient(app) as client:
            def send(message, **kwargs):
                reply = client.post("/api/agent/chat", json=dict(dataset="v3c", depth="deep",
                                    message=message, **kwargs))
                events = [json.loads(line) for line in reply.text.splitlines()]
                self.assertFalse(any(e["type"] == "error" for e in events), events)
                return events
            events = send("first turn")
            final = next(e for e in events if e.get("final"))
            self.assertEqual([r["frame_id"] for r in final["results"]], [2, 3])
            followup = dict(session_id=events[0]["session_id"], selected_pool_id=final["id"])
            self.assertFalse(any(e.get("final") for e in send("analyze", **followup)))
            newer = next(e for e in send("refine", **followup) if e.get("final"))
            self.assertEqual([r["frame_id"] for r in newer["results"]], [3])
            saved = plans.load(events[0]["session_id"])
            self.assertEqual(saved["history"][-1]["finalPoolId"], newer["id"])
            self.assertNotIn("finalPoolId", saved["history"][-3])
            self.assertEqual(pool_frame_keys(plans.completed_pool(saved, final["id"])),
                             {("00001", 2), ("00001", 3)})

    def test_potential_orders_across_branches_before_limit(self):
        session = dict(id="test", dataset="v3c", video_ids=None, plans=[])
        tools = plans.RealTools(session, None, None, [])
        tools.top_k_limit = 4
        for pid, ids in [("a", [1, 2, 3]), ("b", [2, 4, 5])]:
            rows = [dict(video_id="00004", frame_id=i, keyframe_id=i) for i in ids]
            session["plans"].append(dict(id=pid, status="completed", results=rows, records=rows))
        tools.keep_candidates(dict(picks=[dict(pool_id="a", ranks=[1, 2, 3], potential="weak")]))
        result = tools.keep_candidates(dict(picks=[dict(pool_id="b", ranks=[3, 2]),
                                                   dict(pool_id="b", ranks=[1], potential="strong")]))
        self.assertEqual([r["frame"] for r in result["final_order"]], [2, 5, 4, 1])
        self.assertEqual(result["final_order"][-1]["potential"], "weak")

    def test_final_picks_project_only_reviewed_frames(self):
        session = dict(id="test", dataset="v3c", video_ids=None, plans=[])
        frame = dict(video_id="00004", frame_id=23, keyframe_id=23, timestamp=56)
        system = SimpleNamespace(mock=True, rows={("00004", 23): frame})
        tools = plans.RealTools(session, system, None, [])
        tools.deep, tools.goal = True, "car"
        shot = dict(frame, matched_sequence=[frame, dict(frame, frame_id=25, keyframe_id=25)],
                    segment_id="s", playback_start=42)
        for pid, row in [("shot", shot), ("semantic", frame)]:
            session["plans"].append(dict(id=pid, status="completed", records=[row], results=[row]))
        self.assertIsNone(tools.publish_selection())
        self.assertEqual(len(session["plans"]), 2)
        result = tools.keep_candidates(dict(picks=[dict(pool_id=p, ranks=[1]) for p in ("shot", "semantic")]))
        self.assertEqual(result["count"], 1)
        final = tools.publish_selection()
        self.assertEqual(final["results"][0]["timestamp"], 56)
        self.assertEqual(final["results"][0]["search_mode"], "final_picks")
        self.assertNotIn("matched_sequence", final["results"][0])
        self.assertNotIn("playback_start", final["results"][0])
        self.assertEqual(len(shot["matched_sequence"]), 2)
        from src.retrieval.search_scope import pool_frame_keys
        self.assertEqual(pool_frame_keys(session["plans"][-1]), {("00004", 23)})

    def test_surrounding_is_ordered_per_video_and_uses_actual_neighbors(self):
        import pandas as pd
        from src.mock_tools import MockCatalog
        videos = {"00004": [11, 23, 24, 25, 29], "00002": [54, 80]}
        rows = [dict(id=f"{v}_{f}", video_id=v, frame_id=f, keyframe_id=f) for v in videos for f in videos[v]]
        session = dict(id="test", dataset="v3c", video_ids=None, plans=[
            dict(id="p", status="completed", results=[rows[i] for i in (1, 3, 5)])])
        index = SimpleNamespace(metadata=pd.DataFrame(rows), _rows_by_video={
            v: [i for i, r in enumerate(rows) if r["video_id"] == v] for v in videos})
        catalog = MockCatalog(Path("."))
        catalog.by_video = {("v3c", v): [r for r in rows if r["video_id"] == v] for v in videos}
        for system in (SimpleNamespace(mock=True, catalog=catalog),
                       SimpleNamespace(orchestrator=SimpleNamespace(index=index))):
            tools = plans.RealTools(session, system, None, [])
            request = plans.Surrounding(pool_id="p", ranks=[1, 2, 3], radius=1)
            found = tools.neighbors(request)
            self.assertEqual([r["keyframe_id"] for r in found], [54, 80, 11, 23, 24, 25, 29])
            self.assertEqual([r.get("center_rank") for r in found], [3, None, None, 1, None, 2, None])
            tools.frame_references = [dict(reference_video="00002", reference_frame=54)]
            self.assertEqual(len(tools.neighbors(plans.Surrounding(ranks=[1]))), 2)
            tools.video_ids = ["00004"]
            with self.assertRaises(ValueError):
                tools.neighbors(request)

    def test_strict_constraint_validation(self):
        with self.assertRaises(ValidationError):
            plans.SearchPlan(query='q', source_queries={'ocr':['x']})
        with self.assertRaises(ValidationError):
            plans.SearchPlan(query='q', source_queries={'asr':['a','b']}, source_query_weights={'asr':[1]})
        with self.assertRaises(ValidationError):
            plans.SearchPlan(query='q', restrict_to_parent=True)

    def test_sequential_pools_persist_and_feedback_does_not_replace_parent(self):
        async def bridge(cwd, tools, message, history, model):
            if getattr(tools, "is_answer_only", False):
                yield {"type": "delta", "text": "Đã chạy các cách tìm phù hợp với yêu cầu; kết quả từng cách đã hiển thị."}
                return
            data, _ = tools.execute('register_plans', {'plans':[
                {'label':'first','query':'first','mode':'caption'},
                {'label':'second','query':'second','mode':'asr'}]})
            yield {'type':'plans', 'plans':data['plans']}
            # Producer must finish remaining queued plans even if Codex ends here.
            data, _ = tools.execute('run_next_plan', {})
            yield {'type':'pool', **data}

        calls = []
        def execute(plan, *args):
            calls.append(plan.query)
            return [{'video_id':'v','keyframe_id':'1'}], [{'id':'v_1','video_id':'v','frame_id':1}]

        app = FastAPI()
        app.include_router(plans.router)
        with tempfile.TemporaryDirectory() as tmp, patch.object(plans,'ROOT',Path(tmp)), \
             patch.object(plans,'execute',execute), \
             patch.object(plans,'get_dataset_resources',return_value=(SimpleNamespace(),{},SimpleNamespace())), \
             patch('src.antigravity_bridge.stream_antigravity',bridge), TestClient(app) as client:
            response = client.post('/api/agent/chat',json={'dataset':'v3c','message':'find'})
            self.assertEqual(response.status_code,200)
            events = [json.loads(line) for line in response.text.splitlines()]
            identifier = events[0]['session_id']
            pools = [e for e in events if e['type']=='pool']
            self.assertEqual(len(pools),2)
            self.assertEqual(calls,['first','second'])
            original_id = pools[0]['id']
            response = client.post('/api/agent/chat',json={'dataset':'v3c','message':'refine',
                'session_id':identifier,'parent_pool_id':original_id})
            self.assertEqual(response.status_code,200)
            saved = client.get(f'/api/agent/sessions/{identifier}').json()
            self.assertEqual(len(saved['plans']),4)
            self.assertEqual(saved['plans'][0]['id'],original_id)
            # Selecting a pool does not attach it to independent plans emitted
            # by the bridge. Branch lineage must be explicitly requested.
            self.assertIsNone(saved['plans'][2]['plan']['parent_pool_id'])
            self.assertEqual(client.post('/api/agent/chat',json={'dataset':'lhe','message':'q',
                'session_id':identifier}).status_code,409)

    def test_failed_strategy_does_not_block_later_pool(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(plans,'ROOT',Path(tmp)):
            session = {'id':'test','dataset':'v3c','video_ids':[], 'plans':[], 'history':[]}
            plans.save(session)
            tools = plans.RealTools(session,SimpleNamespace(),SimpleNamespace(),[])
            tools.execute('register_plans',{'plans':[{'query':'bad'},{'query':'good'}]})
            with patch.object(plans,'execute',side_effect=[RuntimeError('missing source'),([],[])]):
                first, _ = tools.execute('run_next_plan',{})
                second, _ = tools.execute('run_next_plan',{})
            self.assertEqual(first['status'],'failed')
            self.assertEqual(second['status'],'completed')
            from src.retrieval.execution_progress import observer
            self.assertIsNone(observer.get())

    def test_deep_search_preview_returns_page1_sheets(self):
        import asyncio
        import io
        from PIL import Image

        def batches(dataset, rows):
            buf = io.BytesIO()
            Image.new("RGB", (16, 9), "blue").save(buf, format="PNG")
            yield list(range(len(rows))), [buf.getvalue()] * len(rows)

        def execute(plan, *args):
            return ([dict(video_id="00001", keyframe_id=i) for i in range(1, 5)],
                    [dict(video_id="00001", frame_id=i) for i in range(1, 5)])

        with tempfile.TemporaryDirectory() as tmp, patch.object(plans, "ROOT", Path(tmp)):
            session = dict(id="prev", dataset="v3c", video_ids=None, plans=[], history=[])
            plans.save(session)
            tools = plans.RealTools(session, SimpleNamespace(), SimpleNamespace(), [], executor=execute)
            tools.deep = True
            tools.media = SimpleNamespace(batches=batches)
            tools.goal = "blue"
            result = asyncio.run(tools.search_batch({
                "plans": [{"label": "A", "query": "a"}, {"label": "B", "query": "b"}],
                "preview": True,
            }))
            self.assertEqual(len(result["_images"]), 2)
            self.assertEqual(len(result["preview_sheets"]), 2)
            self.assertEqual(result["preview_sheets"][0]["page"], 1)
            self.assertEqual(result["preview_sheets"][0]["count"], 4)
            self.assertIn("frames", result["preview_sheets"][0])
            self.assertEqual(result["preview_sheets"][0]["frames"][1]["video_id"], "00001")
            # Page 1 of the previewed pool is already marked reviewed
            first_pool_id = result["pools"][0]["pool_id"]
            with self.assertRaisesRegex(ValueError, "already reviewed"):
                asyncio.run(tools.review("overview", {"pool_id": first_pool_id, "pages": [1]}, "test"))

    def test_deep_allows_five_plans_and_rejects_sixth(self):
        import asyncio
        import tempfile
        from unittest.mock import patch

        def execute(plan, *args):
            return ([dict(video_id="00001", keyframe_id=1)], [dict(video_id="00001", frame_id=1)])

        with tempfile.TemporaryDirectory() as tmp, patch.object(plans, "ROOT", Path(tmp)):
            session = dict(id="budget5", dataset="v3c", video_ids=None, plans=[], history=[])
            plans.save(session)
            tools = plans.RealTools(session, SimpleNamespace(), SimpleNamespace(), [], executor=execute)
            tools.deep = True
            r1 = asyncio.run(tools.search_batch({"plans": [{"label": "P1", "query": "a"}, {"label": "P2", "query": "b"}]}))
            self.assertEqual(len(r1["pools"]), 2)
            r2 = asyncio.run(tools.search_batch({"plans": [{"label": "P3", "query": "c"}, {"label": "P4", "query": "d"}, {"label": "P5", "query": "e"}]}))
            self.assertEqual(len(r2["pools"]), 3)
            with self.assertRaisesRegex(ValueError, "At most 5 plans per user request"):
                asyncio.run(tools.search_batch({"plans": [{"label": "P6", "query": "f"}]}))

            fast_session = dict(id="fast3", dataset="v3c", video_ids=None, plans=[], history=[])
            plans.save(fast_session)
            fast_tools = plans.RealTools(fast_session, SimpleNamespace(), SimpleNamespace(), [], executor=execute)
            fast_tools.deep = False
            with self.assertRaisesRegex(ValueError, "At most 3 plans per user request"):
                asyncio.run(fast_tools.search_batch({"plans": [
                    {"label": "F1", "query": "a"},
                    {"label": "F2", "query": "b"},
                    {"label": "F3", "query": "c"},
                    {"label": "F4", "query": "d"},
                ]}))

    def test_overview_multi_pool_targets(self):
        import asyncio
        import io
        from PIL import Image

        def batches(dataset, rows):
            buf = io.BytesIO()
            Image.new("RGB", (16, 9), "green").save(buf, format="PNG")
            yield list(range(len(rows))), [buf.getvalue()] * len(rows)

        rows_a = [dict(video_id="LHE01", frame_id=i) for i in range(40)]
        rows_b = [dict(video_id="LHE02", frame_id=i) for i in range(10)]
        session = dict(id="multi", dataset="lhe", video_ids=None, plans=[
            dict(id="pa", status="completed", results=rows_a),
            dict(id="pb", status="completed", results=rows_b),
        ])
        tools = plans.RealTools(session, None, None, [])
        tools.media = SimpleNamespace(batches=batches)
        tools.goal = "green"
        result = asyncio.run(tools.review("overview", {
            "targets": [{"pool_id": "pa", "pages": [1, 2]}, {"pool_id": "pb", "pages": [1]}]
        }, "test"))
        self.assertEqual(len(result["_images"]), 3)
        self.assertEqual(len(result["sheets"]), 3)
        self.assertEqual([s["pool_id"] for s in result["sheets"]], ["pa", "pa", "pb"])
        self.assertEqual([s["ranks"] for s in result["sheets"]], [[1, 30], [31, 40], [1, 10]])
        with self.assertRaises(ValueError):
            plans.Overview(targets=[{"pool_id": "pa", "pages": [1, 2, 3]}, {"pool_id": "pb", "pages": [1]}])

    def test_stop_session_cancels_running_task(self):
        import asyncio

        async def run_check():
            with tempfile.TemporaryDirectory() as tmp, patch.object(plans, "ROOT", Path(tmp)):
                session = {"id": "stop-me", "dataset": "v3c", "video_ids": None, "plans": [], "history": []}
                plans.save(session)
                cancelled = False
                async def long_running():
                    nonlocal cancelled
                    try:
                        await asyncio.sleep(30)
                    except asyncio.CancelledError:
                        cancelled = True
                        raise
                task = asyncio.create_task(long_running())
                plans.TASKS["stop-me"] = task
                await asyncio.sleep(0)
                try:
                    resp = await plans.stop_session("stop-me")
                    self.assertTrue(resp["stopping"])
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                    self.assertTrue(cancelled)
                finally:
                    plans.TASKS.pop("stop-me", None)

        asyncio.run(run_check())


if __name__ == '__main__':
    unittest.main()
