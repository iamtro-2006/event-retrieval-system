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
            self.assertEqual([s["name"] for s in tools.active_specs()], ["search"])
            self.assertNotIn("base64", json.dumps(history))
            args = {"plans": [dict(query="car"), dict(mode="asr", query="driving")]}
            result = await tools.dispatch("search", args, None)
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

        async def reviewer(root, tools, *args):
            self.assertEqual(len(tools.input_images), 3)
            yield {"type": "delta", "text": "Candidate #72"}

        rows = [dict(video_id="LHE01", frame_id=i) for i in range(72)]
        session = dict(id="test", dataset="lhe", video_ids=None, plans=[
            dict(id="p", status="completed", results=rows)])
        tools = plans.RealTools(session, None, None, [])
        tools.media = SimpleNamespace(batches=batches)
        tools.goal, tools.reasoning_effort = "red", "low"
        events = []
        tools.progress_sink = events.append
        with patch("src.antigravity_bridge.stream_antigravity", reviewer):
            def review(pages):
                return asyncio.run(tools.review("overview", dict(pool_id="p", pages=pages), "test"))
            for invalid in ([1, 1], [4], [0]):
                with self.assertRaises(ValueError):
                    review(invalid)
            result = review([1, 2, 3])
            self.assertEqual(result["frames"][72]["keyframe_id"], 71)
            self.assertEqual(result["count"], 72)
            self.assertIn("72", events[0]["message"])
            with self.assertRaises(ValueError):
                review([1])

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


if __name__ == '__main__':
    unittest.main()
