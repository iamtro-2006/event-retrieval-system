"""Mode/action boundaries and backward decoding must agree with agent schemas."""
import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from pydantic import ValidationError
from src.api.routers import plans
from src.api.schemas.retrieval_steps import RetrievalStep
from src.retrieval.retriever.common.query_parser import parse_explicit_query


class PlanContractTests(unittest.TestCase):
    def test_media_upload_releases_lock_and_discards_bytes_when_stopped(self):
        import io
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from fastapi import UploadFile, HTTPException
        from starlette.datastructures import Headers
        from PIL import Image

        buffer = io.BytesIO()
        Image.new('RGB', (8, 8), 'red').save(buffer, format='JPEG')
        image = UploadFile(file=io.BytesIO(buffer.getvalue()), filename='frame.jpg',
                           headers=Headers({'content-type': 'image/jpeg'}))
        started, release = Event(), Event()
        pending = {'session_id': 'session', 'count': 1, 'ready': Event(),
                   'images': [], 'error': None}
        original = plans.read_uploaded_image

        def copy(upload):
            raw = original(upload)
            started.set()
            if not release.wait(5):
                raise RuntimeError('Test upload was not released')
            return raw

        with patch.dict(plans.MEDIA_REQUESTS, {'upload': pending}, clear=True), \
             patch.object(plans, 'read_uploaded_image', side_effect=copy), \
             patch.object(plans, 'load', return_value={'id': 'session'}), \
             patch.object(plans, 'save'), ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(plans.provide_candidate_images, 'session', 'upload', [image], None)
            try:
                self.assertTrue(started.wait(3))
                acquired = plans.LOCK.acquire(blocking=False)
                if acquired:
                    plans.LOCK.release()
                self.assertTrue(acquired, 'Image IO must not hold the session lock')
                with self.assertRaises(HTTPException) as duplicate:
                    plans.provide_candidate_images('session', 'upload', [image], None)
                self.assertEqual(duplicate.exception.status_code, 409)
                asyncio.run(plans.stop_session('session'))
            finally:
                release.set()
            with self.assertRaises(HTTPException) as stopped:
                future.result(timeout=3)
            self.assertEqual(stopped.exception.status_code, 409)
        image.file.close()
        self.assertEqual(pending['images'], [])
        self.assertTrue(image.file.closed)

    def test_rerank_endpoint_uses_uploaded_bytes_without_image_files(self):
        import io
        from PIL import Image
        from src.retrieval.retriever.reranker.models.image_preparation import candidate_image_provider
        buffer = io.BytesIO()
        Image.new('RGB', (8, 8), 'red').save(buffer, format='JPEG')
        used = []
        def rerank(query, rows):
            for path in candidate_image_provider.get()(rows.to_dict('records')):
                self.assertIsInstance(path, bytes)
                self.assertEqual(path, buffer.getvalue())
                used.append(path)
            return rows.assign(rerank_score=.9, rerank_status='completed')
        metadata = {'video_id': '00001', 'keyframe_id': 3, 'keyframe_path': '/missing/server.jpg'}
        system = SimpleNamespace(reranker=object(), rerank_results=rerank,
            orchestrator=SimpleNamespace(index=SimpleNamespace(metadata_row_for_ocr_hit=lambda *args: metadata)))
        app = FastAPI()
        app.include_router(plans.router)
        payload = {'query': 'car', 'results': [{'video_id': '00001', 'frame_id': 3}]}
        with patch.object(plans, 'get_dataset_resources', return_value=(system, {}, None)), \
             patch.object(plans, '_run_or_503', side_effect=lambda function, **kwargs: function()), \
             patch.dict('sys.modules', {'src.api.routers.search': SimpleNamespace(
                 _records_from_df=lambda frame: frame.to_dict('records'))}), TestClient(app) as client:
            response = client.post('/api/rerank', data={'payload': json.dumps(payload)},
                                   files=[('images', ('frame.jpg', buffer.getvalue(), 'image/jpeg'))])
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()['rerank_status'], 'completed')
            self.assertEqual(client.post('/api/rerank', json=payload).status_code, 422)
            self.assertEqual(client.post('/api/rerank', data={'payload': json.dumps(payload)}).status_code, 422)
        self.assertEqual(metadata['keyframe_path'], '/missing/server.jpg')
        self.assertEqual(used, [buffer.getvalue()])
        self.assertIsNone(candidate_image_provider.get())

    def test_all_modes_have_narrow_schemas_and_valid_examples(self):
        schema = plans.RealTools.specs()[1]['inputSchema']
        branches = {branch['properties']['mode']['const']: branch
                    for branch in schema['$defs']['SearchPlan']['oneOf']}
        examples = [
            dict(mode='semantic', query='person'),
            dict(mode='semantic', visual_queries=['person', 'red shirt'], query_weights=[1, 2]),
            dict(mode='ocr', query='COFFEE', ocr_match='terms'),
            dict(mode='asr', query='hello'), dict(mode='caption', query='car'),
            dict(mode='hierarchical', query='car', source_queries={'asr': ['car']}, ocr_filter='COFFEE'),
            dict(mode='temporal', query='person >> car', duration_limit=20),
            dict(mode='object', object_conditions=[dict(label='car', minimum=2, maximum=2)]),
            dict(mode='similarity', reference_video='00001', reference_frame=1),
            dict(mode='color', color_cells=[dict(row=0, col=0, color='red')]),
            dict(mode='pipeline', direction='bottom_up', steps=[dict(
                id='frames', action='retrieve', source='visual', queries=['car'], limit=4)]),
        ]
        self.assertEqual(set(branches), {item['mode'] for item in examples})
        for example in examples:
            with self.subTest(example=example):
                plans.SearchPlan.model_validate(example)
                branch = branches[example['mode']]
                self.assertFalse(set(example) - set(branch['properties']))
                self.assertTrue(set(branch['required']) <= set(example))
                self.assertFalse(branch['additionalProperties'])
        for branch in branches.values():
            self.assertFalse({'speed', 'show_masks', 'restrict_to_parent', 'ocr_query'} & set(branch['properties']))
        self.assertNotIn('direction', branches['ocr']['properties'])
        self.assertNotIn('ocr_filter', branches['ocr']['properties'])
        self.assertNotIn('query', branches['object']['properties'])
        self.assertNotIn('source_weights', branches['semantic']['properties'])
        self.assertEqual(branches['ocr']['required'], ['mode', 'query'])

    def test_misplaced_or_missing_fields_fail_before_execution(self):
        invalid = [
            *[dict(mode=mode) for mode in ('ocr', 'asr', 'shot', 'caption', 'temporal', 'object', 'similarity', 'color', 'pipeline')],
            dict(mode='ocr', query='text', object_conditions=[dict(label='car')]),
            dict(mode='object', object_query='two cars'),
            dict(mode='object', object_conditions=[dict(label='car', minimum=2, maximum=1)]),
            dict(mode='semantic', query='car', source_queries={'asr': ['car']}),
            dict(mode='semantic', query='car', source_weights={'asr': 1}),
            dict(mode='semantic', query='car', direction='bottom_up'),
            dict(mode='semantic', query='car', ocr_filter='COFFEE'),
            dict(mode='ocr', query='car', query_weights=[1]),
            dict(mode='hierarchical', query='car', source_queries={'asr': ['car']}, source_weights={'caption': 1}),
            dict(mode='similarity', reference_video='00001', reference_frame=0, duration_limit=2),
            dict(mode='color', color_cells=[dict(row=5, col=0, color='red')]),
            dict(mode='semantic', query='car', scope='pool_frames'),
            dict(mode='semantic', query='car', scope='dataset', scope_pool_id='p'),
        ]
        for example in invalid:
            with self.subTest(example=example), self.assertRaises(ValidationError):
                plans.SearchPlan.model_validate(example)

    def test_ocr_alias_decoding_never_changes_conflicting_intent(self):
        for value in [dict(mode='ocr', ocr_query='COFFEE'),
                      dict(mode='ocr', query='COFFEE', ocr_query='COFFEE')]:
            decoded = plans.SearchPlan.model_validate(value)
            self.assertEqual(decoded.query, 'COFFEE')
            self.assertIsNone(decoded.ocr_filter)
            self.assertNotIn('ocr_query', decoded.model_dump())
        decoded = plans.SearchPlan(mode='hierarchical', query='car', ocr_query='COFFEE')
        self.assertEqual(decoded.ocr_filter, 'COFFEE')
        for value in [dict(mode='ocr', query='SHOP', ocr_query='COFFEE'),
                      dict(mode='hierarchical', query='car', ocr_filter='SHOP', ocr_query='COFFEE')]:
            with self.assertRaises(ValidationError):
                plans.SearchPlan.model_validate(value)

    def test_selected_scope_and_lineage_are_distinct(self):
        decoded = plans.ChatRequest(dataset='v3c', message='find', parent_pool_id='p')
        self.assertEqual(decoded.selected_pool_id, 'p')
        self.assertNotIn('parent_pool_id', decoded.model_dump())
        with self.assertRaises(ValidationError):
            plans.ChatRequest(dataset='v3c', message='find', selected_pool_id='p', parent_pool_id='other')
        plan = plans.SearchPlan(query='car', parent_pool_id='p')
        self.assertEqual(plan.scope, 'dataset')
        self.assertIsNone(plan.scope_pool_id)
        self.assertEqual(plans.SearchPlan(query='car', video_ids=['00001']).scope, 'videos')
        self.assertEqual(plans.HierarchicalRequest(dataset='v3c', query='car', ocr_filter='HOTEL').mode, 'hierarchical')
        self.assertEqual(plans.CaptionRequest(dataset='v3c', query='car').mode, 'caption')
        with self.assertRaises(ValidationError):
            plans.HierarchicalRequest(dataset='v3c', query='car', mode='ocr')

    def test_step_schemas_and_misplaced_parameters(self):
        schema = plans.RealTools.specs()[1]['inputSchema']
        branches = {(branch['properties']['action']['const'], branch['properties'].get('source', {}).get('const')): branch
                    for branch in schema['$defs']['RetrievalStep']['oneOf']}
        self.assertEqual(len(branches), 17)
        self.assertNotIn('limit', branches[('filter', 'ocr')]['properties'])
        self.assertNotIn('limit', branches[('rerank', None)]['properties'])
        self.assertNotIn('inputs', branches[('load', None)]['properties'])
        self.assertNotIn('pool_id', branches[('score', 'visual')]['properties'])
        self.assertNotIn('queries', branches[('retrieve', 'object')]['properties'])
        self.assertIn('object_conditions', branches[('retrieve', 'object')]['required'])
        self.assertIn('queries', branches[('filter', 'ocr')]['required'])
        self.assertIn('source_queries', branches[('score', 'context')]['required'])
        invalid = [
            dict(id='s', action='retrieve', source='shot', limit=10),
            dict(id='s', action='retrieve', source='object', limit=10, queries=['car']),
            dict(id='s', action='retrieve', source='context', queries=['car'], limit=10),
            dict(id='s', action='load', inputs=['a'], pool_id='p'),
            dict(id='s', action='filter', inputs=['a'], source='ocr', queries=['a', 'b']),
            dict(id='s', action='filter', inputs=['a'], source='ocr', queries=['a'], limit=3),
            dict(id='s', action='filter', inputs=['a'], source='object', conditions=[]),
            dict(id='s', action='score', inputs=['a'], source='context', queries=['car']),
            dict(id='s', action='score', inputs=['a'], source='visual', source_queries={'shot': ['car']}),
            dict(id='s', action='score', inputs=['a'], source='visual', queries=['car'], temperature=.2),
            dict(id='s', action='score', inputs=['a'], source='visual', queries=['a'], query_weights=[1, 2]),
            dict(id='s', action='fuse', inputs=['a'], weights={'ocr_score': 1}),
            dict(id='s', action='select', inputs=['a']),
            dict(id='s', action='rerank', inputs=['a'], queries=['car'], limit=2),
        ]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValidationError):
                RetrievalStep.model_validate(value)

    def test_object_aliases_color_cells_and_unknown_tool_parameters(self):
        condition = dict(label='car', color='grey', minimum=1)
        step = RetrievalStep(id='f', action='filter', source='object', inputs=['a'], conditions=[condition])
        self.assertEqual(step.object_conditions[0].color, 'gray')
        self.assertNotIn('conditions', step.model_dump())
        with self.assertRaises(ValidationError):
            RetrievalStep(id='f', action='filter', source='object', inputs=['a'],
                          conditions=[condition], object_conditions=[dict(label='person')])
        color = plans.SearchPlan(mode='color', color_cells=[dict(row=0, col=1, color='gray')])
        self.assertEqual(color.color_cells[0].color, 'grey')
        for cell in [dict(col=1, color='red'), dict(row=True, col=1, color='red'),
                     dict(row=0, col=1, colour='red'), dict(row=0, col=1, color='unlisted')]:
            with self.subTest(cell=cell), self.assertRaises(ValidationError):
                plans.SearchPlan(mode='color', color_cells=[cell])
        with self.assertRaises(ValidationError):
            plans.RunNext(limit=10)
        with self.assertRaises(ValidationError):
            plans.PlanBatch(plans=[{'query': 'car'}], scope='videos')
        with self.assertRaises(ValidationError):
            plans.ChatRequest(dataset='v3c', message='find', selected_pool='misspelled')
        fuse = RetrievalStep(id='f', action='fuse', inputs=['a'], weights={'visual_score': 1})
        self.assertEqual(fuse.score_field, 'final_score')


class IncrementalPoolTests(unittest.IsolatedAsyncioTestCase):
    async def test_agent_rerank_requests_client_images_without_server_media(self):
        from src.retrieval.retriever.reranker.models.image_preparation import candidate_image_provider
        import io
        from PIL import Image
        buffer = io.BytesIO()
        Image.new('RGB', (8, 8), 'red').save(buffer, format='JPEG')
        received = []

        async def bridge(*args):
            def request():
                paths = candidate_image_provider.get()([
                    {'video_id': '00001', 'keyframe_id': 3, 'keyframe_path': '/missing/000003.jpg'}])
                received.extend(paths)
                self.assertEqual(paths[0], buffer.getvalue())
            await asyncio.to_thread(request)
            yield {'type': 'delta', 'text': 'Đã rerank ảnh client.'}

        app = FastAPI()
        request = Request({'type': 'http', 'app': app})
        with tempfile.TemporaryDirectory() as temporary, patch.object(plans, 'ROOT', Path(temporary)), \
             patch.object(plans, 'get_dataset_resources', return_value=(SimpleNamespace(), {}, SimpleNamespace())), \
             patch('src.antigravity_bridge.stream_antigravity', bridge):
            response = await plans.chat(plans.ChatRequest(dataset='v3c', message='rerank'), request)
            events = []
            async for line in response.body_iterator:
                event = json.loads(line)
                events.append(event['type'])
                if event['type'] == 'media_request':
                    from fastapi import UploadFile
                    from starlette.datastructures import Headers
                    image = UploadFile(file=io.BytesIO(buffer.getvalue()), filename='frame.jpg',
                                       headers=Headers({'content-type': 'image/jpeg'}))
                    with self.assertRaises(Exception):
                        plans.provide_candidate_images('another-session', event['request_id'], [image], None)
                    await asyncio.to_thread(plans.provide_candidate_images, event['session_id'],
                                            event['request_id'], [image], None)
            self.assertNotIn('error', events)
            self.assertIn('media_request', events)
            self.assertEqual(events[-1], 'done')
            self.assertEqual(received, [buffer.getvalue()])
            self.assertFalse(plans.MEDIA_REQUESTS)

    async def test_first_pool_streams_before_second_plan_or_turn_completion(self):
        gate = asyncio.Event()
        calls = []
        async def bridge(cwd, tools, message, history, model):
            if getattr(tools, "is_answer_only", False):
                yield {"type": "delta", "text": "Đã chạy các cách tìm phù hợp với yêu cầu; kết quả từng cách đã hiển thị."}
                return
            data, _ = tools.execute('register_plans', {'plans': [
                {'label': 'first', 'query': 'car'}, {'label': 'second', 'query': 'door'}]})
            yield {'type': 'plans', **data}
            data, _ = await asyncio.to_thread(tools.execute, 'run_next_plan', {})
            yield {'type': 'pool', **data}
            await gate.wait()
        def execute(plan, *args):
            calls.append(plan.label)
            return [], [{'id': plan.label, 'video_id': 'v', 'frame_id': 1}]
        app = FastAPI()
        request = Request({'type': 'http', 'app': app})
        with tempfile.TemporaryDirectory() as temporary, patch.object(plans, 'ROOT', Path(temporary)), \
             patch.object(plans, 'get_dataset_resources', return_value=(SimpleNamespace(), {}, SimpleNamespace())), \
             patch.object(plans, 'execute', execute), patch('src.antigravity_bridge.stream_antigravity', bridge):
            response = await plans.chat(plans.ChatRequest(dataset='v3c', message='find'), request)
            self.assertEqual(response.headers['x-accel-buffering'], 'no')
            iterator = response.body_iterator
            events = []
            try:
                while True:
                    event = json.loads(await asyncio.wait_for(anext(iterator), 2))
                    events.append(event)
                    if event['type'] == 'pool':
                        break
                self.assertEqual(calls, ['first'])
                self.assertEqual(events[-1]['plan']['label'], 'first')
                self.assertTrue(any(event['type'] == 'plan_status' and event['status'] == 'running' for event in events))
                self.assertFalse(any(event['type'] == 'done' for event in events))
                gate.set()
                async for line in iterator:
                    events.append(json.loads(line))
                self.assertEqual(calls, ['first', 'second'])
                self.assertEqual([event['plan']['label'] for event in events if event['type'] == 'pool'], ['first', 'second'])
                self.assertEqual(events[-1]['type'], 'done')
            finally:
                gate.set()
                await iterator.aclose()


class AgentAnswerTests(unittest.TestCase):
    def test_distinct_assistant_messages_keep_a_paragraph_boundary(self):
        import os, stat, sys
        from src.antigravity_bridge import stream_antigravity

        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / 'fake_agy.py'
            fake.write_text(
                f"#!{sys.executable}\n"
                "import json, sys\n"
                "sys.stdin.readline()\n"
                "print(json.dumps({'event': 'init', 'init': {'model': 'gemini-4-neon-high'}}), flush=True)\n"
                "print(json.dumps({'event': 'step_update', 'step_update': {'step_type': 'agent_response', 'state': 'ACTIVE', 'text_delta': 'Bạn cần cảnh quán cà phê.\\n\\n'}}), flush=True)\n"
                "print(json.dumps({'event': 'step_update', 'step_update': {'step_type': 'agent_response', 'state': 'ACTIVE', 'text_delta': '**Semantic Search**: '}}), flush=True)\n"
                "print(json.dumps({'event': 'step_update', 'step_update': {'step_type': 'agent_response', 'state': 'DONE', 'text_delta': 'query `coffee shop`; 5 kết quả.'}}), flush=True)\n"
                "print(json.dumps({'event': 'result', 'result': {'status': 'SUCCESS', 'response': 'done'}}), flush=True)\n",
                encoding='utf-8',
            )
            fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
            if os.name == 'nt':
                import sys
                wrapper = Path(tmp) / 'fake_agy.cmd'
                wrapper.write_text(f'@"{sys.executable}" -X utf8 "{fake}" %*\n', encoding='utf-8')
                fake = wrapper

            async def collect():
                tools = SimpleNamespace(dataset='v3c', video_ids=None, known_ids=set(), specs=lambda: [])
                with patch.dict(os.environ, {'ANTIGRAVITY_BIN': str(fake)}):
                    return [event async for event in stream_antigravity(Path(tmp), tools, 'find', [], None)]

            output = asyncio.run(collect())
            text = ''.join(event['text'] for event in output if event['type'] == 'delta')
            self.assertEqual(text, 'Bạn cần cảnh quán cà phê.\n\n**Semantic Search**: query `coffee shop`; 5 kết quả.')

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
        tools = plans.SearchAnswerTools(
            source,
            "cầm cốc then uống",
            [
                dict(
                    plan={"mode": "asr", "query": "pick up a cup then drink"},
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
            ("person picks up a cup then drinks", "asr"),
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
            patch("src.antigravity_bridge.stream_antigravity", bridge),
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
                {"plans": [{"mode": "asr", "query": "pick then drink"}]},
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
            patch("src.antigravity_bridge.stream_antigravity", bridge),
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
                        {"mode": "asr", "query": "pick then drink"},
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
            patch("src.antigravity_bridge.stream_antigravity", bridge),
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


if __name__ == '__main__':
    unittest.main()
