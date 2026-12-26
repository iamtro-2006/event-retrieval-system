"""Contract tests: production planner + synthetic sources, no Codex/GPU calls."""
import json
import base64
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

import mock_server
from src.api.routers import plans


class MockPlanTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        for video in ('00001', '00002'):
            folder = self.root / 'keyframes/V3C' / video
            folder.mkdir(parents=True)
            for frame in range(8):
                Image.new('RGB', (24, 16), 'blue').save(folder / f'{frame:06d}.jpg')
        self.patches = [patch.dict('os.environ', MOCK_VIDEO_IDS='', MOCK_DATASETS='v3c'),
                        patch.object(mock_server, 'S3_MODE', False),
                        patch.object(mock_server, 'DATA_ROOT', self.root),
                        patch.object(plans, 'ROOT', self.root / 'state')]
        for item in self.patches:
            item.start()
        self.client = TestClient(mock_server.app).__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        for item in reversed(self.patches):
            item.stop()
        self.temporary.cleanup()

    def test_standalone_asr_preserves_segment_frames_and_scope(self):
        response = self.client.post('/api/search/plan', json={
            'dataset': 'v3c', 'mode': 'asr', 'query': 'car', 'top_k': 2,
            'scope': 'videos', 'video_ids': ['00002']})
        self.assertEqual(response.status_code, 200, response.text)
        rows = response.json()['results']
        self.assertGreaterEqual(len(rows), 1)
        for row in rows:
            self.assertEqual(row['search_mode'], 'asr')
            self.assertEqual(row['video_id'], '00002')
            self.assertGreaterEqual(len(row['matched_sequence']), 1)
            self.assertEqual(row['playback_start'], row['temporal_start_time'])
            self.assertTrue(all(frame['video_id'] == '00002' for frame in row['matched_sequence']))

    def test_temporal_order_scope_and_duration(self):
        payload = dict(dataset='v3c', mode='temporal', query='exit THEN enter THEN pay',
                       top_k=3, scope='videos', video_ids=['00002'])
        response = self.client.post('/api/search/plan', json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        rows = response.json()['results']
        self.assertEqual(len(rows), 3)
        for row in rows:
            frames = row['matched_sequence']
            self.assertEqual([f['sub_query'] for f in frames], ['exit', 'enter', 'pay'])
            self.assertEqual({f['video_id'] for f in frames}, {'00002'})
            times = [f['timestamp_sec'] for f in frames]
            self.assertEqual(times, sorted(set(times)))
        limited = self.client.post('/api/search/plan', json=dict(payload, duration_limit=0.001))
        self.assertEqual(limited.json()['results'], [])

    def test_temporal_image_reference_respects_outer_scope(self):
        from src.mock_plans import execute_mock_plan
        system, _, paths = self.client.app.state.plan_resources('v3c')
        image = self.root / 'keyframes/V3C/00001/000000.jpg'
        plan = plans.SearchPlan(mode='temporal', query='bike THEN stop', image_event_indices=[1])
        _, results = execute_mock_plan(plan, system, paths, ['00002'], image_paths=[image])
        self.assertTrue(results)
        self.assertEqual({r['video_id'] for r in results}, {'00002'})
        plan.image_event_indices = [2]
        with self.assertRaisesRegex(ValueError, 'image_event_indices'):
            execute_mock_plan(plan, system, paths, ['00002'], image_paths=[image])

    def test_latest_tools_and_shared_step_executor(self):
        tools = self.client.get('/api/agent/tools').json()['tools']
        self.assertEqual([tool['name'] for tool in tools], ['overview', 'search', 'inspect'])
        response = self.client.post('/api/search/plan', json={
            'dataset': 'v3c', 'mode': 'pipeline', 'direction': 'bottom_up', 'top_k': 4,
            'scope': 'videos', 'video_ids': ['00001'], 'steps': [
                {'id': 'frames', 'action': 'retrieve', 'source': 'visual', 'queries': ['car'], 'limit': 8},
                {'id': 'context', 'action': 'attach_context', 'inputs': ['frames'], 'sources': ['asr']},
                {'id': 'score', 'action': 'score', 'source': 'context', 'inputs': ['context'],
                 'source_queries': {'asr': ['car']}, 'score_field': 'context_score'},
                {'id': 'mix', 'action': 'fuse', 'inputs': ['score'],
                 'weights': {'visual_score': .7, 'context_score': .3}, 'score_field': 'final_score'},
                {'id': 'rank', 'action': 'rank', 'inputs': ['mix'], 'score_field': 'final_score'},
                {'id': 'select', 'action': 'select', 'inputs': ['rank'], 'limit': 4}]})
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(len(data['step_trace']), 6)
        self.assertEqual(len(data['results']), 4)
        self.assertEqual({row['video_id'] for row in data['results']}, {'00001'})
        self.assertTrue(all(0 <= row['retrieval_score'] <= 1 for row in data['results']))
        self.assertTrue(all(row['mock'] for row in data['results']))

    def test_multi_plan_pools_restore_and_refine_without_expansion(self):
        async def bridge(cwd, tools, message, history, model):
            if getattr(tools, "is_answer_only", False):
                yield {"type": "delta", "text": "Đã chạy các cách tìm phù hợp với yêu cầu; kết quả từng cách đã hiển thị."}
                return
            batch = [{'query': 'car', 'label': 'Full scene', 'top_k': 4},
                     {'query': 'door', 'label': 'Action clue', 'top_k': 3}]
            if tools.session.get('selected_pool_id'):
                parent = tools.session['selected_pool_id']
                batch = [{'query': 'red', 'label': 'Within selected pool', 'top_k': 4,
                          'parent_pool_id': parent, 'scope': 'pool_frames', 'scope_pool_id': parent}]
            data, _ = tools.execute('register_plans', {'plans': batch})
            yield {'type': 'plans', 'plans': data['plans']}
            # Production host must drain the queue even if the model stops here.

        with patch('src.antigravity_bridge.stream_antigravity', bridge):
            response = self.client.post('/api/agent/chat', json={
                'dataset': 'v3c', 'message': 'find', 'video_ids': ['00001'], 'provider': 'antigravity'})
            events = [json.loads(line) for line in response.text.splitlines()]
            self.assertFalse([event for event in events if event['type'] == 'error'], events)
            pools = [event for event in events if event['type'] == 'pool']
            self.assertEqual([pool['count'] for pool in pools], [4, 3])
            self.assertNotEqual(pools[0]['id'], pools[1]['id'])
            identifier = events[0]['session_id']
            parent = pools[0]['id']
            response = self.client.post('/api/agent/chat', json={
                'dataset': 'v3c', 'message': 'refine', 'video_ids': ['00001'],
                'session_id': identifier, 'parent_pool_id': parent})
            events = [json.loads(line) for line in response.text.splitlines()]
            child = next(event for event in events if event['type'] == 'pool')
            self.assertLessEqual({row['id'] for row in child['results']}, {row['id'] for row in pools[0]['results']})
            saved = self.client.get(f'/api/agent/sessions/{identifier}').json()
            self.assertEqual(len(saved['plans']), 3)
            self.assertEqual(saved['plans'][0]['results'], pools[0]['results'])
            self.assertFalse(saved['running'])

    def test_top_down_empty_scope_and_explicit_rerank(self):
        for direction in ('top_down', 'bottom_up'):
            response = self.client.post('/api/search/plan', json={
                'dataset': 'v3c', 'mode': 'hierarchical', 'query': 'car',
                'direction': direction, 'source_queries': {'asr': ['car']}, 'top_k': 5})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()['count'], 5)
            self.assertFalse(any('rerank_score' in row for row in response.json()['results']))
        response = self.client.post('/api/search/plan', json={
            'dataset': 'v3c', 'query': 'car', 'scope': 'videos', 'video_ids': ['missing']})
        self.assertEqual(response.json()['results'], [])
        response = self.client.post('/api/search/plan', json={
            'dataset': 'v3c', 'mode': 'pipeline', 'direction': 'bottom_up', 'top_k': 5, 'steps': [
                {'id': 'frames', 'action': 'retrieve', 'source': 'visual', 'queries': ['car'], 'limit': 5},
                {'id': 'rerank', 'action': 'rerank', 'inputs': ['frames'], 'queries': ['red car']}]})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['count'], 5)
        self.assertTrue(all('rerank_score' in row for row in response.json()['results']))
        original = response.json()['results']
        response = self.client.post('/api/rerank', json={'query': 'car', 'results': original, 'top_k': 1})
        self.assertEqual(response.json()['count'], 5)
        self.assertEqual({row['id'] for row in response.json()['results']}, {row['id'] for row in original})

    def test_alternative_labels_are_or_with_local_counts_and_color(self):
        system, _, _ = self.client.app.state.plan_resources('v3c')
        for frame, names in enumerate([['cup', 'cup'], ['cup', 'drinking glass'],
                                       ['drinking glass'] * 2, ['cup'] * 2, ['cup'] * 2]):
            objects = [dict(id=i, label=name, primary_color='blue' if frame == 3 else 'red',
                            bbox=[75, 10, 85, 20] if frame == 4 else [10, 10, 20, 20])
                       for i, name in enumerate(names)]
            system.objects.documents[('00001', frame)] = dict(
                processed_labels=list(set(names)), objects=objects, image_size=dict(width=100, height=50))
        condition = dict(label='drinking glass', alternative_labels=['cup'], color='red',
                         minimum=2, maximum=2, location=dict(x1=0, y1=0, x2=.5, y2=1))
        payload = dict(dataset='v3c', mode='object', object_conditions=[condition])
        result = self.client.post('/api/search/plan', json=payload)
        self.assertEqual({int(row['keyframe_id']) for row in result.json()['results']}, {0, 2})
        for invalid in [['cup', 'cup'], ['drinking glass'], ['a', 'b', 'c']]:
            condition['alternative_labels'] = invalid
            self.assertEqual(self.client.post('/api/search/plan', json=payload).status_code, 422)

    def test_object_location_canvas_binds_regions_before_top_k(self):
        system, _, _ = self.client.app.state.plan_resources('v3c')
        pins = [dict(text='hai xe đỏ', x1=.04, y1=.34, x2=.36, y2=.66),
                dict(text='người đang chạy', x1=.64, y1=.34, x2=.96, y2=.66)]
        conditions = [dict(label='car', alternative_labels=['taxi'], color='red', minimum=2, maximum=2),
                      dict(label='person')]
        def detection(label, x):
            return dict(label=label, primary_color='red', bbox=[x-4, 20, x+4, 30], id=x)
        for frame, positions in enumerate([[10], [7, 8], [19, 21]]):
            system.objects.documents[('00001', frame)] = dict(
                processed_labels=['car', 'taxi', 'person'], image_size=dict(width=100, height=50),
                objects=[detection('taxi' if frame == 2 else 'car', x) for x in [*positions, 95]]
                        + [detection('person', 80)])

        async def bridge(cwd, tools, message, history, model):
            if getattr(tools, 'is_answer_only', False):
                yield {'type': 'delta', 'text': 'Đã tìm theo hai vùng.'}
                return
            caps, _ = tools.execute('list_capabilities', {})
            self.assertEqual(caps['object_pins'], pins)
            with self.assertRaises(ValueError):
                tools.execute('register_plans', {'plans': [dict(mode='object', object_conditions=conditions[:1])]})
            data, _ = tools.execute('register_plans', {'plans': [
                dict(mode='semantic', query='two red cars and a running person', object_conditions=conditions)
            ]})
            self.assertEqual(data['plans'][0]['plan']['object_conditions'][1]['location'],
                             dict(x1=.64, y1=.34, x2=.96, y2=.66))
            yield {'type': 'plans', 'plans': data['plans']}

        with patch('src.antigravity_bridge.stream_antigravity', bridge):
            response = self.client.post('/api/agent/chat', json=dict(
                dataset='v3c', message='Object Location Search', search_mode='object_location', object_pins=pins))
        events = [json.loads(line) for line in response.text.splitlines()]
        self.assertFalse([e for e in events if e['type'] == 'error'], events)
        self.assertEqual(next(e for e in events if e['type'] == 'pool')['count'], 2)
        for condition, pin in zip(conditions, pins):
            condition['location'] = {k: pin[k] for k in ('x1', 'y1', 'x2', 'y2')}
        response = self.client.post('/api/search/plan', json=dict(
            dataset='v3c', mode='object', top_k=1, object_conditions=conditions))
        self.assertEqual(response.json()['results'][0]['keyframe_id'], '2')

    def test_joint_image_plan_and_local_object_masks(self):
        image = io.BytesIO()
        Image.new('RGB', (24, 16), 'blue').save(image, format='PNG')
        async def bridge(cwd, tools, message, history, model):
            if getattr(tools, "is_answer_only", False):
                yield {"type": "delta", "text": "Đã chạy các cách tìm phù hợp với yêu cầu; kết quả từng cách đã hiển thị."}
                return
            self.assertEqual(len(tools.image_paths), 1)
            data, _ = tools.execute('register_plans', {'plans': [
                {'mode': 'semantic', 'query': 'add a red hat', 'top_k': 3}]})
            yield {'type': 'plans', 'plans': data['plans']}
        with patch('src.antigravity_bridge.stream_antigravity', bridge):
            response = self.client.post('/api/agent/chat', json={
                'dataset': 'v3c', 'message': 'edit',
                'images': ['data:image/png;base64,' + base64.b64encode(image.getvalue()).decode()]})
        events = [json.loads(line) for line in response.text.splitlines()]
        self.assertFalse([e for e in events if e['type'] == 'error'], events)
        self.assertEqual(next(e for e in events if e['type'] == 'pool')['count'], 3)
        system, _, _ = self.client.app.state.plan_resources('v3c')
        obj = dict(id=0, label='car', primary_color='red', bbox=[0, 0, 24, 16], score=.9)
        system.objects.documents[('00001', 0)] = dict(
            processed_labels=['car'], objects=[obj], image_size={'width': 24, 'height': 16})
        response = self.client.post('/api/search/plan', json={
            'dataset': 'v3c', 'mode': 'object', 'object_conditions': [
                {'label': 'car', 'color': 'red', 'minimum': 1}]})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['count'], 1)
        annotation = response.json()['results'][0]['mask_annotations']
        self.assertEqual(annotation['objects'][0]['bbox'], [0, 0, 24, 16])
        response = self.client.post('/api/search/plan', json={
            'dataset': 'v3c', 'mode': 'object', 'object_conditions': [{'label': 'car', 'maximum': 0, 'minimum': 0}]})
        self.assertEqual(response.json()['count'], 0)  # Missing extraction is not a zero-count match.


if __name__ == '__main__':
    unittest.main()
