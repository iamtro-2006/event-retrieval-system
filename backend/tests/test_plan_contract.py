"""Mode/action boundaries and backward decoding must agree with agent schemas."""
import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import FastAPI, Request
from pydantic import ValidationError
from src.api.routers import plans
from src.api.schemas.retrieval_steps import RetrievalStep


class PlanContractTests(unittest.TestCase):
    def test_all_modes_have_narrow_schemas_and_valid_examples(self):
        schema = plans.RealTools.specs()[1]['inputSchema']
        branches = {branch['properties']['mode']['const']: branch
                    for branch in schema['$defs']['SearchPlan']['oneOf']}
        examples = [
            dict(mode='semantic', query='person'),
            dict(mode='semantic', visual_queries=['person', 'red shirt'], query_weights=[1, 2]),
            dict(mode='ocr', query='COFFEE', ocr_match='terms'),
            dict(mode='asr', query='hello'), dict(mode='shot', query='car'), dict(mode='caption', query='car'),
            dict(mode='hierarchical', query='car', source_queries={'shot': ['car']}, ocr_filter='COFFEE'),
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
            dict(mode='semantic', query='car', source_queries={'shot': ['car']}),
            dict(mode='semantic', query='car', source_weights={'shot': 1}),
            dict(mode='semantic', query='car', direction='bottom_up'),
            dict(mode='semantic', query='car', ocr_filter='COFFEE'),
            dict(mode='ocr', query='car', query_weights=[1]),
            dict(mode='hierarchical', query='car', source_queries={'shot': ['car']}, source_weights={'asr': 1}),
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
        self.assertEqual(plans.ShotRequest(dataset='v3c', query='car').mode, 'shot')
        with self.assertRaises(ValidationError):
            plans.HierarchicalRequest(dataset='v3c', query='car', mode='ocr')

    def test_step_schemas_and_misplaced_parameters(self):
        schema = plans.RealTools.specs()[1]['inputSchema']
        branches = {(branch['properties']['action']['const'], branch['properties'].get('source', {}).get('const')): branch
                    for branch in schema['$defs']['RetrievalStep']['oneOf']}
        self.assertEqual(len(branches), 18)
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
             patch.object(plans, 'execute', execute), patch('src.mock_codex.stream_codex', bridge):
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


if __name__ == '__main__':
    unittest.main()
